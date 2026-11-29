"""Reusable DynamoDB tools for the fictional NovaMart learning project."""
from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from boto3.dynamodb.conditions import Attr
from strands import tool

import config

log = logging.getLogger(__name__)

_dynamodb = boto3.resource("dynamodb", region_name=config.AWS_REGION)
_orders = _dynamodb.Table(config.ORDERS_TABLE)
_customers = _dynamodb.Table(config.CUSTOMERS_TABLE)
_workflows = _dynamodb.Table(config.WORKFLOW_STATE_TABLE)


def _safe(value: Any) -> Any:
    if isinstance(value, Decimal):
        return int(value) if value % 1 == 0 else float(value)
    if isinstance(value, dict):
        return {k: _safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_safe(v) for v in value]
    return value


def _get(table: Any, key: str, value: str) -> dict | None:
    if not value or not value.strip():
        return None
    result = table.get_item(
        Key={key: value.strip()},
        ConsistentRead=True,
    )
    item = result.get("Item")
    return _safe(item) if item else None


def _failure(operation: str, exc: Exception) -> dict:
    log.warning("%s failed (%s)", operation, type(exc).__name__)
    return {
        "ok": False,
        "error": "data_access_failed",
        "message": "Could not access the requested record. Check AWS resources and permissions.",
    }


@tool
def check_order_status(order_id: str) -> dict:
    """Look up an order by ID and return its status and details."""
    try:
        order = _get(_orders, "order_id", order_id)
        if not order:
            return {"ok": True, "found": False, "order_id": order_id}
        return {"ok": True, "found": True, "order": order}
    except (ClientError, BotoCoreError, ValueError) as exc:
        return _failure("check_order_status", exc)


@tool
def get_customer_tier(customer_id: str) -> dict:
    """Look up a customer's membership tier by customer ID."""
    try:
        customer = _get(_customers, "customer_id", customer_id)
        if not customer:
            return {"ok": True, "found": False, "customer_id": customer_id}
        return {
            "ok": True,
            "found": True,
            "customer_id": customer_id,
            "tier": customer.get("tier", "Unknown"),
        }
    except (ClientError, BotoCoreError, ValueError) as exc:
        return _failure("get_customer_tier", exc)


@tool
def list_customer_orders(customer_id: str) -> dict:
    """List all orders for a customer; scans the small demo table."""
    try:
        if not customer_id or not customer_id.strip():
            return {"ok": False, "error": "customer_id_required"}

        orders = []
        args = {
            "FilterExpression": Attr("customer_id").eq(customer_id.strip())
        }
        while True:
            response = _orders.scan(**args)
            orders.extend(_safe(response.get("Items", [])))
            if "LastEvaluatedKey" not in response:
                break
            args["ExclusiveStartKey"] = response["LastEvaluatedKey"]

        orders.sort(key=lambda item: str(item.get("order_id", "")))
        return {
            "ok": True,
            "customer_id": customer_id.strip(),
            "count": len(orders),
            "orders": orders,
        }
    except (ClientError, BotoCoreError, ValueError) as exc:
        return _failure("list_customer_orders", exc)


@tool
def get_inventory_context(order_id: str) -> dict:
    """Retrieve an order and its associated customer record."""
    try:
        order = _get(_orders, "order_id", order_id)
        if not order:
            return {"ok": True, "found": False, "order_id": order_id}

        customer_id = str(order.get("customer_id", ""))
        customer = _get(_customers, "customer_id", customer_id) if customer_id else None
        return {
            "ok": True,
            "found": True,
            "order": order,
            "customer": customer,
        }
    except (ClientError, BotoCoreError, ValueError) as exc:
        return _failure("get_inventory_context", exc)


@tool
def initiate_refund(
    order_id: str,
    reason: str = "Customer requested a return",
) -> dict:
    """Check refund eligibility; this tool does not issue an actual refund."""
    try:
        order = _get(_orders, "order_id", order_id)
        if not order:
            return {
                "ok": True, "eligible": False, "order_id": order_id,
                "reason": "Order not found.", "refund_issued": False,
            }

        customer_id = str(order.get("customer_id", ""))
        customer = _get(_customers, "customer_id", customer_id) if customer_id else None
        if not customer:
            return {
                "ok": True, "eligible": False, "order_id": order_id,
                "reason": "Customer record not found.", "refund_issued": False,
            }

        tier = str(customer.get("tier", "Standard")).strip().lower()
        limit_days = 60 if tier == "premium" else 30
        try:
            days = int(order.get("days_since_delivery", 0))
        except (TypeError, ValueError):
            return {"ok": False, "error": "invalid_delivery_age", "refund_issued": False}

        delivered = str(order.get("status", "")).lower() == "delivered"
        eligible = delivered and 0 <= days <= limit_days

        if not delivered:
            decision = "Order has not been delivered."
        elif days < 0:
            decision = "Delivery age is invalid."
        elif days > limit_days:
            decision = f"Outside the {limit_days}-day {tier.title()} return window."
        else:
            decision = f"Within the {limit_days}-day {tier.title()} return window."

        return {
            "ok": True,
            "order_id": order_id,
            "customer_id": customer_id,
            "customer_tier": customer.get("tier", "Unknown"),
            "days_since_delivery": days,
            "return_window_days": limit_days,
            "eligible": eligible,
            "reason": decision,
            "customer_reason": reason,
            "refund_issued": False,
            "next_step": "Support must review and process any approved refund.",
        }
    except (ClientError, BotoCoreError, ValueError) as exc:
        return _failure("initiate_refund", exc)


@tool
def get_full_workflow_context(session_id: str) -> dict:
    """Retrieve saved workflow state for a conversation session."""
    try:
        workflow = _get(_workflows, "session_id", session_id)
        if not workflow:
            return {
                "ok": True, "found": False, "session_id": session_id,
            }
        return {"ok": True, "found": True, "workflow": workflow}
    except (ClientError, BotoCoreError, ValueError) as exc:
        return _failure("get_full_workflow_context", exc)


AGENT_TOOLS = [
    check_order_status,
    get_customer_tier,
    list_customer_orders,
    get_inventory_context,
    initiate_refund,
    get_full_workflow_context,
]

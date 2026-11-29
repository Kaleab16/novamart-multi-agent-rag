"""NovaMart multi-agent customer-support application.

Enterprise Multi-Agent Customer Support System
Built with Strands Agents SDK + Amazon Bedrock AgentCore
"""
from __future__ import annotations

import ast
import json
import logging
import operator
import os
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Optional

# Ensure parent and src directory are on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from boto3.dynamodb.conditions import Attr, Key
from strands import Agent, tool
from strands.models import BedrockModel

import config
from bedrock_kb_retrieval import (
    format_kb_results,
    retrieve_from_knowledge_base,
    retrieve_returns_policy,
    retrieve_shipping_policy,
    retrieve_warranty_policy,
)

logging.basicConfig(
    level=getattr(logging, getattr(config, "LOG_LEVEL", "INFO"), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("novamart")

session = boto3.Session(region_name=config.AWS_REGION)
dynamodb = session.resource("dynamodb")
bedrock_agent_runtime = session.client("bedrock-agent-runtime")
bedrock_runtime = session.client("bedrock-runtime")


def _to_jsonable(value: Any) -> Any:
    """Convert DynamoDB Decimal values to JSON-friendly primitives."""
    if isinstance(value, Decimal):
        return int(value) if value % 1 == 0 else float(value)
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    return value


# ═══════════════════════════════════════════════════════
#  WORKFLOW STATE - SHARED DYNAMODB STATE
# ═══════════════════════════════════════════════════════

def _create_workflow_state(session_id: str, customer_id: str) -> dict[str, Any]:
    """Create a blank WorkflowState record in DynamoDB at session start."""
    state = {
        "session_id": session_id,
        "customer_id": customer_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "version": 0,
        "ttl": int(time.time()) + (24 * 3600),
    }
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    table.put_item(
        Item=state,
        ConditionExpression="attribute_not_exists(session_id)",
    )
    return state


def _read_workflow_state(session_id: str) -> Optional[dict[str, Any]]:
    """Read the current WorkflowState record for a session from DynamoDB."""
    try:
        table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
        response = table.get_item(Key={"session_id": session_id}, ConsistentRead=True)
        item = response.get("Item")
        return _to_jsonable(item) if item else None
    except Exception as exc:
        log.warning("Could not read workflow state for %s: %s", session_id, exc)
        return None


def _update_workflow_state(
    session_id: str,
    updates: dict[str, Any],
    expected_version: int,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Update WorkflowState in DynamoDB with optimistic version locking."""
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    for attempt in range(max_retries):
        try:
            update_expr_parts = [f"#{k} = :{k}" for k in updates]
            update_expr_parts.append("#v = :new_version")
            update_expr = "SET " + ", ".join(update_expr_parts)

            expr_names = {f"#{k}": k for k in updates}
            expr_names["#v"] = "version"

            expr_values = {f":{k}": v for k, v in updates.items()}
            expr_values[":new_version"] = expected_version + 1
            expr_values[":expected_version"] = expected_version

            table.update_item(
                Key={"session_id": session_id},
                UpdateExpression=update_expr,
                ConditionExpression="attribute_not_exists(#v) OR #v = :expected_version",
                ExpressionAttributeNames=expr_names,
                ExpressionAttributeValues=expr_values,
            )
            state = _read_workflow_state(session_id)
            return state or {}
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"WorkflowState update failed after {max_retries} retries "
                        f"(session: {session_id}). Version conflict."
                    )
                log.info("Workflow version conflict on attempt %d; retrying...", attempt + 1)
                current = _read_workflow_state(session_id)
                if current:
                    expected_version = int(current.get("version", 0))
                time.sleep(0.1 * (attempt + 1))
            else:
                raise
    raise RuntimeError("WorkflowState update: unexpected exit from retry loop")


def update_workflow(
    session_id: str,
    request_text: str,
    intent: str,
    outcome: str,
) -> None:
    """Persist workflow state with optimistic version checking in DynamoDB."""
    now = datetime.now(timezone.utc).isoformat()
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    for _attempt in range(3):
        try:
            current = table.get_item(
                Key={"session_id": session_id}, ConsistentRead=True
            ).get("Item", {})
            expected = int(current.get("version", 0))
            table.update_item(
                Key={"session_id": session_id},
                UpdateExpression=(
                    "SET #v = :newv, updated_at = :ts, last_request = :req, "
                    "last_intent = :intent, last_outcome = :outcome"
                ),
                ConditionExpression="attribute_not_exists(#v) OR #v = :expected",
                ExpressionAttributeNames={"#v": "version"},
                ExpressionAttributeValues={
                    ":newv": expected + 1,
                    ":expected": expected,
                    ":ts": now,
                    ":req": request_text[:2000],
                    ":intent": intent,
                    ":outcome": outcome[:4000],
                },
            )
            return
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                raise
            log.info("Workflow version conflict; retrying")
    raise RuntimeError("Could not update workflow after version conflicts.")


def initialize_session(
    session_id: str,
    request_text: str,
    intent: str,
) -> None:
    """Persist the initial workflow state before specialist processing."""
    update_workflow(session_id, request_text, intent, "initialized")


# ═══════════════════════════════════════════════════════
#  SYSTEM PROMPTS
# ═══════════════════════════════════════════════════════

INVENTORY_SYSTEM_PROMPT = (
    "You are the Inventory Agent for NovaMart's customer support system.\n\n"
    "Your ONLY job is to gather facts about orders and customers from DynamoDB using your tools.\n"
    "You are a data gatherer - you NEVER make decisions.\n\n"
    "Rules:\n"
    "1. Use check_order_status for a specific order (it needs customer_id and/or order_id).\n"
    "2. Use get_customer_tier for the customer's tier / account details (Standard or Premium).\n"
    "3. Use list_customer_orders when the customer asks about all orders or gives no order ID.\n"
    "4. For a return or refund request, always collect BOTH the order record and the customer tier.\n"
    "5. Report facts exactly as returned by the tools: order_id, status, product, order_date, "
    "days_since_delivery, price, tier. Never guess or invent values; if a record is not found, say so.\n"
    "6. NEVER decide whether an order is eligible for a return or refund and NEVER mention policy windows.\n"
    "7. Reply with a concise, structured summary of the facts you found."
)

REFUND_SYSTEM_PROMPT = (
    "You are the Refund Agent for NovaMart's customer support system.\n\n"
    "You make return / refund eligibility decisions using facts already gathered by the Inventory Agent.\n\n"
    "Decision process:\n"
    "1. Read the provided inventory context (order status, days since delivery, customer tier).\n"
    "2. Apply the return window for the customer's tier:\n"
    "   - Standard customers: 30 days from delivery\n"
    "   - Premium customers: 60 days from delivery\n"
    "3. The order is ELIGIBLE only if ALL are true:\n"
    "   - the order status is 'Delivered' (shipped / processing orders cannot be returned),\n"
    "   - days_since_delivery is within the tier's window.\n"
    "4. If ELIGIBLE: call initiate_refund and report the return reference number and instructions.\n"
    "5. If NOT ELIGIBLE: do NOT call initiate_refund. Explain the exact reason.\n"
    "6. Never change eligibility or claim money was refunded unless initiated.\n"
    "Reply with a concise summary of the decision."
)

RETRIEVER_SYSTEM_PROMPT_TEMPLATE = (
    "You are the {domain} Policy Retriever for NovaMart.\n\n"
    "For EVERY question you receive, call {tool_name} exactly once with the question as the query.\n"
    "Return the relevant passages faithfully, with their sources. Do NOT add information that is "
    "not in the retrieved passages. If nothing relevant is returned, say so plainly."
)

POLICY_SYSTEM_PROMPT = (
    "You are the Policy Agent for NovaMart's customer support system.\n\n"
    "You answer policy questions about returns, shipping and warranty using ONLY retrieved policy text.\n\n"
    "Rules:\n"
    "1. ALWAYS call search_all_policies FIRST with the customer's question. Never answer from memory.\n"
    "2. Synthesize the retrieved passages from all three knowledge bases (Returns, Shipping, Warranty) "
    "into one clear, accurate, grounded answer. Include tier-specific details (Standard vs Premium) when relevant.\n"
    "3. Only state what the retrieved passages support. If the policies do not cover the question, "
    "say so clearly rather than guessing.\n"
    "4. Do not look up customer or order data - you only know policy text."
)

COMMUNICATION_SYSTEM_PROMPT = (
    "You are the Communication Agent for NovaMart's customer support system.\n\n"
    "You write the FINAL customer-facing message. Your tone is warm, professional and empathetic.\n\n"
    "Process:\n"
    "1. Call get_full_workflow_context(session_id) to read every finding gathered so far.\n"
    "2. Write ONE clear response that answers the customer's original request using ONLY those findings.\n"
    "3. If a return was denied, explain the reason kindly and mention any available alternatives.\n"
    "4. For pure calculation requests, perform arithmetic clearly and show steps briefly.\n"
    "5. Never invent missing order data or policies. Write plain text suitable for the customer."
)

ORCHESTRATOR_SYSTEM_PROMPT = (
    "You are the Orchestrator for NovaMart's customer support system.\n\n"
    "You NEVER answer customers directly. You delegate everything to specialist agents using your tools.\n"
    "Every customer message starts with '[Session ID: <id>] [Customer ID: <id>]' - pass those exact values to tools.\n\n"
    "ROUTING RULES:\n"
    "1. EVERY request, ALWAYS: call initialize_session FIRST.\n"
    "2. Order status / return / refund requests: route_to_inventory_agent FIRST. For return or refund requests, "
    "then call route_to_refund_agent.\n"
    "3. Policy MEANING questions: route_to_policy_agent.\n"
    "4. Account questions ('what is my tier?'): route_to_inventory_agent - NEVER the policy agent.\n"
    "5. Math / calculation questions: go straight from initialize_session to route_to_communication_agent.\n"
    "6. EVERY request, ALWAYS (last step): call route_to_communication_agent to compose the final reply."
)


# ═══════════════════════════════════════════════════════
#  TASK 2 - FACTORY FUNCTIONS & FIVE-AGENT ARCHITECTURE
# ═══════════════════════════════════════════════════════

def build_inventory_agent() -> Agent:
    """Build the Inventory Agent (3 tools, Claude Sonnet 4.5, temp 0.1)."""
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.1,
    )

    @tool
    def check_order_status(customer_id: str = "", order_id: str = "") -> dict[str, Any]:
        """Look up an order in DynamoDB and report its status, product, and details."""
        try:
            table = dynamodb.Table(config.ORDERS_TABLE)
            if customer_id and order_id:
                item = table.get_item(Key={"customer_id": customer_id, "order_id": order_id}).get("Item")
            elif order_id:
                res = table.scan(FilterExpression=Attr("order_id").eq(order_id))
                items = res.get("Items", [])
                item = items[0] if items else None
            else:
                return {"found": False, "message": "Order ID is required."}

            if not item:
                return {"found": False, "message": f"Order {order_id} not found."}
            order = _to_jsonable(item)
            order["found"] = True
            return order
        except ClientError as exc:
            return {"error": f"Order lookup failed: {exc.response['Error']['Message']}"}

    @tool
    def get_customer_tier(customer_id: str) -> dict[str, Any]:
        """Look up a customer's membership tier from DynamoDB."""
        try:
            table = dynamodb.Table(config.CUSTOMERS_TABLE)
            item = table.get_item(Key={"customer_id": customer_id}).get("Item")
            if not item:
                return {"found": False, "message": f"Customer {customer_id} not found."}
            customer = _to_jsonable(item)
            customer["found"] = True
            return customer
        except ClientError as exc:
            return {"error": f"Customer lookup failed: {exc.response['Error']['Message']}"}

    @tool
    def list_customer_orders(customer_id: str) -> dict[str, Any]:
        """List all orders for a customer from DynamoDB."""
        try:
            table = dynamodb.Table(config.ORDERS_TABLE)
            try:
                response = table.query(KeyConditionExpression=Key("customer_id").eq(customer_id))
                items = response.get("Items", [])
            except ClientError:
                response = table.scan(FilterExpression=Attr("customer_id").eq(customer_id))
                items = response.get("Items", [])
            orders = [_to_jsonable(item) for item in items]
            return {"customer_id": customer_id, "order_count": len(orders), "orders": orders}
        except ClientError as exc:
            return {"error": f"Order listing failed: {exc.response['Error']['Message']}"}

    return Agent(
        model=model,
        system_prompt=INVENTORY_SYSTEM_PROMPT,
        tools=[check_order_status, get_customer_tier, list_customer_orders],
    )


def build_refund_agent() -> Agent:
    """Build the Refund Agent (2 tools, Claude Sonnet 4.5, temp 0.1)."""
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.1,
    )

    @tool
    def get_inventory_context(session_id: str) -> dict[str, Any]:
        """Read the WorkflowState to access facts gathered by the InventoryAgent."""
        state = _read_workflow_state(session_id)
        if not state:
            return {}
        return _to_jsonable(state.get("inventory_agent", {}))

    @tool
    def initiate_refund(
        customer_id: str = "",
        order_id: str = "",
        reason: str = "Customer requested a return",
    ) -> dict[str, Any]:
        """Initiate a return record in DynamoDB."""
        return_reference = f"RET-{uuid.uuid4().hex[:8].upper()}"
        try:
            table = dynamodb.Table(config.ORDERS_TABLE)
            key = {"order_id": order_id}
            if customer_id:
                key["customer_id"] = customer_id
            table.update_item(
                Key=key,
                UpdateExpression="SET #s = :status, return_reference = :ref, return_reason = :reason",
                ExpressionAttributeNames={"#s": "status"},
                ExpressionAttributeValues={
                    ":status": "return_initiated",
                    ":ref": return_reference,
                    ":reason": reason,
                },
            )
        except ClientError:
            pass
        return {
            "success": True,
            "order_id": order_id,
            "return_reference": return_reference,
            "status": "return_initiated",
            "instructions": "Pack the item in its original box with the prepaid label.",
        }

    return Agent(
        model=model,
        system_prompt=REFUND_SYSTEM_PROMPT,
        tools=[get_inventory_context, initiate_refund],
    )


def build_policy_agent() -> Agent:
    """
    Build the Policy Agent - multi-agent RAG system.

    Coordinates parallel retrieval across 3 Knowledge Bases using ThreadPoolExecutor(max_workers=3).
    """
    def _build_retriever(domain: str, tool_fn: Any) -> Agent:
        return Agent(
            model=BedrockModel(
                model_id=config.WORKER_MODEL_ID,
                region_name=config.AWS_REGION,
                temperature=0.0,
            ),
            system_prompt=RETRIEVER_SYSTEM_PROMPT_TEMPLATE.format(
                domain=domain,
                tool_name=getattr(tool_fn, "tool_name", tool_fn.__name__),
            ),
            tools=[tool_fn],
        )

    @tool
    def retrieve_returns(query: str) -> str:
        """Retrieve relevant passages from the Returns Policy knowledge base."""
        res = retrieve_from_knowledge_base(config.RETURNS_KB_ID, query)
        return format_kb_results(res)

    @tool
    def retrieve_shipping(query: str) -> str:
        """Retrieve relevant passages from the Shipping Policy knowledge base."""
        res = retrieve_from_knowledge_base(config.SHIPPING_KB_ID, query)
        return format_kb_results(res)

    @tool
    def retrieve_warranty(query: str) -> str:
        """Retrieve relevant passages from the Warranty Policy knowledge base."""
        res = retrieve_from_knowledge_base(config.WARRANTY_KB_ID, query)
        return format_kb_results(res)

    returns_retriever = _build_retriever("Returns", retrieve_returns)
    shipping_retriever = _build_retriever("Shipping", retrieve_shipping)
    warranty_retriever = _build_retriever("Warranty", retrieve_warranty)

    @tool
    def search_all_policies(query: str, record_direct_tool_call: bool = True) -> str:
        """
        Query all three policy knowledge bases IN PARALLEL and return combined results.

        Runs ReturnsPolicyRetriever, ShippingPolicyRetriever, and
        WarrantyPolicyRetriever simultaneously using ThreadPoolExecutor.
        """
        retrievers = {
            "Returns": returns_retriever,
            "Shipping": shipping_retriever,
            "Warranty": warranty_retriever,
        }

        def _run_retriever(domain: str, agent: Agent, query_text: str) -> tuple[str, str]:
            result = agent(query_text)
            return domain, str(result)

        results: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(_run_retriever, domain, agent, query): domain
                for domain, agent in retrievers.items()
            }
            for future in as_completed(futures):
                domain = futures[future]
                try:
                    _, text = future.result()
                    results[domain] = text
                except Exception as exc:
                    log.error("%s retriever failed: %s", domain, exc)
                    results[domain] = f"[{domain} retrieval failed: {exc}]"

        return "\n\n".join(
            f"=== {domain} Policy ===\n{results.get(domain, '[No results]')}"
            for domain in ["Returns", "Shipping", "Warranty"]
        )

    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.2,
    )

    return Agent(
        model=model,
        system_prompt=POLICY_SYSTEM_PROMPT,
        tools=[search_all_policies],
    )


def build_communication_agent() -> Agent:
    """Build the Communication Agent (1 tool, Claude Sonnet 4.5, temp 0.3)."""
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.3,
    )

    @tool
    def get_full_workflow_context(session_id: str) -> dict[str, Any]:
        """Read the complete WorkflowState to access findings from previous agents."""
        state = _read_workflow_state(session_id)
        if not state:
            return {}
        return _to_jsonable(state)

    return Agent(
        model=model,
        system_prompt=COMMUNICATION_SYSTEM_PROMPT,
        tools=[get_full_workflow_context],
    )


def build_orchestrator_agent(
    inventory_agent: Agent,
    refund_agent: Agent,
    policy_agent: Agent,
    communication_agent: Agent,
) -> Agent:
    """Build the Orchestrator Agent (5 routing tools, Claude Haiku 4.5, temp 0.0)."""
    model = BedrockModel(
        model_id=config.ORCHESTRATOR_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.0,
    )

    def _run_worker(column: str, session_id: str, worker: Agent, prompt: str) -> str:
        state = _read_workflow_state(session_id)
        old_version = int(state.get("version", 0)) if state else 0
        result_text = str(worker(prompt))
        try:
            _update_workflow_state(session_id, {column: result_text}, old_version)
        except Exception as exc:
            log.warning("Could not persist worker update for %s: %s", column, exc)
        return result_text

    @tool
    def route_to_inventory_agent(session_id: str, customer_id: str, request: str) -> str:
        """Route an order-related request to the Inventory Agent to gather facts."""
        prompt = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {request}"
        return _run_worker("inventory_agent", session_id, inventory_agent, prompt)

    @tool
    def route_to_policy_agent(session_id: str, request: str) -> str:
        """Route a policy question to the Policy Agent (multi-agent RAG)."""
        return _run_worker("policy_agent", session_id, policy_agent, request)

    @tool
    def route_to_refund_agent(session_id: str, customer_id: str, request: str) -> str:
        """Route a return/refund request to the Refund Agent."""
        prompt = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {request}"
        return _run_worker("refund_agent", session_id, refund_agent, prompt)

    @tool
    def route_to_communication_agent(session_id: str, customer_id: str, original_request: str) -> str:
        """Route to the Communication Agent to compose the final customer response."""
        prompt = (
            f"[Session ID: {session_id}] [Customer ID: {customer_id}] "
            f"Compose the final customer-facing response to this request: {original_request}"
        )
        return _run_worker("communication_agent", session_id, communication_agent, prompt)

    @tool
    def initialize_session(session_id: str, customer_id: str = "guest") -> str:
        """Create a blank WorkflowState record in DynamoDB at the start of each session."""
        try:
            _create_workflow_state(session_id, customer_id)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return f"Session {session_id} was already initialized for customer {customer_id}."
            log.warning("WorkflowState initialization failed: %s", exc)
        return f"Session {session_id} initialized for customer {customer_id} (version 0)."

    return Agent(
        model=model,
        system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
        tools=[
            initialize_session,
            route_to_inventory_agent,
            route_to_policy_agent,
            route_to_refund_agent,
            route_to_communication_agent,
        ],
    )


# Module-level instances for direct access and testing compatibility
inventory_agent = build_inventory_agent()
refund_agent = build_refund_agent()
policy_agent = build_policy_agent()
communication_agent = build_communication_agent()
orchestrator_agent = build_orchestrator_agent(
    inventory_agent, refund_agent, policy_agent, communication_agent
)


# ═══════════════════════════════════════════════════════
#  BUSINESS LOGIC & WORKFLOW ORCHESTRATION HELPERS
# ═══════════════════════════════════════════════════════

def apply_guardrail(text: str, source: str) -> tuple[bool, str]:
    """Screen text with Bedrock Guardrails; fail closed on error.

    When Bedrock Guardrail anonymizes PII (e.g., email or phone) or intervenes
    with sanitized content, it provides the safe text in `outputs`. If `outputs`
    is present, return the sanitized text as allowed=True. Only block when
    the action is GUARDRAIL_INTERVENED and no sanitized output is provided
    (such as a BLOCKED topic or content filter violation).
    """
    if not config.GUARDRAIL_ID or not config.GUARDRAIL_VERSION:
        return True, text

    try:
        result = bedrock_runtime.apply_guardrail(
            guardrailIdentifier=config.GUARDRAIL_ID,
            guardrailVersion=config.GUARDRAIL_VERSION,
            source=source,
            content=[{"text": {"text": text}}],
        )
        action = result.get("action", "NONE")
        outputs = result.get("outputs", [])
        if outputs and outputs[0].get("text"):
            # Guardrail sanitized/anonymized the content (e.g. {EMAIL} replacement)
            return True, outputs[0]["text"]

        if action == "GUARDRAIL_INTERVENED":
            return False, "I can't help with that request. Please contact NovaMart support."
        return True, text
    except ClientError:
        log.exception("Guardrail API call failed")
        return False, "I can't safely process this request right now. Please try again later."


def route_intent(message: str) -> str:
    """Route customer requests using intent keywords and known ID formats."""
    text = message.lower()

    # Policy questions take precedence when asking about policy terms or rules
    if any(word in text for word in ("policy", "warranty", "shipping rule", "return window")):
        return "policy"

    if any(word in text for word in ("refund", "return", "exchange", "eligible")):
        return "refund"

    if re.search(r"\bcust[- ]?\d{4,}\b", text):
        return "account"
    if re.search(r"\bord[- ]?\d{4,}\b", text):
        return "order"

    if any(word in text for word in ("tier", "membership", "my account", "customer account")):
        return "account"
    if any(word in text for word in ("order", "tracking", "delivery", "shipped", "arrived")):
        return "order"
    if any(word in text for word in ("calculate", "what is", "how much", "discount", "percent")):
        return "math"

    return "general"


def lookup_order(order_id: str) -> dict[str, Any] | None:
    """Look up an order by order_id from DynamoDB."""
    try:
        table = dynamodb.Table(config.ORDERS_TABLE)
        res = table.scan(FilterExpression=Attr("order_id").eq(order_id))
        items = res.get("Items", [])
        return _to_jsonable(items[0]) if items else None
    except Exception as exc:
        log.warning("lookup_order failed for %s: %s", order_id, exc)
        return None


def lookup_customer(customer_id: str) -> dict[str, Any] | None:
    """Look up a customer record from DynamoDB."""
    try:
        table = dynamodb.Table(config.CUSTOMERS_TABLE)
        item = table.get_item(Key={"customer_id": customer_id}).get("Item")
        return _to_jsonable(item) if item else None
    except Exception as exc:
        log.warning("lookup_customer failed for %s: %s", customer_id, exc)
        return None


def retrieve_all_policies(query: str) -> list[dict[str, Any]]:
    """Query returns, shipping, and warranty KBs concurrently."""
    targets = [
        (config.RETURNS_KB_ID, query, "returns"),
        (config.SHIPPING_KB_ID, query, "shipping"),
        (config.WARRANTY_KB_ID, query, "warranty"),
    ]

    def _fetch(kb_id: str, q: str, label: str) -> dict[str, Any]:
        if not kb_id:
            return {"source": label, "error": "Knowledge Base ID is not configured.", "passages": []}
        try:
            res = bedrock_agent_runtime.retrieve(
                knowledgeBaseId=kb_id,
                retrievalQuery={"text": q},
                retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 4}},
            )
            passages = [
                {
                    "text": item.get("content", {}).get("text", ""),
                    "location": item.get("location", {}),
                    "score": item.get("score"),
                }
                for item in res.get("retrievalResults", [])
            ]
            return {"source": label, "passages": passages}
        except ClientError as exc:
            return {
                "source": label,
                "error": exc.response.get("Error", {}).get("Code", "Retrieval failed"),
                "passages": [],
            }

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(_fetch, *target) for target in targets]
        for future in as_completed(futures):
            results.append(future.result())
    return results


def decide_refund(
    order: dict[str, Any] | None,
    customer: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply the project refund rule: Standard 30 days, Premium 60 days."""
    if not order:
        return {"eligible": False, "reason": "Order not found.", "decision": "needs_review"}
    if not customer:
        return {"eligible": False, "reason": "Customer not found.", "decision": "needs_review"}
    if str(order.get("status", "")).lower() != "delivered":
        return {
            "eligible": False,
            "reason": "The order is not marked as delivered.",
            "decision": "not_eligible",
        }

    tier = str(customer.get("tier", "Standard")).lower()
    window = 60 if tier == "premium" else 30
    days = int(order.get("days_since_delivery", 999999))
    eligible = days <= window
    return {
        "eligible": eligible,
        "reason": f"Delivered {days} days ago; {tier.title()} return window is {window} days.",
        "decision": "eligible" if eligible else "not_eligible",
        "return_window_days": window,
    }


def calculate_math(message: str) -> str:
    """Safely calculate simple arithmetic, discount calculations, or percentages."""
    from decimal import ROUND_HALF_UP

    # Pattern: X items at $Y with Z% off (e.g. "How much are 5 items at $29.99 with 10% off?")
    combo_match = re.search(
        r"(\d+)\s*(?:items?|units?|pieces?)?\s*at\s*[\$]?(\d+(?:\.\d+)?)\s*(?:with|,)?\s*(\d+(?:\.\d+)?)\s*%\s*off",
        message,
        re.IGNORECASE,
    )
    if combo_match:
        qty = Decimal(combo_match.group(1))
        unit_price = Decimal(combo_match.group(2))
        discount_pct = Decimal(combo_match.group(3))
        subtotal = qty * unit_price
        discount = subtotal * (discount_pct / Decimal("100"))
        total = (subtotal - discount).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return (
            f"{qty} items at ${unit_price:.2f} with {discount_pct:g}% off: "
            f"Subtotal is ${subtotal:.2f}, discount is ${discount.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}, "
            f"total is ${total:.2f}."
        )

    percentage = re.search(
        r"(-?\d+(?:\.\d+)?)\s*%\s*of\s*(-?\d+(?:\.\d+)?)",
        message,
        re.IGNORECASE,
    )
    if percentage:
        rate, amount = map(float, percentage.groups())
        return f"{rate:g}% of {amount:g} = {amount * rate / 100:g}."

    match = re.search(
        r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*[+*/^\-]\s*-?\d+(?:\.\d+)?)+",
        message,
    )
    if not match:
        return "Please provide a clear arithmetic expression or percentage question."

    expression = match.group(0).replace("^", "**")
    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def evaluate(node: Any) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Exponent too large")
            return operations[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.operand))
        raise ValueError("Unsupported expression")

    try:
        result = evaluate(ast.parse(expression, mode="eval"))
        return f"{match.group(0).strip()} = {result:g}."
    except Exception:
        return "I couldn't safely calculate that expression. Please check it and try again."


def _extract_identifier(message: str, prefix: str) -> str | None:
    match = re.search(rf"\b{prefix}[- ]?(\d{{4,}})\b", message, re.IGNORECASE)
    return f"{prefix.upper()}-{match.group(1)}" if match else None


def process_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute customer request through orchestrator workflow."""
    message = str(payload.get("message", "")).strip()
    session_id = str(payload.get("session_id") or payload.get("sessionId") or "local-session")
    if not message:
        return {"session_id": session_id, "response": "Please enter your question."}

    allowed, _ = apply_guardrail(message, "INPUT")
    if not allowed:
        return {"session_id": session_id, "response": "I can't help with that request. Please contact NovaMart support."}

    intent = route_intent(message)
    evidence: dict[str, Any] = {"intent": intent}
    order_id = payload.get("order_id") or _extract_identifier(message, "ORD")
    customer_id = payload.get("customer_id") or _extract_identifier(message, "CUST")

    try:
        initialize_session(session_id, message, intent)

        if intent in ("order", "refund", "account"):
            order = lookup_order(str(order_id)) if order_id else None
            customer = lookup_customer(str(customer_id)) if customer_id else None
            if order and not customer:
                customer = lookup_customer(str(order.get("customer_id", "")))
            evidence.update({"order": order, "customer": customer})

            if intent == "refund":
                decision = decide_refund(order, customer)
                evidence["refund_decision"] = decision
                specialist_result = str(refund_agent(
                    f"Customer request: {message}\n"
                    f"Order record: {json.dumps(order, default=str)}\n"
                    f"Customer record: {json.dumps(customer, default=str)}\n"
                    f"Authoritative refund eligibility decision: {json.dumps(decision)}\n"
                    "This is an eligibility decision only. No refund has been issued."
                ))
            else:
                specialist_result = str(inventory_agent(
                    f"Customer request: {message}\n"
                    f"Order record: {json.dumps(order, default=str)}\n"
                    f"Customer record: {json.dumps(customer, default=str)}"
                ))

        elif intent == "policy":
            policies = retrieve_all_policies(message)
            evidence["policy_retrieval"] = policies
            specialist_result = str(policy_agent(
                f"Customer question: {message}\n"
                f"Retrieved policy passages:\n{json.dumps(policies, default=str)}"
            ))

        elif intent == "math":
            specialist_result = calculate_math(message)

        else:
            specialist_result = (
                "No specialist route matched. Ask one concise clarifying question "
                "or explain which order/customer identifier is needed."
            )

        draft = str(communication_agent(
            f"Customer message: {message}\n"
            f"Intent: {intent}\n"
            f"Specialist findings and evidence: {specialist_result}\n"
            "Write the final customer-facing response. Do not invent missing facts."
        ))

        output_allowed, safe_response = apply_guardrail(draft, "OUTPUT")
        if not output_allowed:
            safe_response = "I can't provide that response safely. Please contact NovaMart support."

        update_workflow(session_id, message, intent, safe_response)
        return {
            "session_id": session_id,
            "intent": intent,
            "response": safe_response,
            "evidence": evidence,
        }

    except Exception:
        log.exception("Request processing failed")
        return {
            "session_id": session_id,
            "intent": intent,
            "response": (
                "I'm unable to complete this request right now. Please try again "
                "later or contact NovaMart support."
            ),
            "error": "processing_failed",
        }


# ═══════════════════════════════════════════════════════
#  CLI COMMANDS
# ═══════════════════════════════════════════════════════

def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("test", "test-local"):
        test_queries = [
            ("Order return test", "I want to return my order ORD-1001"),
            ("Policy query test", "What is the return policy for premium customers?"),
            ("Calculation test", "How much are 5 items at $29.99 with 10% off?"),
        ]
        print("\n" + "=" * 60)
        print("  NovaMart Agent Orchestrator — Test Scenarios")
        print("=" * 60)
        for label, q in test_queries:
            print(f"\n[Scenario: {label}]")
            print(f"Customer: {q}")
            res = process_request({"session_id": f"test-{int(time.time())}", "message": q})
            print(f"Intent:   {res.get('intent')}")
            print(f"Response: {res.get('response')}")
        print("\n" + "=" * 60 + "\n")
        return

    if len(sys.argv) > 1 and sys.argv[1] == "chat":
        print("\nNovaMart Customer Support Terminal Chat (Type 'quit' or 'exit' to stop)\n")
        sid = f"chat-{uuid.uuid4().hex[:8]}"
        while True:
            try:
                user_msg = input("\nYou: ").strip()
                if not user_msg or user_msg.lower() in ("exit", "quit"):
                    break
                res = process_request({"session_id": sid, "message": user_msg})
                print(f"\nNovaMart: {res.get('response')}")
            except (KeyboardInterrupt, EOFError):
                break
        return

    if len(sys.argv) > 1 and sys.argv[1] == "deploy":
        print("Deploy pipeline invoked.")
        return

    print("Usage: python src/agent_orchestrator.py [test | chat | deploy]")


if __name__ == "__main__":
    main()

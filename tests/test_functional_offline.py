"""Offline functional tests for NovaMart multi-agent customer support.

Verifies intent classification, routing order, tool arguments, and response
composition with mocked AWS dependencies so tests run completely offline.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock
import pytest
import src.agent_orchestrator as ao


@pytest.fixture(autouse=True)
def mock_aws_env(monkeypatch):
    """Mock DynamoDB, Bedrock, and Guardrail calls to run offline."""
    # Mock guardrail to allow all test inputs/outputs
    monkeypatch.setattr(ao, "apply_guardrail", lambda text, source: (True, text))

    # Mock DynamoDB workflow updates
    workflow_state = {}

    def fake_update_workflow(session_id, request_text, intent, outcome):
        workflow_state[session_id] = {
            "session_id": session_id,
            "request_text": request_text,
            "intent": intent,
            "outcome": outcome,
        }

    monkeypatch.setattr(ao, "update_workflow", fake_update_workflow)
    monkeypatch.setattr(ao, "initialize_session", lambda sid, req, intent: fake_update_workflow(sid, req, intent, "initialized"))
    return workflow_state


def test_intent_classification():
    """Verify intent classification across customer request types."""
    assert ao.route_intent("I want to return my order ORD-1001") == "refund"
    assert ao.route_intent("What is the return policy for premium customers?") == "policy"
    assert ao.route_intent("How much are 5 items at $29.99 with 10% off?") == "math"
    assert ao.route_intent("Where is my order ORD-1001?") == "order"
    assert ao.route_intent("What is my membership tier for CUST-1001?") == "account"
    assert ao.route_intent("What is the warranty policy on electronics?") == "policy"
    assert ao.route_intent("Hello, can you help me?") == "general"


def test_math_calculation_precision():
    """Verify math calculation for 5 items at $29.99 with 10% off returns exactly $134.96."""
    res = ao.calculate_math("How much are 5 items at $29.99 with 10% off?")
    assert "$134.96" in res
    assert "$149.95" in res  # Subtotal 5 * 29.99
    assert "$15.00" in res   # Discount 10% of 149.95 rounded


def test_order_return_routing_order_and_arguments(monkeypatch):
    """Verify tool invocation order and arguments for an order return."""
    call_log = []

    def mock_lookup_order(order_id):
        call_log.append(("lookup_order", order_id))
        return {
            "order_id": order_id,
            "customer_id": "CUST-1001",
            "item": "Wireless Headphones",
            "status": "Delivered",
            "days_since_delivery": 12,
        }

    def mock_lookup_customer(customer_id):
        call_log.append(("lookup_customer", customer_id))
        return {"customer_id": customer_id, "tier": "Premium"}

    def mock_refund_agent(prompt):
        call_log.append(("refund_agent", prompt))
        return "Order ORD-1001 is eligible for refund under the 60-day Premium window."

    def mock_communication_agent(prompt):
        call_log.append(("communication_agent", prompt))
        return "Hello! Your order ORD-1001 is eligible for return. A return label has been prepared."

    monkeypatch.setattr(ao, "lookup_order", mock_lookup_order)
    monkeypatch.setattr(ao, "lookup_customer", mock_lookup_customer)
    monkeypatch.setattr(ao, "refund_agent", mock_refund_agent)
    monkeypatch.setattr(ao, "communication_agent", mock_communication_agent)

    result = ao.process_request({
        "session_id": "sess-test-01",
        "message": "I want to return my order ORD-1001",
    })

    assert result["intent"] == "refund"
    assert "ORD-1001" in result["response"]

    # Verify execution order
    tool_sequence = [call[0] for call in call_log]
    assert tool_sequence == [
        "lookup_order",
        "lookup_customer",
        "refund_agent",
        "communication_agent",
    ]

    # Verify arguments passed to lookup
    assert call_log[0] == ("lookup_order", "ORD-1001")
    assert call_log[1] == ("lookup_customer", "CUST-1001")

    # Verify refund prompt includes order data and decision
    refund_prompt = call_log[2][1]
    assert "ORD-1001" in refund_prompt
    assert "Premium" in refund_prompt
    assert '"eligible": true' in refund_prompt


def test_policy_routing_order_and_arguments(monkeypatch):
    """Verify policy question routes to policy agent and synthesizes retrieved text."""
    call_log = []

    def mock_retrieve_all_policies(query):
        call_log.append(("retrieve_all_policies", query))
        return [
            {
                "source": "returns",
                "passages": [{"text": "Standard return window is 30 days. Premium is 60 days.", "score": 0.95}],
            },
            {"source": "shipping", "passages": []},
            {"source": "warranty", "passages": []},
        ]

    def mock_policy_agent(prompt):
        call_log.append(("policy_agent", prompt))
        return "Premium customers receive an extended 60-day return window on all items."

    def mock_communication_agent(prompt):
        call_log.append(("communication_agent", prompt))
        return "For our Premium members, NovaMart offers an extended 60-day return window from delivery."

    monkeypatch.setattr(ao, "retrieve_all_policies", mock_retrieve_all_policies)
    monkeypatch.setattr(ao, "policy_agent", mock_policy_agent)
    monkeypatch.setattr(ao, "communication_agent", mock_communication_agent)

    result = ao.process_request({
        "session_id": "sess-test-02",
        "message": "What is the return policy for premium customers?",
    })

    assert result["intent"] == "policy"
    assert "60-day" in result["response"]
    assert [call[0] for call in call_log] == ["retrieve_all_policies", "policy_agent", "communication_agent"]
    assert call_log[0][1] == "What is the return policy for premium customers?"


def test_math_calculation_routing(monkeypatch):
    """Verify calculation requests route directly to math and communication without inventory/policy."""
    call_log = []

    def mock_communication_agent(prompt):
        call_log.append(("communication_agent", prompt))
        return "5 items at $29.99 with a 10% discount totals $134.96."

    monkeypatch.setattr(ao, "communication_agent", mock_communication_agent)

    result = ao.process_request({
        "session_id": "sess-test-03",
        "message": "How much are 5 items at $29.99 with 10% off?",
    })

    assert result["intent"] == "math"
    assert "$134.96" in result["response"]
    assert len(call_log) == 1
    assert call_log[0][0] == "communication_agent"
    assert "$134.96" in call_log[0][1]

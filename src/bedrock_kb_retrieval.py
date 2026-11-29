"""Reusable Amazon Bedrock Knowledge Bases retrieval helpers."""
from __future__ import annotations

import logging
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

import config
from strands import tool

log = logging.getLogger(__name__)

_client = boto3.client(
    "bedrock-agent-runtime",
    region_name=config.AWS_REGION,
)


def format_kb_results(results: Any) -> str:
    """Format Knowledge Base results into a readable string for agent context.

    Accepts either a list (new return format from retrieve_from_knowledge_base)
    or a legacy dict with a 'results' key.
    """
    if not results:
        return "No relevant policy documents found."
    # New format: list of passage dicts with 'text' and 'source'
    if isinstance(results, list):
        passages = results
    elif isinstance(results, dict):
        passages = results.get("results", [])
    else:
        return str(results)

    formatted = []
    for i, r in enumerate(passages, 1):
        if isinstance(r, dict):
            # Skip error sentinels
            if r.get("source") == "error":
                return f"Retrieval failed: {r.get('text', 'unknown error')}"
            score = r.get("score")
            score_str = f" | Score: {score:.3f}" if isinstance(score, (int, float)) else ""
            text = r.get("text", "")
            src = r.get("source") or (r.get("location", {}).get("s3Location", {}).get("uri", "unknown"))
            formatted.append(f"[Passage {i}{score_str}]\n{text}\nSource: {src}")
        else:
            formatted.append(str(r))
    return "\n\n".join(formatted) if formatted else "No relevant policy documents found."


def retrieve_from_knowledge_base(
    knowledge_base_id: str,
    query: str,
    number_of_results: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve policy passages from a configured Bedrock Knowledge Base.

    Returns a list of passage dicts (each with 'text' and 'source' keys)
    so callers and the Udacity test harness can iterate directly:
        results = retrieve_from_knowledge_base(kb_id, query)
        ok = bool(results) and results[0].get('source') != 'error'

    Returns a single-item error list when the KB is not configured or
    retrieval fails so the caller can still inspect results[0].
    """
    if not knowledge_base_id or not knowledge_base_id.strip():
        return [{"text": "knowledge_base_not_configured", "source": "error"}]

    if not query or not query.strip():
        return [{"text": "query_required", "source": "error"}]

    count = max(1, min(int(number_of_results), 10))

    try:
        response = _client.retrieve(
            knowledgeBaseId=knowledge_base_id.strip(),
            retrievalQuery={"text": query.strip()},
            retrievalConfiguration={
                "vectorSearchConfiguration": {
                    "numberOfResults": count,
                }
            },
        )

        results = []
        for item in response.get("retrievalResults", []):
            content = item.get("content", {})
            location = item.get("location", {})
            metadata = item.get("metadata", {})
            source_uri = (
                location.get("s3Location", {}).get("uri", "")
                or location.get("type", "unknown")
            )

            results.append({
                "text": content.get("text", ""),
                "source": source_uri,
                "score": item.get("score"),
                "location": location,
                "metadata": metadata,
            })

        if not results:
            results = [{"text": "no_results_returned", "source": "error"}]

        return results

    except (ClientError, BotoCoreError, ValueError) as exc:
        error_code = "retrieval_failed"
        if isinstance(exc, ClientError):
            error_code = exc.response.get("Error", {}).get(
                "Code", error_code
            )
        log.warning("Knowledge Base retrieval failed: %s", error_code)
        return [{"text": error_code, "source": "error"}]


def retrieve_all_policy_knowledge_bases(query: str) -> list[dict[str, Any]]:
    """Retrieve from the configured returns, shipping, and warranty KBs."""
    knowledge_bases = [
        ("returns", config.RETURNS_KB_ID),
        ("shipping", config.SHIPPING_KB_ID),
        ("warranty", config.WARRANTY_KB_ID),
    ]

    output = []
    for label, kb_id in knowledge_bases:
        passages = retrieve_from_knowledge_base(kb_id, query)
        output.append({
            "policy_type": label,
            "passages": passages,
            "ok": bool(passages) and passages[0].get("source") != "error",
        })
    return output


@tool
def retrieve_returns_policy(query: str) -> dict[str, Any]:
    """Search NovaMart's returns and refunds policy knowledge base."""
    return retrieve_from_knowledge_base(config.RETURNS_KB_ID, query)


@tool
def retrieve_shipping_policy(query: str) -> dict[str, Any]:
    """Search NovaMart's shipping policy knowledge base."""
    return retrieve_from_knowledge_base(config.SHIPPING_KB_ID, query)


@tool
def retrieve_warranty_policy(query: str) -> dict[str, Any]:
    """Search NovaMart's warranty policy knowledge base."""
    return retrieve_from_knowledge_base(config.WARRANTY_KB_ID, query)

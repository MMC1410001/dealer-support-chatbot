"""Output node for final response formatting.

Prepares the final response with combined confidence scoring.
"""

import logging
from datetime import datetime

from src.agent.state import AgentState

logger = logging.getLogger(__name__)


def output_node(state: AgentState) -> dict:
    """Prepare final response for the user.

    This node:
    - Calculates combined confidence score
    - Formats final response
    - Handles escalation (I don't know) responses
    - Adds metadata for observability

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    retrieval_confidence = state.get("retrieval_confidence", 0.0)
    llm_confidence = state.get("llm_confidence", 0.0)
    generated_response = state.get("generated_response", "")
    should_escalate = state.get("should_escalate", False)
    citations = state.get("citations", [])

    # Update pipeline log
    log_entries = [
        "-" * 40,
        "NODE: OUTPUT",
        "-" * 40,
    ]

    # Calculate combined confidence
    # Weight: 40% retrieval, 60% LLM (LLM can compensate for lower retrieval)
    combined_confidence = (retrieval_confidence * 0.4) + (llm_confidence * 0.6)

    # Prepare final response
    if should_escalate:
        final_response = (
            "I don't have enough information to answer this question confidently. "
            "Please try:\n"
            "- Rephrasing your question\n"
            "- Asking about a specific Acme Paints product\n"
            "- Contacting Acme Paints support for assistance"
        )
        combined_confidence = 0.0
        log_entries.extend([
            "Mode: ESCALATION",
            "Reason: Low confidence after retries",
        ])
    else:
        final_response = generated_response
        log_entries.extend([
            "Mode: NORMAL RESPONSE",
            f"Retrieval Confidence: {retrieval_confidence:.2%}",
            f"LLM Confidence: {llm_confidence:.2%}",
            f"Combined Confidence: {combined_confidence:.2%}",
        ])

    log_entries.extend([
        f"Response Length: {len(final_response)} chars",
        f"Citations: {len(citations)}",
        "",
        "=" * 60,
        "PIPELINE COMPLETE",
        "=" * 60,
        f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ])

    # Compile metadata
    metadata = {
        "query_type": state.get("query_type", "unknown"),
        "detected_product": state.get("detected_product"),
        "retrieval_strategy": state.get("retrieval_strategy", "hybrid"),
        "retry_count": state.get("retry_count", 0),
        "citations_valid": state.get("citations_valid", True),
        "escalated": should_escalate,
        "chunks_used": len(state.get("retrieved_chunks", [])),
    }

    logger.info(
        "Output prepared: confidence=%.2f, escalated=%s, citations=%d",
        combined_confidence,
        should_escalate,
        len(citations),
    )

    return {
        "final_response": final_response,
        "final_confidence": combined_confidence,
        "current_node": "output",
        "pipeline_log": state.get("pipeline_log", []) + log_entries,
        "metadata": metadata,
    }


def escalate_node(state: AgentState) -> dict:
    """Handle escalation when confidence is too low.

    This is called when retrieval confidence is below threshold
    after all retries have been exhausted.

    Args:
        state: Current agent state.

    Returns:
        Updated state fields with escalation response.
    """
    log_entries = [
        "-" * 40,
        "NODE: ESCALATE",
        "-" * 40,
        "Reason: Confidence below threshold after all retries",
        f"Final Retrieval Confidence: {state.get('retrieval_confidence', 0):.2%}",
        "",
    ]

    return {
        "should_escalate": True,
        "current_node": "escalate",
        "pipeline_log": state.get("pipeline_log", []) + log_entries,
    }

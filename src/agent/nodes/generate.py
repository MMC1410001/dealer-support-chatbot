"""Generation node for LLM response.

Uses existing LLMService to generate grounded responses with citations.
"""

import logging

from src.agent.state import AgentState
from src.config.settings import settings
from typing import Optional

from src.generation.llm_service import LLMService
from src.retrieval.hybrid_search import SearchResult

logger = logging.getLogger(__name__)

# Singleton LLM instance
_llm_instance: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    """Get or create singleton LLMService instance."""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LLMService()
    return _llm_instance


def _chunks_to_search_results(chunks: list[dict]) -> list[SearchResult]:
    """Convert chunk dicts back to SearchResult objects for LLM service."""
    return [
        SearchResult(
            chunk_id=c["chunk_id"],
            text=c["text"],
            score=c["score"],
            product_name=c["product_name"],
            document_type=c["document_type"],
            page_number=c["page_number"],
            access_level=c["access_level"],
            product_family=c.get("product_family", "unknown"),
            version=c.get("version", "1.0"),
        )
        for c in chunks
    ]


def generate_node(state: AgentState) -> dict:
    """Generate LLM response from retrieved context.

    This node:
    - Formats context from retrieved chunks
    - Generates response using Gemini Pro
    - Extracts citations
    - Handles low confidence gracefully
    - Uses conversation history for follow-up context

    Args:
        state: Current agent state.

    Returns:
        Updated state fields.
    """
    query = state["query"]
    chunks = state.get("retrieved_chunks", [])
    retrieval_confidence = state.get("retrieval_confidence", 0.0)
    detected_product = state.get("detected_product")
    query_type = state.get("query_type", "general")
    conversation_history = state.get("conversation_history", [])
    comparison_products = state.get("comparison_products") or []

    logger.info(
        "Generate node: query_type=%s, comparison_products=%s",
        query_type, comparison_products
    )

    # Update pipeline log
    log_entries = [
        "-" * 40,
        "NODE: GENERATE",
        "-" * 40,
        f"Query: {query}",
        f"Context Chunks: {len(chunks)}",
        f"Retrieval Confidence: {retrieval_confidence:.2%}",
    ]

    # Check if we should skip generation (no context or low confidence)
    if not chunks:
        log_entries.extend([
            "WARNING: No context chunks available",
            "Generating fallback response",
            "",
        ])

        return {
            "generated_response": (
                "I don't have any relevant information in my knowledge base "
                "to answer your question. Please try rephrasing or ask about "
                "a specific Acme Paints product."
            ),
            "llm_confidence": 0.0,
            "citations": [],
            "should_escalate": True,
            "current_node": "generate",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }

    try:
        llm = get_llm_service()

        # Convert chunks to SearchResult objects
        search_results = _chunks_to_search_results(chunks)

        # Generate response with product context and conversation history
        response = llm.generate_response(
            query=query,
            context_chunks=search_results,
            retrieval_confidence=retrieval_confidence,
            detected_product=detected_product,
            query_type=query_type,
            conversation_history=conversation_history,
            comparison_products=comparison_products,
        )

        generated_text = response.get("response", "")
        llm_confidence = response.get("confidence", retrieval_confidence)
        citations = response.get("citations", [])

        # Extract token usage and cost from LLM response
        tokens = response.get("tokens", {})
        cost_usd = response.get("cost_usd", 0.0)
        llm_model = response.get("llm_model", settings.LLM_MODEL)
        llm_latency_ms = response.get("llm_latency_ms", 0)

        log_entries.extend([
            f"LLM Model: {llm_model}",
            f"Response Length: {len(generated_text)} chars",
            f"LLM Confidence: {llm_confidence:.2%}",
            f"Citations Generated: {len(citations)}",
            f"Tokens: {tokens.get('total', 0)} (prompt={tokens.get('prompt', 0)}, completion={tokens.get('completion', 0)})",
            f"Cost: ${cost_usd:.6f}",
            f"LLM Latency: {llm_latency_ms}ms",
            "",
            "Response Preview:",
            f"  {generated_text[:150]}...",
            "",
            "Status: SUCCESS",
            "",
        ])

        logger.info(
            "Generated response with %d citations, confidence %.2f, tokens=%d, cost=$%.6f",
            len(citations),
            llm_confidence,
            tokens.get("total", 0),
            cost_usd,
        )

        return {
            "generated_response": generated_text,
            "llm_confidence": llm_confidence,
            "citations": citations,
            "current_node": "generate",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
            # Token and cost tracking
            "tokens": tokens,
            "cost_usd": cost_usd,
            "llm_model": llm_model,
            "llm_latency_ms": llm_latency_ms,
        }

    except Exception as e:
        logger.error("Generation failed: %s", e)
        log_entries.extend([
            f"ERROR: {e}",
            "Generating fallback response",
            "",
        ])

        # Fallback: Create simple response from chunks
        llm = get_llm_service()
        fallback = llm.generate_fallback_response(_chunks_to_search_results(chunks))

        return {
            "generated_response": fallback.get("response", "LLM temporarily unavailable."),
            "llm_confidence": 0.3,
            "citations": fallback.get("citations", []),
            "current_node": "generate",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }

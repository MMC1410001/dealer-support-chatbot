"""Classification node for query intent detection with memory-aware coreference resolution.

Uses the HybridQueryClassifier (Rule + Semantic) for fast, accurate,
cost-efficient classification WITHOUT LLM calls.

Enhanced with:
- LLM-based query rewriting for follow-up questions (enterprise approach)
- Pattern-based coreference resolution as fallback
- Entity memory tracking for product context
- Comparison query detection with product history

Query Rewriting Strategy (based on LangChain/SELF-multi-RAG best practices):
1. Classifier detects intent and product (if any)
2. If no product detected but memory has context → call LLM query rewriter
3. LLM rewrites follow-up to standalone query with product context
4. Use rewritten query for retrieval
"""

import logging
from typing import Optional, List

from langchain_google_genai import ChatGoogleGenerativeAI

from src.agent.state import AgentState
from src.retrieval.hybrid_classifier import get_hybrid_classifier, QueryIntent, PRODUCT_FAMILIES
from src.agent.memory.coreference import CoreferenceResolver
from src.agent.memory.query_rewriter import get_query_rewriter
from src.config.settings import settings
from src.storage.models import ConversationMemory

logger = logging.getLogger(__name__)

# ===== Small-talk detection (greeting/thanks/goodbye/gibberish) =====
_greeting_llm: Optional[ChatGoogleGenerativeAI] = None

SMALLTALK_MAX_WORDS = 6
SMALLTALK_MAX_CHARS = 60

# If a query contains these, we skip small-talk detection and go through normal RAG.
def _get_greeting_llm() -> ChatGoogleGenerativeAI:
    """Get or create the greeting detector LLM (small, deterministic)."""
    global _greeting_llm
    if _greeting_llm is None:
        _greeting_llm = ChatGoogleGenerativeAI(
            model=settings.SMALLTALK_LLM_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.0,
            max_output_tokens=8,
        )
    return _greeting_llm


def _should_run_smalltalk_check(query_lower: str) -> bool:
    """Only run LLM check for short messages."""
    if len(query_lower) > SMALLTALK_MAX_CHARS:
        return False
    if len(query_lower.split()) > SMALLTALK_MAX_WORDS:
        return False
    return True


def _detect_smalltalk_intent(query: str) -> tuple[Optional[str], str]:
    """Detect greeting/thanks/goodbye/ack/gibberish using LLM only.

    Returns (label, source). label is one of: greeting, thanks, goodbye, ack, gibberish.
    """
    query_lower = query.lower().strip()
    if not _should_run_smalltalk_check(query_lower):
        return None, ""

    if not settings.GOOGLE_API_KEY:
        return None, ""

    prompt = (
        "Classify the user message into exactly one label:\n"
        "greeting, thanks, goodbye, ack, gibberish, none.\n\n"
        "Rules:\n"
        "- If the message contains any product question or request for info, return none.\n"
        "- If it is just a greeting or small talk (including elongated forms like \"hii\", \"heyy\", \"hieeeee\", \"hellooo\"), return greeting.\n"
        "- If it is an acknowledgement like \"ok\", \"okay\", \"okey\", \"sure\", \"cool\", return ack.\n"
        "- If it is thanking, return thanks.\n"
        "- If it is a goodbye, return goodbye.\n"
        "- If it is random characters or meaningless text, return gibberish.\n\n"
        "Output format:\n"
        "- Return ONLY one lowercase label from the list.\n"
        "- No punctuation, no extra words.\n\n"
        "Examples:\n"
        "User: \"hi\" -> greeting\n"
        "User: \"hii\" -> greeting\n"
        "User: \"heyy\" -> greeting\n"
        "User: \"hello there\" -> greeting\n"
        "User: \"ok\" -> ack\n"
        "User: \"thanks\" -> thanks\n"
        "User: \"bye\" -> goodbye\n"
        "User: \"asdkj123\" -> gibberish\n\n"
        f"User message: \"{query}\"\n"
        "Label:"
    )

    try:
        llm = _get_greeting_llm()
        response = llm.invoke(prompt)
        label = (response.content or "").strip().lower()
        # Normalize common punctuation or trailing text (e.g., "greeting.")
        if label:
            label = label.split()[0]
            label = label.strip(" .,!?:;\"'")
        if label in {"greeting", "thanks", "goodbye", "ack", "gibberish"}:
            return label, "llm"
        if label == "none":
            return None, "llm"
        return None, "llm"
    except Exception as e:
        logger.warning("Small-talk LLM detection failed: %s", e)
        return None, ""

    return None, ""

def _convert_products_to_families(product_names: List[str]) -> List[str]:
    """Convert product names to their family names.

    Args:
        product_names: List of product names (e.g., ["Style Power Bright", "Calista Ever Clear"])

    Returns:
        List of unique family names in TITLE CASE (e.g., ["Style", "Calista"])
        to match Qdrant's product_family field format.
    """
    families = []
    for product in product_names:
        product_lower = product.lower()
        for family, products in PRODUCT_FAMILIES.items():
            if any(p in product_lower or product_lower in p for p in products):
                # Convert to title case to match Qdrant's format
                family_title = family.title()
                if family_title not in families:
                    families.append(family_title)
                break
        else:
            # If no exact match found, try to extract family from the start of product name
            # e.g., "Style Power Bright" -> "Style"
            for family in PRODUCT_FAMILIES.keys():
                if product_lower.startswith(family):
                    family_title = family.title()
                    if family_title not in families:
                        families.append(family_title)
                    break
    return families

# Singleton coreference resolver
_resolver: Optional[CoreferenceResolver] = None


def get_resolver() -> CoreferenceResolver:
    """Get or create singleton CoreferenceResolver instance."""
    global _resolver
    if _resolver is None:
        _resolver = CoreferenceResolver()
    return _resolver


def classify_node(state: AgentState) -> dict:
    """Classify the query intent using Hybrid Classifier with memory-aware coreference resolution.

    This node:
    1. Classifies query type (pricing, warranty, pis, brochure, comparison, general)
    2. Detects product name and family
    3. Resolves coreferences using conversation memory (e.g., "its warranty" -> "Calista warranty")
    4. Updates entity memory with new product context

    NO LLM CALLS - uses fast rule-based + semantic router for cost efficiency.

    Args:
        state: Current agent state with query and optional conversation_memory.

    Returns:
        Updated state fields including resolved query and updated memory.
    """
    query = state["query"]
    memory_dict = state.get("conversation_memory")

    # Update pipeline log
    log_entries = [
        "-" * 40,
        "NODE: CLASSIFY (with Memory)",
        "-" * 40,
        f"Input Query: {query}",
    ]

    try:
        # Step 0: Check for confirmation responses (yes/no/ok) with memory context
        # These should continue the previous conversation context, not be treated as out-of-scope
        query_lower = query.lower().strip().rstrip("!?.,")
        is_confirmation = query_lower in {"yes", "no", "ok", "sure", "yeah", "yep", "nope", "correct", "right"}

        if is_confirmation and memory_dict:
            # User is responding to a clarifying question - use memory context
            memory = ConversationMemory.from_dict(memory_dict)
            if memory.current_product or memory.comparison_set:
                # Expand the confirmation to include context
                if memory.comparison_set:
                    # User confirmed a comparison request
                    expanded_query = f"Compare {' and '.join(memory.comparison_set)}"
                    log_entries.append(f"Confirmation detected: '{query}' -> '{expanded_query}'")
                    query = expanded_query
                elif memory.current_product:
                    # User confirmed about current product
                    if memory.last_intent:
                        expanded_query = f"{memory.last_intent} for {memory.current_product}"
                    else:
                        expanded_query = f"Tell me about {memory.current_product}"
                    log_entries.append(f"Confirmation detected: '{query}' -> '{expanded_query}'")
                    query = expanded_query
                logger.info("Expanded confirmation '%s' to '%s' using memory context", state["query"], query)

        # Step 1: Small-talk detection (greeting/thanks/goodbye/gibberish)
        # Skip small-talk routing for confirmation replies so they keep context.
        if not is_confirmation:
            smalltalk_label, smalltalk_source = _detect_smalltalk_intent(query)
            if smalltalk_label:
                log_entries.extend([
                    f"Small-talk detected: {smalltalk_label} (source={smalltalk_source})",
                ])
                return {
                    "query_type": "greeting",
                    "query_intent": smalltalk_label,
                    "classification_confidence": 1.0,
                    "classification_reasoning": f"Small-talk: {smalltalk_label}",
                    "classification_method": smalltalk_source or "rule",
                    "resolved_query": query,
                    "detected_product": None,
                    "detected_product_family": None,
                    "comparison_products": [],
                    "is_comparison_query": False,
                    "current_node": "classify",
                    "pipeline_log": state.get("pipeline_log", []) + log_entries,
                }

        # Step 2: Use HybridQueryClassifier (Rule + Semantic, NO LLM)
        classifier = get_hybrid_classifier()
        result = classifier.classify(query)

        # Map QueryIntent to query_type string for compatibility
        intent_to_type = {
            QueryIntent.PRICING: "pricing",
            QueryIntent.WARRANTY: "warranty",
            QueryIntent.PIS: "product_specific",  # PIS = Product Info Sheet
            QueryIntent.BROCHURE: "brand_overview",  # Brochure = brand overview
            QueryIntent.COMPARISON: "product_comparison",
            QueryIntent.COMPETITOR: "competitor_comparison",
            QueryIntent.GENERAL: "general",
        }

        query_type = intent_to_type.get(result.intent, "general")
        detected_product = result.product_name
        product_family = result.product_family
        confidence = result.confidence
        reasoning = result.reasoning
        method = result.source  # "rule", "semantic", or "fallback"

        log_entries.extend([
            f"Classifier Result:",
            f"  Query Type: {query_type}",
            f"  Intent: {result.intent.value}",
            f"  Product Detected: {detected_product or 'None'}",
            f"  Product Family: {product_family or 'None'}",
            f"  Method: {method.upper()} (no LLM cost)",
        ])

        # Step 2: Load conversation memory
        memory = None
        if memory_dict:
            try:
                memory = ConversationMemory.from_dict(memory_dict)
                log_entries.append(f"Memory Loaded: current={memory.current_product}, history={memory.product_history}")
            except Exception as e:
                logger.warning("Failed to load memory: %s", e)
                log_entries.append(f"Memory Load Failed: {e}")

        # Step 3: LLM-based query rewriting (enterprise approach)
        # Only called when: no product detected + memory has context
        resolved_query = query
        resolution_method = None
        is_comparison = False
        comparison_products = []
        rewrite_cost = 0.0
        rewrite_latency = 0

        query_rewriter = get_query_rewriter()

        # Check if LLM rewriting is needed
        if query_rewriter.should_rewrite(query, detected_product, memory):
            log_entries.append(f"\nLLM Query Rewriting Triggered:")
            log_entries.append(f"  Reason: No product detected, but memory has context")

            # Get conversation history for richer context (if available)
            conversation_history = state.get("conversation_history", [])

            # Call LLM to rewrite the query
            rewrite_result = query_rewriter.rewrite(query, memory, conversation_history)

            if rewrite_result.was_rewritten:
                resolved_query = rewrite_result.rewritten_query
                detected_product = rewrite_result.detected_product
                resolution_method = "llm_rewrite"
                rewrite_cost = rewrite_result.cost_usd
                rewrite_latency = rewrite_result.latency_ms

                log_entries.extend([
                    f"  Original: '{query}'",
                    f"  Rewritten: '{resolved_query}'",
                    f"  Detected Product: {detected_product}",
                    f"  Reason: {rewrite_result.rewrite_reason}",
                    f"  Cost: ${rewrite_cost:.6f}",
                    f"  Latency: {rewrite_latency}ms",
                ])

                logger.info(
                    "LLM query rewrite: '%s' -> '%s' (product=%s, cost=$%.6f, latency=%dms)",
                    query[:40],
                    resolved_query[:40],
                    detected_product,
                    rewrite_cost,
                    rewrite_latency,
                )
            else:
                log_entries.append(f"  Result: No rewrite needed - {rewrite_result.rewrite_reason}")

        # Step 4: Pattern-based coreference resolution (fallback/supplement)
        resolver = get_resolver()
        resolved = resolver.resolve(query, detected_product, memory)

        # Only apply pattern-based resolution if LLM didn't already resolve it
        if resolution_method != "llm_rewrite" and resolved.resolved_product and resolved.resolved_product != detected_product:
            # Memory resolved the product reference via pattern matching
            detected_product = resolved.resolved_product
            resolved_query = resolved.resolved_query
            resolution_method = resolved.resolution_method
            log_entries.extend([
                f"",
                f"Pattern-based Coreference Resolution:",
                f"  Method: {resolution_method}",
                f"  Resolved Product: {detected_product}",
                f"  Resolved Query: {resolved_query}",
            ])
            logger.info(
                "Pattern coreference resolved: '%s' -> product=%s via %s",
                query[:30],
                detected_product,
                resolution_method,
            )

        if resolved.is_comparison:
            is_comparison = True
            comparison_products = resolved.comparison_products
            log_entries.append(f"  Comparison Products: {comparison_products}")

        # Step 5: Update memory with new context
        updated_memory_dict = memory_dict
        if memory:
            memory.update_product_context(
                product=detected_product,
                product_family=product_family,
                intent=result.intent.value,
                query_type=query_type,
            )
            # If there's an incomplete comparison_set (1 product) and user provided a new product,
            # add it to complete the comparison
            if (detected_product and
                memory.comparison_set and
                len(memory.comparison_set) == 1 and
                detected_product not in memory.comparison_set):
                memory.comparison_set.append(detected_product)
                logger.info(
                    "Completed comparison_set: %s", memory.comparison_set
                )
            if is_comparison and comparison_products:
                memory.set_comparison_set(comparison_products)
            updated_memory_dict = memory.to_dict()
            log_entries.append(f"Memory Updated: current={memory.current_product}")
        elif detected_product:
            # No memory yet - create new one
            memory = ConversationMemory(session_id=state.get("session_id", ""))
            memory.update_product_context(
                product=detected_product,
                product_family=product_family,
                intent=result.intent.value,
                query_type=query_type,
            )
            # Also set comparison_set if this is a comparison query
            if is_comparison and comparison_products:
                memory.set_comparison_set(comparison_products)
            updated_memory_dict = memory.to_dict()
            log_entries.append(f"Memory Created: current={detected_product}")

        log_entries.extend([
            f"",
            f"Confidence: {confidence:.2%}",
            f"Reasoning: {reasoning}",
            "Status: SUCCESS",
            "",
        ])

        logger.info(
            "Classified query: type=%s, product=%s, confidence=%.2f, method=%s, resolved=%s",
            query_type,
            detected_product,
            confidence,
            method,
            resolution_method or "none",
        )

        # Determine comparison_families for filtering
        # Priority: classifier result > convert from comparison_products
        final_comparison_families = result.comparison_families
        if not final_comparison_families and comparison_products:
            # Convert product names to family names for proper filtering
            final_comparison_families = _convert_products_to_families(comparison_products)
            if final_comparison_families:
                logger.info(
                    "Converted comparison_products %s to families %s",
                    comparison_products, final_comparison_families
                )

        return {
            # Classification results
            "query_type": query_type,
            "query_intent": result.intent.value,
            "detected_product": detected_product,
            "detected_product_family": product_family,
            "comparison_families": final_comparison_families,
            "classification_confidence": confidence,
            "classification_reasoning": reasoning,
            "classification_method": method,
            # Coreference/Query rewriting results
            "resolved_query": resolved_query if resolved_query != query else None,
            "resolution_method": resolution_method,
            "is_comparison_query": is_comparison,
            "comparison_products": comparison_products if comparison_products else None,
            # LLM rewrite analytics
            "rewrite_cost_usd": rewrite_cost if rewrite_cost > 0 else None,
            "rewrite_latency_ms": rewrite_latency if rewrite_latency > 0 else None,
            # Updated memory
            "conversation_memory": updated_memory_dict,
            # Pipeline metadata
            "current_node": "classify",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }

    except Exception as e:
        logger.error("Classification failed: %s", e)
        log_entries.extend([
            f"ERROR: {e}",
            "Falling back to general query type",
            "",
        ])

        return {
            "query_type": "general",
            "query_intent": "general",
            "detected_product": None,
            "detected_product_family": None,
            "classification_confidence": 0.5,
            "classification_reasoning": f"Classification failed: {e}",
            "classification_method": "error_fallback",
            "resolved_query": None,
            "resolution_method": None,
            "is_comparison_query": False,
            "comparison_products": None,
            "current_node": "classify",
            "pipeline_log": state.get("pipeline_log", []) + log_entries,
        }

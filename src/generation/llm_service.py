"""LLM service for generating responses using Google Gemini.

Handles response generation with retry logic and graceful degradation.
"""

import json
import logging
import re
import time
from typing import Optional, Dict, Any

from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.config.settings import settings
from src.config.exceptions import GenerationError, GeminiAPIError, LowConfidenceError
from src.retrieval.semantic_search import SearchResult

# Gemini pricing (per token) as of Jan 2025
# gemini-2.0-flash: $0.075 per 1M input, $0.30 per 1M output
GEMINI_PRICING = {
    "gemini-2.0-flash": {"input": 0.000000075, "output": 0.0000003},
    "gemini-1.5-pro": {"input": 0.00000125, "output": 0.000005},
    "gemini-1.5-flash": {"input": 0.000000075, "output": 0.0000003},
}

logger = logging.getLogger(__name__)


# System prompt for grounding
SYSTEM_PROMPT = """You are a helpful assistant for Acme Paints paints and coatings.
Your role is to answer questions about Acme Paints products based on the provided context.

IMPORTANT GUIDELINES:
1. Use information from the provided context to answer questions
2. If the context contains ANY relevant information, extract and present it helpfully
3. Do NOT make up product names, specifications, or prices not in the context
4. If asked about pricing, only provide if explicitly in the context
5. Be helpful and provide as much relevant detail as you can from the context
6. If the context has partial information, share what IS available rather than refusing
7. ONLY say "I don't have information" if the context truly has NOTHING relevant
8. Do not include source citations, bracketed references, or any "Sources:" section in the answer text
9. Use bullet points for lists and multi-item responses
10. Keep formatting clean: one-sentence intro, then bullets for lists

MARKDOWN STYLE (for Streamlit rendering):
- Use clear headings for sections when helpful (e.g., "### Acme Paints", "### Competitors")
- Separate sections with blank lines
- Prefer short paragraphs (1-2 sentences max)
- Use bullet points for features, benefits, and differentiators
- Keep bullets concise (phrase-length, not long sentences)
- Use bold for product names when introducing them
- Only use tables if they are small and readable (<= 3-4 columns)

HANDLING GENERAL vs SPECIFIC QUESTIONS:
- If the user asks a GENERAL question (e.g., "What is the warranty period?") without mentioning a specific product:
  * Acknowledge that warranty periods VARY by product
  * Provide a summary table or list of warranty periods for different products
  * Mention that specific products have different coverage
  * Ask the user which product they're interested in for details

- If the user asks about a SPECIFIC product (e.g., "Warranty for Calista Ever Clear"):
  * Provide detailed warranty information for that specific product only

Context will be provided in the format:
---
Source: [Product Name] - [Document Type], Page [X]
[Content]
---
"""


class LLMService:
    """Service for generating LLM responses."""

    def __init__(self, model: str = settings.LLM_MODEL):
        """Initialize LLM service.

        Args:
            model: Gemini model name.
        """
        self.model_name = model
        self.llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.3,  # Low-moderate temperature for clean but natural responses
            max_output_tokens=1500,  # Allow longer responses when needed
        )
        logger.info("Initialized LLM service with model: %s", model)

    @retry(
        stop=stop_after_attempt(settings.MAX_RETRIES),
        wait=wait_exponential(
            multiplier=2,
            min=settings.RETRY_MIN_WAIT,
            max=settings.RETRY_MAX_WAIT,
        ),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def generate_response(
        self,
        query: str,
        context_chunks: list[SearchResult],
        retrieval_confidence: float,
        detected_product: Optional[str] = None,
        query_type: str = "general",
        conversation_history: Optional[list[dict]] = None,
        comparison_products: Optional[list[str]] = None,
    ) -> dict:
        """Generate a response using retrieved context.

        Args:
            query: User's question.
            context_chunks: Retrieved chunks with metadata.
            retrieval_confidence: Confidence score from retrieval.
            detected_product: Product name if detected in query (None for general questions).
            query_type: Type of query (warranty, product_specific, brand_overview, etc.).
            conversation_history: List of previous messages for context memory.

        Returns:
            Dictionary with response, confidence, and citations.

        Raises:
            GenerationError: If generation fails.
            LowConfidenceError: If confidence is below threshold.
        """
        if not context_chunks:
            return {
                "response": "I don't have any relevant information in my knowledge base to answer your question.",
                "confidence": 0.0,
                "citations": [],
                "retrieval_confidence": retrieval_confidence,
            }

        # Build context from chunks
        context = self._format_context(context_chunks)

        # Format conversation history for context memory
        history_context = self._format_conversation_history(conversation_history)

        # Format comparison products context if available
        comparison_context = ""
        effective_query_type = query_type  # May be overridden for incomplete comparisons

        # De-duplicate comparison products (case-insensitive) to avoid double-counting
        if comparison_products:
            deduped = []
            seen = set()
            for p in comparison_products:
                key = p.strip().lower()
                if key and key not in seen:
                    seen.add(key)
                    deduped.append(p)
            comparison_products = deduped

        logger.info(
            "LLM comparison check: comparison_products=%s, query_type=%s",
            comparison_products, query_type
        )

        # Only apply comparison context for product_comparison (not competitor comparisons)
        if query_type == "product_comparison" and comparison_products and len(comparison_products) >= 2:
            comparison_context = f"""
COMPARISON CONTEXT:
The user wants to compare these specific products: {', '.join(comparison_products)}
Focus your response on comparing these exact products. Do NOT compare different products.
"""
            logger.info("Using COMPARISON CONTEXT with %d products", len(comparison_products))
        elif query_type == "product_comparison" and (not comparison_products or len(comparison_products) < 2):
            # User wants to compare but we don't have enough products - ask for clarification
            # Override query_type to prevent JSON comparison format instructions
            effective_query_type = "general"  # Don't use comparison format
            if comparison_products and len(comparison_products) == 1:
                comparison_context = f"""
IMPORTANT - INCOMPLETE COMPARISON REQUEST:
The user wants to compare products but only mentioned: {comparison_products[0]}
The user said "it" or "this" but there is no previous product in the conversation to reference.

Your response MUST be:
"I'd be happy to compare {comparison_products[0]} with another product. Which product would you like me to compare it with?"

Do NOT generate a comparison table. Do NOT guess what product the user meant by "it".
Just ask for clarification as shown above.
"""
            else:
                comparison_context = """
IMPORTANT - INCOMPLETE COMPARISON REQUEST:
The user wants to compare products but didn't specify which products to compare.

Your response MUST be:
"I'd be happy to help you compare products. Which two products would you like me to compare?"

Do NOT generate a comparison table. Do NOT guess which products the user wants to compare.
Just ask for clarification as shown above.
"""
            logger.info("Using INCOMPLETE COMPARISON context - asking for clarification")

        # Build query-specific instructions (use effective_query_type to skip comparison format for incomplete comparisons)
        specific_instructions = self._get_query_instructions(
            effective_query_type, detected_product, context_chunks
        )

        # Build prompt
        prompt = f"""{SYSTEM_PROMPT}
{history_context}{comparison_context}
Context from Knowledge Base:
{context}

Current Question: {query}

{specific_instructions}

Instructions: Answer the current question using the knowledge base context. If this is a follow-up question, use the conversation history to understand what was discussed. Extract all relevant information and present it clearly."""

        try:
            # Track LLM generation time
            llm_start_time = time.time()

            # Generate response
            response = self.llm.invoke(prompt)
            response_text = response.content
            response_text = self._strip_inline_citations(response_text)

            llm_latency_ms = int((time.time() - llm_start_time) * 1000)

            # Extract token usage from response
            # LangChain stores usage in response.usage_metadata (not response_metadata)
            response_metadata = getattr(response, 'response_metadata', {})
            usage_metadata = getattr(response, 'usage_metadata', None)

            if usage_metadata:
                # LangChain format: input_tokens, output_tokens, total_tokens
                prompt_tokens = usage_metadata.get('input_tokens', 0)
                completion_tokens = usage_metadata.get('output_tokens', 0)
                total_tokens = usage_metadata.get('total_tokens', prompt_tokens + completion_tokens)
            else:
                # Fallback to old format if available
                prompt_tokens = 0
                completion_tokens = 0
                total_tokens = 0

            # Calculate cost based on model pricing
            pricing = GEMINI_PRICING.get(self.model_name, GEMINI_PRICING["gemini-2.0-flash"])
            cost_usd = (prompt_tokens * pricing["input"]) + (completion_tokens * pricing["output"])

            # Log response details for debugging truncation issues
            logger.info(
                "LLM raw response: length=%d chars, finish_reason=%s, tokens=%d (prompt=%d, completion=%d), cost=$%.6f, latency=%dms",
                len(response_text) if response_text else 0,
                response_metadata.get('finish_reason', 'unknown'),
                total_tokens,
                prompt_tokens,
                completion_tokens,
                cost_usd,
                llm_latency_ms,
            )

            # For comparison queries, try to parse JSON and format as table
            # Use effective_query_type to skip for incomplete comparisons
            if effective_query_type == "product_comparison":
                table_response = self._parse_comparison_json(response_text)
                if table_response:
                    response_text = table_response
                    logger.info("Successfully parsed comparison JSON to table")
                else:
                    logger.warning("Falling back to raw response for comparison")

            # Extract citations from response
            citations = self._extract_citations(context_chunks, response_text)

            # Calculate combined confidence
            # For MVP, use retrieval confidence as primary indicator
            combined_confidence = retrieval_confidence

            # Format response based on confidence
            formatted_response = self._format_response(
                response_text, combined_confidence
            )

            result = {
                "response": formatted_response,
                "confidence": combined_confidence,
                "citations": citations,
                "retrieval_confidence": retrieval_confidence,
                "raw_response": response_text,
                # Token and cost tracking
                "tokens": {
                    "prompt": prompt_tokens,
                    "completion": completion_tokens,
                    "total": total_tokens,
                },
                "cost_usd": cost_usd,
                "llm_model": self.model_name,
                "llm_latency_ms": llm_latency_ms,
            }

            logger.info(
                "Generated response: confidence=%.2f, citations=%d, tokens=%d, cost=$%.6f",
                combined_confidence,
                len(citations),
                total_tokens,
                cost_usd,
            )

            return result

        except Exception as e:
            logger.error("LLM generation failed: %s", e)
            raise GenerationError(f"Failed to generate response: {e}")

    def _get_query_instructions(
        self,
        query_type: str,
        detected_product: Optional[str],
        context_chunks: list[SearchResult],
    ) -> str:
        """Get query-specific instructions for the LLM.

        Args:
            query_type: Type of query (warranty, product_specific, etc.).
            detected_product: Product name if mentioned in query.
            context_chunks: Retrieved chunks to analyze.

        Returns:
            Additional instruction string for the prompt.
        """
        # For general warranty questions (no specific product mentioned)
        if query_type == "warranty" and not detected_product:
            # Get unique products from context
            products = list(set(c.product_name for c in context_chunks))
            return f"""Note: This is a general warranty question. Context has info for: {', '.join(products[:3])}.
Summarize warranty periods across all products shown. Use a simple list format."""

        # For product-specific warranty questions
        elif query_type == "warranty" and detected_product:
            return f"""This is a warranty question specifically about: {detected_product}
Provide detailed warranty information for this product only."""

        # For brand overview questions
        elif query_type == "brand_overview":
            return """This is a brand overview question.
Provide a comprehensive summary of all products/families mentioned in the context."""

        # For comparison questions - request JSON for structured output
        elif query_type == "product_comparison":
            return """Return ONLY a valid JSON object comparing the products. Use this exact structure:
{
  "comparison": [
    {"feature": "Type", "product1": "value", "product2": "value"},
    {"feature": "Key Benefit", "product1": "value", "product2": "value"},
    {"feature": "Warranty", "product1": "value", "product2": "value"},
    {"feature": "Best For", "product1": "value", "product2": "value"}
  ],
  "product1_name": "First product name",
  "product2_name": "Second product name",
  "recommendation": "One sentence recommendation"
}
IMPORTANT: Return ONLY the JSON. No markdown, no explanation, no other text."""

        elif query_type == "competitor_comparison":
            return """This is a competitor comparison question. Use ONLY flipbook context.
Write a clean, user-friendly answer in Markdown for Streamlit:
- Short intro sentence
- Use section headings if it improves readability
- Use bullet points for differentiators/features
- Bold product names when introducing them
- Keep bullets concise

Rules:
- Do NOT guess competitor names or features.
- Do NOT mention sources, citations, or page numbers.
- If the context includes multiple competitor products, include all of them.
- Keep tone factual and neutral (no disparaging language)."""

        # Default - no special instructions
        return ""

    def _parse_comparison_json(self, response_text: str) -> Optional[str]:
        """Parse JSON comparison response and format as markdown table.

        Args:
            response_text: Raw LLM response (expected to be JSON).

        Returns:
            Formatted markdown table, or None if parsing fails.
        """
        try:
            # Try to extract JSON from response (handle cases with extra text)
            json_match = re.search(r'\{[\s\S]*\}', response_text)
            if not json_match:
                logger.warning("No JSON found in comparison response")
                return None

            json_str = json_match.group()
            data = json.loads(json_str)

            # Extract product names
            p1_name = data.get("product1_name", "Product 1")
            p2_name = data.get("product2_name", "Product 2")

            # Build markdown table
            lines = [
                f"| Feature | {p1_name} | {p2_name} |",
                "|---------|-----------|-----------|",
            ]

            for row in data.get("comparison", []):
                feature = row.get("feature", "")
                val1 = row.get("product1", "-")
                val2 = row.get("product2", "-")
                lines.append(f"| {feature} | {val1} | {val2} |")

            # Add recommendation
            recommendation = data.get("recommendation", "")
            if recommendation:
                lines.append("")
                lines.append(f"**Recommendation:** {recommendation}")

            return "\n".join(lines)

        except json.JSONDecodeError as e:
            logger.warning("Failed to parse comparison JSON: %s", e)
            return None
        except Exception as e:
            logger.warning("Error formatting comparison table: %s", e)
            return None

    def _format_context(self, chunks: list[SearchResult]) -> str:
        """Format chunks as context for the LLM.

        Args:
            chunks: List of search results.

        Returns:
            Formatted context string.
        """
        context_parts = []
        for chunk in chunks:
            source = f"Source: {chunk.product_name} - {chunk.document_type.upper()}, Page {chunk.page_number}"
            context_parts.append(f"---\n{source}\n{chunk.text}\n---")

        return "\n\n".join(context_parts)

    def _format_conversation_history(
        self, history: Optional[list[dict]]
    ) -> str:
        """Format conversation history for LLM context.

        Formats the last few exchanges to provide context for follow-up questions.

        Args:
            history: List of message dicts with 'role' and 'content'.

        Returns:
            Formatted history string or empty string if no history.
        """
        if not history:
            return ""

        # Take last 6 messages (3 exchanges)
        recent = history[-6:]

        parts = ["\n=== Recent Conversation (for context) ==="]
        for turn in recent:
            role = turn.get("role", "unknown")
            content = turn.get("content", "")
            # Truncate long messages to save tokens
            if len(content) > 300:
                content = content[:300] + "..."

            role_label = "User" if role == "user" else "Assistant"

            # Include product context if available
            if turn.get("detected_product"):
                parts.append(f"{role_label} (about {turn['detected_product']}): {content}")
            else:
                parts.append(f"{role_label}: {content}")

        parts.append("=== End of History ===\n")

        return "\n".join(parts)

    def _extract_citations(
        self, chunks: list[SearchResult], response: str
    ) -> list[str]:
        """Extract citations from response text.

        Args:
            chunks: Original context chunks.
            response: Generated response text.

        Returns:
            List of citation strings.
        """
        # For MVP, return all sources as citations
        # A more sophisticated version would parse the response for actual citations
        citations = []
        seen = set()

        for chunk in chunks:
            citation = chunk.to_citation()
            if citation not in seen:
                citations.append(citation)
                seen.add(citation)

        return citations

    @staticmethod
    def _strip_inline_citations(text: str) -> str:
        """Remove inline citation markers and trailing source sections from LLM output."""
        if not text:
            return text

        # Remove bracketed citations like: [Product - DOC, Page 1]
        cleaned = re.sub(r"\s*\[[^\]]+ - [^\]]+, Page \d+\]\s*", " ", text)

        # Drop any trailing "Sources"/"Citations"/"References" section
        lines = cleaned.splitlines()
        kept_lines: list[str] = []
        for line in lines:
            if re.match(r"^\s*(sources|source|citations|references)\s*:?\s*$", line, re.IGNORECASE):
                break
            kept_lines.append(line)
        cleaned = "\n".join(kept_lines).strip()

        # Normalize whitespace and punctuation after removals
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
        cleaned = re.sub(r"\s+,", ",", cleaned)

        return cleaned.strip()

    def _format_response(self, response: str, confidence: float) -> str:
        """Format response based on confidence level.

        Args:
            response: Raw response text.
            confidence: Confidence score.

        Returns:
            Formatted response with appropriate disclaimers.
        """
        # Round to avoid floating-point precision issues (0.5999 vs 0.60)
        confidence_rounded = round(confidence, 2)

        if confidence_rounded >= settings.COMBINED_CONFIDENCE_HIGH:
            # High confidence - return as-is
            return response
        elif confidence_rounded >= settings.COMBINED_CONFIDENCE_LOW:
            # Medium confidence - add disclaimer
            return f"Based on available information (confidence: {confidence_rounded:.0%}):\n\n{response}"
        else:
            # Low confidence - refuse to answer
            return "I don't have enough information to answer this question confidently. Could you please rephrase or ask about a specific Acme Paints product?"

    def generate_fallback_response(
        self, chunks: list[SearchResult]
    ) -> dict:
        """Generate fallback response when LLM is unavailable.

        Shows retrieved chunks directly without LLM processing.

        Args:
            chunks: Retrieved context chunks.

        Returns:
            Fallback response dictionary.
        """
        if not chunks:
            return {
                "response": "I'm having trouble connecting to the AI service and couldn't find relevant documents.",
                "confidence": 0.0,
                "citations": [],
                "is_fallback": True,
            }

        # Format chunks as response
        parts = ["AI response temporarily unavailable. Here are relevant documents:\n"]

        for i, chunk in enumerate(chunks, 1):
            citation = chunk.to_citation()
            preview = chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
            parts.append(f"\n**{i}. {citation}**\n{preview}")

        return {
            "response": "\n".join(parts),
            "confidence": 0.5,
            "citations": [chunk.to_citation() for chunk in chunks],
            "is_fallback": True,
        }


# Singleton instance for LLM service (avoids re-initializing on every call)
_llm_instance: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    """Get or create singleton LLMService instance.

    This avoids re-initializing the LLM client on every generation call.
    """
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LLMService()
    return _llm_instance

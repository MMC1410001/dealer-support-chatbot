"""LLM-based Query Classification for RAG.

Uses Gemini to classify query intent for better confidence scoring
and retrieval optimization.
"""

import logging
from dataclasses import dataclass
from typing import Optional
from enum import Enum

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.config.settings import settings

logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Classification of query types."""
    BRAND_OVERVIEW = "brand_overview"  # Questions about Acme Paints brands, company, portfolio
    PRODUCT_SPECIFIC = "product_specific"  # Questions about a specific product
    PRODUCT_COMPARISON = "product_comparison"  # Comparing products
    WARRANTY = "warranty"  # Warranty-related questions
    TECHNICAL = "technical"  # Technical specs, application, coverage
    GENERAL = "general"  # General questions


@dataclass
class QueryClassification:
    """Result of LLM query classification."""
    query_type: QueryType
    product_name: Optional[str]
    confidence: float
    reasoning: str


CLASSIFICATION_PROMPT = """You are a query classifier for Acme Paints Paints, an Indian paint company.

Classify the user's query into one of these categories:
1. brand_overview - Questions about Acme Paints brands (One, Calista, Style, Allwood, Alldry, Prime), company overview, product portfolio, what products they offer
2. product_specific - Questions about a specific product's features, benefits, description
3. product_comparison - Comparing two or more products
4. warranty - Questions about warranty, guarantee, claims, coverage period
5. technical - Technical specifications, application method, coverage area, drying time
6. general - Other general questions

Also extract the product name if mentioned (e.g., "Style Power Bright", "Calista Neo Star").

Respond in this exact format:
QUERY_TYPE: <type>
PRODUCT_NAME: <name or NONE>
CONFIDENCE: <0.0-1.0>
REASONING: <brief explanation>

User Query: {query}"""


class QueryClassifier:
    """LLM-based query classifier using Gemini."""

    def __init__(self, model_name: str = None):
        """Initialize the query classifier.

        Args:
            model_name: Gemini model to use. Defaults to flash for speed.
        """
        self.model_name = model_name or "gemini-2.0-flash"
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.0,  # Deterministic for classification
            max_tokens=200,
        )
        logger.info("Initialized QueryClassifier with model: %s", self.model_name)

    def classify(self, query: str) -> QueryClassification:
        """Classify a user query using LLM.

        Args:
            query: User's search query.

        Returns:
            QueryClassification with type, product name, and confidence.
        """
        try:
            messages = [
                SystemMessage(content="You are a precise query classifier. Respond only in the specified format."),
                HumanMessage(content=CLASSIFICATION_PROMPT.format(query=query)),
            ]

            response = self.llm.invoke(messages)
            response_text = response.content.strip()

            # Parse the response
            return self._parse_response(response_text, query)

        except Exception as e:
            logger.warning("Query classification failed: %s, defaulting to GENERAL", e)
            return QueryClassification(
                query_type=QueryType.GENERAL,
                product_name=None,
                confidence=0.5,
                reasoning=f"Classification failed: {e}",
            )

    def _parse_response(self, response_text: str, original_query: str) -> QueryClassification:
        """Parse the LLM response into a QueryClassification."""
        lines = response_text.strip().split("\n")

        query_type = QueryType.GENERAL
        product_name = None
        confidence = 0.7
        reasoning = "Parsed from LLM response"

        for line in lines:
            line = line.strip()
            if line.startswith("QUERY_TYPE:"):
                type_str = line.split(":", 1)[1].strip().lower()
                try:
                    query_type = QueryType(type_str)
                except ValueError:
                    # Try mapping common variations
                    type_map = {
                        "brand": QueryType.BRAND_OVERVIEW,
                        "overview": QueryType.BRAND_OVERVIEW,
                        "product": QueryType.PRODUCT_SPECIFIC,
                        "specific": QueryType.PRODUCT_SPECIFIC,
                        "compare": QueryType.PRODUCT_COMPARISON,
                        "comparison": QueryType.PRODUCT_COMPARISON,
                        "tech": QueryType.TECHNICAL,
                        "specs": QueryType.TECHNICAL,
                    }
                    query_type = type_map.get(type_str, QueryType.GENERAL)

            elif line.startswith("PRODUCT_NAME:"):
                name = line.split(":", 1)[1].strip()
                if name.upper() != "NONE" and name:
                    product_name = name

            elif line.startswith("CONFIDENCE:"):
                try:
                    confidence = float(line.split(":", 1)[1].strip())
                except ValueError:
                    confidence = 0.7

            elif line.startswith("REASONING:"):
                reasoning = line.split(":", 1)[1].strip()

        logger.info(
            "Query classified: type=%s, product=%s, confidence=%.2f",
            query_type.value, product_name, confidence
        )

        return QueryClassification(
            query_type=query_type,
            product_name=product_name,
            confidence=confidence,
            reasoning=reasoning,
        )


# Singleton instance
_classifier_instance: Optional[QueryClassifier] = None


def get_query_classifier() -> QueryClassifier:
    """Get or create the singleton QueryClassifier instance."""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = QueryClassifier()
    return _classifier_instance

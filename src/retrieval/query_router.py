"""Query Intent Classification and Routing for RAG.

Industry-standard approach: Classify query intent FIRST, then apply
metadata filters to retrieve only relevant document types.

This is more effective than post-retrieval reranking because it
prevents irrelevant documents from entering the results in the first place.

References:
- https://api.example.com/routing-in-rag-driven-applications-a685460a7220/
- https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_adaptive_rag/
- https://api.example.com/blog/leveraging-metadata-in-rag-customization
"""

import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional, List

logger = logging.getLogger(__name__)


class DocumentIntent(Enum):
    """Classification of query intent to document type."""

    PIS = "pis"  # Product Information Sheet - features, specs, how-to
    WARRANTY = "warranty"  # Warranty documents - coverage, claims, guarantee
    BROCHURE = "brochure"  # Brand overview, product range, families
    PRICING = "pricing"  # Pricing documents - price, cost, MRP, dealer price
    GENERAL = "general"  # General queries - could be any document type


@dataclass
class QueryClassification:
    """Result of query intent classification."""

    intent: DocumentIntent
    product_name: Optional[str]
    confidence: float
    reasoning: str


class QueryRouter:
    """Classify query intent and route to appropriate document types.

    Uses rule-based classification (fast, deterministic) for common patterns.
    This is the industry-standard approach for domain-specific RAG systems
    where document types are well-defined.
    """

    # Patterns that indicate PIS (Product Information Sheet) intent
    PIS_PATTERNS = [
        r'\bfeatures?\b',
        r'\bspecifications?\b',
        r'\bspecs?\b',
        r'\bcoverage\s*(area|sq\.?m|rate)?\b',
        r'\bdrying\s*time\b',
        r'\bhow\s+to\s+(use|apply)\b',
        r'\bapplication\b',
        r'\bdilution\b',
        r'\bcolou?rs?\b',
        r'\bshades?\b',
        r'\bbenefits?\b',
        r'\bproperties\b',
        r'\bcharacteristics\b',
        r'\btechnical\b',
        r'\bproduct\s+information\b',
        r'\bproduct\s+details\b',
        r'\brecoating\b',
        r'\bthinning\b',
        r'\bsurface\s+preparation\b',
        r'\bfinish\b',
    ]

    # Patterns that indicate WARRANTY intent
    WARRANTY_PATTERNS = [
        r'\bwarranty\b',
        r'\bguarantee\b',
        r'\bclaim\b',
        r'\bwarranty\s+cover',  # "warranty coverage" or "warranty covers"
        r'\bwhat\s+does\s+.*\s+cover\b',  # "what does warranty cover"
        r'\byears?\s+(warranty|guarantee)\b',
        r'\bterms\s+and\s+conditions\b',
        r'\bvalidity\b',
        r'\bperiod\b(?=.*warranty)',
    ]

    # Patterns that indicate BROCHURE intent (brand overview, product range)
    BROCHURE_PATTERNS = [
        r'\bwhat\s+products?\b',  # "what products does acme paints have"
        r'\bproduct\s+(range|families|lineup|portfolio|categories)\b',
        r'\bbrand\s+(overview|families|range)\b',
        r'\b(different|various|all)\s+products?\b',
        r'\bacme\s+acme\s+(has|have|offer|make|sell)\b',
        r'\blist\s+(of\s+)?products?\b',
        r'\btell\s+me\s+about\s+acme\s+acme\b',
        r'\bwhat\s+(is|are)\s+acme\s+acme\b',
        r'\boverview\b',
        r'\bproduct\s+line\b',
    ]

    # Patterns that indicate PRICING intent (price, cost, MRP)
    PRICING_PATTERNS = [
        r'\bprice\b',
        r'\bpricing\b',
        r'\bcost\b',
        r'\bmrp\b',
        r'\bdealer\s+price\b',
        r'\bhow\s+much\b',
        r'\b₹\b',
        r'\brupees?\b',
        r'\brate\s+list\b',
        r'\bprice\s+list\b',
        r'\bwhat\s+(is|does)\s+.*\s+cost\b',
        r'\bwhat\'?s?\s+the\s+price\b',
        r'\bexpensive\b',
        r'\bcheap(er)?\b',
        r'\baffordable\b',
    ]

    # Known product names for extraction
    KNOWN_PRODUCTS = [
        "one pure elegance soft",
        "style color smart shine",
        "style power bright shine",
        "calista neo star shine",
        "allwood melamine ultra clear",
        "allwood italian pu clear gloss",
        "allwood italian pu clear matt",
        "allwood italian pu white gloss",
        "allwood italian pu white matt",
        "style color fresh",
        "style color smart",
        "style power bright",
        "style power fit",
        "style cover max",
        "one pure elegance",
        "one pure legend",
        "one true life",
        "one true vision",
        "calista ever clear matt",
        "calista ever clear",
        "calista ever wash",
        "calista neo star",
        "calista perfect choice",
        "calista sparkle",
        "allwood melamine",
        "allwood softtouch",
        "allwood pu interior",
        "allwood wood filler",
        "alldry wall",
    ]

    def __init__(self):
        """Initialize the query router."""
        # Compile regex patterns for efficiency
        self._pis_patterns = [re.compile(p, re.IGNORECASE) for p in self.PIS_PATTERNS]
        self._warranty_patterns = [re.compile(p, re.IGNORECASE) for p in self.WARRANTY_PATTERNS]
        self._brochure_patterns = [re.compile(p, re.IGNORECASE) for p in self.BROCHURE_PATTERNS]
        self._pricing_patterns = [re.compile(p, re.IGNORECASE) for p in self.PRICING_PATTERNS]

        logger.info("Initialized QueryRouter with %d PIS, %d WARRANTY, %d BROCHURE, %d PRICING patterns",
                    len(self._pis_patterns), len(self._warranty_patterns),
                    len(self._brochure_patterns), len(self._pricing_patterns))

    def _extract_product_name(self, query: str) -> Optional[str]:
        """Extract product name from query.

        Args:
            query: User's search query.

        Returns:
            Extracted product name or None.
        """
        query_lower = query.lower()

        # Check for known products (ordered by length - longer first)
        for product in sorted(self.KNOWN_PRODUCTS, key=len, reverse=True):
            if product in query_lower:
                return product

        return None

    def _count_pattern_matches(self, query: str, patterns: List[re.Pattern]) -> int:
        """Count how many patterns match the query."""
        return sum(1 for p in patterns if p.search(query))

    def classify(self, query: str) -> QueryClassification:
        """Classify query intent to determine document type filter.

        Args:
            query: User's search query.

        Returns:
            QueryClassification with intent, product name, and confidence.
        """
        query_lower = query.lower()

        # Extract product name if mentioned
        product_name = self._extract_product_name(query)

        # Count pattern matches
        pis_matches = self._count_pattern_matches(query_lower, self._pis_patterns)
        warranty_matches = self._count_pattern_matches(query_lower, self._warranty_patterns)
        brochure_matches = self._count_pattern_matches(query_lower, self._brochure_patterns)
        pricing_matches = self._count_pattern_matches(query_lower, self._pricing_patterns)

        # Determine intent based on pattern matching
        # Priority: PRICING > WARRANTY > BROCHURE > PIS > GENERAL
        # PRICING has highest priority since it's internal-only and very specific
        if pricing_matches > 0:
            # PRICING intent - price, cost, MRP queries
            intent = DocumentIntent.PRICING
            confidence = min(0.95, 0.7 + (pricing_matches * 0.1))
            reasoning = f"Matched {pricing_matches} pricing patterns"
        elif warranty_matches > 0 and warranty_matches >= pis_matches and warranty_matches >= brochure_matches:
            # WARRANTY intent - explicit warranty/guarantee keywords
            intent = DocumentIntent.WARRANTY
            confidence = min(0.95, 0.7 + (warranty_matches * 0.1))
            reasoning = f"Matched {warranty_matches} warranty patterns"
        elif brochure_matches > 0 and brochure_matches >= pis_matches:
            # BROCHURE intent - brand overview, product range queries
            intent = DocumentIntent.BROCHURE
            confidence = min(0.95, 0.7 + (brochure_matches * 0.1))
            reasoning = f"Matched {brochure_matches} brochure/brand patterns"
        elif pis_matches > 0:
            # PIS intent - features, specs, how-to, etc.
            intent = DocumentIntent.PIS
            confidence = min(0.95, 0.7 + (pis_matches * 0.1))
            reasoning = f"Matched {pis_matches} PIS patterns"
        else:
            # GENERAL intent - default to PIS for product queries
            # Most product queries want information, not warranty details
            if product_name:
                intent = DocumentIntent.PIS
                confidence = 0.6
                reasoning = "Product mentioned but no clear intent, defaulting to PIS"
            else:
                intent = DocumentIntent.GENERAL
                confidence = 0.5
                reasoning = "No clear intent patterns matched"

        classification = QueryClassification(
            intent=intent,
            product_name=product_name,
            confidence=confidence,
            reasoning=reasoning,
        )

        logger.info(
            "Query classified: intent=%s, product=%s, confidence=%.2f, reasoning='%s'",
            intent.value,
            product_name,
            confidence,
            reasoning,
        )

        return classification


# Singleton instance
_router_instance: Optional[QueryRouter] = None


def get_query_router() -> QueryRouter:
    """Get or create the singleton QueryRouter instance."""
    global _router_instance
    if _router_instance is None:
        _router_instance = QueryRouter()
    return _router_instance

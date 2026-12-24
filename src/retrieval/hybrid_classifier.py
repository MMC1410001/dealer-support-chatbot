"""Hybrid Query Classifier combining Rule-Based and Semantic Router approaches.

This module implements a multi-stage classification pipeline:
1. Out-of-scope detection: Reject non-Acme Paints queries (~1ms)
2. Rule-based: Fast pattern matching for high-confidence queries (~1ms)
3. Semantic Router: Embedding similarity for ambiguous queries (~10ms)
4. Smart fallback: Heuristic-based defaults

No LLM fallback - designed for speed and cost efficiency.

Industry best practices from:
- Aurelio Labs Semantic Router (https://github.com/aurelio-labs/semantic-router)
- LangGraph Adaptive RAG
- REIC (RAG-Enhanced Intent Classification)
"""

import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional, List, Tuple
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)


class QueryIntent(Enum):
    """Query intent categories mapped to document types."""
    PRICING = "pricing"      # DPL, MRP, cost queries → pricing, training docs
    WARRANTY = "warranty"    # Warranty, guarantee, claim → warranty docs
    PIS = "pis"              # Features, specs, how-to → pis docs
    BROCHURE = "brochure"    # Brand overview, product list → brochure docs
    COMPARISON = "comparison"  # Compare products → brochure + pis docs
    COMPETITOR = "competitor"  # Compare with competitors → flipbook docs
    GENERAL = "general"      # Fallback → all docs


@dataclass
class ClassificationResult:
    """Result of query classification."""
    intent: QueryIntent
    confidence: float
    product_name: Optional[str]
    product_family: Optional[str]
    reasoning: str
    source: str  # "rule" or "semantic" or "fallback"
    # For comparison queries - list of all families to filter by
    comparison_families: Optional[List[str]] = None


# =============================================================================
# PRODUCT CATALOG (extracted from Qdrant database analysis)
# =============================================================================

# Product families with their products (lowercase for matching)
PRODUCT_FAMILIES = {
    "calista": [
        "calista ever clear", "calista ever clear matt", "calista ever wash",
        "calista ever wash shine", "calista ever stay", "calista neo star",
        "calista neo star shine", "calista perfect choice", "calista perfect choice primer",
        "calista sparkle", "calista sparkle gloss", "calista sparkle satin",
        "calista pro white", "calista pro white primer",
    ],
    "style": [
        "style color smart", "style color smart shine", "style color fresh",
        "style power bright", "style power bright shine", "style power fit",
        "style cover max", "style cover max gloss", "style cover max ro primer",
        "style pro hide",
    ],
    "one": [
        "one true vision", "one true life", "one true flex",
        "one pure elegance", "one pure elegance matt", "one pure elegance soft",
        "one pure legend", "one dream effects", "one dream marble",
        "one dream duracoat", "one pro smooth",
    ],
    "allwood": [
        "allwood melamine", "allwood melamine ultra clear", "allwood softtouch",
        "allwood pu interior", "allwood pu exterior", "allwood italian pu",
        "allwood italian pu clear gloss", "allwood italian pu clear matt",
        "allwood wood filler", "allwood wood stain", "allwood nc sanding",
        "allwood excel one",
    ],
    "alldry": [
        "alldry wall", "alldry wall n roof", "alldry wall n roof 10",
        "alldry wall n roof 12", "alldry crack master", "alldry repair master",
        "alldry salt seal", "alldry total 2k", "alldry total 2k flex",
        "alldry wall fix",
    ],
    "prime": [
        "prime e10", "prime e30", "prime e50", "prime e70",
        "prime i10", "prime i30", "prime i50",
        "prime n10", "prime n52", "prime n53",
        "prime b30", "prime b70", "prime b90",
        "prime d20",
    ],
}

# Flatten for quick lookup (sorted by length - longer names first for accurate matching)
ALL_PRODUCTS = []
for family, products in PRODUCT_FAMILIES.items():
    ALL_PRODUCTS.extend(products)
ALL_PRODUCTS = sorted(ALL_PRODUCTS, key=len, reverse=True)

# All family names for quick lookup
ALL_FAMILIES = list(PRODUCT_FAMILIES.keys())

# =============================================================================
# OUT-OF-SCOPE DETECTION
# =============================================================================

# Keywords that indicate a paint/coating/Acme Paints related query
PAINT_DOMAIN_KEYWORDS = {
    # Brand keywords
    "acme", "acme", "acme paints",
    # Product families
    "calista", "style", "one", "allwood", "alldry", "prime",
    # Paint-related terms
    "paint", "paints", "painting", "painter",
    "coating", "coatings", "emulsion", "enamel", "primer", "primers",
    "finish", "finishes", "matt", "matte", "gloss", "satin", "sheen",
    "interior", "exterior", "wall", "walls", "ceiling",
    "waterproof", "waterproofing", "damp", "dampproof",
    "color", "colour", "colors", "colours", "shade", "shades", "tint",
    # Application terms
    "apply", "application", "coat", "coats", "recoat", "brush", "roller", "spray",
    "coverage", "spreading", "dilution", "thinning",
    "drying", "dry", "curing", "touch dry",
    # Technical terms
    "voc", "low voc", "anti-fungal", "anti-bacterial", "washable",
    "warranty", "guarantee", "years", "claim",
    "price", "cost", "mrp", "dpl", "dealer", "rate", "pricing",
    # Surface terms
    "surface", "substrate", "putty", "filler", "wood", "metal",
    # Common query patterns
    "product", "products", "range", "family", "series",
    # Question indicators (common in paint queries)
    "features", "benefits", "specifications", "specs",
    "compare", "comparison", "difference", "vs", "versus",
    "best", "recommend", "choose", "options", "available",
    "premium", "economy", "budget",
    # Help/choice keywords
    "help", "need", "looking", "want",
    # Competition/market terms (keep in-scope for competitor comparisons)
    "competition", "competitor", "competitors", "top players", "other brands",
}

# Patterns that definitively indicate OUT-OF-SCOPE queries
# Be conservative - only reject clearly unrelated queries
OUT_OF_SCOPE_PATTERNS = [
    # Weather/general knowledge
    r'\b(weather|temperature|forecast|rain(?!.*proof)|sunny|climate)\b',
    r'\bwho\s+(is|was|are)\s+(the\s+)?(ceo|founder|president|pm|minister)\b',
    r'\b(capital|population|currency)\s+of\b',
    # Tech/general
    r'\b(python|javascript|java(?!.*wood)|code|programming|software|app|website)\b',
    r'\b(phone|iphone|android|laptop|computer)\b',
    r'\b(google|facebook|amazon|apple|microsoft|tesla)\b(?!\s*(paint|color))',
    # Food/entertainment
    r'\b(recipe|cook(?!ing\s+time)|food|restaurant|movie|film|music|song)\b',
    # Travel/geography (not related to paint)
    r'\b(flight|hotel|travel|vacation|tourist)\b',
    # Math/science (not paint related)
    r'\b(calculate|equation|formula|solve)\b(?!.*coverage|.*dilution)',
    # Greetings/chitchat (strict patterns only)
    r'^(hi|hello|hey)[\s!?.]*$',
    r'^(how\s+are\s+you|what\'s\s+up|whats\s+up)[\s!?.]*$',
    r'^(thank\s*you|thanks|bye|goodbye)[\s!?.]*$',
    # Time/date questions
    r'\bwhat\s+time\s+is\s+it\b',
    r'\bwhat\s+is\s+the\s+date\b',
    # Play/book unrelated services
    r'\b(play\s+music|book\s+a\s+(cab|taxi|flight|hotel))\b',
    # Random gibberish (very short with no vowels or too random)
    r'^[bcdfghjklmnpqrstvwxyz]+$',  # Only consonants
    r'\bgibberish\b',  # Explicit gibberish mention
    r'\basdfgh\b',  # Random keyboard mash
    # Book a service (not product info)
    r'\bbook\s+a\s+(painter|contractor|service)\b',
    # Generic help without paint context
    r'^can\s+you\s+help\s+me[\s!?.]*$',
]

# Compile out-of-scope patterns
COMPILED_OUT_OF_SCOPE = [re.compile(p, re.IGNORECASE) for p in OUT_OF_SCOPE_PATTERNS]


# =============================================================================
# RULE-BASED CLASSIFICATION PATTERNS
# =============================================================================

# Patterns ordered by specificity (most specific first)
# Each pattern has: (regex_pattern, confidence_score)
RULE_PATTERNS = {
    # PRICING patterns (highest priority - restricted access)
    QueryIntent.PRICING: [
        (r'\b(dealer\s+)?price\s+(of|for)\b', 0.95),
        (r'\bdpl\b', 0.95),
        (r'\bdealer\s+price\b', 0.95),
        (r'\b(what|how\s+much)\s+(is|does|will)\s+.*(cost|price)\b', 0.90),
        (r'\bprice\s+list\b', 0.90),
        (r'\bmrp\b', 0.90),
        (r'\bhow\s+much\s+(does|is|for)\b', 0.85),
        (r'\bcost\s+of\b', 0.85),
        (r'\bpricing\b', 0.85),
        (r'\b₹\b', 0.80),
        (r'\brupees?\b', 0.80),
        (r'\brate\b(?=.*paint|.*product)', 0.75),
        # Additional pricing patterns (from evaluation failures)
        (r'\bprice\b', 0.80),  # Simple "price" mention
        (r'\bprise\b', 0.75),  # Common typo for "price"
        (r'\bcost\b(?=.*paint|.*product|.*liter|.*litre)', 0.80),
        (r'\bhow\s+much\b', 0.75),  # "how much" without explicit price/cost
        (r'\bper\s+(liter|litre|kg|can|bucket)\b', 0.75),
        (r'\b\d+\s*(liter|litre|l)\s+(price|cost|rate)\b', 0.85),
        (r'\bwholesale\b', 0.80),
        (r'\bretail\s+price\b', 0.85),
    ],

    # WARRANTY patterns (clear intent)
    QueryIntent.WARRANTY: [
        (r'\bwarranty\s+(period|duration|cover|terms|claim)\b', 0.95),
        (r'\b(what|how)\s+(does|is)\s+(the\s+)?warranty\b', 0.95),
        (r'\bclaim\s+warranty\b', 0.95),
        (r'\bhow\s+to\s+claim\b', 0.90),
        (r'\bclaim\s+process\b', 0.90),  # Added
        (r'\bwarranty\b', 0.85),
        (r'\bguarantee\b', 0.85),
        (r'\bwaranty\b', 0.80),  # Common typo
        (r'\bgarantee\b', 0.80),  # Common typo
        (r'\bgarentee\b', 0.80),  # Common typo
        (r'\b(peeling|flaking|chalking)\b(?=.*cover|.*warranty)', 0.80),
        (r'\breplacement\s+cost\b', 0.80),
        (r'\byears?\s+(of\s+)?(warranty|guarantee)\b', 0.85),
    ],

    # COMPETITOR patterns (flipbook comparisons)
    QueryIntent.COMPETITOR: [
        (r'\bcompetit(or|ion|ive|ors)\b', 0.95),
        (r'\bcompit\w*\b', 0.93),  # handle common typo: compititors/compititor
        (r'\bcompare\s+.*\bcompetition\b', 0.95),
        (r'\bcompare\s+.*\bcompetitor', 0.90),
        (r'\btop\s+\d+\s+players?\b', 0.90),
        (r'\btop\s+players?\b', 0.85),
        (r'\bother\s+brands?\b', 0.85),
        (r'\bcompeting\s+brands?\b', 0.85),
        (r'\bvs\s+competition\b', 0.85),
        (r'\bvs\s+competitors?\b', 0.85),
        (r'\bmarket\s+players?\b', 0.80),
    ],

    # COMPARISON patterns (including common typos)
    QueryIntent.COMPARISON: [
        (r'\bcompare\b', 0.95),
        (r'\bcomapre\b', 0.90),  # Common typo: swapped 'a' and 'p'
        (r'\bcompre\b', 0.90),   # Common typo: missing 'a'
        (r'\bcomare\b', 0.90),   # Common typo: missing 'p'
        (r'\bcompar\b', 0.90),   # Common typo: missing 'e'
        (r'\bvs\.?\b', 0.95),
        (r'\bversus\b', 0.95),
        (r'\bdifference\s+between\b', 0.95),
        (r'\bwhich\s+(one\s+)?(is\s+)?(better|best)\b', 0.90),
        (r'\b(better|best)\s+(than|between)\b', 0.85),
        (r'\bdifference\b(?=.*and|.*or)', 0.80),
    ],

    # PIS patterns (product information)
    QueryIntent.PIS: [
        (r'\bhow\s+to\s+(apply|use)\b', 0.95),
        (r'\bapplication\s+(method|process|steps)\b', 0.95),
        (r'\b(coverage|spreading)\s+(area|rate|capacity)\b', 0.95),
        (r'\bdrying\s+time\b', 0.95),
        (r'\bdilution\s+(ratio|rate)?\b', 0.95),
        (r'\bsurface\s+preparation\b', 0.90),
        (r'\brecoating\s+time\b', 0.90),
        (r'\bfeatures?\s+(of|for)\b', 0.90),
        (r'\bbenefits?\s+(of|for)\b', 0.90),
        (r'\bspecifications?\b', 0.90),
        (r'\bwhat\s+are\s+(the\s+)?features\b', 0.90),
        (r'\bcolou?rs?\s+(available|options?|range)\b', 0.85),
        (r'\bwhat\s+colou?rs?\b', 0.85),
        (r'\bavailable\s+colou?rs?\b', 0.85),
        (r'\bshades?\s+(available|options?|range|for)\b', 0.85),
        (r'\bshades?\s+for\b', 0.85),  # "shades for One True Vision"
        (r'\bavailable\s+shades?\b', 0.85),
        (r'\bfinish\s+type\b', 0.85),
        (r'\bwashab(le|ility)\b', 0.80),  # "is calista washable?"
        (r'\bis\s+\w+\s+washable\b', 0.85),  # "is X washable"
        (r'\bmatt\s+(vs|or|and)\s+gloss\b', 0.85),
        (r'\b(matt|matte|gloss|satin)\s+finish\b', 0.80),
        (r'\btechnical\b', 0.75),
        (r'\bvoc\s+(content|level)\b', 0.85),
        (r'\bvoc\b', 0.75),  # Just "VOC"
    ],

    # BROCHURE patterns (brand/product overview)
    QueryIntent.BROCHURE: [
        (r'\bwhat\s+products?\s+(does|do)\b', 0.95),
        (r'\bproduct\s+(range|families|lineup|portfolio|categories)\b', 0.95),
        (r'\blist\s+(of\s+)?products?\b', 0.95),
        (r'\bshow\s+(me\s+)?(all\s+)?products?\b', 0.90),
        (r'\b(tell|about)\s+(me\s+)?(about\s+)?(the\s+)?\w+\s+(family|range|products?)\b', 0.90),
        (r'\bproduct\s+famil(y|ies)\b', 0.90),
        (r'\bbrand\s+(overview|families|range)\b', 0.90),
        (r'\bcategor(y|ies)\b', 0.85),
        (r'\b(exterior|interior)\s+(paint\s+)?(options?|products?|range)\b', 0.85),
        (r'\bwhat\s+(is|are)\s+(acme|acme)\b', 0.85),
        (r'\bwashab(le|ility)\s+(paints?|products?)\s+available\b', 0.85),
        (r'\bwhat\s+\w+\s+paints?\s+available\b', 0.80),
        (r'\boverview\b', 0.80),
        (r'\bintroduc(e|tion)\b', 0.75),
    ],
}


# =============================================================================
# SEMANTIC ROUTER UTTERANCES
# Comprehensive examples for each intent to enable semantic matching
# =============================================================================

SEMANTIC_UTTERANCES = {
    QueryIntent.PRICING: [
        # Direct price questions
        "What is the dealer price of Calista Ever Clear?",
        "How much does Style Color Smart cost?",
        "What is the MRP of One Pure Elegance?",
        "Show me the price list",
        "DPL for interior paints",
        "Price of 20 liter pack",
        "What is the cost per liter?",
        "Pricing for premium emulsions",
        "Rate list for exterior paints",
        "How expensive is Calista Neo Star?",
        # Variations
        "dealer price for style power bright",
        "mrp of one true vision",
        "what does calista ever wash cost",
        "price of allwood melamine",
        "how much for 10 liter can",
        "cost of waterproofing paint",
        "dpl for economy range",
        "pricing details for prime e50",
        "what is the price",
        "show me prices",
        "paint prices",
        "cost list",
        "price for 4 liter",
        "price for 1 liter pack",
        "dealer rate",
        "wholesale price",
    ],

    QueryIntent.WARRANTY: [
        # Direct warranty questions
        "What is the warranty period for Acme Paints paints?",
        "What does the warranty cover?",
        "How to claim warranty?",
        "Warranty terms and conditions",
        "How many years guarantee?",
        "What is not covered under warranty?",
        # Variations
        "warranty for calista ever clear",
        "how long is the guarantee",
        "claim process for warranty",
        "warranty exclusions",
        "what happens if paint peels",
        "coverage for flaking",
        "replacement under warranty",
        "warranty document",
        "guarantee period for exterior paint",
        "warranty on one pure elegance",
        "how to file warranty claim",
        "warranty validity",
        "chalking warranty",
        "shade fading coverage",
        "algal growth warranty",
        "fungal growth coverage",
        "years of warranty",
        "warranty for interior paint",
        "exterior paint guarantee",
    ],

    QueryIntent.PIS: [
        # Features and specifications
        "What are the features of Calista Ever Clear?",
        "Features of Style Power Bright",
        "Benefits of One Pure Elegance",
        "Specifications of Calista Neo Star",
        "Tell me about Calista Ever Clear features",
        # Application
        "How to apply Style Power Bright?",
        "Application method for interior paint",
        "Steps to apply Calista Ever Clear",
        "How do I use this paint?",
        "Painting process for walls",
        "How to paint exterior walls",
        "Application instructions",
        # Coverage
        "Coverage area of One Pure Elegance",
        "What is the coverage rate?",
        "How much area does 1 liter cover?",
        "Spreading capacity",
        "Coverage per liter",
        "How much paint do I need?",
        # Drying
        "Drying time for Calista Neo Star",
        "How long to dry?",
        "Recoating time",
        "Touch dry time",
        "When can I apply second coat?",
        # Dilution
        "What is the dilution ratio?",
        "How much water to add?",
        "Thinning ratio for spray",
        "Dilution for brush application",
        # Colors
        "What colors are available?",
        "Available shades",
        "Color options for Calista",
        "Shade card",
        "Tintable bases",
        # Other specs
        "Which paint is washable?",
        "Best washable paint",
        "Anti-fungal paint options",
        "VOC content",
        "Surface preparation required",
        "Suitable surfaces",
        "Can I use on exterior walls?",
        "matt or gloss finish",
        "difference between matt and gloss",
        "sheen level",
        "finish type available",
    ],

    QueryIntent.BROCHURE: [
        # Brand overview
        "What products does Acme Paints offer?",
        "Tell me about Acme Paints",
        "Overview of Acme Paints paints",
        "What is Acme Paints?",
        "Acme Paints product range",
        # Product families
        "Tell me about the Calista product family",
        "What is the Style range?",
        "One brand products",
        "Allwood product range",
        "Alldry waterproofing products",
        "Prime paint range",
        "Calista family overview",
        "Style family products",
        # Categories
        "What are the different paint categories?",
        "Interior paint options",
        "Exterior paint range",
        "Premium paint products",
        "Economy range paints",
        "Luxury paint collection",
        # Listings
        "Show me Style products",
        "List all Calista products",
        "Available products in One range",
        "What products are available?",
        "Product catalog",
        "All products list",
        # General browsing
        "Exterior paint options",
        "Interior premium paints",
        "Luxury paint range",
        "Waterproofing solutions",
        "Wood finish products",
        "Enamel paint options",
        "Primer products",
        "Texture finishes",
        "Designer finishes",
        "Emulsion paints",
    ],

    QueryIntent.COMPARISON: [
        "Compare Calista Ever Clear vs One Pure Elegance",
        "Difference between matt and gloss finish",
        "Which is better - Style or Calista?",
        "Interior vs exterior paint",
        "Calista vs Style comparison",
        "One True Vision vs One Pure Elegance",
        "Compare premium and economy range",
        "What is the difference between Calista and One?",
        "Which paint is better for exterior?",
        "Compare waterproofing products",
        "Allwood vs regular wood paint",
        "Best paint between Calista Ever Clear and Ever Wash",
        "Difference between Calista Ever Clear and Ever Wash",
        "Compare One Pure Elegance and Style Color Smart",
        "Which is more washable",
        "Better coverage - Calista or Style",
        "Premium vs economy comparison",
    ],
    QueryIntent.COMPETITOR: [
        "Compare products with competition",
        "Compare Acme Paints with competitors",
        "Top 2 players in this category",
        "What are the competing brands?",
        "Compare with other brands",
        "Competitor products for this segment",
    ],
}


class HybridQueryClassifier:
    """Hybrid classifier combining rule-based and semantic router approaches.

    Stage 1: Rule-based pattern matching (fast, high precision) - ~1ms
    Stage 2: Semantic Router similarity matching (handles variations) - ~10ms
    Stage 3: Smart fallback (no LLM needed)

    Uses Aurelio Labs semantic-router with FastEmbed encoder for local,
    cost-free semantic matching.
    """

    def __init__(self, use_semantic: bool = True):
        """Initialize the hybrid classifier.

        Args:
            use_semantic: Whether to use semantic router (requires semantic-router package).
        """
        self.use_semantic = use_semantic
        self._semantic_router = None
        self._encoder = None

        # Compile regex patterns for efficiency
        self._compiled_patterns = {}
        for intent, patterns in RULE_PATTERNS.items():
            self._compiled_patterns[intent] = [
                (re.compile(pattern, re.IGNORECASE), confidence)
                for pattern, confidence in patterns
            ]

        # Initialize semantic router if enabled
        if use_semantic:
            self._init_semantic_router()

        logger.info(
            "Initialized HybridQueryClassifier (semantic=%s, %d rule patterns, %d products)",
            use_semantic,
            sum(len(p) for p in RULE_PATTERNS.values()),
            len(ALL_PRODUCTS)
        )

    def _init_semantic_router(self):
        """Initialize the semantic router with FastEmbed encoder."""
        try:
            from semantic_router import Route
            from semantic_router.routers import SemanticRouter
            from semantic_router.encoders import FastEmbedEncoder

            # Use FastEmbed - local encoder, no API calls, no cost
            self._encoder = FastEmbedEncoder()

            # Create routes from utterances
            routes = []
            for intent, utterances in SEMANTIC_UTTERANCES.items():
                route = Route(
                    name=intent.value,
                    utterances=utterances,
                )
                routes.append(route)

            # Create semantic router
            self._semantic_router = SemanticRouter(
                encoder=self._encoder,
                routes=routes,
                auto_sync="local",
            )

            logger.info(
                "Semantic router initialized with %d routes, %d total utterances",
                len(routes),
                sum(len(u) for u in SEMANTIC_UTTERANCES.values())
            )

        except ImportError as e:
            logger.warning(
                "Semantic router not available. Install with: pip install semantic-router fastembed. Error: %s",
                e
            )
            self.use_semantic = False
        except Exception as e:
            logger.error("Failed to initialize semantic router: %s", e)
            self.use_semantic = False

    def _is_out_of_scope(self, query: str) -> Tuple[bool, str]:
        """Check if query is out-of-scope (not related to Acme Paints paints).

        Stage 0 detection - runs before any classification.
        BE CONSERVATIVE - only reject clearly unrelated queries.

        Args:
            query: User query text.

        Returns:
            Tuple of (is_out_of_scope, reason).
        """
        query_lower = query.lower().strip()

        # First, check if query contains any paint domain keywords
        has_domain_keyword = any(kw in query_lower for kw in PAINT_DOMAIN_KEYWORDS)

        # If query has domain keywords, it's likely in-scope
        if has_domain_keyword:
            return False, ""

        # Check for explicit out-of-scope patterns
        for pattern in COMPILED_OUT_OF_SCOPE:
            if pattern.search(query_lower):
                return True, f"Out-of-scope pattern: {pattern.pattern}"

        # Check if query contains product/family names (including fuzzy match)
        product_name, product_family = self._extract_product_info_fuzzy(query)
        if product_name or product_family:
            return False, ""  # Has product reference, in-scope

        # Very short single-word queries without any context - be cautious
        words = query_lower.split()
        if len(words) == 1:
            # Single word that doesn't match anything - likely gibberish or greeting
            word = words[0].strip("!?.,")
            if word in {"hi", "hello", "hey", "thanks", "bye", "ok", "yes", "no"}:
                return True, "Single-word greeting/chitchat"
            # Unknown single word - give benefit of doubt, let fallback handle
            return False, ""

        # For 2-3 word queries, only reject if definitely unrelated
        if len(words) <= 3:
            # Check for book/help requests that aren't paint related
            if re.search(r'\bbook\s+(a\s+)?(painter|contractor)\b', query_lower):
                return True, "Service booking request (not product info)"

        return False, ""

    def _fuzzy_match_product(self, word: str, threshold: float = 0.75) -> Optional[str]:
        """Find closest matching product name using fuzzy matching.

        Handles typos like "calsita" -> "calista".

        Args:
            word: Word to match.
            threshold: Minimum similarity ratio (0-1).

        Returns:
            Matched product name or None.
        """
        word_lower = word.lower()

        # Check exact match first
        for product in ALL_PRODUCTS:
            if product == word_lower:
                return product

        # Check families (exact)
        for family in ALL_FAMILIES:
            if family == word_lower:
                return family

        # Fuzzy match products
        best_match = None
        best_ratio = threshold

        for product in ALL_PRODUCTS:
            # Compare word to each part of product name
            for part in product.split():
                ratio = SequenceMatcher(None, word_lower, part).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_match = product

        # Fuzzy match families
        for family in ALL_FAMILIES:
            ratio = SequenceMatcher(None, word_lower, family).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = family

        return best_match

    def _extract_product_info_fuzzy(self, query: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract product name and family with fuzzy matching for typos.

        Args:
            query: User query text.

        Returns:
            Tuple of (product_name, product_family) or (None, None).
        """
        query_lower = query.lower()

        # First try exact matching (faster)
        product, family = self._extract_product_info(query)
        if product or family:
            return product, family

        # Try fuzzy matching for individual words
        words = re.findall(r'\b[a-z]+\b', query_lower)
        for word in words:
            if len(word) >= 4:  # Only fuzzy match words with 4+ chars
                match = self._fuzzy_match_product(word)
                if match:
                    # Determine if it's a product or family
                    if match in ALL_FAMILIES:
                        return None, match
                    else:
                        # Find the family for this product
                        for fam, products in PRODUCT_FAMILIES.items():
                            if match in products:
                                return match, fam
                        return match, None

        return None, None

    def _extract_product_info(self, query: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract product name and family from query (exact matching).

        Args:
            query: User query text.

        Returns:
            Tuple of (product_name, product_family) or (None, None).
        """
        query_lower = query.lower()

        # Check for product names (longer names first to avoid partial matches)
        for product in ALL_PRODUCTS:
            if product in query_lower:
                # Find the family
                for family, products in PRODUCT_FAMILIES.items():
                    if product in products:
                        return product, family
                return product, None

        # Check for family names only
        for family in PRODUCT_FAMILIES.keys():
            if family in query_lower:
                return None, family

        # Check for brand mentions
        if "acme" in query_lower or "acme" in query_lower:
            return None, "acme_paints"

        return None, None

    def _extract_all_product_families(self, query: str) -> List[str]:
        """Extract ALL product families mentioned in query (for comparison queries).

        Unlike _extract_product_info which returns first match, this extracts
        all mentioned families for comparison filtering.

        Args:
            query: User query text.

        Returns:
            List of product family names in TITLE CASE to match Qdrant's format.
        """
        query_lower = query.lower()
        families_found = []

        # Check for family names
        for family in PRODUCT_FAMILIES.keys():
            if family in query_lower:
                # Convert to title case to match Qdrant's product_family format
                family_title = family.title()
                if family_title not in families_found:
                    families_found.append(family_title)

        # Also check for specific products and map to families
        for product in ALL_PRODUCTS:
            if product in query_lower:
                for family, products in PRODUCT_FAMILIES.items():
                    if product in products:
                        family_title = family.title()
                        if family_title not in families_found:
                            families_found.append(family_title)
                        break

        logger.debug("Extracted families from query '%s': %s", query[:50], families_found)
        return families_found

    def _classify_rule_based(self, query: str) -> Optional[ClassificationResult]:
        """Stage 1: Rule-based classification using regex patterns.

        Fast pattern matching for queries with clear intent indicators.

        Args:
            query: User query text.

        Returns:
            ClassificationResult if confident match found (>= 0.80), else None.
        """
        query_lower = query.lower()

        # Fast competitor check (handles typos like "compititors")
        if self._is_competitor_query(query_lower):
            product_name, product_family = self._extract_product_info(query)
            return ClassificationResult(
                intent=QueryIntent.COMPETITOR,
                confidence=0.92,
                product_name=product_name,
                product_family=product_family,
                reasoning="Competitor keyword/fuzzy match",
                source="rule",
            )

        best_intent = None
        best_confidence = 0.0
        best_pattern = None

        # Check each intent's patterns
        for intent, patterns in self._compiled_patterns.items():
            for pattern, confidence in patterns:
                if pattern.search(query_lower):
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_intent = intent
                        best_pattern = pattern.pattern

        # Only return if high confidence (>= 0.80)
        if best_intent and best_confidence >= 0.80:
            product_name, product_family = self._extract_product_info(query)

            # For comparison queries, extract ALL families mentioned
            comparison_families = None
            if best_intent == QueryIntent.COMPARISON:
                comparison_families = self._extract_all_product_families(query)
                if len(comparison_families) >= 2:
                    logger.info("Comparison query detected with families: %s", comparison_families)

            return ClassificationResult(
                intent=best_intent,
                confidence=best_confidence,
                product_name=product_name,
                product_family=product_family,
                reasoning=f"Rule match: {best_pattern}",
                source="rule",
                comparison_families=comparison_families,
            )

        return None

    def _is_competitor_query(self, query_lower: str) -> bool:
        """Detect competitor/competition intent with fuzzy matching for typos."""
        # Direct keyword checks
        direct_phrases = [
            "competition",
            "competitor",
            "competitors",
            "competing brands",
            "other brands",
            "top players",
        ]
        if any(p in query_lower for p in direct_phrases):
            return True

        # Fuzzy token match for common misspellings (e.g., compititors)
        tokens = re.findall(r"[a-z]+", query_lower)
        targets = ["competitor", "competition"]
        for token in tokens:
            if len(token) < 6:
                continue
            for target in targets:
                if SequenceMatcher(None, token, target).ratio() >= 0.8:
                    return True

        return False

    def _classify_semantic(self, query: str) -> Optional[ClassificationResult]:
        """Stage 2: Semantic similarity classification using semantic-router.

        Uses embedding similarity to match queries to intent routes based
        on example utterances. Handles variations and novel phrasings.

        Args:
            query: User query text.

        Returns:
            ClassificationResult if semantic match found, else None.
        """
        if not self.use_semantic or not self._semantic_router:
            return None

        # Skip semantic for very short/vague queries - let fallback handle
        query_words = query.lower().split()
        if len(query_words) <= 2:
            # Very short queries are unreliable for semantic matching
            logger.debug("Skipping semantic for short query: '%s'", query)
            return None

        try:
            result = self._semantic_router(query)

            if result and result.name:
                product_name, product_family = self._extract_product_info(query)
                intent = QueryIntent(result.name)

                # Adjust confidence based on query quality
                base_confidence = 0.85

                # Lower confidence for vague queries without product context
                if not product_name and not product_family:
                    # Check if query has clear intent keywords
                    has_intent_keyword = any(
                        kw in query.lower() for kw in [
                            "price", "cost", "warranty", "guarantee", "compare",
                            "feature", "apply", "coverage", "color", "shade",
                            "how", "what", "which"
                        ]
                    )
                    if not has_intent_keyword:
                        base_confidence = 0.70  # Lower confidence for vague queries

                # For comparison queries, extract ALL families mentioned
                comparison_families = None
                if intent == QueryIntent.COMPARISON:
                    comparison_families = self._extract_all_product_families(query)
                    if len(comparison_families) >= 2:
                        logger.info("Comparison query detected with families: %s", comparison_families)

                return ClassificationResult(
                    intent=intent,
                    confidence=base_confidence,
                    product_name=product_name,
                    product_family=product_family,
                    reasoning=f"Semantic match to '{result.name}' route",
                    source="semantic",
                    comparison_families=comparison_families,
                )
        except Exception as e:
            logger.warning("Semantic classification failed: %s", e)

        return None

    def _classify_fallback(self, query: str) -> ClassificationResult:
        """Stage 3: Fallback classification based on heuristics.

        Smart defaults when neither rule nor semantic matching succeeds.
        Improved logic to better distinguish between BROCHURE and PIS.

        Args:
            query: User query text.

        Returns:
            ClassificationResult with best-effort classification.
        """
        # Use fuzzy matching for better product detection
        product_name, product_family = self._extract_product_info_fuzzy(query)
        query_lower = query.lower()

        # Check for color/shade queries - these are PIS queries
        if re.search(r'\b(colou?rs?|shades?|tint|bases?)\b', query_lower):
            return ClassificationResult(
                intent=QueryIntent.PIS,
                confidence=0.75,
                product_name=product_name,
                product_family=product_family,
                reasoning="Color/shade query, routing to PIS",
                source="fallback",
            )

        # Check for explicit BROCHURE indicators (asking about a family/range/category)
        brochure_indicators = [
            r'\b(tell\s+me\s+about|what\s+is)\s+(?:the\s+)?(calista|style|one|allwood|alldry|prime)\b',
            r'\bwhat\s+(products?|paints?)\s+(are|does)\b',
            r'\b(family|range|series|lineup|portfolio)\b',
            r'\b(show|list)\s+(me\s+)?(all\s+)?(products?|paints?)\b',
            r'\boverview\b',
            r'\bcategor(y|ies)\b',
        ]
        for pattern in brochure_indicators:
            if re.search(pattern, query_lower):
                return ClassificationResult(
                    intent=QueryIntent.BROCHURE,
                    confidence=0.75,
                    product_name=product_name,
                    product_family=product_family,
                    reasoning=f"Brochure indicator pattern: {pattern}",
                    source="fallback",
                )

        # Check for explicit PIS indicators (asking about specific features/specs)
        pis_indicators = [
            r'\b(features?|benefits?|specifications?|specs?)\b',
            r'\bhow\s+(to|do|does|can)\b',
            r'\b(use|apply|application)\b',
            r'\b(coverage|drying|dilution|recoat)\b',
            r'\b(suitable|recommended)\s+(for|surface)\b',
        ]
        for pattern in pis_indicators:
            if re.search(pattern, query_lower):
                return ClassificationResult(
                    intent=QueryIntent.PIS,
                    confidence=0.75,
                    product_name=product_name,
                    product_family=product_family,
                    reasoning=f"PIS indicator pattern: {pattern}",
                    source="fallback",
                )

        # If specific product mentioned (with name), likely asking about its info (PIS)
        if product_name:
            return ClassificationResult(
                intent=QueryIntent.PIS,
                confidence=0.65,
                product_name=product_name,
                product_family=product_family,
                reasoning="Specific product mentioned, defaulting to PIS",
                source="fallback",
            )

        # If ONLY family mentioned (no specific product), likely browsing (BROCHURE)
        if product_family and product_family != "acme_paints":
            # Check if asking "about" the family (BROCHURE) vs technical question (PIS)
            if re.search(r'\b(about|what\s+is|tell\s+me)\b', query_lower):
                return ClassificationResult(
                    intent=QueryIntent.BROCHURE,
                    confidence=0.65,
                    product_name=None,
                    product_family=product_family,
                    reasoning="Family overview question, routing to BROCHURE",
                    source="fallback",
                )
            # Default family questions to BROCHURE
            return ClassificationResult(
                intent=QueryIntent.BROCHURE,
                confidence=0.60,
                product_name=None,
                product_family=product_family,
                reasoning="Product family mentioned, defaulting to BROCHURE",
                source="fallback",
            )

        # Generic Acme Paints query - default to BROCHURE
        if product_family == "acme_paints":
            return ClassificationResult(
                intent=QueryIntent.BROCHURE,
                confidence=0.60,
                product_name=None,
                product_family=product_family,
                reasoning="Brand query, defaulting to BROCHURE",
                source="fallback",
            )

        # Generic paint-related query without specific product - BROCHURE
        return ClassificationResult(
            intent=QueryIntent.BROCHURE,
            confidence=0.50,
            product_name=None,
            product_family=None,
            reasoning="No clear intent, defaulting to BROCHURE",
            source="fallback",
        )

    def classify(self, query: str) -> ClassificationResult:
        """Classify a query using hybrid approach (OOS + Rule + Semantic + Fallback).

        Pipeline:
        0. Out-of-scope detection - reject non-Acme Paints queries
        1. Rule-based (fast, high precision) - returns if confidence >= 0.80
        2. Semantic Router (handles variations) - returns if match found
        3. Fallback (smart defaults) - always returns a result

        No LLM calls - designed for speed and cost efficiency.

        Args:
            query: User query text.

        Returns:
            ClassificationResult with intent, confidence, and metadata.
        """
        # Stage 0: Out-of-scope detection (~1ms)
        is_oos, oos_reason = self._is_out_of_scope(query)
        if is_oos:
            logger.info(
                "Out-of-scope query detected: reason=%s, query='%s'",
                oos_reason, query[:50]
            )
            return ClassificationResult(
                intent=QueryIntent.GENERAL,
                confidence=0.10,  # Very low confidence signals OOS
                product_name=None,
                product_family=None,
                reasoning=f"Out-of-scope: {oos_reason}",
                source="out_of_scope",
            )

        # Stage 1: Rule-based (fastest, ~1ms)
        result = self._classify_rule_based(query)
        if result:
            logger.info(
                "Rule classification: intent=%s, confidence=%.2f, product=%s, pattern=%s",
                result.intent.value, result.confidence, result.product_name, result.reasoning
            )
            return result

        # Stage 2: Semantic Router (handles variations, ~10ms)
        result = self._classify_semantic(query)
        if result:
            logger.info(
                "Semantic classification: intent=%s, confidence=%.2f, product=%s",
                result.intent.value, result.confidence, result.product_name
            )
            return result

        # Stage 3: Fallback (smart defaults)
        result = self._classify_fallback(query)
        logger.info(
            "Fallback classification: intent=%s, confidence=%.2f, product=%s, reason=%s",
            result.intent.value, result.confidence, result.product_name, result.reasoning
        )
        return result

    def get_document_types(self, intent: QueryIntent) -> List[str]:
        """Get document types to search for a given intent.

        Maps intents to the document_type field values in Qdrant.

        Args:
            intent: Query intent.

        Returns:
            List of document_type values to filter by.
        """
        mapping = {
            QueryIntent.PRICING: ["pricing", "training", "flipbook"],
            QueryIntent.WARRANTY: ["warranty"],
            QueryIntent.PIS: ["pis", "brochure"],
            QueryIntent.BROCHURE: ["brochure"],
            QueryIntent.COMPARISON: ["brochure", "pis"],
            QueryIntent.COMPETITOR: ["flipbook_competitor"],
            QueryIntent.GENERAL: [],  # No filter - search all
        }
        return mapping.get(intent, [])


# Singleton instance
_classifier_instance: Optional[HybridQueryClassifier] = None


def get_hybrid_classifier() -> HybridQueryClassifier:
    """Get or create singleton HybridQueryClassifier instance.

    This avoids re-initializing the semantic router on every classification,
    significantly improving latency.
    """
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = HybridQueryClassifier(use_semantic=True)
    return _classifier_instance

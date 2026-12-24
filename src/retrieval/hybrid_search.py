"""Hybrid search using Qdrant with dense + sparse vectors and RRF fusion.

Combines semantic (dense) search with keyword (BM25 sparse) search
for improved retrieval accuracy. Includes query expansion for better
document type matching.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Union, Tuple, List

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Filter,
    FieldCondition,
    MatchValue,
    MatchAny,
    Prefetch,
    FusionQuery,
    Fusion,
    SparseVector,
)
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from fastembed import SparseTextEmbedding

from src.config.settings import settings
from src.config.exceptions import SearchError
from src.retrieval.hybrid_classifier import get_hybrid_classifier, QueryIntent

logger = logging.getLogger(__name__)

# Query expansion patterns - add keywords to improve BM25 matching
QUERY_EXPANSIONS = {
    # Features queries -> add PIS-specific keywords
    r'\bfeatures?\b': ['product benefits', 'features'],
    r'\bbenefits?\b': ['product benefits', 'features'],
    r'\bspecifications?\b': ['technical information', 'product details'],
    r'\bcoverage\b': ['coverage sq.m', 'technical information'],
    r'\bdrying\s*time\b': ['drying time', 'surface dry', 'recoating time', 'technical information'],
    r'\bdilution\b': ['dilution', 'application', 'thinning'],
    r'\bhow\s+to\s+(use|apply)\b': ['directions for use', 'process to apply', 'painting steps', 'topcoat application'],
    r'\bapply\b': ['directions for use', 'process to apply', 'painting steps', 'topcoat'],
    r'\bcolou?rs?\b': ['shades available', 'bases available', 'tintable'],
    r'\bshades?\b': ['shades available', 'bases available', 'tintable'],
    # WARRANTY queries -> add warranty-specific keywords to find the actual duration/period
    r'\bwarranty\s*(period|duration|years?|how\s*long)?\b': ['warranty years chalking flaking peeling shade fading fungal growth replacement cost'],
    r'\bguarantee\s*(period|duration|years?)?\b': ['warranty years chalking flaking peeling shade fading'],
    r'\bhow\s+(long|many\s+years)\s+.*(warranty|guarantee)\b': ['warranty years chalking flaking peeling'],
    # PRICING queries -> add pricing-specific keywords to find price lists in training docs
    # CRITICAL: "dealer price" must map to "DPL" (Dealer Price List) - this is the exact term in documents
    r'\bdealer\s+price\b': ['DPL Dealer Price List ₹ price cost'],
    r'\bdpl\b': ['DPL Dealer Price List dealer price'],
    r'\bprice\b': ['₹ price DPL MRP cost Interior Category Premium All prices including GST'],
    r'\bpricing\b': ['₹ price DPL MRP cost Interior Category Premium All prices including GST'],
    r'\bcost\b': ['₹ price DPL MRP cost Interior Category Premium All prices'],
    r'\bmrp\b': ['₹ price DPL MRP cost All prices including GST'],
    r'\bhow\s+much\b': ['₹ price DPL MRP cost Interior Category Premium'],
}

# Document type boost patterns for post-retrieval re-ranking
# When these patterns match the query, boost the specified document types
# Also apply penalties to discourage wrong doc types
DOC_TYPE_BOOST_PATTERNS = {
    # Brand/overview queries should boost brochure and penalize warranty
    r'\bwhat\s+products?\b': {'brochure': 0.35, 'pis': 0.15, 'warranty': -0.25},
    r'\bproduct\s+(range|families|lineup|portfolio)\b': {'brochure': 0.40, 'warranty': -0.30},
    r'\bacme\s+acme\s+(has|have|offer)\b': {'brochure': 0.35, 'warranty': -0.25},
    r'\bbrand\s+(overview|families)\b': {'brochure': 0.40, 'warranty': -0.30},
    r'\bproduct\s+categories\b': {'brochure': 0.40, 'warranty': -0.30},
    # Technical/features queries should boost PIS and penalize WARRANTY
    r'\bfeatures?\b': {'pis': 0.30, 'brochure': 0.10, 'warranty': -0.20},
    r'\bbenefits?\b': {'pis': 0.30, 'brochure': 0.10, 'warranty': -0.20},
    r'\bspecifications?\b': {'pis': 0.35, 'warranty': -0.25},
    r'\bcoverage\b': {'pis': 0.30, 'warranty': -0.20},
    r'\bdrying\s*time\b': {'pis': 0.35, 'warranty': -0.25},
    r'\bdilution\b': {'pis': 0.30, 'warranty': -0.20},
    r'\bhow\s+to\s+(use|apply)\b': {'pis': 0.40, 'warranty': -0.30},
    r'\bapply\b': {'pis': 0.35, 'warranty': -0.25},
    r'\btechnical\b': {'pis': 0.30, 'tds': 0.15, 'warranty': -0.20},
    r'\bapplication\b': {'pis': 0.25, 'warranty': -0.15},
    r'\bcolou?rs?\b': {'pis': 0.30, 'warranty': -0.20},
    r'\bshades?\b': {'pis': 0.30, 'warranty': -0.20},
    r'\bproduct\s+information\b': {'pis': 0.25, 'warranty': -0.15},
    r'\bproduct\s+details\b': {'pis': 0.25, 'warranty': -0.15},
    r'\btell\s+me\s+about\b': {'pis': 0.20, 'brochure': 0.10},
    r'\bwhat\s+is\b': {'pis': 0.20, 'brochure': 0.10},
    # Warranty queries should boost warranty docs and penalize PIS
    r'\bwarranty\b': {'warranty': 0.45, 'pis': -0.25},
    r'\bguarantee\b': {'warranty': 0.40, 'pis': -0.20},
    r'\bclaim\b': {'warranty': 0.35, 'pis': -0.15},
    r'\bcover(s|age)?\b': {'warranty': 0.30},  # "what does warranty cover"
    # Pricing queries - boost pricing/training docs
    r'\bdealer\s+price\b': {'pricing': 0.40, 'training': 0.35, 'pis': -0.20},
    r'\bdpl\b': {'pricing': 0.45, 'training': 0.40, 'pis': -0.25},
    r'\bprice\b': {'pricing': 0.30, 'training': 0.25},
    r'\bmrp\b': {'pricing': 0.35, 'training': 0.30},
}


@dataclass
class SearchResult:
    """A single search result with metadata."""

    chunk_id: str
    text: str
    score: float
    product_name: str
    document_type: str
    page_number: int
    access_level: str
    product_family: str = "unknown"
    version: str = "1.0"

    def to_citation(self) -> str:
        """Format as citation string."""
        return f"{self.product_name} ({self.product_family}) - {self.document_type.upper()}, Page {self.page_number}"


@dataclass
class SearchMetrics:
    """Metrics from a search operation for cost/latency tracking."""

    embedding_tokens: int = 0
    embedding_cost_usd: float = 0.0
    embedding_latency_ms: int = 0
    search_latency_ms: int = 0
    total_latency_ms: int = 0
    chunks_retrieved: int = 0
    chunks_after_rerank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "embedding_tokens": self.embedding_tokens,
            "embedding_cost_usd": self.embedding_cost_usd,
            "embedding_latency_ms": self.embedding_latency_ms,
            "search_latency_ms": self.search_latency_ms,
            "total_latency_ms": self.total_latency_ms,
            "chunks_retrieved": self.chunks_retrieved,
            "chunks_after_rerank": self.chunks_after_rerank,
        }


# Gemini embedding pricing (per token) as of Jan 2025
# gemini-embedding-001: Free tier up to 1500 requests/min, then $0.00001 per 1K tokens
# For tracking purposes, we'll use the paid rate
EMBEDDING_PRICING = {
    "models/gemini-embedding-001": 0.00000001,  # $0.00001 per 1K tokens = $0.00000001 per token
    "models/text-embedding-004": 0.00000001,
}


class HybridSearch:
    """Hybrid search combining dense (semantic) and sparse (BM25) vectors."""

    DENSE_VECTOR_NAME = "dense"
    SPARSE_VECTOR_NAME = "sparse"

    def __init__(
        self,
        collection_name: str = settings.QDRANT_COLLECTION_NAME,
        qdrant_url: Optional[str] = None,
        qdrant_path: Optional[str] = None,
    ):
        """Initialize hybrid search.

        Args:
            collection_name: Qdrant collection name.
            qdrant_url: URL for remote Qdrant server.
            qdrant_path: Path to local Qdrant storage.
        """
        self.collection_name = collection_name

        # Determine connection mode with fallback to local if remote is unavailable
        use_remote = qdrant_url or settings.use_remote_qdrant
        remote_url = qdrant_url or settings.QDRANT_URL

        if use_remote and remote_url:
            try:
                remote_client = QdrantClient(
                    url=remote_url,
                    timeout=settings.QDRANT_TIMEOUT,
                    api_key=settings.QDRANT_API_KEY or None,
                )
                # Force a cheap call to verify connectivity.
                remote_client.get_collections()
                self.client = remote_client
                self.connection_mode = "remote"
                self.connection_info = remote_url
                logger.info("Connected to remote Qdrant at %s", remote_url)
            except Exception as e:
                logger.warning(
                    "Remote Qdrant unavailable at %s, falling back to local: %s",
                    remote_url,
                    str(e)[:200],
                )
                local_path = qdrant_path or str(settings.QDRANT_PATH)
                self.client = QdrantClient(path=local_path)
                self.connection_mode = "local"
                self.connection_info = local_path
                logger.info("Connected to local Qdrant at %s", local_path)
        else:
            local_path = qdrant_path or str(settings.QDRANT_PATH)
            self.client = QdrantClient(path=local_path)
            self.connection_mode = "local"
            self.connection_info = local_path
            logger.info("Connected to local Qdrant at %s", local_path)

        # Initialize dense embeddings (Gemini)
        self.dense_embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
        )

        # Initialize sparse embeddings (BM25)
        self.sparse_embeddings = SparseTextEmbedding(model_name="Qdrant/bm25")

        logger.info("Initialized hybrid search for collection: %s", collection_name)

    def _expand_query(self, query: str) -> str:
        """Expand query with relevant keywords for better BM25 matching.

        Args:
            query: Original query text.

        Returns:
            Expanded query with additional keywords.
        """
        query_lower = query.lower()
        expansions = []

        for pattern, keywords in QUERY_EXPANSIONS.items():
            if re.search(pattern, query_lower):
                expansions.extend(keywords)

        if expansions:
            # Add unique expansions to the query
            unique_expansions = list(dict.fromkeys(expansions))
            expanded = f"{query} {' '.join(unique_expansions)}"
            logger.debug("Query expanded: '%s' -> '%s'", query, expanded)
            return expanded

        return query

    def _get_doc_type_boosts(self, query: str) -> dict:
        """Get document type boost factors based on query patterns.

        Args:
            query: Search query text.

        Returns:
            Dictionary mapping document types to boost factors.
        """
        query_lower = query.lower()
        boosts = {}

        for pattern, doc_boosts in DOC_TYPE_BOOST_PATTERNS.items():
            if re.search(pattern, query_lower):
                for doc_type, boost in doc_boosts.items():
                    # For positive boosts, use max; for penalties, use min (most severe)
                    if boost >= 0:
                        boosts[doc_type] = max(boosts.get(doc_type, 0), boost)
                    else:
                        current = boosts.get(doc_type, 0)
                        if current >= 0:
                            # First penalty encountered
                            boosts[doc_type] = boost
                        else:
                            # Use most severe penalty
                            boosts[doc_type] = min(current, boost)

        return boosts

    def _extract_product_name_from_query(self, query: str) -> Optional[str]:
        """Extract product name mentioned in the query.

        Args:
            query: Search query text.

        Returns:
            Extracted product name or None.
        """
        query_lower = query.lower()

        # Known product name patterns (ordered by specificity - longer names first)
        known_products = [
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

        for product in known_products:
            if product in query_lower:
                return product

        return None

    def _rerank_results(
        self, results: list[SearchResult], query: str
    ) -> list[SearchResult]:
        """Re-rank results by boosting relevant document types and product names.

        Args:
            results: Initial search results.
            query: Original search query.

        Returns:
            Re-ranked list of SearchResult objects.
        """
        doc_type_boosts = self._get_doc_type_boosts(query)
        product_name = self._extract_product_name_from_query(query)
        query_lower = query.lower()

        # Check if this is a dealer price query
        is_dealer_price_query = bool(re.search(r'\bdealer\s+price\b|\bdpl\b', query_lower))

        # Apply boosts and re-sort
        boosted_results = []
        for result in results:
            boost = 0.0

            # Document type boost
            boost += doc_type_boosts.get(result.document_type, 0)

            # Product name boost - CRITICAL for accuracy
            if product_name:
                result_product_lower = result.product_name.lower()
                if product_name in result_product_lower:
                    # Strong boost for exact product match
                    boost += 0.35
                    logger.debug(
                        "Product name boost +0.35 for '%s' matching '%s'",
                        result.product_name,
                        product_name,
                    )

            # CRITICAL: Boost results containing actual DPL values for dealer price queries
            if is_dealer_price_query:
                text_lower = result.text.lower()
                # Check for DPL pattern in the text (e.g., "DPL: 281.55" or "DPL: ₹ 5631")
                if re.search(r'\bdpl\s*[:=]\s*[₹\d]', text_lower):
                    boost += 0.50  # Strong boost for actual DPL data
                    logger.debug(
                        "DPL content boost +0.50 for result containing dealer price data"
                    )
                # Also boost results with "Dealer Price List" phrase
                elif "dealer price list" in text_lower:
                    boost += 0.40
                    logger.debug(
                        "Dealer Price List boost +0.40 for result"
                    )

            # Penalty for generic catalog documents when specific product is queried
            if product_name and "flip book" in result.product_name.lower():
                boost -= 0.25
                logger.debug(
                    "Catalog penalty -0.25 for '%s' (specific product '%s' queried)",
                    result.product_name,
                    product_name,
                )

            # Penalty for generic "Speak ACMESALES" training documents
            if "speak acmesales" in result.product_name.lower():
                boost -= 0.15

            boosted_score = result.score + boost

            # Create new result with boosted score
            boosted_result = SearchResult(
                chunk_id=result.chunk_id,
                text=result.text,
                score=boosted_score,
                product_name=result.product_name,
                document_type=result.document_type,
                page_number=result.page_number,
                access_level=result.access_level,
                product_family=result.product_family,
                version=result.version,
            )
            boosted_results.append(boosted_result)

        # Sort by boosted score descending
        boosted_results.sort(key=lambda x: x.score, reverse=True)

        if doc_type_boosts or product_name:
            logger.debug(
                "Re-ranked results with doc_type boosts: %s, product_name: %s",
                {k: f"+{v:.2f}" for k, v in doc_type_boosts.items()},
                product_name,
            )

        return boosted_results

    def search(
        self,
        query: str,
        persona: str = settings.PERSONA_DEALER,
        limit: int = settings.TOP_K_RESULTS,
        override_doc_types: Optional[list[str]] = None,
        comparison_families: Optional[list[str]] = None,
        return_metrics: bool = False,
    ) -> Union[List[SearchResult], Tuple[List[SearchResult], SearchMetrics]]:
        """Search using hybrid (dense + sparse) with RRF fusion.

        Args:
            query: Search query text.
            persona: User persona for RBAC filtering.
            limit: Maximum number of results.
            override_doc_types: If provided, override the intent-based doc type filter.
                               Used for progressive filter broadening on retry.
            comparison_families: Product families to filter by for comparison queries.
            return_metrics: If True, return (results, metrics) tuple for cost tracking.

        Returns:
            List of SearchResult objects, or tuple (results, SearchMetrics) if return_metrics=True.

        Raises:
            SearchError: If search fails.
        """
        try:
            # Step 1: Classify query intent using Hybrid Classifier (Rule + Semantic)
            # Industry-standard: Filter by document type BEFORE search, not after
            classifier = get_hybrid_classifier()
            classification = classifier.classify(query)

            # Override comparison_families if passed from state (from classify_node)
            if comparison_families:
                classification.comparison_families = comparison_families

            logger.info(
                "Query intent: %s (confidence=%.2f, product=%s, method=%s, override_docs=%s)",
                classification.intent.value,
                classification.confidence,
                classification.product_name,
                classification.source,
                override_doc_types,
            )

            # Expand query for better BM25 keyword matching
            expanded_query = self._expand_query(query)

            # Track embedding time and cost
            embedding_start = time.time()

            # Generate dense query embedding (Gemini) - use original query
            dense_embedding = self.dense_embeddings.embed_query(query)
            if len(dense_embedding) > settings.EMBEDDING_DIMENSION:
                dense_embedding = dense_embedding[: settings.EMBEDDING_DIMENSION]

            embedding_latency_ms = int((time.time() - embedding_start) * 1000)

            # Estimate embedding tokens (rough approximation: ~4 chars per token)
            embedding_tokens = len(query) // 4 + 1

            # Calculate embedding cost
            embedding_pricing = EMBEDDING_PRICING.get(
                settings.EMBEDDING_MODEL, 0.00000001
            )
            embedding_cost_usd = embedding_tokens * embedding_pricing

            # Generate sparse query embedding (BM25) - use EXPANDED query (local, no cost)
            sparse_embeddings = list(self.sparse_embeddings.embed([expanded_query]))
            sparse_embedding = sparse_embeddings[0]
            sparse_vector = SparseVector(
                indices=sparse_embedding.indices.tolist(),
                values=sparse_embedding.values.tolist(),
            )

            # Step 2: Build combined filter (RBAC + Intent-based document type)
            # Use override_doc_types if provided (from retry with broadened filter)
            query_filter = self._build_intent_filter(
                persona, classification, override_doc_types=override_doc_types
            )

            # Prefetch more candidates for better fusion
            prefetch_limit = limit * 4  # Get more candidates for RRF

            # IMPORTANT: Retrieve MORE results than limit to allow product boosting
            # to surface the correct product even if it ranks lower initially
            # When a product name is mentioned, we need to search deeper
            retrieval_limit = limit * 3 if classification.product_name else limit

            # Execute hybrid search with RRF fusion
            results = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    # Dense (semantic) search
                    Prefetch(
                        query=dense_embedding,
                        using=self.DENSE_VECTOR_NAME,
                        limit=prefetch_limit,
                        filter=query_filter,
                    ),
                    # Sparse (BM25 keyword) search
                    Prefetch(
                        query=sparse_vector,
                        using=self.SPARSE_VECTOR_NAME,
                        limit=prefetch_limit,
                        filter=query_filter,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),  # Reciprocal Rank Fusion
                limit=retrieval_limit,  # Get more candidates for product boosting
                with_payload=True,
            )

            # Convert to SearchResult objects
            search_results = []
            for result in results.points:
                payload = result.payload
                search_results.append(
                    SearchResult(
                        chunk_id=payload.get("chunk_id", ""),
                        text=payload.get("text", ""),
                        score=result.score,
                        product_name=payload.get("product_name", "Unknown"),
                        document_type=payload.get("document_type", "unknown"),
                        page_number=payload.get("page_number", 0),
                        access_level=payload.get("access_level", "public"),
                        product_family=payload.get("product_family", "unknown"),
                        version=payload.get("version", "1.0"),
                    )
                )

            # Step 3: Apply comprehensive re-ranking
            # First, apply doc type boosting based on query patterns
            # (e.g., boost brochure for brand queries, boost warranty for warranty queries)
            reranked_results = self._rerank_results(search_results, query)

            # Second, apply additional product name boosting from classification
            # (query router may have better product extraction than pattern matching)
            if classification.product_name:
                reranked_results = self._boost_product_matches(
                    reranked_results, classification.product_name
                )

            # Truncate to requested limit AFTER all boosting
            final_results = reranked_results[:limit]

            # Calculate total search latency
            total_latency_ms = int((time.time() - embedding_start) * 1000)
            search_latency_ms = total_latency_ms - embedding_latency_ms

            logger.info(
                "Hybrid search with intent filtering: query='%s', intent=%s, results=%d, "
                "embedding_cost=$%.8f, embedding_latency=%dms",
                query[:50],
                classification.intent.value,
                len(final_results),
                embedding_cost_usd,
                embedding_latency_ms,
            )

            if return_metrics:
                metrics = SearchMetrics(
                    embedding_tokens=embedding_tokens,
                    embedding_cost_usd=embedding_cost_usd,
                    embedding_latency_ms=embedding_latency_ms,
                    search_latency_ms=search_latency_ms,
                    total_latency_ms=total_latency_ms,
                    chunks_retrieved=len(search_results),
                    chunks_after_rerank=len(final_results),
                )
                return final_results, metrics

            return final_results

        except Exception as e:
            raise SearchError(f"Hybrid search failed: {e}")

    def _build_rbac_filter(self, persona: str) -> Optional[Filter]:
        """Build Qdrant filter based on user persona.

        Args:
            persona: User persona.

        Returns:
            Qdrant Filter object or None.
        """
        if persona not in [settings.PERSONA_DEALER, settings.PERSONA_INTERNAL]:
            logger.warning(
                "Unknown persona '%s', defaulting to dealer (restricted)", persona
            )
            persona = settings.PERSONA_DEALER

        if persona == settings.PERSONA_DEALER:
            return Filter(
                must=[
                    FieldCondition(
                        key="access_level",
                        match=MatchValue(value=settings.ACCESS_LEVEL_PUBLIC),
                    )
                ]
            )
        else:
            return None

    def _build_intent_filter(
        self, persona: str, classification, override_doc_types: Optional[list[str]] = None
    ) -> Optional[Filter]:
        """Build combined filter with RBAC + intent-based document type.

        Industry-standard approach: Filter by document type BEFORE retrieval
        based on query intent classification.

        Args:
            persona: User persona for RBAC.
            classification: ClassificationResult with intent.
            override_doc_types: If provided, use this list instead of intent-based filter.
                               Used for progressive filter broadening on retry.

        Returns:
            Combined Qdrant Filter object.
        """
        conditions = []

        # RBAC filter
        if persona == settings.PERSONA_DEALER:
            conditions.append(
                FieldCondition(
                    key="access_level",
                    match=MatchAny(any=[settings.ACCESS_LEVEL_PUBLIC, settings.ACCESS_LEVEL_DEALER_RESTRICTED]),
                )
            )

        # If override_doc_types provided (from retry with broadened filter), use it
        if override_doc_types is not None:
            if override_doc_types:  # Non-empty list = filter by these types
                conditions.append(
                    FieldCondition(
                        key="document_type",
                        match=MatchAny(any=override_doc_types),
                    )
                )
                logger.debug("Using OVERRIDE doc type filter: %s", override_doc_types)
            else:
                # Empty list or None means no doc type filter (search all)
                logger.debug("No doc type filter (broadened to ALL)")

            # Still apply comparison family filter if available
            if classification.comparison_families and len(classification.comparison_families) >= 2:
                conditions.append(
                    FieldCondition(
                        key="product_family",
                        match=MatchAny(any=classification.comparison_families),
                    )
                )
                logger.debug("Applied comparison family filter: %s", classification.comparison_families)

            if conditions:
                return Filter(must=conditions)
            return None

        # Intent-based document type filter using new QueryIntent enum
        if classification.intent == QueryIntent.PIS:
            # Filter to PIS documents for product info queries
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchAny(any=["pis", "brochure"]),  # Allow brochures too
                )
            )
            logger.debug("Applied PIS document type filter")
        elif classification.intent == QueryIntent.WARRANTY:
            # Filter to WARRANTY documents for warranty queries
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchValue(value="warranty"),
                )
            )
            logger.debug("Applied WARRANTY document type filter")
        elif classification.intent == QueryIntent.BROCHURE:
            # Filter to BROCHURE documents for brand overview queries
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchValue(value="brochure"),
                )
            )
            logger.debug("Applied BROCHURE document type filter")
        elif classification.intent == QueryIntent.PRICING:
            # Filter to PRICING and TRAINING documents for price queries
            # Training docs contain dealer price lists
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchAny(any=["pricing", "training"]),
                )
            )
            logger.debug("Applied PRICING document type filter")
        elif classification.intent == QueryIntent.COMPARISON:
            # Comparison queries need access to multiple product types
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchAny(any=["pis", "brochure"]),
                )
            )
            # CRITICAL: For comparison queries, filter by the specific product families
            # mentioned in the query to avoid retrieving irrelevant products
            if classification.comparison_families and len(classification.comparison_families) >= 2:
                conditions.append(
                    FieldCondition(
                        key="product_family",
                        match=MatchAny(any=classification.comparison_families),
                    )
                )
                logger.debug(
                    "Applied COMPARISON filter: doc_types=%s, families=%s",
                    ["pis", "brochure"],
                    classification.comparison_families
                )
            else:
                logger.debug("Applied COMPARISON document type filter (no family filter)")
        elif classification.intent == QueryIntent.COMPETITOR:
            conditions.append(
                FieldCondition(
                    key="document_type",
                    match=MatchValue(value="flipbook_competitor"),
                )
            )
            logger.debug("Applied COMPETITOR document type filter (flipbook_competitor)")
        # For GENERAL intent, no document type filter (search all)

        if conditions:
            return Filter(must=conditions)
        return None

    def _boost_product_matches(
        self, results: list[SearchResult], product_name: Optional[str]
    ) -> list[SearchResult]:
        """Boost results that match the product name mentioned in query.

        Lightweight post-processing to prioritize matching products.

        Args:
            results: List of search results.
            product_name: Product name extracted from query (if any).

        Returns:
            Re-sorted list with product matches boosted.
        """
        if not product_name or not results:
            return results

        boosted_results = []
        for result in results:
            boost = 0.0
            result_product_lower = result.product_name.lower()

            # Boost for product name match (strong boost to ensure correct product ranks #1)
            if product_name in result_product_lower:
                boost += 0.5

            # Penalty for generic catalog documents
            if "flip book" in result_product_lower:
                boost -= 0.2
            if "speak acmesales" in result_product_lower:
                boost -= 0.15

            boosted_score = result.score + boost

            boosted_result = SearchResult(
                chunk_id=result.chunk_id,
                text=result.text,
                score=boosted_score,
                product_name=result.product_name,
                document_type=result.document_type,
                page_number=result.page_number,
                access_level=result.access_level,
                product_family=result.product_family,
                version=result.version,
            )
            boosted_results.append(boosted_result)

        # Sort by boosted score
        boosted_results.sort(key=lambda x: x.score, reverse=True)

        return boosted_results

    def get_retrieval_confidence(self, results: list[SearchResult], query: str = None, query_type: str = None) -> float:
        """Calculate retrieval confidence from search results.

        Uses a calibrated approach based on empirical score distributions:
        - Product-boosted scores (0.5+) indicate good retrieval
        - Large gap between #1 and #2 indicates clear winner
        - Scores above 0.7 with product boost are high confidence
        - Brand/overview queries get a confidence boost when brochure results match

        Args:
            results: List of search results.
            query: Optional query string (for logging).
            query_type: Optional LLM-classified query type (brand_overview, product_specific, etc.)

        Returns:
            Retrieval confidence score (0-1).
        """
        if not results:
            return 0.0

        top_score = results[0].score

        # Base confidence from score
        # - Scores >= 1.0 (strong product match + good RRF): 80%+ confidence
        # - Scores >= 0.7 (product match): 65%+ confidence
        # - Scores >= 0.5 (decent RRF): 55%+ confidence
        # - Lower scores: proportionally lower confidence
        if top_score >= 1.0:
            base_confidence = 0.80 + (top_score - 1.0) * 0.15  # 80-95%
        elif top_score >= 0.7:
            base_confidence = 0.65 + (top_score - 0.7) * 0.5  # 65-80%
        elif top_score >= 0.5:
            base_confidence = 0.55 + (top_score - 0.5) * 0.5  # 55-65%
        else:
            base_confidence = top_score * 1.1  # 0-55%

        # Bonus for clear winner (large gap to #2)
        if len(results) >= 2:
            gap = results[0].score - results[1].score
            gap_bonus = min(gap * 0.2, 0.15)  # Up to 15% bonus
        else:
            gap_bonus = 0.0

        # Bonus for brand/overview queries with brochure results
        query_type_bonus = 0.0
        if query_type == "brand_overview":
            # Check if top results are from brochure (expected for brand queries)
            brochure_count = sum(1 for r in results[:3] if r.document_type == "brochure")
            if brochure_count >= 2:
                # Good match: brand query with brochure results
                query_type_bonus = 0.10  # +10% confidence boost
                logger.debug("Brand/overview query with %d brochure results, adding %.2f bonus",
                           brochure_count, query_type_bonus)

        confidence = min(base_confidence + gap_bonus + query_type_bonus, 1.0)

        logger.debug(
            "Confidence: top_score=%.4f, base=%.4f, gap_bonus=%.4f, query_type_bonus=%.4f, final=%.4f",
            top_score, base_confidence, gap_bonus, query_type_bonus, confidence
        )

        return confidence


# Singleton instance for HybridSearch (avoids re-initializing embeddings)
_search_instance: Optional[HybridSearch] = None


def get_hybrid_search() -> HybridSearch:
    """Get or create singleton HybridSearch instance.

    This avoids re-initializing embedding models on every search,
    significantly improving latency.
    """
    global _search_instance
    if _search_instance is None:
        _search_instance = HybridSearch()
    return _search_instance

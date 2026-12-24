#!/usr/bin/env python3
"""Ingest structured JSON product data into Qdrant.

This script ingests vision-extracted JSON data (from PDFs processed
by vision models like GPT-4V or Gemini Vision) into the Qdrant
vector database with proper chunking and metadata.

Usage:
    python scripts/ingest_json.py --json-file data/extracted/product_brochure.json
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import argparse
import json
import logging
from typing import Optional
from dataclasses import dataclass

from src.config.settings import settings
from src.ingestion.hybrid_indexer import HybridIndexer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class ExtractedChunk:
    """A chunk extracted from JSON data."""
    chunk_id: str
    text: str
    product_name: str
    document_type: str
    page_number: int
    access_level: str
    product_family: str
    version: str = "1.0"


def create_product_chunks(product: dict, source_file: str, document_type: str, access_level: str) -> list[ExtractedChunk]:
    """Create searchable chunks from a product entry.

    Creates multiple chunks per product:
    1. Overview chunk (name, description, category)
    2. Features chunk (all features listed)
    3. Specifications chunk (warranty, series, etc.)
    """
    chunks = []
    product_name = product.get("product_name", "Unknown")
    product_family = product.get("product_family", "Unknown")
    page_number = product.get("page_number", 1)

    # Normalize product name for chunk ID
    safe_name = product_name.lower().replace(" ", "_").replace("-", "_")

    # 1. Overview chunk - main product description
    overview_text = f"""Product: {product_name}
Brand Family: {product_family}
Category: {product.get('category', 'N/A')}
Sub-Category: {product.get('sub_category', 'N/A')}

Description: {product.get('description', 'No description available.')}"""

    chunks.append(ExtractedChunk(
        chunk_id=f"{safe_name}_overview",
        text=overview_text,
        product_name=product_name,
        document_type=document_type,
        page_number=page_number,
        access_level=access_level,
        product_family=product_family,
    ))

    # 2. Features chunk - list of features
    features = product.get("features", [])
    if features:
        features_text = f"""Product: {product_name}
Brand Family: {product_family}

Key Features:
"""
        for feature in features:
            features_text += f"• {feature}\n"

        chunks.append(ExtractedChunk(
            chunk_id=f"{safe_name}_features",
            text=features_text.strip(),
            product_name=product_name,
            document_type=document_type,
            page_number=page_number,
            access_level=access_level,
            product_family=product_family,
        ))

    # 3. Specifications chunk - warranty, series, etc.
    warranty = product.get("warranty_years")
    series = product.get("series")

    if warranty is not None or series is not None:
        specs_text = f"""Product: {product_name}
Brand Family: {product_family}
Category: {product.get('category', 'N/A')}

Specifications:
"""
        if warranty is not None:
            if warranty < 1:
                warranty_str = f"{int(warranty * 12)} months"
            else:
                warranty_str = f"{int(warranty)} years"
            specs_text += f"• Warranty: {warranty_str}\n"

        if series is not None:
            specs_text += f"• Series: {series}\n"

        chunks.append(ExtractedChunk(
            chunk_id=f"{safe_name}_specs",
            text=specs_text.strip(),
            product_name=product_name,
            document_type=document_type,
            page_number=page_number,
            access_level=access_level,
            product_family=product_family,
        ))

    return chunks


def create_brand_overview_chunks(data: dict) -> list[ExtractedChunk]:
    """Create chunks for brand family overviews."""
    chunks = []

    brand_families = data.get("brand_families", [])
    for brand in brand_families:
        brand_name = brand.get("name", "Unknown")
        safe_name = brand_name.lower().replace(" ", "_")

        text = f"""Acme Paints Brand: {brand_name}
Tier: {brand.get('tier', 'N/A')}

Description: {brand.get('description', 'No description available.')}

{brand_name} is part of the Acme Paints Paints product portfolio."""

        chunks.append(ExtractedChunk(
            chunk_id=f"brand_{safe_name}_overview",
            text=text,
            product_name=f"Acme Paints {brand_name}",
            document_type="brochure",
            page_number=2,
            access_level="public",
            product_family=brand_name,
        ))

    return chunks


def create_company_overview_chunk(data: dict) -> ExtractedChunk:
    """Create a chunk for company overview."""
    overview = data.get("brand_overview", {})

    text = f"""Acme Paints Paints - Company Overview

{overview.get('company', 'Acme Paints Paints')} is part of {overview.get('parent', 'Acme Group Group')}.

Tagline: {overview.get('tagline', 'Choose the right paint for your home')}

Contact Information:
• Phone: {overview.get('contact', {}).get('phone', 'N/A')}
• Email: {overview.get('contact', {}).get('email', 'N/A')}
• Website: {overview.get('contact', {}).get('website', 'N/A')}

Registered Office: {overview.get('address', 'N/A')}

Acme Paints offers a comprehensive range of paints including:
- One: Luxury range for refined taste
- Calista: Premium range for performance
- Style: Economy range for superior value
- Allwood: Wood finishes
- Alldry: Waterproofing solutions
- Prime: Institutional products"""

    return ExtractedChunk(
        chunk_id="acme_paints_company_overview",
        text=text,
        product_name="Acme Paints Paints",
        document_type="brochure",
        page_number=1,
        access_level="public",
        product_family="General",
    )


def _is_flipbook_source(source_file: str) -> bool:
    """Check if the source file name indicates a flipbook document."""
    lowered = source_file.lower()
    return "flipbook" in lowered or "flip book" in lowered


def create_section_chunks(
    sections: list,
    source_file: str,
    document_type: str,
    access_level: str,
) -> list[ExtractedChunk]:
    """Create chunks from section-style JSON (vision output).

    Each section becomes a chunk, typically one per page.
    """
    chunks = []
    doc_stem = Path(source_file).stem
    product_name = doc_stem.replace("_", " ").strip() or "Acme Paints Flipbook"

    product_family = "Prime" if "prime" in doc_stem.lower() else "Flipbook"

    for idx, section in enumerate(sections):
        page_number = section.get("page_number", idx + 1)
        title = section.get("title")
        content = section.get("content", "")
        if title:
            text = f"## {title}\n{content}".strip()
        else:
            text = str(content).strip()

        if not text:
            continue

        safe_doc = doc_stem.replace(" ", "_").lower()
        chunk_id = f"{safe_doc}_p{int(page_number):03d}"

        chunks.append(
            ExtractedChunk(
                chunk_id=chunk_id,
                text=text,
                product_name=product_name,
                document_type=document_type,
                page_number=page_number,
                access_level=access_level,
                product_family=product_family,
            )
        )

    return chunks


def ingest_json_file(json_path: Path, indexer: HybridIndexer) -> int:
    """Ingest a JSON file into Qdrant.

    Args:
        json_path: Path to the JSON file.
        indexer: HybridIndexer instance.

    Returns:
        Number of chunks indexed.
    """
    logger.info("Loading JSON file: %s", json_path)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    source_file = data.get("source_file", json_path.name)
    document_type = data.get("document_type", "brochure")
    access_level = data.get("access_level", "public")

    # Flipbook JSONs should always be treated as flipbook docs (dealer restricted)
    # Allow explicit competitor flipbook type to pass through unchanged
    if _is_flipbook_source(source_file) and document_type != "flipbook_competitor":
        document_type = "flipbook"
        access_level = settings.ACCESS_LEVEL_DEALER_RESTRICTED

    logger.info("Source: %s, Type: %s, Access: %s", source_file, document_type, access_level)

    all_chunks = []

    sections = data.get("sections", [])
    products = data.get("products", [])

    # If this JSON has sections and no products, treat it as a section-based document (e.g., flipbook)
    if sections and not products:
        section_chunks = create_section_chunks(sections, source_file, document_type, access_level)
        all_chunks.extend(section_chunks)
        logger.info("Created %d section chunks", len(section_chunks))
    else:
        # 1. Company overview
        company_chunk = create_company_overview_chunk(data)
        all_chunks.append(company_chunk)
        logger.info("Created company overview chunk")

        # 2. Brand family overviews
        brand_chunks = create_brand_overview_chunks(data)
        all_chunks.extend(brand_chunks)
        logger.info("Created %d brand overview chunks", len(brand_chunks))

        # 3. Product chunks
        for product in products:
            product_chunks = create_product_chunks(product, source_file, document_type, access_level)
            all_chunks.extend(product_chunks)

    if sections and not products:
        logger.info("Created %d total chunks from %d sections", len(all_chunks), len(sections))
    else:
        logger.info("Created %d total chunks from %d products", len(all_chunks), len(products))

    # Convert to indexer format
    from src.ingestion.chunker import Chunk

    # Generate document ID from source file
    doc_id = source_file.replace(".pdf", "").replace(" ", "_").lower()

    indexer_chunks = []
    for i, chunk in enumerate(all_chunks):
        indexer_chunks.append(Chunk(
            chunk_id=chunk.chunk_id,
            document_id=doc_id,
            text=chunk.text,
            product_name=chunk.product_name,
            document_type=chunk.document_type,
            page_number=chunk.page_number,
            chunk_sequence=i,
            access_level=chunk.access_level,
            product_family=chunk.product_family,
            version=chunk.version,
        ))

    # Index chunks
    logger.info("Indexing %d chunks...", len(indexer_chunks))
    indexed = indexer.index_chunks(indexer_chunks)

    return indexed


def main():
    """Main ingestion function."""
    parser = argparse.ArgumentParser(
        description="Ingest vision-extracted JSON data into Qdrant"
    )
    parser.add_argument(
        "--json-file",
        type=Path,
        required=True,
        help="Path to the JSON file to ingest",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate collection (delete existing data)",
    )
    args = parser.parse_args()

    if not args.json_file.exists():
        logger.error("JSON file not found: %s", args.json_file)
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("Acme Paints Product Bot - JSON Data Ingestion")
    logger.info("=" * 60)
    logger.info("JSON File: %s", args.json_file)

    # Initialize indexer
    logger.info("Initializing HYBRID indexer...")
    indexer = HybridIndexer()
    logger.info("Connected to Qdrant: %s (%s)", indexer.connection_info, indexer.connection_mode)

    # Create/recreate collection if needed
    if args.recreate:
        logger.warning("Recreating collection (deleting existing data)...")
        indexer.create_collection(recreate=True)
    else:
        # Ensure collection exists
        indexer.create_collection(recreate=False)

    # Ingest the JSON file
    indexed = ingest_json_file(args.json_file, indexer)

    # Print summary
    stats = indexer.get_collection_stats()
    logger.info("=" * 60)
    logger.info("Ingestion Complete!")
    logger.info("=" * 60)
    logger.info("Chunks indexed: %d", indexed)
    logger.info("Collection stats: %s", stats)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

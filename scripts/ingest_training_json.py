#!/usr/bin/env python3
"""Ingest training document JSON into Qdrant.

This script ingests vision-extracted training/presentation content
into the Qdrant vector database.

Usage:
    python scripts/ingest_training_json.py --json-file data/extracted/speak_acmesales.json
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import argparse
import json
import logging
import re

from src.config.settings import settings
from src.ingestion.hybrid_indexer import HybridIndexer
from src.ingestion.chunker import Chunk

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Known Acme Paints product patterns for extraction
# Format: "Product Name (product_code)" e.g., "Calista Ever Clear (942005)"
PRODUCT_CODE_PATTERN = re.compile(
    r'([A-Z][a-zA-Z\s]+(?:One|Calista|Style|Allwood|Alldry|Prime)[a-zA-Z\s]*)\s*\((\d{6})\)',
    re.IGNORECASE
)

# Alternative patterns for products mentioned without codes
PRODUCT_NAME_PATTERNS = [
    # One brand products
    r'One\s+(?:Pure\s+)?(?:Elegance|Legend|True\s+Life|True\s+Vision|Dream\s+(?:Effects|Marble|Texture|Duracoat)|Timeless\s+(?:Stone|Clay|Natura)|Pro\s+(?:Smooth|Primer))',
    # Calista brand products
    r'Calista\s+(?:Ever\s+(?:Stay|Wash|Clear|Clear\s+Matte)|Neo\s*Star(?:\s+Shine)?|Perfect\s+Choice|Sparkle(?:\s+(?:Gloss|Satin))?\s*(?:Enamel)?|Pro\s+White)',
    # Style brand products
    r'Style\s+(?:Color\s+(?:Fresh|Smart(?:\s+Shine)?)|Power\s+(?:Bright(?:\s+Shine)?|Fit)|Super\s+(?:Bright|Smooth)\s+Distemper|Pro\s+Hide|Perfect\s+Start|Cover\s+Max)',
    # Allwood brand products
    r'Allwood\s+(?:Italian\s+PU\s+(?:Clear|White)\s+(?:Sealer|Matte|Gloss)|PU\s+(?:Interior|Exterior)|Melamine(?:\s+Ultra\s+Clear)?|NC\s+Sanding|Softtouch|Wood\s+(?:Stain|Filler)|Excel\s+One)',
    # Alldry brand products
    r'Alldry\s+(?:Wall(?:in)?|Roof|Walfix|Salt\s+Seal|Total2k|Crack\s+Master|Repair\s+Master)',
]

COMPILED_PRODUCT_PATTERNS = [re.compile(p, re.IGNORECASE) for p in PRODUCT_NAME_PATTERNS]


def extract_product_names(content: str, title: str = None) -> list[str]:
    """Extract product names from content text.

    Looks for:
    1. Product names with codes: "Calista Ever Clear (942005)"
    2. Known product name patterns
    3. Falls back to title if valid

    Args:
        content: The text content to search.
        title: Optional title field.

    Returns:
        List of extracted product names.
    """
    products = set()

    # 1. Extract products with codes (most reliable)
    for match in PRODUCT_CODE_PATTERN.finditer(content):
        product_name = match.group(1).strip()
        # Clean up the name
        product_name = re.sub(r'\s+', ' ', product_name)
        if len(product_name) > 3:
            products.add(product_name)

    # 2. Extract using known patterns
    for pattern in COMPILED_PRODUCT_PATTERNS:
        for match in pattern.finditer(content):
            product_name = match.group(0).strip()
            product_name = re.sub(r'\s+', ' ', product_name)
            if len(product_name) > 3:
                products.add(product_name)

    # 3. If title is valid and not "null", add it
    if title and title.lower() not in ('null', 'none', ''):
        # Check if title looks like a product or category name
        if any(brand in title for brand in ['One', 'Calista', 'Style', 'Allwood', 'Alldry', 'Interior', 'Exterior', 'Wood', 'Enamel', 'Colorants']):
            products.add(title)

    return list(products)


def determine_product_family(products: list[str], content: str) -> str:
    """Determine product family from extracted products or content.

    Args:
        products: List of extracted product names.
        content: Content text.

    Returns:
        Product family name.
    """
    # Check products first
    all_text = ' '.join(products) + ' ' + content

    if any(x in all_text for x in ['One Pure', 'One Dream', 'One True', 'One Timeless', 'One Pro']):
        return "One"
    elif any(x in all_text for x in ['Calista Ever', 'Calista Neo', 'Calista Perfect', 'Calista Sparkle', 'Calista Pro']):
        return "Calista"
    elif any(x in all_text for x in ['Style Color', 'Style Power', 'Style Super', 'Style Pro', 'Style Cover', 'Style Perfect']):
        return "Style"
    elif any(x in all_text for x in ['Allwood', 'Wood Finishes', 'Melamine', 'PU Interior', 'PU Exterior']):
        return "Allwood"
    elif any(x in all_text for x in ['Alldry', 'Water Proofing', 'Waterproofing']):
        return "Alldry"
    elif 'Interior Category' in content:
        return "Interior"
    elif 'Exterior Category' in content:
        return "Exterior"
    elif 'Enamel Category' in content:
        return "Enamel"
    elif 'Colorants' in content:
        return "Colorants"
    else:
        return "Training"


def determine_document_type(content: str, base_type: str) -> str:
    """Determine more specific document type from content.

    Args:
        content: Content text.
        base_type: Base document type from JSON.

    Returns:
        Document type (training, pricing, etc.).
    """
    content_lower = content.lower()

    # Check for pricing content
    if any(x in content_lower for x in ['price list', 'prices in ₹', 'mrp', 'dpl', 'dealer price']):
        return "pricing"
    elif any(x in content_lower for x in ['warranty', 'guarantee', 'terms and conditions']):
        return "warranty"
    else:
        return base_type


def create_training_chunks(data: dict) -> list[Chunk]:
    """Create searchable chunks from training document sections.

    ENHANCED: Extracts product names from content for better semantic search.

    Args:
        data: Parsed JSON data with sections.

    Returns:
        List of Chunk objects ready for indexing.
    """
    source_file = data.get("source_file", "unknown.pdf")
    base_document_type = data.get("document_type", "training")
    access_level = data.get("access_level", "internal_only")

    # Generate document ID
    doc_id = source_file.replace(".pdf", "").replace(" ", "_").replace("-", "_").lower()

    chunks = []
    sections = data.get("sections", [])

    for i, section in enumerate(sections):
        page_number = section.get("page_number", 1)
        title = section.get("title", "")
        content = section.get("content", "")
        content_type = section.get("content_type", "text")

        # Handle "null" title strings
        if title and title.lower() in ('null', 'none'):
            title = ""

        # Skip empty sections
        if not content.strip():
            continue

        # ENHANCED: Extract product names from content
        extracted_products = extract_product_names(content, title)

        # Create product_name field - join multiple products with comma
        if extracted_products:
            product_name = ", ".join(sorted(extracted_products)[:5])  # Limit to 5 products
            logger.debug("Page %d: Extracted products: %s", page_number, product_name)
        else:
            product_name = title if title else f"Training Page {page_number}"

        # Determine product family
        product_family = determine_product_family(extracted_products, content)

        # Determine document type (may override to 'pricing' for price tables)
        document_type = determine_document_type(content, base_document_type)

        # Create chunk ID using first product or page number
        safe_id = (extracted_products[0] if extracted_products else f"page_{page_number}")
        safe_id = safe_id.lower().replace(" ", "_")[:30]
        chunk_id = f"{doc_id}_{safe_id}_{page_number}"

        # Build chunk text
        text = content
        if title and not content.startswith(f"## {title}"):
            text = f"## {title}\n\n{content}"

        chunks.append(Chunk(
            chunk_id=chunk_id,
            document_id=doc_id,
            text=text,
            product_name=product_name,
            document_type=document_type,
            page_number=page_number,
            chunk_sequence=i,
            access_level=access_level,
            product_family=product_family,
            version="1.0",
        ))

        # Log pricing chunks for verification
        if document_type == "pricing":
            logger.info("Page %d: PRICING chunk - Products: %s, Family: %s",
                       page_number, product_name[:50], product_family)

    return chunks


def delete_existing_document(indexer: HybridIndexer, doc_id: str) -> int:
    """Delete existing chunks for a document before re-ingesting.

    Args:
        indexer: HybridIndexer instance.
        doc_id: Document ID to delete.

    Returns:
        Number of chunks deleted.
    """
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    try:
        # Count existing chunks
        result = indexer.client.scroll(
            collection_name=indexer.collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=doc_id),
                    )
                ]
            ),
            limit=1000,
            with_payload=False,
        )
        existing_count = len(result[0])

        if existing_count > 0:
            logger.info("Deleting %d existing chunks for document: %s", existing_count, doc_id)
            indexer.client.delete(
                collection_name=indexer.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=doc_id),
                        )
                    ]
                ),
            )

        return existing_count

    except Exception as e:
        logger.warning("Error deleting existing document: %s", e)
        return 0


def main():
    """Main ingestion function."""
    parser = argparse.ArgumentParser(
        description="Ingest training document JSON into Qdrant"
    )
    parser.add_argument(
        "--json-file",
        type=Path,
        required=True,
        help="Path to the JSON file to ingest",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace existing document chunks",
    )
    args = parser.parse_args()

    if not args.json_file.exists():
        logger.error("JSON file not found: %s", args.json_file)
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("Acme Paints - Training Document Ingestion")
    logger.info("=" * 60)
    logger.info("JSON File: %s", args.json_file)

    # Load JSON
    with open(args.json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    logger.info("Source: %s", data.get("source_file"))
    logger.info("Document Type: %s", data.get("document_type"))
    logger.info("Access Level: %s", data.get("access_level"))
    logger.info("Total Pages: %d", data.get("total_pages", 0))
    logger.info("Extracted Sections: %d", data.get("extracted_sections", 0))

    # Initialize indexer
    logger.info("Initializing HYBRID indexer...")
    indexer = HybridIndexer()
    logger.info("Connected to Qdrant: %s", indexer.connection_info)

    # Generate doc_id
    source_file = data.get("source_file", "unknown.pdf")
    doc_id = source_file.replace(".pdf", "").replace(" ", "_").replace("-", "_").lower()

    # Delete existing if requested
    if args.replace:
        deleted = delete_existing_document(indexer, doc_id)
        logger.info("Deleted %d existing chunks", deleted)

    # Create chunks
    chunks = create_training_chunks(data)
    logger.info("Created %d chunks from training document", len(chunks))

    # Index chunks
    logger.info("Indexing chunks...")
    indexed = indexer.index_chunks(chunks)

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

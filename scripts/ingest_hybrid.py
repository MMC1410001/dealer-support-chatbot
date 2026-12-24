#!/usr/bin/env python3
"""Hybrid PDF ingestion script for Acme Paints Product Bot.

Uses hybrid indexing with both dense (Gemini) and sparse (BM25) vectors
for improved search accuracy.

Usage:
    python scripts/ingest_hybrid.py [--pdf-dir PATH] [--limit N] [--recreate]
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import argparse
import logging

from src.config.settings import settings
from src.ingestion.pdf_processor import PDFProcessor
from src.ingestion.chunker import DocumentChunker
from src.ingestion.hybrid_indexer import HybridIndexer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Main hybrid ingestion function."""
    parser = argparse.ArgumentParser(
        description="Ingest PDFs with hybrid (dense + sparse) vectors"
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=None,
        help="Directory containing PDF files",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of PDFs to process (for testing)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate collection (delete existing data)",
    )
    args = parser.parse_args()

    # Determine PDF directory
    pdf_dir = args.pdf_dir
    if pdf_dir is None:
        possible_dirs = [
            settings.PDF_DIR,
            project_root.parent / "AcmeProductBotpdfs",
            project_root / "data" / "pdfs",
        ]
        for d in possible_dirs:
            if d.exists() and list(d.glob("*.pdf")):
                pdf_dir = d
                break

    if pdf_dir is None or not pdf_dir.exists():
        logger.error("PDF directory not found. Please specify with --pdf-dir")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("Acme Paints Product Bot - HYBRID PDF Ingestion")
    logger.info("=" * 60)
    logger.info("PDF Directory: %s", pdf_dir)
    logger.info("Vector Type: HYBRID (Dense Gemini + Sparse BM25)")

    # Show Qdrant connection info
    if settings.use_remote_qdrant:
        logger.info("Qdrant Mode: REMOTE")
        logger.info("Qdrant URL: %s", settings.QDRANT_URL)
    else:
        logger.info("Qdrant Mode: LOCAL")
        logger.info("Qdrant Path: %s", settings.QDRANT_PATH)

    logger.info("Collection: %s", settings.QDRANT_COLLECTION_NAME)
    if args.limit:
        logger.info("Limit: %d PDFs", args.limit)
    logger.info("=" * 60)

    # Initialize components
    logger.info("Initializing PDF processor...")
    processor = PDFProcessor()

    logger.info("Initializing document chunker...")
    chunker = DocumentChunker()

    logger.info("Initializing HYBRID indexer (Dense + Sparse)...")
    indexer = HybridIndexer()
    logger.info(
        "Connected to Qdrant: %s (%s)", indexer.connection_info, indexer.connection_mode
    )

    # Create collection with hybrid config
    if args.recreate:
        logger.warning("Recreating collection (deleting existing data)...")
    indexer.create_collection(recreate=args.recreate)

    # Process PDFs
    logger.info("Processing PDFs...")
    documents = processor.process_directory(pdf_dir, limit=args.limit)

    if not documents:
        logger.error("No documents processed!")
        sys.exit(1)

    logger.info("Processed %d documents", len(documents))

    # Chunk documents
    logger.info("Chunking documents...")
    chunks = chunker.chunk_documents(documents)

    if not chunks:
        logger.error("No chunks created!")
        sys.exit(1)

    logger.info("Created %d chunks", len(chunks))

    # Index chunks with HYBRID vectors
    logger.info("Indexing chunks with HYBRID vectors (Dense + BM25)...")
    indexed = indexer.index_chunks(chunks)

    # Print summary
    stats = indexer.get_collection_stats()
    logger.info("=" * 60)
    logger.info("HYBRID Ingestion Complete!")
    logger.info("=" * 60)
    logger.info("Documents processed: %d", len(documents))
    logger.info("Chunks created: %d", len(chunks))
    logger.info("Chunks indexed: %d", indexed)
    logger.info("Vector types: Dense (Gemini) + Sparse (BM25)")
    logger.info("Collection stats: %s", stats)
    logger.info("=" * 60)

    # Print document summary
    logger.info("\nDocument Summary:")
    for doc in documents:
        logger.info(
            "  - %s (%s, %d pages, %s, family=%s)",
            doc.product_name,
            doc.document_type,
            doc.total_pages,
            doc.access_level,
            doc.product_family,
        )


if __name__ == "__main__":
    main()

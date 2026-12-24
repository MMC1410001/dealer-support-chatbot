#!/usr/bin/env python3
"""Extract content from large PDFs using vision model.

This script extracts text and structured data from PDFs that are
too large or image-heavy for standard OCR. It uses Gemini Vision
to process pages in batches.

FEATURES:
- Incremental saving after every page (never loses data)
- Resume capability (can continue from where it left off)
- Robust error handling

Usage:
    python scripts/extract_pdf_vision.py --pdf-file <path> --output <json_path>
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import argparse
import json
import logging
import base64
import time
from typing import Optional
from dataclasses import dataclass, asdict

import fitz  # PyMuPDF
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from src.config.settings import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class ExtractedPage:
    """Content extracted from a single page."""
    page_number: int
    title: Optional[str]
    content_type: str  # text, table, image, diagram, mixed
    main_content: str
    bullet_points: list[str]
    tables: list[dict]
    notes: Optional[str]


EXTRACTION_PROMPT = """You are extracting content from a training document page for Acme Paints Paints.

Analyze this page and extract ALL text content, including:
1. Any titles or headings
2. Main body text (preserve formatting)
3. Bullet points or lists
4. Table data (as structured data)
5. Text from diagrams or charts
6. Speaker notes or footer text

Respond in this JSON format:
{
    "title": "page title or null",
    "content_type": "text|table|image|diagram|mixed",
    "main_content": "all main text content from the page",
    "bullet_points": ["point 1", "point 2"],
    "tables": [{"headers": ["col1", "col2"], "rows": [["val1", "val2"]]}],
    "notes": "any footer/notes text or null"
}

IMPORTANT:
- Extract ALL visible text, don't summarize
- For tables, capture all data exactly
- For comparison tables (competitive analysis), capture all brands and values
- Preserve product names, codes, and technical specs exactly
- If page is mostly an image with no text, set content_type to "image" and describe what you see
- Always use strings for all values, never null in arrays
"""


class VisionPDFExtractor:
    """Extract PDF content using Gemini Vision."""

    def __init__(self, model_name: str = "gemini-2.0-flash"):
        """Initialize the extractor."""
        self.model_name = model_name
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.0,
            max_tokens=4096,
        )
        logger.info("Initialized VisionPDFExtractor with model: %s", self.model_name)

    def extract_page(self, page_image_base64: str, page_number: int) -> ExtractedPage:
        """Extract content from a single page image."""
        try:
            message = HumanMessage(
                content=[
                    {"type": "text", "text": EXTRACTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{page_image_base64}"},
                    },
                ]
            )

            response = self.llm.invoke([message])
            response_text = response.content.strip()

            # Parse JSON response - handle markdown code blocks
            if response_text.startswith("```"):
                lines = response_text.split("\n")
                # Find the actual JSON content
                json_lines = []
                in_json = False
                for line in lines:
                    if line.startswith("```") and not in_json:
                        in_json = True
                        continue
                    elif line.startswith("```") and in_json:
                        break
                    elif in_json:
                        json_lines.append(line)
                response_text = "\n".join(json_lines)

            data = json.loads(response_text)

            # Safely extract values with defaults
            return ExtractedPage(
                page_number=page_number,
                title=data.get("title") if data.get("title") else None,
                content_type=data.get("content_type", "text") or "text",
                main_content=data.get("main_content", "") or "",
                bullet_points=data.get("bullet_points", []) or [],
                tables=data.get("tables", []) or [],
                notes=data.get("notes") if data.get("notes") else None,
            )

        except json.JSONDecodeError as e:
            logger.warning("Failed to parse JSON for page %d: %s", page_number, e)
            # Return raw text as fallback
            raw_text = response_text if 'response_text' in locals() else ""
            return ExtractedPage(
                page_number=page_number,
                title=None,
                content_type="text",
                main_content=raw_text,
                bullet_points=[],
                tables=[],
                notes=None,
            )
        except Exception as e:
            logger.error("Failed to extract page %d: %s", page_number, e)
            return ExtractedPage(
                page_number=page_number,
                title=None,
                content_type="error",
                main_content=f"Extraction failed: {e}",
                bullet_points=[],
                tables=[],
                notes=None,
            )


def page_to_section(page: ExtractedPage) -> Optional[dict]:
    """Convert a single ExtractedPage to a section dict.

    Returns None if the page has no meaningful content.
    """
    # Skip pages with no meaningful content
    if page.content_type == "error":
        return None
    if not page.main_content and not page.bullet_points and not page.tables:
        return None

    # Build section content
    content_parts = []

    if page.title:
        content_parts.append(f"## {page.title}")

    if page.main_content:
        content_parts.append(str(page.main_content))

    if page.bullet_points:
        for point in page.bullet_points:
            if point is not None:
                content_parts.append(f"• {point}")

    if page.tables:
        for table in page.tables:
            if not isinstance(table, dict):
                continue
            headers = table.get("headers", []) or []
            rows = table.get("rows", []) or []

            # Filter out None values and convert to strings
            if headers:
                clean_headers = [str(h) if h is not None else "" for h in headers]
                if clean_headers:
                    content_parts.append("| " + " | ".join(clean_headers) + " |")
                    content_parts.append("| " + " | ".join(["---"] * len(clean_headers)) + " |")

            for row in rows:
                if row is not None and isinstance(row, (list, tuple)):
                    clean_row = [str(v) if v is not None else "" for v in row]
                    content_parts.append("| " + " | ".join(clean_row) + " |")

    if page.notes:
        content_parts.append(f"Notes: {page.notes}")

    section_text = "\n".join(content_parts)

    if section_text.strip():
        return {
            "page_number": page.page_number,
            "title": page.title,
            "content_type": page.content_type,
            "content": section_text,
        }
    return None


def save_progress(output_path: Path, source_file: str, sections: list, total_pages: int, last_page: int):
    """Save current progress to JSON file."""
    result = {
        "source_file": source_file,
        "document_type": "training",
        "access_level": "internal_only",
        "total_pages": total_pages,
        "last_extracted_page": last_page,
        "extracted_sections": len(sections),
        "sections": sections,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


def load_progress(output_path: Path) -> tuple[list, int]:
    """Load existing progress if available.

    Returns:
        Tuple of (sections list, last extracted page number)
    """
    if not output_path.exists():
        return [], 0

    try:
        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        sections = data.get("sections", [])
        last_page = data.get("last_extracted_page", 0)
        logger.info("Loaded existing progress: %d sections, last page %d", len(sections), last_page)
        return sections, last_page
    except Exception as e:
        logger.warning("Could not load existing progress: %s", e)
        return [], 0


def main():
    """Main extraction function."""
    parser = argparse.ArgumentParser(
        description="Extract content from PDFs using Gemini Vision"
    )
    parser.add_argument(
        "--pdf-file",
        type=Path,
        required=True,
        help="Path to the PDF file to extract",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON file path (default: data/extracted/<filename>.json)",
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=None,
        help="First page to extract (1-indexed). If not specified, resumes from last progress.",
    )
    parser.add_argument(
        "--end-page",
        type=int,
        default=None,
        help="Last page to extract (inclusive)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay between API calls in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start fresh, ignore any existing progress",
    )
    args = parser.parse_args()

    if not args.pdf_file.exists():
        logger.error("PDF file not found: %s", args.pdf_file)
        sys.exit(1)

    # Default output path
    if args.output is None:
        output_dir = project_root / "data" / "extracted"
        output_dir.mkdir(parents=True, exist_ok=True)
        args.output = output_dir / f"{args.pdf_file.stem}.json"

    logger.info("=" * 60)
    logger.info("Acme Paints - Vision PDF Extraction (with incremental save)")
    logger.info("=" * 60)
    logger.info("PDF File: %s", args.pdf_file)
    logger.info("Output: %s", args.output)

    # Open PDF to get total pages
    doc = fitz.open(args.pdf_file)
    total_pages = doc.page_count
    logger.info("Total pages in PDF: %d", total_pages)

    # Load existing progress or start fresh
    if args.fresh:
        sections = []
        last_page = 0
        logger.info("Starting fresh extraction")
    else:
        sections, last_page = load_progress(args.output)

    # Determine start page
    if args.start_page is not None:
        start_page = args.start_page
    else:
        start_page = last_page + 1  # Resume from next page

    # Determine end page
    end_page = args.end_page if args.end_page else total_pages
    end_page = min(end_page, total_pages)

    if start_page > end_page:
        logger.info("Extraction already complete! All pages processed.")
        doc.close()
        return

    logger.info("Extracting pages %d to %d", start_page, end_page)

    # Initialize extractor
    extractor = VisionPDFExtractor()

    # Extract pages one by one with incremental saving
    pages_extracted = 0
    errors = 0

    try:
        for page_num in range(start_page - 1, end_page):
            page = doc[page_num]

            # Render page to image
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better quality
            img_bytes = pix.tobytes("png")
            img_base64 = base64.b64encode(img_bytes).decode("utf-8")

            logger.info("Extracting page %d/%d...", page_num + 1, end_page)

            # Extract content
            extracted = extractor.extract_page(img_base64, page_num + 1)

            # Convert to section
            section = page_to_section(extracted)
            if section:
                sections.append(section)

            if extracted.content_type == "error":
                errors += 1

            pages_extracted += 1

            # SAVE AFTER EVERY PAGE
            save_progress(args.output, args.pdf_file.name, sections, total_pages, page_num + 1)

            # Progress update every 5 pages
            if (page_num + 1) % 5 == 0:
                logger.info(
                    "Progress: %d/%d pages extracted, %d sections saved",
                    page_num + 1, end_page, len(sections)
                )

            # Rate limit delay
            time.sleep(args.delay)

    except KeyboardInterrupt:
        logger.warning("Extraction interrupted! Progress saved up to page %d", page_num + 1)
    except Exception as e:
        logger.error("Extraction failed at page %d: %s", page_num + 1, e)
        logger.info("Progress saved. You can resume by running the script again.")
    finally:
        doc.close()

    logger.info("=" * 60)
    logger.info("Extraction Complete!")
    logger.info("=" * 60)
    logger.info("Pages extracted: %d", pages_extracted)
    logger.info("Sections saved: %d", len(sections))
    logger.info("Errors: %d", errors)
    logger.info("Output saved to: %s", args.output)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

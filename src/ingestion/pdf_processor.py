"""PDF text extraction with OCR fallback.

Uses PyMuPDF for text extraction and Tesseract OCR for image-heavy pages.
"""

import logging
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import fitz  # PyMuPDF

from src.config.settings import settings
from src.config.exceptions import PDFProcessingError, OCRError

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    """Content extracted from a single PDF page."""

    page_number: int  # 1-indexed
    text: str
    ocr_confidence: float = 1.0  # 1.0 for native text, 0-1 for OCR
    is_ocr: bool = False


@dataclass
class DocumentContent:
    """Content extracted from an entire PDF document."""

    file_path: Path
    document_id: str
    product_name: str
    document_type: str
    pages: list[PageContent] = field(default_factory=list)
    total_pages: int = 0
    access_level: str = "public"
    product_family: str = "unknown"  # allwood, calista, style, one, alldry, etc.
    version: str = "1.0"  # Document version from filename (e.g., "1.1", "2.1")

    @property
    def full_text(self) -> str:
        """Get concatenated text from all pages."""
        return "\n\n".join(page.text for page in self.pages if page.text.strip())

    @property
    def avg_ocr_confidence(self) -> float:
        """Get average OCR confidence across all pages."""
        if not self.pages:
            return 0.0
        return sum(p.ocr_confidence for p in self.pages) / len(self.pages)


class PDFProcessor:
    """Extract text content from PDF documents."""

    # Document type patterns for classification
    # Priority order matters: check filename patterns first, then content
    DOC_TYPE_PATTERNS = {
        # Flipbook must be detected before PIS/brochure to avoid mis-classification
        "flipbook": [r"flip\s*book", r"flipbook"],
        "pis": [r"information[-_\s]?sheet", r"pis"],  # Product Information Sheet
        "warranty": [r"warranty", r"guarantee"],
        "brochure": [r"brochure", r"catalogue", r"catalog"],
        "pricing": [r"price[-_\s]?list", r"pricing", r"mrp", r"dealer[-_\s]?price"],
        "tds": [r"technical[-_\s]?data[-_\s]?sheet", r"tds", r"specification"],
        "msds": [r"material[-_\s]?safety", r"msds", r"sds", r"safety[-_\s]?data"],
    }

    # Product family patterns for classification
    PRODUCT_FAMILIES = {
        "allwood": [r"allwood"],
        "calista": [r"calista"],
        "style": [r"style"],
        "one": [r"\bone\b"],  # Word boundary to avoid matching "one" in other words
        "alldry": [r"alldry", r"all[-_\s]?dry"],
        "speak": [r"speak"],
        "impressions": [r"impressions?"],
    }

    # Access level mapping by document type
    ACCESS_LEVELS = {
        "pricing": settings.ACCESS_LEVEL_INTERNAL_ONLY,
        "tds": settings.ACCESS_LEVEL_PUBLIC,
        "msds": settings.ACCESS_LEVEL_PUBLIC,
        "warranty": settings.ACCESS_LEVEL_PUBLIC,
        "pis": settings.ACCESS_LEVEL_PUBLIC,
        "brochure": settings.ACCESS_LEVEL_PUBLIC,
        "flipbook": settings.ACCESS_LEVEL_DEALER_RESTRICTED,
    }

    def __init__(self, ocr_enabled: bool = False):
        """Initialize PDF processor.

        Args:
            ocr_enabled: Whether to use OCR for image-heavy pages.
                        Disabled by default for MVP.
        """
        self.ocr_enabled = ocr_enabled

    def process_pdf(self, file_path: Path) -> DocumentContent:
        """Extract text content from a PDF file.

        Args:
            file_path: Path to the PDF file.

        Returns:
            DocumentContent with extracted text and metadata.

        Raises:
            PDFProcessingError: If PDF cannot be processed.
        """
        if not file_path.exists():
            raise PDFProcessingError(f"PDF file not found: {file_path}")

        try:
            doc = fitz.open(file_path)
        except Exception as e:
            raise PDFProcessingError(f"Failed to open PDF {file_path}: {e}")

        # Extract metadata from filename
        document_id = self._generate_document_id(file_path)
        product_name = self._extract_product_name(file_path)
        document_type = self._detect_document_type(file_path, "")
        product_family = self._extract_product_family(file_path)
        version = self._extract_version(file_path)

        pages: list[PageContent] = []

        try:
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()

                # Check if page has meaningful text
                if len(text.strip()) < 50 and self.ocr_enabled:
                    # Page might be image-heavy, try OCR
                    logger.debug(
                        "Page %d has little text, OCR would be needed",
                        page_num + 1,
                    )
                    # For MVP, just use whatever text we got
                    ocr_confidence = 0.5
                else:
                    ocr_confidence = 1.0

                pages.append(
                    PageContent(
                        page_number=page_num + 1,
                        text=text,
                        ocr_confidence=ocr_confidence,
                        is_ocr=False,
                    )
                )

            # Re-detect document type with full text
            full_text = "\n".join(p.text for p in pages[:3])  # First 3 pages
            document_type = self._detect_document_type(file_path, full_text)
            access_level = self.ACCESS_LEVELS.get(
                document_type, settings.ACCESS_LEVEL_PUBLIC
            )

            content = DocumentContent(
                file_path=file_path,
                document_id=document_id,
                product_name=product_name,
                document_type=document_type,
                pages=pages,
                total_pages=len(doc),
                access_level=access_level,
                product_family=product_family,
                version=version,
            )

            logger.info(
                "Processed PDF: %s (%d pages, type=%s, access=%s)",
                file_path.name,
                len(pages),
                document_type,
                access_level,
            )

            return content

        finally:
            doc.close()

    def _generate_document_id(self, file_path: Path) -> str:
        """Generate a document ID from filename.

        Format: snake_case from filename without extension.
        Example: "1.1 allwood-pu-interior.pdf" -> "allwood_pu_interior"
        """
        name = file_path.stem

        # Remove leading numbers and dots (e.g., "1.1 ")
        name = re.sub(r"^\d+\.?\d*\s*", "", name)

        # Convert to snake_case
        name = name.lower()
        name = re.sub(r"[^a-z0-9]+", "_", name)
        name = re.sub(r"_+", "_", name)
        name = name.strip("_")

        return name

    def _extract_product_name(self, file_path: Path) -> str:
        """Extract product name from filename.

        Example: "1.1 allwood-pu-interior-information-sheet.pdf"
                -> "Allwood PU Interior"
        """
        name = file_path.stem

        # Remove leading numbers and dots (e.g., "1.1 ", "2.1 ")
        name = re.sub(r"^\d+\.?\d*\s*", "", name)

        # Remove document type suffixes (comprehensive list)
        suffixes = [
            r"[-_\s]information[-_\s]?sheet",
            r"[-_\s]warranty[-_\s]?document",
            r"[-_\s]warranty",
            r"[-_\s]tds",
            r"[-_\s]msds",
            r"[-_\s]brochure",
            r"[-_\s]price[-_\s]?list",
            r"[-_\s]pricing",
            r"[-_\s]flipbook",
            r"[-_\s]flip\s*book",
            r"[-_\s]catalogue",
            r"[-_\s]catalog",
        ]
        for suffix in suffixes:
            name = re.sub(f"{suffix}$", "", name, flags=re.IGNORECASE)

        # Convert to title case
        name = name.replace("-", " ").replace("_", " ")
        name = " ".join(word.capitalize() for word in name.split())

        # Fix common abbreviations
        name = name.replace(" Pu ", " PU ")
        name = name.replace(" Nc ", " NC ")
        name = name.replace(" Hb ", " HB ")
        name = name.replace(" Acmesales ", " ACMESALES ")

        return name.strip()

    def _detect_document_type(self, file_path: Path, text: str) -> str:
        """Detect document type from filename and content.

        Args:
            file_path: Path to the PDF file.
            text: Extracted text content for analysis.

        Returns:
            Document type string.
        """
        filename_lower = file_path.name.lower()
        text_lower = text.lower()

        # Check filename first (priority order in DOC_TYPE_PATTERNS matters)
        for doc_type, patterns in self.DOC_TYPE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, filename_lower):
                    return doc_type

        # Check content only if filename doesn't match
        for doc_type, patterns in self.DOC_TYPE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return doc_type

        # Default to pis (product information sheet)
        return "pis"

    def _extract_product_family(self, file_path: Path) -> str:
        """Extract product family from filename.

        Example: "1.1 allwood-pu-interior-information-sheet.pdf" -> "allwood"

        Args:
            file_path: Path to the PDF file.

        Returns:
            Product family string or "unknown".
        """
        filename_lower = file_path.name.lower()

        for family, patterns in self.PRODUCT_FAMILIES.items():
            for pattern in patterns:
                if re.search(pattern, filename_lower):
                    return family

        return "unknown"

    def _extract_version(self, file_path: Path) -> str:
        """Extract document version from filename.

        Example: "1.1 allwood-pu-interior-information-sheet.pdf" -> "1.1"
                 "2.1 calista-warranty-document.pdf" -> "2.1"

        Args:
            file_path: Path to the PDF file.

        Returns:
            Version string or "1.0" as default.
        """
        filename = file_path.name

        # Match version pattern at start of filename (e.g., "1.1 ", "2.1 ", "10.2 ")
        match = re.match(r"^(\d+\.?\d*)\s", filename)
        if match:
            return match.group(1)

        return "1.0"

    def process_directory(
        self, directory: Path, limit: Optional[int] = None
    ) -> list[DocumentContent]:
        """Process all PDFs in a directory.

        Args:
            directory: Path to directory containing PDFs.
            limit: Maximum number of PDFs to process (for testing).

        Returns:
            List of DocumentContent objects.
        """
        if not directory.exists():
            raise PDFProcessingError(f"Directory not found: {directory}")

        pdf_files = sorted(directory.glob("*.pdf"))

        if limit:
            pdf_files = pdf_files[:limit]

        logger.info("Processing %d PDF files from %s", len(pdf_files), directory)

        results = []
        for pdf_file in pdf_files:
            try:
                content = self.process_pdf(pdf_file)
                results.append(content)
            except PDFProcessingError as e:
                logger.error("Failed to process %s: %s", pdf_file.name, e)
                continue

        return results

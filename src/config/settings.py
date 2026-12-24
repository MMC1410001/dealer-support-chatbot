"""Configuration settings for Acme Paints Product Bot.

All constants, thresholds, and configuration values are centralized here.
AI agents MUST use these constants instead of hardcoding values.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv


# Load environment variables
load_dotenv()


@dataclass
class Settings:
    """Application settings and constants."""

    # Project paths
    PROJECT_ROOT: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent
    )
    DATA_DIR: Path = field(default_factory=lambda: Path("data"))
    PDF_DIR: Path = field(default_factory=lambda: Path("data/pdfs"))
    QDRANT_PATH: Path = field(default_factory=lambda: Path("data/qdrant_db"))
    LOGS_DIR: Path = field(default_factory=lambda: Path("logs"))

    # API Configuration
    GOOGLE_API_KEY: str = field(
        default_factory=lambda: os.getenv("GOOGLE_API_KEY", "")
    )

    # Qdrant Configuration
    # Remote Qdrant server (preferred) - set QDRANT_URL env var or use default
    # Set QDRANT_URL="" to use local storage instead
    QDRANT_URL: str = field(
        default_factory=lambda: os.getenv("QDRANT_URL", "http://203.0.113.10:6333")
    )
    QDRANT_API_KEY: str = field(
        default_factory=lambda: os.getenv("QDRANT_API_KEY", "")
    )
    QDRANT_COLLECTION_NAME: str = field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION_NAME", "acme_paints_products")
    )
    QDRANT_TIMEOUT: int = 120  # Connection timeout in seconds (increased for slow networks)
    EMBEDDING_DIMENSION: int = 3072  # gemini-embedding-001 outputs 3072 dims

    @property
    def use_remote_qdrant(self) -> bool:
        """Check if remote Qdrant should be used."""
        return bool(self.QDRANT_URL and self.QDRANT_URL.strip())

    # Chunking Configuration
    CHUNK_SIZE: int = 384  # Tokens (256-384 range per architecture)
    CHUNK_OVERLAP: int = 77  # ~20% overlap

    # Model Configuration
    EMBEDDING_MODEL: str = "models/gemini-embedding-001"  # Updated: embedding-001 was deprecated
    LLM_MODEL: str = "gemini-2.5-flash"  # Updated from gemini-2.0-flash
    SMALLTALK_LLM_MODEL: str = "gemini-2.0-flash"  # Fast/cheap for greeting detection
    LLM_TEMPERATURE: float = 0.1  # Low temperature for factual responses
    LLM_MAX_OUTPUT_TOKENS: int = 1024  # Max tokens in response


    # Confidence Thresholds (CRITICAL - never hardcode these)
    # Note: 0.60 threshold works better with Gemini embeddings which tend to have
    # lower similarity scores than other embedding models. Lowered from 0.65 to 0.60
    # because valid data was being rejected at 63% confidence.
    RETRIEVAL_CONFIDENCE_THRESHOLD: float = 0.60
    RETRIEVAL_CONFIDENCE_THRESHOLD_COMPETITOR: float = 0.50
    LLM_CONFIDENCE_THRESHOLD: float = 0.8
    COMBINED_CONFIDENCE_HIGH: float = 0.8
    COMBINED_CONFIDENCE_LOW: float = 0.60  # Lowered from 0.65 to match RETRIEVAL_CONFIDENCE_THRESHOLD

    # Retrieval Configuration
    TOP_K_RESULTS: int = 5
    SEARCH_TYPE: Literal["similarity", "mmr", "hybrid"] = "hybrid"

    # OCR Configuration
    OCR_CONFIDENCE_THRESHOLD: float = 0.6  # Minimum confidence for OCR text

    # Retry Configuration (for external APIs)
    MAX_RETRIES: int = 3
    RETRY_MIN_WAIT: int = 2  # seconds
    RETRY_MAX_WAIT: int = 8  # seconds

    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # Access Levels
    ACCESS_LEVEL_PUBLIC: str = "public"
    ACCESS_LEVEL_DEALER_RESTRICTED: str = "dealer_restricted"
    ACCESS_LEVEL_INTERNAL_ONLY: str = "internal_only"

    # Document Types
    DOC_TYPE_TDS: str = "tds"
    DOC_TYPE_MSDS: str = "msds"
    DOC_TYPE_BROCHURE: str = "brochure"
    DOC_TYPE_PRICING: str = "pricing"
    DOC_TYPE_WARRANTY: str = "warranty"
    DOC_TYPE_PIS: str = "pis"  # Product Information Sheet

    # Personas
    PERSONA_DEALER: str = "dealer"
    PERSONA_INTERNAL: str = "internal"

    def __post_init__(self) -> None:
        """Initialize paths relative to project root."""
        self.DATA_DIR = self.PROJECT_ROOT / self.DATA_DIR
        self.PDF_DIR = self.PROJECT_ROOT / self.PDF_DIR
        self.QDRANT_PATH = self.PROJECT_ROOT / self.QDRANT_PATH
        self.LOGS_DIR = self.PROJECT_ROOT / self.LOGS_DIR

        # Create directories if they don't exist
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.PDF_DIR.mkdir(parents=True, exist_ok=True)
        self.QDRANT_PATH.mkdir(parents=True, exist_ok=True)
        self.LOGS_DIR.mkdir(parents=True, exist_ok=True)


# Singleton instance
settings = Settings()

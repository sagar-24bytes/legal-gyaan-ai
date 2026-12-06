"""
Centralized Configuration for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 10.1).

Owned by Ojasvi.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


_BACKEND_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """
    Project settings loaded from environment variables and .env file.
    All defaults match the frozen Master Implementation Plan v1.1 and v2.0.
    """
    model_config = SettingsConfigDict(
        env_file=(
            str(_REPO_ROOT / ".env"),
            str(_BACKEND_ROOT / ".env"),
            ".env",
        ),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application Environment
    APP_ENV: str = "development"

    # Local Storage Paths (Master Plan §10.1)
    # Default relative paths match Master Plan §10.1 specification
    DATA_DIR: str = "./backend/data"
    CHROMA_DIR: str = "./backend/data/chroma"
    SQLITE_PATH: str = "./backend/data/app.db"
    UPLOAD_DIR: str = "./backend/data/uploads"

    # SQLite Concurrency & Lock Timeout (Task O-Integration-06A)
    SQLITE_BUSY_TIMEOUT_S: float = 15.0

    @property
    def repo_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    def _resolve_storage_path(self, value: str) -> Path:
        candidate = Path(value).expanduser()
        return (candidate if candidate.is_absolute() else self.repo_root / candidate).resolve()

    @property
    def resolved_data_dir(self) -> Path:
        """Resolve DATA_DIR cleanly against repo_root if relative."""
        return self._resolve_storage_path(self.DATA_DIR)

    @property
    def resolved_chroma_dir(self) -> Path:
        """Resolve CHROMA_DIR cleanly against repo_root if relative."""
        return self._resolve_storage_path(self.CHROMA_DIR)

    @property
    def resolved_sqlite_path(self) -> Path:
        """Resolve SQLITE_PATH cleanly against repo_root if relative."""
        return self._resolve_storage_path(self.SQLITE_PATH)

    @property
    def resolved_upload_dir(self) -> Path:
        """Resolve UPLOAD_DIR cleanly against repo_root if relative."""
        return self._resolve_storage_path(self.UPLOAD_DIR)

    # Ollama LLM Configuration (Master Plan §2.3, §10.1)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:7b"
    OLLAMA_NUM_CTX: int = 4096
    OLLAMA_TIMEOUT_S: float = 120.0

    # Local Embeddings (Master Plan §2.4, §10.1)
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DEVICE: str = "cpu"

    # Chunking & Retrieval Parameters (Master Plan §6.3, §6.6, §10.1)
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120
    TOP_K: int = 5
    RETRIEVAL_MIN_SCORE: float | None = None

    # Ingestion & Upload Limits (Master Plan §6.1, §10.1)
    MAX_UPLOAD_MB: int = 10
    MAX_PASTE_CHARS: int = 100000
    MAX_PDF_PAGES: int = 100
    MAX_OCR_PAGES: int = 30
    MAX_IMAGE_MEGAPIXELS: int = 25

    # Webpage Extraction Limits (Master Plan §6.1.E, §10.1)
    URL_TIMEOUT_S: int = 10
    URL_MAX_BYTES: int = 2000000
    URL_MAX_REDIRECTS: int = 3

    # Answering & Verification Rules (Master Plan §7.4, §7.6, §10.1)
    MAX_QUESTION_CHARS: int = 1000
    MAX_RETRIES: int = 1
    LLM_SUFFICIENCY_CHECK: bool = True
    LLM_SUPPORT_CHECK: bool = True

    # OCR Engine Path (Master Plan §10.1)
    TESSERACT_CMD: str = r"C:/Program Files/Tesseract-OCR/tesseract.exe"

    # Security & Rate Limiting (Master Plan §8.6, §10.1)
    ACCESS_TOKEN: str = "replace-with-a-long-random-value"
    ALLOWED_ORIGINS: str = "http://localhost:5173,https://your-app.vercel.app"
    RATE_LIMIT_PER_MIN: int = 20

    # Concurrency Lock Timeout (Master Plan §8.7)
    LLM_SEMAPHORE_TIMEOUT_S: float = 30.0

    @property
    def allowed_origins_list(self) -> list[str]:
        """Return ALLOWED_ORIGINS parsed as a list of strings."""
        return [
            origin.strip()
            for origin in self.ALLOWED_ORIGINS.split(",")
            if origin.strip()
        ]


# Singleton instance for application-wide imports
settings = Settings()


def get_settings() -> Settings:
    """Return the application settings instance."""
    return settings

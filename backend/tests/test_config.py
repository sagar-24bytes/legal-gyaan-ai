"""
Unit tests for Task F-02: Centralized Configuration.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 10.1, Task F-02).

Validates:
1. All Settings defaults match frozen Master Plan v2.0 parameters.
2. Property allowed_origins_list parses comma-separated strings with trimming.
3. Environment variables and constructor overrides take precedence.
4. Pydantic validation rejects invalid types.
5. get_settings() returns the singleton instance.
6. Concurrency timeout (LLM_SEMAPHORE_TIMEOUT_S) is correctly configured.
"""

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings, settings


def test_01_settings_metadata_and_env():
    """Verify application environment default is 'development'."""
    assert settings.APP_ENV == "development"


def test_02_storage_paths_defaults():
    """Verify storage paths match Master Plan §10.1 defaults."""
    assert settings.DATA_DIR == "./backend/data"
    assert settings.CHROMA_DIR == "./backend/data/chroma"
    assert settings.SQLITE_PATH == "./backend/data/app.db"
    assert settings.UPLOAD_DIR == "./backend/data/uploads"


def test_03_ollama_llm_defaults():
    """Verify Ollama LLM parameters match Master Plan §2.3 and §10.1."""
    assert settings.OLLAMA_BASE_URL == "http://localhost:11434"
    assert settings.OLLAMA_MODEL == "qwen2.5:7b"
    assert settings.OLLAMA_NUM_CTX == 4096
    assert settings.OLLAMA_TIMEOUT_S == 120.0


def test_04_embedding_defaults():
    """Verify embedding model and device match Master Plan §2.4 and §10.1."""
    assert settings.EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert settings.EMBEDDING_DEVICE == "cpu"


def test_05_chunking_and_retrieval_defaults():
    """Verify chunking and retrieval parameters match Master Plan §6.3, §6.6, §10.1."""
    assert settings.CHUNK_SIZE == 800
    assert settings.CHUNK_OVERLAP == 120
    assert settings.TOP_K == 5
    assert settings.RETRIEVAL_MIN_SCORE is None


def test_06_ingestion_limits_defaults():
    """Verify file and content limits match Master Plan §6.1 and §10.1."""
    assert settings.MAX_UPLOAD_MB == 10
    assert settings.MAX_PASTE_CHARS == 100000
    assert settings.MAX_PDF_PAGES == 100
    assert settings.MAX_OCR_PAGES == 30
    assert settings.MAX_IMAGE_MEGAPIXELS == 25


def test_07_webpage_limits_defaults():
    """Verify webpage extraction limits match Master Plan §6.1.E and §10.1."""
    assert settings.URL_TIMEOUT_S == 10
    assert settings.URL_MAX_BYTES == 2000000
    assert settings.URL_MAX_REDIRECTS == 3


def test_08_answering_and_verification_rules_defaults():
    """Verify answering rules match Master Plan §7.4, §7.6, §10.1."""
    assert settings.MAX_QUESTION_CHARS == 1000
    assert settings.MAX_RETRIES == 1
    assert settings.LLM_SUFFICIENCY_CHECK is True
    assert settings.LLM_SUPPORT_CHECK is True


def test_09_security_and_rate_limiting_defaults():
    """Verify security, CORS, and rate limiting match Master Plan §8.6, §10.1."""
    assert settings.ACCESS_TOKEN == "replace-with-a-long-random-value"
    assert settings.RATE_LIMIT_PER_MIN == 20
    assert "http://localhost:5173" in settings.ALLOWED_ORIGINS
    assert "https://your-app.vercel.app" in settings.ALLOWED_ORIGINS


def test_10_concurrency_lock_timeout():
    """Verify LLM concurrency lock timeout matches Master Plan §8.7."""
    assert settings.LLM_SEMAPHORE_TIMEOUT_S == 30.0


def test_11_allowed_origins_list_parsing():
    """Verify allowed_origins_list parses, trims whitespace, and ignores empty elements."""
    custom = Settings(ALLOWED_ORIGINS="  http://localhost:3000 ,  http://example.com, ,https://app.com  ")
    assert custom.allowed_origins_list == [
        "http://localhost:3000",
        "http://example.com",
        "https://app.com",
    ]

    empty = Settings(ALLOWED_ORIGINS="  ,  , ")
    assert empty.allowed_origins_list == []


def test_12_environment_overrides():
    """Verify settings can be overridden via constructor or environment."""
    overridden = Settings(
        APP_ENV="production",
        TOP_K=10,
        MAX_RETRIES=2,
        LLM_SEMAPHORE_TIMEOUT_S=45.0,
        OLLAMA_MODEL="llama3.1:8b",
        RATE_LIMIT_PER_MIN=60,
    )
    assert overridden.APP_ENV == "production"
    assert overridden.TOP_K == 10
    assert overridden.MAX_RETRIES == 2
    assert overridden.LLM_SEMAPHORE_TIMEOUT_S == 45.0
    assert overridden.OLLAMA_MODEL == "llama3.1:8b"
    assert overridden.RATE_LIMIT_PER_MIN == 60


def test_13_type_validation_error_on_invalid_types():
    """Verify Pydantic raises ValidationError when given incompatible types."""
    with pytest.raises(ValidationError):
        Settings(CHUNK_SIZE="not-an-integer")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Settings(MAX_RETRIES="invalid")  # type: ignore[arg-type]


def test_14_get_settings_singleton():
    """Verify get_settings() returns the singleton settings instance."""
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
    assert s1 is settings

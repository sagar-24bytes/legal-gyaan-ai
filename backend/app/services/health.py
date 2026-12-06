"""
Health Check Service for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 8.8, Task F-04).

Owned by Ojasvi.

Checks availability of:
1. Local Ollama LLM service and target model.
2. Local ChromaDB persistent storage accessibility.
3. Local Tesseract OCR engine executable.

Does NOT:
- Load large LLM weights or models into memory.
- Download embeddings or initialize heavy retrieval pipelines.
- Run actual OCR operations on images.
- Expose secrets, file paths, or internal tracebacks.
"""

import logging
import os
from pathlib import Path
import shutil
import sqlite3
from typing import Callable
from pydantic import BaseModel, Field

import chromadb
import pytesseract
import sqlalchemy as sa
from sqlalchemy.engine import Engine

from app.answer.model import check_llm_ready
from app.config import settings
from app.services.db import engine as default_db_engine

logger = logging.getLogger("legal_gyaan_ai.health")


class HealthResponse(BaseModel):
    """
    Standard health check response envelope.
    Conforms to Master Plan v2.0 §8.8.
    """
    status: str = Field(..., description="Overall service status: 'ok' or 'degraded'")
    ollama: bool = Field(..., description="Availability of local Ollama service and target model")
    chroma: bool = Field(..., description="Accessibility of local ChromaDB vector store")
    tesseract: bool = Field(..., description="Availability of local Tesseract OCR engine")
    version: str = Field(default="1.0", description="API version")


class ReadinessResponse(BaseModel):
    """Extended operational readiness response verifying SQLite alongside core subsystems."""
    status: str = Field(..., description="Overall readiness status: 'ok' or 'degraded'")
    database: bool = Field(..., description="SQLite database connectivity status")
    ollama: bool = Field(..., description="Availability of local Ollama service and target model")
    chroma: bool = Field(..., description="Accessibility of local ChromaDB vector store")
    tesseract: bool = Field(..., description="Availability of local Tesseract OCR engine")
    version: str = Field(default="1.0", description="API version")


def check_ollama_health(
    base_url: str | None = None,
    model_name: str | None = None,
    timeout_s: float = 3.0,
) -> bool:
    """
    Check if the local Ollama daemon is reachable and the target model is present.
    Reuses existing check_llm_ready() utility without downloading models.
    """
    try:
        return check_llm_ready(
            base_url=base_url,
            model_name=model_name,
            timeout_s=timeout_s,
        )
    except Exception as exc:
        logger.warning("Ollama health check failed: %s", exc)
        return False


def check_database_health(target_engine: Engine | None = None) -> bool:
    """Verify read-only SQLite connectivity via SELECT 1 without creating or mutating files."""
    conn: sqlite3.Connection | None = None
    try:
        if target_engine is not None:
            db_file = target_engine.url.database
            if db_file and db_file != ":memory:":
                db_path = Path(db_file).resolve()
                if not db_path.is_file():
                    logger.warning("SQLite database file does not exist at '%s'", db_path)
                    return False
                conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=1.0)
                conn.execute("SELECT 1").fetchone()
                return True
            with target_engine.connect() as sa_conn:
                sa_conn.execute(sa.text("SELECT 1"))
            return True

        db_path = settings.resolved_sqlite_path
        if not db_path.is_file():
            logger.warning("SQLite database file does not exist at '%s'", db_path)
            return False
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=1.0)
        conn.execute("SELECT 1").fetchone()
        return True
    except Exception as exc:
        logger.warning("SQLite database health check failed: %s", exc)
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def check_chroma_health(chroma_dir: str | None = None) -> bool:
    """
    Check if local ChromaDB storage is accessible and can respond to heartbeats.
    Does NOT initialize embeddings, load heavy models, or create missing directories.
    """
    try:
        path_obj = (
            settings._resolve_storage_path(chroma_dir)
            if chroma_dir
            else settings.resolved_chroma_dir
        )
        if not path_obj.is_dir():
            logger.warning("ChromaDB storage directory does not exist at '%s'", path_obj)
            return False

        client = chromadb.PersistentClient(path=str(path_obj))
        heartbeat = client.heartbeat()
        return bool(heartbeat and heartbeat > 0)
    except Exception as exc:
        logger.warning("ChromaDB health check failed: %s", exc)
        return False


def check_tesseract_health(tesseract_cmd: str | None = None) -> bool:
    """
    Check if Tesseract OCR executable is available and executable.
    Inspects version without executing full OCR on an image.
    """
    try:
        cmd = tesseract_cmd or settings.TESSERACT_CMD
        # Verify executable existence on filesystem or in PATH
        if not (os.path.isfile(cmd) or shutil.which(cmd)):
            logger.warning("Tesseract binary not found at '%s'", cmd)
            return False

        pytesseract.pytesseract.tesseract_cmd = cmd
        version = pytesseract.get_tesseract_version()
        return bool(version)
    except Exception as exc:
        logger.warning("Tesseract health check failed: %s", exc)
        return False


def get_health_status(
    ollama_checker: Callable[[], bool] | None = None,
    chroma_checker: Callable[[], bool] | None = None,
    tesseract_checker: Callable[[], bool] | None = None,
    db_checker: Callable[[], bool] | None = None,
) -> HealthResponse:
    """
    Perform independent health checks across local dependencies.
    Determines overall status ('ok' when ready, 'degraded' if any fail).
    Guarantees failure in one subsystem never prevents others from executing.
    """
    # 1. Ollama Check
    try:
        ollama_ok = ollama_checker() if ollama_checker is not None else check_ollama_health()
    except Exception as exc:
        logger.warning("Unhandled exception during Ollama health check: %s", exc)
        ollama_ok = False

    # 2. ChromaDB Check
    try:
        chroma_ok = chroma_checker() if chroma_checker is not None else check_chroma_health()
    except Exception as exc:
        logger.warning("Unhandled exception during ChromaDB health check: %s", exc)
        chroma_ok = False

    # 3. Tesseract Check
    try:
        tesseract_ok = tesseract_checker() if tesseract_checker is not None else check_tesseract_health()
    except Exception as exc:
        logger.warning("Unhandled exception during Tesseract health check: %s", exc)
        tesseract_ok = False

    # 4. SQLite Check (verify when explicitly supplied or initialized database exists)
    db_ok = True
    if db_checker is not None or settings.resolved_sqlite_path.is_file():
        try:
            db_ok = db_checker() if db_checker is not None else check_database_health()
        except Exception as exc:
            logger.warning("Unhandled exception during SQLite health check: %s", exc)
            db_ok = False

    # Overall status: 'ok' if all checked dependencies are healthy, otherwise 'degraded'
    overall_status = "ok" if (ollama_ok and chroma_ok and tesseract_ok and db_ok) else "degraded"

    return HealthResponse(
        status=overall_status,
        ollama=bool(ollama_ok),
        chroma=bool(chroma_ok),
        tesseract=bool(tesseract_ok),
        version="1.0",
    )


def get_readiness_status(
    ollama_checker: Callable[[], bool] | None = None,
    chroma_checker: Callable[[], bool] | None = None,
    tesseract_checker: Callable[[], bool] | None = None,
    db_checker: Callable[[], bool] | None = None,
) -> ReadinessResponse:
    """Perform full operational readiness check including mandatory SQLite connectivity."""
    try:
        db_ok = db_checker() if db_checker is not None else check_database_health()
    except Exception as exc:
        logger.warning("Unhandled exception during SQLite readiness check: %s", exc)
        db_ok = False

    health = get_health_status(
        ollama_checker=ollama_checker,
        chroma_checker=chroma_checker,
        tesseract_checker=tesseract_checker,
        db_checker=lambda: db_ok,
    )
    return ReadinessResponse(
        status="ok" if (health.status == "ok" and db_ok) else "degraded",
        database=bool(db_ok),
        ollama=health.ollama,
        chroma=health.chroma,
        tesseract=health.tesseract,
        version=health.version,
    )

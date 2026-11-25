"""
Document Ingestion Service for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 6.1, Section 8.3, Section 8.5).

Owned by Ojasvi.

Orchestrates:
1. File upload validation (magic bytes, extensions, size limits, UUID disk names).
2. Text input validation (whitespace, 100k char limit).
3. URL validation & SSRF protection (DNS resolution, private/loopback/link-local IP blocking).
4. Invoking Sagar's RAG ingest_source() pipeline.
5. Persisting document metadata in SQLite.
6. Safe file cleanup on failure.
"""

from datetime import datetime, timezone
import ipaddress
import logging
import os
from pathlib import Path
import shutil
import socket
from typing import Any, Tuple
import urllib.parse
import uuid

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.config import settings
from app.errors import AppError
from app.rag import ingest_source
from app.schemas.api import TextIngestRequest, UrlIngestRequest
from app.schemas.contracts import IngestResult, SourceType
from app.services.db import Document

logger = logging.getLogger("legal_gyaan_ai.documents")


CARRIER_GRADE_NAT = ipaddress.ip_network("100.64.0.0/10")


# ---------------------------------------------------------------------------
# Magic Byte Signatures & Extensions
# ---------------------------------------------------------------------------

EXTENSION_MAP: dict[str, SourceType] = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
}


def detect_file_signature(header_bytes: bytes) -> str | None:
    """
    Detect file format based on header magic bytes.
    Returns: 'pdf', 'png', 'jpg', 'txt', or None.
    """
    if len(header_bytes) == 0:
        return None
    if header_bytes.startswith(b"%PDF-"):
        return "pdf"
    if header_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header_bytes.startswith(b"\xff\xd8\xff"):
        return "jpg"

    # TXT check: should not contain null bytes and should decode as utf-8 or ascii
    if b"\x00" not in header_bytes:
        try:
            header_bytes.decode("utf-8")
            return "txt"
        except UnicodeDecodeError:
            pass

    return None


# ---------------------------------------------------------------------------
# File Upload Validation and Storage
# ---------------------------------------------------------------------------

def validate_and_save_upload(file: UploadFile) -> tuple[Path, SourceType, str]:
    """
    Validate uploaded file:
    1. Extension check.
    2. Magic bytes inspection and extension mismatch verification.
    3. Maximum size enforcement (10 MB).
    4. Non-empty content check.
    5. UUID-based disk filename generation under settings.UPLOAD_DIR.
    6. Streaming chunked write to disk.

    Returns:
        (saved_disk_path, source_type, original_filename)
    """
    orig_name = file.filename or ""
    if not orig_name or "." not in orig_name:
        raise AppError("UNSUPPORTED_TYPE", "File must have a valid extension (.pdf, .txt, .png, .jpg, .jpeg)")

    ext = Path(orig_name).suffix.lower()
    if ext not in EXTENSION_MAP:
        raise AppError("UNSUPPORTED_TYPE", f"Unsupported file extension '{ext}'. Allowed: PDF, TXT, PNG, JPG, JPEG")

    expected_source_type = EXTENSION_MAP[ext]
    expected_fmt = "jpg" if ext in [".jpg", ".jpeg"] else ext.lstrip(".")

    # Ensure uploads directory exists
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Read first chunk for magic bytes inspection
    chunk_size = 64 * 1024
    first_chunk = file.file.read(chunk_size)
    if not first_chunk:
        raise AppError("EMPTY_CONTENT", "Uploaded file contains no readable content")

    detected_fmt = detect_file_signature(first_chunk)
    if not detected_fmt:
        raise AppError("UNSUPPORTED_TYPE", "Unrecognized or invalid file content format")

    if detected_fmt != expected_fmt:
        raise AppError(
            "UNSUPPORTED_TYPE",
            f"File extension '{ext}' does not match detected content signature ({detected_fmt})"
        )

    # Generate secure UUID filename on disk
    uuid_filename = f"{uuid.uuid4().hex}{ext}"
    dest_path = upload_dir / uuid_filename

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    total_bytes = len(first_chunk)

    try:
        with open(dest_path, "wb") as out_file:
            out_file.write(first_chunk)
            while True:
                chunk = file.file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise AppError(
                        "FILE_TOO_LARGE",
                        f"Upload exceeds maximum allowed size of {settings.MAX_UPLOAD_MB} MB"
                    )
                out_file.write(chunk)
    except Exception:
        # Clean up partially written file on failure
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise

    return dest_path, expected_source_type, orig_name


# ---------------------------------------------------------------------------
# SSRF and URL Safety Verification
# ---------------------------------------------------------------------------

def validate_url_safety(url_str: str) -> str:
    """
    Validate URL syntax and enforce strict SSRF protections:
    1. Scheme must be HTTP or HTTPS.
    2. Hostname must be present and syntactically valid.
    3. Block loopback, private RFC-1918, carrier-grade NAT, link-local, and cloud metadata.
    4. Resolve DNS and inspect all target IP addresses.
    """
    if not url_str or not url_str.strip():
        raise AppError("URL_INVALID", "URL cannot be empty")

    url_clean = url_str.strip()
    try:
        parsed = urllib.parse.urlparse(url_clean)
    except Exception as exc:
        raise AppError("URL_INVALID", f"Malformed URL syntax: {exc}") from exc

    if parsed.scheme.lower() not in ("http", "https"):
        raise AppError("URL_INVALID", "URL scheme must be http or https")

    hostname = parsed.hostname
    if not hostname:
        raise AppError("URL_INVALID", "URL must include a valid hostname")

    # Reject obvious local domain / localhost names
    host_lower = hostname.lower()
    if host_lower in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host_lower.endswith(".local"):
        raise AppError("URL_BLOCKED", "Access to localhost or private network addresses is forbidden")

    # Perform DNS resolution to inspect underlying IP addresses
    try:
        addr_info = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise AppError("URL_FETCH_FAILED", f"Could not resolve hostname '{hostname}'") from exc
    except Exception as exc:
        raise AppError("URL_FETCH_FAILED", f"DNS lookup failed for '{hostname}': {exc}") from exc

    for family, socktype, proto, canonname, sockaddr in addr_info:
        ip_str = sockaddr[0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue

        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or (ip.version == 4 and ip in CARRIER_GRADE_NAT)
            or str(ip) == "169.254.169.254"  # AWS / Cloud metadata
        ):
            logger.warning("SSRF check blocked URL '%s' resolving to private IP '%s'", url_clean, ip_str)
            raise AppError("URL_BLOCKED", "Access to local or private network addresses is forbidden")

    return url_clean


# ---------------------------------------------------------------------------
# Pasted Text Validation
# ---------------------------------------------------------------------------

def validate_pasted_text(text: str) -> str:
    """
    Validate pasted text:
    1. Reject empty or whitespace-only content.
    2. Enforce 100,000 character maximum length.
    """
    if not text or not text.strip():
        raise AppError("EMPTY_CONTENT", "The provided source contains no readable text")

    if len(text) > settings.MAX_PASTE_CHARS:
        raise AppError(
            "QUESTION_INVALID",
            f"Pasted text exceeds the maximum allowed length of {settings.MAX_PASTE_CHARS:,} characters"
        )

    return text


# ---------------------------------------------------------------------------
# SQLite Document Metadata Persistence
# ---------------------------------------------------------------------------

def persist_document_metadata(
    db: Session,
    ingest_result: IngestResult,
    stored_path: str | None = None,
) -> Document:
    """
    Persist document metadata into SQLite database.
    Conforms to Master Plan §8.5 Document model.
    """
    doc = Document(
        document_id=ingest_result.document_id,
        source_type=ingest_result.source_type,
        source_name=ingest_result.source_name,
        title=ingest_result.title,
        url=ingest_result.url,
        num_pages=ingest_result.num_pages,
        num_chunks=ingest_result.num_chunks,
        status="ready",
        warnings=ingest_result.warnings,
        content_hash=ingest_result.content_hash,
        stored_path=stored_path,
        created_at=datetime.now(timezone.utc),
    )

    try:
        db.add(doc)
        db.commit()
        db.refresh(doc)
        logger.info("Persisted metadata for document '%s' in SQLite.", doc.document_id)
        return doc
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to persist document metadata for '%s': %s", ingest_result.document_id, exc)
        raise AppError("INTERNAL_ERROR", "Failed to save document metadata in database") from exc


# ---------------------------------------------------------------------------
# High-Level Ingestion Orchestrators
# ---------------------------------------------------------------------------

def process_file_upload(file: UploadFile, db: Session) -> IngestResult:
    """Orchestrate file upload, validation, RAG ingestion, and persistence."""
    saved_path, source_type, orig_name = validate_and_save_upload(file)

    try:
        # Call Sagar's RAG ingestion function
        ingest_result = ingest_source(
            source_type=source_type,
            source_input=str(saved_path.resolve()),
            source_name=orig_name,
        )
    except AppError:
        saved_path.unlink(missing_ok=True)
        raise
    except NotImplementedError as exc:
        saved_path.unlink(missing_ok=True)
        logger.error("RAG ingestion pipeline not implemented: %s", exc)
        raise AppError(
            "INTERNAL_ERROR",
            "RAG ingestion module is not yet available on the server"
        ) from exc
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        logger.exception("Unexpected error during RAG ingestion of '%s': %s", orig_name, exc)
        raise AppError("EXTRACTION_FAILED", f"Failed to ingest document: {exc}") from exc

    # Persist in SQLite
    try:
        persist_document_metadata(db, ingest_result, stored_path=str(saved_path.resolve()))
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise

    return ingest_result


def process_text_ingest(request: TextIngestRequest, db: Session) -> IngestResult:
    """Orchestrate pasted text validation, RAG ingestion, and persistence."""
    clean_text = validate_pasted_text(request.text)
    source_name = request.title or "Pasted Text"

    try:
        ingest_result = ingest_source(
            source_type="text",
            source_input=clean_text,
            source_name=source_name,
            title=request.title,
        )
    except AppError:
        raise
    except NotImplementedError as exc:
        logger.error("RAG ingestion pipeline not implemented: %s", exc)
        raise AppError(
            "INTERNAL_ERROR",
            "RAG ingestion module is not yet available on the server"
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during text ingestion: %s", exc)
        raise AppError("EXTRACTION_FAILED", f"Failed to process pasted text: {exc}") from exc

    persist_document_metadata(db, ingest_result, stored_path=None)
    return ingest_result


def process_url_ingest(request: UrlIngestRequest, db: Session) -> IngestResult:
    """Orchestrate URL validation, SSRF checks, RAG ingestion, and persistence."""
    clean_url = validate_url_safety(request.url)

    try:
        ingest_result = ingest_source(
            source_type="url",
            source_input=clean_url,
            source_name=clean_url,
            title=request.title,
        )
    except AppError:
        raise
    except NotImplementedError as exc:
        logger.error("RAG ingestion pipeline not implemented: %s", exc)
        raise AppError(
            "INTERNAL_ERROR",
            "RAG ingestion module is not yet available on the server"
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during URL ingestion: %s", exc)
        raise AppError("URL_FETCH_FAILED", f"Failed to ingest URL: {exc}") from exc

    persist_document_metadata(db, ingest_result, stored_path=None)
    return ingest_result

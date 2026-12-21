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

from dataclasses import dataclass
from datetime import datetime, timezone
import ipaddress
import logging
import mimetypes
import os
from pathlib import Path
import shutil
import socket
import sqlite3
from typing import Any, Callable, Tuple
import urllib.parse
import uuid

from fastapi import UploadFile
import sqlalchemy as sa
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
# Structured Reservation Result (Task O-Integration-06A)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DuplicateReservation:
    """
    FastAPI-side structured reservation result for RAG duplicate detection.
    Communicates SQLite lock state and canonical vector readiness to RAG
    without coupling RAG to SQLAlchemy.

    Supported reservation_status values:
    - 'NEW': No prior committed canonical document. Current transaction owns
             the exclusive reservation for indexing.
    - 'READY': An existing committed document is in 'ready' status. Canonical
               vectors are confirmed indexed and reusable.
    - 'DELETING': A concurrent deletion is in-flight for this content hash.
                  Ingestion must not reuse or overwrite; retryable.
    - 'FAILED': An existing document record failed or has 0 chunks.
    """
    content_ready: bool
    canonical_document_id: str | None
    canonical_chunk_count: int
    reservation_status: str

    def __post_init__(self) -> None:
        valid_statuses = {"NEW", "READY", "DELETING", "FAILED"}
        if self.reservation_status not in valid_statuses:
            raise ValueError(
                f"Invalid reservation_status '{self.reservation_status}'. "
                f"Must be one of {valid_statuses}."
            )


# ---------------------------------------------------------------------------
# Magic Byte Signatures & Extensions
# ---------------------------------------------------------------------------

EXTENSION_MAP: dict[str, SourceType] = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".tif": "image",
    ".tiff": "image",
}


def detect_file_signature(header_bytes: bytes) -> str | None:
    """
    Detect file format based on header magic bytes.
    Returns: 'pdf', 'png', 'jpg', 'tiff', 'txt', or None.
    """
    if len(header_bytes) == 0:
        return None
    if header_bytes.startswith(b"%PDF-"):
        return "pdf"
    if header_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header_bytes.startswith(b"\xff\xd8\xff"):
        return "jpg"
    # TIFF: Little-endian (II*\x00) or Big-endian (MM\x00*)
    if header_bytes.startswith(b"II*\x00") or header_bytes.startswith(b"MM\x00*"):
        return "tiff"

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
        raise AppError("UNSUPPORTED_TYPE", "File must have a valid extension (.pdf, .txt, .png, .jpg, .jpeg, .tif, .tiff)")

    ext = Path(orig_name).suffix.lower()
    if ext not in EXTENSION_MAP:
        raise AppError("UNSUPPORTED_TYPE", f"Unsupported file extension '{ext}'. Allowed: PDF, TXT, PNG, JPG, JPEG, TIFF")

    expected_source_type = EXTENSION_MAP[ext]
    if ext in [".jpg", ".jpeg"]:
        expected_fmt = "jpg"
    elif ext in [".tif", ".tiff"]:
        expected_fmt = "tiff"
    else:
        expected_fmt = ext.lstrip(".")

    # Ensure uploads directory exists
    upload_dir = settings.resolved_upload_dir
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
# Callback Factories for Canonical RAG Integration (Task O-Integration-06A)
# ---------------------------------------------------------------------------

_RESERVATION_INFO_KEY = "_sqlite_write_reservation"


@sa.event.listens_for(Session, "after_transaction_end")
def _clear_reservation_marker(session: Session, transaction: Any) -> None:
    """Clear active write reservation tracking once the session exits all transactions."""
    if not session.in_transaction():
        session.info.pop(_RESERVATION_INFO_KEY, None)


def _safe_rollback(db: Session) -> None:
    """Roll back an active SQLAlchemy transaction without masking prior exceptions."""
    try:
        if db.in_transaction():
            db.rollback()
    except Exception as exc:
        logger.warning("Error during SQLite transaction rollback: %s", exc)
    finally:
        if not db.in_transaction():
            db.info.pop(_RESERVATION_INFO_KEY, None)


def _is_sqlite_lock_error(exc: sa.exc.OperationalError) -> bool:
    """Classify SQLite lock/busy errors using DBAPI error codes with message fallback."""
    orig = getattr(exc, "orig", None)
    err_code = getattr(orig, "sqlite_errorcode", None)
    if isinstance(err_code, int) and (err_code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return True
    err_name = str(getattr(orig, "sqlite_errorname", "") or "").upper()
    if err_name.startswith(("SQLITE_BUSY", "SQLITE_LOCKED")):
        return True
    err_msg = str(exc).lower()
    return (
        "database is locked" in err_msg
        or "database table is locked" in err_msg
        or "database is busy" in err_msg
    )


def _begin_immediate(db: Session) -> None:
    """Acquire a SQLite write reservation or raise AppError('BUSY') on lock timeout."""
    if db.in_transaction():
        if db.info.get(_RESERVATION_INFO_KEY):
            raise RuntimeError(
                "An active SQLite write reservation is already held on this session."
            )
        if db.new or db.dirty or db.deleted:
            raise RuntimeError(
                "Cannot acquire BEGIN IMMEDIATE reservation while session has uncommitted pending changes."
            )
        db.rollback()
    try:
        db.execute(sa.text("BEGIN IMMEDIATE"))
        db.info[_RESERVATION_INFO_KEY] = True
    except sa.exc.OperationalError as exc:
        _safe_rollback(db)
        if _is_sqlite_lock_error(exc):
            logger.warning("SQLite write lock contention timed out during BEGIN IMMEDIATE: %s", exc)
            raise AppError(
                "BUSY",
                "Another write operation is currently in progress. Please try again shortly.",
            ) from exc
        raise


def make_duplicate_finder(db: Session) -> Callable[[str], DuplicateReservation]:
    """
    Factory creating a duplicate detection callback for RAG.
    
    Guarantees:
    1. Acquires SQLite `BEGIN IMMEDIATE` write lock before reading the database.
       Prevents concurrent ingestion races where two requests see 'no record'
       and both attempt expensive Chroma vector embeddings.
    2. Queries committed documents by content_hash.
    3. Detects in-flight 'deleting' documents (returns 'DELETING' status).
    4. Identifies canonical document from existing committed 'ready' documents.
    5. Returns structured DuplicateReservation without coupling RAG to SQLAlchemy.
    6. Keeps transaction/reservation active until metadata persistence or rollback.
    """
    def find_duplicate(content_hash: str) -> DuplicateReservation:
        if not content_hash or not isinstance(content_hash, str):
            raise ValueError("A valid non-empty content_hash string is required.")

        # 1. Acquire SQLite write reservation via BEGIN IMMEDIATE
        _begin_immediate(db)

        # 2. Query documents matching content_hash
        docs = (
            db.query(Document)
            .filter(Document.content_hash == content_hash)
            .order_by(Document.created_at.asc())
            .all()
        )

        if not docs:
            # Clean new document: transaction holds write lock for upcoming indexing
            return DuplicateReservation(
                content_ready=False,
                canonical_document_id=None,
                canonical_chunk_count=0,
                reservation_status="NEW",
            )

        # 3. Check if any record is in 'deleting' status
        for d in docs:
            if d.status == "deleting":
                return DuplicateReservation(
                    content_ready=False,
                    canonical_document_id=d.document_id,
                    canonical_chunk_count=0,
                    reservation_status="DELETING",
                )

        # 4. Check for committed 'ready' canonical document
        ready_docs = [d for d in docs if d.status == "ready"]
        if ready_docs:
            canonical_doc = ready_docs[0]
            chunk_count = canonical_doc.num_chunks or 0
            if chunk_count >= 1:
                return DuplicateReservation(
                    content_ready=True,
                    canonical_document_id=canonical_doc.document_id,
                    canonical_chunk_count=chunk_count,
                    reservation_status="READY",
                )
            else:
                return DuplicateReservation(
                    content_ready=False,
                    canonical_document_id=canonical_doc.document_id,
                    canonical_chunk_count=0,
                    reservation_status="FAILED",
                )

        # Unready or failed documents
        return DuplicateReservation(
            content_ready=False,
            canonical_document_id=docs[0].document_id,
            canonical_chunk_count=0,
            reservation_status="FAILED",
        )

    return find_duplicate


def make_metadata_persister(
    db: Session,
    stored_path: str | None = None,
    warnings: list[str] | None = None,
) -> Callable[[dict[str, Any]], Document]:
    """
    Factory creating a metadata persistence callback for RAG.
    
    Guarantees:
    1. Inserts a new distinct document record for every successful ingestion event.
    2. Retains source-specific metadata, original filename/URL/title, and stored_path.
    3. Persists status='ready' only after canonical indexing succeeded or was verified.
    4. Commits the shared SQLAlchemy transaction, releasing the SQLite write lock.
    5. Never persists 'duplicate_of' as a database field (documents table has strictly 12 columns).
    """
    accumulated_warnings = list(warnings or [])

    def persist_metadata(metadata_record: dict[str, Any]) -> Document:
        doc_id = metadata_record.get("document_id")
        if not doc_id:
            raise ValueError("Metadata record must include a non-empty 'document_id'.")

        content_hash = metadata_record.get("content_hash")
        if not content_hash:
            raise ValueError("Metadata record must include a non-empty 'content_hash'.")

        source_type = metadata_record.get("source_type")
        if not source_type:
            raise ValueError("Metadata record must include a valid 'source_type'.")

        source_name = metadata_record.get("source_name") or "Untitled Document"
        title = metadata_record.get("title")
        url = metadata_record.get("url")
        num_pages = metadata_record.get("num_pages") or 0
        num_chunks = metadata_record.get("num_chunks") or 0
        record_warnings = metadata_record.get("warnings") or []
        raw_page_ranges = metadata_record.get("page_ranges")
        page_ranges = list(raw_page_ranges) if isinstance(raw_page_ranges, list) else []

        doc = Document(
            document_id=doc_id,
            source_type=source_type,
            source_name=source_name,
            title=title,
            url=url,
            num_pages=num_pages,
            num_chunks=num_chunks,
            status="ready",
            warnings=accumulated_warnings + record_warnings,
            page_ranges=page_ranges,
            content_hash=content_hash,
            stored_path=stored_path,
            created_at=datetime.now(timezone.utc),
        )

        try:
            db.add(doc)
            db.commit()
            db.refresh(doc)
            logger.info("Committed metadata record for document_id '%s' in SQLite.", doc.document_id)
            return doc
        except Exception as exc:
            _safe_rollback(db)
            logger.exception("Failed to persist document metadata for '%s': %s", doc_id, exc)
            raise AppError("INTERNAL_ERROR", "Failed to save document metadata in database") from exc

    return persist_metadata


def make_reservation_rollbacker(db: Session) -> Callable[[], None]:
    """
    Factory creating an idempotent reservation rollbacker callback.
    
    Guarantees:
    1. Rolls back an active transaction and releases the SQLite write reservation.
    2. Idempotent: safe to invoke multiple times without raising errors.
    3. Catches and logs database rollback exceptions so the original application
       exception (e.g. EXTRACTION_FAILED, FILE_TOO_LARGE) is never masked.
    """
    def rollback_reservation() -> None:
        if db.in_transaction():
            _safe_rollback(db)
            logger.info("Rolled back active SQLite reservation transaction.")

    return rollback_reservation


# ---------------------------------------------------------------------------
# High-Level Ingestion Orchestrators
# ---------------------------------------------------------------------------

def _ingest_with_reservation(
    *,
    source_type: SourceType,
    source_input: str,
    source_name: str,
    title: str | None,
    db: Session,
    stored_path: str | None,
) -> IngestResult:
    """Invoke the RAG boundary with the shared SQLite reservation callbacks."""
    rollback_reservation_fn = make_reservation_rollbacker(db)
    try:
        return ingest_source(
            source_type=source_type,
            source_input=source_input,
            source_name=source_name,
            title=title,
            find_duplicate_fn=make_duplicate_finder(db),
            persist_metadata_fn=make_metadata_persister(db, stored_path=stored_path),
            rollback_reservation_fn=rollback_reservation_fn,
        )
    except Exception:
        rollback_reservation_fn()
        raise


def process_file_upload(file: UploadFile, db: Session) -> IngestResult:
    """Orchestrate file upload, validation, RAG ingestion, and SQLite persistence."""
    saved_path, source_type, orig_name = validate_and_save_upload(file)

    try:
        return _ingest_with_reservation(
            source_type=source_type,
            source_input=str(saved_path.resolve()),
            source_name=orig_name,
            title=None,
            db=db,
            stored_path=str(saved_path.resolve()),
        )
    except AppError:
        saved_path.unlink(missing_ok=True)
        raise
    except NotImplementedError as exc:
        saved_path.unlink(missing_ok=True)
        logger.error("RAG ingestion pipeline not implemented: %s", exc)
        raise AppError(
            "INTERNAL_ERROR",
            "RAG ingestion module is not yet available on the server",
        ) from exc
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        logger.exception("Unexpected error during RAG ingestion of '%s': %s", orig_name, exc)
        raise AppError(
            "EXTRACTION_FAILED",
            "Failed to extract text from the document. The file may be corrupt or unreadable.",
        ) from exc


def process_text_ingest(request: TextIngestRequest, db: Session) -> IngestResult:
    """Orchestrate pasted text validation, RAG ingestion, and SQLite persistence."""
    clean_text = validate_pasted_text(request.text)
    source_name = request.title or "Pasted Text"

    try:
        return _ingest_with_reservation(
            source_type="text",
            source_input=clean_text,
            source_name=source_name,
            title=request.title,
            db=db,
            stored_path=None,
        )
    except AppError:
        raise
    except NotImplementedError as exc:
        logger.error("RAG ingestion pipeline not implemented: %s", exc)
        raise AppError(
            "INTERNAL_ERROR",
            "RAG ingestion module is not yet available on the server",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during text ingestion: %s", exc)
        raise AppError(
            "EXTRACTION_FAILED",
            "Failed to process pasted text.",
        ) from exc


def process_url_ingest(request: UrlIngestRequest, db: Session) -> IngestResult:
    """Orchestrate URL validation, SSRF checks, RAG ingestion, and SQLite persistence."""
    clean_url = validate_url_safety(request.url)

    try:
        return _ingest_with_reservation(
            source_type="url",
            source_input=clean_url,
            source_name=clean_url,
            title=request.title,
            db=db,
            stored_path=None,
        )
    except AppError:
        raise
    except NotImplementedError as exc:
        logger.error("RAG ingestion pipeline not implemented: %s", exc)
        raise AppError(
            "INTERNAL_ERROR",
            "RAG ingestion module is not yet available on the server",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during URL ingestion: %s", exc)
        raise AppError(
            "URL_FETCH_FAILED",
            "Could not retrieve the webpage. Please verify the URL is reachable.",
        ) from exc


# ---------------------------------------------------------------------------
# Document Listing, Retrieval & Reference-Aware Deletion
# ---------------------------------------------------------------------------

def serialize_document(doc: Document) -> dict[str, Any]:
    """Serialize a Document ORM instance for API responses."""
    return {
        "document_id": doc.document_id,
        "source_type": doc.source_type,
        "source_name": doc.source_name,
        "title": doc.title,
        "url": doc.url,
        "num_pages": doc.num_pages,
        "num_chunks": doc.num_chunks,
        "status": doc.status,
        "warnings": list(doc.warnings or []),
        "content_hash": doc.content_hash,
        "created_at": doc.created_at.isoformat(),
    }


def list_documents(db: Session, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    """Return paginated list of documents ordered newest-first."""
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    total = db.query(Document).count()
    rows = (
        db.query(Document)
        .order_by(Document.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return {"items": [serialize_document(row) for row in rows], "total": total}


def get_document(document_id: str, db: Session) -> dict[str, Any]:
    """Fetch a single document metadata record by ID."""
    doc = db.query(Document).filter(Document.document_id == document_id).first()
    if doc is None:
        raise AppError("DOCUMENT_NOT_FOUND", "The selected document does not exist.")
    return serialize_document(doc)


def get_document_content(document_id: str, db: Session) -> dict[str, Any]:
    """
    Reconstruct read-only preview text for a pasted-text document from its
    canonical ChromaDB chunks ordered by chunk_index and deduplicated for overlap.
    Never exposes internal file paths, database details, or vector metadata internals.
    """
    doc = db.query(Document).filter(Document.document_id == document_id).first()
    if doc is None or doc.status == "deleting":
        raise AppError("DOCUMENT_NOT_FOUND", "The selected document does not exist.")
    if doc.source_type != "text":
        raise AppError(
            "DOCUMENT_NOT_FOUND",
            "Text content preview is only available for pasted-text documents.",
        )
    if doc.status != "ready" or not doc.content_hash:
        raise AppError("DOCUMENT_NOT_FOUND", "The requested document content is not available.")

    try:
        from app.rag import get_chunks_for_hash, reconstruct_content_from_chunks

        chunks = get_chunks_for_hash(doc.content_hash)
    except Exception as exc:
        logger.exception("Failed to load preview chunks for document '%s'.", document_id)
        raise AppError("INTERNAL_ERROR", "Could not retrieve the document content preview.") from exc

    if not chunks:
        raise AppError("DOCUMENT_NOT_FOUND", "The requested document content is not available.")

    content = reconstruct_content_from_chunks(chunks)
    return {
        "document_id": doc.document_id,
        "source_type": doc.source_type,
        "source_name": doc.source_name,
        "title": doc.title,
        "content": content,
        "num_chunks": len(chunks),
    }


_MEDIA_TYPE_BY_EXTENSION: dict[str, str] = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def get_document_file(document_id: str, db: Session) -> tuple[Path, str, str]:
    """Validate and resolve a stored document file path within UPLOAD_DIR."""
    doc = db.query(Document).filter(Document.document_id == document_id).first()
    if doc is None or doc.status == "deleting":
        raise AppError("DOCUMENT_NOT_FOUND", "The selected document does not exist.")
    if not doc.stored_path:
        raise AppError("DOCUMENT_NOT_FOUND", "The requested document does not have a downloadable file.")

    try:
        candidate = Path(doc.stored_path).resolve()
        upload_root = settings.resolved_upload_dir.resolve()
    except OSError as exc:
        logger.warning("Failed resolving file path for document '%s': %s", document_id, exc)
        raise AppError("DOCUMENT_NOT_FOUND", "The requested document file is not available.") from exc

    if candidate == upload_root or upload_root not in candidate.parents:
        logger.error("Refusing to serve stored file outside upload directory for document '%s'", document_id)
        raise AppError("DOCUMENT_NOT_FOUND", "The requested document file is not available.")

    if not candidate.is_file():
        raise AppError("DOCUMENT_NOT_FOUND", "The requested document file is not available.")

    ext = candidate.suffix.lower()
    media_type = _MEDIA_TYPE_BY_EXTENSION.get(ext)
    if media_type is None:
        guessed, _ = mimetypes.guess_type(candidate.name)
        media_type = guessed or "application/octet-stream"

    safe_name = Path(doc.source_name or candidate.name).name.replace('"', "").replace("\r", "").replace("\n", "")
    if not safe_name:
        safe_name = candidate.name

    return candidate, media_type, safe_name


def _remove_stored_file(stored_path: str | None) -> None:
    """Safely remove an uploaded file inside settings.resolved_upload_dir."""
    if not stored_path:
        return
    try:
        candidate = Path(stored_path).resolve()
        upload_root = settings.resolved_upload_dir.resolve()
        if candidate == upload_root or upload_root not in candidate.parents:
            logger.error("Refusing to remove stored file outside upload directory: %s", candidate)
            return
        candidate.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove uploaded document file '%s'.", stored_path)


def delete_document(document_id: str, db: Session) -> dict[str, Any]:
    """Delete one document record without deleting shared canonical vectors."""
    try:
        _begin_immediate(db)
        doc = db.query(Document).filter(Document.document_id == document_id).first()
        if doc is None:
            _safe_rollback(db)
            raise AppError("DOCUMENT_NOT_FOUND", "The selected document does not exist.")

        content_hash = doc.content_hash
        stored_path = doc.stored_path
        reference_count = 0
        if content_hash:
            reference_count = (
                db.query(Document)
                .filter(Document.content_hash == content_hash)
                .count()
            )

        # Shared content: remove only this document row and its own uploaded file.
        if reference_count > 1:
            db.delete(doc)
            db.commit()
            _remove_stored_file(stored_path)
            return {
                "document_id": document_id,
                "deleted": True,
                "canonical_index_deleted": False,
            }

        # Last reference: persist DELETING before touching Chroma. This makes retries safe.
        doc.status = "deleting"
        db.commit()
    except AppError:
        _safe_rollback(db)
        raise
    except Exception:
        _safe_rollback(db)
        raise

    if content_hash:
        try:
            from app.rag import delete_content_index
            delete_content_index(content_hash)
        except NotImplementedError as exc:
            raise AppError(
                "INTERNAL_ERROR",
                "Canonical vector deletion is not available yet; document remains in deleting state for retry.",
            ) from exc
        except Exception as exc:
            logger.exception("Canonical index deletion failed for %s.", document_id)
            raise AppError(
                "INTERNAL_ERROR",
                "Canonical vector deletion failed; document remains in deleting state for retry.",
            ) from exc

    # Reacquire the SQLite writer lock and verify this is still the final reference.
    try:
        _begin_immediate(db)
        current = db.query(Document).filter(Document.document_id == document_id).first()
        if current is None:
            db.commit()
            _remove_stored_file(stored_path)
            return {"document_id": document_id, "deleted": True, "canonical_index_deleted": bool(content_hash)}
        other_refs = (
            db.query(Document)
            .filter(Document.content_hash == content_hash, Document.document_id != document_id)
            .count()
            if content_hash else 0
        )
        if other_refs:
            current.status = "ready"
            db.commit()
            raise AppError(
                "INTERNAL_ERROR",
                "A concurrent reference appeared during deletion; canonical index was retained for safety.",
            )
        db.delete(current)
        db.commit()
    except AppError:
        _safe_rollback(db)
        raise
    except Exception:
        _safe_rollback(db)
        raise
    _remove_stored_file(stored_path)
    return {
        "document_id": document_id,
        "deleted": True,
        "canonical_index_deleted": bool(content_hash),
    }

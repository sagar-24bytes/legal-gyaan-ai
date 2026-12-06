"""
Common RAG Ingestion Pipeline & Reservation-Based Canonical Deduplication (Tasks S-07 & S-18)

Accepts pre-loaded LangChain Documents from source-specific loaders, computes deterministic
SHA-256 content hashes, coordinates canonical vector indexing in ChromaDB (keyed by content_hash)
with external reservation callbacks, and creates a unique document_id per ingestion event.
Owned by: Sagar (Complete RAG Pipeline).
"""

from dataclasses import dataclass, field
import hashlib
import logging
from pathlib import Path
from typing import Any, Callable, Literal
import uuid

from langchain_core.documents import Document

try:
    from .chunking import canonicalize_documents, chunk_documents
    from .pdf_loader import _raise_app_error
    from .vectorstore import (
        add_chunks_for_hash,
        delete_hash_index,
        hash_index_exists,
        verify_hash_index,
    )
except ImportError:
    from chunking import canonicalize_documents, chunk_documents
    from pdf_loader import _raise_app_error
    from vectorstore import (
        add_chunks_for_hash,
        delete_hash_index,
        hash_index_exists,
        verify_hash_index,
    )

logger = logging.getLogger(__name__)

# Unambiguous separator used when combining multi-document content for hashing
_HASH_DOC_SEPARATOR = "\n\n\x00\n\n"

ReservationStatus = Literal["NEW", "READY", "DELETING", "FAILED"]
_VALID_RESERVATION_STATUSES: tuple[str, ...] = ("NEW", "READY", "DELETING", "FAILED")


@dataclass(frozen=True)
class DuplicateReservation:
    """
    Structured reservation/index state returned by `find_duplicate_fn(content_hash)`.
    Keeps the RAG package decoupled from SQLAlchemy and SQLite internals.
    """

    reservation_status: ReservationStatus
    content_ready: bool = False
    canonical_document_id: str | None = None
    canonical_chunk_count: int | None = None


@dataclass(frozen=True)
class IngestionOutcome:
    """
    Structured result returned by the common RAG ingestion pipeline.
    Keeps the RAG layer independent of FastAPI/HTTP objects while providing
    all fields needed to construct the shared IngestResult contract.
    """

    success: bool
    document_id: str
    content_hash: str
    source_type: str
    source_name: str
    title: str | None
    url: str | None
    num_pages: int
    num_chunks: int
    is_duplicate: bool
    duplicate_of: str | None = None
    warnings: list[str] = field(default_factory=list)
    page_ranges: list[dict[str, int]] = field(default_factory=list)


def compute_content_hash(documents: list[Document]) -> str:
    """
    Computes a deterministic SHA-256 hexadecimal hash over the flattened
    canonical text produced by `canonicalize_documents(documents)`.
    """
    canonical_text, _ = canonicalize_documents(documents)
    if not canonical_text:
        raise ValueError("Document content is empty or whitespace-only.")
    return hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()


def generate_document_id() -> str:
    """
    Generates a unique document_id matching the project's contract format:
    'doc_' followed by 32 lowercase hexadecimal characters.
    """
    return f"doc_{uuid.uuid4().hex}"


def _validate_reservation_fields(
    reservation_status: Any,
    content_ready: Any,
    canonical_document_id: Any,
    canonical_chunk_count: Any,
) -> DuplicateReservation:
    """Validates all fields of a reservation result without silent type coercion."""
    if not isinstance(reservation_status, str) or reservation_status not in _VALID_RESERVATION_STATUSES:
        raise ValueError(
            f"Invalid reservation_status '{reservation_status}'. "
            f"Expected one of {_VALID_RESERVATION_STATUSES}."
        )
    if not isinstance(content_ready, bool):
        raise TypeError(
            f"Invalid content_ready: expected bool, got {type(content_ready).__name__}."
        )
    if canonical_document_id is not None and (
        not isinstance(canonical_document_id, str) or not canonical_document_id.strip()
    ):
        raise TypeError("Invalid canonical_document_id: expected non-empty str or None.")
    if canonical_chunk_count is not None and (
        isinstance(canonical_chunk_count, bool)
        or not isinstance(canonical_chunk_count, int)
        or canonical_chunk_count < 0
    ):
        raise TypeError("Invalid canonical_chunk_count: expected non-negative int or None.")

    # Consistency checks across reservation_status, content_ready, and canonical_chunk_count
    if reservation_status == "NEW" and content_ready is not False:
        raise ValueError("Contradictory reservation: 'NEW' cannot have content_ready=True.")
    if reservation_status == "READY":
        if content_ready is not True:
            raise ValueError("Contradictory reservation: 'READY' must have content_ready=True.")
        if canonical_chunk_count is not None and canonical_chunk_count < 1:
            raise ValueError(
                "Contradictory reservation: 'READY' cannot have canonical_chunk_count < 1."
            )
    if reservation_status in ("DELETING", "FAILED") and content_ready is not False:
        raise ValueError(
            f"Contradictory reservation: '{reservation_status}' cannot have content_ready=True."
        )

    return DuplicateReservation(
        reservation_status=reservation_status,
        content_ready=content_ready,
        canonical_document_id=canonical_document_id,
        canonical_chunk_count=canonical_chunk_count,
    )


def _coerce_reservation(raw: DuplicateReservation | dict[str, Any]) -> DuplicateReservation:
    """Validates and normalizes an explicit reservation result from `find_duplicate_fn`."""
    if raw is None:
        raise TypeError(
            "find_duplicate_fn must return an explicit DuplicateReservation or dict in reservation-managed mode; got None."
        )

    if isinstance(raw, DuplicateReservation):
        return _validate_reservation_fields(
            raw.reservation_status,
            raw.content_ready,
            raw.canonical_document_id,
            raw.canonical_chunk_count,
        )

    if isinstance(raw, dict):
        for required_key in ("reservation_status", "content_ready"):
            if required_key not in raw:
                raise ValueError(
                    f"Reservation dictionary is missing required field '{required_key}'."
                )
        return _validate_reservation_fields(
            raw["reservation_status"],
            raw["content_ready"],
            raw.get("canonical_document_id"),
            raw.get("canonical_chunk_count"),
        )

    required_attrs = (
        "reservation_status",
        "content_ready",
        "canonical_document_id",
        "canonical_chunk_count",
    )
    if all(hasattr(raw, attr) for attr in required_attrs):
        return _validate_reservation_fields(
            getattr(raw, "reservation_status"),
            getattr(raw, "content_ready"),
            getattr(raw, "canonical_document_id"),
            getattr(raw, "canonical_chunk_count"),
        )

    raise TypeError(
        f"find_duplicate_fn must return a valid DuplicateReservation, dict, or None; got {type(raw).__name__}."
    )


def _safe_rollback_reservation(
    rollback_reservation_fn: Callable[[], None] | None,
    document_id: str,
) -> None:
    """Invokes `rollback_reservation_fn` safely, logging any cleanup error."""
    if rollback_reservation_fn is None:
        return
    try:
        rollback_reservation_fn()
    except Exception as rollback_err:
        logger.error(
            "Reservation rollback callback failed for document_id '%s': %s",
            document_id,
            rollback_err,
        )


def _safe_delete_hash_index(content_hash: str, persist_directory: str | Path | None) -> None:
    """Deletes vectors for `content_hash` safely, logging any cleanup error."""
    try:
        delete_hash_index(content_hash, persist_directory=persist_directory)
    except Exception as cleanup_err:
        logger.error(
            "Vector rollback failed for content_hash '%s': %s",
            content_hash,
            cleanup_err,
        )


def _prepare_documents(
    documents: list[Document],
    source_type: str,
    source_name: str,
    title: str | None,
    url: str | None,
) -> list[Document]:
    """
    Creates non-destructive copies of loaded Documents with normalized metadata
    without overwriting source-specific fields such as PDF `page`.
    """
    prepared: list[Document] = []
    for doc in documents:
        if not doc.page_content or not doc.page_content.strip():
            continue

        meta = dict(doc.metadata or {})
        meta.setdefault("source_type", source_type)
        meta.setdefault("source_name", source_name)
        meta.setdefault("source", meta.get("source_name", source_name))
        if title is not None:
            meta.setdefault("title", title)
        if url is not None:
            meta.setdefault("url", url)

        prepared.append(Document(page_content=doc.page_content, metadata=meta))

    return prepared


def ingest_documents(
    documents: list[Document],
    source_type: str,
    source_name: str | None = None,
    title: str | None = None,
    url: str | None = None,
    warnings: list[str] | None = None,
    find_duplicate_fn: Callable[[str], DuplicateReservation | dict[str, Any] | None] | None = None,
    persist_metadata_fn: Callable[[dict[str, Any]], None] | None = None,
    rollback_reservation_fn: Callable[[], None] | None = None,
    persist_directory: str | Path | None = None,
) -> IngestionOutcome:
    """
    Reservation-based common RAG ingestion pipeline for pre-loaded LangChain Documents.

    Callback contract:
    - Either provide ALL THREE of (`find_duplicate_fn`, `persist_metadata_fn`,
      `rollback_reservation_fn`) for DB-coordinated reservation ingestion, OR provide
      NONE for standalone canonical ChromaDB-only ingestion (not concurrency-safe).
    - Partial callback configurations raise ValueError immediately.
    """
    callbacks = (find_duplicate_fn, persist_metadata_fn, rollback_reservation_fn)
    provided_count = sum(cb is not None for cb in callbacks)
    if provided_count not in (0, 3):
        raise ValueError(
            "Partial reservation callback configuration is not allowed. "
            "Provide all three of find_duplicate_fn, persist_metadata_fn, and "
            "rollback_reservation_fn, or omit all three."
        )

    if not documents:
        raise ValueError("No documents provided for ingestion.")

    if not source_type or not isinstance(source_type, str):
        raise ValueError("A valid source_type string is required.")

    first_meta = documents[0].metadata or {}
    resolved_source_name = (
        source_name
        or first_meta.get("source_name")
        or first_meta.get("source")
        or "untitled_document"
    )
    resolved_title = title or first_meta.get("title") or resolved_source_name
    resolved_url = url if url is not None else first_meta.get("url")
    resolved_warnings = list(warnings or [])

    # 1. Compute deterministic SHA-256 content hash & canonical page ranges
    canonical_text, page_ranges = canonicalize_documents(documents)
    if not canonical_text:
        raise ValueError("Document content is empty or whitespace-only.")
    content_hash = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()

    # Determine page count (only meaningful when pages exist, e.g. PDFs; otherwise 1)
    pages = {
        doc.metadata.get("page")
        for doc in documents
        if isinstance(doc.metadata, dict) and doc.metadata.get("page") is not None
    }
    num_pages = len(pages) if pages else 1

    # 2. Generate a fresh, unique document_id for THIS ingestion event
    document_id = generate_document_id()

    # 3. Determine reservation state
    if find_duplicate_fn is not None:
        try:
            reservation = _coerce_reservation(find_duplicate_fn(content_hash))
        except Exception:
            _safe_rollback_reservation(rollback_reservation_fn, document_id)
            raise
    else:
        # Standalone canonical fallback (no DB reservation, not concurrency-safe)
        if hash_index_exists(content_hash, persist_directory=persist_directory):
            reservation = DuplicateReservation(reservation_status="READY", content_ready=True)
        else:
            reservation = DuplicateReservation(reservation_status="NEW", content_ready=False)

    status = reservation.reservation_status

    # Case C: DELETING — reject without creating vectors or persisting metadata
    if status == "DELETING":
        _raise_app_error(
            "BUSY",
            "Canonical content is currently being deleted. Please retry shortly.",
        )

    # Case D: FAILED — never treat incomplete prior index as READY or guess recovery ownership
    if status == "FAILED":
        _raise_app_error(
            "INTERNAL_ERROR",
            "Prior canonical indexing for this content failed; cannot verify or reuse incomplete index.",
        )

    # Prepare and chunk documents deterministically using content_hash
    prepared_docs = _prepare_documents(
        documents=documents,
        source_type=source_type,
        source_name=resolved_source_name,
        title=resolved_title,
        url=resolved_url,
    )
    chunks = chunk_documents(prepared_docs, content_hash=content_hash)
    if not chunks:
        if status == "NEW":
            _safe_rollback_reservation(rollback_reservation_fn, document_id)
        raise ValueError(
            f"Chunking produced 0 usable chunks for document '{resolved_source_name}'."
        )

    expected_ids = [c.metadata["chunk_id"] for c in chunks]
    num_chunks = len(chunks)

    metadata_record = {
        "document_id": document_id,
        "content_hash": content_hash,
        "source_type": source_type,
        "source_name": resolved_source_name,
        "title": resolved_title,
        "url": resolved_url,
        "num_pages": num_pages,
        "num_chunks": num_chunks,
        "page_ranges": page_ranges,
    }

    # Case A: READY — verify complete expected ID set, reuse canonical vectors, persist new document metadata
    if status == "READY":
        if not verify_hash_index(
            content_hash,
            expected_chunk_ids=expected_ids,
            persist_directory=persist_directory,
        ):
            _safe_rollback_reservation(rollback_reservation_fn, document_id)
            _raise_app_error(
                "INTERNAL_ERROR",
                f"Canonical vector index for content_hash '{content_hash}' failed completeness verification.",
            )

        if persist_metadata_fn is not None:
            try:
                persist_metadata_fn(metadata_record)
            except Exception:
                # CRITICAL: Never delete existing READY canonical vectors on metadata failure
                _safe_rollback_reservation(rollback_reservation_fn, document_id)
                raise

        return IngestionOutcome(
            success=True,
            document_id=document_id,
            content_hash=content_hash,
            source_type=source_type,
            source_name=resolved_source_name,
            title=resolved_title,
            url=resolved_url,
            num_pages=num_pages,
            num_chunks=num_chunks,
            is_duplicate=True,
            duplicate_of=reservation.canonical_document_id,
            warnings=resolved_warnings,
            page_ranges=page_ranges,
        )

    # Case B: NEW — index canonical chunks, verify full expected ID set, persist metadata
    try:
        indexed_count = add_chunks_for_hash(
            content_hash=content_hash,
            chunks=chunks,
            persist_directory=persist_directory,
        )
    except Exception:
        _safe_rollback_reservation(rollback_reservation_fn, document_id)
        raise

    try:
        if not verify_hash_index(
            content_hash,
            expected_chunk_ids=expected_ids,
            persist_directory=persist_directory,
        ):
            _raise_app_error(
                "INTERNAL_ERROR",
                f"Canonical index verification failed after indexing content_hash '{content_hash}'.",
            )

        if persist_metadata_fn is not None:
            persist_metadata_fn(metadata_record)
    except Exception:
        _safe_delete_hash_index(content_hash, persist_directory)
        _safe_rollback_reservation(rollback_reservation_fn, document_id)
        raise

    return IngestionOutcome(
        success=True,
        document_id=document_id,
        content_hash=content_hash,
        source_type=source_type,
        source_name=resolved_source_name,
        title=resolved_title,
        url=resolved_url,
        num_pages=num_pages,
        num_chunks=indexed_count,
        is_duplicate=False,
        duplicate_of=None,
        warnings=resolved_warnings,
        page_ranges=page_ranges,
    )

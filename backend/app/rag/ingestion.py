"""
Common RAG Ingestion Pipeline & Duplicate Detection (Task S-07)

Accepts pre-loaded LangChain Documents from source-specific loaders (TXT, pasted text, PDF, etc.),
computes deterministic SHA-256 content hashes, detects duplicates, chunks documents,
and indexes them into ChromaDB with safe rollback on failure.
Owned by: Sagar (Complete RAG Pipeline).
"""

from dataclasses import dataclass, field
import hashlib
import logging
from pathlib import Path
from typing import Any, Callable
import uuid

from langchain_core.documents import Document

try:
    from .chunking import chunk_documents
    from .pdf_loader import _raise_app_error
    from .vectorstore import (
        add_document_chunks,
        delete_document_index,
        get_document_chunk_count,
        get_vector_store,
    )
except ImportError:
    from chunking import chunk_documents
    from pdf_loader import _raise_app_error
    from vectorstore import (
        add_document_chunks,
        delete_document_index,
        get_document_chunk_count,
        get_vector_store,
    )

logger = logging.getLogger(__name__)

# Unambiguous separator used when combining multi-document content for hashing
_HASH_DOC_SEPARATOR = "\n\n\x00\n\n"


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


def _normalize_for_hash(text: str) -> str:
    """Normalizes line endings and outer whitespace deterministically for hashing."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def compute_content_hash(documents: list[Document]) -> str:
    """
    Computes a deterministic SHA-256 hexadecimal hash over normalized Document content.

    For multi-document inputs (such as multi-page PDFs), documents are processed in
    their original order and joined with an unambiguous separator so page boundaries
    cannot collide. Timestamps and random IDs are never included.
    """
    if not documents:
        raise ValueError("Cannot compute content hash for an empty document list.")

    normalized_parts: list[str] = []
    for doc in documents:
        if not isinstance(doc, Document):
            raise TypeError(f"Expected LangChain Document, got {type(doc).__name__}.")
        part = _normalize_for_hash(doc.page_content or "")
        if part:
            normalized_parts.append(part)

    if not normalized_parts:
        raise ValueError("Document content is empty or whitespace-only.")

    combined = _HASH_DOC_SEPARATOR.join(normalized_parts)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def generate_document_id() -> str:
    """
    Generates a unique document_id matching the project's contract format:
    'doc_' followed by 32 lowercase hexadecimal characters.
    """
    return f"doc_{uuid.uuid4().hex}"


def find_duplicate_by_hash(
    content_hash: str,
    find_duplicate_fn: Callable[[str], str | None] | None = None,
    persist_directory: str | Path | None = None,
) -> str | None:
    """
    Checks whether a document with the given SHA-256 content_hash is already registered.

    If `find_duplicate_fn` is provided (the integration hook for Ojasvi's SQLite
    document metadata database), it is used as the primary lookup.
    Otherwise, performs a read-only metadata lookup against the persistent ChromaDB
    collection for chunks carrying `content_hash`.
    """
    if not content_hash:
        return None

    if find_duplicate_fn is not None:
        return find_duplicate_fn(content_hash)

    store = get_vector_store(persist_directory)
    res = store.get(where={"content_hash": content_hash}, limit=1)
    metadatas = res.get("metadatas") or []
    if metadatas and isinstance(metadatas[0], dict):
        existing_doc_id = metadatas[0].get("document_id")
        if existing_doc_id:
            return str(existing_doc_id)
    return None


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
    find_duplicate_fn: Callable[[str], str | None] | None = None,
    persist_metadata_fn: Callable[[dict[str, Any]], None] | None = None,
    persist_directory: str | Path | None = None,
) -> IngestionOutcome:
    """
    Common RAG ingestion pipeline for pre-loaded LangChain Documents.

    Steps:
    1. Validate usable non-empty Documents.
    2. Compute deterministic SHA-256 content_hash.
    3. Check for duplicate content; if found, return existing document_id without re-indexing.
    4. Generate a single unique document_id for the new document.
    5. Chunk documents using S-04 `chunk_documents()`.
    6. Index chunks in ChromaDB using S-05 `add_document_chunks()`.
    7. Optionally persist document metadata via `persist_metadata_fn`; if metadata persistence
       fails, roll back indexed vectors with `delete_document_index(document_id)` and re-raise.
    """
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

    # 1 & 2. Compute deterministic SHA-256 content hash (validates non-empty content)
    content_hash = compute_content_hash(documents)

    # Determine page count (only meaningful when pages exist, e.g. PDFs; otherwise 1)
    pages = {
        doc.metadata.get("page")
        for doc in documents
        if isinstance(doc.metadata, dict) and doc.metadata.get("page") is not None
    }
    num_pages = len(pages) if pages else 1

    # 3. Duplicate detection before chunking or indexing
    existing_doc_id = find_duplicate_by_hash(
        content_hash,
        find_duplicate_fn=find_duplicate_fn,
        persist_directory=persist_directory,
    )
    if existing_doc_id is not None:
        existing_chunk_count = get_document_chunk_count(
            existing_doc_id,
            persist_directory=persist_directory,
        )
        if existing_chunk_count < 1:
            _raise_app_error(
                "INTERNAL_ERROR",
                f"Duplicate document '{existing_doc_id}' was detected, but no indexed chunks exist in the vector store.",
            )
        return IngestionOutcome(
            success=True,
            document_id=existing_doc_id,
            content_hash=content_hash,
            source_type=source_type,
            source_name=resolved_source_name,
            title=resolved_title,
            url=resolved_url,
            num_pages=num_pages,
            num_chunks=existing_chunk_count,
            is_duplicate=True,
            duplicate_of=existing_doc_id,
            warnings=resolved_warnings,
        )

    # 4. Generate one document_id for the entire new document
    document_id = generate_document_id()

    # 5. Prepare metadata and run S-04 chunking
    prepared_docs = _prepare_documents(
        documents=documents,
        source_type=source_type,
        source_name=resolved_source_name,
        title=resolved_title,
        url=resolved_url,
    )
    chunks = chunk_documents(prepared_docs, document_id=document_id)
    if not chunks:
        raise ValueError(
            f"Chunking produced 0 usable chunks for document '{resolved_source_name}'."
        )

    # 6. Index chunks in ChromaDB (add_document_chunks rolls back on Chroma failure)
    num_chunks = add_document_chunks(
        document_id=document_id,
        chunks=chunks,
        content_hash=content_hash,
        persist_directory=persist_directory,
    )

    # 7. Coordinate with application metadata database if persistence hook is provided
    if persist_metadata_fn is not None:
        metadata_record = {
            "document_id": document_id,
            "content_hash": content_hash,
            "source_type": source_type,
            "source_name": resolved_source_name,
            "title": resolved_title,
            "url": resolved_url,
            "num_pages": num_pages,
            "num_chunks": num_chunks,
        }
        try:
            persist_metadata_fn(metadata_record)
        except Exception as db_exc:
            logger.error(
                "Metadata persistence failed for document_id '%s': %s. Rolling back vectors...",
                document_id,
                db_exc,
            )
            try:
                delete_document_index(document_id, persist_directory=persist_directory)
            except Exception as cleanup_exc:
                logger.error(
                    "Vector rollback failed for document_id '%s': %s",
                    document_id,
                    cleanup_exc,
                )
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
        is_duplicate=False,
        duplicate_of=None,
        warnings=resolved_warnings,
    )

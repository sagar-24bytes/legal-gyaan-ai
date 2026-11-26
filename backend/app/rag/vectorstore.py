"""
Vector Store Management Module (Task S-05)

Handles ChromaDB collection indexing, document existence checks, selective deletion,
and automated rollback on indexing failure.
Owned by: Sagar (Complete RAG Pipeline).
"""

import logging
import os
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

try:
    from .embeddings import get_embeddings
except ImportError:
    from embeddings import get_embeddings

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION_NAME = "legal_gyaan_chunks"
_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
_REPO_ROOT = _BACKEND_DIR.parent
DEFAULT_CHROMA_DIR = _BACKEND_DIR / "data" / "chroma"
COLLECTION_METADATA = {"hnsw:space": "cosine"}

# Internal cache of persistent Chroma instances keyed by resolved directory path
_vector_stores: dict[str, Chroma] = {}


def _get_chroma_dir_setting() -> str | None:
    """Reads CHROMA_DIR from shared app.config if available, else .env / os.environ."""
    try:
        from app import config as app_config

        settings = getattr(app_config, "settings", app_config)
        val = getattr(settings, "CHROMA_DIR", None) or getattr(settings, "chroma_dir", None)
        if val:
            return str(val)
    except ImportError:
        pass

    try:
        from dotenv import load_dotenv

        load_dotenv(_REPO_ROOT / ".env")
    except ImportError:
        pass

    return os.environ.get("CHROMA_DIR") or None


def resolve_chroma_dir(persist_directory: str | Path | None = None) -> Path:
    """
    Resolves the Chroma persistence directory consistently regardless of CWD.

    Relative CHROMA_DIR values from configuration are anchored to the repository root,
    and the default directory is <repo_root>/backend/data/chroma.
    """
    if persist_directory is not None:
        return Path(persist_directory).resolve()

    raw_dir = _get_chroma_dir_setting()
    if raw_dir:
        candidate = Path(raw_dir)
        target_path = candidate if candidate.is_absolute() else (_REPO_ROOT / candidate)
    else:
        target_path = DEFAULT_CHROMA_DIR

    return target_path.resolve()


def reset_vector_stores() -> None:
    """
    Clears the internal Chroma store cache so subsequent calls re-initialize.
    """
    _vector_stores.clear()


def get_vector_store(
    persist_directory: str | Path | None = None,
    reset_cache: bool = False,
) -> Chroma:
    """
    Returns a persistent Chroma vector store instance.

    Uses a single shared collection 'legal_gyaan_chunks' configured with cosine
    distance space (HNSW). Instances are cached per directory path to avoid redundant
    client initializations.
    """
    resolved_path = str(resolve_chroma_dir(persist_directory))
    os.makedirs(resolved_path, exist_ok=True)

    if reset_cache and resolved_path in _vector_stores:
        del _vector_stores[resolved_path]

    if resolved_path not in _vector_stores:
        _vector_stores[resolved_path] = Chroma(
            collection_name=DEFAULT_COLLECTION_NAME,
            embedding_function=get_embeddings(),
            persist_directory=resolved_path,
            collection_metadata=COLLECTION_METADATA,
        )

    return _vector_stores[resolved_path]


def _sanitize_metadata(raw_metadata: dict[str, Any], content_hash: str) -> dict[str, Any]:
    """
    Converts chunk metadata into ChromaDB-compatible scalar types (str, int, float, bool).

    Reversible scalar conventions for nullable fields (Master Plan v2.0 Section 5.10):
    - page: None -> -1 (int)
    - url: None -> "" (str)
    - title: None -> "" (str)
    - section_heading: None -> "" (str)
    - ocr_method: None -> "" (str)

    In Task S-06 (retrieval), these sentinel values are converted back to None:
    - page == -1 -> None
    - url == "" -> None
    - title == "" -> None
    - section_heading == "" -> None
    - ocr_method == "" -> None

    ChromaDB rejects nested structures (dict, list) and None values.
    Any non-scalar or unsupported value raises a ValueError to prevent silent data loss.
    Does NOT modify the caller's dictionary.
    """
    clean_meta: dict[str, Any] = {}
    for key, val in raw_metadata.items():
        if val is None:
            if key == "page":
                clean_meta[key] = -1
            else:
                clean_meta[key] = ""
        elif isinstance(val, (str, int, float, bool)):
            clean_meta[key] = val
        else:
            raise ValueError(
                f"Unsupported non-scalar metadata value for key '{key}': {type(val).__name__} ({val!r}). "
                "ChromaDB only supports scalar types (str, int, float, bool)."
            )

    # Ensure canonical metadata fields are always present with scalar defaults
    clean_meta.setdefault("page", -1)
    clean_meta.setdefault("url", "")
    clean_meta.setdefault("title", "")
    clean_meta.setdefault("section_heading", "")
    clean_meta["content_hash"] = str(content_hash)

    return clean_meta


def add_document_chunks(
    document_id: str,
    chunks: list[Document],
    content_hash: str,
    persist_directory: str | Path | None = None,
) -> int:
    """
    Indexes a list of document chunks into the persistent ChromaDB collection.

    Requirements (Task S-05):
    1. Validates that chunks is non-empty.
    2. Validates that every chunk belongs to document_id and has a stable chunk_id.
    3. Converts nullable metadata into reversible scalar types.
    4. Attaches content_hash to metadata of every chunk.
    5. Preserves original Document objects (creates new Documents for storage).
    6. Stores chunks in a single batch with explicit ids=ids.
    7. Automatically performs rollback (deletes partially written chunks for document_id)
       if Chroma indexing fails, logging any cleanup errors and re-raising the original exception.
    8. Returns the number of indexed chunks.
    """
    if not document_id or not isinstance(document_id, str):
        raise ValueError("A valid non-empty document_id is required")

    if not chunks:
        raise ValueError(f"Cannot index empty chunk list for document_id '{document_id}'")

    if not content_hash or not isinstance(content_hash, str):
        raise ValueError("A valid non-empty content_hash string is required")

    prepared_docs: list[Document] = []
    chunk_ids: list[str] = []

    for idx, chunk in enumerate(chunks):
        chunk_doc_id = chunk.metadata.get("document_id")
        if chunk_doc_id != document_id:
            raise ValueError(
                f"Chunk at index {idx} has document_id '{chunk_doc_id}', "
                f"expected '{document_id}'"
            )

        cid = chunk.metadata.get("chunk_id")
        if not cid or not isinstance(cid, str):
            raise ValueError(
                f"Chunk at index {idx} is missing required 'chunk_id' metadata "
                f"for document_id '{document_id}'"
            )

        chunk_ids.append(cid)
        sanitized_meta = _sanitize_metadata(chunk.metadata, content_hash)
        prepared_docs.append(Document(page_content=chunk.page_content, metadata=sanitized_meta))

    store = get_vector_store(persist_directory)

    try:
        store.add_documents(documents=prepared_docs, ids=chunk_ids)
    except Exception as exc:
        logger.error(
            "Indexing failed for document_id '%s': %s. Initiating rollback...",
            document_id,
            exc,
        )
        try:
            delete_document_index(document_id, persist_directory=persist_directory)
        except Exception as rollback_err:
            logger.error(
                "Rollback cleanup failed for document_id '%s': %s",
                document_id,
                rollback_err,
            )
        raise

    return len(prepared_docs)


def document_exists(
    document_id: str,
    persist_directory: str | Path | None = None,
) -> bool:
    """
    Checks whether any chunks associated with document_id exist in ChromaDB.

    Queries the collection using the exact metadata filter {"document_id": document_id}
    with limit=1 for optimal performance.
    """
    if not document_id or not isinstance(document_id, str):
        return False

    store = get_vector_store(persist_directory)
    res = store.get(where={"document_id": document_id}, limit=1)
    return bool(res and res.get("ids") and len(res["ids"]) > 0)


def get_document_chunk_count(
    document_id: str,
    persist_directory: str | Path | None = None,
) -> int:
    """
    Returns the number of indexed chunks in ChromaDB for a given document_id.
    Uses include=[] to fetch only chunk IDs without loading embeddings or text.
    """
    if not document_id or not isinstance(document_id, str):
        return 0

    store = get_vector_store(persist_directory)
    res = store.get(where={"document_id": document_id}, include=[])
    return len(res.get("ids") or [])


def delete_document_index(
    document_id: str,
    persist_directory: str | Path | None = None,
) -> int:
    """
    Deletes all chunks associated with a document_id from the persistent ChromaDB collection.

    Retrieves all chunk IDs matching {"document_id": document_id} and removes only those IDs,
    preserving all chunks belonging to other documents.
    Returns the count of deleted chunks (0 if the document has no indexed chunks).
    """
    if not document_id or not isinstance(document_id, str):
        return 0

    store = get_vector_store(persist_directory)
    res = store.get(where={"document_id": document_id})
    chunk_ids = res.get("ids", [])

    if not chunk_ids:
        return 0

    store.delete(ids=chunk_ids)
    return len(chunk_ids)

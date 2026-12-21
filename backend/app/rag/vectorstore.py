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
    """Reads CHROMA_DIR from os.environ (for test overrides), else app.config, else .env."""
    env_val = os.environ.get("CHROMA_DIR")
    if env_val:
        return env_val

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

    # Ensure intrinsic canonical metadata fields are always present with scalar defaults
    clean_meta.setdefault("section_heading", "")
    clean_meta["content_hash"] = str(content_hash)

    return clean_meta


_CANONICAL_EXCLUDED_METADATA_KEYS = frozenset(
    {
        "document_id",
        "source_type",
        "source_name",
        "source",
        "url",
        "title",
        "file_name",
        "file_type",
        "ocr_method",
        "page",
    }
)


def _sanitize_canonical_metadata(raw_metadata: dict[str, Any], content_hash: str) -> dict[str, Any]:
    """
    Converts canonical chunk metadata into ChromaDB-compatible scalar types,
    stripping document- and source-specific fields (`document_id`, `source_type`,
    `source_name`, `source`, `url`, `title`, `file_name`, `file_type`, `ocr_method`,
    `page`) so canonical vectors remain independent of individual ingestion events.
    """
    filtered = {k: v for k, v in raw_metadata.items() if k not in _CANONICAL_EXCLUDED_METADATA_KEYS}
    return _sanitize_metadata(filtered, content_hash)


def add_chunks_for_hash(
    content_hash: str,
    chunks: list[Document],
    persist_directory: str | Path | None = None,
) -> int:
    """
    Indexes canonical chunks for a `content_hash` into ChromaDB without `document_id`.

    Uses deterministic chunk IDs ({content_hash}_chunk_{chunk_index:04d}) generated by S-16.
    Rolls back all vectors for `content_hash` if indexing fails and re-raises.
    """
    if not content_hash or not isinstance(content_hash, str):
        raise ValueError("A valid non-empty content_hash string is required")

    if not chunks:
        raise ValueError(f"Cannot index empty chunk list for content_hash '{content_hash}'")

    prepared_docs: list[Document] = []
    chunk_ids: list[str] = []
    expected_prefix = f"{content_hash}_chunk_"

    for idx, chunk in enumerate(chunks):
        cid = chunk.metadata.get("chunk_id")
        if not cid or not isinstance(cid, str) or not cid.startswith(expected_prefix):
            raise ValueError(
                f"Chunk at index {idx} has invalid canonical chunk_id '{cid}' "
                f"for content_hash '{content_hash}'"
            )

        if "chunk_index" in chunk.metadata:
            expected_cid = f"{content_hash}_chunk_{int(chunk.metadata['chunk_index']):04d}"
            if cid != expected_cid:
                raise ValueError(
                    f"Chunk at index {idx} has chunk_id '{cid}', expected '{expected_cid}'"
                )

        chunk_ids.append(cid)
        sanitized_meta = _sanitize_canonical_metadata(chunk.metadata, content_hash)
        prepared_docs.append(Document(page_content=chunk.page_content, metadata=sanitized_meta))

    store = get_vector_store(persist_directory)

    try:
        store.add_documents(documents=prepared_docs, ids=chunk_ids)
    except Exception as exc:
        logger.error(
            "Canonical indexing failed for content_hash '%s': %s. Initiating rollback...",
            content_hash,
            exc,
        )
        try:
            delete_hash_index(content_hash, persist_directory=persist_directory)
        except Exception as rollback_err:
            logger.error(
                "Canonical rollback cleanup failed for content_hash '%s': %s",
                content_hash,
                rollback_err,
            )
        raise

    return len(prepared_docs)


def hash_index_exists(
    content_hash: str,
    persist_directory: str | Path | None = None,
) -> bool:
    """Returns True if at least one canonical chunk exists for `content_hash`."""
    if not content_hash or not isinstance(content_hash, str):
        return False

    store = get_vector_store(persist_directory)
    res = store.get(where={"content_hash": content_hash}, limit=1, include=[])
    return bool(res and res.get("ids") and len(res["ids"]) > 0)


def get_hash_chunk_count(
    content_hash: str,
    persist_directory: str | Path | None = None,
) -> int:
    """Returns the number of canonical chunks stored in ChromaDB for `content_hash`."""
    if not content_hash or not isinstance(content_hash, str):
        return 0

    store = get_vector_store(persist_directory)
    res = store.get(where={"content_hash": content_hash}, include=[])
    return len(res.get("ids") or [])


def verify_hash_index(
    content_hash: str,
    expected_chunk_count: int | None = None,
    expected_chunk_ids: list[str] | set[str] | None = None,
    persist_directory: str | Path | None = None,
) -> bool:
    """
    Verifies that the complete expected canonical chunk-ID set is stored for `content_hash`.

    Does not rely on count alone: retrieves stored IDs and checks exact set equality.
    """
    if not content_hash or not isinstance(content_hash, str):
        return False

    store = get_vector_store(persist_directory)
    res = store.get(where={"content_hash": content_hash}, include=[])
    stored_ids = res.get("ids") or []

    if expected_chunk_ids is not None:
        expected_set = set(expected_chunk_ids)
        if not expected_set:
            return False
        return len(stored_ids) == len(expected_set) and set(stored_ids) == expected_set

    if expected_chunk_count is not None:
        if expected_chunk_count < 1:
            return False
        expected_set = {f"{content_hash}_chunk_{i:04d}" for i in range(expected_chunk_count)}
        return len(stored_ids) == expected_chunk_count and set(stored_ids) == expected_set

    if not stored_ids:
        return False
    expected_set = {f"{content_hash}_chunk_{i:04d}" for i in range(len(stored_ids))}
    return set(stored_ids) == expected_set


def delete_hash_index(
    content_hash: str,
    persist_directory: str | Path | None = None,
) -> int:
    """
    Deletes all canonical vectors belonging to `content_hash`.
    Idempotent: returns 0 without error if no vectors exist for `content_hash`.
    """
    if not content_hash or not isinstance(content_hash, str):
        return 0

    store = get_vector_store(persist_directory)
    res = store.get(where={"content_hash": content_hash}, include=[])
    chunk_ids = res.get("ids") or []

    if not chunk_ids:
        return 0

    store.delete(ids=chunk_ids)
    return len(chunk_ids)


def get_chunks_for_hash(
    content_hash: str,
    persist_directory: str | Path | None = None,
) -> list[dict[str, Any]]:
    """
    Returns all canonical chunks stored for `content_hash`, ordered by
    (chunk_index, start_index). Exposes only chunk content and intrinsic metadata.
    """
    if not content_hash or not isinstance(content_hash, str):
        return []

    store = get_vector_store(persist_directory)
    res = store.get(where={"content_hash": content_hash}, include=["documents", "metadatas"])
    ids = res.get("ids") or []
    docs = res.get("documents") or []
    metas = res.get("metadatas") or []

    chunks: list[dict[str, Any]] = []
    for idx, cid in enumerate(ids):
        text = docs[idx] if idx < len(docs) and docs[idx] is not None else ""
        meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
        raw_chunk_index = meta.get("chunk_index")
        raw_start_index = meta.get("start_index")
        try:
            chunk_index = int(raw_chunk_index) if raw_chunk_index is not None and raw_chunk_index != "" else idx
        except (TypeError, ValueError):
            chunk_index = idx
        try:
            start_index = int(raw_start_index) if raw_start_index is not None and raw_start_index != "" else None
        except (TypeError, ValueError):
            start_index = None

        chunks.append(
            {
                "chunk_id": str(meta.get("chunk_id") or cid),
                "chunk_index": chunk_index,
                "start_index": start_index,
                "section_heading": meta.get("section_heading") or None,
                "text": str(text),
            }
        )

    chunks.sort(
        key=lambda c: (
            c["chunk_index"],
            c["start_index"] if c["start_index"] is not None else 0,
        )
    )
    return chunks


def _merge_overlapping_text(existing: str, next_text: str) -> str:
    """Fallback overlap stitcher using exact suffix/prefix matching."""
    max_overlap = min(len(existing), len(next_text))
    for k in range(max_overlap, 0, -1):
        if existing.endswith(next_text[:k]):
            return existing + next_text[k:]
    return existing + "\n\n" + next_text


def reconstruct_content_from_chunks(chunks: list[dict[str, Any]]) -> str:
    """
    Reconstructs readable document text from ordered canonical chunks while
    removing overlapping spans using `start_index` offsets (with suffix/prefix
    fallback when `start_index` is absent). Preserves original line and paragraph breaks.
    """
    if not chunks:
        return ""

    ordered = sorted(
        chunks,
        key=lambda c: (
            int(c.get("chunk_index", 0)),
            int(c["start_index"]) if c.get("start_index") is not None else 0,
        ),
    )

    result = ""
    cursor_end: int | None = None

    for item in ordered:
        text = str(item.get("text") or "")
        if not text:
            continue
        raw_start = item.get("start_index")
        start_idx = int(raw_start) if raw_start is not None and not isinstance(raw_start, bool) else None

        if not result:
            result = text
            cursor_end = (start_idx + len(text)) if start_idx is not None else None
            continue

        if start_idx is not None and cursor_end is not None:
            if start_idx <= cursor_end:
                overlap_len = cursor_end - start_idx
                if overlap_len < len(text):
                    result += text[overlap_len:]
                    cursor_end = start_idx + len(text)
                # else: chunk is fully covered by previous text
            else:
                result += "\n\n" + text
                cursor_end = start_idx + len(text)
        else:
            result = _merge_overlapping_text(result, text)
            cursor_end = None

    return result

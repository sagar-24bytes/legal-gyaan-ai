"""
Retrieval Module (Tasks S-06 & S-19)

Retrieves relevant legal evidence chunks from ChromaDB for a given question and
canonical content_hash, without relying on document-specific metadata.
Owned by: Sagar (Complete RAG Pipeline).
"""

import os
from pathlib import Path
from typing import Any

from app.schemas.contracts import RetrievedChunk

try:
    from .vectorstore import get_vector_store, hash_index_exists
except ImportError:
    from vectorstore import get_vector_store, hash_index_exists

DEFAULT_MAX_QUESTION_CHARS = 1000
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _raise_app_error(code: str, message: str) -> None:
    """
    Lazily resolves and raises the canonical AppError from app.errors.
    If app.errors is not yet available, raises a RuntimeError indicating
    the missing shared prerequisite without defining a local replacement class.
    """
    try:
        from app.errors import AppError
    except ImportError:
        raise RuntimeError(
            f"Cannot raise AppError('{code}', '{message}'): "
            "canonical app.errors.AppError is not yet available on this branch."
        )
    raise AppError(code, message)


def _get_max_question_chars() -> int:
    """Reads MAX_QUESTION_CHARS from shared app.config if available, else .env / os.environ."""
    try:
        from app import config as app_config

        settings = getattr(app_config, "settings", app_config)
        val = getattr(settings, "MAX_QUESTION_CHARS", None) or getattr(
            settings, "max_question_chars", None
        )
        if val is not None:
            return int(val)
    except (ImportError, TypeError, ValueError):
        pass

    try:
        from dotenv import load_dotenv

        load_dotenv(_REPO_ROOT / ".env")
    except ImportError:
        pass

    raw = os.environ.get("MAX_QUESTION_CHARS")
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return DEFAULT_MAX_QUESTION_CHARS


def _restore_nullable_str(value: Any) -> str | None:
    """Restores S-05 empty-string sentinel back to None."""
    if value is None or value == "":
        return None
    return str(value)


def _restore_nullable_page(value: Any) -> int | None:
    """Restores S-05 page=-1 sentinel back to None."""
    if value is None or value == -1:
        return None
    return int(value)


def _to_retrieved_chunk(doc: Any, distance: float) -> RetrievedChunk:
    """
    Converts a canonical LangChain Document and Chroma cosine distance into a RetrievedChunk.
    Sets document_id='' and leaves document-specific source metadata (source_type, source_name,
    url, title) as None so the API/service layer can project the selected document's metadata.
    """
    meta = doc.metadata or {}

    required_keys = ("chunk_id", "chunk_index")
    for key in required_keys:
        if key not in meta or meta[key] is None or meta[key] == "":
            raise ValueError(f"Retrieved Chroma chunk is missing required metadata field '{key}'.")

    # Chroma returns cosine distance (0 = identical, 2 = opposite); convert to cosine similarity [-1, 1]
    cosine_similarity = max(-1.0, min(1.0, 1.0 - float(distance)))

    raw_start_index = meta.get("start_index")
    start_index = (
        int(raw_start_index)
        if raw_start_index is not None and raw_start_index != ""
        else None
    )

    return RetrievedChunk(
        chunk_id=str(meta["chunk_id"]),
        document_id="",
        text=doc.page_content,
        source_type=None,
        source_name=None,
        page=None,
        url=None,
        title=None,
        section_heading=_restore_nullable_str(meta.get("section_heading")),
        chunk_index=int(meta["chunk_index"]),
        start_index=start_index,
        score=cosine_similarity,
    )


def retrieve_chunks(
    content_hash: str,
    question: str,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """
    Retrieves the top_k most relevant canonical chunks for a question from ChromaDB,
    strictly filtered by content_hash.
    """
    # 1. Validate question
    if not isinstance(question, str):
        _raise_app_error("QUESTION_INVALID", "Question must be a non-empty string.")

    cleaned_question = question.strip()
    if not cleaned_question:
        _raise_app_error("QUESTION_INVALID", "Question cannot be empty or whitespace-only.")

    max_chars = _get_max_question_chars()
    if len(cleaned_question) > max_chars:
        _raise_app_error(
            "QUESTION_INVALID",
            f"Question exceeds maximum length of {max_chars} characters.",
        )

    # 2. Validate top_k
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

    # 3. Confirm canonical index exists before searching
    if not content_hash or not isinstance(content_hash, str) or not hash_index_exists(content_hash):
        _raise_app_error(
            "DOCUMENT_NOT_FOUND",
            f"Canonical index for content_hash '{content_hash}' does not exist in the vector store.",
        )

    # 4. Perform content_hash-filtered similarity search in ChromaDB
    store = get_vector_store()
    results = store.similarity_search_with_score(
        cleaned_question,
        k=top_k,
        filter={"content_hash": content_hash},
    )

    if not results:
        return []

    # 5. Convert distances to cosine similarity and map to RetrievedChunk
    retrieved = [_to_retrieved_chunk(doc, distance) for doc, distance in results]

    # 6. Sort descending by cosine similarity
    retrieved.sort(key=lambda chunk: chunk.score, reverse=True)
    return retrieved

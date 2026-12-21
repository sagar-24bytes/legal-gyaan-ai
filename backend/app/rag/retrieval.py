"""
Retrieval Module (Tasks S-06 & S-19)

Retrieves relevant legal evidence chunks from ChromaDB for a given question and
canonical content_hash, without relying on document-specific metadata.
Owned by: Sagar (Complete RAG Pipeline).
"""

import math
import os
import re
from pathlib import Path
from typing import Any

from app.schemas.contracts import RetrievedChunk

try:
    from .embeddings import get_embeddings
    from .vectorstore import get_vector_store, hash_index_exists
except ImportError:
    from embeddings import get_embeddings
    from vectorstore import get_vector_store, hash_index_exists

DEFAULT_MAX_QUESTION_CHARS = 1000
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent

_STOPWORDS = frozenset(
    {
        "a", "about", "an", "and", "are", "as", "at", "be", "been", "being",
        "by", "can", "could", "define", "describe", "did", "do", "does",
        "document", "explain", "for", "from", "give", "had", "has", "have",
        "how", "in", "is", "it", "its", "list", "many", "me", "much", "of",
        "on", "or", "our", "page", "please", "show", "source", "tell", "text",
        "that", "the", "their", "they", "this", "to", "was", "we", "webpage",
        "were", "what", "when", "where", "which", "who", "why", "with", "you",
        "your",
    }
)
_TERM_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[.'\-][A-Za-z0-9]+)*%?")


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


def _extract_lexical_terms(question: str) -> list[str]:
    """
    Extract meaningful case-insensitive query terms (words, acronyms, proper nouns,
    numbers, and percentages) while filtering common stopwords.
    """
    terms: list[str] = []
    seen: set[str] = set()
    for match in _TERM_PATTERN.findall(question or ""):
        token = match.strip().strip(".'-").lower()
        if not token or token in _STOPWORDS:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        if token not in seen:
            seen.add(token)
            terms.append(token)
    return terms


def _term_in_text(term: str, text_lower: str) -> bool:
    """Case-insensitive match using word boundaries for plain alphanumeric tokens."""
    if not term or not text_lower:
        return False
    if term.replace("_", "").isalnum():
        return re.search(rf"\b{re.escape(term)}\b", text_lower) is not None
    return term in text_lower


def _lexical_match_score(text: str, terms: list[str]) -> float:
    """Fraction of meaningful query terms found case-insensitively in text."""
    if not terms or not text:
        return 0.0
    text_lower = text.lower()
    matched = sum(1 for term in terms if _term_in_text(term, text_lower))
    return matched / len(terms)


def _to_chunk_from_get_entry(
    chunk_id: str,
    text: str,
    meta: dict[str, Any] | None,
    score: float,
) -> RetrievedChunk | None:
    """Convert a Chroma store.get() row into a canonical RetrievedChunk."""
    safe_meta = meta or {}
    raw_chunk_index = safe_meta.get("chunk_index")
    if raw_chunk_index is None or raw_chunk_index == "":
        return None
    raw_start_index = safe_meta.get("start_index")
    start_index = (
        int(raw_start_index)
        if raw_start_index is not None and raw_start_index != ""
        else None
    )
    resolved_id = str(safe_meta.get("chunk_id") or chunk_id)
    if not resolved_id:
        return None
    return RetrievedChunk(
        chunk_id=resolved_id,
        document_id="",
        text=text,
        source_type=None,
        source_name=None,
        page=None,
        url=None,
        title=None,
        section_heading=_restore_nullable_str(safe_meta.get("section_heading")),
        chunk_index=int(raw_chunk_index),
        start_index=start_index,
        score=max(-1.0, min(1.0, float(score))),
    )


def _apply_lexical_fallback(
    store: Any,
    content_hash: str,
    question: str,
    semantic_chunks: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    """
    Supplement semantic retrieval with case-insensitive lexical matches strictly
    filtered by content_hash when meaningful query terms are missing from the
    dense top-k results. Preserves original text and capitalization verbatim.
    """
    terms = _extract_lexical_terms(question)
    if not terms:
        return semantic_chunks

    existing_ids = {chunk.chunk_id for chunk in semantic_chunks}
    combined_lower = "\n".join(chunk.text or "" for chunk in semantic_chunks).lower()
    all_terms_covered = all(_term_in_text(term, combined_lower) for term in terms)
    if semantic_chunks and all_terms_covered:
        return semantic_chunks

    get_fn = getattr(store, "get", None)
    if not callable(get_fn):
        return semantic_chunks

    try:
        raw = get_fn(where={"content_hash": content_hash}, include=["documents", "metadatas"])
    except Exception:
        return semantic_chunks

    if not isinstance(raw, dict):
        return semantic_chunks

    ids = raw.get("ids") or []
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []
    if not ids or len(docs) != len(ids):
        return semantic_chunks

    candidates: list[tuple[float, int, RetrievedChunk]] = []
    for idx, cid in enumerate(ids):
        text = docs[idx] or ""
        meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
        resolved_id = str(meta.get("chunk_id") or cid)
        if resolved_id in existing_ids:
            continue
        lex_score = _lexical_match_score(text, terms)
        if lex_score <= 0.0:
            continue
        # Bounded conservative score so semantic hits retain primary ordering
        bounded_score = min(0.5, max(0.05, round(lex_score * 0.5, 4)))
        chunk_obj = _to_chunk_from_get_entry(resolved_id, text, meta, bounded_score)
        if chunk_obj is not None:
            candidates.append((lex_score, chunk_obj.chunk_index, chunk_obj))

    if not candidates:
        return semantic_chunks

    candidates.sort(key=lambda item: (-item[0], item[1]))
    merged = list(semantic_chunks)

    for cand_lex, _cand_idx, cand_chunk in candidates:
        if len(merged) < top_k:
            merged.append(cand_chunk)
            continue
        # Replace the weakest semantic chunk only if it has strictly lower lexical coverage
        weakest_pos = min(
            range(len(merged)),
            key=lambda i: (_lexical_match_score(merged[i].text, terms), merged[i].score or 0.0),
        )
        weakest_lex = _lexical_match_score(merged[weakest_pos].text, terms)
        if cand_lex > weakest_lex:
            merged[weakest_pos] = cand_chunk
        else:
            break

    merged.sort(key=lambda chunk: chunk.score if chunk.score is not None else -1.0, reverse=True)
    return merged


def _cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    """Compute exact cosine similarity between two numeric vectors."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (math.sqrt(norm_a) * math.sqrt(norm_b))))


def _exact_hash_similarity_search(
    store: Any,
    content_hash: str,
    question: str,
    top_k: int,
) -> list[RetrievedChunk] | None:
    """
    Perform exact, deterministic cosine similarity search over all canonical chunks
    belonging to `content_hash` using stored ChromaDB embeddings.

    Avoids ChromaDB filtered HNSW graph misses where a single multi-document
    collection can nondeterministically drop the true highest-scoring chunk.
    Returns None if the store does not provide stored embeddings (e.g. unit-test mocks).
    """
    get_fn = getattr(store, "get", None)
    if not callable(get_fn):
        return None

    try:
        raw = get_fn(
            where={"content_hash": content_hash},
            include=["documents", "metadatas", "embeddings"],
        )
    except Exception:
        return None

    if not isinstance(raw, dict):
        return None

    ids = raw.get("ids")
    docs = raw.get("documents")
    metas = raw.get("metadatas")
    embs = raw.get("embeddings")
    if ids is None or docs is None or embs is None:
        return None
    if len(ids) == 0 or len(docs) != len(ids) or len(embs) != len(ids):
        return None

    try:
        query_vec = get_embeddings().embed_query(question)
    except Exception:
        return None

    scored: list[RetrievedChunk] = []
    for idx, cid in enumerate(ids):
        emb = embs[idx]
        if emb is None or len(emb) == 0:
            return None
        meta = metas[idx] if metas is not None and idx < len(metas) and isinstance(metas[idx], dict) else {}
        sim = _cosine_similarity(query_vec, emb)
        chunk_obj = _to_chunk_from_get_entry(str(meta.get("chunk_id") or cid), docs[idx] or "", meta, sim)
        if chunk_obj is not None:
            scored.append(chunk_obj)

    if not scored:
        return None

    scored.sort(key=lambda c: (-(c.score if c.score is not None else -1.0), c.chunk_index))
    return scored[:top_k]


def retrieve_chunks(
    content_hash: str,
    question: str,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """
    Retrieves the top_k most relevant canonical chunks for a question from ChromaDB,
    strictly filtered by content_hash. Uses exact deterministic cosine similarity
    over stored embeddings when available (with Chroma similarity_search fallback),
    plus a controlled case-insensitive lexical fallback for missed query terms.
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

    # 4. Perform content_hash-filtered similarity search, then verify exact
    #    deterministic cosine ranking over stored embeddings to prevent filtered
    #    HNSW graph misses from dropping the highest-scoring chunk.
    store = get_vector_store()
    results = store.similarity_search_with_score(
        cleaned_question,
        k=top_k,
        filter={"content_hash": content_hash},
    )
    if not results:
        return []

    exact_retrieved = _exact_hash_similarity_search(store, content_hash, cleaned_question, top_k)
    if exact_retrieved is not None:
        retrieved = exact_retrieved
    else:
        retrieved = [_to_retrieved_chunk(doc, distance) for doc, distance in results]
        retrieved.sort(key=lambda chunk: chunk.score if chunk.score is not None else -1.0, reverse=True)

    # 5. Controlled case-insensitive lexical fallback for missed query terms
    return _apply_lexical_fallback(store, content_hash, cleaned_question, retrieved, top_k)

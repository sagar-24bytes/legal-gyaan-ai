# Legal Gyaan AI — RAG Integration Contract

This document defines the exact integration contract between the FastAPI/SQLite service layer (Ojasvi) and the canonical RAG subsystem (`backend/app/rag/`, Sagar).

---

## 1. Identity Model

- **`document_id`** (`doc_<32 hex chars>`): Identifies a single ingestion/document record in SQLite. Every ingestion event receives a fresh `document_id`, even when content is identical to a prior upload.
- **`content_hash`** (64-char SHA-256 hex digest): Computed over the flattened canonical text (`canonicalize_documents()`): each non-empty `Document.page_content` has `\r\n`/`\r` normalized to `\n`, 3+ consecutive newlines collapsed to `\n\n`, outer whitespace stripped, and fragments joined with `"\n\n"`. Both hashing and chunking operate on this exact same `canonical_text`, so identical normalized text produces the same `content_hash` and chunk IDs across PDF, TXT, pasted text, image, and URL loaders.
- **Canonical Chunk IDs**: `{content_hash}_chunk_{chunk_index:04d}` (zero-based sequential across the flattened canonical text).
- **Canonical Vector Metadata**:
  - **Stored**: `content_hash` and intrinsic chunk metadata (`chunk_id`, `chunk_index`, `start_index`, `section_heading`).
  - **Excluded**: `document_id`, `source_type`, `source_name`, `source`, `url`, `title`, `file_name`, `file_type`, `ocr_method`, and `page` are stripped from canonical vectors.

---

## 2. Calling `ingest_source()`

```python
from app.rag import ingest_source
```

```python
def ingest_source(
    source_type: SourceType,
    source_input: str,
    source_name: str | None = None,
    title: str | None = None,
    find_duplicate_fn: Callable[[str], DuplicateReservation | dict[str, Any] | None] | None = None,
    persist_metadata_fn: Callable[[dict[str, Any]], None] | None = None,
    rollback_reservation_fn: Callable[[], None] | None = None,
) -> IngestResult:
```

### Source Input Requirements

| `source_type` | `source_input` | `source_name` | `title` |
| :--- | :--- | :--- | :--- |
| `"pdf"` | Local PDF file path | Original filename (recommended) | Optional |
| `"txt"` | Local TXT file path | Original filename (recommended) | Optional |
| `"text"` | Raw pasted text string | Optional label | Optional title |
| `"image"` | Local image path (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`) | Original filename (recommended) | Optional |
| `"url"` | Public `http://` or `https://` URL | Optional (loader extracts page `<title>` / hostname) | Optional |

---

## 3. Reservation Callbacks

Provide **all three** callbacks (`find_duplicate_fn`, `persist_metadata_fn`, `rollback_reservation_fn`) for DB-coordinated ingestion, or omit **all three** for standalone ChromaDB-only ingestion (not concurrency-safe). Partial callback sets raise `ValueError`.

### `find_duplicate_fn`
- **Signature**: `(content_hash: str) -> DuplicateReservation | dict[str, Any] | None`
- **When called**: After computing `content_hash` and generating a fresh `document_id`, **before** vector indexing.
- **Expected return**:
  - `DuplicateReservation(reservation_status=..., content_ready=..., canonical_document_id=..., canonical_chunk_count=...)` (or equivalent `dict`), where `reservation_status` is `"NEW"`, `"READY"`, `"DELETING"`, or `"FAILED"`.
  - Returning `None` is treated as `DuplicateReservation(reservation_status="NEW", content_ready=False)`.

### `persist_metadata_fn`
- **Signature**: `(metadata_record: dict[str, Any]) -> None`
- **When called**: For both `NEW` (after `add_chunks_for_hash` + `verify_hash_index` succeed) and `READY` (after `verify_hash_index` confirms the existing canonical index is complete).
- **Payload (`metadata_record`)**:
  ```python
  {
      "document_id": str,       # fresh doc_<32 hex> for this ingestion event
      "content_hash": str,      # 64-char SHA-256 hex digest
      "source_type": str,       # "pdf" | "txt" | "text" | "image" | "url"
      "source_name": str,       # resolved filename, title, or URL
      "title": str | None,      # document title
      "url": str | None,        # final resolved URL for "url", else None
      "num_pages": int,         # page count (>= 1)
      "num_chunks": int,        # chunk count (>= 1)
      "page_ranges": list[dict[str, int]],  # [{"start_char": int, "end_char": int, "page": int}, ...] for paginated PDFs, else []
  }
  ```
  *(Note: `page_ranges` maps character offsets in `canonical_text` to per-document page numbers. If the service layer constructs an ORM model via `Document(**metadata_record)`, it must pop/handle `page_ranges` explicitly.)*

### `rollback_reservation_fn`
- **Signature**: `() -> None`
- **When called**: On failure after reservation acquisition (chunking failure on `NEW`, verification failure, `add_chunks_for_hash` failure, or `persist_metadata_fn` failure). Exceptions from `rollback_reservation_fn` are logged so the original error is preserved.

---

## 4. Reservation States & Safe Rollback Behavior

| `reservation_status` | RAG Behavior |
| :--- | :--- |
| **`NEW`** | Indexes canonical chunks via `add_chunks_for_hash()`, verifies the complete `{content_hash}_chunk_{i:04d}` ID set via `verify_hash_index()`, then calls `persist_metadata_fn(metadata_record)`. On failure: deletes newly created `content_hash` vectors (if any were written) and calls `rollback_reservation_fn()`. |
| **`READY`** | Verifies the existing canonical index via `verify_hash_index(content_hash, expected_chunk_ids=expected_ids)` without rewriting vectors, then calls `persist_metadata_fn(metadata_record)` and returns `IngestResult` with the new `document_id` and `duplicate_of=reservation.canonical_document_id`. **CRITICAL**: If `persist_metadata_fn` fails on `READY`, RAG calls `rollback_reservation_fn()` and **never** deletes existing canonical vectors. |
| **`DELETING`** | Raises `AppError("BUSY", ...)` immediately without indexing or persisting metadata. |
| **`FAILED`** | Raises `AppError("INTERNAL_ERROR", ...)` immediately without reusing an incomplete canonical index. |

---

## 5. Calling `retrieve_chunks()` & Service-Layer Projection

```python
from app.rag import retrieve_chunks

chunks: list[RetrievedChunk] = retrieve_chunks(
    content_hash=document.content_hash,
    question=user_question,
    top_k=5,
)
```

- Validates `question` (`AppError("QUESTION_INVALID", ...)` if empty/whitespace or `> 1000` chars) and `top_k` (`ValueError` if not a positive `int`).
- Checks `hash_index_exists(content_hash)` (`AppError("DOCUMENT_NOT_FOUND", ...)` if absent).
- Filters ChromaDB by `{"content_hash": content_hash}` and returns `list[RetrievedChunk]` sorted descending by `score` (`1.0 - cosine_distance`, in `[-1.0, 1.0]`).
- **Placeholder/Unavailable Document Fields**:
  - `RetrievedChunk.document_id` is `""`.
  - `RetrievedChunk.source_type` is `None`.
  - `RetrievedChunk.source_name` is `None`.
  - `RetrievedChunk.page` is `None`.
  - `RetrievedChunk.url` is `None`.
  - `RetrievedChunk.title` is `None`.
- **Service-Layer Projection Requirement**: Before passing chunks to answer generation or constructing `Citation` objects, the API/service layer **must** project the selected SQLite `Document`'s authoritative `document_id`, `source_type`, `source_name`, `url`, `title`, and `page` (using the document's stored `page_ranges` and the chunk's canonical `start_index`; because `RetrievedChunk.page` is a scalar `int | None`, a chunk spanning two PDF pages projects the page containing its starting offset).

---

## 6. Canonical Deletion (`delete_hash_index()`)

```python
from app.rag import delete_hash_index

deleted_chunks: int = delete_hash_index(content_hash)
```

- Deletes all ChromaDB vectors matching `{"content_hash": content_hash}` (idempotent, returns `0` if absent).
- **Reference-Aware Deletion Belongs to the Service Layer**: Because multiple `document_id` records can share one `content_hash`, the RAG package does **not** track document references. The API/service layer must check SQLite reference counts and only call `delete_hash_index(content_hash)` when no active document records remain for that `content_hash`.

---

## 7. Error Propagation Expectations

- All domain errors from RAG raise `app.errors.AppError(code, message)` using the 18 frozen codes in `ERROR_CATALOGUE`.
- FastAPI's `AppError` handler converts them directly to the standard JSON error envelope with `exc.status_code`. Service wrappers must re-raise `AppError` unchanged (`except AppError: raise`).

---

## 8. Responsibility Split

| Concern | RAG Layer | Service Layer (FastAPI / SQLite) |
| :--- | :--- | :--- |
| Loading, OCR, SSRF URL fetch, chunking, embeddings | Yes | No |
| Content hashing & canonical Chroma indexing/verification | Yes | No |
| `find_duplicate_fn`, `persist_metadata_fn`, `rollback_reservation_fn` | Invokes hooks | Implements SQLite reservation & metadata persistence |
| Projecting `document_id`, `source_type`, `source_name` onto `RetrievedChunk` | No (`""` / `None`) | Yes |
| Reference-aware deletion (`delete_hash_index` when refs == 0) | Provides `delete_hash_index()` | Tracks references & invokes deletion |
| Upload disk storage & cleanup | Reads path | Saves & cleans up files |

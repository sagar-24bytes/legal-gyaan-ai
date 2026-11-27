# Legal Gyaan AI — RAG Integration Contract

This document defines the exact integration contract between the FastAPI/SQLite service layer (Ojasvi) and the RAG subsystem (`backend/app/rag/`, Sagar).

---

## 1. Calling `ingest_source()`

```python
from app.rag import ingest_source
```

```python
def ingest_source(
    source_type: SourceType,
    source_input: str,
    source_name: str | None = None,
    title: str | None = None,
    find_duplicate_fn: Callable[[str], str | None] | None = None,
    persist_metadata_fn: Callable[[dict[str, Any]], None] | None = None,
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

## 2. Database Integration Callbacks

Both callbacks are optional (default `None`) and keep the RAG package free of SQLAlchemy dependencies.

### `find_duplicate_fn`
- **Signature**: `(content_hash: str) -> str | None`
- **When called**: After computing the SHA-256 `content_hash`, **before** `document_id` generation, chunking, or ChromaDB indexing.
- **Expected return**:
  - Existing `document_id` (`str`, format `doc_<32 hex>`) if the `content_hash` already exists in SQLite.
  - `None` if no matching document exists.
- **Fallback if `None`**: RAG queries ChromaDB `where={"content_hash": content_hash}`.

### `persist_metadata_fn`
- **Signature**: `(metadata_record: dict[str, Any]) -> None`
- **When called**: Only for **new** (non-duplicate) documents, **after** `add_document_chunks()` succeeds in ChromaDB.
- **Not called** when a duplicate is detected.
- **Payload (`metadata_record`)**:
  ```python
  {
      "document_id": str,       # e.g. "doc_0123456789abcdef0123456789abcdef"
      "content_hash": str,      # 64-char SHA-256 hex digest
      "source_type": str,       # "pdf" | "txt" | "text" | "image" | "url"
      "source_name": str,       # resolved filename, title, or URL
      "title": str | None,      # document title
      "url": str | None,        # final resolved URL for "url", else None
      "num_pages": int,         # page count (>= 1)
      "num_chunks": int,        # indexed chunk count (>= 1)
  }
  ```
  *(Note: `warnings` is returned on `IngestResult.warnings`, not included in `metadata_record`.)*

---

## 3. Duplicate & Rollback Behavior

### Duplicate Ingestion
- If `find_duplicate_fn(content_hash)` (or ChromaDB fallback) returns an `existing_doc_id`:
  - RAG verifies `get_document_chunk_count(existing_doc_id) >= 1`.
  - No new chunks or vectors are created; `persist_metadata_fn` is **not** called.
  - Returns `IngestResult` with `document_id = existing_doc_id`, `duplicate_of = existing_doc_id`, and `num_chunks = existing_chunk_count >= 1`.
  - **Edge case**: If `existing_doc_id` has `0` chunks in ChromaDB, RAG raises `AppError("INTERNAL_ERROR", ...)`.
- **Service-layer requirement**: Do **not** execute `db.add(Document(...))` when `result.duplicate_of is not None`, and clean up any newly saved temporary upload file.

### Failure & Rollback
- If `find_duplicate_fn` raises: zero vectors are created; the exception propagates.
- If `add_document_chunks()` fails: `vectorstore.py` deletes any partial vectors for that `document_id` and re-raises the original exception; `persist_metadata_fn` is not called.
- If `persist_metadata_fn` raises: `ingestion.py` calls `delete_document_index(document_id)` to remove the newly indexed vectors (never touching other documents) and re-raises the original exception. If cleanup also fails, cleanup failure is logged and the original exception is preserved.

---

## 4. Calling `retrieve_chunks()`

```python
from app.rag import retrieve_chunks

chunks: list[RetrievedChunk] = retrieve_chunks(
    document_id=document_id,
    question=user_question,
    top_k=5,
)
```

- Validates `question` (`AppError("QUESTION_INVALID", ...)` if empty/whitespace or `> 1000` chars) and `top_k` (`ValueError` if not a positive `int`).
- Checks `document_exists(document_id)` (`AppError("DOCUMENT_NOT_FOUND", ...)` if absent).
- Returns `list[RetrievedChunk]` sorted descending by `score` (`1.0 - cosine_distance`, in `[-1.0, 1.0]`, **not** a percentage confidence). Nullable metadata (`page`, `url`, `title`, `section_heading`) is already restored to `None`.

---

## 5. Calling `delete_document_index()`

```python
from app.rag import delete_document_index

deleted_chunks: int = delete_document_index(document_id)
```

- Removes all ChromaDB chunks matching `{"document_id": document_id}` and returns the count deleted (`0` if not found).
- **Service-layer requirement**: Delete SQLite `Document` (cascading conversations/messages), remove uploaded file on disk if any, and call `delete_document_index(document_id)`.

---

## 6. Minimal Service Integration Example

```python
from sqlalchemy.orm import Session
from app.rag import delete_document_index, ingest_source
from app.schemas.contracts import IngestResult
from app.services.db import Document

def ingest_with_sqlite(db: Session, source_type: str, source_input: str, source_name: str | None = None) -> IngestResult:
    def find_dup(content_hash: str) -> str | None:
        row = db.query(Document.document_id).filter(Document.content_hash == content_hash).first()
        return row[0] if row else None

    def save_meta(rec: dict) -> None:
        doc = Document(**rec, status="ready", warnings=[])
        db.add(doc)
        db.commit()

    return ingest_source(
        source_type=source_type,
        source_input=source_input,
        source_name=source_name,
        find_duplicate_fn=find_dup,
        persist_metadata_fn=save_meta,
    )
```

---

## 7. Error Propagation Expectations

- All domain errors from RAG raise `app.errors.AppError(code, message)` using the 18 frozen codes in `ERROR_CATALOGUE`.
- FastAPI's `AppError` handler converts them directly to the standard JSON error envelope with `exc.status_code`. Service wrappers must re-raise `AppError` unchanged (`except AppError: raise`).

---

## 8. Responsibility Split

| Concern | RAG Layer | Service Layer (FastAPI / SQLite) |
| :--- | :--- | :--- |
| Loading, OCR, SSRF URL fetch, chunking, embeddings | Yes | No |
| Content hashing & Chroma vector indexing/rollback | Yes | No |
| `find_duplicate_fn` & `persist_metadata_fn` execution | Invokes hooks | Implements SQLite queries/commits |
| Concurrent duplicate prevention (`UNIQUE(content_hash)`) | No | Yes |
| Upload disk storage & cleanup | Reads path | Saves & cleans up files |

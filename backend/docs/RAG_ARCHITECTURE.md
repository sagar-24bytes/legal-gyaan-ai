# Legal Gyaan AI — RAG Architecture Documentation

---

## 1. Overview

The `backend/app/rag` package implements source loading, text normalization, SHA-256 content hashing, deterministic chunking, local BGE-small embeddings, canonical ChromaDB vector storage/deletion, and similarity retrieval for **Legal Gyaan AI**.

### Separation of Responsibilities

| Layer | Responsibility |
| :--- | :--- |
| **RAG (`backend/app/rag/`)** | Source loading, text normalization, SHA-256 hashing, canonical chunking (`{content_hash}_chunk_{chunk_index:04d}`), local BGE-small embeddings, canonical ChromaDB storage/verification/deletion keyed by `content_hash`, and canonical retrieval of `RetrievedChunk` evidence. |
| **FastAPI & Services (Ojasvi)** | HTTP upload/request handling, auth, rate limiting, SQLite metadata persistence (`documents`, `conversations`, `messages`), concurrency-safe content reservation (`NEW` / `READY` / `DELETING` / `FAILED`), reference-aware deletion orchestration, and projecting document-specific `document_id`, `source_type`, and `source_name` onto retrieved chunks before answer generation/citations. |
| **Answer Generation & LangGraph (Ojasvi)** | Evidence sufficiency checks, Ollama (`qwen2.5:7b`) structured generation, citation verification, and `AnswerResponse` assembly. |
| **React Frontend (Rohan)** | User interface for source submission, Q&A display, and citations. |

The RAG package has **zero dependency** on FastAPI, SQLAlchemy, or any database engine.

---

## 2. Technology Stack

Verified from `.venv` on the `sagar` branch:

- **Python**: `3.14.10`
- **LangChain**: `langchain-core 1.8.3`, `langchain-text-splitters 1.1.3`, `langchain-huggingface 1.2.3`, `langchain-chroma 1.1.0`
- **Vector Store**: `chromadb 1.5.9` (persistent local storage, HNSW cosine space)
- **Embeddings**: `sentence-transformers 6.3.0` with `BAAI/bge-small-en-v1.5` (384-dim, CPU, L2-normalized)
- **PDF Extraction**: `pymupdf 2.1` (digital text + 200 DPI page rendering)
- **OCR**: `pytesseract 0.3.13` + Tesseract OCR + `Pillow 13.0.0`
- **Web Fetching & HTML Parsing**: `httpx 0.28.1`, `beautifulsoup4 4.15.0`, `trafilatura 2.3.1`
- **Contracts & Validation**: `pydantic 2.14.3`
- **Testing**: `pytest 9.2.0`

---

## 3. Canonical Identity & Architecture Diagram

- **`document_id`**: Identifies an individual ingestion/document record (`doc_<32 hex chars>`). Every ingestion event—including duplicate content—receives a fresh `document_id`.
- **`content_hash`**: SHA-256 digest of normalized content. Identifies the shared canonical vector index in ChromaDB. Duplicate content gets a new `document_id` and reuses the existing canonical vectors.

```mermaid
flowchart TD
    subgraph Inputs["Input Sources"]
        PDF["PDF File"]
        TXT["TXT File"]
        TEXT["Pasted Text"]
        IMG["Image (PNG/JPG/TIFF)"]
        URL["Public HTTP/HTTPS URL"]
    end

    subgraph RAG_Ingest["RAG Ingestion Pipeline"]
        SR["source_router.py: ingest_source()"]
        LD["loaders.py (text / pdf / image / url)"]
        ING["ingestion.py: ingest_documents()"]
        HASH["SHA-256 Content Hash"]
        RES{"Reservation State\nNEW / READY / DELETING / FAILED"}
        CHK["chunking.py: chunk_documents(content_hash=...)"]
        EMB["embeddings.py: get_embeddings()"]
        VS["vectorstore.py: add_chunks_for_hash()"]
        VER["vectorstore.py: verify_hash_index()"]
    end

    subgraph DB_Hooks["Service Reservation Callbacks (No SQLite import in RAG)"]
        DB_DUP["find_duplicate_fn(content_hash)"]
        DB_SAVE["persist_metadata_fn(metadata_record)"]
        DB_RB["rollback_reservation_fn()"]
    end

    subgraph RAG_Ret["RAG Retrieval Pipeline"]
        Q["Question + content_hash"]
        RET["retrieval.py: retrieve_chunks()"]
        RC["list[RetrievedChunk]\n(document_id='', source_*=None)"]
        PROJ["Service Layer Projection\n(document_id, source_type, source_name)"]
    end

    CHROMA[("ChromaDB\nlegal_gyaan_chunks")]

    PDF & TXT & TEXT & IMG & URL --> SR --> LD --> ING --> HASH --> RES
    RES -. optional .-> DB_DUP
    RES -- "NEW" --> CHK --> EMB --> VS --> CHROMA
    VS --> VER
    VER -- "OK" --> DB_SAVE
    RES -- "READY" --> VER
    VER -- "READY OK" --> DB_SAVE
    VS -. on NEW error .-> DB_RB
    DB_SAVE -. on error .-> DB_RB

    Q --> RET --> CHROMA
    CHROMA --> RET --> RC --> PROJ
```

---

## 4. Supported Source Formats

| `source_type` | Loader Function | Input Expected | Validation & Limits (from Source Code) |
| :--- | :--- | :--- | :--- |
| `"pdf"` | `load_pdf_file(file_path)` | File path (`str \| Path`) | Rejects missing/corrupt/encrypted/0-page PDFs (`EXTRACTION_FAILED`). `MAX_PDF_PAGES = 100`, `MAX_OCR_PAGES = 30`, `OCR_THRESHOLD_CHARS = 30` non-whitespace chars, `OCR_DPI = 200`. |
| `"txt"` | `load_txt_file(file_path)` | File path (`str \| Path`) | Decodes UTF-8-SIG $\rightarrow$ UTF-8 $\rightarrow$ CP1252 (adds warning on CP1252). Rejects missing/unreadable (`EXTRACTION_FAILED`) and blank content (`EMPTY_CONTENT`). |
| `"text"` | `load_pasted_text(text, title=None)` | Raw text (`str`) | Enforces `MAX_PASTE_CHARS = 100_000` (`FILE_TOO_LARGE`) and non-empty normalized text (`EMPTY_CONTENT`). Auto-generates timestamp title if omitted. |
| `"image"` | `load_image_file(file_path)` | Image path (`str \| Path`) | Supports `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff` (`UNSUPPORTED_TYPE` otherwise). Enforces `MAX_UPLOAD_MB = 10` and `MAX_IMAGE_MEGAPIXELS = 25` (`FILE_TOO_LARGE`), EXIF transpose, Tesseract OCR (`OCR_ENGINE_MISSING` / `OCR_NO_TEXT`). |
| `"url"` | `load_url(url)` | HTTP/HTTPS URL (`str`) | Only `http`/`https`, no credentials, IDNA normalization, blocks localhost/private/loopback/link-local/reserved IPs (`URL_BLOCKED`), DNS pinning + `trust_env=False`, blocks HTTPS$\rightarrow$HTTP downgrades, `URL_MAX_REDIRECTS = 3`, `URL_TIMEOUT_S = 10`, `URL_MAX_BYTES = 2_000_000` (`URL_TOO_LARGE`), HTML-only (`URL_NOT_HTML`), `MAX_PASTE_CHARS = 100_000`. |

---

## 5. Ingestion & Reservation Workflow

1. **Source type & input validation (`source_router.py`)**: Rejects unknown `source_type` (`UNSUPPORTED_TYPE`) or blank `source_input` (`EMPTY_CONTENT`), and forwards `find_duplicate_fn`, `persist_metadata_fn`, and `rollback_reservation_fn` unchanged to `ingest_documents()`.
2. **Callback configuration check (`ingestion.py`)**: Requires either **all three** callbacks (`find_duplicate_fn`, `persist_metadata_fn`, `rollback_reservation_fn`) or **none** (standalone ChromaDB-only mode); partial callback sets raise `ValueError`.
3. **Loader dispatch (`source_router.py` $\rightarrow$ `loaders.py`)**: Calls the matching loader and receives `(documents, warnings)`.
4. **Canonical text flattening & content hashing (`chunking.canonicalize_documents`, `ingestion.compute_content_hash`)**:
   - Normalizes each `Document.page_content` via `normalize_canonical_text()`: converts `\r\n`/`\r` to `\n`, collapses 3+ consecutive newlines into `\n\n`, and strips outer whitespace.
   - Skips empty fragments and joins non-empty fragments with `"\n\n"` (preserving word boundaries) to form one `canonical_text` string, while recording document-specific `page_ranges` (`[{"start_char": int, "end_char": int, "page": int}, ...]`) for paginated sources (`[]` for non-paginated sources).
   - Computes the UTF-8 SHA-256 hex digest over `canonical_text`. Identical normalized text produces the same `content_hash` regardless of loader or number of `Document` objects.
5. **Fresh document identity (`ingestion.generate_document_id`)**: Always generates a new `document_id` (`doc_<32 hex chars>`) for the current ingestion event.
6. **Reservation state check**:
   - If `find_duplicate_fn` is provided, calls `find_duplicate_fn(content_hash)` and coerces it into `DuplicateReservation(reservation_status, content_ready, canonical_document_id, canonical_chunk_count)`.
   - If omitted (standalone fallback), checks `hash_index_exists(content_hash)` and maps to `READY` or `NEW`.
   - **`DELETING`**: Raises `AppError("BUSY", ...)` immediately without creating vectors or persisting metadata.
   - **`FAILED`**: Raises `AppError("INTERNAL_ERROR", ...)` immediately without treating an incomplete index as `READY`.
7. **Deterministic canonical chunking (`chunking.chunk_documents`)**: Operates on the exact same `canonical_text` produced by `canonicalize_documents(documents)` to generate deterministic chunk IDs `{content_hash}_chunk_{chunk_index:04d}` independent of loader `Document` or PDF page boundaries.
8. **Branching by reservation status**:
   - **`READY` (duplicate content)**: Calls `verify_hash_index(content_hash, expected_chunk_ids=expected_ids)`. If incomplete, runs `rollback_reservation_fn()` and raises `AppError("INTERNAL_ERROR", ...)`. If complete, skips vector writes, calls `persist_metadata_fn(metadata_record)`, and returns `IngestionOutcome(..., is_duplicate=True, duplicate_of=reservation.canonical_document_id)`. If `persist_metadata_fn` fails, **only** `rollback_reservation_fn()` runs—existing canonical vectors are **never** deleted.
   - **`NEW` (new canonical content)**: Calls `add_chunks_for_hash(content_hash, chunks)`, verifies the complete expected ID set via `verify_hash_index()`, then calls `persist_metadata_fn(metadata_record)`. If indexing fails, `add_chunks_for_hash()` rolls back any partial vectors for `content_hash` and `ingestion.py` invokes `rollback_reservation_fn()`. If post-index verification or `persist_metadata_fn` fails, `ingestion.py` deletes the newly created `content_hash` vectors via `delete_hash_index(content_hash)` and invokes `rollback_reservation_fn()`.
9. **`IngestResult` conversion (`source_router.py`)**: Maps `IngestionOutcome` into the shared Pydantic `IngestResult` contract.

---

## 6. Chunking Strategy

Implemented in `backend/app/rag/chunking.py`:

- **Splitter**: LangChain `RecursiveCharacterTextSplitter(add_start_index=True)`
- **Defaults**: `DEFAULT_CHUNK_SIZE = 800`, `DEFAULT_CHUNK_OVERLAP = 120`
- **Separators**: `["\n\n", "\n", ". ", " ", ""]`
- **Minimum Chunk Filter**: `MIN_CHUNK_CHARS = 20` non-whitespace characters; shorter chunks are discarded *before* assigning final `chunk_index` values so indices are gapless (`0, 1, 2, ...`).
- **Cross-Loader Canonical Determinism**: `chunk_documents()` operates on the flattened `canonical_text` from `canonicalize_documents()`, so multi-page PDFs and single-Document TXT/pasted/URL sources with identical normalized text produce identical `chunk_index`, `start_index`, and `{content_hash}_chunk_{chunk_index:04d}` IDs.
- **Chunk IDs**: Deterministic `{content_hash}_chunk_{chunk_index:04d}`.
- **Metadata Fields**: Sets `chunk_index`, `chunk_id`, `start_index` (offset into `canonical_text`), and `section_heading` (detected via `ARTICLE`, `Section`, `Clause`, numbered headings, or standalone uppercase lines).

---

## 7. Embeddings, Canonical Vector Storage, and Deletion

- **Embeddings (`backend/app/rag/embeddings.py`)**:
  - `get_embeddings()` is decorated with `@functools.lru_cache(maxsize=1)` (lazy-loaded once per process).
  - Reads `EMBEDDING_MODEL` (default `"BAAI/bge-small-en-v1.5"`) and `EMBEDDING_DEVICE` (default `"cpu"`), with `encode_kwargs={"normalize_embeddings": True}`.
- **ChromaDB (`backend/app/rag/vectorstore.py`)**:
  - Single shared collection: `"legal_gyaan_chunks"` with `collection_metadata={"hnsw:space": "cosine"}`.
  - Persistence directory resolved via `resolve_chroma_dir()`: uses explicit `persist_directory`, else `CHROMA_DIR` (anchored to repo root if relative), else `<repo_root>/backend/data/chroma`.
  - **Canonical Metadata Filtering (`_sanitize_canonical_metadata`)**:
    - **Stored**: `content_hash` and intrinsic chunk metadata (`chunk_id`, `chunk_index`, `start_index`, `section_heading`).
    - **Excluded**: Document-, layout-, and source-specific fields `document_id`, `source_type`, `source_name`, `source`, `url`, `title`, `file_name`, `file_type`, `ocr_method`, and `page` are stripped before storage so shared canonical vectors never retain uploader- or layout-specific metadata.
  - **Scalar Metadata Sentinels**: `section_heading=None` $\rightarrow$ `""`. Non-scalar types (`list`, `dict`) raise `ValueError`.
  - **Verification (`verify_hash_index`)**: Checks exact set equality against expected `{content_hash}_chunk_{i:04d}` IDs (not just count).
  - **Deletion (`delete_hash_index(content_hash)`)**: Queries IDs matching `{"content_hash": content_hash}` and deletes only those IDs (idempotent, returns `0` if absent).
  - **Reference-Aware Deletion Responsibility**: Because multiple `document_id` records may share one `content_hash`, reference-counting and deciding *when* a `content_hash` has zero remaining active references belongs to the API/service layer—not the RAG vectorstore.

---

## 8. Retrieval Workflow

Implemented in `backend/app/rag/retrieval.py`:

```python
def retrieve_chunks(
    content_hash: str,
    question: str,
    top_k: int = 5,
) -> list[RetrievedChunk]:
```

1. Validates `question`: strips whitespace, rejects empty/non-string or `> MAX_QUESTION_CHARS` (`1000`) with `AppError("QUESTION_INVALID", ...)`.
2. Validates `top_k`: rejects non-integers, `bool`, or `<= 0` with `ValueError`.
3. Checks `hash_index_exists(content_hash)`: raises `AppError("DOCUMENT_NOT_FOUND", ...)` if missing.
4. Executes `store.similarity_search_with_score(cleaned_question, k=top_k, filter={"content_hash": content_hash})` (database-level filtering, no minimum score cutoff).
5. Converts Chroma cosine distance to similarity: `max(-1.0, min(1.0, 1.0 - float(distance)))`.
6. Restores sentinels (`section_heading == ""` $\rightarrow$ `None`) and sorts descending by `score`.
7. Sets `document_id=""`, `source_type=None`, `source_name=None`, `page=None`, `url=None`, and `title=None` on every returned `RetrievedChunk`. The API/service layer must project the selected document's actual `document_id`, `source_type`, `source_name`, `url`, `title`, and `page` (derived from the document's `page_ranges` and chunk offset) before response generation and citation construction.
8. Returns `[]` if the canonical index exists but no chunks match.

---

## 9. Public RAG Interfaces

Exported via `backend/app/rag/__init__.py`:
- `ingest_source(source_type: SourceType, source_input: str, source_name: str | None = None, title: str | None = None, find_duplicate_fn: Callable[[str], DuplicateReservation | dict[str, Any] | None] | None = None, persist_metadata_fn: Callable[[dict[str, Any]], None] | None = None, rollback_reservation_fn: Callable[[], None] | None = None) -> IngestResult`
- `retrieve_chunks(content_hash: str, question: str, top_k: int = 5) -> list[RetrievedChunk]`
- `delete_hash_index(content_hash: str, persist_directory: str | Path | None = None) -> int`
- `hash_index_exists(content_hash: str, persist_directory: str | Path | None = None) -> bool`
- `get_hash_chunk_count(content_hash: str, persist_directory: str | Path | None = None) -> int`
- `verify_hash_index(content_hash: str, expected_chunk_count: int | None = None, expected_chunk_ids: list[str] | set[str] | None = None, persist_directory: str | Path | None = None) -> bool`

Additional module-level public interfaces:
- `ingestion.ingest_documents(...) -> IngestionOutcome`
- `ingestion.DuplicateReservation`, `ingestion.IngestionOutcome`, `ingestion.compute_content_hash`, `ingestion.generate_document_id`
- `vectorstore.add_chunks_for_hash(content_hash: str, chunks: list[Document], persist_directory: str | Path | None = None) -> int`
- `loaders`: `load_txt_file`, `load_pasted_text`, `load_pdf_file`, `load_image_file`, `load_url`

---

## 10. Shared Contracts and Errors

- **`SourceType`** (`backend/app/schemas/contracts.py`): `Literal["pdf", "txt", "text", "image", "url"]`
- **`IngestResult`**: `document_id` (`^doc_[0-9a-fA-F]{32}$`), `source_type`, `source_name`, `title`, `url`, `num_pages`, `num_chunks` (`>= 1`), `content_hash`, `duplicate_of`, `warnings`.
- **`RetrievedChunk`**: `chunk_id`, `document_id` (default `""`, accepts `""` or `^doc_[0-9a-fA-F]{32}$`), `text`, `source_type` (`SourceType | None = None`), `source_name` (`str | None = None`), `page`, `url`, `title`, `section_heading`, `chunk_index`, `score` (`[-1.0, 1.0]`).
- **`AppError(code, message)`** (`backend/app/errors.py`): Enforces the 18 frozen codes in `ERROR_CATALOGUE`. Codes raised by RAG: `UNSUPPORTED_TYPE` (415), `FILE_TOO_LARGE` (413), `EMPTY_CONTENT` (422), `EXTRACTION_FAILED` (422), `OCR_NO_TEXT` (422), `OCR_ENGINE_MISSING` (500), `URL_INVALID` (400), `URL_BLOCKED` (400), `URL_FETCH_FAILED` (502), `URL_NOT_HTML` (415), `URL_TOO_LARGE` (413), `DOCUMENT_NOT_FOUND` (404), `QUESTION_INVALID` (422), `BUSY` (409/503 per catalogue), `INTERNAL_ERROR` (500).

---

## 11. Configuration and Setup

1. **Virtual environment**: `B:\legal-gyaan-ai\.venv\Scripts\python.exe` (dependencies listed in `backend/requirements.txt`).
2. **Environment variables** (read from `app.config.settings` if present, else `<repo_root>/.env` / `os.environ`, see `.env.example`):
   - `CHROMA_DIR` (default `<repo_root>/backend/data/chroma`)
   - `EMBEDDING_MODEL` (`BAAI/bge-small-en-v1.5`), `EMBEDDING_DEVICE` (`cpu`)
   - `MAX_PASTE_CHARS` (`100000`), `MAX_PDF_PAGES` (`100`), `MAX_OCR_PAGES` (`30`), `MAX_UPLOAD_MB` (`10`), `MAX_IMAGE_MEGAPIXELS` (`25`)
   - `URL_TIMEOUT_S` (`10`), `URL_MAX_BYTES` (`2000000`), `URL_MAX_REDIRECTS` (`3`)
   - `MAX_QUESTION_CHARS` (`1000`)
   - `TESSERACT_CMD` (e.g. `C:/Program Files/Tesseract-OCR/tesseract.exe`, or resolved via `PATH`)
3. **Offline HuggingFace tests**: Set `HF_HUB_OFFLINE=1` when `BAAI/bge-small-en-v1.5` is already cached locally.

---

## 12. Testing

Test directory: `backend/tests/rag/`

| Test File | Scope |
| :--- | :--- |
| `test_text_loader.py` | TXT decoding (UTF-8, BOM, CP1252), normalization, pasted-text limits |
| `test_pdf_loader.py` | Digital PDF extraction, 200 DPI OCR fallback, page/OCR caps, encryption |
| `test_image_loader.py` | PNG/JPEG/TIFF OCR, size/megapixel limits, missing Tesseract, `OCR_NO_TEXT` |
| `test_url_loader.py` | SSRF blocking, DNS pinning, `trust_env=False`, IDNA, redirect/size limits |
| `test_chunking.py` | Splitting sizes, page-boundary isolation, heading detection, short-chunk filtering, `{content_hash}_chunk_{index:04d}` IDs |
| `test_vectorstore.py` | Embedding caching, Chroma cosine config, canonical metadata exclusion, sentinels, reopening, rollback, `verify_hash_index`, `delete_hash_index` |
| `test_ingestion.py` | SHA-256 hashing, `NEW`/`READY`/`DELETING`/`FAILED` reservation flows, safe rollback boundaries |
| `test_retrieval.py` | `content_hash`-filtered search, empty `document_id`/`None` source metadata, score conversion, sorting, sentinel restoration, errors |
| `test_source_router.py` | 5-source dispatch, `IngestResult` mapping, 3-callback forwarding & partial rejection |
| `test_rag_end_to_end.py` | Unmocked E2E ingestion, retrieval, filtering, duplicate, and canonical deletion (`tmp_path`) |
| `test_rag_reliability.py` | Repeated duplicates, near-duplicates, partial indexing failure, `READY` missing/corrupt canonical index |

- **Run complete RAG suite**:
  ```powershell
  & "B:\legal-gyaan-ai\.venv\Scripts\python.exe" -m pytest "backend\tests\rag" -v
  ```
- Every Chroma-touching test uses `tmp_path` or `tempfile.TemporaryDirectory` with `CHROMA_DIR` monkeypatched and `reset_vector_stores()` cleanup.

---

## 13. Known Limitations

1. **Standalone mode concurrency**: Calling `ingest_source()` / `ingest_documents()` without the three reservation callbacks is not concurrency-safe; production concurrency requires the SQLite/service layer's reservation table/locking.
2. **No cross-store ACID transaction**: SQLite and ChromaDB cannot share a two-phase commit; an abrupt process kill (`SIGKILL`) between `add_chunks_for_hash()` and `persist_metadata_fn()` can leave unreferenced vectors until reconciled by the service layer.
3. **Reference-aware deletion lives in the service layer**: The RAG vectorstore provides `delete_hash_index(content_hash)` only; reference counting across multiple `document_id` records sharing a `content_hash` must be enforced by the API/service layer before calling `delete_hash_index()`.
4. **Image & URL extraction limits**: Image OCR quality depends on Tesseract English recognition; `url_loader.py` intentionally does not execute JavaScript, so client-rendered SPAs without server HTML yield `EMPTY_CONTENT`.

---

## 14. Integration Boundary

- **Service layer (`document_service.py`)**: Supplies `find_duplicate_fn`, `persist_metadata_fn`, and `rollback_reservation_fn` backed by SQLite; persists a new `Document` row per ingestion event; projects the selected document's `document_id`, `source_type`, and `source_name` onto `RetrievedChunk` objects returned by `retrieve_chunks(content_hash, ...)`; and performs reference-aware deletion before calling `delete_hash_index(content_hash)`.
- **RAG package (`backend/app/rag/`)**: Owns loading, hashing, canonical chunking, embedding, canonical ChromaDB indexing/verification/rollback, and `content_hash` retrieval, remaining 100% SQLite- and FastAPI-agnostic.

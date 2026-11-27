# Legal Gyaan AI — RAG Architecture Documentation

---

## 1. Overview

The `backend/app/rag` package implements the document ingestion, chunking, embedding, ChromaDB vector storage, duplicate detection, deletion, and similarity retrieval subsystem for **Legal Gyaan AI**.

### Separation of Responsibilities

| Layer | Responsibility |
| :--- | :--- |
| **RAG (`backend/app/rag/`)** | Source loading, text normalization, SHA-256 hashing, chunking, local BGE-small embeddings, ChromaDB storage/filtering/deletion, and retrieval of `RetrievedChunk` evidence. |
| **FastAPI & Services (Ojasvi)** | HTTP upload/request handling, auth, rate limiting, SQLite metadata persistence (`documents`, `conversations`, `messages`), and wiring DB callbacks into `ingest_source()`. |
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

## 3. Architecture Diagram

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
        DUP{"Duplicate?\nfind_duplicate_fn or Chroma"}
        CHK["chunking.py: chunk_documents()"]
        EMB["embeddings.py: get_embeddings()"]
        VS["vectorstore.py: add_document_chunks()"]
    end

    subgraph DB_Hooks["Optional Service Callbacks (No SQLite import in RAG)"]
        DB_DUP["find_duplicate_fn(content_hash)"]
        DB_SAVE["persist_metadata_fn(metadata_record)"]
    end

    subgraph RAG_Ret["RAG Retrieval Pipeline"]
        Q["Question + document_id"]
        RET["retrieval.py: retrieve_chunks()"]
        RC["list[RetrievedChunk]"]
    end

    CHROMA[("ChromaDB\nlegal_gyaan_chunks")]

    PDF & TXT & TEXT & IMG & URL --> SR --> LD --> ING --> HASH --> DUP
    DUP -. optional .-> DB_DUP
    DUP -- "No" --> CHK --> EMB --> VS --> CHROMA
    VS -. optional .-> DB_SAVE
    DUP -- "Yes (existing ID)" --> SR

    Q --> RET --> CHROMA
    CHROMA --> RET --> RC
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

## 5. Ingestion Workflow

1. **Source type & input validation (`source_router.py`)**: Rejects unknown `source_type` (`UNSUPPORTED_TYPE`) or blank `source_input` (`EMPTY_CONTENT`).
2. **Loader dispatch (`source_router.py` $\rightarrow$ `loaders.py`)**: Calls the matching loader and receives `(documents, warnings)`.
3. **Text extraction & normalization (`text_loader.normalize_text`)**: Normalizes `\r\n`/`\r` to `\n`, collapses 3+ newlines to 2, strips outer whitespace.
4. **Content hashing (`ingestion.compute_content_hash`)**: Normalizes each document's text, preserves order, joins with `"\n\n\x00\n\n"`, and computes UTF-8 SHA-256 hex digest.
5. **Duplicate detection (`ingestion.find_duplicate_by_hash`)**:
   - Calls `find_duplicate_fn(content_hash)` if supplied; otherwise queries ChromaDB `where={"content_hash": content_hash}`.
   - If found, checks `get_document_chunk_count(existing_doc_id)`. If `>= 1`, returns existing `document_id`, `duplicate_of=existing_doc_id`, and `num_chunks=existing_chunk_count` without creating vectors. If `0`, raises `AppError("INTERNAL_ERROR", ...)`.
6. **Chunking (`chunking.chunk_documents`)**: Generates one `document_id` (`doc_<32 hex chars>`) and splits each input `Document` independently.
7. **Embedding & ChromaDB indexing (`vectorstore.add_document_chunks`)**: Converts nullable metadata to scalar sentinels, attaches `content_hash`, and calls `store.add_documents(documents=..., ids=chunk_ids)`. On indexing failure, rolls back via `delete_document_index(document_id)` and re-raises the original exception.
8. **Optional metadata persistence callback (`persist_metadata_fn`)**: If provided, receives `metadata_record`. On failure, rolls back ChromaDB vectors via `delete_document_index(document_id)` (logging any cleanup failure separately) and re-raises the original exception.
9. **`IngestResult` conversion (`source_router.py`)**: Maps `IngestionOutcome` into the shared Pydantic `IngestResult` contract.

---

## 6. Chunking Strategy

Implemented in `backend/app/rag/chunking.py`:

- **Splitter**: LangChain `RecursiveCharacterTextSplitter(add_start_index=True)`
- **Defaults**: `DEFAULT_CHUNK_SIZE = 800`, `DEFAULT_CHUNK_OVERLAP = 120`
- **Separators**: `["\n\n", "\n", ". ", " ", ""]`
- **Minimum Chunk Filter**: `MIN_CHUNK_CHARS = 20` non-whitespace characters; shorter chunks are discarded *before* assigning final `chunk_index` values so indices are gapless (`0, 1, 2, ...`).
- **Page-Boundary Guarantee**: Each input `Document` is split independently so chunks never cross PDF page boundaries.
- **Chunk IDs**: Deterministic `{document_id}_chunk_{chunk_index:04d}`.
- **Metadata Fields**: Preserves source metadata and sets `document_id`, `chunk_index`, `chunk_id`, `start_index`, and `section_heading` (detected via `ARTICLE`, `Section`, `Clause`, numbered headings, or standalone uppercase lines).

---

## 7. Embeddings and Vector Storage

- **Embeddings (`backend/app/rag/embeddings.py`)**:
  - `get_embeddings()` is decorated with `@functools.lru_cache(maxsize=1)` (lazy-loaded once per process).
  - Reads `EMBEDDING_MODEL` (default `"BAAI/bge-small-en-v1.5"`) and `EMBEDDING_DEVICE` (default `"cpu"`), with `encode_kwargs={"normalize_embeddings": True}`.
- **ChromaDB (`backend/app/rag/vectorstore.py`)**:
  - Single shared collection: `"legal_gyaan_chunks"` with `collection_metadata={"hnsw:space": "cosine"}`.
  - Persistence directory resolved via `resolve_chroma_dir()`: uses explicit `persist_directory`, else `CHROMA_DIR` (anchored to repo root if relative), else `<repo_root>/backend/data/chroma`.
  - **Scalar Metadata Sentinels**: `page=None` $\rightarrow$ `-1`, `url=None` $\rightarrow$ `""`, `title=None` $\rightarrow$ `""`, `section_heading=None` $\rightarrow$ `""`, `ocr_method=None` $\rightarrow$ `""`. Non-scalar types (`list`, `dict`) raise `ValueError`.
  - **Deletion**: `delete_document_index(document_id)` queries IDs matching `{"document_id": document_id}` and deletes only those IDs.
  - **Duplicate Fallback**: `find_duplicate_by_hash()` queries `store.get(where={"content_hash": content_hash}, limit=1)` when `find_duplicate_fn` is `None`.

---

## 8. Retrieval Workflow

Implemented in `backend/app/rag/retrieval.py`:

```python
def retrieve_chunks(
    document_id: str,
    question: str,
    top_k: int = 5,
) -> list[RetrievedChunk]:
```

1. Validates `question`: strips whitespace, rejects empty/non-string or `> MAX_QUESTION_CHARS` (`1000`) with `AppError("QUESTION_INVALID", ...)`.
2. Validates `top_k`: rejects non-integers, `bool`, or `<= 0` with `ValueError`.
3. Checks `document_exists(document_id)`: raises `AppError("DOCUMENT_NOT_FOUND", ...)` if missing.
4. Executes `store.similarity_search_with_score(cleaned_question, k=top_k, filter={"document_id": document_id})` (database-level filtering, no minimum score cutoff).
5. Converts Chroma cosine distance to similarity: `max(-1.0, min(1.0, 1.0 - float(distance)))`.
6. Restores sentinels (`page == -1` $\rightarrow$ `None`, `""` $\rightarrow$ `None` for `url`, `title`, `section_heading`) and sorts descending by `score`.
7. Returns `[]` if the document exists but no chunks match.

---

## 9. Public RAG Interfaces

Exported via `backend/app/rag/__init__.py`:
- `ingest_source(source_type: SourceType, source_input: str, source_name: str | None = None, title: str | None = None, find_duplicate_fn: Callable[[str], str | None] | None = None, persist_metadata_fn: Callable[[dict[str, Any]], None] | None = None) -> IngestResult`
- `retrieve_chunks(document_id: str, question: str, top_k: int = 5) -> list[RetrievedChunk]`
- `delete_document_index(document_id: str, persist_directory: str | Path | None = None) -> int`
- `document_exists(document_id: str, persist_directory: str | Path | None = None) -> bool`

Additional module-level public interfaces:
- `ingestion.ingest_documents(documents: list[Document], source_type: str, source_name: str | None = None, title: str | None = None, url: str | None = None, warnings: list[str] | None = None, find_duplicate_fn: Callable[[str], str | None] | None = None, persist_metadata_fn: Callable[[dict[str, Any]], None] | None = None, persist_directory: str | Path | None = None) -> IngestionOutcome`
- `vectorstore.add_document_chunks(document_id: str, chunks: list[Document], content_hash: str, persist_directory: str | Path | None = None) -> int`
- `vectorstore.get_document_chunk_count(document_id: str, persist_directory: str | Path | None = None) -> int`
- `loaders`: `load_txt_file`, `load_pasted_text`, `load_pdf_file`, `load_image_file`, `load_url`

### Callback Behavior (`find_duplicate_fn`, `persist_metadata_fn`)
- `find_duplicate_fn(content_hash: str) -> str | None`: Called **before** `generate_document_id()`, chunking, and vector indexing. Exceptions propagate immediately with zero vectors created.
- `persist_metadata_fn(metadata_record: dict[str, Any]) -> None`: Called **after** `add_document_chunks()` succeeds (skipped on duplicates). On exception, `delete_document_index(document_id)` rolls back the new vectors and the original exception is re-raised.

---

## 10. Shared Contracts and Errors

- **`SourceType`** (`backend/app/schemas/contracts.py`): `Literal["pdf", "txt", "text", "image", "url"]`
- **`IngestResult`**: `document_id` (`^doc_[0-9a-fA-F]{32}$`), `source_type`, `source_name`, `title`, `url`, `num_pages`, `num_chunks` (`>= 1`), `content_hash`, `duplicate_of`, `warnings`.
- **`RetrievedChunk`**: `chunk_id`, `document_id`, `text`, `source_type`, `source_name`, `page`, `url`, `title`, `section_heading`, `chunk_index`, `score` (`[-1.0, 1.0]`).
- **`AppError(code, message)`** (`backend/app/errors.py`): Enforces the 18 frozen codes in `ERROR_CATALOGUE`. Codes raised by RAG: `UNSUPPORTED_TYPE` (415), `FILE_TOO_LARGE` (413), `EMPTY_CONTENT` (422), `EXTRACTION_FAILED` (422), `OCR_NO_TEXT` (422), `OCR_ENGINE_MISSING` (500), `URL_INVALID` (400), `URL_BLOCKED` (400), `URL_FETCH_FAILED` (502), `URL_NOT_HTML` (415), `URL_TOO_LARGE` (413), `DOCUMENT_NOT_FOUND` (404), `QUESTION_INVALID` (422), `INTERNAL_ERROR` (500).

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
| `test_chunking.py` | Splitting sizes, page-boundary isolation, heading detection, short-chunk filtering |
| `test_vectorstore.py` | Embedding caching, Chroma cosine config, sentinels, reopening, rollback |
| `test_ingestion.py` | SHA-256 hashing, duplicate chunk count, DB/Chroma rollback boundaries |
| `test_retrieval.py` | Document-filtered search, score conversion, sorting, sentinel restoration, errors |
| `test_source_router.py` | 5-source dispatch, `IngestResult` mapping, DB callbacks & rollback |
| `test_rag_end_to_end.py` | Unmocked E2E ingestion, retrieval, filtering, duplicate, and deletion (`tmp_path`) |
| `test_rag_reliability.py` | Repeated duplicates, near-duplicates, partial indexing failure, missing-vector duplicate |

- **Run complete RAG suite**:
  ```powershell
  & "B:\legal-gyaan-ai\.venv\Scripts\python.exe" -m pytest "backend\tests\rag" -v
  ```
- **Run a focused test file**:
  ```powershell
  & "B:\legal-gyaan-ai\.venv\Scripts\python.exe" -m pytest "backend\tests\rag\test_rag_end_to_end.py" -v
  ```
- Every Chroma-touching test uses `tmp_path` or `tempfile.TemporaryDirectory` with `CHROMA_DIR` monkeypatched and `reset_vector_stores()` cleanup.

---

## 13. Known Limitations

1. **Non-atomic duplicate check & indexing (Confirmed)**: `find_duplicate_by_hash()` and `add_document_chunks()` are separate steps; ChromaDB has no unique constraint on `content_hash`.
2. **Concurrent duplicate race (Confirmed)**: Two concurrent requests with identical new content can both pass duplicate detection and create separate vectors unless the SQLite/service layer enforces a `UNIQUE` constraint on `content_hash` or serializes per-hash ingestion.
3. **No cross-store ACID transaction (Confirmed)**: SQLite and ChromaDB cannot share a two-phase commit; an abrupt process kill (`SIGKILL`) between `add_document_chunks()` and `persist_metadata_fn()` can leave orphaned vectors.
4. **Image & URL extraction limits (Confirmed)**: Image OCR quality depends on Tesseract English recognition; `url_loader.py` intentionally does not execute JavaScript, so client-rendered SPAs without server HTML yield `EMPTY_CONTENT`.

---

## 14. Integration Boundary

- **Service layer (`document_service.py`)**: Supplies `find_duplicate_fn` and `persist_metadata_fn` backed by SQLite, handles `duplicate_of` without duplicate `db.add()` inserts, enforces `content_hash` uniqueness, and calls `delete_document_index()` on document deletion.
- **RAG package (`backend/app/rag/`)**: Owns loading, hashing, chunking, embedding, ChromaDB indexing/rollback, retrieval, and deletion, remaining 100% SQLite- and FastAPI-agnostic.

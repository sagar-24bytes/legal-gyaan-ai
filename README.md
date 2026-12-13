# Legal Gyaan AI

**Evidence-Grounded Legal Document Assistant powered by Local RAG, LangGraph and Self-Hosted LLMs**

Legal Gyaan AI is a locally hosted Retrieval-Augmented Generation (RAG) web application developed as a final-year B.Tech Computer Science and Engineering (AI/ML) project. It enables users to ingest documents and ask focused questions answered strictly from verified source excerpts, with deterministic citation checks, conditional semantic support verification, and honest abstention when evidence is missing.

> **Disclaimer:** Legal Gyaan AI provides informational assistance based strictly on supplied document content. It is not a substitute for professional legal advice, and users should verify important details against the original source documents.

---

## Supported Inputs

Verified against `backend/app/rag/source_router.py` and the RAG loaders:
- **PDF documents** (page-by-page extraction via PyMuPDF)
- **TXT files** (UTF-8 / text decoding)
- **Pasted text** (up to `100,000` characters by default)
- **PNG and JPG/JPEG images** (local extraction via Pillow and Tesseract OCR)
- **Public HTTP/HTTPS webpage URLs** (fetched and extracted via `httpx`, `trafilatura`, and `beautifulsoup4`)

---

## Table of Contents

- [A. Project Introduction](#a-project-introduction)
- [B. Features](#b-features)
- [C. Technology Stack](#c-technology-stack)
- [D. System Architecture](#d-system-architecture)
- [E. RAG and Answer-Verification Workflow](#e-rag-and-answer-verification-workflow)
- [F. Screenshots](#f-screenshots)
- [G. Prerequisites](#g-prerequisites)
- [H. Complete Installation and Setup from Scratch](#h-complete-installation-and-setup-from-scratch)
- [I. Running the Project After Initial Setup](#i-running-the-project-after-initial-setup)
- [J. Project Directory Structure](#j-project-directory-structure)
- [K. API Documentation](#k-api-documentation)
- [L. Testing](#l-testing)
- [M. Security and Data Persistence](#m-security-and-data-persistence)
- [N. Troubleshooting](#n-troubleshooting)
- [O. Team Contributions](#o-team-contributions)
- [P. Future Enhancements](#p-future-enhancements)

---

## A. Project Introduction

### Problem
Reviewing dense contracts, legal notices, policies, and study guides is slow and error-prone. Conventional LLM chatbots rely on parametric memory rather than strict document grounding, which can lead to unsupported assertions, fabricated quotations, or wrong citations. Sending sensitive documents to external cloud LLM APIs also introduces privacy and recurring cost concerns.

### Solution
Legal Gyaan AI runs a self-hosted RAG and verification pipeline on local infrastructure:
- **Local embeddings and vector storage** (`BAAI/bge-small-en-v1.5` and ChromaDB) index document chunks on local disk.
- **Self-hosted LLM inference** (`qwen2.5:7b` via Ollama) evaluates evidence sufficiency, generates atomic claims with verbatim quotations, and runs semantic support verification when `LLM_SUPPORT_CHECK` is enabled.
- **Always-on deterministic quotation verification** confirms every cited quote exists verbatim in its retrieved chunk before inclusion in the final answer, with bounded retry refinement and honest abstention or clarification when evidence is lacking.

### Objectives
- Deliver citation-backed answers grounded strictly in the selected source document.
- Support multi-format ingestion across PDFs, TXT files, pasted text, images (OCR), and public webpages.
- Deduplicate identical normalized content in ChromaDB via SHA-256 `content_hash` while preserving per-document metadata and PDF page numbers in SQLite.
- Provide a responsive React interface backed by a FastAPI API and an Nginx reverse proxy.

### Intended Users and Use Cases
- **Students and researchers** analyzing dense PDF study guides, statutes, or regulatory briefs.
- **Legal and compliance reviewers** locating exact clauses, obligations, and figures with page-level citations.
- **Developers and evaluators** studying LangGraph verification workflows, deterministic citation checking, and local RAG architecture.

---

## B. Features

### Document Ingestion and Processing
- **Multiple source formats:** Accepts PDF, TXT, pasted text, PNG/JPG/JPEG images, and public HTTP/HTTPS URLs.
- **Text extraction and OCR:** Uses PyMuPDF for PDFs, `trafilatura` and `beautifulsoup4` for webpages (with SSRF, redirect, and byte-limit safeguards), and local Tesseract OCR for images.
- **Structure-aware chunking:** Splits normalized text with `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`) and deterministic IDs (`{content_hash}_chunk_{index:04d}`).
- **Metadata and page-number preservation:** Stores `chunk_index`, `start_index`, and detected `section_heading` on chunks while persisting per-document `page_ranges` in SQLite for accurate document-specific page attribution.
- **Content-hash deduplication:** Computes a SHA-256 `content_hash` over normalized text and shares one canonical ChromaDB index per unique hash using SQLite reservation callbacks and reference-aware deletion.

### RAG and Retrieval
- **Local embeddings:** Embeds chunks and queries on CPU using Hugging Face `BAAI/bge-small-en-v1.5`.
- **ChromaDB persistent vector storage:** Stores canonical vectors locally (`backend/data/chroma`, `hnsw:space: cosine`).
- **Semantic retrieval:** Retrieves top-k cosine-similarity chunks (`TOP_K=5` by default).
- **Document-scoped retrieval:** Filters ChromaDB queries by the selected document's `content_hash` and projects the selected document's metadata and PDF page numbers onto retrieved chunks.

### Answer Generation and Verification
- **LangChain and LangGraph workflow:** Orchestrates evidence preparation, sufficiency gating, generation, verification, retry, and response assembly in a compiled `StateGraph`.
- **Local Qwen2.5 7B inference:** Runs structured JSON-schema generation, sufficiency checks, and support checks through local Ollama.
- **Evidence-grounded atomic claims:** Decomposes answers into individual factual claims referencing chunk aliases (`[C1]`, `[C2]`, ...) and verbatim quotations.
- **Exact quotation verification:** Deterministic verification (`find_quote_in_text`) is always performed, checking that every cited quote appears verbatim in its referenced chunk (with safe outer-quote unwrapping and unambiguous single-chunk alias reconciliation run only when exact matching succeeds).
- **Semantic support verification:** Controlled by `LLM_SUPPORT_CHECK` (default `true`); when enabled, evaluates verified quotations alongside `<user_question>`, `<cited_source_context>`, and `<document_structural_context>`.
- **Citation attribution:** Deduplicates verified citations and maps zero-based `citation_indices` and `[1]`, `[2]` answer markers with source metadata and PDF page numbers.
- **Bounded retries and refinement:** Enforces `MAX_RETRIES=1`, preserving valid first-pass claims and supplying deterministic chunk-level `Evidence-location result:` diagnostics for the revision pass.
- **Abstention and clarification:** Returns `abstained` when evidence is insufficient or unverified, and `needs_clarification` when a query is empty or obviously ambiguous.

### Frontend and Application
- **Dashboard:** Displays backend/subsystem readiness and recent documents.
- **Document library:** Lists ingested documents with search/pagination, metadata, download, and deletion.
- **Document uploading and ingestion:** Dedicated UI for file upload, raw text paste, and webpage URL ingestion.
- **Document-scoped chat:** Interactive Q&A scoped to a chosen document.
- **Conversation history:** Persists threads in SQLite and restores active conversations across page refreshes via `sessionStorage` and `GET /conversations/{conversation_id}`.
- **Sources and citations panel:** Interactive panel and numbered citation buttons showing exact quotes, source metadata, and PDF page numbers.

---

## C. Technology Stack

| Technology | Purpose | Project Usage |
| --- | --- | --- |
| **Python** | Backend runtime | Runs FastAPI, RAG ingestion/retrieval, LangGraph workflow, and pytest suite (tested on Python 3.14; 3.11+ recommended) |
| **FastAPI and Uvicorn** | REST API server and ASGI host | Exposes `/health`, `/documents`, `/chat`, `/conversations`, and Swagger/ReDoc docs ([backend/app/main.py](backend/app/main.py)) |
| **Pydantic v2 and pydantic-settings** | Validation and settings management | Defines contracts and loads `.env` configuration ([backend/app/config.py](backend/app/config.py), [backend/app/schemas/](backend/app/schemas/)) |
| **SlowAPI** | Rate limiting | Enforces per-IP limits on protected API routes ([backend/app/services/security.py](backend/app/services/security.py)) |
| **SQLite and SQLAlchemy** | Relational persistence | Stores documents, `page_ranges`, reservations, conversations, and messages ([backend/app/services/db.py](backend/app/services/db.py)) |
| **LangChain** | Prompting and integrations | Builds structured prompts and connects Ollama, HuggingFace, and Chroma ([backend/app/answer/](backend/app/answer/)) |
| **LangGraph** | Stateful workflow orchestration | Compiles the `StateGraph` for sufficiency, generation, verification, retry, and assembly ([backend/app/answer/graph.py](backend/app/answer/graph.py)) |
| **Ollama (`qwen2.5:7b`)** | Local LLM runtime | Serves `qwen2.5:7b` locally for structured claim generation, sufficiency gating, and support checks ([backend/app/answer/model.py](backend/app/answer/model.py)) |
| **Hugging Face Sentence Transformers** | Dense embedding runtime | Loads `BAAI/bge-small-en-v1.5` locally on CPU for chunk and query embeddings ([backend/app/rag/embeddings.py](backend/app/rag/embeddings.py)) |
| **ChromaDB** | Persistent vector database | Stores canonical content-hash-indexed chunk vectors (`legal_gyaan_chunks`) ([backend/app/rag/vectorstore.py](backend/app/rag/vectorstore.py)) |
| **PyMuPDF (`pymupdf`)** | PDF parsing | Extracts text per PDF page and records page counts ([backend/app/rag/pdf_loader.py](backend/app/rag/pdf_loader.py)) |
| **Pillow and `pytesseract` (Tesseract OCR)** | Image validation and local OCR | Checks image megapixels and extracts text from PNG/JPG uploads ([backend/app/rag/image_loader.py](backend/app/rag/image_loader.py)) |
| **`httpx`, `trafilatura`, `beautifulsoup4`** | Webpage fetching and extraction | Safely fetches public URLs and extracts clean webpage text ([backend/app/rag/url_loader.py](backend/app/rag/url_loader.py)) |
| **React 19 and TypeScript** | Frontend UI framework | Powers pages, hooks, API client, and citation views ([frontend/src/](frontend/src/)) |
| **Vite 7 and Tailwind CSS v4** | Frontend bundler and styling | Builds production assets and provides responsive styling ([frontend/vite.config.ts](frontend/vite.config.ts)) |
| **React Router, `react-markdown`, `lucide-react`** | Routing, Markdown, icons | Client navigation, safe answer rendering, and UI icons ([frontend/package.json](frontend/package.json)) |
| **Docker and Nginx** | Frontend container and reverse proxy | Multi-stage build serving static UI and proxying `/api/*` with `X-Access-Token` ([frontend/compose.yaml](frontend/compose.yaml), [frontend/nginx.conf.template](frontend/nginx.conf.template)) |
| **Pytest, Vitest, Testing Library, Playwright** | Automated testing | Backend unit/integration tests and frontend unit, component, and E2E tests ([backend/tests/](backend/tests/), [frontend/tests/](frontend/tests/), [frontend/e2e/](frontend/e2e/)) |

---

## D. System Architecture

Legal Gyaan AI runs as a self-contained local stack orchestrated from the root `compose.yaml`:
- **React frontend** is built inside a multi-stage Docker image (`frontend/Dockerfile`) and served by **Nginx** on `127.0.0.1:3000`.
- **Nginx reverse proxy** forwards `/api/*` requests to the **FastAPI** backend container (`http://backend:8000` over the shared Docker network), injecting `X-Access-Token` server-side so secrets never enter browser JavaScript.
- **FastAPI backend** runs inside the `legal-gyaan-backend` container (`backend/Dockerfile`), validates requests, enforces token authentication and rate limits, orchestrates ingestion and chat, and persists state to a Docker volume (`backend_data` at `/app/backend/data`).
- **Ollama** runs on the host (`http://host.docker.internal:11434` from inside the container) to serve `qwen2.5:7b` locally, while **BAAI/bge-small-en-v1.5** and **ChromaDB** handle embeddings and vector storage inside the backend container's persistent volume.

```mermaid
flowchart LR
    subgraph UserFrontend["1. User and Frontend"]
        User(["User Browser"]) -->|"HTTP :3000"| ReactUI["React + TypeScript + Vite UI"]
    end

    subgraph Proxy["2. Docker / Nginx Reverse Proxy"]
        ReactUI -->|"Same-origin /api/*"| Nginx["Nginx Proxy\n(injects X-Access-Token)"]
    end

    subgraph Backend["3. FastAPI Backend Container"]
        Nginx -->|"HTTP http://backend:8000"| FastAPI["FastAPI App\n(Auth + SlowAPI Rate Limiter)"]
    end

    subgraph Ingestion["4. Document Ingestion & Indexing"]
        FastAPI --> Router["Source Router\n(PDF / TXT / Text / Image / URL)"]
        Router --> Extract["PyMuPDF / Text / Tesseract OCR / Trafilatura"]
        Extract --> NormChunk["Canonical Normalize + SHA-256\n+ RecursiveCharacterTextSplitter"]
        NormChunk --> Embed["BAAI/bge-small-en-v1.5\n(CPU Embeddings)"]
    end

    subgraph QAFlow["5. Retrieval & LangGraph Answer Workflow"]
        FastAPI --> Retriever["Canonical Retriever\n(filtered by content_hash)"]
        Retriever -->|"Chunks + Projected Pages"| Graph["LangGraph StateGraph"]
        Graph <-->|"Structured JSON"| Ollama["Ollama (qwen2.5:7b)"]
        Graph --> Verify["Deterministic Quote Verification (Always)\n+ Semantic Support Check (if LLM_SUPPORT_CHECK=true)"]
        Verify -->|"Conditional Retry (max 1)"| Graph
        Verify --> Assembly["Response Assembly & Citations"]
        Assembly --> FastAPI
    end

    subgraph Persistence["6. Local Persistence (backend/data)"]
        Uploads[("uploads/\nOriginal Files")]
        SQLite[("app.db (SQLite)\nDocuments, page_ranges,\nConversations, Messages")]
        Chroma[("chroma/ (ChromaDB)\nCanonical Chunks by content_hash")]
    end

    FastAPI --> Uploads
    FastAPI <--> SQLite
    Embed --> Chroma
    Retriever <--> Chroma
    FastAPI -->|"JSON Response"| Nginx
    Nginx --> ReactUI
```

---

## E. RAG and Answer-Verification Workflow

1. **Document submission:** The user submits a PDF, TXT, or image file, pastes text, or enters a public URL (`POST /documents/upload`, `/documents/text`, or `/documents/url`).
2. **Source loader selection:** `source_router.py` selects the appropriate loader (`pdf_loader.py`, `text_loader.py`, `image_loader.py`, or `url_loader.py`) so each format is validated and parsed cleanly.
3. **Text extraction or OCR:** Text is extracted directly from PDFs, TXT files, and webpages, while PNG/JPG images are processed locally with Tesseract OCR (`pytesseract`).
4. **Content normalization:** `canonicalize_documents()` flattens and normalizes whitespace across pages into one canonical text stream while recording per-page character offsets (`page_ranges`) for PDFs.
5. **Content-hash generation:** A SHA-256 `content_hash` is computed from the normalized text so identical content shares one canonical vector index across formats.
6. **Chunking:** `chunk_documents()` splits canonical text using `RecursiveCharacterTextSplitter` (`800` chars, `120` overlap) and assigns deterministic IDs (`{content_hash}_chunk_{index:04d}`).
7. **Metadata preservation:** Intrinsic chunk metadata (`content_hash`, `chunk_id`, `chunk_index`, `start_index`, `section_heading`) stays with chunks, while document-specific metadata (`document_id`, `source_name`, `page_ranges`) is stored in SQLite.
8. **Embedding generation:** For new `content_hash` entries, `BAAI/bge-small-en-v1.5` generates dense embeddings locally on CPU.
9. **Vector storage:** Embeddings and canonical chunk metadata are stored in ChromaDB (`legal_gyaan_chunks`) and verified before SQLite commits the document record.
10. **User question:** The user selects a document and submits a question (`POST /chat`).
11. **Query embedding and retrieval:** `retrieve_chunks()` embeds the question with `BAAI/bge-small-en-v1.5` and retrieves top-k cosine-similarity chunks (`TOP_K=5`) filtered by the document's `content_hash`.
12. **Chunk and metadata preparation:** `chat_service.py` projects the selected document's `document_id`, `source_type`, `source_name`, `url`, `title`, and resolved PDF `page` (from `page_ranges` and `start_index`) onto retrieved chunks.
13. **Evidence sufficiency evaluation:** LangGraph runs `check_sufficiency` (deterministic empty/ambiguity checks plus structured LLM evaluation when `LLM_SUFFICIENCY_CHECK=true`) to filter out vague queries or missing evidence early.
14. **Claim and quote generation:** `generate_answer` prompts `qwen2.5:7b` via Ollama to output atomic factual claims referencing chunk aliases (`[C1]`, `[C2]`, ...) with verbatim supporting quotations.
15. **Deterministic quotation verification:** Always performed. After safe preprocessing (stripping a single balanced outer quote wrapper only when exact matching succeeds, and reconciling an unambiguous wrong alias only when the exact quote appears in one alternative chunk), `find_quote_in_text()` checks verbatim source matches.
16. **Semantic support verification:** When `LLM_SUPPORT_CHECK=true`, `verify_claim_support()` evaluates deterministically verified quotations alongside `<user_question>`, `<cited_source_context>`, and `<document_structural_context>` to prevent extrapolation.
17. **Bounded retry workflow:** If any claim fails and `retry_count < MAX_RETRIES` (`1`), `retry_answer` preserves valid Pass 1 claims, builds deterministic chunk-level `Evidence-location result:` diagnostics, and runs one revision pass.
18. **Final response assembly:** `assemble_answer_response()` deduplicates citations, maps zero-based `citation_indices` and `[1]`, `[2]` markers, and returns `answered`, `partially_answered`, `abstained`, or `needs_clarification`.

```mermaid
flowchart TD
    subgraph IngestFlow["Document Ingestion & Indexing"]
        DocIn["Document Submission\n(PDF / TXT / Text / Image / URL)"] --> Loader["Source Router & Loader\n(Extraction / OCR)"]
        Loader --> Norm["Canonical Normalize + SHA-256\n+ Chunking (800 / 120)"]
        Norm --> Dup{"content_hash\nalready READY?"}
        Dup -- "Yes" --> Reuse["Verify & Reuse Canonical Index\n+ Persist New Document Record"]
        Dup -- "No" --> EmbedIdx["BGE-small Embeddings\n-> ChromaDB + SQLite Commit"]
    end

    subgraph QueryFlow["Question Answering & Verification"]
        QIn["User Question + Selected Document"] --> Ret["Semantic Retrieval\n(ChromaDB by content_hash)"]
        Ret --> Proj["Project Document Metadata\n& PDF page_ranges"]
        Proj --> HasChunks{"Chunks\nretrieved?"}
        HasChunks -- "No" --> Abstain0["status: abstained"]
        HasChunks -- "Yes" --> Suff["check_sufficiency\n(Deterministic + LLM_SUFFICIENCY_CHECK)"]

        Suff --> Ambig{"Ambiguous\nquestion?"}
        Ambig -- "Yes" --> Clarify["status: needs_clarification"]
        Ambig -- "No" --> IsSuff{"Evidence\nsufficient?"}
        IsSuff -- "No" --> Abstain1["status: abstained"]
        IsSuff -- "Yes" --> Gen["generate_answer\n(Ollama qwen2.5:7b)"]

        Gen --> Prep["Safe Preprocessing\n(Outer-quote unwrap + unambiguous alias fix)"]
        Prep --> Det["Deterministic Quote Verification\n(Always Performed)"]
        Det --> SemEn{"LLM_SUPPORT_CHECK\nenabled?"}
        SemEn -- "Yes" --> Sem["Semantic Support Check\n(with cited & structural context)"]
        SemEn -- "No" --> AllValid
        Sem --> AllValid{"All claims\nvalid?"}

        AllValid -- "Yes" --> Final["assemble_answer_response\n-> status: answered + Citations"]
        AllValid -- "No" --> CanRetry{"retry_count < 1?"}
        CanRetry -- "Yes" --> Retry["retry_answer\n(Chunk-level feedback, preserve valid claims)"]
        Retry --> Gen
        CanRetry -- "No" --> AnySurv{"Any valid\nclaims?"}
        AnySurv -- "Yes" --> Partial["assemble_answer_response\n-> status: partially_answered + Citations"]
        AnySurv -- "No" --> Abstain2["status: abstained"]
    end
```

---

## F. Screenshots

> Add your screenshots to `docs/images/` using the filenames below. Placeholders remain valid Markdown before images are added.

### Dashboard Overview
<!-- Capture the main Dashboard view showing subsystem readiness status and recent documents. -->
![Legal Gyaan AI Dashboard](docs/images/dashboard.png)

### Document Library
<!-- Capture the Document Library page listing ingested PDFs, text, images, and URLs with actions. -->
![Legal Gyaan AI Document Library](docs/images/library.png)

### Document Upload and Ingestion
<!-- Capture the Add Document view showing File Upload, Paste Text, and Webpage URL tabs. -->
![Legal Gyaan AI Upload](docs/images/upload.png)

### Document Chat
<!-- Capture the Document Chat view with a submitted question and rendered answer. -->
![Legal Gyaan AI Chat](docs/images/chat.png)

### Answer with Citations and Sources Panel
<!-- Capture a verified answer with [1], [2] markers alongside the open Sources panel displaying quotes and PDF page numbers. -->
![Legal Gyaan AI Citations](docs/images/citations.png)

---

## G. Prerequisites

| Prerequisite | Requirement & Notes |
| --- | --- |
| **Git** | Any modern Git CLI (`git --version`) |
| **Python & pip** | Python 3.11+ recommended (verified on Python `3.14.10` in `.venv`) |
| **Docker Desktop / Docker Engine + Compose** | Docker Desktop (Windows/macOS) or Docker Engine with `docker compose` plugin (Linux) |
| **Ollama** | Local Ollama runtime ([ollama.com](https://ollama.com/)) |
| **Qwen2.5 7B** | Downloaded via `ollama pull qwen2.5:7b` (~4.7 GB) |
| **Tesseract OCR** | Required for PNG/JPG/JPEG image OCR (`tesseract --version`) |
| **Internet (first-time setup)** | Required to install `pip` packages, pull `qwen2.5:7b`, build the Docker image, and cache `BAAI/bge-small-en-v1.5` (~130 MB) |
| **Hardware** | 8–16 GB RAM recommended to run `qwen2.5:7b` (`Q4_K_M`), CPU embeddings, and ChromaDB comfortably |

- **Windows (primary tested platform):** Install Python, Docker Desktop (Linux containers), Ollama, and Tesseract OCR (for example via the UB Mannheim installer to `C:/Program Files/Tesseract-OCR/tesseract.exe`).
- **Linux / macOS *(untested in this workspace)*:** Install Python 3.11+, Docker Engine + Compose plugin (or Docker Desktop on macOS), Ollama, and `tesseract-ocr` (`sudo apt install tesseract-ocr` on Ubuntu/Debian or `brew install tesseract` on macOS).

---

## H. Complete Installation and Setup from Scratch

### Step 1: Clone the repository

```powershell
git clone https://github.com/sagar-24bytes/legal-gyaan-ai.git
cd legal-gyaan-ai
```

> This checks out the repository's default branch. If your team works on a specific published branch (such as `testing`), run `git checkout <branch-name>` after cloning.

### Step 2: Install Python and create the virtual environment

Run from the repository root (`legal-gyaan-ai/`):

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

**Linux / macOS *(untested)*:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### Step 3: Install Ollama and pull `qwen2.5:7b`

1. Install Ollama from [ollama.com](https://ollama.com/) and ensure the Ollama service is running (`http://localhost:11434`).
2. Pull the model once (it remains cached locally and does not need to be downloaded on every startup):
   ```powershell
   ollama pull qwen2.5:7b
   ```
3. Verify installation:
   ```powershell
   ollama list
   ```

### Step 4: Install Tesseract OCR

1. Install Tesseract OCR for your operating system.
2. Verify installation:
   ```powershell
   tesseract --version
   ```
3. If `tesseract` is not on your `PATH`, set `TESSERACT_CMD` in your backend `.env` file (default on Windows: `C:/Program Files/Tesseract-OCR/tesseract.exe`).

### Step 5: Configure the backend environment

The environment template is at the repository root: [.env.example](.env.example). From the repository root, copy it to `backend/.env` (or `.env` at the repository root — `backend/app/config.py` loads both, with `backend/.env` taking precedence):

```powershell
Copy-Item .env.example backend\.env
```

Generate a strong random access token (never commit `.env` or share your token):

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Set `ACCESS_TOKEN` in `backend/.env` to the generated value. All `/documents`, `/chat`, and `/conversations` endpoints require `X-Access-Token` to match this token; `/health` and `/health/ready` are public.

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `ACCESS_TOKEN` | **Yes** | `replace-with-a-long-random-value` | Shared `X-Access-Token` secret; startup fails in `APP_ENV=production` if left as a placeholder |
| `APP_ENV` | Optional | `development` | Runtime mode (`development` or `production`) |
| `DATA_DIR` | Optional | `./backend/data` | Base directory for persistent local data |
| `CHROMA_DIR` | Optional | `./backend/data/chroma` | Persistent ChromaDB directory |
| `SQLITE_PATH` | Optional | `./backend/data/app.db` | SQLite database file path |
| `UPLOAD_DIR` | Optional | `./backend/data/uploads` | Uploaded original document storage |
| `OLLAMA_BASE_URL` | Optional | `http://localhost:11434` | Local Ollama API base URL |
| `OLLAMA_MODEL` | Optional | `qwen2.5:7b` | Ollama model name |
| `OLLAMA_NUM_CTX` | Optional | `4096` | Ollama context window size |
| `OLLAMA_TIMEOUT_S` | Optional | `120` | Ollama request timeout (seconds) |
| `EMBEDDING_MODEL` | Optional | `BAAI/bge-small-en-v1.5` | Hugging Face embedding model ID |
| `EMBEDDING_DEVICE` | Optional | `cpu` | Device for embeddings (`cpu` or `cuda`) |
| `CHUNK_SIZE` | Optional | `800` | Chunk size in characters |
| `CHUNK_OVERLAP` | Optional | `120` | Overlap between consecutive chunks |
| `TOP_K` | Optional | `5` | Number of retrieved chunks per question |
| `RETRIEVAL_MIN_SCORE` | Optional | `None` (unset) | Optional cosine similarity threshold |
| `MAX_UPLOAD_MB` | Optional | `10` | Maximum uploaded file size (MiB) |
| `MAX_PASTE_CHARS` | Optional | `100000` | Maximum pasted text length |
| `MAX_PDF_PAGES` | Optional | `100` | Maximum PDF pages allowed |
| `MAX_OCR_PAGES` | Optional | `30` | Maximum OCR pages allowed |
| `MAX_IMAGE_MEGAPIXELS` | Optional | `25` | Maximum image resolution |
| `URL_TIMEOUT_S` | Optional | `10` | Webpage fetch timeout (seconds) |
| `URL_MAX_BYTES` | Optional | `2000000` | Maximum downloaded webpage size (bytes) |
| `URL_MAX_REDIRECTS` | Optional | `3` | Maximum HTTP redirects for URL ingestion |
| `MAX_QUESTION_CHARS` | Optional | `1000` | Maximum chat question length |
| `MAX_RETRIES` | Optional | `1` | Maximum verification retry passes |
| `LLM_SUFFICIENCY_CHECK` | Optional | `true` | Enable LLM evidence-sufficiency gate |
| `LLM_SUPPORT_CHECK` | Optional | `true` | Enable LLM semantic support verification |
| `TESSERACT_CMD` | Optional | `C:/Program Files/Tesseract-OCR/tesseract.exe` | Path to Tesseract executable |
| `ALLOWED_ORIGINS` | Optional | `http://localhost:5173,https://your-app.vercel.app` | Comma-separated CORS origins (not needed for same-origin Docker/Nginx `/api` proxy) |
| `RATE_LIMIT_PER_MIN` | Optional | `20` | Per-IP rate limit |
| `LLM_SEMAPHORE_TIMEOUT_S` | Optional | `30` | Wait timeout for serialized Ollama execution |
| `SQLITE_BUSY_TIMEOUT_S` | Optional | `15` | SQLite writer busy timeout (seconds) |

### Step 6: Configure the frontend environment

From `frontend/`, copy [frontend/.env.example](frontend/.env.example) to `frontend/.env`:

```powershell
cd frontend
Copy-Item .env.example .env
```

Set `BACKEND_ACCESS_TOKEN` in `frontend/.env` to the **exact same value** as `ACCESS_TOKEN` in `backend/.env`.

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `BACKEND_ACCESS_TOKEN` | **Yes** | *(empty)* | Rendered into Nginx config inside the container and attached as `X-Access-Token` on protected `/api/*` requests |
| `DOCKER_BACKEND_BASE_URL` | Optional | `http://host.docker.internal:8000` | Upstream FastAPI URL from inside Docker (on native Linux without `host.docker.internal`, use your host bridge IP) |
| `FRONTEND_PORT` | Optional | `3000` | Host port bound on `127.0.0.1` |
| `BACKEND_BASE_URL` | Optional (Vite dev only) | `http://localhost:8000` | Upstream FastAPI URL when running Vite directly with `npm run dev` |

> **Nginx Reverse Proxy:** Because the React app sends requests to same-origin `/api/*`, Nginx strips `/api` and injects `X-Access-Token` server-side—keeping `BACKEND_ACCESS_TOKEN` out of browser JavaScript.

### Step 7: Start the complete stack using Docker Compose

From the **repository root** (`legal-gyaan-ai/`), with Docker running and Ollama running on your host:

```powershell
docker compose up --build -d
```

You no longer need to start FastAPI manually when using the root `compose.yaml`. The backend container builds from `backend/Dockerfile` (installing Tesseract OCR and Python dependencies), starts Uvicorn on `0.0.0.0:8000`, overrides `OLLAMA_BASE_URL=http://host.docker.internal:11434`, `TESSERACT_CMD=/usr/bin/tesseract`, and `/app/backend/data/...` inside the container, and waits for `/health` before starting the `frontend` container.

### Step 8: Verify container status and logs

From the **repository root**:

```powershell
docker compose ps
docker compose logs -f
```

### Step 9: Open the application

- Frontend UI: **[http://localhost:3000](http://localhost:3000)**
- Frontend-to-backend proxy health: `http://127.0.0.1:3000/api/health` (expected: `{"status":"ok","ollama":true,"chroma":true,"tesseract":true,"version":"1.0"}`)

*(If running FastAPI directly on the host instead of Docker, use `.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000` and check `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/docs`.)*

### Step 10: First-time usage

1. Open **Add Document** in the UI and upload a PDF/TXT/image, paste text, or submit a public URL.
2. Wait for ingestion to complete (extraction, chunking, embedding, ChromaDB indexing, and SQLite persistence).
3. Select the document from the **Dashboard** or **Document Library** and open **Chat**.
4. Ask a specific question about the document.
5. Review the answer, click numbered citation buttons (`[1]`, `[2]`), or open the **Sources** panel to inspect verbatim quotes and PDF page numbers.
6. Refreshing the page preserves your conversation ID in `sessionStorage` and restores chronological messages from `GET /conversations/{conversation_id}`.

---

## I. Running the Project After Initial Setup

You do **not** need to pull `qwen2.5:7b` again, recreate `.venv`, reinstall `requirements.txt`, or rebuild Docker images on daily runs. Rebuild (`docker compose up --build -d`) only when `backend/`, `frontend/`, `Dockerfile`, or `compose.yaml` changes.

1. **Start Docker Desktop** (or ensure Docker Engine is running).
2. **Ensure Ollama is running on the host** and `qwen2.5:7b` is installed (`ollama list`).
3. **Start both frontend and backend** from the repository root:
   ```powershell
   docker compose up -d
   ```
4. **Check status or logs (optional):**
   ```powershell
   docker compose ps
   docker compose logs -f
   ```
5. Open **[http://localhost:3000](http://localhost:3000)**.

**To stop both services:** Run `docker compose down` from the repository root (persistent data in the `backend_data` Docker volume is preserved).

---

## J. Project Directory Structure

```text
legal-gyaan-ai/
├── .dockerignore                # Excludes .venv, .env, local data, and frontend from backend Docker context
├── .env.example                 # Root backend environment template
├── .gitignore                   # Ignores .venv, .env files, local data, node_modules
├── compose.yaml                 # Unified Docker Compose for backend + frontend + persistent volume
├── README.md                    # Project documentation
├── backend/
│   ├── Dockerfile               # Python 3.12-slim backend image with Tesseract OCR & Uvicorn
│   ├── requirements.txt         # Python package requirements
│   ├── app/
│   │   ├── main.py              # FastAPI app factory, lifespan, CORS, error handling
│   │   ├── config.py            # Pydantic Settings & path resolution
│   │   ├── errors.py            # Standardized AppError response envelope
│   │   ├── api/                 # Route handlers (health, documents, chat, conversations)
│   │   ├── rag/                 # Source router, loaders, chunking, embeddings, ChromaDB, retrieval
│   │   ├── answer/              # LangGraph workflow, prompts, schemas, verifier, assembly
│   │   ├── schemas/             # Shared Pydantic contracts & API schemas
│   │   └── services/            # SQLite models, document/chat orchestration, health, security
│   ├── docs/                    # RAG architecture & integration contract docs
│   └── tests/                   # Pytest unit, integration, RAG, and answer test suites
├── docs/
│   ├── MASTER_PLAN.pdf          # Project implementation specification
│   └── images/                  # Directory for README dashboard screenshots
├── eval/                        # Sample evaluation documents
└── frontend/
    ├── Dockerfile               # Multi-stage Node 24 build -> Nginx 1.30 runtime
    ├── compose.yaml             # Docker Compose service (:3000 -> :80)
    ├── nginx.conf.template      # Reverse proxy template injecting X-Access-Token
    ├── docker/40-render-nginx.sh# Startup script rendering Nginx config via envsubst
    ├── .env.example             # Frontend Docker/Vite environment template
    ├── package.json             # Frontend scripts and dependencies
    ├── vite.config.ts           # Vite & local dev proxy settings
    ├── src/                     # React pages, components, API client, hooks, types
    ├── tests/                   # Vitest unit and component tests
    └── e2e/                     # Playwright responsive and live E2E tests
```

---

## K. API Documentation

Interactive documentation when FastAPI is running locally:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

| HTTP Method | Endpoint | Description | Authentication |
| --- | --- | --- | --- |
| `GET` | `/health` | Returns operational status of FastAPI, Ollama, ChromaDB, and Tesseract | Public (exempt) |
| `GET` | `/health/ready` | Verifies SQLite connectivity alongside AI subsystems | Public (exempt) |
| `POST` | `/documents/upload` | Multipart upload (`file`) for PDF, TXT, PNG, JPG/JPEG documents | `X-Access-Token` required |
| `POST` | `/documents/text` | Ingests raw pasted text (`text`, optional `title`) | `X-Access-Token` required |
| `POST` | `/documents/url` | Ingests a public HTTP/HTTPS webpage (`url`, optional `title`) | `X-Access-Token` required |
| `GET` | `/documents` | Lists ingested documents (`limit`, `offset`) newest-first | `X-Access-Token` required |
| `GET` | `/documents/{document_id}` | Retrieves metadata for a single document | `X-Access-Token` required |
| `GET` | `/documents/{document_id}/file` | Serves/downloads the stored original uploaded file | `X-Access-Token` required |
| `DELETE` | `/documents/{document_id}` | Deletes document record; removes canonical vectors only on final reference | `X-Access-Token` required |
| `POST` | `/chat` | Runs document-scoped retrieval and LangGraph answer generation (`document_id`, `question`, `conversation_id`) | `X-Access-Token` required |
| `GET` | `/conversations/{conversation_id}` | Retrieves a conversation and its chronological messages | `X-Access-Token` required |

---

## L. Testing

### Backend Tests (Pytest)
Run from the repository root (`legal-gyaan-ai/`):

```powershell
# Run all backend tests
.\.venv\Scripts\python.exe -m pytest backend\tests -q

# Run focused RAG pipeline tests
.\.venv\Scripts\python.exe -m pytest backend\tests\rag -v

# Run focused answer-generation, verification, and assembly tests
.\.venv\Scripts\python.exe -m pytest backend\tests\test_prompts.py backend\tests\test_atomic_claim_retry.py backend\tests\test_verifier.py backend\tests\test_support_verification.py backend\tests\test_response_assembly.py backend\tests\test_retry.py backend\tests\test_graph.py -v
```

> Unit and mocked integration tests run offline. Live Ollama smoke tests (such as `backend/tests/test_ollama_structured_output_smoke.py`) require a running local Ollama service with `qwen2.5:7b` installed.

### Frontend Tests and Build Checks
Run from `frontend/` (requires Node.js `20.19+`, `22.13+`, or `>=24` and `npm ci` when running outside Docker):

```powershell
npm test           # Run Vitest unit and component tests
npm run typecheck  # Run TypeScript compiler check (tsc --noEmit)
npm run lint       # Run ESLint
npm run build      # Typecheck and build production bundle
npm run test:e2e   # Run Playwright offline/responsive E2E tests
npm run test:live  # Run Playwright live E2E tests against running backend
```

---

## M. Security and Data Persistence

- **Local LLM inference and embeddings:** Document chunks and queries are processed locally via Ollama (`http://localhost:11434`) and `BAAI/bge-small-en-v1.5` without external commercial LLM API calls.
- **Access-token authentication:** Protected endpoints validate `X-Access-Token` using constant-time comparison (`secrets.compare_digest`).
- **Nginx token forwarding:** `BACKEND_ACCESS_TOKEN` is rendered inside the container (`umask 077`) and attached server-side on proxied `/api/*` routes, keeping it out of browser JavaScript.
- **`.env` protection:** `.env` and `.env.*` files (except `.env.example`) are excluded by `.gitignore`.
- **SQLite, ChromaDB, and original file persistence:** Uploaded files (`backend/data/uploads/`), SQLite metadata/conversations (`backend/data/app.db`), and ChromaDB vectors (`backend/data/chroma/`) remain on local disk.
- **Precautions and limitations:** Keep `.env` files private, replace the placeholder `ACCESS_TOKEN` before using `APP_ENV=production`, and do not expose port `8000` publicly without a firewall and TLS reverse proxy.

---

## N. Troubleshooting

| Issue | Possible Cause | Solution |
| --- | --- | --- |
| **Ollama connection failure (`LLM_UNAVAILABLE`)** | Ollama service stopped or wrong `OLLAMA_BASE_URL` | Start Ollama and verify `http://localhost:11434` is reachable |
| **Missing Qwen model** | `qwen2.5:7b` not pulled yet | Run `ollama pull qwen2.5:7b` and verify with `ollama list` |
| **Backend startup failure** | `APP_ENV=production` with placeholder `ACCESS_TOKEN`, or missing packages | Set a strong `ACCESS_TOKEN` in `backend/.env` and verify `.venv` packages |
| **Port `8000` conflict** | Another process is bound to port `8000` | Stop the conflicting process or change the port and update `DOCKER_BACKEND_BASE_URL` in `frontend/.env` |
| **Port `3000` conflict** | Another service is using port `3000` | Set `FRONTEND_PORT` (e.g. `3001`) in `frontend/.env` and run `docker compose up -d` |
| **Docker daemon unavailable** | Docker Desktop / Docker Engine is stopped | Start Docker Desktop (or `systemctl start docker` on Linux) before `docker compose` |
| **Nginx `502 Bad Gateway`** | FastAPI is stopped or unreachable from container | Start FastAPI with `--host 0.0.0.0 --port 8000` and check host firewall / `DOCKER_BACKEND_BASE_URL` |
| **HTTP `401 Unauthorized`** | `BACKEND_ACCESS_TOKEN` does not match `ACCESS_TOKEN` | Ensure both tokens match exactly and run `docker compose up -d` in `frontend/` |
| **Tesseract not found (`tesseract: false`)** | Tesseract OCR not installed or missing from `PATH` | Install Tesseract OCR and set `TESSERACT_CMD` in `backend/.env` |
| **Embedding model download/init error** | Offline environment on first run or missing HuggingFace cache | Connect to the internet on first run so `BAAI/bge-small-en-v1.5` downloads and caches |
| **ChromaDB / SQLite storage failure** | Missing write permissions or invalid path | Verify `DATA_DIR`, `CHROMA_DIR`, `SQLITE_PATH`, and `UPLOAD_DIR` are writable |
| **`abstained` or `needs_clarification` response** | Query is too vague (e.g. `"what is this about?"`) or facts are absent | Ask a specific question grounded in the selected document's actual text |

---

## O. Team Contributions

- **Sagar:** Initial project setup, repository/Git management, infrastructure, RAG ingestion, chunking, embeddings, ChromaDB and retrieval.
- **Ojasvi:** FastAPI/backend API integration, answer generation, LangChain prompts, LangGraph, verification and abstention.
- **Rohan:** React frontend, UI, frontend integration, Docker/Nginx frontend setup and frontend testing.

---

## P. Future Enhancements

*(Planned work — not currently implemented)*

- Streaming token-by-token answer rendering in the chat UI.
- Multi-document cross-source querying within a single conversation.
- Interactive in-browser PDF page viewer highlighting cited passages directly on the page.
- Container `healthcheck` and `restart` policies in `frontend/compose.yaml`.
- Optional cloud deployment with TLS reverse proxy and multi-user authentication.

# Legal Gyaan AI frontend

A React workspace for ingesting legal documents, managing the document library, and asking document-scoped questions with source citations from the FastAPI backend.

## Stack and folders

React, Vite, TypeScript, Tailwind CSS, React Router, Lucide React, React Markdown, and the native Fetch API. Vitest, React Testing Library, and Playwright cover frontend verification.

| Path | Contents |
| --- | --- |
| `src/api/` | Fetch client and the document, chat, and health APIs |
| `src/components/` | Layout, common UI, document actions, and chat/citation components |
| `src/context/` and `src/hooks/` | Shared backend health, document refresh, and conversation state |
| `src/pages/` | Dashboard, library, document details, ingestion, and chat |
| `src/types/` and `src/utils/` | FastAPI contract types and frontend validation/formatting |
| `src/styles/` | Tailwind entry point and responsive application styles |
| `tests/` | Isolated unit and component tests |
| `e2e/` | Offline responsive checks and a real FastAPI workflow |

## Docker setup

Use Docker Desktop with Linux containers or Docker Engine with the Compose plugin. The image serves the built React app and proxies its API calls to your existing FastAPI service. Start FastAPI and its configured services on the host using your existing Python environment, credentials, and data paths.

FastAPI on port 8000 must accept connections from Docker. If your loopback listener is unreachable from the container, bind FastAPI to a host interface accessible from Docker. For example, from the root of your backend checkout with its existing environment loaded, run the following command. Use a Docker-reachable interface address in place of `0.0.0.0` when possible and restrict port 8000 to trusted clients with your host firewall.

```powershell
python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
```

In a separate terminal at the frontend checkout, create `frontend/.env` if it does not exist.

```powershell
cd frontend
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `BACKEND_ACCESS_TOKEN` in `.env` to the exact `ACCESS_TOKEN` from your FastAPI environment. Use single quotes around a value containing `$` so Compose treats it literally. Keep `.env` private. Values passed as container environment variables are visible to users with Docker administrator access. Use `docker compose config --quiet` to validate the configuration without printing the resolved environment.

| Docker variable | Use |
| --- | --- |
| `BACKEND_ACCESS_TOKEN` | Required. The Nginx proxy adds it to requests for protected FastAPI endpoints. Use a printable ASCII value without surrounding spaces. |
| `DOCKER_BACKEND_BASE_URL` | Optional HTTP(S) origin. Defaults to `http://host.docker.internal:8000` on Docker Desktop. On native Linux, if that hostname is unavailable, use `http://<docker-reachable-host-ip>:8000`. |
| `FRONTEND_PORT` | Optional. Defaults to `3000` and is published on `127.0.0.1`. Choose an unused port if necessary. |

```sh
docker compose config --quiet
docker compose up --build -d
docker compose ps
```

Open [http://localhost:3000](http://localhost:3000).

```sh
docker compose logs -f frontend
docker compose down
```

After changing `.env`, run `docker compose up -d` to recreate the container with the updated settings. A rebuild is needed for changes to the app or image configuration.

### Troubleshooting

| Symptom | What to check |
| --- | --- |
| The frontend port is already in use | Set `FRONTEND_PORT` to an unused port and use it in the browser URL. |
| `/api/health` returns 502 or 504 | Check the Docker upstream, FastAPI's listen address and port, and host firewall rules. Verify FastAPI's `/health` directly from the host, then retry through the frontend. |
| `/api/health/ready` reports a degraded subsystem | Check the subsystem named by FastAPI, including SQLite and Chroma storage, local embeddings, Ollama and the configured model, or Tesseract for OCR. |
| Listing or chat returns 401 | Match `BACKEND_ACCESS_TOKEN` exactly to the running FastAPI configuration and recreate the frontend container. |
| An upload returns 413 | FastAPI defaults to 10 MiB per file. Nginx allows an 11 MiB request body to cover multipart overhead. If changing the FastAPI limit, also review `client_max_body_size` and the frontend limit. |
| Chat times out or returns insufficient evidence | Check the readiness response and FastAPI logs. Nginx waits up to 420 seconds between reads from FastAPI. The model and retrieval behavior depend on your existing backend. |

## npm development workflow

Use Node.js 22.13+ or Node.js 24 LTS and npm. Node.js 20.19+ also satisfies the dependency engines. Start FastAPI in its existing environment, then open a separate terminal at the frontend checkout.

Open a separate terminal at the repository root.

```powershell
cd frontend
npm ci
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
```

Set `BACKEND_ACCESS_TOKEN` in `.env.local` to the exact configured backend `ACCESS_TOKEN`, then start Vite.

```powershell
npm run dev
```

Open `http://127.0.0.1:5173` (or the URL printed by Vite). Restart Vite after editing the environment.

| Variable | Use |
| --- | --- |
| `BACKEND_ACCESS_TOKEN` | Server-only. Required for protected endpoints and must match FastAPI's `ACCESS_TOKEN`. |
| `BACKEND_BASE_URL` | Server-only. Defaults to `http://localhost:8000`. Use `http://127.0.0.1:8000` if the backend listens only on IPv4 and the host resolves differently. |
| `VITE_MAX_UPLOAD_MB` | Optional public limit. Defaults to 10 MiB. Match `MAX_UPLOAD_MB` when overridden on FastAPI. |
| `VITE_MAX_PASTE_CHARS` | Optional public limit. Defaults to 100,000. Match `MAX_PASTE_CHARS` when overridden. |
| `VITE_MAX_QUESTION_CHARS` | Optional public limit. Defaults to 1,000, the maximum in the request schema. Match a lower backend limit if configured. |

## API integration

The browser makes same-origin requests under `/api`. The local proxy removes that prefix and injects `X-Access-Token` on protected routes.

| Method | FastAPI route | Frontend use |
| --- | --- | --- |
| GET | `/health` | Public connection check |
| GET | `/health/ready` | Public readiness and subsystem status |
| POST | `/documents/upload` | Multipart `file` field, then show the returned ingestion result |
| POST | `/documents/text` | JSON `text` and optional `title` |
| POST | `/documents/url` | JSON `url` and optional `title` |
| GET | `/documents` | Newest-first `items` and `total` with `limit` and `offset` |
| GET | `/documents/{document_id}` | Details and authoritative chat selection |
| GET | `/documents/{document_id}/file` | Download uploaded originals through an authenticated Blob request |
| DELETE | `/documents/{document_id}` | Confirm backend deletion and refresh the library |
| POST | `/chat` | Send document ID, question, and current conversation ID or null. Render nested `response` and citations. |
| GET | `/conversations/{conversation_id}` | Restore chronological messages and verify the returned document scope |

Uploads accept PDF, TXT, PNG, JPG, JPEG, TIF, and TIFF. FastAPI validates file signatures, processes documents, handles duplicate content and storage, validates remote URLs, and enforces configured limits. Errors use the API's `{ error: { code, message } }` envelope.

## Build and local-use security

```powershell
npm run build
npm run preview
```

The build writes static assets to `dist/`. Vite preview uses the local proxy for verification. The Compose setup is intended for trusted local use. Any process with access to the published port can use the frontend's protected API routes through Nginx. The frontend has no per-user access controls. Public deployment requires HTTPS, user authentication and document-level authorization. Keep the shared token in server-side configuration and out of `VITE_*` variables, browser storage, logs, and version control.

## Verification

```powershell
npm run typecheck
npm run lint
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

The responsive suite uses desktop, tablet, and mobile viewports, real Vite network requests, and an unreachable upstream to check offline behavior. To run with an installed Chrome, set `PLAYWRIGHT_CHANNEL=chrome` in your shell. No FastAPI runtime is required for these checks.

Run the live suite against a dedicated development backend with working FastAPI, the RAG runtime, and the matching proxy token. Set `E2E_IMPORT_URL` to a disposable publicly accessible webpage you control to include URL ingestion. The suite reports URL ingestion as omitted when that variable is empty. It creates test documents and removes only IDs returned from its own successful ingestions. If cleanup fails, the Playwright result includes the affected disposable IDs.

```powershell
npm run test:live
```

The live suite checks public health and readiness, protected access, document ingestion, listing, selection, answers with PDF citations, follow-up continuity, history restoration, downloading, deletion, and missing-document handling.

To test an already-running local Vite instance in PowerShell, set `$env:E2E_FRONTEND_URL = 'http://127.0.0.1:5173'` before running the live suite.

## Known limitations

- Broad document summaries and questions that require several sections can produce a clarification or an insufficient-evidence response with no citations when FastAPI retrieves only part of the evidence. A more specific question about a named section may retrieve better evidence.
- The API has no server-side search endpoint. Library search and the document selector read backend pages and filter the returned metadata. Search and selection can take longer in large libraries.
- FastAPI supplies conversation history by ID and exposes no conversation listing endpoint. The frontend remembers the active conversation ID for each document in the current browser tab and fetches history when the tab reloads.
- File downloads are available for uploaded sources. For pasted text and imported webpages, the library exposes metadata and a link to the original webpage when available.
- Fetch provides an indeterminate upload and processing indicator for this synchronous API. If generation fails after FastAPI saves a question, a later history refresh can include that submitted question.

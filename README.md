# Legal Gyaan AI — Frontend

A responsive legal document analysis and AI-powered question-answering interface built using React, TypeScript, and Vite. The frontend integrates with the existing FastAPI backend and Retrieval-Augmented Generation (RAG) pipeline.

The frontend is containerized using Docker and Nginx, allowing developers to run it without installing Node.js or npm on their machines.

## Features

- Responsive dashboard with backend health monitoring.
- PDF, TXT, and image document uploads.
- Pasted text and URL-based document ingestion.
- Searchable and paginated document library.
- Document viewing, downloading, and deletion.
- AI-powered document question answering.
- Source citations and PDF page references.
- Multi-turn conversations and conversation history.
- Server-side API authentication.
- Docker-based frontend deployment.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, TypeScript |
| Build Tool | Vite |
| Routing | React Router |
| Web Server | Nginx |
| Containerization | Docker, Docker Compose |
| API Communication | REST APIs |
| Backend | FastAPI (existing) |
| LLM | Qwen 2.5:7B via Ollama |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Vector Database | ChromaDB |
| Database | SQLite |
| OCR | Tesseract |
| Testing | Vitest, Playwright |

## System Architecture

```text
User / Browser
      |
      v
React Frontend
localhost:3000
      |
      v
Nginx Reverse Proxy
(Docker Container)
      |
      | REST API + X-Access-Token
      v
host.docker.internal:8000
      |
      v
Existing FastAPI Backend
      |
      +-- RAG Pipeline
      +-- Ollama / Qwen 2.5:7B
      +-- ChromaDB
      +-- SQLite
      +-- BGE Embedding Model
      +-- Tesseract OCR
```

Only the frontend is containerized. The existing FastAPI backend and its dependencies run independently on the host machine.

## Prerequisites

Before running the frontend, ensure the following are available:

- Git
- Docker Desktop
- Docker Compose
- Existing configured FastAPI backend
- Backend access token
- Ollama with the required model
- Existing backend runtime dependencies

Node.js and npm are not required when running the frontend through Docker.

## Quick Start — Docker

### Step 1: Clone the Frontend Branch

```bash
git clone --branch rohan https://github.com/sagar-24bytes/legal-gyaan-ai.git legal-gyaan-frontend
```

Navigate to the frontend directory:

```bash
cd legal-gyaan-frontend/frontend
```

### Step 2: Start Docker Desktop

Open Docker Desktop and ensure the Docker Engine is running.

Verify the installation:

```bash
docker --version
docker compose version
```

### Step 3: Start the Existing FastAPI Backend

Open a separate terminal in your existing backend project.

Activate your configured Python virtual environment and navigate to the backend directory.

Start the FastAPI server:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Ensure Ollama and the configured backend dependencies are available.

Verify the backend using:

- Health: http://localhost:8000/health
- Readiness: http://localhost:8000/health/ready
- API Documentation: http://localhost:8000/docs

Both health and readiness endpoints should return a successful response.

The backend must listen on an interface accessible from the Docker container. The `0.0.0.0` binding should only be used in a trusted development environment with appropriate firewall restrictions.

### Step 4: Configure Environment Variables

From the frontend directory, create a local environment file.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

If `.env` already exists, retain the existing configuration rather than overwriting it.

Open `.env` and configure:

```env
DOCKER_BACKEND_BASE_URL=http://host.docker.internal:8000
BACKEND_ACCESS_TOKEN=your_backend_access_token
FRONTEND_PORT=3000
```

Replace `your_backend_access_token` with the actual `ACCESS_TOKEN` configured in the existing FastAPI backend.

| Variable | Description |
|---|---|
| `DOCKER_BACKEND_BASE_URL` | Address of the existing backend accessible from Docker |
| `BACKEND_ACCESS_TOKEN` | Access token matching the backend configuration |
| `FRONTEND_PORT` | Local port used to access the frontend |

Do not commit the `.env` file or expose actual access tokens.

### Step 5: Build and Run the Frontend

Validate the Docker Compose configuration:

```bash
docker compose config --quiet
```

Build and start the frontend:

```bash
docker compose up --build -d
```

Verify the container status:

```bash
docker compose ps
```

### Step 6: Open the Application

Visit:

**http://localhost:3000**

The dashboard should display:

- Backend connected.
- API connection available.
- Backend readiness status.
- Existing document library.

The frontend is now ready to use.

## Application Workflow

1. Open the dashboard.
2. Navigate to Add Document.
3. Upload a PDF, TXT, or supported image, paste text, or import a URL.
4. Wait for backend document processing.
5. Open the document library.
6. Select a document.
7. Ask questions using Document Chat.
8. Review AI-generated answers and supporting citations.
9. Continue the conversation or manage uploaded documents.

All document ingestion, retrieval, AI generation, and database operations are handled by the existing backend.

## Docker Commands

### Start the Frontend

```bash
docker compose up --build -d
```

### Check Container Status

```bash
docker compose ps
```

### View Logs

```bash
docker compose logs -f
```

### Restart the Frontend

```bash
docker compose restart
```

### Stop the Frontend

```bash
docker compose down
```

### Rebuild After Source Code Changes

```bash
docker compose up --build -d
```

## Alternative — Local Development Without Docker

For developers who want to modify the React frontend directly, the existing Vite development workflow is supported.

### Requirements

- Node.js compatible with the project's dependencies.
- npm.
- Running FastAPI backend.

Navigate to the frontend directory:

```bash
cd frontend
```

Install dependencies:

```bash
npm ci
```

Create the local environment configuration.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env.local
```

Configure the local development variables:

```env
BACKEND_BASE_URL=http://localhost:8000
BACKEND_ACCESS_TOKEN=your_backend_access_token
```

Start the development server:

```bash
npm run dev
```

Open:

http://localhost:5173

The Vite development proxy forwards requests to the existing FastAPI backend.

## API Integration

The frontend communicates with the following backend endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Backend health |
| GET | `/health/ready` | Backend readiness |
| POST | `/documents/upload` | Upload documents |
| POST | `/documents/text` | Ingest pasted text |
| POST | `/documents/url` | Ingest URL content |
| GET | `/documents` | List documents |
| GET | `/documents/{document_id}` | Retrieve document details |
| GET | `/documents/{document_id}/file` | Download document |
| DELETE | `/documents/{document_id}` | Delete document |
| POST | `/chat` | Document-based AI chat |
| GET | `/conversations/{conversation_id}` | Retrieve conversation history |

Protected endpoints are authenticated through the `X-Access-Token` header, injected server-side by the proxy.

The shared backend access token is not embedded in the React application.

## Project Structure

```text
frontend/
├── src/
│   ├── api/
│   ├── components/
│   ├── context/
│   ├── hooks/
│   ├── pages/
│   ├── styles/
│   ├── types/
│   ├── utils/
│   ├── App.tsx
│   └── main.tsx
├── docker/
│   └── 40-render-nginx.sh
├── tests/
├── e2e/
├── scripts/
├── Dockerfile
├── compose.yaml
├── nginx.conf.template
├── .dockerignore
├── .gitignore
├── .gitattributes
├── .env.example
├── package.json
├──

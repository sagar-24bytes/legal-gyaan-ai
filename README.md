# Legal Gyaan AI

### Evidence-Grounded Legal Document Assistant

Legal Gyaan AI is a locally hosted, Retrieval-Augmented Generation (RAG) application that helps users understand legal documents by answering questions using evidence extracted from the selected source.

The application retrieves relevant passages, generates answers using a local Large Language Model (LLM), verifies supporting quotations and citations, and abstains when the supplied content does not provide sufficient evidence.

## Supported Inputs

- PDF documents
- TXT files
- Pasted text
- PNG and JPG images using local OCR
- Public webpage URLs

## Core Features

- Document ingestion and text extraction
- Structure-aware text chunking
- Local text embeddings and semantic retrieval
- Persistent vector storage using ChromaDB
- Evidence-grounded question answering
- LangGraph-based answer generation workflow
- Citation and quotation verification
- Bounded retry and abstention
- Interactive React frontend

## Technology Stack

**Backend and AI**
- Python 3.11
- LangChain
- LangGraph
- FastAPI
- Ollama
- ChromaDB
- Sentence Transformers
- PyMuPDF
- Tesseract OCR
- SQLite

**Frontend**
- React
- TypeScript
- Vite
- Tailwind CSS

## Deployment Architecture

- Frontend: Vercel
- Backend: Local FastAPI server
- LLM: Locally hosted through Ollama
- Public backend connection: Cloudflare Tunnel

The project is designed to run without paid LLM API calls.

## Team Responsibilities

- **Sagar:** Repository management, backend infrastructure, FastAPI, document ingestion and RAG retrieval.
- **Ojasvi:** Answer generation, LangChain prompts, LangGraph workflow, citation verification and abstention.
- **Rohan:** React frontend, user interface and frontend integration with the backend.

## Project Status

Currently under development as a final-year B.Tech Computer Science and Engineering (AI/ML) team project.

## Disclaimer

Legal Gyaan AI provides informational assistance based on supplied document content. It does not provide professional legal advice, and its answers may be incorrect or incomplete.
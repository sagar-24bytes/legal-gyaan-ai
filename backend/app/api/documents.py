"""
Document Ingestion API Endpoints for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 8.2, Section 8.3, Task F-05).

Owned by Ojasvi.

Endpoints:
- POST /documents/upload: Upload PDF, TXT, PNG, JPG/JPEG documents.
- POST /documents/text: Ingest raw pasted text.
- POST /documents/url: Ingest public HTTP/HTTPS webpages.
"""

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.schemas.api import TextIngestRequest, UrlIngestRequest
from app.schemas.contracts import IngestResult
from app.services.db import get_db
from app.services.document_service import (
    process_file_upload,
    process_text_ingest,
    process_url_ingest,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=IngestResult,
    summary="Upload Document File",
    description="Upload a PDF, TXT, PNG, or JPG document file for ingestion into RAG vector store.",
)
def upload_document(
    file: UploadFile = File(..., description="Legal document file (PDF, TXT, PNG, JPG/JPEG)"),
    db: Session = Depends(get_db),
) -> IngestResult:
    """Accept multipart file upload, validate, ingest, and persist metadata."""
    return process_file_upload(file=file, db=db)


@router.post(
    "/text",
    response_model=IngestResult,
    summary="Ingest Pasted Text",
    description="Ingest raw pasted legal text (up to 100,000 characters) into RAG vector store.",
)
def ingest_text(
    request: TextIngestRequest,
    db: Session = Depends(get_db),
) -> IngestResult:
    """Accept pasted legal text, validate, ingest, and persist metadata."""
    return process_text_ingest(request=request, db=db)


@router.post(
    "/url",
    response_model=IngestResult,
    summary="Ingest Webpage URL",
    description="Ingest a public HTTP or HTTPS legal webpage into RAG vector store.",
)
def ingest_url(
    request: UrlIngestRequest,
    db: Session = Depends(get_db),
) -> IngestResult:
    """Accept webpage URL, validate with SSRF protection, ingest, and persist metadata."""
    return process_url_ingest(request=request, db=db)

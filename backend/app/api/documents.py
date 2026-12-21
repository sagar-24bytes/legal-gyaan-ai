"""
Document Ingestion API Endpoints for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 8.2, Section 8.3, Task F-05).

Owned by Ojasvi.

Endpoints:
- POST /documents/upload: Upload PDF, TXT, PNG, JPG/JPEG documents.
- POST /documents/text: Ingest raw pasted text.
- POST /documents/url: Ingest public HTTP/HTTPS webpages.
"""

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.schemas.api import (
    DocumentContentResponse,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentMetadataResponse,
    TextIngestRequest,
    UrlIngestRequest,
)
from app.schemas.contracts import IngestResult
from app.services.db import get_db
from app.services.document_service import (
    delete_document,
    get_document,
    get_document_content,
    get_document_file,
    list_documents,
    process_file_upload,
    process_text_ingest,
    process_url_ingest,
)
from app.services.security import verify_access_token

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
    dependencies=[Depends(verify_access_token)],
)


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


@router.get("", response_model=DocumentListResponse, summary="List Documents")
def list_documents_endpoint(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    """List ingested documents ordered newest-first."""
    return list_documents(db=db, limit=limit, offset=offset)


@router.get("/{document_id}", response_model=DocumentMetadataResponse, summary="Get Document")
def get_document_endpoint(
    document_id: str,
    db: Session = Depends(get_db),
) -> dict:
    """Retrieve metadata for a single document."""
    return get_document(document_id=document_id, db=db)


@router.get(
    "/{document_id}/content",
    response_model=DocumentContentResponse,
    summary="Preview Pasted Text Content",
)
def get_document_content_endpoint(
    document_id: str,
    db: Session = Depends(get_db),
) -> dict:
    """Return read-only reconstructed text preview for a pasted-text document."""
    return get_document_content(document_id=document_id, db=db)


@router.get("/{document_id}/file", summary="Download Document File")
def get_document_file_endpoint(
    document_id: str,
    db: Session = Depends(get_db),
) -> FileResponse:
    """Serve an uploaded document file safely without exposing host paths."""
    file_path, media_type, filename = get_document_file(document_id=document_id, db=db)
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=filename,
        content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse, summary="Delete Document")
def delete_document_endpoint(
    document_id: str,
    db: Session = Depends(get_db),
) -> dict:
    """Delete a document record and remove canonical vectors only on final reference."""
    return delete_document(document_id=document_id, db=db)

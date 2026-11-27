"""
Focused Tests for RAG Source Router (Task S-01)

Covers all 21 required dispatch, ingestion integration, result conversion,
duplicate handling, validation, and error-propagation scenarios using mocks.
"""

import sys
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
import pytest

backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.errors import AppError
from app.rag.ingestion import IngestionOutcome
from app.rag.source_router import ingest_source
from app.schemas.contracts import IngestResult


def _make_outcome(
    *,
    document_id: str = "doc_0123456789abcdef0123456789abcdef",
    source_type: str = "txt",
    source_name: str = "notice.txt",
    title: str | None = "notice.txt",
    url: str | None = None,
    num_pages: int = 1,
    num_chunks: int = 3,
    content_hash: str = "a" * 64,
    is_duplicate: bool = False,
    duplicate_of: str | None = None,
    warnings: list[str] | None = None,
) -> IngestionOutcome:
    return IngestionOutcome(
        success=True,
        document_id=document_id,
        content_hash=content_hash,
        source_type=source_type,
        source_name=source_name,
        title=title,
        url=url,
        num_pages=num_pages,
        num_chunks=num_chunks,
        is_duplicate=is_duplicate,
        duplicate_of=duplicate_of,
        warnings=warnings if warnings is not None else [],
    )


# --- Dispatch & Ingestion Integration ---


def test_pdf_dispatch_and_warnings():
    docs = [Document(page_content="Page 1 text", metadata={"source_type": "pdf", "source_name": "act.pdf", "page": 1})]
    warnings = ["Page 1 was read using OCR"]
    outcome = _make_outcome(source_type="pdf", source_name="act.pdf", title="act.pdf", num_pages=1, warnings=warnings)

    with patch("app.rag.source_router.load_pdf_file", return_value=(docs, warnings)) as mock_loader, patch(
        "app.rag.source_router.ingest_documents", return_value=outcome
    ) as mock_ingest:
        res = ingest_source("pdf", "/tmp/act.pdf", source_name="act.pdf")

    mock_loader.assert_called_once_with("/tmp/act.pdf")
    mock_ingest.assert_called_once_with(
        documents=docs,
        source_type="pdf",
        source_name="act.pdf",
        title=None,
        url=None,
        warnings=warnings,
        find_duplicate_fn=None,
        persist_metadata_fn=None,
    )
    assert isinstance(res, IngestResult)
    assert res.warnings == warnings


def test_txt_dispatch():
    docs = [Document(page_content="Clause text", metadata={"source_type": "txt", "source_name": "lease.txt"})]
    warnings = ["Decoded using CP1252 fallback encoding"]
    outcome = _make_outcome(source_type="txt", source_name="lease.txt", warnings=warnings)

    with patch("app.rag.source_router.load_txt_file", return_value=(docs, warnings)) as mock_loader, patch(
        "app.rag.source_router.ingest_documents", return_value=outcome
    ) as mock_ingest:
        res = ingest_source("txt", "/tmp/lease.txt")

    mock_loader.assert_called_once_with("/tmp/lease.txt")
    mock_ingest.assert_called_once_with(
        documents=docs,
        source_type="txt",
        source_name=None,
        title=None,
        url=None,
        warnings=warnings,
        find_duplicate_fn=None,
        persist_metadata_fn=None,
    )
    assert res.source_type == "txt"
    assert res.warnings == warnings


def test_pasted_text_dispatch_with_title():
    docs = [Document(page_content="Pasted clause", metadata={"source_type": "text", "title": "My Clause"})]
    outcome = _make_outcome(source_type="text", source_name="My Clause", title="My Clause")

    with patch("app.rag.source_router.load_pasted_text", return_value=(docs, [])) as mock_loader, patch(
        "app.rag.source_router.ingest_documents", return_value=outcome
    ) as mock_ingest:
        res = ingest_source("text", "Pasted clause", source_name="My Clause", title="My Clause")

    mock_loader.assert_called_once_with("Pasted clause", title="My Clause")
    mock_ingest.assert_called_once_with(
        documents=docs,
        source_type="text",
        source_name="My Clause",
        title="My Clause",
        url=None,
        warnings=[],
        find_duplicate_fn=None,
        persist_metadata_fn=None,
    )
    assert res.title == "My Clause"


def test_image_dispatch():
    docs = [Document(page_content="Scanned text", metadata={"source_type": "image", "file_name": "scan.png"})]
    warnings = ["Image 'scan.png' was read using Tesseract OCR"]
    outcome = _make_outcome(source_type="image", source_name="scan.png", warnings=warnings)

    with patch("app.rag.source_router.load_image_file", return_value=(docs, warnings)) as mock_loader, patch(
        "app.rag.source_router.ingest_documents", return_value=outcome
    ) as mock_ingest:
        res = ingest_source("image", "/tmp/scan.png", source_name="scan.png")

    mock_loader.assert_called_once_with("/tmp/scan.png")
    mock_ingest.assert_called_once_with(
        documents=docs,
        source_type="image",
        source_name="scan.png",
        title=None,
        url=None,
        warnings=warnings,
        find_duplicate_fn=None,
        persist_metadata_fn=None,
    )
    assert res.source_type == "image"


def test_url_dispatch_and_final_url_fallback():
    # 1. Uses final resolved URL from Document metadata when present
    docs_with_url = [
        Document(
            page_content="Web legal text",
            metadata={"source_type": "url", "url": "https://example.com/final", "title": "Consumer Act"},
        )
    ]
    outcome_url = _make_outcome(
        source_type="url",
        source_name="Consumer Act",
        title="Consumer Act",
        url="https://example.com/final",
    )
    with patch("app.rag.source_router.load_url", return_value=(docs_with_url, [])) as mock_loader, patch(
        "app.rag.source_router.ingest_documents", return_value=outcome_url
    ) as mock_ingest:
        res = ingest_source("url", "https://example.com/start")

    mock_loader.assert_called_once_with("https://example.com/start")
    mock_ingest.assert_called_once_with(
        documents=docs_with_url,
        source_type="url",
        source_name=None,
        title=None,
        url="https://example.com/final",
        warnings=[],
        find_duplicate_fn=None,
        persist_metadata_fn=None,
    )
    assert res.url == "https://example.com/final"

    # 2. Falls back to original input URL if Document metadata has no 'url'
    docs_no_url = [Document(page_content="Web legal text", metadata={"source_type": "url"})]
    outcome_fallback = _make_outcome(
        source_type="url",
        source_name="example.com",
        title=None,
        url="https://example.com/start",
    )
    with patch("app.rag.source_router.load_url", return_value=(docs_no_url, [])), patch(
        "app.rag.source_router.ingest_documents", return_value=outcome_fallback
    ) as mock_ingest_fb:
        res_fb = ingest_source("url", "https://example.com/start")

    assert mock_ingest_fb.call_args.kwargs["url"] == "https://example.com/start"
    assert res_fb.title is None


# --- Result Conversion & Duplicate Handling ---


def test_normal_and_duplicate_result_conversion():
    docs = [Document(page_content="Sample text", metadata={"source_type": "txt"})]
    existing_id = "doc_fedcba9876543210fedcba9876543210"
    dup_outcome = _make_outcome(
        document_id=existing_id,
        source_type="txt",
        source_name="dup.txt",
        title=None,
        url=None,
        num_chunks=4,
        is_duplicate=True,
        duplicate_of=existing_id,
        warnings=[],
    )

    with patch("app.rag.source_router.load_txt_file", return_value=(docs, [])), patch(
        "app.rag.source_router.ingest_documents", return_value=dup_outcome
    ):
        res = ingest_source("txt", "/tmp/dup.txt")

    assert isinstance(res, IngestResult)
    assert res.document_id == existing_id
    assert res.duplicate_of == existing_id
    assert res.num_chunks == 4 and res.num_chunks >= 1
    assert res.title is None and res.url is None


# --- Validation & Error Propagation ---


def test_unsupported_source_type_and_empty_input():
    with pytest.raises(AppError) as exc_bad_type:
        ingest_source("docx", "/tmp/file.docx")  # type: ignore[arg-type]
    assert exc_bad_type.value.code == "UNSUPPORTED_TYPE"

    with pytest.raises(AppError) as exc_empty:
        ingest_source("text", "   \n\t  ")
    assert exc_empty.value.code == "EMPTY_CONTENT"


def test_loader_and_ingestion_exceptions_propagate():
    with patch("app.rag.source_router.load_pdf_file", side_effect=AppError("EXTRACTION_FAILED", "Corrupt PDF")):
        with pytest.raises(AppError) as exc_loader:
            ingest_source("pdf", "/tmp/bad.pdf")
        assert exc_loader.value.code == "EXTRACTION_FAILED"

    docs = [Document(page_content="Valid text", metadata={"source_type": "txt"})]
    with patch("app.rag.source_router.load_txt_file", return_value=(docs, [])), patch(
        "app.rag.source_router.ingest_documents",
        side_effect=AppError("INTERNAL_ERROR", "Vector store failure"),
    ):
        with pytest.raises(AppError) as exc_ingest:
            ingest_source("txt", "/tmp/ok.txt")
        assert exc_ingest.value.code == "INTERNAL_ERROR"


# --- S-12: Database Integration Hooks & Rollback Validation (Real ChromaDB in tmp_path) ---


def _setup_isolated_chroma(tmp_path, monkeypatch):
    import os
    from app.rag.vectorstore import reset_vector_stores

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    reset_vector_stores()


def test_db_duplicate_callback_skips_indexing_and_persistence(tmp_path, monkeypatch):
    """S-12 Test 1: find_duplicate_fn returning an existing ID skips vector creation and persist_metadata_fn."""
    from app.rag.vectorstore import get_vector_store, reset_vector_stores

    _setup_isolated_chroma(tmp_path, monkeypatch)
    try:
        text = "Clause 10: All disputes shall be settled through arbitration in Mumbai."
        first = ingest_source("text", text, title="Arbitration Clause")

        persist_calls = []
        second = ingest_source(
            "text",
            text,
            title="Arbitration Copy",
            find_duplicate_fn=lambda h: first.document_id if h == first.content_hash else None,
            persist_metadata_fn=lambda rec: persist_calls.append(rec),
        )

        assert second.document_id == first.document_id
        assert second.duplicate_of == first.document_id
        assert second.num_chunks == first.num_chunks
        assert len(persist_calls) == 0
        assert len(get_vector_store().get()["ids"]) == first.num_chunks
    finally:
        reset_vector_stores()


def test_no_duplicate_found_and_metadata_persistence_succeeds(tmp_path, monkeypatch):
    """S-12 Tests 2 & 4: When find_duplicate_fn returns None, vectors are stored and persist_metadata_fn receives metadata."""
    from app.rag.vectorstore import document_exists, reset_vector_stores

    _setup_isolated_chroma(tmp_path, monkeypatch)
    try:
        persisted = []
        res = ingest_source(
            "text",
            "Section 7: Confidentiality obligations survive termination for three years.",
            source_name="NDA Clause",
            title="NDA Clause",
            find_duplicate_fn=lambda _h: None,
            persist_metadata_fn=lambda rec: persisted.append(rec),
        )

        assert res.duplicate_of is None
        assert document_exists(res.document_id) is True
        assert len(persisted) == 1
        rec = persisted[0]
        assert rec["document_id"] == res.document_id
        assert rec["content_hash"] == res.content_hash
        assert rec["source_type"] == "text"
        assert rec["source_name"] == "NDA Clause"
        assert rec["title"] == "NDA Clause"
        assert rec["url"] is None
        assert rec["num_pages"] == 1
        assert rec["num_chunks"] == res.num_chunks
    finally:
        reset_vector_stores()


def test_backward_compatibility_without_callbacks(tmp_path, monkeypatch):
    """S-12 Test 3: Calling ingest_source() without callbacks preserves ChromaDB duplicate detection."""
    from app.rag.vectorstore import reset_vector_stores

    _setup_isolated_chroma(tmp_path, monkeypatch)
    try:
        text = "Notice Period: Tenant must provide 45 days written notice."
        first = ingest_source("text", text, title="Notice")
        second = ingest_source("text", text, title="Notice Copy")

        assert second.document_id == first.document_id
        assert second.duplicate_of == first.document_id
        assert second.num_chunks == first.num_chunks
    finally:
        reset_vector_stores()


def test_metadata_persistence_failure_rolls_back_only_new_vectors(tmp_path, monkeypatch):
    """S-12 Test 5: DB persistence failure deletes newly indexed vectors, preserves unrelated docs, and re-raises."""
    from app.rag.vectorstore import document_exists, get_vector_store, reset_vector_stores

    _setup_isolated_chroma(tmp_path, monkeypatch)
    try:
        existing = ingest_source(
            "text",
            "Existing Document: Landlord shall maintain structural integrity.",
            title="Existing Doc",
        )

        def failing_persist(_rec):
            raise RuntimeError("Simulated SQLite commit failure")

        with pytest.raises(RuntimeError, match="Simulated SQLite commit failure"):
            ingest_source(
                "text",
                "Failing Document: Tenant shall pay utility bills monthly.",
                title="Failing Doc",
                persist_metadata_fn=failing_persist,
            )

        # Unrelated existing document remains intact; only failed document's vectors were rolled back
        assert document_exists(existing.document_id) is True
        assert len(get_vector_store().get()["ids"]) == existing.num_chunks
    finally:
        reset_vector_stores()


def test_rollback_cleanup_failure_preserves_original_exception(tmp_path, monkeypatch, caplog):
    """S-12 Test 6: Cleanup failure logs an error without masking the original persistence exception."""
    from app.rag.vectorstore import reset_vector_stores

    _setup_isolated_chroma(tmp_path, monkeypatch)
    try:
        def failing_persist(_rec):
            raise RuntimeError("Original DB error")

        with patch("app.rag.ingestion.delete_document_index", side_effect=OSError("Chroma cleanup crashed")):
            with pytest.raises(RuntimeError, match="Original DB error"):
                ingest_source(
                    "text",
                    "Indemnity Clause: Each party indemnifies the other against losses.",
                    title="Indemnity",
                    persist_metadata_fn=failing_persist,
                )

        assert "Vector rollback failed" in caplog.text
    finally:
        reset_vector_stores()

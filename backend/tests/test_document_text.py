"""
Unit and integration tests for POST /documents/text.
Authoritative source: docs/MASTER_PLAN.pdf (Section 6.1, Section 8.3, Task F-05).

Covers all 11 mandatory text ingestion verification scenarios:
1. Valid pasted text.
2. Optional title handling.
3. Missing or empty text rejection.
4. Whitespace-only text rejection.
5. Text exceeding 100,000 characters rejection.
6. Correct source_type ('text').
7. Correct RAG function invocation semantics.
8. Successful SQLite persistence.
9. RAG failure error propagation.
10. Database failure and rollback.
11. Correct standard error response envelope.
"""

from unittest.mock import MagicMock, patch
import pytest
from sqlalchemy.orm import sessionmaker

from app.api.documents import ingest_text
from app.errors import AppError
from app.schemas.api import TextIngestRequest
from app.schemas.contracts import IngestResult
from app.services.db import Document, create_db_engine, init_db


@pytest.fixture
def test_db(tmp_path):
    """Temporary file-backed SQLite database fixture."""
    db_file = tmp_path / "test_text.db"
    engine = create_db_engine(str(db_file))
    init_db(engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    yield session
    session.close()
    engine.dispose()


def make_fake_ingest(mock_result: IngestResult):
    """Simulate canonical RAG ingest_source invoking reservation & persistence callbacks."""
    def _fake_ingest(
        *,
        source_type,
        source_input,
        source_name=None,
        title=None,
        find_duplicate_fn=None,
        persist_metadata_fn=None,
        rollback_reservation_fn=None,
    ):
        if find_duplicate_fn is not None:
            find_duplicate_fn(mock_result.content_hash)
        if persist_metadata_fn is not None:
            persist_metadata_fn({
                "document_id": mock_result.document_id,
                "content_hash": mock_result.content_hash,
                "source_type": mock_result.source_type,
                "source_name": mock_result.source_name,
                "title": mock_result.title,
                "url": mock_result.url,
                "num_pages": mock_result.num_pages,
                "num_chunks": mock_result.num_chunks,
                "warnings": mock_result.warnings,
            })
        return mock_result

    return _fake_ingest


# ===========================================================================
# 1-2. Valid Text Ingestion and Optional Title
# ===========================================================================

def test_01_valid_pasted_text_ingestion(test_db):
    """Verify valid text is sent to RAG and persisted in SQLite."""
    text_content = "This Agreement shall be binding upon and inure to the benefit of the parties."
    req = TextIngestRequest(text=text_content)

    mock_result = IngestResult(
        document_id="doc_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        source_type="text",
        source_name="Pasted Text",
        num_chunks=1,
        content_hash="hash_txt_111",
        warnings=[],
    )

    with patch("app.services.document_service.ingest_source", side_effect=make_fake_ingest(mock_result)) as mock_ingest:
        res = ingest_text(request=req, db=test_db)

        assert res.document_id == mock_result.document_id
        assert res.source_type == "text"
        mock_ingest.assert_called_once()
        call_kwargs = mock_ingest.call_args.kwargs
        assert call_kwargs["source_type"] == "text"
        assert call_kwargs["source_input"] == text_content
        assert call_kwargs["source_name"] == "Pasted Text"
        assert call_kwargs["title"] is None
        assert callable(call_kwargs["find_duplicate_fn"])
        assert callable(call_kwargs["persist_metadata_fn"])
        assert callable(call_kwargs["rollback_reservation_fn"])

        db_doc = test_db.query(Document).filter_by(document_id=mock_result.document_id).first()
        assert db_doc is not None
        assert db_doc.source_name == "Pasted Text"
        assert db_doc.status == "ready"


def test_02_pasted_text_with_optional_title(test_db):
    """Verify title is passed to RAG and stored as source_name."""
    text_content = "The notice period for termination is thirty (30) days."
    custom_title = "Employment Clause 4.2"
    req = TextIngestRequest(text=text_content, title=custom_title)

    mock_result = IngestResult(
        document_id="doc_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        source_type="text",
        source_name=custom_title,
        title=custom_title,
        num_chunks=1,
        content_hash="hash_txt_222",
        warnings=[],
    )

    with patch("app.services.document_service.ingest_source", side_effect=make_fake_ingest(mock_result)) as mock_ingest:
        res = ingest_text(request=req, db=test_db)

        assert res.title == custom_title
        mock_ingest.assert_called_once()
        call_kwargs = mock_ingest.call_args.kwargs
        assert call_kwargs["source_type"] == "text"
        assert call_kwargs["source_input"] == text_content
        assert call_kwargs["source_name"] == custom_title
        assert call_kwargs["title"] == custom_title
        assert callable(call_kwargs["find_duplicate_fn"])
        assert callable(call_kwargs["persist_metadata_fn"])
        assert callable(call_kwargs["rollback_reservation_fn"])

        db_doc = test_db.query(Document).filter_by(document_id=mock_result.document_id).first()
        assert db_doc.title == custom_title
        assert db_doc.source_name == custom_title


# ===========================================================================
# 3-5. Validation Failures (Empty, Whitespace, Oversized)
# ===========================================================================

def test_03_empty_text_rejected(test_db):
    """Verify empty text string is rejected with 422 EMPTY_CONTENT."""
    req = TextIngestRequest(text="")
    with pytest.raises(AppError) as exc_info:
        ingest_text(request=req, db=test_db)
    assert exc_info.value.code == "EMPTY_CONTENT"
    assert exc_info.value.status_code == 422


def test_04_whitespace_only_text_rejected(test_db):
    """Verify whitespace-only string is rejected with 422 EMPTY_CONTENT."""
    req = TextIngestRequest(text="   \n\t   \n  ")
    with pytest.raises(AppError) as exc_info:
        ingest_text(request=req, db=test_db)
    assert exc_info.value.code == "EMPTY_CONTENT"
    assert exc_info.value.status_code == 422


def test_05_oversized_text_rejected(test_db):
    """Verify text exceeding 100,000 characters is rejected."""
    huge_text = "A" * 100_001
    req = TextIngestRequest(text=huge_text)
    with pytest.raises(AppError) as exc_info:
        ingest_text(request=req, db=test_db)
    assert exc_info.value.code in ("QUESTION_INVALID", "EMPTY_CONTENT")
    assert exc_info.value.status_code == 422


# ===========================================================================
# 6-8. Source Type, Ingestion Semantics, and Persistence
# ===========================================================================

def test_06_correct_source_type_and_semantics(test_db):
    """Verify raw text string is passed as source_input and source_type is 'text'."""
    raw_snippet = "Governing law shall be the laws of England and Wales."
    req = TextIngestRequest(text=raw_snippet)

    mock_result = IngestResult(
        document_id="doc_cccccccccccccccccccccccccccccccc",
        source_type="text",
        source_name="Pasted Text",
        num_chunks=1,
        content_hash="h3",
        warnings=[],
    )

    with patch("app.services.document_service.ingest_source", return_value=mock_result) as mock_ingest:
        ingest_text(request=req, db=test_db)
        args, kwargs = mock_ingest.call_args
        assert kwargs["source_type"] == "text"
        assert kwargs["source_input"] == raw_snippet


# ===========================================================================
# 9-11. RAG Failure, Database Failure, and Error Response
# ===========================================================================

def test_09_rag_failure_propagates_clean_error(test_db):
    """Verify RAG failure raises approved error code."""
    req = TextIngestRequest(text="Arbitration clause content.")

    with patch("app.services.document_service.ingest_source", side_effect=AppError("EXTRACTION_FAILED", "Embedding error")):
        with pytest.raises(AppError) as exc_info:
            ingest_text(request=req, db=test_db)
        assert exc_info.value.code == "EXTRACTION_FAILED"


def test_10_database_failure_rolls_back(test_db):
    """Verify database persistence failure rolls back cleanly and raises INTERNAL_ERROR."""
    req = TextIngestRequest(text="Confidentiality clause.")

    mock_result = IngestResult(
        document_id="doc_dddddddddddddddddddddddddddddddd",
        source_type="text",
        source_name="Pasted Text",
        num_chunks=1,
        content_hash="h4",
        warnings=[],
    )

    with patch("app.services.document_service.ingest_source", side_effect=make_fake_ingest(mock_result)), \
         patch.object(test_db, "commit", side_effect=RuntimeError("SQLite write lock")):

        with pytest.raises(AppError) as exc_info:
            ingest_text(request=req, db=test_db)

        assert exc_info.value.code == "INTERNAL_ERROR"
        assert exc_info.value.status_code == 500
        assert test_db.query(Document).filter_by(document_id=mock_result.document_id).first() is None


def test_11_error_response_contains_frozen_catalogue_fields(test_db):
    """Verify error envelope contains standard frozen structure."""
    req = TextIngestRequest(text="")
    with pytest.raises(AppError) as exc_info:
        ingest_text(request=req, db=test_db)

    err = exc_info.value
    envelope = err.to_dict()
    assert "error" in envelope
    assert envelope["error"]["code"] == "EMPTY_CONTENT"
    assert isinstance(envelope["error"]["message"], str)

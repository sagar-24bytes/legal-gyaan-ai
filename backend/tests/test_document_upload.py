"""
Unit and integration tests for POST /documents/upload.
Authoritative source: docs/MASTER_PLAN.pdf (Section 6.1, Section 8.3, Task F-05).

Covers all 17 mandatory upload verification scenarios:
1. Valid PDF upload.
2. Valid TXT upload.
3. Valid PNG upload.
4. Valid JPG upload.
5. Unsupported file extension (.exe, .docx).
6. Extension/content mismatch (.pdf with PNG bytes).
7. Empty upload (0 bytes).
8. Oversized upload (>10 MB).
9. Invalid file signature.
10. UUID-based disk filename.
11. Original filename preserved as metadata.
12. Successful RAG invocation.
13. Successful SQLite persistence.
14. RAG ingestion failure.
15. Uploaded file cleanup after failure.
16. Database failure and rollback.
17. Correct shared error response envelope and code.
"""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from sqlalchemy.orm import sessionmaker
from starlette.datastructures import UploadFile

from app.api.documents import upload_document
from app.errors import AppError
from app.schemas.contracts import IngestResult
from app.services.db import Document, create_db_engine, init_db


@pytest.fixture
def test_db(tmp_path):
    """Temporary file-backed SQLite database fixture."""
    db_file = tmp_path / "test_upload.db"
    engine = create_db_engine(str(db_file))
    init_db(engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    yield session
    session.close()
    engine.dispose()


def make_upload_file(filename: str, content: bytes) -> UploadFile:
    """Helper creating a Starlette UploadFile from in-memory bytes."""
    return UploadFile(filename=filename, file=io.BytesIO(content))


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
# 1-4. Valid Upload Formats (PDF, TXT, PNG, JPG)
# ===========================================================================

def test_01_valid_pdf_upload(test_db, tmp_path):
    """Verify valid PDF file is uploaded, ingested, and persisted."""
    content = b"%PDF-1.5\nSample legal contract text"
    file = make_upload_file("contract.pdf", content)

    mock_result = IngestResult(
        document_id="doc_11111111111111111111111111111111",
        source_type="pdf",
        source_name="contract.pdf",
        title="Sample Legal Contract",
        num_pages=2,
        num_chunks=5,
        content_hash="hash_pdf_123",
        warnings=[],
    )

    with patch("app.services.document_service.settings.UPLOAD_DIR", str(tmp_path / "uploads")), \
         patch("app.services.document_service.ingest_source", side_effect=make_fake_ingest(mock_result)) as mock_ingest:

        res = upload_document(file=file, db=test_db)

        assert res.document_id == mock_result.document_id
        assert res.source_type == "pdf"
        assert res.source_name == "contract.pdf"
        assert mock_ingest.called

        # Verify SQLite persistence
        db_doc = test_db.query(Document).filter_by(document_id=mock_result.document_id).first()
        assert db_doc is not None
        assert db_doc.source_name == "contract.pdf"
        assert db_doc.num_chunks == 5
        assert db_doc.status == "ready"


def test_02_valid_txt_upload(test_db, tmp_path):
    """Verify valid TXT file is uploaded and processed."""
    content = b"Simple clause text for employment agreement."
    file = make_upload_file("agreement.txt", content)

    mock_result = IngestResult(
        document_id="doc_22222222222222222222222222222222",
        source_type="txt",
        source_name="agreement.txt",
        num_chunks=2,
        content_hash="hash_txt_456",
        warnings=[],
    )

    with patch("app.services.document_service.settings.UPLOAD_DIR", str(tmp_path / "uploads")), \
         patch("app.services.document_service.ingest_source", return_value=mock_result):

        res = upload_document(file=file, db=test_db)
        assert res.source_type == "txt"
        assert res.document_id == mock_result.document_id


def test_03_valid_png_upload(test_db, tmp_path):
    """Verify valid PNG image upload is accepted."""
    content = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    file = make_upload_file("scan.png", content)

    mock_result = IngestResult(
        document_id="doc_33333333333333333333333333333333",
        source_type="image",
        source_name="scan.png",
        num_chunks=1,
        content_hash="hash_png_789",
        warnings=["Low contrast image"],
    )

    with patch("app.services.document_service.settings.UPLOAD_DIR", str(tmp_path / "uploads")), \
         patch("app.services.document_service.ingest_source", return_value=mock_result):

        res = upload_document(file=file, db=test_db)
        assert res.source_type == "image"
        assert res.document_id == mock_result.document_id


def test_04_valid_jpg_upload(test_db, tmp_path):
    """Verify valid JPG image upload is accepted."""
    content = b"\xff\xd8\xff\xe0\x00\x10JFIF"
    file = make_upload_file("contract_scan.jpg", content)

    mock_result = IngestResult(
        document_id="doc_44444444444444444444444444444444",
        source_type="image",
        source_name="contract_scan.jpg",
        num_chunks=1,
        content_hash="hash_jpg_999",
        warnings=[],
    )

    with patch("app.services.document_service.settings.UPLOAD_DIR", str(tmp_path / "uploads")), \
         patch("app.services.document_service.ingest_source", return_value=mock_result):

        res = upload_document(file=file, db=test_db)
        assert res.source_type == "image"
        assert res.source_name == "contract_scan.jpg"


# ===========================================================================
# 5-9. Validation Failures (Format, Mismatch, Empty, Size, Signature)
# ===========================================================================

def test_05_unsupported_file_extension(test_db):
    """Verify unsupported file extensions are rejected with 415 UNSUPPORTED_TYPE."""
    file = make_upload_file("malicious.exe", b"\x4d\x5a\x90\x00")
    with pytest.raises(AppError) as exc_info:
        upload_document(file=file, db=test_db)
    assert exc_info.value.code == "UNSUPPORTED_TYPE"
    assert exc_info.value.status_code == 415


def test_06_extension_content_mismatch(test_db, tmp_path):
    """Verify mismatch between extension and magic bytes is rejected."""
    # Named .pdf but containing PNG bytes
    file = make_upload_file("fake.pdf", b"\x89PNG\r\n\x1a\nPNG_DATA")
    with patch("app.services.document_service.settings.UPLOAD_DIR", str(tmp_path / "uploads")):
        with pytest.raises(AppError) as exc_info:
            upload_document(file=file, db=test_db)
    assert exc_info.value.code == "UNSUPPORTED_TYPE"
    assert "signature" in exc_info.value.message.lower()


def test_07_empty_upload_rejected(test_db, tmp_path):
    """Verify empty upload (0 bytes) is rejected with 422 EMPTY_CONTENT."""
    file = make_upload_file("empty.pdf", b"")
    with patch("app.services.document_service.settings.UPLOAD_DIR", str(tmp_path / "uploads")):
        with pytest.raises(AppError) as exc_info:
            upload_document(file=file, db=test_db)
    assert exc_info.value.code == "EMPTY_CONTENT"
    assert exc_info.value.status_code == 422


def test_08_oversized_upload_rejected(test_db, tmp_path):
    """Verify file exceeding MAX_UPLOAD_MB is rejected with 413 FILE_TOO_LARGE."""
    # Mock settings MAX_UPLOAD_MB to 1 MB for testing
    file = make_upload_file("huge.pdf", b"%PDF-" + b"0" * (1024 * 1024 + 100))
    with patch("app.services.document_service.settings.MAX_UPLOAD_MB", 1), \
         patch("app.services.document_service.settings.UPLOAD_DIR", str(tmp_path / "uploads")):
        with pytest.raises(AppError) as exc_info:
            upload_document(file=file, db=test_db)
    assert exc_info.value.code == "FILE_TOO_LARGE"
    assert exc_info.value.status_code == 413


def test_09_invalid_file_signature(test_db, tmp_path):
    """Verify corrupt signature is rejected with UNSUPPORTED_TYPE."""
    file = make_upload_file("corrupt.pdf", b"NOT_A_PDF_HEADER_1234567890")
    with patch("app.services.document_service.settings.UPLOAD_DIR", str(tmp_path / "uploads")):
        with pytest.raises(AppError) as exc_info:
            upload_document(file=file, db=test_db)
    assert exc_info.value.code == "UNSUPPORTED_TYPE"


# ===========================================================================
# 10-13. Disk Security & Metadata Preservation
# ===========================================================================

def test_10_uuid_based_disk_filename_and_not_original(test_db, tmp_path):
    """Verify file is saved with a random UUID filename and never user filename."""
    user_filename = "../../evil_path_name.pdf"
    file = make_upload_file(user_filename, b"%PDF-1.4\nSafe content")

    mock_result = IngestResult(
        document_id="doc_55555555555555555555555555555555",
        source_type="pdf",
        source_name=user_filename,
        num_chunks=1,
        content_hash="h1",
        warnings=[],
    )

    upload_folder = tmp_path / "uploads"
    with patch("app.services.document_service.settings.UPLOAD_DIR", str(upload_folder)), \
         patch("app.services.document_service.ingest_source", side_effect=make_fake_ingest(mock_result)) as mock_ingest:

        upload_document(file=file, db=test_db)

        # Check files on disk
        files_on_disk = list(upload_folder.glob("*.pdf"))
        assert len(files_on_disk) == 1
        saved_file = files_on_disk[0]

        # Verify disk filename is a UUID hex and not user filename
        stem = saved_file.stem
        assert len(stem) == 32, "Disk filename stem must be a 32-character hex UUID"
        assert "evil_path_name" not in str(saved_file)

        # Verify RAG was passed the saved disk path and reservation callbacks
        mock_ingest.assert_called_once()
        call_kwargs = mock_ingest.call_args.kwargs
        assert call_kwargs["source_type"] == "pdf"
        assert call_kwargs["source_input"] == str(saved_file.resolve())
        assert call_kwargs["source_name"] == user_filename
        assert callable(call_kwargs["find_duplicate_fn"])
        assert callable(call_kwargs["persist_metadata_fn"])
        assert callable(call_kwargs["rollback_reservation_fn"])


def test_11_original_filename_preserved_as_metadata(test_db, tmp_path):
    """Verify original filename is preserved in IngestResult and SQLite Document."""
    orig_name = "My_Confidential_NDA_2026.pdf"
    file = make_upload_file(orig_name, b"%PDF-1.4\nContent")

    mock_result = IngestResult(
        document_id="doc_66666666666666666666666666666666",
        source_type="pdf",
        source_name=orig_name,
        num_chunks=2,
        content_hash="hash_orig",
        warnings=[],
    )

    with patch("app.services.document_service.settings.UPLOAD_DIR", str(tmp_path / "uploads")), \
         patch("app.services.document_service.ingest_source", side_effect=make_fake_ingest(mock_result)):

        res = upload_document(file=file, db=test_db)
        assert res.source_name == orig_name

        db_doc = test_db.query(Document).filter_by(document_id=mock_result.document_id).first()
        assert db_doc.source_name == orig_name


# ===========================================================================
# 14-17. Failure Cleanup, Rollback, and Error Mapping
# ===========================================================================

def test_14_rag_ingestion_failure_cleans_up_file(test_db, tmp_path):
    """Verify uploaded disk file is removed if Sagar's RAG ingestion fails."""
    file = make_upload_file("contract.pdf", b"%PDF-1.4\nCorrupt internal PDF stream")
    upload_folder = tmp_path / "uploads"

    with patch("app.services.document_service.settings.UPLOAD_DIR", str(upload_folder)), \
         patch("app.services.document_service.ingest_source", side_effect=AppError("EXTRACTION_FAILED", "Corrupt stream")):

        with pytest.raises(AppError) as exc_info:
            upload_document(file=file, db=test_db)

        assert exc_info.value.code == "EXTRACTION_FAILED"

        # Verify no orphaned files left on disk
        remaining_files = list(upload_folder.glob("*"))
        assert len(remaining_files) == 0, "Uploaded file must be cleaned up after RAG failure"


def test_15_rag_not_implemented_cleans_up_file_and_returns_internal_error(test_db, tmp_path):
    """Verify NotImplementedError from missing RAG pipeline cleans up file and returns 500 INTERNAL_ERROR."""
    file = make_upload_file("contract.pdf", b"%PDF-1.4\nContent")
    upload_folder = tmp_path / "uploads"

    with patch("app.services.document_service.settings.UPLOAD_DIR", str(upload_folder)), \
         patch("app.services.document_service.ingest_source", side_effect=NotImplementedError("RAG not ready")):

        with pytest.raises(AppError) as exc_info:
            upload_document(file=file, db=test_db)

        assert exc_info.value.code == "INTERNAL_ERROR"
        assert exc_info.value.status_code == 500

        # Verify file cleaned up
        assert len(list(upload_folder.glob("*"))) == 0


def test_16_database_failure_cleans_up_file_and_rolls_back(test_db, tmp_path):
    """Verify database persistence failure cleans up uploaded file and rolls back transaction."""
    file = make_upload_file("contract.pdf", b"%PDF-1.4\nContent")
    upload_folder = tmp_path / "uploads"

    mock_result = IngestResult(
        document_id="doc_77777777777777777777777777777777",
        source_type="pdf",
        source_name="contract.pdf",
        num_chunks=3,
        content_hash="h1",
        warnings=[],
    )

    with patch("app.services.document_service.settings.UPLOAD_DIR", str(upload_folder)), \
         patch("app.services.document_service.ingest_source", side_effect=make_fake_ingest(mock_result)), \
         patch.object(test_db, "commit", side_effect=RuntimeError("Disk write error")):

        with pytest.raises(AppError) as exc_info:
            upload_document(file=file, db=test_db)

        assert exc_info.value.code == "INTERNAL_ERROR"
        # Verify file cleaned up
        assert len(list(upload_folder.glob("*"))) == 0
        # Verify no document inserted
        assert test_db.query(Document).filter_by(document_id=mock_result.document_id).first() is None


def test_17_correct_shared_error_response_attributes(test_db):
    """Verify AppError raised carries frozen error catalogue attributes."""
    file = make_upload_file("bad.xyz", b"abc")
    with pytest.raises(AppError) as exc_info:
        upload_document(file=file, db=test_db)

    err = exc_info.value
    assert err.code == "UNSUPPORTED_TYPE"
    assert err.status_code == 415
    assert "error" in err.to_dict()
    assert err.to_dict()["error"]["code"] == "UNSUPPORTED_TYPE"

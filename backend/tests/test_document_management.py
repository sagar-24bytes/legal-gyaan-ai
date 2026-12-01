from datetime import datetime, timezone

import pytest
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.errors import AppError
from app.services.db import Base, create_db_engine, Document
from app.services.document_service import delete_document, get_document, list_documents


@pytest.fixture
def db_session():
    engine = create_db_engine(":memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = factory()
    yield session
    session.close()
    engine.dispose()


def add_doc(db, doc_id, content_hash, stored_path=None):
    db.add(Document(
        document_id=doc_id,
        source_type="pdf",
        source_name=doc_id + ".pdf",
        num_chunks=2,
        status="ready",
        warnings=[],
        content_hash=content_hash,
        stored_path=stored_path,
        created_at=datetime.now(timezone.utc),
    ))
    db.commit()


def test_list_and_get_document(db_session):
    add_doc(db_session, "doc_a", "hash-a")
    result = list_documents(db_session)
    assert result["total"] == 1
    assert result["items"][0]["document_id"] == "doc_a"
    assert get_document("doc_a", db_session)["content_hash"] == "hash-a"


def test_get_missing_document_raises(db_session):
    with pytest.raises(AppError) as exc:
        get_document("missing", db_session)
    assert exc.value.code == "DOCUMENT_NOT_FOUND"


def test_delete_nonfinal_duplicate_preserves_canonical_index_and_other_record(db_session, tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    file_a = upload_dir / "a.pdf"
    file_b = upload_dir / "b.pdf"
    file_a.write_bytes(b"a")
    file_b.write_bytes(b"b")
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    add_doc(db_session, "doc_a", "same-hash", str(file_a))
    add_doc(db_session, "doc_b", "same-hash", str(file_b))

    result = delete_document("doc_a", db_session)
    assert result["deleted"] is True
    assert result["canonical_index_deleted"] is False
    assert db_session.query(Document).filter_by(document_id="doc_b").first() is not None
    assert not file_a.exists()
    assert file_b.exists()


def test_delete_last_reference_keeps_recoverable_deleting_state_when_rag_unavailable(db_session):
    add_doc(db_session, "doc_a", "only-hash")
    with pytest.raises(AppError):
        delete_document("doc_a", db_session)
    row = db_session.query(Document).filter_by(document_id="doc_a").first()
    assert row is not None
    assert row.status == "deleting"


def test_delete_last_reference_succeeds_and_removes_file(db_session, tmp_path, monkeypatch):
    import app.rag as rag_mod

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    file_a = upload_dir / "only.pdf"
    file_a.write_bytes(b"pdf-bytes")
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    deleted_hashes = []
    monkeypatch.setattr(rag_mod, "delete_content_index", lambda h: deleted_hashes.append(h) or 2)

    add_doc(db_session, "doc_only", "only-hash", str(file_a))
    result = delete_document("doc_only", db_session)
    assert result == {
        "document_id": "doc_only",
        "deleted": True,
        "canonical_index_deleted": True,
    }
    assert deleted_hashes == ["only-hash"]
    assert db_session.query(Document).filter_by(document_id="doc_only").first() is None
    assert not file_a.exists()

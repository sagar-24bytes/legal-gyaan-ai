from datetime import datetime, timezone

import pytest
from sqlalchemy.orm import sessionmaker

from app.api.documents import get_document_file_endpoint
from app.config import settings
from app.errors import AppError
from app.services.db import Base, create_db_engine, Document
from app.services.document_service import delete_document, get_document, get_document_file, list_documents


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


def test_delete_last_reference_keeps_recoverable_deleting_state_when_rag_unavailable(db_session, monkeypatch):
    import app.rag as rag_mod

    monkeypatch.setattr(
        rag_mod,
        "delete_content_index",
        lambda _h: (_ for _ in ()).throw(NotImplementedError("RAG unavailable")),
    )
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


def test_get_document_file_serves_valid_uploaded_files(db_session, tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))

    pdf_file = upload_dir / "uuid-contract.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n...")
    txt_file = upload_dir / "uuid-notes.txt"
    txt_file.write_text("lease terms", encoding="utf-8")

    add_doc(db_session, "doc_pdf", "h-pdf", str(pdf_file))
    db_session.add(Document(
        document_id="doc_txt",
        source_type="txt",
        source_name="../evil/notes\".txt",
        num_chunks=1,
        status="ready",
        warnings=[],
        content_hash="h-txt",
        stored_path=str(txt_file),
        created_at=datetime.now(timezone.utc),
    ))
    db_session.commit()

    path_resolved, media_type, filename = get_document_file("doc_pdf", db_session)
    assert path_resolved == pdf_file.resolve()
    assert media_type == "application/pdf"
    assert filename == "doc_pdf.pdf"

    response = get_document_file_endpoint(document_id="doc_txt", db=db_session)
    assert response.path == str(txt_file.resolve())
    assert response.media_type == "text/plain; charset=utf-8"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "evil" not in response.headers["content-disposition"]
    assert "notes.txt" in response.headers["content-disposition"]


def test_get_document_file_rejects_missing_deleting_nonfile_and_traversal(db_session, tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))

    outside_file = tmp_path / "secret.pdf"
    outside_file.write_bytes(b"secret")
    missing_disk_file = upload_dir / "gone.pdf"

    add_doc(db_session, "doc_outside", "h1", str(outside_file))
    add_doc(db_session, "doc_missing_file", "h2", str(missing_disk_file))
    add_doc(db_session, "doc_no_file", "h3", None)
    db_session.add(Document(
        document_id="doc_deleting",
        source_type="pdf",
        source_name="del.pdf",
        num_chunks=1,
        status="deleting",
        warnings=[],
        content_hash="h4",
        stored_path=str(upload_dir / "del.pdf"),
        created_at=datetime.now(timezone.utc),
    ))
    (upload_dir / "del.pdf").write_bytes(b"del")
    db_session.commit()

    for doc_id in ("does_not_exist", "doc_outside", "doc_missing_file", "doc_no_file", "doc_deleting"):
        with pytest.raises(AppError) as exc:
            get_document_file(doc_id, db_session)
        assert exc.value.code == "DOCUMENT_NOT_FOUND"
        assert str(outside_file) not in exc.value.message
        assert str(upload_dir) not in exc.value.message

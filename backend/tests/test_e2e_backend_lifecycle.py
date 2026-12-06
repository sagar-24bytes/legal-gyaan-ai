"""
End-to-End Backend Integration & Duplicate Document Lifecycle Tests (Task S-27).

Uses isolated temporary SQLite + ChromaDB storage, real BAAI/bge-small-en-v1.5
embeddings, real PyMuPDF PDFs, real FastAPI service orchestrators, and real
LangGraph response assembly (with only the Ollama LLM call mocked).
"""

from pathlib import Path
from unittest.mock import patch
import io

import fitz
import pytest
from fastapi import UploadFile
from sqlalchemy.orm import sessionmaker

from app.answer.assembly import assemble_answer_response
from app.answer.graph_state import create_initial_state
from app.answer.schemas import Claim, GeneratedAnswer
from app.config import settings
from app.errors import AppError
from app.rag.vectorstore import (
    get_hash_chunk_count,
    get_vector_store,
    hash_index_exists,
    reset_vector_stores,
    verify_hash_index,
)
from app.schemas.api import ChatRequest
from app.services import chat_service
from app.services.db import create_db_engine, init_db, Document
from app.services.document_service import delete_document, process_file_upload


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Create an in-memory multi-page PDF with PyMuPDF."""
    doc = fitz.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_text((40, 40), page_text, fontsize=8)
    data = doc.tobytes()
    doc.close()
    return data


def _upload_from_bytes(filename: str, data: bytes) -> UploadFile:
    return UploadFile(file=io.BytesIO(data), filename=filename)


@pytest.fixture
def e2e_env(tmp_path, monkeypatch):
    """Provide isolated SQLite DB, upload dir, and ChromaDB dir per test."""
    db_path = tmp_path / "e2e.db"
    upload_dir = tmp_path / "uploads"
    chroma_dir = tmp_path / "chroma"
    upload_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    monkeypatch.setattr(settings, "CHROMA_DIR", str(chroma_dir))
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(settings, "SQLITE_PATH", str(db_path))

    reset_vector_stores()
    engine = create_db_engine(str(db_path))
    init_db(engine)
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionFactory()
    try:
        yield db, upload_dir, chroma_dir
    finally:
        db.close()
        engine.dispose()
        reset_vector_stores()


def test_e2e_pdf_txt_and_repaginated_pdf_lifecycle(e2e_env, monkeypatch):
    """
    Full lifecycle:
    1. Upload 2-page PDF -> canonical index + page_ranges=[1, 2] + no doc metadata in Chroma.
    2. Upload equivalent TXT -> same content_hash, new doc_id, READY reuse, page_ranges=[].
    3. Upload equivalent 1-page PDF -> same content_hash, new doc_id, page_ranges=[1].
    4. Chat + citation assembly for each -> independent source_type/source_name/page.
    5. Delete TXT, then PDF-1 (vectors preserved), then PDF-2 (vectors deleted).
    """
    db, _upload_dir, _chroma_dir = e2e_env

    page1_text = "\n".join(
        [
            "Article 1: The landlord shall maintain the structural roof and plumbing systems in good repair."
        ]
        * 6
    )
    page2_text = "\n".join(
        [
            "Article 2: Arbitration proceedings shall be seated in Bengaluru under Indian law for all disputes."
        ]
        * 6
    )

    # --- A. First document ingestion (2-page PDF) ---
    pdf_v1_bytes = _build_pdf_bytes([page1_text, page2_text])
    res_pdf1 = process_file_upload(_upload_from_bytes("lease_v1.pdf", pdf_v1_bytes), db)

    row_pdf1 = db.query(Document).filter_by(document_id=res_pdf1.document_id).one()
    assert res_pdf1.num_pages == 2
    assert res_pdf1.num_chunks >= 2
    assert hash_index_exists(res_pdf1.content_hash) is True
    assert verify_hash_index(res_pdf1.content_hash, expected_chunk_count=res_pdf1.num_chunks) is True
    assert [r["page"] for r in row_pdf1.page_ranges] == [1, 2]

    store = get_vector_store()
    raw_vectors = store.get(where={"content_hash": res_pdf1.content_hash})
    assert len(raw_vectors["metadatas"]) == res_pdf1.num_chunks
    for meta in raw_vectors["metadatas"]:
        for forbidden in ("document_id", "source_type", "source_name", "url", "title", "page"):
            assert forbidden not in meta
        assert meta["content_hash"] == res_pdf1.content_hash

    # --- B. Identical normalized content uploaded as TXT (READY reuse) ---
    txt_bytes = f"{page1_text}\n\n{page2_text}".encode("utf-8")
    with patch("app.rag.ingestion.add_chunks_for_hash") as mock_add:
        res_txt = process_file_upload(_upload_from_bytes("lease.txt", txt_bytes), db)
        mock_add.assert_not_called()

    assert res_txt.document_id != res_pdf1.document_id
    assert res_txt.content_hash == res_pdf1.content_hash
    assert res_txt.num_chunks == res_pdf1.num_chunks

    row_txt = db.query(Document).filter_by(document_id=res_txt.document_id).one()
    assert row_txt.page_ranges == []
    db.refresh(row_pdf1)
    assert [r["page"] for r in row_pdf1.page_ranges] == [1, 2]

    # --- C. Same content in 1-page PDF layout ---
    from langchain_core.documents import Document as LCDocument
    from app.rag.ingestion import ingest_documents
    from app.services.document_service import (
        make_duplicate_finder,
        make_metadata_persister,
        make_reservation_rollbacker,
    )

    pdf_v2_docs = [
        LCDocument(
            page_content=f"{page1_text}\n\n{page2_text}",
            metadata={"source_type": "pdf", "source_name": "lease_v2.pdf", "page": 1},
        )
    ]
    with patch("app.rag.ingestion.add_chunks_for_hash") as mock_add:
        outcome_pdf2 = ingest_documents(
            pdf_v2_docs,
            source_type="pdf",
            source_name="lease_v2.pdf",
            find_duplicate_fn=make_duplicate_finder(db),
            persist_metadata_fn=make_metadata_persister(db, stored_path=None),
            rollback_reservation_fn=make_reservation_rollbacker(db),
        )
        mock_add.assert_not_called()

    assert outcome_pdf2.document_id not in (res_pdf1.document_id, res_txt.document_id)
    assert outcome_pdf2.content_hash == res_pdf1.content_hash
    row_pdf2 = db.query(Document).filter_by(document_id=outcome_pdf2.document_id).one()
    assert [r["page"] for r in row_pdf2.page_ranges] == [1]

    # --- D. End-to-end chat & citation projection ---
    import app.answer.graph as graph_mod
    import app.answer.model as model_mod

    monkeypatch.setattr(model_mod, "check_llm_ready", lambda: True)

    def _deterministic_answer_graph(question, chunks):
        # Verify projected chunks (not canonical placeholders) reach LangGraph
        assert all(c.document_id != "" for c in chunks)
        assert all(c.source_type is not None for c in chunks)
        assert all(c.source_name is not None for c in chunks)
        target_chunk = next(
            (c for c in chunks if "Bengaluru" in c.text),
            chunks[0],
        )
        alias = f"[C{chunks.index(target_chunk) + 1}]"
        quote = "Arbitration proceedings shall be seated in Bengaluru under Indian law for all disputes."
        state = create_initial_state(question, chunks)
        claim = Claim(
            text="Arbitration is seated in Bengaluru.",
            chunk_ids=[alias],
            supporting_quotes=[quote],
        )
        state.claims = [claim]
        state.generated_answer = GeneratedAnswer(claims=[claim], insufficient_evidence=False)
        state.verification_results = [{
            "claim_index": 0,
            "is_valid": True,
            "quote_results": [{
                "alias": alias,
                "chunk_id": target_chunk.chunk_id,
                "is_valid": True,
                "exact_source_quote": quote,
            }],
        }]
        return assemble_answer_response(state)

    monkeypatch.setattr(graph_mod, "run_answer_graph", _deterministic_answer_graph)

    q = "Where are arbitration proceedings seated?"
    ans_pdf1 = chat_service.process_chat(ChatRequest(document_id=res_pdf1.document_id, question=q), db)
    ans_txt = chat_service.process_chat(ChatRequest(document_id=res_txt.document_id, question=q), db)
    ans_pdf2 = chat_service.process_chat(ChatRequest(document_id=outcome_pdf2.document_id, question=q), db)

    cit_pdf1 = ans_pdf1["response"].citations[0]
    assert cit_pdf1.source_type == "pdf"
    assert cit_pdf1.source_name == "lease_v1.pdf"
    assert cit_pdf1.page == 2

    cit_txt = ans_txt["response"].citations[0]
    assert cit_txt.source_type == "txt"
    assert cit_txt.source_name == "lease.txt"
    assert cit_txt.page is None

    cit_pdf2 = ans_pdf2["response"].citations[0]
    assert cit_pdf2.source_type == "pdf"
    assert cit_pdf2.source_name == "lease_v2.pdf"
    assert cit_pdf2.page == 1

    # --- E. Reference-aware deletion lifecycle ---
    pdf1_path = Path(row_pdf1.stored_path)
    txt_path = Path(row_txt.stored_path)
    assert pdf1_path.exists() and txt_path.exists()

    # 1. Delete TXT (first duplicate): vectors and PDFs remain intact
    del_txt = delete_document(res_txt.document_id, db)
    assert del_txt["deleted"] is True
    assert del_txt["canonical_index_deleted"] is False
    assert not txt_path.exists()
    assert hash_index_exists(res_pdf1.content_hash) is True
    assert get_hash_chunk_count(res_pdf1.content_hash) == res_pdf1.num_chunks

    # 2. Delete PDF-1 (second duplicate): vectors and PDF-2 remain intact
    del_pdf1 = delete_document(res_pdf1.document_id, db)
    assert del_pdf1["deleted"] is True
    assert del_pdf1["canonical_index_deleted"] is False
    assert not pdf1_path.exists()
    assert hash_index_exists(res_pdf1.content_hash) is True

    # 3. Delete PDF-2 (final reference): canonical vectors removed
    del_pdf2 = delete_document(outcome_pdf2.document_id, db)
    assert del_pdf2["deleted"] is True
    assert del_pdf2["canonical_index_deleted"] is True
    assert hash_index_exists(res_pdf1.content_hash) is False
    assert get_hash_chunk_count(res_pdf1.content_hash) == 0


def test_e2e_deletion_failure_recovery_and_ready_metadata_failure_preserves_index(e2e_env, monkeypatch):
    """Verify Chroma failure recovery during final delete and READY rollback vector safety."""
    import app.rag as rag_mod

    db, _upload_dir, _chroma_dir = e2e_env
    text_bytes = (
        b"Section 7: Force majeure events excuse performance delays beyond reasonable control "
        b"when prompt written notice is delivered to the counterparty."
    )
    first = process_file_upload(_upload_from_bytes("fm_v1.txt", text_bytes), db)
    assert hash_index_exists(first.content_hash) is True

    # Metadata persistence failure on READY duplicate must NOT delete existing canonical vectors
    with patch("app.services.document_service.make_metadata_persister") as mock_persister_factory:
        def _boom(_rec):
            raise AppError("INTERNAL_ERROR", "Simulated DB write failure on READY")

        mock_persister_factory.return_value = _boom
        with pytest.raises(AppError):
            process_file_upload(_upload_from_bytes("fm_v2.txt", text_bytes), db)

    assert hash_index_exists(first.content_hash) is True
    assert db.query(Document).filter_by(content_hash=first.content_hash).count() == 1

    # Chroma deletion failure leaves recoverable deleting state; retry succeeds
    with monkeypatch.context() as m:
        m.setattr(
            rag_mod,
            "delete_content_index",
            lambda _h: (_ for _ in ()).throw(RuntimeError("Transient Chroma failure")),
        )
        with pytest.raises(AppError):
            delete_document(first.document_id, db)

    row = db.query(Document).filter_by(document_id=first.document_id).one()
    assert row.status == "deleting"
    assert hash_index_exists(first.content_hash) is True

    # Retry succeeds and cleans up canonical index + SQLite row
    recovered = delete_document(first.document_id, db)
    assert recovered["deleted"] is True
    assert recovered["canonical_index_deleted"] is True
    assert db.query(Document).filter_by(document_id=first.document_id).first() is None
    assert hash_index_exists(first.content_hash) is False

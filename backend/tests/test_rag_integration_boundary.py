"""
Integration-Boundary Validation Tests: FastAPI <-> Canonical RAG Contract (Task O-Integration-07).

Validates the end-to-end FastAPI ingestion, document management, deletion, retrieval
projection, and LangGraph chat workflows against an isolated fake canonical RAG
implementation conforming to the agreed future content-hash contract:
1. ingest_source(..., find_duplicate_fn=..., persist_metadata_fn=..., rollback_reservation_fn=...)
2. retrieve_chunks(content_hash=..., question=..., top_k=...)
3. delete_content_index(content_hash=...)

Note: Calls FastAPI endpoint handlers directly (matching test_document_upload.py,
test_document_text.py, and test_document_url.py) so execution remains fast and
loopback-socket-free. Does not modify production RAG boundaries or answer workflows.
"""

import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch
import uuid

import pytest
from langchain_core.runnables import RunnableLambda
from sqlalchemy.orm import sessionmaker
from starlette.datastructures import UploadFile
from starlette.requests import Request

from app.answer.graph import compile_answer_graph, run_answer_graph
from app.answer.schemas import Claim, GeneratedAnswer, SufficiencyDecision, SupportDecision
from app.api.chat import chat_endpoint
from app.api.documents import (
    delete_document_endpoint,
    get_document_endpoint,
    ingest_text,
    ingest_url,
    list_documents_endpoint,
    upload_document,
)
from app.errors import AppError
from app.main import app
from app.schemas.api import ChatRequest, TextIngestRequest, UrlIngestRequest
from app.schemas.contracts import IngestResult, RetrievedChunk, SourceType
from app.services.db import Conversation, Document, Message, create_db_engine, init_db


# ---------------------------------------------------------------------------
# Isolated Fake Canonical RAG Implementation (Agreed Future Contract)
# ---------------------------------------------------------------------------

class FakeCanonicalRAG:
    """
    Isolated test double simulating Sagar's canonical content-hash RAG architecture:
    - Generates a unique document_id for every ingestion event.
    - Stores one canonical chunk set per SHA-256 content_hash using deterministic
      chunk IDs: {content_hash}_chunk_{chunk_index:04d}.
    - Checks DuplicateReservation state via find_duplicate_fn.
    - Persists metadata via persist_metadata_fn only when indexing succeeds/verified.
    - Invokes rollback_reservation_fn and cleans up new vectors on failure.
    - Retrieves canonical chunks by content_hash with document_id="" placeholder.
    - Deletes canonical vectors by content_hash only when delete_content_index is called.
    """

    def __init__(self) -> None:
        self.canonical_vectors: dict[str, list[dict]] = {}
        self.index_build_count: int = 0
        self.delete_calls: list[str] = []
        self.rollback_calls: int = 0
        self.fail_during_indexing: bool = False
        self.fail_during_delete: bool = False

    def _compute_hash(self, source_type: SourceType, source_input: str) -> str:
        if source_type in ("pdf", "txt", "image"):
            raw = Path(source_input).read_bytes()
            text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
        else:
            text = source_input.replace("\r\n", "\n").strip()
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def ingest_source(
        self,
        source_type: SourceType,
        source_input: str,
        source_name: str | None = None,
        title: str | None = None,
        find_duplicate_fn=None,
        persist_metadata_fn=None,
        rollback_reservation_fn=None,
    ) -> IngestResult:
        content_hash = self._compute_hash(source_type, source_input)
        new_doc_id = f"doc_{uuid.uuid4().hex}"
        resolved_name = source_name or "Untitled"

        assert find_duplicate_fn is not None, "FastAPI must pass find_duplicate_fn"
        assert persist_metadata_fn is not None, "FastAPI must pass persist_metadata_fn"
        assert rollback_reservation_fn is not None, "FastAPI must pass rollback_reservation_fn"

        def _rollback():
            self.rollback_calls += 1
            rollback_reservation_fn()

        try:
            reservation = find_duplicate_fn(content_hash)

            if reservation.reservation_status == "DELETING":
                _rollback()
                raise AppError("BUSY", "Content is currently being deleted; retry shortly.")

            if reservation.reservation_status == "READY" and reservation.content_ready:
                chunks = self.canonical_vectors.get(content_hash, [])
                expected_ids = [
                    f"{content_hash}_chunk_{idx:04d}"
                    for idx in range(reservation.canonical_chunk_count)
                ]
                actual_ids = [c["chunk_id"] for c in chunks]
                if actual_ids != expected_ids:
                    _rollback()
                    raise AppError("INTERNAL_ERROR", "Canonical vector set is incomplete.")

                doc_page_ranges = (
                    [
                        {"start_char": 0, "end_char": 72, "page": 1},
                        {"start_char": 74, "end_char": 140, "page": 2},
                    ]
                    if source_type == "pdf"
                    else []
                )
                persist_metadata_fn({
                    "document_id": new_doc_id,
                    "content_hash": content_hash,
                    "source_type": source_type,
                    "source_name": resolved_name,
                    "title": title,
                    "url": source_input if source_type == "url" else None,
                    "num_pages": 2 if source_type == "pdf" else 1,
                    "num_chunks": len(chunks),
                    "page_ranges": doc_page_ranges,
                    "warnings": [],
                })
                return IngestResult(
                    document_id=new_doc_id,
                    source_type=source_type,
                    source_name=resolved_name,
                    title=title,
                    url=source_input if source_type == "url" else None,
                    num_pages=1,
                    num_chunks=len(chunks),
                    content_hash=content_hash,
                    duplicate_of=reservation.canonical_document_id,
                    warnings=[],
                )

            created_chunks = [
                {
                    "chunk_id": f"{content_hash}_chunk_{0:04d}",
                    "text": "The confidential term shall remain in effect for 24 months from signing.",
                    "section_heading": "Term and Confidentiality",
                    "chunk_index": 0,
                    "start_index": 0,
                    "score": 0.94,
                },
                {
                    "chunk_id": f"{content_hash}_chunk_{1:04d}",
                    "text": "Either party may terminate with 30 days prior written notice.",
                    "section_heading": "Termination",
                    "chunk_index": 1,
                    "start_index": 74,
                    "score": 0.87,
                },
            ]
            doc_page_ranges = (
                [
                    {"start_char": 0, "end_char": 72, "page": 1},
                    {"start_char": 74, "end_char": 140, "page": 2},
                ]
                if source_type == "pdf"
                else []
            )

            if self.fail_during_indexing:
                raise RuntimeError("Simulated ChromaDB indexing failure")

            self.canonical_vectors[content_hash] = created_chunks
            self.index_build_count += 1

            try:
                persist_metadata_fn({
                    "document_id": new_doc_id,
                    "content_hash": content_hash,
                    "source_type": source_type,
                    "source_name": resolved_name,
                    "title": title,
                    "url": source_input if source_type == "url" else None,
                    "num_pages": 2 if source_type == "pdf" else 1,
                    "num_chunks": len(created_chunks),
                    "page_ranges": doc_page_ranges,
                    "warnings": [],
                })
            except Exception:
                self.canonical_vectors.pop(content_hash, None)
                raise

            return IngestResult(
                document_id=new_doc_id,
                source_type=source_type,
                source_name=resolved_name,
                title=title,
                url=source_input if source_type == "url" else None,
                num_pages=2 if source_type == "pdf" else 1,
                num_chunks=len(created_chunks),
                content_hash=content_hash,
                duplicate_of=None,
                warnings=[],
            )
        except Exception:
            _rollback()
            raise

    def retrieve_chunks(
        self,
        content_hash: str,
        question: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        chunks = self.canonical_vectors.get(content_hash, [])
        return [
            RetrievedChunk(
                chunk_id=c["chunk_id"],
                document_id="",
                text=c["text"],
                source_type=None,
                source_name=None,
                page=None,
                url=None,
                title=None,
                section_heading=c["section_heading"],
                chunk_index=c["chunk_index"],
                start_index=c["start_index"],
                score=c["score"],
            )
            for c in chunks[:top_k]
        ]

    def delete_content_index(self, content_hash: str) -> int:
        if self.fail_during_delete:
            raise RuntimeError("Simulated ChromaDB deletion timeout")
        self.delete_calls.append(content_hash)
        removed = self.canonical_vectors.pop(content_hash, None)
        return len(removed) if removed else 0


# ---------------------------------------------------------------------------
# Test Fixtures & Helpers
# ---------------------------------------------------------------------------

def _make_upload(filename: str, content: bytes) -> UploadFile:
    return UploadFile(filename=filename, file=io.BytesIO(content))


@pytest.fixture
def boundary_env(tmp_path):
    """Provide isolated SQLite DB, upload dir, and FakeCanonicalRAG wired into FastAPI services."""
    db_file = tmp_path / "integration.db"
    upload_dir = tmp_path / "uploads"
    data_dir = tmp_path / "data"
    chroma_dir = tmp_path / "chroma"
    upload_dir.mkdir(parents=True, exist_ok=True)

    engine = create_db_engine(str(db_file))
    init_db(engine)
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = SessionFactory()
    fake_rag = FakeCanonicalRAG()

    with patch("app.services.document_service.settings.UPLOAD_DIR", str(upload_dir)), \
         patch("app.services.document_service.settings.DATA_DIR", str(data_dir)), \
         patch("app.services.document_service.settings.CHROMA_DIR", str(chroma_dir)), \
         patch("app.services.document_service.ingest_source", side_effect=fake_rag.ingest_source), \
         patch("app.services.chat_service.retrieve_chunks", side_effect=fake_rag.retrieve_chunks), \
         patch("app.rag.delete_content_index", side_effect=fake_rag.delete_content_index):
        yield session, SessionFactory, fake_rag, upload_dir

    if session.in_transaction():
        session.rollback()
    session.close()
    engine.dispose()


def _make_compiled_fake_graph():
    """Compile the real LangGraph workflow with deterministic fake structured LLM runnables."""
    suff_llm = RunnableLambda(lambda _: SufficiencyDecision(sufficient=True, reason="Clear term in C1."))
    gen_llm = RunnableLambda(
        lambda _: GeneratedAnswer(
            claims=[
                Claim(
                    text="The confidential term remains in effect for 24 months from signing.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["The confidential term shall remain in effect for 24 months from signing."],
                )
            ],
            insufficient_evidence=False,
        )
    )
    support_llm = RunnableLambda(lambda _: SupportDecision(supported=True, reason="Exact quote match."))
    return compile_answer_graph(
        sufficiency_llm=suff_llm,
        generation_llm=gen_llm,
        support_llm=support_llm,
    )


def _error_response_for(exc: AppError, path: str = "/test") -> tuple[int, dict]:
    handler = app.exception_handlers[AppError]
    req = Request({"type": "http", "method": "POST", "path": path, "headers": []})
    resp = handler(req, exc)
    return resp.status_code, json.loads(resp.body.decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Ingestion & Deduplication Boundary Tests
# ---------------------------------------------------------------------------

def test_01_duplicate_uploads_get_distinct_ids_and_share_canonical_vectors(boundary_env):
    """Verify two identical uploads produce distinct document IDs and reuse one canonical index."""
    db, SessionFactory, fake_rag, upload_dir = boundary_env
    pdf_bytes = b"%PDF-1.5\nStandard NDA clause: 24 months confidentiality term."

    d1 = upload_document(file=_make_upload("NDA_Alice.pdf", pdf_bytes), db=db)
    assert d1.duplicate_of is None
    assert d1.num_chunks == 2
    assert fake_rag.index_build_count == 1

    d2 = upload_document(file=_make_upload("NDA_Bob_Copy.pdf", pdf_bytes), db=db)
    assert d2.document_id != d1.document_id
    assert d2.content_hash == d1.content_hash
    assert d2.duplicate_of == d1.document_id
    assert d2.num_chunks == 2

    # Critical: canonical index built only ONCE
    assert fake_rag.index_build_count == 1
    assert len(fake_rag.canonical_vectors) == 1

    # Verify both SQLite rows, list endpoint, and both physical disk files remain intact
    listed = list_documents_endpoint(limit=50, offset=0, db=db)
    assert listed["total"] == 2
    assert {item["document_id"] for item in listed["items"]} == {d1.document_id, d2.document_id}

    with SessionFactory() as verify_db:
        rows = verify_db.query(Document).order_by(Document.created_at.asc()).all()
        assert len(rows) == 2
        assert rows[0].source_name == "NDA_Alice.pdf"
        assert rows[1].source_name == "NDA_Bob_Copy.pdf"
        assert rows[0].stored_path != rows[1].stored_path
        assert Path(rows[0].stored_path).exists()
        assert Path(rows[1].stored_path).exists()

    assert len(list(upload_dir.glob("*.pdf"))) == 2


def test_02_failed_ingestion_triggers_rollback_and_cleans_upload(boundary_env):
    """Verify failed ingestion rolls back reservation, deletes temp file, and leaves no DB record."""
    db, SessionFactory, fake_rag, upload_dir = boundary_env
    fake_rag.fail_during_indexing = True

    with pytest.raises(AppError) as exc_info:
        upload_document(file=_make_upload("broken.pdf", b"%PDF-1.5\nWill fail indexing"), db=db)

    status_code, envelope = _error_response_for(exc_info.value, "/documents/upload")
    assert status_code == 422
    assert envelope["error"]["code"] == "EXTRACTION_FAILED"
    assert fake_rag.rollback_calls >= 1
    assert len(fake_rag.canonical_vectors) == 0
    assert len(list(upload_dir.glob("*"))) == 0

    with SessionFactory() as verify_db:
        assert verify_db.query(Document).count() == 0


def test_03_metadata_persistence_failure_rolls_back_vectors_and_sqlite(boundary_env):
    """Verify SQLite commit failure rolls back RAG canonical vectors and unlinks temp file."""
    db, SessionFactory, fake_rag, upload_dir = boundary_env

    with patch.object(db, "commit", side_effect=RuntimeError("Simulated SQLite disk error")):
        with pytest.raises(AppError) as exc_info:
            upload_document(file=_make_upload("commit_fail.pdf", b"%PDF-1.5\nValid content"), db=db)

    status_code, envelope = _error_response_for(exc_info.value, "/documents/upload")
    assert status_code == 500
    assert envelope["error"]["code"] == "INTERNAL_ERROR"
    assert len(fake_rag.canonical_vectors) == 0
    assert fake_rag.rollback_calls >= 1
    assert len(list(upload_dir.glob("*"))) == 0

    with SessionFactory() as verify_db:
        assert verify_db.query(Document).count() == 0


# ---------------------------------------------------------------------------
# 2. Retrieval Metadata Projection & LangGraph Chat Integration Tests
# ---------------------------------------------------------------------------

def test_04_chat_projects_selected_document_metadata_through_real_langgraph(boundary_env):
    """
    Verify querying two duplicate documents sharing one canonical vector set:
    - Canonical retrieval returns chunks with document_id=''.
    - chat_service projects each document's SQLite metadata onto chunks.
    - Real compiled LangGraph workflow runs verification and citation assembly.
    - Final AnswerResponse citations display the selected document's exact source_name.
    - Conversations and messages persist in order in SQLite.
    """
    db, SessionFactory, fake_rag, _ = boundary_env
    compiled_graph = _make_compiled_fake_graph()

    text_body = b"The confidential term shall remain in effect for 24 months from signing."
    doc_a = upload_document(file=_make_upload("First_Copy.txt", text_body), db=db)
    doc_b = upload_document(file=_make_upload("Second_Copy.txt", text_body), db=db)
    assert doc_a.content_hash == doc_b.content_hash
    assert doc_a.document_id != doc_b.document_id

    observed_projected_ids: list[str] = []

    def _run_with_compiled(question: str, chunks: list[RetrievedChunk]):
        for c in chunks:
            assert c.document_id in (doc_a.document_id, doc_b.document_id)
            assert c.source_name != "canonical_vector_placeholder"
            observed_projected_ids.append(c.document_id)
        return run_answer_graph(question=question, chunks=chunks, graph=compiled_graph)

    with patch("app.answer.model.check_llm_ready", return_value=True), \
         patch("app.answer.graph.run_answer_graph", side_effect=_run_with_compiled):

        chat_a = chat_endpoint(
            ChatRequest(document_id=doc_a.document_id, question="How long is the confidential term?"),
            db=db,
        )
        assert chat_a["document_id"] == doc_a.document_id
        assert chat_a["response"].status == "answered"
        assert len(chat_a["response"].citations) == 1
        assert chat_a["response"].citations[0].source_name == "First_Copy.txt"

        chat_b = chat_endpoint(
            ChatRequest(document_id=doc_b.document_id, question="How long is the confidential term?"),
            db=db,
        )
        assert chat_b["document_id"] == doc_b.document_id
        assert chat_b["response"].citations[0].source_name == "Second_Copy.txt"

        chat_a_cont = chat_endpoint(
            ChatRequest(
                document_id=doc_a.document_id,
                conversation_id=chat_a["conversation_id"],
                question="Please confirm the duration again.",
            ),
            db=db,
        )
        assert chat_a_cont["conversation_id"] == chat_a["conversation_id"]

    assert doc_a.document_id in observed_projected_ids
    assert doc_b.document_id in observed_projected_ids

    with SessionFactory() as verify_db:
        assert verify_db.query(Conversation).count() == 2
        conv_a_msgs = (
            verify_db.query(Message)
            .filter(Message.conversation_id == chat_a["conversation_id"])
            .order_by(Message.created_at.asc())
            .all()
        )
        assert [m.role for m in conv_a_msgs] == ["user", "assistant", "user", "assistant"]


def test_05_url_and_text_ingest_preserve_metadata_in_chat(boundary_env):
    """Verify URL and pasted text ingestions project URL and custom title onto citations."""
    db, _, _, _ = boundary_env
    compiled_graph = _make_compiled_fake_graph()

    with patch("socket.getaddrinfo", return_value=[(2, 1, 0, "", ("93.184.216.34", 80))]):
        doc_url = ingest_url(
            UrlIngestRequest(url="https://example.com/nda-terms", title="Online NDA Terms"),
            db=db,
        )

    doc_text = ingest_text(
        TextIngestRequest(text="The confidential term shall remain in effect for 24 months from signing.", title="Pasted NDA"),
        db=db,
    )
    assert get_document_endpoint(doc_url.document_id, db=db)["url"] == "https://example.com/nda-terms"
    assert get_document_endpoint(doc_text.document_id, db=db)["title"] == "Pasted NDA"

    with patch("app.answer.model.check_llm_ready", return_value=True), \
         patch(
             "app.answer.graph.run_answer_graph",
             side_effect=lambda question, chunks: run_answer_graph(question, chunks, graph=compiled_graph),
         ):
        chat_resp = chat_endpoint(
            ChatRequest(document_id=doc_url.document_id, question="What is the term?"),
            db=db,
        )

    cit = chat_resp["response"].citations[0]
    assert cit.source_type == "url"
    assert cit.url == "https://example.com/nda-terms"
    assert cit.title == "Online NDA Terms"


# ---------------------------------------------------------------------------
# 3. Reference-Aware Deletion & Crash-Recovery Boundary Tests
# ---------------------------------------------------------------------------

def test_06_deletion_reference_counting_failure_recovery_and_deleting_guard(boundary_env):
    """
    Verify complete deletion lifecycle:
    1. Deleting 1 of 2 duplicate docs removes only that row and file, preserving canonical vectors.
    2. If delete_content_index fails on the final reference, SQLite keeps status='deleting'.
    3. Re-ingesting the same content while status='deleting' is blocked cleanly without vector reuse.
    4. Retrying delete once RAG deletion recovers removes row, disk file, and canonical vectors.
    """
    db, SessionFactory, fake_rag, upload_dir = boundary_env
    content = b"Unique shared legal clause for deletion test."

    d1 = upload_document(file=_make_upload("copy1.txt", content), db=db)
    d2 = upload_document(file=_make_upload("copy2.txt", content), db=db)
    content_hash = d1.content_hash
    assert len(fake_rag.canonical_vectors[content_hash]) == 2

    # 1. Delete non-final reference d1 -> canonical index MUST survive
    del1 = delete_document_endpoint(d1.document_id, db=db)
    assert del1 == {
        "document_id": d1.document_id,
        "deleted": True,
        "canonical_index_deleted": False,
    }
    assert content_hash in fake_rag.canonical_vectors
    assert fake_rag.delete_calls == []
    assert len(list(upload_dir.glob("*.txt"))) == 1

    # 2. Fail canonical index deletion on final reference d2 -> status stays 'deleting'
    fake_rag.fail_during_delete = True
    with pytest.raises(AppError) as del2_exc:
        delete_document_endpoint(d2.document_id, db=db)
    status_code, envelope = _error_response_for(del2_exc.value, f"/documents/{d2.document_id}")
    assert status_code == 500
    assert envelope["error"]["code"] == "INTERNAL_ERROR"
    assert content_hash in fake_rag.canonical_vectors

    with SessionFactory() as verify_db:
        row2 = verify_db.query(Document).filter_by(document_id=d2.document_id).first()
        assert row2 is not None
        assert row2.status == "deleting"

    # Chat on a deleting document must reject with 404 DOCUMENT_NOT_FOUND
    with pytest.raises(AppError) as chat_exc:
        chat_endpoint(ChatRequest(document_id=d2.document_id, question="Any clause?"), db=db)
    assert chat_exc.value.code == "DOCUMENT_NOT_FOUND"
    assert chat_exc.value.status_code == 404

    # 3. Attempting to re-upload same content while status='deleting' is blocked cleanly
    with pytest.raises(AppError) as reupload_exc:
        upload_document(file=_make_upload("copy3.txt", content), db=db)
    assert reupload_exc.value.code == "BUSY"
    assert reupload_exc.value.status_code == 429
    assert len(list(upload_dir.glob("*.txt"))) == 1

    # 4. Retry delete d2 once RAG recovers -> removes row, file, and canonical vectors
    fake_rag.fail_during_delete = False
    del2_retry = delete_document_endpoint(d2.document_id, db=db)
    assert del2_retry == {
        "document_id": d2.document_id,
        "deleted": True,
        "canonical_index_deleted": True,
    }
    assert fake_rag.delete_calls == [content_hash]
    assert content_hash not in fake_rag.canonical_vectors
    assert len(list(upload_dir.glob("*"))) == 0

    with SessionFactory() as verify_db:
        assert verify_db.query(Document).count() == 0


def test_07_pdf_page_and_warnings_preserved_across_duplicate_text_and_pdf(boundary_env):
    """Verify PDF page numbers survive projection into Citation.page and text duplicates reuse index."""
    db, _, fake_rag, _ = boundary_env
    compiled_graph = _make_compiled_fake_graph()

    pdf_doc = upload_document(
        file=_make_upload("Scanned_Contract.pdf", b"%PDF-1.5\nConfidential clause."),
        db=db,
    )
    assert get_document_endpoint(pdf_doc.document_id, db=db)["source_type"] == "pdf"

    with patch("app.answer.model.check_llm_ready", return_value=True), \
         patch(
             "app.answer.graph.run_answer_graph",
             side_effect=lambda question, chunks: run_answer_graph(question, chunks, graph=compiled_graph),
         ):
        chat_pdf = chat_endpoint(
            ChatRequest(document_id=pdf_doc.document_id, question="What is the confidentiality term?"),
            db=db,
        )

    cit = chat_pdf["response"].citations[0]
    assert cit.source_type == "pdf"
    assert cit.source_name == "Scanned_Contract.pdf"
    assert cit.page == 1

    # Duplicate pasted text reuses canonical vectors without extra build
    t1 = ingest_text(TextIngestRequest(text="Duplicate pasted legal text.", title="Copy 1"), db=db)
    builds_before = fake_rag.index_build_count
    t2 = ingest_text(TextIngestRequest(text="Duplicate pasted legal text.", title="Copy 2"), db=db)
    assert t2.document_id != t1.document_id
    assert t2.duplicate_of == t1.document_id
    assert fake_rag.index_build_count == builds_before

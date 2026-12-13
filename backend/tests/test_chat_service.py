from datetime import datetime, timezone
import sys
import types

import pytest
from sqlalchemy.orm import sessionmaker

from app.schemas.api import ChatRequest
from app.schemas.contracts import AnswerResponse
from app.services.db import Base, create_db_engine, Document, Conversation, Message
from app.services import chat_service


@pytest.fixture
def db_session():
    engine = create_db_engine(":memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = factory()
    session.add(Document(
        document_id="doc_" + "a" * 32,
        source_type="pdf",
        source_name="contract.pdf",
        title="Contract",
        url=None,
        num_pages=1,
        num_chunks=1,
        status="ready",
        warnings=[],
        content_hash="content-hash",
        stored_path=None,
        created_at=datetime.now(timezone.utc),
    ))
    session.commit()
    yield session
    session.close()
    engine.dispose()


def test_project_chunks_replaces_placeholder_with_selected_document(db_session):
    doc = db_session.query(Document).first()
    chunks = chat_service.project_chunks_to_document([{
        "chunk_id": "chunk-a",
        "document_id": "",
        "text": "The term is 12 months.",
        "source_type": "text",
        "source_name": "canonical",
        "page": 2,
        "url": None,
        "title": None,
        "section_heading": "Term",
        "chunk_index": 0,
        "score": 0.9,
    }], doc)
    assert chunks[0].document_id == doc.document_id
    assert chunks[0].source_name == "contract.pdf"
    assert chunks[0].title == "Contract"


def test_chat_persists_question_and_assistant_answer(db_session, monkeypatch):
    doc = db_session.query(Document).first()
    monkeypatch.setattr(chat_service, "retrieve_chunks", lambda **kwargs: [{
        "chunk_id": "chunk-a",
        "document_id": "",
        "text": "The term is 12 months.",
        "source_type": "text",
        "source_name": "canonical",
        "page": 1,
        "url": None,
        "title": None,
        "section_heading": None,
        "chunk_index": 0,
        "score": 0.9,
    }])

    model_mod = types.ModuleType("app.answer.model")
    model_mod.check_llm_ready = lambda: True
    graph_mod = types.ModuleType("app.answer.graph")
    expected = AnswerResponse(status="answered", answer="The term is 12 months.")
    graph_mod.run_answer_graph = lambda question, chunks: expected
    monkeypatch.setitem(sys.modules, "app.answer.model", model_mod)
    monkeypatch.setitem(sys.modules, "app.answer.graph", graph_mod)

    result = chat_service.process_chat(
        ChatRequest(document_id=doc.document_id, question="What is the term?"),
        db_session,
    )
    assert result["response"].answer == "The term is 12 months."
    assert db_session.query(Conversation).count() == 1
    messages = db_session.query(Message).order_by(Message.created_at).all()
    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[1].role == "assistant"

    continued = chat_service.process_chat(
        ChatRequest(
            document_id=doc.document_id,
            question="Confirm again?",
            conversation_id=result["conversation_id"],
        ),
        db_session,
    )
    assert continued["conversation_id"] == result["conversation_id"]
    assert db_session.query(Message).count() == 4


def test_chat_rejects_conversation_from_another_document(db_session):
    with pytest.raises(Exception):
        chat_service.process_chat(
            ChatRequest(
                document_id="doc_" + "a" * 32,
                question="Question",
                conversation_id="conv_not-owned",
            ),
            db_session,
        )


def test_chat_raises_llm_unavailable_without_returning_stub(db_session, monkeypatch):
    from app.errors import AppError
    doc = db_session.query(Document).first()
    monkeypatch.setattr(chat_service, "retrieve_chunks", lambda **kwargs: [{
        "chunk_id": "chunk-a",
        "document_id": "",
        "text": "The term is 12 months.",
        "source_type": "text",
        "source_name": "canonical",
        "page": 1,
        "url": None,
        "title": None,
        "section_heading": None,
        "chunk_index": 0,
        "score": 0.9,
    }])

    model_mod = types.ModuleType("app.answer.model")
    model_mod.check_llm_ready = lambda: False
    monkeypatch.setitem(sys.modules, "app.answer.model", model_mod)

    with pytest.raises(AppError) as exc:
        chat_service.process_chat(
            ChatRequest(document_id=doc.document_id, question="What is the term?"),
            db_session,
        )
    assert exc.value.code == "LLM_UNAVAILABLE"


def test_chat_empty_chunks_abstains_and_persists(db_session, monkeypatch):
    doc = db_session.query(Document).first()
    monkeypatch.setattr(chat_service, "retrieve_chunks", lambda **kwargs: [])

    result = chat_service.process_chat(
        ChatRequest(document_id=doc.document_id, question="What is the penalty?"),
        db_session,
    )
    assert result["response"].status == "abstained"
    assert db_session.query(Message).count() == 2


def test_chat_route_registered_in_router():
    from app.main import app
    paths = set(app.openapi()["paths"].keys())
    assert "/chat" in paths
    assert "/documents" in paths
    assert "/documents/{document_id}" in paths
    assert "/documents/{document_id}/file" in paths
    assert "/conversations/{conversation_id}" in paths


def test_get_conversation_history_chronological_and_continuation(db_session, monkeypatch):
    from datetime import timedelta
    from app.api.conversations import get_conversation_endpoint
    from app.errors import AppError

    doc = db_session.query(Document).first()
    monkeypatch.setattr(chat_service, "retrieve_chunks", lambda **kwargs: [])

    first = chat_service.process_chat(
        ChatRequest(document_id=doc.document_id, question="Question 1?"),
        db_session,
    )
    conv_id = first["conversation_id"]

    # Insert an earlier backdated message to verify chronological sorting
    earlier = Message(
        message_id="msg_earliest",
        conversation_id=conv_id,
        role="user",
        content_json={"question": "Earliest question"},
        created_at=datetime.now(timezone.utc) - timedelta(minutes=5),
    )
    db_session.add(earlier)
    db_session.commit()

    # Continue the conversation via POST /chat
    chat_service.process_chat(
        ChatRequest(document_id=doc.document_id, question="Question 2?", conversation_id=conv_id),
        db_session,
    )

    history = get_conversation_endpoint(conversation_id=conv_id, db=db_session)
    assert history["conversation_id"] == conv_id
    assert history["document_id"] == doc.document_id
    assert history["document_source_name"] == "contract.pdf"
    assert history["document_title"] == "Contract"
    assert [m["role"] for m in history["messages"]] == ["user", "user", "assistant", "user", "assistant"]
    assert history["messages"][0]["content"] == {"question": "Earliest question"}
    assert history["messages"][1]["content"] == {"question": "Question 1?"}
    assert history["messages"][3]["content"] == {"question": "Question 2?"}

    with pytest.raises(AppError) as missing_exc:
        get_conversation_endpoint(conversation_id="conv_missing", db=db_session)
    assert missing_exc.value.code == "DOCUMENT_NOT_FOUND"

    with pytest.raises(AppError) as blank_exc:
        get_conversation_endpoint(conversation_id="   ", db=db_session)
    assert blank_exc.value.code == "DOCUMENT_NOT_FOUND"


def test_project_chunks_resolves_page_from_start_index_and_ignores_canonical_page(db_session):
    """S-26: Project page from document.page_ranges + start_index; unmatched/missing -> None."""
    doc = db_session.query(Document).first()
    doc.page_ranges = [
        {"start_char": 0, "end_char": 100, "page": 1},
        {"start_char": 102, "end_char": 220, "page": 2},
    ]
    db_session.commit()

    canonical = [
        {"chunk_id": "c0", "document_id": "", "text": "Clause 1", "source_type": None, "source_name": None, "page": 99, "chunk_index": 0, "start_index": 10},
        {"chunk_id": "c1", "document_id": "", "text": "Clause 2", "source_type": None, "source_name": None, "page": None, "chunk_index": 1, "start_index": 120},
        {"chunk_id": "c2", "document_id": "", "text": "Clause 3", "source_type": None, "source_name": None, "page": None, "chunk_index": 2, "start_index": 500},
        {"chunk_id": "c3", "document_id": "", "text": "Clause 4", "source_type": None, "source_name": None, "page": None, "chunk_index": 3, "start_index": None},
    ]
    projected = chat_service.project_chunks_to_document(canonical, doc)
    assert [c.page for c in projected] == [1, 2, None, None]
    assert all(c.document_id == doc.document_id for c in projected)
    assert all(c.source_type == "pdf" for c in projected)
    assert all(c.source_name == "contract.pdf" for c in projected)


def test_identical_content_different_documents_produce_distinct_citations(db_session):
    """S-26: Identical canonical chunks project different document-specific Citation metadata and pages."""
    from app.answer.assembly import assemble_answer_response
    from app.answer.graph_state import create_initial_state
    from app.answer.schemas import Claim, GeneratedAnswer

    doc_pdf = db_session.query(Document).first()
    doc_pdf.page_ranges = [{"start_char": 0, "end_char": 120, "page": 3}]
    doc_txt = Document(
        document_id="doc_" + "b" * 32,
        source_type="txt",
        source_name="plain_copy.txt",
        title="Plain Copy",
        url=None,
        num_pages=1,
        num_chunks=1,
        status="ready",
        warnings=[],
        page_ranges=[],
        content_hash=doc_pdf.content_hash,
        stored_path=None,
        created_at=datetime.now(timezone.utc),
    )
    db_session.add(doc_txt)
    db_session.commit()

    canonical_chunk = {
        "chunk_id": "shared_chunk_0000",
        "document_id": "",
        "text": "The tenant must pay rent on the first day of every month.",
        "source_type": None,
        "source_name": None,
        "page": None,
        "url": None,
        "title": None,
        "section_heading": "Rent",
        "chunk_index": 0,
        "start_index": 15,
        "score": 0.95,
    }

    def _assemble_for(target_doc: Document):
        projected = chat_service.project_chunks_to_document([canonical_chunk], target_doc)
        state = create_initial_state("When is rent due?", projected)
        claim = Claim(
            text="Rent is due on the first day of each month.",
            chunk_ids=["[C1]"],
            supporting_quotes=["The tenant must pay rent on the first day of every month."],
        )
        state.claims = [claim]
        state.generated_answer = GeneratedAnswer(claims=[claim], insufficient_evidence=False)
        state.verification_results = [{
            "claim_index": 0,
            "is_valid": True,
            "quote_results": [{
                "alias": "[C1]",
                "chunk_id": projected[0].chunk_id,
                "is_valid": True,
                "exact_source_quote": "The tenant must pay rent on the first day of every month.",
            }],
        }]
        return assemble_answer_response(state)

    ans_pdf = _assemble_for(doc_pdf)
    ans_txt = _assemble_for(doc_txt)

    assert len(ans_pdf.citations) == 1
    assert ans_pdf.citations[0].source_type == "pdf"
    assert ans_pdf.citations[0].source_name == "contract.pdf"
    assert ans_pdf.citations[0].page == 3

    assert len(ans_txt.citations) == 1
    assert ans_txt.citations[0].source_type == "txt"
    assert ans_txt.citations[0].source_name == "plain_copy.txt"
    assert ans_txt.citations[0].page is None

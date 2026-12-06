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

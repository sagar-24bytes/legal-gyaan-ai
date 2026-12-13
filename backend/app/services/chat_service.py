"""Chat orchestration: SQLite document metadata -> canonical RAG evidence -> LangGraph."""

from datetime import datetime, timezone
import logging
from typing import Any
import uuid

from sqlalchemy.orm import Session

from app.config import settings
from app.errors import AppError
from app.rag import retrieve_chunks
from app.schemas.api import ChatRequest
from app.schemas.contracts import AnswerResponse, RetrievedChunk
from app.services.db import Conversation, Document, Message
from app.services.security import acquire_llm_slot

logger = logging.getLogger("legal_gyaan_ai.chat")


def _chunk_payload(chunk: Any) -> dict[str, Any]:
    """Extract dictionary fields from dict or model-like chunk objects."""
    if isinstance(chunk, dict):
        return dict(chunk)
    if hasattr(chunk, "model_dump"):
        return chunk.model_dump()
    if hasattr(chunk, "dict"):
        return chunk.dict()
    return {
        key: getattr(chunk, key)
        for key in (
            "chunk_id", "document_id", "text", "source_type", "source_name",
            "page", "url", "title", "section_heading", "chunk_index", "start_index", "score",
        )
        if hasattr(chunk, key)
    }


def _resolve_page_for_offset(page_ranges: Any, start_index: Any) -> int | None:
    """
    Resolve the 1-based page number from document-specific page_ranges for a
    chunk's canonical start_index. Returns None when no range matches.
    """
    if not isinstance(page_ranges, list) or start_index is None or isinstance(start_index, bool):
        return None
    try:
        offset = int(start_index)
    except (TypeError, ValueError):
        return None

    for entry in page_ranges:
        if not isinstance(entry, dict):
            continue
        start_char = entry.get("start_char")
        end_char = entry.get("end_char")
        page = entry.get("page")
        if start_char is None or end_char is None or page is None:
            continue
        if int(start_char) <= offset < int(end_char):
            return int(page)
    return None


def project_chunks_to_document(chunks: list[Any], document: Document) -> list[RetrievedChunk]:
    """Project selected document metadata and page ranges onto canonical retrieval chunks."""
    projected: list[RetrievedChunk] = []
    doc_page_ranges = getattr(document, "page_ranges", None)
    for raw in chunks:
        payload = _chunk_payload(raw)
        projected_page = _resolve_page_for_offset(doc_page_ranges, payload.get("start_index"))
        payload.update({
            "document_id": document.document_id,
            "source_type": document.source_type,
            "source_name": document.source_name,
            "url": document.url,
            "title": document.title,
            "page": projected_page,
        })
        projected.append(RetrievedChunk.model_validate(payload))
    return projected


def _persist_message(db: Session, conversation_id: str, role: str, content: dict[str, Any]) -> None:
    """Persist one chat message record safely inside SQLite."""
    try:
        db.add(Message(
            message_id=f"msg_{uuid.uuid4().hex}",
            conversation_id=conversation_id,
            role=role,
            content_json=content,
            created_at=datetime.now(timezone.utc),
        ))
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception("Failed to persist %s message for conversation '%s'.", role, conversation_id)
        raise AppError("INTERNAL_ERROR", "Failed to persist chat message in database.") from exc


def process_chat(request: ChatRequest, db: Session) -> dict[str, Any]:
    """Orchestrate question validation, canonical retrieval, metadata projection, and LangGraph answering."""
    question = request.question.strip()
    if not question:
        raise AppError("QUESTION_INVALID", "Question cannot be empty.")
    if len(question) > settings.MAX_QUESTION_CHARS:
        raise AppError("QUESTION_INVALID", f"Question exceeds {settings.MAX_QUESTION_CHARS} characters.")

    document = db.query(Document).filter(Document.document_id == request.document_id).first()
    if document is None or document.status != "ready":
        raise AppError("DOCUMENT_NOT_FOUND", "The selected document is unavailable.")

    if request.conversation_id is not None:
        conv_id_clean = request.conversation_id.strip()
        if not conv_id_clean:
            raise AppError("DOCUMENT_NOT_FOUND", "The conversation does not exist for this document.")
        conversation = (
            db.query(Conversation)
            .filter(
                Conversation.conversation_id == conv_id_clean,
                Conversation.document_id == document.document_id,
            )
            .first()
        )
        if conversation is None:
            raise AppError("DOCUMENT_NOT_FOUND", "The conversation does not exist for this document.")
        conversation_id = conversation.conversation_id
    else:
        conversation_id = f"conv_{uuid.uuid4().hex}"
        conversation = Conversation(
            conversation_id=conversation_id,
            document_id=document.document_id,
            created_at=datetime.now(timezone.utc),
        )
        try:
            db.add(conversation)
            db.commit()
        except Exception as exc:
            db.rollback()
            logger.exception("Failed to create conversation for document '%s'.", document.document_id)
            raise AppError("INTERNAL_ERROR", "Failed to create conversation in database.") from exc

    # Persist the user's message before model execution; failed inference must not
    # produce a successful-looking response, but the user's submitted question remains.
    _persist_message(db, conversation_id, "user", {"question": question})

    if not document.content_hash:
        raise AppError("INTERNAL_ERROR", "The selected document has no content hash.")

    try:
        canonical_chunks = retrieve_chunks(
            content_hash=document.content_hash,
            question=question,
            top_k=settings.TOP_K,
        )
    except NotImplementedError as exc:
        raise AppError("INTERNAL_ERROR", "Canonical content-hash retrieval is not available yet.") from exc
    except AppError:
        raise
    except Exception as exc:
        logger.exception("Canonical retrieval failed for document %s.", document.document_id)
        raise AppError("INTERNAL_ERROR", "Evidence retrieval failed.") from exc

    chunks = project_chunks_to_document(canonical_chunks, document)
    if not chunks:
        answer = AnswerResponse(
            status="abstained",
            answer="I could not find enough support in the selected source to answer this question.",
            warnings=["No relevant evidence chunks were retrieved."],
            retry_count=0,
            latency_ms=0,
        )
    else:
        # The real chat endpoint never returns the graph's test-only stub response,
        # and acquires the process-wide LLM semaphore to serialize local Ollama calls.
        with acquire_llm_slot():
            from app.answer.model import check_llm_ready
            if not check_llm_ready():
                raise AppError("LLM_UNAVAILABLE", "The local Ollama model is unavailable.")
            from app.answer.graph import run_answer_graph
            answer = run_answer_graph(question=question, chunks=chunks)

    _persist_message(db, conversation_id, "assistant", answer.model_dump(mode="json"))
    return {
        "conversation_id": conversation_id,
        "document_id": document.document_id,
        "response": answer,
    }


def get_conversation_history(conversation_id: str, db: Session) -> dict[str, Any]:
    """Retrieve a conversation, its document context, and chronological messages."""
    clean_id = (conversation_id or "").strip()
    if not clean_id or len(clean_id) > 64:
        raise AppError("DOCUMENT_NOT_FOUND", "The requested conversation does not exist.")

    conversation = (
        db.query(Conversation)
        .filter(Conversation.conversation_id == clean_id)
        .first()
    )
    if conversation is None:
        raise AppError("DOCUMENT_NOT_FOUND", "The requested conversation does not exist.")

    document = (
        db.query(Document)
        .filter(Document.document_id == conversation.document_id)
        .first()
    )
    messages = (
        db.query(Message)
        .filter(Message.conversation_id == conversation.conversation_id)
        .order_by(Message.created_at.asc())
        .all()
    )

    return {
        "conversation_id": conversation.conversation_id,
        "document_id": conversation.document_id,
        "document_source_name": document.source_name if document else None,
        "document_title": document.title if document else None,
        "created_at": conversation.created_at.isoformat(),
        "messages": [
            {
                "message_id": msg.message_id,
                "role": msg.role,
                "content": dict(msg.content_json or {}),
                "created_at": msg.created_at.isoformat(),
            }
            for msg in messages
        ],
    }

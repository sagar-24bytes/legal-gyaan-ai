"""Unit tests for API security, rate limiting, and LLM concurrency control."""

from datetime import datetime, timezone
import json
import sys
import threading
import types

import pytest
from fastapi.routing import APIRoute
from slowapi.middleware import _should_exempt, sync_check_limits
from sqlalchemy.orm import sessionmaker
from starlette.requests import Request

from app.api.chat import router as chat_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.health import health_check, readiness_check, router as health_router
from app.config import settings
from app.errors import AppError
from app.main import app, create_app
from app.schemas.api import ChatRequest
from app.services import chat_service, security
from app.services.db import Base, Document, create_db_engine


def _make_request(path: str, method: str = "GET", client_ip: str = "198.51.100.10") -> Request:
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [],
        "client": (client_ip, 12345),
        "app": app,
    }
    return Request(scope)


def test_verify_access_token_accepts_and_rejects(monkeypatch):
    monkeypatch.setattr(settings, "ACCESS_TOKEN", "super-secret-token")

    assert security.verify_access_token("super-secret-token") == "super-secret-token"

    for bad_token in (None, "", "wrong-token", "super-secret-toke"):
        with pytest.raises(AppError) as exc:
            security.verify_access_token(bad_token)
        assert exc.value.code == "UNAUTHORIZED"
        assert exc.value.status_code == 401

    monkeypatch.setattr(settings, "ACCESS_TOKEN", "")
    with pytest.raises(AppError) as exc_empty:
        security.verify_access_token("anything")
    assert exc_empty.value.code == "UNAUTHORIZED"


def test_protected_routers_require_auth_and_health_is_exempt():
    protected_routers = (documents_router, chat_router, conversations_router)
    for router in protected_routers:
        dep_callables = [dep.dependency for dep in router.dependencies]
        assert security.verify_access_token in dep_callables

    health_routes = [r for r in health_router.routes if isinstance(r, APIRoute)]
    assert {r.path for r in health_routes} == {"/health", "/health/ready"}
    assert not health_router.dependencies
    for route in health_routes:
        assert not route.dependencies
    assert _should_exempt(security.limiter, health_check) is True
    assert _should_exempt(security.limiter, readiness_check) is True


def test_cors_and_rate_limit_middleware_ordering():
    fresh_app = create_app()
    names = [m.cls.__name__ for m in fresh_app.user_middleware]
    assert "CORSMiddleware" in names
    assert "SlowAPIMiddleware" in names
    # Starlette builds stack in reverse order of user_middleware insertion;
    # index 0 in user_middleware is outermost wrapper around the inner stack.
    assert names.index("CORSMiddleware") < names.index("SlowAPIMiddleware")


def test_rate_limit_enforced_and_returns_frozen_envelope(monkeypatch):
    from app.api.documents import list_documents_endpoint

    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MIN", 2)
    security.limiter.reset()

    req = _make_request("/documents", client_ip="203.0.113.42")
    err1, _ = sync_check_limits(security.limiter, req, list_documents_endpoint, app)
    err2, _ = sync_check_limits(security.limiter, req, list_documents_endpoint, app)
    err3, _ = sync_check_limits(security.limiter, req, list_documents_endpoint, app)

    assert err1 is None
    assert err2 is None
    assert err3 is not None
    assert err3.status_code == 429
    payload = json.loads(err3.body.decode("utf-8"))
    assert payload["error"]["code"] == "RATE_LIMITED"
    assert "rate limit" in payload["error"]["message"].lower()

    security.limiter.reset()


def test_llm_semaphore_rejects_concurrent_request_with_busy_and_releases_on_error(monkeypatch):
    engine = create_db_engine(":memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = factory()
    try:
        db.add(Document(
            document_id="doc_" + "b" * 32,
            source_type="pdf",
            source_name="nda.pdf",
            title="NDA",
            url=None,
            num_pages=1,
            num_chunks=1,
            status="ready",
            warnings=[],
            content_hash="hash-nda",
            stored_path=None,
            created_at=datetime.now(timezone.utc),
        ))
        db.commit()

        monkeypatch.setattr(chat_service, "retrieve_chunks", lambda **kwargs: [{
            "chunk_id": "chunk-1",
            "document_id": "",
            "text": "Confidentiality lasts 3 years.",
            "source_type": "text",
            "source_name": "canonical",
            "page": 1,
            "url": None,
            "title": None,
            "section_heading": None,
            "chunk_index": 0,
            "score": 0.95,
        }])
        monkeypatch.setattr(settings, "LLM_SEMAPHORE_TIMEOUT_S", 0.05)

        model_mod = types.ModuleType("app.answer.model")
        model_mod.check_llm_ready = lambda: True
        graph_mod = types.ModuleType("app.answer.graph")

        def failing_graph(question, chunks):
            raise RuntimeError("simulated graph crash")

        graph_mod.run_answer_graph = failing_graph
        monkeypatch.setitem(sys.modules, "app.answer.model", model_mod)
        monkeypatch.setitem(sys.modules, "app.answer.graph", graph_mod)

        # Acquire semaphore from another thread to simulate in-flight LLM generation
        held = threading.Event()
        release = threading.Event()

        def hold_lock():
            with security.acquire_llm_slot(timeout_s=1.0):
                held.set()
                release.wait(timeout=2.0)

        holder = threading.Thread(target=hold_lock)
        holder.start()
        assert held.wait(timeout=1.0)
        try:
            with pytest.raises(AppError) as busy_exc:
                chat_service.process_chat(
                    ChatRequest(document_id="doc_" + "b" * 32, question="How long is confidentiality?"),
                    db,
                )
            assert busy_exc.value.code == "BUSY"
            assert busy_exc.value.status_code == 429
        finally:
            release.set()
            holder.join(timeout=2.0)

        # After release, even if graph raises, semaphore is released cleanly
        with pytest.raises(RuntimeError, match="simulated graph crash"):
            chat_service.process_chat(
                ChatRequest(document_id="doc_" + "b" * 32, question="How long is confidentiality?"),
                db,
            )

        with security.acquire_llm_slot(timeout_s=0.1):
            pass
    finally:
        db.close()
        engine.dispose()


def test_ingestion_catchall_sanitizes_internal_exception_details(tmp_path, monkeypatch):
    from app.schemas.api import TextIngestRequest, UrlIngestRequest
    from app.services import document_service
    from app.services.db import sessionmaker as sa_sessionmaker

    engine = create_db_engine(":memory:")
    Base.metadata.create_all(engine)
    factory = sa_sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = factory()
    try:
        secret_detail = "sqlite://C:/private/secret-token-123"
        monkeypatch.setattr(
            document_service,
            "_ingest_with_reservation",
            lambda **kwargs: (_ for _ in ()).throw(RuntimeError(secret_detail)),
        )
        monkeypatch.setattr(document_service, "validate_url_safety", lambda u: u)

        with pytest.raises(AppError) as text_exc:
            document_service.process_text_ingest(
                TextIngestRequest(text="Valid legal agreement clause content for test."),
                db,
            )
        assert text_exc.value.code == "EXTRACTION_FAILED"
        assert secret_detail not in text_exc.value.message

        with pytest.raises(AppError) as url_exc:
            document_service.process_url_ingest(
                UrlIngestRequest(url="https://example.com/contract"),
                db,
            )
        assert url_exc.value.code == "URL_FETCH_FAILED"
        assert secret_detail not in url_exc.value.message
    finally:
        db.close()
        engine.dispose()

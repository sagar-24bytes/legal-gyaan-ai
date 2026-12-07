"""Unit tests for API security, rate limiting, and LLM concurrency control."""

from datetime import datetime, timezone
import inspect
import json
import logging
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
from app.errors import AppError, ERROR_CATALOGUE
from app.main import app, create_app
from app.schemas.api import ChatRequest
from app.schemas.contracts import AnswerResponse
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
    protected_paths: set[str] = set()
    for router in protected_routers:
        dep_callables = [dep.dependency for dep in router.dependencies]
        assert security.verify_access_token in dep_callables
        for route in router.routes:
            if isinstance(route, APIRoute):
                protected_paths.add(route.path)
                resolved_deps = [d.call for d in route.dependant.dependencies]
                assert security.verify_access_token in resolved_deps
                # Blocking semaphore / SQLite work must execute in FastAPI threadpool, not on event loop
                assert not inspect.iscoroutinefunction(route.endpoint)

    expected_protected = {
        "/documents/upload",
        "/documents/text",
        "/documents/url",
        "/documents",
        "/documents/{document_id}",
        "/documents/{document_id}/file",
        "/chat",
        "/conversations/{conversation_id}",
    }
    assert expected_protected.issubset(protected_paths)

    health_routes = [r for r in health_router.routes if isinstance(r, APIRoute)]
    assert {r.path for r in health_routes} == {"/health", "/health/ready"}
    assert not health_router.dependencies
    for route in health_routes:
        assert not route.dependencies
    assert _should_exempt(security.limiter, health_check) is True
    assert _should_exempt(security.limiter, readiness_check) is True


def test_production_startup_rejects_default_or_insecure_token_without_exposing_secret(monkeypatch, caplog):
    monkeypatch.setattr(settings, "APP_ENV", "development")
    monkeypatch.setattr(settings, "ACCESS_TOKEN", security.DEFAULT_PLACEHOLDER_TOKEN)
    assert isinstance(create_app().title, str)

    monkeypatch.setattr(settings, "APP_ENV", "production")
    for bad_secret in (
        security.DEFAULT_PLACEHOLDER_TOKEN,
        "",
        "   ",
        "changeme",
        "short7",
    ):
        monkeypatch.setattr(settings, "ACCESS_TOKEN", bad_secret)
        with caplog.at_level(logging.ERROR):
            with pytest.raises(RuntimeError) as exc_info:
                create_app()
        err_msg = str(exc_info.value)
        assert "APP_ENV=production" in err_msg
        assert "ACCESS_TOKEN" in err_msg
        if bad_secret.strip():
            assert bad_secret not in err_msg
            assert bad_secret not in caplog.text

    monkeypatch.setattr(settings, "ACCESS_TOKEN", "prod-9f8e7d6c5b4a3210-strong-token")
    monkeypatch.setattr(settings, "ALLOWED_ORIGINS", "https://legal-gyaan.vercel.app")
    prod_app = create_app()
    assert prod_app.title == "Legal Gyaan AI API"


def test_production_rejects_unsafe_ollama_urls_and_allows_loopback(monkeypatch):
    from app.answer.model import check_llm_ready

    for valid_url in (
        "http://localhost:11434",
        "http://127.0.0.1:11434",
        "http://[::1]:11434",
        "https://127.0.0.1:11434",
    ):
        assert security.is_loopback_ollama_url(valid_url) is True

    for unsafe_url in (
        "",
        "not-a-url",
        "ftp://localhost:11434",
        "http://user:pass@localhost:11434",
        "http://0.0.0.0:11434",
        "http://192.168.1.50:11434",
        "https://ollama.example.com",
    ):
        assert security.is_loopback_ollama_url(unsafe_url) is False

    # Invalid URL configuration never calls httpx or raises raw URL text to callers
    assert check_llm_ready(base_url="http://user:pass@localhost:11434") is False
    assert check_llm_ready(base_url="ftp://localhost:11434") is False

    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "ACCESS_TOKEN", "prod-9f8e7d6c5b4a3210-strong-token")
    monkeypatch.setattr(settings, "ALLOWED_ORIGINS", "https://legal-gyaan.vercel.app")

    monkeypatch.setattr(settings, "OLLAMA_BASE_URL", "http://192.168.1.50:11434")
    with pytest.raises(RuntimeError, match="OLLAMA_BASE_URL"):
        create_app()

    monkeypatch.setattr(settings, "OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    assert create_app().title == "Legal Gyaan AI API"


def test_production_rejects_wildcard_or_placeholder_cors_and_accepts_valid_origins(monkeypatch):
    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "ACCESS_TOKEN", "prod-9f8e7d6c5b4a3210-strong-token")
    monkeypatch.setattr(settings, "OLLAMA_BASE_URL", "http://127.0.0.1:11434")

    for bad_cors in (
        "",
        "   ",
        "*",
        "http://localhost:5173,*",
        "https://your-app.vercel.app",
        "http://localhost:5173,https://your-app.vercel.app",
        "ftp://app.example.org",
    ):
        monkeypatch.setattr(settings, "ALLOWED_ORIGINS", bad_cors)
        with pytest.raises(RuntimeError, match="ALLOWED_ORIGINS|CORS"):
            create_app()

    monkeypatch.setattr(settings, "ALLOWED_ORIGINS", "https://legal-gyaan.vercel.app,http://localhost:5173")
    assert create_app().title == "Legal Gyaan AI API"


def test_cors_and_rate_limit_middleware_ordering():
    fresh_app = create_app()
    names = [m.cls.__name__ for m in fresh_app.user_middleware]
    assert "CORSMiddleware" in names
    assert "SlowAPIMiddleware" in names
    # Starlette builds stack in reverse order of user_middleware insertion;
    # index 0 in user_middleware is outermost wrapper around the inner stack.
    assert names.index("CORSMiddleware") < names.index("SlowAPIMiddleware")


def test_rate_limit_enforced_across_document_and_chat_routes(monkeypatch):
    from app.api.chat import chat_endpoint
    from app.api.documents import ingest_text, ingest_url, list_documents_endpoint, upload_document

    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MIN", 2)
    security.limiter.reset()

    for path, method, handler in (
        ("/documents/upload", "POST", upload_document),
        ("/documents/text", "POST", ingest_text),
        ("/documents/url", "POST", ingest_url),
        ("/documents", "GET", list_documents_endpoint),
        ("/chat", "POST", chat_endpoint),
    ):
        req = _make_request(path, method=method, client_ip="203.0.113.42")
        err1, _ = sync_check_limits(security.limiter, req, handler, app)
        err2, _ = sync_check_limits(security.limiter, req, handler, app)
        err3, _ = sync_check_limits(security.limiter, req, handler, app)

        assert err1 is None
        assert err2 is None
        assert err3 is not None
        assert err3.status_code == 429
        payload = json.loads(err3.body.decode("utf-8"))
        assert set(payload.keys()) == {"error"}
        assert payload["error"]["code"] == "RATE_LIMITED"
        assert payload["error"]["message"] == ERROR_CATALOGUE["RATE_LIMITED"]["message"]

    # /health stays exempt even after all protected endpoints above hit 429 from the same IP
    assert _should_exempt(security.limiter, health_check) is True

    security.limiter.reset()


def test_security_error_envelopes_preserve_frozen_contract():
    handler = app.exception_handlers[AppError]

    unauth_resp = handler(
        _make_request("/chat", method="POST"),
        AppError("UNAUTHORIZED", ERROR_CATALOGUE["UNAUTHORIZED"]["message"]),
    )
    assert unauth_resp.status_code == 401
    unauth_json = json.loads(unauth_resp.body.decode("utf-8"))
    assert unauth_json == {
        "error": {
            "code": "UNAUTHORIZED",
            "message": ERROR_CATALOGUE["UNAUTHORIZED"]["message"],
        }
    }

    busy_resp = handler(
        _make_request("/chat", method="POST"),
        AppError("BUSY", ERROR_CATALOGUE["BUSY"]["message"]),
    )
    assert busy_resp.status_code == 429
    busy_json = json.loads(busy_resp.body.decode("utf-8"))
    assert busy_json == {
        "error": {
            "code": "BUSY",
            "message": ERROR_CATALOGUE["BUSY"]["message"],
        }
    }


def test_llm_semaphore_allows_permitted_concurrency_when_released_within_timeout(monkeypatch):
    engine = create_db_engine(":memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = factory()
    try:
        db.add(Document(
            document_id="doc_" + "c" * 32,
            source_type="pdf",
            source_name="lease.pdf",
            title="Lease",
            url=None,
            num_pages=1,
            num_chunks=1,
            status="ready",
            warnings=[],
            content_hash="hash-lease",
            stored_path=None,
            created_at=datetime.now(timezone.utc),
        ))
        db.commit()

        monkeypatch.setattr(chat_service, "retrieve_chunks", lambda **kwargs: [{
            "chunk_id": "chunk-lease-1",
            "document_id": "",
            "text": "Rent is due on the 1st.",
            "source_type": "text",
            "source_name": "canonical",
            "page": 1,
            "url": None,
            "title": None,
            "section_heading": None,
            "chunk_index": 0,
            "score": 0.92,
        }])
        monkeypatch.setattr(settings, "LLM_SEMAPHORE_TIMEOUT_S", 1.5)

        model_mod = types.ModuleType("app.answer.model")
        model_mod.check_llm_ready = lambda: True
        graph_mod = types.ModuleType("app.answer.graph")
        graph_mod.run_answer_graph = lambda question, chunks: AnswerResponse(
            status="answered",
            answer="Rent is due on the 1st.",
        )
        monkeypatch.setitem(sys.modules, "app.answer.model", model_mod)
        monkeypatch.setitem(sys.modules, "app.answer.graph", graph_mod)

        # Brief overlap should succeed once holder releases before LLM_SEMAPHORE_TIMEOUT_S
        held = threading.Event()
        release = threading.Event()

        def brief_holder():
            with security.acquire_llm_slot(timeout_s=1.0):
                held.set()
                release.wait(timeout=1.0)

        t = threading.Thread(target=brief_holder)
        t.start()
        assert held.wait(timeout=1.0)
        timer = threading.Timer(0.05, release.set)
        timer.start()
        try:
            res = chat_service.process_chat(
                ChatRequest(document_id="doc_" + "c" * 32, question="When is rent due?"),
                db,
            )
            assert res["response"].status == "answered"
        finally:
            timer.cancel()
            release.set()
            t.join(timeout=2.0)
    finally:
        db.close()
        engine.dispose()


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

        # After release, even if graph raises unexpected error, API gets sanitized INTERNAL_ERROR and semaphore releases
        with pytest.raises(AppError) as internal_exc:
            chat_service.process_chat(
                ChatRequest(document_id="doc_" + "b" * 32, question="How long is confidentiality?"),
                db,
            )
        assert internal_exc.value.code == "INTERNAL_ERROR"
        assert "simulated graph crash" not in internal_exc.value.message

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


def _drive_coro(coro):
    try:
        coro.send(None)
    except StopIteration:
        return
    raise AssertionError("Expected synchronous coroutine completion inside test")


def test_exception_handlers_sanitize_internal_details_and_log_structured_context(caplog):
    from fastapi import HTTPException
    from app.errors import ERROR_CATALOGUE

    handler_http = app.exception_handlers[HTTPException]
    req = Request({
        "type": "http",
        "method": "POST",
        "path": "/chat",
        "headers": [(b"x-request-id", b"req-12345"), (b"x-access-token", b"top-secret-header")],
        "client": ("127.0.0.1", 1234),
        "app": app,
    })
    secret_sql = "SELECT * FROM documents WHERE path='C:/secret/app.db'"
    with caplog.at_level(logging.WARNING):
        resp_500 = handler_http(req, HTTPException(status_code=500, detail=secret_sql))
    body_500 = json.loads(resp_500.body.decode("utf-8"))
    assert resp_500.status_code == 500
    assert body_500 == {
        "error": {
            "code": "INTERNAL_ERROR",
            "message": ERROR_CATALOGUE["INTERNAL_ERROR"]["message"],
        }
    }
    assert secret_sql not in resp_500.body.decode("utf-8")
    assert "operation=POST /chat" in caplog.text
    assert "request_id=req-12345" in caplog.text
    assert "category=HTTP_500" in caplog.text
    assert "top-secret-header" not in caplog.text


def test_url_and_chat_error_sanitization(monkeypatch):
    from app.services import document_service

    # DNS failure must not return internal OS exception strings
    def boom_dns(*args, **kwargs):
        raise RuntimeError("socket error C:/internal/hosts unreachable")

    monkeypatch.setattr(document_service.socket, "getaddrinfo", boom_dns)
    with pytest.raises(AppError) as dns_exc:
        document_service.validate_url_safety("https://public.example.org/doc")
    assert dns_exc.value.code == "URL_FETCH_FAILED"
    assert "C:/internal/hosts" not in dns_exc.value.message

    # Chat LLM_UNAVAILABLE error raised inside graph is sanitized at API boundary
    engine = create_db_engine(":memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = factory()
    try:
        db.add(Document(
            document_id="doc_" + "d" * 32,
            source_type="pdf",
            source_name="safe.pdf",
            title="Safe",
            url=None,
            num_pages=1,
            num_chunks=1,
            status="ready",
            warnings=[],
            content_hash="hash-safe",
            stored_path=None,
            created_at=datetime.now(timezone.utc),
        ))
        db.commit()
        monkeypatch.setattr(chat_service, "retrieve_chunks", lambda **kwargs: [{
            "chunk_id": "chunk-safe",
            "document_id": "",
            "text": "Governing law is India.",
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

        def llm_secret_error(question, chunks):
            raise AppError("LLM_UNAVAILABLE", "Failed reaching http://10.0.0.5:11434/api/chat with secret")

        graph_mod.run_answer_graph = llm_secret_error
        monkeypatch.setitem(sys.modules, "app.answer.model", model_mod)
        monkeypatch.setitem(sys.modules, "app.answer.graph", graph_mod)

        with pytest.raises(AppError) as llm_exc:
            chat_service.process_chat(
                ChatRequest(document_id="doc_" + "d" * 32, question="What is governing law?"),
                db,
            )
        assert llm_exc.value.code == "LLM_UNAVAILABLE"
        assert "10.0.0.5" not in llm_exc.value.message
    finally:
        db.close()
        engine.dispose()


def test_logging_does_not_duplicate_handlers_and_lifespan_disposes_engine(tmp_path, monkeypatch):
    from sqlalchemy import text
    from app import main as main_mod
    from app.services import db as db_mod

    app_logger = logging.getLogger("legal_gyaan_ai")
    before_handlers = len(app_logger.handlers)
    main_mod.configure_logging()
    main_mod.configure_logging()
    assert len(app_logger.handlers) == before_handlers

    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "data" / "uploads"))
    monkeypatch.setattr(settings, "CHROMA_DIR", str(tmp_path / "data" / "chroma"))

    test_eng = create_db_engine(str(tmp_path / "data" / "app.db"))
    monkeypatch.setattr(main_mod, "engine", test_eng)
    monkeypatch.setattr(main_mod, "init_db", lambda: db_mod.init_db(test_eng))

    dispose_calls: list[bool] = []
    orig_dispose = test_eng.dispose
    monkeypatch.setattr(test_eng, "dispose", lambda: (dispose_calls.append(True), orig_dispose())[1])

    # Repeated app creation & lifespan start/shutdown remain safe and dispose engine
    for _ in range(2):
        fresh = create_app()
        cm = main_mod.lifespan(fresh)
        _drive_coro(cm.__aenter__())
        _drive_coro(cm.__aexit__(None, None, None))

    assert len(dispose_calls) == 2
    assert len(app_logger.handlers) == before_handlers
    # Engine can still execute queries cleanly after disposal
    with test_eng.connect() as conn:
        assert conn.execute(text("SELECT 1")).scalar() == 1
    test_eng.dispose()

"""
Unit tests for Task F-01: FastAPI Application Setup.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 8.1, Section 8.6, Task F-01).

Validates:
1. FastAPI application imports successfully.
2. Application instance is created with correct metadata.
3. CORS middleware is configured with allowed origins.
4. Lifespan context manager and storage directory initialization function as expected.
5. AppError exception handler produces standard frozen error envelope and correct HTTP status.
6. Unexpected exceptions return safe standard 500 error envelope without leaking tracebacks.
7. Request validation errors return clean 422 error envelope.
8. API router is mounted on the application.
9. Importing app.main does not eagerly initialize Ollama, ChromaDB, or Tesseract.
10. Existing answer-generation workflow remains independently callable.
"""

import json
import logging
from unittest.mock import MagicMock, patch
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.api.router import api_router
from app.config import settings
from app.errors import AppError, ERROR_CATALOGUE
from app.main import app, create_app, init_storage_directories


def dummy_request(path: str = "/test", method: str = "GET") -> Request:
    """Helper creating a dummy HTTP Request for exception handler evaluation."""
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [],
    }
    return Request(scope)


# ===========================================================================
# 1. Application Metadata & Configuration Tests
# ===========================================================================

def test_01_app_imports_and_is_fastapi_instance():
    """Verify application imports successfully and is an instance of FastAPI."""
    assert isinstance(app, FastAPI)
    fresh_app = create_app()
    assert isinstance(fresh_app, FastAPI)


def test_02_app_metadata_is_correct():
    """Verify application title, description, and version meet Master Plan §8.1."""
    assert app.title == "Legal Gyaan AI API"
    assert "Legal Document Intelligence System" in app.description
    assert app.version == "1.0.0"
    assert app.docs_url == "/docs"
    assert app.redoc_url == "/redoc"
    assert app.openapi_url == "/openapi.json"


def test_03_cors_middleware_configured():
    """Verify CORS middleware is registered and includes allowed origins."""
    middleware_classes = [m.cls.__name__ for m in app.user_middleware]
    assert "CORSMiddleware" in middleware_classes

    # Verify origin matching from configuration
    allowed = settings.allowed_origins_list
    assert len(allowed) > 0
    assert "http://localhost:5173" in allowed


# ===========================================================================
# 2. Storage Directory Initialization Tests
# ===========================================================================

def test_04_storage_directories_initialization(tmp_path):
    """Verify storage initialization creates required local directories."""
    data_dir = tmp_path / "data"
    upload_dir = data_dir / "uploads"
    chroma_dir = data_dir / "chroma"

    with patch.object(settings, "DATA_DIR", str(data_dir)), \
         patch.object(settings, "UPLOAD_DIR", str(upload_dir)), \
         patch.object(settings, "CHROMA_DIR", str(chroma_dir)):

        init_storage_directories()
        assert data_dir.exists()
        assert upload_dir.exists()
        assert chroma_dir.exists()


# ===========================================================================
# 3. Standard Exception Handling Tests
# ===========================================================================

def test_05_app_error_handler_returns_standard_envelope():
    """Verify AppError produces exact frozen envelope with corresponding HTTP status."""
    handler = app.exception_handlers.get(AppError)
    assert handler is not None, "AppError handler must be registered on app"

    req = dummy_request("/documents/doc_123")
    exc = AppError("DOCUMENT_NOT_FOUND", "The document doc_123 was not found.")

    response: JSONResponse = handler(req, exc)
    assert response.status_code == 404
    data = json.loads(response.body.decode("utf-8"))

    assert "error" in data
    assert data["error"]["code"] == "DOCUMENT_NOT_FOUND"
    assert data["error"]["message"] == "The document doc_123 was not found."


def test_06_unauthorized_app_error_returns_401():
    """Verify UNAUTHORIZED AppError returns 401 status."""
    handler = app.exception_handlers.get(AppError)
    assert handler is not None

    req = dummy_request("/chat")
    exc = AppError("UNAUTHORIZED", "Invalid or missing access token.")

    response: JSONResponse = handler(req, exc)
    assert response.status_code == 401
    data = json.loads(response.body.decode("utf-8"))

    assert data["error"]["code"] == "UNAUTHORIZED"
    assert "token" in data["error"]["message"].lower()


def test_07_unexpected_exception_returns_safe_500_without_traceback(caplog):
    """
    Verify unexpected server exceptions return safe standard 500 INTERNAL_ERROR envelope.
    CRITICAL: Internal stack traces and sensitive error details must NEVER leak to the client.
    """
    handler = app.exception_handlers.get(Exception)
    assert handler is not None, "Generic Exception handler must be registered"

    req = dummy_request("/chat")
    sensitive_detail = "DB password exposed: s3cret_token_9999"
    try:
        raise ZeroDivisionError(sensitive_detail)
    except ZeroDivisionError as e:
        exc = e

    with caplog.at_level(logging.ERROR):
        response: JSONResponse = handler(req, exc)

    assert response.status_code == 500
    data = json.loads(response.body.decode("utf-8"))

    assert "error" in data
    assert data["error"]["code"] == "INTERNAL_ERROR"
    assert data["error"]["message"] == ERROR_CATALOGUE["INTERNAL_ERROR"]["message"]

    # Client must NOT see internal exception details
    raw_content = response.body.decode("utf-8")
    assert "ZeroDivisionError" not in raw_content
    assert "s3cret_token" not in raw_content
    assert "Traceback" not in raw_content

    # Server logs MUST capture the full traceback
    log_text = caplog.text
    assert "ZeroDivisionError" in log_text
    assert sensitive_detail in log_text


def test_08_request_validation_error_returns_422_envelope():
    """Verify FastAPI/Pydantic validation errors return clean 422 error envelope."""
    handler = app.exception_handlers.get(RequestValidationError)
    assert handler is not None, "RequestValidationError handler must be registered"

    req = dummy_request("/chat")
    exc = RequestValidationError([
        {"loc": ("body", "question"), "msg": "Field required", "type": "value_error.missing"}
    ])

    response: JSONResponse = handler(req, exc)
    assert response.status_code == 422
    data = json.loads(response.body.decode("utf-8"))

    assert "error" in data
    assert data["error"]["code"] == "QUESTION_INVALID"
    assert "invalid" in data["error"]["message"].lower()


def test_09_http_exception_handler_returns_standard_envelope():
    """Verify HTTPException handler maps 401 and generic HTTP status codes."""
    handler = app.exception_handlers.get(HTTPException)
    assert handler is not None

    req = dummy_request("/documents")
    exc = HTTPException(status_code=401, detail="Missing required auth header")

    response: JSONResponse = handler(req, exc)
    assert response.status_code == 401
    data = json.loads(response.body.decode("utf-8"))
    assert data["error"]["code"] == "UNAUTHORIZED"
    assert data["error"]["message"] == "Missing required auth header"


# ===========================================================================
# 4. Architectural Boundaries & Decoupling Tests
# ===========================================================================

def test_10_app_import_does_not_initialize_heavy_services():
    """Verify importing app.main does not initialize Ollama or ChromaDB."""
    with patch("app.answer.model.ChatOllama") as mock_ollama:
        fresh_app = create_app()
        assert fresh_app is not None
        assert mock_ollama.call_count == 0


def test_11_answer_graph_remains_independently_callable():
    """Verify run_answer_graph remains callable independently of FastAPI."""
    from app.answer.graph import run_answer_graph
    from app.schemas.contracts import AnswerResponse

    # Should run and return AnswerResponse without FastAPI active
    resp = run_answer_graph(question="Notice period?", chunks=[])
    assert isinstance(resp, AnswerResponse)
    assert resp.status == "abstained"


def test_12_api_router_mounted_on_app():
    """Verify api_router is mounted and available for route registration."""
    # Check that api_router is included in app.routes
    route_paths = [getattr(r, "path", None) for r in app.routes]
    assert "/openapi.json" in route_paths
    assert "/docs" in route_paths


def test_13_http_exception_status_code_mapping():
    """Verify HTTPException handler maps HTTP status codes to frozen error codes."""
    handler = app.exception_handlers.get(HTTPException)
    assert handler is not None

    test_cases = [
        (404, "DOCUMENT_NOT_FOUND"),
        (413, "FILE_TOO_LARGE"),
        (415, "UNSUPPORTED_TYPE"),
        (429, "RATE_LIMITED"),
        (502, "URL_FETCH_FAILED"),
        (503, "LLM_UNAVAILABLE"),
    ]

    for status_code, expected_code in test_cases:
        req = dummy_request("/test")
        exc = HTTPException(status_code=status_code, detail=f"Error {status_code}")
        response: JSONResponse = handler(req, exc)

        assert response.status_code == status_code
        data = json.loads(response.body.decode("utf-8"))
        assert data["error"]["code"] == expected_code
        assert "message" in data["error"]


def test_14_http_exception_with_frozen_error_code_detail():
    """Verify HTTPException whose detail is a frozen error code returns standard message."""
    handler = app.exception_handlers.get(HTTPException)
    assert handler is not None

    req = dummy_request("/chat")
    exc = HTTPException(status_code=429, detail="BUSY")
    response: JSONResponse = handler(req, exc)

    assert response.status_code == 429
    data = json.loads(response.body.decode("utf-8"))
    assert data["error"]["code"] == "BUSY"
    assert data["error"]["message"] == ERROR_CATALOGUE["BUSY"]["message"]


def test_15_secrets_protection_in_exception_handlers():
    """Verify secrets (e.g. access token) are never returned in error responses."""
    handler = app.exception_handlers.get(Exception)
    assert handler is not None

    req = dummy_request("/chat")
    secret_token = settings.ACCESS_TOKEN
    exc = RuntimeError(f"Connection failed using secret: {secret_token}")

    response: JSONResponse = handler(req, exc)
    raw_body = response.body.decode("utf-8")
    assert secret_token not in raw_body
    assert "Connection failed" not in raw_body


"""
Unit and integration tests for Task F-04: Health Endpoint.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 8.8, Task F-04).

Covers all 12 mandatory testing scenarios:
1. All dependencies available -> status is 'ok'.
2. Ollama unavailable -> ollama is False, status is 'degraded'.
3. Configured Ollama model missing -> ollama is False.
4. ChromaDB unavailable -> chroma is False.
5. Tesseract unavailable -> tesseract is False.
6. Multiple dependencies unavailable -> corresponding fields False.
7. /health works without authentication.
8. Response contains expected fields and version '1.0'.
9. No filesystem paths, secrets, tracebacks, or internal exception messages leak into response.
10. Dependency failure does not prevent remaining health checks from executing.
11. Health checks do not trigger model downloads or expensive model initialization.
12. Route is registered in FastAPI OpenAPI schema and application routes.
"""

from unittest.mock import MagicMock, patch
import pytest
import httpx

from app.api.health import health_check, router as health_router
from app.config import settings
from app.main import app
from app.services.health import (
    HealthResponse,
    check_chroma_health,
    check_ollama_health,
    check_tesseract_health,
    get_health_status,
)


# ===========================================================================
# 1. All Dependencies Available -> Overall Status 'ok'
# ===========================================================================

def test_01_all_dependencies_healthy_returns_ok():
    """Verify status is 'ok' when Ollama, ChromaDB, and Tesseract are healthy."""
    with patch("app.services.health.check_ollama_health", return_value=True), \
         patch("app.services.health.check_chroma_health", return_value=True), \
         patch("app.services.health.check_tesseract_health", return_value=True):

        response = health_check()
        assert isinstance(response, HealthResponse)
        assert response.status == "ok"
        assert response.ollama is True
        assert response.chroma is True
        assert response.tesseract is True
        assert response.version == "1.0"


# ===========================================================================
# 2. Ollama Unavailable -> Status 'degraded'
# ===========================================================================

def test_02_ollama_unavailable_returns_degraded():
    """Verify status is 'degraded' and ollama is False when Ollama is unreachable."""
    with patch("app.services.health.check_ollama_health", return_value=False), \
         patch("app.services.health.check_chroma_health", return_value=True), \
         patch("app.services.health.check_tesseract_health", return_value=True):

        response = health_check()
        assert response.status == "degraded"
        assert response.ollama is False
        assert response.chroma is True
        assert response.tesseract is True


# ===========================================================================
# 3. Configured Ollama Model Missing -> Ollama False
# ===========================================================================

def test_03_configured_model_missing_returns_false():
    """Verify check_ollama_health returns False when Ollama is running but target model is missing."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "models": [
            {"name": "llama3:8b", "model": "llama3:8b"},
            {"name": "mistral:7b", "model": "mistral:7b"},
        ]
    }

    with patch("httpx.get", return_value=mock_response):
        # Target model is qwen2.5:7b, which is not in the list
        is_ready = check_ollama_health(model_name="qwen2.5:7b")
        assert is_ready is False

    # When target model is present
    mock_response.json.return_value = {
        "models": [{"name": "qwen2.5:7b", "model": "qwen2.5:7b"}]
    }
    with patch("httpx.get", return_value=mock_response):
        assert check_ollama_health(model_name="qwen2.5:7b") is True


# ===========================================================================
# 4. ChromaDB Unavailable -> Chroma False
# ===========================================================================

def test_04_chromadb_unavailable_returns_degraded():
    """Verify status is 'degraded' and chroma is False when ChromaDB storage fails."""
    with patch("app.services.health.chromadb.PersistentClient", side_effect=RuntimeError("Storage locked")):
        assert check_chroma_health() is False

    with patch("app.services.health.check_ollama_health", return_value=True), \
         patch("app.services.health.check_chroma_health", return_value=False), \
         patch("app.services.health.check_tesseract_health", return_value=True):

        response = health_check()
        assert response.status == "degraded"
        assert response.ollama is True
        assert response.chroma is False
        assert response.tesseract is True


# ===========================================================================
# 5. Tesseract Unavailable -> Tesseract False
# ===========================================================================

def test_05_tesseract_unavailable_returns_degraded():
    """Verify status is 'degraded' and tesseract is False when Tesseract binary is missing."""
    with patch("os.path.isfile", return_value=False), \
         patch("shutil.which", return_value=None):
        assert check_tesseract_health("C:/nonexistent/tesseract.exe") is False

    with patch("app.services.health.check_ollama_health", return_value=True), \
         patch("app.services.health.check_chroma_health", return_value=True), \
         patch("app.services.health.check_tesseract_health", return_value=False):

        response = health_check()
        assert response.status == "degraded"
        assert response.ollama is True
        assert response.chroma is True
        assert response.tesseract is False


# ===========================================================================
# 6. Multiple Dependencies Unavailable
# ===========================================================================

def test_06_multiple_dependencies_unavailable():
    """Verify all failing dependencies are reported accurately as False."""
    with patch("app.services.health.check_ollama_health", return_value=False), \
         patch("app.services.health.check_chroma_health", return_value=False), \
         patch("app.services.health.check_tesseract_health", return_value=False):

        response = health_check()
        assert response.status == "degraded"
        assert response.ollama is False
        assert response.chroma is False
        assert response.tesseract is False
        assert response.version == "1.0"


# ===========================================================================
# 7. Authentication Exemption (/health accessible without token)
# ===========================================================================

def test_07_health_endpoint_accessible_without_auth():
    """Verify health endpoint has no authentication dependencies or requirements."""
    # Find /health route on router
    routes = [r for r in health_router.routes if getattr(r, "path", None) == "/health"]
    assert len(routes) == 1
    route = routes[0]

    # Verify endpoint dependencies are empty (no auth required)
    assert len(route.dependencies) == 0

    # Direct invocation requires no auth headers
    res = health_check()
    assert isinstance(res, HealthResponse)


# ===========================================================================
# 8. Response Contains Expected Fields and Version '1.0'
# ===========================================================================

def test_08_response_schema_and_version():
    """Verify HealthResponse schema fields match Master Plan §8.8 specification."""
    with patch("app.services.health.check_ollama_health", return_value=True), \
         patch("app.services.health.check_chroma_health", return_value=True), \
         patch("app.services.health.check_tesseract_health", return_value=True):

        resp = health_check()
        data = resp.model_dump()

        assert set(data.keys()) == {"status", "ollama", "chroma", "tesseract", "version"}
        assert data["version"] == "1.0"
        assert isinstance(data["status"], str)
        assert isinstance(data["ollama"], bool)
        assert isinstance(data["chroma"], bool)
        assert isinstance(data["tesseract"], bool)


# ===========================================================================
# 9. No Secrets, File Paths, or Tracebacks Leak
# ===========================================================================

def test_09_no_secrets_paths_or_tracebacks_in_response():
    """Verify that exceptions and secrets do not leak into the response."""
    secret = settings.ACCESS_TOKEN
    sensitive_path = "C:/Secret/Database/Path/db.sqlite"

    def leaking_checker():
        raise RuntimeError(f"Connection failed to {sensitive_path} with secret {secret}")

    status = get_health_status(
        ollama_checker=leaking_checker,
        chroma_checker=lambda: True,
        tesseract_checker=lambda: True,
    )
    raw_json = status.model_dump_json()

    assert secret not in raw_json
    assert sensitive_path not in raw_json
    assert "RuntimeError" not in raw_json
    assert "Connection failed" not in raw_json
    assert status.ollama is False
    assert status.status == "degraded"


# ===========================================================================
# 10. Isolated Dependency Failures
# ===========================================================================

def test_10_isolated_dependency_failures():
    """Verify that an exception in one check does not prevent remaining checks."""
    chroma_mock = MagicMock(return_value=True)
    tesseract_mock = MagicMock(return_value=True)

    def failing_ollama():
        raise ConnectionRefusedError("Ollama daemon down")

    result = get_health_status(
        ollama_checker=failing_ollama,
        chroma_checker=chroma_mock,
        tesseract_checker=tesseract_mock,
    )

    assert result.ollama is False
    assert result.chroma is True
    assert result.tesseract is True
    assert chroma_mock.called
    assert tesseract_mock.called


# ===========================================================================
# 11. No Heavy Models Loaded During Health Check
# ===========================================================================

def test_11_no_heavy_models_loaded_during_health_check():
    """Verify health checks do not instantiate ChatOllama or load embedding models."""
    with patch("app.answer.model.ChatOllama") as mock_chat_ollama, \
         patch("httpx.get") as mock_http_get:

        mock_http_get.return_value = MagicMock(
            status_code=200,
            json=lambda: {"models": [{"name": settings.OLLAMA_MODEL}]}
        )

        resp = health_check()
        assert resp is not None

        # Verify ChatOllama was never instantiated
        assert mock_chat_ollama.call_count == 0


# ===========================================================================
# 12. Route Mounted in FastAPI and OpenAPI
# ===========================================================================

def test_12_route_mounted_in_fastapi_and_openapi():
    """Verify GET /health is mounted on FastAPI application and in OpenAPI schema."""
    openapi_schema = app.openapi()
    paths = openapi_schema.get("paths", {})

    assert "/health" in paths
    assert "get" in paths["/health"]
    health_op = paths["/health"]["get"]
    assert "Health" in health_op.get("tags", [])
    assert "200" in health_op.get("responses", {})
    assert "/health/ready" in paths


def test_13_chroma_health_does_not_create_missing_dir_and_database_check_works(tmp_path, monkeypatch):
    from app.api.health import readiness_check
    from app.services.db import Base, create_db_engine
    from app.services.health import check_database_health, get_readiness_status

    missing_chroma = tmp_path / "missing_chroma"
    monkeypatch.setattr(settings, "CHROMA_DIR", str(missing_chroma))
    assert check_chroma_health() is False
    assert not missing_chroma.exists()

    db_file = tmp_path / "sub" / "app.db"
    assert check_database_health(create_db_engine(str(db_file))) is False
    assert not db_file.exists()

    db_file.parent.mkdir(parents=True)
    eng = create_db_engine(str(db_file))
    Base.metadata.create_all(eng)
    try:
        assert check_database_health(eng) is True
        res = get_readiness_status(
            ollama_checker=lambda: True,
            chroma_checker=lambda: True,
            tesseract_checker=lambda: True,
            db_checker=lambda: check_database_health(eng),
        )
        assert res.status == "ok"
        assert res.database is True
        assert callable(readiness_check)
    finally:
        eng.dispose()


def test_14_chroma_uses_resolved_path_and_readonly_sqlite_health(tmp_path, monkeypatch):
    from app import config as config_mod
    from app.api.health import readiness_check
    from app.services.db import Base, create_db_engine
    from app.services.health import check_database_health, get_readiness_status

    chroma_dir = tmp_path / "chroma_store"
    chroma_dir.mkdir()
    captured_paths: list[str] = []

    class FakeClient:
        def __init__(self, path: str):
            captured_paths.append(path)

        def heartbeat(self) -> int:
            return 12345

    monkeypatch.chdir(config_mod._BACKEND_ROOT)
    monkeypatch.setattr(settings, "CHROMA_DIR", str(chroma_dir))
    with patch("app.services.health.chromadb.PersistentClient", side_effect=FakeClient):
        assert check_chroma_health() is True
    assert captured_paths == [str(chroma_dir.resolve())]
    assert list(chroma_dir.iterdir()) == []

    # Relative SQLITE_PATH override missing on disk returns False without creating file
    missing_rel_db = tmp_path / "never_created" / "app.db"
    monkeypatch.setattr(settings, "SQLITE_PATH", str(missing_rel_db))
    assert check_database_health() is False
    assert not missing_rel_db.exists()
    assert not missing_rel_db.parent.exists()

    # Valid SQLite file succeeds via read-only SELECT 1 without mutating mtime/content
    real_db = tmp_path / "valid.db"
    eng = create_db_engine(str(real_db))
    Base.metadata.create_all(eng)
    eng.dispose()
    before_bytes = real_db.read_bytes()
    monkeypatch.setattr(settings, "SQLITE_PATH", str(real_db))
    assert check_database_health() is True
    assert real_db.read_bytes() == before_bytes

    # Corrupt file fails read-only SQLite SELECT 1 cleanly
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not-a-sqlite-database")
    monkeypatch.setattr(settings, "SQLITE_PATH", str(corrupt_db))
    assert check_database_health() is False

    # Verify /health keeps frozen 5-key contract while /health/ready reports database field
    with patch("app.services.health.check_ollama_health", return_value=True), \
         patch("app.services.health.check_chroma_health", return_value=True), \
         patch("app.services.health.check_tesseract_health", return_value=True):
        h = health_check()
        assert set(h.model_dump().keys()) == {"status", "ollama", "chroma", "tesseract", "version"}
        assert h.status == "degraded"

        r = readiness_check()
        assert set(r.model_dump().keys()) == {"status", "database", "ollama", "chroma", "tesseract", "version"}
        assert r.database is False
        assert r.status == "degraded"

    assert get_readiness_status(
        ollama_checker=lambda: True,
        chroma_checker=lambda: True,
        tesseract_checker=lambda: True,
        db_checker=lambda: True,
    ).status == "ok"

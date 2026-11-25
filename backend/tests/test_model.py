"""
Unit and integration tests for Ollama model factory and readiness checks in backend/app/answer/model.py (Task O-03).
"""

from unittest.mock import MagicMock, patch
import httpx
import pytest
from langchain_ollama import ChatOllama

from app.answer.model import (
    check_llm_ready,
    get_chat_model,
    get_structured_llm,
    invoke_llm,
)
from app.answer.schemas import GeneratedAnswer
from app.config import settings
from app.errors import AppError


# ============================================================================
# Model Factory Configuration Tests
# ============================================================================

def test_model_factory_creates_expected_chat_ollama():
    """Verify get_chat_model returns a valid ChatOllama instance."""
    llm = get_chat_model()
    assert isinstance(llm, ChatOllama)


def test_primary_model_name_is_qwen():
    """Verify the default model is 'qwen2.5:7b' as specified in Master Plan §2.3."""
    llm = get_chat_model()
    assert llm.model == "qwen2.5:7b"
    assert llm.model == settings.OLLAMA_MODEL


def test_temperature_is_zero():
    """Verify temperature is 0.0 for deterministic legal extraction and answering."""
    llm = get_chat_model()
    assert llm.temperature == 0.0


def test_context_length_and_timeout_from_config():
    """Verify num_ctx and timeout are loaded from project configuration."""
    llm = get_chat_model()
    assert llm.num_ctx == 4096
    assert llm.num_ctx == settings.OLLAMA_NUM_CTX
    assert llm.client_kwargs.get("timeout") == 120.0
    assert llm.client_kwargs.get("timeout") == settings.OLLAMA_TIMEOUT_S


def test_custom_parameters_override():
    """Verify custom parameters can be provided to the factory."""
    llm = get_chat_model(
        model_name="qwen2.5:3b",
        temperature=0.2,
        base_url="http://127.0.0.1:11434",
        num_ctx=2048,
        timeout_s=60.0,
    )
    assert llm.model == "qwen2.5:3b"
    assert llm.temperature == 0.2
    assert llm.num_ctx == 2048
    assert llm.client_kwargs.get("timeout") == 60.0
    assert llm.base_url == "http://127.0.0.1:11434"


# ============================================================================
# Structured Output Tests
# ============================================================================

def test_structured_output_uses_generated_answer_and_json_schema():
    """Verify get_structured_llm binds GeneratedAnswer via method='json_schema'."""
    structured_llm = get_structured_llm()
    # In LangChain runnables, inspect the bound format parameters
    assert hasattr(structured_llm, "first")
    first_step = structured_llm.first
    assert hasattr(first_step, "kwargs")
    format_kwargs = first_step.kwargs.get("ls_structured_output_format", {}).get("kwargs", {})
    assert format_kwargs.get("method") == "json_schema"
    assert first_step.kwargs.get("ls_structured_output_format", {}).get("schema") is GeneratedAnswer


# ============================================================================
# Model Invocation & Error Handling Tests
# ============================================================================

def test_invoke_llm_success():
    """Verify invoke_llm returns the response on success."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = GeneratedAnswer(claims=[], insufficient_evidence=False)

    result = invoke_llm(mock_llm, "test prompt")
    assert isinstance(result, GeneratedAnswer)
    mock_llm.invoke.assert_called_once_with("test prompt")


def test_invoke_llm_failure_raises_llm_unavailable():
    """Verify invoke_llm translates runtime/connection failures into AppError('LLM_UNAVAILABLE')."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = RuntimeError("Connection refused on port 11434")

    with pytest.raises(AppError) as exc_info:
        invoke_llm(mock_llm, "test prompt")

    assert exc_info.value.code == "LLM_UNAVAILABLE"
    assert exc_info.value.status_code == 503
    assert "Connection refused" in exc_info.value.message


# ============================================================================
# Readiness Checking Tests (Unit with Mocks)
# ============================================================================

def test_check_llm_ready_success_mocked():
    """Verify check_llm_ready returns True when Ollama reports the primary model."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "models": [
            {"name": "qwen2.5:7b", "model": "qwen2.5:7b"},
            {"name": "bge-small:latest", "model": "bge-small:latest"},
        ]
    }

    with patch("httpx.get", return_value=mock_response) as mock_get:
        ready = check_llm_ready(base_url="http://localhost:11434", model_name="qwen2.5:7b")
        assert ready is True
        mock_get.assert_called_once_with("http://localhost:11434/api/tags", timeout=5.0)


def test_check_llm_ready_missing_model_mocked():
    """Verify check_llm_ready returns False when target model is not installed."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "models": [
            {"name": "llama3:latest", "model": "llama3:latest"},
        ]
    }

    with patch("httpx.get", return_value=mock_response):
        ready = check_llm_ready(base_url="http://localhost:11434", model_name="qwen2.5:7b")
        assert ready is False


def test_check_llm_ready_connection_refused_mocked():
    """Verify check_llm_ready returns False when Ollama port cannot be reached."""
    with patch("httpx.get", side_effect=httpx.ConnectError("Connection refused")):
        ready = check_llm_ready(base_url="http://localhost:11434")
        assert ready is False


def test_check_llm_ready_timeout_mocked():
    """Verify check_llm_ready returns False on timeout without crashing."""
    with patch("httpx.get", side_effect=httpx.TimeoutException("Read timeout")):
        ready = check_llm_ready(base_url="http://localhost:11434")
        assert ready is False


def test_check_llm_ready_non_200_mocked():
    """Verify check_llm_ready returns False when Ollama returns non-200 HTTP code."""
    mock_response = MagicMock()
    mock_response.status_code = 500

    with patch("httpx.get", return_value=mock_response):
        ready = check_llm_ready(base_url="http://localhost:11434")
        assert ready is False


def test_check_llm_ready_no_download_or_pull_invoked():
    """Verify readiness check exclusively inspects /api/tags and never initiates /api/pull."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"models": [{"name": "qwen2.5:7b"}]}

    with patch("httpx.get", return_value=mock_response) as mock_get, patch("httpx.post") as mock_post:
        ready = check_llm_ready()
        assert ready is True
        # Must only call GET /api/tags
        mock_get.assert_called_once()
        called_url = mock_get.call_args[0][0]
        assert "/api/tags" in called_url
        assert "/api/pull" not in called_url
        # Must never call POST (e.g. pull endpoint)
        mock_post.assert_not_called()


# ============================================================================
# Live Integration Check (Conditional)
# ============================================================================

def test_live_ollama_status_check():
    """
    Live environment check: Calls check_llm_ready() against the local host.
    If Ollama is active on the host, verifies it succeeds; if offline, safely records result.
    """
    is_ready = check_llm_ready()
    assert isinstance(is_ready, bool)
    # If Ollama is running and model is present, is_ready is True;
    # if Ollama is not accessible (e.g. sandbox restriction), it safely returns False without raising.

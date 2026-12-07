"""
Local Ollama Model Factory and Readiness Check for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 2.3, Section 7.1).

Owned by Ojasvi.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Type
import urllib.parse

# Ensure 'backend' directory is in sys.path
_backend_dir = str(Path(__file__).resolve().parent.parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

import httpx
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from app.answer.schemas import GeneratedAnswer, SupportDecision, SufficiencyDecision
from app.config import settings
from app.errors import AppError

logger = logging.getLogger(__name__)


def get_chat_model(
    model_name: str | None = None,
    temperature: float = 0.0,
    base_url: str | None = None,
    num_ctx: int | None = None,
    timeout_s: float | None = None,
) -> ChatOllama:
    """
    Construct and return a ChatOllama instance configured with project settings.

    In accordance with Master Plan §2.3 and §7.1:
    - Primary model: qwen2.5:7b
    - Temperature: 0.0 (strictly deterministic)
    - num_ctx: OLLAMA_NUM_CTX (4096)
    - base_url: OLLAMA_BASE_URL (http://localhost:11434)
    - client_kwargs: {"timeout": OLLAMA_TIMEOUT_S} (120.0s)
    """
    model = model_name or settings.OLLAMA_MODEL
    url = base_url or settings.OLLAMA_BASE_URL
    ctx = num_ctx if num_ctx is not None else settings.OLLAMA_NUM_CTX
    timeout = timeout_s if timeout_s is not None else settings.OLLAMA_TIMEOUT_S

    return ChatOllama(
        model=model,
        temperature=temperature,
        num_ctx=ctx,
        base_url=url,
        client_kwargs={"timeout": timeout},
    )


def get_structured_llm(
    schema: Type[BaseModel] = GeneratedAnswer,
    model_name: str | None = None,
    temperature: float = 0.0,
) -> Runnable:
    """
    Construct a ChatOllama model with structured output adhering to a Pydantic schema.

    In accordance with Master Plan §7.1:
    - Uses with_structured_output(schema, method="json_schema").
    - Defaults to the approved GeneratedAnswer schema.
    """
    llm = get_chat_model(model_name=model_name, temperature=temperature)
    return llm.with_structured_output(schema, method="json_schema")


def get_support_llm(
    model_name: str | None = None,
    temperature: float = 0.0,
) -> Runnable:
    """
    Construct a ChatOllama model with structured output adhering to the SupportDecision schema.
    In accordance with Master Plan §7.5.B and Task O-06.
    """
    return get_structured_llm(schema=SupportDecision, model_name=model_name, temperature=temperature)


def get_sufficiency_llm(
    model_name: str | None = None,
    temperature: float = 0.0,
) -> Runnable:
    """
    Construct a ChatOllama model with structured output adhering to the SufficiencyDecision schema.
    In accordance with Master Plan §7.6.2 and Task O-07.
    """
    return get_structured_llm(schema=SufficiencyDecision, model_name=model_name, temperature=temperature)


def check_llm_ready(
    base_url: str | None = None,
    model_name: str | None = None,
    timeout_s: float = 5.0,
) -> bool:
    """
    Verify whether the local Ollama service is reachable and the primary model is available.

    Requirements (Master Plan §5.8, Task O-03):
    - Connects only to local base_url (default: http://localhost:11434).
    - Checks GET /api/tags for installed local models.
    - Confirms model_name (default: qwen2.5:7b) is present.
    - Does NOT automatically pull or download models.
    - Returns False safely on timeout, connection refusal, or missing model.
    - Returns True only when both the service and target model are ready.
    """
    url = (base_url or settings.OLLAMA_BASE_URL).strip().rstrip("/")
    target_model = (model_name or settings.OLLAMA_MODEL).strip().lower()

    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        logger.warning("Ollama readiness check rejected malformed base URL configuration.")
        return False

    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        logger.warning("Ollama readiness check rejected invalid base URL configuration.")
        return False

    try:
        # Query local Ollama tag API
        response = httpx.get(f"{url}/api/tags", timeout=timeout_s)
        if response.status_code != 200:
            logger.warning(
                "Ollama service at %s returned status %d", url, response.status_code
            )
            return False

        data = response.json()
        models = data.get("models", [])
        if not isinstance(models, list):
            return False

        # Match exact name or name with/without tag
        for m in models:
            m_name = (m.get("name") or "").strip().lower()
            m_model = (m.get("model") or "").strip().lower()
            if (
                m_name == target_model
                or m_model == target_model
                or m_name.startswith(f"{target_model}:")
                or target_model.startswith(f"{m_name}:")
            ):
                return True

        logger.warning(
            "Ollama service reachable at %s, but target model '%s' was not found in installed models.",
            url,
            target_model,
        )
        return False

    except (httpx.RequestError, httpx.TimeoutException, Exception) as exc:
        logger.warning("Ollama readiness check failed at %s: %s", url, exc)
        return False


def invoke_llm(llm: Any, prompt: Any) -> Any:
    """
    Invoke an LLM or structured pipeline with error handling.

    In accordance with Master Plan §5.9 and Task O-03:
    Catches connection, timeout, or runtime failures and raises:
    AppError('LLM_UNAVAILABLE', ...)
    """
    try:
        return llm.invoke(prompt)
    except Exception as exc:
        raise AppError(
            code="LLM_UNAVAILABLE",
            message=f"Local LLM service failed: {str(exc)}",
        ) from exc

"""
API Security, Rate Limiting, and LLM Concurrency Control for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 8.6, Section 8.7).

Owned by Ojasvi.

Provides:
- Shared X-Access-Token authentication using constant-time comparison.
- Global IP-based slowapi rate limiting backed by RATE_LIMIT_PER_MIN.
- Process-wide threading.Semaphore(1) guard for local Ollama LLM execution.
"""

from contextlib import contextmanager
import logging
import secrets
import threading
from typing import Iterator

from fastapi import Header, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import settings
from app.errors import AppError, get_default_message, make_error_envelope

logger = logging.getLogger("legal_gyaan_ai.security")


def verify_access_token(
    x_access_token: str | None = Header(default=None, alias="X-Access-Token"),
) -> str:
    """Validate the X-Access-Token header using constant-time comparison."""
    expected_token = settings.ACCESS_TOKEN
    if (
        not expected_token
        or not x_access_token
        or not secrets.compare_digest(x_access_token, expected_token)
    ):
        raise AppError("UNAUTHORIZED", get_default_message("UNAUTHORIZED"))
    return x_access_token


def rate_limit_rule() -> str:
    """Return dynamic per-minute rate-limit policy from application settings."""
    per_min = max(1, int(settings.RATE_LIMIT_PER_MIN))
    return f"{per_min}/minute"


limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[rate_limit_rule],
    headers_enabled=False,
)


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Return the frozen 429 RATE_LIMITED error envelope synchronously for slowapi."""
    logger.warning(
        "Rate limit exceeded on path '%s' (detail=%s)",
        request.url.path,
        getattr(exc, "detail", ""),
    )
    return JSONResponse(
        status_code=429,
        content=make_error_envelope(
            code="RATE_LIMITED",
            message=get_default_message("RATE_LIMITED"),
        ),
    )


# Process-wide lock ensuring at most one local Ollama inference executes at a time.
llm_semaphore = threading.Semaphore(1)


@contextmanager
def acquire_llm_slot(timeout_s: float | None = None) -> Iterator[None]:
    """Acquire the process-wide LLM execution semaphore or raise 429 BUSY on timeout."""
    wait_timeout = settings.LLM_SEMAPHORE_TIMEOUT_S if timeout_s is None else timeout_s
    acquired = llm_semaphore.acquire(timeout=max(0.0, float(wait_timeout)))
    if not acquired:
        raise AppError("BUSY", get_default_message("BUSY"))
    try:
        yield
    finally:
        llm_semaphore.release()

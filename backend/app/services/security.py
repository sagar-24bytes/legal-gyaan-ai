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
import ipaddress
import logging
import secrets
import threading
from typing import Any, Iterator
import urllib.parse

from fastapi import Header, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import settings
from app.errors import AppError, get_default_message, make_error_envelope

logger = logging.getLogger("legal_gyaan_ai.security")

DEFAULT_PLACEHOLDER_TOKEN = "replace-with-a-long-random-value"
INSECURE_PLACEHOLDER_TOKENS = frozenset({
    DEFAULT_PLACEHOLDER_TOKEN,
    "changeme",
    "replace-me",
    "your-token-here",
    "secret",
    "default",
    "password",
    "insecure",
})

PLACEHOLDER_CORS_TOKENS = (
    "your-app.vercel.app",
    "example.com",
    "placeholder",
    "replace-with",
)


def is_loopback_ollama_url(raw_url: str) -> bool:
    """Return True only when raw_url is a valid HTTP(S) loopback URL without embedded credentials."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return False
    try:
        parsed = urllib.parse.urlparse(raw_url.strip())
    except ValueError:
        return False

    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    hostname = parsed.hostname
    if not hostname:
        return False

    host_lower = hostname.lower()
    if host_lower == "localhost":
        return True
    try:
        return ipaddress.ip_address(host_lower).is_loopback
    except ValueError:
        return False


def validate_cors_origins_for_production(origins: list[str]) -> None:
    """Reject empty, wildcard, malformed, or placeholder CORS origins in production."""
    if not origins:
        logger.error("Startup aborted: ALLOWED_ORIGINS must not be empty in APP_ENV=production.")
        raise RuntimeError("Invalid configuration for APP_ENV=production: ALLOWED_ORIGINS is empty.")

    for origin in origins:
        cleaned = origin.strip()
        lowered = cleaned.lower()
        if "*" in cleaned or lowered == "null":
            logger.error("Startup aborted: wildcard or null CORS origin rejected in APP_ENV=production.")
            raise RuntimeError(
                "Invalid configuration for APP_ENV=production: wildcard CORS origins are not allowed."
            )
        if any(marker in lowered for marker in PLACEHOLDER_CORS_TOKENS):
            logger.error("Startup aborted: placeholder CORS origin rejected in APP_ENV=production.")
            raise RuntimeError(
                "Invalid configuration for APP_ENV=production: placeholder CORS origins are not allowed."
            )
        try:
            parsed = urllib.parse.urlparse(cleaned)
        except ValueError as exc:
            logger.error("Startup aborted: malformed CORS origin in APP_ENV=production.")
            raise RuntimeError(
                "Invalid configuration for APP_ENV=production: invalid CORS origin format."
            ) from exc
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
            logger.error("Startup aborted: non-HTTP(S) CORS origin rejected in APP_ENV=production.")
            raise RuntimeError(
                "Invalid configuration for APP_ENV=production: CORS origins must be clean http(s) origins."
            )


def validate_production_security(config: Any | None = None) -> None:
    """Fail closed at startup if APP_ENV=production uses insecure token, Ollama URL, or CORS config."""
    cfg = config or settings
    app_env = str(getattr(cfg, "APP_ENV", "development") or "").strip().lower()
    if app_env != "production":
        return

    token = getattr(cfg, "ACCESS_TOKEN", None)
    token_str = token.strip() if isinstance(token, str) else ""
    if (
        not token_str
        or token_str.lower() in INSECURE_PLACEHOLDER_TOKENS
        or len(token_str) < 8
    ):
        logger.error(
            "Startup aborted: insecure or missing ACCESS_TOKEN while APP_ENV=production."
        )
        raise RuntimeError(
            "Invalid configuration for APP_ENV=production: ACCESS_TOKEN must be set to a non-default secret."
        )

    ollama_url = getattr(cfg, "OLLAMA_BASE_URL", "")
    if not is_loopback_ollama_url(ollama_url):
        logger.error(
            "Startup aborted: non-loopback OLLAMA_BASE_URL rejected while APP_ENV=production."
        )
        raise RuntimeError(
            "Invalid configuration for APP_ENV=production: OLLAMA_BASE_URL must target a local loopback address."
        )

    origins = getattr(cfg, "allowed_origins_list", None)
    if origins is None:
        raw_origins = str(getattr(cfg, "ALLOWED_ORIGINS", "") or "")
        origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    validate_cors_origins_for_production(list(origins))


def verify_access_token(
    x_access_token: str | None = Header(default=None, alias="X-Access-Token"),
) -> str:
    """Validate the X-Access-Token header using constant-time comparison."""
    expected_token = settings.ACCESS_TOKEN
    if (
        not expected_token
        or not expected_token.strip()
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

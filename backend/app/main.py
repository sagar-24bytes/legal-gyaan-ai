"""
FastAPI Application Entry Point for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 8.1, Section 8.6, Section 8.8).

Owned by Ojasvi.

Connects:
React frontend -> FastAPI -> Sagar's RAG functions -> Ojasvi's answer graph -> AnswerResponse

FastAPI serves as a thin integration layer.
It manages document metadata, conversation state, request validation, and returns structured responses.
It does NOT duplicate RAG or LLM logic and avoids eager initialization of AI models or vector stores.
"""

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

# Ensure 'backend' directory is in sys.path
_backend_dir = str(Path(__file__).resolve().parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.api.router import api_router
from app.config import settings
from app.errors import AppError, FROZEN_ERROR_CODES, get_default_message, make_error_envelope
from app.services.db import engine, init_db
from app.services.security import (
    limiter,
    rate_limit_exceeded_handler,
    validate_production_security,
)

logger = logging.getLogger("legal_gyaan_ai")


def init_storage_directories() -> None:
    """Ensure local directories exist."""
    settings.resolved_data_dir.mkdir(parents=True, exist_ok=True)
    settings.resolved_upload_dir.mkdir(parents=True, exist_ok=True)
    settings.resolved_chroma_dir.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan context manager for startup and shutdown events.
    Ensures local storage directories exist without eager initialization of heavy models.
    """
    # 1. Startup: configure logging if unconfigured, ensure local directories & database
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    logger.info("Initializing Legal Gyaan AI application...")
    validate_production_security()
    init_storage_directories()
    init_db()
    logger.info("Local storage directories verified at '%s'", settings.resolved_data_dir)

    yield

    # 2. Shutdown: clean up shared resources
    logger.info("Shutting down Legal Gyaan AI application...")
    engine.dispose()


def create_app() -> FastAPI:
    """
    Application factory for Legal Gyaan AI.
    Configures metadata, CORS, standard exception handlers, and API routers.
    """
    validate_production_security()

    application = FastAPI(
        title="Legal Gyaan AI API",
        description=(
            "Multimodal, Evidence-Grounded Legal Document Intelligence System API. "
            "Understands contracts, NDAs, and legal clauses with verbatim source citations."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    application.state.limiter = limiter

    # -------------------------------------------------------------------------
    # 1. Rate Limiting & CORS Middleware (Master Plan §8.6)
    # CORSMiddleware is added last so it wraps SlowAPIMiddleware as outermost.
    # -------------------------------------------------------------------------
    application.add_middleware(SlowAPIMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -------------------------------------------------------------------------
    # 2. Standard Exception Handlers (Master Plan §5.9, §8.6)
    # -------------------------------------------------------------------------
    application.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
    @application.exception_handler(AppError)
    def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        """Handler for known application domain errors returning frozen envelope."""
        logger.warning(
            "Application error [%s]: %s (path=%s)",
            exc.code,
            exc.message,
            request.url.path,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_dict(),
        )

    @application.exception_handler(RequestValidationError)
    def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Handler for request validation errors returning frozen error envelope."""
        logger.warning(
            "Request validation error on path '%s': %s",
            request.url.path,
            exc,
        )
        # Determine appropriate error code based on validation context
        err_str = str(exc).lower()
        if "question" in err_str:
            code = "QUESTION_INVALID"
        elif "url" in err_str:
            code = "URL_INVALID"
        else:
            code = "EMPTY_CONTENT"

        return JSONResponse(
            status_code=422,
            content=make_error_envelope(
                code=code,
                message="Invalid request payload. Please verify required fields and format.",
            ),
        )

    @application.exception_handler(HTTPException)
    def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        """Handler for standard FastAPI HTTPExceptions."""
        logger.warning(
            "HTTP exception on path '%s' (%d): %s",
            request.url.path,
            exc.status_code,
            exc.detail,
        )
        if isinstance(exc.detail, str) and exc.detail in FROZEN_ERROR_CODES:
            code = exc.detail
            msg = get_default_message(code)
        else:
            # Map HTTP status codes to corresponding frozen error catalogue codes
            status_map = {
                400: "URL_INVALID",
                401: "UNAUTHORIZED",
                404: "DOCUMENT_NOT_FOUND",
                413: "FILE_TOO_LARGE",
                415: "UNSUPPORTED_TYPE",
                422: "EMPTY_CONTENT",
                429: "RATE_LIMITED",
                502: "URL_FETCH_FAILED",
                503: "LLM_UNAVAILABLE",
            }
            code = status_map.get(exc.status_code, "INTERNAL_ERROR")
            msg = str(exc.detail) if isinstance(exc.detail, str) and exc.detail else get_default_message(code)

        return JSONResponse(
            status_code=exc.status_code,
            content=make_error_envelope(
                code=code,
                message=msg,
            ),
        )

    @application.exception_handler(Exception)
    def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """
        Catch-all exception handler for unexpected server errors.
        CRITICAL: Never exposes internal stack traces to clients.
        Logs full traceback on server side only.
        """
        logger.exception(
            "Unhandled server exception on path '%s' (%s): %s",
            request.url.path,
            type(exc).__name__,
            exc,
            exc_info=exc,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=make_error_envelope(
                code="INTERNAL_ERROR",
                message=get_default_message("INTERNAL_ERROR"),
            ),
        )

    # -------------------------------------------------------------------------
    # 3. Mount Routers
    # -------------------------------------------------------------------------
    application.include_router(api_router)

    return application


# Global application instance for ASGI servers (Uvicorn)
app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

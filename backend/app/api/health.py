"""
Health Check Endpoint for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 8.8, Task F-04).

Owned by Ojasvi.

Exposes:
GET /health

Returns availability of:
- FastAPI (implicit in response)
- Ollama
- ChromaDB
- Tesseract

Authentication:
Exempt from shared ACCESS_TOKEN requirement (Master Plan §8.6).
"""

from fastapi import APIRouter
from app.services.health import (
    HealthResponse,
    ReadinessResponse,
    get_health_status,
    get_readiness_status,
)
from app.services.security import limiter

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System Health Check",
    description="Returns the operational status of FastAPI, Ollama, ChromaDB, and Tesseract.",
    tags=["Health"],
)
@limiter.exempt
def health_check() -> HealthResponse:
    """
    Public health check endpoint.
    Accessible without authentication.
    """
    return get_health_status()


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    summary="Operational Readiness Check",
    description="Verifies SQLite database, Ollama, ChromaDB, and Tesseract readiness.",
    tags=["Health"],
)
@limiter.exempt
def readiness_check() -> ReadinessResponse:
    """Public readiness endpoint verifying SQLite connectivity alongside AI dependencies."""
    return get_readiness_status()

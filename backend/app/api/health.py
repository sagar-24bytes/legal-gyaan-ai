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
from app.services.health import HealthResponse, get_health_status

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System Health Check",
    description="Returns the operational status of FastAPI, Ollama, ChromaDB, and Tesseract.",
    tags=["Health"],
)
def health_check() -> HealthResponse:
    """
    Public health check endpoint.
    Accessible without authentication.
    """
    return get_health_status()

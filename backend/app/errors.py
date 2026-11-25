"""
Shared Error Codes and Standard Error Envelope for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 5.9).

Shared ownership: Owned by Ojasvi, but shared error codes are frozen.
Do not modify error codes or status mappings without team approval.
"""

from typing import Any, Mapping
from pydantic import BaseModel


# 5.9 Shared Error Catalogue (18 Frozen Error Codes)
ERROR_CATALOGUE: dict[str, dict[str, Any]] = {
    "UNSUPPORTED_TYPE": {
        "status_code": 415,
        "message": "Unsupported file format. Please upload PDF, TXT, or PNG/JPG images.",
    },
    "FILE_TOO_LARGE": {
        "status_code": 413,
        "message": "Upload exceeds the maximum file size limit of 10 MB.",
    },
    "EMPTY_CONTENT": {
        "status_code": 422,
        "message": "The provided source contains no readable text.",
    },
    "EXTRACTION_FAILED": {
        "status_code": 422,
        "message": "Failed to extract text from the document. The file may be corrupt or encrypted.",
    },
    "OCR_NO_TEXT": {
        "status_code": 422,
        "message": "OCR completed but no readable text could be recognized in the image.",
    },
    "OCR_ENGINE_MISSING": {
        "status_code": 500,
        "message": "Tesseract OCR engine is not available on the server.",
    },
    "URL_INVALID": {
        "status_code": 400,
        "message": "The provided URL is invalid or uses an unsupported protocol.",
    },
    "URL_BLOCKED": {
        "status_code": 400,
        "message": "Access to local or private network addresses is forbidden.",
    },
    "URL_FETCH_FAILED": {
        "status_code": 502,
        "message": "Could not retrieve the webpage. Please verify the URL is reachable.",
    },
    "URL_NOT_HTML": {
        "status_code": 415,
        "message": "The URL returned an unsupported response format. Expected HTML.",
    },
    "URL_TOO_LARGE": {
        "status_code": 413,
        "message": "The webpage exceeds the maximum allowed size of 2 MB.",
    },
    "DOCUMENT_NOT_FOUND": {
        "status_code": 404,
        "message": "The specified document was not found.",
    },
    "QUESTION_INVALID": {
        "status_code": 422,
        "message": "The question is empty or exceeds the maximum length of 1,000 characters.",
    },
    "LLM_UNAVAILABLE": {
        "status_code": 503,
        "message": "Local Ollama service is unavailable. Please verify the model is running.",
    },
    "BUSY": {
        "status_code": 429,
        "message": "Another LLM request is currently processing. Please try again shortly.",
    },
    "UNAUTHORIZED": {
        "status_code": 401,
        "message": "Invalid or missing access token.",
    },
    "RATE_LIMITED": {
        "status_code": 429,
        "message": "Rate limit exceeded. Please wait before submitting more requests.",
    },
    "INTERNAL_ERROR": {
        "status_code": 500,
        "message": "An unexpected server error occurred.",
    },
}

# Freeze the error codes set
FROZEN_ERROR_CODES: frozenset[str] = frozenset(ERROR_CATALOGUE.keys())


class ErrorDetail(BaseModel):
    """Inner error payload containing frozen code and message."""
    code: str
    message: str


class ErrorResponse(BaseModel):
    """Standardized top-level error response envelope."""
    error: ErrorDetail


class AppError(Exception):
    """
    Application exception adhering to Master Plan v1.1 and v2.0 specifications.
    
    Attributes:
        code: One of the 18 frozen error codes.
        message: User-facing message.
        status_code: Read-only HTTP status derived from the frozen catalogue.
    """

    def __init__(self, code: str, message: str):
        if code not in ERROR_CATALOGUE:
            raise ValueError(
                f"Invalid error code: '{code}'. Must be one of the 18 approved error codes."
            )
        self.code: str = code
        self.message: str = message
        super().__init__(f"{code}: {message}")

    @property
    def status_code(self) -> int:
        """HTTP status code derived strictly from the frozen error catalogue."""
        return ERROR_CATALOGUE[self.code]["status_code"]

    def to_dict(self) -> dict[str, dict[str, str]]:
        """Return the dictionary representation matching the error envelope."""
        return {
            "error": {
                "code": self.code,
                "message": self.message,
            }
        }

    def to_response(self) -> ErrorResponse:
        """Return the Pydantic ErrorResponse model matching the error envelope."""
        return ErrorResponse(error=ErrorDetail(code=self.code, message=self.message))


def get_status_code(code: str) -> int:
    """Retrieve the HTTP status code for an approved error code."""
    if code not in ERROR_CATALOGUE:
        raise ValueError(f"Invalid error code: '{code}'")
    return ERROR_CATALOGUE[code]["status_code"]


def get_default_message(code: str) -> str:
    """Retrieve the default approved message for an error code."""
    if code not in ERROR_CATALOGUE:
        raise ValueError(f"Invalid error code: '{code}'")
    return ERROR_CATALOGUE[code]["message"]


def make_error_envelope(code: str, message: str | None = None) -> dict[str, dict[str, str]]:
    """Construct the standardized error response envelope."""
    if code not in ERROR_CATALOGUE:
        raise ValueError(f"Invalid error code: '{code}'")
    msg = message if message is not None else ERROR_CATALOGUE[code]["message"]
    return {
        "error": {
            "code": code,
            "message": msg,
        }
    }

"""
Unit tests for shared error definitions in backend/app/errors.py (Task F-02).
"""

import pytest

from backend.app.errors import (
    AppError,
    ERROR_CATALOGUE,
    FROZEN_ERROR_CODES,
    ErrorDetail,
    ErrorResponse,
    get_status_code,
    get_default_message,
    make_error_envelope,
)


EXPECTED_18_CODES = {
    "UNSUPPORTED_TYPE": 415,
    "FILE_TOO_LARGE": 413,
    "EMPTY_CONTENT": 422,
    "EXTRACTION_FAILED": 422,
    "OCR_NO_TEXT": 422,
    "OCR_ENGINE_MISSING": 500,
    "URL_INVALID": 400,
    "URL_BLOCKED": 400,
    "URL_FETCH_FAILED": 502,
    "URL_NOT_HTML": 415,
    "URL_TOO_LARGE": 413,
    "DOCUMENT_NOT_FOUND": 404,
    "QUESTION_INVALID": 422,
    "LLM_UNAVAILABLE": 503,
    "BUSY": 429,
    "UNAUTHORIZED": 401,
    "RATE_LIMITED": 429,
    "INTERNAL_ERROR": 500,
}


def test_frozen_catalogue_exact_count():
    """Verify exactly 18 error codes are present and frozen."""
    assert len(ERROR_CATALOGUE) == 18
    assert len(FROZEN_ERROR_CODES) == 18
    assert FROZEN_ERROR_CODES == set(EXPECTED_18_CODES.keys())


def test_all_18_error_codes_and_status_mappings():
    """Verify each code maps to its exact approved HTTP status code."""
    for code, expected_status in EXPECTED_18_CODES.items():
        assert get_status_code(code) == expected_status
        assert ERROR_CATALOGUE[code]["status_code"] == expected_status


def test_approved_error_messages_presence():
    """Verify every error code has a non-empty approved user-facing message."""
    for code in EXPECTED_18_CODES:
        msg = get_default_message(code)
        assert isinstance(msg, str)
        assert len(msg) > 0
        assert not msg.startswith("Traceback")


def test_app_error_attributes_and_defaults():
    """Verify AppError assigns code, message, and derives status_code."""
    default_msg = get_default_message("DOCUMENT_NOT_FOUND")
    err = AppError("DOCUMENT_NOT_FOUND", default_msg)
    assert err.code == "DOCUMENT_NOT_FOUND"
    assert err.status_code == 404
    assert err.message == ERROR_CATALOGUE["DOCUMENT_NOT_FOUND"]["message"]


def test_app_error_custom_message():
    """Verify AppError allows caller-supplied message while preserving status_code."""
    custom_msg = "Rental agreement 2024 was not found in storage."
    err = AppError("DOCUMENT_NOT_FOUND", custom_msg)
    assert err.code == "DOCUMENT_NOT_FOUND"
    assert err.message == custom_msg
    assert err.status_code == 404


def test_app_error_string_representation():
    """Verify AppError string formatting follows '{code}: {message}'."""
    err = AppError("DOCUMENT_NOT_FOUND", "Document not found.")
    assert str(err) == "DOCUMENT_NOT_FOUND: Document not found."


def test_no_caller_supplied_http_status_override():
    """Verify status_code cannot be overridden by callers in __init__ or as an attribute."""
    # 1. Attempting to pass status_code to __init__ raises TypeError
    with pytest.raises(TypeError):
        AppError("DOCUMENT_NOT_FOUND", "msg", status_code=200)  # type: ignore

    # 2. Attempting to mutate status_code on an instance raises AttributeError
    err = AppError("DOCUMENT_NOT_FOUND", "Document not found.")
    with pytest.raises(AttributeError):
        err.status_code = 200  # type: ignore


def test_app_error_invalid_code_rejected():
    """Verify unknown error codes are rejected."""
    with pytest.raises(ValueError, match="Invalid error code"):
        AppError("NON_EXISTENT_CODE", "Some message")

    with pytest.raises(ValueError, match="Invalid error code"):
        get_status_code("NON_EXISTENT_CODE")

    with pytest.raises(ValueError, match="Invalid error code"):
        get_default_message("NON_EXISTENT_CODE")


def test_error_envelope_structure_dict():
    """Verify error envelope dictionary matches {'error': {'code': ..., 'message': ...}}."""
    msg = get_default_message("UNAUTHORIZED")
    err = AppError("UNAUTHORIZED", msg)
    d = err.to_dict()
    assert "error" in d
    assert set(d["error"].keys()) == {"code", "message"}
    assert d["error"]["code"] == "UNAUTHORIZED"
    assert d["error"]["message"] == ERROR_CATALOGUE["UNAUTHORIZED"]["message"]


def test_error_envelope_structure_pydantic():
    """Verify ErrorResponse Pydantic model structure."""
    msg = get_default_message("RATE_LIMITED")
    err = AppError("RATE_LIMITED", msg)
    resp = err.to_response()
    assert isinstance(resp, ErrorResponse)
    assert isinstance(resp.error, ErrorDetail)
    assert resp.error.code == "RATE_LIMITED"
    assert resp.error.message == ERROR_CATALOGUE["RATE_LIMITED"]["message"]

    dumped = resp.model_dump()
    assert dumped == {
        "error": {
            "code": "RATE_LIMITED",
            "message": ERROR_CATALOGUE["RATE_LIMITED"]["message"],
        }
    }


def test_make_error_envelope_helper():
    """Verify make_error_envelope helper utility."""
    env = make_error_envelope("BUSY")
    assert env == {
        "error": {
            "code": "BUSY",
            "message": ERROR_CATALOGUE["BUSY"]["message"],
        }
    }

    env_custom = make_error_envelope("BUSY", "Server busy, please wait 5s.")
    assert env_custom == {
        "error": {
            "code": "BUSY",
            "message": "Server busy, please wait 5s.",
        }
    }

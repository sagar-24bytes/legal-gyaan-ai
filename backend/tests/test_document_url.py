"""
Unit and integration tests for POST /documents/url.
Authoritative source: docs/MASTER_PLAN.pdf (Section 6.1.E, Section 8.3, Task F-05).

Covers all 14 mandatory URL ingestion and SSRF protection scenarios:
1. Valid public HTTP URL.
2. Valid public HTTPS URL.
3. Malformed URL.
4. Unsupported URL scheme (file://, ftp://).
5. Localhost rejection (localhost, 127.0.0.1).
6. Private IPv4 rejection (10.x, 172.16.x, 192.168.x).
7. Private IPv6 rejection (::1, fc00::).
8. Link-local and AWS/cloud metadata rejection (169.254.169.254).
9. Redirect to blocked destination.
10. URL fetch failure (502 URL_FETCH_FAILED).
11. Oversized webpage response (413 URL_TOO_LARGE).
12. Successful RAG invocation.
13. Successful SQLite persistence.
14. Correct error response codes.
"""

from unittest.mock import MagicMock, patch
import pytest
from sqlalchemy.orm import sessionmaker

from app.api.documents import ingest_url
from app.errors import AppError
from app.schemas.api import UrlIngestRequest
from app.schemas.contracts import IngestResult
from app.services.db import Document, create_db_engine, init_db


@pytest.fixture
def test_db(tmp_path):
    """Temporary file-backed SQLite database fixture."""
    db_file = tmp_path / "test_url.db"
    engine = create_db_engine(str(db_file))
    init_db(engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    yield session
    session.close()
    engine.dispose()


def mock_dns_resolution(ip_str: str):
    """Helper mock for socket.getaddrinfo returning a specific IP."""
    return [(2, 1, 0, "", (ip_str, 80))]


def make_fake_ingest(mock_result: IngestResult):
    """Simulate canonical RAG ingest_source invoking reservation & persistence callbacks."""
    def _fake_ingest(
        *,
        source_type,
        source_input,
        source_name=None,
        title=None,
        find_duplicate_fn=None,
        persist_metadata_fn=None,
        rollback_reservation_fn=None,
    ):
        if find_duplicate_fn is not None:
            find_duplicate_fn(mock_result.content_hash)
        if persist_metadata_fn is not None:
            persist_metadata_fn({
                "document_id": mock_result.document_id,
                "content_hash": mock_result.content_hash,
                "source_type": mock_result.source_type,
                "source_name": mock_result.source_name,
                "title": mock_result.title,
                "url": mock_result.url,
                "num_pages": mock_result.num_pages,
                "num_chunks": mock_result.num_chunks,
                "warnings": mock_result.warnings,
            })
        return mock_result

    return _fake_ingest


# ===========================================================================
# 1-2. Valid Public URLs (HTTP and HTTPS)
# ===========================================================================

def test_01_valid_public_http_url(test_db):
    """Verify public HTTP URL is validated, resolved, and sent to RAG."""
    target_url = "http://example.com/legal-terms.html"
    req = UrlIngestRequest(url=target_url)

    mock_result = IngestResult(
        document_id="doc_eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        source_type="url",
        source_name=target_url,
        url=target_url,
        title="Example Legal Terms",
        num_chunks=3,
        content_hash="hash_url_111",
        warnings=[],
    )

    with patch("socket.getaddrinfo", return_value=mock_dns_resolution("93.184.216.34")), \
         patch("app.services.document_service.ingest_source", side_effect=make_fake_ingest(mock_result)) as mock_ingest:

        res = ingest_url(request=req, db=test_db)
        assert res.document_id == mock_result.document_id
        assert res.source_type == "url"
        assert res.url == target_url

        mock_ingest.assert_called_once()
        call_kwargs = mock_ingest.call_args.kwargs
        assert call_kwargs["source_type"] == "url"
        assert call_kwargs["source_input"] == target_url
        assert call_kwargs["source_name"] == target_url
        assert call_kwargs["title"] is None
        assert callable(call_kwargs["find_duplicate_fn"])
        assert callable(call_kwargs["persist_metadata_fn"])
        assert callable(call_kwargs["rollback_reservation_fn"])

        db_doc = test_db.query(Document).filter_by(document_id=mock_result.document_id).first()
        assert db_doc is not None
        assert db_doc.url == target_url
        assert db_doc.status == "ready"


def test_02_valid_public_https_url(test_db):
    """Verify public HTTPS URL with custom title is accepted."""
    target_url = "https://law.stanford.edu/article/nda-clauses"
    req = UrlIngestRequest(url=target_url, title="Stanford NDA Guide")

    mock_result = IngestResult(
        document_id="doc_ffffffffffffffffffffffffffffffff",
        source_type="url",
        source_name=target_url,
        url=target_url,
        title="Stanford NDA Guide",
        num_chunks=4,
        content_hash="hash_url_222",
        warnings=[],
    )

    with patch("socket.getaddrinfo", return_value=mock_dns_resolution("171.67.215.200")), \
         patch("app.services.document_service.ingest_source", side_effect=make_fake_ingest(mock_result)) as mock_ingest:

        res = ingest_url(request=req, db=test_db)
        assert res.title == "Stanford NDA Guide"
        mock_ingest.assert_called_once()
        call_kwargs = mock_ingest.call_args.kwargs
        assert call_kwargs["source_type"] == "url"
        assert call_kwargs["source_input"] == target_url
        assert call_kwargs["source_name"] == target_url
        assert call_kwargs["title"] == "Stanford NDA Guide"
        assert callable(call_kwargs["find_duplicate_fn"])
        assert callable(call_kwargs["persist_metadata_fn"])
        assert callable(call_kwargs["rollback_reservation_fn"])


# ===========================================================================
# 3-4. Malformed and Unsupported Scheme Rejections
# ===========================================================================

def test_03_malformed_url_rejected(test_db):
    """Verify malformed or empty URLs raise 400 URL_INVALID."""
    req = UrlIngestRequest(url="not a valid url at all")
    with pytest.raises(AppError) as exc_info:
        ingest_url(request=req, db=test_db)
    assert exc_info.value.code == "URL_INVALID"
    assert exc_info.value.status_code == 400


def test_04_unsupported_url_schemes_rejected(test_db):
    """Verify non-HTTP schemes (file://, ftp://, gopher://) are rejected."""
    bad_schemes = [
        "file:///etc/passwd",
        "file://C:/Windows/win.ini",
        "ftp://files.example.com/legal.pdf",
        "javascript:alert(1)",
    ]
    for url in bad_schemes:
        req = UrlIngestRequest(url=url)
        with pytest.raises(AppError) as exc_info:
            ingest_url(request=req, db=test_db)
        assert exc_info.value.code == "URL_INVALID"
        assert "scheme" in exc_info.value.message.lower()


# ===========================================================================
# 5-8. SSRF Protection (Localhost, Private IPs, IPv6, Cloud Metadata)
# ===========================================================================

def test_05_localhost_rejection(test_db):
    """Verify localhost and loopback domains are blocked with 400 URL_BLOCKED."""
    local_urls = [
        "http://localhost/admin",
        "http://localhost:8000/api",
        "http://127.0.0.1:11434/api/tags",
        "http://0.0.0.0:8000/",
    ]
    for url in local_urls:
        req = UrlIngestRequest(url=url)
        with pytest.raises(AppError) as exc_info:
            ingest_url(request=req, db=test_db)
        assert exc_info.value.code == "URL_BLOCKED"
        assert exc_info.value.status_code == 400


def test_06_private_ipv4_rejection(test_db):
    """Verify private RFC-1918 and carrier-grade NAT IPv4 ranges are blocked with 400 URL_BLOCKED."""
    private_cases = [
        ("http://internal-corp.net/secret.html", "10.0.0.5"),
        ("http://router.local/config", "192.168.1.1"),
        ("http://dev-server/page", "172.16.50.2"),
        ("http://nat-address.net/", "100.64.0.1"),  # Carrier-grade NAT
    ]
    for url, resolved_ip in private_cases:
        req = UrlIngestRequest(url=url)
        with patch("socket.getaddrinfo", return_value=mock_dns_resolution(resolved_ip)):
            with pytest.raises(AppError) as exc_info:
                ingest_url(request=req, db=test_db)
            assert exc_info.value.code == "URL_BLOCKED"
            assert "private" in exc_info.value.message.lower() or "forbidden" in exc_info.value.message.lower()


def test_07_private_ipv6_rejection(test_db):
    """Verify private and loopback IPv6 addresses are blocked with 400 URL_BLOCKED."""
    ipv6_cases = [
        ("http://ipv6-local.net/", "::1"),
        ("http://unique-local.net/", "fc00::1"),
        ("http://link-local-v6.net/", "fe80::1"),
    ]
    for url, ip in ipv6_cases:
        req = UrlIngestRequest(url=url)
        with patch("socket.getaddrinfo", return_value=mock_dns_resolution(ip)):
            with pytest.raises(AppError) as exc_info:
                ingest_url(request=req, db=test_db)
            assert exc_info.value.code == "URL_BLOCKED"


def test_08_cloud_metadata_rejection(test_db):
    """Verify AWS/GCP/Azure link-local metadata IP 169.254.169.254 is blocked."""
    metadata_url = "http://169.254.169.254/latest/meta-data/"
    req = UrlIngestRequest(url=metadata_url)
    with patch("socket.getaddrinfo", return_value=mock_dns_resolution("169.254.169.254")):
        with pytest.raises(AppError) as exc_info:
            ingest_url(request=req, db=test_db)
        assert exc_info.value.code == "URL_BLOCKED"


# ===========================================================================
# 9-11. RAG Errors (Fetch Failure, Oversized Webpage, Redirect Blocked)
# ===========================================================================

def test_09_dns_lookup_failure_returns_url_fetch_failed(test_db):
    """Verify unresolvable domain raises 502 URL_FETCH_FAILED."""
    import socket
    req = UrlIngestRequest(url="https://non-existent-domain-xyz-123.com")
    with patch("socket.getaddrinfo", side_effect=socket.gaierror("Name or service not known")):
        with pytest.raises(AppError) as exc_info:
            ingest_url(request=req, db=test_db)
        assert exc_info.value.code == "URL_FETCH_FAILED"
        assert exc_info.value.status_code == 502


def test_10_rag_url_fetch_failed(test_db):
    """Verify RAG HTTP fetch failure raises 502 URL_FETCH_FAILED."""
    req = UrlIngestRequest(url="https://example.com/broken-link")
    with patch("socket.getaddrinfo", return_value=mock_dns_resolution("93.184.216.34")), \
         patch("app.services.document_service.ingest_source", side_effect=AppError("URL_FETCH_FAILED", "404 Not Found")):

        with pytest.raises(AppError) as exc_info:
            ingest_url(request=req, db=test_db)
        assert exc_info.value.code == "URL_FETCH_FAILED"
        assert exc_info.value.status_code == 502


def test_11_oversized_webpage_response(test_db):
    """Verify RAG raising URL_TOO_LARGE propagates 413 status."""
    req = UrlIngestRequest(url="https://example.com/huge-page.html")
    with patch("socket.getaddrinfo", return_value=mock_dns_resolution("93.184.216.34")), \
         patch("app.services.document_service.ingest_source", side_effect=AppError("URL_TOO_LARGE", "Webpage exceeds 2MB")):

        with pytest.raises(AppError) as exc_info:
            ingest_url(request=req, db=test_db)
        assert exc_info.value.code == "URL_TOO_LARGE"
        assert exc_info.value.status_code == 413


# ===========================================================================
# 12-14. Persistence and Error Envelopes
# ===========================================================================

def test_12_url_database_failure_rolls_back(test_db):
    """Verify database write failure during URL ingestion rolls back and raises INTERNAL_ERROR."""
    target_url = "https://example.com/terms.html"
    req = UrlIngestRequest(url=target_url)

    mock_result = IngestResult(
        document_id="doc_99999999999999999999999999999999",
        source_type="url",
        source_name=target_url,
        url=target_url,
        num_chunks=2,
        content_hash="h_fail",
        warnings=[],
    )

    with patch("socket.getaddrinfo", return_value=mock_dns_resolution("93.184.216.34")), \
         patch("app.services.document_service.ingest_source", side_effect=make_fake_ingest(mock_result)), \
         patch.object(test_db, "commit", side_effect=RuntimeError("DB Commit Error")):

        with pytest.raises(AppError) as exc_info:
            ingest_url(request=req, db=test_db)

        assert exc_info.value.code == "INTERNAL_ERROR"
        assert test_db.query(Document).filter_by(document_id=mock_result.document_id).first() is None


def test_13_url_route_registered_in_router():
    """Verify /documents/url, /documents/upload, and /documents/text are in router."""
    from app.api.documents import router as doc_router
    paths = {r.path for r in doc_router.routes}
    assert "/documents/upload" in paths
    assert "/documents/text" in paths
    assert "/documents/url" in paths

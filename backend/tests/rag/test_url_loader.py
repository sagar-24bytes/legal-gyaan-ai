"""
Focused Tests for URL Loader + SSRF Protection (Task S-09)

Covers all 20 required validation, SSRF, DNS-rebinding, redirect, streaming,
HTML extraction, metadata, and normalization behaviors without external network calls.
"""

import socket
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
from langchain_core.documents import Document
import pytest

backend_dir = Path(__file__).resolve().parent.parent.parent
rag_dir = backend_dir / "app" / "rag"
if str(rag_dir) not in sys.path:
    sys.path.insert(0, str(rag_dir))
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from loaders import load_url

PUBLIC_IP = "93.184.216.34"
SAMPLE_HTML = """<!DOCTYPE html>
<html>
<head><title>Consumer Protection Act</title></head>
<body>
  <nav>Home | About | Login</nav>
  <script>alert('ignore me');</script>
  <style>.hidden { display: none; }</style>
  <main>
    <h1>Section 2: Definitions</h1>
    <p>A consumer has the right to be protected against unfair trade practices.</p>
    <p>Complaints may be filed within two years from the date of cause of action.</p>
  </main>
  <footer>Copyright 2026</footer>
</body>
</html>"""


def _mock_addrinfo(ip: str, family=socket.AF_INET):
    return [(family, socket.SOCK_STREAM, 6, "", (ip, 0))]


class _FakeStreamResponse:
    def __init__(
        self,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        chunks: list[bytes] | None = None,
        encoding: str = "utf-8",
    ):
        self.status_code = status_code
        self.headers = httpx.Headers(headers or {"content-type": "text/html; charset=utf-8"})
        self._chunks = chunks if chunks is not None else [SAMPLE_HTML.encode("utf-8")]
        self.encoding = encoding

    def iter_bytes(self):
        yield from self._chunks

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_valid_http_and_https_urls_and_metadata():
    """Tests 1, 2, 19: Valid HTTP & HTTPS URLs extract title, text, and scalar metadata."""
    captured_calls = []

    def fake_stream(self, method, url, headers=None, extensions=None, **kwargs):
        captured_calls.append((url, headers, extensions))
        return _FakeStreamResponse()

    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", new=fake_stream
    ):
        docs_http, warn_http = load_url("http://example.com/act")
        docs_https, warn_https = load_url("https://example.com/act")

    assert warn_http == [] and warn_https == []
    assert len(docs_http) == 1 and len(docs_https) == 1
    doc = docs_https[0]
    assert isinstance(doc, Document)
    assert "unfair trade practices" in doc.page_content
    assert "alert('ignore me')" not in doc.page_content
    assert doc.metadata["source_type"] == "url"
    assert doc.metadata["file_type"] == "html"
    assert doc.metadata["url"] == "https://example.com/act"
    assert doc.metadata["source"] == "https://example.com/act"
    assert doc.metadata["title"] == "Consumer Protection Act"
    assert doc.metadata["source_name"] == "Consumer Protection Act"
    assert "page" not in doc.metadata

    # Verify DNS rebinding pinning + Host header + SNI for HTTPS
    pinned_url, hdrs, ext = captured_calls[1]
    assert pinned_url == f"https://{PUBLIC_IP}/act"
    assert hdrs["Host"] == "example.com"
    assert ext["sni_hostname"] == "example.com"


@pytest.mark.parametrize("bad_url", ["", "   ", "not-a-url", "https://", "https://example.com/bad path"])
def test_invalid_urls_rejected(bad_url):
    """Test 3: Malformed, blank, or hostless URLs raise URL_INVALID."""
    with pytest.raises(Exception) as exc_info:
        load_url(bad_url)
    assert "URL_INVALID" in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_scheme_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file.html",
        "javascript:alert(1)",
        "data:text/html,<h1>Hi</h1>",
    ],
)
def test_unsupported_schemes_rejected(bad_scheme_url):
    """Test 4: Non-HTTP(S) schemes are rejected."""
    with pytest.raises(Exception) as exc_info:
        load_url(bad_scheme_url)
    assert "URL_INVALID" in str(exc_info.value)


def test_embedded_credentials_rejected():
    """Test 5: URLs with username/password are rejected."""
    with pytest.raises(Exception) as exc_info:
        load_url("https://admin:secret@example.com/page")
    assert "URL_INVALID" in str(exc_info.value)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://localhost/admin",
        "https://api.localhost/v1",
        "http://metadata.internal/latest",
        "http://127.0.0.1:8000/",
        "http://10.0.0.5/",
        "http://172.16.1.10/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
    ],
)
def test_localhost_private_ipv4_and_ipv6_loopback_rejected(unsafe_url):
    """Tests 6, 7, 8: Localhost, private IPv4, link-local, and IPv6 loopback are blocked."""
    with pytest.raises(Exception) as exc_info:
        load_url(unsafe_url)
    assert "URL_UNSAFE" in str(exc_info.value)


def test_dns_resolution_failure():
    """Test 9: DNS gaierror raises URL_FETCH_FAILED without exposing internal errors."""
    with patch("url_loader.socket.getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")):
        with pytest.raises(Exception) as exc_info:
            load_url("https://nonexistent.example.invalid/page")
    assert "URL_FETCH_FAILED" in str(exc_info.value)


def test_dns_resolving_to_private_or_mixed_ips_rejected():
    """Test 10: Host resolving to private or mixed public+private IPs is rejected."""
    mixed_addrs = _mock_addrinfo(PUBLIC_IP) + _mock_addrinfo("192.168.0.10")
    with patch("url_loader.socket.getaddrinfo", return_value=mixed_addrs):
        with pytest.raises(Exception) as exc_info:
            load_url("https://rebind.example.com/")
    assert "URL_UNSAFE" in str(exc_info.value)


def test_redirect_to_private_ip_blocked():
    """Test 11: Redirect destination targeting a private IP is blocked."""
    def fake_stream(self, method, url, **kwargs):
        return _FakeStreamResponse(
            status_code=302,
            headers={"location": "http://127.0.0.1:8080/internal"},
        )

    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", new=fake_stream
    ):
        with pytest.raises(Exception) as exc_info:
            load_url("https://example.com/start")
    assert "URL_UNSAFE" in str(exc_info.value)


def test_excessive_redirects_rejected():
    """Test 12: Exceeding URL_MAX_REDIRECTS (3) raises URL_FETCH_FAILED."""
    def fake_stream(self, method, url, **kwargs):
        return _FakeStreamResponse(status_code=302, headers={"location": "https://example.com/loop"})

    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", new=fake_stream
    ):
        with pytest.raises(Exception) as exc_info:
            load_url("https://example.com/start")
    assert "URL_FETCH_FAILED" in str(exc_info.value)


def test_dns_rebinding_protection_pins_validated_ip():
    """Test 13: Only one DNS lookup occurs per hop and socket connects to the pinned public IP."""
    dns_calls = 0

    def counting_getaddrinfo(*args, **kwargs):
        nonlocal dns_calls
        dns_calls += 1
        return _mock_addrinfo(PUBLIC_IP)

    seen_urls = []

    def fake_stream(self, method, url, **kwargs):
        seen_urls.append(url)
        return _FakeStreamResponse()

    with patch("url_loader.socket.getaddrinfo", side_effect=counting_getaddrinfo), patch.object(
        httpx.Client, "stream", new=fake_stream
    ):
        load_url("https://example.com/law")

    assert dns_calls == 1
    assert seen_urls == [f"https://{PUBLIC_IP}/law"]


def test_connection_timeout_and_http_error():
    """Tests 14 & 15: Timeouts and HTTP 4xx/5xx responses raise URL_FETCH_FAILED."""
    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)):
        with patch.object(httpx.Client, "stream", side_effect=httpx.ConnectTimeout("timeout")):
            with pytest.raises(Exception) as exc_info:
                load_url("https://example.com/slow")
            assert "URL_FETCH_FAILED" in str(exc_info.value)

        with patch.object(httpx.Client, "stream", return_value=_FakeStreamResponse(status_code=404)):
            with pytest.raises(Exception) as exc_info:
                load_url("https://example.com/missing")
            assert "URL_FETCH_FAILED" in str(exc_info.value)


def test_non_html_content_type_rejected():
    """Test 16: Non-HTML content types (e.g. application/pdf) raise EXTRACTION_FAILED."""
    resp = _FakeStreamResponse(headers={"content-type": "application/pdf"}, chunks=[b"%PDF-1.4"])
    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", return_value=resp
    ):
        with pytest.raises(Exception) as exc_info:
            load_url("https://example.com/doc.pdf")
    assert "EXTRACTION_FAILED" in str(exc_info.value)


def test_oversized_response_rejected(monkeypatch):
    """Test 17: Streaming response exceeding URL_MAX_BYTES raises FILE_TOO_LARGE."""
    monkeypatch.setenv("URL_MAX_BYTES", "100")
    resp = _FakeStreamResponse(chunks=[b"<html><body>", b"A" * 200, b"</body></html>"])
    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", return_value=resp
    ):
        with pytest.raises(Exception) as exc_info:
            load_url("https://example.com/huge")
    assert "FILE_TOO_LARGE" in str(exc_info.value)


def test_empty_webpage_and_text_normalization():
    """Tests 18 & 20: Empty HTML raises EMPTY_CONTENT; valid HTML normalizes whitespace/newlines."""
    empty_resp = _FakeStreamResponse(
        chunks=[b"<html><head><title>Blank</title></head><body><script>var x=1;</script></body></html>"]
    )
    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", return_value=empty_resp
    ):
        with pytest.raises(Exception) as exc_info:
            load_url("https://example.com/empty")
    assert "EMPTY_CONTENT" in str(exc_info.value)

    messy_html = b"<html><body><p>First clause.\r\n\r\n\r\n\r\nSecond clause.   </p></body></html>"
    messy_resp = _FakeStreamResponse(chunks=[messy_html])
    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", return_value=messy_resp
    ):
        docs, _ = load_url("https://example.com/messy")
    assert "\r" not in docs[0].page_content
    assert "\n\n\n" not in docs[0].page_content
    assert "First clause." in docs[0].page_content and "Second clause." in docs[0].page_content


def test_http_client_disables_env_proxies(monkeypatch):
    """Security fix 1: httpx.Client must be initialized with trust_env=False."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    init_kwargs = []
    orig_client = httpx.Client

    class SpyClient(orig_client):
        def __init__(self, *args, **kwargs):
            init_kwargs.append(kwargs)
            super().__init__(*args, **kwargs)

    with patch("url_loader.httpx.Client", SpyClient), patch(
        "url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)
    ), patch.object(orig_client, "stream", return_value=_FakeStreamResponse()):
        load_url("https://example.com/proxy-check")

    assert len(init_kwargs) == 1
    assert init_kwargs[0].get("trust_env") is False


def test_https_to_http_downgrade_blocked_and_same_scheme_redirects_allowed():
    """Security fix 2: HTTPS->HTTP redirects raise URL_UNSAFE; HTTPS->HTTPS and HTTP->HTTP work."""
    # 1. HTTPS -> HTTP downgrade rejected
    def fake_downgrade(self, method, url, **kwargs):
        return _FakeStreamResponse(status_code=302, headers={"location": "http://example.com/plain"})

    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", new=fake_downgrade
    ):
        with pytest.raises(Exception) as exc_info:
            load_url("https://example.com/secure")
    assert "URL_UNSAFE" in str(exc_info.value)

    # 2. HTTPS -> HTTPS allowed
    hop_https = 0

    def fake_https_redirect(self, method, url, **kwargs):
        nonlocal hop_https
        hop_https += 1
        if hop_https == 1:
            return _FakeStreamResponse(status_code=302, headers={"location": "https://example.com/final"})
        return _FakeStreamResponse()

    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", new=fake_https_redirect
    ):
        docs, _ = load_url("https://example.com/start")
    assert docs[0].metadata["url"] == "https://example.com/final"

    # 3. HTTP -> HTTP allowed
    hop_http = 0

    def fake_http_redirect(self, method, url, **kwargs):
        nonlocal hop_http
        hop_http += 1
        if hop_http == 1:
            return _FakeStreamResponse(status_code=302, headers={"location": "http://example.com/final"})
        return _FakeStreamResponse()

    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", new=fake_http_redirect
    ):
        docs_http, _ = load_url("http://example.com/start")
    assert docs_http[0].metadata["url"] == "http://example.com/final"


def test_idna_normalization_trailing_dot_and_ipv6_literal():
    """Security fix 3: IDNA punycode, trailing-dot normalization, invalid IDNA, and public IPv6."""
    captured = []

    def fake_stream(self, method, url, headers=None, extensions=None, **kwargs):
        captured.append((url, headers, extensions))
        return _FakeStreamResponse()

    # 1. Unicode IDN + trailing dot + non-default port
    with patch("url_loader.socket.getaddrinfo", return_value=_mock_addrinfo(PUBLIC_IP)), patch.object(
        httpx.Client, "stream", new=fake_stream
    ):
        docs, _ = load_url("https://Bücher.example.:8443/act")

    pinned_url, hdrs, ext = captured[0]
    assert pinned_url == f"https://{PUBLIC_IP}:8443/act"
    assert hdrs["Host"] == "xn--bcher-kva.example:8443"
    assert ext["sni_hostname"] == "xn--bcher-kva.example"
    assert docs[0].metadata["url"] == "https://xn--bcher-kva.example:8443/act"

    # 2. Invalid IDNA encoding rejected with URL_INVALID
    with pytest.raises(Exception) as exc_info:
        load_url("https://\uffff.example/page")
    assert "URL_INVALID" in str(exc_info.value)

    # 3. Public IPv6 literal is bracketed and not IDNA-encoded
    captured.clear()
    with patch.object(httpx.Client, "stream", new=fake_stream):
        docs_v6, _ = load_url("https://[2606:4700:4700::1111]/dns")

    pinned_v6, hdrs_v6, ext_v6 = captured[0]
    assert pinned_v6 == "https://[2606:4700:4700::1111]/dns"
    assert hdrs_v6["Host"] == "[2606:4700:4700::1111]"
    assert ext_v6["sni_hostname"] == "2606:4700:4700::1111"
    assert docs_v6[0].metadata["url"] == "https://[2606:4700:4700::1111]/dns"

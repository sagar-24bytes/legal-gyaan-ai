"""
URL Loader + SSRF-Safe Web Content Extraction (Task S-09)

Validates HTTP/HTTPS URLs, resolves DNS and verifies every IP is globally routable,
pins the TCP connection to the validated IP (preventing DNS rebinding while preserving
Host headers and TLS SNI), manually validates redirects, streams bounded HTML responses,
and extracts normalized readable text into LangChain Documents.
Owned by: Sagar (Complete RAG Pipeline).
"""

import ipaddress
import logging
import os
from pathlib import Path
import socket
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup
import httpx
from langchain_core.documents import Document
import trafilatura

try:
    from .pdf_loader import _raise_app_error
    from .text_loader import MAX_PASTE_CHARS, normalize_text
except ImportError:
    from pdf_loader import _raise_app_error
    from text_loader import MAX_PASTE_CHARS, normalize_text

logger = logging.getLogger(__name__)

DEFAULT_URL_TIMEOUT_S = 10
DEFAULT_URL_MAX_BYTES = 2_000_000  # 2 MB
DEFAULT_URL_MAX_REDIRECTS = 3
DEFAULT_MAX_EXTRACTED_CHARS = MAX_PASTE_CHARS  # 100,000 chars
ALLOWED_CONTENT_TYPES = {"text/html", "application/xhtml+xml"}
_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain"}
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".arpa")
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _get_int_config(key: str, default: int) -> int:
    """Reads an integer setting from os.environ, else app.config, else .env."""
    raw = os.environ.get(key)
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass

    try:
        from app import config as app_config

        settings = getattr(app_config, "settings", app_config)
        val = getattr(settings, key, None) or getattr(settings, key.lower(), None)
        if val is not None:
            return int(val)
    except (ImportError, TypeError, ValueError):
        pass

    try:
        from dotenv import load_dotenv

        load_dotenv(_REPO_ROOT / ".env")
    except ImportError:
        pass

    raw = os.environ.get(key)
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return default


def _is_public_ip(ip_str: str) -> bool:
    """
    Returns True only if the IP address is globally routable and not private,
    loopback, link-local, multicast, reserved, or unspecified.
    """
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    # Unwrap IPv4-mapped IPv6 addresses (e.g. ::ffff:127.0.0.1)
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    return (
        ip_obj.is_global
        and not ip_obj.is_private
        and not ip_obj.is_loopback
        and not ip_obj.is_link_local
        and not ip_obj.is_multicast
        and not ip_obj.is_reserved
        and not ip_obj.is_unspecified
    )


def _validate_url_syntax(url: str) -> tuple[str, str, str, int, str]:
    """
    Validates URL structure, scheme, credentials, and hostname.

    Returns:
        (normalized_url, scheme, hostname, port, netloc)
    """
    if not isinstance(url, str) or not url.strip():
        _raise_app_error("URL_INVALID", "URL must be a non-empty string.")

    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\t", "\x00", " ")):
        _raise_app_error("URL_INVALID", "URL contains invalid whitespace or control characters.")

    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        _raise_app_error("URL_INVALID", "Malformed URL.")

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        _raise_app_error("URL_INVALID", "Only HTTP and HTTPS URLs are supported.")

    if parsed.username is not None or parsed.password is not None:
        _raise_app_error("URL_INVALID", "URLs containing embedded credentials are not allowed.")

    raw_hostname = (parsed.hostname or "").rstrip(".").lower()
    if not raw_hostname:
        _raise_app_error("URL_INVALID", "URL must include a valid hostname.")

    # Distinguish IP literals from domain names (do not IDNA-encode IP literals)
    is_ip_literal = False
    try:
        ip_obj = ipaddress.ip_address(raw_hostname)
        is_ip_literal = True
        canonical_hostname = str(ip_obj)
        host_for_netloc = f"[{canonical_hostname}]" if isinstance(ip_obj, ipaddress.IPv6Address) else canonical_hostname
    except ValueError:
        try:
            canonical_hostname = raw_hostname.encode("idna").decode("ascii").lower().rstrip(".")
        except UnicodeError:
            _raise_app_error("URL_INVALID", "URL contains an invalid IDNA hostname.")
        if not canonical_hostname:
            _raise_app_error("URL_INVALID", "URL must include a valid hostname.")
        host_for_netloc = canonical_hostname

    if canonical_hostname in _BLOCKED_HOSTNAMES or canonical_hostname.endswith(_BLOCKED_HOST_SUFFIXES):
        _raise_app_error("URL_BLOCKED", "Access to localhost or internal hostnames is not allowed.")

    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        _raise_app_error("URL_INVALID", "URL contains an invalid port.")

    default_port = 443 if scheme == "https" else 80
    canonical_netloc = host_for_netloc if port == default_port else f"{host_for_netloc}:{port}"

    # Normalize URL without fragment using canonical netloc
    normalized_url = urlunsplit((scheme, canonical_netloc, parsed.path or "/", parsed.query, ""))
    return normalized_url, scheme, canonical_hostname, port, canonical_netloc


def _resolve_and_validate_host(hostname: str, port: int) -> list[str]:
    """
    Resolves hostname to IPv4/IPv6 addresses and verifies EVERY returned IP is public.
    """
    # Direct IP literal check
    try:
        ipaddress.ip_address(hostname)
        if not _is_public_ip(hostname):
            logger.warning("Blocked non-public IP literal: %s", hostname)
            _raise_app_error("URL_BLOCKED", "Access to non-public IP addresses is not allowed.")
        return [hostname]
    except ValueError:
        pass

    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        logger.warning("DNS resolution failed for host '%s': %s", hostname, exc)
        _raise_app_error("URL_FETCH_FAILED", "Could not resolve the target hostname.")

    resolved_ips: list[str] = []
    for entry in addr_info:
        ip_str = entry[4][0]
        # Strip IPv6 scope ID if present (e.g. fe80::1%eth0)
        ip_clean = ip_str.split("%", 1)[0]
        if not _is_public_ip(ip_clean):
            logger.warning("Blocked unsafe resolved IP '%s' for host '%s'", ip_clean, hostname)
            _raise_app_error("URL_BLOCKED", "Access to non-public or restricted network addresses is not allowed.")
        if ip_clean not in resolved_ips:
            resolved_ips.append(ip_clean)

    if not resolved_ips:
        _raise_app_error("URL_FETCH_FAILED", "Could not resolve any usable address for the hostname.")

    return resolved_ips


def _build_pinned_request_url(url: str, pinned_ip: str, port: int) -> str:
    """Replaces hostname with validated IP literal to prevent DNS rebinding."""
    parsed = urlsplit(url)
    ip_obj = ipaddress.ip_address(pinned_ip)
    host_part = f"[{pinned_ip}]" if isinstance(ip_obj, ipaddress.IPv6Address) else pinned_ip
    default_port = 443 if parsed.scheme == "https" else 80
    netloc = host_part if port == default_port else f"{host_part}:{port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path or "/", parsed.query, ""))


def _fetch_html_ssrf_safe(url: str) -> tuple[str, str]:
    """
    Fetches an HTML webpage safely with DNS pinning, manual redirect validation,
    timeouts, content-type verification, and streaming size limits.

    Returns:
        (final_url, html_text)
    """
    timeout_s = _get_int_config("URL_TIMEOUT_S", DEFAULT_URL_TIMEOUT_S)
    max_bytes = _get_int_config("URL_MAX_BYTES", DEFAULT_URL_MAX_BYTES)
    max_redirects = _get_int_config("URL_MAX_REDIRECTS", DEFAULT_URL_MAX_REDIRECTS)

    current_url = url
    initial_scheme: str | None = None
    redirects_followed = 0
    timeout = httpx.Timeout(timeout_s, connect=timeout_s, read=timeout_s)

    with httpx.Client(follow_redirects=False, timeout=timeout, trust_env=False) as client:
        while True:
            normalized_url, scheme, hostname, port, netloc = _validate_url_syntax(current_url)
            if initial_scheme is None:
                initial_scheme = scheme
            elif initial_scheme == "https" and scheme == "http":
                _raise_app_error("URL_BLOCKED", "HTTPS to HTTP redirect downgrade is not allowed.")

            validated_ips = _resolve_and_validate_host(hostname, port)
            pinned_ip = validated_ips[0]
            pinned_url = _build_pinned_request_url(normalized_url, pinned_ip, port)

            headers = {
                "Host": netloc,
                "User-Agent": "LegalGyaanAI/1.0 (+https://legalgyaan.local)",
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
            }
            extensions = {"sni_hostname": hostname} if scheme == "https" else {}

            try:
                with client.stream("GET", pinned_url, headers=headers, extensions=extensions) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            _raise_app_error("URL_FETCH_FAILED", "Redirect response missing Location header.")
                        redirects_followed += 1
                        if redirects_followed > max_redirects:
                            _raise_app_error(
                                "URL_FETCH_FAILED",
                                f"Too many redirects (exceeded limit of {max_redirects}).",
                            )
                        next_url = urljoin(normalized_url, location)
                        if initial_scheme == "https" and urlsplit(next_url).scheme.lower() == "http":
                            _raise_app_error(
                                "URL_BLOCKED",
                                "HTTPS to HTTP redirect downgrade is not allowed.",
                            )
                        current_url = next_url
                        continue

                    if resp.status_code >= 400:
                        logger.warning("HTTP error %s fetching URL %s", resp.status_code, normalized_url)
                        _raise_app_error(
                            "URL_FETCH_FAILED",
                            f"Failed to fetch webpage (HTTP status {resp.status_code}).",
                        )

                    content_type = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                    if content_type not in ALLOWED_CONTENT_TYPES:
                        _raise_app_error(
                            "URL_NOT_HTML",
                            "Target URL did not return an HTML webpage.",
                        )

                    content_length = resp.headers.get("content-length")
                    if content_length:
                        try:
                            if int(content_length) > max_bytes:
                                _raise_app_error(
                                    "URL_TOO_LARGE",
                                    f"Webpage exceeds maximum size limit of {max_bytes} bytes.",
                                )
                        except ValueError:
                            pass

                    chunks = bytearray()
                    for chunk in resp.iter_bytes():
                        chunks.extend(chunk)
                        if len(chunks) > max_bytes:
                            _raise_app_error(
                                "URL_TOO_LARGE",
                                f"Webpage exceeds maximum size limit of {max_bytes} bytes.",
                            )

                    encoding = resp.encoding or "utf-8"
                    try:
                        html_text = bytes(chunks).decode(encoding, errors="replace")
                    except LookupError:
                        html_text = bytes(chunks).decode("utf-8", errors="replace")

                    return normalized_url, html_text

            except httpx.TimeoutException as exc:
                logger.warning("Timeout fetching URL %s: %s", normalized_url, exc)
                _raise_app_error("URL_FETCH_FAILED", "Timed out while connecting to the target URL.")
            except httpx.HTTPError as exc:
                logger.warning("HTTP connection error fetching URL %s: %s", normalized_url, exc)
                _raise_app_error("URL_FETCH_FAILED", "Failed to connect to the target URL.")


def _extract_html_content(html_text: str) -> tuple[str, str | None]:
    """Extracts page title and readable main text from HTML."""
    title: str | None = None
    try:
        soup = BeautifulSoup(html_text, "html.parser")
        if soup.title and soup.title.string:
            t = soup.title.string.strip()
            if t:
                title = t
    except Exception as exc:
        logger.warning("HTML title parse warning: %s", exc)
        soup = None

    extracted: str | None = None
    try:
        extracted = trafilatura.extract(
            html_text,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
    except Exception as exc:
        logger.warning("Trafilatura extraction error: %s", exc)
        extracted = None

    if not extracted or not extracted.strip():
        if soup is None:
            _raise_app_error("EXTRACTION_FAILED", "Failed to parse HTML content.")
        for tag in soup(["head", "script", "style", "noscript", "nav", "header", "footer", "aside"]):
            tag.decompose()
        target = soup.body if soup.body is not None else soup
        extracted = target.get_text(separator="\n")

    max_chars = _get_int_config("MAX_PASTE_CHARS", DEFAULT_MAX_EXTRACTED_CHARS)
    if len(extracted) > max_chars:
        _raise_app_error(
            "URL_TOO_LARGE",
            f"Extracted webpage text exceeds maximum limit of {max_chars} characters.",
        )

    clean_text = normalize_text(extracted)
    return clean_text, title


def load_url(url: str) -> tuple[list[Document], list[str]]:
    """
    Validates a URL, fetches HTML safely with SSRF & DNS-rebinding protections,
    extracts readable text, and returns LangChain Documents ready for ingest_documents().
    """
    final_url, html_text = _fetch_html_ssrf_safe(url)
    clean_text, title = _extract_html_content(html_text)
    hostname = (urlsplit(final_url).hostname or "").lower()

    doc = Document(
        page_content=clean_text,
        metadata={
            "source": final_url,
            "source_type": "url",
            "source_name": title or hostname,
            "url": final_url,
            "title": title,
            "file_type": "html",
            "start_index": 0,
        },
    )
    return [doc], []

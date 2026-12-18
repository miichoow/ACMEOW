"""HTTP client wrapper for ACME protocol communication.

Provides a configured requests session with JWS signing support
for authenticated ACME requests, including retry with exponential backoff.
"""

from __future__ import annotations

import logging
import random
import re
import ssl
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from importlib import metadata
from typing import Any
from urllib.parse import urljoin

import requests
import urllib3
from cryptography.hazmat.primitives.asymmetric import ec
from requests.adapters import HTTPAdapter
from requests.utils import parse_header_links

from acmeow._internal.crypto import sign_es256
from acmeow._internal.encoding import base64url_encode, base64url_encode_json
from acmeow._internal.hooks import HookEvent, emit_hook
from acmeow.exceptions import AcmeNetworkError, AcmeRateLimitError, AcmeServerError

logger = logging.getLogger(__name__)


def user_agent() -> str:
    """User-Agent value naming this library and the HTTP client underneath.

    RFC 8555 section 6.1: the header "SHOULD include the name and version of
    the ACME software in addition to the name and version of the underlying
    HTTP client software".
    """
    try:
        version = metadata.version("acmeow")
    except metadata.PackageNotFoundError:
        version = "unknown"
    return f"acmeow/{version} {requests.utils.default_user_agent()}"


def _make_no_verify_ctx() -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


class _NoVerifyAdapter(HTTPAdapter):
    """HTTPAdapter that forces SSL verification off through CONNECT proxies.

    With requests 2.34+ / urllib3 2.x, setting session.verify=False does not
    propagate an ssl_context to the ProxyManager, so the environment's default
    SSLContext (which validates certificates) is used for the tunnelled
    connection. Three overrides are required to cover both proxied and direct
    paths:

    * send         — ensures verify=False reaches every code path in the base
    * proxy_manager_for — bakes the non-verifying context into the ProxyManager
    * init_poolmanager  — bakes it into the direct-connection PoolManager
    """

    def send(self, request: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        kwargs["verify"] = False
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        return super().send(request, **kwargs)

    def proxy_manager_for(self, proxy: str, **proxy_kwargs: Any) -> Any:
        proxy_kwargs["ssl_context"] = _make_no_verify_ctx()
        return super().proxy_manager_for(proxy, **proxy_kwargs)  # type: ignore[no-untyped-call, unused-ignore]

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        kwargs["ssl_context"] = _make_no_verify_ctx()
        super().init_poolmanager(*args, **kwargs)  # type: ignore[no-untyped-call, unused-ignore]


_DELAY_SECONDS_RE = re.compile(r"[0-9]+")

# RFC 8555 section 6.5.1: a Replay-Nonce is base64url without padding.
_NONCE_RE = re.compile(r"[A-Za-z0-9_-]+")


def _valid_nonce(value: object) -> str | None:
    """Return the nonce if it is a well-formed Replay-Nonce value, else None."""
    if isinstance(value, str) and _NONCE_RE.fullmatch(value):
        return value
    return None


def parse_retry_after(value: object, now: datetime | None = None) -> float | None:
    """Parse a ``Retry-After`` header value (RFC 9110 section 10.2.3).

    The value is either ``delay-seconds`` (``1*DIGIT``) or an ``HTTP-date``.

    Args:
        value: Raw header value. Anything that is not a string is ignored.
        now: Current time, for testing. Defaults to the current UTC time.

    Returns:
        The delay in seconds (never negative), or None if the value is absent
        or malformed. A date in the past gives 0.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if _DELAY_SECONDS_RE.fullmatch(text):
        return float(text)
    try:
        moment = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    return max(0.0, (moment - current).total_seconds())


def parse_alternate_links(header: object, base_url: str | None = None) -> list[str]:
    """Extract the ``rel="alternate"`` targets of a ``Link`` header.

    RFC 8288 section 3 lets a ``rel`` value be a bare token or a quoted string,
    and section 3.3 makes the parameter name and relation types
    case-insensitive and allows several space-separated relation types in one
    quoted value. Target URIs may be relative references.

    Args:
        header: Raw ``Link`` header value (may combine several link-values).
        base_url: URL the header was received from, to resolve relative targets.

    Returns:
        Absolute URLs of the alternate links, in header order.
    """
    if not isinstance(header, str) or not header.strip():
        return []
    urls: list[str] = []
    for link in parse_header_links(header):
        rel = next((v for k, v in link.items() if k.lower() == "rel"), "")
        if "alternate" in rel.lower().split():
            urls.append(urljoin(base_url or "", link["url"]))
    return urls


# HTTP status codes that trigger retry
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

# Default retry configuration
DEFAULT_MAX_RETRIES = 5
DEFAULT_RETRY_DELAY = 1.0  # seconds
DEFAULT_RETRY_MAX_DELAY = 60.0  # seconds
DEFAULT_RETRY_MULTIPLIER = 2.0


def _emit(event: HookEvent, **data: Any) -> None:
    """Emit a hook event. Payloads hold only URLs and status codes."""
    emit_hook(event, data)


class RetryConfig:
    """Configuration for retry behavior with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts. Default 5.
        initial_delay: Initial delay between retries in seconds. Default 1.0.
        max_delay: Maximum delay between retries in seconds. Default 60.0.
        multiplier: Multiplier for exponential backoff. Default 2.0.
        jitter: Whether to add random jitter to delays. Default True.
    """

    def __init__(
        self,
        max_retries: int = DEFAULT_MAX_RETRIES,
        initial_delay: float = DEFAULT_RETRY_DELAY,
        max_delay: float = DEFAULT_RETRY_MAX_DELAY,
        multiplier: float = DEFAULT_RETRY_MULTIPLIER,
        jitter: bool = True,
    ) -> None:
        self.max_retries = max_retries
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.multiplier = multiplier
        self.jitter = jitter

    def get_delay(self, attempt: int) -> float:
        """Calculate delay for a given retry attempt.

        Args:
            attempt: The retry attempt number (0-based).

        Returns:
            Delay in seconds before the next retry.
        """
        delay = self.initial_delay * (self.multiplier ** attempt)
        delay = min(delay, self.max_delay)

        if self.jitter:
            # Add up to 25% random jitter
            delay = delay * (0.75 + random.random() * 0.5)

        return delay


class AcmeHttpClient:
    """HTTP client for ACME protocol communication.

    Handles nonce management, JWS signing, error handling, and automatic
    retry with exponential backoff for all ACME server communication.

    Args:
        proxy_url: URL to the proxy. Default None.
        verify_ssl: Whether to verify SSL certificates. ``True`` uses the
            default CA bundle, ``False`` disables verification (e.g. Burp
            proxy), or a path string to a custom CA bundle (e.g. exported
            Burp CA cert). Default True.
        timeout: Request timeout in seconds. Default 30.
        retry_config: Retry configuration. Default uses standard backoff.
    """
    def __init__(
        self,
        proxy_url: str | None = None,
        verify_ssl: bool | str = True,
        timeout: int = 30,
        retry_config: RetryConfig | None = None,
    ) -> None:
        self._session = requests.Session()
        self._session.headers["User-Agent"] = user_agent()
        # RFC 8555 section 6.1: lets the server localize error messages.
        self._session.headers["Accept-Language"] = "en"
        if proxy_url:
            self._session.proxies = {
                "http": proxy_url,
                "https": proxy_url,
            }
        if verify_ssl is False:
            # urllib3 2.x does not honour session.verify=False through a CONNECT
            # proxy — mount an adapter that injects an explicit non-verifying
            # SSLContext so interception proxies (e.g. Burp) work correctly.
            adapter = _NoVerifyAdapter()
            self._session.mount("https://", adapter)
            self._session.mount("http://", adapter)
        self._session.verify = verify_ssl
        # Also passed on every request: requests lets REQUESTS_CA_BUNDLE override
        # session.verify, which would silently ignore an explicit CA bundle path.
        self._verify = verify_ssl
        self._timeout = timeout
        self._retry_config = retry_config or RetryConfig()
        self._nonce: str | None = None
        self._nonce_lock = threading.Lock()
        self._new_nonce_url: str | None = None

    @property
    def retry_config(self) -> RetryConfig:
        """Current retry configuration."""
        return self._retry_config

    def set_nonce_url(self, url: str) -> None:
        """Set the URL for fetching new nonces.

        Args:
            url: The newNonce endpoint URL from the ACME directory.
        """
        self._new_nonce_url = url

    def _get_nonce(self) -> str:
        """Get a nonce for the next request.

        Thread-safe nonce management. Returns cached nonce if available,
        otherwise fetches a new one from the server.

        Returns:
            Nonce string for replay protection.

        Raises:
            AcmeNetworkError: If nonce cannot be fetched.
        """
        with self._nonce_lock:
            if self._nonce is not None:
                nonce = self._nonce
                self._nonce = None
                return nonce

        return self._fetch_nonce()

    def _fetch_nonce(self) -> str:
        """Fetch a fresh nonce from the ACME server.

        Returns:
            New nonce string.

        Raises:
            AcmeNetworkError: If nonce cannot be fetched.
        """
        if not self._new_nonce_url:
            raise AcmeNetworkError("Nonce URL not configured")

        try:
            response = self._session.head(
                self._new_nonce_url, timeout=self._timeout, verify=self._verify
            )
            response.raise_for_status()
            nonce = _valid_nonce(response.headers.get("Replay-Nonce"))
            if not nonce:
                raise AcmeNetworkError("Server did not return a valid Replay-Nonce header")
            return nonce
        except requests.RequestException as e:
            raise AcmeNetworkError(f"Failed to fetch nonce: {e}", e) from e

    def _update_nonce(self, response: requests.Response) -> None:
        """Update cached nonce from response headers.

        Args:
            response: HTTP response from ACME server.
        """
        # RFC 8555 section 6.5.1: "Clients MUST ignore invalid Replay-Nonce values."
        nonce = _valid_nonce(response.headers.get("Replay-Nonce"))
        if nonce:
            with self._nonce_lock:
                self._nonce = nonce

    def _should_retry(self, response: requests.Response | None, exception: Exception | None) -> bool:
        """Determine if a request should be retried.

        Args:
            response: HTTP response if available.
            exception: Exception if request failed.

        Returns:
            True if the request should be retried.
        """
        if exception is not None:
            # Retry on connection errors
            return isinstance(exception, (
                requests.ConnectionError,
                requests.Timeout,
            ))

        if response is not None and response.status_code in RETRYABLE_STATUS_CODES:
            # A 500 with an RFC 8555 problem body is a server-reported policy or
            # configuration error (e.g. "domain not authorized"), not a transient
            # network failure.  Don't retry — let _handle_error_response raise
            # AcmeServerError immediately with the actual upstream detail.
            if response.status_code == 500:
                ct = response.headers.get("Content-Type", "")
                if "application/problem+json" in ct:
                    return False
            return True

        return False

    def _emit_retry(
        self,
        method: str,
        url: str,
        status_code: int | None,
        delay: float,
        attempt: int,
    ) -> None:
        """Tell hooks a request is being retried (and rate limited, on 429)."""
        _emit(
            HookEvent.RETRY,
            method=method,
            url=url,
            status_code=status_code,
            delay=delay,
            attempt=attempt + 1,
        )
        if status_code == 429:
            _emit(HookEvent.RATE_LIMITED, url=url, retry_after=delay)

    def _get_retry_after(self, response: requests.Response) -> float | None:
        """Extract Retry-After header value.

        Args:
            response: HTTP response.

        Returns:
            Delay in seconds, or None if header not present.
        """
        return parse_retry_after(response.headers.get("Retry-After"))

    def _retry_delay(self, response: requests.Response, attempt: int) -> float:
        """Delay before retrying: the server's Retry-After, else backoff."""
        retry_after = self._get_retry_after(response)
        if retry_after is not None:
            return retry_after
        return self._retry_config.get_delay(attempt)

    def _retry_after_too_long(self, response: requests.Response) -> bool:
        """Whether the server asks for a wait beyond ``max_delay``.

        RFC 8555 section 6.6 and RFC 9110 section 10.2.3: a request must not be
        sent again before the time given in Retry-After. Waiting that long inside
        a retry loop is not reasonable, so the error is reported to the caller
        instead of being retried early.
        """
        retry_after = self._get_retry_after(response)
        return retry_after is not None and retry_after > self._retry_config.max_delay

    def get(self, url: str) -> requests.Response:
        """Make an unauthenticated GET request with retry.

        Args:
            url: URL to fetch.

        Returns:
            HTTP response.

        Raises:
            AcmeNetworkError: If request fails after all retries.
        """
        last_exception: Exception | None = None
        last_response: requests.Response | None = None

        for attempt in range(self._retry_config.max_retries + 1):
            try:
                _emit(HookEvent.REQUEST_STARTED, method="GET", url=url)
                response = self._session.get(url, timeout=self._timeout, verify=self._verify)
                self._update_nonce(response)
                _emit(
                    HookEvent.REQUEST_COMPLETED,
                    method="GET",
                    url=url,
                    status_code=response.status_code,
                )

                if not self._should_retry(response, None):
                    return response

                # Track the last retryable response for error reporting on exhaustion
                last_response = response

                # No attempt left: report now instead of waiting for nothing.
                if attempt >= self._retry_config.max_retries or self._retry_after_too_long(
                    response
                ):
                    break

                delay = self._retry_delay(response, attempt)
                self._emit_retry("GET", url, response.status_code, delay, attempt)

                logger.warning(
                    "GET %s returned %d, retrying in %.1fs (attempt %d/%d)",
                    url,
                    response.status_code,
                    delay,
                    attempt + 1,
                    self._retry_config.max_retries + 1,
                )
                time.sleep(delay)

            except requests.RequestException as e:
                last_exception = e

                if not self._should_retry(None, e):
                    raise AcmeNetworkError(f"GET request failed: {e}", e) from e

                if attempt < self._retry_config.max_retries:
                    delay = self._retry_config.get_delay(attempt)
                    self._emit_retry("GET", url, None, delay, attempt)
                    logger.warning(
                        "GET %s failed: %s, retrying in %.1fs (attempt %d/%d)",
                        url,
                        e,
                        delay,
                        attempt + 1,
                        self._retry_config.max_retries + 1,
                    )
                    time.sleep(delay)

        # All retries exhausted — raise with detail from the last response if available
        if last_response is not None and last_response.status_code >= 400:
            self._handle_error_response(last_response)

        if last_exception:
            raise AcmeNetworkError(
                f"GET request failed after {self._retry_config.max_retries + 1} attempts: {last_exception}",
                last_exception,
            ) from last_exception

        raise AcmeNetworkError(f"GET request failed after {self._retry_config.max_retries + 1} attempts")

    def post(
        self,
        url: str,
        payload: dict[str, Any] | str,
        key: ec.EllipticCurvePrivateKey,
        jwk: dict[str, str] | None = None,
        kid: str | None = None,
    ) -> requests.Response:
        """Make a signed POST request to the ACME server with retry.

        Creates a JWS-signed request with the provided payload and
        either a JWK (for new account) or KID (for existing account).

        Args:
            url: URL to post to.
            payload: Request payload (dict or empty string for POST-as-GET).
            key: Account private key for signing.
            jwk: JWK for new account requests (mutually exclusive with kid).
            kid: Account URL for existing account requests.

        Returns:
            HTTP response.

        Raises:
            AcmeNetworkError: If request fails after all retries.
            AcmeServerError: If server returns an error response.
            AcmeRateLimitError: If rate limited and retries exhausted.
        """
        if not jwk and not kid:
            raise AcmeNetworkError("Either jwk or kid must be provided")

        last_exception: Exception | None = None
        last_response: requests.Response | None = None

        for attempt in range(self._retry_config.max_retries + 1):
            try:
                # Get fresh nonce for each attempt. A failed nonce fetch is a
                # transient failure like any other: retry it, do not abort.
                try:
                    nonce = self._get_nonce()
                except AcmeNetworkError as e:
                    if not self._new_nonce_url:
                        raise
                    last_exception = e
                    last_response = None
                    if attempt < self._retry_config.max_retries:
                        delay = self._retry_config.get_delay(attempt)
                        self._emit_retry("POST", url, None, delay, attempt)
                        logger.warning(
                            "POST %s: %s, retrying in %.1fs (attempt %d/%d)",
                            url,
                            e,
                            delay,
                            attempt + 1,
                            self._retry_config.max_retries + 1,
                        )
                        time.sleep(delay)
                    continue

                # Build protected header
                protected: dict[str, Any] = {
                    "alg": "ES256",
                    "nonce": nonce,
                    "url": url,
                }

                if jwk:
                    protected["jwk"] = jwk
                else:
                    protected["kid"] = kid

                # Encode protected header and payload
                protected_b64 = base64url_encode_json(protected)
                payload_b64 = "" if payload == "" else base64url_encode_json(payload)

                # Sign
                signing_input = f"{protected_b64}.{payload_b64}".encode("ascii")
                signature = sign_es256(key, signing_input)
                signature_b64 = base64url_encode(signature)

                # Build JWS
                jws = {
                    "protected": protected_b64,
                    "payload": payload_b64,
                    "signature": signature_b64,
                }

                _emit(HookEvent.REQUEST_STARTED, method="POST", url=url)
                response = self._session.post(
                    url,
                    json=jws,
                    headers={"Content-Type": "application/jose+json"},
                    timeout=self._timeout,
                    verify=self._verify,
                )
                self._update_nonce(response)
                last_response = response
                _emit(
                    HookEvent.REQUEST_COMPLETED,
                    method="POST",
                    url=url,
                    status_code=response.status_code,
                )

                # Check if we should retry
                if self._should_retry(response, None):
                    # No attempt left: report now instead of waiting for nothing.
                    if attempt >= self._retry_config.max_retries or self._retry_after_too_long(
                        response
                    ):
                        break

                    delay = self._retry_delay(response, attempt)
                    self._emit_retry("POST", url, response.status_code, delay, attempt)

                    logger.warning(
                        "POST %s returned %d, retrying in %.1fs (attempt %d/%d)",
                        url,
                        response.status_code,
                        delay,
                        attempt + 1,
                        self._retry_config.max_retries + 1,
                    )
                    time.sleep(delay)
                    continue

                # Check for error response
                if response.status_code >= 400:
                    # RFC 8555 §6.5: badNonce must be retried with the fresh nonce
                    # the server returned (already cached by _update_nonce above).
                    if (
                        response.status_code == 400
                        and attempt < self._retry_config.max_retries
                        and self._is_bad_nonce(response)
                    ):
                        self._emit_retry("POST", url, 400, 0.0, attempt)
                        logger.warning(
                            "POST %s: badNonce on attempt %d/%d, retrying with fresh nonce",
                            url,
                            attempt + 1,
                            self._retry_config.max_retries + 1,
                        )
                        continue
                    self._handle_error_response(response)

                return response

            except (AcmeServerError, AcmeRateLimitError):
                # Don't retry ACME errors (except rate limits handled above)
                raise

            except requests.RequestException as e:
                last_exception = e

                if not self._should_retry(None, e):
                    raise AcmeNetworkError(f"POST request failed: {e}", e) from e

                if attempt < self._retry_config.max_retries:
                    delay = self._retry_config.get_delay(attempt)
                    self._emit_retry("POST", url, None, delay, attempt)
                    logger.warning(
                        "POST %s failed: %s, retrying in %.1fs (attempt %d/%d)",
                        url,
                        e,
                        delay,
                        attempt + 1,
                        self._retry_config.max_retries + 1,
                    )
                    time.sleep(delay)

        # All retries exhausted — raise with detail from the last response if available
        if last_response is not None and last_response.status_code >= 400:
            self._handle_error_response(last_response)

        if last_exception:
            raise AcmeNetworkError(
                f"POST request failed after {self._retry_config.max_retries + 1} attempts: {last_exception}",
                last_exception,
            ) from last_exception

        raise AcmeNetworkError(f"POST request failed after {self._retry_config.max_retries + 1} attempts")

    def post_as_get(
        self,
        url: str,
        key: ec.EllipticCurvePrivateKey,
        kid: str,
    ) -> requests.Response:
        """Make a POST-as-GET request to the ACME server.

        POST-as-GET is used to fetch resources that require authentication
        but don't require a payload (e.g., fetching authorizations).

        Args:
            url: URL to fetch.
            key: Account private key for signing.
            kid: Account URL.

        Returns:
            HTTP response.
        """
        return self.post(url, "", key, kid=kid)

    @staticmethod
    def _problem(response: requests.Response) -> dict[str, Any] | None:
        """The RFC 7807 problem document of a response, or None.

        A body that is not JSON, or JSON that is not an object (``[]``,
        ``"text"``), is no problem document.
        """
        try:
            data = response.json()
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    @classmethod
    def _is_bad_nonce(cls, response: requests.Response) -> bool:
        problem = cls._problem(response)
        error_type = problem.get("type") if problem else None
        return isinstance(error_type, str) and "badNonce" in error_type

    def _handle_error_response(self, response: requests.Response) -> None:
        """Parse and raise an exception for ACME error responses.

        Args:
            response: HTTP response with error status.

        Raises:
            AcmeServerError: With parsed error details.
            AcmeRateLimitError: If rate limited (429).
        """
        problem = self._problem(response)
        if problem is None:
            # Not a problem document: report the raw body.
            if response.status_code == 429:
                raise AcmeRateLimitError(
                    response.text or "Rate limited",
                    self._get_retry_after(response),
                )
            raise AcmeServerError(
                response.status_code,
                "unknown",
                response.text or "Unknown error",
            )

        raw_type = problem.get("type")
        error_type = raw_type if isinstance(raw_type, str) else "unknown"
        raw_detail = problem.get("detail")
        detail = raw_detail if isinstance(raw_detail, str) else "No details provided"

        logger.error(
            "ACME server error: status=%d type=%s detail=%s",
            response.status_code,
            error_type,
            detail,
        )

        # Check for rate limit error
        if response.status_code == 429 or "rateLimited" in error_type:
            retry_after = self._get_retry_after(response)
            _emit(
                HookEvent.RATE_LIMITED,
                url=getattr(response, "url", None),
                retry_after=retry_after,
            )
            raise AcmeRateLimitError(detail, retry_after)

        raise AcmeServerError(response.status_code, error_type, detail)

    def close(self) -> None:
        """Close the HTTP session."""
        self._session.close()

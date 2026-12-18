"""Main ACME client implementation.

Provides the AcmeClient class for automated certificate management
using the ACME protocol (RFC 8555).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cryptography import x509
from cryptography.hazmat.primitives import serialization

from acmeow._internal.crypto import (
    create_csr,
    generate_private_key,
    get_key_authorization,
    serialize_private_key,
)
from acmeow._internal.dns import DnsConfig, DnsVerifier
from acmeow._internal.encoding import base64url_encode, base64url_encode_json
from acmeow._internal.hooks import HookEvent, emit_hook
from acmeow._internal.http import (
    AcmeHttpClient,
    RetryConfig,
    parse_alternate_links,
    parse_retry_after,
)
from acmeow.ari import RenewalInfo, compute_cert_id, is_certificate_expired
from acmeow.enums import (
    AuthorizationStatus,
    ChallengeType,
    IdentifierType,
    KeyType,
    OrderStatus,
    RevocationReason,
)
from acmeow.exceptions import (
    AcmeAuthenticationError,
    AcmeAuthorizationError,
    AcmeCertificateError,
    AcmeConfigurationError,
    AcmeDnsError,
    AcmeNetworkError,
    AcmeOrderError,
    AcmeRateLimitError,
    AcmeServerError,
    AcmeTimeoutError,
)
from acmeow.handlers.base import ChallengeHandler
from acmeow.handlers.dns_persist import (
    WILDCARD_POLICY,
    DnsPersistHandler,
    build_record_value,
    compute_account_digest,
    ip_validation_domain_name,
    reverse_zone_domain_name,
    select_issuer_domain_name,
    validation_domain_name,
)
from acmeow.models.account import Account, mailto_uri
from acmeow.models.authorization import Authorization
from acmeow.models.identifier import Identifier
from acmeow.models.order import Order

logger = logging.getLogger(__name__)

# ARI certificate ID: base64url(AKI keyIdentifier) "." base64url(serial)
_CERT_ID_RE = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


# RFC 8555 section 7.1.6: an authorization in one of these states can never
# become valid again.
_FINAL_FAILED_AUTHZ_STATUSES = frozenset(
    {
        AuthorizationStatus.INVALID,
        AuthorizationStatus.DEACTIVATED,
        AuthorizationStatus.EXPIRED,
        AuthorizationStatus.REVOKED,
    }
)


# Bounds for a server-suggested polling delay (Retry-After): never busy-loop,
# never stall for longer than a day between polls. RFC 8555 sections 7.1.6 and
# 7.4 tell the client to poll "after the time given in the Retry-After header",
# so the server's interval is honoured in full up to that generous bound;
# a shorter cap would poll before the time the server asked for.
_MIN_POLL_DELAY = 1.0
_MAX_POLL_DELAY = 86400.0


def _poll_delay(default: float, retry_after: float | None) -> float:
    """Seconds to wait before the next poll.

    RFC 8555 sections 7.4 and 7.5.1: the server may suggest a polling interval
    with Retry-After. It is followed, within sane bounds; ``default`` is used
    when the server gave none.
    """
    if retry_after is None:
        return default
    return min(max(retry_after, _MIN_POLL_DELAY), _MAX_POLL_DELAY)


@dataclass
class _PersistPlan:
    """A DNS-PERSIST-01 record to publish at one Validation Domain Name.

    Several authorizations can map to a single validation name, so their
    requirements are merged here before the record is built.
    """

    domain: str
    issuer: str
    wildcard: bool


class AcmeClient:
    """ACME protocol client for automated certificate management.

    Implements the ACME protocol (RFC 8555) for obtaining SSL/TLS
    certificates from ACME-compliant certificate authorities like
    Let's Encrypt.

    Args:
        server_url: ACME server directory URL. Must be ``https``.
        email: Account email address. ``None`` or an empty string registers the
            account without a contact (optional per RFC 8555 section 7.3).
        storage_path: Directory for storing account and certificate data.
        proxy_url: URL to the proxy. Default None.
        verify_ssl: Whether to verify SSL certificates. ``True`` uses the
            default CA bundle, ``False`` disables verification (e.g. Burp
            proxy), or a path string to a custom CA bundle (e.g. exported
            Burp CA cert). Default True.
        timeout: Request timeout in seconds. Default 30.
        retry_config: Retry configuration for transient failures.
        order_ready_timeout: Maximum seconds to wait for the upstream CA to
            transition an order from ``pending`` to ``ready`` after
            authorization validation. Polled every 2 seconds. Default 30.

    Example:
        >>> client = AcmeClient(  # doctest: +SKIP
        ...     server_url="https://acme-staging-v02.api.letsencrypt.org/directory",
        ...     email="admin@example.com",
        ...     storage_path=Path("./acme_data"),
        ... )
        >>> client.create_account()  # doctest: +SKIP
        >>> order = client.create_order([Identifier.dns("example.com")])  # doctest: +SKIP
        >>> # Complete challenges...
        >>> client.finalize_order(KeyType.EC256)  # doctest: +SKIP
        >>> cert, key = client.get_certificate()  # doctest: +SKIP

    Raises:
        AcmeConfigurationError: If configuration is invalid, including a
            ``server_url`` that is not ``https``.
        AcmeNetworkError: If server communication fails.
    """

    def __init__(
        self,
        server_url: str,
        email: str | None,
        storage_path: Path | str,
        proxy_url: str | None = None,
        verify_ssl: bool | str = True,
        timeout: int = 30,
        retry_config: RetryConfig | None = None,
        order_ready_timeout: int = 30,
    ) -> None:
        # RFC 8555 section 6.1: "Use of HTTPS is REQUIRED."
        if urlsplit(server_url).scheme.lower() != "https":
            raise AcmeConfigurationError(
                f"ACME server URL must use https (RFC 8555 section 6.1): {server_url!r}"
            )
        self._server_url = server_url
        self._email = email or None
        self._storage_path = Path(storage_path)
        self._verify_ssl = verify_ssl
        self._order_ready_timeout = order_ready_timeout

        # HTTP client with retry support
        self._http = AcmeHttpClient(
            proxy_url=proxy_url,
            verify_ssl=verify_ssl,
            timeout=timeout,
            retry_config=retry_config,
        )

        # ACME directory endpoints
        self._directory: dict[str, Any] = {}

        # Account
        self._account: Account | None = None

        # Current order
        self._order: Order | None = None
        # Whether the current order is saved to disk (create_order(save=...)).
        # An order that is not saved must never touch the saved one, nor its key.
        self._persist_order = True
        self._memory_key_pem: str | None = None

        # External Account Binding (EAB)
        self._eab_kid: str | None = None
        self._eab_hmac_key: bytes | None = None

        # DNS verification
        self._dns_config: DnsConfig | None = None


        # Fetch directory on initialization
        self._fetch_directory()

    def _emit(self, event: HookEvent, **data: Any) -> None:
        """Emit a hook event. Payloads never carry keys, tokens or key authorizations."""
        emit_hook(event, data, client=self)

    @property
    def server_url(self) -> str:
        """ACME server directory URL."""
        return self._server_url

    @property
    def email(self) -> str | None:
        """Account email address, or None if the account has no contact."""
        return self._email

    @property
    def account(self) -> Account | None:
        """Current account, or None if not created."""
        return self._account

    @property
    def order(self) -> Order | None:
        """Current order, or None if not created."""
        return self._order

    def set_dns_config(self, config: DnsConfig) -> None:
        """Set DNS verification configuration.

        When configured, DNS propagation is verified before notifying the
        ACME server during DNS-01 challenges.

        Args:
            config: DNS verification configuration.
        """
        self._dns_config = config
        logger.info("DNS verification configured with %d nameservers", len(config.nameservers))

    def set_external_account_binding(self, kid: str, hmac_key: str) -> None:
        """Set External Account Binding (EAB) credentials.

        Some ACME servers require EAB to link the ACME account to an
        existing account in an external system.

        Args:
            kid: Key identifier from the CA.
            hmac_key: Base64url-encoded HMAC key from the CA.
        """
        from acmeow._internal.encoding import base64url_decode

        self._eab_kid = kid
        self._eab_hmac_key = base64url_decode(hmac_key)
        logger.info("External Account Binding configured with kid: %s", kid)

    def _fetch_directory(self) -> None:
        """Fetch ACME directory from server.

        Raises:
            AcmeNetworkError: If directory cannot be fetched.
        """
        logger.info("Fetching ACME directory from %s", self._server_url)
        response = self._http.get(self._server_url)
        if response.status_code >= 400:
            # Report the server's own error, not a missing newNonce URL.
            self._http._handle_error_response(response)

        try:
            self._directory = response.json()
        except ValueError as e:
            raise AcmeNetworkError(f"Invalid directory response: {e}", e) from e

        # Configure nonce URL
        new_nonce_url = self._directory.get("newNonce")
        if not new_nonce_url:
            raise AcmeNetworkError("Directory missing newNonce URL")
        self._http.set_nonce_url(new_nonce_url)

        logger.debug("ACME directory: %s", self._directory)

    def create_account(self, terms_agreed: bool = False) -> Account:
        """Create or retrieve an ACME account.

        Creates a new account if one doesn't exist, or retrieves the
        existing account if already registered.

        RFC 8555 section 7.3: clients SHOULD NOT agree to the terms of service
        by default, so agreement is never implied. When the server publishes
        terms (``meta.termsOfService``), pass ``terms_agreed=True`` only once
        the user has accepted them (see :attr:`terms_of_service`).

        Args:
            terms_agreed: Whether the user agrees to the CA's terms of service.
                Required to create an account on a server that publishes terms.
                Not needed to load an account that already exists.

        Returns:
            The Account object.

        Raises:
            AcmeAuthenticationError: If account creation fails.
            AcmeConfigurationError: If the server publishes terms of service
                and ``terms_agreed`` is not True.
        """
        # Initialize account
        self._account = Account(
            email=self._email,
            storage_path=self._storage_path,
            server_url=self._server_url,
        )

        # Check if account already exists and is valid
        if self._account.is_valid:
            # The stored contact wins: it may have been changed by update_account.
            self._email = self._account.email
            logger.info("Using existing account: %s", self._account.uri)
            self._emit(HookEvent.ACCOUNT_LOADED, email=self._email, uri=self._account.uri)
            # Try to load any saved order
            self._load_order()
            return self._account

        terms_url = self.terms_of_service
        if terms_url and not terms_agreed:
            raise AcmeConfigurationError(
                "The server requires agreement to its terms of service "
                f"({terms_url}); pass terms_agreed=True once the user accepted them "
                "(RFC 8555 section 7.3)"
            )

        # Create new key if needed
        if not self._account.has_key:
            if not self._account.key_path.exists():
                self._account.create_key()
            else:
                raise AcmeAuthenticationError(
                    f"Account key {self._account.key_path} exists but cannot be read; "
                    "repair it or remove the account directory to register a new account"
                )

        # Build registration payload
        payload: dict[str, Any] = {}
        if terms_agreed:
            payload["termsOfServiceAgreed"] = True
        # RFC 8555 section 7.3: "contact" is optional.
        if self._account.contact is not None:
            payload["contact"] = [self._account.contact]

        # Add EAB if required
        if self._is_eab_required():
            if not self._eab_kid or not self._eab_hmac_key:
                raise AcmeConfigurationError(
                    "External Account Binding required but not configured"
                )
            payload["externalAccountBinding"] = self._create_eab_payload()

        # Register account
        new_account_url = self._directory.get("newAccount")
        if not new_account_url:
            raise AcmeNetworkError("Directory missing newAccount URL")

        logger.info("Creating account for %s", self._email or "(no contact)")
        response = self._http.post(
            new_account_url,
            payload,
            self._account.key,
            jwk=self._account.jwk,
        )

        # Get account URL from Location header
        account_uri = response.headers.get("Location")
        if not account_uri:
            raise AcmeAuthenticationError("Server did not return account URL")

        # Parse response
        data = response.json()
        status = data.get("status", "valid")

        # Save account
        self._account.save(account_uri, status)
        logger.info("Account created: %s (status: %s)", account_uri, status)
        self._emit(HookEvent.ACCOUNT_CREATED, email=self._email, uri=account_uri)

        return self._account

    def _is_eab_required(self) -> bool:
        """Check if External Account Binding is required.

        Returns:
            True if EAB is required by the server.
        """
        meta = self._directory.get("meta", {})
        return bool(meta.get("externalAccountRequired", False))

    def _create_eab_payload(self) -> dict[str, str]:
        """Create External Account Binding JWS payload.

        Returns:
            EAB JWS structure.
        """
        if not self._account or not self._eab_kid or not self._eab_hmac_key:
            raise AcmeConfigurationError("EAB not properly configured")

        # Protected header for EAB (HS256)
        protected = {
            "alg": "HS256",
            "kid": self._eab_kid,
            "url": self._directory["newAccount"],
        }
        protected_b64 = base64url_encode_json(protected)

        # Payload is the account JWK
        payload_b64 = base64url_encode_json(self._account.jwk)

        # Sign with HMAC-SHA256
        signing_input = f"{protected_b64}.{payload_b64}".encode("ascii")
        signature = hmac.new(self._eab_hmac_key, signing_input, hashlib.sha256).digest()
        signature_b64 = base64url_encode(signature)

        return {
            "protected": protected_b64,
            "payload": payload_b64,
            "signature": signature_b64,
        }

    @property
    def terms_of_service(self) -> str | None:
        """URL of the CA's terms of service (directory ``meta``), if published."""
        meta = self._directory.get("meta") or {}
        url = meta.get("termsOfService")
        return url if isinstance(url, str) and url else None

    @property
    def profiles(self) -> dict[str, str]:
        """Certificate profiles advertised by the server.

        Maps profile name to a human-readable description, from the
        directory's ``meta.profiles`` (draft-ietf-acme-profiles). Empty if
        the server does not support profiles.
        """
        meta = self._directory.get("meta") or {}
        profiles = meta.get("profiles") or {}
        return dict(profiles) if isinstance(profiles, dict) else {}

    @property
    def supports_ari(self) -> bool:
        """Whether the server supports ACME Renewal Information (RFC 9773)."""
        return bool(self._directory.get("renewalInfo"))

    def get_renewal_info(self, cert: str | bytes | x509.Certificate) -> RenewalInfo:
        """Fetch ACME Renewal Information for a certificate (RFC 9773).

        Let's Encrypt recommends polling this at least twice a day per
        certificate and renewing once ``RenewalInfo.should_renew()`` is True.
        Honour ``RenewalInfo.retry_after`` when scheduling the next poll.

        Args:
            cert: Certificate PEM (a full chain is fine; the leaf is used) or
                a loaded ``x509.Certificate``.

        Returns:
            The renewal information.

        Raises:
            AcmeConfigurationError: If the server does not support ARI.
            AcmeCertificateError: If the certificate cannot be identified, or
                has expired (RFC 9773 section 4.3 forbids checking it then).
            AcmeServerError: If the server returns an error.
            AcmeNetworkError: If the response is malformed.
        """
        base_url = self._directory.get("renewalInfo")
        if not base_url:
            raise AcmeConfigurationError("Server does not support ACME Renewal Information (ARI)")

        if is_certificate_expired(cert):
            raise AcmeCertificateError(
                "Certificate has expired; RenewalInfo must not be checked for it (RFC 9773 section 4.3)"
            )

        cert_id = compute_cert_id(cert)
        response = self._http.get(f"{base_url.rstrip('/')}/{cert_id}")
        if response.status_code >= 400:
            self._http._handle_error_response(response)

        try:
            data = response.json()
        except ValueError as e:
            raise AcmeNetworkError(f"Invalid renewal info response: {e}", e) from e

        retry_after = parse_retry_after(response.headers.get("Retry-After"))

        info = RenewalInfo.from_dict(data, cert_id, retry_after)
        logger.info(
            "Renewal window for %s: %s -> %s",
            cert_id,
            info.window_start.isoformat(),
            info.window_end.isoformat(),
        )
        if info.explanation_url:
            logger.warning("CA explanation for renewal window: %s", info.explanation_url)
        return info

    def should_renew(self, cert: str | bytes | x509.Certificate) -> bool:
        """Check via ARI whether a certificate should be renewed now.

        Shortcut for ``get_renewal_info(cert).should_renew()``.

        Raises:
            AcmeConfigurationError: If the server does not support ARI.
        """
        return self.get_renewal_info(cert).should_renew()

    def create_order(
        self,
        identifiers: list[Identifier],
        save: bool = True,
        profile: str | None = None,
        replaces: str | bytes | x509.Certificate | None = None,
    ) -> Order:
        """Create a new certificate order.

        Args:
            identifiers: List of identifiers (domains/IPs) for the certificate.
            save: Whether to save order state for recovery. Default True.
            profile: Certificate profile to request (see ``profiles``), e.g.
                ``"tlsserver"`` or ``"shortlived"`` on Let's Encrypt. Default
                None uses the server's default profile.
            replaces: The certificate this order renews, as an ARI certificate
                ID, a certificate PEM, or an ``x509.Certificate``. Sent as the
                RFC 9773 ``replaces`` field so the CA can link the renewal
                (Let's Encrypt exempts such orders from some rate limits).
                Ignored with a warning if the server does not support ARI.

        Returns:
            The Order object.

        Raises:
            AcmeOrderError: If order creation fails.
            AcmeAuthenticationError: If not authenticated.
            AcmeConfigurationError: If the profile is not supported by the
                server, or ``replaces`` is not a valid certificate.
        """
        if not self._account or not self._account.is_valid:
            raise AcmeAuthenticationError("Account not created or invalid")

        if not identifiers:
            raise AcmeConfigurationError("At least one identifier required")

        new_order_url = self._directory.get("newOrder")
        if not new_order_url:
            raise AcmeNetworkError("Directory missing newOrder URL")

        payload: dict[str, Any] = {
            "identifiers": [i.to_dict() for i in identifiers],
        }

        if profile is not None:
            available = self.profiles
            if not available:
                raise AcmeConfigurationError(
                    f"Server does not advertise certificate profiles; cannot request '{profile}'"
                )
            if profile not in available:
                raise AcmeConfigurationError(
                    f"Unknown profile '{profile}'. Available: {', '.join(sorted(available))}"
                )
            payload["profile"] = profile

        if replaces is not None:
            if not self.supports_ari:
                logger.warning("Server does not support ARI; not sending 'replaces'")
            else:
                payload["replaces"] = self._resolve_cert_id(replaces)

        logger.info("Creating order for: %s", [i.value for i in identifiers])
        response = self._http.post(
            new_order_url,
            payload,
            self._account.key,
            kid=self._account.uri,
        )

        # Get order URL from Location header
        order_url = response.headers.get("Location")
        if not order_url:
            raise AcmeOrderError("Server did not return order URL")

        # Parse response
        data = response.json()
        self._order = Order.from_dict(data, order_url)
        self._persist_order = save
        self._memory_key_pem = None

        # Fetch authorizations
        self._fetch_authorizations()

        # Save order for recovery
        if save:
            self._save_order()

        logger.info("Order created: %s (status: %s)", order_url, self._order.status)
        self._emit(
            HookEvent.ORDER_CREATED,
            url=order_url,
            domains=self._order.domains,
            status=self._order.status.value,
        )
        return self._order

    @staticmethod
    def _resolve_cert_id(cert: str | bytes | x509.Certificate) -> str:
        """Turn a certificate (or an existing ARI cert ID) into an ARI cert ID."""
        if isinstance(cert, str) and "-----BEGIN" not in cert:
            cert_id = cert.strip()
            if not _CERT_ID_RE.fullmatch(cert_id):
                raise AcmeConfigurationError(f"Invalid ARI certificate ID: {cert!r}")
            return cert_id
        try:
            return compute_cert_id(cert)
        except AcmeCertificateError as e:
            raise AcmeConfigurationError(f"Cannot use certificate for 'replaces': {e}") from e

    def load_order(self) -> Order | None:
        """Load a previously saved order.

        Attempts to load and resume an incomplete order that was saved
        to disk. Useful for recovering from interruptions.

        Returns:
            The Order if found and still valid, None otherwise.
        """
        self._load_order()
        return self._order

    def _get_order_path(self) -> Path:
        """Get the path for storing order state."""
        return self._storage_path / "orders" / "current_order.json"

    def _get_pending_key_path(self) -> Path:
        """Path of the private key generated for the current order.

        The key stays here until the certificate is downloaded, so a failed
        or interrupted issuance never replaces the key of an existing
        certificate stored under ``certificates/``.
        """
        return self._storage_path / "orders" / "current_order.key"

    def _save_order(self) -> None:
        """Save current order state to disk for recovery."""
        if not self._order or not self._persist_order:
            return

        order_path = self._get_order_path()
        order_path.parent.mkdir(parents=True, exist_ok=True)

        order_data = {
            "url": self._order.url,
            "status": self._order.status.value,
            "identifiers": [i.to_dict() for i in self._order.identifiers],
            "finalize_url": self._order.finalize_url,
            "expires": self._order.expires,
            "certificate_url": self._order.certificate_url,
            "profile": self._order.profile,
            "replaces": self._order.replaces,
        }

        order_path.write_text(json.dumps(order_data, indent=2))
        logger.debug("Order saved to %s", order_path)

    def _load_order(self) -> None:
        """Load order state from disk."""
        order_path = self._get_order_path()
        if not order_path.exists():
            return

        try:
            order_data = json.loads(order_path.read_text())

            # Check if order is still relevant
            status = OrderStatus(order_data.get("status", "invalid"))
            # An invalid order is over. A valid one is over once its
            # certificate was downloaded, which get_certificate records by
            # clearing the saved order; until then it is kept so a run
            # interrupted after finalization can still download it.
            if status is OrderStatus.INVALID or (
                status is OrderStatus.VALID and not order_data.get("certificate_url")
            ):
                self._clear_order()
                return

            # Recreate order
            self._order = Order(
                status=status,
                url=order_data["url"],
                identifiers=tuple(
                    Identifier.from_dict(i) for i in order_data["identifiers"]
                ),
                finalize_url=order_data["finalize_url"],
                expires=order_data.get("expires"),
                certificate_url=order_data.get("certificate_url"),
                profile=order_data.get("profile"),
                replaces=order_data.get("replaces"),
            )

            self._persist_order = True
            self._memory_key_pem = None

            # Refresh from server to get current status
            self._refresh_order()
            self._fetch_authorizations()

            logger.info("Loaded order from disk: %s (status: %s)", self._order.url, self._order.status)
            self._emit(
                HookEvent.ORDER_LOADED,
                url=self._order.url,
                domains=self._order.domains,
                status=self._order.status.value,
            )

        except (AcmeRateLimitError, AcmeNetworkError) as e:
            # The server could not be asked, it did not reject the order: keep
            # the saved order for the next run and still load the account.
            self._order = None
            logger.warning("Could not refresh the saved order, keeping it: %s", e)
        except AcmeServerError as e:
            self._order = None
            if e.status_code >= 500:
                # The server failed, it did not reject the order: the saved
                # order may hold an issued certificate not yet downloaded, so
                # it stays for the next run.
                logger.warning("Could not refresh the saved order, keeping it: %s", e)
                return
            logger.warning("Discarding stale order (server rejected it): %s", e)
            order_path.unlink(missing_ok=True)
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            logger.warning("Failed to load order: %s", e)
            order_path.unlink(missing_ok=True)

    def _clear_order(self) -> None:
        """Clear saved order state."""
        self._memory_key_pem = None
        if not self._persist_order:
            return
        self._get_order_path().unlink(missing_ok=True)
        self._get_pending_key_path().unlink(missing_ok=True)

    def _fetch_authorizations(self) -> None:
        """Fetch all authorizations for the current order."""
        if not self._order or not self._account or not self._account.uri:
            return

        data = self._http.post_as_get(
            self._order.url, self._account.key, self._account.uri,
        ).json()
        auth_urls = data.get("authorizations", [])

        self._order.authorizations.clear()
        for auth_url in auth_urls:
            response = self._http.post_as_get(
                auth_url,
                self._account.key,
                self._account.uri,
            )
            auth_data = response.json()
            auth = Authorization.from_dict(auth_data, auth_url)
            self._order.authorizations.append(auth)

        logger.debug("Fetched %d authorizations", len(self._order.authorizations))

    def complete_challenges(
        self,
        handler: ChallengeHandler,
        challenge_type: ChallengeType = ChallengeType.DNS,
        propagation_delay: int = 0,
        verify_dns: bool = True,
        dns_timeout: int = 300,
        parallel: bool = False,
        max_workers: int | None = None,
    ) -> None:
        """Complete all pending challenges using the provided handler.

        This method sets up challenge responses, optionally verifies DNS
        propagation (for DNS-01), notifies the ACME server, and waits for
        validation to complete.

        Args:
            handler: Challenge handler for deploying/cleaning up responses.
            challenge_type: Type of challenge to complete. Default DNS-01.
            propagation_delay: Seconds to wait after setup before notifying server.
                If handler has propagation_delay attribute, that value is used.
            verify_dns: Whether to verify DNS propagation before notifying server.
                Only applies to DNS-01 challenges. Default True.
            dns_timeout: Maximum time to wait for DNS propagation in seconds.
                Default 300 (5 minutes).
            parallel: Whether to set up and clean up challenges in parallel.
                Default False. Server notification and polling remain sequential.
            max_workers: Maximum number of parallel workers. Default None (auto).
                Only used when parallel=True.

        Raises:
            AcmeAuthorizationError: If challenge validation fails.
            AcmeOrderError: If no order exists.
            AcmeDnsError: If DNS propagation verification fails.
        """
        if not self._order:
            raise AcmeOrderError("No order exists")
        if not self._account:
            raise AcmeAuthenticationError("Account not created")

        # Get propagation delay from handler if available
        delay = getattr(handler, "propagation_delay", propagation_delay)

        # Track challenges we set up for cleanup
        setup_challenges: list[tuple[str, str, str]] = []  # domain, token, key_auth

        try:
            # Collect challenges to set up
            challenges_to_setup: list[tuple[str, str, str]] = []
            for auth in self._order.authorizations:
                if auth.is_valid:
                    logger.debug("Authorization already valid: %s", auth.domain)
                    continue

                challenge = auth.get_challenge(challenge_type)
                if not challenge:
                    raise AcmeAuthorizationError(
                        auth.domain,
                        f"No {challenge_type.value} challenge available",
                    )

                # Every challenge type handled here derives its response from a
                # token. Only dns-persist-01 is tokenless, and it has its own
                # method, so a missing token means a malformed challenge.
                if challenge.token is None:
                    raise AcmeAuthorizationError(
                        auth.domain,
                        f"Server sent a {challenge_type.value} challenge without a token",
                    )

                # Compute key authorization
                key_auth = get_key_authorization(
                    challenge.token,
                    self._account.thumbprint,
                )
                challenges_to_setup.append((auth.domain, challenge.token, key_auth))

            # Set up challenges (parallel or sequential)
            # setup_challenges is filled as each setup succeeds, so a failure
            # part way through still cleans up the records already published.
            if parallel and len(challenges_to_setup) > 1:
                self._setup_challenges_parallel(
                    handler, challenges_to_setup, challenge_type, max_workers, setup_challenges
                )
            else:
                self._setup_challenges_sequential(
                    handler, challenges_to_setup, challenge_type, setup_challenges
                )

            # Wait for propagation (simple delay)
            if delay > 0 and setup_challenges:
                logger.info("Waiting %d seconds for propagation", delay)
                time.sleep(delay)

            # Verify DNS propagation if configured
            if (
                challenge_type == ChallengeType.DNS
                and verify_dns
                and self._dns_config
                and setup_challenges
            ):
                self._verify_dns_propagation(setup_challenges, dns_timeout)

            # Respond to all challenges (sequential - server expects order)
            for auth in self._order.authorizations:
                if auth.is_valid:
                    continue

                challenge = auth.get_challenge(challenge_type)
                if not challenge:
                    continue

                logger.info("Responding to challenge for %s", auth.domain)
                self._respond_to_challenge(challenge.url)
                self._emit(
                    HookEvent.CHALLENGE_READY, domain=auth.domain, type=challenge_type.value
                )

            # Poll for validation
            self._poll_authorizations()

            # Update saved order
            self._save_order()

        finally:
            # Clean up challenges (parallel or sequential)
            if parallel and len(setup_challenges) > 1:
                self._cleanup_challenges_parallel(handler, setup_challenges, max_workers)
            else:
                self._cleanup_challenges_sequential(handler, setup_challenges)

    def complete_dns_persist_challenges(
        self,
        handler: DnsPersistHandler,
        preferred_issuer: str | None = None,
        persist_until: int | datetime | None = None,
        propagation_delay: int | None = None,
        verify_dns: bool = True,
        dns_timeout: int = 300,
    ) -> None:
        """Complete all pending challenges using DNS-PERSIST-01.

        Publishes a persistent TXT record at ``_validation-persist.<domain>``
        for each pending authorization, notifies the ACME server, and waits
        for validation. An ``ip`` identifier is validated through
        ``_ip-validation-persist.<reverse zone name>`` (draft section 7.1); the
        handler then receives the reverse zone name as its ``domain``.

        This is a separate method from :meth:`complete_challenges` because
        DNS-PERSIST-01 uses neither a token nor a key authorization, and its
        records are meant to outlive the order. By default the records are
        left published so they can authorize future issuance.

        An order covering both a domain and its wildcard yields two
        authorizations sharing one validation name; they are merged into a
        single record carrying ``policy=wildcard``, which authorizes both.

        The challenge type is defined by draft-ietf-acme-dns-persist, which is
        not yet an RFC, so the wire format may change. Offered by Let's Encrypt
        staging as of July 2026.

        Args:
            handler: Handler responsible for publishing the records.
            preferred_issuer: Issuer Domain Name to publish when the CA offers
                several. Defaults to the first name the CA offers.
            persist_until: Optional expiry for the record, as a UNIX timestamp
                or datetime. Omitted from the record when None.
            propagation_delay: Seconds to wait after publishing before
                notifying the server. Defaults to the handler's own value.
            verify_dns: Whether to confirm the records resolve before
                notifying the server. Requires DNS configuration. Default True.
            dns_timeout: Maximum time to wait for propagation. Default 300.

        Raises:
            AcmeAuthorizationError: If a pending authorization offers no
                DNS-PERSIST-01 challenge, or validation fails.
            AcmeOrderError: If no order exists.
            AcmeDnsError: If a record fails to propagate.
            DnsPersistError: If the CA's challenge data cannot be rendered
                into a valid record value.

        Example:
            >>> handler = CallbackDnsPersistHandler(upsert_txt)
            >>> client.complete_dns_persist_challenges(handler)
        """
        if not self._order:
            raise AcmeOrderError("No order exists")
        if not self._account:
            raise AcmeAuthenticationError("Account not created")

        delay = (
            propagation_delay
            if propagation_delay is not None
            else getattr(handler, "propagation_delay", 0)
        )

        # domain, record_name, record_value
        published: list[tuple[str, str, str]] = []

        try:
            # Plan one record per Validation Domain Name. An order covering both
            # example.com and *.example.com yields two authorizations that share
            # a single validation name, and policy=wildcard authorizes the base
            # name as well as wildcards, so the two merge into one record.
            plans: dict[str, _PersistPlan] = {}

            for auth in self._order.authorizations:
                if auth.is_valid:
                    logger.debug("Authorization already valid: %s", auth.domain)
                    continue

                challenge = auth.get_dns_persist_challenge()
                if not challenge:
                    raise AcmeAuthorizationError(
                        auth.domain,
                        "No dns-persist-01 challenge available",
                    )

                issuer = select_issuer_domain_name(
                    challenge.issuer_domain_names, preferred_issuer
                )

                if auth.identifier.type is IdentifierType.IP:
                    # Draft section 7.1: an ip identifier is validated through
                    # _ip-validation-persist.<reverse zone name>, and that
                    # reverse name is the domain hashed into the accountdigest.
                    is_wildcard = False
                    record_name = ip_validation_domain_name(auth.domain)
                    record_domain = reverse_zone_domain_name(auth.domain)
                else:
                    # RFC 8555 section 7.1.4: a wildcard authorization carries
                    # the base domain as its identifier and sets the wildcard
                    # flag, so the "*." prefix is already gone. The prefix check
                    # is a fallback for servers that leave it in place.
                    is_wildcard = auth.wildcard or auth.domain.startswith("*.")
                    record_name = validation_domain_name(auth.domain)
                    record_domain = auth.domain.removeprefix("*.")

                plan = plans.get(record_name)
                if plan is None:
                    plans[record_name] = _PersistPlan(
                        domain=record_domain,
                        issuer=issuer,
                        wildcard=is_wildcard,
                    )
                else:
                    plan.wildcard = plan.wildcard or is_wildcard

            for record_name, plan in plans.items():
                # Draft section 4.1 item 3: bind the record to this account
                # (key thumbprint and URL) and to the domain it is published for.
                if not self._account.uri:
                    raise AcmeAuthenticationError("Account not created")
                record_value = build_record_value(
                    issuer_domain_name=plan.issuer,
                    accountdigest=compute_account_digest(
                        plan.domain, self._account.thumbprint, self._account.uri
                    ),
                    policy=WILDCARD_POLICY if plan.wildcard else None,
                    persist_until=persist_until,
                )

                logger.info("Setting up dns-persist-01 challenge for %s", plan.domain)
                self._emit(
                    HookEvent.CHALLENGE_SETUP,
                    domain=plan.domain,
                    type=ChallengeType.DNS_PERSIST.value,
                )
                handler.setup(plan.domain, record_name, record_value)
                published.append((plan.domain, record_name, record_value))

            if delay > 0 and published:
                logger.info("Waiting %d seconds for propagation", delay)
                time.sleep(delay)

            if verify_dns and self._dns_config and published:
                self._verify_persist_propagation(published, dns_timeout)

            # Respond to all challenges (sequential - server expects order)
            for auth in self._order.authorizations:
                if auth.is_valid:
                    continue

                challenge = auth.get_dns_persist_challenge()
                if not challenge:
                    continue

                logger.info("Responding to challenge for %s", auth.domain)
                self._respond_to_challenge(challenge.url)
                self._emit(
                    HookEvent.CHALLENGE_READY,
                    domain=auth.domain,
                    type=ChallengeType.DNS_PERSIST.value,
                )

            self._poll_authorizations()
            self._save_order()

        finally:
            for domain, record_name, _ in published:
                try:
                    handler.cleanup(domain, record_name)
                except Exception as e:
                    logger.warning("Challenge cleanup failed for %s: %s", domain, e)
                self._emit(HookEvent.CHALLENGE_CLEANUP, domain=domain)

    def _verify_persist_propagation(
        self,
        published: list[tuple[str, str, str]],
        timeout: int,
    ) -> None:
        """Verify that DNS-PERSIST-01 records have propagated.

        Args:
            published: List of (domain, record_name, record_value) tuples.
            timeout: Maximum time to wait for propagation.

        Raises:
            AcmeDnsError: If any record fails to propagate.
        """
        if not self._dns_config:
            return

        verifier = DnsVerifier(self._dns_config)

        for domain, record_name, record_value in published:
            logger.info("Verifying DNS propagation for %s", record_name)
            self._emit(HookEvent.DNS_PROPAGATION_CHECK, domain=domain, record_name=record_name)

            if not verifier.verify_txt_record(
                record_name, record_value, max_wait=timeout
            ):
                raise AcmeDnsError(
                    domain,
                    f"TXT record {record_name} did not propagate within {timeout}s",
                )
            self._emit(HookEvent.DNS_PROPAGATION_VERIFIED, domain=domain, record_name=record_name)

    def _setup_challenges_sequential(
        self,
        handler: ChallengeHandler,
        challenges: list[tuple[str, str, str]],
        challenge_type: ChallengeType,
        setup_challenges: list[tuple[str, str, str]],
    ) -> None:
        """Set up challenges sequentially.

        Args:
            handler: Challenge handler.
            challenges: List of (domain, token, key_auth) tuples.
            challenge_type: The challenge type.
            setup_challenges: Receives each challenge as soon as its setup
                succeeds, so the caller can clean up after a later failure.
        """
        for domain, token, key_auth in challenges:
            logger.info(
                "Setting up %s challenge for %s",
                challenge_type.value,
                domain,
            )
            self._emit(HookEvent.CHALLENGE_SETUP, domain=domain, type=challenge_type.value)
            handler.setup(domain, token, key_auth)
            setup_challenges.append((domain, token, key_auth))

    def _setup_challenges_parallel(
        self,
        handler: ChallengeHandler,
        challenges: list[tuple[str, str, str]],
        challenge_type: ChallengeType,
        max_workers: int | None,
        setup_challenges: list[tuple[str, str, str]],
    ) -> None:
        """Set up challenges in parallel using ThreadPoolExecutor.

        Args:
            handler: Challenge handler.
            challenges: List of (domain, token, key_auth) tuples.
            challenge_type: The challenge type.
            max_workers: Maximum number of workers.
            setup_challenges: Receives every challenge whose setup succeeded,
                even when another one fails, so the caller can clean up.
        """
        errors: list[tuple[str, Exception]] = []

        logger.info(
            "Setting up %d %s challenges in parallel",
            len(challenges),
            challenge_type.value,
        )

        def setup_one(challenge_info: tuple[str, str, str]) -> tuple[str, str, str]:
            domain, token, key_auth = challenge_info
            logger.info(
                "Setting up %s challenge for %s",
                challenge_type.value,
                domain,
            )
            self._emit(HookEvent.CHALLENGE_SETUP, domain=domain, type=challenge_type.value)
            handler.setup(domain, token, key_auth)
            return challenge_info

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(setup_one, c): c[0] for c in challenges
            }

            for future in as_completed(futures):
                domain = futures[future]
                try:
                    result = future.result()
                    setup_challenges.append(result)
                except Exception as e:
                    logger.error("Failed to setup challenge for %s: %s", domain, e)
                    errors.append((domain, e))

        if errors:
            # Raise the first error, but log all
            domain, error = errors[0]
            raise AcmeAuthorizationError(
                domain,
                f"Challenge setup failed: {error}",
            )

    def _cleanup_challenges_sequential(
        self,
        handler: ChallengeHandler,
        challenges: list[tuple[str, str, str]],
    ) -> None:
        """Clean up challenges sequentially.

        Args:
            handler: Challenge handler.
            challenges: List of (domain, token, key_auth) tuples.
        """
        for domain, token, _ in challenges:
            try:
                handler.cleanup(domain, token)
            except Exception as e:
                logger.warning("Challenge cleanup failed for %s: %s", domain, e)
            self._emit(HookEvent.CHALLENGE_CLEANUP, domain=domain)

    def _cleanup_challenges_parallel(
        self,
        handler: ChallengeHandler,
        challenges: list[tuple[str, str, str]],
        max_workers: int | None,
    ) -> None:
        """Clean up challenges in parallel.

        Args:
            handler: Challenge handler.
            challenges: List of (domain, token, key_auth) tuples.
            max_workers: Maximum number of workers.
        """
        logger.debug("Cleaning up %d challenges in parallel", len(challenges))

        def cleanup_one(challenge_info: tuple[str, str, str]) -> None:
            domain, token, _ = challenge_info
            try:
                handler.cleanup(domain, token)
            finally:
                self._emit(HookEvent.CHALLENGE_CLEANUP, domain=domain)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(cleanup_one, c): c[0] for c in challenges
            }

            for future in as_completed(futures):
                domain = futures[future]
                try:
                    future.result()
                except Exception as e:
                    logger.warning("Challenge cleanup failed for %s: %s", domain, e)

    def _verify_dns_propagation(
        self,
        challenges: list[tuple[str, str, str]],
        timeout: int,
    ) -> None:
        """Verify DNS propagation for all challenges.

        Args:
            challenges: List of (domain, token, key_auth) tuples.
            timeout: Maximum time to wait for propagation.

        Raises:
            AcmeDnsError: If any DNS record fails to propagate.
        """
        if not self._dns_config:
            return

        verifier = DnsVerifier(self._dns_config)

        for domain, _, key_auth in challenges:
            # Compute expected TXT value
            digest = hashlib.sha256(key_auth.encode("utf-8")).digest()
            expected_value = base64url_encode(digest)
            record_name = f"_acme-challenge.{domain}"

            logger.info("Verifying DNS propagation for %s", record_name)
            self._emit(HookEvent.DNS_PROPAGATION_CHECK, domain=domain, record_name=record_name)

            if not verifier.verify_txt_record(record_name, expected_value, max_wait=timeout):
                raise AcmeDnsError(
                    domain,
                    f"TXT record {record_name} did not propagate within {timeout}s",
                )
            self._emit(HookEvent.DNS_PROPAGATION_VERIFIED, domain=domain, record_name=record_name)

    def _respond_to_challenge(self, challenge_url: str) -> None:
        """Notify the server that a challenge is ready.

        Args:
            challenge_url: URL of the challenge to respond to.
        """
        if not self._account:
            raise AcmeAuthenticationError("Account not created")

        self._http.post(
            challenge_url,
            {},  # Empty payload signals ready
            self._account.key,
            kid=self._account.uri,
        )

    def _poll_authorizations(
        self,
        max_attempts: int = 30,
        interval: int = 2,
    ) -> None:
        """Poll authorizations until all are valid or failed.

        Args:
            max_attempts: Maximum polling attempts.
            interval: Seconds between polls.

        Raises:
            AcmeAuthorizationError: If any authorization fails.
            AcmeTimeoutError: If polling times out.
        """
        if not self._order or not self._account or not self._account.uri:
            return

        for attempt in range(max_attempts):
            all_valid = True
            any_failed = False
            failed_domain = ""
            failed_error = ""
            suggested: float | None = None

            for auth in self._order.authorizations:
                # Fetch current status
                response = self._http.post_as_get(
                    auth.url,
                    self._account.key,
                    self._account.uri,
                )
                retry_after = parse_retry_after(response.headers.get("Retry-After"))
                if retry_after is not None:
                    suggested = max(suggested or 0.0, retry_after)
                data = response.json()
                status = AuthorizationStatus(data.get("status", "pending"))

                if status in _FINAL_FAILED_AUTHZ_STATUSES:
                    # RFC 8555 section 7.1.6: invalid, deactivated, expired and
                    # revoked are all final, so polling can never reach "valid".
                    any_failed = True
                    failed_domain = auth.domain
                    failed_error = f"Authorization is {status.value}"
                    # Try to get error details from challenge
                    for c in data.get("challenges", []):
                        if c.get("error"):
                            failed_error = c["error"].get("detail", "Unknown error")
                            break
                    break
                elif status != AuthorizationStatus.VALID:
                    all_valid = False

            if any_failed:
                self._emit(HookEvent.CHALLENGE_FAILED, domain=failed_domain, reason=failed_error)
                self._emit(HookEvent.ERROR, error=failed_error, domain=failed_domain)
                raise AcmeAuthorizationError(failed_domain, failed_error)

            if all_valid:
                logger.info("All authorizations valid")
                for auth in self._order.authorizations:
                    self._emit(HookEvent.CHALLENGE_COMPLETED, domain=auth.domain)
                return

            logger.debug(
                "Polling authorizations (attempt %d/%d)",
                attempt + 1,
                max_attempts,
            )
            time.sleep(_poll_delay(interval, suggested))

        raise AcmeTimeoutError("Authorization polling timed out")

    def finalize_order(
        self,
        key_type: KeyType = KeyType.EC384,
        common_name: str | None = None,
        csr: bytes | str | None = None,
    ) -> None:
        """Finalize the order by submitting a CSR.

        Either generates a private key and CSR internally, or uses an
        externally provided CSR. When using an external CSR, the caller
        is responsible for managing the corresponding private key.

        Args:
            key_type: Key type for the certificate. Default EC384.
                Ignored when ``csr`` is provided.
            common_name: Common name override (defaults to first identifier).
                Ignored when ``csr`` is provided.
            csr: Externally generated CSR in PEM (str/bytes) or DER (bytes)
                format. When provided, no private key is generated or saved.

        Raises:
            AcmeOrderError: If finalization fails or the order does not
                transition to ``ready`` within ``order_ready_timeout`` seconds.
                The CSR is only sent once the order is ``ready`` (RFC 8555
                section 7.4); an order that is already ``processing`` or
                ``valid`` is polled until its certificate is available.
            AcmeConfigurationError: If the provided CSR cannot be parsed.

        Note:
            The maximum wait for the CA to mark an order ``ready`` after
            challenge validation is controlled by ``order_ready_timeout``
            on the constructor.
        """
        if not self._order:
            raise AcmeOrderError("No order exists")
        if not self._account:
            raise AcmeAuthenticationError("Account not created")

        # RFC 8555 section 7.4: finalizing an order that is not "ready" is an
        # error (orderNotReady), so wait for the server to move the order from
        # "pending" to "ready" after its authorizations are validated.
        _ready_attempts = max(1, self._order_ready_timeout // 2)
        for attempt in range(_ready_attempts):
            retry_after = self._refresh_order()
            if self._order.is_ready:
                self._emit(HookEvent.ORDER_READY, url=self._order.url)
                break
            if self._order.is_finalized:
                # Already finalized, e.g. an order resumed after an interruption:
                # sending the CSR again would fail, so wait for the certificate.
                logger.info("Order already finalized (status: %s)", self._order.status)
                self._poll_order()
                self._save_order()
                return
            if self._order.is_invalid:
                self._emit(HookEvent.ORDER_FAILED, url=self._order.url, error=self._order.error)
                raise AcmeOrderError(
                    f"Order failed before finalization (status: {self._order.status})"
                )
            logger.debug(
                "Waiting for order to become ready (attempt %d/%d, status: %s)",
                attempt + 1,
                _ready_attempts,
                self._order.status,
            )
            if attempt + 1 < _ready_attempts:
                time.sleep(_poll_delay(2, retry_after))
        else:
            raise AcmeOrderError(
                f"Order not ready for finalization after retries (status: {self._order.status})"
            )

        if csr is not None:
            # Use externally provided CSR
            csr_der = self._parse_external_csr(csr)
            logger.info("Using externally provided CSR")
            # The caller holds the key: drop any key left by an earlier
            # internally generated CSR so it is never returned for this order.
            if self._persist_order:
                self._get_pending_key_path().unlink(missing_ok=True)
            self._memory_key_pem = None
        else:
            # Generate key and CSR
            logger.info("Generating %s key and CSR", key_type.value)
            cert_key = generate_private_key(key_type)
            csr_der = create_csr(
                list(self._order.identifiers),
                cert_key,
                common_name=common_name,
            )

            # Keep the private key next to the order, not in certificates/:
            # the existing certificate and key there stay a matching pair if
            # finalization fails. get_certificate moves it into place.
            if self._persist_order:
                pending_key_path = self._get_pending_key_path()
                pending_key_path.parent.mkdir(parents=True, exist_ok=True)
                pending_key_path.write_bytes(serialize_private_key(cert_key))
                logger.info("Certificate key saved to %s", pending_key_path)
            else:
                # Not saved: the key stays in memory, the saved order's key
                # file belongs to another order and is left alone.
                self._memory_key_pem = serialize_private_key(cert_key).decode("ascii")

        # Submit CSR
        payload = {"csr": base64url_encode(csr_der)}

        logger.info("Finalizing order")
        self._http.post(
            self._order.finalize_url,
            payload,
            self._account.key,
            kid=self._account.uri,
        )

        # Poll for certificate
        self._poll_order()

        # Update saved order
        self._save_order()
        self._emit(HookEvent.ORDER_FINALIZED, url=self._order.url, domains=self._order.domains)

    @staticmethod
    def _parse_external_csr(csr: bytes | str) -> bytes:
        """Parse an externally provided CSR into DER format.

        Args:
            csr: CSR in PEM (str/bytes) or DER (bytes) format.

        Returns:
            DER-encoded CSR bytes.

        Raises:
            AcmeConfigurationError: If the CSR cannot be parsed.
        """
        from cryptography import x509

        csr_bytes = csr.encode("utf-8") if isinstance(csr, str) else csr

        # Try PEM first
        try:
            parsed = x509.load_pem_x509_csr(csr_bytes)
            return parsed.public_bytes(serialization.Encoding.DER)
        except (ValueError, Exception):
            pass

        # Try DER
        try:
            parsed = x509.load_der_x509_csr(csr_bytes)
            return parsed.public_bytes(serialization.Encoding.DER)
        except (ValueError, Exception):
            pass

        raise AcmeConfigurationError(
            "Unable to parse external CSR. Provide a valid PEM or DER encoded CSR."
        )

    def _refresh_order(self) -> float | None:
        """Refresh the current order from the server.

        Returns:
            The server's suggested polling delay (``Retry-After``) in seconds,
            or None if it gave none.
        """
        if not self._order or not self._account or not self._account.uri:
            return None

        response = self._http.post_as_get(
            self._order.url,
            self._account.key,
            self._account.uri,
        )
        data = response.json()
        self._order.update_from_dict(data)
        return parse_retry_after(response.headers.get("Retry-After"))

    def _poll_order(
        self,
        max_attempts: int = 30,
        interval: int = 2,
    ) -> None:
        """Poll order until certificate is ready.

        Args:
            max_attempts: Maximum polling attempts.
            interval: Seconds between polls.

        Raises:
            AcmeOrderError: If order fails.
            AcmeTimeoutError: If polling times out.
        """
        if not self._order or not self._account:
            return

        for attempt in range(max_attempts):
            retry_after = self._refresh_order()

            if self._order.is_valid:
                logger.info("Order valid, certificate ready")
                return

            if self._order.is_invalid:
                error_detail = ""
                if self._order.error:
                    error_detail = self._order.error.get("detail", "")
                self._emit(HookEvent.ORDER_FAILED, url=self._order.url, error=error_detail)
                self._emit(HookEvent.ERROR, error=error_detail, url=self._order.url)
                raise AcmeOrderError(f"Order failed: {error_detail}")

            logger.debug(
                "Polling order (attempt %d/%d, status: %s)",
                attempt + 1,
                max_attempts,
                self._order.status,
            )
            time.sleep(_poll_delay(interval, retry_after))

        raise AcmeTimeoutError("Order polling timed out")

    def get_certificate(
        self,
        preferred_chain: str | None = None,
    ) -> tuple[str, str | None]:
        """Download the issued certificate.

        Args:
            preferred_chain: Preferred certificate chain issuer CN.
                If the server provides multiple chains, select the one in which
                any certificate has an issuer CN containing this string, e.g.
                the name of the root CA. Default None (use default chain).

        Returns:
            Tuple of (certificate_pem, private_key_pem).
            The certificate includes the full chain.
            The private key is ``None`` when an external CSR was used
            during finalization (the caller already holds the key).

        Raises:
            AcmeCertificateError: If certificate download fails.
        """
        if not self._order:
            raise AcmeOrderError("No order exists")
        if not self._account or not self._account.uri:
            raise AcmeAuthenticationError("Account not created")

        # Refresh order to get certificate URL
        self._refresh_order()

        if not self._order.certificate_url:
            raise AcmeCertificateError("Certificate URL not available")

        # Download certificate
        logger.info("Downloading certificate")
        response = self._http.post_as_get(
            self._order.certificate_url,
            self._account.key,
            self._account.uri,
        )

        cert_pem = response.text
        self._emit(
            HookEvent.CERTIFICATE_DOWNLOADED,
            url=self._order.certificate_url,
            domains=self._order.domains,
        )

        # Check for alternate chains if preferred chain is specified
        if preferred_chain:
            cert_pem = self._select_preferred_chain(response, preferred_chain) or cert_pem

        # Save certificate
        cert_path, key_path = self._account.get_certificate_paths(
            self._order.common_name
        )
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        cert_path.write_text(cert_pem)
        logger.info("Certificate saved to %s", cert_path)

        # The key generated for this order (None if an external CSR was used).
        # A key already stored under the same name belongs to the certificate
        # just overwritten, so it is never returned and never left next to the
        # new certificate, where it would look like that certificate's key.
        key_pem: str | None = None
        pending_key_path = self._get_pending_key_path()
        if self._memory_key_pem is not None:
            key_pem = self._memory_key_pem
            key_path.write_text(key_pem)
            logger.info("Certificate key saved to %s", key_path)
        elif self._persist_order and pending_key_path.exists():
            key_pem = pending_key_path.read_text()
            key_path.write_text(key_pem)
            logger.info("Certificate key saved to %s", key_path)
        elif key_path.exists():
            key_path.unlink()
            logger.info("Removed %s: it belonged to the replaced certificate", key_path)

        self._emit(HookEvent.CERTIFICATE_SAVED, path=str(cert_path), domains=self._order.domains)

        # Clear saved order (completed)
        self._clear_order()

        self._emit(HookEvent.CERTIFICATE_ISSUED, domains=self._order.domains)
        return cert_pem, key_pem

    @staticmethod
    def _chain_issuer_match(chain_pem: str, preferred_chain: str) -> str | None:
        """Find an issuer CN of the chain that contains ``preferred_chain``.

        Alternate chains (RFC 8555 section 7.4.2) share the same end-entity
        certificate and differ in the certificates above it, so every
        certificate of the chain is examined, not only the first one.

        Returns:
            The matching issuer common name, or None if no certificate matches
            or the chain cannot be parsed.
        """
        try:
            certs = x509.load_pem_x509_certificates(chain_pem.encode())
        except ValueError as e:
            logger.debug("Failed to parse certificate chain: %s", e)
            return None
        wanted = preferred_chain.lower()
        for cert in certs:
            for attr in cert.issuer.get_attributes_for_oid(x509.oid.NameOID.COMMON_NAME):
                value = str(attr.value)
                if wanted in value.lower():
                    return value
        return None

    def _select_preferred_chain(
        self,
        response: Any,
        preferred_chain: str,
    ) -> str | None:
        """Select preferred certificate chain from Link headers.

        Args:
            response: HTTP response with potential Link headers.
            preferred_chain: Preferred issuer CN substring.

        Returns:
            PEM certificate if preferred chain found, None otherwise.
        """
        # Parse Link headers for alternate chains (RFC 8288)
        alternate_urls = parse_alternate_links(
            response.headers.get("Link", ""),
            self._order.certificate_url if self._order else None,
        )

        if not alternate_urls:
            logger.debug("No alternate certificate chains available")
            return None

        logger.info("Found %d alternate certificate chain(s)", len(alternate_urls))

        # Check default chain first
        default_match = self._chain_issuer_match(response.text, preferred_chain)
        if default_match is not None:
            logger.info("Default chain matches preferred issuer: %s", default_match)
            return None  # Use default

        # Check alternate chains
        if not self._account or not self._account.uri:
            return None

        for alt_url in alternate_urls:
            try:
                alt_response = self._http.post_as_get(
                    alt_url,
                    self._account.key,
                    self._account.uri,
                )
                match = self._chain_issuer_match(alt_response.text, preferred_chain)
                if match is not None:
                    logger.info("Selected alternate chain with issuer: %s", match)
                    return str(alt_response.text)

            except Exception as e:
                logger.debug("Failed to fetch/parse alternate chain %s: %s", alt_url, e)

        logger.warning("Preferred chain '%s' not found, using default", preferred_chain)
        return None

    def deactivate_account(self) -> None:
        """Deactivate the current ACME account.

        This permanently deactivates the account. Once deactivated,
        the account cannot be used for any further operations and
        cannot be reactivated.

        Per RFC 8555 Section 7.3.7.

        Raises:
            AcmeAuthenticationError: If not authenticated or deactivation fails.
        """
        if not self._account or not self._account.uri:
            raise AcmeAuthenticationError("Account not created")

        logger.info("Deactivating account: %s", self._account.uri)

        payload = {"status": "deactivated"}

        response = self._http.post(
            self._account.uri,
            payload,
            self._account.key,
            kid=self._account.uri,
        )

        # Update account status
        data = response.json()
        new_status = data.get("status", "deactivated")
        self._account.save(self._account.uri, new_status)

        logger.info("Account deactivated: %s", self._account.uri)
        self._emit(HookEvent.ACCOUNT_DEACTIVATED, uri=self._account.uri)

    def update_account(self, email: str | None = None) -> Account:
        """Update the account contact information.

        Updates the account's contact email address with the ACME server.

        Per RFC 8555 Section 7.3.2.

        Args:
            email: New email address for the account.
                If None, keeps the current email.

        Returns:
            Updated Account object.

        Raises:
            AcmeAuthenticationError: If not authenticated or update fails.
            AcmeConfigurationError: If the address cannot go in a single
                ``mailto`` contact (RFC 8555 section 7.3).
        """
        if not self._account or not self._account.uri:
            raise AcmeAuthenticationError("Account not created")

        if email is None:
            email = self._email
        if email is None:
            raise AcmeConfigurationError("No email given and the account has no contact")
        # RFC 8555 section 7.3: a mailto contact MUST NOT carry hfields or more
        # than one addr-spec, so the address is checked as at registration.
        contact = mailto_uri(email)

        logger.info("Updating account contact to: %s", email)

        payload = {"contact": [contact]}

        response = self._http.post(
            self._account.uri,
            payload,
            self._account.key,
            kid=self._account.uri,
        )

        data = response.json()
        status = data.get("status", "valid")
        self._account.update_email(email)
        self._account.save(self._account.uri, status)
        self._email = email

        logger.info("Account contact updated: %s", email)
        self._emit(HookEvent.ACCOUNT_UPDATED, email=email, uri=self._account.uri)
        return self._account

    def key_rollover(self) -> None:
        """Roll over the account key to a new key.

        Generates a new account key and updates the ACME server to use it.
        The old key is replaced and can no longer be used.

        Per RFC 8555 Section 7.3.5.

        Raises:
            AcmeAuthenticationError: If not authenticated or rollover fails.
            AcmeNetworkError: If key-change URL is not available.
        """
        from acmeow._internal.crypto import generate_account_key, get_jwk

        if not self._account or not self._account.uri:
            raise AcmeAuthenticationError("Account not created")

        key_change_url = self._directory.get("keyChange")
        if not key_change_url:
            raise AcmeNetworkError("Directory missing keyChange URL")

        logger.info("Rolling over account key for: %s", self._account.uri)

        # Generate new key
        new_key = generate_account_key()
        new_jwk = get_jwk(new_key)

        # Create inner JWS payload
        inner_payload = {
            "account": self._account.uri,
            "oldKey": self._account.jwk,
        }

        # Create inner JWS protected header
        inner_protected = {
            "alg": "ES256",
            "jwk": new_jwk,
            "url": key_change_url,
        }

        # Sign inner JWS with new key
        from acmeow._internal.crypto import sign_es256

        inner_protected_b64 = base64url_encode_json(inner_protected)
        inner_payload_b64 = base64url_encode_json(inner_payload)
        inner_signing_input = f"{inner_protected_b64}.{inner_payload_b64}".encode("ascii")
        inner_signature = sign_es256(new_key, inner_signing_input)
        inner_signature_b64 = base64url_encode(inner_signature)

        # The inner JWS becomes the outer payload
        outer_payload = {
            "protected": inner_protected_b64,
            "payload": inner_payload_b64,
            "signature": inner_signature_b64,
        }

        # The server may switch keys and still lose the response, so the new key
        # is written beside the old one before anything is sent: it is never
        # held in memory only.
        pending_path = self._account.key_path.with_name(self._account.key_path.name + ".new")
        pending_path.parent.mkdir(parents=True, exist_ok=True)
        pending_path.write_bytes(serialize_private_key(new_key))

        # Send outer JWS signed with old key
        try:
            self._http.post(
                key_change_url,
                outer_payload,
                self._account.key,
                kid=self._account.uri,
            )
        except (AcmeNetworkError, AcmeServerError):
            # A lost response is retried by the HTTP layer, and the retry is
            # refused because the key already changed. Ask the server which key
            # it holds now rather than guessing.
            active = self._new_key_is_active(new_key)
            if active is not True:
                if active is False:
                    pending_path.unlink(missing_ok=True)
                else:
                    logger.error(
                        "Could not tell whether the rollover was applied; "
                        "the new key is kept in %s",
                        pending_path,
                    )
                raise
            logger.warning("Key rollover was applied although the request failed")

        # Update account with new key
        self._account.update_key(new_key)
        pending_path.unlink(missing_ok=True)
        logger.info("Account key rollover complete")
        self._emit(HookEvent.ACCOUNT_KEY_ROLLED, uri=self._account.uri)

    def _new_key_is_active(self, new_key: Any) -> bool | None:
        """Whether the server accepts ``new_key`` for the account.

        Returns:
            True if it does, False if the server refuses it, None if the
            server could not be reached to tell.
        """
        if not self._account or not self._account.uri:
            return False
        try:
            self._http.post_as_get(self._account.uri, new_key, self._account.uri)
        except AcmeServerError:
            return False
        except AcmeNetworkError:
            return None
        return True

    def revoke_certificate(
        self,
        certificate: str | bytes,
        reason: RevocationReason | None = None,
    ) -> None:
        """Revoke a certificate.

        Revokes the specified certificate with the ACME server.

        Per RFC 8555 Section 7.6.

        Args:
            certificate: PEM-encoded certificate (str or bytes) or DER-encoded bytes.
            reason: Optional revocation reason code.

        Raises:
            AcmeAuthenticationError: If not authenticated.
            AcmeCertificateError: If revocation fails.
            AcmeNetworkError: If revokeCert URL is not available.
        """
        import base64

        from cryptography import x509

        if not self._account or not self._account.uri:
            raise AcmeAuthenticationError("Account not created")

        revoke_cert_url = self._directory.get("revokeCert")
        if not revoke_cert_url:
            raise AcmeNetworkError("Directory missing revokeCert URL")

        # RFC 8555 section 7.6 wants DER: convert PEM, given as str or bytes.
        if isinstance(certificate, str) or b"-----BEGIN" in certificate[:1024]:
            pem = certificate.encode() if isinstance(certificate, str) else certificate
            try:
                cert = x509.load_pem_x509_certificate(pem)
            except ValueError as e:
                raise AcmeCertificateError(f"Invalid certificate PEM: {e}") from e
            cert_der = cert.public_bytes(serialization.Encoding.DER)
        else:
            cert_der = certificate

        logger.info("Revoking certificate")

        # Build payload
        payload: dict[str, Any] = {
            "certificate": base64.urlsafe_b64encode(cert_der).rstrip(b"=").decode("ascii"),
        }
        if reason is not None:
            payload["reason"] = reason.value

        self._http.post(
            revoke_cert_url,
            payload,
            self._account.key,
            kid=self._account.uri,
        )

        logger.info("Certificate revoked successfully")
        self._emit(HookEvent.CERTIFICATE_REVOKED, reason=reason.name if reason else None)

    def close(self) -> None:
        """Close the client and release resources."""
        self._http.close()

    def __enter__(self) -> AcmeClient:
        """Context manager entry."""
        return self

    def __exit__(self, *args: object) -> None:
        """Context manager exit."""
        self.close()

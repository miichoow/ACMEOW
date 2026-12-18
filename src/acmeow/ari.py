"""ACME Renewal Information (ARI) support (RFC 9773).

ARI lets the CA tell clients when a certificate should be renewed. The CA
publishes a *suggested window*; the client picks a random time inside it and
renews once that time has passed. A CA can move the window earlier, e.g. ahead
of a mass revocation, so clients that follow ARI renew in time.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from cryptography import x509

from acmeow._internal.encoding import base64url_encode
from acmeow.exceptions import AcmeCertificateError, AcmeNetworkError

__all__ = ["RenewalInfo", "compute_cert_id", "is_certificate_expired"]


def _load_certificate(cert: str | bytes | x509.Certificate) -> x509.Certificate:
    """Load the leaf certificate from PEM text/bytes or pass through an object."""
    if isinstance(cert, x509.Certificate):
        return cert
    data = cert.encode() if isinstance(cert, str) else cert
    try:
        # A full chain PEM loads its first certificate, which is the leaf.
        return x509.load_pem_x509_certificate(data)
    except ValueError as e:
        raise AcmeCertificateError(f"Invalid certificate PEM: {e}") from e


def is_certificate_expired(cert: str | bytes | x509.Certificate) -> bool:
    """Whether the certificate's ``notAfter`` has passed.

    RFC 9773 section 4.3 forbids checking RenewalInfo for an expired certificate.
    """
    certificate = _load_certificate(cert)
    return certificate.not_valid_after_utc <= datetime.now(timezone.utc)


def _serial_to_der_bytes(serial: int) -> bytes:
    """Encode a serial number as the value bytes of a DER INTEGER.

    Positive integers whose high bit is set get a leading zero byte so that
    they are not read as negative, exactly as in the certificate's DER.
    """
    return serial.to_bytes(serial.bit_length() // 8 + 1, "big")


def compute_cert_id(cert: str | bytes | x509.Certificate) -> str:
    """Compute the ARI certificate identifier (RFC 9773 Section 4.1).

    The identifier is ``base64url(AKI keyIdentifier) "." base64url(serial)``,
    where the serial is the DER INTEGER value bytes.

    Args:
        cert: Certificate PEM (str/bytes; the first certificate of a chain is
            used) or a loaded ``x509.Certificate``.

    Returns:
        The unique certificate identifier.

    Raises:
        AcmeCertificateError: If the certificate cannot be parsed or has no
            Authority Key Identifier with a keyIdentifier.
    """
    certificate = _load_certificate(cert)
    try:
        aki = certificate.extensions.get_extension_for_class(
            x509.AuthorityKeyIdentifier
        ).value
    except x509.ExtensionNotFound as e:
        raise AcmeCertificateError(
            "Certificate has no Authority Key Identifier extension; "
            "cannot compute ARI certificate ID"
        ) from e

    if aki.key_identifier is None:
        raise AcmeCertificateError(
            "Authority Key Identifier has no keyIdentifier; cannot compute ARI certificate ID"
        )

    serial_bytes = _serial_to_der_bytes(certificate.serial_number)
    return f"{base64url_encode(aki.key_identifier)}.{base64url_encode(serial_bytes)}"


_FRACTION_RE = re.compile(r"\.(\d+)")


def _parse_timestamp(value: str) -> datetime:
    """Parse an RFC 3339 timestamp into an aware UTC datetime."""
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    # Python 3.10's fromisoformat only accepts up to 6 fractional digits.
    text = _FRACTION_RE.sub(lambda m: "." + m.group(1)[:6].ljust(6, "0"), text, count=1)
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class RenewalInfo:
    """Renewal information returned by the CA for one certificate.

    Args:
        cert_id: The ARI certificate identifier the info is for.
        window_start: Start of the suggested renewal window (UTC).
        window_end: End of the suggested renewal window (UTC).
        explanation_url: Optional URL explaining why the window was set,
            e.g. an incident report. Worth logging when present.
        retry_after: Seconds the CA asks the client to wait before polling
            renewal info again, from the ``Retry-After`` header.
    """

    cert_id: str
    window_start: datetime
    window_end: datetime
    explanation_url: str | None = None
    retry_after: float | None = None
    _renewal_time: datetime = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.window_end <= self.window_start:
            raise AcmeNetworkError(
                "Invalid renewal info: suggestedWindow end does not follow start"
            )
        # Pick the renewal time once so repeated checks give the same answer.
        span = (self.window_end - self.window_start).total_seconds()
        offset = timedelta(seconds=random.uniform(0, span)) if span > 0 else timedelta()
        object.__setattr__(self, "_renewal_time", self.window_start + offset)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        cert_id: str,
        retry_after: float | None = None,
    ) -> RenewalInfo:
        """Create from a renewalInfo response body.

        Raises:
            AcmeNetworkError: If the response is missing or has a malformed
                ``suggestedWindow``.
        """
        window = data.get("suggestedWindow")
        if not isinstance(window, dict) or "start" not in window or "end" not in window:
            raise AcmeNetworkError("Invalid renewal info: missing suggestedWindow")
        try:
            start = _parse_timestamp(str(window["start"]))
            end = _parse_timestamp(str(window["end"]))
        except ValueError as e:
            raise AcmeNetworkError(f"Invalid renewal info timestamp: {e}", e) from e

        return cls(
            cert_id=cert_id,
            window_start=start,
            window_end=end,
            explanation_url=data.get("explanationURL"),
            retry_after=retry_after,
        )

    @property
    def renewal_time(self) -> datetime:
        """Randomly selected time inside the window at which to renew."""
        return self._renewal_time

    def should_renew(self, now: datetime | None = None) -> bool:
        """Whether the certificate should be renewed now.

        Args:
            now: Time to check against (aware datetime). Defaults to now (UTC).

        Returns:
            True once the selected renewal time has passed. This includes a
            window that lies entirely in the past.
        """
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        return current >= self._renewal_time

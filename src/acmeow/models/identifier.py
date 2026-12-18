"""Identifier model for ACME protocol.

Represents identifiers (domains, IPs) that certificates are issued for.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass

from acmeow._internal.idn import to_a_labels
from acmeow.enums import IdentifierType
from acmeow.exceptions import AcmeConfigurationError


@dataclass(frozen=True, slots=True)
class Identifier:
    """An ACME identifier representing a domain or IP address.

    Identifiers specify what the certificate will be issued for.
    They are immutable to ensure consistency throughout the certificate
    issuance process.

    The value of an ``ip`` identifier is normalised to the textual form
    required by RFC 8738 section 3: dotted decimal for IPv4 and the canonical
    form of RFC 5952 section 4 for IPv6 (lowercase, longest zero run
    compressed), so ``2001:DB8:0:0:0:0:0:1`` becomes ``2001:db8::1``.

    A ``dns`` value with non-ASCII characters is converted to its A-label
    (Punycode) form, as RFC 8555 sections 5 and 7.1.4 require, using IDNA2008
    (RFC 5891, required by RFC 9549), so ``bücher.example`` becomes
    ``xn--bcher-kva.example`` and ``faß.de`` becomes ``xn--fa-hia.de``.

    Args:
        type: The type of identifier (DNS or IP).
        value: The identifier value (e.g., "example.com" or "192.168.1.1").

    Raises:
        AcmeConfigurationError: If an ``ip`` identifier is not a valid IP address,
            or a ``dns`` name cannot be converted to A-labels.

    Examples:
        >>> domain = Identifier(IdentifierType.DNS, "example.com")
        >>> ip = Identifier(IdentifierType.IP, "192.168.1.1")
    """

    type: IdentifierType
    value: str

    def __post_init__(self) -> None:
        if self.type is IdentifierType.IP:
            try:
                address = ipaddress.ip_address(self.value)
            except ValueError as e:
                raise AcmeConfigurationError(f"Invalid IP address identifier: {self.value!r}") from e
            # RFC 8738 section 3: the value is the RFC 5952 section 4 text form,
            # which has no zone index (RFC 4007 "%zone"); a zone is meaningless
            # off the local link and cannot appear in an iPAddress SAN.
            if isinstance(address, ipaddress.IPv6Address) and address.scope_id is not None:
                raise AcmeConfigurationError(
                    f"IP address identifier must not have a zone index: {self.value!r} "
                    "(RFC 8738 section 3)"
                )
            object.__setattr__(self, "value", str(address))
        elif self.type is IdentifierType.DNS and not self.value.isascii():
            # RFC 8555 sections 5 and 7.1.4: the name is sent as it would appear
            # in a certificate (RFC 5280 section 7 as updated by RFC 9549), i.e.
            # with IDNA2008 A-labels (RFC 5891).
            try:
                a_label = to_a_labels(self.value)
            except UnicodeError as e:
                raise AcmeConfigurationError(f"Invalid DNS identifier: {self.value!r}") from e
            object.__setattr__(self, "value", a_label)

    def to_dict(self) -> dict[str, str]:
        """Convert to dictionary for ACME requests.

        Returns:
            Dictionary with "type" and "value" keys.
        """
        return {"type": self.type.value, "value": self.value}

    @classmethod
    def from_dict(cls, data: dict[str, str]) -> Identifier:
        """Create an Identifier from an ACME response dictionary.

        Args:
            data: Dictionary with "type" and "value" keys.

        Returns:
            New Identifier instance.
        """
        return cls(
            type=IdentifierType(data["type"]),
            value=data["value"],
        )

    @classmethod
    def dns(cls, domain: str) -> Identifier:
        """Create a DNS identifier for a domain name.

        Args:
            domain: Domain name (e.g., "example.com").

        Returns:
            DNS Identifier for the domain.
        """
        return cls(IdentifierType.DNS, domain)

    @classmethod
    def ip(cls, address: str) -> Identifier:
        """Create an IP identifier for an IP address.

        Args:
            address: IP address (e.g., "192.168.1.1").

        Returns:
            IP Identifier for the address.
        """
        return cls(IdentifierType.IP, address)

    def __str__(self) -> str:
        """Return a human-readable string representation."""
        return f"{self.type.value}:{self.value}"

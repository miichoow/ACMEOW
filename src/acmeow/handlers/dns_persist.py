"""DNS-PERSIST-01 challenge handlers.

Implements the persistent DNS validation method defined by
draft-ietf-acme-dns-persist (revision 04).

Unlike DNS-01, this method does not use a per-challenge token or key
authorization. The client publishes a long-lived TXT record at
``_validation-persist.<domain>`` whose value follows the ``issue-value``
syntax of RFC 8659 (the CAA record format) and binds an Issuer Domain Name
to the validating ACME account through an ``accountdigest`` parameter::

    _validation-persist.example.com. IN TXT "ca.example; accountdigest=sha-256/Kq3..."

Because the record authorizes future issuance, it is **not** removed after
validation by default. Removing it would defeat the purpose of the method.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

PERSIST_LABEL = "_validation-persist"
"""DNS label prepended to the domain to form the Validation Domain Name."""

IP_PERSIST_LABEL = "_ip-validation-persist"
"""Label prepended to a Reverse Zone Domain Name for an ``ip`` identifier (draft section 7.1)."""

ACCOUNT_DIGEST_ALGORITHM = "sha-256"
"""Hash Name String (RFC 6920) every client and CA must support."""

MAX_ISSUER_DOMAIN_NAMES = 10
"""Draft section 3.1: a challenge offering more Issuer Domain Names is malformed."""

_MAX_ISSUER_NAME_LENGTH = 253  # draft section 3.1

_THUMBPRINT_LENGTH = 43  # base64url SHA-256 JWK thumbprint (RFC 7638)

WILDCARD_POLICY = "wildcard"
"""``policy`` parameter value that extends authorization to wildcard names."""

# RFC 8659 section 4.2 ABNF:
#   label  = (ALPHA / DIGIT) *( *("-") (ALPHA / DIGIT) )
#   tag    = (ALPHA / DIGIT) *( *("-") (ALPHA / DIGIT) )
#   value  = *(%x21-3A / %x3C-7E)
# A tag therefore may contain hyphens (not at either end), and a value is
# printable US-ASCII excluding ";" (%x3B) and whitespace, and may be empty.
_LABEL_PATTERN = r"[A-Za-z0-9](?:-*[A-Za-z0-9])*"
_TAG_RE = re.compile(_LABEL_PATTERN)
_VALUE_RE = re.compile(r"[\x21-\x3A\x3C-\x7E]*")

# issuer-domain-name = label *("." label). The empty string is deliberately
# rejected here -- ";" alone means "no issuer permitted" in CAA, which is never
# a valid dns-persist-01 record. A trailing dot is not part of the grammar.
_ISSUER_RE = re.compile(rf"{_LABEL_PATTERN}(?:\.{_LABEL_PATTERN})*")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]+")
# <hash-alg>/<base64url-digest>; the hash name is lowercase letters, digits, "-".
_DIGEST_RE = re.compile(r"[a-z0-9][a-z0-9-]*/[A-Za-z0-9_-]+")
# Parameter names the CA recognizes (compared ASCII case-insensitively) or refuses.
_RECOGNIZED_TAGS = frozenset({"accountdigest", "policy", "persistuntil"})
_RESERVED_TAGS = _RECOGNIZED_TAGS | {"accounturi"}
_MAX_PERSIST_UNTIL = 2**63 - 1  # draft section 4.1 item 5
_MAX_LABEL_LENGTH = 63  # RFC 1035: DNS labels are at most 63 octets


def _is_valid_issuer(name: str) -> bool:
    """Whether ``name`` is an issuer-domain-name per RFC 8659 section 4.2."""
    return bool(_ISSUER_RE.fullmatch(name)) and all(
        len(label) <= _MAX_LABEL_LENGTH for label in name.split(".")
    )


class DnsPersistError(ValueError):
    """Raised when a DNS-PERSIST-01 record value is malformed."""


@dataclass(frozen=True, slots=True)
class PersistRecordValue:
    """A parsed DNS-PERSIST-01 TXT record value.

    Attributes:
        issuer_domain_name: The Issuer Domain Name authorized by this record.
        accountdigest: ``<hash-alg>/<base64url-digest>`` binding the record to
            the ACME account (see :func:`compute_account_digest`).
        policy: Optional ``policy`` parameter (e.g. ``"wildcard"``).
        persist_until: Optional expiry as a UNIX timestamp, after which the
            record should no longer be honoured.
        parameters: Any additional parameters, preserved in encounter order.
    """

    issuer_domain_name: str
    accountdigest: str
    policy: str | None = None
    persist_until: int | None = None
    parameters: tuple[tuple[str, str], ...] = ()

    @property
    def allows_wildcard(self) -> bool:
        """Whether this record authorizes wildcard issuance."""
        # Draft section 4.1 item 4: the policy value is case-insensitive.
        return self.policy is not None and self.policy.lower() == WILDCARD_POLICY

    @property
    def is_expired(self) -> bool:
        """Whether ``persist_until`` is in the past.

        Records without a ``persist_until`` parameter never expire.
        """
        if self.persist_until is None:
            return False
        return datetime.now(timezone.utc).timestamp() > self.persist_until

    def __str__(self) -> str:
        """Render the record value in RFC 8659 issue-value syntax."""
        parts = [self.issuer_domain_name, f"accountdigest={self.accountdigest}"]
        if self.policy is not None:
            parts.append(f"policy={self.policy}")
        if self.persist_until is not None:
            parts.append(f"persistUntil={self.persist_until}")
        parts.extend(f"{tag}={value}" for tag, value in self.parameters)
        return "; ".join(parts)


def validation_domain_name(domain: str) -> str:
    """Build the Validation Domain Name for a domain.

    A wildcard identifier is validated through the record for its base domain;
    the wildcard itself is authorized by ``policy=wildcard`` in the record
    value rather than by a separate record name.

    Args:
        domain: The domain being validated, optionally a ``*.`` wildcard.

    Returns:
        The Validation Domain Name (e.g. ``_validation-persist.example.com``).

    Example:
        >>> validation_domain_name("example.com")
        '_validation-persist.example.com'
        >>> validation_domain_name("*.example.com")
        '_validation-persist.example.com'
    """
    base = domain[2:] if domain.startswith("*.") else domain
    return f"{PERSIST_LABEL}.{base}"


def reverse_zone_domain_name(address: str) -> str:
    """Build the normalized Reverse Zone Domain Name of an IP address.

    Draft section 7.1: reversed decimal octets under ``in-addr.arpa`` for IPv4,
    32 reversed lowercase nibbles under ``ip6.arpa`` for IPv6, in lowercase
    ASCII with no trailing dot. This name is both where the record lives and
    the ``domain_name`` hashed into the accountdigest (draft section 12.2).

    Example:
        >>> reverse_zone_domain_name("192.0.2.1")
        '1.2.0.192.in-addr.arpa'

    Raises:
        DnsPersistError: If ``address`` is not an IP address.
    """
    try:
        return ipaddress.ip_address(address).reverse_pointer.lower()
    except ValueError:
        raise DnsPersistError(f"Invalid IP address: {address!r}") from None


def ip_validation_domain_name(address: str) -> str:
    """Build the Validation Domain Name for an ``ip`` identifier (draft section 7.1).

    Example:
        >>> ip_validation_domain_name("192.0.2.1")
        '_ip-validation-persist.1.2.0.192.in-addr.arpa'
    """
    return f"{IP_PERSIST_LABEL}.{reverse_zone_domain_name(address)}"


def _digest_domain_name(domain: str) -> str:
    """Normalize a domain to the form hashed into the accountdigest.

    Draft section 12.2: the input must already be ASCII, with internationalized
    labels as A-labels; non-ASCII input is rejected rather than converted, so
    that no Unicode mapping (such as IDNA2003 turning ``faß`` into ``fass``)
    can change the name. ASCII letters are lowercased and a trailing dot is
    removed. A ``*.`` wildcard prefix is dropped, since the record lives at the
    base domain's Validation Domain Name.
    """
    if not domain.isascii():
        raise DnsPersistError(
            f"Domain name must be ASCII with A-labels (draft section 12.2): {domain!r}"
        )
    name = domain.removeprefix("*.").rstrip(".").lower()
    if not name or len(name) > _MAX_ISSUER_NAME_LENGTH:
        raise DnsPersistError(f"Invalid domain name: {domain!r}")
    if name != "*" and any(
        not label or len(label) > _MAX_LABEL_LENGTH for label in name.split(".")
    ):
        raise DnsPersistError(f"Invalid domain name: {domain!r}")
    return name


def compute_account_digest(
    domain: str,
    account_thumbprint: str,
    account_url: str,
    algorithm: str = ACCOUNT_DIGEST_ALGORITHM,
) -> str:
    """Compute the ``accountdigest`` value (draft section 4.1 item 3).

    The digest is ``H(length_of_domain || domain_name || key || account_URL)``,
    base64url-encoded without padding and prefixed with the hash name.

    Args:
        domain: The FQDN being validated (a ``*.`` prefix is ignored).
        account_thumbprint: The account key's base64url SHA-256 JWK thumbprint
            (RFC 7638), the 43-character string used in key authorizations.
        account_url: The ACME account URL.
        algorithm: Hash Name String. Only ``sha-256``, the one every CA must
            accept, is supported.

    Returns:
        The value, e.g. ``"sha-256/Kq3..."``.

    Raises:
        DnsPersistError: If an input is malformed or the algorithm unsupported.
    """
    if algorithm != ACCOUNT_DIGEST_ALGORITHM:
        raise DnsPersistError(f"Unsupported accountdigest algorithm: {algorithm!r}")
    if len(account_thumbprint) != _THUMBPRINT_LENGTH or not _TOKEN_RE.fullmatch(account_thumbprint):
        raise DnsPersistError("account_thumbprint must be a 43-character base64url SHA-256 thumbprint")
    if not account_url or not account_url.isascii():
        raise DnsPersistError(f"Invalid account URL: {account_url!r}")

    name = _digest_domain_name(domain).encode("ascii")
    preimage = bytes([len(name)]) + name + account_thumbprint.encode("ascii") + account_url.encode("ascii")
    digest = base64.urlsafe_b64encode(hashlib.sha256(preimage).digest()).rstrip(b"=")
    return f"{algorithm}/{digest.decode('ascii')}"


def build_record_value(
    issuer_domain_name: str,
    accountdigest: str,
    policy: str | None = None,
    persist_until: int | datetime | None = None,
    parameters: dict[str, str] | None = None,
) -> str:
    """Build a DNS-PERSIST-01 TXT record value.

    The result follows the ``issue-value`` syntax of RFC 8659 section 4.2.

    Args:
        issuer_domain_name: An Issuer Domain Name from the challenge's
            ``issuerDomainNames`` list.
        accountdigest: The value from :func:`compute_account_digest`.
        policy: Optional policy, e.g. :data:`WILDCARD_POLICY`.
        persist_until: Optional expiry, as a UNIX timestamp or a datetime.
            Naive datetimes are interpreted as UTC.
        parameters: Optional additional parameters. ``accounturi`` is refused:
            the CA must reject a record carrying it (draft section 4.1).

    Returns:
        The record value, e.g. ``"ca.example; accountdigest=sha-256/Kq3..."``.

    Raises:
        DnsPersistError: If any component is not representable in issue-value
            syntax. The issuer domain name originates from the CA, so it is
            validated rather than trusted: a value containing ``";"`` would
            otherwise inject extra parameters into the published record.
    """
    if not _is_valid_issuer(issuer_domain_name):
        raise DnsPersistError(
            f"Invalid issuer domain name: {issuer_domain_name!r}"
        )

    if not _DIGEST_RE.fullmatch(accountdigest):
        raise DnsPersistError(
            f"accountdigest must look like <hash-alg>/<base64url-digest>: {accountdigest!r}"
        )

    parts = [issuer_domain_name, f"accountdigest={accountdigest}"]

    if policy is not None:
        parts.append(f"policy={_check_value('policy', policy)}")

    if persist_until is not None:
        parts.append(f"persistUntil={_normalize_persist_until(persist_until)}")

    for tag, value in (parameters or {}).items():
        if not _TAG_RE.fullmatch(tag):
            raise DnsPersistError(f"Invalid parameter tag: {tag!r}")
        if tag.lower() in _RESERVED_TAGS:
            raise DnsPersistError(f"Parameter {tag!r} is set through its own argument or is refused")
        parts.append(f"{tag}={_check_value(tag, value)}")

    return "; ".join(parts)


def parse_record_value(value: str) -> PersistRecordValue:
    """Parse a DNS-PERSIST-01 TXT record value.

    Args:
        value: The raw TXT record value.

    Returns:
        The parsed record.

    Raises:
        DnsPersistError: If the value is not a well-formed issue-value, is
            missing the mandatory ``accountdigest`` parameter, repeats a
            recognized parameter or carries ``accounturi``.

    Example:
        >>> parsed = parse_record_value("ca.example; accountdigest=sha-256/abc")
        >>> parsed.issuer_domain_name
        'ca.example'
    """
    segments = value.split(";")
    issuer = segments[0].strip()

    if not _is_valid_issuer(issuer):
        raise DnsPersistError(f"Invalid issuer domain name: {issuer!r}")

    accountdigest: str | None = None
    policy: str | None = None
    persist_until: int | None = None
    extra: list[tuple[str, str]] = []
    seen: set[str] = set()

    for segment in segments[1:]:
        segment = segment.strip()
        if not segment:
            # RFC 8659 permits trailing/empty separators.
            continue

        tag, sep, raw = segment.partition("=")
        if not sep:
            raise DnsPersistError(f"Parameter is not a tag=value pair: {segment!r}")

        tag = tag.strip()
        raw = raw.strip()
        if not _TAG_RE.fullmatch(tag):
            raise DnsPersistError(f"Invalid parameter tag: {tag!r}")

        # Draft section 4.1 item 1: names are matched ASCII case-insensitively,
        # a recognized parameter may occur only once, and accounturi (used by
        # earlier revisions) makes the record malformed.
        name = tag.lower()
        if name == "accounturi":
            raise DnsPersistError(
                "accounturi is not allowed: use accountdigest (draft-ietf-acme-dns-persist-04)"
            )
        if name in _RECOGNIZED_TAGS:
            if name in seen:
                raise DnsPersistError(f"Parameter {tag!r} occurs more than once")
            seen.add(name)

        if name == "accountdigest":
            accountdigest = _check_value(tag, raw)
        elif name == "policy":
            policy = _check_value(tag, raw)
        elif name == "persistuntil":
            if not (raw.isascii() and raw.isdigit()) or int(raw) > _MAX_PERSIST_UNTIL:
                raise DnsPersistError(
                    f"persistUntil is not a valid integer timestamp: {raw!r}"
                )
            persist_until = int(raw)
        else:
            extra.append((tag, _check_value(tag, raw)))

    if not accountdigest or not _DIGEST_RE.fullmatch(accountdigest):
        raise DnsPersistError("Record is missing a valid mandatory accountdigest parameter")

    return PersistRecordValue(
        issuer_domain_name=issuer,
        accountdigest=accountdigest,
        policy=policy,
        persist_until=persist_until,
        parameters=tuple(extra),
    )


def select_issuer_domain_name(
    issuer_domain_names: Sequence[str],
    preferred: str | None = None,
) -> str:
    """Choose which Issuer Domain Name to publish.

    Args:
        issuer_domain_names: The list offered by the challenge.
        preferred: An Issuer Domain Name to prefer, if the CA offers it.

    Returns:
        ``preferred`` when the CA offers it, otherwise the first offered name.

    Raises:
        DnsPersistError: If the CA offered no names, more than 10, a malformed
            name, or if ``preferred`` was
            given but is not among them. Publishing a name the CA did not
            offer would fail validation, so this is reported rather than
            silently falling back.
    """
    # Draft section 3.1: an empty array, more than 10 entries, or an entry that
    # is not a lowercase A-label without trailing dot makes the challenge malformed.
    if not issuer_domain_names:
        raise DnsPersistError("Challenge offered no issuerDomainNames")
    if len(issuer_domain_names) > MAX_ISSUER_DOMAIN_NAMES:
        raise DnsPersistError(
            f"Challenge offered {len(issuer_domain_names)} issuerDomainNames; "
            f"the maximum is {MAX_ISSUER_DOMAIN_NAMES}"
        )
    for name in issuer_domain_names:
        if (
            not name.isascii()
            or name != name.lower()
            or len(name) > _MAX_ISSUER_NAME_LENGTH
            or not _is_valid_issuer(name)
        ):
            raise DnsPersistError(f"Malformed issuer domain name: {name!r}")

    if preferred is None:
        return issuer_domain_names[0]

    if preferred not in issuer_domain_names:
        raise DnsPersistError(
            f"Preferred issuer domain name {preferred!r} is not offered by the CA; "
            f"available: {', '.join(issuer_domain_names)}"
        )

    return preferred


def _check_value(tag: str, value: str) -> str:
    """Validate a parameter value against RFC 8659 issue-value syntax."""
    if not _VALUE_RE.fullmatch(value):
        raise DnsPersistError(
            f"Invalid value for parameter {tag!r}: {value!r} "
            "(must be printable US-ASCII without ';' or whitespace)"
        )
    return value


def _normalize_persist_until(persist_until: int | datetime) -> int:
    """Coerce a persistUntil value to an integer UNIX timestamp.

    Draft section 4.1 item 5: the value is one or more ASCII digits, so it
    cannot be negative, and it must not exceed 2^63 - 1; a CA treats any
    other value as malformed, so such a record is refused here.

    Raises:
        DnsPersistError: If the timestamp is negative or too large.
    """
    if isinstance(persist_until, datetime):
        moment = persist_until
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        value = int(moment.timestamp())
    else:
        value = int(persist_until)
    if not 0 <= value <= _MAX_PERSIST_UNTIL:
        raise DnsPersistError(
            f"persistUntil must be between 0 and {_MAX_PERSIST_UNTIL}: {value}"
        )
    return value


class DnsPersistHandler(ABC):
    """Abstract base class for DNS-PERSIST-01 challenge handlers.

    This is deliberately a separate interface from
    :class:`~acmeow.handlers.base.ChallengeHandler`: DNS-PERSIST-01 has no
    token and no key authorization, and its record is meant to outlive the
    validation, so the ``setup``/``cleanup`` contract of the other challenge
    types does not apply.

    Example:
        >>> class MyPersistHandler(DnsPersistHandler):
        ...     def setup(self, domain, record_name, record_value):
        ...         dns_api.upsert(record_name, "TXT", record_value)
    """

    propagation_delay: int = 60
    """Seconds to wait after publishing the record before notifying the CA."""

    persist: bool = True
    """Whether the record is kept after validation. See :meth:`cleanup`."""

    @abstractmethod
    def setup(self, domain: str, record_name: str, record_value: str) -> None:
        """Publish the persistent validation record.

        Implementations should treat this as an upsert: the record name is
        stable per domain, so a record left over from an earlier issuance may
        already exist and should be replaced rather than duplicated.

        Args:
            domain: The domain being validated (may be a ``*.`` wildcard).
            record_name: The Validation Domain Name to publish at.
            record_value: The issue-value formatted TXT record value.

        Raises:
            Exception: If the record cannot be published.
        """

    def cleanup(self, domain: str, record_name: str) -> None:  # noqa: B027
        """Remove the validation record.

        The default implementation does nothing. The record authorizes future
        issuance, so removing it after a successful validation would discard
        the benefit of using this challenge type at all. Override only when
        the record is genuinely meant to be single-use.

        Args:
            domain: The domain that was validated.
            record_name: The Validation Domain Name that was published.
        """


class CallbackDnsPersistHandler(DnsPersistHandler):
    """DNS-PERSIST-01 handler backed by user-provided callbacks.

    Args:
        create_record: Callback publishing the TXT record.
            Signature: ``(domain, record_name, record_value) -> None``.
        delete_record: Optional callback removing the TXT record.
            Signature: ``(domain, record_name) -> None``. Only invoked when
            ``persist`` is False.
        propagation_delay: Seconds to wait after publishing. Default 60.
        persist: Whether to keep the record after validation. Default True,
            matching the intent of the challenge type.

    Example:
        >>> def upsert(domain, name, value):
        ...     dns_api.upsert(name, "TXT", value)
        >>> handler = CallbackDnsPersistHandler(upsert)
    """

    def __init__(
        self,
        create_record: Callable[[str, str, str], None],
        delete_record: Callable[[str, str], None] | None = None,
        propagation_delay: int = 60,
        persist: bool = True,
    ) -> None:
        self._create_record = create_record
        self._delete_record = delete_record
        self.propagation_delay = propagation_delay
        self.persist = persist

    def setup(self, domain: str, record_name: str, record_value: str) -> None:
        """Publish the persistent validation record via the callback."""
        logger.info(
            "Publishing DNS-PERSIST TXT record: %s = %s",
            record_name,
            record_value,
        )
        self._create_record(domain, record_name, record_value)

    def cleanup(self, domain: str, record_name: str) -> None:
        """Remove the record, if ``persist`` is False and a callback was given."""
        if self.persist:
            logger.debug("Keeping persistent record %s", record_name)
            return

        if self._delete_record is None:
            logger.warning(
                "persist=False but no delete_record callback was provided; "
                "leaving %s in place",
                record_name,
            )
            return

        logger.info("Removing DNS-PERSIST TXT record: %s", record_name)
        try:
            self._delete_record(domain, record_name)
        except Exception as e:
            logger.warning("Failed to remove record %s: %s", record_name, e)


class ManualDnsPersistHandler(DnsPersistHandler):
    """DNS-PERSIST-01 handler that prints the record and waits for confirmation.

    Intended for domains whose DNS is managed by hand or by another team.

    Args:
        propagation_delay: Seconds to wait after confirmation. Default 0,
            since the operator confirms the record is already live.
        prompt: Whether to block on input() until the operator confirms.
            Default True. Set False for unattended runs that only need the
            record printed to the log.

    Example:
        >>> client.complete_dns_persist_challenges(ManualDnsPersistHandler())
    """

    def __init__(self, propagation_delay: int = 0, prompt: bool = True) -> None:
        self.propagation_delay = propagation_delay
        self._prompt = prompt

    def setup(self, domain: str, record_name: str, record_value: str) -> None:
        """Print the record and optionally wait for the operator."""
        message = (
            f"\nPublish the following DNS record to validate {domain}:\n\n"
            f"  {record_name}. IN TXT \"{record_value}\"\n\n"
            "Keep this record published -- it authorizes future issuance.\n"
        )
        logger.info(
            "Manual DNS-PERSIST record required: %s = %s", record_name, record_value
        )
        print(message)

        if self._prompt:
            input("Press Enter once the record is live... ")

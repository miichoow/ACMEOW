"""Account model for ACME protocol.

Manages ACME account state, keys, and persistence.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from urllib.parse import quote, urlparse

from cryptography.hazmat.primitives.asymmetric import ec

from acmeow._internal.crypto import (
    generate_account_key,
    get_jwk,
    get_jwk_thumbprint,
    load_private_key,
    serialize_private_key,
)
from acmeow._internal.idn import to_a_labels
from acmeow.enums import AccountStatus
from acmeow.exceptions import AcmeAuthenticationError, AcmeConfigurationError

logger = logging.getLogger(__name__)

# RFC 8555 section 7.3: a "mailto" contact must have neither hfields (RFC 6068,
# the "?name=value" part) nor more than one addr-spec. The address is therefore
# a single local@domain with no separator, query, whitespace or display name.
_EMAIL_RE = re.compile(r"[^@\s,;?<>\"()\[\]\\:%]+@[^@\s,;?<>\"()\[\]\\:%]+")

# RFC 6068 section 2: characters of an addr-spec that may stay as they are in a
# mailto URI. Everything else (non-ASCII, "/", "#", "&", ";", "=", ...) is
# percent-encoded as UTF-8.
_MAILTO_SAFE = "!$'*+-._~"


def mailto_uri(email: str) -> str:
    """Build the ``mailto`` contact URI of an address (RFC 6068 section 2).

    The local part is percent-encoded (UTF-8 for non-ASCII characters) and an
    internationalized domain is sent in its IDNA A-label form, so the result
    is always an ASCII URI whose path is exactly the address.

    Raises:
        AcmeConfigurationError: If the address cannot go in a single
            ``mailto`` contact.
    """
    if not Account._is_valid_email(email):
        raise AcmeConfigurationError(f"Invalid email address: {email}")
    local, _, domain = email.rpartition("@")
    try:
        domain = to_a_labels(domain)
    except UnicodeError as e:
        raise AcmeConfigurationError(f"Invalid email address: {email}") from e
    return f"mailto:{quote(local, safe=_MAILTO_SAFE)}@{domain}"


def server_storage_name(server_url: str) -> str:
    """Directory name under ``accounts/`` that identifies one ACME directory.

    The name carries the host, the port when there is one and the directory
    path, so two directories on the same host (``/acme/OV`` and ``/acme/DV``)
    or two servers on different ports never share an account. A trailing
    ``/`` does not change the name.
    """
    parts = urlparse(server_url)
    name = parts.hostname or "unknown"
    if parts.port is not None:
        name += f"_{parts.port}"
    path = re.sub(r"[^A-Za-z0-9._-]+", "_", parts.path.strip("/")).strip("_")
    if path:
        name += f"_{path}"
    return name


NO_CONTACT_NAME = "_no-contact"
"""Directory name used to store an account that has no contact."""


class Account:
    """ACME account management.

    Handles account creation, key management, and persistence of account
    data to disk. Account keys use EC P-256 (SECP256R1) as recommended
    by the ACME specification.

    Args:
        email: Account email address. ``None`` or an empty string creates an
            account without a contact, which RFC 8555 section 7.3 allows.
        storage_path: Base directory for storing account data.
        server_url: ACME server URL (used to organize storage by server).

    Raises:
        AcmeConfigurationError: If email is invalid.
    """

    def __init__(
        self,
        email: str | None,
        storage_path: Path,
        server_url: str,
    ) -> None:
        email = email or None
        if email is not None:
            mailto_uri(email)  # raises AcmeConfigurationError if unusable

        self._email = email
        # Storage name. "_no-contact" has no "@", so it cannot collide with an address.
        name = email if email is not None else NO_CONTACT_NAME
        self._storage_path = storage_path
        self._server_url = server_url
        self._server_name = server_storage_name(server_url)

        self._key: ec.EllipticCurvePrivateKey | None = None
        self._jwk: dict[str, str] | None = None
        self._thumbprint: str | None = None
        self._uri: str | None = None
        self._status: AccountStatus | None = None

        # Set up paths. The directory keeps the name the account was created
        # with, so after update_account it is found by its stored address.
        self._account_dir = self._locate_account_dir(name, email)
        self._key_path = self._account_dir / "keys" / f"{self._account_dir.name}.key"
        self._account_path = self._account_dir / "account.json"

        # Try to load existing account
        self._load_existing_account()

    @property
    def email(self) -> str | None:
        """Account email address, or None if the account has no contact."""
        return self._email

    @property
    def key(self) -> ec.EllipticCurvePrivateKey:
        """Account private key.

        Raises:
            AcmeAuthenticationError: If key is not initialized.
        """
        if self._key is None:
            raise AcmeAuthenticationError("Account key not initialized")
        return self._key

    @property
    def has_key(self) -> bool:
        """Whether the account key is loaded."""
        return self._key is not None

    @property
    def key_path(self) -> Path:
        """File the account key is stored in."""
        return self._key_path

    @property
    def jwk(self) -> dict[str, str]:
        """JSON Web Key representation of public key.

        Raises:
            AcmeAuthenticationError: If key is not initialized.
        """
        if self._jwk is None:
            raise AcmeAuthenticationError("Account JWK not initialized")
        return self._jwk

    @property
    def thumbprint(self) -> str:
        """JWK thumbprint for key authorization.

        Raises:
            AcmeAuthenticationError: If key is not initialized.
        """
        if self._thumbprint is None:
            raise AcmeAuthenticationError("Account thumbprint not initialized")
        return self._thumbprint

    @property
    def uri(self) -> str | None:
        """Account URI from the ACME server."""
        return self._uri

    @property
    def status(self) -> AccountStatus | None:
        """Account status."""
        return self._status

    @property
    def exists(self) -> bool:
        """Check if account data exists on disk."""
        return self._account_path.exists() and self._key_path.exists()

    @property
    def is_valid(self) -> bool:
        """Check if account is valid and ready for use."""
        return (
            self._key is not None
            and self._uri is not None
            and self._status == AccountStatus.VALID
        )

    @property
    def contact(self) -> str | None:
        """Contact URL for the account (mailto: format), or None if there is none."""
        return mailto_uri(self._email) if self._email is not None else None

    def create_key(self) -> None:
        """Generate a new account key.

        Creates a new EC P-256 private key and saves it to disk.

        Raises:
            AcmeAuthenticationError: If key already exists.
        """
        if self._key is not None:
            raise AcmeAuthenticationError("Account key already exists")

        logger.info("Generating new account key for %s", self._email)
        self._key = generate_account_key()
        self._jwk = get_jwk(self._key)
        self._thumbprint = get_jwk_thumbprint(self._jwk)

        # Save key to disk
        self._key_path.parent.mkdir(parents=True, exist_ok=True)
        self._key_path.write_bytes(serialize_private_key(self._key))
        logger.debug("Account key saved to %s", self._key_path)

    def save(self, uri: str, status: str) -> None:
        """Save account data after registration.

        Args:
            uri: Account URI from the ACME server.
            status: Account status string.
        """
        self._uri = uri
        self._status = AccountStatus(status)

        account_data = {
            "email": self._email,
            "uri": self._uri,
            "status": self._status.value,
        }

        self._account_dir.mkdir(parents=True, exist_ok=True)
        self._account_path.write_text(json.dumps(account_data, indent=2))
        logger.info("Account saved: %s", self._uri)

    def update_email(self, email: str) -> None:
        """Change the contact address after the server accepted the update.

        The new address is stored in ``account.json`` and used for
        :attr:`email` and :attr:`contact`. The storage directory keeps the
        name it was created with.

        Args:
            email: The new contact address.

        Raises:
            AcmeConfigurationError: If the address cannot go in a single
                ``mailto`` contact.
        """
        mailto_uri(email)
        self._email = email
        if self._uri is not None and self._status is not None:
            self.save(self._uri, self._status.value)

    def update_key(self, new_key: ec.EllipticCurvePrivateKey) -> None:
        """Update the account key after a key rollover.

        Args:
            new_key: The new EC P-256 private key.
        """
        self._key = new_key
        self._jwk = get_jwk(self._key)
        self._thumbprint = get_jwk_thumbprint(self._jwk)

        # Save new key to disk
        self._key_path.parent.mkdir(parents=True, exist_ok=True)
        self._key_path.write_bytes(serialize_private_key(self._key))
        logger.info("Account key updated and saved to %s", self._key_path)

    def _load_existing_account(self) -> None:
        """Load existing account data and key from disk."""
        # The key alone is enough to load: when newAccount reached the server but
        # its response was lost, account.json was never written, and the key must
        # survive so registering again returns the same account (RFC 8555 7.3.1).
        if not self._key_path.exists():
            logger.debug("No existing account found for %s", self._email)
            return

        try:
            key_data = self._key_path.read_bytes()
            loaded_key = load_private_key(key_data)
            if not isinstance(loaded_key, ec.EllipticCurvePrivateKey):
                raise AcmeAuthenticationError("Invalid account key type")
            self._key = loaded_key
            self._jwk = get_jwk(self._key)
            self._thumbprint = get_jwk_thumbprint(self._jwk)
        except Exception as e:
            logger.warning("Failed to load account key %s: %s", self._key_path, e)
            self._reset()
            return

        # A damaged account.json costs only the URL and status: the key is
        # kept, so registering again with it returns the existing account
        # (RFC 8555 section 7.3.1) and rewrites the file.
        try:
            account_data = json.loads(self._account_path.read_text())
            self._uri = account_data.get("uri")
            # The contact may have changed since creation (update_account):
            # the stored address is the one the server holds.
            stored_email = account_data.get("email")
            if isinstance(stored_email, str) and self._is_valid_email(stored_email):
                self._email = stored_email
            status = account_data.get("status")
            if status:
                self._status = AccountStatus(status)
        except FileNotFoundError:
            logger.debug("No account data %s: registration was not completed", self._account_path)
            return
        except Exception as e:
            logger.warning("Failed to read account data %s: %s", self._account_path, e)
            self._uri = None
            self._status = None
            return

        logger.info("Loaded existing account: %s", self._uri)

    def _locate_account_dir(self, name: str, email: str | None) -> Path:
        """Directory of the account for ``email`` on this server.

        The directory is named after the address the account was created
        with. When none has that name, an account whose stored contact is
        ``email`` (changed with update_account) is used, so that changing the
        address never leads to a second registration with a new key.
        """
        server_dir = self._server_dir()
        default = server_dir / name
        if email is None or (default / "account.json").exists() or not server_dir.is_dir():
            return default
        for candidate in sorted(server_dir.iterdir()):
            try:
                data = json.loads((candidate / "account.json").read_text())
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get("email") == email:
                return candidate
        return default

    def _server_dir(self) -> Path:
        """Directory holding the accounts of this ACME server.

        Older versions named it after the host alone. That directory is still
        used when it holds an account registered at this very server, so
        existing accounts keep working; it is never used for another server.
        """
        accounts = self._storage_path / "accounts"
        current = accounts / self._server_name
        host = urlparse(self._server_url).hostname or "unknown"
        legacy = accounts / host
        if current.exists() or legacy == current or not legacy.is_dir():
            return current
        netloc = urlparse(self._server_url).netloc.lower()
        for candidate in legacy.iterdir():
            try:
                data = json.loads((candidate / "account.json").read_text())
                uri = data.get("uri") if isinstance(data, dict) else None
            except (OSError, ValueError):
                continue
            if isinstance(uri, str) and urlparse(uri).netloc.lower() == netloc:
                return legacy
        return current

    def _reset(self) -> None:
        """Reset account state."""
        self._key = None
        self._jwk = None
        self._thumbprint = None
        self._uri = None
        self._status = None

    @staticmethod
    def _is_valid_email(email: str) -> bool:
        """Validate that the address can go in a single mailto contact (RFC 8555 s7.3).

        Args:
            email: Email address to validate.

        Returns:
            True if email appears valid.
        """
        return bool(_EMAIL_RE.fullmatch(email))

    def get_certificate_paths(self, common_name: str) -> tuple[Path, Path]:
        """Get the paths for storing a certificate and its key.

        Args:
            common_name: Certificate common name.

        Returns:
            Tuple of (certificate_path, key_path).
        """
        # Sanitize filename
        safe_name = "".join(
            c if c.isalnum() or c in ".-_" else "_"
            for c in common_name
        )
        cert_dir = self._storage_path / "certificates"
        return (
            cert_dir / f"{safe_name}.crt",
            cert_dir / f"{safe_name}.key",
        )

"""Cryptographic utilities for the ACME client library.

Provides key generation, CSR creation, JWS signing, and related
cryptographic operations required by the ACME protocol.
"""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, Any

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID

from acmeow._internal.encoding import base64url_encode, json_bytes
from acmeow.enums import KeyType
from acmeow.exceptions import AcmeConfigurationError

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric import mldsa

    from acmeow.models.identifier import Identifier

    CertKeyTypes = (
        rsa.RSAPrivateKey
        | ec.EllipticCurvePrivateKey
        | mldsa.MLDSA44PrivateKey
        | mldsa.MLDSA65PrivateKey
        | mldsa.MLDSA87PrivateKey
    )
else:
    # ML-DSA needs cryptography>=51, so it is not named at runtime.
    CertKeyTypes = Any

logger = logging.getLogger(__name__)

# RFC 5280 appendix A: ub-common-name is 64, so a longer value is not encodable.
MAX_COMMON_NAME_LENGTH = 64

# Type alias for keys that can sign certificates/CSRs
SigningKeyTypes = rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey


def _mldsa_module() -> Any:
    """Import the ML-DSA module, which needs cryptography>=51.0.1."""
    try:
        from cryptography.hazmat.primitives.asymmetric import mldsa
    except ImportError as e:
        raise AcmeConfigurationError(
            "ML-DSA key types need cryptography>=51.0.1 "
            "(pip install 'acmeow[pqc]')"
        ) from e
    return mldsa


def is_mldsa_key(key: object) -> bool:
    """Whether ``key`` is an ML-DSA private key (False if unsupported)."""
    try:
        mldsa = _mldsa_module()
    except AcmeConfigurationError:
        return False
    return isinstance(
        key, (mldsa.MLDSA44PrivateKey, mldsa.MLDSA65PrivateKey, mldsa.MLDSA87PrivateKey)
    )


def signature_hash(key: object) -> hashes.SHA256 | hashes.SHA384 | hashes.SHA512 | None:
    """Hash algorithm to sign certificates and CSRs with ``key``.

    RFC 5480 section 4 recommends a hash that matches the curve: SHA-256 with
    P-256, SHA-384 with P-384 and SHA-512 with P-521. RSA keys use SHA-256.
    ML-DSA hashes internally, so it takes no hash algorithm (None).
    """
    if is_mldsa_key(key):
        return None
    if isinstance(key, ec.EllipticCurvePrivateKey):
        if key.curve.key_size >= 521:
            return hashes.SHA512()
        if key.curve.key_size >= 384:
            return hashes.SHA384()
    return hashes.SHA256()


def generate_private_key(key_type: KeyType) -> CertKeyTypes:
    """Generate a private key of the specified type.

    Args:
        key_type: The type and size of key to generate.

    Returns:
        Generated private key (RSA, EC or ML-DSA).

    Raises:
        AcmeConfigurationError: If the key type is not supported.
    """
    match key_type:
        case KeyType.RSA2048:
            return rsa.generate_private_key(public_exponent=65537, key_size=2048)
        case KeyType.RSA3072:
            return rsa.generate_private_key(public_exponent=65537, key_size=3072)
        case KeyType.RSA4096:
            return rsa.generate_private_key(public_exponent=65537, key_size=4096)
        case KeyType.RSA8192:
            return rsa.generate_private_key(public_exponent=65537, key_size=8192)
        case KeyType.EC256:
            return ec.generate_private_key(ec.SECP256R1())
        case KeyType.EC384:
            return ec.generate_private_key(ec.SECP384R1())
        case KeyType.MLDSA44:
            return _mldsa_module().MLDSA44PrivateKey.generate()  # type: ignore[no-any-return]
        case KeyType.MLDSA65:
            return _mldsa_module().MLDSA65PrivateKey.generate()  # type: ignore[no-any-return]
        case KeyType.MLDSA87:
            return _mldsa_module().MLDSA87PrivateKey.generate()  # type: ignore[no-any-return]
        case _:
            raise AcmeConfigurationError(f"Unsupported key type: {key_type}")


def generate_account_key() -> ec.EllipticCurvePrivateKey:
    """Generate an EC P-256 private key for ACME account.

    Account keys use EC P-256 (SECP256R1) as recommended by the ACME
    specification for smaller signatures and faster verification.

    Returns:
        EC P-256 private key.
    """
    return ec.generate_private_key(ec.SECP256R1())


def serialize_private_key(key: CertKeyTypes, password: bytes | None = None) -> bytes:
    """Serialize a private key to PEM format.

    Args:
        key: Private key to serialize.
        password: Optional password for encryption.

    Returns:
        PEM-encoded private key bytes.
    """
    encryption = (
        serialization.BestAvailableEncryption(password)
        if password
        else serialization.NoEncryption()
    )
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=encryption,
    )


def load_private_key(pem_data: bytes, password: bytes | None = None) -> SigningKeyTypes:
    """Load a private key from PEM format.

    Args:
        pem_data: PEM-encoded private key bytes.
        password: Optional password for decryption.

    Returns:
        Loaded private key (RSA or EC).

    Raises:
        ValueError: If the key type is not supported.
    """
    key = serialization.load_pem_private_key(pem_data, password=password)
    if not isinstance(key, (rsa.RSAPrivateKey, ec.EllipticCurvePrivateKey)):
        raise ValueError(f"Unsupported key type: {type(key)}")
    return key


def get_jwk(key: ec.EllipticCurvePrivateKey) -> dict[str, str]:
    """Get the JWK (JSON Web Key) representation of an EC public key.

    Creates a JWK with the public key components in the format required
    by the ACME protocol. Keys are sorted alphabetically as required
    for thumbprint calculation.

    Args:
        key: EC private key.

    Returns:
        JWK dictionary with kty, crv, x, and y fields.
    """
    public_key = key.public_key()
    public_numbers = public_key.public_numbers()

    # Pad coordinates to 32 bytes (256 bits) for P-256
    x_bytes = public_numbers.x.to_bytes(32, byteorder="big")
    y_bytes = public_numbers.y.to_bytes(32, byteorder="big")

    return {
        "crv": "P-256",
        "kty": "EC",
        "x": base64url_encode(x_bytes),
        "y": base64url_encode(y_bytes),
    }


def get_jwk_thumbprint(jwk: dict[str, str]) -> str:
    """Calculate the JWK thumbprint.

    Computes the SHA-256 hash of the canonical JWK representation
    as defined in RFC 7638.

    Args:
        jwk: JWK dictionary.

    Returns:
        Base64url-encoded SHA-256 thumbprint.
    """
    # Create canonical JWK with required members in lexicographic order
    canonical = {"crv": jwk["crv"], "kty": jwk["kty"], "x": jwk["x"], "y": jwk["y"]}
    thumbprint_input = json_bytes(canonical)
    digest = hashlib.sha256(thumbprint_input).digest()
    return base64url_encode(digest)


def create_csr(
    identifiers: list[Identifier],
    key: CertKeyTypes,
    common_name: str | None = None,
) -> bytes:
    """Create a Certificate Signing Request (CSR).

    Creates a CSR with all identifiers as Subject Alternative Names (SANs).
    The first identifier is also used as the Common Name (CN), unless it is
    longer than 64 characters (RFC 5280 ``ub-common-name``): RFC 8555 section
    7.4 allows an identifier to appear in the SAN only, so the subject is then
    left empty and the SAN extension is marked critical (RFC 5280 section
    4.1.2.6).

    Args:
        identifiers: List of identifiers (domains/IPs) for the certificate.
        key: Private key for signing the CSR.
        common_name: Optional CN override (defaults to first identifier). It
            must be one of ``identifiers``.

    Returns:
        DER-encoded CSR bytes.

    Raises:
        AcmeConfigurationError: If no identifiers are provided, or an explicit
            ``common_name`` is longer than 64 characters or is not one of the
            identifiers.
    """
    if not identifiers:
        raise AcmeConfigurationError("At least one identifier is required for CSR")

    cn: str | None
    if common_name:
        if len(common_name) > MAX_COMMON_NAME_LENGTH:
            raise AcmeConfigurationError(
                f"common_name is {len(common_name)} characters; "
                f"the maximum is {MAX_COMMON_NAME_LENGTH} (RFC 5280)"
            )
        # RFC 8555 section 7.4: the CSR MUST request exactly the order's
        # identifiers, so a CN that is not one of them is refused.
        # DNS names compare case-insensitively (RFC 5280 section 7.2).
        if common_name.lower() not in {i.value.lower() for i in identifiers}:
            raise AcmeConfigurationError(
                f"common_name {common_name!r} is not one of the order identifiers "
                "(RFC 8555 section 7.4)"
            )
        cn = common_name
    else:
        first = identifiers[0].value
        cn = first if len(first) <= MAX_COMMON_NAME_LENGTH else None

    # Build subject
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)] if cn else [])

    # Build SANs
    san_entries: list[x509.GeneralName] = []
    for identifier in identifiers:
        if identifier.type.value == "dns":
            san_entries.append(x509.DNSName(identifier.value))
        elif identifier.type.value == "ip":
            import ipaddress

            san_entries.append(x509.IPAddress(ipaddress.ip_address(identifier.value)))

    # Create CSR builder
    builder = x509.CertificateSigningRequestBuilder()
    builder = builder.subject_name(subject)

    if san_entries:
        builder = builder.add_extension(
            x509.SubjectAlternativeName(san_entries),
            critical=cn is None,
        )

    # Sign and return DER encoding, with the hash matching the key (RFC 5480
    # section 4). ML-DSA hashes internally: no hash algorithm.
    csr = builder.sign(key, signature_hash(key))
    return csr.public_bytes(serialization.Encoding.DER)


def sign_es256(key: ec.EllipticCurvePrivateKey, data: bytes) -> bytes:
    """Sign data using ES256 (ECDSA with SHA-256).

    Produces a signature in the R||S format (64 bytes) required by JWS,
    rather than the DER format used by default.

    Args:
        key: EC P-256 private key.
        data: Data to sign.

    Returns:
        64-byte signature in R||S format.
    """
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    # Sign with ECDSA SHA-256
    der_signature = key.sign(data, ec.ECDSA(hashes.SHA256()))

    # Decode DER signature to get r and s integers
    r, s = decode_dss_signature(der_signature)

    # Convert to fixed-width byte arrays (32 bytes each for P-256)
    r_bytes = r.to_bytes(32, byteorder="big")
    s_bytes = s.to_bytes(32, byteorder="big")

    return r_bytes + s_bytes


def get_key_authorization(token: str, thumbprint: str) -> str:
    """Compute the key authorization string for a challenge.

    The key authorization is used to prove control over the account key
    during challenge validation.

    Args:
        token: Challenge token from the ACME server.
        thumbprint: JWK thumbprint of the account key.

    Returns:
        Key authorization string (token.thumbprint).
    """
    return f"{token}.{thumbprint}"


def get_dns_challenge_value(key_authorization: str) -> str:
    """Compute the DNS TXT record value for a DNS-01 challenge.

    The DNS record value is the base64url-encoded SHA-256 hash
    of the key authorization.

    Args:
        key_authorization: Key authorization string.

    Returns:
        Base64url-encoded SHA-256 hash for DNS TXT record.
    """
    digest = hashlib.sha256(key_authorization.encode("utf-8")).digest()
    return base64url_encode(digest)

"""Tests for ML-DSA (FIPS 204) post-quantum key types."""

from __future__ import annotations

import builtins
from typing import Any

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization

from acmeow import AcmeConfigurationError, Identifier, KeyType
from acmeow._internal.crypto import create_csr, generate_private_key, serialize_private_key

mldsa = pytest.importorskip(
    "cryptography.hazmat.primitives.asymmetric.mldsa",
    reason="ML-DSA needs cryptography>=51.0.1",
)

# (key type, key class name, signature algorithm OID)
CASES = [
    (KeyType.MLDSA44, "MLDSA44PrivateKey", "2.16.840.1.101.3.4.3.17"),
    (KeyType.MLDSA65, "MLDSA65PrivateKey", "2.16.840.1.101.3.4.3.18"),
    (KeyType.MLDSA87, "MLDSA87PrivateKey", "2.16.840.1.101.3.4.3.19"),
]


@pytest.mark.parametrize(("key_type", "cls_name", "oid"), CASES)
def test_generate_csr_and_serialize(key_type: KeyType, cls_name: str, oid: str) -> None:
    key = generate_private_key(key_type)
    assert isinstance(key, getattr(mldsa, cls_name))

    csr = x509.load_der_x509_csr(
        create_csr([Identifier.dns("example.com"), Identifier.dns("www.example.com")], key)
    )
    assert csr.is_signature_valid
    assert csr.signature_algorithm_oid.dotted_string == oid
    san = csr.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert san.get_values_for_type(x509.DNSName) == ["example.com", "www.example.com"]

    pem = serialize_private_key(key)
    assert isinstance(serialization.load_pem_private_key(pem, None), getattr(mldsa, cls_name))


def test_pqc_types() -> None:
    assert KeyType.get_pqc_types() == [KeyType.MLDSA44, KeyType.MLDSA65, KeyType.MLDSA87]
    assert not set(KeyType.get_pqc_types()) & set(KeyType.get_rsa_types() + KeyType.get_ec_types())


def test_clear_error_without_mldsa_support(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.endswith("asymmetric") and args and args[2] and "mldsa" in args[2]:
            raise ImportError("no mldsa")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(AcmeConfigurationError, match=r"acmeow\[pqc\]"):
        generate_private_key(KeyType.MLDSA65)

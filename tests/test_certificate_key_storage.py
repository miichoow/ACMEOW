"""The certificate key on disk must always match the certificate next to it."""

from __future__ import annotations

from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fake_acme import FakeAcmeServer, NoopHandler, key_matches_cert, new_client

from acmeow import Identifier, KeyType
from acmeow._internal.crypto import create_csr

DOMAIN = "a.example.com"


def _prepare(tmp_path: Path, server: FakeAcmeServer):
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(DOMAIN)])
    client.complete_challenges(NoopHandler(), verify_dns=False)
    return client


def _issue_internal(tmp_path: Path) -> None:
    client = _prepare(tmp_path, FakeAcmeServer([DOMAIN]))
    client.finalize_order(KeyType.EC256)
    cert, key = client.get_certificate()
    assert key_matches_cert(cert, key)


def test_internal_key_matches_downloaded_certificate(tmp_path: Path) -> None:
    _issue_internal(tmp_path)
    crt = tmp_path / "certificates" / f"{DOMAIN}.crt"
    key = tmp_path / "certificates" / f"{DOMAIN}.key"
    assert key_matches_cert(crt.read_text(), key.read_text())


def test_failed_finalize_keeps_the_existing_certificate_and_key(tmp_path: Path) -> None:
    _issue_internal(tmp_path)
    crt = tmp_path / "certificates" / f"{DOMAIN}.crt"
    key = tmp_path / "certificates" / f"{DOMAIN}.key"
    before = (crt.read_text(), key.read_text())

    client = _prepare(tmp_path, FakeAcmeServer([DOMAIN], fail_finalize=True))
    with pytest.raises(Exception, match="rejected"):
        client.finalize_order(KeyType.EC256)

    assert (crt.read_text(), key.read_text()) == before
    assert key_matches_cert(crt.read_text(), key.read_text())


def test_external_csr_never_returns_a_key_from_an_earlier_issuance(tmp_path: Path) -> None:
    _issue_internal(tmp_path)

    own_key = ec.generate_private_key(ec.SECP256R1())
    csr = create_csr([Identifier.dns(DOMAIN)], own_key)
    client = _prepare(tmp_path, FakeAcmeServer([DOMAIN]))
    client.finalize_order(csr=csr)
    _cert, key = client.get_certificate()

    assert key is None


"""Integration tests against a Pebble ACME test server.

Start it with::

    docker compose -f tests/integration/docker-compose.yml up -d
    pytest -m integration

The tests are skipped when Pebble is not reachable.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import requests
from cryptography import x509

from acmeow import (
    AcmeClient,
    AcmeConfigurationError,
    CallbackHttpHandler,
    ChallengeType,
    Identifier,
    KeyType,
    compute_cert_id,
)

pytestmark = pytest.mark.integration

DIRECTORY = "https://localhost:14000/dir"
CA_BUNDLE = str(Path(__file__).with_name("pebble.minica.pem"))


def _pebble_up() -> bool:
    try:
        return requests.get(DIRECTORY, verify=CA_BUNDLE, timeout=2).ok
    except requests.RequestException:
        return False


@pytest.fixture(scope="module", autouse=True)
def _require_pebble() -> None:
    if not _pebble_up():
        pytest.skip("Pebble is not running on localhost:14000")


@pytest.fixture
def client(tmp_path: Path) -> AcmeClient:
    acme = AcmeClient(DIRECTORY, "test@example.com", tmp_path, verify_ssl=CA_BUNDLE)
    acme.create_account(terms_agreed=True)
    return acme


def issue(client: AcmeClient, domain: str, **order_kwargs: object) -> str:
    """Run a full order against Pebble (validation is always-valid) and return the cert PEM."""
    handler = CallbackHttpHandler(lambda *_: None, lambda *_: None)
    client.create_order([Identifier.dns(domain)], **order_kwargs)  # type: ignore[arg-type]
    client.complete_challenges(handler, ChallengeType.HTTP)
    client.finalize_order(KeyType.EC256)
    cert_pem, _ = client.get_certificate()
    return cert_pem


def test_directory_advertises_ari_and_profiles(client: AcmeClient) -> None:
    assert client.supports_ari
    assert {"default", "shortlived"} <= set(client.profiles)


def test_issue_with_profile(client: AcmeClient) -> None:
    cert_pem = issue(client, "profile.example.com", profile="shortlived")
    assert client.order is not None
    assert client.order.profile == "shortlived"
    assert x509.load_pem_x509_certificate(cert_pem.encode()) is not None


def test_unknown_profile_rejected_before_request(client: AcmeClient) -> None:
    with pytest.raises(AcmeConfigurationError, match="Unknown profile"):
        client.create_order([Identifier.dns("x.example.com")], profile="nope")


def test_renewal_info_for_issued_certificate(client: AcmeClient) -> None:
    cert_pem = issue(client, "ari.example.com")
    info = client.get_renewal_info(cert_pem)
    assert info.cert_id == compute_cert_id(cert_pem)
    assert info.window_start < info.window_end
    assert info.window_start <= info.renewal_time <= info.window_end


def test_renewal_with_replaces(client: AcmeClient) -> None:
    cert_pem = issue(client, "renew.example.com")
    renewed = issue(client, "renew.example.com", replaces=cert_pem)
    assert client.order is not None
    assert client.order.replaces == compute_cert_id(cert_pem)
    assert renewed != cert_pem


def test_renew_if_needed_follows_ari(client: AcmeClient, tmp_path: Path) -> None:
    from acmeow import renew_if_needed

    cert_path, key_path = tmp_path / "c.crt", tmp_path / "c.key"
    cert_path.write_text(issue(client, "renew.example.com"))
    key_path.write_text("old")
    handler = CallbackHttpHandler(lambda *_: None, lambda *_: None)
    common = dict(
        email="test@example.com",
        handler=handler,
        challenge_type=ChallengeType.HTTP,
        storage_path=tmp_path,
        server_url=DIRECTORY,
        verify_ssl=CA_BUNDLE,
    )

    # Expiry fallback alone would renew (threshold is huge); ARI says not yet.
    renewed, _, _ = renew_if_needed(cert_path, key_path, days_before_expiry=100000, **common)
    assert renewed is False

    # force renews, replacing the old certificate.
    old = cert_path.read_text()
    renewed, new_cert, _ = renew_if_needed(cert_path, key_path, force=True, **common)
    assert renewed is True
    assert new_cert != old
    assert cert_path.read_text() == new_cert
    assert key_path.read_text() != "old"

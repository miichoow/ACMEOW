"""Tests for ACME Renewal Information (RFC 9773) and certificate profiles."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from acmeow import (
    AcmeCertificateError,
    AcmeClient,
    AcmeConfigurationError,
    AcmeNetworkError,
    AcmeServerError,
    Identifier,
    RenewalInfo,
    compute_cert_id,
)

# RFC 9773 Section 4.1 example
RFC_AKI = bytes.fromhex("69885B6B87464041E1B37B847BA0AE2CDE01C8D4")
RFC_SERIAL = 0x87654321
RFC_CERT_ID = "aYhba4dGQEHhs3uEe6CuLN4ByNQ.AIdlQyE"

BASE = "https://acme.test"


def make_cert(serial: int = RFC_SERIAL, aki: bytes | None = RFC_AKI) -> str:
    """Build a self-signed PEM certificate with a chosen serial and AKI."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "example.com")])
    now = datetime.now(timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(serial)
        .not_valid_before(now)
        .not_valid_after(now + timedelta(days=90))
    )
    if aki is not None:
        builder = builder.add_extension(
            x509.AuthorityKeyIdentifier(aki, None, None), critical=False
        )
    cert = builder.sign(key, hashes.SHA256())
    return cert.public_bytes(serialization.Encoding.PEM).decode()


def make_client(temp_storage: Path, directory_extra: dict[str, Any] | None = None) -> AcmeClient:
    directory: dict[str, Any] = {
        "newNonce": f"{BASE}/new-nonce",
        "newAccount": f"{BASE}/new-account",
        "newOrder": f"{BASE}/new-order",
    }
    directory.update(directory_extra or {})
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = directory
    response.headers = {}
    with patch("requests.Session.get", return_value=response):
        client = AcmeClient(f"{BASE}/directory", "test@example.com", temp_storage)
    account = MagicMock()
    account.is_valid = True
    account.uri = f"{BASE}/acct/1"
    client._account = account
    return client


def capture_order_payload(client: AcmeClient, **kwargs: Any) -> dict[str, Any]:
    """Run create_order with a mocked server and return the sent payload."""
    order_response = MagicMock()
    order_response.headers = {"Location": f"{BASE}/order/1"}
    order_response.json.return_value = {
        "status": "pending",
        "identifiers": [{"type": "dns", "value": "example.com"}],
        "authorizations": [],
        "finalize": f"{BASE}/order/1/finalize",
        "profile": kwargs.get("profile"),
    }
    with patch.object(client._http, "post", return_value=order_response) as post, \
         patch.object(client, "_fetch_authorizations"):
        order = client.create_order([Identifier.dns("example.com")], save=False, **kwargs)
    assert order.profile == kwargs.get("profile")
    return post.call_args.args[1]


class TestComputeCertId:
    def test_rfc_example(self) -> None:
        assert compute_cert_id(make_cert()) == RFC_CERT_ID

    def test_accepts_bytes_and_object(self) -> None:
        pem = make_cert()
        cert = x509.load_pem_x509_certificate(pem.encode())
        assert compute_cert_id(pem.encode()) == RFC_CERT_ID
        assert compute_cert_id(cert) == RFC_CERT_ID

    def test_full_chain_uses_leaf(self) -> None:
        chain = make_cert() + make_cert(serial=1234, aki=b"\x01" * 20)
        assert compute_cert_id(chain) == RFC_CERT_ID

    @pytest.mark.parametrize(
        ("serial", "expected"),
        [(0x7F, "fw"), (0x80, "AIA"), (0x0100, "AQA")],
    )
    def test_serial_der_encoding(self, serial: int, expected: str) -> None:
        assert compute_cert_id(make_cert(serial=serial)).split(".")[1] == expected

    def test_missing_aki_raises(self) -> None:
        with pytest.raises(AcmeCertificateError, match="Authority Key Identifier"):
            compute_cert_id(make_cert(aki=None))

    def test_invalid_pem_raises(self) -> None:
        with pytest.raises(AcmeCertificateError):
            compute_cert_id("not a cert")


class TestRenewalInfo:
    def test_from_dict(self) -> None:
        info = RenewalInfo.from_dict(
            {
                "suggestedWindow": {
                    "start": "2025-01-02T04:00:00Z",
                    "end": "2025-01-03T04:00:00.123456789Z",
                },
                "explanationURL": "https://acme.test/docs/incident",
            },
            RFC_CERT_ID,
            retry_after=21600,
        )
        assert info.window_start == datetime(2025, 1, 2, 4, tzinfo=timezone.utc)
        assert info.window_end.microsecond == 123456
        assert info.explanation_url == "https://acme.test/docs/incident"
        assert info.retry_after == 21600
        assert info.window_start <= info.renewal_time <= info.window_end

    def test_should_renew(self) -> None:
        now = datetime.now(timezone.utc)
        past = RenewalInfo(RFC_CERT_ID, now - timedelta(days=2), now - timedelta(days=1))
        future = RenewalInfo(RFC_CERT_ID, now + timedelta(days=1), now + timedelta(days=2))
        assert past.should_renew() is True
        assert future.should_renew() is False
        assert future.should_renew(now + timedelta(days=3)) is True

    def test_renewal_time_is_stable(self) -> None:
        now = datetime.now(timezone.utc)
        info = RenewalInfo(RFC_CERT_ID, now, now + timedelta(days=1))
        assert info.renewal_time == info.renewal_time

    def test_missing_window_raises(self) -> None:
        with pytest.raises(AcmeNetworkError):
            RenewalInfo.from_dict({}, RFC_CERT_ID)

    def test_inverted_window_raises(self) -> None:
        with pytest.raises(AcmeNetworkError):
            RenewalInfo.from_dict(
                {"suggestedWindow": {"start": "2025-01-03T00:00:00Z", "end": "2025-01-02T00:00:00Z"}},
                RFC_CERT_ID,
            )


class TestClientAri:
    def test_supports_ari(self, temp_storage: Path) -> None:
        assert make_client(temp_storage).supports_ari is False
        client = make_client(temp_storage, {"renewalInfo": f"{BASE}/renewal-info"})
        assert client.supports_ari is True

    def test_get_renewal_info(self, temp_storage: Path) -> None:
        client = make_client(temp_storage, {"renewalInfo": f"{BASE}/renewal-info/"})
        response = MagicMock()
        response.status_code = 200
        response.headers = {"Retry-After": "21600"}
        response.json.return_value = {
            "suggestedWindow": {"start": "2020-01-01T00:00:00Z", "end": "2020-01-02T00:00:00Z"}
        }
        with patch.object(client._http, "get", return_value=response) as get:
            info = client.get_renewal_info(make_cert())
        get.assert_called_once_with(f"{BASE}/renewal-info/{RFC_CERT_ID}")
        assert info.retry_after == 21600
        assert info.should_renew() is True

        with patch.object(client._http, "get", return_value=response):
            assert client.should_renew(make_cert()) is True

    def test_get_renewal_info_error(self, temp_storage: Path) -> None:
        client = make_client(temp_storage, {"renewalInfo": f"{BASE}/renewal-info"})
        response = MagicMock()
        response.status_code = 404
        response.json.return_value = {
            "type": "urn:ietf:params:acme:error:malformed",
            "detail": "certificate not found",
        }
        with patch.object(client._http, "get", return_value=response), \
             pytest.raises(AcmeServerError, match="not found"):
            client.get_renewal_info(make_cert())

    def test_get_renewal_info_unsupported(self, temp_storage: Path) -> None:
        with pytest.raises(AcmeConfigurationError, match="ARI"):
            make_client(temp_storage).get_renewal_info(make_cert())

    def test_create_order_replaces_from_pem(self, temp_storage: Path) -> None:
        client = make_client(temp_storage, {"renewalInfo": f"{BASE}/renewal-info"})
        payload = capture_order_payload(client, replaces=make_cert())
        assert payload["replaces"] == RFC_CERT_ID

    def test_create_order_replaces_from_id(self, temp_storage: Path) -> None:
        client = make_client(temp_storage, {"renewalInfo": f"{BASE}/renewal-info"})
        payload = capture_order_payload(client, replaces=RFC_CERT_ID)
        assert payload["replaces"] == RFC_CERT_ID

    def test_create_order_replaces_invalid_id(self, temp_storage: Path) -> None:
        client = make_client(temp_storage, {"renewalInfo": f"{BASE}/renewal-info"})
        with pytest.raises(AcmeConfigurationError, match="ARI certificate ID"):
            client.create_order([Identifier.dns("example.com")], replaces="garbage")

    def test_create_order_replaces_ignored_without_ari(self, temp_storage: Path) -> None:
        client = make_client(temp_storage)
        payload = capture_order_payload(client, replaces=RFC_CERT_ID)
        assert "replaces" not in payload


class TestClientProfiles:
    PROFILES = {
        "meta": {
            "profiles": {
                "classic": "The same profile you're accustomed to",
                "tlsserver": "Certificates for TLS servers",
                "shortlived": "Short-lived certificates",
            }
        }
    }

    def test_profiles(self, temp_storage: Path) -> None:
        assert make_client(temp_storage).profiles == {}
        client = make_client(temp_storage, self.PROFILES)
        assert set(client.profiles) == {"classic", "tlsserver", "shortlived"}

    def test_create_order_with_profile(self, temp_storage: Path) -> None:
        client = make_client(temp_storage, self.PROFILES)
        payload = capture_order_payload(client, profile="shortlived")
        assert payload["profile"] == "shortlived"

    def test_create_order_without_profile(self, temp_storage: Path) -> None:
        client = make_client(temp_storage, self.PROFILES)
        payload = capture_order_payload(client)
        assert "profile" not in payload

    def test_create_order_unknown_profile(self, temp_storage: Path) -> None:
        client = make_client(temp_storage, self.PROFILES)
        with pytest.raises(AcmeConfigurationError, match="Unknown profile"):
            client.create_order([Identifier.dns("example.com")], profile="nope")

    def test_create_order_profile_unsupported(self, temp_storage: Path) -> None:
        client = make_client(temp_storage)
        with pytest.raises(AcmeConfigurationError, match="does not advertise"):
            client.create_order([Identifier.dns("example.com")], profile="classic")

    def test_profile_persisted_with_order(self, temp_storage: Path) -> None:
        client = make_client(temp_storage, self.PROFILES)
        capture_order_payload(client, profile="tlsserver")
        client._save_order()
        saved = (temp_storage / "orders" / "current_order.json").read_text()
        assert '"profile": "tlsserver"' in saved


class TestRenewIfNeededAri:
    """renew_if_needed() follows ARI when the CA supports it."""

    def _setup(self, tmp_path: Path, ari_due: bool | None, supports: bool = True):
        from acmeow import convenience

        cert_path = tmp_path / "c.crt"
        key_path = tmp_path / "c.key"
        cert_path.write_text(make_cert())  # 90 days left: expiry check says "not due"
        client = MagicMock()
        client.__enter__.return_value = client
        client.supports_ari = supports
        if ari_due is None:
            client.get_renewal_info.side_effect = AcmeNetworkError("boom")
        else:
            client.get_renewal_info.return_value.should_renew.return_value = ari_due
        return convenience, cert_path, key_path, client

    def _run(self, convenience, cert_path, key_path, client, tmp_path):
        with patch.object(convenience, "AcmeClient", return_value=client), \
             patch.object(convenience, "quick_issue", return_value=("NEW", "KEY")) as issue:
            result = convenience.renew_if_needed(
                cert_path, key_path, "a@b.c", MagicMock(), storage_path=tmp_path
            )
        return result, issue

    def test_ari_due_renews_and_replaces(self, tmp_path: Path) -> None:
        args = self._setup(tmp_path, ari_due=True)
        result, issue = self._run(*args, tmp_path)
        assert result[0] is True
        assert issue.call_args.kwargs["replaces"] is not None

    def test_ari_not_due_skips_even_near_expiry_default(self, tmp_path: Path) -> None:
        args = self._setup(tmp_path, ari_due=False)
        result, issue = self._run(*args, tmp_path)
        assert result == (False, None, None)
        issue.assert_not_called()

    def test_ari_error_falls_back_to_expiry(self, tmp_path: Path) -> None:
        args = self._setup(tmp_path, ari_due=None)
        result, issue = self._run(*args, tmp_path)
        assert result == (False, None, None)  # 90 days left, not within 30
        issue.assert_not_called()

    def test_no_ari_support_falls_back_without_replaces(self, tmp_path: Path) -> None:
        args = self._setup(tmp_path, ari_due=True, supports=False)
        result, issue = self._run(*args, tmp_path)
        assert result == (False, None, None)
        args[3].get_renewal_info.assert_not_called()

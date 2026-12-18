"""Regression tests for failures that lose keys, accounts or issued certificates."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from acmeow import AcmeClient
from acmeow.enums import AccountStatus
from acmeow.exceptions import AcmeNetworkError, AcmeServerError

DIRECTORY = {
    "newNonce": "https://acme.test/new-nonce",
    "newAccount": "https://acme.test/new-account",
    "newOrder": "https://acme.test/new-order",
    "keyChange": "https://acme.test/key-change",
    "revokeCert": "https://acme.test/revoke-cert",
}


def _response(
    body: dict | None = None, status: int = 200, headers: dict | None = None
) -> MagicMock:
    response = MagicMock()
    response.json.return_value = body or {}
    response.status_code = status
    response.headers = {"Replay-Nonce": "nonce", **(headers or {})}
    return response


def make_client(storage: Path, email: str | None = "test@example.com") -> AcmeClient:
    with patch("requests.Session.get", return_value=_response(DIRECTORY)):
        return AcmeClient("https://acme.test/directory", email, storage)


class TestAccountKeyKeptWithoutAccountJson:
    """A key written before registration finished must never be replaced."""

    def test_key_survives_when_registration_response_was_lost(self, tmp_path: Path) -> None:
        first = make_client(tmp_path)
        with (
            patch.object(first._http._session, "head", return_value=_response()),
            patch.object(first._http._session, "post", side_effect=OSError("lost")),
            pytest.raises(OSError),
        ):
            first.create_account()
        key_path = first.account.key_path
        original = key_path.read_bytes()
        assert not key_path.parent.parent.joinpath("account.json").exists()

        second = make_client(tmp_path)
        created = _response({"status": "valid"}, 200, {"Location": "https://acme.test/acct/1"})
        with (
            patch.object(second._http._session, "head", return_value=_response()),
            patch.object(second._http._session, "post", return_value=created),
        ):
            account = second.create_account()

        assert key_path.read_bytes() == original
        assert account.uri == "https://acme.test/acct/1"
        assert account.status is AccountStatus.VALID


class TestKeyRolloverLostResponse:
    """A rollover the server applied must not lock the account out."""

    @staticmethod
    def _client(tmp_path: Path) -> AcmeClient:
        client = make_client(tmp_path)
        created = _response({"status": "valid"}, 201, {"Location": "https://acme.test/acct/1"})
        with (
            patch.object(client._http._session, "head", return_value=_response()),
            patch.object(client._http._session, "post", return_value=created),
        ):
            client.create_account()
        return client

    def test_applied_rollover_adopts_new_key(self, tmp_path: Path) -> None:
        client = self._client(tmp_path)
        old_pem = client.account.key_path.read_bytes()
        calls: list[object] = []

        def post(url: str, *args: object, **kwargs: object) -> MagicMock:
            calls.append(url)
            if url == DIRECTORY["keyChange"]:
                raise AcmeNetworkError("response lost")
            return _response({"status": "valid"})  # the new key is accepted

        with (
            patch.object(client._http, "post", side_effect=post),
            patch.object(client._http, "post_as_get", return_value=_response()),
        ):
            client.key_rollover()

        assert client.account.key_path.read_bytes() != old_pem
        assert not client.account.key_path.with_name(client.account.key_path.name + ".new").exists()

    def test_rejected_rollover_keeps_old_key(self, tmp_path: Path) -> None:
        client = self._client(tmp_path)
        old_pem = client.account.key_path.read_bytes()
        with (
            patch.object(client._http, "post", side_effect=AcmeServerError(400, "malformed", "x")),
            patch.object(
                client._http, "post_as_get", side_effect=AcmeServerError(401, "unauthorized", "x")
            ),
            pytest.raises(AcmeServerError),
        ):
            client.key_rollover()
        assert client.account.key_path.read_bytes() == old_pem

    def test_unknown_outcome_keeps_new_key_on_disk(self, tmp_path: Path) -> None:
        client = self._client(tmp_path)
        pending = client.account.key_path.with_name(client.account.key_path.name + ".new")
        with (
            patch.object(client._http, "post", side_effect=AcmeNetworkError("lost")),
            patch.object(client._http, "post_as_get", side_effect=AcmeNetworkError("down")),
            pytest.raises(AcmeNetworkError),
        ):
            client.key_rollover()
        assert pending.exists()


class TestSavedOrderKeptOnServerFailure:
    """A 5xx while resuming must not delete an order awaiting download."""

    @staticmethod
    def _saved_order(storage: Path) -> Path:
        orders = storage / "orders"
        orders.mkdir(parents=True)
        path = orders / "current_order.json"
        path.write_text(
            json.dumps(
                {
                    "url": "https://acme.test/order/1",
                    "status": "valid",
                    "identifiers": [{"type": "dns", "value": "example.com"}],
                    "finalize_url": "https://acme.test/order/1/finalize",
                    "certificate_url": "https://acme.test/cert/1",
                }
            )
        )
        return path

    @pytest.mark.parametrize("status", [500, 502, 503])
    def test_server_error_keeps_order(self, tmp_path: Path, status: int) -> None:
        path = self._saved_order(tmp_path)
        client = make_client(tmp_path)
        client._account = MagicMock(uri="https://acme.test/acct/1")
        error = AcmeServerError(status, "urn:ietf:params:acme:error:serverInternal", "down")
        with patch.object(client._http, "post_as_get", side_effect=error):
            client.load_order()
        assert path.exists()
        assert client.order is None

    @pytest.mark.parametrize("status", [400, 404])
    def test_rejected_order_is_discarded(self, tmp_path: Path, status: int) -> None:
        path = self._saved_order(tmp_path)
        client = make_client(tmp_path)
        client._account = MagicMock(uri="https://acme.test/acct/1")
        error = AcmeServerError(status, "urn:ietf:params:acme:error:malformed", "gone")
        with patch.object(client._http, "post_as_get", side_effect=error):
            client.load_order()
        assert not path.exists()


class TestDnsVerifierNonUtf8Txt:
    """A foreign TXT record with binary data must not break verification."""

    @staticmethod
    def _rdata(*strings: bytes) -> MagicMock:
        return MagicMock(strings=strings)

    @pytest.mark.parametrize("expected_present", [True, False])
    def test_binary_txt_record_is_ignored(self, expected_present: bool) -> None:
        pytest.importorskip("dns.resolver")
        import dns.resolver

        from acmeow._internal.dns import DnsConfig, DnsVerifier

        answers = [self._rdata(b"\xff\xfe binary")]
        if expected_present:
            answers.append(self._rdata(b"expected-value"))
        verifier = DnsVerifier(DnsConfig(nameservers=["192.0.2.53"], retries=1))
        with patch.object(dns.resolver.Resolver, "resolve", return_value=answers):
            result = verifier._check_record_dnspython(
                "_acme-challenge.example.com", "expected-value"
            )
        assert result is expected_present

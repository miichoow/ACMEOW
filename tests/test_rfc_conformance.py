"""Regression tests for conformance with the RFCs acmeow implements.

Each section pins one behaviour required by an RFC, so that it cannot
silently regress in a later release. The RFC section is named in the
docstring of each test.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from cryptography import x509
from cryptography.x509.oid import ExtensionOID

from acmeow import AcmeClient, AcmeConfigurationError
from acmeow._internal.http import (
    AcmeHttpClient,
    RetryConfig,
    parse_alternate_links,
    parse_retry_after,
)
from acmeow.exceptions import AcmeError
from acmeow.handlers.dns_persist import DnsPersistError, build_record_value, parse_record_value
from acmeow.handlers.tls_alpn import (
    FileTlsAlpnHandler,
    generate_tls_alpn_certificate,
    validate_tls_alpn_certificate,
)
from acmeow.models.account import Account

# --------------------------------------------------------------------------
# RFC 8738 section 6: tls-alpn-01 certificate for an "ip" identifier
# --------------------------------------------------------------------------


def _san(cert_pem: bytes) -> x509.SubjectAlternativeName:
    cert = x509.load_pem_x509_certificate(cert_pem)
    ext = cert.extensions.get_extension_for_oid(ExtensionOID.SUBJECT_ALTERNATIVE_NAME)
    assert isinstance(ext.value, x509.SubjectAlternativeName)
    return ext.value


class TestTlsAlpnIpIdentifier:
    @pytest.mark.parametrize("ip", ["192.0.2.1", "2001:db8::1"])
    def test_ip_identifier_gets_single_ipaddress_san(self, ip: str) -> None:
        """RFC 8738 s6: the SAN MUST be a single iPAddress, not a dNSName."""
        cert_pem, _ = generate_tls_alpn_certificate(ip, "tok.thumb")
        san = _san(cert_pem)
        assert len(san) == 1
        assert [str(a) for a in san.get_values_for_type(x509.IPAddress)] == [ip]
        assert san.get_values_for_type(x509.DNSName) == []

    def test_dns_identifier_still_gets_dnsname_san(self) -> None:
        """RFC 8737 s3: a dNSName SAN for a domain identifier."""
        cert_pem, _ = generate_tls_alpn_certificate("example.com", "tok.thumb")
        san = _san(cert_pem)
        assert san.get_values_for_type(x509.DNSName) == ["example.com"]
        assert san.get_values_for_type(x509.IPAddress) == []

    @pytest.mark.parametrize("ip", ["192.0.2.1", "2001:db8::1"])
    def test_validator_round_trips_ip(self, ip: str) -> None:
        cert_pem, _ = generate_tls_alpn_certificate(ip, "tok.thumb")
        assert validate_tls_alpn_certificate(cert_pem, ip, "tok.thumb")
        assert not validate_tls_alpn_certificate(cert_pem, "192.0.2.99", "tok.thumb")

    def test_ipv6_validation_matches_non_canonical_expected_value(self) -> None:
        cert_pem, _ = generate_tls_alpn_certificate("2001:db8::1", "tok.thumb")
        assert validate_tls_alpn_certificate(cert_pem, "2001:DB8:0:0:0:0:0:1", "tok.thumb")

    def test_file_handler_accepts_ipv6_with_portable_file_names(self, tmp_path: Path) -> None:
        handler = FileTlsAlpnHandler(tmp_path)
        handler.setup("2001:db8::1", "token", "tok.thumb")
        files = sorted(p.name for p in tmp_path.iterdir())
        assert files == ["2001_db8__1.alpn.crt", "2001_db8__1.alpn.key"]
        handler.cleanup("2001:db8::1", "token")
        assert list(tmp_path.iterdir()) == []

    def test_file_handler_still_rejects_path_traversal(self, tmp_path: Path) -> None:
        handler = FileTlsAlpnHandler(tmp_path)
        with pytest.raises(ValueError, match="Invalid domain"):
            handler.setup("../../etc/passwd", "token", "tok.thumb")


# --------------------------------------------------------------------------
# RFC 8555 section 7.4 / RFC 5280: identifiers longer than ub-common-name (64)
# --------------------------------------------------------------------------

LONG_NAME = "a" * 60 + ".example.com"  # 72 characters, every label <= 63


class TestLongIdentifiers:
    def test_csr_for_long_identifier_uses_san_only(self) -> None:
        """RFC 8555 s7.4: an identifier may appear in the SAN alone."""
        from acmeow import Identifier, KeyType
        from acmeow._internal.crypto import create_csr, generate_private_key

        der = create_csr([Identifier.dns(LONG_NAME)], generate_private_key(KeyType.EC256))
        csr = x509.load_der_x509_csr(der)
        assert len(csr.subject) == 0
        san = csr.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        assert san.critical  # RFC 5280 4.1.2.6: critical when the subject is empty
        assert san.value.get_values_for_type(x509.DNSName) == [LONG_NAME]

    def test_csr_for_short_identifier_keeps_cn_and_noncritical_san(self) -> None:
        from acmeow import Identifier, KeyType
        from acmeow._internal.crypto import create_csr, generate_private_key

        der = create_csr([Identifier.dns("example.com")], generate_private_key(KeyType.EC256))
        csr = x509.load_der_x509_csr(der)
        assert csr.subject.rfc4514_string() == "CN=example.com"
        assert not csr.extensions.get_extension_for_class(x509.SubjectAlternativeName).critical

    def test_csr_boundary_of_64_characters_keeps_cn(self) -> None:
        from acmeow import Identifier, KeyType
        from acmeow._internal.crypto import create_csr, generate_private_key

        name = "a" * 52 + ".example.com"
        assert len(name) == 64
        csr = x509.load_der_x509_csr(
            create_csr([Identifier.dns(name)], generate_private_key(KeyType.EC256))
        )
        assert csr.subject.rfc4514_string() == f"CN={name}"

    def test_csr_rejects_explicit_oversized_common_name(self) -> None:
        from acmeow import AcmeConfigurationError, Identifier, KeyType
        from acmeow._internal.crypto import create_csr, generate_private_key

        with pytest.raises(AcmeConfigurationError, match="64"):
            create_csr(
                [Identifier.dns("example.com")],
                generate_private_key(KeyType.EC256),
                common_name=LONG_NAME,
            )

    def test_tls_alpn_certificate_for_long_identifier(self) -> None:
        cert_pem, _ = generate_tls_alpn_certificate(LONG_NAME, "tok.thumb")
        cert = x509.load_pem_x509_certificate(cert_pem)
        assert len(cert.subject) == 0
        assert _san(cert_pem).get_values_for_type(x509.DNSName) == [LONG_NAME]
        assert validate_tls_alpn_certificate(cert_pem, LONG_NAME, "tok.thumb")


# --------------------------------------------------------------------------
# RFC 8738 section 3 / RFC 5952 section 4: canonical text form of ip identifiers
# --------------------------------------------------------------------------


class TestIpIdentifierCanonicalForm:
    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            ("2001:DB8:0:0:0:0:0:1", "2001:db8::1"),
            ("2001:0db8:0000:0000:0000:0000:0000:0001", "2001:db8::1"),
            ("2001:db8:0:0:1:0:0:1", "2001:db8::1:0:0:1"),
            ("::1", "::1"),
            ("192.0.2.1", "192.0.2.1"),
        ],
    )
    def test_value_is_canonicalised(self, given: str, expected: str) -> None:
        from acmeow import Identifier, IdentifierType

        assert Identifier.ip(given).value == expected
        assert Identifier(IdentifierType.IP, given).to_dict() == {"type": "ip", "value": expected}

    def test_from_dict_is_canonicalised(self) -> None:
        from acmeow import Identifier

        ident = Identifier.from_dict({"type": "ip", "value": "2001:DB8::1"})
        assert ident.value == "2001:db8::1"

    @pytest.mark.parametrize("bad", ["example.com", "999.1.1.1", "192.168.001.001", ""])
    def test_invalid_ip_is_rejected(self, bad: str) -> None:
        from acmeow import AcmeConfigurationError, Identifier

        with pytest.raises(AcmeConfigurationError, match="Invalid IP"):
            Identifier.ip(bad)

    @pytest.mark.parametrize("scoped", ["fe80::1%eth0", "fe80::1%1", "FE80::1%25eth0"])
    def test_ipv6_zone_index_is_rejected(self, scoped: str) -> None:
        """RFC 8738 section 3: the value is the RFC 5952 section 4 text form, which has no zone."""
        from acmeow import AcmeConfigurationError, Identifier, IdentifierType

        with pytest.raises(AcmeConfigurationError, match="zone"):
            Identifier.ip(scoped)
        with pytest.raises(AcmeConfigurationError, match="zone"):
            Identifier.from_dict({"type": "ip", "value": scoped})
        with pytest.raises(AcmeConfigurationError, match="zone"):
            Identifier(IdentifierType.IP, scoped)

    def test_convenience_rejects_ipv6_zone_index(self) -> None:
        """RFC 8738 section 3: quick_issue must not send an address with a zone."""
        from acmeow import AcmeConfigurationError
        from acmeow.convenience import _identifier

        with pytest.raises(AcmeConfigurationError, match="zone"):
            _identifier("fe80::1%eth0")

    def test_dns_identifier_is_left_untouched(self) -> None:
        from acmeow import Identifier

        assert Identifier.dns("Example.COM").value == "Example.COM"


# --------------------------------------------------------------------------
# RFC 8555 section 7.1.6: final authorization states
# --------------------------------------------------------------------------


def _client_with_authz(tmp_path: Path) -> AcmeClient:
    from unittest.mock import MagicMock, patch

    from acmeow import AcmeClient, Identifier
    from acmeow.enums import OrderStatus
    from acmeow.models.authorization import Authorization
    from acmeow.models.order import Order

    with patch.object(AcmeClient, "_fetch_directory"):
        client = AcmeClient("https://acme.test/dir", "a@example.com", tmp_path)
    client._account = MagicMock(uri="https://acme.test/acct/1")
    auth = Authorization.from_dict(
        {"identifier": {"type": "dns", "value": "x.example"}, "status": "pending"},
        "https://acme.test/authz/1",
    )
    client._order = Order(
        OrderStatus.PENDING,
        "https://acme.test/order/1",
        (Identifier.dns("x.example"),),
        "https://acme.test/finalize",
        authorizations=[auth],
    )
    return client


class TestAuthorizationFinalStates:
    @pytest.mark.parametrize("status", ["invalid", "deactivated", "expired", "revoked"])
    def test_final_state_fails_fast(self, tmp_path: Path, status: str) -> None:
        from unittest.mock import MagicMock, patch

        from acmeow import AcmeAuthorizationError

        client = _client_with_authz(tmp_path)
        response = MagicMock()
        response.json.return_value = {
            "identifier": {"type": "dns", "value": "x.example"},
            "status": status,
        }
        client._http.post_as_get = MagicMock(return_value=response)
        with (
            patch("acmeow.client.time.sleep") as sleep,
            pytest.raises(AcmeAuthorizationError, match="x.example"),
        ):
            client._poll_authorizations()
        sleep.assert_not_called()
        assert client._http.post_as_get.call_count == 1

    def test_challenge_error_detail_is_still_reported(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from acmeow import AcmeAuthorizationError

        client = _client_with_authz(tmp_path)
        response = MagicMock()
        response.json.return_value = {
            "identifier": {"type": "dns", "value": "x.example"},
            "status": "invalid",
            "challenges": [{"type": "http-01", "error": {"detail": "connection refused"}}],
        }
        client._http.post_as_get = MagicMock(return_value=response)
        with pytest.raises(AcmeAuthorizationError, match="connection refused"):
            client._poll_authorizations()

    def test_pending_authorization_keeps_polling(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock, patch

        client = _client_with_authz(tmp_path)

        def reply(status: str) -> MagicMock:
            r = MagicMock()
            r.json.return_value = {
                "identifier": {"type": "dns", "value": "x.example"},
                "status": status,
            }
            return r

        client._http.post_as_get = MagicMock(side_effect=[reply("pending"), reply("valid")])
        with patch("acmeow.client.time.sleep") as sleep:
            client._poll_authorizations()
        assert sleep.call_count == 1


# --------------------------------------------------------------------------
# RFC 9110 section 10.2.3: Retry-After is delay-seconds or an HTTP-date
# --------------------------------------------------------------------------


class TestRetryAfterParsing:
    NOW = datetime(2030, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    @pytest.mark.parametrize(("value", "expected"), [("0", 0.0), ("120", 120.0), (" 7 ", 7.0)])
    def test_delay_seconds(self, value: str, expected: float) -> None:
        assert parse_retry_after(value) == expected

    def test_http_date_is_converted_to_seconds(self) -> None:
        assert parse_retry_after("Tue, 01 Jan 2030 12:02:00 GMT", now=self.NOW) == 120.0

    def test_http_date_in_the_past_is_zero(self) -> None:
        assert parse_retry_after("Fri, 31 Dec 1999 23:59:59 GMT", now=self.NOW) == 0.0

    @pytest.mark.parametrize("value", ["-1", "1.5", "inf", "nan", "1e3", "soon", "", "١٢٣", None, 5])
    def test_malformed_values_are_ignored(self, value: object) -> None:
        assert parse_retry_after(value) is None

    def test_http_client_reads_http_date(self) -> None:
        from unittest.mock import MagicMock

        response = MagicMock()
        response.headers = {"Retry-After": "Fri, 31 Dec 1999 23:59:59 GMT"}
        assert AcmeHttpClient()._get_retry_after(response) == 0.0

    def test_rate_limit_error_keeps_http_date_retry_after(self) -> None:
        from unittest.mock import MagicMock

        from acmeow import AcmeRateLimitError

        response = MagicMock()
        response.status_code = 429
        response.headers = {"Retry-After": "30"}
        response.json.return_value = {
            "type": "urn:ietf:params:acme:error:rateLimited",
            "detail": "slow down",
        }
        with pytest.raises(AcmeRateLimitError) as info:
            AcmeHttpClient()._handle_error_response(response)
        assert info.value.retry_after == 30.0

    def test_negative_retry_after_does_not_crash_the_retry_loop(self) -> None:
        from unittest.mock import MagicMock, patch

        http = AcmeHttpClient(retry_config=RetryConfig(max_retries=1, jitter=False))
        busy = MagicMock(status_code=503, headers={"Retry-After": "-1"})
        busy.json.side_effect = ValueError
        busy.text = "busy"
        ok = MagicMock(status_code=200, headers={})
        with (
            patch.object(http._session, "get", side_effect=[busy, ok]),
            patch("acmeow._internal.http.time.sleep") as sleep,
        ):
            assert http.get("https://acme.test/dir") is ok
        sleep.assert_called_once_with(1.0)  # falls back to the backoff delay

    def test_get_does_not_retry_before_a_long_retry_after(self) -> None:
        """RFC 9110 s10.2.3: do not resend before the time the server gave."""
        from unittest.mock import MagicMock, patch

        http = AcmeHttpClient(retry_config=RetryConfig(max_retries=3, max_delay=60.0))
        busy = MagicMock(status_code=503, headers={"Retry-After": "86400"})
        busy.json.side_effect = ValueError
        busy.text = "busy"
        with (
            patch.object(http._session, "get", return_value=busy) as get,
            patch("acmeow._internal.http.time.sleep") as sleep,
            pytest.raises(AcmeError),
        ):
            http.get("https://acme.test/dir")
        assert get.call_count == 1
        sleep.assert_not_called()

    def test_get_waits_for_a_retry_after_within_max_delay(self) -> None:
        from unittest.mock import MagicMock, patch

        http = AcmeHttpClient(retry_config=RetryConfig(max_retries=1, max_delay=60.0))
        busy = MagicMock(status_code=503, headers={"Retry-After": "45"})
        busy.json.side_effect = ValueError
        busy.text = "busy"
        ok = MagicMock(status_code=200, headers={})
        with (
            patch.object(http._session, "get", side_effect=[busy, ok]),
            patch("acmeow._internal.http.time.sleep") as sleep,
        ):
            http.get("https://acme.test/dir")
        sleep.assert_called_once_with(45.0)

    def test_rate_limited_post_is_not_resent_before_retry_after(self) -> None:
        """RFC 8555 s6.6: Retry-After says when the request may succeed again."""
        from unittest.mock import MagicMock, patch

        from cryptography.hazmat.primitives.asymmetric import ec

        from acmeow import AcmeRateLimitError

        http = AcmeHttpClient(retry_config=RetryConfig(max_retries=3, jitter=False))
        http._nonce = "abc"
        limited = MagicMock(
            status_code=429,
            headers={"Retry-After": "3600", "Content-Type": "application/problem+json"},
        )
        limited.json.return_value = {
            "type": "urn:ietf:params:acme:error:rateLimited",
            "detail": "too many",
        }
        with (
            patch.object(http._session, "post", return_value=limited) as post,
            patch("acmeow._internal.http.time.sleep") as sleep,
            pytest.raises(AcmeRateLimitError) as info,
        ):
            http.post(
                "https://acme.test/new-order",
                {},
                ec.generate_private_key(ec.SECP256R1()),
                kid="https://acme.test/acct/1",
            )
        assert post.call_count == 1
        sleep.assert_not_called()
        assert info.value.retry_after == 3600.0

    def test_renewal_info_reads_http_date(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock, patch

        with patch.object(AcmeClient, "_fetch_directory"):
            client = AcmeClient("https://acme.test/dir", "a@example.com", tmp_path)
        client._directory = {"renewalInfo": "https://acme.test/ari"}
        response = MagicMock(status_code=200)
        response.headers = {"Retry-After": "Fri, 31 Dec 1999 23:59:59 GMT"}
        response.json.return_value = {
            "suggestedWindow": {"start": "2030-01-01T00:00:00Z", "end": "2030-01-02T00:00:00Z"}
        }
        client._http.get = MagicMock(return_value=response)  # type: ignore[method-assign]
        with (
            patch("acmeow.client.compute_cert_id", return_value="aaa.bbb"),
            patch("acmeow.client.is_certificate_expired", return_value=False),
        ):
            info = client.get_renewal_info("pem")
        assert info.retry_after == 0.0


# --------------------------------------------------------------------------
# RFC 8555 sections 7.4 and 7.5.1: follow Retry-After while polling
# --------------------------------------------------------------------------


def _json_response(body: dict[str, object], retry_after: str | None = None) -> MagicMock:
    response = MagicMock()
    response.headers = {"Retry-After": retry_after} if retry_after is not None else {}
    response.json.return_value = body
    return response


class TestPollingFollowsRetryAfter:
    def test_order_poll_sleeps_for_retry_after(self, tmp_path: Path) -> None:
        client = _client_with_authz(tmp_path)
        processing = _json_response({"status": "processing", "finalize": "f"}, "30")
        valid = _json_response({"status": "valid", "finalize": "f", "certificate": "c"})
        client._http.post_as_get = MagicMock(side_effect=[processing, valid])
        with patch("acmeow.client.time.sleep") as sleep:
            client._poll_order()
        sleep.assert_called_once_with(30.0)

    def test_order_poll_defaults_to_interval_without_header(self, tmp_path: Path) -> None:
        client = _client_with_authz(tmp_path)
        processing = _json_response({"status": "processing", "finalize": "f"})
        valid = _json_response({"status": "valid", "finalize": "f", "certificate": "c"})
        client._http.post_as_get = MagicMock(side_effect=[processing, valid])
        with patch("acmeow.client.time.sleep") as sleep:
            client._poll_order()
        sleep.assert_called_once_with(2)

    @pytest.mark.parametrize(
        ("header", "expected"),
        [
            ("0", 1.0),
            ("300", 300.0),
            ("3600", 3600.0),  # RFC 8555 section 7.1.6: not polled before the time given
            ("86400", 86400.0),
            ("604800", 86400.0),
        ],
    )
    def test_suggested_delay_is_bounded(self, tmp_path: Path, header: str, expected: float) -> None:
        client = _client_with_authz(tmp_path)
        processing = _json_response({"status": "processing", "finalize": "f"}, header)
        valid = _json_response({"status": "valid", "finalize": "f", "certificate": "c"})
        client._http.post_as_get = MagicMock(side_effect=[processing, valid])
        with patch("acmeow.client.time.sleep") as sleep:
            client._poll_order()
        sleep.assert_called_once_with(expected)

    def test_authorization_poll_sleeps_for_retry_after(self, tmp_path: Path) -> None:
        client = _client_with_authz(tmp_path)
        ident = {"type": "dns", "value": "x.example"}
        pending = _json_response({"identifier": ident, "status": "pending"}, "7")
        valid = _json_response({"identifier": ident, "status": "valid"})
        client._http.post_as_get = MagicMock(side_effect=[pending, valid])
        with patch("acmeow.client.time.sleep") as sleep:
            client._poll_authorizations()
        sleep.assert_called_once_with(7.0)

    def test_finalize_waits_for_ready_using_retry_after(self, tmp_path: Path) -> None:
        from acmeow.enums import OrderStatus

        client = _client_with_authz(tmp_path)
        assert client._order is not None
        client._order.status = OrderStatus.PENDING  # not ready yet: wait, do not finalize
        waiting = _json_response({"status": "pending", "finalize": "f"}, "5")
        ready = _json_response({"status": "ready", "finalize": "f"})
        client._http.post_as_get = MagicMock(side_effect=[waiting, ready])
        client._http.post = MagicMock()  # type: ignore[method-assign]
        client._poll_order = MagicMock()  # type: ignore[method-assign]
        client._save_order = MagicMock()  # type: ignore[method-assign]
        client._account = MagicMock(uri="https://acme.test/acct/1")
        client._account.get_certificate_paths.return_value = (tmp_path / "c", tmp_path / "k")
        with patch("acmeow.client.time.sleep") as sleep:
            client.finalize_order()
        sleep.assert_called_once_with(5.0)


# --------------------------------------------------------------------------
# RFC 8555 section 6.5.1: clients MUST ignore invalid Replay-Nonce values
# --------------------------------------------------------------------------


class TestReplayNonceValidation:
    @pytest.mark.parametrize("bad", ["not base64url!", "abc=", "a b", "", "ab\r\ncd", "é"])
    def test_invalid_nonce_in_response_is_ignored(self, bad: str) -> None:
        http = AcmeHttpClient()
        http._update_nonce(MagicMock(headers={"Replay-Nonce": "good-nonce_1"}))
        http._update_nonce(MagicMock(headers={"Replay-Nonce": bad}))
        assert http._nonce == "good-nonce_1"  # the invalid value did not replace it

    def test_valid_nonce_is_cached(self) -> None:
        http = AcmeHttpClient()
        http._update_nonce(MagicMock(headers={"Replay-Nonce": "AbC-123_xyz"}))
        assert http._nonce == "AbC-123_xyz"

    def test_invalid_nonce_from_new_nonce_endpoint_is_an_error(self) -> None:
        from acmeow import AcmeNetworkError

        http = AcmeHttpClient()
        http.set_nonce_url("https://acme.test/nonce")
        reply = MagicMock(headers={"Replay-Nonce": "not valid!"})
        with (
            patch.object(http._session, "head", return_value=reply),
            pytest.raises(AcmeNetworkError, match="Replay-Nonce"),
        ):
            http._fetch_nonce()

    def test_fresh_nonce_is_fetched_when_the_cached_one_was_invalid(self) -> None:
        http = AcmeHttpClient()
        http.set_nonce_url("https://acme.test/nonce")
        http._update_nonce(MagicMock(headers={"Replay-Nonce": "bad nonce"}))
        reply = MagicMock(headers={"Replay-Nonce": "fresh"})
        with patch.object(http._session, "head", return_value=reply) as head:
            assert http._get_nonce() == "fresh"
        head.assert_called_once()


# --------------------------------------------------------------------------
# RFC 8288 section 3: Link header parsing for alternate certificate chains
# --------------------------------------------------------------------------


class TestAlternateLinkParsing:
    @pytest.mark.parametrize(
        "header",
        [
            '<https://acme.test/cert/1/1>;rel="alternate"',
            "<https://acme.test/cert/1/1>;rel=alternate",
            '<https://acme.test/cert/1/1>; REL="Alternate"',
            '<https://acme.test/cert/1/1>; rel="up alternate"',
            '<https://acme.test/cert/1/1> ; title="a, b" ; rel=alternate',
        ],
    )
    def test_alternate_forms_are_recognised(self, header: str) -> None:
        assert parse_alternate_links(header) == ["https://acme.test/cert/1/1"]

    def test_multiple_alternates_and_other_relations(self) -> None:
        header = (
            '<https://acme.test/directory>;rel="index", '
            '<https://acme.test/cert/1/1>;rel="alternate", '
            "<https://acme.test/cert/1/2>;rel=alternate"
        )
        assert parse_alternate_links(header) == [
            "https://acme.test/cert/1/1",
            "https://acme.test/cert/1/2",
        ]

    def test_relative_reference_is_resolved_against_the_base(self) -> None:
        urls = parse_alternate_links("</cert/1/1>;rel=alternate", "https://acme.test/cert/1")
        assert urls == ["https://acme.test/cert/1/1"]

    @pytest.mark.parametrize("header", ["", None, '<https://a.test/x>;rel="index"', "garbage"])
    def test_no_alternates(self, header: object) -> None:
        assert parse_alternate_links(header) == []

    def test_client_fetches_an_unquoted_alternate_chain(self, tmp_path: Path) -> None:
        client = _client_with_authz(tmp_path)
        alt = MagicMock()
        alt.text = "not a certificate"
        client._http.post_as_get = MagicMock(return_value=alt)
        response = MagicMock()
        response.headers = {"Link": "<https://acme.test/cert/1/1>;rel=alternate"}
        response.text = "not a certificate"
        client._select_preferred_chain(response, "Other Root")
        client._http.post_as_get.assert_called_once()
        assert client._http.post_as_get.call_args.args[0] == "https://acme.test/cert/1/1"


# --------------------------------------------------------------------------
# RFC 8555 section 7.3: the account "contact" field is optional
# --------------------------------------------------------------------------


class TestOptionalContact:
    def _client(self, tmp_path: Path, email: str | None) -> AcmeClient:
        with patch.object(AcmeClient, "_fetch_directory"):
            client = AcmeClient("https://acme.test/dir", email, tmp_path)
        client._directory = {"newAccount": "https://acme.test/new-acct"}
        reply = MagicMock()
        reply.headers = {"Location": "https://acme.test/acct/1"}
        reply.json.return_value = {"status": "valid"}
        client._http.post = MagicMock(return_value=reply)
        return client

    @pytest.mark.parametrize("email", [None, ""])
    def test_account_is_registered_without_contact(self, tmp_path: Path, email: str | None) -> None:
        client = self._client(tmp_path, email)
        account = client.create_account()
        payload = client._http.post.call_args.args[1]
        assert "contact" not in payload
        assert "termsOfServiceAgreed" not in payload
        assert account.contact is None
        assert account.is_valid
        assert client.email is None

    def test_account_with_email_still_sends_contact(self, tmp_path: Path) -> None:
        client = self._client(tmp_path, "admin@example.com")
        client.create_account()
        assert client._http.post.call_args.args[1]["contact"] == ["mailto:admin@example.com"]

    def test_contactless_account_is_stored_and_reloaded(self, tmp_path: Path) -> None:
        self._client(tmp_path, None).create_account()
        again = self._client(tmp_path, None)
        again.create_account()
        again._http.post.assert_not_called()  # reused from disk, not registered twice

    def test_contactless_storage_cannot_collide_with_an_email(self, tmp_path: Path) -> None:
        self._client(tmp_path, None).create_account()
        other = self._client(tmp_path, "someone@example.com")
        other.create_account()
        other._http.post.assert_called_once()  # a distinct account directory

    def test_invalid_email_is_still_rejected(self, tmp_path: Path) -> None:
        from acmeow import AcmeConfigurationError

        with (
            patch.object(AcmeClient, "_fetch_directory"),
            pytest.raises(AcmeConfigurationError, match="Invalid email"),
        ):
            AcmeClient("https://acme.test/dir", "not-an-email", tmp_path).create_account()

    def test_update_account_without_any_email_is_an_error(self, tmp_path: Path) -> None:
        from acmeow import AcmeConfigurationError

        client = self._client(tmp_path, None)
        client.create_account()
        with pytest.raises(AcmeConfigurationError, match="no contact"):
            client.update_account()
        client.update_account("new@example.com")
        assert client._http.post.call_args.args[1] == {"contact": ["mailto:new@example.com"]}


# --------------------------------------------------------------------------
# RFC 8659 section 4.2: issue-value ABNF (used by dns-persist-01 records)
# --------------------------------------------------------------------------


class TestIssueValueGrammar:
    URI = "sha-256/abc"  # an accountdigest value

    def test_hyphenated_parameter_tag_is_accepted(self) -> None:
        value = build_record_value("ca.example", self.URI, parameters={"x-y": "z"})
        assert value.endswith("x-y=z")
        assert parse_record_value(value).parameters == (("x-y", "z"),)

    @pytest.mark.parametrize("tag", ["-x", "x-", "x y", "", "x_y", "x=y"])
    def test_malformed_parameter_tag_is_rejected(self, tag: str) -> None:
        with pytest.raises(DnsPersistError, match="tag"):
            build_record_value("ca.example", self.URI, parameters={tag: "z"})

    def test_empty_parameter_value_is_allowed_by_the_grammar(self) -> None:
        """value = *(%x21-3A / %x3C-7E) can be empty."""
        parsed = parse_record_value(f"ca.example; accountdigest={self.URI}; foo=")
        assert parsed.parameters == (("foo", ""),)
        assert build_record_value("ca.example", self.URI, parameters={"foo": ""}).endswith("foo=")

    def test_accountdigest_is_still_mandatory_and_non_empty(self) -> None:
        with pytest.raises(DnsPersistError, match="accountdigest"):
            parse_record_value("ca.example; accountdigest=")
        with pytest.raises(DnsPersistError, match="accountdigest"):
            build_record_value("ca.example", "")

    @pytest.mark.parametrize("issuer", ["ca.example.", "ca..example", "-ca.example", "ca-.example", "."])
    def test_issuer_outside_the_grammar_is_rejected(self, issuer: str) -> None:
        with pytest.raises(DnsPersistError, match="issuer"):
            build_record_value(issuer, self.URI)
        with pytest.raises(DnsPersistError, match="issuer"):
            parse_record_value(f"{issuer}; accountdigest={self.URI}")

    @pytest.mark.parametrize("issuer", ["ca.example", "letsencrypt.org", "a--b.example", "1.example", "x"])
    def test_issuer_inside_the_grammar_is_accepted(self, issuer: str) -> None:
        assert parse_record_value(build_record_value(issuer, self.URI)).issuer_domain_name == issuer

    def test_issuer_label_over_63_characters_is_rejected(self) -> None:
        with pytest.raises(DnsPersistError, match="issuer"):
            build_record_value("a" * 64 + ".example", self.URI)

    @pytest.mark.parametrize("value", ["abc\n", "abc\r\n", "a\tb", "a\x7fb", "café"])
    def test_trailing_newline_and_control_characters_are_rejected(self, value: str) -> None:
        """``$`` would accept a trailing newline; the grammar does not."""
        with pytest.raises(DnsPersistError):
            build_record_value("ca.example", value)
        with pytest.raises(DnsPersistError):
            build_record_value("ca.example", self.URI, parameters={"foo": value})


# --------------------------------------------------------------------------
# TLS verification: an explicit CA bundle must beat REQUESTS_CA_BUNDLE
# --------------------------------------------------------------------------


class TestExplicitCaBundle:
    @pytest.fixture
    def seen_verify(self, monkeypatch: pytest.MonkeyPatch) -> list[object]:
        """Record the ``verify`` value requests resolves for each outgoing request."""
        import requests

        monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/env/bundle.pem")
        monkeypatch.setenv("SSL_CERT_FILE", "/env/bundle.pem")
        seen: list[object] = []

        def fake_send(self: requests.Session, request: object, **kwargs: object) -> MagicMock:
            seen.append(kwargs["verify"])
            return MagicMock(status_code=200, headers={"Replay-Nonce": "n"})

        monkeypatch.setattr(requests.Session, "send", fake_send)
        return seen

    def test_explicit_path_wins_over_environment(self, seen_verify: list[object]) -> None:
        http = AcmeHttpClient(verify_ssl="/explicit/ca.pem")
        http.set_nonce_url("https://acme.test/nonce")
        http.get("https://acme.test/dir")
        http._fetch_nonce()
        assert seen_verify == ["/explicit/ca.pem", "/explicit/ca.pem"]

    def test_explicit_path_is_used_for_signed_posts(self, seen_verify: list[object]) -> None:
        from acmeow._internal.crypto import generate_account_key

        http = AcmeHttpClient(verify_ssl="/explicit/ca.pem")
        http.set_nonce_url("https://acme.test/nonce")
        http.post("https://acme.test/x", {}, generate_account_key(), kid="https://acme.test/a/1")
        assert seen_verify[-1] == "/explicit/ca.pem"

    def test_default_still_honours_the_environment_bundle(self, seen_verify: list[object]) -> None:
        AcmeHttpClient().get("https://acme.test/dir")
        assert seen_verify == ["/env/bundle.pem"]

    def test_verification_can_still_be_disabled(self, seen_verify: list[object]) -> None:
        AcmeHttpClient(verify_ssl=False).get("https://acme.test/dir")
        assert seen_verify == [False]


# --------------------------------------------------------------------------
# RFC 8555 section 7.3: mailto contact without hfields or several addr-specs
# --------------------------------------------------------------------------


class TestMailtoContact:
    @pytest.mark.parametrize(
        "email",
        [
            "admin@example.com?subject=hello",
            "admin@example.com,other@example.com",
            "Admin <admin@example.com>",
            "admin@example.com;other@example.com",
            "admin @example.com",
            "a@b@example.com",
        ],
    )
    def test_invalid_contact_is_rejected(self, email: str, tmp_path: Path) -> None:
        """RFC 8555 s7.3: no hfields and no more than one addr-spec."""
        with pytest.raises(AcmeConfigurationError):
            Account(email, tmp_path, "https://acme.test/dir")

    @pytest.mark.parametrize("email", ["admin@example.com", "first.last+tag@sub.example.org"])
    def test_plain_address_is_accepted(self, email: str, tmp_path: Path) -> None:
        assert Account(email, tmp_path, "https://acme.test/dir").contact == f"mailto:{email}"

    @pytest.mark.parametrize(
        "email",
        ["admin@example.com?subject=hello", "admin@example.com,other@example.com"],
    )
    def test_update_account_rejects_invalid_contact(self, email: str, tmp_path: Path) -> None:
        """RFC 8555 s7.3: the update request is held to the same rule as registration."""
        client = _client_with_authz(tmp_path)
        client._http.post = MagicMock()  # type: ignore[method-assign]
        with pytest.raises(AcmeConfigurationError):
            client.update_account(email)
        client._http.post.assert_not_called()

    def test_update_account_sends_plain_address(self, tmp_path: Path) -> None:
        client = _client_with_authz(tmp_path)
        reply = MagicMock()
        reply.json.return_value = {"status": "valid"}
        client._http.post = MagicMock(return_value=reply)  # type: ignore[method-assign]
        client.update_account("new@example.com")
        assert client._http.post.call_args.args[1] == {"contact": ["mailto:new@example.com"]}


# --------------------------------------------------------------------------
# RFC 8555 section 7.4: the CSR requests exactly the order's identifiers
# --------------------------------------------------------------------------


class TestCsrMatchesOrderIdentifiers:
    def test_common_name_outside_the_order_is_rejected(self) -> None:
        """RFC 8555 s7.4: the CSR MUST indicate the exact same set of identifiers."""
        from acmeow import Identifier, KeyType
        from acmeow._internal.crypto import create_csr, generate_private_key

        with pytest.raises(AcmeConfigurationError, match="order identifiers"):
            create_csr(
                [Identifier.dns("a.example")],
                generate_private_key(KeyType.EC256),
                common_name="b.example",
            )


# --------------------------------------------------------------------------
# RFC 8555 section 7.6: the revoked certificate is sent as base64url DER
# --------------------------------------------------------------------------


class TestRevokeCertificateEncoding:
    @staticmethod
    def _client() -> AcmeClient:
        client = object.__new__(AcmeClient)
        client._directory = {"revokeCert": "https://acme.test/revoke"}
        client._account = MagicMock(uri="https://acme.test/acct/1")
        client._http = MagicMock()
        return client

    @staticmethod
    def _pem() -> str:
        from datetime import timedelta

        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID

        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "a.example")])
        now = datetime.now(timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now)
            .not_valid_after(now + timedelta(days=1))
            .sign(key, hashes.SHA256())
        )
        from cryptography.hazmat.primitives import serialization

        return cert.public_bytes(serialization.Encoding.PEM).decode()

    @pytest.mark.parametrize("as_bytes", [False, True])
    def test_pem_is_sent_as_der(self, as_bytes: bool) -> None:
        """RFC 8555 s7.6: "base64url-encoded version of the DER format"."""
        from cryptography.hazmat.primitives import serialization

        from acmeow._internal.encoding import base64url_decode

        pem = self._pem()
        der = x509.load_pem_x509_certificate(pem.encode()).public_bytes(
            serialization.Encoding.DER
        )
        client = self._client()
        client.revoke_certificate(pem.encode() if as_bytes else pem)
        sent = client._http.post.call_args.args[1]["certificate"]
        assert base64url_decode(sent) == der

    def test_der_bytes_are_sent_unchanged(self) -> None:
        from cryptography.hazmat.primitives import serialization

        from acmeow._internal.encoding import base64url_decode

        der = x509.load_pem_x509_certificate(self._pem().encode()).public_bytes(
            serialization.Encoding.DER
        )
        client = self._client()
        client.revoke_certificate(der)
        assert base64url_decode(client._http.post.call_args.args[1]["certificate"]) == der


# --------------------------------------------------------------------------
# RFC 9773 section 4.2: a window whose end does not follow its start is invalid
# --------------------------------------------------------------------------


class TestAriWindowValidity:
    @pytest.mark.parametrize("end", ["2027-01-01T00:00:00Z", "2026-12-31T00:00:00Z"])
    def test_end_equal_or_before_start_is_rejected(self, end: str) -> None:
        """RFC 9773 s4.2: end equal to or preceding start is invalid."""
        from acmeow.ari import RenewalInfo
        from acmeow.exceptions import AcmeNetworkError

        with pytest.raises(AcmeNetworkError):
            RenewalInfo.from_dict(
                {"suggestedWindow": {"start": "2027-01-01T00:00:00Z", "end": end}}, "a.b"
            )


# --------------------------------------------------------------------------
# RFC 9773 section 4.3: no RenewalInfo check for an expired certificate
# --------------------------------------------------------------------------


def _leaf_pem(days_left: int) -> str:
    from datetime import timedelta

    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "a.example")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=90))
        .not_valid_after(now + timedelta(days=days_left))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("a.example")]), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM).decode()


class TestAriNotCheckedAfterExpiry:
    def test_get_renewal_info_refuses_expired_certificate(self) -> None:
        from acmeow.exceptions import AcmeCertificateError

        client = object.__new__(AcmeClient)
        client._directory = {"renewalInfo": "https://acme.test/renewalInfo"}
        client._http = MagicMock()
        with pytest.raises(AcmeCertificateError, match="expired"):
            client.get_renewal_info(_leaf_pem(-1))
        client._http.get.assert_not_called()

    def test_renew_if_needed_skips_ari_for_expired_certificate(self, tmp_path: Path) -> None:
        from acmeow.convenience import renew_if_needed

        cert_path = tmp_path / "c.pem"
        cert_path.write_text(_leaf_pem(-1))
        with patch("acmeow.convenience._check_ari") as check, patch(
            "acmeow.convenience.quick_issue", return_value=("C", "K")
        ):
            renewed, _, _ = renew_if_needed(cert_path, tmp_path / "k.pem", None, MagicMock())
        check.assert_not_called()
        assert renewed

    def test_renew_if_needed_still_uses_ari_for_valid_certificate(self, tmp_path: Path) -> None:
        from acmeow.convenience import renew_if_needed

        cert_path = tmp_path / "c.pem"
        cert_path.write_text(_leaf_pem(60))
        with patch("acmeow.convenience._check_ari", return_value=(False, None)) as check:
            renewed, _, _ = renew_if_needed(cert_path, tmp_path / "k.pem", None, MagicMock())
        check.assert_called_once()
        assert not renewed


# --------------------------------------------------------------------------
# RFC 8555 section 6.1: User-Agent naming the ACME software, Accept-Language
# --------------------------------------------------------------------------


class TestRequestHeaders:
    def test_user_agent_names_acmeow_and_http_client(self) -> None:
        """RFC 8555 s6.1: name and version of the ACME software and the HTTP client."""
        import re

        ua = AcmeHttpClient()._session.headers["User-Agent"]
        assert isinstance(ua, str)
        assert re.match(r"acmeow/\S+ python-requests/\S+", ua), ua

    def test_accept_language_is_sent(self) -> None:
        assert AcmeHttpClient()._session.headers["Accept-Language"]


# --------------------------------------------------------------------------
# RFC 8555 section 6.1: HTTPS is REQUIRED
# --------------------------------------------------------------------------


class TestHttpsRequired:
    @pytest.mark.parametrize(
        "url", ["http://acme.test/dir", "ftp://acme.test/dir", "acme.test/dir", ""]
    )
    def test_non_https_directory_is_refused(self, url: str, tmp_path: Path) -> None:
        with (
            patch.object(AcmeClient, "_fetch_directory") as fetch,
            pytest.raises(AcmeConfigurationError, match="https"),
        ):
            AcmeClient(url, None, tmp_path)
        fetch.assert_not_called()

    def test_https_directory_is_accepted(self, tmp_path: Path) -> None:
        with patch.object(AcmeClient, "_fetch_directory"):
            client = AcmeClient("HTTPS://acme.test/dir/", None, tmp_path)
        assert client.server_url == "HTTPS://acme.test/dir/"


# --------------------------------------------------------------------------
# RFC 8555 sections 5 and 7.1.4: DNS identifiers are sent as A-labels
# --------------------------------------------------------------------------


class TestIdnIdentifier:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("bücher.example", "xn--bcher-kva.example"),
            ("*.bücher.example", "*.xn--bcher-kva.example"),
            ("example.com", "example.com"),
            ("xn--bcher-kva.example", "xn--bcher-kva.example"),
        ],
    )
    def test_dns_value_is_ascii_a_label(self, name: str, expected: str) -> None:
        from acmeow import Identifier

        identifier = Identifier.dns(name)
        assert identifier.value == expected
        assert identifier.to_dict() == {"type": "dns", "value": expected}

    def test_unencodable_name_is_rejected(self) -> None:
        from acmeow import Identifier

        with pytest.raises(AcmeConfigurationError):
            Identifier.dns("a" * 70 + ".bücher.example")

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            # IDNA2003 maps these to other names (fass.de, xn--nxasmq6b.com, ...).
            ("faß.de", "xn--fa-hia.de"),
            ("βόλος.com", "xn--nxasmm1c.com"),
            ("ශ්\u200dරී.lk", "xn--10cl1a0b660p.lk"),
            ("Bücher.example", "xn--bcher-kva.example"),
        ],
    )
    def test_conversion_follows_idna2008(self, name: str, expected: str) -> None:
        """RFC 9549 (updating RFC 5280 s7): U-labels convert per RFC 5891 (IDNA2008)."""
        from acmeow import Identifier

        assert Identifier.dns(name).value == expected

    @pytest.mark.parametrize("name", ["\u2603.example", "\u265a.example"])
    def test_code_points_disallowed_by_idna2008_are_rejected(self, name: str) -> None:
        """RFC 9549 s1: symbols are DISALLOWED, not converted as IDNA2003 did."""
        from acmeow import Identifier

        with pytest.raises(AcmeConfigurationError):
            Identifier.dns(name)


# --------------------------------------------------------------------------
# RFC 8738 section 3: IP addresses are requested with the "ip" identifier type
# --------------------------------------------------------------------------


def _cert_with_sans(sans: list[x509.GeneralName], cn: str) -> str:
    from datetime import timedelta

    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=80))
        .not_valid_after(now + timedelta(days=5))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM).decode()


class TestIpIdentifierRenewal:
    def test_certificate_info_lists_ip_addresses(self) -> None:
        import ipaddress

        from acmeow.convenience import get_certificate_info

        pem = _cert_with_sans(
            [x509.DNSName("a.example"), x509.IPAddress(ipaddress.ip_address("2001:db8::1"))],
            "a.example",
        )
        info = get_certificate_info(pem)
        assert info.domains == ["a.example"]
        assert info.ip_addresses == ["2001:db8::1"]

    def test_renewal_keeps_ip_addresses(self, tmp_path: Path) -> None:
        import ipaddress

        from acmeow.convenience import renew_if_needed

        cert_path = tmp_path / "c.pem"
        cert_path.write_text(
            _cert_with_sans(
                [x509.DNSName("a.example"), x509.IPAddress(ipaddress.ip_address("192.0.2.10"))],
                "a.example",
            )
        )
        with patch("acmeow.convenience.quick_issue", return_value=("C", "K")) as issue:
            renew_if_needed(cert_path, tmp_path / "k.pem", None, MagicMock(), use_ari=False)
        kwargs = issue.call_args.kwargs
        assert [kwargs["domain"], *kwargs["additional_domains"]] == ["a.example", "192.0.2.10"]

    def test_renewal_of_ip_only_certificate(self, tmp_path: Path) -> None:
        import ipaddress

        from acmeow.convenience import renew_if_needed

        cert_path = tmp_path / "c.pem"
        cert_path.write_text(
            _cert_with_sans([x509.IPAddress(ipaddress.ip_address("192.0.2.10"))], "192.0.2.10")
        )
        with patch("acmeow.convenience.quick_issue", return_value=("C", "K")) as issue:
            renew_if_needed(cert_path, tmp_path / "k.pem", None, MagicMock(), use_ari=False)
        assert issue.call_args.kwargs["domain"] == "192.0.2.10"
        assert issue.call_args.kwargs["additional_domains"] is None

    @pytest.mark.parametrize(
        ("value", "kind"),
        [("192.0.2.10", "ip"), ("2001:DB8::1", "ip"), ("example.com", "dns")],
    )
    def test_quick_issue_picks_the_identifier_type(
        self, tmp_path: Path, value: str, kind: str
    ) -> None:
        from acmeow.convenience import quick_issue

        with patch("acmeow.convenience.AcmeClient") as client_cls:
            client = client_cls.return_value.__enter__.return_value
            client.get_certificate.return_value = ("C", "K")
            quick_issue(value, None, MagicMock(), storage_path=tmp_path)
        identifiers = client.create_order.call_args.args[0]
        assert [i.type.value for i in identifiers] == [kind]


# --------------------------------------------------------------------------
# draft-ietf-acme-dns-persist-04 sections 3.1 and 4.1
# --------------------------------------------------------------------------


class TestDnsPersistDraft04:
    THUMB = "A" * 43
    ACCOUNT = "https://ca.example/acct/1"

    def test_challenge_reads_issuer_domain_names_field(self) -> None:
        """Draft s3.1: the challenge field is ``issuerDomainNames``."""
        from acmeow.models.challenge import Challenge

        challenge = Challenge.from_dict(
            {
                "type": "dns-persist-01",
                "url": "https://ca.example/chall/1",
                "status": "pending",
                "issuerDomainNames": ["ca.example", "ca2.example"],
            }
        )
        assert challenge.issuer_domain_names == ("ca.example", "ca2.example")

    def test_account_digest_matches_the_specified_preimage(self) -> None:
        """Draft s4.1 item 3: H(length || domain || key || account_URL), base64url."""
        import base64
        import hashlib

        from acmeow.handlers.dns_persist import compute_account_digest

        preimage = bytes([11]) + b"example.com" + self.THUMB.encode() + self.ACCOUNT.encode()
        expected = base64.urlsafe_b64encode(hashlib.sha256(preimage).digest()).rstrip(b"=")
        digest = compute_account_digest("example.com", self.THUMB, self.ACCOUNT)
        assert digest == f"sha-256/{expected.decode()}"

    @pytest.mark.parametrize("domain", ["*.Example.COM", "example.com.", "EXAMPLE.com"])
    def test_account_digest_normalizes_the_domain(self, domain: str) -> None:
        """Draft s4.1: lowercase, no trailing dot; a wildcard hashes its base domain."""
        from acmeow.handlers.dns_persist import compute_account_digest

        assert compute_account_digest(domain, self.THUMB, self.ACCOUNT) == compute_account_digest(
            "example.com", self.THUMB, self.ACCOUNT
        )

    def test_account_digest_is_domain_specific(self) -> None:
        from acmeow.handlers.dns_persist import compute_account_digest

        assert compute_account_digest("a.example", self.THUMB, self.ACCOUNT) != (
            compute_account_digest("b.example", self.THUMB, self.ACCOUNT)
        )

    def test_account_digest_rejects_a_bad_thumbprint_or_algorithm(self) -> None:
        from acmeow.handlers.dns_persist import compute_account_digest

        with pytest.raises(DnsPersistError):
            compute_account_digest("example.com", "short", self.ACCOUNT)
        with pytest.raises(DnsPersistError):
            compute_account_digest("example.com", self.THUMB, self.ACCOUNT, algorithm="md5")

    def test_published_record_carries_accountdigest_not_accounturi(self) -> None:
        from acmeow.handlers.dns_persist import compute_account_digest

        digest = compute_account_digest("example.com", self.THUMB, self.ACCOUNT)
        value = build_record_value("ca.example", digest)
        assert value == f"ca.example; accountdigest={digest}"
        assert "accounturi" not in value

    def test_accounturi_makes_a_record_malformed(self) -> None:
        """Draft s4.1 item 1: a record with accounturi MUST be rejected."""
        with pytest.raises(DnsPersistError, match="accounturi"):
            parse_record_value("ca.example; accountdigest=sha-256/abc; accounturi=https://x/1")
        with pytest.raises(DnsPersistError, match="accounturi"):
            parse_record_value("ca.example; AccountURI=https://x/1")
        with pytest.raises(DnsPersistError, match="Parameter"):
            build_record_value("ca.example", "sha-256/abc", parameters={"accounturi": "x"})

    @pytest.mark.parametrize(
        "record",
        [
            "ca.example; accountdigest=sha-256/a; accountdigest=sha-256/b",
            "ca.example; accountdigest=sha-256/a; AccountDigest=sha-256/a",
            "ca.example; accountdigest=sha-256/a; policy=wildcard; POLICY=wildcard",
            "ca.example; accountdigest=sha-256/a; persistUntil=1; persistuntil=2",
        ],
    )
    def test_recognized_parameter_may_occur_only_once(self, record: str) -> None:
        with pytest.raises(DnsPersistError, match="more than once"):
            parse_record_value(record)

    def test_parameter_names_and_policy_value_are_case_insensitive(self) -> None:
        parsed = parse_record_value(
            "ca.example; ACCOUNTDIGEST=sha-256/abc; Policy=WILDCARD; PERSISTUNTIL=5"
        )
        assert parsed.accountdigest == "sha-256/abc"
        assert parsed.allows_wildcard
        assert parsed.persist_until == 5

    @pytest.mark.parametrize("value", ["-1", "+5", "1.5", "", "9223372036854775808", "٣"])
    def test_persist_until_must_be_digits_within_int64(self, value: str) -> None:
        with pytest.raises(DnsPersistError, match="persistUntil"):
            parse_record_value(f"ca.example; accountdigest=sha-256/abc; persistUntil={value}")

    @pytest.mark.parametrize(
        "persist_until",
        [-1, 2**63, datetime(1969, 12, 31, tzinfo=timezone.utc)],
    )
    def test_build_refuses_persist_until_outside_the_grammar(
        self, persist_until: int | datetime
    ) -> None:
        """Draft s4.1 item 5: digits only and at most 2^63 - 1, else the CA rejects it."""
        with pytest.raises(DnsPersistError, match="persistUntil"):
            build_record_value("ca.example", "sha-256/abc", persist_until=persist_until)

    @pytest.mark.parametrize("persist_until", [0, 2**63 - 1, 1924992000])
    def test_build_accepts_persist_until_within_the_grammar(self, persist_until: int) -> None:
        value = build_record_value("ca.example", "sha-256/abc", persist_until=persist_until)
        assert parse_record_value(value).persist_until == persist_until

    def test_more_than_ten_issuer_domain_names_is_malformed(self) -> None:
        from acmeow.handlers.dns_persist import select_issuer_domain_name

        names = [f"ca{i}.example" for i in range(11)]
        with pytest.raises(DnsPersistError, match="maximum"):
            select_issuer_domain_name(names)
        assert select_issuer_domain_name(names[:10]) == "ca0.example"

    @pytest.mark.parametrize("name", ["CA.example", "ca.example.", "cä.example", "a" * 254])
    def test_issuer_domain_names_must_be_lowercase_a_labels(self, name: str) -> None:
        from acmeow.handlers.dns_persist import select_issuer_domain_name

        with pytest.raises(DnsPersistError, match="Malformed"):
            select_issuer_domain_name([name])

    def test_account_digest_rejects_non_ascii_domain(self) -> None:
        """Draft s12.2: non-ASCII input MUST be rejected, never mapped (faß != fass)."""
        from acmeow.handlers.dns_persist import compute_account_digest

        with pytest.raises(DnsPersistError, match="A-labels"):
            compute_account_digest("faß.example", self.THUMB, self.ACCOUNT)

    def test_account_digest_matches_draft_test_vectors(self) -> None:
        """Draft s13.2 test vectors, including the A-label example."""
        from acmeow.handlers.dns_persist import compute_account_digest

        thumb = "NzbLsXh8uDCcd-6MNwXF4W_7noWXFZAfHkxZsRGC9Xs"
        account = "https://ca.example/acct/123"
        vectors = {
            "example.com": "5SQm7n6tPh2-PlLbCKGnViTXX5z19SCN4cPGQHSk-kw",
            "XN--FA-HIA.example.": "dc3zyKBvsc9_vyWQoZSyM4fgcN0d7jnr61730r7ekAw",
            "*": "NpDnSwUthQK8zCgFdefYxAdAVPnygMLbs9US6oO-5ug",
        }
        for domain, digest in vectors.items():
            assert compute_account_digest(domain, thumb, account) == f"sha-256/{digest}"


# --------------------------------------------------------------------------
# RFC 8555 sections 7.1.3 and 8.4: a domain and its wildcard need two TXT
# values at the same _acme-challenge name, and both are de-provisioned
# --------------------------------------------------------------------------


class _FakeRoute53:
    """In-memory Route53 with its record-set semantics: UPSERT replaces the set."""

    def __init__(self) -> None:
        self.rrsets: dict[str, tuple[int, list[str]]] = {}

    def get_hosted_zone(self, **kw: object) -> dict[str, object]:
        return {"HostedZone": {"Name": "example.com."}}

    def get_paginator(self, operation: str) -> MagicMock:
        assert operation == "list_resource_record_sets"
        rrsets = [
            {"Name": name, "Type": "TXT", "TTL": ttl, "ResourceRecords": [{"Value": v} for v in vals]}
            for name, (ttl, vals) in self.rrsets.items()
        ]
        paginator = MagicMock()
        paginator.paginate.return_value = [{"ResourceRecordSets": rrsets}]
        return paginator

    def list_resource_record_sets(self, **kw: object) -> dict[str, object]:
        name = str(kw["StartRecordName"])
        if name not in self.rrsets:
            return {"ResourceRecordSets": []}
        ttl, values = self.rrsets[name]
        rrset = {"Name": name, "Type": "TXT", "TTL": ttl,
                 "ResourceRecords": [{"Value": v} for v in values]}
        return {"ResourceRecordSets": [rrset]}

    def change_resource_record_sets(self, **kw: dict[str, list[dict[str, object]]]) -> object:
        change = kw["ChangeBatch"]["Changes"][0]
        rrset = change["ResourceRecordSet"]
        assert isinstance(rrset, dict)
        name = rrset["Name"]
        values = [rr["Value"] for rr in rrset["ResourceRecords"]]
        if change["Action"] == "UPSERT":
            self.rrsets[name] = (rrset["TTL"], values)
        else:
            assert self.rrsets.get(name, (None, None))[1] == values, "DELETE must match the set"
            del self.rrsets[name]
        return {"ChangeInfo": {"Id": "c1"}}


@pytest.fixture()
def fake_route53(monkeypatch: pytest.MonkeyPatch) -> _FakeRoute53:
    import sys
    import types

    fake = _FakeRoute53()
    module = types.ModuleType("boto3")
    module.client = lambda *a, **k: fake  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", module)
    return fake


class _MemoryProvider:
    """Provider that keeps every record, deleting by id (Cloudflare-like)."""

    propagation_delay = 0

    def __init__(self) -> None:
        self.records: dict[str, tuple[str, str]] = {}

    def create_record(self, domain: str, name: str, value: str, ttl: int = 300) -> object:
        from acmeow.dns.base import DnsRecord

        record_id = str(len(self.records) + 1)
        self.records[record_id] = (name, value)
        return DnsRecord(name, "TXT", value, ttl, id=record_id)

    def delete_record(self, domain: str, record: object) -> None:
        from acmeow.dns.base import DnsRecord

        assert isinstance(record, DnsRecord) and record.id is not None
        del self.records[record.id]

    def get_zone_for_domain(self, domain: str) -> str:
        return "example.com"


class TestDomainAndWildcardRecords:
    def test_provider_handler_cleans_up_both_records(self) -> None:
        """RFC 8555 s8.4: every record provisioned is de-provisioned."""
        from acmeow.dns.handler import DnsProviderHandler

        provider = _MemoryProvider()
        handler = DnsProviderHandler(provider)  # type: ignore[arg-type]
        # Both authorizations carry identifier "example.com" (RFC 8555 s7.1.3).
        handler.setup("example.com", "tok-wildcard", "tok-wildcard.thumb")
        handler.setup("example.com", "tok-base", "tok-base.thumb")
        assert len(provider.records) == 2
        handler.cleanup("example.com", "tok-wildcard")
        handler.cleanup("example.com", "tok-base")
        assert provider.records == {}

    def test_route53_keeps_both_values_at_one_name(self, fake_route53: _FakeRoute53) -> None:
        """RFC 8555 s7.1.3: the second value must not replace the first."""
        from acmeow.dns.handler import DnsProviderHandler
        from acmeow.dns.route53 import Route53DnsProvider

        handler = DnsProviderHandler(Route53DnsProvider(hosted_zone_id="Z1", wait_for_change=False))
        handler.setup("example.com", "tokA", "tokA.thumb")
        handler.setup("example.com", "tokB", "tokB.thumb")
        _, values = fake_route53.rrsets["_acme-challenge.example.com."]
        expected = {handler._compute_record_value(k) for k in ("tokA.thumb", "tokB.thumb")}
        assert {v.strip('"') for v in values} == expected

        handler.cleanup("example.com", "tokA")
        _, values = fake_route53.rrsets["_acme-challenge.example.com."]
        assert [v.strip('"') for v in values] == [handler._compute_record_value("tokB.thumb")]

        handler.cleanup("example.com", "tokB")
        assert fake_route53.rrsets == {}


# --------------------------------------------------------------------------
# draft-ietf-acme-dns-persist-04 section 4.3.1: records of several CAs coexist
# --------------------------------------------------------------------------


class TestPersistRecordsOfOtherIssuers:
    NAME = "_validation-persist.example.org"

    def _provider(self, existing: list[tuple[str, str]]) -> MagicMock:
        from acmeow.dns.base import DnsRecord

        provider = MagicMock()
        provider.propagation_delay = 0
        provider.get_zone_for_domain.side_effect = lambda d: d
        provider.list_records.return_value = [
            DnsRecord(self.NAME, "TXT", value, 3600, id=rid) for rid, value in existing
        ]
        provider.create_record.return_value = DnsRecord(self.NAME, "TXT", "x", 3600, id="new")
        return provider

    def test_record_for_another_issuer_is_kept(self) -> None:
        """Draft s4.3.1: each record is an independent authorization for its issuer."""
        from acmeow.dns.persist_handler import DnsProviderPersistHandler

        provider = self._provider([("1", "other-ca.example; accountdigest=sha-256/AAAA")])
        handler = DnsProviderPersistHandler(provider)
        handler.setup("example.org", self.NAME, "ca.example; accountdigest=sha-256/BBBB")
        provider.delete_record.assert_not_called()
        provider.create_record.assert_called_once()

    def test_only_the_same_issuers_stale_record_is_replaced(self) -> None:
        from acmeow.dns.persist_handler import DnsProviderPersistHandler

        provider = self._provider(
            [
                ("1", "other-ca.example; accountdigest=sha-256/AAAA"),
                ("2", "ca.example; accountdigest=sha-256/OLD; policy=wildcard"),
            ]
        )
        handler = DnsProviderPersistHandler(provider)
        handler.setup("example.org", self.NAME, "ca.example; accountdigest=sha-256/NEW")
        deleted = [c.args[1].id for c in provider.delete_record.call_args_list]
        assert deleted == ["2"]


# --------------------------------------------------------------------------
# draft-ietf-acme-dns-persist-04 section 7: ip identifiers use the reverse zone
# --------------------------------------------------------------------------


class TestPersistIpIdentifier:
    THUMB = "NzbLsXh8uDCcd-6MNwXF4W_7noWXFZAfHkxZsRGC9Xs"
    ACCOUNT = "https://ca.example/acct/123"

    @pytest.mark.parametrize(
        ("address", "record_name", "digest"),
        [
            (
                "192.0.2.1",
                "_ip-validation-persist.1.2.0.192.in-addr.arpa",
                "CnwSwHOHJbE-X_FSkydPTw6dGMovluSdRsY3_tmA-0E",
            ),
            (
                "2001:db8::1",
                "_ip-validation-persist." + "1." + "0." * 23 + "8.b.d.0.1.0.0.2.ip6.arpa",
                "9RLd7iwi0v30KV01dsPwGvSBucGEYgsJhDNCxk8Nb9g",
            ),
        ],
    )
    def test_ip_record_matches_draft_examples(
        self, tmp_path: Path, address: str, record_name: str, digest: str
    ) -> None:
        """Draft s7.1 and s7.3: record name and digest come from the reverse zone name."""
        from acmeow.enums import OrderStatus
        from acmeow.handlers.dns_persist import CallbackDnsPersistHandler
        from acmeow.models.authorization import Authorization
        from acmeow.models.identifier import Identifier
        from acmeow.models.order import Order

        with patch.object(AcmeClient, "_fetch_directory"):
            client = AcmeClient("https://acme.test/dir", None, tmp_path)
        client._account = MagicMock(uri=self.ACCOUNT, thumbprint=self.THUMB)
        auth = Authorization.from_dict(
            {
                "identifier": {"type": "ip", "value": address},
                "status": "pending",
                "challenges": [
                    {
                        "type": "dns-persist-01",
                        "url": "https://acme.test/chall/1",
                        "status": "pending",
                        "issuerDomainNames": ["authority.example"],
                    }
                ],
            },
            "https://acme.test/authz/1",
        )
        client._order = Order(
            OrderStatus.PENDING,
            "https://acme.test/order/1",
            (Identifier.ip(address),),
            "https://acme.test/finalize",
            authorizations=[auth],
        )
        client._respond_to_challenge = MagicMock()  # type: ignore[method-assign]
        client._poll_authorizations = MagicMock()  # type: ignore[method-assign]
        client._save_order = MagicMock()  # type: ignore[method-assign]

        published: list[tuple[str, str, str]] = []
        handler = CallbackDnsPersistHandler(
            lambda d, n, v: published.append((d, n, v)), propagation_delay=0
        )
        client.complete_dns_persist_challenges(handler, verify_dns=False)

        assert published == [
            (
                record_name.removeprefix("_ip-validation-persist."),
                record_name,
                f"authority.example; accountdigest=sha-256/{digest}",
            )
        ]


# --------------------------------------------------------------------------
# RFC 8737 section 3: what a tls-alpn-01 validation certificate must contain
# --------------------------------------------------------------------------


def _alpn_cert(sans: list[str], ext_value: bytes) -> bytes:
    import datetime as dt

    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    from acmeow.handlers.tls_alpn import ACME_IDENTIFIER_OID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "example.com")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(n) for n in sans]), False)
        .add_extension(x509.UnrecognizedExtension(ACME_IDENTIFIER_OID, ext_value), True)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM)


class TestTlsAlpnValidatorStrictness:
    KEY_AUTH = "tok.thumb"

    def _digest(self) -> bytes:
        import hashlib

        return hashlib.sha256(self.KEY_AUTH.encode()).digest()

    def test_conforming_certificate_is_accepted(self) -> None:
        pem = _alpn_cert(["example.com"], b"\x04\x20" + self._digest())
        assert validate_tls_alpn_certificate(pem, "example.com", self.KEY_AUTH)

    def test_extra_san_entry_is_rejected(self) -> None:
        """RFC 8737 s3: the SAN holds the identifier "and no other entries"."""
        pem = _alpn_cert(["example.com", "other.example"], b"\x04\x20" + self._digest())
        assert not validate_tls_alpn_certificate(pem, "example.com", self.KEY_AUTH)

    def test_trailing_bytes_after_the_digest_are_rejected(self) -> None:
        """RFC 8737 s3: Authorization ::= OCTET STRING (SIZE (32)), DER-encoded."""
        pem = _alpn_cert(["example.com"], b"\x04\x20" + self._digest() + b"\xff\xff")
        assert not validate_tls_alpn_certificate(pem, "example.com", self.KEY_AUTH)


# --------------------------------------------------------------------------
# RFC 1035 section 3.3 and draft-ietf-acme-dns-persist-04 section 12.1:
# a TXT value over 255 octets is published as several character-strings
# --------------------------------------------------------------------------


class TestRoute53LongTxtValues:
    def _strings(self, presentation: str) -> list[str]:
        import re

        return re.findall(r'"((?:[^"\\]|\\.)*)"', presentation)

    def test_long_value_is_split_into_character_strings(self, fake_route53: _FakeRoute53) -> None:
        from acmeow.dns.route53 import Route53DnsProvider

        issuer = ".".join(["a" * 63] * 3) + ".example"
        value = build_record_value(
            issuer, "sha-256/" + "A" * 43, policy="wildcard", persist_until=1924992000
        )
        assert len(value) > 255
        provider = Route53DnsProvider(hosted_zone_id="Z1", wait_for_change=False)
        provider.create_record("example.com", "_validation-persist.example.com", value)

        _, values = fake_route53.rrsets["_validation-persist.example.com."]
        strings = self._strings(values[0])
        assert len(strings) == 2
        assert all(len(part.encode()) <= 255 for part in strings)
        assert "".join(strings) == value

        records = provider.list_records("example.com", record_type="TXT")
        assert [r.value for r in records] == [value]

    def test_quotes_and_backslashes_round_trip(self, fake_route53: _FakeRoute53) -> None:
        from acmeow.dns.route53 import Route53DnsProvider

        value = 'ca.example; accountdigest=sha-256/abc; note="a\\b"'
        provider = Route53DnsProvider(hosted_zone_id="Z1", wait_for_change=False)
        record = provider.create_record("example.com", "_validation-persist.example.com", value)
        assert [r.value for r in provider.list_records("example.com", "TXT")] == [value]
        provider.delete_record("example.com", record)
        assert fake_route53.rrsets == {}

    def test_route53_octal_escapes_are_decoded(self, fake_route53: _FakeRoute53) -> None:
        from acmeow.dns.route53 import Route53DnsProvider

        fake_route53.rrsets["_x.example.com."] = (300, ['"a\\073b" "c"'])
        provider = Route53DnsProvider(hosted_zone_id="Z1", wait_for_change=False)
        assert [r.value for r in provider.list_records("example.com", "TXT")] == ["a;bc"]


# --------------------------------------------------------------------------
# RFC 8555 section 7.3: clients SHOULD NOT agree to the terms by default
# --------------------------------------------------------------------------


class TestTermsOfServiceAgreement:
    TERMS = "https://acme.test/terms"

    def _client(self, tmp_path: Path, terms: str | None) -> AcmeClient:
        with patch.object(AcmeClient, "_fetch_directory"):
            client = AcmeClient("https://acme.test/dir", "admin@example.com", tmp_path)
        client._directory = {"newAccount": "https://acme.test/new-acct"}
        if terms:
            client._directory["meta"] = {"termsOfService": terms}
        reply = MagicMock()
        reply.headers = {"Location": "https://acme.test/acct/1"}
        reply.json.return_value = {"status": "valid"}
        client._http.post = MagicMock(return_value=reply)
        return client

    def test_agreement_is_never_implied(self, tmp_path: Path) -> None:
        from acmeow import AcmeConfigurationError

        client = self._client(tmp_path, self.TERMS)
        with pytest.raises(AcmeConfigurationError, match=self.TERMS):
            client.create_account()
        client._http.post.assert_not_called()

    def test_explicit_agreement_is_sent(self, tmp_path: Path) -> None:
        client = self._client(tmp_path, self.TERMS)
        client.create_account(terms_agreed=True)
        assert client._http.post.call_args.args[1]["termsOfServiceAgreed"] is True

    def test_no_agreement_field_when_no_terms_are_published(self, tmp_path: Path) -> None:
        client = self._client(tmp_path, None)
        client.create_account()
        assert "termsOfServiceAgreed" not in client._http.post.call_args.args[1]

    def test_existing_account_loads_without_agreement(self, tmp_path: Path) -> None:
        self._client(tmp_path, self.TERMS).create_account(terms_agreed=True)
        again = self._client(tmp_path, self.TERMS)
        again.create_account()
        again._http.post.assert_not_called()

    def test_terms_of_service_property(self, tmp_path: Path) -> None:
        assert self._client(tmp_path, self.TERMS).terms_of_service == self.TERMS
        assert self._client(tmp_path, None).terms_of_service is None


# --------------------------------------------------------------------------
# RFC 8555 section 7.4.2: alternate chains differ above the end-entity cert
# --------------------------------------------------------------------------


def _chain_pem(root_cn: str) -> str:
    """Leaf <- intermediate <- root chain; only the root differs between calls."""
    from datetime import timedelta

    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    def name(cn: str) -> x509.Name:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    def make(subject: str, issuer: str, key: ec.EllipticCurvePrivateKey) -> x509.Certificate:
        now = datetime.now(timezone.utc)
        return (
            x509.CertificateBuilder()
            .subject_name(name(subject))
            .issuer_name(name(issuer))
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now)
            .not_valid_after(now + timedelta(days=1))
            .sign(key, hashes.SHA256())
        )

    key = ec.generate_private_key(ec.SECP256R1())
    certs = [
        make("leaf.example", "Shared Intermediate", key),
        make("Shared Intermediate", root_cn, key),
        make(root_cn, root_cn, key),
    ]
    return "".join(c.public_bytes(serialization.Encoding.PEM).decode() for c in certs)


class TestPreferredChainSelection:
    DEFAULT = _chain_pem("Default Root")
    ALTERNATE = _chain_pem("Alternate Root")

    def _client(self, tmp_path: Path) -> AcmeClient:
        with patch.object(AcmeClient, "_fetch_directory"):
            client = AcmeClient("https://acme.test/dir", "admin@example.com", tmp_path)
        client._order = MagicMock(certificate_url="https://acme.test/cert/1")
        client._account = MagicMock(uri="https://acme.test/acct/1")
        alt = MagicMock()
        alt.text = self.ALTERNATE
        client._http.post_as_get = MagicMock(return_value=alt)
        return client

    def _response(self) -> MagicMock:
        response = MagicMock()
        response.headers = {"Link": "<https://acme.test/cert/1/1>;rel=alternate"}
        response.text = self.DEFAULT
        return response

    def test_alternate_chain_is_chosen_by_its_root(self, tmp_path: Path) -> None:
        # The end-entity certificate has the same issuer in every chain: only
        # the certificates above it tell the chains apart.
        client = self._client(tmp_path)
        assert client._select_preferred_chain(self._response(), "Alternate Root") == self.ALTERNATE

    def test_default_chain_is_kept_when_it_matches(self, tmp_path: Path) -> None:
        client = self._client(tmp_path)
        assert client._select_preferred_chain(self._response(), "Default Root") is None
        client._http.post_as_get.assert_not_called()

    def test_unknown_preference_falls_back_to_default(self, tmp_path: Path) -> None:
        client = self._client(tmp_path)
        assert client._select_preferred_chain(self._response(), "No Such Root") is None

    def test_match_is_case_insensitive_substring(self, tmp_path: Path) -> None:
        client = self._client(tmp_path)
        assert client._select_preferred_chain(self._response(), "alternate") == self.ALTERNATE


# --------------------------------------------------------------------------
# RFC 6068 section 2: the mailto contact is percent-encoded
# --------------------------------------------------------------------------


class TestMailtoEncoding:
    @pytest.mark.parametrize(
        ("email", "expected"),
        [
            ("admin@example.com", "mailto:admin@example.com"),
            ("user+tag@example.com", "mailto:user+tag@example.com"),
            ("user#tag@example.com", "mailto:user%23tag@example.com"),
            ("dept/it@example.com", "mailto:dept%2Fit@example.com"),
            ("a&b=c@example.com", "mailto:a%26b%3Dc@example.com"),
            ("jérôme@example.com", "mailto:j%C3%A9r%C3%B4me@example.com"),
            ("admin@bücher.example", "mailto:admin@xn--bcher-kva.example"),
        ],
    )
    def test_contact_uri(self, email: str, expected: str) -> None:
        from acmeow.models.account import mailto_uri

        assert mailto_uri(email) == expected

    @pytest.mark.parametrize("email", ["user#tag@example.com", "jérôme@example.com"])
    def test_uri_has_no_fragment_and_is_ascii(self, email: str) -> None:
        from urllib.parse import unquote, urlsplit

        from acmeow.models.account import mailto_uri

        uri = mailto_uri(email)
        parts = urlsplit(uri)
        assert uri.isascii()
        assert parts.fragment == "" and parts.query == ""
        assert unquote(parts.path).split("@")[0] == email.split("@")[0]

    def test_account_contact_is_encoded(self, tmp_path: Path) -> None:
        from acmeow.models.account import Account

        account = Account("user#tag@example.com", tmp_path, "https://acme.test/dir")
        assert account.contact == "mailto:user%23tag@example.com"

    def test_registration_sends_the_encoded_contact(self, tmp_path: Path) -> None:
        client = TestOptionalContact()._client(tmp_path, "user#tag@example.com")
        client.create_account()
        assert client._http.post.call_args.args[1]["contact"] == ["mailto:user%23tag@example.com"]

    def test_update_account_sends_the_encoded_contact(self, tmp_path: Path) -> None:
        client = TestOptionalContact()._client(tmp_path, "admin@example.com")
        client.create_account()
        client.update_account("dept/it@example.com")
        assert client._http.post.call_args.args[1]["contact"] == ["mailto:dept%2Fit@example.com"]

    def test_invalid_idn_domain_is_rejected(self) -> None:
        from acmeow import AcmeConfigurationError
        from acmeow.models.account import mailto_uri

        with pytest.raises(AcmeConfigurationError, match="Invalid email"):
            mailto_uri("admin@exa☃mple.example")


# --------------------------------------------------------------------------
# RFC 5480 section 4: the signature hash matches the curve
# --------------------------------------------------------------------------


class TestSignatureHashMatchesKey:
    @pytest.mark.parametrize(
        ("curve", "oid"),
        [
            ("SECP256R1", "1.2.840.10045.4.3.2"),  # ecdsa-with-SHA256
            ("SECP384R1", "1.2.840.10045.4.3.3"),  # ecdsa-with-SHA384
            ("SECP521R1", "1.2.840.10045.4.3.4"),  # ecdsa-with-SHA512
        ],
    )
    def test_csr_and_alpn_certificate(self, curve: str, oid: str) -> None:
        from cryptography.hazmat.primitives.asymmetric import ec

        from acmeow import Identifier
        from acmeow._internal.crypto import create_csr
        from acmeow.handlers.tls_alpn import generate_tls_alpn_certificate

        key = ec.generate_private_key(getattr(ec, curve)())
        csr = x509.load_der_x509_csr(create_csr([Identifier.dns("example.com")], key))
        assert csr.signature_algorithm_oid.dotted_string == oid
        assert csr.is_signature_valid

        cert_pem, _ = generate_tls_alpn_certificate("example.com", "tok.thumb", key=key)
        cert = x509.load_pem_x509_certificate(cert_pem)
        assert cert.signature_algorithm_oid.dotted_string == oid

    def test_rsa_keeps_sha256(self) -> None:
        from cryptography.hazmat.primitives.asymmetric import rsa

        from acmeow import Identifier
        from acmeow._internal.crypto import create_csr

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        csr = x509.load_der_x509_csr(create_csr([Identifier.dns("example.com")], key))
        assert csr.signature_hash_algorithm.name == "sha256"


# --------------------------------------------------------------------------
# RFC 5280 section 7.2: DNS names are compared case-insensitively
# --------------------------------------------------------------------------


class TestDnsNameCaseInsensitivity:
    def test_alpn_validation_ignores_case_of_expected_name(self) -> None:
        from acmeow.handlers.tls_alpn import (
            generate_tls_alpn_certificate,
            validate_tls_alpn_certificate,
        )

        cert_pem, _ = generate_tls_alpn_certificate("example.com", "tok.thumb")
        assert validate_tls_alpn_certificate(cert_pem, "Example.COM", "tok.thumb")

    def test_alpn_validation_ignores_case_of_certificate_name(self) -> None:
        from acmeow.handlers.tls_alpn import (
            generate_tls_alpn_certificate,
            validate_tls_alpn_certificate,
        )

        cert_pem, _ = generate_tls_alpn_certificate("Example.COM", "tok.thumb")
        assert validate_tls_alpn_certificate(cert_pem, "example.com", "tok.thumb")

    def test_alpn_validation_still_rejects_other_names(self) -> None:
        from acmeow.handlers.tls_alpn import (
            generate_tls_alpn_certificate,
            validate_tls_alpn_certificate,
        )

        cert_pem, _ = generate_tls_alpn_certificate("example.com", "tok.thumb")
        assert not validate_tls_alpn_certificate(cert_pem, "other.example", "tok.thumb")

    def test_csr_common_name_ignores_case(self) -> None:
        from cryptography.hazmat.primitives.asymmetric import ec

        from acmeow import Identifier
        from acmeow._internal.crypto import create_csr

        key = ec.generate_private_key(ec.SECP256R1())
        der = create_csr([Identifier.dns("example.com")], key, common_name="Example.COM")
        assert x509.load_der_x509_csr(der).subject.rfc4514_string() == "CN=Example.COM"

    def test_csr_common_name_still_must_be_an_identifier(self) -> None:
        from cryptography.hazmat.primitives.asymmetric import ec

        from acmeow import Identifier
        from acmeow._internal.crypto import create_csr

        key = ec.generate_private_key(ec.SECP256R1())
        with pytest.raises(AcmeConfigurationError):
            create_csr([Identifier.dns("example.com")], key, common_name="other.example")

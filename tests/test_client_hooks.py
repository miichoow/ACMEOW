"""The client and HTTP layer must emit the hook events they document."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fake_acme import FakeAcmeServer, NoopHandler, new_client

from acmeow import Identifier, KeyType
from acmeow._internal.crypto import generate_account_key
from acmeow._internal.hooks import HookContext, HookEvent, add_hook, get_hook_manager
from acmeow._internal.http import AcmeHttpClient, RetryConfig

DOMAIN = "a.example.com"


@pytest.fixture
def events() -> Iterator[list[HookContext]]:
    """Record every event sent to the global hook manager."""
    manager = get_hook_manager()
    manager.clear_hooks()
    received: list[HookContext] = []
    add_hook(None, received.append)
    yield received
    manager.clear_hooks()


def _names(events: list[HookContext]) -> list[HookEvent]:
    return [e.event for e in events]


def test_full_issuance_emits_the_documented_events(
    tmp_path: Path, events: list[HookContext]
) -> None:
    server = FakeAcmeServer([DOMAIN])
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(DOMAIN)])
    client.complete_challenges(NoopHandler(), verify_dns=False)
    client.finalize_order(KeyType.EC256)
    client.get_certificate()

    seen = _names(events)
    for expected in (
        HookEvent.ACCOUNT_CREATED,
        HookEvent.ORDER_CREATED,
        HookEvent.CHALLENGE_SETUP,
        HookEvent.CHALLENGE_READY,
        HookEvent.CHALLENGE_COMPLETED,
        HookEvent.CHALLENGE_CLEANUP,
        HookEvent.ORDER_READY,
        HookEvent.ORDER_FINALIZED,
        HookEvent.CERTIFICATE_DOWNLOADED,
        HookEvent.CERTIFICATE_SAVED,
        HookEvent.CERTIFICATE_ISSUED,
    ):
        assert expected in seen

    # Issuance steps arrive in order.
    order = [
        HookEvent.ACCOUNT_CREATED,
        HookEvent.ORDER_CREATED,
        HookEvent.CHALLENGE_SETUP,
        HookEvent.CHALLENGE_READY,
        HookEvent.CHALLENGE_COMPLETED,
        HookEvent.ORDER_FINALIZED,
        HookEvent.CERTIFICATE_ISSUED,
    ]
    positions = [seen.index(e) for e in order]
    assert positions == sorted(positions)

    issued = next(e for e in events if e.event is HookEvent.CERTIFICATE_ISSUED)
    assert issued.data["domains"] == [DOMAIN]
    assert issued.client is client


def test_existing_account_emits_account_loaded(
    tmp_path: Path, events: list[HookContext]
) -> None:
    server = FakeAcmeServer([DOMAIN])
    new_client(server, tmp_path).create_account()
    events.clear()

    new_client(server, tmp_path).create_account()

    assert HookEvent.ACCOUNT_LOADED in _names(events)
    assert HookEvent.ACCOUNT_CREATED not in _names(events)


def test_account_update_emits_account_updated(
    tmp_path: Path, events: list[HookContext]
) -> None:
    client = new_client(FakeAcmeServer([DOMAIN]), tmp_path)
    client.create_account()
    client.update_account("new@example.com")

    updated = next(e for e in events if e.event is HookEvent.ACCOUNT_UPDATED)
    assert updated.data["email"] == "new@example.com"


def test_failed_authorization_emits_challenge_failed_and_error(
    tmp_path: Path, events: list[HookContext]
) -> None:
    server = FakeAcmeServer([DOMAIN])
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(DOMAIN)])
    original = server.post

    def invalidate(url: str, payload, key, jwk=None, kid=None):  # type: ignore[no-untyped-def]
        if url.startswith("https://acme.test/authz/"):
            server.authz_status[DOMAIN] = "invalid"
        return original(url, payload, key, jwk=jwk, kid=kid)

    client._http.post = invalidate  # type: ignore[method-assign]
    client._http.post_as_get = lambda url, key, kid: invalidate(url, "", key, kid=kid)  # type: ignore[method-assign]

    with pytest.raises(Exception, match="invalid"):
        client.complete_challenges(NoopHandler(), verify_dns=False)

    seen = _names(events)
    assert HookEvent.CHALLENGE_FAILED in seen
    assert HookEvent.ERROR in seen
    assert HookEvent.CHALLENGE_CLEANUP in seen


def test_event_payloads_never_contain_secrets(
    tmp_path: Path, events: list[HookContext]
) -> None:
    server = FakeAcmeServer([DOMAIN])
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(DOMAIN)])
    client.complete_challenges(NoopHandler(), verify_dns=False)
    client.finalize_order(KeyType.EC256)
    client.get_certificate()

    assert client.account is not None
    for event in events:
        text = repr(event.data)
        assert "PRIVATE KEY" not in text
        assert client.account.thumbprint not in text


def test_http_retry_and_rate_limit_events(events: list[HookContext]) -> None:
    http = AcmeHttpClient(
        retry_config=RetryConfig(max_retries=2, initial_delay=0.01, jitter=False)
    )
    http.set_nonce_url("https://acme.test/new-nonce")
    key = generate_account_key()
    nonce = MagicMock(headers={"Replay-Nonce": "nonce"})
    limited = MagicMock(status_code=429, headers={"Replay-Nonce": "nonce", "Retry-After": "0"})
    limited.json.return_value = {"type": "urn:ietf:params:acme:error:rateLimited", "detail": "x"}
    ok = MagicMock(status_code=200, headers={"Replay-Nonce": "nonce"})

    with (
        patch.object(http._session, "head", return_value=nonce),
        patch.object(http._session, "post", side_effect=[limited, ok]),
    ):
        http.post("https://acme.test/resource", {"a": 1}, key, kid="https://acme.test/acct/1")

    seen = _names(events)
    assert seen.count(HookEvent.REQUEST_STARTED) == 2
    assert HookEvent.REQUEST_COMPLETED in seen
    assert HookEvent.RETRY in seen
    assert HookEvent.RATE_LIMITED in seen
    retry = next(e for e in events if e.event is HookEvent.RETRY)
    assert retry.data["status_code"] == 429

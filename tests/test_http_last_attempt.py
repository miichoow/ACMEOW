"""A retryable response on the last attempt is reported at once, without a final sleep."""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest
from cryptography.hazmat.primitives.asymmetric import ec

import acmeow._internal.http as http_mod
from acmeow import AcmeServerError, RetryConfig
from acmeow._internal.http import AcmeHttpClient


class _Resp:
    def __init__(self, status: int, body: Any = None, headers: dict[str, str] | None = None):
        self.status_code = status
        self._body = body
        self.headers = {"Replay-Nonce": "nonce", **(headers or {})}
        self.text = ""
        self.url = "https://acme.test/x"

    def raise_for_status(self) -> None:
        pass

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("no json")
        return self._body


_UNAVAILABLE = _Resp(
    503,
    {"type": "urn:ietf:params:acme:error:serverInternal", "detail": "down"},
    {"Retry-After": "30"},
)


def _client() -> AcmeHttpClient:
    client = AcmeHttpClient(retry_config=RetryConfig(max_retries=2, initial_delay=10, jitter=False))
    client.set_nonce_url("https://acme.test/nonce")
    return client


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_no_sleep_after_the_last_attempt(method: str) -> None:
    client = _client()
    sleeps: list[float] = []
    with (
        mock.patch.object(client._session, "get", return_value=_UNAVAILABLE) as get,
        mock.patch.object(client._session, "post", return_value=_UNAVAILABLE) as post,
        mock.patch.object(client._session, "head", return_value=_Resp(200)),
        mock.patch.object(http_mod.time, "sleep", side_effect=sleeps.append),
        pytest.raises(AcmeServerError),
    ):
        if method == "GET":
            client.get("https://acme.test/x")
        else:
            client.post("https://acme.test/x", {}, ec.generate_private_key(ec.SECP256R1()), kid="k")

    calls = get.call_count if method == "GET" else post.call_count
    assert calls == 3
    assert sleeps == [30.0, 30.0]

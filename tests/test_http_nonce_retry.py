"""A failed nonce fetch is retried like any other transient failure."""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest
import requests
from cryptography.hazmat.primitives.asymmetric import ec

import acmeow._internal.http as http_mod
from acmeow import AcmeNetworkError, RetryConfig
from acmeow._internal.http import AcmeHttpClient


class _Resp:
    def __init__(self, status: int = 200, nonce: str | None = "fresh") -> None:
        self.status_code = status
        self.headers: dict[str, str] = {"Replay-Nonce": nonce} if nonce else {}
        self.text = ""
        self.url = "https://acme.test/x"

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error")

    def json(self) -> Any:
        return {}


def _client(max_retries: int = 5) -> AcmeHttpClient:
    client = AcmeHttpClient(
        retry_config=RetryConfig(max_retries=max_retries, initial_delay=0.01, jitter=False)
    )
    client.set_nonce_url("https://acme.test/nonce")
    client._nonce = "cached"
    return client


def _post(client: AcmeHttpClient) -> Any:
    key = ec.generate_private_key(ec.SECP256R1())
    return client.post("https://acme.test/order", {}, key, kid="https://acme.test/acct/1")


@pytest.mark.parametrize("failure", ["connection", "http503"])
def test_post_retries_when_the_nonce_fetch_fails(failure: str) -> None:
    client = _client()
    heads = {"n": 0}
    posts = {"n": 0}

    def head(url: str, **kw: Any) -> _Resp:
        heads["n"] += 1
        if heads["n"] < 3:
            if failure == "connection":
                raise requests.ConnectionError("refused")
            return _Resp(503, nonce=None)
        return _Resp()

    def post(url: str, **kw: Any) -> _Resp:
        posts["n"] += 1
        if posts["n"] == 1:
            raise requests.ConnectionError("refused")
        return _Resp(200, "next")

    with (
        mock.patch.object(client._session, "head", head),
        mock.patch.object(client._session, "post", post),
        mock.patch.object(http_mod.time, "sleep"),
    ):
        response = _post(client)

    assert response.status_code == 200
    assert heads["n"] == 3


def test_post_reports_a_nonce_failure_after_all_attempts() -> None:
    client = _client(max_retries=2)
    heads = {"n": 0}

    def head(url: str, **kw: Any) -> _Resp:
        heads["n"] += 1
        raise requests.ConnectionError("refused")

    with (
        mock.patch.object(client._session, "head", head),
        mock.patch.object(http_mod.time, "sleep") as sleep,
        pytest.raises(AcmeNetworkError, match="after 3 attempts"),
    ):
        client._nonce = None
        _post(client)

    assert heads["n"] == 3
    assert sleep.call_count == 2  # no sleep after the last attempt


def test_missing_nonce_url_is_not_retried() -> None:
    client = AcmeHttpClient(retry_config=RetryConfig(max_retries=5, initial_delay=0.01))
    with (
        mock.patch.object(http_mod.time, "sleep") as sleep,
        pytest.raises(AcmeNetworkError, match="Nonce URL not configured"),
    ):
        _post(client)
    sleep.assert_not_called()

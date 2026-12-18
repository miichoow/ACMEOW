"""Error responses whose body is not an RFC 7807 object still raise ACME errors."""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from acmeow import AcmeRateLimitError, AcmeServerError, RetryConfig
from acmeow._internal.http import AcmeHttpClient


class _Resp:
    def __init__(self, status: int, body: Any, text: str = "") -> None:
        self.status_code = status
        self._body = body
        self.headers = {"Replay-Nonce": "nonce"}
        self.text = text
        self.url = "https://acme.test/x"

    def raise_for_status(self) -> None:
        pass

    def json(self) -> Any:
        return self._body


@pytest.mark.parametrize("body", [[], ["x"], "oops", 42, None])
def test_non_object_json_body_raises_server_error(body: Any) -> None:
    with pytest.raises(AcmeServerError) as exc:
        AcmeHttpClient()._handle_error_response(_Resp(400, body, text="raw body"))

    assert exc.value.status_code == 400
    assert exc.value.error_type == "unknown"
    assert exc.value.detail == "raw body"


def test_non_object_json_body_with_429_raises_rate_limit_error() -> None:
    with pytest.raises(AcmeRateLimitError):
        AcmeHttpClient()._handle_error_response(_Resp(429, [], text="slow down"))


def test_non_string_type_and_detail_do_not_crash() -> None:
    with pytest.raises(AcmeServerError) as exc:
        AcmeHttpClient()._handle_error_response(_Resp(400, {"type": 1, "detail": ["x"]}))

    assert exc.value.error_type == "unknown"
    assert exc.value.detail == "No details provided"


def test_post_with_non_object_400_body_raises_server_error() -> None:
    client = AcmeHttpClient(retry_config=RetryConfig(max_retries=1))
    client.set_nonce_url("https://acme.test/nonce")
    with (
        mock.patch.object(client._session, "post", return_value=_Resp(400, [], text="[]")),
        mock.patch.object(client._session, "head", return_value=_Resp(200, {})),
        pytest.raises(AcmeServerError),
    ):
        client.post("https://acme.test/x", {}, ec.generate_private_key(ec.SECP256R1()), kid="k")

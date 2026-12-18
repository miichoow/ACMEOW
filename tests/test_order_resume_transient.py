"""A transient failure while resuming a saved order must not break create_account."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fake_acme import BASE, FakeAcmeServer, NoopHandler, new_client

from acmeow import AcmeNetworkError, AcmeRateLimitError, AcmeServerError, Identifier, KeyType

DOMAIN = "a.example.com"


@pytest.mark.parametrize(
    "error",
    [
        AcmeServerError(503, "urn:ietf:params:acme:error:serverInternal", "down"),
        AcmeRateLimitError("rate limited", 5.0),
        AcmeNetworkError("connection refused"),
    ],
    ids=["5xx", "rate-limit", "network"],
)
def test_saved_order_survives_a_transient_refresh_failure(
    tmp_path: Path, error: Exception
) -> None:
    server = FakeAcmeServer([DOMAIN])
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(DOMAIN)])
    client.complete_challenges(NoopHandler(), verify_dns=False)
    client.finalize_order(KeyType.EC256)  # stops before get_certificate

    original = server.post

    def flaky(url: str, payload: Any, key: Any, jwk: Any = None, kid: Any = None) -> Any:
        if url == f"{BASE}/order/1":
            raise error
        return original(url, payload, key, jwk=jwk, kid=kid)

    server.post = flaky  # type: ignore[method-assign]
    resumed = new_client(server, tmp_path)
    resumed._http.post = flaky  # type: ignore[method-assign]

    account = resumed.create_account()

    assert account.is_valid
    assert resumed.order is None
    assert (tmp_path / "orders" / "current_order.json").exists()
    assert (tmp_path / "orders" / "current_order.key").exists()

    # Once the server answers again the order is resumed and downloadable.
    server.post = original  # type: ignore[method-assign]
    again = new_client(server, tmp_path)
    again.create_account()
    assert again.order is not None
    cert, key = again.get_certificate()
    assert key is not None and cert

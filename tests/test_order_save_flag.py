"""``create_order(save=False)`` must never touch the saved order or its key."""

from __future__ import annotations

import json
from pathlib import Path

from fake_acme import FakeAcmeServer, NoopHandler, key_matches_cert, new_client

from acmeow import AcmeClient, Identifier, KeyType

SAVED = "a.example.com"
OTHER = "b.example.com"


def _saved_order_finalized(tmp_path: Path) -> AcmeClient:
    server = FakeAcmeServer([SAVED])
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(SAVED)])
    client.complete_challenges(NoopHandler(), verify_dns=False)
    client.finalize_order(KeyType.EC256)
    return client


def _switch_server(client: AcmeClient, server: FakeAcmeServer) -> None:
    client._http.post = server.post  # type: ignore[method-assign]
    client._http.post_as_get = server.post_as_get  # type: ignore[method-assign]
    client._http.get = server.get  # type: ignore[method-assign]


def _saved_domains(tmp_path: Path) -> list[str]:
    data = json.loads((tmp_path / "orders" / "current_order.json").read_text())
    return [i["value"] for i in data["identifiers"]]


def test_unsaved_order_leaves_the_saved_order_alone(tmp_path: Path) -> None:
    client = _saved_order_finalized(tmp_path)
    key_before = (tmp_path / "orders" / "current_order.key").read_text()
    _switch_server(client, FakeAcmeServer([OTHER]))

    client.create_order([Identifier.dns(OTHER)], save=False)
    client.complete_challenges(NoopHandler(), verify_dns=False)
    client.finalize_order(KeyType.EC256)
    cert, key = client.get_certificate()

    assert key_matches_cert(cert, key)
    assert _saved_domains(tmp_path) == [SAVED]
    assert (tmp_path / "orders" / "current_order.key").read_text() == key_before


def test_unsaved_order_writes_nothing_when_nothing_was_saved(tmp_path: Path) -> None:
    server = FakeAcmeServer([OTHER])
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(OTHER)], save=False)
    client.complete_challenges(NoopHandler(), verify_dns=False)
    client.finalize_order(KeyType.EC256)
    client.get_certificate()

    assert not (tmp_path / "orders").exists()


def test_saved_order_is_saved_again_after_an_unsaved_one(tmp_path: Path) -> None:
    server = FakeAcmeServer([SAVED])
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(SAVED)], save=False)
    client.create_order([Identifier.dns(SAVED)])
    client.complete_challenges(NoopHandler(), verify_dns=False)

    assert _saved_domains(tmp_path) == [SAVED]

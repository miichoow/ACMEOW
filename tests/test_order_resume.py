"""An order interrupted after finalization must be resumable."""

from __future__ import annotations

import json
from pathlib import Path

from fake_acme import FakeAcmeServer, NoopHandler, key_matches_cert, new_client

from acmeow import Identifier, KeyType

DOMAIN = "a.example.com"


def _finalized_run(tmp_path: Path) -> FakeAcmeServer:
    server = FakeAcmeServer([DOMAIN])
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(DOMAIN)])
    client.complete_challenges(NoopHandler(), verify_dns=False)
    client.finalize_order(KeyType.EC256)  # process stops before get_certificate
    return server


def test_valid_order_is_kept_until_the_certificate_is_downloaded(tmp_path: Path) -> None:
    _finalized_run(tmp_path)
    saved = json.loads((tmp_path / "orders" / "current_order.json").read_text())
    assert saved["status"] == "valid"
    assert saved["certificate_url"]


def test_certificate_can_be_downloaded_after_a_restart(tmp_path: Path) -> None:
    server = _finalized_run(tmp_path)

    resumed = new_client(server, tmp_path)
    resumed.create_account()
    assert resumed.order is not None

    cert, key = resumed.get_certificate()
    assert key_matches_cert(cert, key)


def test_downloaded_order_is_not_resumed_again(tmp_path: Path) -> None:
    server = _finalized_run(tmp_path)
    first = new_client(server, tmp_path)
    first.create_account()
    first.get_certificate()

    second = new_client(server, tmp_path)
    second.create_account()
    assert second.order is None

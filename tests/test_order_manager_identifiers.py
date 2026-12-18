"""OrderManager.save_order records IP addresses as ip identifiers (RFC 8738)."""

from __future__ import annotations

import json
from pathlib import Path

from acmeow import Identifier, OrderManager
from acmeow.enums import OrderStatus


def test_ip_addresses_are_saved_as_ip_identifiers(tmp_path: Path) -> None:
    path = OrderManager(tmp_path).save_order(
        "https://acme.test/order/1",
        OrderStatus.READY,
        ["example.com", "192.0.2.1", "2001:db8::1"],
        "https://acme.test/finalize",
    )

    assert json.loads(path.read_text())["identifiers"] == [
        {"type": "dns", "value": "example.com"},
        {"type": "ip", "value": "192.0.2.1"},
        {"type": "ip", "value": "2001:db8::1"},
    ]


def test_saved_identifiers_load_back_with_their_type(tmp_path: Path) -> None:
    path = OrderManager(tmp_path).save_order(
        "https://acme.test/order/1", OrderStatus.READY, ["192.0.2.1"], "https://acme.test/f"
    )

    loaded = [Identifier.from_dict(i) for i in json.loads(path.read_text())["identifiers"]]

    assert loaded == [Identifier.ip("192.0.2.1")]

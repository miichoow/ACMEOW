"""OrderManager cleanup must not break the client's resume of an undownloaded order."""

from __future__ import annotations

from pathlib import Path

from fake_acme import FakeAcmeServer, NoopHandler, new_client

from acmeow import Identifier, KeyType, OrderManager
from acmeow.enums import OrderStatus

DOMAIN = "a.example.com"


def _finalize_without_download(tmp_path: Path) -> FakeAcmeServer:
    server = FakeAcmeServer([DOMAIN])
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(DOMAIN)])
    client.complete_challenges(NoopHandler(), verify_dns=False)
    client.finalize_order(KeyType.EC256)  # interrupted before get_certificate
    return server


def test_default_cleanup_keeps_a_valid_order_awaiting_download(tmp_path: Path) -> None:
    server = _finalize_without_download(tmp_path)

    deleted = OrderManager(tmp_path).cleanup_orders()

    assert deleted == []
    resumed = new_client(server, tmp_path)
    resumed.create_account()
    assert resumed.order is not None
    _cert, key = resumed.get_certificate()
    assert key is not None


def test_default_cleanup_still_removes_a_valid_order_without_certificate_url(
    tmp_path: Path,
) -> None:
    manager = OrderManager(tmp_path)
    manager.save_order("https://acme.test/order/2", OrderStatus.VALID, [DOMAIN], "f", order_id="old")

    assert [o.path.name for o in manager.cleanup_orders()] == ["old.json"]


def test_removing_the_current_order_removes_its_pending_key(tmp_path: Path) -> None:
    _finalize_without_download(tmp_path)
    orders = tmp_path / "orders"
    assert (orders / "current_order.key").exists()

    OrderManager(tmp_path).cleanup_orders(max_age_days=-1)

    assert not (orders / "current_order.json").exists()
    assert not (orders / "current_order.key").exists()


def test_auto_cleanup_removes_the_pending_key(tmp_path: Path) -> None:
    _finalize_without_download(tmp_path)
    orders = tmp_path / "orders"

    OrderManager(tmp_path).auto_cleanup()

    assert not (orders / "current_order.json").exists()
    assert not (orders / "current_order.key").exists()


def test_cleanup_leaves_keys_of_other_orders_alone(tmp_path: Path) -> None:
    manager = OrderManager(tmp_path)
    manager.save_order("https://acme.test/order/3", OrderStatus.INVALID, [DOMAIN], "f", order_id="x")
    other_key = tmp_path / "orders" / "x.key"
    other_key.write_text("not ours")

    manager.cleanup_orders()

    assert other_key.exists()

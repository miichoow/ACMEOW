"""Order expiry dates in any RFC 3339 form must be understood on every Python."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from acmeow import OrderManager


def _manager_with(tmp_path: Path, expires: str) -> OrderManager:
    orders = tmp_path / "orders"
    orders.mkdir()
    (orders / "o.json").write_text(
        json.dumps({"url": "u", "status": "pending", "identifiers": [], "expires": expires})
    )
    return OrderManager(tmp_path)


@pytest.mark.parametrize(
    "expires",
    [
        "2020-01-01T00:00:00Z",
        "2020-01-01T00:00:00.5Z",
        "2020-01-01T00:00:00.123Z",
        "2020-01-01T00:00:00.123456789Z",
        "2020-01-01T00:00:00+00:00",
        "2020-01-01T00:00:00",
    ],
)
def test_past_expiry_is_parsed_and_the_order_is_cleaned_up(tmp_path: Path, expires: str) -> None:
    manager = _manager_with(tmp_path, expires)
    (info,) = manager.list_orders()
    assert info.expires is not None
    assert info.is_expired
    assert [o.path.name for o in manager.cleanup_orders(status=[])] == ["o.json"]


def test_unparseable_expiry_is_ignored(tmp_path: Path) -> None:
    (info,) = _manager_with(tmp_path, "tomorrow").list_orders()
    assert info.expires is None
    assert not info.is_expired

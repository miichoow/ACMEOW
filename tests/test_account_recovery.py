"""A damaged account file must not lock the client out for good."""

from __future__ import annotations

from pathlib import Path

import pytest
from fake_acme import FakeAcmeServer, new_client

from acmeow.exceptions import AcmeAuthenticationError


def test_corrupt_account_json_is_registered_again_with_the_same_key(tmp_path: Path) -> None:
    server = FakeAcmeServer(["example.com"])
    first = new_client(server, tmp_path)
    first.create_account()
    thumbprint = first.account.thumbprint  # type: ignore[union-attr]
    account_json = next(tmp_path.rglob("account.json"))
    account_json.write_text("{ truncated")

    second = new_client(server, tmp_path)
    account = second.create_account()

    assert account.is_valid
    assert account.thumbprint == thumbprint
    assert '"uri"' in account_json.read_text()  # rewritten


def test_unreadable_key_gives_a_clear_error(tmp_path: Path) -> None:
    server = FakeAcmeServer(["example.com"])
    new_client(server, tmp_path).create_account()
    next(tmp_path.rglob("*.key")).write_text("not a key")

    with pytest.raises(AcmeAuthenticationError, match="cannot be read"):
        new_client(server, tmp_path).create_account()

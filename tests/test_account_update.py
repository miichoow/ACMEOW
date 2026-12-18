"""update_account must keep the stored account in step with the server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fake_acme import FakeAcmeServer, new_client

from acmeow import AcmeConfigurationError


def _account_json(storage: Path) -> dict[str, object]:
    return json.loads(next((storage / "accounts").rglob("account.json")).read_text())


def test_update_account_updates_the_account_object_and_file(tmp_path: Path) -> None:
    server = FakeAcmeServer(["a.example.com"])
    client = new_client(server, tmp_path)
    client.create_account()

    client.update_account("new@example.com")

    assert server.contacts[-1] == ["mailto:new@example.com"]
    assert client.email == "new@example.com"
    assert client.account is not None
    assert client.account.email == "new@example.com"
    assert client.account.contact == "mailto:new@example.com"
    assert _account_json(tmp_path)["email"] == "new@example.com"


def test_invalid_address_changes_nothing(tmp_path: Path) -> None:
    server = FakeAcmeServer(["a.example.com"])
    client = new_client(server, tmp_path)
    client.create_account()

    with pytest.raises(AcmeConfigurationError):
        client.update_account("a@b.com,c@d.com")

    assert client.account is not None
    assert client.account.email == "admin@example.com"
    assert _account_json(tmp_path)["email"] == "admin@example.com"


def test_updated_email_is_read_back_on_the_next_run(tmp_path: Path) -> None:
    server = FakeAcmeServer(["a.example.com"])
    first = new_client(server, tmp_path, "old@example.com")
    first.create_account()
    first.update_account("new@example.com")

    second = new_client(server, tmp_path, "old@example.com")
    second.create_account()

    assert second.email == "new@example.com"
    assert second.account is not None
    assert second.account.email == "new@example.com"


def test_update_account_without_argument_keeps_the_updated_email(tmp_path: Path) -> None:
    server = FakeAcmeServer(["a.example.com"])
    first = new_client(server, tmp_path, "old@example.com")
    first.create_account()
    first.update_account("new@example.com")

    second = new_client(server, tmp_path, "old@example.com")
    second.create_account()
    second.update_account()

    assert server.contacts[-1] == ["mailto:new@example.com"]


def test_new_address_finds_the_existing_account(tmp_path: Path) -> None:
    server = FakeAcmeServer(["a.example.com"])
    first = new_client(server, tmp_path, "old@example.com")
    first.create_account()
    first.update_account("new@example.com")
    assert first.account is not None
    first_thumbprint = first.account.thumbprint

    second = new_client(server, tmp_path, "new@example.com")
    account = second.create_account()

    assert account.thumbprint == first_thumbprint
    assert len(list((tmp_path / "accounts").rglob("account.json"))) == 1

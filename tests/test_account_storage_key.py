"""Accounts are stored per ACME directory, not per host name."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from acmeow.models.account import Account, server_storage_name


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://ca.example/directory", "ca.example_directory"),
        ("https://ca.example/directory/", "ca.example_directory"),
        ("https://ca.example:8443/acme/OV/directory", "ca.example_8443_acme_OV_directory"),
        ("https://ca.example", "ca.example"),
    ],
)
def test_server_storage_name(url: str, expected: str) -> None:
    assert server_storage_name(url) == expected


def _register(tmp_path: Path, url: str, uri: str) -> None:
    account = Account("admin@example.com", tmp_path, url)
    account.create_key()
    account.save(uri, "valid")


def test_directories_on_one_host_do_not_share_an_account(tmp_path: Path) -> None:
    _register(tmp_path, "https://ca.example/acme/OV/directory", "https://ca.example/acct/1")
    other = Account("admin@example.com", tmp_path, "https://ca.example/acme/DV/directory")
    assert not other.is_valid
    assert other.uri is None


def test_servers_on_different_ports_do_not_share_an_account(tmp_path: Path) -> None:
    _register(tmp_path, "https://localhost:14010/dir", "https://localhost:14010/acct/1")
    other = Account("admin@example.com", tmp_path, "https://localhost:14011/dir")
    assert not other.is_valid


def test_trailing_slash_finds_the_same_account(tmp_path: Path) -> None:
    _register(tmp_path, "https://ca.example/directory", "https://ca.example/acct/1")
    again = Account("admin@example.com", tmp_path, "https://ca.example/directory/")
    assert again.is_valid


def test_account_in_the_old_host_only_directory_is_still_found(tmp_path: Path) -> None:
    legacy = tmp_path / "accounts" / "ca.example" / "admin@example.com"
    (legacy / "keys").mkdir(parents=True)
    source = Account("admin@example.com", tmp_path / "src", "https://ca.example/directory")
    source.create_key()
    (legacy / "keys" / "admin@example.com.key").write_bytes(
        source._key_path.read_bytes()
    )
    (legacy / "account.json").write_text(
        json.dumps({"email": "admin@example.com", "uri": "https://ca.example/acct/9", "status": "valid"})
    )
    found = Account("admin@example.com", tmp_path, "https://ca.example/directory")
    assert found.is_valid
    assert found.uri == "https://ca.example/acct/9"


def test_old_directory_of_another_server_is_not_reused(tmp_path: Path) -> None:
    legacy = tmp_path / "accounts" / "localhost" / "admin@example.com"
    (legacy / "keys").mkdir(parents=True)
    source = Account("admin@example.com", tmp_path / "src", "https://localhost/dir")
    source.create_key()
    (legacy / "keys" / "admin@example.com.key").write_bytes(source._key_path.read_bytes())
    (legacy / "account.json").write_text(
        json.dumps({"email": "admin@example.com", "uri": "https://localhost:14010/acct/1", "status": "valid"})
    )
    other = Account("admin@example.com", tmp_path, "https://localhost:14011/dir")
    assert not other.is_valid

"""The directory URL is opaque (RFC 8555 section 7.1.1) and must be fetched as given."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
from fake_acme import DIRECTORY, Resp

from acmeow import AcmeClient
from acmeow._internal.http import AcmeHttpClient


@pytest.mark.parametrize(
    "url", ["https://acme.test/directory", "https://acme.test/directory/"]
)
def test_directory_is_fetched_from_the_configured_url(url: str, tmp_path: Path) -> None:
    fetched: list[str] = []

    def get(self: object, target: str) -> Resp:
        fetched.append(target)
        return Resp(DIRECTORY)

    with (
        mock.patch.object(AcmeHttpClient, "get", get),
        mock.patch.object(AcmeHttpClient, "set_nonce_url", lambda self, u: None),
    ):
        client = AcmeClient(url, None, tmp_path)

    assert fetched == [url]
    assert client.server_url == url

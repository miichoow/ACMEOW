"""A failing directory request reports the server's error."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from fake_acme import BASE, Resp

import acmeow.client as client_mod
from acmeow import AcmeClient, AcmeRateLimitError, AcmeServerError


def _build(tmp_path: Path, response: Resp) -> AcmeClient:
    http = client_mod.AcmeHttpClient
    with mock.patch.object(http, "get", lambda self, url: response):
        return AcmeClient(BASE, "admin@example.com", tmp_path)


def test_directory_error_body_is_reported(tmp_path: Path) -> None:
    body: dict[str, Any] = {
        "type": "urn:ietf:params:acme:error:serverInternal",
        "detail": "directory is down",
    }
    with pytest.raises(AcmeServerError, match="directory is down") as exc:
        _build(tmp_path, Resp(body, 500))
    assert exc.value.status_code == 500


def test_directory_not_found_is_reported(tmp_path: Path) -> None:
    with pytest.raises(AcmeServerError) as exc:
        _build(tmp_path, Resp(None, 404, text="not found"))
    assert exc.value.status_code == 404


def test_directory_rate_limit_is_reported(tmp_path: Path) -> None:
    body = {"type": "urn:ietf:params:acme:error:rateLimited", "detail": "slow down"}
    with pytest.raises(AcmeRateLimitError, match="slow down"):
        _build(tmp_path, Resp(body, 429))

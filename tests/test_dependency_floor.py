"""The declared dependency floor must cover the APIs the code relies on."""

from __future__ import annotations

import re
from pathlib import Path

import cryptography
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "acmeow"


def _floor(text: str) -> tuple[int, ...]:
    match = re.search(r"cryptography>=([0-9.]+)", text)
    assert match, "no cryptography lower bound declared"
    return tuple(int(part) for part in match.group(1).split("."))


@pytest.mark.parametrize("name", ["pyproject.toml", "requirements.txt"])
def test_cryptography_floor_supports_the_used_api_and_ml_dsa(name: str) -> None:
    # not_valid_before_utc / not_valid_after_utc need 42; ML-DSA needs 51.0.1.
    assert _floor((ROOT / name).read_text()) >= (51, 0, 1)


def test_runtime_dependency_matches_the_dev_extra() -> None:
    text = (ROOT / "pyproject.toml").read_text()
    floors = {_floor(m) for m in re.findall(r'"cryptography>=[0-9.]+"', text)}
    assert len(floors) == 1


def test_installed_cryptography_meets_the_floor() -> None:
    installed = tuple(int(p) for p in cryptography.__version__.split(".")[:3])
    assert installed >= (51, 0, 1)


def test_source_uses_only_timezone_aware_validity_properties() -> None:
    # Reading certificate.not_valid_before / not_valid_after is deprecated;
    # the builder methods of the same name (a call) are fine.
    pattern = re.compile(r"\.not_valid_(?:before|after)\b(?!_utc|\()")
    offenders = [
        str(path.relative_to(ROOT))
        for path in SRC.rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []

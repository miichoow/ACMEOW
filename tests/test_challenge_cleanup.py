"""A failing challenge setup must not leave earlier challenges published."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fake_acme import FakeAcmeServer, new_client

from acmeow import Identifier
from acmeow.enums import ChallengeType
from acmeow.handlers.base import ChallengeHandler


class FlakyHandler(ChallengeHandler):
    """Fails to set up one domain and tracks which records stay published."""

    def __init__(self, failing: str, delay: float = 0.0) -> None:
        self.failing = failing
        self.delay = delay
        self.live: set[str] = set()

    def setup(self, domain: str, token: str, key_authorization: str) -> None:
        if domain == self.failing:
            time.sleep(self.delay)
            raise RuntimeError("DNS API down")
        self.live.add(domain)

    def cleanup(self, domain: str, token: str) -> None:
        self.live.discard(domain)


@pytest.mark.parametrize("parallel", [False, True])
def test_records_cleaned_up_when_a_later_setup_fails(tmp_path: Path, parallel: bool) -> None:
    domains = ["a.example.com", "b.example.com"]
    server = FakeAcmeServer(domains)
    client = new_client(server, tmp_path)
    client.create_account()
    client.create_order([Identifier.dns(d) for d in domains])

    handler = FlakyHandler(failing="b.example.com", delay=0.2 if parallel else 0.0)
    with pytest.raises(Exception, match="DNS API down"):
        client.complete_challenges(
            handler, ChallengeType.DNS, verify_dns=False, parallel=parallel
        )

    assert handler.live == set()

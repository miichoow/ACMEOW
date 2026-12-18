"""Route53 keeps every TXT value when challenges share a name and run in parallel."""

from __future__ import annotations

import contextlib
import sys
import threading
import types
from typing import Any

import pytest

from acmeow.dns import DnsProviderHandler

NAME = "_acme-challenge.example.com."


class _FakeRoute53:
    """Route53 stand-in where every read waits so concurrent calls interleave."""

    def __init__(self) -> None:
        self.store: dict[str, list[str]] = {}
        self._lock = threading.Lock()
        self._gate: threading.Barrier | None = None

    def arm(self) -> None:
        """Make the next two reads wait for each other."""
        self._gate = threading.Barrier(2)

    def get_hosted_zone(self, Id: str) -> dict[str, Any]:
        return {"HostedZone": {"Name": "example.com."}}

    def list_resource_record_sets(self, HostedZoneId: str, StartRecordName: str, **_: Any) -> Any:
        with self._lock:
            values = list(self.store.get(StartRecordName, []))
        # Two calls in flight both read before either writes, unless serialized.
        if self._gate is not None:
            with contextlib.suppress(threading.BrokenBarrierError):
                self._gate.wait(timeout=0.5)
        rrsets = (
            [{"Name": StartRecordName, "Type": "TXT", "TTL": 300,
              "ResourceRecords": [{"Value": v} for v in values]}]
            if values
            else []
        )
        return {"ResourceRecordSets": rrsets}

    def change_resource_record_sets(self, HostedZoneId: str, ChangeBatch: Any) -> Any:
        change = ChangeBatch["Changes"][0]
        rrset = change["ResourceRecordSet"]
        with self._lock:
            if change["Action"] == "DELETE":
                self.store.pop(rrset["Name"], None)
            else:
                self.store[rrset["Name"]] = [r["Value"] for r in rrset["ResourceRecords"]]
        return {"ChangeInfo": {"Id": "change"}}


@pytest.fixture
def fake() -> _FakeRoute53:
    return _FakeRoute53()


@pytest.fixture
def handler(fake: _FakeRoute53, monkeypatch: pytest.MonkeyPatch) -> DnsProviderHandler:
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *a, **k: fake))
    from acmeow.dns.route53 import Route53DnsProvider

    return DnsProviderHandler(Route53DnsProvider(hosted_zone_id="Z", wait_for_change=False))


def _run_parallel(fake: _FakeRoute53, target: Any, tokens: tuple[str, ...]) -> None:
    fake.arm()
    threads = [threading.Thread(target=target, args=("example.com", t)) for t in tokens]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def test_parallel_setup_keeps_both_values(fake: _FakeRoute53, handler: DnsProviderHandler) -> None:
    # example.com and *.example.com: two authorizations, one name, two values.
    _run_parallel(fake, lambda d, t: handler.setup(d, t, f"{t}.thumbprint"), ("t1", "t2"))

    assert len(fake.store[NAME]) == 2


def test_parallel_cleanup_removes_both_values(
    fake: _FakeRoute53, handler: DnsProviderHandler
) -> None:
    handler.setup("example.com", "t1", "t1.thumbprint")
    handler.setup("example.com", "t2", "t2.thumbprint")
    assert len(fake.store[NAME]) == 2

    _run_parallel(fake, handler.cleanup, ("t1", "t2"))

    assert NAME not in fake.store

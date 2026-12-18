"""A provider that does not override get_zone_for_domain still gets the parent domain."""

from __future__ import annotations

import pytest

from acmeow.dns.base import DnsProvider, DnsRecord
from acmeow.dns.handler import DnsProviderHandler


class RecordingProvider(DnsProvider):
    def __init__(self) -> None:
        self.domains: list[str] = []

    def create_record(self, domain: str, name: str, value: str, ttl: int = 300) -> DnsRecord:
        self.domains.append(domain)
        return DnsRecord(name, "TXT", value, ttl, id="1")

    def delete_record(self, domain: str, record: DnsRecord) -> None:
        self.domains.append(domain)


@pytest.mark.parametrize(
    ("name", "zone"),
    [
        ("www.sub.example.com", "example.com"),
        ("example.com", "example.com"),
        ("*.example.com", "example.com"),
        ("localhost", "localhost"),
    ],
)
def test_default_zone_is_the_parent_domain(name: str, zone: str) -> None:
    assert RecordingProvider().get_zone_for_domain(name) == zone


def test_handler_gives_the_provider_the_base_domain() -> None:
    provider = RecordingProvider()
    handler = DnsProviderHandler(provider)
    handler.setup("www.sub.example.com", "tok", "tok.thumb")
    handler.cleanup("www.sub.example.com", "tok")
    assert provider.domains == ["example.com", "example.com"]

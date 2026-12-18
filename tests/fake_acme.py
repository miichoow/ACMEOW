"""In-process fake ACME server used by the end-to-end regression tests.

It replaces the HTTP layer of :class:`acmeow.AcmeClient` so that a complete
issuance (account, order, challenge, finalize, download) can run offline.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any
from unittest import mock

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

import acmeow.client as client_mod
from acmeow import AcmeClient
from acmeow._internal.encoding import base64url_decode
from acmeow.exceptions import AcmeServerError
from acmeow.handlers.base import ChallengeHandler

BASE = "https://acme.test"
DIRECTORY = {
    "newNonce": f"{BASE}/nonce",
    "newAccount": f"{BASE}/acct",
    "newOrder": f"{BASE}/order",
    "revokeCert": f"{BASE}/revoke",
    "keyChange": f"{BASE}/kc",
}


class Resp:
    """Minimal ``requests.Response`` stand-in."""

    def __init__(
        self,
        body: dict[str, Any] | None = None,
        status: int = 200,
        headers: dict[str, str] | None = None,
        text: str | None = None,
    ) -> None:
        self._body = body
        self.status_code = status
        self.headers = headers or {}
        self.text = text if text is not None else json.dumps(body)

    def json(self) -> dict[str, Any]:
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeAcmeServer:
    """A fake CA with one dns-01 authorization per domain."""

    def __init__(self, domains: list[str], fail_finalize: bool = False) -> None:
        self.domains = domains
        self.order_status = "pending"
        self.authz_status = {d: "pending" for d in domains}
        self.fail_finalize = fail_finalize
        self.csr: x509.CertificateSigningRequest | None = None
        self.contacts: list[list[str]] = []

    def get(self, url: str) -> Resp:
        return Resp(DIRECTORY)

    def _order_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "status": self.order_status,
            "identifiers": [{"type": "dns", "value": d} for d in self.domains],
            "authorizations": [f"{BASE}/authz/{d}" for d in self.domains],
            "finalize": f"{BASE}/finalize",
        }
        if self.order_status == "valid":
            body["certificate"] = f"{BASE}/cert"
        return body

    def post(
        self,
        url: str,
        payload: Any,
        key: Any,
        jwk: Any = None,
        kid: Any = None,
    ) -> Resp:
        if url == DIRECTORY["newAccount"]:
            return Resp({"status": "valid"}, 201, {"Location": f"{BASE}/acct/1"})
        if url == f"{BASE}/acct/1":
            contact = payload.get("contact", []) if isinstance(payload, dict) else []
            self.contacts.append(contact)
            return Resp({"status": "valid", "contact": contact})
        if url == DIRECTORY["newOrder"]:
            return Resp(self._order_body(), 201, {"Location": f"{BASE}/order/1"})
        if url == f"{BASE}/order/1":
            return Resp(self._order_body())
        if url.startswith(f"{BASE}/authz/"):
            domain = url.rsplit("/", 1)[1]
            return Resp(
                {
                    "status": self.authz_status[domain],
                    "identifier": {"type": "dns", "value": domain},
                    "challenges": [
                        {
                            "type": "dns-01",
                            "status": "pending",
                            "url": f"{BASE}/chall/{domain}",
                            "token": "tok" + domain.replace(".", ""),
                        }
                    ],
                }
            )
        if url.startswith(f"{BASE}/chall/"):
            domain = url.rsplit("/", 1)[1]
            self.authz_status[domain] = "valid"
            if all(s == "valid" for s in self.authz_status.values()):
                self.order_status = "ready"
            return Resp({})
        if url == f"{BASE}/finalize":
            if self.fail_finalize:
                raise AcmeServerError(400, "urn:ietf:params:acme:error:badCSR", "rejected")
            self.csr = x509.load_der_x509_csr(base64url_decode(payload["csr"]))
            self.order_status = "valid"
            return Resp(self._order_body())
        if url == f"{BASE}/cert":
            assert self.csr is not None
            ca_key = ec.generate_private_key(ec.SECP256R1())
            now = dt.datetime.now(dt.timezone.utc)
            cert = (
                x509.CertificateBuilder()
                .subject_name(self.csr.subject)
                .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Fake CA")]))
                .public_key(self.csr.public_key())
                .serial_number(2)
                .not_valid_before(now)
                .not_valid_after(now + dt.timedelta(days=1))
                .sign(ca_key, hashes.SHA256())
            )
            return Resp(None, text=cert.public_bytes(serialization.Encoding.PEM).decode())
        raise AssertionError(f"unexpected POST {url}")

    def post_as_get(self, url: str, key: Any, kid: Any) -> Resp:
        return self.post(url, "", key, kid=kid)


class NoopHandler(ChallengeHandler):
    """Challenge handler that does nothing."""

    def setup(self, domain: str, token: str, key_authorization: str) -> None:
        pass

    def cleanup(self, domain: str, token: str) -> None:
        pass


def new_client(
    server: FakeAcmeServer, storage: Path, email: str = "admin@example.com"
) -> AcmeClient:
    """Build an :class:`AcmeClient` whose HTTP layer is ``server``."""
    http = client_mod.AcmeHttpClient
    with (
        mock.patch.object(http, "get", lambda self, url: server.get(url)),
        mock.patch.object(http, "set_nonce_url", lambda self, url: None),
    ):
        client = AcmeClient(BASE, email, storage)
    client._http.post = server.post  # type: ignore[method-assign]
    client._http.post_as_get = server.post_as_get  # type: ignore[method-assign]
    client._http.get = server.get  # type: ignore[method-assign]
    return client


def key_matches_cert(cert_pem: str, key_pem: str | None) -> bool:
    """Whether ``key_pem`` is the private key of the leaf in ``cert_pem``."""
    if key_pem is None:
        return False
    cert = x509.load_pem_x509_certificate(cert_pem.encode())
    key = serialization.load_pem_private_key(key_pem.encode(), None)

    def spki(public_key: Any) -> bytes:
        return public_key.public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )

    return spki(cert.public_key()) == spki(key.public_key())

Changelog
=========

All notable changes to ACMEOW are documented here.

Version 2.0.0
-------------

Breaking changes
~~~~~~~~~~~~~~~~

- Terms of service are no longer agreed to by default (:rfc:`8555`
  section 7.3). ``create_account()``, ``quick_issue()``, ``issue_batch()`` and
  ``renew_if_needed()`` take ``terms_agreed=False`` by default, and registering
  a new account on a CA that publishes terms (``meta.termsOfService``, for
  example Let's Encrypt) raises ``AcmeConfigurationError`` unless
  ``terms_agreed=True`` is passed. Loading an existing account does not need
  it. The terms URL is available as ``AcmeClient.terms_of_service``.
- ``AcmeClient`` refuses a ``server_url`` that is not ``https``
  (:rfc:`8555` section 6.1).
- ``cryptography>=51.0.1`` is now required (was ``>=41.0.0``).
- DNS-PERSIST-01: ``build_record_value(accounturi=...)`` is now
  ``accountdigest=`` and ``PersistRecordValue.accounturi`` is now
  ``accountdigest`` (draft-ietf-acme-dns-persist-04).

Fixed
~~~~~

- Account contacts with ``hfields`` or several addresses are refused
  (:rfc:`8555` section 7.3).
- ``common_name`` must be one of the order's identifiers (:rfc:`8555` section 7.4).
- ``revoke_certificate()`` converts PEM given as ``bytes`` to DER (:rfc:`8555`
  section 7.6).
- A renewal window whose end equals its start is invalid, and RenewalInfo is
  never fetched for an expired certificate (:rfc:`9773` sections 4.2 and 4.3).
- A ``Retry-After`` longer than the retry ``max_delay`` is no longer cut short:
  the error is raised instead of resending early, and polling follows the
  server's interval up to ten minutes (:rfc:`8555` sections 6.6 and 7.5.1).
- Requests carry a ``User-Agent`` naming acmeow and an ``Accept-Language``
  header, and a non-HTTPS directory URL is refused (:rfc:`8555` section 6.1).
- Internationalized DNS names are sent as A-labels (:rfc:`8555` sections 5 and 7.1.4).
- ``renew_if_needed()``, ``quick_issue()`` and ``issue_batch()`` keep IP
  addresses as ``ip`` identifiers (:rfc:`8738` section 3).
- DNS-PERSIST-01 follows revision 04 of the draft: the challenge field is
  ``issuerDomainNames``, the record carries ``accountdigest`` (see
  ``compute_account_digest()``) instead of ``accounturi``, and challenges with
  more than 10 issuer names are refused (see Breaking changes).

Version 1.3.1
-------------

Fixed
~~~~~

- Challenge types the library does not implement (for example ``dns-account-01``)
  were treated as ``dns-01``, so ``Authorization.get_challenge(ChallengeType.DNS)``
  could return the wrong challenge when the CA listed it first. They are now
  ``ChallengeType.UNKNOWN`` (the server's name is kept in ``Challenge.raw_type``)
  and are never selected for another type.

Version 1.3.0
-------------

Features
~~~~~~~~

- **ACME Renewal Information** (:rfc:`9773`): ``RenewalInfo`` and
  ``compute_cert_id()``. ``renew_if_needed()`` now follows the CA's suggested
  window (``use_ari=True`` by default) and sends ``replaces`` on the new order.
  The CA only accepts ``replaces`` from the account that issued the original
  certificate, so use the same ``storage_path``.
- **ACME profiles**: ``profile`` argument on ``create_order()``,
  ``quick_issue()`` and ``renew_if_needed()``.
- **ML-DSA certificate keys** (FIPS 204): ``KeyType.MLDSA44``, ``MLDSA65`` and
  ``MLDSA87``. Needs ``cryptography>=51.0.1`` (``pip install "acmeow[pqc]"``).
  No public CA issues ML-DSA certificates yet.

Changed
~~~~~~~

- The default certificate key is now ``KeyType.EC384`` (was ``EC256``) in
  ``quick_issue()``, ``issue_batch()``, ``renew_if_needed()`` and
  ``finalize_order()``.
- Docs note that CAs such as Let's Encrypt reject ``KeyType.RSA8192``.

Version 1.2.0
-------------

*Unreleased*

Features
~~~~~~~~

- **DNS-PERSIST-01 challenge** (``draft-ietf-acme-dns-persist``, experimental):
  proves domain control with a long-lived TXT record at
  ``_validation-persist.<domain>`` that stays published and authorizes future
  issuance. Adds ``ChallengeType.DNS_PERSIST``,
  ``AcmeClient.complete_dns_persist_challenges()``, the ``DnsPersistHandler``
  interface with ``CallbackDnsPersistHandler``, ``ManualDnsPersistHandler`` and
  ``DnsProviderPersistHandler`` implementations, and the record helpers
  ``build_record_value()``, ``parse_record_value()``,
  ``validation_domain_name()`` and ``select_issuer_domain_name()``.
  Verified against Let's Encrypt staging, which offers the challenge as of
  July 2026. The draft is not yet an RFC and the record format may still
  change.

  Wildcard handling follows :rfc:`8555` section 7.1.4: the server strips the
  ``*.`` prefix and sets a ``wildcard`` flag, so an order covering both a
  domain and its wildcard produces two authorizations sharing one validation
  name. These are merged into a single record carrying ``policy=wildcard``.

  Let's Encrypt omits the ``accounturi`` field the draft specifies on the
  challenge object; the client falls back to its own account URI.

- **External CSR support**: ``finalize_order()`` now accepts an optional ``csr``
  parameter (PEM or DER encoded) so that users can supply a CSR generated
  outside of ACMEOW. When an external CSR is provided, no private key is
  generated or stored by the library. ``get_certificate()`` returns ``None``
  for the key PEM in this case.

Changes
~~~~~~~

- ``Challenge.token`` is now ``str | None``, since DNS-PERSIST-01 challenges
  carry no token. Parsing a token-based challenge (dns-01, http-01,
  tls-alpn-01) that lacks a token now raises ``AcmeAuthorizationError`` with a
  clear message instead of failing later during key authorization.
- ``Challenge`` gains the ``accounturi`` and ``issuer_domain_names`` fields,
  populated for DNS-PERSIST-01 challenges.

Version 1.0.0
-------------

*Released: 2024*

Initial release with full RFC 8555 support.

Features
~~~~~~~~

- ACME account creation and management
- Account update, key rollover, and deactivation
- Certificate ordering with DNS-01 and HTTP-01 challenges
- Certificate revocation with reason codes
- Pluggable DNS provider system
- Callback-based challenge handlers
- External Account Binding (EAB) support
- Full type annotations
- Thread-safe nonce management

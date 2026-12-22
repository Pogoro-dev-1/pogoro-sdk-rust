# Security

## Reporting a vulnerability

Email **support@pogoro.net** with "security" in the subject. Please do not
open a public issue for a vulnerability. Include the crate version, the
features you build with, and the steps to reproduce. Pogoro's security policy,
including how reports are handled, is at https://pogoro.net/legal/security.

## Scope

This repository is the `pogoro` crate: the client code that runs in your
process. In scope:

- leaking your API key, or sending it anywhere other than the server you set
- following a redirect, or sending data over plain http when you did not allow it
- secrets (the key, a presigned URL's signature) in an `Error`, its `Display`
  or `Debug` output, or a `tracing` event
- the relayed transfer code (relay list check, TLS pin, Noise handshake, framing)
- a job started twice, or cancelled when it should not be
- memory safety: the crate forbids `unsafe` code

The Pogoro service, the hosts that run jobs and the relays are covered by the
policy linked above, not by this repository.

## Keeping your API key safe

- Keep the key on a server or in a CLI sign-in. Pass it as `PGR_API_KEY` or to
  `Client::new` / `Client::builder`, and never commit it.
- `Debug` on `Client`, `AsyncClient` and `ClientBuilder` never shows the key,
  and no `Error` carries it.
- The key goes only to the server URL you set. That URL must be https; plain
  http is allowed only to this machine, or with `allow_insecure(true)` for a
  test server.
- Requests to the coordinator never follow redirects. A 3xx answer fails with
  code `redirect_refused`.
- Presigned storage URLs never receive the key, and must be https (this
  machine or `allow_insecure` aside). A redirect from one is refused too.
  Error messages never include them.
- Use keys with limits (monthly spend, jobs per day, jobs at once, an end
  date) for automation, and the fewest scopes that work.

## Trust model

**The coordinator.** You trust the Pogoro server you sign in to (the
coordinator). It decides where jobs run, and it returns presigned URLs, relay
lists and relay tickets.

**Relayed transfer** (feature `relay`, `Transfer::Relay` or `Transfer::Auto`):

- **Relay list.** The SDK dials only relays named on a signed relay list, and
  checks each relay's TLS key against the SHA-256 pin on that list.
- **Pinning the list key.** The signature adds trust only when you pin the
  key yourself, with `TransferOptions::relay_public_keys` or
  `PGR_RELAY_TICKET_PUBLIC_KEYS`, taken from a source you trust. Without a
  pin, the SDK checks the list with the keys named in the same answer. That
  catches a damaged list, but not a coordinator that lies.
- **Host key.** The job host's key (`peer_key`) comes from the coordinator.
  The Noise `KK` handshake proves that the other end holds that key.
- **What encryption covers.** End-to-end encryption protects your files from
  the relays, which see only ciphertext, sizes and timing. It does not protect
  them from the coordinator, which picks the host and names its key.

**GPU packages:**

- A GPU job's packages are installed by a setup job and saved as two
  artifacts in the job's project (`pgr-pkgs-<hash>-0` and `-1`, the
  hash covering the image, architecture, packages and index URLs). Later GPU
  jobs with the same packages reuse those artifacts by name.
- The setup job's idempotency key is derived from its body
  (`pgr-setup:<sha256>`), so any call of the account with the same packages
  within 24 hours replays the same setup job. The SDK never cancels setup
  jobs.
- Anyone who can write artifacts in that project, whether a person or an API
  key with the `artifacts` scope, can therefore change what later GPU jobs
  unpack and run. Give artifact-write access only to people and code you
  trust with your jobs, or give such jobs a project of their own.
- Before reusing them, the SDK checks only that both artifacts exist and that
  their files were written. The packages are built in the job, not here, so
  the SDK has no digest of its own to compare with the one the API lists.

**Your uploads.** A file sent with `submit_files` or `run_binary` is stored as
an artifact named from its SHA-256, and reused when the same bytes are there
already. When the artifact list gives a digest for it, the SDK reuses it only
if that digest matches the file's; the job also checks each input's size and
SHA-256.

**Dependencies.** CI runs `cargo audit` on a fresh resolve, and Dependabot
proposes updates. TLS is rustls with the webpki root certificates by default,
or the system's TLS with feature `native-tls`.

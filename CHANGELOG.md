# Changelog

## 0.4.3 (unreleased)

### Security

- The `relay` feature now uses x25519-dalek 3 and curve25519-dalek 5.1 or
  later (was x25519-dalek 2 and curve25519-dalek 4), which fixes
  RUSTSEC-2026-0620 at the source; CI's `cargo audit` no longer ignores it.
  curve25519-dalek is a direct dependency of `relay` only to hold that
  floor (x25519-dalek 3 alone allows 5.0). The relay's wire protocol is
  unchanged: tests pin the X25519 public keys, DH outputs and Noise
  handshake and frame bytes recorded on 0.4.2. The MSRV stays 1.88.

### Fixed

- A setup job that is `lost` or `preempted` is waited on, not passed over
  for the next setup key: the coordinator queues those jobs again.
- The resend after `idempotency_key_reused` also tries the body after each
  setup job passed over because it failed, was cancelled or is gone, not
  only one whose packages were deleted. A redelivery whose setup job failed
  now returns its stored job (cancelled by the coordinator, with
  `failure_reason` `dependency_failed`) instead of the error, as the Python
  SDK 0.5.1 does. With the packages stored, the resend looks up each setup
  key (`pgr-setup:<sha256>`, `:2`, `:3`) and sends the body after its job,
  a dead one included, going on only past one that failed, was cancelled or
  is gone (as before), so the lookup makes no more setup jobs than 0.4.2's.
  Every resend is your call's own body with only `after` changed, to a key
  that has a record, so it can only replay or be refused. At most 3 resends
  when the body waits on a setup job; at most 3 setup submits and 4 resends
  when it does not.

## 0.4.2 (2026-12-22)

### Upgrading

- The CPU fallback's key changed from `<key>:cpu` to the submit's own key.
  A message handled on 0.4.1 or earlier whose GPU job fell back to CPUs
  still gets that job when it is delivered again on 0.4.2: the coordinator
  answers a key it has no record of with the job stored under `<key>:cpu`,
  so the redelivery replays the old CPU job and no second one starts. When
  the answer shows a CPU job (a class not starting with `gpu.`, or no class
  and a CPU count), the job returned has `fallback` set and no `setup_job`. (A GPU job with packages still sends
  its setup job first, which is left to run.)
- **The SDK never cancels setup jobs.** A setup job's key comes from its
  package set (`pgr-setup:<sha256>`), so all calls with the same packages
  share one setup job within the idempotency window, and its output (the
  package cache) is reused. A GPU submit that is refused after its setup job
  was sent leaves that setup job running; it may bill for up to about an
  hour of 2-CPU time.
- A redelivery on 0.4.2 of a GPU job with packages that was submitted on
  0.4.1 or earlier answers `idempotency_key_reused` every time, until the
  key's record expires (24 hours): its stored body waits on a setup job sent
  under a random key, which the resend after a reused key cannot find. The
  first such redelivery also makes one setup job per package set, left
  running, even when the packages are installed: the resend has to submit
  the setup job's key to learn its id (the API has no lookup by key). Drain
  such retries before upgrading, or give them new keys.
- Idempotency keys starting with `pgr-setup:` or ending with `:cpu` are now
  refused (code `invalid_request`), before anything is sent or uploaded. The
  SDK sends setup jobs with the first; the coordinator answers a key it has
  no record of with the job stored under `<key>:cpu`, so `a:cpu` and `a`
  could name one job.

### Security

- The coordinator client no longer follows redirects. A 3xx fails with code
  `redirect_refused` and names only the host it pointed to, so the API key
  can't be sent anywhere else.
- Presigned storage URLs must be `https://`. Plain http is allowed only to
  this machine or with `allow_insecure`; otherwise the call fails with code
  `insecure_url`. These URLs still never get the API key, and a redirect from
  one is refused (`redirect_refused`).
- A storage error keeps only the S3 `<Code>` and `<Message>`. An S3 error
  body can also name the access key and the string that was signed. Words
  in them that could be a URL or a signed parameter are taken out, and any
  other body (plain text, HTML) is dropped, keeping only the status: such a
  body can echo the signed URL.
- Keys ending with `:cpu` are refused (see Upgrading). In a `run_many` with
  keys `a:cpu` and `a`, the second item used to get the first item's job
  back as a replay, and its own job never ran.
- `#![forbid(unsafe_code)]`.
- New `SECURITY.md`, which covers reporting, scope and the trust model.
  The README now says plainly what relayed transfer protects against. It
  protects against relays, not the coordinator, which names the host's key.
  The signature on the relay list adds trust only when you pin the relay
  ticket keys yourself.
- The README warns about package reuse. A GPU job's packages are reused by
  artifact name, so anyone who can write artifacts in the project could
  replace them.

### Fixed

- **`"chunks": null`:** the last page of a split job's merged logs has
  `"chunks": null`, which failed to decode. `output()` returned a `decode`
  error and lost the text read so far, and `logs()`, `LogStream` and
  `logs_page` failed at the end. A null list or field now reads as empty:
  `LogPage`'s `chunks`, `next_seq` and `status`, a `LogChunk`'s fields, the
  `jobs` of `list()`, and a `Job`'s `status`, `command`, `image`, `class`
  and numbers. (This was in 0.4.1 too.)
- **`Retry-After`:**
  - The wait is capped at `retry_max`.
  - Negative, NaN, infinite and unparseable values are ignored.
  - A huge value such as `1e20` used to panic in `Duration::from_secs_f64`.
    It now waits `retry_max`.
- **Polling during `invoke`, `follow` and `run_many`:**
  - A failed job read used to cancel the job. That covered connection
    errors, 429 and 5xx past the request's own retries, which happen during
    a deploy, for example.
  - Such a read is now retried with backoff until the wait's timeout. Only
    `wait_timeout` (and the cost limit, as before) cancels.
  - 401, 403 and 404 return at once and leave the job running.
  - An empty or garbled status answer is waited out the same way.
  - `run_many` also retries a submit that fails this way, with the same key,
    for up to its `timeout`. So one passing error no longer fails the batch
    or cancels its other jobs.
  - An item that fails for good (400, 403, 404, its own timeout) stops new
    submits, but no longer cancels the other items' running jobs; only
    `max_cost_usd` does.
- **Timeouts:** values too large for the clock (`Duration::MAX`) no longer
  overflow or panic. Such a wait has no deadline, and client settings are
  capped at a year.
- **Setup jobs** (the same design in all three SDKs):
  - The SDK never cancels a setup job, on any path: a refusal, an error, an
    abort, a timeout, a batch stop, a cost limit or a CPU fallback. Each
    rule for when cancelling one was safe turned out to have a case that
    cancelled a setup job a stored GPU job still waited on, so that job
    could never run.
  - A setup job's key is `pgr-setup:` and the SHA-256 (lowercase hex) of its
    body in canonical JSON (keys sorted, no whitespace, UTF-8), which are
    the bytes sent. Calls, batch items, retries, redeliveries and processes
    with the same packages replay one setup job. They used to get a random
    key.
  - A replayed or remembered setup job is read: one that failed, was
    cancelled or is gone, or that succeeded but whose packages are no longer
    stored (deleted since), moves to `pgr-setup:<sha256>:2`, then `:3`; past
    that the submit fails with `setup_failed`, naming the last one. A status
    or package read that can't be done is returned as the error, never taken
    for a dead setup job.
  - Calls on one client share one lookup of a setup job. When it fails, the
    calls waiting on it get its error; a later call looks up again. A call
    waits on another's lookup long enough to cover the setup submits'
    retries with the client's `timeout`, `max_retries` and `retry_max` (15
    minutes with the defaults; it was a fixed two minutes, now the least),
    then sends its own.
  - A retry with your own key after the setup job has finished sends a body
    without `after`. When that answers `idempotency_key_reused`, the client
    sends the setup job's key again to learn its id (the API has no lookup
    by key) and sends the body that waits on it, which replays the stored
    job. If no setup job existed, that request makes one, which is left
    running, and the first error is returned.
  - The other way round: a retry that waits on a setup job, of a job stored
    when the packages were installed (they were deleted since), answers
    `idempotency_key_reused`; the body without `after` is sent, which
    replays the stored job. If that is refused too, the body is sent after
    each setup job the lookup passed over because it succeeded but its
    packages were deleted: a job stored waiting on it, whose result is kept.
    A key with a record only replays or is refused,
    so neither resend makes a job under your key, and each is built from the
    call's own spec: another job under a used key gets
    `idempotency_key_reused`, never the first job. One rare chain is not
    recovered: the packages were deleted, the setup job moved to `:2`, a job
    was stored waiting on that one, and it is delivered again, to another
    client or process, after `:2` finished. That redelivery answers
    `idempotency_key_reused` (the client that sent it remembers `:2`).
- **Stored packages and files:** whether an artifact's file was written
  (the packages of a GPU job, a `submit_files` input, a `run_binary`
  program) is read from storage. Only a clear answer counts as not stored: a
  404 for its URL or from storage, or a 403 whose S3 code is `NoSuchKey`; 416
  is an empty file, which is stored. A read that fails for a passing reason
  (no answer, 429, a 5xx, the artifact URL's 500 included) is tried again
  with a fresh URL, then returned as
  the error, as is any other answer. It used to count as not stored, so a
  redelivery could wait on a setup job its stored body did not name and get
  `idempotency_key_reused`, and a file was uploaded again. A storage error
  carries the S3 code in `details.storage_code`.
- **Submits:** a 2xx that names no job (empty, `null`, not an object, no
  `id`) is a `decode` error, sent again with the same key.
- **Waits:** each job and log read of a wait is cut short at the wait's
  deadline. A log page that brings nothing past `after_seq` ends the log
  read, so `follow` cannot loop on a server that ignores it. A cancel is
  retried like a keyed submit.
- **`run_many`:** a job answered with `Idempotent-Replayed` (made by an
  earlier delivery) is never cancelled, not by the item's `timeout` nor by
  a cost limit. Past `max_cost_usd` the running jobs are cancelled and
  `budget_exceeded` is returned, even when an item's error had already
  stopped the batch. The wait for a free slot (`concurrent_jobs`) ends with the
  item's `timeout`.
- **The CPU fallback** is sent with the submit's own key. A refused submit
  stores nothing, so the key is free.
  - A GPU submit that answers `idempotency_key_reused` now tries the CPU
    body with the key. That replays the CPU job an earlier try made.
  - If the CPU body is refused as reused too, the first error is returned.
- **Presigned transfers:**
  - They used the API client's 30 s total timeout, so a large artifact could
    not be moved at all.
  - They now go through their own HTTP client. Downloads have an idle
    timeout, `ClientBuilder::transfer_timeout` (default 60 s), and no total
    limit (on the blocking client too, where a request's own timeout would
    have bounded the whole download). An upload, which shows no progress until it is answered, may take
    that long plus one second per 64 KiB, and at least 600 s.
  - Bodies are no longer copied for each try or each part.
- **`AsyncClient`** now reads and hashes files (`submit_files`, relayed
  sends) on tokio's blocking pool instead of on the runtime's threads.
- **Relayed sends:**
  - A stream is dropped after 60 s with nothing moving either way. It used
    to be 120 s.
  - A whole send is given up after `ClientBuilder::relay_timeout` (default
    6 hours), waiting for a host included, with code `relay_timeout`. Before,
    a send polled for as long as the job stayed queued.
- **Stored inputs:** when the artifact list gives a stored input's digest
  (`submit_files`, `run_binary`), the digest must match before the file is
  reused.

### Added

- `download_artifact_to(id, path)` on both clients. It streams the file to
  disk through a new temporary file, renamed when complete, so a link at
  `path` is replaced and never followed. It checks the file against the
  artifact's record:
  - It stops past the recorded size.
  - It keeps the file only if the size and SHA-256 match.
  - It refuses an artifact with neither recorded.

  Nothing is left behind on failure, nor when an async call is dropped. The
  temporary file is made before the download, so a path that can't be
  written fails at once. Local file errors have code `io`; a body that ends
  before its `Content-Length` is a `connection` error.
- `ClientBuilder::transfer_timeout`, `ClientBuilder::relay_timeout` and
  `ClientBuilder::print_estimates(false)`, which stops auto estimates from
  being printed to stderr.
- The README's examples compile as doctests.
- `CONTRIBUTING.md`, CI (tests on Linux and macOS for each feature set,
  clippy, docs, MSRV, cargo-audit) and Dependabot.
- docs.rs builds with all features.

### Changed

- `rust-version` is now 1.88. That is what a fresh build needs (`icu_*` 2.x,
  through `url`). The old 1.70 only held with old dependency pins.
- The `async` feature turns on tokio's `rt` and `io-util`.
- `fallback_idempotency_key` is deprecated, because the CPU fallback no
  longer uses it.
- The README now documents that `InvokeOptions::timeout` (600 s) is the
  whole wait and does not follow the job's `timeout_s`.
- The blocking client's `timeout` now bounds a whole coordinator request,
  body included, as the async client's does. It used to bound each wait.

### Deferred to 0.5

- Making that default follow `timeout_s` changes behaviour, so it waits for
  0.5.
- The following break the API, so they wait for 0.5 too:
  - `#[non_exhaustive]` on the public structs and enums.
  - Typed error codes and an `Error::is_retryable`.
  - Typed answers in place of `serde_json::Value`.
  - Removing `fallback_idempotency_key`.
- A rustls feature with the platform's root certificates.
- GPU refusals are recognised by their message. That needs a stable error
  code from the server first.

## 0.4.1 (2026-12-20)

- Public source release; docs reworded; LICENSE file (Apache-2.0).

## 0.4.0 (2026-12-20)

- First release on crates.io.

- Relayed transfer of job inputs: new
  `Client::submit_files` / `AsyncClient::submit_files(spec, files, opts)`
  with `Upload` and `TransferOptions`. `Transfer::Store` (the default) uploads
  each file as an artifact (`upload-<name>-<16 hex>`) and names it with its
  size and SHA-256, as `pgr run --upload` does. New optional feature `relay`
  (adds `rustls`, `ring`, `x25519-dalek`; the default build is unchanged)
  enables `Transfer::Relay` and `Transfer::Auto`, like `pgr run --transfer
  relay|auto`: the signed relay list (`GET /v1/relays`, ed25519 with the
  relay-list domain separation) is verified, only listed relay names are dialed
  (never an IP literal), TLS 1.3 to the relay with its SPKI SHA-256 pinned,
  the wire hello, Noise `KK_25519_AESGCM_SHA256` with key confirmation
  against a fresh per-job X25519 key (`relay_client_key`), and xfer sender
  framing (4 MiB chunks, offsets, acknowledgements, resume on a new ticket).
  Every fallback is reported to `POST /v1/jobs/{id}/transfer`.
  `InputsMode::Durable` (default) also uploads a store copy;
  `InputsMode::Direct` does not. `Auto` uses the store when the server
  answers 404, the list does not verify, no relay answers, or the job names
  stored inputs; `Relay` errors with `relay_unavailable` instead. QUIC is not
  used; job outputs still come through the store. New constant
  `FAILURE_INPUTS_UNAVAILABLE`. Code: `src/transfer.rs`, `src/relay/`.

- Input manifest: `run_binary`'s input for the
  uploaded program carries `size` and `sha256` (64 lower-case hex characters
  of the uploaded bytes), so the host checks them before the job runs. Both
  are left out for a path the coordinator's rules would refuse (not relative
  or `/work/...`, a `.` or `..` segment, a doubled or trailing slash, a
  backslash, a control character, over 1000 bytes). New constants
  `FAILURE_INPUT_DIGEST_MISMATCH` (`input_digest_mismatch`) and
  `FAILURE_EGRESS_GATEWAY_PREFIX` (`egress_gateway_unavailable:`) for
  `Job::failure_reason`.
- Uploads in parts: when the artifact create answer
  advertises `multipart_above_bytes` and the data is larger,
  `upload_artifact` uploads through `POST /v1/artifacts/{id}/multipart`
  (start, part URLs signed in batches of at most 100 and again after 10
  minutes, one PUT per part with exactly the returned headers, a failed part
  PUT retried twice with fresh URLs, complete with every part's checksum and
  ETag, abort on any failure). A file at or below the threshold, or with no
  threshold advertised, is the single PUT as before. Code: `src/upload.rs`,
  `Core::upload_parts` in `src/shared.rs`; tests `tests/uploads.rs`.

- Pogoro has no organizations, only single-owner accounts: doc comments say "your account" instead of "the org", the
  `org:admin` scope is called `account:admin`, and `default_project_id`'s
  `no_project` error says your account should have a default project. No
  method or type changes; whoami's `org` and `org_id` wire fields are
  unchanged.

- Splitting is Pogoro's decision, never the caller's:
  `JobSpec::build` (and so every submit) sends `splittable` on its own for a
  CPU job whose command or `.source(..)` names `PGR_PART_INDEX` or
  `PGR_PART_COUNT`, with no part size or count, and Pogoro splits it only when
  no single machine can run it whole. `JobSpec::parts` and
  `JobSpec::min_part_ram_mb` are deprecated no-ops, a split field set with
  `.field(..)` is dropped, and `parts` no longer refuses a GPU job. New
  `reads_parts` and `mark_parts`; `split_fields` is deprecated.

- Async client: feature `async` adds `pogoro::AsyncClient` (tokio and
  reqwest's async client) with the blocking client's calls as `async fn`s:
  `run`, `submit`, `submit_with`, `submit_body`, `plan`, `job_size`, `invoke`,
  `invoke_json`, `follow`, `get`, `list`, `wait`, `wait_with`, `cancel`,
  `run_many` and `run_many_settled` (`parallel` jobs at once, followed
  concurrently in the calling task), `run_binary`, `logs` and `part_logs` (a
  `LogStream`, which is a `futures_core::Stream`, with `next_chunk`), the key,
  account and artifact calls. Build it with `AsyncClient::new`, `from_env`,
  or `builder(..)` / `env_builder()` and `ClientBuilder::build_async`. Its
  futures are `Send`. Both clients now share one implementation (request
  building, retries, idempotency keys, GPU fallback, CUDA library refusals,
  setup jobs, waits, logs and batches), written once as async code: the
  blocking client runs it on the calling thread with no async runtime.
  `blocking` is a feature too, on by default; `--no-default-features
  --features async` builds without it.
- Run a Rust program on Linux: `Client::run_binary(path, args, &spec)`
  checks that the file is a 64-bit x86_64 or aarch64 Linux executable
  (`pogoro::check_linux_binary`; macOS and Windows programs, scripts and
  32-bit builds are refused before anything is sent), uploads it as an input
  file once (artifact `pgr-bin-<hash>`, reused for the same bytes, at most
  256 MiB), and submits `spec` running it with `args`, `arch` set to match
  (`ubuntu` unless the spec names an image or runtime). `JobSpec::default()`
  is a spec with no command, for this. `pogoro::build_linux(dir, bin)` and
  `build_linux_for(dir, bin, Arch::Arm64)` build a static musl release
  binary with plain cargo (Linux, same processor), cargo-zigbuild, cross, or
  cargo when the target is installed, else fail with `build_tool_missing`
  saying what to install. Module `pogoro::linux`, enum `Arch`.
- Typed results: `invoke_json::<T>()` on both clients and
  `Invocation::json::<T>()` read a job's JSON output (the whole output, else
  its last non-empty line; code `decode` otherwise). `Job`, `JobPart`,
  `Invocation`, `LogChunk`, `LogPage`, `Artifact`, `JobSizeInfo`, `GpuClass`,
  `AutoPlan`, `Estimate`, `Spend` and `KeyLimits` derive `Serialize` and
  `Deserialize`.
- Feature `tracing`: spans `pogoro.submit`, `pogoro.wait` and
  `pogoro.follow`, and events for retries, GPU fallbacks, setup jobs,
  program uploads, cost-limit cancels and job ends, under target `pogoro`;
  never the API key, a command, environment values or a presigned URL.
- TLS features: `rustls` (default) and `native-tls` (used when on).
- `Client` is `Send + Sync + Clone` with a cheap clone (one `Arc`), checked
  by `tests/traits.rs`; `ClientBuilder` is `Clone` and `Debug` (never the
  key). The minimum Rust version, 1.70, is checked with an MSRV-resolved
  lockfile (older `serde` 1.0.210 and `serde_json` 1.0.128 there).
- Breaking: `LogSink` and `EstimateHook` (the `on_log` and `on_estimate`
  callbacks of `InvokeOptions` and `submit_with`) must be `Send`, like the
  `run_many` callbacks already were, so one options type serves both
  clients: capture a `Mutex` instead of a `RefCell`.
- Errors from presigned storage URLs no longer include the URL.
- Retry-safe submits: every POST /v1/jobs sends an `Idempotency-Key` header (a
  random 32-character key per submit, the same on all its retries), so submits
  are now retried on connection errors and 500/502/503/504 as well as 429,
  without starting a job twice. `JobSpec::idempotency_key` sends your own key
  (1 to 128 of `A-Z a-z 0-9 _ . : -`, checked before sending);
  `Job::replayed` says the coordinator answered with a job it already had
  (`Idempotent-Replayed: true`); 422 `idempotency_key_reused` is
  `Error::idempotency_key_reused()`. The CPU job sent after a refused GPU
  submit uses the key plus `:cpu`. `run_many` gives each spec its own key and
  keeps it while waiting out a key limit (the same key on two specs is
  refused). New `Client::submit_body(body, key)` sends a prepared body; the
  raw `run(image, command, options)` carries a key too. 429
  `key_limit_reached` and `quota_exceeded` are still never retried.
- Split jobs: `JobSpec::parts(n)` sends `splittable`, `max_parts` and
  `min_part_ram_mb` (`ram_mb / n` rounded down to 64 MB, at least 128, ram
  2048 when unset; or `min_part_ram_mb(..)`); CPU jobs only (a GPU,
  `gpu_enabled(true)` or a class is refused, the client's GPU mode is
  ignored). `pogoro::part()` and `pogoro::my_share(&items)` (module
  `pogoro::parts`) split the work inside the job. `Job` gains `splittable`,
  `max_parts`, `min_part_ram_mb`, `split_note` and `parts` (`JobPart`);
  `Client::part_logs` reads one part's logs.
- CUDA libraries: `pogoro::cuda_libs` holds the table (`src/cuda_libs.json`,
  a copy of the Python SDK's) of CUDA-native libraries, how each runs without
  a GPU and its CUDA 12 package. `cuda_libs::detect(command, &sources,
  &packages)` and `detect_files` find them; the client uses it on the command,
  packages and `source(..)` files (now used without `.auto()` too).
- A job that would run on CPUs (`emulate_gpu`, or `gpu_enabled` with no GPU or
  a refused GPU) with a library that needs a real GPU fails before submit with
  code `gpu_required`, naming the library.
- GPU jobs can have packages: the client installs them in a setup job on the
  same image (network limited to the registries), and the GPU job waits for it
  (`after`) and unpacks them (`pogoro::gpu_setup`, pinned by
  `tests/shared/gpu_setup.json`). CPU-only spellings become CUDA 12 builds, and
  libraries the code imports but the runtime lacks are added. The result is
  reused by hash of image, architecture and packages. `Job::setup_job` names
  the setup job; it is cancelled when the GPU job is refused; `invoke` and
  `run_many` show its output first when it failed. A GPU job with packages and
  no runtime or image uses the `pytorch` runtime. `gpu_enabled(true)` now
  tries a GPU for jobs with packages too.
- Auto picks a GPU class for code using a library from the table that only
  runs with CUDA (new cases in `tests/shared/auto_cases.json`).
- The CUDA fallback is shim version 2 (CPU stand-ins for CuPy, Numba CUDA,
  Triton, ONNX Runtime, DALI, xFormers, FlashAttention, Faiss, NVML and
  `nvidia-smi`), copied from pogoro-sdk-python.

## Before 0.4.0

Versions 0.1 to 0.3 were never released. 0.4.0, the first release, has
everything they built: the blocking client, auto job size, runtimes and
packages, GPU mode with the CUDA fallback, parallel jobs and API key limits.

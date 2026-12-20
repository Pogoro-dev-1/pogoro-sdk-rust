# Changelog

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

## 0.3.0 (unreleased)

- GPU mode: `JobSpec::gpu_enabled(true)`, or for every job from a client
  `ClientBuilder::gpu_enabled(true)` (default from `PGR_GPU_ENABLED`; read it
  with `Client::gpu_enabled()`), runs a job on a GPU when one fits and
  otherwise on CPUs with its GPU code still working (no GPU price, packages to
  install, or a GPU submit refused for a GPU reason). `Job::fallback` says
  why. A spec's own setting wins, so `gpu_enabled(false)` turns it off for one
  job; with `gpu(..)` it is a plain GPU job. `JobSpec::emulate_gpu(true)`
  always uses CPUs (an error with a GPU named). `gpu(..)` is unchanged.
- The CPU side is the CUDA fallback (the Python SDK's `pogoro.accel`, which the
  job writes and loads as `sitecustomize.py`): `.cuda()`, CUDA autocast and
  `torch.cuda` work on the CPU. A fallback job gets 4 CPUs and 8 GiB unless
  sized. With `.auto()`, CUDA code that gets no GPU falls back too (reason
  `cuda_fallback`). `accel_env()` is the job environment that turns it on.
- New runtime `pytorch-cpu`: the `pytorch` image on CPUs.
- Parallel jobs: `Client::run_many` and `Client::run_many_settled` with
  `RunManyOptions` (`parallel`, default 4; a total `max_cost_usd` that stops
  the rest and cancels the running ones; `job_max_cost_usd`, `timeout`,
  `max_output_bytes`, `on_done`, `on_estimate`), on std threads, results in
  order, waiting out an API key's limit of jobs at once.
- API key limits: `Error::key_limit()` for 429 `key_limit_reached` (the limit
  name from `error.limit` or `details.limit`); 429 `key_limit_reached` and
  `quota_exceeded` are no longer retried. `key_usage`, `list_keys`,
  `create_key` (scopes default to `DEFAULT_KEY_SCOPES`: jobs:read, jobs:write,
  artifacts, secrets), `update_key`, `delete_key` with `KeyLimits`.
- The CUDA fallback is pinned in `src/accel_shim.b64` and `accel_shim.json`,
  copied from pogoro-sdk-python; a test checks them.

## 0.2.0 (unreleased)

- Auto job size: `JobSpec::auto()` picks the runtime, `cpu`, `ram_mb` and, for
  CUDA code, a GPU class from the command, packages, `source(...)` and
  `data_bytes(...)`, filling only what the spec left unset. The pick and its
  price, from the public `GET /v1/job-size`, are shown before anything is sent:
  printed to stderr by default, or handed to `InvokeOptions::on_estimate` /
  `Client::submit_with`, which can return false to send nothing.
  `Client::plan` shows the pick without sending. Same rules as the desktop app
  and the Python and Node SDKs (`tests/shared/auto_cases.json`).
- The crate and library are now `pogoro`. The old crate name, environment
  prefix and settings folder are gone, matching the hard cut in the Pogoro
  server and CLI.
- `Client::from_env()` finds the server and key from `PGR_SERVER` and
  `PGR_API_KEY` (or `PGR_TOKEN`), then the CLI's saved
  sign-in (`~/.pogoro/config.json`) for its own server. Plain `http://` is refused except to loopback
  (`allow_insecure`).
- `JobSpec` and runtimes instead of images: `ubuntu` (default), `python`,
  `python-3.12`, `python-3.13`, `datascience`, `node`, `cuda`, `pytorch`.
  Packages install from PyPI or npm with registry-only network; `Gpu` picks a
  GPU class and a CUDA runtime. No more `alpine:3` in examples.
- `submit`, `invoke` and `follow`: run, read logs, wait and return output and
  cost, cancelling on timeout or `max_cost_usd`. `wait_with` adds a cost limit
  and a per-poll callback to `wait`.
- Costs: `Job::cost_micros`, `cost_usd`, `format_usd`, `spend`, `billing`;
  `whoami` checks a key. The client sends a `pogoro-rust/<version>` User-Agent.
- `Job::cost_micros` (and so `Invocation::cost_usd` and `spend`) reads the running
  cost for finished jobs too. It used to read `estimated_cost_micros`, which is the
  job's maximum cost until the host reports usage (after the job is already
  finished) and stays the maximum for a job cancelled before it ran, so a short
  `invoke` reported its timeout's full price.
- The contract fixtures now live in `tests/fixtures`. Code formatted with `cargo fmt`.

## 0.1.0 (unreleased)

- Blocking client for jobs (run, get, cancel, list, wait), paged logs and
  artifacts (find, upload via presigned PUT, download), with the Python SDK's
  retry policy. Tests replay the shared contract fixtures.

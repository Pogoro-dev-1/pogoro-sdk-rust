# pogoro (Rust)

The Rust SDK for Pogoro. Run a command on a remote CPU or GPU with one call:
no image to pick, no container to build, no polling loop to write. Blocking by
default, with an async client behind a feature; built on `reqwest` (rustls, no
OpenSSL) and `serde`. It is published to crates.io as
[`pogoro`](https://crates.io/crates/pogoro); the API docs are on
[docs.rs](https://docs.rs/pogoro).

The *coordinator* is the Pogoro server this client talks to
(`https://pogoro.net` unless you point it elsewhere): it takes your jobs,
picks the hosts that run them, and keeps their logs, costs and artifacts.

## Install

```toml
[dependencies]
pogoro = "0.4"
```

### Features

| feature      | default | what it adds |
|--------------|---------|--------------|
| `blocking`   | yes     | `Client`, the blocking client |
| `rustls`     | yes     | TLS from rustls (no OpenSSL) |
| `async`      |         | `AsyncClient`, the same calls as `async fn`s on tokio |
| `native-tls` |         | TLS from the system (OpenSSL on Linux); used instead of rustls when both are on |
| `tracing`    |         | spans and events through the `tracing` crate |
| `relay`      |         | relayed transfer of job inputs (`Transfer::Relay` / `Auto`); adds `rustls`, `ring`, `x25519-dalek` and `curve25519-dalek` (held at 5.1 or later for RUSTSEC-2026-0620) |

```toml
# Async only, with rustls:
pogoro = { version = "0.4", default-features = false, features = ["async", "rustls"] }
```

Both clients share one implementation, so they send the same requests and
follow the same rules (retries, idempotency keys, GPU fallback, setup jobs).
With neither TLS feature only plain `http://` works (a test server on this
machine). It needs Rust 1.88 or newer (`rust-version` in `Cargo.toml`): the
newest releases of its dependencies (`icu_*` 2.x, through `url`) need it, and
CI builds with exactly that version.

## Sign in

Create an API key on your account page (`https://pogoro.net/account`) and set it:

```sh
export PGR_API_KEY=<your API key>
```

`Client::from_env()` then works. It looks, in order, at:

- **Server:** `PGR_SERVER`, the server of your CLI sign-in, then
  `https://pogoro.net`.
- **Key:** `PGR_API_KEY`, `PGR_TOKEN`, then the key the CLI saved at sign-in,
  but only for the server that sign-in belongs to.

`Client::new(url, token)` and `Client::builder(url, token)` take them
directly. `Client` is `Send + Sync` and cheap to clone (clones share one
connection pool). Plain `http://` is refused except to this machine, because the key
goes with every request (`.allow_insecure(true)` on the builder for a test
server). For the same reason the client never follows a redirect: a 3xx fails
with code `redirect_refused`, naming where it pointed, so point the client at
the final URL. The client's `Debug` output never shows the key, and neither
does an `Error`. `c.whoami()` checks it.

## Run a command

```rust,no_run
use pogoro::{Client, InvokeOptions, JobSpec};

let c = Client::from_env()?;
let r = c.invoke(&JobSpec::shell("echo $((6 * 7))"), InvokeOptions::default())?;
println!("{}", r.output);          // 42
println!("{:?}", r.exit_code());   // Some(0)
println!("{}", pogoro::format_usd(r.cost_micros()));
let r = r.error_for_status()?;     // an error unless the job succeeded
# Ok::<(), pogoro::Error>(())
```

`invoke` submits the job, reads its logs as they come, waits and returns an
`Invocation`. `submit` submits and returns the `Job` at once.
`JobSpec::shell(line)` runs one line with `sh -c`; `JobSpec::new(argv)` runs
the arguments as they are. The builder sets the rest: `.cpu(2)`,
`.ram_mb(4096)`, `.env("K", "V")`, `.secret("NAME")`, `.timeout_s(600)`,
`.job_class("cpu.m")`, or `.field(name, value)` for any other field.

## Runtimes

Pick a runtime instead of an image. Every runtime is a pinned public image.

| runtime       | image                                            | notes |
|---------------|--------------------------------------------------|-------|
| `ubuntu`      | `ubuntu:24.04`                                   | the default |
| `python`      | `python:3.13-slim`                               | |
| `python-3.12` | `python:3.12-slim`                               | |
| `python-3.13` | `python:3.13-slim`                               | |
| `datascience` | `python:3.13-slim`                               | installs NumPy, pandas, SciPy, scikit-learn, Matplotlib at start |
| `node`        | `node:22-slim`                                   | |
| `cuda`        | `nvidia/cuda:12.6.3-runtime-ubuntu24.04`         | GPU (`gpu.s`); the default with `.gpu(..)` |
| `pytorch`     | `pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime` | GPU (`gpu.s`); torch and NumPy included |
| `pytorch-cpu` | `pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime` | the same image on CPUs; used when GPU code runs on CPUs |

```rust
use pogoro::{Gpu, JobSpec};

JobSpec::shell("nvidia-smi").gpu(Gpu::Small);                       // cuda, gpu.s
JobSpec::new(["python", "train.py"]).runtime("pytorch").gpu(Gpu::Medium);
JobSpec::shell("python fit.py").runtime("python").packages(["numpy", "scipy>=1.13"]);
JobSpec::shell("node app.js").runtime("node").packages(["lodash@4"]);
JobSpec::shell("my-tool --x").image("ghcr.io/me/tool:1.2");          // your own image
```

- **Packages** are installed from PyPI (or npm) when the job starts. The job
  then gets network access to that registry only, plus any `.egress_allow`
  hosts. Each entry is one package with an optional version; anything
  starting with `-` is refused. With your own image, add `.installer("pip")`
  or `"npm"`.
- **GPU jobs** run with no network at all, so the client installs their
  packages first, in a short setup job on CPUs that the GPU job waits for
  (`job.setup_job`); the next GPU job with the same packages and image skips
  it. A GPU job with packages and no runtime or image uses the `pytorch`
  runtime (the `cuda` one has no Python). Packages for a GPU job may take up
  to 512 MiB packed; past that, build an image with them. A GPU job takes its
  size from its class, so `.cpu` and `.ram_mb` are refused with it.
- The coordinator checks every image for known critical vulnerabilities and
  refuses one that fails; the error says why.
- `spec.build()` shows what would be sent, without sending it (it refuses
  packages on a GPU: only the client adds the setup job).

## Auto size

Let Pogoro pick the runtime, CPUs, memory and, for CUDA code, a GPU from the
job itself. The pick and its price are shown before anything is sent:

```rust,no_run
use pogoro::{Client, InvokeOptions, JobSpec};
let c = Client::from_env()?;
let spec = JobSpec::shell("python train.py")
    .auto()
    .source("train.py", std::fs::read_to_string("train.py").unwrap());
let r = c.invoke(&spec, InvokeOptions {
    on_estimate: Some(Box::new(|plan| { println!("{}", plan.describe()); true })),
    ..Default::default()
})?;
# Ok::<(), pogoro::Error>(())
```

- Auto reads the command, packages, `source(path, text)` (only scanned, never
  uploaded) and `data_bytes(n)` (input the job reads, to size memory). The only
  request is the public price list.
- It fills only what the spec left unset: a runtime, image, `gpu`, `job_class`,
  `cpu` or `ram_mb` you set is kept. A `cpu` or `ram_mb` you set keeps the job
  on CPUs.
- Rules: 1 CPU and 2 GiB by default; NumPy, pandas, scikit-learn and similar
  get 2 CPUs and 4 GiB (and the `datascience` runtime when no packages are
  listed); PyTorch, TensorFlow or JAX on the CPU get 4 CPUs and 8 GiB (PyTorch
  uses the `pytorch` image); parallel code gets at least 4 CPUs; memory is at
  least twice `data_bytes` plus 1 GiB. All capped at the coordinator's limits.
- A GPU is picked only when the code uses CUDA, the coordinator publishes GPU
  prices, and the job installs nothing (GPU jobs have no network). Otherwise it
  stays on CPUs and `plan.problems` says why.
- **The price comes first.** `on_estimate` (or `Client::submit_with`) sees the
  plan with `plan.estimate` (`max_micros` for the whole time limit,
  `hourly_micros`) before the job is sent; without a hook it is printed to
  stderr. Return false to send nothing (error code `estimate_declined`). The
  estimate is the base price; the submitted job's `estimated_cost_micros` is
  the coordinator's maximum.
- `Client::plan(&spec)` returns the same plan without sending; `plan.body` is
  exactly what would be sent.

## GPU code anywhere

Turn on GPU mode and code written for an NVIDIA GPU runs on Pogoro whether or
not a GPU is free.

```rust,no_run
use pogoro::{Client, InvokeOptions, JobSpec};
// Every job from this client (or: export PGR_GPU_ENABLED=1 for every client).
let c = Client::env_builder().gpu_enabled(true).build()?;
let r = c.invoke(&JobSpec::shell("python train.py"), InvokeOptions::default())?;
if !r.job.fallback.is_empty() {
    println!("ran on CPUs: {}", r.job.fallback);
}
// One job, whatever the client says.
let spec = JobSpec::shell("python train.py").gpu_enabled(true);
# Ok::<(), pogoro::Error>(())
```

| Setting | What the job gets |
| --- | --- |
| `.gpu_enabled(true)` | A GPU when Pogoro can give one; otherwise CPUs, with the GPU code still working. `job.fallback` says why it went to CPUs. |
| `.emulate_gpu(true)` | Always CPUs, with the GPU code working. For tests and CI. |
| `.gpu(Gpu::Small)` (or `Medium`, `Large`) | A real GPU only; refused when there is none. |
| none of these (default) | A plain CPU job, as before. |

- `ClientBuilder::gpu_enabled(true)` (or `PGR_GPU_ENABLED=1`, `true`, `yes` or
  `on`) turns GPU mode on for every job from that client; `c.gpu_enabled()`
  says whether it is on. A spec's own `.gpu_enabled(false)` turns it off for
  that job. With `.gpu(..)` as well, it is a plain GPU job.
- On CPUs, `.cuda()`, `.to("cuda")`, `device="cuda"`, GPU checkpoints, CUDA
  autocast and `torch.cuda` calls all work. The job uses the `pytorch-cpu`
  runtime unless you name one (`pytorch` becomes `pytorch-cpu`; `cuda` is
  refused), and gets 4 CPUs and 8 GiB unless you size it. Unlike a GPU job, it
  can install `packages`.
- A GPU is tried only when Pogoro publishes GPU prices and you did not size
  the job (`.cpu`, `.ram_mb`). A refused GPU submit started nothing, so
  nothing runs twice (a setup job sent for it is left to run: its output is
  the package cache the next GPU job reuses). With
  `.auto()`, CUDA code that gets no GPU goes to CPUs the same way (reason
  `cuda_fallback`).
- On CPUs with AMX or AVX512-BF16, CUDA float16 autocast becomes bfloat16;
  elsewhere it runs at full precision. Math libraries use exactly the job's
  CPUs, so a job neither wastes nor oversubscribes them.
- The fallback is a Python file (the Python SDK's `pogoro.accel`) that the job
  writes to `/tmp/pgr-accel` and loads as `sitecustomize.py`, so only Python
  programs use it. If it cannot be written, the job still runs.
- Other CUDA libraries work on CPUs too where they can; see the next section.
  A CPU is slower than a GPU: split long work with `run_many` (below).
- Only the client resolves GPU mode: `spec.build()` refuses
  `.gpu_enabled(true)` without a GPU named.

## Libraries that need CUDA

The client looks at the command, packages and `.source(path, text)` (the
files your job runs; optional, only scanned) for libraries built for NVIDIA
GPUs, and makes the job fit them:

- **On a GPU** (`.gpu(..)`, or `.gpu_enabled(true)` when a GPU is free), the
  CUDA 12 build of each library is installed for you: `cupy` installs
  `cupy-cuda12x`, `onnxruntime` becomes `onnxruntime-gpu`, `jax` becomes
  `jax[cuda12]`, and a library your code imports but the runtime lacks (CuPy,
  DALI, xFormers, ...) is added. With your own image, only the packages you
  list are installed.
- **On CPUs** (`.emulate_gpu(true)`, or `.gpu_enabled(true)` with no GPU),
  these run without a GPU:

  | Library | On CPUs |
  | --- | --- |
  | PyTorch | the CPU (see above) |
  | CuPy, `cupyx.scipy` | NumPy and SciPy (custom kernels need a GPU) |
  | Numba `@cuda.jit` | Numba's CUDA simulator |
  | Triton kernels | Triton's interpreter |
  | ONNX Runtime | the CPU provider |
  | NVIDIA DALI | its CPU operators; the GPU video reader becomes a CPU reader (needs `av` or `opencv-python-headless`) |
  | xFormers, FlashAttention | PyTorch's `scaled_dot_product_attention` |
  | TensorFlow, JAX, bitsandbytes, spconv, Warp, MMCV ops | the CPU |
  | Faiss GPU indexes | CPU indexes |
  | `nvidia-smi`, NVML (`pynvml`) | describe the emulated device |

- **Needs a real GPU:** PyCUDA, CUDA Python, TensorRT and Torch-TensorRT,
  vLLM, DeepSpeed, Apex, Transformer Engine, Mamba kernels, Unsloth, RAPIDS
  (cuDF, cuML, cuGraph, cuCIM), tiny-cuda-nn, OpenCV's CUDA module, and your
  own CUDA code (`.cu` files, `CUDAExtension`, `nvcc`). A job that would run
  them on CPUs is refused before it is sent (code `gpu_required`), and with
  `.gpu_enabled(true)` a refused GPU fails the same way instead of falling
  back. Run such a job with `.gpu(..)`.

`pogoro::cuda_libs::detect(command, &sources, &packages)` shows what was
found (`detect_files` reads files from disk), and `cuda_libs::table()` lists
every library. With `.auto()`, code using a library that only runs with CUDA
gets a GPU class.

**Setup jobs.** A GPU job's packages are installed by a setup job, a CPU job
that runs first and saves them as two artifacts named `pgr-pkgs-<hash>-0`
and `-1` in the job's project (the hash covers the image, architecture,
packages and index URLs); the GPU job waits for it (`after`) and unpacks them.
The next GPU job with the same packages reuses those artifacts, with no setup
job.

- **The SDK never cancels setup jobs.** A setup job's key comes from its
  package set (`pgr-setup:<sha256>`, the SHA-256 of the setup job's body in
  canonical JSON), so all calls with the same package list (in the same
  order) share one setup job within the idempotency window (24 hours), and
  its output (the package cache) is reused. A GPU submit that is refused after its setup job was
  sent leaves that setup job running; it may bill for up to about an hour of
  2-CPU time.
- Calls on one client that need the same packages at the same time share
  one request for it; calls in other processes get a replay of the same job.
  A call waits on another's request long enough to cover the setup
  submits' retries with the client's `timeout`, `max_retries` and
  `retry_max` (15 minutes with the defaults, at least two), then sends its
  own.
- Calls waiting on that shared request get its error when it fails; a later
  call asks again.
- A setup job that failed, was cancelled or is gone is not waited on, nor
  is one that succeeded but whose packages are no longer stored (deleted
  since): the next key (`pgr-setup:<sha256>:2`, then `:3`) is tried. When
  all three are dead the submit fails with code `setup_failed`
  (`pogoro::SETUP_FAILED`), `details.setup_job` naming the last one. A lost
  or preempted setup job is still waited on: the coordinator queues it
  again. A setup job's status, or a package file, that cannot be read is
  returned as the error.
- Whether the packages are stored is read from storage. Only a 404, or a 403
  whose S3 code is `NoSuchKey`, means they are not; a read that fails for a
  passing reason (no answer, 429, a 5xx) is tried again, then returned as
  the error.
- A retry with your own key after the setup job has finished sends a body
  without `after`, since the packages are ready. When that answers
  `idempotency_key_reused`, the client sends each setup key again
  (`pgr-setup:<sha256>`, `:2`, `:3`) to learn its job's id (the API has no
  lookup by key) and sends the body that waits on it, a dead one included,
  until one replays the stored job. It goes on to the next key only past a
  setup job that failed, was cancelled or is gone; it stops at a setup key
  that makes a job (no earlier call waited on it; it is left running) and
  after a setup job that is queued, running (lost and preempted included)
  or succeeded: at most 3 setup submits and 4 resends, then the first error
  is returned.
- The other way round, a retry that waits on a setup job (the packages were
  deleted since the job was stored, or its setup job failed) and answers
  `idempotency_key_reused` sends the body without `after`, then the body
  after each setup job passed over on the way (failed, cancelled, gone, or
  emptied of its packages): at most 3 resends. So a redelivery whose setup
  job failed returns its stored job (cancelled by the coordinator with
  `failure_reason` `dependency_failed`) instead of the error. None of these
  resends can make a job under your key (a key with a record only replays or
  is refused), and all are your call's own body with only `after` changed,
  so another job under a used key gets `idempotency_key_reused`. Not
  recovered: a redelivery once all three setup keys' jobs are dead fails
  with `setup_failed` before any resend; a job stored waiting on `:2` or
  `:3` (packages deleted before), redelivered to another client after an
  earlier setup key's job succeeded; and a job that an older SDK (which
  passed over a lost or preempted setup job) stored waiting on the next key.
- Your own key may not start with `pgr-setup:` or end with `:cpu`; such a
  submit fails with code `invalid_request` before anything is sent or
  uploaded.
- **Trust:** the artifacts are reused by name. Anyone who can write artifacts
  in that project (any API key of the account with the `artifacts` scope)
  could put other files under those names, and the next GPU job would unpack
  and run them. Keep a project's write access to people and keys you trust,
  or give GPU jobs with packages a project of their own.

## Parallel jobs

```rust,no_run
use pogoro::{Client, JobSpec, RunManyOptions};
let c = Client::from_env()?;
let specs: Vec<_> = (0..20)
    .map(|i| JobSpec::shell(format!("python score.py --part {i}")))
    .collect();
let results = c.run_many(&specs, RunManyOptions { parallel: 10, max_cost_usd: Some(5.0), ..Default::default() })?;
# Ok::<(), pogoro::Error>(())
```

- `parallel`: how many jobs run at the same time (default 4), each on its own
  thread (with `AsyncClient`, concurrently in the calling task).
- `max_cost_usd`: the most all of them may cost together. Past it nothing
  more starts, the running jobs are cancelled and the error code is
  `budget_exceeded`, also when an item's error had stopped the batch first.
- `job_max_cost_usd` caps each job; `timeout` is per job (default 1 hour).
- `on_done(index, &result)`: called as each job ends.
- `run_many_settled`: an error takes that item's place in the results instead
  of stopping the rest.

Results come back in the order given. Each spec carries its own settings. A
failed job is a result like any other. If the API key is at its limit of jobs
at once, `run_many` waits for one to finish instead of failing. A submit or
job read that fails for a passing reason (a connection error, 429, 5xx) is
tried again, with the same key, for up to `timeout`; so is a job read whose
answer was empty or garbled. Neither fails the item nor cancels the others.
An error that does not pass (an invalid spec, a 400, 403 or 404, a job that
waited past `timeout`) fails that item: `run_many` then submits nothing
more, lets the jobs already running finish, and returns that error
(`run_many_settled` records it and carries on), unless `max_cost_usd` is
passed meanwhile: that cancels the running jobs and is the error returned.
Only `max_cost_usd` cancels the other jobs. A job answered as a replay (`Idempotent-Replayed`, made by an
earlier delivery) is never cancelled by `run_many`, not by its `timeout` nor
by a cost limit. Its wait for a key's limit of jobs at once ends with the
item's `timeout`.

## Split jobs

Pogoro can run one job as several parts on separate machines at once. You do
not choose this: Pogoro decides, and only as a last resort, because a split
costs more (every part fetches the environment and the inputs again, and one
lost part restarts them all). A job runs whole on one machine whenever one can
take it, and is split only when no machine could hold it whole, or when the
one that could has not freed up after a while.

Only a CPU job (no `.job_class(..)`, no GPU) whose program reads its part can
be split. The client notices that by itself when the command or a
`.source(..)` names `PGR_PART_INDEX` or `PGR_PART_COUNT`, and Pogoro picks the
number and size of the parts:

```rust,no_run
use pogoro::{Client, JobSpec};
let c = Client::from_env()?;
let job = c.submit(
    &JobSpec::shell("python score.py")
        .cpu(32)
        .ram_mb(131072)
        .source("score.py", std::fs::read_to_string("score.py").unwrap()), // it reads PGR_PART_INDEX
)?;
# Ok::<(), pogoro::Error>(())
```

The old `.parts(n)` and `.min_part_ram_mb(..)` are deprecated and do nothing,
and a `splittable`, `min_part_ram_mb` or `max_parts` set with `.field(..)` is
dropped.

Every part runs the same command with the same inputs and cannot reach the
other parts, so each one picks its own share of the work. A Rust program in
the job can use:

```rust
let mut files = vec!["b.csv", "a.csv", "c.csv"];
files.sort();
let (index, count) = pogoro::part();        // (0, 1) when not split
for f in pogoro::my_share(&files) {         // this part's consecutive slice
    // ...
}
```

`pogoro::part()` reads `PGR_PART_INDEX` (from 0) and `PGR_PART_COUNT`; any
program can read them itself, with defaults 0 and 1.

- **Outputs.** Each part's output files are saved separately, as
  `part-<index>/<name>` for an output named `<name>`, so parts never overwrite
  each other. Join them yourself after the job.
- **Logs.** `c.logs(&job.id, 0, 500)` gives every part's lines merged, each
  prefixed `[part N] `; `c.part_logs(&job.id, n, 0, 500)` gives one part's.
- **Status.** The job succeeds when every part succeeds. If one part fails,
  the job fails and the other parts are stopped. If a part's machine is lost,
  the whole job is queued again and every part starts over. `job.parts` lists
  each part's status, size and exit code once the job is planned.
- **Cost.** The job costs what its parts cost together.

## Async

With the `async` feature, `AsyncClient` has the same calls as `Client`, as
`async fn`s that need a tokio runtime with the timer on. Its futures are
`Send`, so they can be spawned, and the client is cheap to clone.

```rust,no_run
use pogoro::{AsyncClient, InvokeOptions, JobSpec, RunManyOptions};

# async fn run() -> pogoro::Result<()> {
let c = AsyncClient::from_env()?;          // or AsyncClient::builder(url, key).build_async()
let r = c.invoke(&JobSpec::shell("echo hi"), InvokeOptions::default()).await?;

let specs: Vec<_> = (0..20).map(|i| JobSpec::shell(format!("python score.py {i}"))).collect();
let rs = c.run_many(&specs, RunManyOptions { parallel: 8, ..Default::default() }).await?;

let job = c.submit(&JobSpec::shell("python train.py")).await?;
let mut logs = c.logs(&job.id, 0, 500);    // a futures Stream of log chunks
while let Some(chunk) = logs.next_chunk().await {
    print!("{}", chunk?.text);
}
# Ok(()) }
```

`run_many` follows its jobs concurrently in the calling task, `parallel` at a
time. `logs` returns a `LogStream`, a `futures_core::Stream` (use
`StreamExt::next` from `futures`, or `next_chunk`). Callbacks in
`InvokeOptions` (`on_log`, `on_estimate`) must be `Send`, for both clients.

## Run a Rust program on Linux

Jobs run on Linux. To run your own Rust program, build it for Linux and hand
over the executable; from macOS and Windows too:

```rust,no_run
use pogoro::{Client, InvokeOptions, JobSpec};
let c = Client::from_env()?;
let bin = pogoro::build_linux(".", "simulate")?;   // a static x86_64 Linux build
let job = c.run_binary(&bin, &["--steps", "1000"], &JobSpec::default().cpu(8))?;
let r = c.follow(&job.id, InvokeOptions::default())?;
print!("{}", r.output);
# Ok::<(), pogoro::Error>(())
```

- `build_linux(manifest_dir, bin)` builds `bin` of that Cargo project for
  `x86_64-unknown-linux-musl` in release mode and returns the executable's
  path; `build_linux_for(dir, bin, Arch::Arm64)` builds for aarch64. It uses
  plain `cargo build` on Linux for the same processor, else `cargo zigbuild`
  ([cargo-zigbuild](https://github.com/rust-cross/cargo-zigbuild) with Zig),
  else [`cross`](https://github.com/cross-rs/cross) (with Docker or Podman),
  else `cargo build` when the target is installed. If none fits, the error
  says what to install, such as `rustup target add x86_64-unknown-linux-musl`.
- `run_binary(path, args, spec)` checks that the file is a 64-bit Linux
  executable for x86_64 or aarch64 (a macOS or Windows program, a script or a
  32-bit build is refused before anything is sent), uploads it as an input
  file of at most 256 MiB (once: the same bytes are reused), and submits
  `spec` running it with `args` as they are. The job's `arch` follows the
  program. `spec` sets the size, environment, secrets and image; its command
  is replaced, and with no image or runtime it runs on `ubuntu`.
  `JobSpec::default()` is a spec with no command, for this. The job's input
  for the program carries its size and SHA-256 (the input manifest), so the
  host checks the bytes it receives before the job runs; a mismatch fails the
  job with `failure_reason` `input_digest_mismatch`
  (`pogoro::FAILURE_INPUT_DIGEST_MISMATCH`), never billed. Where Pogoro does
  not check manifests yet, the two fields are ignored.
- `check_linux_binary(&bytes)` is the check on its own.

A static (musl) build runs on any image. A build linked against the system's
C library also runs when the image's is as new as the one it was built with.

## Send local files

```rust,no_run
use pogoro::{Client, InputsMode, InvokeOptions, JobSpec, TransferOptions, Upload};
let c = Client::from_env()?;
let files = [Upload::new("data.csv", "/work/data.csv")];
let job = c.submit_files(&JobSpec::new(["wc", "-l", "/work/data.csv"]), &files, &TransferOptions::default())?;
let r = c.follow(&job.id, InvokeOptions::default())?;
print!("{}", r.output);
# Ok::<(), pogoro::Error>(())
```

`submit_files(spec, files, opts)` (both clients) sends local files as the
job's inputs. With `Transfer::Store` (the default) each file is uploaded once
as an artifact named like `pgr run --upload` names it
(`upload-<name>-<16 hex of its SHA-256>`; the same bytes are not uploaded
again), and the job names it as an input with its `size` and `sha256`.

### Relayed transfer (feature `relay`)

With `TransferOptions::relay()` or `TransferOptions::auto()` the files are not
uploaded first: after the submit they stream straight to whichever host takes
the job, through a Pogoro relay, like `pgr run --transfer relay|auto`,
and `submit_files` returns once the host has them.
`Transfer::Auto` uses a relay when it can and the store otherwise;
`Transfer::Relay` returns an `Error` with code `relay_unavailable` instead.
The default stays `Transfer::Store`, and without the feature `Relay` is
refused and `Auto` uses the store.

- **Who you trust.** Relayed transfer protects your files from the relays,
  not from the coordinator. The coordinator names the host's key (`peer_key`)
  and, unless you pin them, the keys its relay list is checked with; a
  coordinator that lied could point the stream at a host of its choosing. The
  list's signature adds trust only when you pin the relay ticket keys yourself
  (`TransferOptions::relay_public_keys` or `PGR_RELAY_TICKET_PUBLIC_KEYS`,
  from a source you trust); otherwise it checks the list against keys from
  the same answer.
- **Relays.** The SDK dials only relays named on that signed list, by name,
  never an IP address, and checks each relay's TLS 1.3 key against the
  SHA-256 pin on the list. You never learn the host's address and the host
  never learns yours.
- **Encryption.** Inside the relay, the SDK and the host run a Noise
  `KK_25519_AESGCM_SHA256` handshake: your side with an X25519 key made for
  this job only (sent with the submit as `relay_client_key`, so no host can
  link two of your jobs), the host's side with the key the coordinator names.
  Relays see ciphertext, sizes and timing only.
- **The send.** Files go in 4 MiB chunks with offsets; a dropped link resumes
  on a new ticket where the host's acknowledgements stopped. The host checks
  every file's size and SHA-256 against the manifest the coordinator holds; a
  file that changed after it was hashed fails with code
  `input_digest_mismatch` (`pogoro::FAILURE_INPUT_DIGEST_MISMATCH`). Relays
  are ranked by TCP connect time; each is tried twice per round, three
  rounds. Each fallback is reported to the coordinator
  (`POST /v1/jobs/{id}/transfer`, metrics only).
- **How long it takes.** A relay stream with nothing moving either way for
  60 s is dropped (and tried again as above). A whole send, waiting for a
  host included, is given up after `ClientBuilder::relay_timeout` (default 6
  hours) with code `relay_timeout`; with `Durable` inputs the host can still
  take the store copy.
- **`InputsMode`.** `Durable` (default) also uploads a store copy at the same
  time, which the host takes if no relay can carry the files. `Direct` sends
  them only through the relay: the job then fails `inputs_unavailable`
  (`pogoro::FAILURE_INPUTS_UNAVAILABLE`) if they stop arriving.
- **When `Auto` uses the store:** the server answers 404 (relayed transfer
  off), the list cannot be fetched, does not verify or has expired, no relay
  answers, a path cannot go in a manifest, the job may be split into parts,
  or the spec also names stored `inputs` (a relayed job takes all its inputs
  through the relay). `on_note` gets one sentence
  saying why, and each relay retry.
- QUIC is not used: every relay also takes TLS 1.3 on TCP. Job outputs still
  come back through the store.

## Typed results

A job that prints JSON can be read into your own type:

```rust,no_run
use pogoro::{Client, InvokeOptions, JobSpec};
#[derive(serde::Deserialize)]
struct Score { accuracy: f64 }
let c = Client::from_env()?;
let s: Score = c.invoke_json(&JobSpec::shell("python score.py --json"), InvokeOptions::default())?;
# Ok::<(), pogoro::Error>(())
```

`invoke_json` is `invoke`, `error_for_status` and then `Invocation::json`,
which parses the whole output, else its last non-empty line (so the job can
log first). A job that did not succeed fails with `job_<status>`; output that
does not parse fails with code `decode`. The public models (`Job`,
`Invocation`, `LogChunk`, `Artifact`, `AutoPlan`, `Spend`, `KeyLimits`, ...)
also derive `Serialize` and `Deserialize`, with the API's field names.

## Tracing

With the `tracing` feature the client reports through the
[`tracing`](https://docs.rs/tracing) crate, under the target `pogoro`: spans
`pogoro.submit`, `pogoro.wait` and `pogoro.follow` (with the job id), and
events for retries (method, path, status, attempt, delay), GPU fallbacks and
their reason, setup jobs, program uploads, cost limits and the job's end.
Fields never hold the API key, a command, environment values or a presigned
URL.

## Retry-safe submits

Every submit carries an idempotency key (the `Idempotency-Key` header, a
random 32-character key per submit), and the client sends the same key on
each retry of that submit. So a submit whose answer was lost (a dropped
connection, a 500, 502, 503 or 504) is retried safely: Pogoro answers a
repeated key with the job it already made instead of starting a second one.

Set your own key to dedupe across your own retries, such as a service that may
handle the same queue message twice:

```rust,no_run
use pogoro::{Client, JobSpec};
let c = Client::from_env()?;
let job = c.submit(&JobSpec::shell("python render.py").idempotency_key("msg-41"))?;  // 1-128 of A-Z a-z 0-9 _ . : -
println!("{}", job.replayed);   // true when this key had already made this job
# Ok::<(), pogoro::Error>(())
```

- Keys are kept for 24 hours, per account. The same key with a different job
  fails with code `idempotency_key_reused` (`e.idempotency_key_reused()`) and
  submits nothing.
- A refused submit (a 4xx) is not kept, so its key can be used again.
- When a GPU submit is refused and the job goes to CPUs, the CPU job is sent
  with the same key (a refused submit stores nothing). If the GPU submit
  answers `idempotency_key_reused` (an earlier try with this key already went
  to CPUs), the CPU job is sent with the key, which replays it; if that is
  refused too, the first error is returned. (Before 0.4.2 the CPU job had the
  key plus `:cpu`; `fallback_idempotency_key` is deprecated. The coordinator
  answers a key it has no record of with the job stored under `<key>:cpu`,
  so such a job is still replayed.)
- A GPU job's setup job (see Libraries that need CUDA) has a key of its own,
  `pgr-setup:` and the SHA-256 of its body; keys starting `pgr-setup:` are
  reserved, and so are keys ending with `:cpu` (by the rule above, `a:cpu`
  and `a` could name one job).
- A submit whose 2xx answer names no job (empty, `null`, not an object, no
  `id`) is asked again with the same key, then fails with code `decode`.
- In `run_many`, give each spec its own key (the same key on two specs is
  refused); a spec without one gets a random key, kept for all its tries.
- `c.submit_body(body, Some(key))` sends a body from `plan` or `build` the
  same way.
- A coordinator that does not support keys ignores them; there a retried
  submit after a lost answer can start a second job.

## API keys and their limits

Keys made on the account page can carry a monthly spend limit, a daily job
limit, a limit of jobs at once and an end date. A job refused by one of them
fails with code `key_limit_reached`, and `e.key_limit()` names which limit
(`monthly_spend`, `concurrent_jobs`, ...). The client never retries it, nor a
429 `quota_exceeded`. `c.key_usage()` shows the key's limits and what it has
used. With a person's sign-in or an admin key, `list_keys`, `create_key`,
`update_key` (0 removes a limit) and `delete_key` manage keys from code.
`create_key` gives the key `DEFAULT_KEY_SCOPES` (jobs, artifacts, secrets)
unless you name others, and its answer holds the secret once, in `token`:

```rust,no_run
use pogoro::{Client, KeyLimits};
let c = Client::from_env()?;
let key = c.create_key("ci", None, &KeyLimits {
    monthly_spend_limit_usd: Some(20.0),
    concurrent_job_limit: Some(4),
    ..Default::default()
})?;
println!("{key}");   // holds the secret, shown only this once
# Ok::<(), pogoro::Error>(())
```

## Costs

`Job::cost_micros()` and `cost_usd()` (USD micros: 1,000,000 is $1): the
coordinator's running cost, which stops when the job ends (a job that never ran
cost nothing). It is the figure `pgr run` and the desktop app show; the bill can
differ from it by at most one 30-second tick, and the account's billing
(`billing()`) is the record.

```rust,no_run
# use pogoro::{Client, InvokeOptions, JobSpec};
# let c = Client::from_env()?;
# let spec = JobSpec::shell("python train.py");
let r = c.invoke(&spec, InvokeOptions { max_cost_usd: Some(0.5), ..Default::default() })?;
let s = c.spend(20)?;            // the newest 20 jobs
println!("{}", s.total_usd());
let b = c.billing()?;            // plan, balance, this month (a signed-in person only)
# Ok::<(), pogoro::Error>(())
```

`max_cost_usd` is checked each time the job is read, so a fast-growing job
can pass it by one read's worth before it is cancelled; the error code is
`budget_exceeded`.

## Timeouts, cancels and failures

- `invoke` and `follow` cancel the job when the wait times out
  (`wait_timeout`) or passes `max_cost_usd`, and only then. Cancelling a job
  that already finished is not an error, and a cancel that fails for a
  passing reason is tried again.
- Each job and log read of a wait is cut short at the wait's deadline, so a
  hanging read cannot hold it past its timeout. A log page that brings
  nothing past what was read ends the log read.
- A timeout too large to add to the clock (`Duration::MAX`) means no
  deadline; client settings are capped at a year. Nothing panics on them.
- The wait is `InvokeOptions::timeout`, **600 s by default, queueing
  included, whatever the job's own `timeout_s`**: for a job that may run
  longer, set it (to `timeout_s` plus the time it may queue), or the job is
  cancelled at 10 minutes. `run_many`'s `timeout` (default 1 hour) is the same
  per job.
- A job read that fails for a passing reason (a connection error, a 429, a
  5xx, such as during a deploy) does not end the wait: it is tried again with
  backoff until the timeout. A 401, 403 or 404 ends it at once and leaves the
  job running.
- A failed job is returned, not an error: check `r.ok()` or call
  `r.error_for_status()`. `r.output` keeps the last 1 MiB
  (`max_output_bytes`); `r.truncated` says when it was cut.
- A failed log read never fails or cancels the job.
- `Job::failure_reason` says why a job failed without an exit code. Among the
  reasons: `input_digest_mismatch` (`FAILURE_INPUT_DIGEST_MISMATCH`: an input
  did not match the size and SHA-256 sent for it) and reasons that start with
  `egress_gateway_unavailable:` (`FAILURE_EGRESS_GATEWAY_PREFIX`: an
  egress-allowlist job's tunnel through Pogoro's egress gateway did not come
  up). Neither is billed.
- Reads are retried on 429, 502, 503 and 504 and on connection errors, with
  backoff from `retry_base` (0.5 s) capped at `retry_max` (10 s), honouring
  `Retry-After` up to `retry_max` (a negative, unparseable or out-of-range
  value is ignored). Submits are retried the same way (and on 500), with one
  idempotency key for all tries, so a retry never starts the job twice (see
  Retry-safe submits). Other writes are retried only on 429. A 429 for a limit
  (`key_limit_reached`, `quota_exceeded`) is not retried.
- Mistakes the client can see (an empty command, an unknown runtime, a bad
  idempotency key, ...) fail with code `invalid_request`
  before anything is sent.

## Errors

Every failure is a `pogoro::Error` with `status` (0 for client-side),
`code`, `message` and `details`. `key_limit()` is set for a key at its limit;
`idempotency_key_reused()` is true for a key that named another job; code
`setup_failed` is a GPU job's setup job that failed under each of its keys
(`details.setup_job`); code `io` is a local file error of
`download_artifact_to`; code
`gpu_required` names (in `details.libraries`) the libraries that need a GPU.
`build_linux` fails with `build_tool_missing` (what to install) or
`build_failed`; `invoke_json` with `decode` when the output is not the JSON
asked for.

## Also here

Artifacts (`upload_artifact`, `find_artifact`, `download_artifact`, and
`download_artifact_to(id, path)`, which streams the file to disk instead of
memory) and `default_project_id`. `download_artifact_to` checks the file
against the artifact's record: it stops once the file passes the recorded
size, keeps it only if the size and SHA-256 match (code `digest_mismatch`
otherwise), and refuses an artifact with neither recorded (`unverifiable`).
It writes a new temporary file next to `path`, made before the download
starts (a path that cannot be written fails at once, code `io`), and renames
it over `path`, so a link at `path` is replaced, never followed. A failure,
or a dropped async call, leaves nothing. A body that ends before its
`Content-Length` is a `connection` error, never short data. Artifact bytes go to and from presigned
storage URLs, which never receive your key and must be `https://` (plain
http only to this machine, or with `allow_insecure`); a redirect from one
fails with code `redirect_refused`. A download has no total time limit: it
fails when no byte arrives for `ClientBuilder::transfer_timeout` (60 s). An
upload shows no progress until it is answered, so it gets that long plus a
second per 64 KiB, and at least 600 s. A storage error keeps only the
store's error code and message.

When Pogoro advertises uploads in parts (`multipart_above_bytes` in the
artifact create answer) and the data is larger, `upload_artifact` sends it in
parts through `POST /v1/artifacts/{id}/multipart`: each part (64 MiB, the last
shorter) gets its own presigned PUT bound to its length and SHA-256, part URLs
are signed at most 100 at a time, a failed part PUT is tried twice more with
fresh URLs, and any failure aborts the upload. Otherwise it is the single PUT
it always was. Error messages never contain a presigned URL.

## Tests

```sh
cargo test
cargo test --features async
cargo test --all-features
cargo test --no-default-features --features async
cargo test --features relay
cargo clippy --all-targets --all-features -- -D warnings
cargo test --test programs -- --ignored   # builds a real Linux program; needs the musl target, cargo-zigbuild or cross
```

The tests use a loopback server and need no network beyond the first
dependency fetch. `tests/fixtures` and `tests/shared` hold contract fixtures
shared by the SDKs; the CUDA fallback (`src/accel_shim.b64`,
`src/accel_shim.json`) and the CUDA library table (`src/cuda_libs.json`) come
from the Python SDK, whose source is public at
[pogoro-sdk-python](https://github.com/Pogoro-dev-1/pogoro-sdk-python). There,
`pogoro/accel.py` is the fallback, `pogoro/cuda_libs.json` the table and
`pogoro/gpu_setup.py` the setup job; its `scripts/accel-shim.py` writes them
to its `tests/shared`, and they are copied from there into this crate's
`src/` and `tests/shared/`. Do not edit them here; the tests check that every
copy matches.

## Security

See [SECURITY.md](SECURITY.md) for how to report a vulnerability, what the
SDK protects and what it trusts. [CONTRIBUTING.md](CONTRIBUTING.md) says how
to build, test and send a change.

## License

Copyright 2026 Pogoro LLC. Licensed under the Apache License, Version 2.0;
see [LICENSE](LICENSE).

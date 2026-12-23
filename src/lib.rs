//! Rust SDK for Pogoro: run commands on remote CPUs and GPUs with one call.
//!
//! ```no_run
//! # #[cfg(feature = "blocking")]
//! # fn main() -> pogoro::Result<()> {
//! use pogoro::{Client, Gpu, InvokeOptions, JobSpec};
//!
//! // Reads PGR_API_KEY (and PGR_SERVER), or the CLI's saved sign-in.
//! let c = Client::from_env()?;
//!
//! // Run, wait and read the output in one call.
//! let r = c.invoke(&JobSpec::shell("echo hello"), InvokeOptions::default())?;
//! print!("{}", r.output);
//!
//! // A GPU job with PyTorch ready, cancelled if it costs more than $2.
//! let spec = JobSpec::new(["python", "train.py"]).runtime("pytorch").gpu(Gpu::Medium);
//! let r = c.invoke(&spec, InvokeOptions { max_cost_usd: Some(2.0), ..Default::default() })?;
//! println!("{:?} {}", r.exit_code(), pogoro::format_usd(r.cost_micros()));
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "blocking"))]
//! # fn main() {}
//! ```
//!
//! # Features
//!
//! - `blocking` (default): the blocking [`Client`].
//! - `async`: [`AsyncClient`], the same calls as `async fn`s on tokio.
//! - `rustls` (default): TLS from rustls, no OpenSSL.
//! - `native-tls`: TLS from the system (OpenSSL on Linux); used instead of
//!   rustls when both are on.
//! - `relay`: relayed transfer of job inputs ([`Transfer::Relay`] and
//!   [`Transfer::Auto`] in [`Client::submit_files`]): files stream to the host
//!   through a Pogoro relay, end-to-end encrypted, with no store round trip.
//!   Adds rustls, ring (both already used by the `rustls` feature),
//!   x25519-dalek and curve25519-dalek (held at 5.1 or later for
//!   RUSTSEC-2026-0620).
//! - `tracing`: spans (`pogoro.submit`, `pogoro.wait`, `pogoro.follow`) and
//!   events (retries, GPU fallbacks, setup jobs, uploads) through the
//!   `tracing` crate, under the target `pogoro`. They never carry the API
//!   key, a command, environment values or a presigned URL.
//!
//! Both clients share one implementation: the same requests, retry policy
//! (`max_retries` extra attempts on 429/502/503/504 and connection errors,
//! exponential backoff, `Retry-After` honoured; a job submit, which carries
//! an idempotency key, also on 500), GPU fallback and setup jobs.

#![forbid(unsafe_code)]
// On docs.rs (nightly), mark each item with the features it needs.
#![cfg_attr(pogoro_doc_cfg, feature(doc_cfg))]
// Docs link to both clients; without one, those links have no target.
#![cfg_attr(
    not(all(feature = "blocking", feature = "async")),
    allow(rustdoc::broken_intra_doc_links)
)]
// With neither client, only the helpers (specs, parts, builds) are left.
#![cfg_attr(
    not(any(feature = "blocking", feature = "async")),
    allow(dead_code, unused_imports, unused_macros)
)]

#[cfg(feature = "async")]
mod async_client;
pub mod auto;
#[cfg(feature = "blocking")]
mod blocking;
mod client;
pub mod cuda_libs;
mod error;
pub mod gpu_setup;
pub mod linux;
mod models;
pub mod parts;
#[cfg(feature = "relay")]
mod relay;
pub mod runtimes;
mod shared;
mod trace;
pub mod transfer;
mod upload;

#[cfg(feature = "async")]
pub use async_client::{AsyncClient, LogStream};
pub use auto::{AutoPlan, Estimate, JobSizeInfo};
#[cfg(feature = "blocking")]
pub use blocking::{Client, Logs};
#[allow(deprecated)]
pub use client::fallback_idempotency_key;
pub use client::{
    check_idempotency_key, check_server_url, config_path, getenv, new_idempotency_key,
    resolve_login, ClientBuilder, EstimateHook, InvokeOptions, KeyLimits, LogSink, OnDone,
    OnEstimate, RunManyOptions, Sleeper, Spend, WaitOptions, DEFAULT_KEY_SCOPES, FALLBACK_CPU,
    FALLBACK_RAM_MB, IDEMPOTENCY_HEADER, PRODUCTION_COORDINATOR, REPLAYED_HEADER,
};
pub use error::{Error, Result, GPU_REQUIRED, IDEMPOTENCY_KEY_REUSED, KEY_LIMIT_REACHED};
pub use linux::{build_linux, build_linux_for, check_linux_binary, Arch};
pub use models::{
    format_usd, Artifact, Invocation, Job, JobPart, LogChunk, LogPage,
    FAILURE_EGRESS_GATEWAY_PREFIX, FAILURE_INPUTS_UNAVAILABLE, FAILURE_INPUT_DIGEST_MISMATCH,
    TERMINAL_STATUSES,
};
pub use parts::{my_share, part};
#[allow(deprecated)]
pub use runtimes::split_fields;
pub use runtimes::{
    accel_env, accel_shim, mark_parts, reads_parts, runtime, Gpu, JobSpec, Runtime, ACCEL_DIR,
    GPU_CLASSES, RUNTIMES,
};
pub use shared::{SETUP_FAILED, SETUP_KEY_PREFIX};
pub use transfer::{InputsMode, Transfer, TransferOptions, Upload};

// The README's examples compile as doctests (`cargo test --doc --all-features`).
#[cfg(all(doctest, feature = "blocking", feature = "async"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

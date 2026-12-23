//! What the blocking [`crate::Client`] and the [`crate::AsyncClient`] share:
//! request building, the retry policy, idempotency keys, the GPU fallback, the
//! CUDA library refusals, setup jobs, waits, logs and batches.
//!
//! The logic is written once, as async code over a [`Transport`] that sends
//! one HTTP request and sleeps. The async client's transport is reqwest's
//! async client and tokio's timer. The blocking client's transport does its
//! work before it returns an already finished future, so [`block_on`] runs a
//! whole call on the calling thread without an async runtime.
//!
//! Retry policy matches the Python SDK: `max_retries` extra attempts on
//! 429/502/503/504 and connection errors, exponential backoff (`retry_base`
//! doubling, capped at `retry_max`, `Retry-After` honoured). A job submit
//! carries an idempotency key (the `Idempotency-Key` header, the same on every
//! retry of one submit), so it is retried on connection errors and
//! 500/502/503/504 too: the coordinator answers a repeated key with the job it
//! already made instead of making a second one. Other non-GET requests
//! (artifact create, ...) are retried only on 429, where the server refused
//! the request. A 429 whose code is `key_limit_reached` or `quota_exceeded` is
//! a limit, not load, and is never retried. A `Retry-After` is honoured up to
//! `retry_max`; a value that is negative, not a number or out of range is
//! ignored.
//!
//! The coordinator client never follows a redirect (the API key would go
//! with it): a 3xx is the error `redirect_refused`. Presigned storage URLs
//! never get the API key, must be https (unless `allow_insecure`, or this
//! machine), and go through a second HTTP client with an idle timeout
//! instead of a total one.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use reqwest::header::HeaderMap;
use reqwest::Method;
use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::auto::{AutoPlan, JobSizeInfo};
use crate::client::{
    check_job_key, new_idempotency_key, EstimateHook, InvokeOptions, KeyLimits, LogSink,
    RunManyOptions, Spend, WaitOptions, DEFAULT_KEY_SCOPES, IDEMPOTENCY_HEADER, REPLAYED_HEADER,
};
use crate::cuda_libs::Library;
use crate::error::{Error, Result, GPU_REQUIRED};
use crate::gpu_setup;
use crate::models::{format_usd, Artifact, Invocation, Job, LogChunk, LogPage};
use crate::runtimes::{runtime, GpuMode, JobSpec, GPU_CLASSES};
use crate::trace::{event, in_span};
use crate::upload;

const RETRY_STATUSES: &[u16] = &[429, 502, 503, 504];
/// A submit with an idempotency key is retried like a read, and on 500 too:
/// the coordinator answers a repeat with the job it already made.
const KEYED_RETRY_STATUSES: &[u16] = &[429, 500, 502, 503, 504];
/// A 429 with one of these codes is a limit, not load: waiting seconds does not clear it.
const NO_RETRY_CODES: &[&str] = &["key_limit_reached", "quota_exceeded"];
/// Part URLs live 15 minutes; a batch signed longer ago than this is signed again.
const PART_URL_REFRESH: Duration = Duration::from_secs(10 * 60);
/// An upload to a presigned URL may take the transfer timeout plus one
/// second per this many bytes, and at least [`UPLOAD_MIN`]: a PUT shows no
/// progress until it is answered, so it cannot have an idle timeout.
const UPLOAD_FLOOR_BYTES_PER_S: u64 = 64 << 10;
const UPLOAD_MIN: Duration = Duration::from_secs(600);
/// The least a call waits for another call's lookup of the same setup job
/// before it sends its own (which the coordinator answers with the same
/// job); see [`Core::setup_wait`].
const SETUP_WAIT: Duration = Duration::from_secs(120);
/// The keys a setup job is tried under: its key, then `:2` and `:3` while
/// the one before failed or was cancelled.
const SETUP_KEYS: u32 = 3;
/// The prefix of a setup job's idempotency key, reserved for the SDK.
pub const SETUP_KEY_PREFIX: &str = "pgr-setup:";
/// The code of the error when a GPU job's setup job failed under each of
/// its keys.
pub const SETUP_FAILED: &str = "setup_failed";

pub(crate) type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// What [`Transport::download_to`] wrote: its size and SHA-256.
pub(crate) struct Written {
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// Why [`Transport::download_to`] stopped.
#[derive(Debug)]
pub(crate) enum Fail {
    /// The request or a read of the body failed (code `connection`).
    Net(String),
    /// Writing the local file failed (code `io`).
    Disk(std::io::Error),
    /// The body passed the size recorded for it.
    TooLarge(u64),
}

/// Counts and hashes what goes through it, and fails once it passes `limit`.
pub(crate) struct Tally {
    hash: Sha256,
    bytes: u64,
    limit: Option<u64>,
}

impl Tally {
    pub fn new(limit: Option<u64>) -> Tally {
        Tally {
            hash: Sha256::new(),
            bytes: 0,
            limit,
        }
    }

    /// Take `b`; an error once the total passes the limit.
    pub fn take(&mut self, b: &[u8]) -> std::result::Result<(), Fail> {
        self.bytes += b.len() as u64;
        if let Some(l) = self.limit.filter(|l| self.bytes > *l) {
            return Err(Fail::TooLarge(l));
        }
        self.hash.update(b);
        Ok(())
    }

    pub fn done(self) -> Written {
        Written {
            bytes: self.bytes,
            sha256: self.hash.finalize().into(),
        }
    }
}

/// Where a request goes, which decides the HTTP client and its timeouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The coordinator: the client's `timeout`, no redirects.
    Api,
    /// A presigned GET: no total limit, an idle timeout.
    Download,
    /// A presigned PUT, with its whole-request limit.
    Upload(Duration),
}

/// One HTTP request, as the transport sends it.
pub(crate) struct Request {
    pub method: Method,
    pub url: String,
    pub headers: Vec<(String, String)>,
    /// Cheap to clone, so a retry or a part is not another copy.
    pub body: Option<Bytes>,
    pub kind: Kind,
    /// For a coordinator request: a shorter limit than the client's
    /// `timeout` (what is left of a wait).
    pub timeout: Option<Duration>,
}

impl Request {
    /// Keep the URL out of an error message (a presigned URL carries a signature).
    pub fn hide_url(&self) -> bool {
        self.kind != Kind::Api
    }
}

/// How [`Core::exchange`] sends a request.
#[derive(Debug, Clone, Copy, Default)]
struct Call<'a> {
    /// The submit's idempotency key: retried like a read.
    key: Option<&'a str>,
    /// The end of the wait this request is part of.
    deadline: Option<Instant>,
    /// Safe to repeat (a cancel): retried like a keyed submit.
    idempotent: bool,
}

/// One HTTP answer, read to the end.
pub(crate) struct Response {
    pub status: u16,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

/// Sends requests and sleeps. A failed send, or a body that could not be
/// read, is `Err` with the reason.
pub(crate) trait Transport: Send + Sync {
    fn send(&self, req: Request) -> BoxFuture<'_, std::result::Result<Response, String>>;
    fn sleep(&self, d: Duration) -> BoxFuture<'_, ()>;
    /// Send a presigned GET and write a 2xx body to `file` (new and empty)
    /// as it arrives, stopping once it passes `limit` bytes, then flush and
    /// sync it; the answer (its body empty on a 2xx, else the error body)
    /// and what was written. A body that ends before its Content-Length is
    /// a failed read.
    fn download_to(
        &self,
        req: Request,
        file: std::fs::File,
        limit: Option<u64>,
    ) -> BoxFuture<'_, std::result::Result<(Response, Written), Fail>>;
    /// Run blocking work (file reads and hashing, a relay stream's socket
    /// I/O): inline for the blocking client, on tokio's blocking pool for the
    /// async one.
    fn blocking<R: Send + 'static>(
        &self,
        f: Box<dyn FnOnce() -> R + Send + 'static>,
    ) -> BoxFuture<'_, R>;
    /// Run two calls at once (the relayed send and the durable store copy):
    /// on a second thread for the blocking client, polled together for the
    /// async one.
    #[cfg(feature = "relay")]
    fn both<'a, A: Send + 'a, B: Send + 'a>(
        &'a self,
        a: BoxFuture<'a, A>,
        b: BoxFuture<'a, B>,
    ) -> BoxFuture<'a, (A, B)>;
}

/// The reason of a reqwest error, without its URL when it is hidden.
pub(crate) fn transport_error(e: reqwest::Error, hide_url: bool) -> String {
    if hide_url {
        e.without_url().to_string()
    } else {
        e.to_string()
    }
}

/// The client's settings and transport; every call goes through here.
pub(crate) struct Core<T> {
    pub http: T,
    pub base_url: String,
    pub token: String,
    /// The coordinator request timeout ([`crate::ClientBuilder::timeout`]).
    pub api_timeout: Duration,
    pub max_retries: u32,
    pub retry_base: Duration,
    pub retry_max: Duration,
    pub gpu_enabled: bool,
    pub allow_insecure: bool,
    pub transfer_timeout: Duration,
    pub print_estimates: bool,
    #[cfg_attr(not(feature = "relay"), allow(dead_code))]
    pub relay_timeout: Option<Duration>,
    /// Setup jobs this client looked up, by setup key, so calls and batch
    /// items with the same packages share one request.
    pub setups: Mutex<HashMap<String, Slot>>,
}

/// A setup job of [`Core::setups`].
#[derive(Debug, Clone)]
pub(crate) enum Slot {
    /// Being looked up by another call (lookup `n`): wait for it.
    Pending(u64),
    /// Its id, and the setup jobs passed over on the way ([`Ready::skipped`]).
    Ready(String, Vec<String>),
    /// Lookup `n` failed with this error: the calls that waited on it get
    /// it; a later call looks up again.
    Failed(u64, Error),
}

/// What a setup job is to a GPU job that would wait on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SetupUse {
    /// Queued or running (lost and preempted included: the coordinator
    /// queues those again), or succeeded with its packages stored.
    Live,
    /// Failed, cancelled or gone.
    Dead,
    /// Succeeded, but the packages it stored were deleted since.
    Emptied,
}

/// Numbers [`Slot::Pending`] lookups, so a waiter takes only its own
/// lookup's error.
static LOOKUPS: AtomicU64 = AtomicU64::new(1);

/// A GPU job's body and its setup job's id ("" when none).
pub(crate) struct Ready {
    body: Map<String, Value>,
    setup: String,
    /// The packages the body installs, when it has any: to find the setup
    /// job a job stored under this key waits on.
    pkgs: Option<Pkgs>,
    /// Setup jobs for these packages passed over on the way to `setup`
    /// (their keys, `pgr-setup:<sha256>` and `:2`, all have records): they
    /// failed, were cancelled or are gone, or they succeeded but their
    /// packages were deleted since. A job stored under this key may still
    /// wait on one of them, sent before it ended (see
    /// [`Core::resend_after_setup`]).
    skipped: Vec<String>,
}

/// A GPU job's package set, its project, and its body before the packages
/// were added.
pub(crate) struct Pkgs {
    ps: gpu_setup::PackageSet,
    project: String,
    base: Map<String, Value>,
}

/// A download's `.part` file, removed when this is dropped while it still
/// names one: the call's own error paths remove it first (off the async
/// executor), so this is only the fallback for a dropped call, a plain
/// best-effort removal.
struct PartFile(Option<std::path::PathBuf>);

impl Drop for PartFile {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Removes a [`Slot::Pending`] whose lookup ended without an answer (a
/// dropped future), so a waiting call looks up itself.
struct PendingSlot<'a> {
    map: &'a Mutex<HashMap<String, Slot>>,
    key: String,
    n: u64,
    done: bool,
}

impl Drop for PendingSlot<'_> {
    fn drop(&mut self) {
        if !self.done {
            let mut m = self.map.lock().unwrap_or_else(|p| p.into_inner());
            if matches!(m.get(&self.key), Some(Slot::Pending(n)) if *n == self.n) {
                m.remove(&self.key);
            }
        }
    }
}

/// Lets other futures of the same task run once (a batch's async workers
/// share one task).
struct YieldOnce(bool);

impl Future for YieldOnce {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            return Poll::Ready(());
        }
        self.0 = true;
        cx.waker().wake_by_ref();
        Poll::Pending
    }
}

/// What [`Core::follow`] collects while it waits.
struct Drain<'a> {
    out: String,
    seq: i64,
    truncated: bool,
    max: usize,
    on_log: Option<LogSink<'a>>,
}

impl<T: Transport> Core<T> {
    // -- transport ---------------------------------------------------------

    pub async fn request(
        &self,
        method: Method,
        path_and_query: &str,
        body: Option<&Value>,
    ) -> Result<Value> {
        Ok(self
            .exchange(method, path_and_query, body, Call::default())
            .await?
            .0)
    }

    /// The decoded answer, and whether it was a replay of an idempotency
    /// key. A request with a key (a job submit) is retried like a GET, since
    /// a repeat cannot make a second job; its 2xx must be a job (an object
    /// with an `id`), and one that is not (empty, `null`, ...) is a `decode`
    /// error, retried with the same key. With a deadline, each try is cut
    /// short at it, and no retry waits past it.
    async fn exchange(
        &self,
        method: Method,
        path_and_query: &str,
        body: Option<&Value>,
        call: Call<'_>,
    ) -> Result<(Value, bool)> {
        let url = format!("{}/v1{}", self.base_url, path_and_query);
        let key = call.key;
        let safe = method == Method::GET || key.is_some() || call.idempotent;
        let statuses = if key.is_some() || call.idempotent {
            KEYED_RETRY_STATUSES
        } else {
            RETRY_STATUSES
        };
        let data = body.map(|b| Bytes::from(serde_json::to_vec(b).expect("json value serializes")));
        let mut attempt: u32 = 0;
        loop {
            let left = match call.deadline {
                None => None,
                Some(d) => match d.checked_duration_since(Instant::now()) {
                    Some(l) if !l.is_zero() => Some(l.max(Duration::from_millis(1))),
                    _ => {
                        return Err(Error::new(
                            0,
                            "connection",
                            "the wait ran out before the request was sent",
                        ))
                    }
                },
            };
            let mut headers = vec![
                header("Authorization", format!("Bearer {}", self.token)),
                header("Accept", "application/json"),
            ];
            if let Some(k) = key {
                headers.push(header(IDEMPOTENCY_HEADER, k));
            }
            if data.is_some() {
                headers.push(header("Content-Type", "application/json"));
            }
            let req = Request {
                method: method.clone(),
                url: url.clone(),
                headers,
                body: data.clone(),
                kind: Kind::Api,
                timeout: left,
            };
            let (err, retryable, retry_after) = match self.http.send(req).await {
                Ok(resp) => {
                    let status = resp.status;
                    let read_header = |name: &str| {
                        resp.headers
                            .get(name)
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_string)
                    };
                    let retry_after = read_header("Retry-After")
                        .as_deref()
                        .and_then(parse_retry_after);
                    let replayed = read_header(REPLAYED_HEADER)
                        .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"));
                    if (300..400).contains(&status) {
                        return Err(redirect_refused(status, &url, read_header("Location")));
                    }
                    if (200..300).contains(&status) {
                        let v = if resp.body.is_empty() {
                            Ok(Value::Null)
                        } else {
                            serde_json::from_slice::<Value>(&resp.body)
                                .map_err(|e| Error::new(status, "decode", e.to_string()))
                        };
                        match v {
                            // A submit's answer must name the job: one that
                            // does not may still have been stored, so it is
                            // asked again with the same key.
                            Ok(v)
                                if key.is_some() && !v.get("id").is_some_and(Value::is_string) =>
                            {
                                (
                                    Error::new(
                                        status,
                                        "decode",
                                        "the submit's answer names no job (no id)",
                                    ),
                                    true,
                                    None,
                                )
                            }
                            Ok(v) => return Ok((v, replayed)),
                            Err(e) if key.is_some() => (e, true, None),
                            Err(e) => return Err(e),
                        }
                    } else {
                        let err = Error::from_body(status, &resp.body);
                        let retryable = statuses.contains(&status)
                            && (safe || status == 429)
                            && !NO_RETRY_CODES.contains(&err.code.as_str());
                        (err, retryable, retry_after)
                    }
                }
                // A failed send or body read is a connection error: retried for
                // GET, keyed submits and cancels only, like the Python SDK.
                Err(e) => {
                    let err = Error::new(0, "connection", e);
                    if !safe {
                        return Err(err);
                    }
                    (err, true, None)
                }
            };
            if !retryable || attempt >= self.max_retries {
                return Err(err);
            }
            let wait = retry_wait(self.retry_base, self.retry_max, attempt, retry_after);
            if !before(call.deadline, wait) {
                return Err(err);
            }
            event!(
                warn,
                method = %method,
                path = path_and_query.split('?').next().unwrap_or(""),
                status = err.status,
                code = %err.code,
                attempt = attempt + 1,
                delay_ms = wait.as_millis() as u64,
                "retrying a request"
            );
            self.http.sleep(wait).await;
            attempt += 1;
        }
    }

    async fn get_json<D: DeserializeOwned>(&self, path: &str) -> Result<D> {
        decode(self.request(Method::GET, path, None).await?)
    }

    /// A request to a presigned storage URL: no API key, no retries.
    async fn raw(
        &self,
        method: Method,
        url: &str,
        headers: Vec<(String, String)>,
        body: Option<Bytes>,
    ) -> Result<Vec<u8>> {
        let req = self.presigned(method, url, headers, body)?;
        let resp = self
            .http
            .send(req)
            .await
            .map_err(|e| Error::new(0, "connection", e))?;
        if !(200..300).contains(&resp.status) {
            return Err(storage_answer_error(&resp, url));
        }
        Ok(resp.body)
    }

    /// A request to a presigned storage URL, checked: https, or plain http to
    /// this machine (or with `allow_insecure`). Never with the API key.
    fn presigned(
        &self,
        method: Method,
        url: &str,
        headers: Vec<(String, String)>,
        body: Option<Bytes>,
    ) -> Result<Request> {
        check_presigned_url(url, self.allow_insecure)?;
        let kind = match &body {
            Some(b) => Kind::Upload(UPLOAD_MIN.max(self.transfer_timeout.saturating_add(
                Duration::from_secs(b.len() as u64 / UPLOAD_FLOOR_BYTES_PER_S),
            ))),
            None => Kind::Download,
        };
        Ok(Request {
            method,
            url: url.to_string(),
            headers,
            body,
            kind,
            timeout: None,
        })
    }

    // -- jobs --------------------------------------------------------------

    pub async fn run(
        &self,
        image: &str,
        command: &[&str],
        options: Option<Map<String, Value>>,
    ) -> Result<Job> {
        let mut body = options.unwrap_or_default();
        body.insert("image".into(), json!(image));
        body.insert("command".into(), json!(command));
        self.post_job(body, String::new(), &new_idempotency_key(), String::new())
            .await
    }

    pub async fn submit_body(
        &self,
        body: Map<String, Value>,
        idempotency_key: Option<&str>,
    ) -> Result<Job> {
        let key = match idempotency_key {
            Some(k) => check_job_key(k)?.to_string(),
            None => new_idempotency_key(),
        };
        self.post_job(body, String::new(), &key, String::new())
            .await
    }

    pub async fn job_size(&self) -> Result<JobSizeInfo> {
        self.get_json("/job-size").await
    }

    pub async fn plan(&self, spec: &JobSpec) -> Result<AutoPlan> {
        let mode = spec.gpu_mode(self.gpu_enabled)?;
        spec.auto_plan(&self.job_size().await?, mode)
    }

    pub async fn submit_with(
        &self,
        spec: &JobSpec,
        on_estimate: Option<EstimateHook<'_>>,
    ) -> Result<Job> {
        let key = match spec.key() {
            Some(k) => check_job_key(k)?.to_string(),
            None => new_idempotency_key(),
        };
        self.submit_attempt(spec, on_estimate, &key).await
    }

    /// One try of a submit with `key`.
    async fn submit_attempt(
        &self,
        spec: &JobSpec,
        on_estimate: Option<EstimateHook<'_>>,
        key: &str,
    ) -> Result<Job> {
        let fut = async {
            let job = self.submit_inner(spec, on_estimate, key).await?;
            event!(
                info,
                job_id = %job.id,
                replayed = job.replayed,
                setup_job = %job.setup_job,
                "submitted a job"
            );
            Ok(job)
        };
        in_span!(fut, "pogoro.submit", auto = spec.is_auto()).await
    }

    async fn submit_inner(
        &self,
        spec: &JobSpec,
        on_estimate: Option<EstimateHook<'_>>,
        key: &str,
    ) -> Result<Job> {
        let mode = spec.gpu_mode(self.gpu_enabled)?;
        let libs = spec.cuda_libs();
        if spec.is_auto() {
            let info = self.job_size().await?;
            let plan = spec.auto_plan(&info, mode)?;
            let go = match on_estimate {
                Some(hook) => hook(&plan),
                None => {
                    if self.print_estimates {
                        eprintln!("{}", plan.describe());
                    } else {
                        event!(info, estimate = %plan.describe(), "an auto job's pick");
                    }
                    true
                }
            };
            if !go {
                return Err(Error::new(
                    0,
                    "estimate_declined",
                    "on_estimate returned false; the job was not submitted",
                ));
            }
            if !is_gpu(&plan.body) {
                if mode == Some(GpuMode::Cpu) || plan.reasons.iter().any(|r| r == "cuda_fallback") {
                    refuse_cpu(&libs)?;
                }
                return self
                    .post_job(plan.body, String::new(), key, String::new())
                    .await;
            }
            let ready = self
                .with_packages(plan.body, spec.package_list(), &libs, spec.runtime_image())
                .await?;
            if mode == Some(GpuMode::Auto) {
                return self
                    .submit_or_fall_back(
                        ready,
                        || {
                            refuse_cpu(&libs)?;
                            Ok(spec.auto_plan(&info, Some(GpuMode::Cpu))?.body)
                        },
                        key,
                    )
                    .await;
            }
            return self.post_gpu(ready, key).await;
        }
        // CPUs with the CUDA fallback: refused for a library that needs a GPU.
        let on_cpus = |info: &JobSizeInfo| {
            refuse_cpu(&libs)?;
            submit_body(&spec.on_fallback(info))
        };
        match mode {
            Some(GpuMode::Auto) => {
                let info = self.job_size().await?;
                if spec.gpu_possible(&info) {
                    let gpu = self
                        .ready(&spec.with_mode(Some(GpuMode::Gpu)), &libs)
                        .await?;
                    return self.submit_or_fall_back(gpu, || on_cpus(&info), key).await;
                }
                let why = format!("no GPU fits this job{}", spec.why_no_gpu(&info));
                event!(info, reason = %why, "running on CPUs with the CUDA fallback");
                self.post_job(on_cpus(&info)?, String::new(), key, why)
                    .await
            }
            Some(GpuMode::Cpu) => {
                // The size bounds are needed only to size the job.
                let info = if spec.sized() {
                    JobSizeInfo::default()
                } else {
                    self.job_size().await?
                };
                self.post_job(on_cpus(&info)?, String::new(), key, String::new())
                    .await
            }
            other => {
                let r = self.ready(&spec.with_mode(other), &libs).await?;
                self.post_gpu(r, key).await
            }
        }
    }

    /// The body of `spec` (its mode resolved) and the setup job that
    /// installs a GPU job's packages (none when none is needed).
    async fn ready(&self, spec: &JobSpec, libs: &[Library]) -> Result<Ready> {
        let mut bare = spec.without_packages();
        let mut body = submit_body(&bare)?;
        if !is_gpu(&body) {
            return Ok(Ready::plain(submit_body(spec)?));
        }
        // The cuda runtime has no Python: a GPU job that needs packages and
        // names no runtime or image uses the pytorch one.
        let cuda = runtime("cuda")?.image;
        let needs =
            gpu_setup::package_set(cuda, spec.package_list(), libs, spec.runtime_image(), None)
                .is_some();
        if needs && body.get("image").and_then(Value::as_str) == Some(cuda) {
            let on_pytorch = bare.default_runtime("pytorch");
            if on_pytorch != bare {
                bare = on_pytorch;
                body = submit_body(&bare)?;
            }
        }
        self.with_packages(body, spec.package_list(), libs, bare.runtime_image())
            .await
    }

    /// A GPU job's body with its packages ready, and the setup job that
    /// installs them (none when they were installed before, or none are
    /// needed). See [`crate::gpu_setup`] and [`Core::setup_for`].
    async fn with_packages(
        &self,
        body: Map<String, Value>,
        packages: &[String],
        libs: &[Library],
        known_image: bool,
    ) -> Result<Ready> {
        let image = body
            .get("image")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let arch = body.get("arch").and_then(Value::as_str);
        let Some(ps) = gpu_setup::package_set(&image, packages, libs, known_image, arch) else {
            return Ok(Ready::plain(body));
        };
        if image == runtime("cuda")?.image {
            return Err(Error::new(
                0,
                "invalid_request",
                format!(
                    "the cuda runtime has no Python, so it cannot take packages ({}); use the pytorch runtime or your own image",
                    ps.packages.join(", ")
                ),
            ));
        }
        let project = self.project_of(&body).await?;
        let p = Pkgs {
            ps,
            project,
            base: body,
        };
        let names = p.ps.artifacts();
        let wanted: Vec<(&str, Option<&str>)> = names.iter().map(|n| (n.as_str(), None)).collect();
        if self.artifacts_ready_with(&p.project, &wanted).await? {
            event!(
                info,
                packages = p.ps.packages.len(),
                "the GPU job's packages were installed before"
            );
            let body = gpu_setup::add_packages(&p.base, &p.ps, &p.project, None)?;
            return Ok(Ready {
                body,
                setup: String::new(),
                pkgs: Some(p),
                skipped: Vec::new(),
            });
        }
        let (setup, skipped) = self.setup_for(&p).await?;
        let body = gpu_setup::add_packages(&p.base, &p.ps, &p.project, Some(&setup))?;
        Ok(Ready {
            body,
            setup,
            pkgs: Some(p),
            skipped,
        })
    }

    /// How long a call waits on another call's setup lookup: enough to
    /// cover the setup submits' retries with this client's settings (each
    /// key's submit and a read, each with every try timed out and the
    /// longest backoff between them), and at least [`SETUP_WAIT`].
    fn setup_wait(&self) -> Duration {
        let tries = self.max_retries.saturating_add(1);
        let one = self
            .api_timeout
            .saturating_mul(tries)
            .saturating_add(self.retry_max.saturating_mul(self.max_retries));
        SETUP_WAIT.max(one.saturating_mul(2 * SETUP_KEYS))
    }

    fn lock_setups(&self) -> MutexGuard<'_, HashMap<String, Slot>> {
        self.setups.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The setup job for `p`, shared by every call with the same packages:
    /// its key comes from its body ([`setup_request`]), so calls, batch
    /// items, retries and other processes all replay one job. Concurrent
    /// calls on this client share one request ([`Core::setups`]): those
    /// waiting on it get its id or its error. A remembered id is read again
    /// before it is used, and dropped when its job is no use (see
    /// [`Core::setup_use`]). A setup job is never cancelled.
    async fn setup_for(&self, p: &Pkgs) -> Result<(String, Vec<String>)> {
        enum Step {
            Claim(u64),
            Wait,
            Reuse(String, Vec<String>),
            Fail(Error),
            Alone,
        }
        let (body, key) = setup_request(p)?;
        let since = Instant::now();
        let patience = self.setup_wait();
        // The lookup this call waits on.
        let mut waiting: Option<u64> = None;
        loop {
            let step = {
                let mut m = self.lock_setups();
                let step = match m.get(&key) {
                    Some(Slot::Pending(n)) if since.elapsed() < patience => {
                        waiting = Some(*n);
                        Step::Wait
                    }
                    Some(Slot::Pending(_)) => Step::Alone,
                    Some(Slot::Ready(id, skipped)) => Step::Reuse(id.clone(), skipped.clone()),
                    Some(Slot::Failed(n, e)) if waiting == Some(*n) => Step::Fail(e.clone()),
                    // None, or a failure from before this call.
                    _ => Step::Claim(LOOKUPS.fetch_add(1, Ordering::Relaxed)),
                };
                if let Step::Claim(n) = step {
                    m.insert(key.clone(), Slot::Pending(n));
                }
                step
            };
            match step {
                Step::Wait => {
                    self.http.sleep(Duration::from_millis(50)).await;
                    YieldOnce(false).await;
                }
                Step::Fail(e) => return Err(e),
                Step::Reuse(id, skipped) => {
                    if self.setup_use(&id, true, None, Some(p)).await? == SetupUse::Live {
                        event!(info, setup_job = %id, "using the setup job already looked up for these packages");
                        return Ok((id, skipped));
                    }
                    let mut m = self.lock_setups();
                    if matches!(m.get(&key), Some(Slot::Ready(i, _)) if *i == id) {
                        m.remove(&key);
                    }
                }
                Step::Claim(n) => {
                    let mut pending = PendingSlot {
                        map: &self.setups,
                        key: key.clone(),
                        n,
                        done: false,
                    };
                    let got = self.resolve_setup(p, &body, &key).await;
                    let slot = match &got {
                        Ok((id, skipped)) => Slot::Ready(id.clone(), skipped.clone()),
                        Err(e) => Slot::Failed(n, e.clone()),
                    };
                    {
                        let mut m = self.lock_setups();
                        if matches!(m.get(&key), Some(Slot::Pending(i)) if *i == n) {
                            m.insert(key.clone(), slot);
                        }
                    }
                    pending.done = true;
                    return got;
                }
                Step::Alone => return self.resolve_setup(p, &body, &key).await,
            }
        }
    }

    /// Submit the setup job under `key`, then `{key}:2` and `{key}:3` while
    /// the job each one names is no use ([`Core::setup_use`]): it failed,
    /// was cancelled or is gone, or it succeeded but the packages it stored
    /// were deleted since. Its id and those of the ones passed over, or
    /// `setup_failed` naming the last one.
    async fn resolve_setup(
        &self,
        p: &Pkgs,
        body: &Map<String, Value>,
        key: &str,
    ) -> Result<(String, Vec<String>)> {
        let mut last = String::new();
        let mut skipped = Vec::new();
        for n in 1..=SETUP_KEYS {
            let k = if n == 1 {
                key.to_string()
            } else {
                format!("{key}:{n}")
            };
            let j = self
                .post_job(body.clone(), String::new(), &k, String::new())
                .await?;
            let state = self.setup_use(&j.id, j.replayed, Some(&j), Some(p)).await?;
            if state == SetupUse::Live {
                event!(
                    info,
                    setup_job = %j.id,
                    replayed = j.replayed,
                    "the setup job that installs the GPU job's packages"
                );
                return Ok((j.id, skipped));
            }
            // A job stored under the caller's key may wait on this one, sent
            // before it ended or lost its packages: the reused-key resend
            // tries it.
            skipped.push(j.id.clone());
            event!(warn, setup_job = %j.id, "the setup job for these packages is no use (it failed, was cancelled, or its packages are gone); trying the next key");
            last = j.id;
        }
        let mut e = Error::new(
            0,
            SETUP_FAILED,
            format!("the setup job that installs this GPU job's packages ({last}) failed, was cancelled, or succeeded but its packages were deleted since, and so did the ones before it; its output says why"),
        );
        e.details.insert("setup_job".into(), json!(last));
        Err(e)
    }

    /// Whether setup job `id` is of use to wait on: not when it failed, was
    /// cancelled or is gone (404), nor, with `stored` (the packages it
    /// installs, found missing before this lookup), when it succeeded but
    /// they are not stored (deleted since): a GPU job sent after it would
    /// find no packages. Lost and preempted are of use: the coordinator
    /// queues those jobs again ([`setup_ended`]). A new job's own answer
    /// says; a replayed or remembered one is read again. A read (of the job,
    /// or of the packages) that still fails after its retries is returned as
    /// it is, never taken for dead.
    async fn setup_use(
        &self,
        id: &str,
        read: bool,
        answer: Option<&Job>,
        stored: Option<&Pkgs>,
    ) -> Result<SetupUse> {
        let job = match (read, answer) {
            (false, Some(j)) => j.clone(),
            _ => match self.get(id).await {
                Ok(j) => j,
                Err(e) if e.status == 404 => return Ok(SetupUse::Dead),
                Err(e) => return Err(e),
            },
        };
        if !job.succeeded() {
            return Ok(if setup_ended(&job) {
                SetupUse::Dead
            } else {
                SetupUse::Live
            });
        }
        let Some(p) = stored else {
            return Ok(SetupUse::Live);
        };
        let names = p.ps.artifacts();
        let wanted: Vec<(&str, Option<&str>)> = names.iter().map(|n| (n.as_str(), None)).collect();
        let ready = self.artifacts_ready_with(&p.project, &wanted).await?;
        if ready {
            return Ok(SetupUse::Live);
        }
        event!(warn, setup_job = %id, "the setup job succeeded, but the packages it stored are gone");
        Ok(SetupUse::Emptied)
    }

    /// The body's `project_id`, else your account's default project.
    async fn project_of(&self, body: &Map<String, Value>) -> Result<String> {
        match body.get("project_id").filter(|p| !p.is_null()) {
            Some(p) => Ok(value_str(p)),
            None => self.default_project_id().await,
        }
    }

    /// Whether every named artifact (`v1`) exists in the project and its
    /// file was written (a job's output is listed from the moment the job
    /// starts). With a SHA-256 (hex) for a name, an artifact the list gives
    /// another digest for is not ready (a different file under that name),
    /// and one it gives this digest for is ready without a read.
    pub(crate) async fn artifacts_ready_with(
        &self,
        project_id: &str,
        names: &[(&str, Option<&str>)],
    ) -> Result<bool> {
        let mut found: HashMap<String, (String, Option<String>)> = HashMap::new();
        for v in self.artifact_values().await? {
            let Some(a) = artifact_from(&v) else { continue };
            let version = a.version.as_deref().unwrap_or("v1");
            let project = a.project_id.as_deref().unwrap_or(project_id);
            if version == "v1" && project == project_id {
                let digest = v
                    .get("digest")
                    .and_then(Value::as_str)
                    .filter(|d| !d.is_empty())
                    .map(str::to_ascii_lowercase);
                found.insert(a.name, (a.id, digest));
            }
        }
        for (n, sha) in names {
            let Some((id, listed)) = found.get(*n) else {
                return Ok(false);
            };
            if let (Some(sha), Some(listed)) = (sha, listed) {
                if *listed != format!("sha256:{}", sha.to_ascii_lowercase()) {
                    event!(warn, artifact = %n, "a stored artifact has another digest; sending the file again");
                    return Ok(false);
                }
                continue;
            }
            if !self.artifact_stored(id).await? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Whether artifact `id`'s file was written, by reading its first byte.
    /// Only a clear answer is "no": a 404 for its URL, or a 404 (or S3's
    /// `NoSuchKey`) from storage; 416 is an empty file, which is stored. A
    /// failure that may pass (no answer, 429, a 5xx) is tried again like a
    /// read, with a fresh URL, then returned, as is any other answer: taking
    /// it for "not stored" would send a GPU job that waits on a setup job its
    /// key's stored body does not name.
    async fn artifact_stored(&self, id: &str) -> Result<bool> {
        let path = format!("/artifacts/{}/get", enc(id));
        let mut attempt = 0;
        loop {
            let v = match self.request(Method::GET, &path, None).await {
                Ok(v) => v,
                Err(e) if e.status == 404 => return Ok(false),
                // The request itself retries 429, 502, 503 and 504; a 500
                // is tried again here, like a storage 5xx.
                Err(e) if e.status == 500 && attempt < self.max_retries => {
                    let wait = retry_wait(self.retry_base, self.retry_max, attempt, None);
                    self.http.sleep(wait).await;
                    attempt += 1;
                    continue;
                }
                Err(e) => return Err(e),
            };
            let Some(url) = v
                .get("url")
                .and_then(Value::as_str)
                .filter(|u| !u.is_empty())
            else {
                return Err(Error::new(
                    0,
                    "decode",
                    format!("artifact {id}: the server gave no URL for it"),
                ));
            };
            // One byte is enough.
            let range = vec![header("Range", "bytes=0-0")];
            let e = match self.raw(Method::GET, url, range, None).await {
                Ok(_) => return Ok(true),
                Err(e) => e,
            };
            let code = e.details.get("storage_code").and_then(Value::as_str);
            match e.status {
                416 => return Ok(true),
                404 => return Ok(false),
                403 if code == Some("NoSuchKey") => return Ok(false),
                _ => {}
            }
            let passing = e.status == 429
                || (500..600).contains(&e.status)
                || (e.status == 0 && e.code == "connection");
            if !passing || attempt >= self.max_retries {
                return Err(e);
            }
            let wait = retry_wait(self.retry_base, self.retry_max, attempt, None);
            event!(warn, artifact = %id, status = e.status, attempt = attempt + 1, "retrying a stored-file check");
            self.http.sleep(wait).await;
            attempt += 1;
        }
    }

    async fn post_job(
        &self,
        body: Map<String, Value>,
        setup_job: String,
        key: &str,
        fallback: String,
    ) -> Result<Job> {
        let call = Call {
            key: Some(key),
            ..Call::default()
        };
        let (v, replayed) = self
            .exchange(Method::POST, "/jobs", Some(&Value::Object(body)), call)
            .await?;
        let mut job: Job = decode(v)?;
        job.fallback = fallback;
        job.setup_job = setup_job;
        job.replayed = replayed;
        Ok(job)
    }

    /// Submit a body from [`Core::ready`] (a GPU job, or a CPU one with no
    /// setup job). `idempotency_key_reused` may mean an earlier call (or an
    /// earlier try of a batch item) with this key stored this job as the
    /// packages stood then (waiting on its setup job, or not): see
    /// [`Core::resend_after_setup`]. (A fresh random key never answers it.)
    async fn post_gpu(&self, gpu: Ready, key: &str) -> Result<Job> {
        match self
            .post_job(gpu.body.clone(), gpu.setup.clone(), key, String::new())
            .await
        {
            Err(e) if e.idempotency_key_reused() => self.resend_after_setup(&gpu, key, e).await,
            // A plain (CPU) body goes through here too: only a GPU body's
            // answer can be the old CPU fallback.
            other if is_gpu(&gpu.body) => other.map(cpu_replay),
            other => other,
        }
    }

    /// A GPU submit answered `idempotency_key_reused`: an earlier call with
    /// the key may have stored this job as the packages stood then, so the
    /// other forms of its body are sent (the caller's own body with only
    /// `after` changed), each of which can only replay the stored job or be
    /// refused as reused again: the key has a record, so it makes no new job.
    /// - Sent waiting on a setup job (`after`): the same body without it,
    ///   for a job sent when the packages were stored; then after each setup
    ///   job passed over on the way ([`Ready::skipped`]: dead, or emptied of
    ///   its packages), for a job sent before that one ended. At most
    ///   [`SETUP_KEYS`] POSTs.
    /// - Sent without one (the packages are stored): the body that waits on
    ///   each setup job an earlier call may have waited on
    ///   ([`Core::resend_after_stored_setups`]).
    ///
    /// `reused` (the first error) is returned when there is nothing to send,
    /// or all that is sent is refused as reused too; a request that fails on
    /// the way returns its own error.
    async fn resend_after_setup(&self, gpu: &Ready, key: &str, reused: Error) -> Result<Job> {
        let Some(p) = gpu.pkgs.as_ref() else {
            return Err(reused);
        };
        if gpu.setup.is_empty() {
            return match self.resend_after_stored_setups(p, key).await? {
                Some(j) => Ok(j),
                None => Err(reused),
            };
        }
        let tries = std::iter::once(None).chain(gpu.skipped.iter().map(|s| Some(s.as_str())));
        for after in tries.take(SETUP_KEYS as usize) {
            if let Some(j) = self.resend_after(p, key, after).await? {
                return Ok(j);
            }
        }
        Err(reused)
    }

    /// For [`Core::resend_after_setup`], a body sent with no setup job: the
    /// body after this client's setup job for the packages, then after the
    /// one each setup key replays, `pgr-setup:<sha256>`, `:2`, `:3`, a dead
    /// one included (the earlier call may have sent its job before it
    /// ended). The API has no lookup by key, so finding each one submits
    /// the setup job's own body under its key. The walk goes on only past a
    /// setup job that failed, was cancelled or is gone: it ends at a key that
    /// makes a job (no earlier call can have waited on it; it is left to
    /// run, its output is the package cache), and after one that is queued,
    /// running (lost and preempted included) or succeeded, as 0.4.2 did, so
    /// a lookup never submits `:n+1` past a live `:n`.
    ///
    /// At most [`SETUP_KEYS`] setup POSTs, as many status reads, and one
    /// POST under `key` per distinct setup job found (so at most
    /// `SETUP_KEYS + 1`, with this client's own). A failed request (past its
    /// retries) is returned as the error: the job may still be stored, so
    /// it is not taken for "none".
    async fn resend_after_stored_setups(&self, p: &Pkgs, key: &str) -> Result<Option<Job>> {
        let (body, setup_key) = setup_request(p)?;
        let mut tried: Vec<String> = Vec::new();
        let mine = match self.lock_setups().get(&setup_key) {
            Some(Slot::Ready(id, _)) => Some(id.clone()),
            _ => None,
        };
        if let Some(id) = mine {
            if let Some(j) = self.resend_after(p, key, Some(&id)).await? {
                return Ok(Some(j));
            }
            tried.push(id);
        }
        for n in 1..=SETUP_KEYS {
            let k = if n == 1 {
                setup_key.clone()
            } else {
                format!("{setup_key}:{n}")
            };
            let j = match self
                .post_job(body.clone(), String::new(), &k, String::new())
                .await
            {
                Ok(j) => j,
                Err(e) if e.idempotency_key_reused() => return Ok(None),
                Err(e) => return Err(e),
            };
            if !j.replayed {
                event!(warn, setup_job = %j.id, "no setup job was stored for these packages; the one just made is left to run");
                return Ok(None);
            }
            if !tried.contains(&j.id) {
                if let Some(found) = self.resend_after(p, key, Some(&j.id)).await? {
                    return Ok(Some(found));
                }
                tried.push(j.id.clone());
            }
            // Only past a dead one: walking past one that succeeded would
            // submit the next setup key, which makes a setup job when it has
            // no record, and uses up a key a later call may need.
            let dead = match self.get(&j.id).await {
                Ok(now) => setup_ended(&now),
                Err(e) if e.status == 404 => true,
                Err(e) => return Err(e),
            };
            if !dead {
                return Ok(None);
            }
        }
        Ok(None)
    }

    /// The caller's body with `after` set to `setup` (or none), under `key`,
    /// whose record is known: the stored job's replay, or None when it is
    /// refused as reused too.
    async fn resend_after(&self, p: &Pkgs, key: &str, setup: Option<&str>) -> Result<Option<Job>> {
        let body = gpu_setup::add_packages(&p.base, &p.ps, &p.project, setup)?;
        let id = setup.unwrap_or_default().to_string();
        match self.post_job(body, id.clone(), key, String::new()).await {
            Err(again) if again.idempotency_key_reused() => Ok(None),
            Err(e) => Err(e),
            Ok(j) => {
                event!(info, setup_job = %id, "the key names this job, as an earlier call stored it");
                Ok(Some(j))
            }
        }
    }

    /// Submit a GPU job; if the coordinator refuses it for a GPU reason (no
    /// GPU hosts, account not verified for GPUs), submit the CPU fallback
    /// instead, with the same key: a refused submit stores nothing, so the
    /// key is free. A setup job already sent is left to run. When the GPU
    /// submit answers `idempotency_key_reused`, the key may name this job's
    /// CPU fallback from an earlier try, so the CPU body is sent with it too;
    /// if that is refused as well, the key may name the GPU job waiting on
    /// its setup job ([`Core::resend_after_setup`]); else the first error is
    /// returned.
    async fn submit_or_fall_back(
        &self,
        gpu: Ready,
        cpu_body: impl FnOnce() -> Result<Map<String, Value>>,
        key: &str,
    ) -> Result<Job> {
        let e = match self
            .post_job(gpu.body.clone(), gpu.setup.clone(), key, String::new())
            .await
        {
            Err(e) if gpu_refused(&e) || e.idempotency_key_reused() => e,
            other if is_gpu(&gpu.body) => return other.map(cpu_replay),
            other => return other,
        };
        let reused = e.idempotency_key_reused();
        let cpu = match cpu_body() {
            Ok(body) => {
                let why = if reused {
                    "this idempotency key already names the CPU fallback of this job".to_string()
                } else {
                    format!("the GPU job was refused ({})", e.message)
                };
                event!(info, reason = %why, "running on CPUs with the CUDA fallback");
                self.post_job(body, String::new(), key, why).await
            }
            Err(_) if reused => Err(e.clone()),
            Err(r) if r.code == GPU_REQUIRED => {
                let mut err = Error::new(
                    0,
                    GPU_REQUIRED,
                    format!("the GPU job was refused ({}), and {}", e.message, r.message),
                );
                err.details = r.details;
                return Err(err);
            }
            Err(r) => return Err(r),
        };
        match cpu {
            Err(again) if again.idempotency_key_reused() => {
                if reused {
                    self.resend_after_setup(&gpu, key, e).await
                } else {
                    Err(e)
                }
            }
            other => other,
        }
    }

    /// A finished job's result with what the SDK knows of the submit, and,
    /// when the job failed after its setup job failed, the setup job's output
    /// first, since that is where the reason is.
    async fn finish(&self, job: &Job, mut r: Invocation) -> Invocation {
        r.job.fallback = job.fallback.clone();
        r.job.setup_job = job.setup_job.clone();
        r.job.replayed = job.replayed;
        if job.setup_job.is_empty() || r.ok() {
            return r;
        }
        let Ok(setup) = self.get(&job.setup_job).await else {
            return r;
        };
        if setup.succeeded() {
            return r;
        }
        let Ok(text) = self.output(&job.setup_job).await else {
            return r;
        };
        r.output = format!(
            "pogoro: the setup job {} that installs this job's packages {}:\n{text}\n{}",
            job.setup_job, setup.status, r.output
        );
        r
    }

    pub async fn invoke(&self, spec: &JobSpec, mut opts: InvokeOptions<'_>) -> Result<Invocation> {
        let job = self.submit_with(spec, opts.on_estimate.take()).await?;
        let r = self.follow(&job.id, opts).await?;
        Ok(self.finish(&job, r).await)
    }

    pub async fn follow(&self, job_id: &str, opts: InvokeOptions<'_>) -> Result<Invocation> {
        self.follow_job(job_id, opts, true).await
    }

    /// [`Core::follow`]; `cancel` false never cancels the job (one a batch
    /// got as a replay).
    async fn follow_job(
        &self,
        job_id: &str,
        opts: InvokeOptions<'_>,
        cancel: bool,
    ) -> Result<Invocation> {
        in_span!(
            self.follow_inner(job_id, opts, cancel),
            "pogoro.follow",
            job_id = %job_id
        )
        .await
    }

    async fn follow_inner(
        &self,
        job_id: &str,
        opts: InvokeOptions<'_>,
        cancel: bool,
    ) -> Result<Invocation> {
        let limit = opts.max_cost_usd.map(|usd| (usd * 1e6).round() as i64);
        let mut drain = Drain {
            out: String::new(),
            seq: 0,
            truncated: false,
            max: opts.max_output_bytes,
            on_log: opts.on_log,
        };
        let wait = WaitOptions {
            timeout: opts.timeout,
            ..WaitOptions::default()
        };
        let waited = self
            .wait_loop(
                job_id,
                wait,
                limit,
                &mut |_: &Job| {},
                Some(&mut drain),
                cancel,
            )
            .await;
        let job = match waited {
            Ok(j) => j,
            Err(e) => {
                // Only a wait that ran out cancels the job (a job over its
                // cost limit was cancelled already). An error reading the job
                // (401, 403, 404, ...) leaves it as it is.
                if e.code == "wait_timeout" && cancel {
                    self.cancel_quietly(job_id).await;
                }
                return Err(e);
            }
        };
        // The last lines can land after the final status.
        self.drain(job_id, &mut drain, None).await;
        Ok(Invocation {
            job,
            output: drain.out,
            truncated: drain.truncated,
        })
    }

    /// Read the log lines after `d.seq` into `d`, until a page brings
    /// nothing new (or `deadline` passes). Logs are best effort: a failed
    /// log read must never cancel or fail the job.
    async fn drain(&self, job_id: &str, d: &mut Drain<'_>, deadline: Option<Instant>) {
        let mut buf = VecDeque::new();
        loop {
            if deadline.is_some_and(|t| Instant::now() >= t) {
                return;
            }
            let path = format!("/jobs/{}/logs?after_seq={}&limit=500", enc(job_id), d.seq);
            let call = Call {
                deadline,
                ..Call::default()
            };
            let Ok(page) = self
                .exchange(Method::GET, &path, None, call)
                .await
                .and_then(|(v, _)| decode::<LogPage>(v))
            else {
                return;
            };
            if !take_page(page, &mut d.seq, &mut buf) {
                return;
            }
            for chunk in buf.drain(..) {
                if let Some(f) = d.on_log.as_mut() {
                    f(&chunk.text);
                }
                d.out.push_str(&chunk.text);
                if d.out.len() > d.max {
                    let mut cut = d.out.len() - d.max;
                    while !d.out.is_char_boundary(cut) {
                        cut += 1;
                    }
                    d.out.drain(..cut);
                    d.truncated = true;
                }
            }
        }
    }

    pub async fn cancel_quietly(&self, job_id: &str) {
        let _ = self.cancel(job_id).await;
    }

    pub async fn get(&self, job_id: &str) -> Result<Job> {
        self.get_job(job_id, None).await
    }

    /// A job read, each try cut short at `deadline`.
    async fn get_job(&self, job_id: &str, deadline: Option<Instant>) -> Result<Job> {
        let call = Call {
            deadline,
            ..Call::default()
        };
        let path = format!("/jobs/{}", enc(job_id));
        decode(self.exchange(Method::GET, &path, None, call).await?.0)
    }

    /// Cancel a job. Cancelling twice is harmless, so a cancel is retried
    /// like a read.
    pub async fn cancel(&self, job_id: &str) -> Result<()> {
        let call = Call {
            idempotent: true,
            ..Call::default()
        };
        let path = format!("/jobs/{}/cancel", enc(job_id));
        self.exchange(Method::POST, &path, None, call)
            .await
            .map(|_| ())
    }

    pub async fn list(&self, limit: u32) -> Result<Vec<Job>> {
        let v = self
            .request(Method::GET, &format!("/jobs?limit={limit}"), None)
            .await?;
        // `"jobs": null` is an empty list.
        decode(
            v.get("jobs")
                .filter(|j| !j.is_null())
                .cloned()
                .unwrap_or(Value::Array(vec![])),
        )
    }

    pub async fn wait_with<F: FnMut(&Job) + ?Sized>(
        &self,
        job_id: &str,
        opts: WaitOptions,
        max_cost_micros: Option<i64>,
        on_poll: &mut F,
    ) -> Result<Job> {
        let fut = self.wait_loop(job_id, opts, max_cost_micros, on_poll, None, true);
        in_span!(fut, "pogoro.wait", job_id = %job_id).await
    }

    /// Poll until the job is terminal, calling `on_poll` and, for
    /// [`Core::follow`], reading the logs after each read. A read that fails
    /// for a passing reason (a connection error, 429, 5xx: past the request's
    /// own retries) is tried again, with backoff, until the deadline; any
    /// other error is returned at once. Each read is cut short at the
    /// deadline. A job over its cost limit is cancelled unless `cancel` is
    /// false.
    async fn wait_loop<F: FnMut(&Job) + ?Sized>(
        &self,
        job_id: &str,
        opts: WaitOptions,
        max_cost_micros: Option<i64>,
        on_poll: &mut F,
        mut drain: Option<&mut Drain<'_>>,
        cancel: bool,
    ) -> Result<Job> {
        // A timeout too long to add is no deadline.
        let deadline = Instant::now().checked_add(opts.timeout);
        let mut poll = opts.poll.min(opts.max_poll);
        loop {
            let job = match self.get_job(job_id, deadline).await {
                Ok(j) => j,
                Err(e) if transient(&e) => {
                    event!(
                        warn,
                        job_id = %job_id,
                        status = e.status,
                        code = %e.code,
                        "reading the job failed; trying again"
                    );
                    let now = Instant::now();
                    if deadline.is_some_and(|d| now >= d) {
                        let mut t = Error::new(
                            0,
                            "wait_timeout",
                            format!(
                                "job {job_id}: the wait ran out while the job could not be read ({e})"
                            ),
                        );
                        t.details.insert("job_id".into(), json!(job_id));
                        t.details.insert("last_error".into(), json!(e.to_string()));
                        return Err(t);
                    }
                    self.http.sleep(nap(poll, deadline, now)).await;
                    poll = next_poll(poll, &opts);
                    continue;
                }
                Err(e) => return Err(e),
            };
            on_poll(&job);
            if let Some(d) = drain.as_deref_mut() {
                self.drain(job_id, d, deadline).await;
            }
            if job.done() {
                event!(info, job_id = %job_id, status = %job.status, "the job ended");
                return Ok(job);
            }
            if let Some(limit) = max_cost_micros.filter(|l| job.cost_micros() > *l) {
                event!(
                    warn,
                    job_id = %job_id,
                    cost_micros = job.cost_micros(),
                    limit_micros = limit,
                    "a job is over its cost limit"
                );
                if cancel {
                    self.cancel_quietly(job_id).await;
                }
                let mut e = Error::new(
                    0,
                    "budget_exceeded",
                    format!(
                        "job {job_id} reached {}, over the {} limit; {}",
                        format_usd(job.cost_micros()),
                        format_usd(limit),
                        if cancel {
                            "it was cancelled"
                        } else {
                            "it was made by an earlier call, so it was left running"
                        }
                    ),
                );
                e.details.insert("job_id".into(), json!(job_id));
                e.details
                    .insert("cost_micros".into(), json!(job.cost_micros()));
                e.details.insert("limit_micros".into(), json!(limit));
                return Err(e);
            }
            let now = Instant::now();
            if deadline.is_some_and(|d| now >= d) {
                let mut t = Error::new(
                    0,
                    "wait_timeout",
                    format!("job {job_id} still {}", job.status),
                );
                t.details.insert("job_id".into(), json!(job_id));
                return Err(t);
            }
            self.http.sleep(nap(poll, deadline, now)).await;
            poll = next_poll(poll, &opts);
        }
    }

    pub async fn page(
        &self,
        job_id: &str,
        after_seq: i64,
        limit: u32,
        part: Option<u32>,
    ) -> Result<LogPage> {
        let mut path = format!(
            "/jobs/{}/logs?after_seq={after_seq}&limit={limit}",
            enc(job_id)
        );
        if let Some(p) = part {
            path.push_str(&format!("&part={p}"));
        }
        self.get_json(&path).await
    }

    pub async fn output(&self, job_id: &str) -> Result<String> {
        let (mut s, mut seq, mut buf) = (String::new(), 0, VecDeque::new());
        while take_page(self.page(job_id, seq, 500, None).await?, &mut seq, &mut buf) {
            for c in buf.drain(..) {
                s.push_str(&c.text);
            }
        }
        Ok(s)
    }

    // -- many jobs -----------------------------------------------------------

    /// One worker of [`Batch`]: takes the next item until none is left or the
    /// batch stops. The blocking client runs each worker on a thread, the
    /// async client runs them all at once in one task.
    pub async fn run_worker(&self, batch: &Batch<'_>) {
        loop {
            let i = batch.next.fetch_add(1, Ordering::SeqCst);
            if i >= batch.specs.len() || batch.lock().stop.is_some() {
                return;
            }
            match self.run_one(i, batch).await {
                Ok(None) => {}
                Ok(Some(r)) => {
                    if let Some(f) = &batch.opts.on_done {
                        f(i, &r);
                    }
                    let mut st = batch.lock();
                    st.spent += r.cost_micros();
                    if let Some(l) = batch.limit.filter(|l| st.spent > *l) {
                        // The cost limit stops the batch and is the error
                        // returned, even after an item's error had stopped
                        // it (as in the other SDKs); the first time only.
                        if !st.cancel_live {
                            let mut e = Error::new(
                                0,
                                "budget_exceeded",
                                format!(
                                    "the jobs cost {}, over the {} limit; the rest were not started and the running ones were cancelled",
                                    format_usd(st.spent),
                                    format_usd(l)
                                ),
                            );
                            e.details.insert("job_id".into(), json!(r.job.id));
                            e.details.insert("cost_micros".into(), json!(st.spent));
                            e.details.insert("limit_micros".into(), json!(l));
                            st.stop = Some(e);
                        }
                        st.cancel_live = true;
                    }
                    st.results[i] = Some(Ok(r));
                }
                Err(e) => {
                    let mut st = batch.lock();
                    if batch.keep_errors {
                        st.results[i] = Some(Err(e));
                    } else if st.stop.is_none() {
                        st.stop = Some(e);
                    }
                }
            }
            // Only the batch's cost limit cancels the other items' jobs; an
            // item's error stops new submits and lets the running ones end.
            let ids: Vec<String> = {
                let st = batch.lock();
                if st.cancel_live {
                    st.live.iter().cloned().collect()
                } else {
                    vec![]
                }
            };
            for id in ids {
                self.cancel_quietly(&id).await;
            }
        }
    }

    /// One item of a batch: None when it was stopped before it started.
    async fn run_one(&self, i: usize, batch: &Batch<'_>) -> Result<Option<Invocation>> {
        let spec = &batch.specs[i];
        let opts = &batch.opts;
        // One key for every try of this item: a refused submit is not stored,
        // so trying it again with the same key is a new submit.
        let key = match spec.key() {
            Some(k) => check_job_key(k)?.to_string(),
            None => new_idempotency_key(),
        };
        let mut delay = Duration::from_secs(1);
        // A submit that keeps failing for a passing reason (past its own
        // retries) is tried again, with the same key, for as long as the job
        // could wait.
        let until = Instant::now().checked_add(opts.timeout);
        let job = loop {
            if batch.lock().stop.is_some() {
                return Ok(None);
            }
            let hook = opts
                .on_estimate
                .as_ref()
                .map(|f| Box::new(move |p: &AutoPlan| f(i, p)) as EstimateHook<'_>);
            match self.submit_attempt(spec, hook, &key).await {
                Ok(job) => break job,
                // A slot frees when one of ours ends.
                Err(e) if e.key_limit() == Some("concurrent_jobs") && before(until, delay) => {
                    event!(
                        info,
                        delay_ms = delay.as_millis() as u64,
                        "the API key is at its limit of jobs at once; waiting for one to end"
                    );
                    self.http.sleep(delay).await;
                    delay = (delay * 2).min(Duration::from_secs(30));
                }
                Err(e) if transient(&e) && before(until, delay) => {
                    event!(
                        warn,
                        status = e.status,
                        code = %e.code,
                        delay_ms = delay.as_millis() as u64,
                        "a submit failed; trying again with the same key"
                    );
                    self.http.sleep(delay).await;
                    delay = (delay * 2).min(Duration::from_secs(30));
                }
                Err(e) => return Err(e),
            }
        };
        // A replayed job was made by an earlier call (another process, a
        // redelivery): the batch never cancels it.
        let ours = !job.replayed;
        if ours {
            batch.lock().live.insert(job.id.clone());
        }
        let r = self
            .follow_job(
                &job.id,
                InvokeOptions {
                    timeout: opts.timeout,
                    max_cost_usd: opts.job_max_cost_usd,
                    max_output_bytes: opts.max_output_bytes,
                    ..Default::default()
                },
                ours,
            )
            .await;
        batch.lock().live.remove(&job.id);
        Ok(Some(self.finish(&job, r?).await))
    }

    // -- account and costs ---------------------------------------------------

    pub async fn whoami(&self) -> Result<Value> {
        self.request(Method::GET, "/whoami", None).await
    }

    pub async fn key_usage(&self) -> Result<Map<String, Value>> {
        Ok(self
            .whoami()
            .await?
            .get("key")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default())
    }

    pub async fn list_keys(&self) -> Result<Vec<Value>> {
        let v = self.request(Method::GET, "/keys", None).await?;
        Ok(v.get("keys")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default())
    }

    pub async fn create_key(
        &self,
        name: &str,
        scopes: Option<&[&str]>,
        limits: &KeyLimits,
    ) -> Result<Value> {
        let mut body = limits.body();
        body.insert("name".into(), json!(name));
        body.insert("scopes".into(), json!(scopes.unwrap_or(DEFAULT_KEY_SCOPES)));
        let v = self
            .request(Method::POST, "/keys", Some(&Value::Object(body)))
            .await?;
        Ok(or_empty(v))
    }

    pub async fn update_key(
        &self,
        key_id: &str,
        name: Option<&str>,
        limits: &KeyLimits,
    ) -> Result<Value> {
        let mut body = limits.body();
        if let Some(n) = name {
            body.insert("name".into(), json!(n));
        }
        let path = format!("/keys/{}", enc(key_id));
        let v = self
            .request(Method::PATCH, &path, Some(&Value::Object(body)))
            .await?;
        Ok(or_empty(v))
    }

    pub async fn delete_key(&self, key_id: &str) -> Result<()> {
        self.request(Method::DELETE, &format!("/keys/{}", enc(key_id)), None)
            .await
            .map(|_| ())
    }

    pub async fn billing(&self) -> Result<Value> {
        self.request(Method::GET, "/billing", None).await
    }

    pub async fn spend(&self, limit: u32) -> Result<Spend> {
        let jobs = self.list(limit).await?;
        let rows: Vec<_> = jobs
            .iter()
            .map(|j| (j.id.clone(), j.status.clone(), j.cost_micros()))
            .collect();
        Ok(Spend {
            total_micros: rows.iter().map(|r| r.2).sum(),
            jobs: rows,
        })
    }

    // -- projects and artifacts ---------------------------------------------

    pub async fn default_project_id(&self) -> Result<String> {
        let v = self.request(Method::GET, "/projects", None).await?;
        let projects = v
            .get("projects")
            .and_then(|p| p.as_array())
            .cloned()
            .unwrap_or_default();
        let id = |p: &Value| p.get("id").map(value_str);
        if let Some(p) = projects
            .iter()
            .find(|p| p.get("name").and_then(|n| n.as_str()) == Some("default"))
        {
            if let Some(i) = id(p) {
                return Ok(i);
            }
        }
        projects.first().and_then(id).ok_or_else(|| {
            Error::new(
                0,
                "no_project",
                "no project found; your account should have a default project",
            )
        })
    }

    pub async fn list_artifacts(&self) -> Result<Vec<Artifact>> {
        Ok(self
            .artifact_values()
            .await?
            .iter()
            .filter_map(artifact_from)
            .collect())
    }

    /// `GET /v1/artifacts` as it came.
    async fn artifact_values(&self) -> Result<Vec<Value>> {
        let v = self.request(Method::GET, "/artifacts", None).await?;
        Ok(v.get("artifacts")
            .and_then(|a| a.as_array())
            .cloned()
            .unwrap_or_default())
    }

    pub async fn find_artifact(
        &self,
        project_id: &str,
        name: &str,
        version: &str,
    ) -> Result<Option<String>> {
        Ok(self.list_artifacts().await?.into_iter().find_map(|a| {
            let v = a.version.as_deref().unwrap_or("v1");
            let p = a.project_id.as_deref().unwrap_or(project_id);
            (a.name == name && v == version && p == project_id).then_some(a.id)
        }))
    }

    pub async fn upload_artifact(
        &self,
        project_id: &str,
        name: &str,
        version: &str,
        data: Bytes,
    ) -> Result<String> {
        let created = self.create_artifact(project_id, name, version).await?;
        self.put_artifact(&created, data).await
    }

    /// Create `name@version` without sending its bytes: the create answer.
    pub(crate) async fn create_artifact(
        &self,
        project_id: &str,
        name: &str,
        version: &str,
    ) -> Result<Value> {
        let body = json!({"project_id": project_id, "name": name, "version": version});
        self.request(Method::POST, "/artifacts", Some(&body)).await
    }

    /// Send the bytes of an artifact made by [`Core::create_artifact`] and
    /// complete it; its id.
    pub(crate) async fn put_artifact(&self, created: &Value, data: Bytes) -> Result<String> {
        let id = created
            .get("id")
            .map(value_str)
            .ok_or_else(|| Error::new(0, "decode", "missing artifact id"))?;
        let put_url = created
            .get("put_url")
            .and_then(|u| u.as_str())
            .ok_or_else(|| Error::new(0, "decode", "missing put_url"))?;
        let above = created
            .get("multipart_above_bytes")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        if upload::wanted(above, data.len() as u64) {
            event!(info, artifact = %id, bytes = data.len(), "uploading in parts");
            self.upload_parts(&id, &data).await?;
        } else {
            // Presigned URLs carry their own authorization: never send the API token there.
            let mut headers = vec![];
            if let Some(h) = created.get("headers").and_then(|h| h.as_object()) {
                for (k, v) in h {
                    if let Some(s) = v.as_str() {
                        headers.push(header(k, s));
                    }
                }
            }
            self.raw(Method::PUT, put_url, headers, Some(data.clone()))
                .await?;
        }
        let digest = format!("sha256:{}", hex(&Sha256::digest(&data)));
        let done = json!({"digest": digest, "size_bytes": data.len()});
        self.request(
            Method::POST,
            &format!("/artifacts/{}/complete", enc(&id)),
            Some(&done),
        )
        .await?;
        Ok(id)
    }

    /// One action on `POST /v1/artifacts/{id}/multipart`.
    async fn multipart(&self, id: &str, body: Value) -> Result<Value> {
        let path = format!("/artifacts/{}/multipart", enc(id));
        self.request(Method::POST, &path, Some(&body)).await
    }

    /// Upload `data` in parts: start, then for each batch of at most 100 parts sign their
    /// URLs (each bound to the part's length and SHA-256) and PUT them one at
    /// a time with exactly the returned headers, then complete with every
    /// part's checksum and ETag. A failed part PUT is tried twice more, each
    /// time with a fresh URL; any failure aborts the upload.
    async fn upload_parts(&self, id: &str, data: &Bytes) -> Result<()> {
        let size = data.len() as u64;
        let start = self
            .multipart(id, json!({"action": "start", "size_bytes": size}))
            .await?;
        let upload_id = start
            .get("upload_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let part_size = start.get("part_size").and_then(Value::as_u64).unwrap_or(0);
        let part_count = start.get("part_count").and_then(Value::as_u64).unwrap_or(0);
        if upload_id.is_empty() || !upload::plan_fits(size, part_size, part_count) {
            let e = Error::new(
                0,
                "decode",
                "multipart start: the server's part plan does not fit the file",
            );
            if !upload_id.is_empty() {
                self.abort_parts(id, &upload_id, size).await;
            }
            return Err(e);
        }
        let result = self
            .put_parts(id, &upload_id, data, part_size, part_count)
            .await;
        if result.is_err() {
            self.abort_parts(id, &upload_id, size).await;
        }
        result
    }

    async fn put_parts(
        &self,
        id: &str,
        upload_id: &str,
        data: &Bytes,
        part_size: u64,
        part_count: u64,
    ) -> Result<()> {
        let size = data.len() as u64;
        let mut done: Vec<Value> = Vec::with_capacity(part_count as usize);
        let mut n = 1u64;
        while n <= part_count {
            let last = (n + upload::MAX_PARTS_PER_REQUEST as u64 - 1).min(part_count);
            let sums: Vec<String> = (n..=last)
                .map(|k| upload::sha256_b64(&data[upload::part_range(size, part_size, k)]))
                .collect();
            let mut signed = self.sign_parts(id, upload_id, size, n, &sums).await?;
            let mut signed_at = Instant::now();
            for (i, k) in (n..=last).enumerate() {
                // Part URLs live 15 minutes: sign the rest of the batch again
                // before the first ones could expire.
                if signed_at.elapsed() > PART_URL_REFRESH {
                    let rest = self.sign_parts(id, upload_id, size, k, &sums[i..]).await?;
                    signed.truncate(i);
                    signed.extend(rest);
                    signed_at = Instant::now();
                }
                let part = data.slice(upload::part_range(size, part_size, k));
                let etag = self
                    .put_part(id, upload_id, size, k, &sums[i], &signed[i], &part)
                    .await?;
                done.push(json!({"number": k, "sha256": sums[i], "etag": etag}));
            }
            n = last + 1;
        }
        let body = json!({"action": "complete", "size_bytes": size, "upload_id": upload_id, "parts": done});
        self.multipart(id, body).await?;
        Ok(())
    }

    /// Sign URLs for parts `first..first + sums.len()`; each answer is the
    /// part's URL and headers, in order.
    async fn sign_parts(
        &self,
        id: &str,
        upload_id: &str,
        size: u64,
        first: u64,
        sums: &[String],
    ) -> Result<Vec<(String, Vec<(String, String)>)>> {
        let parts: Vec<Value> = sums
            .iter()
            .enumerate()
            .map(|(i, s)| json!({"number": first + i as u64, "sha256": s}))
            .collect();
        let body =
            json!({"action": "parts", "size_bytes": size, "upload_id": upload_id, "parts": parts});
        let v = self.multipart(id, body).await?;
        let got = v
            .get("parts")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::with_capacity(sums.len());
        for (i, _) in sums.iter().enumerate() {
            let n = first + i as u64;
            let p = got
                .iter()
                .find(|p| p.get("number").and_then(Value::as_u64) == Some(n));
            let url = p.and_then(|p| p.get("url")).and_then(Value::as_str);
            let Some(url) = url.filter(|u| !u.is_empty()) else {
                return Err(Error::new(
                    0,
                    "decode",
                    format!("multipart part {n}: the server signed no URL for it"),
                ));
            };
            let mut headers = vec![];
            if let Some(h) = p.and_then(|p| p.get("headers")).and_then(Value::as_object) {
                for (k, v) in h {
                    if let Some(s) = v.as_str() {
                        headers.push(header(k, s));
                    }
                }
            }
            out.push((url.to_string(), headers));
        }
        Ok(out)
    }

    /// PUT one part, with up to two retries on fresh URLs; its ETag.
    #[allow(clippy::too_many_arguments)]
    async fn put_part(
        &self,
        id: &str,
        upload_id: &str,
        size: u64,
        n: u64,
        sum: &str,
        signed: &(String, Vec<(String, String)>),
        part: &Bytes,
    ) -> Result<String> {
        let mut target = signed.clone();
        let mut last = None;
        for attempt in 0..upload::PUT_ATTEMPTS {
            if attempt > 0 {
                target = self
                    .sign_parts(
                        id,
                        upload_id,
                        size,
                        n,
                        std::slice::from_ref(&sum.to_string()),
                    )
                    .await?
                    .remove(0);
            }
            match self.put_one(&target, part).await {
                Ok(etag) => return Ok(etag),
                Err(e) => {
                    event!(
                        warn,
                        part = n,
                        attempt = attempt + 1,
                        status = e.status,
                        "a part upload failed"
                    );
                    last = Some(e);
                }
            }
        }
        let e = last.unwrap_or_else(|| Error::new(0, "storage", "no attempt"));
        Err(Error::new(
            e.status,
            e.code.clone(),
            format!("multipart part {n}: {}", e.message),
        ))
    }

    /// One part PUT to its presigned URL. The returned headers are sent as
    /// they are, except Content-Length, which must equal the part's length
    /// and is sent by the HTTP client itself.
    async fn put_one(
        &self,
        signed: &(String, Vec<(String, String)>),
        part: &Bytes,
    ) -> Result<String> {
        let mut headers = Vec::with_capacity(signed.1.len());
        for (k, v) in &signed.1 {
            if k.eq_ignore_ascii_case("content-length") {
                if v.trim().parse::<usize>().ok() != Some(part.len()) {
                    return Err(Error::new(
                        0,
                        "decode",
                        "the part's signed length is not the part's size",
                    ));
                }
                continue;
            }
            headers.push((k.clone(), v.clone()));
        }
        let req = self.presigned(Method::PUT, &signed.0, headers, Some(part.clone()))?;
        let resp = self
            .http
            .send(req)
            .await
            .map_err(|e| Error::new(0, "connection", e))?;
        if !(200..300).contains(&resp.status) {
            return Err(storage_answer_error(&resp, &signed.0));
        }
        match resp.headers.get("etag").and_then(|v| v.to_str().ok()) {
            Some(etag) if !etag.is_empty() => Ok(etag.to_string()),
            _ => Err(Error::new(0, "storage", "the part PUT answered no ETag")),
        }
    }

    /// Abort an upload in parts; a failure here is ignored (the store
    /// removes uploads no one finished).
    async fn abort_parts(&self, id: &str, upload_id: &str, size: u64) {
        let body = json!({"action": "abort", "size_bytes": size, "upload_id": upload_id});
        let _ = self.multipart(id, body).await;
    }

    pub async fn download_artifact(&self, artifact_id: &str) -> Result<Vec<u8>> {
        let url = self.artifact_url(artifact_id).await?;
        self.raw(Method::GET, &url, vec![], None).await
    }

    /// The presigned URL an artifact's file is read from.
    async fn artifact_url(&self, artifact_id: &str) -> Result<String> {
        let path = format!("/artifacts/{}/get", enc(artifact_id));
        let v = self.request(Method::GET, &path, None).await?;
        v.get("url")
            .and_then(|u| u.as_str())
            .map(str::to_string)
            .ok_or_else(|| Error::new(0, "decode", "missing url"))
    }

    /// Write an artifact's file to `path` as it arrives, without holding it in
    /// memory: first to a `.part` file next to it, made before the download
    /// starts (so a path that cannot be written fails at once), renamed to
    /// `path` once complete, and removed on failure or when the call is
    /// dropped. The bytes written.
    ///
    /// The artifact's record must give its size or its SHA-256: the download
    /// stops once it passes the size, and is kept only if its size and
    /// SHA-256 match what is recorded. Local file errors have code `io`.
    pub async fn download_artifact_to(&self, artifact_id: &str, path: &Path) -> Result<u64> {
        let mut name = path.file_name().unwrap_or_default().to_os_string();
        if name.is_empty() {
            return Err(Error::new(
                0,
                "invalid_request",
                format!("download to {}: name a file", path.display()),
            ));
        }
        let shown = path.display().to_string();
        let io = |e: std::io::Error| Error::new(0, "io", format!("download to {shown}: {e}"));
        let record = self
            .request(
                Method::GET,
                &format!("/artifacts/{}", enc(artifact_id)),
                None,
            )
            .await?;
        let size = record.get("size_bytes").and_then(Value::as_u64);
        let sha = record
            .get("digest")
            .and_then(Value::as_str)
            .and_then(|d| d.strip_prefix("sha256:"))
            .map(str::to_ascii_lowercase)
            .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()));
        if size.is_none() && sha.is_none() {
            return Err(Error::new(
                0,
                "unverifiable",
                format!("artifact {artifact_id} has no recorded size or SHA-256 to check a download against; download_artifact reads it into memory instead"),
            ));
        }
        let url = self.artifact_url(artifact_id).await?;
        let req = self.presigned(Method::GET, &url, vec![], None)?;
        // A name no one else uses, made new (never through a link), then
        // renamed over `path` (which replaces a link, not its target).
        name.push(format!(".{}.part", &new_idempotency_key()[..12]));
        let tmp = path.with_file_name(name);
        let (dest, t) = (path.to_path_buf(), tmp.clone());
        let file = self
            .http
            .blocking(Box::new(move || {
                if std::fs::metadata(&dest).is_ok_and(|m| m.is_dir()) {
                    return Err(std::io::Error::from(std::io::ErrorKind::IsADirectory));
                }
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&t)
            }))
            .await
            .map_err(io)?;
        let mut part = PartFile(Some(tmp.clone()));
        let done = async {
            let (resp, w) = self
                .http
                .download_to(req, file, size)
                .await
                .map_err(|f| match f {
                    Fail::Net(m) => Error::new(0, "connection", m),
                    Fail::Disk(e) => io(e),
                    Fail::TooLarge(l) => Error::new(
                        0,
                        "digest_mismatch",
                        format!("artifact {artifact_id}: the download is larger than the {l} bytes recorded; nothing was kept"),
                    ),
                })?;
            if !(200..300).contains(&resp.status) {
                return Err(storage_answer_error(&resp, &url));
            }
            let got_sha = hex(&w.sha256);
            let wrong = if size.is_some_and(|s| s != w.bytes) {
                Some(format!(
                    "{} bytes, not the {} recorded",
                    w.bytes,
                    size.unwrap_or(0)
                ))
            } else if sha.as_deref().is_some_and(|s| s != got_sha) {
                Some("its SHA-256 is not the one recorded".to_string())
            } else {
                None
            };
            if let Some(why) = wrong {
                return Err(Error::new(
                    0,
                    "digest_mismatch",
                    format!("artifact {artifact_id}: the download is {why}; nothing was kept"),
                ));
            }
            let (from, to) = (tmp.clone(), path.to_path_buf());
            self.http
                .blocking(Box::new(move || std::fs::rename(&from, &to)))
                .await
                .map_err(io)?;
            Ok(w.bytes)
        }
        .await;
        match done {
            Ok(n) => {
                part.0 = None;
                Ok(n)
            }
            Err(e) => {
                if let Some(p) = part.0.take() {
                    self.http
                        .blocking(Box::new(move || {
                            let _ = std::fs::remove_file(p);
                        }))
                        .await;
                }
                Err(e)
            }
        }
    }

    // -- programs ------------------------------------------------------------

    /// Upload a Linux program (unless the same bytes are there already) and
    /// submit `spec` running it with `args`. See [`crate::Client::run_binary`].
    pub async fn run_binary(
        &self,
        data: &[u8],
        file_name: &str,
        args: &[&str],
        spec: &JobSpec,
    ) -> Result<Job> {
        if let Some(k) = spec.key() {
            check_job_key(k)?;
        }
        let arch = crate::linux::check_linux_binary(data)?;
        if let Some(asked) = spec.field_value("arch").and_then(Value::as_str) {
            if asked != arch.name() {
                return Err(Error::new(
                    0,
                    "invalid_request",
                    format!(
                        "the program is built for {}, but the job asks for arch {asked:?}",
                        arch.name()
                    ),
                ));
            }
        }
        let project = match spec.field_value("project_id").filter(|p| !p.is_null()) {
            Some(p) => value_str(p),
            None => self.default_project_id().await?,
        };
        let artifact = crate::linux::artifact_name(data);
        let sha = hex(&Sha256::digest(data));
        if self
            .artifacts_ready_with(&project, &[(artifact.as_str(), Some(sha.as_str()))])
            .await?
        {
            event!(info, artifact = %artifact, "the program was uploaded before");
        } else {
            event!(info, artifact = %artifact, bytes = data.len(), "uploading the program");
            self.upload_artifact(&project, &artifact, "v1", Bytes::copy_from_slice(data))
                .await?;
        }
        let (argv, input) = crate::linux::job_command(file_name, &artifact, args, data);
        let mut inputs = spec
            .field_value("inputs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        inputs.push(input);
        let job_spec = spec
            .with_argv(argv)
            .field("inputs", Value::Array(inputs))
            .field("project_id", json!(project))
            .field("arch", json!(arch.name()));
        self.submit_with(&job_spec, None).await
    }
}

/// The settings and shared state of one [`crate::Client::run_many`] call.
pub(crate) struct Batch<'a> {
    specs: &'a [JobSpec],
    opts: RunManyOptions<'a>,
    keep_errors: bool,
    limit: Option<i64>,
    state: Mutex<BatchState>,
    next: AtomicUsize,
}

#[derive(Default)]
struct BatchState {
    results: Vec<Option<Result<Invocation>>>,
    spent: i64,
    stop: Option<Error>,
    /// The stop cancels the jobs still running (the cost limit).
    cancel_live: bool,
    live: HashSet<String>,
}

impl<'a> Batch<'a> {
    pub fn new(specs: &'a [JobSpec], opts: RunManyOptions<'a>, keep_errors: bool) -> Result<Self> {
        if opts.parallel < 1 {
            return Err(Error::new(
                0,
                "invalid_request",
                "parallel must be at least 1",
            ));
        }
        let mut keys = HashSet::new();
        for k in specs.iter().filter_map(JobSpec::key) {
            check_job_key(k)?;
            if !keys.insert(k) {
                return Err(Error::new(
                    0,
                    "invalid_request",
                    format!("idempotency key {k:?} is on more than one spec; an idempotency key names one job"),
                ));
            }
        }
        Ok(Batch {
            specs,
            limit: opts.max_cost_usd.map(|usd| (usd * 1e6).round() as i64),
            opts,
            keep_errors,
            state: Mutex::new(BatchState {
                results: (0..specs.len()).map(|_| None).collect(),
                ..Default::default()
            }),
            next: AtomicUsize::new(0),
        })
    }

    /// How many workers to start.
    pub fn workers(&self) -> usize {
        self.opts.parallel.min(self.specs.len().max(1))
    }

    fn lock(&self) -> MutexGuard<'_, BatchState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The results in the order given, or the error that stopped the batch.
    pub fn finish(self) -> Result<Vec<Result<Invocation>>> {
        let st = self.state.into_inner().unwrap_or_else(|p| p.into_inner());
        if let Some(e) = st.stop {
            return Err(e);
        }
        Ok(st
            .results
            .into_iter()
            .map(|r| {
                r.unwrap_or_else(|| Err(Error::new(0, "not_started", "the job was not started")))
            })
            .collect())
    }
}

/// Add a page of log chunks to `buf` and move `seq` past them; false when
/// the page is empty (no more logs for now).
/// Take a log page read after `seq`: its new chunks into `buf`, and `seq`
/// moved past them. False when it brings nothing new (no chunk after
/// `seq`), so a server that ignores `after_seq` cannot loop a reader.
pub(crate) fn take_page(page: LogPage, seq: &mut i64, buf: &mut VecDeque<LogChunk>) -> bool {
    let before = *seq;
    let fresh: Vec<LogChunk> = page.chunks.into_iter().filter(|c| c.seq > before).collect();
    let Some(last) = fresh.last().map(|c| c.seq) else {
        return false;
    };
    *seq = page.next_seq.max(last);
    buf.extend(fresh);
    true
}

fn header(name: impl Into<String>, value: impl Into<String>) -> (String, String) {
    (name.into(), value.into())
}

pub(crate) fn decode<D: DeserializeOwned>(v: Value) -> Result<D> {
    serde_json::from_value(v).map_err(|e| Error::new(0, "decode", e.to_string()))
}

fn artifact_from(v: &Value) -> Option<Artifact> {
    Some(Artifact {
        id: value_str(v.get("id")?),
        name: v
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("")
            .to_string(),
        version: v
            .get("version")
            .and_then(|n| n.as_str())
            .map(str::to_string),
        project_id: v.get("project_id").filter(|p| !p.is_null()).map(value_str),
    })
}

/// `(image, command, other fields)` of a spec as one POST /v1/jobs body.
fn submit_body(spec: &JobSpec) -> Result<Map<String, Value>> {
    let (image, command, mut body) = spec.build()?;
    body.insert("image".into(), json!(image));
    body.insert("command".into(), json!(command));
    Ok(body)
}

/// A GPU submit answered with a replay of a CPU job: the coordinator gives a
/// key it has no record of the job stored under `<key>:cpu`, where 0.4.1 and
/// earlier kept the CPU fallback. That job waits on no setup job. A GPU job
/// always has a class starting with `gpu.` (the server's classes can grow,
/// so not a fixed list); the API's `class` is required, so an empty one is a
/// job sized by CPUs and RAM, which the answer's CPUs then show. An answer
/// with neither is left as it is.
fn cpu_replay(mut job: Job) -> Job {
    let cpu = if job.job_class.is_empty() {
        job.cpu > 0
    } else {
        !job.job_class.starts_with("gpu.")
    };
    if job.replayed && cpu {
        job.setup_job.clear();
        if job.fallback.is_empty() {
            job.fallback =
                "this idempotency key names the CPU fallback of this job, from an earlier submit"
                    .into();
        }
    }
    job
}

fn is_gpu(body: &Map<String, Value>) -> bool {
    body.get("class")
        .and_then(Value::as_str)
        .is_some_and(|c| GPU_CLASSES.contains(&c))
}

/// An error before submitting a job that would run on CPUs with a library
/// that needs a real GPU.
fn refuse_cpu(libs: &[Library]) -> Result<()> {
    let need: Vec<&Library> = libs.iter().filter(|l| l.needs_gpu()).collect();
    if need.is_empty() {
        return Ok(());
    }
    let names: Vec<String> = need
        .iter()
        .map(|l| format!("{} ({})", l.title, l.found.join(", ")))
        .collect();
    let verb = if need.len() == 1 { "needs" } else { "need" };
    let mut e = Error::new(
        0,
        GPU_REQUIRED,
        format!(
            "{} {verb} a real NVIDIA GPU, so this job cannot run on CPUs; run it with .gpu(...)",
            names.join(", ")
        ),
    );
    let ids: Vec<&str> = need.iter().map(|l| l.id.as_str()).collect();
    e.details.insert("libraries".into(), json!(ids));
    Err(e)
}

impl Ready {
    /// A body with no setup job.
    fn plain(body: Map<String, Value>) -> Ready {
        Ready {
            body,
            setup: String::new(),
            pkgs: None,
            skipped: Vec::new(),
        }
    }
}

/// An error that may pass if the same request is made again a little later:
/// a connection error, 429 (not a limit), 5xx, or an answer that could not be
/// read (an empty or garbled 2xx).
fn transient(e: &Error) -> bool {
    e.code == "connection"
        || e.code == "decode"
        || (e.status == 429 && !NO_RETRY_CODES.contains(&e.code.as_str()))
        || e.status >= 500
}

/// Whether a setup job ended without its packages: failed or cancelled.
/// Lost and preempted are not ([`crate::TERMINAL_STATUSES`] has them for a
/// wait): the coordinator queues those jobs again, so a GPU job waiting on
/// one still runs once it succeeds.
fn setup_ended(job: &Job) -> bool {
    matches!(job.status.as_str(), "failed" | "cancelled")
}

/// The setup job's body for `p`, in canonical JSON (keys sorted at every
/// level, no whitespace, UTF-8), and its key: [`SETUP_KEY_PREFIX`] and the
/// SHA-256 (lowercase hex) of exactly those bytes, which are what is sent.
/// The body has no per-call field, so every call with the same packages
/// sends the same body under the same key.
fn setup_request(p: &Pkgs) -> Result<(Map<String, Value>, String)> {
    let body = canonical(Value::Object(gpu_setup::setup_job(&p.ps, &p.project)?));
    let bytes = serde_json::to_vec(&body).expect("json value serializes");
    let key = format!("{SETUP_KEY_PREFIX}{}", hex(&Sha256::digest(&bytes)));
    match body {
        Value::Object(m) => Ok((m, key)),
        _ => unreachable!("a setup job's body is an object"),
    }
}

/// `v` with the keys of every object in sorted (byte) order, whatever
/// order serde_json's maps keep.
fn canonical(v: Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut items: Vec<(String, Value)> = m.into_iter().collect();
            items.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Object(items.into_iter().map(|(k, v)| (k, canonical(v))).collect())
        }
        Value::Array(a) => Value::Array(a.into_iter().map(canonical).collect()),
        other => other,
    }
}

/// Whether waiting `delay` more still ends before `until` (None: never).
fn before(until: Option<Instant>, delay: Duration) -> bool {
    match until {
        None => true,
        Some(u) => Instant::now().checked_add(delay).is_some_and(|t| t < u),
    }
}

/// How long to sleep before the next poll: `poll`, but not past the deadline.
fn nap(poll: Duration, deadline: Option<Instant>, now: Instant) -> Duration {
    match deadline {
        Some(d) => poll.min(d.saturating_duration_since(now)),
        None => poll,
    }
}

/// The next poll interval: times `backoff`, at most `max_poll`. A backoff
/// that is not a positive number keeps the interval; nothing here panics.
fn next_poll(poll: Duration, opts: &WaitOptions) -> Duration {
    let b = opts.backoff;
    if !b.is_finite() || b <= 0.0 {
        return poll.min(opts.max_poll);
    }
    Duration::try_from_secs_f64(poll.as_secs_f64() * b)
        .unwrap_or(opts.max_poll)
        .min(opts.max_poll)
}

/// How long to wait before retry `attempt` (from 0): `retry_base` doubling,
/// capped at `retry_max`, with jitter; a `Retry-After` raises it, up to
/// `retry_max`.
fn retry_wait(base: Duration, max: Duration, attempt: u32, retry_after: Option<f64>) -> Duration {
    let cap = max.as_secs_f64();
    let delay = cap.min(base.as_secs_f64() * 2f64.powi(attempt.min(62) as i32));
    let wait = match retry_after {
        Some(ra) => delay.max(ra).min(cap),
        None => delay * jitter(),
    };
    Duration::try_from_secs_f64(wait).unwrap_or(max).min(max)
}

/// The host a redirect from `url` to `location` points at.
fn redirect_host(url: &str, location: Option<String>) -> String {
    location
        .and_then(|l| {
            reqwest::Url::parse(url)
                .ok()
                .and_then(|base| base.join(&l).ok())
        })
        .and_then(|u| u.host_str().map(str::to_string))
        .unwrap_or_else(|| "an unknown place".into())
}

/// The error for a 3xx from the coordinator: never followed, since the API
/// key would go with it. Names only the target's host.
fn redirect_refused(status: u16, url: &str, location: Option<String>) -> Error {
    let host = redirect_host(url, location);
    let mut e = Error::new(
        status,
        "redirect_refused",
        format!(
            "the server answered {status}, a redirect to {host}; the client does not follow redirects, so your API key is never sent elsewhere. Set the server URL to where it should go"
        ),
    );
    e.details.insert("host".into(), json!(host));
    e
}

/// The error for a storage answer that is not 2xx: a redirect is refused
/// (`redirect_refused`, naming only the host), anything else is
/// [`storage_error`].
fn storage_answer_error(resp: &Response, url: &str) -> Error {
    if !(300..400).contains(&resp.status) {
        return storage_error(resp.status, &resp.body);
    }
    let location = resp
        .headers
        .get("Location")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let host = redirect_host(url, location);
    let mut e = Error::new(
        resp.status,
        "redirect_refused",
        format!(
            "storage answered {}, a redirect to {host}; presigned transfers do not follow redirects",
            resp.status
        ),
    );
    e.details.insert("host".into(), json!(host));
    e
}

/// A presigned URL must be https; plain http only to this machine or with
/// `allow_insecure`. The error names the host, never the URL (it carries a
/// signature).
fn check_presigned_url(url: &str, allow_insecure: bool) -> Result<()> {
    let u = reqwest::Url::parse(url).map_err(|_| {
        Error::new(
            0,
            "decode",
            "the server gave a storage URL that does not parse",
        )
    })?;
    let host = u.host_str().unwrap_or("").to_string();
    let loopback = host == "localhost"
        || host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    match u.scheme() {
        "https" => Ok(()),
        "http" if loopback || allow_insecure => Ok(()),
        s => Err(Error::new(
            0,
            "insecure_url",
            format!("the server gave a storage URL on {host} over {s}, not https; refused (allow_insecure allows it for test servers)"),
        )),
    }
}

/// The error for a storage answer that is not 2xx. Only the `<Code>` and
/// `<Message>` of an S3-style XML body are kept (such a body can also name
/// the access key and the string that was signed), with any word that could
/// be a URL or a signed parameter taken out. Any other body is dropped: it
/// can echo the signed URL.
fn storage_error(status: u16, body: &[u8]) -> Error {
    let text = String::from_utf8_lossy(&body[..body.len().min(4096)]);
    let tag = |t: &str| {
        let open = format!("<{t}>");
        let start = text.find(&open)? + open.len();
        let end = text[start..].find(&format!("</{t}>"))? + start;
        Some(scrub(
            &text[start..end].chars().take(200).collect::<String>(),
        ))
    };
    let code = tag("Code");
    let message = match (&code, tag("Message")) {
        (Some(c), Some(m)) => format!("{c}: {m}"),
        (Some(c), None) => c.clone(),
        _ => format!("storage answered {status}"),
    };
    let mut e = Error::new(status, "storage", message);
    if let Some(c) = code {
        e.details.insert("storage_code".into(), json!(c));
    }
    e
}

/// `s` with each word that could carry a signature (a URL, a query, a
/// `name=value`, an `X-Amz-` header or parameter) replaced by `[removed]`.
fn scrub(s: &str) -> String {
    s.split(' ')
        .map(|w| {
            let l = w.to_ascii_lowercase();
            if w.contains(['?', '=', '&', '/']) || l.contains("x-amz-") || l.contains("signature=")
            {
                "[removed]"
            } else {
                w
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether a refused GPU submit can run on the CUDA fallback instead.
fn gpu_refused(e: &Error) -> bool {
    (e.status == 403 && e.code == "identity_required")
        || (matches!(e.status, 400 | 422) && e.message.to_lowercase().contains("gpu"))
}

fn or_empty(v: Value) -> Value {
    if v.is_null() {
        json!({})
    } else {
        v
    }
}

pub(crate) fn value_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// `Retry-After` in seconds; None for a value that is negative, not a
/// number, infinite or an HTTP date (the delay form is all the coordinator
/// sends).
fn parse_retry_after(s: &str) -> Option<f64> {
    s.trim()
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite() && *x >= 0.0)
}

/// A factor in [0.5, 1.0) for retry jitter; not cryptographic.
fn jitter() -> f64 {
    let n = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let mut x = n as u64 ^ 0x9E37_79B9_7F4A_7C15;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    0.5 + (x % 1_000_000) as f64 / 2_000_000.0
}

/// Percent-encode a path segment (unreserved characters pass through).
pub(crate) fn enc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_after_parsing() {
        assert_eq!(parse_retry_after("0"), Some(0.0));
        assert_eq!(parse_retry_after(" 2.5 "), Some(2.5));
        assert_eq!(parse_retry_after("-3"), None);
        assert_eq!(parse_retry_after("soon"), None);
        assert_eq!(parse_retry_after("NaN"), None);
        assert_eq!(parse_retry_after("inf"), None);
        assert_eq!(parse_retry_after("-inf"), None);
        assert_eq!(parse_retry_after("Wed, 21 Oct 2026 07:28:00 GMT"), None);
        assert_eq!(parse_retry_after("1e20"), Some(1e20));
    }

    #[test]
    fn retry_waits_stay_within_retry_max() {
        let (base, max) = (Duration::from_millis(500), Duration::from_secs(10));
        for ra in [None, Some(0.0), Some(3.0), Some(1e20), Some(f64::MAX)] {
            for attempt in [0, 1, 5, 63, u32::MAX] {
                let w = retry_wait(base, max, attempt, ra);
                assert!(w <= max, "{ra:?} {attempt}: {w:?}");
            }
        }
        assert_eq!(retry_wait(base, max, 0, Some(1e20)), max);
        assert_eq!(retry_wait(base, max, 0, Some(3.0)), Duration::from_secs(3));
        // A zero cap never panics either.
        assert_eq!(
            retry_wait(base, Duration::ZERO, 3, Some(1e20)),
            Duration::ZERO
        );
    }

    #[test]
    fn polls_never_overflow() {
        let opts = |backoff: f64, max_poll: Duration| WaitOptions {
            timeout: Duration::MAX,
            poll: Duration::MAX,
            backoff,
            max_poll,
        };
        for b in [f64::NAN, f64::INFINITY, -1.0, 0.0, 1e300, 1.5] {
            for m in [Duration::ZERO, Duration::from_secs(15), Duration::MAX] {
                let o = opts(b, m);
                assert!(next_poll(Duration::from_secs(10), &o) <= m);
                assert!(next_poll(Duration::MAX, &o) <= m);
            }
        }
        let now = Instant::now();
        assert_eq!(nap(Duration::MAX, None, now), Duration::MAX);
        assert_eq!(nap(Duration::from_secs(5), Some(now), now), Duration::ZERO);
        assert!(before(None, Duration::MAX));
        assert!(!before(Some(now), Duration::MAX));
    }

    #[test]
    fn presigned_urls_must_be_https() {
        assert!(check_presigned_url("https://store.example/a?X-Amz-Signature=s", false).is_ok());
        assert!(check_presigned_url("http://127.0.0.1:9/a", false).is_ok());
        assert!(check_presigned_url("http://[::1]:9/a", false).is_ok());
        assert!(check_presigned_url("http://localhost/a", false).is_ok());
        let e = check_presigned_url("http://store.example/a?X-Amz-Signature=secret", false)
            .unwrap_err();
        assert_eq!(e.code, "insecure_url");
        assert!(!e.message.contains("secret"));
        assert!(check_presigned_url("http://store.example/a", true).is_ok());
        assert!(check_presigned_url("ftp://store.example/a", true).is_err());
    }

    #[test]
    fn storage_errors_keep_only_code_and_message() {
        let xml = b"<?xml version=\"1.0\"?><Error><Code>SignatureDoesNotMatch</Code><Message>The signature does not match</Message><AWSAccessKeyId>AKIDEXAMPLE</AWSAccessKeyId><StringToSign>x</StringToSign></Error>";
        let e = storage_error(403, xml);
        assert_eq!(
            e.message,
            "SignatureDoesNotMatch: The signature does not match"
        );
        assert!(!e.to_string().contains("AKID"));
        assert_eq!(
            storage_error(500, b"<html>AKID</html>").message,
            "storage answered 500"
        );
        // A plain-text body can echo the signed URL: only the status is kept.
        let plain = b"Request has expired: GET /blob?X-Amz-Signature=deadbeefsecret";
        let e = storage_error(403, plain);
        assert_eq!(e.message, "storage answered 403");
        assert!(!format!("{e:?}").contains("deadbeef"));
        // Words of an XML message that could carry it are taken out.
        let xml = b"<Error><Code>AccessDenied</Code><Message>Denied for https://s.example/b?X-Amz-Signature=deadbeef and Signature=abc X-Amz-Credential</Message></Error>";
        let e = storage_error(403, xml);
        assert_eq!(
            e.message,
            "AccessDenied: Denied for [removed] and [removed] [removed]"
        );
        assert!(!format!("{e:?}").contains("deadbeef"));
    }

    #[test]
    fn transient_errors() {
        assert!(transient(&Error::new(0, "connection", "reset")));
        assert!(transient(&Error::new(503, "unavailable", "")));
        assert!(transient(&Error::new(429, "rate_limited", "")));
        assert!(!transient(&Error::new(429, "quota_exceeded", "")));
        assert!(!transient(&Error::new(404, "not_found", "")));
        assert!(transient(&Error::new(200, "decode", "")));
        assert!(!transient(&Error::new(0, "invalid_request", "")));
    }

    #[test]
    fn setup_keys_come_from_the_canonical_body() {
        let ps = gpu_setup::PackageSet {
            image: "img".into(),
            arch: "amd64".into(),
            packages: vec!["onnxruntime".into()],
            index_urls: vec![],
            hosts: vec!["pypi.org".into()],
            build_isolation: true,
            env: vec![],
        };
        let p = Pkgs {
            ps,
            project: "proj-1".into(),
            base: Map::new(),
        };
        let (body, key) = setup_request(&p).unwrap();
        let bytes = serde_json::to_vec(&Value::Object(body.clone())).unwrap();
        // Sorted keys, no whitespace.
        let text = String::from_utf8(bytes.clone()).unwrap();
        assert!(
            text.starts_with("{\"arch\":\"amd64\",\"command\":["),
            "{text}"
        );
        assert!(!text.contains("\": ") && !text.contains("\", \""), "{text}");
        let keys: Vec<&String> = body.keys().collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(keys, sorted);
        assert_eq!(key, format!("pgr-setup:{}", hex(&Sha256::digest(&bytes))));
        assert_eq!(key.len(), 10 + 64);
        // The same every time, and another project is another key.
        assert_eq!(setup_request(&p).unwrap().1, key);
        let other = Pkgs {
            project: "proj-2".into(),
            ..p
        };
        assert_ne!(setup_request(&other).unwrap().1, key);
    }

    #[test]
    fn canonical_sorts_nested_keys() {
        let v = canonical(json!({"b": 1, "a": {"d": [{"z": 1, "y": 2}], "c": "é"}}));
        assert_eq!(
            serde_json::to_string(&v).unwrap(),
            r#"{"a":{"c":"é","d":[{"y":2,"z":1}]},"b":1}"#
        );
    }

    #[test]
    fn encodes_segments() {
        assert_eq!(enc("a b/c"), "a%20b%2Fc");
        assert_eq!(enc("7d1f-0_x.~"), "7d1f-0_x.~");
    }

    #[test]
    fn jitter_range() {
        let j = jitter();
        assert!((0.5..1.0).contains(&j));
    }
}

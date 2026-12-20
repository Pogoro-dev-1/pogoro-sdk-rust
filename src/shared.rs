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
//! a limit, not load, and is never retried.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqwest::header::HeaderMap;
use reqwest::Method;
use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::auto::{AutoPlan, JobSizeInfo};
use crate::client::{
    check_idempotency_key, fallback_idempotency_key, new_idempotency_key, EstimateHook,
    InvokeOptions, KeyLimits, LogSink, RunManyOptions, Spend, WaitOptions, DEFAULT_KEY_SCOPES,
    IDEMPOTENCY_HEADER, REPLAYED_HEADER,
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

pub(crate) type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// One HTTP request, as the transport sends it.
pub(crate) struct Request {
    pub method: Method,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
    /// Keep the URL out of an error message (a presigned URL carries a signature).
    pub hide_url: bool,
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
    /// Run blocking work (a relay stream's socket I/O): inline for the
    /// blocking client, on tokio's blocking pool for the async one.
    #[cfg(feature = "relay")]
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
    pub max_retries: u32,
    pub retry_base: Duration,
    pub retry_max: Duration,
    pub gpu_enabled: bool,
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
        Ok(self.exchange(method, path_and_query, body, None).await?.0)
    }

    /// The decoded answer, and whether it was a replay of an idempotency key.
    /// A request with `key` is retried like a GET, since a repeat cannot make
    /// a second job.
    async fn exchange(
        &self,
        method: Method,
        path_and_query: &str,
        body: Option<&Value>,
        key: Option<&str>,
    ) -> Result<(Value, bool)> {
        let url = format!("{}/v1{}", self.base_url, path_and_query);
        let safe = method == Method::GET || key.is_some();
        let statuses = if key.is_some() {
            KEYED_RETRY_STATUSES
        } else {
            RETRY_STATUSES
        };
        let data = body.map(|b| serde_json::to_vec(b).expect("json value serializes"));
        let mut attempt: u32 = 0;
        loop {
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
                hide_url: false,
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
                    if (200..300).contains(&status) {
                        if resp.body.is_empty() {
                            return Ok((Value::Null, replayed));
                        }
                        return serde_json::from_slice(&resp.body)
                            .map(|v| (v, replayed))
                            .map_err(|e| Error::new(status, "decode", e.to_string()));
                    }
                    let err = Error::from_body(status, &resp.body);
                    let retryable = statuses.contains(&status)
                        && (safe || status == 429)
                        && !NO_RETRY_CODES.contains(&err.code.as_str());
                    (err, retryable, retry_after)
                }
                // A failed send or body read is a connection error: retried for
                // GET and keyed submits only, like the Python SDK.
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
            let factor = 2f64.powi(attempt as i32);
            let delay = self
                .retry_max
                .as_secs_f64()
                .min(self.retry_base.as_secs_f64() * factor);
            let wait = match retry_after {
                Some(ra) => delay.max(ra),
                None => delay * jitter(),
            };
            event!(
                warn,
                method = %method,
                path = path_and_query.split('?').next().unwrap_or(""),
                status = err.status,
                code = %err.code,
                attempt = attempt + 1,
                delay_ms = (wait * 1000.0) as u64,
                "retrying a request"
            );
            self.http.sleep(Duration::from_secs_f64(wait)).await;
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
        body: Option<Vec<u8>>,
    ) -> Result<Vec<u8>> {
        let req = Request {
            method,
            url: url.to_string(),
            headers,
            body,
            hide_url: true,
        };
        let resp = self
            .http
            .send(req)
            .await
            .map_err(|e| Error::new(0, "connection", e))?;
        if !(200..300).contains(&resp.status) {
            let b = &resp.body;
            let snippet = String::from_utf8_lossy(&b[..b.len().min(200)]).into_owned();
            return Err(Error::new(resp.status, "storage", snippet));
        }
        Ok(resp.body)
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
            Some(k) => check_idempotency_key(k)?.to_string(),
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
            Some(k) => check_idempotency_key(k)?.to_string(),
            None => new_idempotency_key(),
        };
        self.submit_keyed(spec, on_estimate, &key).await
    }

    async fn submit_keyed(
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
                    eprintln!("{}", plan.describe());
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
            return self.post_job(ready.0, ready.1, key, String::new()).await;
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
                let (body, setup) = self.ready(&spec.with_mode(other), &libs).await?;
                self.post_job(body, setup, key, String::new()).await
            }
        }
    }

    /// The body of `spec` (its mode resolved) and the id of the setup job that
    /// installs a GPU job's packages ("" when none is needed).
    async fn ready(
        &self,
        spec: &JobSpec,
        libs: &[Library],
    ) -> Result<(Map<String, Value>, String)> {
        let mut bare = spec.without_packages();
        let mut body = submit_body(&bare)?;
        if !is_gpu(&body) {
            return Ok((submit_body(spec)?, String::new()));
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

    /// A GPU job's body with its packages ready, and the id of the setup job
    /// that installs them ("" when they were installed before, or none are
    /// needed). See [`crate::gpu_setup`].
    async fn with_packages(
        &self,
        body: Map<String, Value>,
        packages: &[String],
        libs: &[Library],
        known_image: bool,
    ) -> Result<(Map<String, Value>, String)> {
        let image = body
            .get("image")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let arch = body.get("arch").and_then(Value::as_str);
        let Some(ps) = gpu_setup::package_set(&image, packages, libs, known_image, arch) else {
            return Ok((body, String::new()));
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
        let mut setup = String::new();
        if self.artifacts_ready(&project, &ps.artifacts()).await? {
            event!(
                info,
                packages = ps.packages.len(),
                "the GPU job's packages were installed before"
            );
        } else {
            let job = gpu_setup::setup_job(&ps, &project)?;
            setup = self
                .post_job(job, String::new(), &new_idempotency_key(), String::new())
                .await?
                .id;
            event!(
                info,
                setup_job = %setup,
                packages = ps.packages.len(),
                "started a setup job that installs the GPU job's packages"
            );
        }
        let after = (!setup.is_empty()).then_some(setup.as_str());
        let body = gpu_setup::add_packages(&body, &ps, &project, after)?;
        Ok((body, setup))
    }

    /// The body's `project_id`, else your account's default project.
    async fn project_of(&self, body: &Map<String, Value>) -> Result<String> {
        match body.get("project_id").filter(|p| !p.is_null()) {
            Some(p) => Ok(value_str(p)),
            None => self.default_project_id().await,
        }
    }

    /// Whether every named artifact exists in the project and its file was
    /// written (a job's output is listed from the moment the job starts).
    pub(crate) async fn artifacts_ready(&self, project_id: &str, names: &[String]) -> Result<bool> {
        let mut found = HashMap::new();
        for a in self.list_artifacts().await? {
            let version = a.version.as_deref().unwrap_or("v1");
            let project = a.project_id.as_deref().unwrap_or(project_id);
            if version == "v1" && project == project_id {
                found.insert(a.name, a.id);
            }
        }
        for n in names {
            let Some(id) = found.get(n) else {
                return Ok(false);
            };
            let path = format!("/artifacts/{}/get", enc(id));
            let Some(url) = self
                .request(Method::GET, &path, None)
                .await
                .ok()
                .and_then(|v| v.get("url").and_then(Value::as_str).map(str::to_string))
            else {
                return Ok(false);
            };
            // One byte is enough; 416 is an empty file, which exists.
            let range = vec![header("Range", "bytes=0-0")];
            match self.raw(Method::GET, &url, range, None).await {
                Ok(_) => {}
                Err(e) if e.status == 416 => {}
                Err(_) => return Ok(false),
            }
        }
        Ok(true)
    }

    async fn post_job(
        &self,
        body: Map<String, Value>,
        setup_job: String,
        key: &str,
        fallback: String,
    ) -> Result<Job> {
        let (v, replayed) = self
            .exchange(Method::POST, "/jobs", Some(&Value::Object(body)), Some(key))
            .await?;
        let mut job: Job = decode(v)?;
        job.fallback = fallback;
        job.setup_job = setup_job;
        job.replayed = replayed;
        Ok(job)
    }

    /// Submit a GPU job (body, setup job id); if the coordinator refuses it for
    /// a GPU reason (no GPU hosts, account not verified for GPUs), cancel its
    /// setup job and submit the CPU fallback instead. A refused submit started
    /// nothing, so this never runs a job twice. The CPU job is a different
    /// body, so it is sent with its own key (see [`fallback_idempotency_key`]).
    async fn submit_or_fall_back(
        &self,
        gpu: (Map<String, Value>, String),
        cpu_body: impl FnOnce() -> Result<Map<String, Value>>,
        key: &str,
    ) -> Result<Job> {
        let (body, setup) = gpu;
        match self.post_job(body, setup.clone(), key, String::new()).await {
            Err(e) if gpu_refused(&e) => {
                if !setup.is_empty() {
                    event!(info, setup_job = %setup, "cancelling the setup job of a refused GPU job");
                    self.cancel_quietly(&setup).await;
                }
                let body = match cpu_body() {
                    Ok(b) => b,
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
                let why = format!("the GPU job was refused ({})", e.message);
                event!(info, reason = %why, "running on CPUs with the CUDA fallback");
                self.post_job(body, String::new(), &fallback_idempotency_key(key), why)
                    .await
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
        in_span!(self.follow_inner(job_id, opts), "pogoro.follow", job_id = %job_id).await
    }

    async fn follow_inner(&self, job_id: &str, opts: InvokeOptions<'_>) -> Result<Invocation> {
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
            .wait_loop(job_id, wait, limit, &mut |_: &Job| {}, Some(&mut drain))
            .await;
        let job = match waited {
            Ok(j) => j,
            Err(e) => {
                if e.code != "budget_exceeded" {
                    self.cancel_quietly(job_id).await;
                }
                return Err(e);
            }
        };
        // The last lines can land after the final status.
        self.drain(job_id, &mut drain).await;
        Ok(Invocation {
            job,
            output: drain.out,
            truncated: drain.truncated,
        })
    }

    /// Read the log lines after `d.seq` into `d`. Logs are best effort: a
    /// failed log read must never cancel or fail the job.
    async fn drain(&self, job_id: &str, d: &mut Drain<'_>) {
        let mut buf = VecDeque::new();
        loop {
            let Ok(page) = self.page(job_id, d.seq, 500, None).await else {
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
        self.get_json(&format!("/jobs/{}", enc(job_id))).await
    }

    pub async fn cancel(&self, job_id: &str) -> Result<()> {
        self.request(Method::POST, &format!("/jobs/{}/cancel", enc(job_id)), None)
            .await
            .map(|_| ())
    }

    pub async fn list(&self, limit: u32) -> Result<Vec<Job>> {
        let v = self
            .request(Method::GET, &format!("/jobs?limit={limit}"), None)
            .await?;
        decode(v.get("jobs").cloned().unwrap_or(Value::Array(vec![])))
    }

    pub async fn wait_with<F: FnMut(&Job) + ?Sized>(
        &self,
        job_id: &str,
        opts: WaitOptions,
        max_cost_micros: Option<i64>,
        on_poll: &mut F,
    ) -> Result<Job> {
        let fut = self.wait_loop(job_id, opts, max_cost_micros, on_poll, None);
        in_span!(fut, "pogoro.wait", job_id = %job_id).await
    }

    /// Poll until the job is terminal, calling `on_poll` and, for
    /// [`Core::follow`], reading the logs after each read.
    async fn wait_loop<F: FnMut(&Job) + ?Sized>(
        &self,
        job_id: &str,
        opts: WaitOptions,
        max_cost_micros: Option<i64>,
        on_poll: &mut F,
        mut drain: Option<&mut Drain<'_>>,
    ) -> Result<Job> {
        let deadline = Instant::now() + opts.timeout;
        let mut poll = opts.poll;
        loop {
            let job = self.get(job_id).await?;
            on_poll(&job);
            if let Some(d) = drain.as_deref_mut() {
                self.drain(job_id, d).await;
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
                    "cancelling a job over its cost limit"
                );
                self.cancel_quietly(job_id).await;
                let mut e = Error::new(
                    0,
                    "budget_exceeded",
                    format!(
                        "job {job_id} reached {}, over the {} limit; it was cancelled",
                        format_usd(job.cost_micros()),
                        format_usd(limit)
                    ),
                );
                e.details.insert("job_id".into(), json!(job_id));
                e.details
                    .insert("cost_micros".into(), json!(job.cost_micros()));
                e.details.insert("limit_micros".into(), json!(limit));
                return Err(e);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::new(
                    0,
                    "wait_timeout",
                    format!("job {job_id} still {}", job.status),
                ));
            }
            self.http.sleep(poll.min(deadline - now)).await;
            poll = opts.max_poll.min(poll.mul_f64(opts.backoff));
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
                        if st.stop.is_none() {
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
            let ids: Vec<String> = {
                let st = batch.lock();
                if st.stop.is_some() {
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
            Some(k) => check_idempotency_key(k)?.to_string(),
            None => new_idempotency_key(),
        };
        let mut delay = Duration::from_secs(1);
        let job = loop {
            if batch.lock().stop.is_some() {
                return Ok(None);
            }
            let hook = opts
                .on_estimate
                .as_ref()
                .map(|f| Box::new(move |p: &AutoPlan| f(i, p)) as EstimateHook<'_>);
            match self.submit_keyed(spec, hook, &key).await {
                Ok(job) => break job,
                // A slot frees when one of ours ends.
                Err(e) if e.key_limit() == Some("concurrent_jobs") => {
                    event!(
                        info,
                        delay_ms = delay.as_millis() as u64,
                        "the API key is at its limit of jobs at once; waiting for one to end"
                    );
                    self.http.sleep(delay).await;
                    delay = (delay * 2).min(Duration::from_secs(30));
                }
                Err(e) => return Err(e),
            }
        };
        batch.lock().live.insert(job.id.clone());
        let r = self
            .follow(
                &job.id,
                InvokeOptions {
                    timeout: opts.timeout,
                    max_cost_usd: opts.job_max_cost_usd,
                    max_output_bytes: opts.max_output_bytes,
                    ..Default::default()
                },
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
        let v = self.request(Method::GET, "/artifacts", None).await?;
        let arr = v
            .get("artifacts")
            .and_then(|a| a.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(arr.iter().filter_map(artifact_from).collect())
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
        data: &[u8],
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
    pub(crate) async fn put_artifact(&self, created: &Value, data: &[u8]) -> Result<String> {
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
            self.upload_parts(&id, data).await?;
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
            self.raw(Method::PUT, put_url, headers, Some(data.to_vec()))
                .await?;
        }
        let digest = format!("sha256:{}", hex(&Sha256::digest(data)));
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
    async fn upload_parts(&self, id: &str, data: &[u8]) -> Result<()> {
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
        data: &[u8],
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
                let part = &data[upload::part_range(size, part_size, k)];
                let etag = self
                    .put_part(id, upload_id, size, k, &sums[i], &signed[i], part)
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
        part: &[u8],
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
        part: &[u8],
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
        let req = Request {
            method: Method::PUT,
            url: signed.0.clone(),
            headers,
            body: Some(part.to_vec()),
            hide_url: true,
        };
        let resp = self
            .http
            .send(req)
            .await
            .map_err(|e| Error::new(0, "connection", e))?;
        if !(200..300).contains(&resp.status) {
            let b = &resp.body;
            let snippet = String::from_utf8_lossy(&b[..b.len().min(200)]).into_owned();
            return Err(Error::new(resp.status, "storage", snippet));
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
        let path = format!("/artifacts/{}/get", enc(artifact_id));
        let v = self.request(Method::GET, &path, None).await?;
        let url = v
            .get("url")
            .and_then(|u| u.as_str())
            .ok_or_else(|| Error::new(0, "decode", "missing url"))?;
        self.raw(Method::GET, url, vec![], None).await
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
        if self
            .artifacts_ready(&project, std::slice::from_ref(&artifact))
            .await?
        {
            event!(info, artifact = %artifact, "the program was uploaded before");
        } else {
            event!(info, artifact = %artifact, bytes = data.len(), "uploading the program");
            self.upload_artifact(&project, &artifact, "v1", data)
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
pub(crate) fn take_page(page: LogPage, seq: &mut i64, buf: &mut VecDeque<LogChunk>) -> bool {
    let Some(last) = page.chunks.last().map(|c| c.seq) else {
        return false;
    };
    *seq = page.next_seq.max(last);
    buf.extend(page.chunks);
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

fn parse_retry_after(s: &str) -> Option<f64> {
    s.trim()
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .map(|x| x.max(0.0))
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
        assert_eq!(parse_retry_after("-3"), Some(0.0));
        assert_eq!(parse_retry_after("soon"), None);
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

//! The blocking client for the Pogoro coordinator (`/v1`), on reqwest's
//! blocking client. Its logic is shared with [`crate::AsyncClient`] (see the
//! retry policy in the crate docs); each call runs on the calling thread.

use std::collections::VecDeque;
use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::auto::{AutoPlan, JobSizeInfo};
use crate::client::{
    with_tls, ClientBuilder, EstimateHook, InvokeOptions, KeyLimits, RunManyOptions, Sleeper,
    Spend, WaitOptions, TRANSFER_CONNECT_TIMEOUT, USER_AGENT,
};
use crate::error::{Error, Result};
use crate::models::{Artifact, Invocation, Job, LogChunk, LogPage};
use crate::runtimes::JobSpec;
use crate::shared::{
    take_page, transport_error, BoxFuture, Core, Fail, Kind, Request, Response, Tally, Transport,
    Written,
};

/// Run a future to its end on this thread. With the blocking transport every
/// step is already finished, so this returns after one poll.
pub(crate) fn block_on<F: Future>(fut: F) -> F::Output {
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::park();
    }
}

/// reqwest's blocking clients: each send finishes before it returns.
pub(crate) struct BlockingHttp {
    /// The coordinator: no redirects.
    http: reqwest::blocking::Client,
    /// The timeout of one coordinator request, answer and body together.
    api_timeout: Duration,
    /// Presigned storage: an idle timeout, no redirects.
    transfer: reqwest::blocking::Client,
    sleep: Sleeper,
}

impl BlockingHttp {
    /// The request on the client its kind goes through. In reqwest's
    /// blocking client a request's own timeout bounds the whole exchange,
    /// body included, while the client's bounds each wait (for the answer,
    /// then for each read of the body).
    fn build(&self, req: Request) -> reqwest::blocking::RequestBuilder {
        let mut b = match req.kind {
            Kind::Api => self.http.request(req.method, &req.url).timeout(
                req.timeout
                    .map_or(self.api_timeout, |t| t.min(self.api_timeout)),
            ),
            // The transfer client's own timeout bounds each wait (for the
            // answer, then for each read of the body): an idle timeout. A
            // per-request timeout would bound the whole download.
            Kind::Download => self.transfer.request(req.method, &req.url),
            // An upload's whole send is bounded, by a time that grows with
            // its size.
            Kind::Upload(d) => self.transfer.request(req.method, &req.url).timeout(d),
        };
        for (k, v) in req.headers {
            b = b.header(k, v);
        }
        if let Some(body) = req.body {
            b = b.body(reqwest::blocking::Body::from(body));
        }
        b
    }
}

/// A failed body read; for a presigned URL only its kind, so no URL can
/// slip into the message.
fn read_error(e: std::io::Error, hide_url: bool) -> String {
    if hide_url {
        format!("reading the answer failed ({:?})", e.kind())
    } else {
        e.to_string()
    }
}

impl Transport for BlockingHttp {
    fn send(&self, req: Request) -> BoxFuture<'_, std::result::Result<Response, String>> {
        use std::io::Read;
        let hide = req.hide_url();
        let result = self.build(req).send().map_err(|e| transport_error(e, hide));
        let result = result.and_then(|mut resp| {
            let status = resp.status().as_u16();
            let headers = resp.headers().clone();
            let mut body = Vec::new();
            resp.read_to_end(&mut body)
                .map_err(|e| read_error(e, hide))?;
            Ok(Response {
                status,
                headers,
                body,
            })
        });
        Box::pin(std::future::ready(result))
    }

    fn download_to(
        &self,
        req: Request,
        file: std::fs::File,
        limit: Option<u64>,
    ) -> BoxFuture<'_, std::result::Result<(Response, Written), Fail>> {
        use std::io::{Read, Write};
        let hide = req.hide_url();
        let result = (|| {
            let mut resp = self
                .build(req)
                .send()
                .map_err(|e| Fail::Net(transport_error(e, hide)))?;
            let status = resp.status().as_u16();
            let headers = resp.headers().clone();
            if !(200..300).contains(&status) {
                let mut body = Vec::new();
                let _ = resp.by_ref().take(64 << 10).read_to_end(&mut body);
                return Ok((
                    Response {
                        status,
                        headers,
                        body,
                    },
                    Tally::new(None).done(),
                ));
            }
            let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
            let mut tally = Tally::new(limit);
            let mut buf = vec![0u8; 256 << 10];
            loop {
                let n = resp
                    .read(&mut buf)
                    .map_err(|e| Fail::Net(read_error(e, hide)))?;
                if n == 0 {
                    break;
                }
                tally.take(&buf[..n])?;
                w.write_all(&buf[..n]).map_err(Fail::Disk)?;
            }
            w.into_inner()
                .map_err(|e| Fail::Disk(e.into_error()))?
                .sync_all()
                .map_err(Fail::Disk)?;
            Ok((
                Response {
                    status,
                    headers,
                    body: vec![],
                },
                tally.done(),
            ))
        })();
        Box::pin(std::future::ready(result))
    }

    fn sleep(&self, d: Duration) -> BoxFuture<'_, ()> {
        (self.sleep)(d);
        Box::pin(std::future::ready(()))
    }

    fn blocking<R: Send + 'static>(
        &self,
        f: Box<dyn FnOnce() -> R + Send + 'static>,
    ) -> BoxFuture<'_, R> {
        Box::pin(std::future::ready(f()))
    }

    #[cfg(feature = "relay")]
    fn both<'a, A: Send + 'a, B: Send + 'a>(
        &'a self,
        a: BoxFuture<'a, A>,
        b: BoxFuture<'a, B>,
    ) -> BoxFuture<'a, (A, B)> {
        let out = std::thread::scope(|s| {
            let second = s.spawn(move || block_on(b));
            let first = block_on(a);
            match second.join() {
                Ok(v) => (first, v),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        });
        Box::pin(std::future::ready(out))
    }
}

impl ClientBuilder {
    /// A blocking [`Client`].
    pub fn build(self) -> Result<Client> {
        let http = with_tls!(reqwest::blocking::Client::builder())
            .timeout(self.timeout)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(USER_AGENT)
            .build()
            .map_err(|e| Error::new(0, "config", e.to_string()))?;
        let transfer = with_tls!(reqwest::blocking::Client::builder())
            .timeout(self.transfer_timeout)
            .connect_timeout(TRANSFER_CONNECT_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(USER_AGENT)
            .build()
            .map_err(|e| Error::new(0, "config", e.to_string()))?;
        let sleep = self
            .sleep
            .clone()
            .unwrap_or_else(|| Arc::new(std::thread::sleep));
        let core = self.core(BlockingHttp {
            http,
            transfer,
            api_timeout: self.timeout,
            sleep,
        })?;
        Ok(Client {
            inner: Arc::new(core),
        })
    }
}

/// Pogoro API client, blocking. `Send + Sync`, and cheap to clone (the clones
/// share one connection pool).
#[derive(Clone)]
pub struct Client {
    inner: Arc<Core<BlockingHttp>>,
}

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the token.
        f.debug_struct("Client")
            .field("base_url", &self.inner.base_url)
            .finish_non_exhaustive()
    }
}

impl Client {
    pub fn builder(base_url: impl Into<String>, token: impl Into<String>) -> ClientBuilder {
        ClientBuilder::with_login(Some(base_url.into()), Some(token.into()))
    }

    /// A builder that finds the server and key on its own (see [`crate::resolve_login`]).
    pub fn env_builder() -> ClientBuilder {
        ClientBuilder::with_login(None, None)
    }

    /// A client with default settings.
    pub fn new(base_url: impl Into<String>, token: impl Into<String>) -> Result<Client> {
        Client::builder(base_url, token).build()
    }

    /// A client that finds its server and key from `PGR_SERVER` / `PGR_API_KEY`
    /// (or the CLI's saved sign-in): no setup needed on a signed-in machine.
    pub fn from_env() -> Result<Client> {
        Client::env_builder().build()
    }

    /// The coordinator URL.
    pub fn base_url(&self) -> &str {
        &self.inner.base_url
    }

    /// Whether GPU mode is on for this client's jobs (a spec's own
    /// [`JobSpec::gpu_enabled`] wins).
    pub fn gpu_enabled(&self) -> bool {
        self.inner.gpu_enabled
    }

    // -- jobs --------------------------------------------------------------

    /// Submit a job with an image and command. `options` are extra SubmitJobRequest
    /// fields (`class`, `env`, `cpu`, ...) using their wire names. See [`Client::submit`]
    /// for runtimes, packages and GPUs. It carries a random idempotency key.
    pub fn run(
        &self,
        image: &str,
        command: &[&str],
        options: Option<Map<String, Value>>,
    ) -> Result<Job> {
        block_on(self.inner.run(image, command, options))
    }

    /// Send a POST /v1/jobs body as it is, such as `plan.body` from
    /// [`Client::plan`] or the fields of [`JobSpec::build`] with `image` and
    /// `command` added. `idempotency_key` works as [`JobSpec::idempotency_key`]
    /// (None: a random one, the same on every retry).
    pub fn submit_body(
        &self,
        body: Map<String, Value>,
        idempotency_key: Option<&str>,
    ) -> Result<Job> {
        block_on(self.inner.submit_body(body, idempotency_key))
    }

    /// Submit a [`JobSpec`] and return at once.
    ///
    /// CUDA libraries (see [`crate::cuda_libs`]) are found in the command,
    /// packages and [`JobSpec::source`] files. On CPUs, one that needs a real
    /// GPU (PyCUDA, TensorRT, ...) is refused before anything is sent (code
    /// [`crate::GPU_REQUIRED`]). A GPU job that needs packages gets them
    /// installed first, in their CUDA 12 builds, by a setup job it waits for
    /// ([`Job::setup_job`]), which is never cancelled and is shared by every
    /// call with the same packages; the next GPU job with the same packages
    /// reuses them. Each submit carries an idempotency key, so a submit that failed on
    /// the way is sent again without starting a second job.
    ///
    /// ```no_run
    /// use pogoro::{Client, JobSpec};
    /// let c = Client::from_env()?;
    /// let job = c.submit(&JobSpec::shell("echo hello"))?;
    /// # Ok::<(), pogoro::Error>(())
    /// ```
    pub fn submit(&self, spec: &JobSpec) -> Result<Job> {
        self.submit_with(spec, None)
    }

    /// The coordinator's public size bounds and prices (GET /v1/job-size), with the
    /// GPU class prices while GPU jobs are accepted.
    pub fn job_size(&self) -> Result<JobSizeInfo> {
        block_on(self.inner.job_size())
    }

    /// The Auto pick for a [`JobSpec::auto`] spec and its estimated price, without
    /// sending it. `plan.body` is exactly what [`Client::submit`] would send,
    /// except that a GPU job with packages also gets them from a setup job.
    ///
    /// ```no_run
    /// use pogoro::{Client, JobSpec};
    /// let c = Client::from_env()?;
    /// let plan = c.plan(&JobSpec::shell("python train.py").auto().source("train.py", "import torch"))?;
    /// println!("{}", plan.describe());
    /// # Ok::<(), pogoro::Error>(())
    /// ```
    pub fn plan(&self, spec: &JobSpec) -> Result<AutoPlan> {
        block_on(self.inner.plan(spec))
    }

    /// [`Client::submit`] with a hook that sees an Auto pick and its price first;
    /// it returning false sends nothing (error code `estimate_declined`). A spec
    /// without [`JobSpec::auto`] is sent as it is and the hook is not called.
    pub fn submit_with(
        &self,
        spec: &JobSpec,
        on_estimate: Option<EstimateHook<'_>>,
    ) -> Result<Job> {
        block_on(self.inner.submit_with(spec, on_estimate))
    }

    /// Run a job, wait for it and return its output: one call, like invoking a function.
    /// The job is cancelled if the wait times out or the cost passes `max_cost_usd`.
    /// A failed job is returned, not an error; see [`Invocation::error_for_status`].
    ///
    /// ```no_run
    /// use pogoro::{Client, InvokeOptions, JobSpec};
    /// let c = Client::from_env()?;
    /// let r = c.invoke(&JobSpec::shell("echo $((6 * 7))"), InvokeOptions::default())?;
    /// println!("{} {:?} {}", r.output, r.exit_code(), r.cost_usd());
    /// # Ok::<(), pogoro::Error>(())
    /// ```
    pub fn invoke(&self, spec: &JobSpec, opts: InvokeOptions<'_>) -> Result<Invocation> {
        block_on(self.inner.invoke(spec, opts))
    }

    /// [`Client::invoke`], then the job's output read as JSON into `T` (see
    /// [`Invocation::json`]). A job that did not succeed is an error (see
    /// [`Invocation::error_for_status`]).
    ///
    /// ```no_run
    /// use pogoro::{Client, InvokeOptions, JobSpec};
    /// #[derive(serde::Deserialize)]
    /// struct Score { accuracy: f64 }
    /// let c = Client::from_env()?;
    /// let spec = JobSpec::shell(r#"echo '{"accuracy": 0.93}'"#);
    /// let s: Score = c.invoke_json(&spec, InvokeOptions::default())?;
    /// # Ok::<(), pogoro::Error>(())
    /// ```
    pub fn invoke_json<T: DeserializeOwned>(
        &self,
        spec: &JobSpec,
        opts: InvokeOptions<'_>,
    ) -> Result<T> {
        self.invoke(spec, opts)?.error_for_status()?.json()
    }

    /// Wait for a submitted job while reading its logs; see [`Client::invoke`].
    pub fn follow(&self, job_id: &str, opts: InvokeOptions<'_>) -> Result<Invocation> {
        block_on(self.inner.follow(job_id, opts))
    }

    /// Run many jobs, `opts.parallel` at a time, and return their
    /// [`Invocation`]s in the order given. Each spec carries its own settings.
    ///
    /// ```no_run
    /// use pogoro::{Client, JobSpec, RunManyOptions};
    /// let c = Client::from_env()?;
    /// let specs: Vec<_> = (0..20)
    ///     .map(|i| JobSpec::shell(format!("python score.py --part {i}")).gpu_enabled(true))
    ///     .collect();
    /// let rs = c.run_many(&specs, RunManyOptions { parallel: 10, max_cost_usd: Some(5.0), ..Default::default() })?;
    /// # Ok::<(), pogoro::Error>(())
    /// ```
    ///
    /// `max_cost_usd` caps the total: once the finished jobs cost more, nothing
    /// more starts, the running ones are cancelled and the error code is
    /// `budget_exceeded`. A job refused because the API key is at its limit of
    /// jobs at once is submitted again when one finishes (waiting up to 30 s
    /// between tries), so `parallel` may be higher than that limit. A failed
    /// job is an [`Invocation`] like any other; an error (a refused submit, a
    /// timeout) is returned after the running jobs are cancelled. See
    /// [`Client::run_many_settled`] to keep going past errors.
    pub fn run_many(&self, specs: &[JobSpec], opts: RunManyOptions<'_>) -> Result<Vec<Invocation>> {
        self.run_many_inner(specs, opts, false)?
            .into_iter()
            .collect()
    }

    /// [`Client::run_many`] that keeps going past errors: each item is its
    /// job's [`Invocation`] or the error it met. Only passing the total
    /// `max_cost_usd` stops it.
    pub fn run_many_settled(
        &self,
        specs: &[JobSpec],
        opts: RunManyOptions<'_>,
    ) -> Result<Vec<Result<Invocation>>> {
        self.run_many_inner(specs, opts, true)
    }

    fn run_many_inner(
        &self,
        specs: &[JobSpec],
        opts: RunManyOptions<'_>,
        keep_errors: bool,
    ) -> Result<Vec<Result<Invocation>>> {
        let batch = crate::shared::Batch::new(specs, opts, keep_errors)?;
        std::thread::scope(|s| {
            for _ in 0..batch.workers() {
                s.spawn(|| block_on(self.inner.run_worker(&batch)));
            }
        });
        batch.finish()
    }

    /// Run a Linux program from this machine: upload the executable at `path`
    /// as an input file (once; the same bytes are reused) and submit `spec`
    /// running it with `args`. Returns at once; [`Client::follow`] waits and
    /// reads its output.
    ///
    /// The file must be a 64-bit Linux executable for x86_64 or aarch64 (the
    /// job's `arch` is set to match); anything else is refused before upload.
    /// A static build (musl) runs on any image; [`crate::build_linux`] makes
    /// one from a Cargo project, on macOS and Windows too. `spec` gives the
    /// size, environment, image and the rest; its command is replaced. With no
    /// image or runtime it runs on the `ubuntu` runtime.
    ///
    /// ```no_run
    /// use pogoro::{Client, InvokeOptions, JobSpec};
    /// let c = Client::from_env()?;
    /// let bin = pogoro::build_linux(".", "simulate")?;
    /// let job = c.run_binary(&bin, &["--steps", "1000"], &JobSpec::default().cpu(8))?;
    /// let r = c.follow(&job.id, InvokeOptions::default())?;
    /// print!("{}", r.output);
    /// # Ok::<(), pogoro::Error>(())
    /// ```
    pub fn run_binary(&self, path: impl AsRef<Path>, args: &[&str], spec: &JobSpec) -> Result<Job> {
        let path = path.as_ref();
        let data = crate::linux::read_binary(path)?;
        let name = crate::linux::file_name(path);
        block_on(self.inner.run_binary(&data, &name, args, spec))
    }

    /// Submit `spec` with local files as its inputs and return the job.
    ///
    /// With [`Transfer::Store`](crate::Transfer::Store) (the default) each
    /// file is uploaded as an artifact (`upload-<name>-<hash>`, reused for the
    /// same bytes) and named in the job's `inputs` with its size and SHA-256,
    /// as before. With [`Transfer::Relay`](crate::Transfer::Relay) or
    /// [`Transfer::Auto`](crate::Transfer::Auto) (feature `relay`) the files
    /// stream to the host through a Pogoro relay, end-to-end encrypted with a
    /// key made for this job, once a host holds the job: this call returns
    /// when the host has every file (or, durable, once it was left to the
    /// store copy). See [`crate::transfer`] for the whole flow and its
    /// fallbacks. Outputs come back through the store as before.
    ///
    /// ```no_run
    /// use pogoro::{Client, InputsMode, InvokeOptions, JobSpec, TransferOptions, Upload};
    /// let c = Client::from_env()?;
    /// let spec = JobSpec::new(["wc", "-l", "/work/data.csv"]);
    /// let opts = TransferOptions::auto().inputs_mode(InputsMode::Durable);
    /// let job = c.submit_files(&spec, &[Upload::new("data.csv", "/work/data.csv")], &opts)?;
    /// let r = c.follow(&job.id, InvokeOptions::default())?;
    /// print!("{}", r.output);
    /// # Ok::<(), pogoro::Error>(())
    /// ```
    pub fn submit_files(
        &self,
        spec: &JobSpec,
        files: &[crate::Upload],
        opts: &crate::TransferOptions,
    ) -> Result<Job> {
        block_on(self.inner.submit_files(spec, files, opts))
    }

    /// Cancel, ignoring a refusal (the job may have finished meanwhile).
    pub fn cancel_quietly(&self, job_id: &str) {
        block_on(self.inner.cancel_quietly(job_id))
    }

    pub fn get(&self, job_id: &str) -> Result<Job> {
        block_on(self.inner.get(job_id))
    }

    pub fn cancel(&self, job_id: &str) -> Result<()> {
        block_on(self.inner.cancel(job_id))
    }

    /// The newest `limit` jobs (the API has no cursor for /jobs).
    pub fn list(&self, limit: u32) -> Result<Vec<Job>> {
        block_on(self.inner.list(limit))
    }

    /// Poll until the job is terminal; the poll interval grows by `backoff` up to `max_poll`.
    pub fn wait(&self, job_id: &str, opts: WaitOptions) -> Result<Job> {
        self.wait_with(job_id, opts, None, &mut |_| {})
    }

    /// [`Client::wait`] with a cost limit and a callback after each read. A job whose
    /// cost passes `max_cost_micros` is cancelled and the error code is `budget_exceeded`.
    pub fn wait_with(
        &self,
        job_id: &str,
        opts: WaitOptions,
        max_cost_micros: Option<i64>,
        on_poll: &mut dyn FnMut(&Job),
    ) -> Result<Job> {
        block_on(self.inner.wait_with(job_id, opts, max_cost_micros, on_poll))
    }

    /// One page of log chunks after `after_seq`.
    pub fn logs_page(&self, job_id: &str, after_seq: i64, limit: u32) -> Result<LogPage> {
        block_on(self.inner.page(job_id, after_seq, limit, None))
    }

    /// Every stored log chunk after `after_seq`, following pages lazily. For a
    /// job that ran as parts, every part's lines come merged, each prefixed
    /// `[part N] `; see [`Client::part_logs`] for one part.
    pub fn logs(&self, job_id: &str, after_seq: i64, limit: u32) -> Logs<'_> {
        Logs {
            client: self,
            job_id: job_id.to_string(),
            after_seq,
            limit,
            part: None,
            buf: VecDeque::new(),
            done: false,
        }
    }

    /// [`Client::logs`] of one part (from 0) of a job that ran as parts.
    pub fn part_logs(&self, job_id: &str, part: u32, after_seq: i64, limit: u32) -> Logs<'_> {
        Logs {
            part: Some(part),
            ..self.logs(job_id, after_seq, limit)
        }
    }

    /// Every stored log line of a job, as one string.
    pub fn output(&self, job_id: &str) -> Result<String> {
        block_on(self.inner.output(job_id))
    }

    // -- account and costs ---------------------------------------------------

    /// Who this token is (GET /v1/whoami): a quick check that the key works.
    pub fn whoami(&self) -> Result<Value> {
        block_on(self.inner.whoami())
    }

    /// This API key's limits and what it has used (the `key` part of whoami):
    /// `monthly_spend_limit_micros`, `daily_job_limit`, `concurrent_job_limit`,
    /// `expires_at` and `usage` (`spend_this_month_micros`, `jobs_today`,
    /// `jobs_running`, `day_resets_at`, `month_resets_at`). Empty when signed in
    /// as a person, or when the coordinator does not report key limits.
    pub fn key_usage(&self) -> Result<Map<String, Value>> {
        block_on(self.inner.key_usage())
    }

    // -- API keys (a person's sign-in or an account:admin key) ----------------

    /// Your account's API keys (GET /v1/keys).
    pub fn list_keys(&self) -> Result<Vec<Value>> {
        block_on(self.inner.list_keys())
    }

    /// Create an API key. `scopes` None means [`crate::DEFAULT_KEY_SCOPES`] (jobs,
    /// artifacts, secrets; never account:admin). The answer holds the secret once,
    /// in `token`; it cannot be read again.
    pub fn create_key(
        &self,
        name: &str,
        scopes: Option<&[&str]>,
        limits: &KeyLimits,
    ) -> Result<Value> {
        block_on(self.inner.create_key(name, scopes, limits))
    }

    /// Change a key's name or limits. Left out (None): unchanged. 0 (or "" for
    /// `expires_at`) removes that limit.
    pub fn update_key(
        &self,
        key_id: &str,
        name: Option<&str>,
        limits: &KeyLimits,
    ) -> Result<Value> {
        block_on(self.inner.update_key(key_id, name, limits))
    }

    /// Revoke a key at once; requests that use it then get 401.
    pub fn delete_key(&self, key_id: &str) -> Result<()> {
        block_on(self.inner.delete_key(key_id))
    }

    /// Your account's billing summary in USD micros (GET /v1/billing). A person's
    /// sign-in only; API keys get 403.
    pub fn billing(&self) -> Result<Value> {
        block_on(self.inner.billing())
    }

    /// Cost of the newest `limit` jobs, from the job list (works with an API key).
    pub fn spend(&self, limit: u32) -> Result<Spend> {
        block_on(self.inner.spend(limit))
    }

    // -- projects and artifacts ---------------------------------------------

    /// Your account's project named "default", else its first project.
    pub fn default_project_id(&self) -> Result<String> {
        block_on(self.inner.default_project_id())
    }

    /// Every artifact visible to the token.
    pub fn list_artifacts(&self) -> Result<Vec<Artifact>> {
        block_on(self.inner.list_artifacts())
    }

    /// The id of `name@version` in `project_id`, if it exists.
    pub fn find_artifact(
        &self,
        project_id: &str,
        name: &str,
        version: &str,
    ) -> Result<Option<String>> {
        block_on(self.inner.find_artifact(project_id, name, version))
    }

    /// Create `name@version`, PUT `data` to its presigned URL, complete it, return its id.
    pub fn upload_artifact(
        &self,
        project_id: &str,
        name: &str,
        version: &str,
        data: &[u8],
    ) -> Result<String> {
        let data = bytes::Bytes::copy_from_slice(data);
        block_on(self.inner.upload_artifact(project_id, name, version, data))
    }

    /// The bytes of an artifact, fetched through its presigned GET URL. For
    /// a large file, [`Client::download_artifact_to`] does not hold it in
    /// memory.
    pub fn download_artifact(&self, artifact_id: &str) -> Result<Vec<u8>> {
        block_on(self.inner.download_artifact(artifact_id))
    }

    /// Write an artifact's file to `path` as it arrives (through a `.part`
    /// file next to it, renamed once complete; nothing is left on failure),
    /// and return the bytes written. A download fails only when no byte
    /// arrives for [`ClientBuilder::transfer_timeout`].
    pub fn download_artifact_to(&self, artifact_id: &str, path: impl AsRef<Path>) -> Result<u64> {
        block_on(self.inner.download_artifact_to(artifact_id, path.as_ref()))
    }
}

/// Iterator over log chunks returned by [`Client::logs`]. Stops after the first error.
pub struct Logs<'a> {
    client: &'a Client,
    job_id: String,
    after_seq: i64,
    limit: u32,
    part: Option<u32>,
    buf: VecDeque<LogChunk>,
    done: bool,
}

impl Iterator for Logs<'_> {
    type Item = Result<LogChunk>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(c) = self.buf.pop_front() {
            return Some(Ok(c));
        }
        if self.done {
            return None;
        }
        let page = self
            .client
            .inner
            .page(&self.job_id, self.after_seq, self.limit, self.part);
        match block_on(page) {
            Err(e) => {
                self.done = true;
                Some(Err(e))
            }
            Ok(page) => {
                if !take_page(page, &mut self.after_seq, &mut self.buf) {
                    self.done = true;
                }
                self.buf.pop_front().map(Ok)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_on_waits_for_a_wake() {
        // A future that is pending once, and wakes itself from another thread.
        let mut woke = false;
        let n = block_on(std::future::poll_fn(move |cx| {
            if woke {
                return Poll::Ready(7);
            }
            woke = true;
            let w = cx.waker().clone();
            std::thread::spawn(move || w.wake());
            Poll::Pending
        }));
        assert_eq!(n, 7);
    }
}

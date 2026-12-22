//! The async client, on reqwest's async client and tokio (feature `async`).
//! It shares its logic with the blocking [`crate::Client`]: the same retries,
//! idempotency keys, GPU fallback, CUDA library checks and setup jobs.

use std::collections::VecDeque;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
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
    take_page, transport_error, Batch, BoxFuture, Core, Fail, Kind, Request, Response, Tally,
    Transport, Written,
};

/// reqwest's async clients and tokio's timer.
pub(crate) struct AsyncHttp {
    /// The coordinator: a total timeout, no redirects.
    http: reqwest::Client,
    /// That timeout, which a request can only shorten.
    api_timeout: Duration,
    /// Presigned GETs: an idle (read) timeout, no total one.
    download: reqwest::Client,
    /// Presigned PUTs: each request's own limit. (reqwest's read timeout
    /// also runs while a body is sent, so uploads cannot use it.)
    upload: reqwest::Client,
    /// A test's sleep function, called in place of tokio's.
    sleep: Option<Sleeper>,
}

impl AsyncHttp {
    fn build(&self, req: Request) -> reqwest::RequestBuilder {
        let mut b = match req.kind {
            Kind::Api => match req.timeout {
                Some(t) => self
                    .http
                    .request(req.method, &req.url)
                    .timeout(t.min(self.api_timeout)),
                None => self.http.request(req.method, &req.url),
            },
            Kind::Download => self.download.request(req.method, &req.url),
            Kind::Upload(d) => self.upload.request(req.method, &req.url).timeout(d),
        };
        for (k, v) in req.headers {
            b = b.header(k, v);
        }
        if let Some(body) = req.body {
            b = b.body(body);
        }
        b
    }
}

impl Transport for AsyncHttp {
    fn download_to(
        &self,
        req: Request,
        file: std::fs::File,
        limit: Option<u64>,
    ) -> BoxFuture<'_, std::result::Result<(Response, Written), Fail>> {
        Box::pin(async move {
            use tokio::io::AsyncWriteExt;
            let hide = req.hide_url();
            let mut resp = self
                .build(req)
                .send()
                .await
                .map_err(|e| Fail::Net(transport_error(e, hide)))?;
            let status = resp.status().as_u16();
            let headers = resp.headers().clone();
            if !(200..300).contains(&status) {
                let mut body = Vec::new();
                while let Ok(Some(c)) = resp.chunk().await {
                    body.extend_from_slice(&c);
                    if body.len() >= 64 << 10 {
                        break;
                    }
                }
                return Ok((
                    Response {
                        status,
                        headers,
                        body,
                    },
                    Tally::new(None).done(),
                ));
            }
            let mut file = tokio::fs::File::from_std(file);
            let mut tally = Tally::new(limit);
            while let Some(c) = resp
                .chunk()
                .await
                .map_err(|e| Fail::Net(transport_error(e, hide)))?
            {
                tally.take(&c)?;
                file.write_all(&c).await.map_err(Fail::Disk)?;
            }
            file.flush().await.map_err(Fail::Disk)?;
            file.sync_all().await.map_err(Fail::Disk)?;
            Ok((
                Response {
                    status,
                    headers,
                    body: vec![],
                },
                tally.done(),
            ))
        })
    }

    fn send(&self, req: Request) -> BoxFuture<'_, std::result::Result<Response, String>> {
        Box::pin(async move {
            let hide = req.hide_url();
            let resp = self
                .build(req)
                .send()
                .await
                .map_err(|e| transport_error(e, hide))?;
            let status = resp.status().as_u16();
            let headers = resp.headers().clone();
            let body = resp.bytes().await.map_err(|e| transport_error(e, hide))?;
            Ok(Response {
                status,
                headers,
                body: body.to_vec(),
            })
        })
    }

    fn sleep(&self, d: Duration) -> BoxFuture<'_, ()> {
        match &self.sleep {
            Some(f) => {
                f(d);
                Box::pin(std::future::ready(()))
            }
            None => Box::pin(tokio::time::sleep(d)),
        }
    }

    fn blocking<R: Send + 'static>(
        &self,
        f: Box<dyn FnOnce() -> R + Send + 'static>,
    ) -> BoxFuture<'_, R> {
        Box::pin(async move {
            match tokio::task::spawn_blocking(f).await {
                Ok(v) => v,
                Err(e) => match e.try_into_panic() {
                    Ok(panic) => std::panic::resume_unwind(panic),
                    Err(e) => panic!("pogoro: blocking task ended: {e}"),
                },
            }
        })
    }

    #[cfg(feature = "relay")]
    fn both<'a, A: Send + 'a, B: Send + 'a>(
        &'a self,
        mut a: BoxFuture<'a, A>,
        mut b: BoxFuture<'a, B>,
    ) -> BoxFuture<'a, (A, B)> {
        Box::pin(async move {
            let (mut ra, mut rb) = (None, None);
            std::future::poll_fn(|cx| {
                if ra.is_none() {
                    if let Poll::Ready(v) = a.as_mut().poll(cx) {
                        ra = Some(v);
                    }
                }
                if rb.is_none() {
                    if let Poll::Ready(v) = b.as_mut().poll(cx) {
                        rb = Some(v);
                    }
                }
                if ra.is_some() && rb.is_some() {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await;
            (
                ra.expect("polled to the end"),
                rb.expect("polled to the end"),
            )
        })
    }
}

impl ClientBuilder {
    /// An [`AsyncClient`]. Its calls need a tokio runtime with the timer on.
    pub fn build_async(self) -> Result<AsyncClient> {
        let config = |e: reqwest::Error| Error::new(0, "config", e.to_string());
        let http = with_tls!(reqwest::Client::builder())
            .timeout(self.timeout)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(USER_AGENT)
            .build()
            .map_err(config)?;
        let download = with_tls!(reqwest::Client::builder())
            .read_timeout(self.transfer_timeout)
            .connect_timeout(TRANSFER_CONNECT_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(USER_AGENT)
            .build()
            .map_err(config)?;
        let upload = with_tls!(reqwest::Client::builder())
            .connect_timeout(TRANSFER_CONNECT_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(USER_AGENT)
            .build()
            .map_err(config)?;
        let sleep = self.sleep.clone();
        let core = self.core(AsyncHttp {
            http,
            api_timeout: self.timeout,
            download,
            upload,
            sleep,
        })?;
        Ok(AsyncClient {
            inner: Arc::new(core),
        })
    }
}

/// Pogoro API client for async code, on tokio (feature `async`). The same
/// calls as the blocking [`crate::Client`], as `async fn`s; see each one
/// there for what it does. `Send + Sync`, cheap to clone, and its futures are
/// `Send`, so they can be spawned.
///
/// ```no_run
/// # async fn run() -> pogoro::Result<()> {
/// use pogoro::{AsyncClient, InvokeOptions, JobSpec};
/// let c = AsyncClient::from_env()?;
/// let r = c.invoke(&JobSpec::shell("echo hello"), InvokeOptions::default()).await?;
/// print!("{}", r.output);
/// # Ok(()) }
/// ```
#[derive(Clone)]
pub struct AsyncClient {
    inner: Arc<Core<AsyncHttp>>,
}

impl std::fmt::Debug for AsyncClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the token.
        f.debug_struct("AsyncClient")
            .field("base_url", &self.inner.base_url)
            .finish_non_exhaustive()
    }
}

impl AsyncClient {
    /// A builder; finish it with [`ClientBuilder::build_async`].
    pub fn builder(base_url: impl Into<String>, token: impl Into<String>) -> ClientBuilder {
        ClientBuilder::with_login(Some(base_url.into()), Some(token.into()))
    }

    /// A builder that finds the server and key on its own (see
    /// [`crate::resolve_login`]); finish it with [`ClientBuilder::build_async`].
    pub fn env_builder() -> ClientBuilder {
        ClientBuilder::with_login(None, None)
    }

    /// A client with default settings.
    pub fn new(base_url: impl Into<String>, token: impl Into<String>) -> Result<AsyncClient> {
        AsyncClient::builder(base_url, token).build_async()
    }

    /// A client that finds its server and key from `PGR_SERVER` / `PGR_API_KEY`
    /// (or the CLI's saved sign-in).
    pub fn from_env() -> Result<AsyncClient> {
        AsyncClient::env_builder().build_async()
    }

    /// The coordinator URL.
    pub fn base_url(&self) -> &str {
        &self.inner.base_url
    }

    /// Whether GPU mode is on for this client's jobs.
    pub fn gpu_enabled(&self) -> bool {
        self.inner.gpu_enabled
    }

    // -- jobs --------------------------------------------------------------

    /// Submit a job with an image and command (see `Client::run`).
    pub async fn run(
        &self,
        image: &str,
        command: &[&str],
        options: Option<Map<String, Value>>,
    ) -> Result<Job> {
        self.inner.run(image, command, options).await
    }

    /// Send a POST /v1/jobs body as it is (see `Client::submit_body`).
    pub async fn submit_body(
        &self,
        body: Map<String, Value>,
        idempotency_key: Option<&str>,
    ) -> Result<Job> {
        self.inner.submit_body(body, idempotency_key).await
    }

    /// Submit a [`JobSpec`] and return at once (see `Client::submit`).
    pub async fn submit(&self, spec: &JobSpec) -> Result<Job> {
        self.inner.submit_with(spec, None).await
    }

    /// Submit with a hook that sees an Auto pick first (see `Client::submit_with`).
    pub async fn submit_with(
        &self,
        spec: &JobSpec,
        on_estimate: Option<EstimateHook<'_>>,
    ) -> Result<Job> {
        self.inner.submit_with(spec, on_estimate).await
    }

    /// The coordinator's public size bounds and prices.
    pub async fn job_size(&self) -> Result<JobSizeInfo> {
        self.inner.job_size().await
    }

    /// The Auto pick for a spec and its price, without sending it (see `Client::plan`).
    pub async fn plan(&self, spec: &JobSpec) -> Result<AutoPlan> {
        self.inner.plan(spec).await
    }

    /// Run a job, wait for it and return its output (see `Client::invoke`).
    pub async fn invoke(&self, spec: &JobSpec, opts: InvokeOptions<'_>) -> Result<Invocation> {
        self.inner.invoke(spec, opts).await
    }

    /// [`AsyncClient::invoke`], then the output read as JSON into `T` (see
    /// [`Invocation::json`]); a job that did not succeed is an error.
    pub async fn invoke_json<T: DeserializeOwned>(
        &self,
        spec: &JobSpec,
        opts: InvokeOptions<'_>,
    ) -> Result<T> {
        self.invoke(spec, opts).await?.error_for_status()?.json()
    }

    /// Wait for a submitted job while reading its logs (see `Client::follow`).
    pub async fn follow(&self, job_id: &str, opts: InvokeOptions<'_>) -> Result<Invocation> {
        self.inner.follow(job_id, opts).await
    }

    /// Run many jobs, `opts.parallel` at a time, in the order given (see
    /// `Client::run_many`). The jobs are followed concurrently in the
    /// calling task: no more than `parallel` are submitted or running at once.
    pub async fn run_many(
        &self,
        specs: &[JobSpec],
        opts: RunManyOptions<'_>,
    ) -> Result<Vec<Invocation>> {
        self.run_many_inner(specs, opts, false)
            .await?
            .into_iter()
            .collect()
    }

    /// [`AsyncClient::run_many`] that keeps going past errors (see `Client::run_many_settled`).
    pub async fn run_many_settled(
        &self,
        specs: &[JobSpec],
        opts: RunManyOptions<'_>,
    ) -> Result<Vec<Result<Invocation>>> {
        self.run_many_inner(specs, opts, true).await
    }

    async fn run_many_inner(
        &self,
        specs: &[JobSpec],
        opts: RunManyOptions<'_>,
        keep_errors: bool,
    ) -> Result<Vec<Result<Invocation>>> {
        let batch = Batch::new(specs, opts, keep_errors)?;
        let workers: Vec<BoxFuture<'_, ()>> = (0..batch.workers())
            .map(|_| Box::pin(self.inner.run_worker(&batch)) as BoxFuture<'_, ()>)
            .collect();
        join_all(workers).await;
        batch.finish()
    }

    /// Submit `spec` with local files as its inputs (see
    /// `Client::submit_files`). Relay streams run on tokio's blocking pool;
    /// the files are hashed on the calling task.
    pub async fn submit_files(
        &self,
        spec: &JobSpec,
        files: &[crate::Upload],
        opts: &crate::TransferOptions,
    ) -> Result<Job> {
        self.inner.submit_files(spec, files, opts).await
    }

    /// Upload a Linux program and submit a job that runs it (see
    /// `Client::run_binary`). The file is read with tokio.
    pub async fn run_binary(
        &self,
        path: impl AsRef<Path>,
        args: &[&str],
        spec: &JobSpec,
    ) -> Result<Job> {
        let path = path.as_ref();
        let err = |e| crate::linux::read_error(path, e);
        let len = tokio::fs::metadata(path).await.map_err(err)?.len();
        crate::linux::check_size(path, len)?;
        let data = tokio::fs::read(path).await.map_err(err)?;
        let name = crate::linux::file_name(path);
        self.inner.run_binary(&data, &name, args, spec).await
    }

    /// Cancel, ignoring a refusal (the job may have finished meanwhile).
    pub async fn cancel_quietly(&self, job_id: &str) {
        self.inner.cancel_quietly(job_id).await
    }

    pub async fn get(&self, job_id: &str) -> Result<Job> {
        self.inner.get(job_id).await
    }

    pub async fn cancel(&self, job_id: &str) -> Result<()> {
        self.inner.cancel(job_id).await
    }

    /// The newest `limit` jobs.
    pub async fn list(&self, limit: u32) -> Result<Vec<Job>> {
        self.inner.list(limit).await
    }

    /// Poll until the job is terminal (see `Client::wait`).
    pub async fn wait(&self, job_id: &str, opts: WaitOptions) -> Result<Job> {
        self.inner
            .wait_with(job_id, opts, None, &mut |_: &Job| {})
            .await
    }

    /// [`AsyncClient::wait`] with a cost limit and a callback after each read
    /// (see `Client::wait_with`).
    pub async fn wait_with(
        &self,
        job_id: &str,
        opts: WaitOptions,
        max_cost_micros: Option<i64>,
        on_poll: &mut (dyn FnMut(&Job) + Send),
    ) -> Result<Job> {
        self.inner
            .wait_with(job_id, opts, max_cost_micros, on_poll)
            .await
    }

    /// One page of log chunks after `after_seq`.
    pub async fn logs_page(&self, job_id: &str, after_seq: i64, limit: u32) -> Result<LogPage> {
        self.inner.page(job_id, after_seq, limit, None).await
    }

    /// Every stored log chunk after `after_seq`, as a [`LogStream`] that reads
    /// pages as it goes. It owns a clone of the client, so it can outlive it.
    ///
    /// ```no_run
    /// # async fn run(c: pogoro::AsyncClient) -> pogoro::Result<()> {
    /// let mut logs = c.logs("job-id", 0, 500);
    /// while let Some(chunk) = logs.next_chunk().await {
    ///     print!("{}", chunk?.text);
    /// }
    /// # Ok(()) }
    /// ```
    pub fn logs(&self, job_id: &str, after_seq: i64, limit: u32) -> LogStream {
        LogStream {
            core: self.inner.clone(),
            job_id: job_id.to_string(),
            after_seq,
            limit,
            part: None,
            buf: VecDeque::new(),
            done: false,
            pending: None,
        }
    }

    /// [`AsyncClient::logs`] of one part (from 0) of a job that ran as parts.
    pub fn part_logs(&self, job_id: &str, part: u32, after_seq: i64, limit: u32) -> LogStream {
        LogStream {
            part: Some(part),
            ..self.logs(job_id, after_seq, limit)
        }
    }

    /// Every stored log line of a job, as one string.
    pub async fn output(&self, job_id: &str) -> Result<String> {
        self.inner.output(job_id).await
    }

    // -- account and costs ---------------------------------------------------

    /// Who this token is: a quick check that the key works.
    pub async fn whoami(&self) -> Result<Value> {
        self.inner.whoami().await
    }

    /// This API key's limits and what it has used (see `Client::key_usage`).
    pub async fn key_usage(&self) -> Result<Map<String, Value>> {
        self.inner.key_usage().await
    }

    /// Your account's API keys.
    pub async fn list_keys(&self) -> Result<Vec<Value>> {
        self.inner.list_keys().await
    }

    /// Create an API key (see `Client::create_key`); the answer holds the secret once.
    pub async fn create_key(
        &self,
        name: &str,
        scopes: Option<&[&str]>,
        limits: &KeyLimits,
    ) -> Result<Value> {
        self.inner.create_key(name, scopes, limits).await
    }

    /// Change a key's name or limits (see `Client::update_key`).
    pub async fn update_key(
        &self,
        key_id: &str,
        name: Option<&str>,
        limits: &KeyLimits,
    ) -> Result<Value> {
        self.inner.update_key(key_id, name, limits).await
    }

    /// Revoke a key at once.
    pub async fn delete_key(&self, key_id: &str) -> Result<()> {
        self.inner.delete_key(key_id).await
    }

    /// Your account's billing summary in USD micros (a person's sign-in only).
    pub async fn billing(&self) -> Result<Value> {
        self.inner.billing().await
    }

    /// Cost of the newest `limit` jobs.
    pub async fn spend(&self, limit: u32) -> Result<Spend> {
        self.inner.spend(limit).await
    }

    // -- projects and artifacts ---------------------------------------------

    /// Your account's project named "default", else its first project.
    pub async fn default_project_id(&self) -> Result<String> {
        self.inner.default_project_id().await
    }

    /// Every artifact visible to the token.
    pub async fn list_artifacts(&self) -> Result<Vec<Artifact>> {
        self.inner.list_artifacts().await
    }

    /// The id of `name@version` in `project_id`, if it exists.
    pub async fn find_artifact(
        &self,
        project_id: &str,
        name: &str,
        version: &str,
    ) -> Result<Option<String>> {
        self.inner.find_artifact(project_id, name, version).await
    }

    /// Upload an artifact through its presigned URL and return its id.
    pub async fn upload_artifact(
        &self,
        project_id: &str,
        name: &str,
        version: &str,
        data: &[u8],
    ) -> Result<String> {
        let data = bytes::Bytes::copy_from_slice(data);
        self.inner
            .upload_artifact(project_id, name, version, data)
            .await
    }

    /// The bytes of an artifact, fetched through its presigned GET URL.
    pub async fn download_artifact(&self, artifact_id: &str) -> Result<Vec<u8>> {
        self.inner.download_artifact(artifact_id).await
    }

    /// See [`crate::Client::download_artifact_to`]: streams to `path`.
    pub async fn download_artifact_to(
        &self,
        artifact_id: &str,
        path: impl AsRef<Path>,
    ) -> Result<u64> {
        self.inner
            .download_artifact_to(artifact_id, path.as_ref())
            .await
    }
}

/// Log chunks from [`AsyncClient::logs`], as a [`futures_core::Stream`]
/// (`StreamExt::next` from `futures` works), or one at a time with
/// [`LogStream::next_chunk`]. Ends after the first error.
pub struct LogStream {
    core: Arc<Core<AsyncHttp>>,
    job_id: String,
    after_seq: i64,
    limit: u32,
    part: Option<u32>,
    buf: VecDeque<LogChunk>,
    done: bool,
    pending: Option<BoxFuture<'static, Result<LogPage>>>,
}

impl LogStream {
    /// The next chunk, None at the end.
    pub async fn next_chunk(&mut self) -> Option<Result<LogChunk>> {
        std::future::poll_fn(|cx| self.poll_chunk(cx)).await
    }

    fn poll_chunk(&mut self, cx: &mut Context<'_>) -> Poll<Option<Result<LogChunk>>> {
        loop {
            if let Some(c) = self.buf.pop_front() {
                return Poll::Ready(Some(Ok(c)));
            }
            if self.done {
                return Poll::Ready(None);
            }
            let fut = self.pending.get_or_insert_with(|| {
                let core = self.core.clone();
                let (id, after, limit, part) =
                    (self.job_id.clone(), self.after_seq, self.limit, self.part);
                Box::pin(async move { core.page(&id, after, limit, part).await })
            });
            let page = match fut.as_mut().poll(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(p) => p,
            };
            self.pending = None;
            match page {
                Err(e) => {
                    self.done = true;
                    return Poll::Ready(Some(Err(e)));
                }
                Ok(page) => {
                    if !take_page(page, &mut self.after_seq, &mut self.buf) {
                        self.done = true;
                    }
                }
            }
        }
    }
}

impl futures_core::Stream for LogStream {
    type Item = Result<LogChunk>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.poll_chunk(cx)
    }
}

impl std::fmt::Debug for LogStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogStream")
            .field("job_id", &self.job_id)
            .field("after_seq", &self.after_seq)
            .finish_non_exhaustive()
    }
}

/// Run every future at once in this task until all of them end.
async fn join_all(mut futs: Vec<BoxFuture<'_, ()>>) {
    std::future::poll_fn(move |cx| {
        futs.retain_mut(|f| f.as_mut().poll(cx).is_pending());
        if futs.is_empty() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await
}

//! What both clients share: sign-in lookup, server URL checks, idempotency
//! keys, options and the builder.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::auto::AutoPlan;
use crate::error::{Error, Result};
use crate::models::Invocation;
use crate::shared::hex;

/// The request header that carries a submit's idempotency key.
pub const IDEMPOTENCY_HEADER: &str = "Idempotency-Key";
/// The response header that says the coordinator answered a repeated key with
/// the job it already had.
pub const REPLAYED_HEADER: &str = "Idempotent-Replayed";

/// Scopes `create_key` gives a key unless others are named: enough for jobs,
/// remote functions (artifacts) and their secrets; never account:admin.
pub const DEFAULT_KEY_SCOPES: &[&str] = &["jobs:read", "jobs:write", "artifacts", "secrets"];

/// CPUs for GPU code on the CUDA fallback, unless the spec sizes the job
/// (Auto's size for a model on the CPU).
pub const FALLBACK_CPU: i64 = 4;
/// Memory in MB for GPU code on the CUDA fallback, unless the spec sizes the job.
pub const FALLBACK_RAM_MB: i64 = 8192;

/// The production Pogoro coordinator.
pub const PRODUCTION_COORDINATOR: &str = "https://pogoro.net";

pub(crate) const USER_AGENT: &str = concat!("pogoro-rust/", env!("CARGO_PKG_VERSION"));

/// `PGR_<name>`, else "". Blank values count as unset.
pub fn getenv(name: &str) -> String {
    std::env::var(format!("PGR_{name}"))
        .map(|v| v.trim().to_string())
        .unwrap_or_default()
}

/// Where the CLI saves its sign-in: `~/.pogoro/config.json`.
pub fn config_path() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    Some(
        std::path::PathBuf::from(home)
            .join(".pogoro")
            .join("config.json"),
    )
}

fn saved_login() -> (String, String) {
    let Some(text) = config_path().and_then(|p| std::fs::read_to_string(p).ok()) else {
        return (String::new(), String::new());
    };
    let Ok(v) = serde_json::from_str::<Value>(&text) else {
        return (String::new(), String::new());
    };
    // The newer encrypted config (version 2) is not read here: set PGR_API_KEY instead.
    if v.get("version").and_then(Value::as_i64) == Some(2) {
        return (String::new(), String::new());
    }
    let s = |k: &str| {
        v.get(k)
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string()
    };
    (s("server"), s("token"))
}

fn canonical(url: &str) -> Option<String> {
    let u = reqwest::Url::parse(url.trim()).ok()?;
    Some(format!(
        "{}://{}:{}",
        u.scheme(),
        u.host_str()?.to_ascii_lowercase(),
        u.port_or_known_default()?
    ))
}

/// Find the server and token the way the CLI does. Server: `base_url`,
/// `PGR_SERVER`, the saved sign-in's server, then <https://pogoro.net>. Token:
/// `token`, `PGR_API_KEY`, `PGR_TOKEN`, then the saved
/// sign-in's token, only for the server it belongs to.
pub fn resolve_login(base_url: Option<&str>, token: Option<&str>) -> Result<(String, String)> {
    let (saved_server, saved_token) = saved_login();
    let pick = |v: Option<&str>| {
        v.map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    let server = pick(base_url)
        .or_else(|| pick(Some(&getenv("SERVER"))))
        .or_else(|| pick(Some(&saved_server)))
        .unwrap_or_else(|| PRODUCTION_COORDINATOR.to_string());
    let mut tok = pick(token)
        .or_else(|| pick(Some(&getenv("API_KEY"))))
        .or_else(|| pick(Some(&getenv("TOKEN"))));
    if tok.is_none() && !saved_token.is_empty() && !saved_server.is_empty() {
        let same =
            canonical(&saved_server).is_some() && canonical(&saved_server) == canonical(&server);
        if same {
            tok = Some(saved_token);
        }
    }
    match tok {
        Some(t) => Ok((server, t)),
        None => Err(Error::new(
            0,
            "not_signed_in",
            format!(
                "no Pogoro API key: set PGR_API_KEY (create one at {}/account), pass a token, or sign in with the CLI",
                server.trim_end_matches('/')
            ),
        )),
    }
}

/// The URL without a trailing slash. Plain http only to a loopback address
/// unless `allow_insecure`, because the token goes with every request.
pub fn check_server_url(url: &str, allow_insecure: bool) -> Result<String> {
    let bad = |m: String| Error::new(0, "invalid_request", m);
    let u = reqwest::Url::parse(url.trim()).map_err(|_| {
        bad(format!(
            "server URL must look like https://pogoro.net (got {url:?})"
        ))
    })?;
    if !matches!(u.scheme(), "http" | "https") || u.host_str().is_none() {
        return Err(bad(format!(
            "server URL must look like https://pogoro.net (got {url:?})"
        )));
    }
    if !u.username().is_empty()
        || u.password().is_some()
        || u.query().is_some()
        || u.fragment().is_some()
    {
        return Err(bad(
            "server URL must not carry a user name, password, query or fragment".into(),
        ));
    }
    let host = u
        .host_str()
        .unwrap_or("")
        .trim_start_matches('[')
        .trim_end_matches(']');
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false);
    if u.scheme() == "http" && !allow_insecure && !loopback {
        return Err(bad(format!(
            "refusing to send your token over plain http to {}; use https, or allow_insecure for a test server",
            u.host_str().unwrap_or("")
        )));
    }
    Ok(url.trim().trim_end_matches('/').to_string())
}

/// A callback that receives each log chunk. `Send`, so an async client's
/// future can move between threads.
pub type LogSink<'a> = Box<dyn FnMut(&str) + Send + 'a>;

/// Options for [`crate::Client::invoke`] and [`crate::Client::follow`].
pub struct InvokeOptions<'a> {
    /// How long to wait before cancelling the job (default 600 s). This is
    /// the whole wait, queueing included, and it does not follow the job's
    /// own `timeout_s`: for a job that may run longer than 10 minutes, set
    /// it (for example to the job's `timeout_s` plus the time it may queue),
    /// or the job is cancelled at 600 s. Errors reading the job (connection
    /// errors, 429, 5xx) do not end the wait; they are retried until this
    /// timeout.
    pub timeout: Duration,
    /// Cancel the job once it costs more than this many US dollars (checked at each poll).
    pub max_cost_usd: Option<f64>,
    /// Keep only the last this many bytes of output (default 1 MiB).
    pub max_output_bytes: usize,
    /// Called with each log chunk as it arrives.
    pub on_log: Option<LogSink<'a>>,
    /// For a [`crate::JobSpec::auto`] spec: gets the pick and its price before anything is
    /// sent; return false to send nothing. Default: printed to stderr.
    pub on_estimate: Option<EstimateHook<'a>>,
}

/// A callback that sees an Auto pick and its price before the job is sent; false
/// sends nothing. `Send`, like [`LogSink`].
pub type EstimateHook<'a> = Box<dyn FnOnce(&AutoPlan) -> bool + Send + 'a>;

impl Default for InvokeOptions<'_> {
    fn default() -> Self {
        InvokeOptions {
            timeout: Duration::from_secs(600),
            max_cost_usd: None,
            max_output_bytes: 1 << 20,
            on_log: None,
            on_estimate: None,
        }
    }
}

/// A callback for [`crate::Client::run_many`]: the item's index and its result.
pub type OnDone<'a> = Box<dyn Fn(usize, &Invocation) + Send + Sync + 'a>;
/// A callback for [`crate::Client::run_many`]: an Auto item's index and its pick,
/// before it is sent; false sends nothing (that item fails with
/// `estimate_declined`).
pub type OnEstimate<'a> = Box<dyn Fn(usize, &AutoPlan) -> bool + Send + Sync + 'a>;

/// Options for [`crate::Client::run_many`] and [`crate::Client::run_many_settled`].
pub struct RunManyOptions<'a> {
    /// How many jobs run at the same time (default 4).
    pub parallel: usize,
    /// The most all of them may cost together, in US dollars: past it nothing
    /// more starts and the running jobs are cancelled.
    pub max_cost_usd: Option<f64>,
    /// Cancel any one job once it costs more than this many US dollars.
    pub job_max_cost_usd: Option<f64>,
    /// How long to wait for each job before cancelling it (default 3600 s).
    pub timeout: Duration,
    /// Keep only the last this many bytes of each job's output (default 1 MiB).
    pub max_output_bytes: usize,
    /// Called as each job ends, from the thread that ran it.
    pub on_done: Option<OnDone<'a>>,
    /// For [`crate::JobSpec::auto`] specs; default: each pick is printed to stderr.
    pub on_estimate: Option<OnEstimate<'a>>,
}

impl Default for RunManyOptions<'_> {
    fn default() -> Self {
        RunManyOptions {
            parallel: 4,
            max_cost_usd: None,
            job_max_cost_usd: None,
            timeout: Duration::from_secs(3600),
            max_output_bytes: 1 << 20,
            on_done: None,
            on_estimate: None,
        }
    }
}

/// Limits for [`crate::Client::create_key`] and [`crate::Client::update_key`]. None leaves a
/// limit out; on update, 0 (or "" for `expires_at`) removes it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KeyLimits {
    pub monthly_spend_limit_usd: Option<f64>,
    pub daily_job_limit: Option<u32>,
    pub concurrent_job_limit: Option<u32>,
    /// An RFC 3339 time.
    pub expires_at: Option<String>,
}

impl KeyLimits {
    pub(crate) fn body(&self) -> Map<String, Value> {
        let mut m = Map::new();
        if let Some(usd) = self.monthly_spend_limit_usd {
            m.insert(
                "monthly_spend_limit_micros".into(),
                json!((usd * 1e6).round() as i64),
            );
        }
        if let Some(n) = self.daily_job_limit {
            m.insert("daily_job_limit".into(), json!(n));
        }
        if let Some(n) = self.concurrent_job_limit {
            m.insert("concurrent_job_limit".into(), json!(n));
        }
        if let Some(t) = &self.expires_at {
            m.insert("expires_at".into(), json!(t));
        }
        m
    }
}

/// Cost of the newest jobs, from [`crate::Client::spend`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spend {
    pub total_micros: i64,
    /// `(id, status, cost_micros)` per job.
    pub jobs: Vec<(String, String, i64)>,
}

impl Spend {
    pub fn total_usd(&self) -> f64 {
        self.total_micros as f64 / 1e6
    }
}

/// A sleep function; tests inject one that records instead of sleeping.
pub type Sleeper = Arc<dyn Fn(Duration) + Send + Sync>;

/// Options for [`crate::Client::wait`].
#[derive(Debug, Clone, Copy)]
pub struct WaitOptions {
    pub timeout: Duration,
    pub poll: Duration,
    pub backoff: f64,
    pub max_poll: Duration,
}

impl Default for WaitOptions {
    fn default() -> Self {
        WaitOptions {
            timeout: Duration::from_secs(600),
            poll: Duration::from_secs(1),
            backoff: 1.5,
            max_poll: Duration::from_secs(15),
        }
    }
}

/// Builder for [`crate::Client`] (`build`) and [`crate::AsyncClient`]
/// (`build_async`), from [`crate::Client::builder`],
/// [`crate::Client::env_builder`] or the same on `AsyncClient`.
#[derive(Clone)]
pub struct ClientBuilder {
    pub(crate) base_url: Option<String>,
    pub(crate) token: Option<String>,
    pub(crate) allow_insecure: bool,
    pub(crate) timeout: Duration,
    pub(crate) max_retries: u32,
    pub(crate) retry_base: Duration,
    pub(crate) retry_max: Duration,
    pub(crate) sleep: Option<Sleeper>,
    pub(crate) gpu_enabled: Option<bool>,
    pub(crate) transfer_timeout: Duration,
    pub(crate) print_estimates: bool,
    pub(crate) relay_timeout: Option<Duration>,
}

impl std::fmt::Debug for ClientBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the token.
        f.debug_struct("ClientBuilder")
            .field("base_url", &self.base_url)
            .finish_non_exhaustive()
    }
}

impl ClientBuilder {
    /// A builder for this server and token (None: found as [`resolve_login`] does).
    pub(crate) fn with_login(base_url: Option<String>, token: Option<String>) -> ClientBuilder {
        ClientBuilder {
            base_url,
            token,
            allow_insecure: false,
            timeout: Duration::from_secs(30),
            max_retries: 3,
            retry_base: Duration::from_millis(500),
            retry_max: Duration::from_secs(10),
            sleep: None,
            gpu_enabled: None,
            transfer_timeout: DEFAULT_TRANSFER_TIMEOUT,
            print_estimates: true,
            relay_timeout: None,
        }
    }

    /// The timeout of one HTTP request to the coordinator (default 30 s).
    /// Transfers to and from presigned storage URLs use
    /// [`ClientBuilder::transfer_timeout`] instead.
    pub fn timeout(mut self, d: Duration) -> Self {
        self.timeout = clamp(d);
        self
    }
    /// Extra attempts after a failed request that may be retried (default 3).
    pub fn max_retries(mut self, n: u32) -> Self {
        self.max_retries = n;
        self
    }
    /// The first wait before a retry; it doubles on each one (default 500 ms).
    pub fn retry_base(mut self, d: Duration) -> Self {
        self.retry_base = clamp(d);
        self
    }
    /// The longest wait before a retry (default 10 s).
    pub fn retry_max(mut self, d: Duration) -> Self {
        self.retry_max = clamp(d);
        self
    }
    /// Sleep with this function instead of the thread's (or, for an async
    /// client, tokio's) sleep; for tests. An async client calls it from its
    /// task, so it should return at once.
    pub fn sleep(mut self, f: impl Fn(Duration) + Send + Sync + 'static) -> Self {
        self.sleep = Some(Arc::new(f));
        self
    }
    /// Allow plain http to a host other than this machine (test servers only).
    pub fn allow_insecure(mut self, yes: bool) -> Self {
        self.allow_insecure = yes;
        self
    }
    /// GPU mode for every job this client runs (see [`crate::JobSpec::gpu_enabled`]);
    /// a spec's own setting wins. Default: `PGR_GPU_ENABLED` (1, true, yes or
    /// on), else off.
    pub fn gpu_enabled(mut self, yes: bool) -> Self {
        self.gpu_enabled = Some(yes);
        self
    }
    /// How long an artifact transfer to or from a presigned storage URL may
    /// go without progress (default 60 s). There is no limit on a transfer's
    /// total time: a download fails only when no byte arrives for this long.
    /// An upload shows no progress until it is answered, so its request may
    /// take this long plus one second per 64 KiB it sends, and at least 600
    /// s. Connecting may take at most 30 s.
    pub fn transfer_timeout(mut self, d: Duration) -> Self {
        self.transfer_timeout = clamp(d);
        self
    }
    /// Whether an [`crate::JobSpec::auto`] submit without an `on_estimate`
    /// hook prints its pick and price to stderr (default true). Off, it is
    /// sent without a word (and logged through `tracing` with feature
    /// `tracing`).
    pub fn print_estimates(mut self, yes: bool) -> Self {
        self.print_estimates = yes;
        self
    }
    /// The longest a whole relayed send ([`crate::Transfer::Relay`] and
    /// [`crate::Transfer::Auto`]) may take, waiting for a host included
    /// (default 6 hours). Past it the send stops and `submit_files` fails
    /// with code `relay_timeout` (with [`crate::InputsMode::Durable`] the host
    /// can still take the store copy). Apart from it, a relay stream is
    /// dropped after 60 s with nothing moving either way.
    pub fn relay_timeout(mut self, d: Duration) -> Self {
        self.relay_timeout = Some(clamp(d));
        self
    }

    /// The settings every client needs, with `http` as its transport.
    #[cfg(any(feature = "blocking", feature = "async"))]
    pub(crate) fn core<T>(&self, http: T) -> Result<crate::shared::Core<T>> {
        let (server, token) = resolve_login(self.base_url.as_deref(), self.token.as_deref())?;
        let base_url = check_server_url(&server, self.allow_insecure)?;
        Ok(crate::shared::Core {
            http,
            base_url,
            token,
            api_timeout: self.timeout,
            max_retries: self.max_retries,
            retry_base: self.retry_base,
            retry_max: self.retry_max,
            allow_insecure: self.allow_insecure,
            transfer_timeout: self.transfer_timeout,
            print_estimates: self.print_estimates,
            relay_timeout: self.relay_timeout,
            setups: Default::default(),
            gpu_enabled: self.gpu_enabled.unwrap_or_else(|| {
                matches!(
                    getenv("GPU_ENABLED").to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            }),
        })
    }
}

/// TLS for reqwest's builders: native-tls when that feature is on, else
/// rustls when it is on, else none (plain http only).
macro_rules! with_tls {
    ($b:expr) => {{
        let b = $b;
        #[cfg(feature = "native-tls")]
        let b = b.use_native_tls();
        #[cfg(all(feature = "rustls", not(feature = "native-tls")))]
        let b = b.use_rustls_tls();
        b
    }};
}
#[cfg(any(feature = "blocking", feature = "async"))]
pub(crate) use with_tls;

/// A fresh random idempotency key: 32 hex characters (a version 4 UUID
/// without dashes).
pub fn new_idempotency_key() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut b = [0u8; 16];
    for (i, chunk) in b.chunks_mut(8).enumerate() {
        // RandomState is seeded from the operating system's random source.
        let mut h = RandomState::new().build_hasher();
        h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
        h.write_u128(nanos);
        h.write_u32(std::process::id());
        h.write_usize(i);
        chunk.copy_from_slice(&h.finish().to_le_bytes());
    }
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    hex(&b)
}

/// `key` if it is 1 to 128 characters of `A-Z a-z 0-9 _ . : -`, else an
/// `invalid_request` error.
pub fn check_idempotency_key(key: &str) -> Result<&str> {
    let ok = (1..=128).contains(&key.len())
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'));
    if ok {
        Ok(key)
    } else {
        Err(Error::new(
            0,
            "invalid_request",
            "idempotency_key must be 1 to 128 characters of A-Z a-z 0-9 _ . : -",
        ))
    }
}

/// A job submit's own key: [`check_idempotency_key`], not starting with
/// `pgr-setup:`, the prefix of setup jobs' keys, so a key of yours never
/// names a setup job, and not ending with `:cpu`: the coordinator answers a
/// key it has no record of with the job stored under `<key>:cpu` (where
/// 0.4.1 and earlier kept the CPU fallback), so keys `a:cpu` and `a` could
/// name one job.
pub(crate) fn check_job_key(key: &str) -> Result<&str> {
    let key = check_idempotency_key(key)?;
    if key.starts_with(crate::shared::SETUP_KEY_PREFIX) {
        return Err(Error::new(
            0,
            "invalid_request",
            "idempotency_key may not start with pgr-setup:, the prefix the SDK sends setup jobs with",
        ));
    }
    if key.ends_with(CPU_KEY_SUFFIX) {
        return Err(Error::new(
            0,
            "invalid_request",
            "idempotency_key may not end with :cpu: the coordinator answers a key it has no record of with the job stored under <key>:cpu",
        ));
    }
    Ok(key)
}

/// The suffix of the coordinator's CPU fallback keys.
const CPU_KEY_SUFFIX: &str = ":cpu";

/// The key `{key}{suffix}`, or, when that is over 128 characters, the
/// SHA-256 (hex) of `key` with the suffix: the same each time for the same
/// `key`, and a valid key whenever `key` is.
pub(crate) fn derive_idempotency_key(key: &str, suffix: &str) -> String {
    if key.len() + suffix.len() <= 128 {
        format!("{key}{suffix}")
    } else {
        format!("{}{suffix}", hex(&Sha256::digest(key.as_bytes())))
    }
}

/// The key the CPU job was sent with, before 0.4.2, after a GPU submit with
/// `key` was refused: `{key}:cpu`, hashed down when too long.
#[deprecated(
    since = "0.4.2",
    note = "the CPU fallback is now sent with the submit's own key; this is no longer used"
)]
pub fn fallback_idempotency_key(key: &str) -> String {
    derive_idempotency_key(key, CPU_KEY_SUFFIX)
}

/// A client setting longer than a year is a year: deadlines are added to
/// the clock, which must not overflow.
fn clamp(d: Duration) -> Duration {
    d.min(Duration::from_secs(365 * 24 * 3600))
}

/// How long a presigned transfer may go without progress, by default.
pub(crate) const DEFAULT_TRANSFER_TIMEOUT: Duration = Duration::from_secs(60);
/// How long connecting to presigned storage may take.
pub(crate) const TRANSFER_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

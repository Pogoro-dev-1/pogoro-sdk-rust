use std::fmt;

/// The coordinator returned an error envelope, or the request failed.
/// `status` is 0 for transport errors and client-side conditions.
#[derive(Debug, Clone, PartialEq)]
pub struct Error {
    pub status: u16,
    pub code: String,
    pub message: String,
    pub details: serde_json::Map<String, serde_json::Value>,
}

impl Error {
    pub fn new(status: u16, code: impl Into<String>, message: impl Into<String>) -> Self {
        Error {
            status,
            code: code.into(),
            message: message.into(),
            details: Default::default(),
        }
    }

    /// Parse `{"error":{"code","message","details"}}`; fall back to code `unknown`.
    pub(crate) fn from_body(status: u16, raw: &[u8]) -> Self {
        let v: Option<serde_json::Value> = serde_json::from_slice(raw).ok();
        if let Some(err) = v
            .as_ref()
            .and_then(|v| v.get("error"))
            .and_then(|e| e.as_object())
        {
            let s = |k: &str| {
                err.get(k)
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string()
            };
            let mut details = err
                .get("details")
                .and_then(|d| d.as_object())
                .cloned()
                .unwrap_or_default();
            // A key limit names itself in error.limit (or details.limit).
            if let Some(l) = err.get("limit").filter(|l| !l.is_null() && *l != "") {
                details.entry("limit").or_insert_with(|| l.clone());
            }
            return Error {
                status,
                code: s("code"),
                message: s("message"),
                details,
            };
        }
        let snippet = String::from_utf8_lossy(&raw[..raw.len().min(200)]).into_owned();
        Error::new(status, "unknown", snippet)
    }
}

/// The code of a 429 for an API key at a limit set on it on the account page.
pub const KEY_LIMIT_REACHED: &str = "key_limit_reached";

impl Error {
    /// For a [`KEY_LIMIT_REACHED`] error, the limit the key reached:
    /// such as `monthly_spend` or `concurrent_jobs` ("" when the
    /// coordinator did not say). None for any other error. Retrying at once
    /// does not help, so the client never retries it.
    pub fn key_limit(&self) -> Option<&str> {
        if self.code != KEY_LIMIT_REACHED {
            return None;
        }
        Some(
            self.details
                .get("limit")
                .and_then(|l| l.as_str())
                .unwrap_or(""),
        )
    }
}

/// The code of a 422 for an idempotency key already used, in the last 24
/// hours, for a submit with a different body. Nothing was submitted.
pub const IDEMPOTENCY_KEY_REUSED: &str = "idempotency_key_reused";

/// The code of an error for a job that would run on CPUs with a library that
/// needs a real NVIDIA GPU; nothing was submitted.
pub const GPU_REQUIRED: &str = "gpu_required";

impl Error {
    /// True for a 422 [`IDEMPOTENCY_KEY_REUSED`]: the key named another job.
    /// Use a new key for a different job. Never retried.
    pub fn idempotency_key_reused(&self) -> bool {
        self.code == IDEMPOTENCY_KEY_REUSED
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}: {}", self.status, self.code, self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

//! Customer-facing models mirroring `schemas/openapi.yaml` `Job` and `LogsResponse`.
//!
//! There is deliberately no node, host, provider or IP field. Unknown keys in a
//! server response are ignored, so a field added to the wire cannot leak in.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// Terminal job states exposed by the customer API (lost and preempted included).
pub const TERMINAL_STATUSES: &[&str] = &["succeeded", "failed", "cancelled", "lost", "preempted"];

/// [`Job::failure_reason`] when an input's bytes did not match the size and
/// SHA-256 the client declared for it (the input manifest): the host checked
/// them before the job ran. Never billed; the bytes that were sent were wrong.
pub const FAILURE_INPUT_DIGEST_MISMATCH: &str = "input_digest_mismatch";
/// [`Job::failure_reason`] when a relayed job's inputs never reached the host
/// (the client stopped sending, or left, before every input was received and
/// verified) and there was no store copy to fall back to
/// ([`crate::InputsMode::Direct`]). Never billed; no strike on the host.
pub const FAILURE_INPUTS_UNAVAILABLE: &str = "inputs_unavailable";
/// The start of [`Job::failure_reason`] when an egress-allowlist job's tunnel
/// through Pogoro's egress gateway did not come up (a short note follows the
/// colon). Never billed.
pub const FAILURE_EGRESS_GATEWAY_PREFIX: &str = "egress_gateway_unavailable:";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    #[serde(deserialize_with = "or_default")]
    pub status: String,
    #[serde(default, deserialize_with = "or_default")]
    pub image: String,
    /// Wire name `class`.
    #[serde(default, rename = "class", deserialize_with = "or_default")]
    pub job_class: String,
    #[serde(default)]
    pub image_digest: Option<String>,
    #[serde(default, deserialize_with = "or_default")]
    pub command: Vec<String>,
    #[serde(default, deserialize_with = "or_default")]
    pub cpu: i64,
    #[serde(default, deserialize_with = "or_default")]
    pub ram_mb: i64,
    #[serde(default)]
    pub arch: Option<String>,
    #[serde(default)]
    pub region: Option<String>,
    #[serde(default)]
    pub network: Option<String>,
    #[serde(default, deserialize_with = "or_default")]
    pub timeout_s: i64,
    #[serde(default)]
    pub priority: Option<String>,
    #[serde(default, deserialize_with = "or_default")]
    pub attempt: i64,
    #[serde(default, deserialize_with = "or_default")]
    pub emulated: bool,
    #[serde(default)]
    pub exit_code: Option<i64>,
    #[serde(default)]
    pub failure_reason: Option<String>,
    #[serde(default, deserialize_with = "or_default")]
    pub estimated_cost_micros: i64,
    #[serde(default, deserialize_with = "or_default")]
    pub running_cost_micros: i64,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub finished_at: Option<String>,
    /// Set by the SDK, not the coordinator: why a [`crate::JobSpec::gpu_enabled`]
    /// job runs on CPUs through the CUDA fallback instead of a GPU ("" when it
    /// did not fall back).
    #[serde(skip)]
    pub fallback: String,
    /// Set by the SDK: the job that installs this GPU job's packages, which
    /// this one waits for ("" when there is none).
    #[serde(skip)]
    pub setup_job: String,
    /// Set by the SDK: true when the coordinator answered a repeated
    /// idempotency key with the job it had already made (no new job started).
    #[serde(skip)]
    pub replayed: bool,
    /// Split jobs ([`crate::JobSpec::parts`]): what was asked for, and once
    /// the job has been planned, its parts in index order.
    #[serde(default, deserialize_with = "or_default")]
    pub splittable: bool,
    #[serde(default)]
    pub max_parts: Option<i64>,
    #[serde(default)]
    pub min_part_ram_mb: Option<i64>,
    #[serde(default, deserialize_with = "or_default")]
    pub split_note: String,
    #[serde(default, deserialize_with = "or_default")]
    pub parts: Vec<JobPart>,
}

/// One part of a job that runs as parts: its index (from 0), status, size,
/// exit code and times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobPart {
    pub index: i64,
    #[serde(default, deserialize_with = "or_default")]
    pub status: String,
    #[serde(default)]
    pub cpu: i64,
    #[serde(default)]
    pub ram_mb: i64,
    #[serde(default)]
    pub exit_code: Option<i64>,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub finished_at: Option<String>,
}

/// A field that may be null on the wire: null reads as its default.
fn or_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

impl Job {
    /// True when the job is in a terminal state.
    pub fn done(&self) -> bool {
        TERMINAL_STATUSES.contains(&self.status.as_str())
    }

    pub fn succeeded(&self) -> bool {
        self.status == "succeeded"
    }

    /// What the job has cost so far, in USD micros (1,000,000 = $1): the
    /// coordinator's running figure, which stops when the job ends (as `pgr run`
    /// and the desktop app show it). `estimated_cost_micros` is not used: until
    /// the host reports usage, and for a job that never ran, it is the job's
    /// maximum cost, not what it cost.
    pub fn cost_micros(&self) -> i64 {
        self.running_cost_micros.max(0)
    }

    /// [`Job::cost_micros`] in US dollars, for display. Sum micros, not floats.
    pub fn cost_usd(&self) -> f64 {
        self.cost_micros() as f64 / 1e6
    }
}

/// `$0.0123` below a dollar, `$12.35` above.
pub fn format_usd(micros: i64) -> String {
    let usd = micros as f64 / 1e6;
    if usd.abs() < 1.0 {
        format!("${usd:.4}")
    } else {
        format!("${usd:.2}")
    }
}

/// A finished job and its output, from [`crate::Client::invoke`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Invocation {
    pub job: Job,
    pub output: String,
    /// True when the output was longer than `max_output_bytes` and only its end is kept.
    pub truncated: bool,
}

impl Invocation {
    pub fn ok(&self) -> bool {
        self.job.succeeded()
    }
    pub fn exit_code(&self) -> Option<i64> {
        self.job.exit_code
    }
    pub fn cost_micros(&self) -> i64 {
        self.job.cost_micros()
    }
    pub fn cost_usd(&self) -> f64 {
        self.job.cost_usd()
    }
    /// The output read as JSON into `T`: the whole output, else its last
    /// non-empty line (so a job may log before it prints its result). An
    /// error with code `decode` when neither parses.
    ///
    /// ```
    /// # let job: pogoro::Job = serde_json::from_str(r#"{"id": "j1", "status": "succeeded"}"#).unwrap();
    /// let r = pogoro::Invocation { job, output: "loading\n{\"n\": 3}\n".into(), truncated: false };
    /// let v: serde_json::Value = r.json()?;
    /// assert_eq!(v["n"], 3);
    /// # Ok::<(), pogoro::Error>(())
    /// ```
    pub fn json<T: DeserializeOwned>(&self) -> crate::Result<T> {
        let text = self.output.trim();
        let whole = match serde_json::from_str(text) {
            Ok(v) => return Ok(v),
            Err(e) => e,
        };
        let last = text.lines().rev().map(str::trim).find(|l| !l.is_empty());
        if let Some(line) = last.filter(|l| l.len() < text.len()) {
            if let Ok(v) = serde_json::from_str(line) {
                return Ok(v);
            }
        }
        let cut = if self.truncated {
            " (the output was cut to its end; raise max_output_bytes)"
        } else {
            ""
        };
        let mut e = crate::Error::new(
            0,
            "decode",
            format!(
                "the output of job {} is not the JSON asked for: {whole}{cut}",
                self.job.id
            ),
        );
        e.details
            .insert("job_id".into(), serde_json::json!(self.job.id));
        Err(e)
    }

    /// An error (code `job_<status>`) unless the job succeeded.
    pub fn error_for_status(self) -> crate::Result<Invocation> {
        if self.ok() {
            return Ok(self);
        }
        let j = &self.job;
        let why = match (j.exit_code, &j.failure_reason) {
            (Some(c), _) => format!("exit code {c}"),
            (None, Some(r)) if !r.is_empty() => r.clone(),
            _ => j.status.clone(),
        };
        let mut e = crate::Error::new(
            0,
            format!("job_{}", j.status),
            format!("job {} {} ({why})", j.id, j.status),
        );
        e.details.insert("job_id".into(), serde_json::json!(j.id));
        e.details
            .insert("output".into(), serde_json::json!(self.output));
        Err(e)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogChunk {
    #[serde(default, deserialize_with = "or_default")]
    pub seq: i64,
    #[serde(default, deserialize_with = "or_default")]
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LogPage {
    /// `null` (the last page of a split job's merged logs) reads as none.
    #[serde(default, deserialize_with = "or_default")]
    pub chunks: Vec<LogChunk>,
    #[serde(default, deserialize_with = "or_default")]
    pub next_seq: i64,
    #[serde(default, deserialize_with = "or_default")]
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Artifact {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub project_id: Option<String>,
}

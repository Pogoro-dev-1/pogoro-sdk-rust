//! Sending files from this machine as a job's inputs: through the store (the
//! default, as before) or, with feature `relay`, streamed to the host through
//! a Pogoro relay, end-to-end encrypted. See [`crate::Client::submit_files`].
//!
//! Relayed transfer, as `pgr run --transfer relay|auto` does it:
//!
//! - The coordinator's signed relay list (`GET /v1/relays`) is checked with
//!   its ed25519 relay key ([`TransferOptions::relay_public_keys`], else
//!   `PGR_RELAY_TICKET_PUBLIC_KEYS`, else the keys the coordinator names). Only
//!   relay names on a list valid now are ever dialed: never an IP address,
//!   never the host. Relays are ranked by TCP connect time.
//! - Every file is hashed into the manifest (size and SHA-256 per input), and
//!   a fresh X25519 key is made for this job only, so no host can link two of
//!   your jobs. The submit carries `transport: "relay"`, `inputs_mode` and
//!   `relay_client_key`.
//! - Once a host holds the job, the client asks for a splice ticket
//!   (`POST /v1/jobs/{id}/relay-ticket`), connects to the relay over TLS 1.3
//!   (the relay's key pinned from the list), runs the Noise
//!   `KK_25519_AESGCM_SHA256` handshake against the host's pinned key and
//!   sends the files in 4 MiB chunks, resuming from the host's acknowledged
//!   offsets after a dropped link. The relay sees only ciphertext.
//! - Every relay is tried twice per round, three rounds. Each fallback is
//!   reported (`POST /v1/jobs/{id}/transfer`). Then durable inputs are left to
//!   the store copy; direct inputs fail (`inputs_unavailable`).
//! - [`InputsMode::Durable`] (the default) also uploads each file to the
//!   store, at the same time, so a retry or a lost host never needs this
//!   machine. [`InputsMode::Direct`] skips that copy.
//!
//! The SDK speaks TLS over TCP to relays (the same framing as their QUIC
//! listener), not QUIC. Job outputs still come back through the store.

use std::fmt;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;

/// One local file and the path the job sees it at (`/work/...` or relative
/// to `/work`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Upload {
    pub local: PathBuf,
    pub path: String,
}

impl Upload {
    /// `Upload::new("data.csv", "/work/data.csv")`.
    pub fn new(local: impl Into<PathBuf>, path: impl Into<String>) -> Self {
        Upload {
            local: local.into(),
            path: path.into(),
        }
    }
}

/// How [`Upload`] files reach the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Transfer {
    /// Upload to the store first, then submit (the default; unchanged).
    #[default]
    Store,
    /// Stream through a Pogoro relay. Refused when the coordinator does not
    /// offer it, its relay list does not verify, no relay answers, the job
    /// also names stored inputs, or this SDK was built without feature
    /// `relay`.
    Relay,
    /// Relay when possible, else the store (with a note saying why).
    Auto,
}

/// Whether a relayed job's inputs also go to the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputsMode {
    /// Also upload a store copy, which the host takes if the relay stalls,
    /// and which a retry or verification re-run uses (the default).
    #[default]
    Durable,
    /// Only through the relay: the fastest start, but the job fails with
    /// `inputs_unavailable` if the files stop arriving.
    Direct,
}

impl InputsMode {
    /// The wire value: `durable` or `direct`.
    pub fn as_str(self) -> &'static str {
        match self {
            InputsMode::Durable => "durable",
            InputsMode::Direct => "direct",
        }
    }
}

/// A note sink: one sentence about the transfer (a fallback to the store, a
/// relay retry).
pub type NoteSink = Arc<dyn Fn(&str) + Send + Sync>;

/// Resolves a relay's DNS name (tests point relay names at loopback).
pub type ResolveRelay = Arc<dyn Fn(&str) -> Vec<IpAddr> + Send + Sync>;

/// Options of [`crate::Client::submit_files`].
#[derive(Clone, Default)]
pub struct TransferOptions {
    pub transfer: Transfer,
    /// With [`Transfer::Relay`] or [`Transfer::Auto`].
    pub inputs_mode: InputsMode,
    /// The coordinator's relay ticket public keys (base64 ed25519, comma
    /// separated) to check the relay list with. `None` reads
    /// `PGR_RELAY_TICKET_PUBLIC_KEYS`; when that is unset too, the keys the
    /// coordinator names next to the list are used.
    pub relay_public_keys: Option<String>,
    /// Called with each note; notes also go to `tracing` with feature `tracing`.
    pub on_note: Option<NoteSink>,
    /// Resolve relay names with this instead of the system resolver. It is
    /// only ever asked about names on the verified relay list.
    pub resolve: Option<ResolveRelay>,
}

impl fmt::Debug for TransferOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransferOptions")
            .field("transfer", &self.transfer)
            .field("inputs_mode", &self.inputs_mode)
            .field("relay_public_keys", &self.relay_public_keys)
            .field("on_note", &self.on_note.is_some())
            .field("resolve", &self.resolve.is_some())
            .finish()
    }
}

impl TransferOptions {
    /// Relayed transfer ([`Transfer::Relay`]), durable inputs.
    pub fn relay() -> Self {
        TransferOptions {
            transfer: Transfer::Relay,
            ..Default::default()
        }
    }

    /// Relay when possible, else the store ([`Transfer::Auto`]).
    pub fn auto() -> Self {
        TransferOptions {
            transfer: Transfer::Auto,
            ..Default::default()
        }
    }

    /// Set the inputs mode.
    pub fn inputs_mode(mut self, m: InputsMode) -> Self {
        self.inputs_mode = m;
        self
    }

    /// Set a note sink.
    pub fn on_note(mut self, f: impl Fn(&str) + Send + Sync + 'static) -> Self {
        self.on_note = Some(Arc::new(f));
        self
    }

    pub(crate) fn note(&self, s: &str) {
        crate::trace::event!(info, note = %s, "transfer");
        if let Some(f) = &self.on_note {
            f(s);
        }
    }
}

/// The artifact name of an uploaded file, as `pgr run --upload` names it:
/// `upload-<file name made safe>-<first 16 hex of its SHA-256>`.
pub(crate) fn upload_name(local: &std::path::Path, sha_hex: &str) -> String {
    let base = local
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut safe = String::with_capacity(base.len());
    let mut in_run = false;
    for c in base.chars() {
        if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' {
            safe.push(c);
            in_run = false;
        } else if !in_run {
            safe.push('-');
            in_run = true;
        }
    }
    let trimmed = safe.trim_matches(|c| c == '-' || c == '.');
    let base = if trimmed.is_empty() { "file" } else { trimmed };
    format!("upload-{base}-{}", &sha_hex[..16])
}

/// The size and SHA-256 (lower-case hex) of a local file, read in pieces.
pub(crate) fn file_digest(path: &std::path::Path) -> std::io::Result<(u64, String)> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut size = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        size += n as u64;
    }
    Ok((size, crate::shared::hex(&h.finalize())))
}

// -- the shared implementation ------------------------------------------------

use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::models::Job;
use crate::runtimes::JobSpec;
use crate::shared::{value_str, Core, Transport};

/// One checked [`Upload`]: its size and SHA-256.
pub(crate) struct Local {
    pub local: PathBuf,
    pub path: String,
    pub size: u64,
    pub sha256: String,
    pub artifact: String,
}

impl<T: Transport> Core<T> {
    /// See [`crate::Client::submit_files`].
    pub async fn submit_files(
        &self,
        spec: &JobSpec,
        files: &[Upload],
        opts: &TransferOptions,
    ) -> Result<Job> {
        // A key that would be refused is refused before anything is uploaded.
        if let Some(k) = spec.key() {
            crate::client::check_job_key(k)?;
        }
        let mut locals = Vec::with_capacity(files.len());
        for f in files {
            if f.path.trim().is_empty() {
                return Err(Error::new(
                    0,
                    "invalid_request",
                    format!(
                        "upload {}: give the path the job sees it at",
                        f.local.display()
                    ),
                ));
            }
            // Reading and hashing the file blocks: off the async runtime's
            // threads for the async client.
            let local = f.local.clone();
            let digest = self
                .http
                .blocking(Box::new(move || {
                    let meta = std::fs::metadata(&local)?;
                    if !meta.is_file() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "not a regular file",
                        ));
                    }
                    file_digest(&local)
                }))
                .await;
            let (size, sha256) = digest.map_err(|e| {
                Error::new(
                    0,
                    "invalid_request",
                    format!("upload {}: {e}", f.local.display()),
                )
            })?;
            let artifact = upload_name(&f.local, &sha256);
            locals.push(Local {
                local: f.local.clone(),
                path: f.path.clone(),
                size,
                sha256,
                artifact,
            });
        }
        let stored: Vec<Value> = spec
            .field_value("inputs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if opts.transfer == Transfer::Store {
            return self.submit_via_store(spec, &locals, stored).await;
        }
        if locals.is_empty() {
            if opts.transfer == Transfer::Relay {
                return Err(Error::new(
                    0,
                    "invalid_request",
                    "Transfer::Relay streams files; this call has none",
                ));
            }
            return self.submit_with(spec, None).await;
        }
        #[cfg(feature = "relay")]
        let reason = match self
            .prepare_relay(spec, &locals, !stored.is_empty(), opts)
            .await?
        {
            Ok(plan) => return self.submit_relayed(spec, &locals, plan, opts).await,
            Err(reason) => reason,
        };
        #[cfg(not(feature = "relay"))]
        let reason = "this SDK was built without its `relay` feature".to_string();
        if opts.transfer == Transfer::Relay {
            return Err(Error::new(
                0,
                "relay_unavailable",
                format!("Transfer::Relay: {reason}. Use Transfer::Store or Transfer::Auto"),
            ));
        }
        opts.note(&format!("Sending files through the store: {reason}."));
        self.submit_via_store(spec, &locals, stored).await
    }

    /// A local file's bytes, read off the async runtime's threads.
    pub(crate) async fn read_file(&self, path: &std::path::Path) -> Result<bytes::Bytes> {
        let p = path.to_path_buf();
        let data = self
            .http
            .blocking(Box::new(move || std::fs::read(&p)))
            .await
            .map_err(|e| {
                Error::new(
                    0,
                    "invalid_request",
                    format!("upload {}: {e}", path.display()),
                )
            })?;
        Ok(bytes::Bytes::from(data))
    }

    /// The project the files' artifacts go in: the spec's, else the default.
    pub(crate) async fn files_project(&self, spec: &JobSpec) -> Result<String> {
        match spec.field_value("project_id").filter(|p| !p.is_null()) {
            Some(p) => Ok(value_str(p)),
            None => self.default_project_id().await,
        }
    }

    /// Upload each file (unless the same bytes are there) and submit with them.
    async fn submit_via_store(
        &self,
        spec: &JobSpec,
        locals: &[Local],
        mut inputs: Vec<Value>,
    ) -> Result<Job> {
        if locals.is_empty() {
            return self.submit_with(spec, None).await;
        }
        let project = self.files_project(spec).await?;
        for l in locals {
            if !self
                .artifacts_ready_with(&project, &[(l.artifact.as_str(), Some(l.sha256.as_str()))])
                .await?
            {
                let data = self.read_file(&l.local).await?;
                self.upload_artifact(&project, &l.artifact, "v1", data)
                    .await?;
            }
            inputs.push(input_entry(l));
        }
        let spec = spec
            .clone()
            .field("inputs", Value::Array(inputs))
            .field("project_id", json!(project));
        self.submit_with(&spec, None).await
    }
}

/// The job input of a file: `{artifact, path}` with `size` and `sha256` when
/// the path passes the manifest rules.
pub(crate) fn input_entry(l: &Local) -> Value {
    if !crate::upload::manifest_path_ok(&l.path) {
        return json!({"artifact": l.artifact, "path": l.path});
    }
    json!({"artifact": l.artifact, "path": l.path, "size": l.size, "sha256": l.sha256})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_like_the_cli() {
        let h = "0123456789abcdef0123";
        assert_eq!(
            upload_name("dir/data.csv".as_ref(), h),
            "upload-data.csv-0123456789abcdef"
        );
        assert_eq!(
            upload_name("my file (1).txt".as_ref(), h),
            "upload-my-file-1-.txt-0123456789abcdef"
        );
        assert_eq!(
            upload_name("..".as_ref(), h),
            "upload-file-0123456789abcdef"
        );
        assert_eq!(
            upload_name("-ü-.x".as_ref(), h),
            "upload-x-0123456789abcdef"
        );
    }
}

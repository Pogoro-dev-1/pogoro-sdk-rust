//! Relayed transfer of job inputs, the client side. The public side is
//! [`crate::transfer`].

pub(crate) mod list;
pub(crate) mod noise;
pub(crate) mod transport;
pub(crate) mod util;
pub(crate) mod xfer;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use reqwest::Method;
use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::models::{Job, FAILURE_INPUTS_UNAVAILABLE, FAILURE_INPUT_DIGEST_MISMATCH};
use crate::runtimes::JobSpec;
use crate::shared::{enc, Core, Transport};
use crate::transfer::{input_entry, InputsMode, Local, TransferOptions};

/// How many rounds every relay is tried.
const ROUNDS: usize = 3;
/// Each splice ticket request long-polls this many seconds.
const TICKET_WAIT_S: u64 = 20;
/// Without `relay_timeout`: the longest a whole relayed send may take.
const RELAY_TIMEOUT_DEFAULT: Duration = Duration::from_secs(6 * 3600);
/// The error code of a relayed send that ran out of time.
const RELAY_TIMEOUT: &str = "relay_timeout";

/// Fallback reasons reported to the coordinator.
const REASON_RELAY_UNAVAILABLE: &str = "relay_unavailable";
const REASON_REFUSED: &str = "refused";
const REASON_PEER_TIMEOUT: &str = "peer_timeout";
const REASON_STORE: &str = "store";

/// What every relay stream of one job needs; moved to the blocking pool.
struct Shared {
    guard: list::Guard,
    ranked: Vec<String>,
    manifest: Vec<xfer::File>,
    local: Vec<PathBuf>,
    key: noise::Key,
    resolve: Option<transport::Resolve>,
}

/// One job's relayed send.
pub(crate) struct Plan {
    shared: Arc<Shared>,
    mode: InputsMode,
}

/// How one try through a relay ended, short of success.
enum Via {
    /// The job takes no more relayed inputs (they arrived, it fell back to
    /// the store copy, or it ended).
    Done,
    /// The host found a file that does not match the manifest.
    Mismatch(String),
    /// Try again; with a fallback reason to report.
    Retry(Option<&'static str>, String),
    /// The send ran out of time ([`crate::ClientBuilder::relay_timeout`]).
    Expired,
}

impl<T: Transport> Core<T> {
    /// `prepareRelay`: `Ok(Err(reason))` when this job goes through the store
    /// instead (an error for `Transfer::Relay`, a note for `Transfer::Auto`).
    pub(crate) async fn prepare_relay(
        &self,
        spec: &JobSpec,
        locals: &[Local],
        has_stored: bool,
        opts: &TransferOptions,
    ) -> Result<std::result::Result<Plan, String>> {
        if has_stored {
            return Ok(Err("a relayed job takes all its inputs through the relay, and this one also names stored artifacts (its `inputs` field)".into()));
        }
        if let Ok((_, _, body)) = spec.build() {
            if body.get("splittable").and_then(Value::as_bool) == Some(true) {
                return Ok(Err(
                    "a job that may be split into parts takes its inputs from the store".into(),
                ));
            }
        }
        let resp = match self.request(Method::GET, "/relays", None).await {
            Ok(v) => v,
            Err(e) if e.status == 404 => {
                return Ok(Err("this server does not offer relayed transfer".into()))
            }
            Err(e) => return Ok(Err(format!("the relay list could not be fetched ({e})"))),
        };
        let pinned_text = match &opts.relay_public_keys {
            Some(k) => k.clone(),
            None => crate::client::getenv("RELAY_TICKET_PUBLIC_KEYS"),
        };
        let pinned = list::parse_public_keys(&pinned_text)
            .map_err(|e| Error::new(0, "config", format!("{e}; fix the keys or unset them")))?;
        let mut keys = pinned;
        if keys.is_empty() {
            for k in resp
                .get("public_keys")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                match list::parse_public_keys(k.as_str().unwrap_or_default()) {
                    Ok(mut ks) => keys.append(&mut ks),
                    Err(e) => return Ok(Err(format!("the relay list did not verify ({e})"))),
                }
            }
        }
        if keys.is_empty() {
            return Ok(Err(
                "the relay list did not verify (relay list: no key to verify it with)".into(),
            ));
        }
        let doc = resp
            .get("signed")
            .and_then(Value::as_str)
            .and_then(|s| util::b64_decode(s, util::Alphabet::Std, util::Padding::Required));
        let Some(doc) = doc else {
            return Ok(Err(
                "the relay list did not verify (the answer has no signed list)".into(),
            ));
        };
        let verified = match list::verify(&keys, &doc, util::now_nanos()) {
            Ok(l) => l,
            Err(e) => return Ok(Err(format!("the relay list did not verify ({e})"))),
        };
        let resolve = opts.resolve.clone();
        let relays = verified.relays.clone();
        let ranked = self
            .http
            .blocking(Box::new(move || transport::rank(&relays, resolve.as_ref())))
            .await;
        if ranked.is_empty() {
            return Ok(Err("no relay on the list answered".into()));
        }
        let mut manifest = Vec::with_capacity(locals.len());
        for l in locals {
            if !crate::upload::manifest_path_ok(&l.path) {
                return Ok(Err(format!(
                    "the job path {} cannot be checked against a manifest",
                    l.path
                )));
            }
            let rel = l.path.strip_prefix("/work/").unwrap_or(&l.path).to_string();
            if let Err(e) = xfer::validate_path(&rel) {
                return Ok(Err(e));
            }
            let sha: [u8; 32] = util::hex_decode(&l.sha256)
                .and_then(|b| b.try_into().ok())
                .expect("a digest this SDK made");
            manifest.push(xfer::File {
                path: rel,
                size: l.size,
                sha256: sha,
            });
        }
        if let Err(e) = xfer::validate_manifest(&manifest) {
            return Ok(Err(e));
        }
        let key = noise::Key::generate()
            .map_err(|e| Error::new(0, "relay", format!("a job key could not be made: {e}")))?;
        Ok(Ok(Plan {
            shared: Arc::new(Shared {
                guard: list::Guard::new(verified),
                ranked,
                manifest,
                local: locals.iter().map(|l| l.local.clone()).collect(),
                key,
                resolve: opts.resolve.clone(),
            }),
            mode: opts.inputs_mode,
        }))
    }

    /// Submit a relayed job, then stream its inputs (and, durable, upload the
    /// store copy at the same time). Returns once the inputs are delivered.
    pub(crate) async fn submit_relayed(
        &self,
        spec: &JobSpec,
        locals: &[Local],
        plan: Plan,
        opts: &TransferOptions,
    ) -> Result<Job> {
        let inputs: Vec<Value> = locals.iter().map(input_entry).collect();
        let mut spec = spec
            .clone()
            .field("inputs", Value::Array(inputs))
            .field("transport", json!("relay"))
            .field("inputs_mode", json!(plan.mode.as_str()))
            .field(
                "relay_client_key",
                json!(util::b64_encode(&plan.shared.key.public)),
            );
        // Durable: create each input's artifact now, so the claim names its
        // store copy; the bytes go up while the relay streams them.
        let mut pending: Vec<(PathBuf, Value)> = vec![];
        if plan.mode == InputsMode::Durable {
            let project = self.files_project(&spec).await?;
            for l in locals {
                if self
                    .artifacts_ready_with(
                        &project,
                        &[(l.artifact.as_str(), Some(l.sha256.as_str()))],
                    )
                    .await?
                {
                    continue;
                }
                let created = self.create_artifact(&project, &l.artifact, "v1").await?;
                pending.push((l.local.clone(), created));
            }
            spec = spec.field("project_id", json!(project));
        }
        let limit = self.relay_timeout.unwrap_or(RELAY_TIMEOUT_DEFAULT);
        let deadline = Instant::now().checked_add(limit);
        let job = self.submit_with(&spec, None).await?;
        let send = Box::pin(self.send_inputs(&job.id, &plan, opts, deadline));
        let store = Box::pin(async move {
            for (file, created) in &pending {
                let data = self.read_file(file).await.map_err(|e| (file.clone(), e))?;
                if let Err(e) = self.put_artifact(created, data).await {
                    return Err((file.clone(), e));
                }
            }
            Ok::<(), (PathBuf, Error)>(())
        });
        let (sent, stored) = self.http.both(send, store).await;
        if let Err((file, e)) = stored {
            opts.note(&format!(
                "The store copy of {} was not uploaded ({e}); the relay still sends it.",
                file.display()
            ));
        }
        sent.map_err(|mut e| {
            e.message = format!("job {}: {}", job.id, e.message);
            e
        })?;
        Ok(job)
    }

    /// Send through the relays: nearest relay first, then the next; every
    /// relay twice per round, three rounds, all before `deadline` (None: no
    /// limit); then the store copy (durable) or an error (direct).
    async fn send_inputs(
        &self,
        job_id: &str,
        plan: &Plan,
        opts: &TransferOptions,
        deadline: Option<Instant>,
    ) -> Result<()> {
        let job = util::parse_uuid(job_id)
            .ok_or_else(|| Error::new(0, "decode", format!("job id {job_id:?} is not a UUID")))?;
        let mut expired = false;
        'rounds: for _ in 0..ROUNDS {
            for name in &plan.shared.ranked {
                for _ in 0..2 {
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        expired = true;
                        break 'rounds;
                    }
                    match self.send_via(job_id, job, name, plan, deadline).await {
                        Ok(sent) => {
                            opts.note(&format!("Sent {sent} input bytes through relay {name}."));
                            return Ok(());
                        }
                        Err(Via::Done) => return Ok(()),
                        Err(Via::Expired) => {
                            expired = true;
                            break 'rounds;
                        }
                        Err(Via::Mismatch(m)) => {
                            return Err(Error::new(
                                0,
                                FAILURE_INPUT_DIGEST_MISMATCH,
                                format!(
                                    "a file changed while it was sent ({m}); submit the job again"
                                ),
                            ))
                        }
                        Err(Via::Retry(reason, m)) => {
                            if let Some(r) = reason {
                                self.report(job_id, "relay", r).await;
                            }
                            opts.note(&format!("Relay {name}: {m}; trying again."));
                        }
                    }
                }
                self.report(job_id, "relay", REASON_RELAY_UNAVAILABLE).await;
            }
        }
        if expired {
            let durable = plan.mode == InputsMode::Durable;
            self.report(
                job_id,
                if durable { "store" } else { "relay" },
                if durable {
                    REASON_STORE
                } else {
                    REASON_PEER_TIMEOUT
                },
            )
            .await;
            let then = if durable {
                "the host can still take the store copy"
            } else {
                "with InputsMode::Direct there is no store copy, so the job fails with inputs_unavailable"
            };
            let mut e = Error::new(
                0,
                RELAY_TIMEOUT,
                format!("the relayed send ran past relay_timeout and was stopped; {then}"),
            );
            e.details.insert("job_id".into(), json!(job_id));
            return Err(e);
        }
        if plan.mode == InputsMode::Durable {
            self.report(job_id, "store", REASON_STORE).await;
            opts.note("No relay could carry the inputs; the host takes the store copy.");
            return Ok(());
        }
        Err(Error::new(
            0,
            FAILURE_INPUTS_UNAVAILABLE,
            "no relay could carry the inputs, and with InputsMode::Direct there is no store copy: the job fails with inputs_unavailable. Submit it again, or use InputsMode::Durable",
        ))
    }

    /// `POST /v1/jobs/{id}/transfer`: a fallback, for the coordinator's
    /// metrics only. Errors are ignored, as the CLI does.
    async fn report(&self, job_id: &str, path: &str, reason: &str) {
        let body = json!({"direction": "input", "path": path, "bytes": 0, "fallback": reason});
        let _ = self
            .request(
                Method::POST,
                &format!("/jobs/{}/transfer", enc(job_id)),
                Some(&body),
            )
            .await;
    }

    /// Wait for a host to hold the job, then join it through relay `name`
    /// and send whatever the host does not have yet.
    async fn send_via(
        &self,
        job_id: &str,
        job: [u8; 16],
        name: &str,
        plan: &Plan,
        deadline: Option<Instant>,
    ) -> std::result::Result<u64, Via> {
        let path = format!("/jobs/{}/relay-ticket", enc(job_id));
        let resp = loop {
            // Long-poll no longer than the wait has left.
            let wait_s = match deadline {
                Some(d) => {
                    let left = d.saturating_duration_since(Instant::now()).as_secs();
                    if left == 0 {
                        return Err(Via::Expired);
                    }
                    left.min(TICKET_WAIT_S)
                }
                None => TICKET_WAIT_S,
            };
            let body = json!({"relay": name, "direction": "input", "wait_s": wait_s});
            let asked = Instant::now();
            match self.request(Method::POST, &path, Some(&body)).await {
                Err(e) if e.status == 409 => return Err(Via::Done),
                Err(e) => return Err(Via::Retry(None, e.to_string())),
                Ok(Value::Null) => {
                    // No host holds the job yet: still queued, or past it.
                    let j = self
                        .get(job_id)
                        .await
                        .map_err(|e| Via::Retry(None, e.to_string()))?;
                    if !matches!(j.status.as_str(), "queued" | "assigned" | "receiving") {
                        return Err(Via::Done);
                    }
                    // A server that answers at once instead of long-polling
                    // is asked at most every 2 s.
                    let quick = Duration::from_secs(2).saturating_sub(asked.elapsed());
                    if !quick.is_zero() {
                        self.http.sleep(quick).await;
                    }
                }
                Ok(v) => break v,
            }
        };
        let field = |k: &str| resp.get(k).and_then(Value::as_str).unwrap_or_default();
        let raw = Some(field("ticket"))
            .filter(|t| t.len() <= (transport::TICKET_MAX * 4).div_ceil(3))
            .and_then(|t| util::b64_decode(t, util::Alphabet::Url, util::Padding::None))
            .ok_or_else(|| Via::Retry(None, "ticket: malformed".into()))?;
        let ticket = transport::parse_ticket(&raw).map_err(|e| Via::Retry(None, e))?;
        let peer: [u8; 32] = util::b64_decode_any(field("peer_key"))
            .and_then(|b| b.try_into().ok())
            .filter(|k: &[u8; 32]| k != &[0u8; 32])
            .ok_or_else(|| Via::Retry(None, "relay key: want 32 bytes, base64".into()))?;
        let attempt = resp
            .get("attempt")
            .and_then(Value::as_u64)
            .and_then(|a| u16::try_from(a).ok())
            .ok_or_else(|| Via::Retry(None, "the ticket answer has no attempt".into()))?;
        let shared = plan.shared.clone();
        let relay = ticket.relay().to_string();
        self.http
            .blocking(Box::new(move || {
                session(&shared, &relay, &raw, &peer, &job, attempt, deadline)
            }))
            .await
    }
}

/// One relay stream: dial the ticket's relay (TLS, pinned), join, run the
/// Noise handshake as the client and send. Blocking.
fn session(
    sh: &Shared,
    name: &str,
    ticket: &[u8],
    peer: &[u8; 32],
    job: &[u8; 16],
    attempt: u16,
    deadline: Option<Instant>,
) -> std::result::Result<u64, Via> {
    let r = session_inner(sh, name, ticket, peer, job, attempt, deadline);
    if deadline.is_some_and(|d| Instant::now() >= d) && r.is_err() {
        return Err(Via::Expired);
    }
    r
}

/// Shuts a relay stream's socket at `deadline`, so a stream that keeps
/// moving still ends on time; stopped when dropped.
struct Watchdog(Option<std::sync::mpsc::Sender<()>>);

impl Watchdog {
    fn start(sock: &std::net::TcpStream, deadline: Option<Instant>) -> Watchdog {
        let Some(deadline) = deadline else {
            return Watchdog(None);
        };
        let Ok(sock) = sock.try_clone() else {
            return Watchdog(None);
        };
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            let left = deadline.saturating_duration_since(Instant::now());
            if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = rx.recv_timeout(left) {
                let _ = sock.shutdown(std::net::Shutdown::Both);
            }
        });
        Watchdog(Some(tx))
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn session_inner(
    sh: &Shared,
    name: &str,
    ticket: &[u8],
    peer: &[u8; 32],
    job: &[u8; 16],
    attempt: u16,
    deadline: Option<Instant>,
) -> std::result::Result<u64, Via> {
    let relay = sh
        .guard
        .relay(name, util::now_nanos())
        .map_err(|e| Via::Retry(None, e))?
        .clone();
    let mut s = transport::dial(&relay, sh.resolve.as_ref()).map_err(|e| {
        Via::Retry(
            Some(REASON_RELAY_UNAVAILABLE),
            format!("relay transport: {name} unreachable over TLS: {e}"),
        )
    })?;
    let _watchdog = Watchdog::start(&s.sock, deadline);
    if let Err(e) = transport::join(&mut s, ticket) {
        return Err(match e {
            transport::JoinError::Status(st) if st == transport::STATUS_PEER_TIMEOUT => Via::Retry(
                Some(REASON_PEER_TIMEOUT),
                format!("relay: {}", transport::status_text(st)),
            ),
            transport::JoinError::Status(st) => Via::Retry(
                Some(REASON_REFUSED),
                format!("relay: {}", transport::status_text(st)),
            ),
            transport::JoinError::Io(e) => Via::Retry(None, e.to_string()),
        });
    }
    let mut c = noise::client_handshake(s, &sh.key, peer, job, attempt)
        .map_err(|e| Via::Retry(None, e.to_string()))?;
    let mut sender = xfer::Sender::new(&sh.manifest, &sh.local);
    let result = sender.send(&mut c);
    let s = c.get_mut();
    s.conn.send_close_notify();
    let _ = std::io::Write::flush(s);
    match result {
        Ok(()) => Ok(sender.sent),
        Err(xfer::XferError::Remote(xfer::CODE_DIGEST_MISMATCH)) => Err(Via::Mismatch(
            "xfer: a file does not match the manifest (SHA-256 or size)".into(),
        )),
        Err(e) => Err(Via::Retry(None, e.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn the_watchdog_ends_a_stream_at_its_deadline() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut c = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (_server, _) = l.accept().unwrap();
        let start = Instant::now();
        let _w = Watchdog::start(&c, Some(start + Duration::from_millis(200)));
        let mut b = [0u8; 1];
        // Nothing arrives: the read ends only because the watchdog shuts the socket.
        let n = c.read(&mut b).unwrap_or(0);
        assert_eq!(n, 0);
        let took = start.elapsed();
        assert!(
            took >= Duration::from_millis(150) && took < Duration::from_secs(10),
            "{took:?}"
        );
    }

    #[test]
    fn a_stopped_watchdog_leaves_the_stream_open() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut c = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (mut server, _) = l.accept().unwrap();
        drop(Watchdog::start(
            &c,
            Some(Instant::now() + Duration::from_millis(100)),
        ));
        std::thread::sleep(Duration::from_millis(300));
        std::io::Write::write_all(&mut server, b"x").unwrap();
        let mut b = [0u8; 1];
        assert_eq!(c.read(&mut b).unwrap(), 1);
    }
}

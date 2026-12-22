//! A scripted fake coordinator on loopback, for the submit, split-job, CUDA
//! library, program and async tests.

#![allow(dead_code)]

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

#[cfg(feature = "blocking")]
use pogoro::Client;
use serde_json::{json, Value};

/// One answer to a POST /v1/jobs.
pub enum Step {
    /// Status, body, extra headers.
    Answer(u16, Value, Vec<(&'static str, &'static str)>),
    /// Close the connection without an answer.
    Drop,
    /// Make the job (and, with `idem`, store it under its key), then close
    /// the connection without an answer: an answer lost on the way back.
    Lost,
}

/// An error answer.
pub fn err(status: u16, code: &str, message: &str) -> Step {
    Step::Answer(
        status,
        json!({"error": {"code": code, "message": message, "details": {}}}),
        vec![],
    )
}

pub type Refuse = Box<dyn Fn(&Value) -> Option<(u16, Value)> + Send>;

#[derive(Debug, Clone)]
pub struct Seen {
    pub method: String,
    pub path: String,
    pub key: Option<String>,
    pub range: Option<String>,
    pub body: Value,
    /// The body's bytes as sent.
    pub raw: Vec<u8>,
}

#[derive(Default)]
pub struct St {
    /// Answers for POST /v1/jobs, in order; when empty a submit succeeds.
    pub script: VecDeque<Step>,
    pub refuse: Option<Refuse>,
    pub seen: Vec<Seen>,
    /// Every POST /v1/jobs body that got an answer.
    pub posts: Vec<Value>,
    pub gpu: bool,
    /// Artifact name to the status its one-byte read gets (206, 416, 404).
    pub artifacts: HashMap<String, u16>,
    /// Job id to its status (default "succeeded").
    pub status: HashMap<String, String>,
    /// Job id to its log text (default "out <id>\n").
    pub logs: HashMap<String, String>,
    pub cancelled: Vec<String>,
    /// Artifact name to the bytes uploaded for it.
    pub uploads: HashMap<String, Vec<u8>>,
    /// Bodies of POST /v1/artifacts/<id>/complete.
    pub completed: Vec<Value>,
    /// Uploads in parts: when above 0, the artifact create answer carries
    /// `multipart_above_bytes` and the multipart route answers with parts
    /// of `part_size` bytes (64 MiB when 0).
    pub multipart_above: i64,
    pub part_size: u64,
    /// Bodies of POST /v1/artifacts/<id>/multipart, in order.
    pub multipart: Vec<Value>,
    /// Part number to how many of its PUTs still fail with 500.
    pub part_failures: HashMap<u64, u32>,
    /// Each part PUT that succeeded: number, x-amz-checksum-sha256, body.
    pub parts: Vec<(u64, String, Vec<u8>)>,
    /// Every part PUT tried, by number.
    pub part_puts: Vec<u64>,
    /// Answers for GET /v1/jobs/<id>, in order, before the usual one.
    pub job_gets: VecDeque<Step>,
    /// Presigned GETs and PUTs answer with a redirect.
    pub storage_redirect: bool,
    /// GET /v1/artifacts/<id> answers without a digest or size.
    pub bare_records: bool,
    /// GET /v1/artifacts/<id> gives this size instead of the real one.
    pub record_size: Option<u64>,
    /// Job id to an error status every GET /v1/jobs/<id> answers.
    pub job_errors: HashMap<String, u16>,
    /// Keep idempotency keys as the coordinator does: a stored key with the
    /// same body is replayed (`Idempotent-Replayed: true`), with another body
    /// is 422 `idempotency_key_reused`. Only made jobs (and scripted 2xx
    /// answers) are stored.
    pub idem: bool,
    /// Key to the body bytes (compared as the coordinator does: the exact
    /// bytes), status and answer stored for it.
    pub stored: HashMap<String, (Vec<u8>, u16, Value)>,
    /// Job id to the cost its reads give (`running_cost_micros`).
    pub costs: HashMap<String, i64>,
    /// Answers for one-byte (ranged) storage reads, in order, before the
    /// usual one: a status and body, or status 0 to close the connection.
    pub blob_faults: VecDeque<(u16, &'static str)>,
    /// Statuses GET /v1/artifacts/<id>/get answers, in order, before the
    /// usual one.
    pub get_faults: VecDeque<u16>,
    /// Log pages past the first answer `"chunks": null`, as a split job's
    /// merged logs end.
    pub null_last_page: bool,
    /// GET /v1/jobs (the list) answers with this.
    pub list: Option<Value>,
}

/// Start the fake coordinator: its URL and its state.
pub fn start() -> (String, Arc<Mutex<St>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st = Arc::new(Mutex::new(St::default()));
    let s2 = st.clone();
    let url = format!("http://{addr}");
    let u2 = url.clone();
    thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(stream) = conn else { continue };
            let (st, url) = (s2.clone(), u2.clone());
            thread::spawn(move || serve(stream, &st, &url));
        }
    });
    (url, st)
}

#[cfg(feature = "blocking")]
pub struct Fake {
    pub client: Client,
    pub st: Arc<Mutex<St>>,
    pub url: String,
}

#[cfg(feature = "blocking")]
impl Fake {
    pub fn new() -> Fake {
        Fake::with(|b| b)
    }

    pub fn with(f: impl FnOnce(pogoro::ClientBuilder) -> pogoro::ClientBuilder) -> Fake {
        let (url, st) = start();
        let b = Client::builder(&url, "k")
            .max_retries(3)
            .sleep(|_| {})
            .gpu_enabled(false);
        Fake {
            client: f(b).build().unwrap(),
            st,
            url,
        }
    }

    pub fn st(&self) -> std::sync::MutexGuard<'_, St> {
        self.st.lock().unwrap()
    }

    pub fn posts(&self) -> Vec<Value> {
        self.st().posts.clone()
    }

    /// The keys of every setup job submit (`pgr-setup:...`), in order.
    pub fn setup_keys(&self) -> Vec<String> {
        self.submits()
            .into_iter()
            .filter_map(|s| s.key)
            .filter(|k| k.starts_with("pgr-setup:"))
            .collect()
    }

    /// Every POST /v1/jobs, answered or not.
    pub fn submits(&self) -> Vec<Seen> {
        self.st()
            .seen
            .iter()
            .filter(|s| s.method == "POST" && s.path == "/v1/jobs")
            .cloned()
            .collect()
    }
}

fn serve(stream: TcpStream, st: &Mutex<St>, url: &str) {
    let mut r = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if r.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }
    let mut it = line.split_whitespace();
    let method = it.next().unwrap_or("").to_string();
    let full = it.next().unwrap_or("").to_string();
    let path = full.split('?').next().unwrap_or("").to_string();
    let (mut len, mut key, mut range, mut checksum) = (0usize, None, None, String::new());
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            let v = v.trim().to_string();
            match k.to_ascii_lowercase().as_str() {
                "content-length" => len = v.parse().unwrap_or(0),
                "idempotency-key" => key = Some(v),
                "range" => range = Some(v),
                "x-amz-checksum-sha256" => checksum = v,
                _ => {}
            }
        }
    }
    let mut raw_body = vec![0; len];
    let _ = r.read_exact(&mut raw_body);
    let body: Value = serde_json::from_slice(&raw_body).unwrap_or(Value::Null);
    let seg = |n: usize| path.split('/').nth(n).unwrap_or("").to_string();
    let mut s = st.lock().unwrap();
    s.seen.push(Seen {
        method: method.clone(),
        path: full.clone(),
        key,
        range,
        body: body.clone(),
        raw: raw_body.clone(),
    });
    let (code, out, headers): (u16, Value, Vec<(&str, &str)>) = match method.as_str() {
        "GET" | "PUT"
            if s.storage_redirect && (path.starts_with("/blob/") || path.starts_with("/put/")) =>
        {
            (
                307,
                json!({}),
                vec![(
                    "Location",
                    "https://elsewhere.example/x?X-Amz-Signature=secret",
                )],
            )
        }
        "POST" if path == "/v1/artifacts" => {
            let name = body["name"].as_str().unwrap_or("").to_string();
            let mut v = json!({"id": format!("a-{name}"), "put_url": format!("{url}/put/{name}"),
                       "headers": {"Content-Type": "application/octet-stream"}});
            if s.multipart_above > 0 {
                v["multipart_above_bytes"] = json!(s.multipart_above);
            }
            (201, v, vec![])
        }
        "POST" if path.starts_with("/v1/artifacts/") && path.ends_with("/multipart") => {
            s.multipart.push(body.clone());
            let size = body["size_bytes"].as_u64().unwrap_or(0);
            let ps = if s.part_size == 0 {
                64 << 20
            } else {
                s.part_size
            };
            match body["action"].as_str().unwrap_or("") {
                "start" => (
                    200,
                    json!({"upload_id": "up-1", "part_size": ps,
                           "part_count": size.div_ceil(ps)}),
                    vec![],
                ),
                "parts" => {
                    let parts: Vec<Value> = body["parts"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| {
                            let n = p["number"].as_u64().unwrap();
                            let ln = ps.min(size - (n - 1) * ps);
                            json!({"number": n, "sha256": p["sha256"],
                                   "url": format!("{url}/part/{n}?X-Amz-Signature=sig-secret"),
                                   "headers": {"content-length": ln.to_string(),
                                               "x-amz-checksum-sha256": p["sha256"]}})
                        })
                        .collect();
                    (200, json!({ "parts": parts }), vec![])
                }
                _ => (200, json!({}), vec![]),
            }
        }
        "PUT" if path.starts_with("/part/") => {
            let n: u64 = path["/part/".len()..].parse().unwrap();
            s.part_puts.push(n);
            let left = s.part_failures.get(&n).copied().unwrap_or(0);
            if left > 0 {
                s.part_failures.insert(n, left - 1);
                (500, json!({"error": "boom"}), vec![])
            } else {
                s.parts.push((n, checksum, raw_body));
                let etag: &'static str = Box::leak(format!("\"etag-{n}\"").into_boxed_str());
                (200, json!({}), vec![("ETag", etag)])
            }
        }
        "PUT" if path.starts_with("/put/") => {
            s.uploads
                .insert(path["/put/".len()..].to_string(), raw_body);
            (200, json!({}), vec![])
        }
        "POST" if path.starts_with("/v1/artifacts/") && path.ends_with("/complete") => {
            let name = seg(3)[2..].to_string();
            s.artifacts.insert(name, 206);
            s.completed.push(body.clone());
            (200, json!({}), vec![])
        }
        "GET" if path == "/v1/whoami" => (
            200,
            json!({"org_id": "o1", "key": {"daily_job_limit": 5}}),
            vec![],
        ),
        "GET" if path == "/v1/keys" => (200, json!({"keys": [{"id": "k1", "name": "ci"}]}), vec![]),
        "POST" if path == "/v1/keys" => (
            201,
            json!({"id": "k2", "name": body["name"], "token": "pgr_secret"}),
            vec![],
        ),
        "DELETE" if path.starts_with("/v1/keys/") => (200, json!({}), vec![]),
        "POST" if path.ends_with("/cancel") => {
            s.cancelled.push(seg(3));
            s.status.insert(seg(3), "cancelled".into());
            (202, json!({}), vec![])
        }
        "POST" if path == "/v1/jobs" => {
            let key = s.seen.last().and_then(|x| x.key.clone());
            // As the coordinator does: a key with no record is answered with
            // the job stored under `<key>:cpu` (0.4.1's CPU fallback key).
            let stored = match (&key, s.idem) {
                (Some(k), true) => s.stored.get(k).cloned().or_else(|| {
                    s.stored
                        .get(&format!("{k}:cpu"))
                        .cloned()
                        .map(|(_, code, out)| (raw_body.clone(), code, out))
                }),
                _ => None,
            };
            match s.script.pop_front() {
                Some(Step::Drop) => return, // the connection closes unanswered
                Some(Step::Lost) => {
                    s.posts.push(body.clone());
                    let out = json!({"id": format!("j{}", s.posts.len()), "status": "queued",
                                     "image": body["image"]});
                    if let (Some(k), true) = (key, s.idem) {
                        s.stored.insert(k, (raw_body.clone(), 201, out));
                    }
                    return;
                }
                Some(Step::Answer(code, out, h)) => {
                    s.posts.push(body.clone());
                    // A scripted job is stored like a made one.
                    if let (Some(k), true, true) = (key, s.idem, (200..300).contains(&code)) {
                        s.stored.insert(k, (raw_body.clone(), code, out.clone()));
                    }
                    (code, out, h)
                }
                None => match stored {
                    Some((b, code, out)) if b == raw_body => {
                        (code, out, vec![("Idempotent-Replayed", "true")])
                    }
                    Some(_) => (
                        422,
                        json!({"error": {"code": "idempotency_key_reused",
                                         "message": "this key was used with another body"}}),
                        vec![],
                    ),
                    None => {
                        s.posts.push(body.clone());
                        match s.refuse.as_ref().and_then(|f| f(&body)) {
                            Some((code, e)) => (code, json!({ "error": e }), vec![]),
                            None => {
                                let out = json!({"id": format!("j{}", s.posts.len()),
                                                 "status": "queued", "image": body["image"]});
                                if let (Some(k), true) = (key, s.idem) {
                                    s.stored.insert(k, (raw_body.clone(), 201, out.clone()));
                                }
                                (201, out, vec![])
                            }
                        }
                    }
                },
            }
        }
        "GET" if path == "/v1/jobs" && s.list.is_some() => (200, s.list.clone().unwrap(), vec![]),
        "GET" if path == "/v1/job-size" => {
            let mut v = json!({"max_cpu": 16, "min_ram_mb": 128, "max_ram_mb": 65536, "ram_step_mb": 64,
                "max_parts": 8, "cpu_price_per_hour_micros": 20000, "ram_price_per_gb_hour_micros": 5000,
                "tick_seconds": 30, "currency": "USD"});
            if s.gpu {
                v["gpu_classes"] = json!([{"name": "gpu.s", "price_per_tick_micros": 1667}]);
            }
            (200, v, vec![])
        }
        "GET" if path == "/v1/projects" => (
            200,
            json!({"projects": [{"id": "proj-1", "name": "default"}]}),
            vec![],
        ),
        "GET" if path == "/v1/artifacts" => {
            let mut names: Vec<&String> = s.artifacts.keys().collect();
            names.sort();
            let list: Vec<Value> = names
                .iter()
                .map(|n| json!({"id": format!("a-{n}"), "name": n, "version": "v1", "project_id": "proj-1"}))
                .collect();
            (200, json!({ "artifacts": list }), vec![])
        }
        "GET" if path.starts_with("/v1/artifacts/") && path.matches('/').count() == 3 => {
            let name = seg(3)[2..].to_string();
            match s.uploads.get(&name) {
                None => (
                    404,
                    json!({"error": {"code": "not_found", "message": "no"}}),
                    vec![],
                ),
                Some(_) if s.bare_records => (200, json!({"id": seg(3), "name": name}), vec![]),
                Some(data) => {
                    use sha2::Digest;
                    let digest: String = sha2::Sha256::digest(data)
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect();
                    let size = s.record_size.unwrap_or(data.len() as u64);
                    (
                        200,
                        json!({"id": seg(3), "name": name, "digest": format!("sha256:{digest}"), "size_bytes": size}),
                        vec![],
                    )
                }
            }
        }
        "GET"
            if path.starts_with("/v1/artifacts/")
                && path.ends_with("/get")
                && !s.get_faults.is_empty() =>
        {
            let code = s.get_faults.pop_front().unwrap();
            (
                code,
                json!({"error": {"code": "unavailable", "message": "deploy"}}),
                vec![],
            )
        }
        "GET" if path.starts_with("/v1/artifacts/") && path.ends_with("/get") => {
            let name = seg(3)[2..].to_string();
            (200, json!({"url": format!("{url}/blob/{name}")}), vec![])
        }
        "GET" if path.starts_with("/blob/") => {
            let name = &path["/blob/".len()..];
            let ranged = s.seen.last().is_some_and(|x| x.range.is_some());
            // A whole read of an uploaded file gets its bytes.
            if let (false, Some(data)) = (ranged, s.uploads.get(name).cloned()) {
                drop(s);
                let mut w = stream;
                let _ = write!(
                    w,
                    "HTTP/1.1 200 X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    data.len()
                );
                let _ = w.write_all(&data);
                return;
            }
            if ranged {
                if let Some((code, body)) = s.blob_faults.pop_front() {
                    drop(s);
                    if code == 0 {
                        return; // the connection closes unanswered
                    }
                    let mut w = stream;
                    let _ = write!(
                        w,
                        "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    return;
                }
            }
            let code = *s.artifacts.get(name).unwrap_or(&404);
            drop(s);
            let body = if code == 206 { "x" } else { "" };
            let mut w = stream;
            let _ = write!(
                w,
                "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            return;
        }
        "GET" if path.starts_with("/v1/jobs/") && path.ends_with("/logs") => {
            let id = seg(3);
            let after: i64 = full
                .split("after_seq=")
                .nth(1)
                .and_then(|x| x.split('&').next())
                .and_then(|x| x.parse().ok())
                .unwrap_or(0);
            let text = s
                .logs
                .get(&id)
                .cloned()
                .unwrap_or_else(|| format!("out {id}\n"));
            let chunks = if after < 1 {
                json!([{"seq": 1, "text": text}])
            } else if s.null_last_page {
                Value::Null
            } else {
                json!([])
            };
            (200, json!({"chunks": chunks, "next_seq": 1}), vec![])
        }
        "GET"
            if path.starts_with("/v1/jobs/")
                && !path.ends_with("/logs")
                && s.job_errors.contains_key(&seg(3)) =>
        {
            let code = s.job_errors[&seg(3)];
            (
                code,
                json!({"error": {"code": "no", "message": "refused"}}),
                vec![],
            )
        }
        "GET" if path.starts_with("/v1/jobs/") && !s.job_gets.is_empty() => {
            match s.job_gets.pop_front() {
                Some(Step::Answer(code, out, h)) => (code, out, h),
                _ => return, // the connection closes unanswered
            }
        }
        "GET" if path.starts_with("/v1/jobs/") => {
            let id = seg(3);
            let status = s
                .status
                .get(&id)
                .cloned()
                .unwrap_or_else(|| "succeeded".into());
            let code = if status == "succeeded" { 0 } else { 1 };
            let cost = s.costs.get(&id).copied().unwrap_or(0);
            (
                200,
                json!({"id": id, "status": status, "image": "i", "exit_code": code,
                       "running_cost_micros": cost}),
                vec![],
            )
        }
        _ => (
            404,
            json!({"error": {"code": "not_found", "message": "no"}}),
            vec![],
        ),
    };
    drop(s);
    let raw = out.to_string();
    let mut head = format!("HTTP/1.1 {code} X\r\n");
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str(&format!(
        "Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        raw.len()
    ));
    let mut w = stream;
    let _ = w.write_all(head.as_bytes());
    let _ = w.write_all(raw.as_bytes());
}

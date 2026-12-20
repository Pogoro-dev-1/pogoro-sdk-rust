//! Replays the shared contract fixtures (tests/fixtures, copied from pogoro-sdk-python) in order
//! against the Rust client over a loopback-only HTTP server. No network.

#![cfg(feature = "blocking")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use pogoro::{Client, WaitOptions};
use serde_json::Value;

const JID: &str = "7d1f0c1e-0000-4000-8000-000000000001";

fn load(name: &str) -> Vec<Value> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    serde_json::from_str::<Value>(&text)
        .unwrap()
        .as_array()
        .unwrap()
        .clone()
}

#[derive(Default)]
struct State {
    i: usize,
    errors: Vec<String>,
    keys: Vec<Option<String>>,
}

struct Replay {
    url: String,
    steps: usize,
    state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    addr: std::net::SocketAddr,
}

impl Replay {
    fn new(steps: Vec<Value>) -> Replay {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(State::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let n = steps.len();
        let (st, sp) = (state.clone(), stop.clone());
        thread::spawn(move || {
            for conn in listener.incoming() {
                if sp.load(Ordering::SeqCst) {
                    return;
                }
                if let Ok(s) = conn {
                    serve(s, &steps, &st);
                }
            }
        });
        Replay {
            url: format!("http://{addr}"),
            steps: n,
            state,
            stop,
            addr,
        }
    }

    fn done(&self) -> bool {
        let s = self.state.lock().unwrap();
        s.i == self.steps && s.errors.is_empty()
    }

    fn i(&self) -> usize {
        self.state.lock().unwrap().i
    }

    fn keys(&self) -> Vec<Option<String>> {
        self.state.lock().unwrap().keys.clone()
    }

    fn errors(&self) -> Vec<String> {
        self.state.lock().unwrap().errors.clone()
    }
}

impl Drop for Replay {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
    }
}

/// Handle one request per connection, answering with Connection: close.
fn serve(stream: TcpStream, steps: &[Value], st: &Mutex<State>) {
    let mut r = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if r.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut len = 0usize;
    let mut key = None;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
            if k.eq_ignore_ascii_case("idempotency-key") {
                key = Some(v.trim().to_string());
            }
        }
    }
    let mut body = vec![0u8; len];
    let _ = r.read_exact(&mut body);

    let step = {
        let mut s = st.lock().unwrap();
        s.keys.push(key);
        if s.i >= steps.len() {
            s.errors
                .push(format!("unexpected extra request {method} {path}"));
            serde_json::json!({"status": 500, "body": {"error": {"code": "x", "message": "extra"}}})
        } else {
            let step = steps[s.i].clone();
            s.i += 1;
            if step["method"] != method.as_str() || step["path"] != path.as_str() {
                s.errors.push(format!(
                    "expected {} {}, got {method} {path}",
                    step["method"], step["path"]
                ));
            }
            step
        }
    };
    let raw = serde_json::to_vec(&step["body"]).unwrap();
    let mut out = format!("HTTP/1.1 {} X\r\n", step["status"].as_u64().unwrap());
    if let Some(h) = step.get("headers").and_then(|h| h.as_object()) {
        for (k, v) in h {
            out.push_str(&format!("{k}: {}\r\n", v.as_str().unwrap()));
        }
    }
    out.push_str(&format!(
        "Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        raw.len()
    ));
    let mut w = stream;
    let _ = w.write_all(out.as_bytes());
    let _ = w.write_all(&raw);
    let _ = w.flush();
}

fn client(r: &Replay, sleeps: Arc<Mutex<Vec<Duration>>>, retries: u32) -> Client {
    Client::builder(&r.url, "pgr_u_T")
        .max_retries(retries)
        .sleep(move |d| sleeps.lock().unwrap().push(d))
        .build()
        .unwrap()
}

#[test]
fn run_wait_logs_with_retry_and_pagination() {
    let r = Replay::new(load("run_wait_logs.json"));
    let sleeps = Arc::new(Mutex::new(vec![]));
    let c = client(&r, sleeps.clone(), 3);
    let mut opts = serde_json::Map::new();
    opts.insert("class".into(), "cpu-small".into());
    let job = c.run("alpine:3", &["echo"], Some(opts)).unwrap();
    assert_eq!(job.status, "queued");
    assert_eq!(job.job_class, "cpu-small");
    let wait = WaitOptions {
        poll: Duration::from_millis(500),
        backoff: 2.0,
        ..Default::default()
    };
    let done = c.wait(&job.id, wait).unwrap();
    assert_eq!(
        (
            done.status.as_str(),
            done.exit_code,
            done.running_cost_micros
        ),
        ("succeeded", Some(0), 900)
    );
    let text: String = c.logs(&job.id, 0, 2).map(|x| x.unwrap().text).collect();
    assert_eq!(text, "hello\nworld\ndone\n");
    assert_eq!(r.errors(), Vec::<String>::new());
    assert!(r.done());
    // retry sleep for the 503 (Retry-After 0, base 0.5), then one wait poll of 0.5
    let ms: Vec<u128> = sleeps
        .lock()
        .unwrap()
        .iter()
        .map(|d| d.as_millis())
        .collect();
    assert_eq!(ms, vec![500, 500]);
}

#[test]
fn submit_retried_on_429() {
    let r = Replay::new(load("submit_rate_limited.json"));
    let c = client(&r, Arc::new(Mutex::new(vec![])), 3);
    assert_eq!(
        c.run("alpine:3", &["x"], None).unwrap().id,
        "7d1f0c1e-0000-4000-8000-000000000002"
    );
    assert!(r.done(), "{:?}", r.errors());
}

#[test]
fn submit_retried_on_503_with_the_same_key() {
    // The first answer was lost; the repeat carries the same key, so the
    // coordinator answers with the job it already made.
    let r = Replay::new(load("submit_server_error.json"));
    let c = client(&r, Arc::new(Mutex::new(vec![])), 3);
    let job = c.run("alpine:3", &["x"], None).unwrap();
    assert_eq!(job.id, "7d1f0c1e-0000-4000-8000-000000000003");
    assert!(job.replayed);
    assert!(r.done(), "{:?}", r.errors());
    let keys = r.keys();
    assert_eq!(keys.len(), 2);
    let k = keys[0].clone().unwrap();
    assert!(
        k.len() == 32
            && k.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "{k}"
    );
    assert_eq!(keys[0], keys[1]);
}

#[test]
fn submit_with_retries_exhausted_fails() {
    let first = load("submit_server_error.json")[0].clone();
    let r = Replay::new(vec![first.clone(), first]);
    let c = client(&r, Arc::new(Mutex::new(vec![])), 1);
    let spec = pogoro::JobSpec::new(["x"])
        .image("alpine:3")
        .idempotency_key("msg-41");
    let err = c.submit(&spec).unwrap_err();
    assert_eq!((err.status, err.code.as_str()), (503, "unavailable"));
    let want = Some("msg-41".to_string());
    assert_eq!(r.keys(), [want.clone(), want]);
}

#[test]
fn retries_exhausted() {
    let all = load("run_wait_logs.json");
    let r = Replay::new(vec![all[1].clone(), all[1].clone(), all[1].clone()]);
    let c = client(&r, Arc::new(Mutex::new(vec![])), 2);
    let err = c.get(JID).unwrap_err();
    assert_eq!(err.code, "unavailable");
    assert_eq!(r.i(), 3);
}

#[test]
fn unknown_fields_are_dropped() {
    let mut v = load("run_wait_logs.json")[0]["body"].clone();
    v["node_id"] = "n-1".into();
    let job: pogoro::Job = serde_json::from_value(v).unwrap();
    assert!(!format!("{job:?}").contains("n-1"));
}

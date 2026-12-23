//! Edge cases from an adversarial review: transfer timeouts that are idle,
//! not total; setup jobs kept after a lost answer; `.part` files never left
//! behind; storage errors that cannot carry a signature; reserved key
//! suffixes; a retry that finds the job an earlier call stored; and bodies
//! cut short.

#![cfg(feature = "blocking")]

mod common;

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::{err, Fake, Step};
use pogoro::{Gpu, JobSpec, RunManyOptions};
use serde_json::{json, Value};

fn gpu_spec() -> JobSpec {
    JobSpec::shell("python v.py")
        .gpu(Gpu::Small)
        .packages(["onnxruntime"])
        .source("v.py", "import cupy\nimport onnxruntime\n")
}

fn queued(id: &str) -> Step {
    Step::Answer(
        201,
        json!({"id": id, "status": "queued", "image": "i"}),
        vec![],
    )
}

fn tmpdir(n: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("pogoro-edge-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn names_in(d: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(d)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

fn data(size: usize) -> Vec<u8> {
    (0..size).map(|i| (i % 251) as u8).collect()
}

fn sha_hex(b: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

/// Read a request's line and headers; its path.
fn read_request(c: &TcpStream) -> String {
    let mut r = BufReader::new(c.try_clone().unwrap());
    let mut line = String::new();
    let _ = r.read_line(&mut line);
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
            break;
        }
    }
    line.split_whitespace().nth(1).unwrap_or("").to_string()
}

fn json_answer(c: &mut TcpStream, v: Value) {
    let b = v.to_string();
    let _ = write!(
        c,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    );
}

/// How storage sends the file of artifact `a1`.
#[derive(Clone, Copy)]
enum Blob {
    /// In 20 pieces spread over this long.
    Trickle(Duration),
    /// Half of it, then nothing for this long.
    Stall(Duration),
    /// The first `n` bytes, then the connection closes (Content-Length is
    /// the whole size).
    Short(usize),
}

/// A coordinator and storage for one artifact `a1` of `size` bytes, its
/// record giving the size and SHA-256.
fn storage(size: usize, blob: Blob) -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let u2 = url.clone();
    std::thread::spawn(move || {
        for c in l.incoming() {
            let Ok(mut c) = c else { continue };
            let url = u2.clone();
            std::thread::spawn(move || {
                let path = read_request(&c);
                let d = data(size);
                match path.as_str() {
                    "/v1/artifacts/a1" => json_answer(
                        &mut c,
                        json!({"id": "a1", "size_bytes": size, "digest": format!("sha256:{}", sha_hex(&d))}),
                    ),
                    "/v1/artifacts/a1/get" => {
                        json_answer(&mut c, json!({"url": format!("{url}/blob")}))
                    }
                    "/blob" => {
                        let _ = write!(
                            c,
                            "HTTP/1.1 200 OK\r\nContent-Length: {size}\r\nConnection: close\r\n\r\n"
                        );
                        match blob {
                            Blob::Trickle(total) => {
                                let per = size / 20;
                                for i in 0..20 {
                                    let end = if i == 19 { size } else { (i + 1) * per };
                                    let _ = c.write_all(&d[i * per..end]);
                                    let _ = c.flush();
                                    std::thread::sleep(total / 20);
                                }
                            }
                            Blob::Stall(t) => {
                                let _ = c.write_all(&d[..size / 2]);
                                let _ = c.flush();
                                std::thread::sleep(t);
                            }
                            Blob::Short(n) => {
                                let _ = c.write_all(&d[..n]);
                                let _ = c.flush();
                            }
                        }
                    }
                    _ => {
                        let _ = write!(
                            c,
                            "HTTP/1.1 404 X\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                    }
                }
            });
        }
    });
    url
}

fn client(url: &str, transfer: Duration) -> pogoro::Client {
    pogoro::Client::builder(url, "k")
        .max_retries(0)
        .transfer_timeout(transfer)
        .build()
        .unwrap()
}

// -- transfer_timeout is an idle timeout ---------------------------------------

#[test]
fn a_download_that_keeps_moving_outlasts_transfer_timeout() {
    let url = storage(200_000, Blob::Trickle(Duration::from_millis(1600)));
    let d = tmpdir("trickle");
    let t = Instant::now();
    let n = client(&url, Duration::from_millis(500))
        .download_artifact_to("a1", d.join("out.bin"))
        .unwrap();
    assert_eq!(n, 200_000);
    assert!(t.elapsed() > Duration::from_millis(1000));
    assert_eq!(std::fs::read(d.join("out.bin")).unwrap(), data(200_000));
    let all = client(&url, Duration::from_millis(500))
        .download_artifact("a1")
        .unwrap();
    assert_eq!(all, data(200_000));
}

#[test]
fn a_download_that_stalls_fails_after_transfer_timeout() {
    let url = storage(200_000, Blob::Stall(Duration::from_secs(5)));
    let d = tmpdir("stall");
    let t = Instant::now();
    let e = client(&url, Duration::from_millis(400))
        .download_artifact_to("a1", d.join("out.bin"))
        .unwrap_err();
    assert_eq!(e.code, "connection", "{e}");
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    assert!(names_in(&d).is_empty(), "{:?}", names_in(&d));
    let e = client(&url, Duration::from_millis(400))
        .download_artifact("a1")
        .unwrap_err();
    assert_eq!(e.code, "connection", "{e}");
}

// -- a body cut short is a connection error ------------------------------------

#[test]
fn a_storage_body_shorter_than_its_length_is_a_connection_error() {
    let url = storage(10_000, Blob::Short(4_000));
    let d = tmpdir("short");
    let e = client(&url, Duration::from_secs(5))
        .download_artifact_to("a1", d.join("out.bin"))
        .unwrap_err();
    assert_eq!(e.code, "connection", "{e}");
    assert!(names_in(&d).is_empty(), "{:?}", names_in(&d));
    let e = client(&url, Duration::from_secs(5))
        .download_artifact("a1")
        .unwrap_err();
    assert_eq!(e.code, "connection", "{e}");
}

#[test]
fn an_api_answer_shorter_than_its_length_is_a_connection_error() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    std::thread::spawn(move || {
        for c in l.incoming() {
            let Ok(mut c) = c else { continue };
            read_request(&c);
            let _ = c.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{\"org_id\": \"o1\"}",
            );
        }
    });
    let e = client(&url, Duration::from_secs(5)).whoami().unwrap_err();
    assert_eq!(e.code, "connection", "{e}");
}

// -- the .part file and local errors -------------------------------------------

#[test]
fn a_local_path_that_cannot_be_written_is_an_io_error_before_the_download() {
    let f = Fake::new();
    let id = f
        .client
        .upload_artifact("proj-1", "x.bin", "v1", b"hello")
        .unwrap();
    let d = tmpdir("local");
    let e = f
        .client
        .download_artifact_to(&id, d.join("no/such/dir/x.bin"))
        .unwrap_err();
    assert_eq!(e.code, "io", "{e}");
    let sub = d.join("adir");
    std::fs::create_dir(&sub).unwrap();
    let e = f.client.download_artifact_to(&id, &sub).unwrap_err();
    assert_eq!(e.code, "io", "{e}");
    assert_eq!(names_in(&d), ["adir"]);
    assert!(names_in(&sub).is_empty());
    // Neither read the file.
    assert!(!f.st().seen.iter().any(|s| s.path.starts_with("/blob/")));
}

#[cfg(feature = "async")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dropped_async_download_leaves_no_part_file() {
    let url = storage(200_000, Blob::Trickle(Duration::from_secs(3)));
    let c = pogoro::AsyncClient::builder(&url, "k")
        .build_async()
        .unwrap();
    let d = tmpdir("drop");
    let r = tokio::time::timeout(
        Duration::from_millis(600),
        c.download_artifact_to("a1", d.join("out.bin")),
    )
    .await;
    assert!(r.is_err(), "the download should still be running");
    assert!(names_in(&d).is_empty(), "{:?}", names_in(&d));
}

#[cfg(feature = "async")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn async_transfer_timeout_is_an_idle_timeout_too() {
    let url = storage(200_000, Blob::Trickle(Duration::from_millis(1600)));
    let c = pogoro::AsyncClient::builder(&url, "k")
        .transfer_timeout(Duration::from_millis(500))
        .build_async()
        .unwrap();
    let d = tmpdir("async-trickle");
    assert_eq!(
        c.download_artifact_to("a1", d.join("out.bin"))
            .await
            .unwrap(),
        200_000
    );
    let url = storage(200_000, Blob::Stall(Duration::from_secs(5)));
    let c = pogoro::AsyncClient::builder(&url, "k")
        .max_retries(0)
        .transfer_timeout(Duration::from_millis(400))
        .build_async()
        .unwrap();
    let d = tmpdir("async-stall");
    let e = c
        .download_artifact_to("a1", d.join("out.bin"))
        .await
        .unwrap_err();
    assert_eq!(e.code, "connection", "{e}");
    assert!(names_in(&d).is_empty(), "{:?}", names_in(&d));
}

// -- storage errors --------------------------------------------------------------

#[test]
fn a_plain_text_storage_error_keeps_only_its_status() {
    let body = "Request has expired: GET /blob?X-Amz-Signature=deadbeefsecret";
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let u2 = url.clone();
    std::thread::spawn(move || {
        for c in l.incoming() {
            let Ok(mut c) = c else { continue };
            if read_request(&c).starts_with("/v1/artifacts/a1/get") {
                json_answer(
                    &mut c,
                    json!({"url": format!("{u2}/blob?X-Amz-Signature=deadbeefsecret")}),
                );
            } else {
                let _ = write!(
                    c,
                    "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        }
    });
    let e = client(&url, Duration::from_secs(5))
        .download_artifact("a1")
        .unwrap_err();
    assert_eq!((e.status, e.code.as_str()), (403, "storage"));
    assert!(!format!("{e:?}").contains("deadbeef"), "{e:?}");
}

// -- setup jobs are never cancelled ------------------------------------------

#[test]
fn a_lost_answer_then_429s_leaves_the_setup_job_running() {
    // The GPU submit's first try was stored, its answer lost; the retries
    // are rate limited until they run out.
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(queued("j1"));
        s.script.push_back(Step::Drop);
        for _ in 0..3 {
            s.script.push_back(err(429, "rate_limited", "slow down"));
        }
    }
    let e = f
        .client
        .submit(&gpu_spec().idempotency_key("k"))
        .unwrap_err();
    assert_eq!(e.status, 429);
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

#[test]
fn run_many_leaves_the_setup_job_running_after_a_lost_answer_then_429s() {
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(queued("j1"));
        s.script.push_back(Step::Drop);
        for _ in 0..40 {
            s.script.push_back(err(429, "rate_limited", "slow down"));
        }
    }
    let r = f.client.run_many(
        &[gpu_spec().idempotency_key("k")],
        RunManyOptions {
            timeout: Duration::from_millis(1500),
            ..Default::default()
        },
    );
    assert_eq!(r.unwrap_err().code, "rate_limited");
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

#[test]
fn no_path_cancels_a_setup_job() {
    // A refusal, a wait that runs out, a batch stopped by an item's error, a
    // batch over its cost limit, and a CPU fallback: the main jobs the SDK
    // made may be cancelled, the setup job (j1) never.
    let setup_cancelled = |f: &Fake| f.st().cancelled.iter().any(|c| c == "j1");
    // Refused.
    let f = Fake::new();
    f.st().script.push_back(queued("j1"));
    f.st()
        .script
        .push_back(err(402, "payment_required", "add credit"));
    f.client.submit(&gpu_spec()).unwrap_err();
    assert!(!setup_cancelled(&f));
    // The wait runs out: the GPU job is cancelled, its setup job is not.
    let f = Fake::new();
    f.st().status.insert("j2".into(), "running".into());
    let e = f
        .client
        .invoke(
            &gpu_spec(),
            pogoro::InvokeOptions {
                timeout: Duration::from_millis(1),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "wait_timeout");
    assert_eq!(f.st().cancelled, ["j2"]);
    // A batch stopped by one item's error.
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(queued("j1"));
        s.script
            .push_back(err(400, "invalid_request", "bad env name"));
    }
    f.client
        .run_many(
            &[gpu_spec(), JobSpec::shell("true")],
            RunManyOptions {
                parallel: 1,
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(!setup_cancelled(&f));
    // Over the batch's cost limit: the first GPU job (j2) costs, the
    // second (j3) is still running and is cancelled; the setup job is not.
    let f = Fake::new();
    {
        let mut s = f.st();
        s.status.insert("j1".into(), "running".into());
        s.costs.insert("j2".into(), 10);
        s.status.insert("j3".into(), "running".into());
    }
    let e = f
        .client
        .run_many(
            &[gpu_spec(), gpu_spec()],
            RunManyOptions {
                parallel: 2,
                max_cost_usd: Some(0.0),
                // The fake keeps a cancelled job running: end its wait.
                timeout: Duration::from_millis(500),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "budget_exceeded");
    assert!(!setup_cancelled(&f), "{:?}", f.st().cancelled);
    // The GPU job refused for a GPU reason: it runs on CPUs.
    let f = Fake::new();
    f.st().gpu = true;
    f.st().refuse = Some(Box::new(|b| {
        b.get("class").map(|_| {
            (
                403,
                json!({"code": "identity_required", "message": "GPU classes need a verified account"}),
            )
        })
    }));
    let job = f
        .client
        .submit(
            &JobSpec::shell("python v.py")
                .gpu_enabled(true)
                .packages(["onnxruntime"])
                .source("v.py", "import onnxruntime\n"),
        )
        .unwrap();
    assert!(!job.fallback.is_empty());
    assert!(f.st().cancelled.is_empty());
}

#[cfg(feature = "async")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_aborted_async_submit_leaves_the_setup_job_running() {
    // Dropped while the GPU submit waits to try again, after the setup job
    // was sent.
    let (url, st) = common::start();
    {
        let mut s = st.lock().unwrap();
        s.script.push_back(queued("j1"));
        for _ in 0..4 {
            s.script.push_back(err(503, "unavailable", "deploying"));
        }
    }
    let c = pogoro::AsyncClient::builder(&url, "k")
        .gpu_enabled(false)
        .build_async()
        .unwrap();
    let spec = gpu_spec();
    let r = tokio::time::timeout(Duration::from_millis(300), c.submit(&spec)).await;
    assert!(r.is_err(), "dropped mid-way");
    tokio::time::sleep(Duration::from_millis(100)).await;
    let s = st.lock().unwrap();
    assert!(s.posts.len() >= 2, "the setup and GPU submits were sent");
    assert!(s.cancelled.is_empty(), "{:?}", s.cancelled);
}

// -- one setup job per package set ------------------------------------------------

#[test]
fn clients_and_items_with_the_same_packages_send_one_setup_key() {
    let f = Fake::new();
    f.st().idem = true;
    // The setup job is still running: a succeeded one would need its
    // packages stored to be reused.
    f.st().status.insert("j1".into(), "running".into());
    f.client
        .run_many(
            &[
                gpu_spec().idempotency_key("a"),
                JobSpec::shell("python w.py")
                    .gpu(Gpu::Small)
                    .packages(["onnxruntime"])
                    .source("w.py", "import cupy\nimport onnxruntime\n")
                    .idempotency_key("b"),
            ],
            RunManyOptions {
                parallel: 2,
                ..Default::default()
            },
        )
        .unwrap();
    let c2 = pogoro::Client::builder(&f.url, "k")
        .sleep(|_| {})
        .gpu_enabled(false)
        .build()
        .unwrap();
    let job = c2.submit(&gpu_spec().idempotency_key("c")).unwrap();
    let keys = f.setup_keys();
    assert!(keys.iter().all(|k| *k == keys[0]), "{keys:?}");
    // The coordinator made one setup job; the rest were replays of it.
    let s = f.st();
    let made: Vec<&Value> = s
        .posts
        .iter()
        .filter(|b| b.get("class").is_none())
        .collect();
    assert_eq!(made.len(), 1);
    assert_eq!(job.setup_job, "j1");
}

#[cfg(feature = "async")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_first_calls_share_one_setup_request() {
    let (url, st) = common::start();
    st.lock().unwrap().idem = true;
    st.lock()
        .unwrap()
        .status
        .insert("j1".into(), "queued".into());
    let c = pogoro::AsyncClient::builder(&url, "k")
        .gpu_enabled(false)
        .build_async()
        .unwrap();
    let specs: Vec<JobSpec> = (0..4)
        .map(|i| {
            JobSpec::shell(format!("python p{i}.py"))
                .gpu(Gpu::Small)
                .packages(["onnxruntime"])
                .source(format!("p{i}.py"), "import cupy\nimport onnxruntime\n")
        })
        .collect();
    let futs: Vec<_> = specs.iter().map(|s| c.submit(s)).collect();
    let mut ids = vec![];
    for f in futs {
        ids.push(f);
    }
    let jobs = futures_join(ids).await;
    let s = st.lock().unwrap();
    let setup_posts = s
        .seen
        .iter()
        .filter(|x| {
            x.key
                .as_deref()
                .is_some_and(|k| k.starts_with("pgr-setup:"))
        })
        .count();
    assert_eq!(setup_posts, 1, "one request for the four calls");
    for j in jobs {
        assert_eq!(j.unwrap().setup_job, "j1");
    }
}

#[cfg(feature = "async")]
async fn futures_join<F: std::future::Future>(fs: Vec<F>) -> Vec<F::Output> {
    let handles: Vec<_> = fs.into_iter().map(Box::pin).collect();
    let mut out = Vec::with_capacity(handles.len());
    // Poll them together: a tiny join_all.
    let mut slots: Vec<Option<F::Output>> = (0..handles.len()).map(|_| None).collect();
    let mut handles: Vec<Option<std::pin::Pin<Box<F>>>> = handles.into_iter().map(Some).collect();
    std::future::poll_fn(|cx| {
        let mut pending = false;
        for (i, h) in handles.iter_mut().enumerate() {
            if let Some(f) = h {
                match f.as_mut().poll(cx) {
                    std::task::Poll::Ready(v) => {
                        slots[i] = Some(v);
                        *h = None;
                    }
                    std::task::Poll::Pending => pending = true,
                }
            }
        }
        if pending {
            std::task::Poll::Pending
        } else {
            std::task::Poll::Ready(())
        }
    })
    .await;
    for s in slots {
        out.push(s.expect("every future ended"));
    }
    out
}

#[test]
fn dead_setup_jobs_move_to_the_next_key_then_fail() {
    let f = Fake::new();
    {
        let mut s = f.st();
        for id in ["j7", "j8", "j9"] {
            s.script.push_back(Step::Answer(
                201,
                json!({"id": id, "status": "queued", "image": "i"}),
                vec![("Idempotent-Replayed", "true")],
            ));
        }
        s.status.insert("j7".into(), "failed".into());
        s.status.insert("j8".into(), "cancelled".into());
        s.job_errors.insert("j9".into(), 404);
    }
    let e = f
        .client
        .submit(&gpu_spec().idempotency_key("k"))
        .unwrap_err();
    assert_eq!(e.code, "setup_failed");
    assert_eq!(e.details.get("setup_job"), Some(&json!("j9")));
    let keys = f.setup_keys();
    assert_eq!(keys.len(), 3);
    assert_eq!(keys[1], format!("{}:2", keys[0]));
    assert_eq!(keys[2], format!("{}:3", keys[0]));
    assert!(f.st().cancelled.is_empty());
    // No GPU job was sent.
    assert!(f.submits().iter().all(|s| s.key.as_deref() != Some("k")));
}

#[test]
fn a_setup_status_that_cannot_be_read_is_an_error() {
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(Step::Answer(
            201,
            json!({"id": "j7", "status": "queued", "image": "i"}),
            vec![("Idempotent-Replayed", "true")],
        ));
        s.job_errors.insert("j7".into(), 503);
    }
    let e = f.client.submit(&gpu_spec()).unwrap_err();
    assert_eq!(e.status, 503);
    // Read again past its own retries, then returned: no guess.
    assert_eq!(f.setup_keys().len(), 1);
}

// -- reserved key prefix ----------------------------------------------------------

#[test]
fn keys_with_the_setup_prefix_are_refused() {
    let f = Fake::new();
    for k in ["pgr-setup:x", "pgr-setup:"] {
        let e = f
            .client
            .submit(&JobSpec::shell("true").idempotency_key(k))
            .unwrap_err();
        assert_eq!(e.code, "invalid_request", "{k}");
        let e = f
            .client
            .submit_body(serde_json::Map::new(), Some(k))
            .unwrap_err();
        assert_eq!(e.code, "invalid_request", "{k}");
    }
    let e = f
        .client
        .run_many(
            &[
                gpu_spec().idempotency_key("a"),
                JobSpec::shell("true").idempotency_key("pgr-setup:abc"),
            ],
            RunManyOptions::default(),
        )
        .unwrap_err();
    assert_eq!(e.code, "invalid_request");
    assert!(f.submits().is_empty(), "nothing is sent");
    // `:setup` keys are no longer reserved, and a 128-character key is fine.
    for k in [
        "a:setup",
        "a:setup:2",
        "pgr-setupx",
        "setup",
        &"k".repeat(128),
    ] {
        f.client
            .submit(&JobSpec::shell("true").idempotency_key(k))
            .unwrap_or_else(|e| panic!("{k}: {e}"));
    }
}

// -- a retry after the setup job finished ---------------------------------------

/// First call: the setup job is made, the GPU job is stored but every answer
/// is lost. Then the setup job finishes and its artifacts are there.
fn stored_gpu_job_with_finished_setup(f: &Fake) {
    {
        let mut s = f.st();
        s.idem = true;
        s.script.push_back(queued("j1"));
        s.script.push_back(Step::Lost);
        for _ in 0..3 {
            s.script.push_back(err(503, "unavailable", "deploying"));
        }
    }
    let e = f
        .client
        .submit(&gpu_spec().idempotency_key("k"))
        .unwrap_err();
    assert_eq!(e.status, 503);
    let mut s = f.st();
    let setup = s.posts[0].clone();
    for o in setup["outputs"].as_array().unwrap() {
        let n = o["artifact"].as_str().unwrap().to_string();
        s.artifacts.insert(n, 206);
    }
    s.status.insert("j1".into(), "succeeded".into());
}

fn bodies_under(f: &Fake, key: &str) -> Vec<Value> {
    f.submits()
        .into_iter()
        .filter(|s| s.key.as_deref() == Some(key))
        .map(|s| s.body)
        .collect()
}

fn fresh(f: &Fake) -> pogoro::Client {
    pogoro::Client::builder(&f.url, "k")
        .sleep(|_| {})
        .gpu_enabled(false)
        .build()
        .unwrap()
}

#[test]
fn a_retry_after_the_setup_job_finished_replays_the_stored_job() {
    let f = Fake::new();
    stored_gpu_job_with_finished_setup(&f);
    let job = f.client.submit(&gpu_spec().idempotency_key("k")).unwrap();
    assert_eq!((job.id.as_str(), job.replayed), ("j2", true));
    assert_eq!(job.setup_job, "j1");
    let gpu = bodies_under(&f, "k");
    assert_eq!(gpu.first(), gpu.last(), "the stored body was sent again");
    assert!(gpu.iter().any(|b| b.get("after").is_none()));
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

#[test]
fn a_fresh_client_retry_after_the_setup_job_finished_replays_the_stored_job() {
    let f = Fake::new();
    stored_gpu_job_with_finished_setup(&f);
    let made = f.st().posts.len();
    let job = fresh(&f).submit(&gpu_spec().idempotency_key("k")).unwrap();
    assert_eq!((job.id.as_str(), job.replayed), ("j2", true));
    // The lookup replayed the setup job: nothing new was made.
    assert_eq!(f.st().posts.len(), made);
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

#[test]
fn run_many_retry_after_the_setup_job_finished_replays_the_stored_job() {
    let f = Fake::new();
    stored_gpu_job_with_finished_setup(&f);
    let r = fresh(&f)
        .run_many(
            &[gpu_spec().idempotency_key("k")],
            RunManyOptions::default(),
        )
        .unwrap();
    assert_eq!(r[0].job.id, "j2");
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

#[test]
fn redeliveries_of_items_that_shared_a_setup_job_replay_their_jobs() {
    // Three items shared one setup job; it finished; each is delivered again
    // in a new process.
    for finished in [false, true] {
        let f = Fake::new();
        f.st().idem = true;
        f.st().status.insert("j1".into(), "running".into());
        let items: Vec<JobSpec> = (0..3)
            .map(|i| {
                JobSpec::shell(format!("python part.py {i}"))
                    .gpu(Gpu::Small)
                    .packages(["onnxruntime"])
                    .source("part.py", "import cupy\nimport onnxruntime\n")
                    .idempotency_key(format!("msg-{i}"))
            })
            .collect();
        let first: Vec<String> = items
            .iter()
            .map(|s| f.client.submit(s).unwrap().id)
            .collect();
        if finished {
            let mut s = f.st();
            let setup = s.posts[0].clone();
            for o in setup["outputs"].as_array().unwrap() {
                s.artifacts
                    .insert(o["artifact"].as_str().unwrap().to_string(), 206);
            }
            s.status.insert("j1".into(), "succeeded".into());
        }
        let c2 = fresh(&f);
        for (s, id) in items.iter().zip(&first) {
            let j = c2.submit(s).unwrap();
            assert_eq!((&j.id, j.replayed), (id, true), "finished={finished}");
        }
        assert!(f.st().cancelled.is_empty());
    }
}

#[test]
fn a_key_that_names_another_job_returns_the_reuse_error() {
    // The key was used for another job. The lookup for a setup job finds
    // none stored (it makes one, left running: there is no way to look a
    // key up without sending it) and the reuse error is returned.
    let f = Fake::new();
    f.st().idem = true;
    f.client
        .submit(&JobSpec::shell("echo other").idempotency_key("k"))
        .unwrap();
    {
        let probe = Fake::new();
        probe.client.submit(&gpu_spec()).unwrap();
        let p = probe.st();
        let mut s = f.st();
        for o in p.posts[0]["outputs"].as_array().unwrap() {
            s.artifacts
                .insert(o["artifact"].as_str().unwrap().to_string(), 206);
        }
    }
    let e = f
        .client
        .submit(&gpu_spec().idempotency_key("k"))
        .unwrap_err();
    assert!(e.idempotency_key_reused(), "{e}");
    assert!(f.st().cancelled.is_empty());
    assert_eq!(f.setup_keys().len(), 1);
}

#[test]
fn a_redelivery_after_a_cpu_fallback_makes_no_setup_job() {
    // The GPU job was refused and went to CPUs; its packages got installed
    // since. The redelivery replays the CPU job and sends no setup job.
    let f = Fake::new();
    {
        let mut s = f.st();
        s.idem = true;
        s.gpu = true;
        s.refuse = Some(Box::new(|b| {
            b.get("class").map(|_| {
                (
                    403,
                    json!({"code": "identity_required", "message": "GPU classes need a verified account"}),
                )
            })
        }));
    }
    let spec = JobSpec::shell("python v.py")
        .gpu_enabled(true)
        .packages(["onnxruntime"])
        .source("v.py", "import onnxruntime\n")
        .idempotency_key("k");
    let first = f.client.submit(&spec).unwrap();
    assert!(!first.fallback.is_empty());
    {
        let mut s = f.st();
        s.refuse = None;
        let setup = s.posts[0].clone();
        for o in setup["outputs"].as_array().unwrap() {
            s.artifacts
                .insert(o["artifact"].as_str().unwrap().to_string(), 206);
        }
    }
    let before = f.setup_keys().len();
    let again = fresh(&f).submit(&spec).unwrap();
    assert_eq!((again.id, again.replayed), (first.id, true));
    assert_eq!(f.setup_keys().len(), before, "no setup job sent");
    assert!(f.st().cancelled.is_empty());
}

#[test]
fn a_reused_key_on_the_auto_path_finds_the_stored_gpu_job() {
    // Without a GPU class named, the job may fall back to CPUs: the CPU body
    // is tried first, then the stored GPU job.
    let f = Fake::new();
    f.st().gpu = true;
    let spec = || {
        JobSpec::shell("python v.py")
            .gpu_enabled(true)
            .packages(["onnxruntime"])
            .source("v.py", "import cupy\nimport onnxruntime\n")
            .idempotency_key("k")
    };
    {
        let mut s = f.st();
        s.idem = true;
        s.script.push_back(queued("j1"));
        s.script.push_back(Step::Lost);
        for _ in 0..3 {
            s.script.push_back(err(503, "unavailable", "deploying"));
        }
    }
    let e = f.client.submit(&spec()).unwrap_err();
    assert_eq!(e.status, 503);
    {
        let mut s = f.st();
        let setup = s.posts[0].clone();
        for o in setup["outputs"].as_array().unwrap() {
            s.artifacts
                .insert(o["artifact"].as_str().unwrap().to_string(), 206);
        }
    }
    let job = fresh(&f).submit(&spec()).unwrap();
    assert_eq!((job.id.as_str(), job.replayed), ("j2", true));
    assert!(job.fallback.is_empty());
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

// -- ported from the Node SDK's review --------------------------------------------

#[test]
fn an_empty_or_odd_2xx_submit_answer_is_asked_again_with_the_same_key() {
    for odd in [Value::Null, json!("ok"), json!([]), json!({})] {
        let f = Fake::new();
        f.st()
            .script
            .push_back(Step::Answer(201, odd.clone(), vec![]));
        let job = f
            .client
            .submit(&JobSpec::shell("true").idempotency_key("k"))
            .unwrap_or_else(|e| panic!("{odd}: {e}"));
        assert_eq!(job.id, "j2", "{odd}");
        let keys: Vec<_> = f.submits().into_iter().map(|s| s.key).collect();
        assert_eq!(
            keys,
            [Some("k".to_string()), Some("k".to_string())],
            "{odd}"
        );
    }
    // Past the retries it is a decode error, and nothing is cancelled.
    let f = Fake::new();
    for _ in 0..4 {
        f.st()
            .script
            .push_back(Step::Answer(201, Value::Null, vec![]));
    }
    let e = f.client.submit(&JobSpec::shell("true")).unwrap_err();
    assert_eq!(e.code, "decode");
    assert!(f.st().cancelled.is_empty());
}

/// A coordinator whose job reads always answer `running`, whose log reads
/// always give the same chunk (it ignores `after_seq`), and whose first
/// `cancel_failures` cancels answer 503.
fn stuck_server(
    cancel_failures: usize,
    hang_reads: bool,
) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let l2 = log.clone();
    std::thread::spawn(move || {
        for c in l.incoming() {
            let Ok(mut c) = c else { continue };
            let log = l2.clone();
            std::thread::spawn(move || {
                let path = read_request(&c);
                let cancels = {
                    let mut g = log.lock().unwrap();
                    g.push(path.clone());
                    g.iter().filter(|p| p.ends_with("/cancel")).count()
                };
                if path.ends_with("/cancel") {
                    if cancels <= cancel_failures {
                        let _ = write!(
                            c,
                            "HTTP/1.1 503 X\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                    } else {
                        json_answer(&mut c, json!({}));
                    }
                } else if path.contains("/logs") {
                    json_answer(
                        &mut c,
                        json!({"chunks": [{"seq": 1, "text": "x\n"}], "next_seq": 1}),
                    );
                } else if hang_reads {
                    std::thread::sleep(Duration::from_secs(10));
                } else {
                    json_answer(
                        &mut c,
                        json!({"id": "j1", "status": "running", "image": "i"}),
                    );
                }
            });
        }
    });
    (url, log)
}

#[test]
fn a_failed_cancel_of_a_main_job_is_tried_again() {
    let (url, log) = stuck_server(1, false);
    let c = pogoro::Client::builder(&url, "k")
        .sleep(|_| {})
        .build()
        .unwrap();
    let e = c
        .follow(
            "j1",
            pogoro::InvokeOptions {
                timeout: Duration::from_millis(200),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "wait_timeout");
    let cancels = log
        .lock()
        .unwrap()
        .iter()
        .filter(|p| p.ends_with("/cancel"))
        .count();
    assert_eq!(cancels, 2, "the 503 was tried again");
}

#[test]
fn follow_ends_at_its_deadline_when_the_logs_never_move_on() {
    let (url, log) = stuck_server(0, false);
    let c = pogoro::Client::builder(&url, "k").build().unwrap();
    let t = Instant::now();
    let r = c.follow(
        "j1",
        pogoro::InvokeOptions {
            timeout: Duration::from_secs(1),
            ..Default::default()
        },
    );
    assert_eq!(r.unwrap_err().code, "wait_timeout");
    assert!(t.elapsed() < Duration::from_secs(4), "{:?}", t.elapsed());
    let reads = log
        .lock()
        .unwrap()
        .iter()
        .filter(|p| p.contains("/logs"))
        .count();
    assert!(reads < 20, "{reads} log reads");
}

#[test]
fn each_read_of_a_wait_is_cut_short_at_its_deadline() {
    // Job reads hang; the client's own timeout is 30 s, the wait's 1 s.
    let (url, _) = stuck_server(0, true);
    let c = pogoro::Client::builder(&url, "k").build().unwrap();
    let t = Instant::now();
    let e = c
        .wait(
            "j1",
            pogoro::WaitOptions {
                timeout: Duration::from_secs(1),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "wait_timeout");
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    let t = Instant::now();
    let e = c
        .follow(
            "j1",
            pogoro::InvokeOptions {
                timeout: Duration::from_secs(1),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "wait_timeout");
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
}

#[test]
fn run_many_never_cancels_a_replayed_job() {
    // The item's job was made by an earlier delivery: its wait running out
    // and the batch's cost limit leave it alone.
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(Step::Answer(
            201,
            json!({"id": "j5", "status": "queued", "image": "i"}),
            vec![("Idempotent-Replayed", "true")],
        ));
        s.status.insert("j5".into(), "running".into());
    }
    let e = f
        .client
        .run_many(
            &[JobSpec::shell("true").idempotency_key("m")],
            RunManyOptions {
                timeout: Duration::from_millis(1),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "wait_timeout");
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(Step::Answer(
            201,
            json!({"id": "j5", "status": "queued", "image": "i"}),
            vec![("Idempotent-Replayed", "true")],
        ));
        s.status.insert("j5".into(), "running".into());
        s.status.insert("j2".into(), "succeeded".into());
    }
    f.st().costs.insert("j2".into(), 10);
    let _ = f.client.run_many(
        &[
            JobSpec::shell("true").idempotency_key("m"),
            JobSpec::shell("echo 2"),
        ],
        RunManyOptions {
            parallel: 2,
            max_cost_usd: Some(0.0),
            timeout: Duration::from_millis(300),
            ..Default::default()
        },
    );
    assert!(
        !f.st().cancelled.iter().any(|c| c == "j5"),
        "{:?}",
        f.st().cancelled
    );
}

#[test]
fn the_cost_limit_cancels_running_jobs_after_an_error_stopped_the_batch() {
    // One item is refused (400) and stops the batch; then another finishes
    // over the cost limit while a third still runs: the third is cancelled,
    // and the cost limit is the error returned.
    let f = Fake::new();
    {
        let mut s = f.st();
        s.refuse = Some(Box::new(|b| {
            (b["command"][2] == "echo bad").then(|| {
                (
                    400,
                    json!({"code": "invalid_request", "message": "bad env name"}),
                )
            })
        }));
        for id in ["j1", "j2", "j3"] {
            s.status.insert(id.into(), "running".into());
        }
    }
    let id_of = |s: &common::St, cmd: &str| {
        s.posts
            .iter()
            .position(|b| b["command"][2] == cmd)
            .map(|i| format!("j{}", i + 1))
    };
    let st = f.st.clone();
    let c = pogoro::Client::builder(&f.url, "k")
        .gpu_enabled(false)
        .sleep(move |_| {
            // Once all three were sent (the bad one refused), slow-1 ends,
            // over the limit.
            let mut s = st.lock().unwrap();
            if s.posts.len() == 3 {
                if let Some(id) = id_of(&s, "echo slow-1") {
                    s.status.insert(id.clone(), "succeeded".into());
                    s.costs.insert(id, 10);
                }
            }
            drop(s);
            std::thread::sleep(Duration::from_millis(5));
        })
        .build()
        .unwrap();
    let t = Instant::now();
    let e = c
        .run_many(
            &[
                JobSpec::shell("echo slow-1"),
                JobSpec::shell("echo slow-2"),
                JobSpec::shell("echo bad"),
            ],
            RunManyOptions {
                parallel: 3,
                max_cost_usd: Some(0.0),
                timeout: Duration::from_secs(5),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "budget_exceeded", "{e}");
    // Cancelled by the cost limit, not by its own 5 s timeout.
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    let s = f.st();
    let slow2 = id_of(&s, "echo slow-2").unwrap();
    assert!(
        s.cancelled.contains(&slow2),
        "{slow2} not in {:?}",
        s.cancelled
    );
}

#[test]
fn a_failed_setup_lookup_during_the_resend_returns_its_own_error() {
    // The resend after a reused key cannot learn the setup job (503s past
    // the retries): that error is returned, not the permanent-looking reuse
    // error, and a later try recovers the stored job.
    let f = Fake::new();
    stored_gpu_job_with_finished_setup(&f);
    {
        let mut s = f.st();
        s.script.push_back(err(
            422,
            "idempotency_key_reused",
            "this key was used with another body",
        ));
        for _ in 0..4 {
            s.script.push_back(err(503, "unavailable", "deploying"));
        }
    }
    let c = pogoro::Client::builder(&f.url, "k")
        .max_retries(3)
        .sleep(|_| {})
        .gpu_enabled(false)
        .build()
        .unwrap();
    let e = c.submit(&gpu_spec().idempotency_key("k")).unwrap_err();
    assert_eq!(e.status, 503, "{e}");
    {
        let mut s = f.st();
        s.script.push_back(err(
            422,
            "idempotency_key_reused",
            "this key was used with another body",
        ));
        for _ in 0..4 {
            s.script.push_back(err(503, "unavailable", "deploying"));
        }
    }
    let r = c
        .run_many(
            &[gpu_spec().idempotency_key("k")],
            RunManyOptions::default(),
        )
        .unwrap();
    assert_eq!((r[0].job.id.as_str(), r[0].job.replayed), ("j2", true));
    assert!(f.st().cancelled.is_empty());
}

#[test]
fn a_job_stored_waiting_on_a_dead_setup_job_is_found() {
    // K's job waits on setup job j1, which then failed; another call made
    // `:2` (j3) and installed the packages. K's redelivery sends the body
    // that waits on nothing, then the one after j1 (dead, but K's job was
    // sent before it died), which replays K's job; nothing else is made and
    // nothing is cancelled.
    let f = Fake::new();
    f.st().idem = true;
    f.st().status.insert("j1".into(), "running".into());
    let m = f.client.submit(&gpu_spec().idempotency_key("K")).unwrap();
    assert_eq!(m.setup_job, "j1");
    f.st().status.insert("j1".into(), "failed".into());
    let other = fresh(&f)
        .submit(
            &JobSpec::shell("python other.py")
                .gpu(Gpu::Small)
                .packages(["onnxruntime"])
                .source("other.py", "import cupy\nimport onnxruntime\n")
                .idempotency_key("K2"),
        )
        .unwrap();
    assert_eq!(other.setup_job, "j3", "the dead setup job moved to :2");
    {
        let mut s = f.st();
        let setup = s.posts[0].clone();
        for o in setup["outputs"].as_array().unwrap() {
            s.artifacts
                .insert(o["artifact"].as_str().unwrap().to_string(), 206);
        }
    }
    let made = f.posts().len();
    let again = fresh(&f).submit(&gpu_spec().idempotency_key("K")).unwrap();
    assert_eq!((again.id.as_str(), again.replayed), (m.id.as_str(), true));
    assert_eq!(again.setup_job, "j1");
    assert_eq!(f.posts().len(), made, "no job made");
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
    // Another job under K is still refused.
    let e = fresh(&f)
        .submit(
            &JobSpec::shell("python third.py")
                .gpu(Gpu::Small)
                .packages(["onnxruntime"])
                .idempotency_key("K"),
        )
        .unwrap_err();
    assert!(e.idempotency_key_reused(), "{e}");
}

#[test]
fn refused_deliveries_share_one_setup_job() {
    // A GPU submit refused for credit (402) on six deliveries, then
    // accepted: one setup job for all of them, never cancelled.
    let f = Fake::new();
    f.st().idem = true;
    f.st().status.insert("j1".into(), "running".into());
    let refusals = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let r2 = refusals.clone();
    f.st().refuse = Some(Box::new(move |b| {
        (b.get("class").is_some() && r2.fetch_add(1, std::sync::atomic::Ordering::SeqCst) < 6).then(
            || {
                (
                    402,
                    json!({"code": "payment_required", "message": "add credit"}),
                )
            },
        )
    }));
    for _ in 0..6 {
        let e = fresh(&f)
            .submit(&gpu_spec().idempotency_key("K-B"))
            .unwrap_err();
        assert_eq!(e.status, 402);
    }
    let job = fresh(&f)
        .submit(&gpu_spec().idempotency_key("K-B"))
        .unwrap();
    assert_eq!(job.setup_job, "j1");
    let keys = f.setup_keys();
    assert_eq!(keys.len(), 7);
    assert!(keys.iter().all(|k| *k == keys[0]), "{keys:?}");
    let s = f.st();
    let made_setups = s
        .stored
        .keys()
        .filter(|k| k.starts_with("pgr-setup:"))
        .count();
    assert_eq!(made_setups, 1);
    assert!(s.cancelled.is_empty());
}

#[test]
fn a_changed_job_under_the_same_key_returns_the_reuse_error() {
    let f = Fake::new();
    f.st().idem = true;
    f.st().status.insert("j1".into(), "running".into());
    let first = f.client.submit(&gpu_spec().idempotency_key("K")).unwrap();
    let changed = JobSpec::shell("python v.py --lr 2")
        .gpu(Gpu::Small)
        .packages(["onnxruntime"])
        .source("v.py", "import cupy\nimport onnxruntime\n")
        .idempotency_key("K");
    let e = fresh(&f).submit(&changed).unwrap_err();
    assert!(e.idempotency_key_reused(), "{e}");
    assert_eq!(first.setup_job, "j1");
    assert!(f.st().cancelled.is_empty());
    assert_eq!(f.st().status["j1"], "running");
}

#[test]
fn a_log_page_from_after_seq_0_keeps_its_first_chunk() {
    let f = Fake::new();
    f.st().logs.insert("j1".into(), "first line\n".into());
    let r = f
        .client
        .follow("j1", pogoro::InvokeOptions::default())
        .unwrap();
    assert_eq!(r.output, "first line\n");
}

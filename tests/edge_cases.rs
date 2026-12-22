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

// -- setup jobs after a lost answer ---------------------------------------------

#[test]
fn a_lost_answer_then_429_keeps_the_setup_job() {
    // The GPU submit's first try was stored, its answer lost; the retries
    // are rate limited until they run out. The job may wait on its setup job.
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
    assert_eq!(e.details.get("answer_lost"), Some(&json!(true)));
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

#[test]
fn a_refusal_with_no_lost_answer_still_cancels_the_setup_job() {
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(queued("j1"));
        for _ in 0..4 {
            s.script.push_back(err(429, "rate_limited", "slow down"));
        }
    }
    let e = f
        .client
        .submit(&gpu_spec().idempotency_key("k"))
        .unwrap_err();
    assert!(e.details.get("answer_lost").is_none());
    assert_eq!(f.st().cancelled, ["j1"]);
}

#[test]
fn run_many_keeps_the_setup_job_after_a_lost_answer_then_429s() {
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

// -- run_many's wait for a free slot ends with its timeout ----------------------

#[test]
fn run_many_waits_out_a_limit_of_jobs_at_once_only_within_its_timeout() {
    let f = Fake::new();
    for _ in 0..30 {
        f.st().script.push_back(Step::Answer(
            429,
            json!({"error": {"code": "key_limit_reached", "message": "at the limit", "limit": "concurrent_jobs"}}),
            vec![],
        ));
    }
    let e = f
        .client
        .run_many(
            &[JobSpec::shell("true")],
            RunManyOptions {
                timeout: Duration::from_millis(1),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.key_limit(), Some("concurrent_jobs"));
    assert_eq!(f.submits().len(), 1);
    // Within the timeout it waits (the fake's sleep is instant).
    let f = Fake::new();
    for _ in 0..3 {
        f.st().script.push_back(Step::Answer(
            429,
            json!({"error": {"code": "key_limit_reached", "message": "at the limit", "limit": "concurrent_jobs"}}),
            vec![],
        ));
    }
    f.client
        .run_many(&[JobSpec::shell("true")], RunManyOptions::default())
        .unwrap();
    assert_eq!(f.submits().len(), 4);
}

// -- reserved key suffixes --------------------------------------------------------

#[test]
fn keys_ending_like_a_setup_key_are_refused() {
    let f = Fake::new();
    for k in ["a:setup", "a:setup:2", "x:setup:10"] {
        let e = f
            .client
            .submit(&JobSpec::shell("true").idempotency_key(k))
            .unwrap_err();
        assert_eq!(e.code, "invalid_request", "{k}");
    }
    let e = f
        .client
        .run_many(
            &[
                gpu_spec().idempotency_key("a"),
                JobSpec::shell("true").idempotency_key("a:setup"),
            ],
            RunManyOptions::default(),
        )
        .unwrap_err();
    assert_eq!(e.code, "invalid_request");
    assert!(f.submits().is_empty(), "nothing is sent");
    for k in ["setup", "a:setupx", "a:setup:x", "a:setup:", "a-setup"] {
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
        s.script.push_back(Step::Answer(
            201,
            json!({"id": "j1", "status": "queued", "image": "i"}),
            vec![],
        ));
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
    // The scripted setup answer is stored as the coordinator would.
    let setup = s.posts[0].clone();
    s.stored.insert(
        "k:setup".into(),
        (
            setup.clone(),
            201,
            json!({"id": "j1", "status": "queued", "image": "i"}),
        ),
    );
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

#[test]
fn a_retry_after_the_setup_job_finished_replays_the_stored_job() {
    let f = Fake::new();
    stored_gpu_job_with_finished_setup(&f);
    let job = f.client.submit(&gpu_spec().idempotency_key("k")).unwrap();
    assert_eq!(job.id, "j2");
    assert!(job.replayed);
    assert_eq!(job.setup_job, "j1");
    let gpu = bodies_under(&f, "k");
    assert_eq!(gpu.first(), gpu.last(), "the stored body was sent again");
    // The new body (no `after`) was refused as reused first.
    assert!(gpu.iter().any(|b| b.get("after").is_none()));
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

#[test]
fn a_fresh_client_retry_after_the_setup_job_finished_replays_the_stored_job() {
    let f = Fake::new();
    stored_gpu_job_with_finished_setup(&f);
    let c2 = pogoro::Client::builder(&f.url, "k")
        .sleep(|_| {})
        .gpu_enabled(false)
        .build()
        .unwrap();
    let job = c2.submit(&gpu_spec().idempotency_key("k")).unwrap();
    assert_eq!((job.id.as_str(), job.replayed), ("j2", true));
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

#[test]
fn run_many_retry_after_the_setup_job_finished_replays_the_stored_job() {
    let f = Fake::new();
    stored_gpu_job_with_finished_setup(&f);
    let r = f
        .client
        .run_many(
            &[gpu_spec().idempotency_key("k")],
            RunManyOptions::default(),
        )
        .unwrap();
    assert_eq!(r[0].job.id, "j2");
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

#[test]
fn a_key_that_names_another_job_cancels_the_setup_job_the_lookup_made() {
    // The key was used for another job, with no setup job: looking for the
    // setup job makes one, which is cancelled, and the reuse error returned.
    let f = Fake::new();
    f.st().idem = true;
    f.client
        .submit(&JobSpec::shell("echo other").idempotency_key("k"))
        .unwrap();
    // The packages are installed already, so this call starts no setup job.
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
    let s = f.st();
    let made: Vec<&Value> = s.posts.iter().skip(1).collect();
    assert_eq!(made.len(), 1, "only the setup lookup made a job");
    assert_eq!(s.cancelled, ["j2"]);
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
        s.stored.insert(
            "k:setup".into(),
            (
                setup.clone(),
                201,
                json!({"id": "j1", "status": "queued", "image": "i"}),
            ),
        );
        for o in setup["outputs"].as_array().unwrap() {
            s.artifacts
                .insert(o["artifact"].as_str().unwrap().to_string(), 206);
        }
    }
    let job = f.client.submit(&spec()).unwrap();
    assert_eq!((job.id.as_str(), job.replayed), ("j2", true));
    assert!(job.fallback.is_empty());
    assert!(f.st().cancelled.is_empty(), "{:?}", f.st().cancelled);
}

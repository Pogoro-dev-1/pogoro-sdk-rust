//! Waits that outlast passing errors, bounded retry waits, redirects, setup
//! jobs shared and cancelled, and files streamed to disk, against the
//! scripted fake coordinator on loopback.

#![cfg(feature = "blocking")]

mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{err, Fake, Step};
use pogoro::{Gpu, InvokeOptions, JobSpec, RunManyOptions};
use serde_json::{json, Value};

fn unavailable() -> Step {
    err(503, "unavailable", "deploying")
}

fn running(id: &str) -> Step {
    Step::Answer(
        200,
        json!({"id": id, "status": "running", "image": "i"}),
        vec![],
    )
}

fn job_gets(f: &Fake) -> usize {
    f.st()
        .seen
        .iter()
        .filter(|s| {
            s.method == "GET" && s.path.starts_with("/v1/jobs/j") && !s.path.contains("/logs")
        })
        .count()
}

// -- passing errors while waiting --------------------------------------------

#[test]
fn follow_outlasts_5xx_and_dropped_connections_without_cancelling() {
    let f = Fake::new();
    {
        let mut s = f.st();
        s.job_gets.push_back(running("j1"));
        // Two rounds past the request's own 3 retries.
        for _ in 0..8 {
            s.job_gets.push_back(unavailable());
        }
        s.job_gets.push_back(Step::Drop);
        s.job_gets.push_back(err(429, "rate_limited", "slow down"));
    }
    let r = f.client.follow("j1", InvokeOptions::default()).unwrap();
    assert!(r.ok());
    assert_eq!(r.output, "out j1\n");
    assert!(
        f.st().cancelled.is_empty(),
        "a passing error must not cancel"
    );
    assert!(job_gets(&f) >= 12);
}

#[test]
fn a_wait_that_runs_out_while_the_job_cannot_be_read_cancels_it() {
    // Real (short) sleeps, so the scripted answers outlast the wait.
    let f = Fake::with(|b| b.sleep(|_| std::thread::sleep(Duration::from_millis(5))));
    for _ in 0..5000 {
        f.st().job_gets.push_back(unavailable());
    }
    let e = f
        .client
        .follow(
            "j1",
            InvokeOptions {
                timeout: Duration::from_millis(300),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "wait_timeout");
    assert!(e.details.contains_key("last_error"), "{e:?}");
    assert_eq!(f.st().cancelled, ["j1"]);
}

#[test]
fn errors_that_will_not_pass_return_without_cancelling() {
    for (status, code) in [
        (401, "unauthorized"),
        (403, "forbidden"),
        (404, "not_found"),
    ] {
        let f = Fake::new();
        f.st().job_gets.push_back(err(status, code, "no"));
        let e = f.client.follow("j1", InvokeOptions::default()).unwrap_err();
        assert_eq!(e.status, status);
        assert!(f.st().cancelled.is_empty(), "{status} must not cancel");
    }
}

#[test]
fn run_many_outlasts_passing_errors_on_one_item() {
    let f = Fake::new();
    {
        let mut s = f.st();
        // The first item's first submit fails past its retries (4 x 503),
        // then works with the same key; its job reads fail 8 times.
        for _ in 0..4 {
            s.script.push_back(unavailable());
        }
        for _ in 0..8 {
            s.job_gets.push_back(unavailable());
        }
    }
    let specs: Vec<JobSpec> = (0..3)
        .map(|i| JobSpec::shell(format!("echo {i}")).idempotency_key(format!("item-{i}")))
        .collect();
    let results = f
        .client
        .run_many(
            &specs,
            RunManyOptions {
                parallel: 1,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(results.len(), 3);
    assert!(results.iter().all(|r| r.ok()));
    assert!(f.st().cancelled.is_empty());
    let first: Vec<_> = f
        .submits()
        .into_iter()
        .filter(|s| s.key.as_deref() == Some("item-0"))
        .collect();
    assert_eq!(first.len(), 5, "4 refused tries, then the one that worked");
}

// -- Retry-After ----------------------------------------------------------------

#[test]
fn retry_after_is_capped_and_bad_values_are_ignored() {
    for value in [
        "1e20",
        "inf",
        "NaN",
        "-5",
        "99999999999999999999",
        "Wed, 21 Oct 2026 07:28:00 GMT",
    ] {
        let slept: Arc<Mutex<Vec<Duration>>> = Arc::default();
        let s2 = slept.clone();
        let f = Fake::with(move |b| {
            b.retry_max(Duration::from_secs(10))
                .sleep(move |d| s2.lock().unwrap().push(d))
        });
        {
            let mut s = f.st();
            for _ in 0..3 {
                s.job_gets.push_back(Step::Answer(
                    503,
                    json!({"error": {"code": "unavailable", "message": "busy"}}),
                    vec![("Retry-After", value)],
                ));
            }
        }
        let job = f.client.get("j1").unwrap();
        assert_eq!(job.id, "j1");
        let slept = slept.lock().unwrap();
        assert_eq!(slept.len(), 3, "{value}");
        assert!(
            slept.iter().all(|d| *d <= Duration::from_secs(10)),
            "{value}: {slept:?}"
        );
        if value == "1e20" || value == "99999999999999999999" {
            assert!(
                slept.iter().all(|d| *d == Duration::from_secs(10)),
                "{slept:?}"
            );
        }
    }
}

// -- redirects ------------------------------------------------------------------

#[test]
fn the_coordinator_client_never_follows_a_redirect() {
    let f = Fake::new();
    f.st().job_gets.push_back(Step::Answer(
        302,
        json!({}),
        vec![(
            "Location",
            "https://elsewhere.example/v1/jobs/j1?sig=secret",
        )],
    ));
    let e = f.client.get("j1").unwrap_err();
    assert_eq!(e.code, "redirect_refused");
    assert_eq!(e.status, 302);
    assert!(e.message.contains("elsewhere.example"), "{}", e.message);
    assert!(!e.to_string().contains("secret"));
    assert_eq!(job_gets(&f), 1, "neither followed nor retried");
}

#[test]
fn presigned_transfers_never_follow_a_redirect() {
    let f = Fake::new();
    f.st().storage_redirect = true;
    let e = f
        .client
        .upload_artifact("proj-1", "r.bin", "v1", b"data")
        .unwrap_err();
    assert_eq!(e.code, "redirect_refused");
    assert!(e.message.contains("elsewhere.example"), "{}", e.message);
    assert!(!e.to_string().contains("secret"));
    assert!(f.st().completed.is_empty());
    f.st().uploads.insert("r.bin".into(), b"data".to_vec());
    let e = f.client.download_artifact("a-r.bin").unwrap_err();
    assert_eq!(e.code, "redirect_refused");
    let out = std::env::temp_dir().join(format!("pgr-sdk-{}-redir.bin", std::process::id()));
    let e = f.client.download_artifact_to("a-r.bin", &out).unwrap_err();
    assert_eq!(e.code, "redirect_refused");
    assert!(!out.exists());
}

// -- setup jobs -----------------------------------------------------------------

fn gpu_spec(n: usize) -> JobSpec {
    JobSpec::shell(format!("python v{n}.py"))
        .gpu(Gpu::Small)
        .packages(["onnxruntime"])
        .source(format!("v{n}.py"), "import cupy\nimport onnxruntime\n")
}

fn is_setup(body: &Value) -> bool {
    body.get("class").is_none()
}

#[test]
fn the_setup_job_key_is_the_submit_key_plus_setup() {
    let f = Fake::new();
    f.client
        .submit(&gpu_spec(0).idempotency_key("order-1"))
        .unwrap();
    let keys: Vec<_> = f.submits().into_iter().map(|s| s.key.unwrap()).collect();
    assert_eq!(keys, ["order-1:setup", "order-1"]);
    let long = "k".repeat(128);
    let f = Fake::new();
    f.client
        .submit(&gpu_spec(0).idempotency_key(&long))
        .unwrap();
    let k = f.submits()[0].key.clone().unwrap();
    assert!(k.len() <= 128 && k.ends_with(":setup"), "{k}");
    assert!(pogoro::check_idempotency_key(&k).is_ok());
}

#[test]
fn items_of_a_batch_share_one_setup_job() {
    let f = Fake::new();
    f.st().status.insert("j1".into(), "running".into());
    // The setup job "runs" until the batch ends; its GPU jobs succeed.
    let specs: Vec<JobSpec> = (0..4).map(gpu_spec).collect();
    let results = f
        .client
        .run_many(
            &specs,
            RunManyOptions {
                parallel: 4,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(results.len(), 4);
    let posts = f.posts();
    let setups: Vec<&Value> = posts.iter().filter(|b| is_setup(b)).collect();
    assert_eq!(setups.len(), 1, "one setup job for one package set");
    for gpu in posts.iter().filter(|b| !is_setup(b)) {
        assert_eq!(gpu["after"], json!(["j1"]));
    }
    assert!(f.st().cancelled.is_empty());
}

#[test]
fn a_failed_gpu_submit_cancels_the_setup_job_it_started() {
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(Step::Answer(
            201,
            json!({"id": "j1", "status": "queued", "image": "i"}),
            vec![],
        ));
        s.script
            .push_back(err(400, "invalid_request", "bad env name"));
    }
    let e = f.client.submit(&gpu_spec(0)).unwrap_err();
    assert_eq!(e.code, "invalid_request");
    assert_eq!(f.st().cancelled, ["j1"]);
}

#[test]
fn a_setup_job_another_call_uses_is_not_cancelled() {
    let f = Fake::new();
    f.st().status.insert("j1".into(), "running".into());
    f.client.submit(&gpu_spec(0)).unwrap();
    // The second call waits on j1 too; its own submit fails.
    f.st()
        .script
        .push_back(err(400, "invalid_request", "bad env name"));
    f.client.submit(&gpu_spec(1)).unwrap_err();
    assert!(f.st().cancelled.is_empty());
    assert_eq!(f.posts().iter().filter(|b| is_setup(b)).count(), 1);
}

#[test]
fn a_failed_setup_job_is_not_shared() {
    let f = Fake::new();
    f.client.submit(&gpu_spec(0)).unwrap();
    f.st().status.insert("j1".into(), "failed".into());
    f.st().posts.clear();
    let job = f.client.submit(&gpu_spec(1)).unwrap();
    let posts = f.posts();
    assert_eq!(posts.iter().filter(|b| is_setup(b)).count(), 1, "a new one");
    assert_eq!(job.setup_job, "j1"); // the fake numbers jobs by posts seen
    assert!(f.st().cancelled.is_empty());
}

#[test]
fn waiting_out_a_concurrency_limit_keeps_the_setup_job() {
    let f = Fake::new();
    {
        let mut s = f.st();
        s.status.insert("j1".into(), "running".into());
        s.script.push_back(Step::Answer(
            201,
            json!({"id": "j1", "status": "queued", "image": "i"}),
            vec![],
        ));
        s.script.push_back(Step::Answer(
            429,
            json!({"error": {"code": "key_limit_reached", "message": "at the limit", "limit": "concurrent_jobs"}}),
            vec![],
        ));
    }
    let results = f
        .client
        .run_many(&[gpu_spec(0)], RunManyOptions::default())
        .unwrap();
    assert!(results[0].ok());
    assert!(f.st().cancelled.is_empty(), "the retry needs its setup job");
    let posts = f.posts();
    assert_eq!(posts.iter().filter(|b| is_setup(b)).count(), 1);
    assert_eq!(posts.last().unwrap()["after"], json!(["j1"]));
}

// -- files to disk --------------------------------------------------------------

fn temp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("pgr-sdk-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn download_artifact_to_streams_to_a_file() {
    let f = Fake::new();
    let data: Vec<u8> = (0..(3 << 20)).map(|i| (i % 251) as u8).collect();
    let id = f
        .client
        .upload_artifact("proj-1", "big.bin", "v1", &data)
        .unwrap();
    let d = temp("dl");
    let out = d.join("big.bin");
    let n = f.client.download_artifact_to(&id, &out).unwrap();
    assert_eq!(n, data.len() as u64);
    assert_eq!(std::fs::read(&out).unwrap(), data);
    // A file that is not there: an error, and nothing left behind.
    let missing = d.join("missing.bin");
    let e = f
        .client
        .download_artifact_to("a-missing", &missing)
        .unwrap_err();
    assert_eq!(e.code, "storage");
    assert!(!missing.exists());
    let left: Vec<_> = std::fs::read_dir(&d).unwrap().collect();
    assert_eq!(left.len(), 1, "no .part file is left");
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(feature = "async")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn async_files_are_hashed_read_and_written_off_the_runtime() {
    use pogoro::{AsyncClient, TransferOptions, Upload};
    let (url, st) = common::start();
    let c = AsyncClient::builder(&url, "k")
        .sleep(|_| {})
        .gpu_enabled(false)
        .build_async()
        .unwrap();
    let d = temp("async");
    let input = d.join("data.bin");
    let data: Vec<u8> = (0..(5 << 20)).map(|i| (i % 253) as u8).collect();
    std::fs::write(&input, &data).unwrap();
    let job = c
        .submit_files(
            &JobSpec::shell("wc -c data.bin"),
            &[Upload::new(&input, "/work/data.bin")],
            &TransferOptions::default(),
        )
        .await
        .unwrap();
    assert!(!job.id.is_empty());
    let (name, up) = {
        let s = st.lock().unwrap();
        let (k, v) = s.uploads.iter().next().unwrap();
        (k.clone(), v.clone())
    };
    assert_eq!(up, data);
    let out = d.join("back.bin");
    let n = c
        .download_artifact_to(&format!("a-{name}"), &out)
        .await
        .unwrap();
    assert_eq!(n, data.len() as u64);
    assert_eq!(std::fs::read(&out).unwrap(), data);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_retried_item_keeps_its_setup_job_and_so_its_body() {
    // The first GPU submit fails past its retries; while the item waits, the
    // setup job finishes and its packages become ready. The retry must still
    // send the same body (with `after`), or the key would be "reused".
    let (url, st) = common::start();
    let s2 = st.clone();
    let client = pogoro::Client::builder(&url, "k")
        .gpu_enabled(false)
        .sleep(move |_| {
            let mut s = s2.lock().unwrap();
            let names: Vec<String> = s
                .posts
                .first()
                .and_then(|p| p["outputs"].as_array().cloned())
                .unwrap_or_default()
                .iter()
                .filter_map(|o| o["artifact"].as_str().map(str::to_string))
                .collect();
            for n in names {
                s.artifacts.insert(n, 206);
            }
        })
        .build()
        .unwrap();
    {
        let mut s = st.lock().unwrap();
        s.script.push_back(Step::Answer(
            201,
            json!({"id": "j1", "status": "queued", "image": "i"}),
            vec![],
        ));
        for _ in 0..4 {
            s.script.push_back(unavailable());
        }
    }
    let results = client
        .run_many(
            &[gpu_spec(0).idempotency_key("item-a")],
            RunManyOptions::default(),
        )
        .unwrap();
    assert!(results[0].ok());
    let s = st.lock().unwrap();
    let gpu: Vec<&Value> = s
        .seen
        .iter()
        .filter(|x| {
            x.method == "POST" && x.path == "/v1/jobs" && x.key.as_deref() == Some("item-a")
        })
        .map(|x| &x.body)
        .collect();
    assert_eq!(gpu.len(), 5);
    assert!(
        gpu.iter().all(|b| **b == *gpu[0]),
        "every try sends the same body"
    );
    assert_eq!(gpu[0]["after"], json!(["j1"]));
    assert!(s.cancelled.is_empty());
}

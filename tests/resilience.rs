//! Waits that outlast passing errors, bounded retry waits, redirects, setup
//! jobs shared (and never cancelled), and files streamed to disk, against
//! the scripted fake coordinator on loopback.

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
fn the_setup_key_comes_from_the_packages_not_the_submit_key() {
    // Every client, item and key with the same packages sends one setup key.
    let long = "k".repeat(128);
    let mut seen = vec![];
    for key in [Some("order-1"), Some(long.as_str()), None] {
        let f = Fake::new();
        let spec = match key {
            Some(k) => gpu_spec(0).idempotency_key(k),
            None => gpu_spec(0),
        };
        f.client.submit(&spec).unwrap();
        let subs = f.submits();
        let setup = subs[0].key.clone().unwrap();
        assert!(setup.starts_with("pgr-setup:"), "{setup}");
        assert_eq!(setup.len(), "pgr-setup:".len() + 64);
        assert!(pogoro::check_idempotency_key(&setup).is_ok());
        if let Some(k) = key {
            assert_eq!(
                subs[1].key.as_deref(),
                Some(k),
                "a 128-character key is sent as it is"
            );
        }
        seen.push(setup);
    }
    // Another item's command does not change the setup job.
    let f = Fake::new();
    f.client
        .run_many(&[gpu_spec(1), gpu_spec(2)], RunManyOptions::default())
        .unwrap();
    seen.extend(f.setup_keys());
    assert!(seen.iter().all(|k| *k == seen[0]), "{seen:?}");
    // Other packages are another setup job.
    let f = Fake::new();
    f.client
        .submit(
            &JobSpec::shell("python v.py")
                .gpu(Gpu::Small)
                .packages(["onnxruntime", "requests"])
                .source("v.py", "import cupy\nimport onnxruntime\n"),
        )
        .unwrap();
    assert_ne!(f.setup_keys()[0], seen[0]);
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
fn a_failed_gpu_submit_leaves_its_setup_job_running() {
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
    assert!(f.st().cancelled.is_empty());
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
    assert_eq!(e.status, 404);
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
fn a_retried_item_finds_its_stored_job_after_the_setup_job_finished() {
    // The first GPU submit is stored but its answers are lost; while the
    // item waits to try again, the setup job finishes and its packages
    // become ready. The retry's body (no `after`) is "reused", so the body
    // that waits on the setup job is sent, which replays the stored job.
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
        s.idem = true;
        s.script.push_back(queued("j1", false));
        s.script.push_back(Step::Lost);
        for _ in 0..3 {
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
    assert_eq!(results[0].job.id, "j2");
    let s = st.lock().unwrap();
    let gpu: Vec<&Value> = s
        .seen
        .iter()
        .filter(|x| {
            x.method == "POST" && x.path == "/v1/jobs" && x.key.as_deref() == Some("item-a")
        })
        .map(|x| &x.body)
        .collect();
    assert_eq!(gpu[0]["after"], json!(["j1"]));
    assert_eq!(gpu.last().unwrap()["after"], json!(["j1"]));
    assert!(gpu.iter().any(|b| b.get("after").is_none()));
    assert!(s.cancelled.is_empty());
}

// -- found by review ------------------------------------------------------------

fn queued(id: &str, replayed: bool) -> Step {
    let h = if replayed {
        vec![("Idempotent-Replayed", "true")]
    } else {
        vec![]
    };
    Step::Answer(201, json!({"id": id, "status": "queued", "image": "i"}), h)
}

#[test]
fn a_replayed_setup_job_that_was_cancelled_is_not_waited_on() {
    // The setup key replays a job someone cancelled: `:2` makes a new one.
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(queued("j9", true));
        s.status.insert("j9".into(), "cancelled".into());
    }
    let job = f.client.submit(&gpu_spec(0).idempotency_key("k")).unwrap();
    let keys: Vec<_> = f.submits().into_iter().map(|s| s.key.unwrap()).collect();
    assert_eq!(keys[1], format!("{}:2", keys[0]));
    assert_eq!(keys[2], "k");
    assert_eq!(job.setup_job, "j2");
    assert_eq!(f.posts().last().unwrap()["after"], json!(["j2"]));
}

#[test]
fn no_gpu_submit_failure_cancels_the_setup_job() {
    // Lost answers (the GPU job may be stored) or a refusal: either way the
    // setup job is left running.
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(queued("j1", false));
        for _ in 0..4 {
            s.script.push_back(unavailable());
        }
    }
    let e = f.client.submit(&gpu_spec(0)).unwrap_err();
    assert_eq!(e.status, 503);
    assert!(f.st().cancelled.is_empty());
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(queued("j1", false));
        s.script
            .push_back(err(402, "payment_required", "add credit"));
    }
    f.client.submit(&gpu_spec(0)).unwrap_err();
    assert!(f.st().cancelled.is_empty());
}

#[test]
fn a_setup_submit_whose_answer_was_lost_is_sent_again_with_its_key() {
    // The setup submit's answer is lost; the retry, same key and body,
    // replays it, and the GPU job waits on it.
    let f = Fake::new();
    {
        let mut s = f.st();
        s.script.push_back(Step::Drop);
        s.script.push_back(queued("j1", true));
        s.status.insert("j1".into(), "running".into());
    }
    let job = f.client.submit(&gpu_spec(0)).unwrap();
    let subs = f.submits();
    assert_eq!(subs[0].key, subs[1].key);
    assert_eq!(subs[0].body, subs[1].body);
    assert_eq!(job.setup_job, "j1");
    assert_eq!(subs[2].body["after"], json!(["j1"]));
    assert!(f.st().cancelled.is_empty());
}

#[test]
fn an_empty_or_garbled_status_answer_is_waited_out() {
    let f = Fake::new();
    {
        let mut s = f.st();
        s.job_gets.push_back(Step::Answer(200, Value::Null, vec![]));
        s.job_gets
            .push_back(Step::Answer(200, json!("garbled"), vec![]));
        s.job_gets
            .push_back(Step::Answer(200, json!({"no": "id"}), vec![]));
    }
    let r = f.client.follow("j1", InvokeOptions::default()).unwrap();
    assert!(r.ok());
    assert!(f.st().cancelled.is_empty());
}

#[test]
fn one_item_failing_does_not_cancel_the_others() {
    // Whichever item gets j1 can no longer read it (403); the other keeps
    // running until it succeeds, and is not cancelled.
    let (url, st) = common::start();
    let s2 = st.clone();
    let naps = Arc::new(Mutex::new(0u32));
    let client = pogoro::Client::builder(&url, "k")
        .gpu_enabled(false)
        .sleep(move |_| {
            let mut n = naps.lock().unwrap();
            *n += 1;
            if *n == 30 {
                s2.lock()
                    .unwrap()
                    .status
                    .insert("j2".into(), "succeeded".into());
            }
            std::thread::sleep(Duration::from_millis(2));
        })
        .build()
        .unwrap();
    {
        let mut s = st.lock().unwrap();
        s.job_errors.insert("j1".into(), 403);
        s.status.insert("j2".into(), "running".into());
    }
    let specs = [JobSpec::shell("echo a"), JobSpec::shell("echo b")];
    let e = client
        .run_many(
            &specs,
            RunManyOptions {
                parallel: 2,
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.status, 403);
    let s = st.lock().unwrap();
    assert!(s.cancelled.is_empty(), "{:?}", s.cancelled);
    assert_eq!(s.status["j2"], "succeeded", "the other item ran to its end");
}

#[test]
fn bounded_output_keeps_only_the_tail_of_a_big_chunk() {
    let f = Fake::new();
    f.st().logs.insert("j1".into(), "head αβγδεζ".into());
    let r = f
        .client
        .follow(
            "j1",
            InvokeOptions {
                max_output_bytes: 5,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(r.output, "εζ");
    assert!(r.truncated);
}

#[test]
fn absurd_timeouts_neither_overflow_nor_panic() {
    let f = Fake::with(|b| {
        b.timeout(Duration::MAX)
            .retry_base(Duration::MAX)
            .retry_max(Duration::MAX)
            .transfer_timeout(Duration::MAX)
    });
    f.st().job_gets.push_back(running("j1"));
    f.st().job_gets.push_back(unavailable());
    let r = f
        .client
        .follow(
            "j1",
            InvokeOptions {
                timeout: Duration::MAX,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(r.ok());
    f.st().job_gets.push_back(running("j1"));
    let job = f
        .client
        .wait_with(
            "j1",
            pogoro::WaitOptions {
                timeout: Duration::MAX,
                poll: Duration::MAX,
                backoff: f64::NAN,
                max_poll: Duration::MAX,
            },
            None,
            &mut |_| {},
        )
        .unwrap();
    assert!(job.succeeded());
    let id = f
        .client
        .upload_artifact("proj-1", "t.bin", "v1", b"tiny")
        .unwrap();
    assert_eq!(f.client.download_artifact(&id).unwrap(), b"tiny");
    let specs = [JobSpec::shell("echo a")];
    let rs = f
        .client
        .run_many(
            &specs,
            RunManyOptions {
                timeout: Duration::MAX,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(rs[0].ok());
}

#[test]
fn downloads_are_checked_against_the_record() {
    let f = Fake::new();
    let id = f
        .client
        .upload_artifact("proj-1", "d.bin", "v1", &[7u8; 4096])
        .unwrap();
    let d = temp("check");
    // Bigger than recorded: stopped, nothing kept.
    f.st().record_size = Some(1000);
    let out = d.join("d.bin");
    let e = f.client.download_artifact_to(&id, &out).unwrap_err();
    assert!(e.message.contains("larger"), "{e}");
    assert!(!out.exists());
    // Smaller than recorded: refused at the end.
    f.st().record_size = Some(5000);
    let e = f.client.download_artifact_to(&id, &out).unwrap_err();
    assert_eq!(e.code, "digest_mismatch");
    assert!(!out.exists());
    // No size and no digest to check with: refused before the download.
    f.st().record_size = None;
    f.st().bare_records = true;
    let e = f.client.download_artifact_to(&id, &out).unwrap_err();
    assert_eq!(e.code, "unverifiable");
    f.st().bare_records = false;
    assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0, "no partial file");
    // A link at the destination is replaced, its target left alone.
    #[cfg(unix)]
    {
        let target = d.join("target.txt");
        std::fs::write(&target, "keep me").unwrap();
        let link = d.join("link.bin");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        f.client.download_artifact_to(&id, &link).unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "keep me");
        assert!(!std::fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(std::fs::read(&link).unwrap(), vec![7u8; 4096]);
    }
    let _ = std::fs::remove_dir_all(&d);
}

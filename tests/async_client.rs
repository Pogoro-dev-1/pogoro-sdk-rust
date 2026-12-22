//! The async client against the fake coordinator on loopback: the same
//! retries, keys, GPU fallback, CUDA checks, setup jobs, batches and logs as
//! the blocking client, since both share one implementation.

#![cfg(feature = "async")]

mod common;

use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use common::{err, start, St, Step};
use futures_core::Stream;
use pogoro::{
    AsyncClient, Gpu, InvokeOptions, JobSpec, KeyLimits, LogChunk, RunManyOptions, GPU_REQUIRED,
};
use serde_json::{json, Value};

fn fake() -> (AsyncClient, Arc<Mutex<St>>) {
    let (url, st) = start();
    let c = AsyncClient::builder(&url, "k")
        .max_retries(3)
        .sleep(|_| {})
        .gpu_enabled(false)
        .build_async()
        .unwrap();
    (c, st)
}

fn posts(st: &Mutex<St>) -> Vec<Value> {
    st.lock().unwrap().posts.clone()
}

fn submit_keys(st: &Mutex<St>) -> Vec<String> {
    st.lock()
        .unwrap()
        .seen
        .iter()
        .filter(|s| s.method == "POST" && s.path == "/v1/jobs")
        .map(|s| s.key.clone().unwrap_or_default())
        .collect()
}

#[tokio::test]
async fn invoke_runs_waits_and_reads_the_output() {
    let (c, _st) = fake();
    let seen = Arc::new(Mutex::new(String::new()));
    let s2 = seen.clone();
    let r = c
        .invoke(
            &JobSpec::shell("echo hi"),
            InvokeOptions {
                on_log: Some(Box::new(move |t| s2.lock().unwrap().push_str(t))),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(r.ok());
    assert_eq!(r.output, "out j1\n");
    assert_eq!(*seen.lock().unwrap(), "out j1\n");
    assert_eq!(c.get("j1").await.unwrap().status, "succeeded");
    assert_eq!(c.output("j1").await.unwrap(), "out j1\n");
}

#[tokio::test]
async fn a_submit_is_retried_with_the_same_key() {
    let (c, st) = fake();
    st.lock().unwrap().script.extend([
        Step::Drop,
        err(503, "unavailable", "x"),
        Step::Answer(
            201,
            json!({"id": "j9", "status": "queued"}),
            vec![("Idempotent-Replayed", "true")],
        ),
    ]);
    let j = c.submit(&JobSpec::shell("echo a")).await.unwrap();
    assert_eq!(j.id, "j9");
    assert!(j.replayed);
    let k = submit_keys(&st);
    assert_eq!(k.len(), 3);
    assert!(k.iter().all(|x| x == &k[0] && x.len() == 32));

    // A key limit is never retried.
    st.lock()
        .unwrap()
        .script
        .push_back(err(429, "key_limit_reached", "limit"));
    let e = c.submit(&JobSpec::shell("echo b")).await.unwrap_err();
    assert_eq!(e.key_limit(), Some(""));
    assert_eq!(submit_keys(&st).len(), 4);
}

#[tokio::test]
async fn a_refused_gpu_falls_back_to_cpus_with_its_own_key() {
    let (c, st) = fake();
    {
        let mut s = st.lock().unwrap();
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
    let spec = JobSpec::shell("python a.py")
        .gpu_enabled(true)
        .source("a.py", "import cupy\n")
        .idempotency_key("job-7");
    let job = c.submit(&spec).await.unwrap();
    assert!(job.fallback.contains("refused"), "{}", job.fallback);
    // CuPy's CUDA 12 build is installed by a setup job (its key from its
    // body), left running when the GPU job is refused; the CPU job has the
    // same key, since a refused submit stores nothing.
    let p = posts(&st);
    assert_eq!(p.len(), 3);
    assert_eq!(p[1]["class"], "gpu.s");
    assert!(p[2].get("class").is_none());
    let keys = submit_keys(&st);
    assert!(keys[0].starts_with("pgr-setup:"), "{keys:?}");
    assert_eq!(keys[1..], ["job-7", "job-7"]);
    assert!(st.lock().unwrap().cancelled.is_empty());

    // A library that needs a real GPU is refused, not run on CPUs.
    let e = c
        .submit(
            &JobSpec::shell("python b.py")
                .emulate_gpu(true)
                .source("b.py", "import pycuda.autoinit\n"),
        )
        .await
        .unwrap_err();
    assert_eq!(e.code, GPU_REQUIRED);
    assert_eq!(posts(&st).len(), 3);
}

#[tokio::test]
async fn a_gpu_job_with_packages_gets_a_setup_job() {
    let (c, st) = fake();
    let spec = JobSpec::shell("python v.py")
        .gpu(Gpu::Small)
        .packages(["onnxruntime"]);
    let job = c.submit(&spec).await.unwrap();
    assert_eq!(job.setup_job, "j1");
    let p = posts(&st);
    assert_eq!(p[1]["after"], json!(["j1"]));
    assert_eq!(p[1]["class"], "gpu.s");
}

#[tokio::test]
async fn run_many_keeps_the_order_and_the_limit_of_jobs_at_once() {
    let (c, st) = fake();
    let specs: Vec<_> = (0..7)
        .map(|i| JobSpec::shell(format!("echo {i}")))
        .collect();
    let done = Arc::new(AtomicUsize::new(0));
    let d2 = done.clone();
    let rs = c
        .run_many(
            &specs,
            RunManyOptions {
                parallel: 3,
                on_done: Some(Box::new(move |_, _| {
                    d2.fetch_add(1, Ordering::SeqCst);
                })),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(rs.len(), 7);
    assert_eq!(done.load(Ordering::SeqCst), 7);
    // Each result is its own spec's job, in the order given.
    let p = posts(&st);
    for (i, r) in rs.iter().enumerate() {
        let n: usize = r.job.id[1..].parse().unwrap();
        assert_eq!(p[n - 1]["command"][2], format!("echo {i}"));
        assert_eq!(r.output, format!("out {}\n", r.job.id));
    }

    // Settled: an error takes its item's place.
    st.lock()
        .unwrap()
        .script
        .push_back(err(400, "invalid_request", "bad"));
    let rs = c
        .run_many_settled(
            &specs[..2],
            RunManyOptions {
                parallel: 1,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(rs[0].as_ref().unwrap_err().code, "invalid_request");
    assert!(rs[1].is_ok());
    let e = c
        .run_many(
            &specs,
            RunManyOptions {
                parallel: 0,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(e.code, "invalid_request");
}

#[tokio::test]
async fn logs_are_a_stream() {
    let (c, st) = fake();
    st.lock().unwrap().logs.insert("j5".into(), "a\nb\n".into());
    let mut logs = c.logs("j5", 0, 100);
    let first = logs.next_chunk().await.unwrap().unwrap();
    assert_eq!(first.text, "a\nb\n");
    assert!(logs.next_chunk().await.is_none());

    // The same through the Stream trait.
    let mut logs = c.part_logs("j5", 0, 0, 100);
    let mut got: Vec<LogChunk> = vec![];
    while let Some(c) = std::future::poll_fn(|cx| Pin::new(&mut logs).poll_next(cx)).await {
        got.push(c.unwrap());
    }
    assert_eq!(got.len(), 1);
    let seen = st.lock().unwrap().seen.clone();
    assert!(seen.iter().any(|s| s.path.contains("part=0")));
}

#[tokio::test]
async fn invoke_json_and_keys() {
    let (c, st) = fake();
    st.lock()
        .unwrap()
        .logs
        .insert("j1".into(), "{\"n\": 42}\n".into());
    let v: Value = c
        .invoke_json(&JobSpec::shell("x"), InvokeOptions::default())
        .await
        .unwrap();
    assert_eq!(v["n"], 42);

    assert_eq!(c.key_usage().await.unwrap()["daily_job_limit"], 5);
    assert_eq!(c.list_keys().await.unwrap()[0]["id"], "k1");
    let k = c
        .create_key(
            "ci",
            None,
            &KeyLimits {
                daily_job_limit: Some(10),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(k["token"], "pgr_secret");
    c.delete_key("k2").await.unwrap();
    let seen = st.lock().unwrap().seen.clone();
    let create = seen
        .iter()
        .find(|s| s.method == "POST" && s.path == "/v1/keys")
        .unwrap();
    assert_eq!(create.body["daily_job_limit"], 10);
    assert_eq!(create.body["scopes"][0], "jobs:read");
    assert!(seen
        .iter()
        .any(|s| s.method == "DELETE" && s.path == "/v1/keys/k2"));
}

#[tokio::test]
async fn run_binary_uploads_and_runs() {
    let (c, st) = fake();
    let dir = std::env::temp_dir().join(format!("pogoro-async-bin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut b = vec![0u8; 128];
    b[..8].copy_from_slice(b"\x7fELF\x02\x01\x01\x00");
    b[16] = 2;
    b[18] = 62;
    let path = dir.join("app");
    std::fs::write(&path, &b).unwrap();
    let job = c
        .run_binary(&path, &["x"], &JobSpec::default())
        .await
        .unwrap();
    assert_eq!(job.id, "j1");
    let s = st.lock().unwrap();
    assert_eq!(s.uploads.values().next().unwrap(), &b);
    assert_eq!(s.posts[0]["arch"], "amd64");
}

#[tokio::test]
async fn an_upload_above_the_threshold_goes_in_parts() {
    let (c, st) = fake();
    {
        let mut s = st.lock().unwrap();
        s.multipart_above = 4;
        s.part_size = 4;
        s.part_failures.insert(1, 1);
    }
    c.upload_artifact("proj-1", "big", "v1", b"hello world")
        .await
        .unwrap();
    let s = st.lock().unwrap();
    assert!(s.uploads.is_empty());
    let acts: Vec<&str> = s
        .multipart
        .iter()
        .map(|b| b["action"].as_str().unwrap())
        .collect();
    assert_eq!(acts, ["start", "parts", "parts", "complete"]);
    assert_eq!(s.part_puts, [1, 1, 2, 3]);
    let joined: Vec<u8> = s.parts.iter().flat_map(|p| p.2.clone()).collect();
    assert_eq!(joined, b"hello world");
    assert_eq!(s.completed.len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn futures_can_be_spawned() {
    let (c, _st) = fake();
    let c2 = c.clone();
    let task = tokio::spawn(async move {
        c2.invoke(&JobSpec::shell("echo hi"), InvokeOptions::default())
            .await
    });
    assert_eq!(task.await.unwrap().unwrap().output, "out j1\n");
    let logs = c.logs("j1", 0, 10);
    let chunks = tokio::spawn(async move {
        let mut logs = logs;
        let mut n = 0;
        while let Some(c) = logs.next_chunk().await {
            c.unwrap();
            n += 1;
        }
        n
    });
    assert_eq!(chunks.await.unwrap(), 1);
}

#[tokio::test]
async fn real_sleeps_without_a_test_sleeper() {
    // No sleeper: tokio's timer waits out the retry.
    let (url, st) = start();
    let c = AsyncClient::builder(&url, "k")
        .retry_base(std::time::Duration::from_millis(5))
        .gpu_enabled(false)
        .build_async()
        .unwrap();
    st.lock()
        .unwrap()
        .script
        .push_back(err(502, "bad_gateway", "x"));
    let t = std::time::Instant::now();
    c.submit(&JobSpec::shell("echo")).await.unwrap();
    assert!(t.elapsed() >= std::time::Duration::from_millis(2));
    assert_eq!(submit_keys(&st).len(), 2);
}

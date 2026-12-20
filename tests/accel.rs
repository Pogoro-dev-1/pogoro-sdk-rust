//! The CUDA fallback, gpu_enabled / emulate_gpu, run_many and API key limits.
//! Loopback only.

#![cfg(feature = "blocking")]

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

use pogoro::{accel_shim, runtime, Client, Gpu, JobSpec, KeyLimits, RunManyOptions, ACCEL_DIR};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const PREFIX: &str = "{ mkdir -p /tmp/pgr-accel && printf '%s' \"$PGR_ACCEL_SHIM\" | base64 -d | gunzip > /tmp/pgr-accel/sitecustomize.py && export PYTHONPATH=\"/tmp/pgr-accel${PYTHONPATH:+:$PYTHONPATH}\"; } || echo 'pogoro: the CUDA fallback could not be installed' >&2; unset PGR_ACCEL_SHIM; ";

fn pin() -> Value {
    serde_json::from_str(include_str!("shared/accel_shim.json")).unwrap()
}

// -- the shim ---------------------------------------------------------------

#[test]
fn shim_is_pinned_to_the_python_sdk() {
    let msg = "the CUDA fallback changed: copy tests/shared/accel_shim.b64 and accel_shim.json \
               from pogoro-sdk-python (after running its scripts/accel-shim.py) into both src/ \
               and tests/shared/ here";
    let sha: String = Sha256::digest(accel_shim().as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(pin()["b64_sha256"].as_str(), Some(sha.as_str()), "{msg}");
    assert_eq!(
        include_str!("shared/accel_shim.b64").trim(),
        accel_shim(),
        "{msg}"
    );
    let embedded: Value = serde_json::from_str(include_str!("../src/accel_shim.json")).unwrap();
    assert_eq!(embedded, pin(), "{msg}");
}

// -- the job ----------------------------------------------------------------

#[test]
fn cpu_fallback_job() {
    let (image, argv, f) = JobSpec::shell("python train.py")
        .emulate_gpu(true)
        .cpu(4)
        .ram_mb(8192)
        .build()
        .unwrap();
    assert_eq!(image, runtime("pytorch-cpu").unwrap().image);
    assert_eq!(argv[..2], ["sh", "-c"]);
    assert_eq!(argv[2], format!("{PREFIX}python train.py"));
    assert_eq!(f["env"]["PGR_ACCEL"], "auto");
    assert_eq!(f["env"]["PGR_ACCEL_SHIM"], accel_shim());
    assert!(!f.contains_key("class"));
    assert!(
        !f.contains_key("network"),
        "no install: the job keeps no network"
    );
}

#[test]
fn fallback_keeps_user_env_argv_and_packages() {
    let (_, argv, f) = JobSpec::new(["python", "it's.py"])
        .emulate_gpu(true)
        .packages(["opencv-python-headless"])
        .env("A", "1")
        .build()
        .unwrap();
    assert_eq!(f["env"]["A"], "1");
    assert_eq!(f["network"], "egress-allowlist");
    let line = &argv[2];
    assert!(line.find("PGR_ACCEL_SHIM").unwrap() < line.find("pip install").unwrap());
    assert!(line.ends_with("&& exec 'python' 'it'\"'\"'s.py'"), "{line}");
}

#[test]
fn fallback_maps_gpu_runtimes_and_refuses_gpu() {
    let cpu = |s: JobSpec| s.emulate_gpu(true).build();
    assert_eq!(
        cpu(JobSpec::shell("x").runtime("pytorch")).unwrap().0,
        runtime("pytorch-cpu").unwrap().image
    );
    assert_eq!(
        cpu(JobSpec::shell("x").image("me/img:1")).unwrap().0,
        "me/img:1"
    );
    for s in [
        JobSpec::shell("x").gpu(Gpu::Small),
        JobSpec::shell("x").runtime("cuda"),
        JobSpec::shell("x").job_class("gpu.m"),
    ] {
        assert_eq!(cpu(s.clone()).unwrap_err().code, "invalid_request", "{s:?}");
    }
    // Only the client resolves gpu_enabled without a GPU named.
    let e = JobSpec::shell("x").gpu_enabled(true).build().unwrap_err();
    assert_eq!(e.code, "invalid_request");
}

#[test]
fn gpu_enabled_with_a_gpu_named_is_a_gpu_job() {
    let (_, _, f) = JobSpec::shell("x")
        .gpu_enabled(true)
        .gpu(Gpu::Large)
        .build()
        .unwrap();
    assert_eq!(f["class"], "gpu.l");
    assert!(f.get("env").is_none());
}

#[test]
fn prefix_installs_the_shim_in_a_real_shell() {
    // The job's shell writes the shim and puts it first on PYTHONPATH; any
    // Python the command starts then loads it.
    let (_, argv, f) = JobSpec::new([
        "python3",
        "-c",
        "import sys, os; m = sys.modules.get('sitecustomize'); \
         print(getattr(m, 'SHIM_VERSION', None), 'PGR_ACCEL_SHIM' in os.environ)",
    ])
    .image("local")
    .emulate_gpu(true)
    .build()
    .unwrap();
    let tmp = std::env::temp_dir().join(format!("pgr-accel-test-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let line = argv[2].replace(ACCEL_DIR, &format!("{}/pgr-accel", tmp.display()));
    let env = f["env"].as_object().unwrap();
    let out = std::process::Command::new("sh")
        .args(["-c", &line])
        .envs(env.iter().map(|(k, v)| (k, v.as_str().unwrap())))
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        format!("{} False", pin()["version"]),
        "{stderr}"
    );
}

// -- the client ---------------------------------------------------------------

type Refuse = Box<dyn Fn(&Value) -> Option<(u16, Value)> + Send>;

#[derive(Default)]
struct St {
    posts: Vec<Value>,
    patches: Vec<(String, Value)>,
    deletes: Vec<String>,
    cancelled: HashSet<String>,
    polls: HashMap<String, i64>,
    gpu: bool,
    cost: Option<i64>,
    refuse: Option<Refuse>,
}

/// A coordinator where each job succeeds at its second read, printing
/// "out <id>", and `refuse` can turn a submit down.
fn fake() -> (Client, Arc<Mutex<St>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st = Arc::new(Mutex::new(St::default()));
    let s2 = st.clone();
    thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(stream) = conn else { continue };
            let st = s2.clone();
            thread::spawn(move || serve(stream, &st));
        }
    });
    let c = Client::builder(format!("http://{addr}"), "k")
        .max_retries(2)
        .sleep(|_| {})
        .gpu_enabled(false)
        .build()
        .unwrap();
    (c, st)
}

fn serve(mut stream: std::net::TcpStream, st: &Mutex<St>) {
    let mut r = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    if r.read_line(&mut line).is_err() {
        return;
    }
    let mut parts = line.split_whitespace();
    let (method, path) = (
        parts.next().unwrap_or("").to_string(),
        parts.next().unwrap_or("").to_string(),
    );
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        r.read_line(&mut h).unwrap();
        if h.trim().is_empty() {
            break;
        }
        if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
            len = v.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; len];
    r.read_exact(&mut body).unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let seg = |n: usize| path.split('/').nth(n).unwrap_or("").to_string();
    let (code, out) = {
        let mut s = st.lock().unwrap();
        match method.as_str() {
            "PATCH" => {
                s.patches.push((path.clone(), body.clone()));
                let mut v = body.as_object().cloned().unwrap();
                v.insert("id".into(), json!("k1"));
                (200, Value::Object(v))
            }
            "DELETE" => {
                s.deletes.push(path.clone());
                (204, Value::Null)
            }
            "POST" if path.ends_with("/cancel") => {
                s.cancelled.insert(seg(3));
                (202, json!({}))
            }
            "POST" => {
                s.posts.push(body.clone());
                match s.refuse.as_ref().and_then(|f| f(&body)) {
                    Some((code, err)) => (code, json!({ "error": err })),
                    None => (
                        201,
                        json!({"id": format!("j{}", s.posts.len()), "status": "queued", "image": body["image"]}),
                    ),
                }
            }
            _ if path == "/v1/whoami" => (
                200,
                json!({"kind": "api_key", "key": {"id": "k1", "daily_job_limit": 50, "usage": {"jobs_today": 3}}}),
            ),
            _ if path == "/v1/keys" => (200, json!({"keys": [{"id": "k1", "name": "ci"}]})),
            _ if path == "/v1/job-size" => {
                let mut v = json!({"max_cpu": 16, "min_ram_mb": 128, "max_ram_mb": 65536, "ram_step_mb": 64,
                    "cpu_price_per_hour_micros": 20000, "ram_price_per_gb_hour_micros": 5000,
                    "tick_seconds": 30, "currency": "USD"});
                if s.gpu {
                    v["gpu_classes"] = json!([{"name": "gpu.s", "price_per_tick_micros": 1667,
                        "min_gpu_count": 1, "min_vram_mb": 8192}]);
                }
                (200, v)
            }
            _ if path.starts_with("/v1/jobs/") && path.contains("/logs") => {
                let after: i64 = path
                    .split("after_seq=")
                    .nth(1)
                    .unwrap()
                    .split('&')
                    .next()
                    .unwrap()
                    .parse()
                    .unwrap();
                let chunks = if after < 1 {
                    json!([{"seq": 1, "text": format!("out {}\n", seg(3))}])
                } else {
                    json!([])
                };
                (
                    200,
                    json!({"chunks": chunks, "next_seq": 1, "status": "running"}),
                )
            }
            _ if path.starts_with("/v1/jobs/") => {
                let id = seg(3);
                if s.cancelled.contains(&id) {
                    (200, json!({"id": id, "status": "cancelled", "image": "i"}))
                } else {
                    let n = s.polls.entry(id.clone()).or_insert(0);
                    *n += 1;
                    let done = *n >= 2;
                    (
                        200,
                        json!({"id": id, "status": if done {"succeeded"} else {"running"}, "image": "i",
                            "exit_code": if done {json!(0)} else {Value::Null},
                            "running_cost_micros": s.cost.unwrap_or(1000)}),
                    )
                }
            }
            _ => (
                404,
                json!({"error": {"code": "not_found", "message": "no"}}),
            ),
        }
    };
    let raw = if out.is_null() {
        String::new()
    } else {
        out.to_string()
    };
    let _ = write!(
        stream,
        "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{raw}",
        raw.len()
    );
}

fn posts(st: &Arc<Mutex<St>>) -> Vec<Value> {
    st.lock().unwrap().posts.clone()
}

fn cmd(body: &Value) -> &str {
    body["command"][2].as_str().unwrap_or("")
}

#[test]
fn auto_without_gpu_prices_runs_the_fallback() {
    let (c, st) = fake();
    let job = c
        .submit(&JobSpec::shell("python score.py").gpu_enabled(true))
        .unwrap();
    let p = posts(&st);
    assert_eq!(p.len(), 1);
    assert_eq!(
        (&p[0]["cpu"], &p[0]["ram_mb"], p[0]["image"].as_str()),
        (
            &json!(4),
            &json!(8192),
            Some(runtime("pytorch-cpu").unwrap().image)
        )
    );
    assert!(p[0]["env"]["PGR_ACCEL_SHIM"].is_string());
    assert!(job.fallback.contains("no GPU price"), "{}", job.fallback);
}

#[test]
fn auto_with_packages_runs_the_fallback() {
    let (c, st) = fake();
    st.lock().unwrap().gpu = true;
    let job = c
        .submit(
            &JobSpec::shell("python score.py")
                .gpu_enabled(true)
                .packages(["opencv-python-headless"])
                .cpu(8)
                .ram_mb(16384),
        )
        .unwrap();
    let p = posts(&st);
    assert_eq!(p.len(), 1);
    assert_eq!((&p[0]["cpu"], &p[0]["ram_mb"]), (&json!(8), &json!(16384)));
    assert!(!job.fallback.is_empty());
}

#[test]
fn auto_takes_the_gpu_and_falls_back_when_refused() {
    let (c, st) = fake();
    st.lock().unwrap().gpu = true;
    let spec = JobSpec::shell("python train.py").gpu_enabled(true);
    let job = c.submit(&spec).unwrap();
    assert_eq!(posts(&st)[0]["class"], "gpu.s");
    assert_eq!(job.fallback, "");
    {
        let mut s = st.lock().unwrap();
        s.posts.clear();
        s.refuse = Some(Box::new(|b| {
            b.get("class").map(|_| {
                (
                    403,
                    json!({"code": "identity_required", "message": "GPU classes requires a verified account."}),
                )
            })
        }));
    }
    let job = c.submit(&spec).unwrap();
    let p = posts(&st);
    assert_eq!(p.len(), 2);
    assert_eq!(p[0]["class"], "gpu.s");
    assert!(p[1].get("class").is_none());
    assert_eq!(p[1]["env"]["PGR_ACCEL"], "auto");
    assert!(job.fallback.contains("refused"), "{}", job.fallback);
}

#[test]
fn gpu_enabled_switch() {
    let (c, st) = fake();
    assert!(!c.gpu_enabled());
    c.submit(&JobSpec::shell("python a.py")).unwrap();
    assert!(
        posts(&st).last().unwrap().get("env").is_none(),
        "off: a plain job"
    );
    let on = Client::builder(c.base_url(), "k")
        .sleep(|_| {})
        .gpu_enabled(true)
        .build()
        .unwrap();
    assert!(on.gpu_enabled());
    on.submit(&JobSpec::shell("python a.py")).unwrap();
    assert!(posts(&st).last().unwrap()["env"]["PGR_ACCEL_SHIM"].is_string());
    on.submit(&JobSpec::shell("python a.py").gpu_enabled(false))
        .unwrap();
    assert!(posts(&st).last().unwrap().get("env").is_none());
    // The client's setting also applies to plan.
    let src = "import torch\nx = torch.zeros(1).cuda()\n";
    let plan = on
        .plan(&JobSpec::shell("python t.py").auto().source("t.py", src))
        .unwrap();
    assert!(plan.reasons.iter().any(|r| r == "cuda_fallback"));
    // PGR_GPU_ENABLED is the default when the builder leaves it unset. The
    // other tests here set it on their clients, so this does not reach them.
    std::env::set_var("PGR_GPU_ENABLED", "yes");
    let from_env = Client::builder(c.base_url(), "k").build().unwrap();
    std::env::remove_var("PGR_GPU_ENABLED");
    assert!(from_env.gpu_enabled());
    let e = c
        .submit(&JobSpec::shell("x").emulate_gpu(true).gpu(Gpu::Small))
        .unwrap_err();
    assert_eq!(e.code, "invalid_request");
    let n = posts(&st).len();
    assert_eq!(n, 3, "an invalid spec sends nothing");
}

#[test]
fn other_refusals_are_returned() {
    let (c, st) = fake();
    {
        let mut s = st.lock().unwrap();
        s.gpu = true;
        s.refuse = Some(Box::new(|_| {
            Some((
                400,
                json!({"code": "invalid", "message": "timeout_s is too big"}),
            ))
        }));
    }
    let e = c
        .submit(&JobSpec::shell("x").gpu_enabled(true))
        .unwrap_err();
    assert_eq!(e.code, "invalid");
    assert_eq!(posts(&st).len(), 1);
}

#[test]
fn auto_size_falls_back_for_cuda_code() {
    let (c, st) = fake();
    let src = "import torch\nx = torch.zeros(1).cuda()\n";
    let spec = JobSpec::shell("python t.py").auto().source("t.py", src);
    let job = c
        .submit_with(&spec.clone().gpu_enabled(true), Some(Box::new(|_| true)))
        .unwrap();
    assert_eq!(job.fallback, "");
    let p = posts(&st);
    assert_eq!(p.len(), 1);
    assert_eq!(p[0]["image"], runtime("pytorch-cpu").unwrap().image);
    assert_eq!((&p[0]["cpu"], &p[0]["ram_mb"]), (&json!(4), &json!(8192)));
    assert!(p[0]["env"]["PGR_ACCEL_SHIM"].is_string());
    let plan = c.plan(&spec.emulate_gpu(true)).unwrap();
    assert!(plan.reasons.iter().any(|r| r == "cuda_fallback"));
    assert!(!plan.problems.iter().any(|p| p == "gpu_unpriced"));
    assert!(plan.describe().contains("CUDA fallback"));
}

#[test]
fn key_limit_is_typed_and_not_retried() {
    let (c, st) = fake();
    st.lock().unwrap().refuse = Some(Box::new(|_| {
        Some((
            429,
            json!({"code": "key_limit_reached", "limit": "monthly_spend",
                "message": "this key reached its monthly spend limit"}),
        ))
    }));
    let e = c.submit(&JobSpec::shell("x")).unwrap_err();
    assert_eq!(e.key_limit(), Some("monthly_spend"));
    assert_eq!(posts(&st).len(), 1);

    st.lock().unwrap().posts.clear();
    st.lock().unwrap().refuse = Some(Box::new(|_| {
        Some((
            429,
            json!({"code": "quota_exceeded", "message": "out of credit"}),
        ))
    }));
    let e = c.submit(&JobSpec::shell("x")).unwrap_err();
    assert_eq!((e.code.as_str(), e.key_limit()), ("quota_exceeded", None));
    assert_eq!(posts(&st).len(), 1);

    // Load is still retried.
    st.lock().unwrap().posts.clear();
    st.lock().unwrap().refuse = Some(Box::new(|_| {
        Some((429, json!({"code": "rate_limited", "message": "slow down"})))
    }));
    c.submit(&JobSpec::shell("x")).unwrap_err();
    assert_eq!(posts(&st).len(), 3);
}

#[test]
fn keys() {
    let (c, st) = fake();
    assert_eq!(c.key_usage().unwrap()["usage"]["jobs_today"], 3);
    assert_eq!(c.list_keys().unwrap()[0]["name"], "ci");
    c.create_key(
        "ci",
        None,
        &KeyLimits {
            monthly_spend_limit_usd: Some(12.5),
            concurrent_job_limit: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        posts(&st).last().unwrap(),
        &json!({"name": "ci", "scopes": ["jobs:read", "jobs:write", "artifacts", "secrets"],
                "monthly_spend_limit_micros": 12_500_000, "concurrent_job_limit": 2})
    );
    c.update_key(
        "k1",
        None,
        &KeyLimits {
            daily_job_limit: Some(0),
            expires_at: Some(String::new()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        st.lock().unwrap().patches,
        [(
            "/v1/keys/k1".to_string(),
            json!({"daily_job_limit": 0, "expires_at": ""})
        )]
    );
    c.delete_key("k1").unwrap();
    assert_eq!(st.lock().unwrap().deletes, ["/v1/keys/k1"]);
}

#[test]
fn run_many_runs_all_in_order() {
    let (c, st) = fake();
    let seen = Mutex::new(Vec::new());
    let specs = [
        JobSpec::shell("a"),
        JobSpec::shell("b").env("X", "1"),
        JobSpec::shell("c"),
    ];
    let rs = c
        .run_many(
            &specs,
            RunManyOptions {
                parallel: 2,
                on_done: Some(Box::new(|i, _| seen.lock().unwrap().push(i))),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(rs.iter().all(|r| r.job.status == "succeeded"));
    let mut seen = seen.into_inner().unwrap();
    seen.sort();
    assert_eq!(seen, [0, 1, 2]);
    let p = posts(&st);
    let mut cmds: Vec<_> = p.iter().map(cmd).collect();
    cmds.sort();
    assert_eq!(cmds, ["a", "b", "c"]);
    let envs: Vec<_> = p
        .iter()
        .filter(|b| cmd(b) == "b")
        .map(|b| b["env"].clone())
        .collect();
    assert_eq!(envs, [json!({"X": "1"})]);
    // In the order given: each result is its own spec's job.
    for (r, want) in rs.iter().zip(["a", "b", "c"]) {
        assert!(r.output.starts_with("out j"), "{}", r.output);
        let n: usize = r.job.id[1..].parse().unwrap();
        assert_eq!(cmd(&p[n - 1]), want);
    }
}

#[test]
fn run_many_waits_out_the_key_concurrency_limit() {
    let (c, st) = fake();
    let hits = Arc::new(Mutex::new(0));
    let h2 = hits.clone();
    st.lock().unwrap().refuse = Some(Box::new(move |b| {
        let mut n = h2.lock().unwrap();
        if cmd(b) == "b" && *n < 2 {
            *n += 1;
            return Some((
                429,
                json!({"code": "key_limit_reached", "limit": "concurrent_jobs", "message": "2 at once"}),
            ));
        }
        None
    }));
    let rs = c
        .run_many(
            &[JobSpec::shell("a"), JobSpec::shell("b")],
            RunManyOptions {
                parallel: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(rs.len(), 2);
    assert_eq!(*hits.lock().unwrap(), 2);
}

#[test]
fn run_many_budget_stops_the_rest() {
    let (c, st) = fake();
    st.lock().unwrap().cost = Some(600_000);
    let specs: Vec<_> = ["a", "b", "c", "d"].map(JobSpec::shell).into();
    let e = c
        .run_many(
            &specs,
            RunManyOptions {
                parallel: 1,
                max_cost_usd: Some(1.0),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "budget_exceeded");
    assert!(posts(&st).len() <= 3);
}

#[test]
fn run_many_errors() {
    let (c, st) = fake();
    st.lock().unwrap().refuse = Some(Box::new(|b| {
        (cmd(b) == "b").then(|| (400, json!({"code": "invalid", "message": "bad"})))
    }));
    let specs = [JobSpec::shell("a"), JobSpec::shell("b")];
    let rs = c
        .run_many_settled(&specs, RunManyOptions::default())
        .unwrap();
    assert_eq!(rs[0].as_ref().unwrap().job.status, "succeeded");
    assert_eq!(rs[1].as_ref().unwrap_err().code, "invalid");
    assert_eq!(
        c.run_many(&specs, RunManyOptions::default())
            .unwrap_err()
            .code,
        "invalid"
    );
}

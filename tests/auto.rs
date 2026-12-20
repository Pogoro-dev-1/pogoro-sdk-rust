//! Auto job size: the shared rule cases, the price, and how submit applies a pick.

#![cfg(feature = "blocking")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

use pogoro::auto::{estimate, infer, Facts, GpuClass, JobSizeInfo};
use pogoro::{AutoPlan, Client, Gpu, InvokeOptions, JobSpec, RUNTIMES};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct Want {
    runtime: String,
    #[serde(default)]
    gpu_class: String,
    #[serde(default)]
    cpu: i64,
    #[serde(default)]
    ram_mb: i64,
    reasons: Vec<String>,
    problems: Vec<String>,
    #[serde(default)]
    install: Vec<String>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    facts: Facts,
    bounds: JobSizeInfo,
    gpu_classes: Vec<GpuClass>,
    want: Want,
}

#[test]
fn shared_cases_match_the_other_implementations() {
    let file: Value = serde_json::from_str(include_str!("shared/auto_cases.json")).unwrap();
    let cases: Vec<Case> = serde_json::from_value(file["cases"].clone()).unwrap();
    assert!(cases.len() > 30);
    for c in cases {
        let got = infer(&c.facts, &c.bounds, &c.gpu_classes);
        let w = c.want;
        assert_eq!(
            (
                got.runtime,
                got.job_class,
                got.cpu,
                got.ram_mb,
                got.reasons,
                got.problems,
                got.install
            ),
            (
                w.runtime,
                w.gpu_class,
                w.cpu,
                w.ram_mb,
                w.reasons,
                w.problems,
                w.install
            ),
            "{}",
            c.name
        );
    }
}

#[test]
fn price_matches_the_desktop_app() {
    let file: Value = serde_json::from_str(include_str!("shared/price_cases.json")).unwrap();
    for c in file["cases"].as_array().unwrap() {
        let info: JobSizeInfo = serde_json::from_value(c["bounds"].clone()).unwrap();
        let e = estimate(
            &info,
            c["cpu"].as_i64().unwrap(),
            c["ram_mb"].as_i64().unwrap(),
            "",
            c["timeout_s"].as_i64().unwrap(),
        )
        .unwrap();
        let w = &c["want"];
        assert_eq!(
            (e.tick_micros, e.max_micros, e.hourly_micros),
            (
                w["tick_micros"].as_i64().unwrap(),
                w["max_micros"].as_i64().unwrap(),
                w["hourly_micros"].as_i64().unwrap()
            ),
            "{}",
            c["name"]
        );
    }
    let info = job_size(true);
    let g = estimate(&info, 0, 0, "gpu.s", 120).unwrap();
    assert_eq!(
        (g.tick_micros, g.max_micros, g.hourly_micros),
        (1667, 4 * 1667, 1667 * 120)
    );
    assert!(estimate(&info, 0, 0, "gpu.l", 120).is_none());
}

fn job_size(gpu: bool) -> JobSizeInfo {
    let mut v = json!({"max_cpu": 16, "min_ram_mb": 128, "max_ram_mb": 65536, "ram_step_mb": 64, "max_parts": 8,
        "cpu_price_per_hour_micros": 20000, "ram_price_per_gb_hour_micros": 5000, "tick_seconds": 30, "currency": "USD"});
    if gpu {
        v["gpu_classes"] = json!([{"name": "gpu.s", "price_per_tick_micros": 1667, "min_gpu_count": 1, "min_vram_mb": 8192}]);
    }
    serde_json::from_value(v).unwrap()
}

#[derive(Default)]
struct St {
    posts: Vec<Value>,
    size_reads: usize,
}

fn fake(gpu: bool) -> (Client, Arc<Mutex<St>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st = Arc::new(Mutex::new(St::default()));
    let s2 = st.clone();
    thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut stream) = conn else { continue };
            let mut r = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            if r.read_line(&mut line).is_err() {
                continue;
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
            let (code, out) = {
                let mut s = s2.lock().unwrap();
                if method == "GET" && path == "/v1/job-size" {
                    s.size_reads += 1;
                    let mut v = json!({"max_cpu": 16, "min_ram_mb": 128, "max_ram_mb": 65536, "ram_step_mb": 64, "max_parts": 8,
                        "cpu_price_per_hour_micros": 20000, "ram_price_per_gb_hour_micros": 5000, "tick_seconds": 30, "currency": "USD"});
                    if gpu {
                        v["gpu_classes"] = json!([{"name": "gpu.s", "price_per_tick_micros": 1667, "min_gpu_count": 1, "min_vram_mb": 8192}]);
                    }
                    (200, v)
                } else if method == "POST" && path == "/v1/jobs" {
                    s.posts.push(body.clone());
                    (
                        201,
                        json!({"id": "j1", "status": "queued", "image": body["image"]}),
                    )
                } else {
                    (
                        404,
                        json!({"error": {"code": "not_found", "message": "no"}}),
                    )
                }
            };
            let raw = out.to_string();
            let _ = write!(stream, "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{raw}", raw.len());
        }
    });
    let c = Client::builder(format!("http://{addr}"), "k")
        .max_retries(0)
        .build()
        .unwrap();
    (c, st)
}

fn last(st: &Arc<Mutex<St>>) -> Value {
    st.lock().unwrap().posts.last().cloned().unwrap()
}

#[test]
fn without_auto_nothing_changes() {
    let (c, st) = fake(true);
    c.submit(&JobSpec::shell("python -c 'import torch'"))
        .unwrap();
    let ubuntu = RUNTIMES.iter().find(|r| r.id == "ubuntu").unwrap().image;
    assert_eq!(
        last(&st),
        json!({"image": ubuntu, "command": ["sh", "-c", "python -c 'import torch'"]})
    );
    assert_eq!(st.lock().unwrap().size_reads, 0);
}

#[test]
fn auto_is_priced_before_it_is_sent_and_declining_sends_nothing() {
    let (c, st) = fake(false);
    let seen: Mutex<Vec<AutoPlan>> = Mutex::new(vec![]);
    let spec = JobSpec::shell("python fit.py")
        .auto()
        .source("fit.py", "import pandas\n")
        .timeout_s(600);
    c.submit_with(
        &spec,
        Some(Box::new(|p: &AutoPlan| {
            seen.lock().unwrap().push(p.clone());
            true
        })),
    )
    .unwrap();
    let plan = seen.lock().unwrap()[0].clone();
    assert_eq!(
        (plan.runtime.as_str(), plan.cpu, plan.ram_mb),
        ("datascience", 2, 4096)
    );
    assert_eq!(
        plan.estimate.as_ref().unwrap().max_micros,
        estimate(&job_size(false), 2, 4096, "", 600)
            .unwrap()
            .max_micros
    );
    let body = last(&st);
    assert_eq!(
        (
            body["cpu"].clone(),
            body["ram_mb"].clone(),
            body["network"].clone()
        ),
        (json!(2), json!(4096), json!("egress-allowlist"))
    );
    assert_eq!(Value::Object(plan.body.clone()), body);
    assert!(plan
        .describe()
        .starts_with("pogoro auto: 2 CPUs, 4 GiB memory, python:3.13-slim; about $"));

    let n = st.lock().unwrap().posts.len();
    let err = c
        .submit_with(
            &JobSpec::shell("echo").auto(),
            Some(Box::new(|_: &AutoPlan| false)),
        )
        .unwrap_err();
    assert_eq!(err.code, "estimate_declined");
    assert_eq!(st.lock().unwrap().posts.len(), n);
}

#[test]
fn cuda_code_gets_a_priced_gpu_or_stays_on_cpus() {
    let cuda = "python -c 'import torch; torch.zeros(1).cuda()'";
    let (c, st) = fake(false);
    let plan = c.plan(&JobSpec::shell(cuda).auto()).unwrap();
    assert_eq!(plan.problems, vec!["gpu_unpriced"]);
    assert!(plan.body.get("class").is_none());
    assert_eq!(st.lock().unwrap().posts.len(), 0);

    let (c, st) = fake(true);
    let seen = Mutex::new(None);
    c.invoke(
        &JobSpec::shell(cuda).auto().timeout_s(120),
        InvokeOptions {
            on_estimate: Some(Box::new(|p: &AutoPlan| {
                *seen.lock().unwrap() = Some(p.clone());
                true
            })),
            timeout: std::time::Duration::ZERO,
            ..Default::default()
        },
    )
    .ok(); // the fake never runs the job
    let pytorch = RUNTIMES.iter().find(|r| r.id == "pytorch").unwrap().image;
    let body = last(&st);
    assert_eq!(
        (
            body["image"].as_str().unwrap(),
            body["class"].as_str().unwrap()
        ),
        (pytorch, "gpu.s")
    );
    assert!(body.get("cpu").is_none());
    assert_eq!(
        seen.lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .estimate
            .as_ref()
            .unwrap()
            .max_micros,
        4 * 1667
    );

    let plan = c
        .plan(
            &JobSpec::shell("python k.py")
                .auto()
                .packages(["cupy-cuda12x"]),
        )
        .unwrap();
    assert_eq!(plan.problems, vec!["gpu_needs_network"]);
}

#[test]
fn explicit_settings_win() {
    let (c, _st) = fake(true);
    let cuda = "python -c 'import torch; torch.zeros(1).cuda()'";
    let p = c.plan(&JobSpec::shell(cuda).auto().cpu(2)).unwrap();
    assert_eq!(
        (p.body["cpu"].clone(), p.body["ram_mb"].clone()),
        (json!(2), json!(8192))
    );
    assert!(p.body.get("class").is_none() && p.problems.is_empty());
    let p = c
        .plan(
            &JobSpec::shell("python -c 'import pandas'")
                .auto()
                .image("me/tool:1"),
        )
        .unwrap();
    assert_eq!(p.body["image"], "me/tool:1");
    let p = c
        .plan(&JobSpec::shell("echo").auto().job_class("cpu.m"))
        .unwrap();
    assert_eq!(p.body["class"], "cpu.m");
    assert!(p.estimate.is_none() && p.describe().contains("publishes no price"));
    let p = c
        .plan(
            &JobSpec::shell("python t.py")
                .auto()
                .gpu(Gpu::Small)
                .timeout_s(60),
        )
        .unwrap();
    assert_eq!(p.estimate.unwrap().max_micros, 2 * 1667);
    let p = c
        .plan(
            &JobSpec::shell("python -c 'import numpy'")
                .auto()
                .data_bytes(3 << 30),
        )
        .unwrap();
    assert_eq!((p.cpu, p.ram_mb), (2, 1024 + 6144));
}

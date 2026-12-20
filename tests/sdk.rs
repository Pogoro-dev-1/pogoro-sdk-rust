//! Sign-in lookup, URL checks, invoke, cost limits and cancels. Loopback only.

#![cfg(feature = "blocking")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use pogoro::{check_server_url, format_usd, resolve_login, Client, InvokeOptions, Job, JobSpec};
use serde_json::{json, Value};

#[derive(Default)]
struct St {
    posts: Vec<(String, Value)>,
    reads: i64,
}

/// A coordinator whose job j1 either finishes at once with fixed output, or runs
/// forever getting 400,000 micros more expensive at each read.
fn fake(run_forever: bool, cancel_409: bool, logs_fail: bool) -> (Client, Arc<Mutex<St>>) {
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
                if method == "POST" {
                    s.posts.push((path.clone(), body.clone()));
                }
                if method == "POST" && path == "/v1/jobs" {
                    (
                        201,
                        json!({"id": "j1", "status": "queued", "image": body["image"], "class": "cpu.m"}),
                    )
                } else if method == "POST" && path.ends_with("/cancel") {
                    if cancel_409 {
                        (
                            409,
                            json!({"error": {"code": "conflict", "message": "done"}}),
                        )
                    } else {
                        (200, json!({}))
                    }
                } else if path == "/v1/jobs/j1" {
                    s.reads += 1;
                    if run_forever {
                        (
                            200,
                            json!({"id": "j1", "status": "running", "running_cost_micros": 400_000 * s.reads}),
                        )
                    } else {
                        (
                            200,
                            json!({"id": "j1", "status": "failed", "exit_code": 2, "estimated_cost_micros": 90_000, "running_cost_micros": 1234}),
                        )
                    }
                } else if path.starts_with("/v1/jobs/j1/logs") {
                    if logs_fail {
                        (500, json!({"error": {"code": "internal", "message": "x"}}))
                    } else {
                        let after: i64 = path
                            .split("after_seq=")
                            .nth(1)
                            .unwrap()
                            .split('&')
                            .next()
                            .unwrap()
                            .parse()
                            .unwrap();
                        let (seq, text) = if run_forever {
                            (s.reads, format!("line{}\n", s.reads))
                        } else {
                            (1, "boom\n".into())
                        };
                        let chunks = if seq > after {
                            json!([{"seq": seq, "text": text}])
                        } else {
                            json!([])
                        };
                        (200, json!({"chunks": chunks, "next_seq": seq.max(after)}))
                    }
                } else if path.starts_with("/v1/jobs?") {
                    (
                        200,
                        json!({"jobs": [
                        {"id": "a", "status": "succeeded", "estimated_cost_micros": 90_000, "running_cost_micros": 10},
                        {"id": "b", "status": "running", "running_cost_micros": 5}]}),
                    )
                } else if path == "/v1/whoami" {
                    (
                        200,
                        json!({"kind": "key", "account": "a", "org": "o", "org_id": "1", "scopes": []}),
                    )
                } else {
                    (
                        404,
                        json!({"error": {"code": "not_found", "message": "no"}}),
                    )
                }
            };
            let raw = out.to_string();
            let _ = write!(
                stream,
                "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{raw}",
                raw.len()
            );
        }
    });
    let c = Client::builder(format!("http://{addr}"), "k")
        .max_retries(0)
        .sleep(|_| {})
        .build()
        .unwrap();
    (c, st)
}

fn cancels(st: &Arc<Mutex<St>>) -> usize {
    st.lock()
        .unwrap()
        .posts
        .iter()
        .filter(|(p, _)| p.ends_with("/cancel"))
        .count()
}

#[test]
fn invoke_returns_failed_job_with_output_and_cost() {
    let (c, st) = fake(false, false, false);
    let r = c
        .invoke(&JobSpec::shell("exit 2"), InvokeOptions::default())
        .unwrap();
    assert!(!r.ok());
    assert_eq!(
        (r.output.as_str(), r.exit_code(), r.cost_micros()),
        ("boom\n", Some(2), 1234)
    );
    let e = r.error_for_status().unwrap_err();
    assert_eq!(e.code, "job_failed");
    assert!(e.message.contains("exit code 2"));
    let body = &st.lock().unwrap().posts[0].1;
    assert_eq!(
        (body["image"].as_str(), &body["command"]),
        (Some("ubuntu:24.04"), &json!(["sh", "-c", "exit 2"]))
    );
}

#[test]
fn budget_cancels_once_and_streams_logs() {
    let (c, st) = fake(true, false, false);
    let mut seen = Vec::new();
    let e = c
        .invoke(
            &JobSpec::shell("sleep 999"),
            InvokeOptions {
                max_cost_usd: Some(1.0),
                on_log: Some(Box::new(|t: &str| seen.push(t.to_string()))),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "budget_exceeded");
    assert_eq!(e.details["cost_micros"], 1_200_000);
    assert_eq!(cancels(&st), 1);
    assert_eq!(seen, ["line1\n", "line2\n", "line3\n"]);
}

#[test]
fn timeout_cancels_and_tolerates_finished_job() {
    let (c, st) = fake(true, true, false);
    let e = c
        .invoke(
            &JobSpec::shell("x"),
            InvokeOptions {
                timeout: Duration::ZERO,
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "wait_timeout");
    assert_eq!(cancels(&st), 1);
}

#[test]
fn failed_log_reads_do_not_cancel() {
    let (c, st) = fake(true, false, true);
    let e = c
        .invoke(
            &JobSpec::shell("x"),
            InvokeOptions {
                max_cost_usd: Some(0.5),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(e.code, "budget_exceeded");
    assert_eq!(cancels(&st), 1);
}

#[test]
fn local_mistakes_fail_before_sending() {
    let (c, st) = fake(false, false, false);
    assert_eq!(
        c.submit(&JobSpec::shell("  ")).unwrap_err().code,
        "invalid_request"
    );
    assert!(st.lock().unwrap().posts.is_empty());
}

#[test]
fn spend_whoami_and_costs() {
    let (c, _) = fake(false, false, false);
    assert_eq!(c.whoami().unwrap()["kind"], "key");
    let s = c.spend(2).unwrap();
    assert_eq!((s.total_micros, s.jobs[1].2), (15, 5));
    // A finished job is reported before its usage, so estimated_cost_micros can
    // still be the maximum cost; a job cancelled in the queue keeps it forever.
    let j: Job = serde_json::from_value(json!({"id": "j", "status": "succeeded", "running_cost_micros": 1600, "estimated_cost_micros": 90_000})).unwrap();
    assert_eq!(j.cost_micros(), 1600);
    let never_ran: Job = serde_json::from_value(
        json!({"id": "j", "status": "cancelled", "estimated_cost_micros": 90_000}),
    )
    .unwrap();
    assert_eq!(never_ran.cost_micros(), 0);
    assert_eq!(format_usd(1560), "$0.0016");
    assert_eq!(format_usd(12_345_678), "$12.35");
}

#[test]
fn server_url_checks() {
    assert_eq!(
        check_server_url("https://pogoro.net/", false).unwrap(),
        "https://pogoro.net"
    );
    assert_eq!(
        check_server_url("http://127.0.0.1:8080", false).unwrap(),
        "http://127.0.0.1:8080"
    );
    assert_eq!(
        check_server_url("http://[::1]:1", false).unwrap(),
        "http://[::1]:1"
    );
    for bad in [
        "pogoro.net",
        "ftp://x",
        "http://example.com",
        "https://u:p@x",
        "https://x/?a=1",
    ] {
        assert!(check_server_url(bad, false).is_err(), "{bad}");
    }
    assert!(check_server_url("http://my-server.lan", true).is_ok());
}

/// Everything that touches the process environment, in one test so nothing races.
#[test]
fn sign_in_lookup() {
    for (k, _) in std::env::vars() {
        if k.starts_with("PGR_") {
            std::env::remove_var(k);
        }
    }
    let home = std::env::temp_dir().join(format!("pgr-home-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    std::env::set_var("HOME", &home);
    let e = resolve_login(None, None).unwrap_err();
    assert!(e.code == "not_signed_in" && e.message.contains("PGR_API_KEY"));

    // The old prefix is not read.
    std::env::set_var("SPW_API_KEY", "old");
    std::env::set_var("SPW_SERVER", "https://old.example");
    assert_eq!(resolve_login(None, None).unwrap_err().code, "not_signed_in");
    std::env::set_var("PGR_TOKEN", "t");
    std::env::set_var("PGR_SERVER", "https://a.example");
    assert_eq!(
        resolve_login(None, None).unwrap(),
        ("https://a.example".into(), "t".into())
    );
    std::env::set_var("PGR_API_KEY", "new");
    std::env::set_var("PGR_SERVER", " ");
    assert_eq!(
        resolve_login(None, None).unwrap(),
        ("https://pogoro.net".into(), "new".into())
    );
    for k in [
        "SPW_API_KEY",
        "PGR_TOKEN",
        "SPW_SERVER",
        "PGR_API_KEY",
        "PGR_SERVER",
    ] {
        std::env::remove_var(k);
    }

    let dir = home.join(".pogoro");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"server":"https://pogoro.net/","token":"saved"}"#,
    )
    .unwrap();
    assert_eq!(
        resolve_login(None, None).unwrap(),
        ("https://pogoro.net/".into(), "saved".into())
    );
    assert_eq!(
        resolve_login(Some("https://POGORO.net:443"), None)
            .unwrap()
            .1,
        "saved"
    );
    assert!(resolve_login(Some("https://evil.example"), None).is_err());
    std::env::set_var("PGR_SERVER", "https://pogoro.example");
    assert!(resolve_login(None, None).is_err());
    std::env::remove_var("PGR_SERVER");
    std::fs::write(
        dir.join("config.json"),
        r#"{"version":2,"server":"https://pogoro.net","token":"x"}"#,
    )
    .unwrap();
    assert!(resolve_login(None, None).is_err());
    let _ = std::fs::remove_dir_all(&home);
}

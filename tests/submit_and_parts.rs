//! Retry-safe job submits (idempotency keys) and split jobs (`parts`), against
//! a scripted fake coordinator on loopback.

#![cfg(feature = "blocking")]

mod common;

use common::{err, Fake, Step};
use pogoro::parts::{part_from, share_bounds, share_of};
use pogoro::{mark_parts, reads_parts, Gpu, InvokeOptions, Job, JobSpec, RunManyOptions};
use serde_json::{json, Value};

const JOB: &str = r#"{"id": "j1", "status": "queued", "image": "img", "cpu": 1, "ram_mb": 2048}"#;

fn job() -> Value {
    serde_json::from_str(JOB).unwrap()
}

fn keys(f: &Fake) -> Vec<String> {
    f.submits()
        .into_iter()
        .map(|s| s.key.unwrap_or_default())
        .collect()
}

fn is_random_key(k: &str) -> bool {
    k.len() == 32
        && k.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && k.as_bytes()[12] == b'4'
}

// -- idempotency keys ---------------------------------------------------------

#[test]
fn every_submit_gets_its_own_random_key() {
    let f = Fake::new();
    f.client.submit(&JobSpec::shell("echo a")).unwrap();
    f.client.submit(&JobSpec::shell("echo a")).unwrap();
    f.client.run("img", &["echo"], None).unwrap();
    let k = keys(&f);
    assert_eq!(k.len(), 3);
    assert!(k.iter().all(|k| is_random_key(k)), "{k:?}");
    assert!(k[0] != k[1] && k[1] != k[2]);
}

#[test]
fn dropped_connection_and_5xx_are_retried_with_the_same_key() {
    let f = Fake::new();
    f.st().script.extend([
        Step::Drop,
        err(500, "internal", "x"),
        err(502, "bad_gateway", "x"),
        Step::Answer(201, job(), vec![("Idempotent-Replayed", "true")]),
    ]);
    let j = f.client.submit(&JobSpec::shell("echo a")).unwrap();
    assert_eq!(j.id, "j1");
    assert!(j.replayed);
    let k = keys(&f);
    assert_eq!(k.len(), 4);
    assert!(k.iter().all(|x| *x == k[0]));
}

#[test]
fn a_first_answer_is_not_replayed() {
    let f = Fake::new();
    assert!(!f.client.submit(&JobSpec::shell("echo a")).unwrap().replayed);
}

#[test]
fn caller_key_is_sent_as_is() {
    let f = Fake::new();
    f.client
        .submit(&JobSpec::shell("echo a").idempotency_key("queue:msg-1.A_b"))
        .unwrap();
    let s = &f.submits()[0];
    assert_eq!(s.key.as_deref(), Some("queue:msg-1.A_b"));
    assert!(s.body.get("idempotency_key").is_none());
}

#[test]
fn bad_caller_key_fails_before_sending() {
    let f = Fake::new();
    for bad in ["", "has space", &"x".repeat(129), "slash/no", "é"] {
        let e = f
            .client
            .submit(&JobSpec::shell("echo a").idempotency_key(bad))
            .unwrap_err();
        assert_eq!(e.code, "invalid_request", "{bad:?}");
        assert!(f.client.submit_body(Default::default(), Some(bad)).is_err());
    }
    assert!(f.submits().is_empty());
    f.client
        .submit(&JobSpec::shell("echo a").idempotency_key("x".repeat(128)))
        .unwrap();
    assert_eq!(f.submits().len(), 1);
}

#[test]
fn key_reused_with_another_body_is_a_clear_error_and_not_retried() {
    let f = Fake::new();
    f.st().script.push_back(err(
        422,
        "idempotency_key_reused",
        "this key was used for another job",
    ));
    let e = f
        .client
        .submit(&JobSpec::shell("echo b").idempotency_key("k1"))
        .unwrap_err();
    assert!(e.idempotency_key_reused());
    assert_eq!(
        (e.status, e.code.as_str()),
        (422, pogoro::IDEMPOTENCY_KEY_REUSED)
    );
    assert_eq!(f.submits().len(), 1);
}

#[test]
fn key_limit_and_quota_are_never_retried() {
    for code in ["key_limit_reached", "quota_exceeded"] {
        let f = Fake::new();
        f.st().script.push_back(err(429, code, "x"));
        let e = f.client.submit(&JobSpec::shell("echo a")).unwrap_err();
        assert_eq!(e.code, code);
        assert_eq!(f.submits().len(), 1);
    }
}

#[test]
fn plain_429_is_retried_with_the_same_key() {
    let f = Fake::new();
    f.st().script.push_back(Step::Answer(
        429,
        json!({"error": {"code": "rate_limited", "message": "slow"}}),
        vec![("Retry-After", "0")],
    ));
    f.client.submit(&JobSpec::shell("echo a")).unwrap();
    let k = keys(&f);
    assert_eq!(k.len(), 2);
    assert_eq!(k[0], k[1]);
}

#[test]
fn refused_submit_is_not_retried() {
    let f = Fake::new();
    f.st().script.push_back(err(400, "invalid", "x"));
    f.client.submit(&JobSpec::shell("echo a")).unwrap_err();
    assert_eq!(f.submits().len(), 1);
}

#[test]
fn other_posts_carry_no_key() {
    // An artifact create and complete carry no key (retried only on 429).
    let f = Fake::new();
    let id = f.client.upload_artifact("proj-1", "a", "v1", b"x").unwrap();
    assert_eq!(id, "a-a");
    let posts: Vec<_> = f
        .st()
        .seen
        .iter()
        .filter(|s| s.method == "POST")
        .map(|s| s.key.clone())
        .collect();
    assert_eq!(posts, [None, None]);
}

#[test]
fn cpu_fallback_after_a_refused_gpu_submit_uses_the_same_key() {
    let f = Fake::new();
    f.st().gpu = true;
    f.st().script.push_back(err(422, "invalid", "no gpu hosts"));
    let j = f
        .client
        .submit(
            &JobSpec::shell("python train.py")
                .gpu_enabled(true)
                .idempotency_key("order-7"),
        )
        .unwrap();
    let subs = f.submits();
    // A refused submit stores nothing, so the key is free for the CPU job.
    assert_eq!(keys(&f), ["order-7", "order-7"]);
    assert!(subs[0].body.get("class").is_some());
    assert!(subs[1].body.get("class").is_none());
    assert!(!j.fallback.is_empty());
}

#[test]
fn a_reused_key_on_the_gpu_body_tries_the_cpu_body_with_it() {
    // An earlier try with this key fell back to CPUs and stored the CPU body:
    // the GPU body is "reused", the CPU body is the stored job (a replay).
    let f = Fake::new();
    f.st().gpu = true;
    f.st().script.push_back(err(
        422,
        "idempotency_key_reused",
        "the key names another job",
    ));
    f.st().script.push_back(Step::Answer(
        201,
        job(),
        vec![("Idempotent-Replayed", "true")],
    ));
    let j = f
        .client
        .submit(
            &JobSpec::shell("python train.py")
                .gpu_enabled(true)
                .idempotency_key("order-8"),
        )
        .unwrap();
    assert_eq!(keys(&f), ["order-8", "order-8"]);
    assert!(f.submits()[1].body.get("class").is_none());
    assert!(j.replayed);
    assert!(!j.fallback.is_empty());
}

#[test]
fn a_key_reused_on_both_bodies_returns_the_first_error() {
    let f = Fake::new();
    f.st().gpu = true;
    for _ in 0..2 {
        f.st().script.push_back(err(
            422,
            "idempotency_key_reused",
            "the key names another job",
        ));
    }
    let e = f
        .client
        .submit(
            &JobSpec::shell("python train.py")
                .gpu_enabled(true)
                .idempotency_key("order-9"),
        )
        .unwrap_err();
    assert!(e.idempotency_key_reused());
    assert_eq!(keys(&f), ["order-9", "order-9"]);
}

#[test]
#[allow(deprecated)]
fn fallback_key_stays_within_limits() {
    use pogoro::fallback_idempotency_key;
    assert_eq!(fallback_idempotency_key("a"), "a:cpu");
    let long = fallback_idempotency_key(&"k".repeat(128));
    assert!(long.len() <= 128);
    assert!(long.ends_with(":cpu"));
    assert_eq!(long, fallback_idempotency_key(&"k".repeat(128)));
    assert!(pogoro::check_idempotency_key(&long).is_ok());
}

#[test]
fn submit_body_sends_a_prepared_body() {
    let f = Fake::new();
    let (image, argv, mut body) = JobSpec::shell("echo hi").build().unwrap();
    body.insert("image".into(), json!(image));
    body.insert("command".into(), json!(argv));
    f.st().script.push_back(Step::Drop);
    assert_eq!(f.client.submit_body(body, Some("p-1")).unwrap().id, "j1");
    assert_eq!(keys(&f), ["p-1", "p-1"]);
}

fn quick() -> RunManyOptions<'static> {
    RunManyOptions {
        parallel: 2,
        ..Default::default()
    }
}

#[test]
fn run_many_gives_each_item_its_own_key() {
    let f = Fake::new();
    f.client
        .run_many(
            &[
                JobSpec::shell("echo 1"),
                JobSpec::shell("echo 2").idempotency_key("item-2"),
            ],
            quick(),
        )
        .unwrap();
    let mut k = keys(&f);
    k.sort();
    assert_eq!(k.len(), 2);
    assert!(k.contains(&"item-2".to_string()));
    assert_ne!(k[0], k[1]);
    let same = JobSpec::shell("x").idempotency_key("same");
    let e = f
        .client
        .run_many(&[same.clone(), same], quick())
        .unwrap_err();
    assert_eq!(e.code, "invalid_request");
    assert_eq!(f.submits().len(), 2);
}

#[test]
fn run_many_keeps_the_key_when_waiting_out_a_key_limit() {
    let f = Fake::new();
    f.st().script.push_back(Step::Answer(
        429,
        json!({"error": {"code": "key_limit_reached", "limit": "concurrent_jobs", "message": "2 at once"}}),
        vec![],
    ));
    f.client
        .run_many(&[JobSpec::shell("echo 1")], quick())
        .unwrap();
    let k = keys(&f);
    assert_eq!(k.len(), 2);
    assert_eq!(k[0], k[1]);
}

#[test]
fn invoke_keeps_replayed() {
    let f = Fake::new();
    f.st().script.push_back(Step::Answer(
        201,
        job(),
        vec![("Idempotent-Replayed", "TRUE")],
    ));
    let r = f
        .client
        .invoke(&JobSpec::shell("echo a"), InvokeOptions::default())
        .unwrap();
    assert!(r.job.replayed);
}

// -- split jobs -------------------------------------------------------------

fn sent(f: &Fake) -> Value {
    f.submits().last().unwrap().body.clone()
}

// Splitting is Pogoro's decision: the SDK marks a program that reads its part
// and never sends a part size or count.

#[test]
fn a_program_that_reads_its_part_is_marked() {
    let f = Fake::new();
    f.client
        .submit(
            &JobSpec::shell("python work.py")
                .cpu(8)
                .ram_mb(16384)
                .source("work.py", "import os\nos.environ['PGR_PART_INDEX']\n"),
        )
        .unwrap();
    let b = sent(&f);
    assert_eq!(b["splittable"], true);
    assert!(b.get("max_parts").is_none() && b.get("min_part_ram_mb").is_none());
    assert_eq!((&b["cpu"], &b["ram_mb"]), (&json!(8), &json!(16384)));

    f.client
        .submit(&JobSpec::shell("echo part $PGR_PART_COUNT"))
        .unwrap();
    assert_eq!(sent(&f)["splittable"], true, "the command alone counts");

    f.client
        .submit(&JobSpec::shell("python work.py").source("work.py", "print(1)\n"))
        .unwrap();
    assert!(sent(&f).get("splittable").is_none());
}

#[test]
#[allow(deprecated)]
fn the_old_split_options_are_ignored() {
    let f = Fake::new();
    f.client
        .submit(
            &JobSpec::shell("python work.py")
                .cpu(8)
                .ram_mb(16384)
                .parts(4)
                .min_part_ram_mb(2048)
                .field("splittable", json!(true))
                .field("max_parts", json!(4)),
        )
        .unwrap();
    let b = sent(&f);
    for k in ["splittable", "max_parts", "min_part_ram_mb", "parts"] {
        assert!(b.get(k).is_none(), "{k}");
    }
    // parts no longer refuses a GPU job: it does nothing at all.
    assert!(JobSpec::shell("x").parts(1).build().is_ok());
}

#[test]
fn a_class_or_gpu_job_is_never_marked() {
    let f = Fake::new();
    f.client
        .submit(&JobSpec::shell("echo $PGR_PART_INDEX").job_class("cpu.m"))
        .unwrap();
    assert!(sent(&f).get("splittable").is_none());
    f.client
        .submit(&JobSpec::shell("echo $PGR_PART_INDEX").gpu(Gpu::Small))
        .unwrap();
    assert!(sent(&f).get("splittable").is_none());
}

#[test]
fn auto_size_marks_without_growing_the_job() {
    let f = Fake::new();
    f.client
        .submit_with(
            &JobSpec::shell("python work.py")
                .auto()
                .source("work.py", "PGR_PART_COUNT"),
            Some(Box::new(|_| true)),
        )
        .unwrap();
    let b = sent(&f);
    assert_eq!(b["splittable"], true);
    assert!(b.get("max_parts").is_none());
}

#[test]
fn mark_and_read_parts() {
    let mut cpu = serde_json::Map::new();
    cpu.insert("cpu".into(), json!(1));
    mark_parts(&mut cpu);
    assert_eq!(cpu["splittable"], true);
    let mut gpu = serde_json::Map::new();
    gpu.insert("class".into(), json!("gpu.s"));
    mark_parts(&mut gpu);
    assert!(gpu.get("splittable").is_none());
    let mut live = serde_json::Map::new();
    live.insert("interactive".into(), json!(true));
    mark_parts(&mut live);
    assert!(live.get("splittable").is_none());
    let none = Default::default();
    assert!(reads_parts("echo $pgr_part_index", &none));
    assert!(!reads_parts("echo hi", &none));
}

#[test]
#[allow(deprecated)]
fn split_fields_still_works_for_old_callers() {
    use pogoro::split_fields;
    assert_eq!(
        Value::Object(split_fields(2, None, None).unwrap()),
        json!({"splittable": true, "max_parts": 2, "min_part_ram_mb": 1024})
    );
    for bad in [1, 0, -2] {
        assert!(split_fields(bad, None, None).is_err());
    }
}

#[test]
fn logs_of_one_part() {
    let f = Fake::new();
    let text: String = f
        .client
        .part_logs("j1", 1, 0, 500)
        .map(|c| c.unwrap().text)
        .collect();
    assert_eq!(text, "out j1\n");
    let path = |f: &Fake| f.st().seen.last().unwrap().path.clone();
    assert!(path(&f).contains("part=1"), "{}", path(&f));
    let _ = f.client.logs("j1", 0, 500).count();
    assert!(!path(&f).contains("part="));
}

#[test]
fn job_reads_its_parts() {
    let mut v = job();
    v["splittable"] = json!(true);
    v["max_parts"] = json!(4);
    v["min_part_ram_mb"] = json!(512);
    v["split_note"] = json!("runs as parts");
    v["node_id"] = json!("secret");
    v["parts"] = json!([
        {"index": 0, "status": "running", "cpu": 1, "ram_mb": 1024, "exit_code": null, "node": "secret"},
        {"index": 1, "status": "succeeded", "cpu": 1, "ram_mb": 1024, "exit_code": 0}
    ]);
    let j: Job = serde_json::from_value(v).unwrap();
    assert!(j.splittable);
    assert_eq!((j.max_parts, j.min_part_ram_mb), (Some(4), Some(512)));
    assert_eq!(j.split_note, "runs as parts");
    assert_eq!(j.parts.iter().map(|p| p.index).collect::<Vec<_>>(), [0, 1]);
    assert_eq!(j.parts[1].exit_code, Some(0));
    assert!(!format!("{j:?}").contains("secret"));
    let mut plain = job();
    plain["parts"] = Value::Null;
    plain["split_note"] = Value::Null;
    let j: Job = serde_json::from_value(plain).unwrap();
    assert!(j.parts.is_empty() && !j.splittable);
}

#[test]
fn part_reads_the_environment() {
    assert_eq!(part_from(None, None), (0, 1));
    assert_eq!(part_from(Some("2"), Some("4")), (2, 4));
    assert_eq!(part_from(Some(" 1 "), Some("2")), (1, 2));
    for (i, n) in [
        (Some("4"), Some("4")),
        (Some("x"), Some("2")),
        (Some("-1"), Some("2")),
        (Some("0"), Some("0")),
        (Some("1"), None),
    ] {
        assert_eq!(part_from(i, n), (0, 1), "{i:?} {n:?}");
    }
    // The real variables (this is the only test that sets them).
    std::env::set_var("PGR_PART_INDEX", "1");
    std::env::set_var("PGR_PART_COUNT", "3");
    let letters: Vec<char> = "abcdefg".chars().collect();
    assert_eq!(pogoro::part(), (1, 3));
    assert_eq!(pogoro::my_share(&letters), ['d', 'e']);
    std::env::remove_var("PGR_PART_INDEX");
    std::env::remove_var("PGR_PART_COUNT");
    assert_eq!(pogoro::my_share(&letters), letters.as_slice());
}

#[test]
fn shares_cover_every_item_once() {
    for total in 0..23usize {
        let items: Vec<usize> = (0..total).collect();
        for count in 1..9 {
            let mut got = vec![];
            let mut sizes = vec![];
            for i in 0..count {
                let s = share_of(&items, i, count);
                got.extend_from_slice(s);
                sizes.push(s.len());
            }
            assert_eq!(got, items);
            assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1);
            assert!(sizes.windows(2).all(|w| w[0] >= w[1]), "larger first");
        }
    }
    assert_eq!(share_bounds(7, 0, 3), (0, 3));
}

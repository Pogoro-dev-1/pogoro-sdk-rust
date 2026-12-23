//! Setup jobs and stored packages against a fake that keeps idempotency as
//! the coordinator does: a setup job that succeeded but whose packages were
//! deleted is not waited on; a storage read that fails for a passing reason
//! is never taken for "not stored"; a reused key is answered only with the
//! job its stored body names; keys the coordinator treats specially are
//! refused before anything is sent.

#![cfg(feature = "blocking")]

mod common;

use std::time::{Duration, Instant};

use common::{err, Fake, Step};
use pogoro::{Gpu, JobSpec, RunManyOptions};
use serde_json::{json, Map, Value};

fn gpu_spec() -> JobSpec {
    JobSpec::shell("python v.py")
        .gpu(Gpu::Small)
        .packages(["onnxruntime"])
        .source("v.py", "import cupy\nimport onnxruntime\n")
}

/// Another job with the same packages.
fn other_spec() -> JobSpec {
    JobSpec::shell("python other.py")
        .gpu(Gpu::Small)
        .packages(["onnxruntime"])
        .source("other.py", "import cupy\nimport onnxruntime\n")
}

fn idem() -> Fake {
    let f = Fake::new();
    f.st().idem = true;
    f
}

fn fresh(f: &Fake) -> pogoro::Client {
    pogoro::Client::builder(&f.url, "k")
        .max_retries(3)
        .sleep(|_| {})
        .gpu_enabled(false)
        .build()
        .unwrap()
}

/// The artifact names of `gpu_spec`'s packages (from a throwaway fake).
fn package_names() -> Vec<String> {
    names_for(&gpu_spec(), false)
}

/// The artifact names of `spec`'s packages, on a client with GPUs enabled
/// (auto mode) or not.
fn names_for(spec: &JobSpec, auto: bool) -> Vec<String> {
    let g = Fake::with(|b| b.gpu_enabled(auto));
    g.st().gpu = true;
    g.client.submit(spec).unwrap();
    let posts = g.posts();
    let setup = posts.iter().find(|b| b.get("class").is_none()).unwrap();
    setup["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["artifact"].as_str().unwrap().to_string())
        .collect()
}

fn install(f: &Fake) {
    install_names(f, package_names());
}

fn install_names(f: &Fake, names: Vec<String>) {
    for n in names {
        f.st().artifacts.insert(n, 206);
    }
}

fn after(b: &Value) -> Option<String> {
    b.get("after")
        .and_then(|a| a.get(0))
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn gpu_posts(f: &Fake) -> Vec<Value> {
    f.posts()
        .into_iter()
        .filter(|b| b.get("class").is_some())
        .collect()
}

// -- a succeeded setup job whose packages are gone ---------------------------

#[test]
fn a_succeeded_setup_job_whose_packages_were_deleted_is_not_waited_on() {
    for same_client in [true, false] {
        let f = idem();
        let first = f.client.submit(&gpu_spec().idempotency_key("k1")).unwrap();
        assert_eq!(first.setup_job, "j1");
        // j1 succeeds (the fake's default status) and its packages are
        // deleted: none are listed.
        let c = if same_client {
            f.client.clone()
        } else {
            fresh(&f)
        };
        let second = c.submit(&other_spec().idempotency_key("k2")).unwrap();
        let keys = f.setup_keys();
        assert_eq!(keys.len(), 3, "{same_client}: {keys:?}");
        assert_eq!(keys[1], keys[0], "the setup key replays j1 first");
        assert_eq!(keys[2], format!("{}:2", keys[0]));
        assert_ne!(second.setup_job, "j1", "{same_client}");
        let gpus = gpu_posts(&f);
        assert_eq!(after(gpus.last().unwrap()), Some(second.setup_job.clone()));
        // The memo now holds the new setup job.
        f.st()
            .status
            .insert(second.setup_job.clone(), "running".into());
        let third = c.submit(&gpu_spec().idempotency_key("k3")).unwrap();
        assert_eq!(third.setup_job, second.setup_job, "{same_client}");
        assert!(f.st().cancelled.is_empty());
    }
}

#[test]
fn a_succeeded_setup_job_whose_packages_are_stored_is_used() {
    let f = idem();
    let first = f.client.submit(&gpu_spec().idempotency_key("k1")).unwrap();
    install(&f);
    // The packages are stored, so the next job waits on nothing.
    let second = fresh(&f)
        .submit(&other_spec().idempotency_key("k2"))
        .unwrap();
    assert_eq!(first.setup_job, "j1");
    assert_eq!(second.setup_job, "");
    assert_eq!(f.setup_keys().len(), 1);
}

#[test]
fn a_failing_package_read_never_moves_to_the_next_setup_key() {
    for same_client in [true, false] {
        let f = idem();
        f.client.submit(&gpu_spec().idempotency_key("k1")).unwrap();
        install(&f);
        // j1 has succeeded (the fake's default). The second call's first
        // check finds a package file missing (404); reading it again, to see
        // whether j1 is still of use, keeps failing with 503 (a deploy).
        f.st().blob_faults.push_back((404, ""));
        f.st().blob_faults.extend([(503, ""); 4]);
        let c = if same_client {
            f.client.clone()
        } else {
            fresh(&f)
        };
        let e = c.submit(&other_spec().idempotency_key("k2")).unwrap_err();
        assert_eq!(e.status, 503, "{same_client}: {e:?}");
        let keys = f.setup_keys();
        assert!(
            keys.iter().all(|k| !k.ends_with(":2")),
            "{same_client}: {keys:?}"
        );
        assert!(f.st().blob_faults.is_empty());
    }
}

// -- a storage read that fails for a passing reason -------------------------

/// A first delivery stored with its packages installed, then a redelivery
/// on a fresh client whose one-byte read meets `fault` first.
fn redeliver_with(fault: impl FnOnce(&Fake)) -> (Fake, pogoro::Job, pogoro::Result<pogoro::Job>) {
    let f = idem();
    install(&f);
    let first = f.client.submit(&gpu_spec().idempotency_key("k")).unwrap();
    assert_eq!(first.setup_job, "");
    fault(&f);
    let again = fresh(&f).submit(&gpu_spec().idempotency_key("k"));
    (f, first, again)
}

#[test]
fn a_dropped_or_failed_storage_read_is_tried_again() {
    for (status, body) in [(0, ""), (500, ""), (503, ""), (429, "")] {
        let (f, first, again) = redeliver_with(|f| f.st().blob_faults.push_back((status, body)));
        let again = again.unwrap();
        assert_eq!(again.id, first.id, "{status}");
        assert!(again.replayed, "{status}");
        assert!(f.setup_keys().is_empty(), "{status}: no setup job");
    }
}

#[test]
fn a_500_for_the_artifact_url_is_tried_again() {
    let (f, first, again) = redeliver_with(|f| f.st().get_faults.push_back(500));
    let again = again.unwrap();
    assert_eq!(
        (again.id.as_str(), again.replayed),
        (first.id.as_str(), true)
    );
    assert!(f.setup_keys().is_empty());
}

#[test]
fn a_package_read_that_keeps_failing_is_the_error() {
    let (f, _, again) = redeliver_with(|f| f.st().blob_faults.extend([(503, ""); 4]));
    let e = again.unwrap_err();
    assert_eq!((e.status, e.code.as_str()), (503, "storage"));
    assert!(f.setup_keys().is_empty());
    // The artifact URL's own read: retried as any read, then the error.
    let (f, _, again) = redeliver_with(|f| f.st().get_faults.extend([503; 4]));
    let e = again.unwrap_err();
    assert_eq!(e.status, 503);
    assert!(f.setup_keys().is_empty());
}

#[test]
fn only_a_clear_answer_means_not_stored() {
    let no_such_key = "<Error><Code>NoSuchKey</Code><Message>gone</Message></Error>";
    let denied = "<Error><Code>AccessDenied</Code><Message>no</Message></Error>";
    // Not stored: a setup job is sent and the GPU job waits on it.
    for (status, body) in [(404, ""), (403, no_such_key)] {
        let f = idem();
        install(&f);
        f.st().blob_faults.push_back((status, body));
        let j = f.client.submit(&gpu_spec()).unwrap();
        assert_eq!(j.setup_job, "j1", "{status}");
    }
    let f = idem();
    install(&f);
    f.st().get_faults.push_back(404);
    assert_eq!(f.client.submit(&gpu_spec()).unwrap().setup_job, "j1");
    // Stored: 416 is an empty file.
    let f = idem();
    install(&f);
    f.st().blob_faults.push_back((416, ""));
    assert_eq!(f.client.submit(&gpu_spec()).unwrap().setup_job, "");
    // Any other 403 is the error, not "not stored".
    let f = idem();
    install(&f);
    f.st().blob_faults.push_back((403, denied));
    let e = f.client.submit(&gpu_spec()).unwrap_err();
    assert_eq!(e.status, 403);
    assert_eq!(e.details["storage_code"], "AccessDenied");
    assert!(f.setup_keys().is_empty());
}

// -- the resends after a reused key ----------------------------------------

#[test]
fn a_job_stored_waiting_on_a_setup_job_whose_packages_went_is_found() {
    // Job A was stored waiting on setup job j1, which succeeded; then its
    // packages were deleted. A redelivery passes j1 over for `:2`, so its
    // body (after `:2`) and the body without `after` are both refused as
    // reused; the body after j1 replays A.
    for same_client in [true, false] {
        let f = idem();
        let a = f.client.submit(&gpu_spec().idempotency_key("K")).unwrap();
        assert_eq!(a.setup_job, "j1");
        let c = if same_client {
            f.client.clone()
        } else {
            fresh(&f)
        };
        let again = c.submit(&gpu_spec().idempotency_key("K")).unwrap();
        assert_eq!(
            (again.id.as_str(), again.replayed),
            (a.id.as_str(), true),
            "{same_client}"
        );
        assert_eq!(again.setup_job, "j1");
        let keys = f.setup_keys();
        assert!(keys.last().unwrap().ends_with(":2"), "{keys:?}");
        // The coordinator made A and the `:2` setup job, nothing else.
        assert_eq!(gpu_posts(&f).len(), 1, "{same_client}");
        // Another job under K is still refused.
        let e = c.submit(&other_spec().idempotency_key("K")).unwrap_err();
        assert!(e.idempotency_key_reused(), "{same_client}: {e:?}");
        assert!(f.st().cancelled.is_empty());
    }
}

#[test]
fn a_job_stored_without_its_setup_job_is_found_after_its_packages_went() {
    // Stored when the packages were installed (no `after`); they were
    // deleted since, so the redelivery waits on a setup job: the body
    // without it is sent again, which replays the stored job.
    let f = idem();
    install(&f);
    let first = f.client.submit(&gpu_spec().idempotency_key("k")).unwrap();
    f.st().artifacts.clear();
    let again = fresh(&f).submit(&gpu_spec().idempotency_key("k")).unwrap();
    assert_eq!(again.id, first.id);
    assert!(again.replayed);
    assert_eq!(again.setup_job, "");
    // The setup job sent on the way is left to run.
    assert_eq!(f.setup_keys().len(), 1);
    assert!(f.st().cancelled.is_empty());
}

/// The POSTs under `key` (every one, answered or not).
fn posts_under(f: &Fake, key: &str) -> usize {
    f.submits()
        .iter()
        .filter(|s| s.key.as_deref() == Some(key))
        .count()
}

#[test]
fn a_lost_or_preempted_setup_job_is_still_waited_on() {
    // The coordinator queues a lost or preempted job again: it is not dead,
    // so no `:2` setup job is made, and a redelivery of the job that waits
    // on it replays that job.
    for status in ["lost", "preempted"] {
        for same_client in [true, false] {
            let f = idem();
            let a = f.client.submit(&gpu_spec().idempotency_key("K")).unwrap();
            assert_eq!(a.setup_job, "j1");
            f.st().status.insert("j1".into(), status.into());
            let c = if same_client {
                f.client.clone()
            } else {
                fresh(&f)
            };
            let b = c.submit(&other_spec().idempotency_key("K2")).unwrap();
            assert_eq!(b.setup_job, "j1", "{status} {same_client}");
            let again = c.submit(&gpu_spec().idempotency_key("K")).unwrap();
            assert_eq!(
                (again.id.as_str(), again.replayed, again.setup_job.as_str()),
                (a.id.as_str(), true, "j1"),
                "{status} {same_client}"
            );
            let keys = f.setup_keys();
            assert!(
                keys.iter().all(|k| !k.ends_with(":2")),
                "{status} {same_client}: {keys:?}"
            );
            assert_eq!(posts_under(&f, "K"), 2, "{status} {same_client}");
            assert!(f.st().cancelled.is_empty());
        }
    }
}

#[test]
fn a_redelivery_whose_setup_job_failed_returns_its_stored_job() {
    // A was stored waiting on setup job j1, which failed (so the coordinator
    // cancelled A: dependency_failed). The redelivery passes j1 over for
    // `:2`; its body after `:2` and the one without `after` are refused as
    // reused, and the one after j1 replays A, as Python 0.5.1 does.
    for same_client in [true, false] {
        let f = idem();
        let a = f.client.submit(&gpu_spec().idempotency_key("K")).unwrap();
        assert_eq!(a.setup_job, "j1");
        f.st().status.insert("j1".into(), "failed".into());
        f.st().status.insert(a.id.clone(), "cancelled".into());
        let c = if same_client {
            f.client.clone()
        } else {
            fresh(&f)
        };
        let again = c.submit(&gpu_spec().idempotency_key("K")).unwrap();
        assert_eq!(
            (again.id.as_str(), again.replayed, again.setup_job.as_str()),
            (a.id.as_str(), true, "j1"),
            "{same_client}"
        );
        let keys = f.setup_keys();
        assert!(keys.last().unwrap().ends_with(":2"), "{keys:?}");
        // The first submit, then at most three: after `:2`, without
        // `after`, after j1. Only A was made under K.
        assert_eq!(posts_under(&f, "K"), 4, "{same_client}");
        assert_eq!(gpu_posts(&f).len(), 1, "{same_client}");
        assert!(f.st().cancelled.is_empty());
        // Another job under K is still refused.
        let e = c.submit(&other_spec().idempotency_key("K")).unwrap_err();
        assert!(e.idempotency_key_reused(), "{same_client}: {e:?}");
    }
}

#[test]
fn the_resend_never_walks_past_a_succeeded_setup_job() {
    // K names A's job, which waits on j1; j1 succeeded and stored the
    // packages. Another job under K sends its body without `after`, then
    // after j1 (both refused), and stops there: `:2` has no record, so
    // submitting it would make a setup job and use up the key.
    for same_client in [true, false] {
        let f = idem();
        let a = f.client.submit(&gpu_spec().idempotency_key("K")).unwrap();
        assert_eq!(a.setup_job, "j1");
        install(&f);
        let made = f.posts().len();
        let c = if same_client {
            f.client.clone()
        } else {
            fresh(&f)
        };
        let e = c.submit(&other_spec().idempotency_key("K")).unwrap_err();
        assert!(e.idempotency_key_reused(), "{same_client}: {e:?}");
        assert_eq!(f.posts().len(), made, "{same_client}: nothing made");
        let keys = f.setup_keys();
        assert!(
            keys.iter().all(|k| !k.ends_with(":2")),
            "{same_client}: {keys:?}"
        );
        assert!(f.st().cancelled.is_empty());
    }
}

#[test]
fn the_resend_walks_every_dead_setup_key_once_and_makes_nothing() {
    // K names B's job, which waits on j1. j1 failed, then `:2` (j3) failed,
    // and `:3` (j5) installed the packages. A's body under K is refused at
    // every step: without `after`, then after each setup key's job, dead
    // ones included. Three setup POSTs (all replays), three resends, and
    // the first error.
    let f = idem();
    let b = f.client.submit(&other_spec().idempotency_key("K")).unwrap();
    assert_eq!((b.id.as_str(), b.setup_job.as_str()), ("j2", "j1"));
    f.st().status.insert("j1".into(), "failed".into());
    let x = fresh(&f).submit(&gpu_spec().idempotency_key("x")).unwrap();
    assert_eq!(x.setup_job, "j3");
    f.st().status.insert("j3".into(), "failed".into());
    let y = fresh(&f).submit(&gpu_spec().idempotency_key("y")).unwrap();
    assert_eq!(y.setup_job, "j5");
    install(&f);
    let (made, setups, under_k) = (f.posts().len(), f.setup_keys().len(), posts_under(&f, "K"));
    let e = fresh(&f)
        .submit(&gpu_spec().idempotency_key("K"))
        .unwrap_err();
    assert!(e.idempotency_key_reused(), "{e:?}");
    assert_eq!(f.posts().len(), made, "nothing made");
    assert_eq!(f.setup_keys().len() - setups, 3);
    assert_eq!(
        posts_under(&f, "K") - under_k,
        4,
        "the submit and 3 resends"
    );
    assert!(f.st().cancelled.is_empty());
}

#[test]
fn another_job_under_a_used_key_is_refused_never_answered_with_the_first() {
    let reused = |r: pogoro::Result<pogoro::Job>, what: &str| {
        let e = r.expect_err(what);
        assert!(e.idempotency_key_reused(), "{what}: {e:?}");
    };
    let no_packages = || JobSpec::shell("python plain.py").gpu(Gpu::Small);
    // Same client, then a fresh one; the first job waits on its setup job.
    let f = idem();
    f.st().status.insert("j1".into(), "running".into());
    f.client.submit(&gpu_spec().idempotency_key("K")).unwrap();
    reused(
        f.client.submit(&other_spec().idempotency_key("K")),
        "same client",
    );
    reused(
        fresh(&f).submit(&other_spec().idempotency_key("K")),
        "fresh client",
    );
    reused(
        f.client.submit(&no_packages().idempotency_key("K")),
        "no packages",
    );
    // The packages are stored now: the body without `after`, then the one
    // that waits on the setup job found, are both B's.
    install(&f);
    reused(
        f.client.submit(&other_spec().idempotency_key("K")),
        "installed",
    );
    reused(
        fresh(&f).submit(&other_spec().idempotency_key("K")),
        "installed, fresh",
    );
    // In a batch.
    let r = fresh(&f).run_many(
        &[other_spec().idempotency_key("K")],
        RunManyOptions::default(),
    );
    reused(r.map(|mut v| v.remove(0).job), "run_many");
    // Every job sent under K was the first one or one of B's bodies, and
    // the coordinator made only the first.
    assert_eq!(gpu_posts(&f).len(), 1);

    // Auto mode: the CPU fallback body is B's too.
    let f = Fake::with(|b| b.gpu_enabled(true));
    f.st().idem = true;
    f.st().gpu = true;
    f.client
        .submit(
            &JobSpec::shell("python v.py")
                .packages(["onnxruntime"])
                .idempotency_key("K"),
        )
        .unwrap();
    let b = JobSpec::shell("python other.py")
        .packages(["onnxruntime"])
        .idempotency_key("K");
    reused(f.client.submit(&b), "auto");
    install_names(&f, names_for(&b, true));
    reused(f.client.submit(&b), "auto, installed");

    // submit_body: no resend at all.
    let f = idem();
    let body = |c: &str| {
        let mut m = Map::new();
        m.insert("image".into(), json!("python:3.12-slim"));
        m.insert("command".into(), json!(["sh", "-c", c]));
        m
    };
    let a = f.client.submit_body(body("echo a"), Some("K")).unwrap();
    assert_eq!(
        f.client.submit_body(body("echo a"), Some("K")).unwrap().id,
        a.id
    );
    reused(
        f.client.submit_body(body("echo b"), Some("K")),
        "submit_body",
    );
}

#[test]
fn a_cpu_fallback_redelivery_replays_before_any_setup_lookup() {
    let auto = |f: &Fake| {
        pogoro::Client::builder(&f.url, "k")
            .sleep(|_| {})
            .gpu_enabled(true)
            .build()
            .unwrap()
    };
    let spec = || {
        JobSpec::shell("python v.py")
            .packages(["onnxruntime"])
            .idempotency_key("k")
    };
    let names = names_for(&spec(), true);
    let f = Fake::with(|b| b.gpu_enabled(true));
    f.st().idem = true;
    f.st().gpu = true;
    install_names(&f, names.clone());
    // The GPU job is refused; its CPU fallback is stored under the key.
    f.st().refuse = Some(Box::new(|b: &Value| {
        b.get("class").map(|_| {
            (
                403,
                json!({"code": "identity_required", "message": "verify for GPUs"}),
            )
        })
    }));
    let first = f.client.submit(&spec()).unwrap();
    assert!(!first.fallback.is_empty());
    f.st().refuse = None;
    let again = auto(&f).submit(&spec()).unwrap();
    assert_eq!(again.id, first.id);
    assert!(again.replayed);
    assert!(f.setup_keys().is_empty(), "{:?}", f.setup_keys());

    // 0.4.1 kept the CPU fallback under `<key>:cpu`; the coordinator
    // answers the key with it.
    let f = Fake::with(|b| b.gpu_enabled(true));
    f.st().idem = true;
    f.st().gpu = true;
    install_names(&f, names);
    // An answer like the coordinator's: the job's class and CPUs.
    let old = json!({"id": "old-cpu", "status": "succeeded", "image": "i", "cpu": 2,
                     "class": "cpu.m"});
    f.st()
        .stored
        .insert("k:cpu".into(), (b"{}".to_vec(), 201, old.clone()));
    let j = auto(&f).submit(&spec()).unwrap();
    assert_eq!((j.id.as_str(), j.replayed), ("old-cpu", true));
    assert!(!j.fallback.is_empty());
    assert!(f.setup_keys().is_empty());
    // With the packages not installed, a setup job is sent first (and left
    // to run); the old CPU job waits on none.
    let f = Fake::with(|b| b.gpu_enabled(true));
    f.st().idem = true;
    f.st().gpu = true;
    f.st().status.insert("j1".into(), "running".into());
    f.st()
        .stored
        .insert("k:cpu".into(), (b"{}".to_vec(), 201, old));
    let j = auto(&f).submit(&spec()).unwrap();
    assert_eq!((j.id.as_str(), j.replayed), ("old-cpu", true));
    assert_eq!(j.setup_job, "");
    assert!(!j.fallback.is_empty());
    assert_eq!(f.setup_keys().len(), 1);
    // With no class (a job sized by CPUs and RAM), its CPUs tell; with
    // neither, the job is left as the GPU submit gave it.
    let f = Fake::with(|b| b.gpu_enabled(true));
    f.st().idem = true;
    f.st().gpu = true;
    install_names(&f, names_for(&spec(), true));
    let bare = json!({"id": "old-cpu", "status": "succeeded", "image": "i", "cpu": 2});
    f.st()
        .stored
        .insert("k:cpu".into(), (b"{}".to_vec(), 201, bare));
    let j = auto(&f).submit(&spec()).unwrap();
    assert_eq!((j.id.as_str(), j.replayed), ("old-cpu", true));
    assert!(!j.fallback.is_empty());
    let f = Fake::with(|b| b.gpu_enabled(true));
    f.st().idem = true;
    f.st().gpu = true;
    install_names(&f, names_for(&spec(), true));
    let unknown = json!({"id": "old-cpu", "status": "succeeded", "image": "i"});
    f.st()
        .stored
        .insert("k:cpu".into(), (b"{}".to_vec(), 201, unknown));
    let j = auto(&f).submit(&spec()).unwrap();
    assert_eq!((j.id.as_str(), j.replayed), ("old-cpu", true));
    assert_eq!(j.fallback, "");
}

#[test]
fn the_setup_lookup_returns_limits_and_timeouts_as_themselves() {
    for (status, code) in [
        (408, "request_timeout"),
        (429, "rate_limited"),
        (429, "key_limit_reached"),
        (400, "invalid"),
    ] {
        let f = idem();
        // Stored waiting on its setup job, which has finished since.
        f.client.submit(&gpu_spec().idempotency_key("k")).unwrap();
        install(&f);
        // The setup key's record is gone (expired), and submitting the setup
        // job is refused.
        f.st().stored.retain(|k, _| !k.starts_with("pgr-setup:"));
        let c = code.to_string();
        f.st().refuse = Some(Box::new(move |b: &Value| {
            b.get("class")
                .is_none()
                .then(|| (status, json!({"code": c, "message": "no"})))
        }));
        let e = fresh(&f)
            .submit(&gpu_spec().idempotency_key("k"))
            .unwrap_err();
        assert_eq!((e.status, e.code.as_str()), (status, code));
        assert!(!e.idempotency_key_reused());
    }
}

// -- the shared lookup -------------------------------------------------------

#[test]
fn calls_waiting_on_a_failed_lookup_get_its_error() {
    // The setup submit answers 503, and the retry waits 300 ms (other calls
    // join the lookup meanwhile), then 400.
    let f = Fake::with(|b| b.sleep(|_| std::thread::sleep(Duration::from_millis(300))));
    f.st()
        .script
        .extend([err(503, "unavailable", "deploy"), err(400, "invalid", "no")]);
    let c = f.client.clone();
    let a = std::thread::spawn(move || c.submit(&gpu_spec()).map(|j| j.id));
    std::thread::sleep(Duration::from_millis(100));
    let waiters: Vec<_> = (0..3)
        .map(|_| {
            let c = f.client.clone();
            std::thread::spawn(move || c.submit(&other_spec()).map(|j| j.id))
        })
        .collect();
    let a = a.join().unwrap().unwrap_err();
    assert_eq!(a.code, "invalid");
    for w in waiters {
        let e = w.join().unwrap().unwrap_err();
        assert_eq!((e.status, e.code.as_str()), (400, "invalid"));
    }
    assert_eq!(f.setup_keys().len(), 2, "one lookup: {:?}", f.setup_keys());
    // A later call looks up again.
    let t = Instant::now();
    let j = f.client.submit(&gpu_spec()).unwrap();
    assert_eq!(j.setup_job, "j3");
    assert!(t.elapsed() < Duration::from_secs(5));
}

// -- keys the SDK refuses ----------------------------------------------------

#[test]
fn keys_ending_in_cpu_are_refused_before_anything_is_sent() {
    let f = Fake::new();
    let is_bad = |r: pogoro::Result<pogoro::Job>| {
        let e = r.unwrap_err();
        assert_eq!(e.code, "invalid_request");
        assert!(
            e.message.contains("idempotency_key may not"),
            "{}",
            e.message
        );
    };
    is_bad(
        f.client
            .submit(&JobSpec::shell("echo").idempotency_key("a:cpu")),
    );
    is_bad(f.client.submit_body(Map::new(), Some("a:cpu")));
    let e = f
        .client
        .run_many(
            &[
                JobSpec::shell("echo first").idempotency_key("a:cpu"),
                JobSpec::shell("echo second").idempotency_key("a"),
            ],
            RunManyOptions::default(),
        )
        .unwrap_err();
    assert_eq!(e.code, "invalid_request");
    let dir = std::env::temp_dir().join(format!("pogoro-cpu-key-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("data.csv");
    std::fs::write(&file, b"a,b\n").unwrap();
    is_bad(f.client.submit_files(
        &JobSpec::shell("cat /work/data.csv").idempotency_key("a:cpu"),
        &[pogoro::Upload::new(&file, "/work/data.csv")],
        &pogoro::TransferOptions::default(),
    ));
    is_bad(f.client.submit_files(
        &JobSpec::shell("cat /work/data.csv").idempotency_key("pgr-setup:x"),
        &[pogoro::Upload::new(&file, "/work/data.csv")],
        &pogoro::TransferOptions::default(),
    ));
    let prog = dir.join("prog");
    std::fs::write(&prog, b"not a program").unwrap();
    is_bad(
        f.client
            .run_binary(&prog, &[], &JobSpec::shell("").idempotency_key("a:cpu")),
    );
    let _ = std::fs::remove_dir_all(&dir);
    assert!(f.st().seen.is_empty(), "{:?}", f.st().seen);
    // `:cpu` inside a key, and `:CPU`, are fine.
    assert!(f
        .client
        .submit(&JobSpec::shell("echo").idempotency_key("a:cpu:1"))
        .is_ok());
    assert!(f
        .client
        .submit(&JobSpec::shell("echo").idempotency_key("a:CPU"))
        .is_ok());
}

// -- null in answers ----------------------------------------------------------

#[test]
fn a_split_jobs_logs_end_in_a_null_page() {
    let f = Fake::new();
    f.st().null_last_page = true;
    f.st().logs.insert("j9".into(), "part 0\npart 1\n".into());
    assert_eq!(f.client.output("j9").unwrap(), "part 0\npart 1\n");
    let page = f.client.logs_page("j9", 1, 100).unwrap();
    assert!(page.chunks.is_empty());
    let all: Vec<_> = f.client.logs("j9", 0, 100).collect();
    assert!(all.iter().all(|c| c.is_ok()), "{all:?}");
}

#[test]
fn null_lists_and_fields_read_as_empty() {
    let f = Fake::new();
    f.st().list = Some(json!({"jobs": null}));
    assert!(f.client.list(10).unwrap().is_empty());
    f.st().list = Some(
        json!({"jobs": [{"id": "j1", "status": "queued", "command": null,
        "image": null, "class": null, "cpu": null, "parts": null, "emulated": null}]}),
    );
    let jobs = f.client.list(10).unwrap();
    assert_eq!(jobs[0].id, "j1");
    assert!(jobs[0].command.is_empty());
    let page: pogoro::LogPage =
        serde_json::from_str(r#"{"chunks":null,"next_seq":null,"status":null}"#).unwrap();
    assert_eq!(page, pogoro::LogPage::default());
    let chunk: pogoro::LogChunk = serde_json::from_str(r#"{"seq":null,"text":null}"#).unwrap();
    assert_eq!((chunk.seq, chunk.text.as_str()), (0, ""));
}

#[test]
fn a_replayed_plain_job_is_not_labelled_a_cpu_fallback() {
    // Answers that carry the job's CPUs and class, as the coordinator's do.
    let answer = |cpu: i64, class: &str| {
        let mut a = json!({"id": "j1", "status": "queued", "image": "i", "cpu": cpu});
        if !class.is_empty() {
            a["class"] = json!(class);
        }
        Step::Answer(201, a, vec![])
    };
    let specs = [
        (JobSpec::shell("echo hi"), 1, ""),
        (JobSpec::shell("echo hi").cpu(2), 2, ""),
        (JobSpec::shell("echo hi").job_class("cpu.m"), 2, "cpu.m"),
    ];
    // With GPUs enabled a plain job is an auto one, which this fake (no GPU
    // prices) sends to CPUs with its own reason; never the replay's.
    for gpu_enabled in [false, true] {
        for (spec, cpu, class) in &specs {
            // Submitted twice: the second is a replay.
            let f = Fake::with(|b| b.gpu_enabled(gpu_enabled));
            f.st().idem = true;
            f.st().script.push_back(answer(*cpu, class));
            let spec = spec.clone().idempotency_key("K");
            let a = f.client.submit(&spec).unwrap();
            let b = f.client.submit(&spec).unwrap();
            assert!(b.replayed && b.id == a.id);
            assert_eq!(b.fallback, a.fallback, "{class} {cpu}");
            assert!(!b.fallback.contains("idempotency key"), "{}", b.fallback);
            if !gpu_enabled {
                assert_eq!(b.fallback, "");
            }
            // The first answer lost: the retry is a replay.
            let f = Fake::with(|b| b.gpu_enabled(gpu_enabled));
            f.st().idem = true;
            f.st().script.push_back(Step::Lost);
            let j = f.client.submit(&spec).unwrap();
            assert!(j.replayed);
            assert!(!j.fallback.contains("idempotency key"), "{}", j.fallback);
            if !gpu_enabled {
                assert_eq!(j.fallback, "", "lost: {class} {cpu}");
            }
        }
    }
    // A GPU job's replay keeps its setup job: its class starts with `gpu.`,
    // a class this SDK does not list included.
    let f = idem();
    f.st().status.insert("j1".into(), "running".into());
    let a = f.client.submit(&gpu_spec().idempotency_key("G")).unwrap();
    f.st().stored.get_mut("G").unwrap().2["class"] = json!("gpu.xl");
    let b = f.client.submit(&gpu_spec().idempotency_key("G")).unwrap();
    assert_eq!((b.id.as_str(), b.replayed), (a.id.as_str(), true));
    assert_eq!(b.setup_job, "j1");
    assert_eq!(b.fallback, "");
}

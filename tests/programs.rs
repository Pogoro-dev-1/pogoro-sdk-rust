//! Running a local Linux program (`run_binary`, `build_linux`) and typed
//! results (`invoke_json`), against the fake coordinator on loopback.

#![cfg(feature = "blocking")]

mod common;

use std::path::{Path, PathBuf};

use common::Fake;
use pogoro::{check_linux_binary, Arch, InvokeOptions, JobSpec};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// A file that starts like a 64-bit Linux executable for `machine`.
fn fake_elf(dir: &Path, name: &str, machine: u16) -> PathBuf {
    let mut b = vec![0u8; 256];
    b[..4].copy_from_slice(b"\x7fELF");
    b[4] = 2; // 64-bit
    b[5] = 1; // little-endian
    b[6] = 1;
    b[16..18].copy_from_slice(&2u16.to_le_bytes()); // an executable
    b[18..20].copy_from_slice(&machine.to_le_bytes());
    b[100] = machine as u8; // different programs, different bytes
    let p = dir.join(name);
    std::fs::write(&p, b).unwrap();
    p
}

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("pogoro-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn artifact_creates(f: &Fake) -> usize {
    f.st()
        .seen
        .iter()
        .filter(|s| s.method == "POST" && s.path == "/v1/artifacts")
        .count()
}

#[test]
fn a_program_is_uploaded_once_and_run_with_its_arguments() {
    let f = Fake::new();
    let dir = temp_dir("upload");
    let bin = fake_elf(&dir, "my sim", 62);
    let job = f
        .client
        .run_binary(&bin, &["--steps", "it's 3"], &JobSpec::default().cpu(2))
        .unwrap();
    assert_eq!(job.id, "j1");

    let bytes = std::fs::read(&bin).unwrap();
    let st = f.st();
    assert_eq!(st.uploads.len(), 1);
    let (name, uploaded) = st.uploads.iter().next().unwrap();
    assert!(name.starts_with("pgr-bin-"), "{name}");
    assert_eq!(uploaded, &bytes);
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        st.completed[0],
        json!({"digest": format!("sha256:{digest}"), "size_bytes": bytes.len()})
    );
    let body = &st.posts[0];
    assert_eq!(body["image"], "ubuntu:24.04");
    assert_eq!(body["arch"], "amd64");
    assert_eq!(body["cpu"], 2);
    assert_eq!(body["project_id"], "proj-1");
    assert_eq!(
        body["inputs"],
        json!([{"artifact": name, "path": "/work/bin/my_sim",
                 "size": bytes.len(), "sha256": digest}])
    );
    let argv: Vec<&str> = body["command"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(argv[..2], ["sh", "-c"]);
    assert_eq!(argv[3..], ["my_sim", "--steps", "it's 3"]);
    drop(st);

    // The same bytes again: no second upload.
    f.client.run_binary(&bin, &[], &JobSpec::default()).unwrap();
    assert_eq!(artifact_creates(&f), 1);
    assert_eq!(f.posts().len(), 2);
}

#[test]
fn the_job_command_runs_the_program_in_a_real_shell() {
    let f = Fake::new();
    let dir = temp_dir("shell");
    let bin = fake_elf(&dir, "prog", 62);
    f.client
        .run_binary(&bin, &["a b", "$HOME"], &JobSpec::default())
        .unwrap();
    let argv: Vec<String> = f.posts()[0]["command"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    // Point the line at a stand-in program that prints its arguments.
    let work = dir.join("work");
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(work.join("prog"), "#!/bin/sh\nprintf '[%s]' \"$@\"\n").unwrap();
    let line = argv[2].replace("/work/bin", work.to_str().unwrap());
    let out = std::process::Command::new("sh")
        .arg("-c")
        .arg(&line)
        .args(&argv[3..])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "[a b][$HOME]");
}

#[test]
fn an_arm64_program_runs_on_arm64() {
    let f = Fake::new();
    let dir = temp_dir("arm");
    let bin = fake_elf(&dir, "prog", 183);
    f.client.run_binary(&bin, &[], &JobSpec::default()).unwrap();
    assert_eq!(f.posts()[0]["arch"], "arm64");
    let e = f
        .client
        .run_binary(&bin, &[], &JobSpec::default().field("arch", json!("amd64")))
        .unwrap_err();
    assert!(e.message.contains("built for arm64"), "{}", e.message);
}

#[test]
fn anything_but_a_linux_program_is_refused_before_sending() {
    let f = Fake::new();
    let dir = temp_dir("refuse");
    let cases: [(&str, &[u8], &str); 3] = [
        ("app.exe", b"MZ\x90\x00\x03\x00\x00\x00", "Windows"),
        ("app-mac", &[0xcf, 0xfa, 0xed, 0xfe, 7, 0, 0, 1], "macOS"),
        ("run.sh", b"#!/bin/sh\necho hi\n", "script"),
    ];
    for (name, bytes, what) in cases {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        let e = f
            .client
            .run_binary(&p, &[], &JobSpec::default())
            .unwrap_err();
        assert_eq!(e.code, "invalid_request");
        assert!(e.message.contains(what), "{}", e.message);
        assert!(e.message.contains("build_linux"), "{}", e.message);
    }
    let e = f
        .client
        .run_binary(dir.join("missing"), &[], &JobSpec::default())
        .unwrap_err();
    assert!(e.message.contains("cannot read"), "{}", e.message);
    assert!(f.st().seen.is_empty());
}

#[test]
fn build_linux_needs_a_cargo_project() {
    let dir = temp_dir("nocargo");
    let e = pogoro::build_linux(&dir, "app").unwrap_err();
    assert!(e.message.contains("no Cargo.toml"), "{}", e.message);
}

/// Builds a small Cargo project for Linux and runs it through the fake. Needs
/// the musl target (`rustup target add x86_64-unknown-linux-musl`),
/// cargo-zigbuild or cross: `cargo test -- --ignored`.
#[test]
#[ignore]
fn build_linux_makes_a_static_program_that_run_binary_takes() {
    let dir = temp_dir("build");
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"hello\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("src/main.rs"),
        "fn main() { println!(\"hello from linux\"); }\n",
    )
    .unwrap();
    let path = pogoro::build_linux(&dir, "hello").unwrap();
    assert!(
        path.ends_with("x86_64-unknown-linux-musl/release/hello"),
        "{path:?}"
    );
    let arch = check_linux_binary(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(arch, Arch::Amd64);
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let out = std::process::Command::new(&path).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout), "hello from linux\n");
    }
    let f = Fake::new();
    f.client
        .run_binary(&path, &[], &JobSpec::default())
        .unwrap();
    assert_eq!(f.posts()[0]["arch"], "amd64");
}

#[derive(Debug, Deserialize, PartialEq)]
struct Score {
    accuracy: f64,
    labels: Vec<String>,
}

#[test]
fn invoke_json_reads_the_output_into_a_type() {
    let f = Fake::new();
    f.st().logs.insert(
        "j1".into(),
        "loading the model\n{\"accuracy\": 0.93, \"labels\": [\"cat\"]}\n".into(),
    );
    let s: Score = f
        .client
        .invoke_json(&JobSpec::shell("python score.py"), InvokeOptions::default())
        .unwrap();
    assert_eq!(
        s,
        Score {
            accuracy: 0.93,
            labels: vec!["cat".into()]
        }
    );

    // Not JSON: a decode error naming the job.
    let e = f
        .client
        .invoke_json::<Score>(&JobSpec::shell("echo hi"), InvokeOptions::default())
        .unwrap_err();
    assert_eq!(e.code, "decode");
    assert_eq!(e.details["job_id"], "j2");

    // A failed job: its status, not a decode error.
    f.st().status.insert("j3".into(), "failed".into());
    let e = f
        .client
        .invoke_json::<Value>(&JobSpec::shell("exit 1"), InvokeOptions::default())
        .unwrap_err();
    assert_eq!(e.code, "job_failed");
}

#[test]
fn models_serialize_with_their_wire_names() {
    let job: pogoro::Job =
        serde_json::from_value(json!({"id": "j1", "status": "succeeded", "class": "cpu.m"}))
            .unwrap();
    let r = pogoro::Invocation {
        job,
        output: "hi\n".into(),
        truncated: false,
    };
    let v = serde_json::to_value(&r).unwrap();
    assert_eq!(v["job"]["class"], "cpu.m");
    assert_eq!(v["output"], "hi\n");
    let back: pogoro::Invocation = serde_json::from_value(v).unwrap();
    assert_eq!(back, r);
    assert_eq!(serde_json::to_value(Arch::Arm64).unwrap(), "arm64");
}

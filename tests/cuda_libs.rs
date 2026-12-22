//! CUDA libraries: the table, detection, refusals before submit, and packages
//! for GPU jobs (setup job, cache, prefix). Loopback only.

#![cfg(feature = "blocking")]

mod common;

use std::collections::{BTreeMap, HashMap};

use common::Fake;
use pogoro::auto::{infer, Facts, GpuClass, JobSizeInfo};
use pogoro::cuda_libs::{self, detect, detect_files, gpu_spec, Library};
use pogoro::gpu_setup::{self, add_packages, package_set, setup_job, UNPACK_PREFIX};
use pogoro::{runtime, Gpu, InvokeOptions, JobSpec, RunManyOptions, GPU_REQUIRED};
use serde_json::{json, Map, Value};

fn pytorch() -> &'static str {
    runtime("pytorch").unwrap().image
}

fn shared(name: &str) -> Value {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/shared")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn src(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn ids(libs: &[Library]) -> HashMap<String, Library> {
    libs.iter().map(|l| (l.id.clone(), l.clone())).collect()
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect()
}

const NONE: [&str; 0] = [];

// -- the table ----------------------------------------------------------------

#[test]
fn table_is_pinned_to_the_python_sdk() {
    assert_eq!(
        include_str!("../src/cuda_libs.json"),
        include_str!("shared/cuda_libs.json"),
        "cuda_libs.json changed: copy tests/shared/cuda_libs.json from pogoro-sdk-python into both src/ and tests/shared/ here"
    );
}

#[test]
fn gpu_setup_is_pinned_to_the_python_sdk() {
    let pin = shared("gpu_setup.json");
    let msg =
        "gpu_setup changed: copy tests/shared/gpu_setup.json from pogoro-sdk-python and match it";
    assert_eq!(pin["unpack_prefix"], UNPACK_PREFIX, "{msg}");
    assert_eq!(pin["parts"], json!(gpu_setup::PARTS), "{msg}");
    assert_eq!(pin["pkgs_dir"], gpu_setup::PKGS_DIR, "{msg}");
    assert_eq!(pin["layout"], gpu_setup::LAYOUT, "{msg}");
    assert_eq!(pin["part_bytes"], gpu_setup::PART_BYTES, "{msg}");
    assert_eq!(pin["total_bytes"], gpu_setup::TOTAL_BYTES, "{msg}");
    assert_eq!(pin["artifact_prefix"], gpu_setup::ARTIFACT_PREFIX, "{msg}");
    let ex = &pin["example"];
    let sources: BTreeMap<String, String> = serde_json::from_value(ex["sources"].clone()).unwrap();
    let packages = strings(&ex["packages"]);
    let libs = detect("python video.py", &sources, &packages);
    let got: Vec<&str> = libs.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(json!(got), ex["detected"]);
    let image = ex["image"].as_str().unwrap();
    let ps = package_set(image, &packages, &libs, true, None).unwrap();
    assert_eq!(ps.key(), ex["key"].as_str().unwrap(), "{msg}");
    assert_eq!(ps.packages, strings(&ex["install"]));
    assert_eq!(ps.index_urls, strings(&ex["index_urls"]));
    assert_eq!(json!(ps.artifacts()), ex["artifacts"]);
    assert_eq!(
        Value::Object(setup_job(&ps, "proj-1").unwrap()),
        ex["setup_job"],
        "{msg}"
    );
    // The GPU job: the pytorch runtime on a GPU, with the packages.
    let (img, argv, mut body) = JobSpec::shell("python video.py")
        .runtime("pytorch")
        .build()
        .unwrap();
    body.insert("image".into(), json!(img));
    body.insert("command".into(), json!(argv));
    let gpu = add_packages(&body, &ps, "proj-1", Some("job-setup")).unwrap();
    assert_eq!(Value::Object(gpu), ex["gpu_job"], "{msg}");
}

/// The setup key of the shared example, as every SDK derives it: the
/// SHA-256 of the setup body in canonical JSON (keys sorted, no whitespace,
/// UTF-8).
const EXAMPLE_SETUP_KEY: &str =
    "pgr-setup:3105a0b2f810ab6cbfbd7c91f3288348b53c23ed23f3c45a1a24bac4a7a7eb9f";

#[test]
fn the_setup_key_matches_the_other_sdks() {
    use sha2::Digest;
    let ex = &shared("gpu_setup.json")["example"];
    // serde_json's maps are sorted and its compact form has no whitespace.
    let bytes = serde_json::to_vec(&ex["setup_job"]).unwrap();
    let hex: String = sha2::Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(format!("pgr-setup:{hex}"), EXAMPLE_SETUP_KEY);
    // And the client sends exactly that key for the example's job.
    let f = Fake::new();
    let sources: BTreeMap<String, String> = serde_json::from_value(ex["sources"].clone()).unwrap();
    let mut spec = JobSpec::shell("python video.py")
        .runtime("pytorch")
        .gpu(Gpu::Small)
        .packages(strings(&ex["packages"]));
    for (name, text) in &sources {
        spec = spec.source(name, text);
    }
    f.client.submit(&spec).unwrap();
    assert_eq!(f.setup_keys(), [EXAMPLE_SETUP_KEY]);
    assert_eq!(f.posts()[0], ex["setup_job"]);
    // The coordinator hashes the exact bytes of a keyed body: the setup job
    // is sent as those canonical bytes (what Python's json.dumps(sort_keys=True,
    // separators=(",", ":"), ensure_ascii=False) and JSON.stringify of a sorted
    // value write), and they hash to its key.
    let sent = f.submits()[0].raw.clone();
    assert_eq!(sent, bytes);
    let text = String::from_utf8(sent.clone()).unwrap();
    assert!(text.starts_with("{\"arch\":"), "{text}");
    let hex: String = sha2::Sha256::digest(&sent)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(format!("pgr-setup:{hex}"), EXAMPLE_SETUP_KEY);
}

#[test]
fn canonical_bytes_leave_non_ascii_unescaped() {
    // A package name or index URL with non-ASCII text is sent as UTF-8, not
    // as \u escapes, as the other SDKs write it; control characters are
    // escaped the same way they escape them.
    let v = json!({"b": "é→", "a": "tab\tnl\nnul\u{1}"});
    assert_eq!(
        serde_json::to_string(&v).unwrap(),
        "{\"a\":\"tab\\tnl\\nnul\\u0001\",\"b\":\"é→\"}"
    );
}

#[test]
fn entries_are_well_formed() {
    let raw = shared("cuda_libs.json");
    let libs = cuda_libs::table();
    let mut seen = std::collections::HashSet::new();
    for (lib, entry) in libs.iter().zip(raw["libraries"].as_array().unwrap()) {
        assert!(seen.insert(lib.id.clone()), "{} twice", lib.id);
        assert!(
            ["standin", "native", "none"].contains(&lib.cpu.as_str()),
            "{}",
            lib.id
        );
        assert_eq!(!lib.standin.is_empty(), lib.cpu == "standin", "{}", lib.id);
        assert!(lib.index_url.is_empty() || lib.index_url.starts_with("https://"));
        let e = entry.as_object().unwrap();
        assert!(
            ["imports", "uses", "packages", "files", "commands", "markers"]
                .iter()
                .any(|k| e
                    .get(*k)
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty()))
        );
        for k in e.keys() {
            assert!(
                [
                    "id", "title", "imports", "uses", "packages", "replace", "files", "commands",
                    "markers", "cpu", "standin", "gpu"
                ]
                .contains(&k.as_str()),
                "{} {k}",
                lib.id
            );
        }
    }
    for want in [
        "cupy",
        "numba-cuda",
        "pycuda",
        "dali",
        "tensorrt",
        "onnxruntime-gpu",
        "xformers",
        "flash-attn",
        "bitsandbytes",
        "triton",
        "apex",
        "deepspeed",
        "vllm",
        "cudf",
        "cuml",
        "jax-cuda",
        "tensorflow-gpu",
        "torch-cuda-extension",
        "mmcv-ops",
        "faiss-gpu",
    ] {
        assert!(seen.contains(want), "{want}");
    }
    assert_eq!(libs.len(), seen.len());
}

#[test]
fn no_app_names() {
    // Libraries only: the table names no application.
    assert!(!include_str!("../src/cuda_libs.json")
        .to_lowercase()
        .contains("lightning"));
}

// -- detection ----------------------------------------------------------------

#[test]
fn imports_packages_files_commands_and_calls() {
    let got = ids(&detect(
        "python run.py",
        &src(&[
            (
                "run.py",
                "import cupy as cp\nfrom numba import cuda\nfrom nvidia.dali import fn\nimport pycuda.autoinit\n",
            ),
            ("k/add.cu", "__global__ void add() {}"),
            (
                "requirements.txt",
                "onnxruntime-gpu==1.20  # inference\n-r other.txt\n",
            ),
        ]),
        ["jax[cuda12]"],
    ));
    let mut names: Vec<&str> = got.keys().map(String::as_str).collect();
    names.sort();
    assert_eq!(
        names,
        [
            "cupy",
            "dali",
            "jax-cuda",
            "numba-cuda",
            "onnxruntime-gpu",
            "pycuda",
            "torch-cuda-extension"
        ]
    );
    assert_eq!(got["cupy"].found, ["import cupy"]);
    assert_eq!(got["torch-cuda-extension"].found, ["file add.cu"]);
    assert_eq!(got["onnxruntime-gpu"].found, ["package onnxruntime-gpu"]);
    assert!(got.values().all(|l| l.cuda));
    assert!(ids(&detect(
        "trtexec --onnx=m.onnx --saveEngine=m.engine",
        NONE.map(|x| (x, x)),
        NONE
    ))
    .contains_key("tensorrt"));
    assert!(
        ids(&detect("python run.py", [("models/m.engine", "")], NONE)).contains_key("tensorrt")
    );
    assert!(ids(&detect("vllm serve m", NONE.map(|x| (x, x)), NONE)).contains_key("vllm"));
}

#[test]
fn a_library_that_also_runs_on_cpus_is_not_cuda() {
    let got = ids(&detect(
        "python a.py",
        [("a.py", "import tensorflow as tf\nimport onnxruntime\n")],
        NONE,
    ));
    let mut cuda: Vec<(String, bool)> = got.iter().map(|(k, v)| (k.clone(), v.cuda)).collect();
    cuda.sort();
    assert_eq!(
        cuda,
        [
            ("onnxruntime-gpu".into(), false),
            ("tensorflow-gpu".into(), false)
        ]
    );
    let got = ids(&detect(
        "python a.py",
        [(
            "a.py",
            "import onnxruntime as o\no.InferenceSession('m', providers=['CUDAExecutionProvider'])",
        )],
        NONE,
    ));
    assert!(got["onnxruntime-gpu"].cuda);
    assert!(detect(
        "python a.py",
        [("a.py", "import numpy\nimport torch\n")],
        NONE
    )
    .is_empty());
}

#[test]
fn command_line_python_and_notebooks() {
    assert!(ids(&detect(
        "python -c 'import xformers.ops as x'",
        NONE.map(|x| (x, x)),
        NONE
    ))
    .contains_key("xformers"));
    let nb = json!({"cells": [{"cell_type": "code", "source": ["import flash_attn\n", "x = 1\n"]},
                              {"cell_type": "markdown", "source": "import tensorrt"}]})
    .to_string();
    let got = detect(
        "jupyter nbconvert --execute a.ipynb",
        [("a.ipynb", nb)],
        NONE,
    );
    assert_eq!(
        got.iter().map(|l| l.id.as_str()).collect::<Vec<_>>(),
        ["flash-attn"]
    );
}

#[test]
fn reads_paths_with_caps() {
    let tmp = std::env::temp_dir().join(format!("pgr-cuda-libs-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut paths = vec![];
    for i in 0..cuda_libs::MAX_TEXTS + 4 {
        let p = tmp.join(format!("m{i:02}.py"));
        let text = if i == cuda_libs::MAX_TEXTS + 2 {
            "import cupy\n"
        } else {
            "x = 1\n"
        };
        std::fs::write(&p, text).unwrap();
        paths.push(p);
    }
    let big = tmp.join("a_big.py");
    std::fs::write(
        &big,
        format!("{}\nimport pycuda\n", "#".repeat(cuda_libs::MAX_TEXT_BYTES)),
    )
    .unwrap();
    let mut all = vec![big];
    all.extend(paths.iter().cloned());
    let none = detect_files("python a.py", &all, NONE);
    let last = detect_files("python a.py", &paths[paths.len() - 3..], NONE);
    // Sources passed as text are capped the same way.
    let mut texts = BTreeMap::new();
    for p in &all {
        texts.insert(
            p.to_string_lossy().into_owned(),
            std::fs::read_to_string(p).unwrap(),
        );
    }
    let as_text = detect("python a.py", &texts, NONE);
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(none.is_empty(), "{none:?}");
    assert_eq!(
        last.iter().map(|l| l.id.as_str()).collect::<Vec<_>>(),
        ["cupy"]
    );
    assert!(as_text.is_empty(), "{as_text:?}");
}

#[test]
fn gpu_spellings() {
    for (spec, want) in [
        ("cupy==13.3", "cupy-cuda12x==13.3"),
        ("cupy-cuda11x", "cupy-cuda12x"),
        ("onnxruntime>=1.18", "onnxruntime-gpu>=1.18"),
        ("jax", "jax[cuda12]"),
        ("jax[cuda12]==0.4.30", "jax[cuda12]==0.4.30"),
        ("tensorflow==2.17", "tensorflow[and-cuda]==2.17"),
        ("nvidia-dali", "nvidia-dali-cuda120"),
        ("faiss-cpu", "faiss-gpu-cu12"),
        ("numpy==2.1", "numpy==2.1"),
        ("torch", "torch"),
    ] {
        assert_eq!(gpu_spec(spec), want, "{spec}");
    }
}

// -- packages for GPU jobs ----------------------------------------------------

#[test]
fn a_runtime_image_gets_missing_libraries_with_their_index() {
    let libs = detect(
        "python v.py",
        [(
            "v.py",
            "import cupy\nimport triton\nfrom nvidia.dali import fn\n",
        )],
        NONE,
    );
    let own = ["opencv-python-headless".to_string()];
    let ps = package_set(pytorch(), &own, &libs, true, None).unwrap();
    assert_eq!(
        ps.packages,
        [
            "opencv-python-headless",
            "cupy-cuda12x",
            "nvidia-dali-cuda120"
        ]
    );
    assert_eq!(ps.index_urls, ["https://pypi.nvidia.com"]);
    assert!(ps.hosts.contains(&"pypi.nvidia.com".to_string()));
    // Your own image is assumed to have what it imports.
    assert!(package_set("me/img:1", &[], &libs, false, None).is_none());
    let triton = detect("python -c 'import triton'", NONE.map(|x| (x, x)), NONE);
    assert!(package_set(pytorch(), &[], &triton, true, None).is_none());
    // A library you list keeps your spelling, in its CUDA build.
    let ps2 = package_set(pytorch(), &["cupy==13.3".to_string()], &libs, true, None).unwrap();
    assert_eq!(ps2.packages, ["cupy-cuda12x==13.3", "nvidia-dali-cuda120"]);
    assert_ne!(ps.key(), ps2.key());
    assert_eq!(
        ps.key(),
        package_set(pytorch(), &own, &libs, true, None)
            .unwrap()
            .key()
    );
}

#[test]
fn setup_job_and_gpu_job() {
    let pkgs = ["flash-attn".to_string()];
    let ps = package_set(
        pytorch(),
        &pkgs,
        &detect("x", NONE.map(|x| (x, x)), &pkgs),
        true,
        None,
    )
    .unwrap();
    let setup = setup_job(&ps, "p1").unwrap();
    assert_eq!(
        (
            &setup["image"],
            &setup["network"],
            &setup["arch"],
            &setup["project_id"]
        ),
        (
            &json!(pytorch()),
            &json!("egress-allowlist"),
            &json!("amd64"),
            &json!("p1")
        )
    );
    assert!(setup["egress_allow"]
        .as_array()
        .unwrap()
        .contains(&json!("github.com")));
    assert!(setup["command"][2]
        .as_str()
        .unwrap()
        .contains("--no-build-isolation"));
    let outs: Vec<&Value> = setup["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| &o["artifact"])
        .collect();
    assert_eq!(json!(outs), json!(ps.artifacts()));
    let body: Map<String, Value> = serde_json::from_value(json!({
        "image": pytorch(), "class": "gpu.s", "command": ["python", "it's.py"],
        "inputs": [{"artifact": "data", "path": "/work/in/d"}]}))
    .unwrap();
    let gpu = add_packages(&body, &ps, "p1", Some("j0")).unwrap();
    assert_eq!(gpu["after"], json!(["j0"]));
    let paths: Vec<&Value> = gpu["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| &i["path"])
        .collect();
    assert_eq!(
        json!(paths),
        json!(["/work/in/d", gpu_setup::PARTS[0], gpu_setup::PARTS[1]])
    );
    let line = gpu["command"][2].as_str().unwrap();
    assert!(line.starts_with(UNPACK_PREFIX));
    assert!(line.ends_with("exec 'python' 'it'\"'\"'s.py'"), "{line}");
    let mut other = body.clone();
    other.insert("project_id".into(), json!("p2"));
    assert!(add_packages(&other, &ps, "p1", None).is_err());
}

#[cfg(unix)]
#[test]
fn prefix_unpacks_in_a_real_shell() {
    // Pack a site-packages directory the way the setup job leaves it, then run
    // the GPU job's prefix and import from it.
    let has = |c: &str| {
        std::process::Command::new("sh")
            .args(["-c", &format!("command -v {c}")])
            .output()
            .is_ok_and(|o| o.status.success())
    };
    if !has("python3") || !has("tar") {
        eprintln!("skipped: needs python3 and tar");
        return;
    }
    // The prefix is for the GNU tar of Linux images: bsdtar (macOS, the BSDs)
    // reads empty input as an empty archive, so the "missing parts" check
    // below cannot fail there.
    let bsdtar = std::process::Command::new("tar")
        .arg("--version")
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("bsdtar"));
    if bsdtar {
        eprintln!("skipped: needs GNU tar (this tar is bsdtar)");
        return;
    }
    let t = std::env::temp_dir().join(format!("pgr-gpu-setup-{}", std::process::id()));
    let site = t.join("pkgs/lib/python3.99/site-packages");
    std::fs::create_dir_all(site.join("pgrdemo")).unwrap();
    std::fs::create_dir_all(site.join("nvidia/fakelib/lib")).unwrap();
    std::fs::create_dir_all(t.join("out")).unwrap();
    std::fs::create_dir_all(t.join("drv")).unwrap();
    std::fs::create_dir_all(t.join("bin")).unwrap();
    std::fs::write(site.join("pgrdemo/__init__.py"), "VALUE = 42\n").unwrap();
    std::fs::write(t.join("drv/libcuda.so.1"), "").unwrap();
    std::os::unix::fs::symlink(
        String::from_utf8(
            std::process::Command::new("sh")
                .args(["-c", "command -v python3"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim(),
        t.join("bin/python"),
    )
    .unwrap();
    let d = t.display();
    let pack = format!("cd {d}/pkgs && tar -czf {d}/out/part0 . && : > {d}/out/part1");
    assert!(std::process::Command::new("sh")
        .args(["-c", &pack])
        .status()
        .unwrap()
        .success());
    let prefix = UNPACK_PREFIX
        .replace(gpu_setup::PKGS_DIR, &format!("{d}/unpacked"))
        .replace(gpu_setup::PARTS[0], &format!("{d}/out/part0"))
        .replace(gpu_setup::PARTS[1], &format!("{d}/out/part1"));
    let run = |line: &str| {
        std::process::Command::new("sh")
            .args(["-c", line])
            .env(
                "PATH",
                format!("{d}/bin:{}", std::env::var("PATH").unwrap()),
            )
            .env("LD_LIBRARY_PATH", format!("{d}/drv"))
            .env_remove("PYTHONPATH")
            .output()
            .unwrap()
    };
    let out = run(&format!(
        "{prefix}python -c 'import os, pgrdemo; print(pgrdemo.VALUE); print(os.environ[\"LD_LIBRARY_PATH\"])'"
    ));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    // Missing parts stop the job before the command runs.
    let again = run(&format!("{prefix}echo ran"));
    let _ = std::fs::remove_dir_all(&t);
    assert!(out.status.success(), "{stderr}");
    let mut lines = stdout.lines();
    assert_eq!(lines.next(), Some("42"));
    let ld: Vec<&str> = lines.next().unwrap().split(':').collect();
    assert_eq!(
        ld[0],
        format!("{d}/drv"),
        "the driver's directory stays first"
    );
    assert!(ld[1].ends_with("nvidia/fakelib/lib"), "{ld:?}");
    assert!(!again.status.success());
    assert!(!String::from_utf8_lossy(&again.stdout).contains("ran"));
    assert!(String::from_utf8_lossy(&again.stderr).contains("could not be unpacked"));
}

// -- the client ---------------------------------------------------------------

fn refuse_gpu(f: &Fake) {
    f.st().refuse = Some(Box::new(|b| {
        b.get("class").map(|_| {
            (
                403,
                json!({"code": "identity_required", "message": "GPU classes need a verified account"}),
            )
        })
    }));
}

fn classes(f: &Fake) -> Vec<Value> {
    f.posts()
        .iter()
        .map(|p| p.get("class").cloned().unwrap_or(Value::Null))
        .collect()
}

fn line(body: &Value) -> &str {
    body["command"][2].as_str().unwrap_or("")
}

#[test]
fn a_cpu_job_with_a_gpu_only_library_is_refused_before_submit() {
    let f = Fake::new();
    let spec = JobSpec::shell("python a.py").source("a.py", "import pycuda.autoinit\n");
    for s in [spec.clone().emulate_gpu(true), spec.gpu_enabled(true)] {
        let e = f.client.submit(&s).unwrap_err();
        assert_eq!(e.code, GPU_REQUIRED);
        assert!(
            e.message.contains("PyCUDA (import pycuda)"),
            "{}",
            e.message
        );
        assert!(e.message.contains(".gpu("), "{}", e.message);
        assert_eq!(e.details["libraries"], json!(["pycuda"]));
    }
    let e = f
        .client
        .submit(&JobSpec::shell("trtexec --loadEngine=m.engine").emulate_gpu(true))
        .unwrap_err();
    assert_eq!(e.code, GPU_REQUIRED);
    let auto = JobSpec::shell("python a.py")
        .auto()
        .emulate_gpu(true)
        .packages(["vllm"]);
    let e = f
        .client
        .submit_with(&auto, Some(Box::new(|_| true)))
        .unwrap_err();
    assert_eq!(e.code, GPU_REQUIRED);
    assert!(f.posts().is_empty());
    // A stand-in, or a library that runs on CPUs, is fine.
    f.client
        .submit(
            &JobSpec::shell("python a.py")
                .emulate_gpu(true)
                .source("a.py", "import cupy\nimport tensorflow\n"),
        )
        .unwrap();
    assert_eq!(f.posts().len(), 1);
}

#[test]
fn a_refused_gpu_does_not_fall_back_to_a_crash() {
    let f = Fake::new();
    f.st().gpu = true;
    refuse_gpu(&f);
    let e = f
        .client
        .submit(
            &JobSpec::shell("python a.py")
                .gpu_enabled(true)
                .source("a.py", "import tensorrt\n"),
        )
        .unwrap_err();
    assert_eq!(e.code, GPU_REQUIRED);
    assert!(e.message.contains("refused"), "{}", e.message);
    // The setup job (TensorRT for the GPU job) is left running (setup jobs
    // are never cancelled); no CPU job is sent.
    assert_eq!(classes(&f), [Value::Null, json!("gpu.s")]);
    assert!(f.st().cancelled.is_empty());
}

#[test]
fn a_gpu_job_with_packages_gets_a_setup_job_then_reuses_it() {
    let f = Fake::new();
    let spec = JobSpec::shell("python v.py")
        .gpu(Gpu::Small)
        .packages(["onnxruntime"])
        .source("v.py", "import cupy\nimport onnxruntime\n");
    let job = f.client.submit(&spec).unwrap();
    let p = f.posts();
    let (setup, gpu) = (&p[0], &p[1]);
    assert_eq!(job.setup_job, "j1");
    assert_eq!(
        (&setup["image"], &setup["network"], &setup["project_id"]),
        (
            &json!(pytorch()),
            &json!("egress-allowlist"),
            &json!("proj-1")
        )
    );
    assert!(setup.get("class").is_none());
    assert!(
        line(setup).contains("'onnxruntime-gpu' 'cupy-cuda12x'"),
        "{}",
        line(setup)
    );
    assert_eq!(
        (&gpu["class"], &gpu["image"]),
        (&json!("gpu.s"), &json!(pytorch()))
    );
    assert_eq!(gpu["after"], json!(["j1"]));
    assert!(gpu.get("network").is_none());
    let ins: Vec<&Value> = gpu["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| &i["artifact"])
        .collect();
    let outs: Vec<&Value> = setup["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| &o["artifact"])
        .collect();
    assert_eq!(ins, outs);
    assert!(line(gpu).starts_with(UNPACK_PREFIX));
    assert!(line(gpu).ends_with("python v.py"));
    // Written before: no setup job, no wait.
    let names: Vec<String> = outs
        .iter()
        .map(|o| o.as_str().unwrap().to_string())
        .collect();
    {
        let mut s = f.st();
        s.posts.clear();
        s.artifacts.insert(names[0].clone(), 206);
        s.artifacts.insert(names[1].clone(), 416); // the empty second part
    }
    let job = f.client.submit(&spec).unwrap();
    let p2 = f.posts();
    assert_eq!(p2.len(), 1);
    assert_eq!(job.setup_job, "");
    assert!(p2[0].get("after").is_none());
    assert_eq!(p2[0]["inputs"], gpu["inputs"]);
    let ranges: Vec<Option<String>> = f
        .st()
        .seen
        .iter()
        .filter(|s| s.path.starts_with("/blob/"))
        .map(|s| s.range.clone())
        .collect();
    let one = Some("bytes=0-0".to_string());
    assert_eq!(ranges, [one.clone(), one]);
    // Listed but never written (its job failed): set up again.
    {
        let mut s = f.st();
        s.posts.clear();
        s.artifacts.insert(names[0].clone(), 404);
        s.status.insert("j1".into(), "failed".into());
    }
    f.client.submit(&spec).unwrap();
    assert_eq!(f.posts().len(), 2);
}

#[test]
fn a_gpu_job_without_packages_is_unchanged() {
    let f = Fake::new();
    f.client
        .submit(&JobSpec::shell("python t.py").gpu(Gpu::Small))
        .unwrap();
    let p = f.posts();
    assert_eq!(p.len(), 1);
    assert_eq!(p[0]["command"], json!(["sh", "-c", "python t.py"]));
    assert!(p[0].get("inputs").is_none());
}

#[test]
fn the_cuda_runtime_cannot_take_packages() {
    let f = Fake::new();
    let e = f
        .client
        .submit(&JobSpec::shell("./bench").runtime("cuda").packages(["cupy"]))
        .unwrap_err();
    assert_eq!(e.code, "invalid_request");
    assert!(e.message.contains("cupy-cuda12x"), "{}", e.message);
    assert!(f.posts().is_empty());
    // A spec still refuses packages on a GPU when built by itself.
    assert!(JobSpec::shell("x")
        .gpu(Gpu::Small)
        .packages(["cupy"])
        .build()
        .is_err());
}

#[test]
fn gpu_enabled_with_packages_tries_the_gpu() {
    let f = Fake::new();
    f.st().gpu = true;
    let spec = JobSpec::shell("python a.py")
        .gpu_enabled(true)
        .packages(["cupy"]);
    let job = f.client.submit(&spec).unwrap();
    let p = f.posts();
    assert_eq!(p.len(), 2);
    assert_eq!(p[1]["class"], "gpu.s");
    assert_eq!((job.fallback.as_str(), job.setup_job.as_str()), ("", "j1"));
    // Refused: the setup job is left running (its output is the package
    // cache) and the job runs on CPUs, installing its packages itself.
    let f = Fake::new();
    f.st().gpu = true;
    refuse_gpu(&f);
    let job = f.client.submit(&spec).unwrap();
    let p = f.posts();
    assert_eq!(p.len(), 3);
    assert!(f.st().cancelled.is_empty());
    assert!(line(&p[2]).contains("'cupy'"), "{}", line(&p[2]));
    assert!(p[2]["env"]["PGR_ACCEL_SHIM"].is_string());
    assert!(job.fallback.contains("refused"), "{}", job.fallback);
    assert_eq!(job.setup_job, "");
}

#[test]
fn auto_picks_a_gpu_for_a_cuda_library_and_installs_it() {
    let f = Fake::new();
    f.st().gpu = true;
    let spec = JobSpec::shell("python v.py")
        .auto()
        .gpu_enabled(true)
        .source("v.py", "from nvidia.dali import pipeline_def\n");
    let job = f
        .client
        .submit_with(&spec, Some(Box::new(|_| true)))
        .unwrap();
    let p = f.posts();
    assert_eq!(p.len(), 2);
    assert_eq!(
        (&p[1]["class"], &p[1]["image"]),
        (&json!("gpu.s"), &json!(pytorch()))
    );
    assert!(line(&p[0]).contains("nvidia-dali-cuda120"));
    assert!(line(&p[0]).contains("https://pypi.nvidia.com"));
    assert_eq!(job.setup_job, "j1");
}

#[test]
fn invoke_and_run_many_show_why_the_setup_failed() {
    let f = Fake::new();
    {
        let mut s = f.st();
        s.status.insert("j1".into(), "failed".into());
        s.status.insert("j2".into(), "failed".into());
        s.logs.insert(
            "j1".into(),
            "pogoro: the packages take 900 MiB packed\n".into(),
        );
    }
    let spec = JobSpec::shell("python v.py")
        .gpu(Gpu::Small)
        .packages(["tensorflow"]);
    let r = f
        .client
        .invoke(
            &spec,
            InvokeOptions {
                timeout: std::time::Duration::from_secs(5),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!r.ok());
    assert_eq!(r.job.setup_job, "j1");
    assert!(
        r.output.starts_with("pogoro: the setup job j1"),
        "{}",
        r.output
    );
    assert!(r.output.contains("900 MiB"));
    assert!(r.output.ends_with("out j2\n"));
    {
        let mut s = f.st();
        s.status.insert("j3".into(), "failed".into());
        s.status.insert("j4".into(), "failed".into());
        s.logs.insert("j3".into(), "no space\n".into());
    }
    let rs = f
        .client
        .run_many(&[spec], RunManyOptions::default())
        .unwrap();
    assert!(
        rs[0].output.starts_with("pogoro: the setup job j3"),
        "{}",
        rs[0].output
    );
}

// -- Auto ---------------------------------------------------------------------

#[test]
fn table_libraries_pick_a_gpu_in_auto() {
    let bounds = JobSizeInfo {
        max_cpu: 16,
        min_ram_mb: 128,
        max_ram_mb: 65536,
        ram_step_mb: 64,
        ..Default::default()
    };
    let gpu = [GpuClass {
        name: "gpu.s".into(),
        price_per_tick_micros: 1667,
        ..Default::default()
    }];
    let plan = |cmd: &str, path: &str, text: &str| {
        infer(
            &Facts {
                command: cmd.into(),
                texts: src(&[(path, text)]),
                ..Default::default()
            },
            &bounds,
            &gpu,
        )
    };
    for (cmd, path, text) in [
        ("python v.py", "v.py", "import nvidia.dali.fn as fn"),
        (
            "python s.py",
            "s.py",
            "from xformers.ops import memory_efficient_attention",
        ),
    ] {
        let p = plan(cmd, path, text);
        assert_eq!(
            (p.job_class.as_str(), p.reasons.clone()),
            ("gpu.s", vec!["gpu".to_string()]),
            "{cmd}"
        );
    }
    assert_eq!(
        plan("python s.py", "s.py", "import tensorflow").job_class,
        ""
    );
}

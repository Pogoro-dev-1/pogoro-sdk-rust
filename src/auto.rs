//! Auto job size: pick the runtime, CPUs, memory and (for CUDA code) a GPU class
//! from the job itself.
//!
//! The rules are the same in every Pogoro SDK and in the desktop app;
//! `tests/shared/auto_cases.json` (the shared cases every SDK checks)
//! pins them. Auto only fills what
//! the [`crate::JobSpec`] left unset.
//!
//! ```
//! use pogoro::auto::{infer, Facts};
//! let plan = infer(&Facts { command: "python -c 'import pandas'".into(), ..Default::default() }, &Default::default(), &[]);
//! assert_eq!((plan.runtime.as_str(), plan.cpu, plan.ram_mb), ("datascience", 2, 4096));
//! ```

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::models::format_usd;

/// A GPU class the coordinator prices publicly (GET /v1/job-size `gpu_classes`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct GpuClass {
    pub name: String,
    pub price_per_tick_micros: i64,
    #[serde(default)]
    pub min_gpu_count: i64,
    #[serde(default)]
    pub min_vram_mb: i64,
}

/// GET /v1/job-size: the coordinator's size bounds and prices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct JobSizeInfo {
    #[serde(default)]
    pub max_cpu: i64,
    #[serde(default)]
    pub min_ram_mb: i64,
    #[serde(default)]
    pub max_ram_mb: i64,
    #[serde(default)]
    pub ram_step_mb: i64,
    #[serde(default)]
    pub max_parts: i64,
    #[serde(default)]
    pub cpu_price_per_hour_micros: i64,
    #[serde(default)]
    pub ram_price_per_gb_hour_micros: i64,
    #[serde(default)]
    pub tick_seconds: i64,
    #[serde(default)]
    pub currency: String,
    #[serde(default)]
    pub gpu_classes: Vec<GpuClass>,
}

/// One input file and its size in bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct File {
    pub path: String,
    #[serde(default)]
    pub size: i64,
}

/// What Auto reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct Facts {
    /// The shell line, or the argument list joined with spaces.
    #[serde(default)]
    pub command: String,
    #[serde(default)]
    pub files: Vec<File>,
    /// Source files and manifests by path. Only scanned.
    #[serde(default)]
    pub texts: BTreeMap<String, String>,
    #[serde(default)]
    pub packages: Vec<String>,
    /// The job installs packages at start or has network access.
    #[serde(default)]
    pub installs: bool,
    #[serde(default)]
    pub data_bytes: i64,
    #[serde(default)]
    pub default_runtime: String,
}

/// An Auto pick's price, in micros of `currency` (1,000,000 = $1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Estimate {
    pub tick_micros: i64,
    pub hourly_micros: i64,
    pub max_micros: i64,
    pub timeout_s: i64,
    pub tick_seconds: i64,
    pub currency: String,
}

/// What Auto picked. `job_class` is a GPU class (cpu and ram_mb are then 0).
/// `reasons` and `problems` are stable codes; [`AutoPlan::describe`] puts them in words.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AutoPlan {
    pub runtime: String,
    pub job_class: String,
    pub cpu: i64,
    pub ram_mb: i64,
    pub reasons: Vec<String>,
    pub problems: Vec<String>,
    pub install: Vec<String>,
    /// None when the chosen class has no public price.
    pub estimate: Option<Estimate>,
    /// The image the job is submitted with, once explicit settings are applied.
    pub image: String,
    /// The POST /v1/jobs body that is sent.
    pub body: serde_json::Map<String, serde_json::Value>,
}

impl AutoPlan {
    /// One line for the pick and its price, then a line per reason or problem.
    pub fn describe(&self) -> String {
        let size = if self.job_class.is_empty() {
            format!(
                "{} CPU{}, {} memory",
                self.cpu,
                if self.cpu == 1 { "" } else { "s" },
                gib(self.ram_mb)
            )
        } else {
            format!("GPU class {}", self.job_class)
        };
        let where_ = if self.image.is_empty() {
            &self.runtime
        } else {
            &self.image
        };
        let mut line = format!("pogoro auto: {size}, {where_}");
        match &self.estimate {
            None => line.push_str(
                "; the coordinator publishes no price for this class, so none can be shown",
            ),
            Some(e) => line.push_str(&format!(
                "; about {}/hour, up to {} if it runs the full {}",
                format_usd(e.hourly_micros),
                format_usd(e.max_micros),
                duration(e.timeout_s)
            )),
        }
        for r in &self.reasons {
            line.push_str("\n  ");
            line.push_str(describe_reason(r));
        }
        for p in &self.problems {
            line.push_str("\n  ");
            line.push_str(describe_problem(p));
        }
        line
    }
}

fn gib(mb: i64) -> String {
    if mb % 1024 == 0 {
        format!("{} GiB", mb / 1024)
    } else {
        format!("{:.2} GiB", mb as f64 / 1024.0)
    }
}

fn duration(s: i64) -> String {
    if s % 3600 == 0 {
        format!("{} hour{}", s / 3600, if s == 3600 { "" } else { "s" })
    } else if s % 60 == 0 {
        format!("{} minutes", s / 60)
    } else {
        format!("{s} seconds")
    }
}

pub fn describe_reason(code: &str) -> &str {
    match code {
        "gpu" => "the code uses CUDA, so a GPU class (GPU jobs have no network and need a verified account)",
        "torch" => "uses PyTorch, so the pytorch runtime",
        "data_science" => "uses NumPy, pandas or similar: 2 CPUs, 4 GiB",
        "ml" => "runs a model on the CPU: 4 CPUs, 8 GiB",
        "parallel" => "runs work in parallel: at least 4 CPUs",
        "data" => "memory raised to hold the input data twice, plus 1 GiB",
        "cpu_capped" => "CPUs capped at the coordinator's limit",
        "ram_capped" => "memory capped at the coordinator's limit",
        "cuda_fallback" => "the code uses CUDA but no GPU fits, so it runs on CPUs through the CUDA fallback",
        other => other,
    }
}

pub fn describe_problem(code: &str) -> &str {
    match code {
        "gpu_needs_network" => "the code uses CUDA, but the job installs packages and GPU jobs have no network; kept on CPUs (use an image with the packages, and .gpu(...))",
        "gpu_unpriced" => "the code uses CUDA, but the coordinator publishes no GPU price; kept on CPUs (set .gpu(...) to ask for one anyway)",
        "data_exceeds_max_ram" => "the input data needs more memory than the largest size; picked the largest",
        other => other,
    }
}

const TORCH: &[&str] = &["torch", "torchvision", "torchaudio"];
const ML: &[&str] = &["tensorflow", "jax", "jaxlib", "keras", "transformers"];
const DS: &[&str] = &[
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib",
    "polars",
    "seaborn",
    "statsmodels",
    "pyarrow",
];
const PARALLEL: &[&str] = &["multiprocessing", "joblib", "concurrent", "ray", "dask"];
const GPU_MODS: &[&str] = &["cupy", "pycuda"];
const PYTHON_TOOLS: &[&str] = &["pip", "pip3", "pytest", "jupyter", "uv", "poetry"];
const NODE_TOOLS: &[&str] = &["node", "nodejs", "npm", "npx", "yarn", "pnpm"];
const PYTHON_FILES: &[&str] = &["requirements.txt", "pyproject.toml", "setup.py", "pipfile"];
const CUDA_MARKERS: &[&str] = &[".cuda(", "torch.cuda", "'cuda", "\"cuda", "nvidia-smi"];
const PARALLEL_MARKERS: &[&str] = &[
    "n_jobs=-1",
    "worker_threads",
    "nproc",
    "xargs -p",
    "make -j",
];
const MIB: i64 = 1 << 20;

/// The rule set. `bounds` and `gpu_classes` are GET /v1/job-size fields; with no
/// GPU class Auto never picks a GPU.
pub fn infer(f: &Facts, bounds: &JobSizeInfo, gpu_classes: &[GpuClass]) -> AutoPlan {
    let cmd = f.command.to_lowercase();
    let lang = language(&cmd, &f.files, &f.texts);
    let mods = modules(&cmd, &f.texts, &f.packages);
    let mut scan = cmd.clone();
    for t in f.texts.values() {
        scan.push('\n');
        scan.push_str(&t.to_lowercase());
    }
    let has = |group: &[&str]| mods.iter().any(|m| group.contains(&m.as_str()));
    let (torch, ml, ds) = (has(TORCH), has(ML), has(DS));
    let parallel = has(PARALLEL) || PARALLEL_MARKERS.iter().any(|m| scan.contains(m));
    let mut cuda = has(GPU_MODS) || CUDA_MARKERS.iter().any(|m| scan.contains(m));
    for p in &f.packages {
        let lp = p.to_lowercase();
        if pkg_name(&lp).starts_with("cupy") || lp.contains("[cuda") {
            cuda = true;
        }
    }
    if !cuda {
        // A library that only runs with CUDA (cuda_libs.json): its import,
        // package, file (*.cu, TensorRT engines), command or call.
        let mut paths: Vec<String> = f.texts.keys().cloned().collect();
        for file in &f.files {
            if !f.texts.contains_key(&file.path) {
                paths.push(file.path.clone());
            }
        }
        paths.sort();
        let texts = f
            .texts
            .iter()
            .take(crate::cuda_libs::MAX_TEXTS)
            .map(|(p, t)| (p.clone(), t.clone()))
            .collect();
        cuda = crate::cuda_libs::detect_in(&f.command, &paths, texts, &f.packages)
            .iter()
            .any(|lib| lib.cuda);
    }
    let installs = f.installs || !f.packages.is_empty();

    let mut plan = AutoPlan::default();
    if cuda {
        if installs {
            plan.problems.push("gpu_needs_network".into());
        } else if gpu_classes.is_empty() {
            plan.problems.push("gpu_unpriced".into());
        } else {
            plan.job_class = pick_gpu(gpu_classes);
            plan.runtime = if lang == "python" || torch {
                "pytorch"
            } else {
                "cuda"
            }
            .into();
            plan.reasons.push("gpu".into());
            if torch {
                plan.reasons.push("torch".into());
            }
            return plan;
        }
    }
    plan.runtime = if torch {
        plan.reasons.push("torch".into());
        "pytorch".into()
    } else if lang == "python" && ds && !installs {
        "datascience".into()
    } else if lang == "python" || lang == "node" {
        lang.into()
    } else if f.default_runtime.is_empty() {
        "python".into()
    } else {
        f.default_runtime.clone()
    };
    if ds {
        plan.install = mods
            .iter()
            .filter(|m| DS.contains(&m.as_str()))
            .map(|m| {
                if m == "sklearn" {
                    "scikit-learn".to_string()
                } else {
                    m.clone()
                }
            })
            .collect();
    }

    let (mut cpu, mut ram) = (1i64, 2048i64);
    if ds {
        (cpu, ram) = (2, 4096);
        plan.reasons.push("data_science".into());
    }
    if torch || ml {
        (cpu, ram) = (4, 8192);
        plan.reasons.push("ml".into());
    }
    if parallel {
        (cpu, ram) = (cpu.max(4), ram.max(4096));
        plan.reasons.push("parallel".into());
    }
    let mut data = i128::from(f.data_bytes.max(0));
    for file in &f.files {
        data += i128::from(file.size.max(0));
    }
    let mut data_need = 0i64;
    if data > 0 {
        let mib = i128::from(MIB);
        data_need = 1024 + ((2 * data + mib - 1) / mib) as i64;
        if data_need > ram {
            ram = data_need;
            plan.reasons.push("data".into());
        }
    }
    let step = if bounds.ram_step_mb > 0 {
        bounds.ram_step_mb
    } else {
        64
    };
    if bounds.max_cpu > 0 && cpu > bounds.max_cpu {
        cpu = bounds.max_cpu;
        plan.reasons.push("cpu_capped".into());
    }
    ram = round_up(ram, step);
    if bounds.min_ram_mb > 0 && ram < bounds.min_ram_mb {
        ram = round_up(bounds.min_ram_mb, step);
    }
    if bounds.max_ram_mb > 0 && ram > bounds.max_ram_mb {
        ram = bounds.max_ram_mb / step * step;
        plan.reasons.push("ram_capped".into());
        if data_need > bounds.max_ram_mb {
            plan.problems.push("data_exceeds_max_ram".into());
        }
    }
    plan.cpu = cpu;
    plan.ram_mb = ram;
    plan
}

fn pick_gpu(classes: &[GpuClass]) -> String {
    if classes.iter().any(|c| c.name == "gpu.s") {
        return "gpu.s".into();
    }
    classes
        .iter()
        .min_by(|a, b| (a.price_per_tick_micros, &a.name).cmp(&(b.price_per_tick_micros, &b.name)))
        .map(|c| c.name.clone())
        .unwrap_or_default()
}

fn round_up(v: i64, step: i64) -> i64 {
    (v + step - 1) / step * step
}

fn words(cmd: &str) -> impl Iterator<Item = &str> {
    cmd.split(|c: char| " \t\n\r;&|()<>'\"`".contains(c))
        .filter(|w| !w.is_empty())
}

fn is_python(w: &str) -> bool {
    w.strip_prefix("python")
        .is_some_and(|rest| rest.chars().all(|c| c.is_ascii_digit() || c == '.'))
}

fn base_name(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

fn language(cmd: &str, files: &[File], texts: &BTreeMap<String, String>) -> &'static str {
    for w in words(cmd) {
        let base = base_name(w);
        if is_python(base) || PYTHON_TOOLS.contains(&base) || base.ends_with(".py") {
            return "python";
        }
        if NODE_TOOLS.contains(&base) || [".js", ".mjs", ".cjs"].iter().any(|e| base.ends_with(e)) {
            return "node";
        }
    }
    let mut node = false;
    for p in files
        .iter()
        .map(|f| f.path.as_str())
        .chain(texts.keys().map(String::as_str))
    {
        let base = base_name(p).to_lowercase();
        if base.ends_with(".py") || PYTHON_FILES.contains(&base.as_str()) {
            return "python";
        }
        if base == "package.json"
            || [".js", ".mjs", ".cjs", ".ts"]
                .iter()
                .any(|e| base.ends_with(e))
        {
            node = true;
        }
    }
    if node {
        "node"
    } else {
        ""
    }
}

fn modules(cmd: &str, texts: &BTreeMap<String, String>, packages: &[String]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    scan_imports(&cmd.replace(['\'', '"'], "\n"), &mut out);
    for (path, text) in texts {
        let lower = path.to_lowercase();
        if lower.ends_with(".py") {
            scan_imports(&text.to_lowercase(), &mut out);
        } else if base_name(&lower) == "requirements.txt" {
            for line in text.to_lowercase().split('\n') {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') || line.starts_with('-') {
                    continue;
                }
                add_package(line, &mut out);
            }
        }
    }
    for p in packages {
        add_package(&p.to_lowercase(), &mut out);
    }
    out
}

fn scan_imports(text: &str, out: &mut BTreeSet<String>) {
    for stmt in text.split(['\n', ';']) {
        let stmt = stmt.trim();
        if let Some(rest) = stmt.strip_prefix("import ") {
            for part in rest.split(',') {
                if let Some(name) = top_module(part) {
                    out.insert(name);
                }
            }
        } else if let Some(rest) = stmt.strip_prefix("from ") {
            if let Some(name) = top_module(rest) {
                out.insert(name);
            }
        }
    }
}

fn top_module(s: &str) -> Option<String> {
    let s = s.trim();
    let s = s.split([' ', '.', '\t']).next().unwrap_or("");
    let ident = !s.is_empty()
        && s.char_indices()
            .all(|(i, c)| c == '_' || c.is_ascii_lowercase() || (i > 0 && c.is_ascii_digit()));
    ident.then(|| s.to_string())
}

fn add_package(spec: &str, out: &mut BTreeSet<String>) {
    let name = pkg_name(spec);
    if name.is_empty() {
        return;
    }
    if name == "scikit-learn" {
        out.insert("sklearn".into());
    }
    out.insert(name);
}

fn pkg_name(spec: &str) -> String {
    let cut = spec
        .find(|c: char| "<>=!~[; @".contains(c))
        .unwrap_or(spec.len());
    spec[..cut].trim().replace('_', "-")
}

/// The price of a size, or of a GPU class when `job_class` is set, over
/// `timeout_s`, with the coordinator's published rates and rounding. None when
/// the class has no published price.
pub fn estimate(
    info: &JobSizeInfo,
    cpu: i64,
    ram_mb: i64,
    job_class: &str,
    timeout_s: i64,
) -> Option<Estimate> {
    let tick_s = if info.tick_seconds > 0 {
        info.tick_seconds
    } else {
        30
    };
    let tick: i64 = if !job_class.is_empty() {
        info.gpu_classes
            .iter()
            .find(|c| c.name == job_class)?
            .price_per_tick_micros
    } else {
        if cpu <= 0 || ram_mb <= 0 {
            return None;
        }
        let num = (i128::from(cpu) * i128::from(info.cpu_price_per_hour_micros) * 1024
            + i128::from(ram_mb) * i128::from(info.ram_price_per_gb_hour_micros))
            * i128::from(tick_s);
        let den = 1024 * 3600;
        ((num + den - 1) / den) as i64
    };
    let ticks = if timeout_s > 0 {
        (timeout_s + tick_s - 1) / tick_s
    } else {
        0
    };
    Some(Estimate {
        tick_micros: tick,
        hourly_micros: tick * 3600 / tick_s,
        max_micros: tick.saturating_mul(ticks),
        timeout_s,
        tick_seconds: tick_s,
        currency: if info.currency.is_empty() {
            "USD".into()
        } else {
            info.currency.clone()
        },
    })
}

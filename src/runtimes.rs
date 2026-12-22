//! Ready-made runtimes and the [`JobSpec`] builder, so a job needs no container
//! image name. The same table, with the same ids, is in the Python and Node SDKs.
//!
//! Packages are installed when the job starts, from the public registry, so a
//! job with packages gets network access limited to that registry's hosts. GPU
//! jobs run with no network at all, so [`JobSpec::build`] refuses packages for
//! them; the client installs them first with a setup job (see
//! [`crate::gpu_setup`]).
//!
//! [`JobSpec::gpu_enabled`] and [`JobSpec::emulate_gpu`] run code written for
//! an NVIDIA GPU on CPUs, when no GPU is used, through the CUDA fallback: a Python file the job writes before its command and loads as
//! `sitecustomize.py` (see [`accel_shim`]).

use serde_json::{json, Map, Value};

use crate::error::{Error, Result};

pub(crate) const PYPI_HOSTS: &[&str] = &["pypi.org", "files.pythonhosted.org"];
const NPM_HOSTS: &[&str] = &["registry.npmjs.org"];

/// The coordinator's GPU classes. A GPU job runs with network "none" only.
pub const GPU_CLASSES: &[&str] = &["gpu.s", "gpu.m", "gpu.l"];

/// Where the CUDA fallback is written in the job.
pub const ACCEL_DIR: &str = "/tmp/pgr-accel";

/// The shell that writes the CUDA fallback into the job before the command. It
/// puts the file first on PYTHONPATH as sitecustomize.py (so every Python the
/// job starts loads it) and never stops the job: without it the program runs as
/// it would have. Byte for byte the same as the Python SDK's.
const ACCEL_PREFIX: &str = "{ mkdir -p /tmp/pgr-accel && printf '%s' \"$PGR_ACCEL_SHIM\" | base64 -d | gunzip > /tmp/pgr-accel/sitecustomize.py && export PYTHONPATH=\"/tmp/pgr-accel${PYTHONPATH:+:$PYTHONPATH}\"; } || echo 'pogoro: the CUDA fallback could not be installed' >&2; unset PGR_ACCEL_SHIM; ";

const ACCEL_SHIM_B64: &str = include_str!("accel_shim.b64");

/// The CUDA fallback as the job receives it: the Python SDK's `pogoro/accel.py`,
/// gzipped and base64-encoded. Copied from pogoro-sdk-python
/// (`tests/shared/accel_shim.b64`, written by its `scripts/accel-shim.py`).
pub fn accel_shim() -> &'static str {
    ACCEL_SHIM_B64.trim()
}

/// The job environment that turns the CUDA fallback on.
pub fn accel_env() -> Map<String, Value> {
    let mut env = Map::new();
    env.insert("PGR_ACCEL".into(), json!("auto"));
    env.insert("PGR_ACCEL_SHIM".into(), json!(accel_shim()));
    env
}

/// Where a job's GPU code runs, once the client has resolved the GPU settings
/// (see [`gpu_mode`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuMode {
    /// A GPU when one fits, else CPUs with the CUDA fallback.
    Auto,
    /// A GPU was named: a plain GPU job.
    Gpu,
    /// Always CPUs with the CUDA fallback.
    Cpu,
}

/// The GPU mode of a job: None (a plain job), [`GpuMode::Gpu`] (a GPU was
/// named), [`GpuMode::Cpu`] (the CUDA fallback) or [`GpuMode::Auto`] (a GPU
/// when one fits, else the fallback). `gpu_enabled` None takes the client's
/// `default_enabled`. The same rules as the Python SDK's `gpu_mode`.
pub(crate) fn gpu_mode(
    default_enabled: bool,
    gpu_enabled: Option<bool>,
    emulate_gpu: bool,
    named_gpu: bool,
) -> Result<Option<GpuMode>> {
    if emulate_gpu {
        if named_gpu {
            return Err(invalid(
                "emulate_gpu runs on CPUs; leave out gpu and the GPU class",
            ));
        }
        return Ok(Some(GpuMode::Cpu));
    }
    if !gpu_enabled.unwrap_or(default_enabled) {
        return Ok(None);
    }
    Ok(Some(if named_gpu {
        GpuMode::Gpu
    } else {
        GpuMode::Auto
    }))
}

/// A pinned public image plus what it takes to install packages in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Runtime {
    pub id: &'static str,
    pub title: &'static str,
    pub image: &'static str,
    /// "pip", "npm" or "" (no package installs).
    pub installer: &'static str,
    /// Packages every job on this runtime installs before its command.
    pub packages: &'static [&'static str],
    /// The class the runtime needs by default ("" = the coordinator default).
    pub job_class: &'static str,
}

impl Runtime {
    pub fn gpu(&self) -> bool {
        GPU_CLASSES.contains(&self.job_class)
    }
    /// Registry hosts the installer needs.
    pub fn hosts(&self) -> &'static [&'static str] {
        installer_hosts(self.installer)
    }
}

fn installer_hosts(installer: &str) -> &'static [&'static str] {
    match installer {
        "pip" => PYPI_HOSTS,
        "npm" => NPM_HOSTS,
        _ => &[],
    }
}

const fn rt(
    id: &'static str,
    title: &'static str,
    image: &'static str,
    installer: &'static str,
) -> Runtime {
    Runtime {
        id,
        title,
        image,
        installer,
        packages: &[],
        job_class: "",
    }
}

/// Every runtime, in display order. Every image is pinned to a version. The
/// coordinator scans each image when a job uses it and refuses one with a
/// critical vulnerability, with its reason.
pub const RUNTIMES: &[Runtime] = &[
    rt("python", "Python 3.13", "python:3.13-slim", "pip"),
    rt("python-3.12", "Python 3.12", "python:3.12-slim", "pip"),
    rt("python-3.13", "Python 3.13", "python:3.13-slim", "pip"),
    Runtime {
        packages: &["numpy", "pandas", "scipy", "scikit-learn", "matplotlib"],
        ..rt(
            "datascience",
            "Python 3.13 with NumPy, pandas, SciPy, scikit-learn and Matplotlib",
            "python:3.13-slim",
            "pip",
        )
    },
    rt("node", "Node.js 22", "node:22-slim", "npm"),
    rt("ubuntu", "Ubuntu 24.04", "ubuntu:24.04", ""),
    Runtime {
        job_class: "gpu.s",
        ..rt(
            "cuda",
            "CUDA 12.6 runtime on Ubuntu 24.04 (GPU)",
            "nvidia/cuda:12.6.3-runtime-ubuntu24.04",
            "",
        )
    },
    Runtime {
        job_class: "gpu.s",
        ..rt(
            "pytorch",
            "PyTorch 2.14 with CUDA 12.6 and NumPy (GPU)",
            "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime",
            "",
        )
    },
    // The same image on CPUs, so GPU code finds the same torch; with
    // emulate_gpu its CUDA calls run on the CPU. Unlike a GPU job, it can
    // install packages.
    rt(
        "pytorch-cpu",
        "PyTorch 2.14 and NumPy on CPUs (CUDA code runs through the CPU fallback)",
        "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime",
        "pip",
    ),
];

/// The runtime with this id.
pub fn runtime(id: &str) -> Result<&'static Runtime> {
    RUNTIMES.iter().find(|r| r.id == id).ok_or_else(|| {
        let ids: Vec<_> = RUNTIMES.iter().map(|r| r.id).collect();
        invalid(format!(
            "unknown runtime {id:?}; choose one of {}, or set an image for your own",
            ids.join(", ")
        ))
    })
}

/// POSIX single-quote quoting; every SDK quotes the same way.
pub fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::new(0, "invalid_request", msg)
}

/// A GPU size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gpu {
    Small,
    Medium,
    Large,
}

impl Gpu {
    pub fn class(self) -> &'static str {
        match self {
            Gpu::Small => "gpu.s",
            Gpu::Medium => "gpu.m",
            Gpu::Large => "gpu.l",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Command {
    Shell(String),
    Argv(Vec<String>),
}

/// What to run and where. Build it, then pass it to [`crate::Client::submit`]
/// or [`crate::Client::invoke`].
///
/// ```
/// use pogoro::{Gpu, JobSpec};
/// let spec = JobSpec::shell("python train.py").runtime("pytorch").gpu(Gpu::Medium).env("EPOCHS", "3");
/// let (image, command, fields) = spec.build().unwrap();
/// assert_eq!(fields["class"], "gpu.m");
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct JobSpec {
    command: Command,
    runtime: Option<String>,
    image: Option<String>,
    installer: Option<String>,
    packages: Vec<String>,
    gpu: Option<Gpu>,
    gpu_enabled: Option<bool>,
    emulate_gpu: bool,
    fields: Map<String, Value>,
    auto: bool,
    sources: std::collections::BTreeMap<String, String>,
    data_bytes: i64,
    idempotency_key: Option<String>,
}

/// A spec with no command yet, for [`crate::Client::run_binary`], which sets
/// it: `JobSpec::default().cpu(4)`. Submitting it as it is fails (`command is
/// empty`).
impl Default for JobSpec {
    fn default() -> Self {
        JobSpec::with(Command::Argv(vec![]))
    }
}

impl JobSpec {
    /// Run `argv` as it is.
    pub fn new<I, S>(argv: I) -> JobSpec
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        JobSpec::with(Command::Argv(argv.into_iter().map(Into::into).collect()))
    }

    /// Run one shell line with `sh -c`.
    pub fn shell(line: impl Into<String>) -> JobSpec {
        JobSpec::with(Command::Shell(line.into()))
    }

    fn with(command: Command) -> JobSpec {
        JobSpec {
            command,
            runtime: None,
            image: None,
            installer: None,
            packages: vec![],
            gpu: None,
            gpu_enabled: None,
            emulate_gpu: false,
            fields: Map::new(),
            auto: false,
            sources: Default::default(),
            data_bytes: 0,
            idempotency_key: None,
        }
    }

    /// Auto job size: pick the runtime, `cpu`, `ram_mb` and (for CUDA code) a GPU
    /// class from the command, packages, [`JobSpec::source`] and
    /// [`JobSpec::data_bytes`], filling only what this spec left unset. The pick and
    /// its price are shown before anything is sent; see [`crate::Client::plan`].
    pub fn auto(mut self) -> Self {
        self.auto = true;
        self
    }
    /// A source file the job runs, by path, with its text: only scanned, never
    /// uploaded. The client looks in it for CUDA libraries (see
    /// [`crate::cuda_libs`]), and [`JobSpec::auto`] for what the job needs.
    pub fn source(mut self, path: impl Into<String>, text: impl Into<String>) -> Self {
        self.sources.insert(path.into(), text.into());
        self
    }
    /// With [`JobSpec::auto`]: bytes of input data the job reads, to size memory.
    pub fn data_bytes(mut self, n: u64) -> Self {
        self.data_bytes = i64::try_from(n).unwrap_or(i64::MAX);
        self
    }
    /// Whether this spec asks for an Auto size.
    pub fn is_auto(&self) -> bool {
        self.auto
    }

    /// Your own idempotency key for this job's submit, 1 to 128 of
    /// `A-Z a-z 0-9 _ . : -`, such as a queue message id. Within 24 hours the
    /// same key and the same job return the job already made
    /// ([`crate::Job::replayed`]); the same key with a different job fails with
    /// code [`crate::IDEMPOTENCY_KEY_REUSED`]. Without one, each submit gets a
    /// random key, the same on all its retries. A key may not end in
    /// `:setup` or `:setup:<n>` (the keys of setup jobs): the submit fails
    /// with code `invalid_request`.
    pub fn idempotency_key(mut self, key: impl Into<String>) -> Self {
        self.idempotency_key = Some(key.into());
        self
    }

    /// Ignored. Whether a job runs as parts is Pogoro's decision, never the
    /// caller's: a CPU job whose command or
    /// [`JobSpec::source`] names `PGR_PART_INDEX` or `PGR_PART_COUNT` is sent as
    /// able to run as parts, and Pogoro splits it only when no single machine
    /// can run it whole. Inside the job, [`crate::part`] and
    /// [`crate::my_share`] pick each part's work.
    #[deprecated(note = "ignored: Pogoro decides on its own whether a job runs as parts")]
    pub fn parts(self, _n: u32) -> Self {
        self
    }

    /// Ignored, as [`JobSpec::parts`].
    #[deprecated(note = "ignored: Pogoro chooses the part size")]
    pub fn min_part_ram_mb(self, _mb: u32) -> Self {
        self
    }

    pub(crate) fn key(&self) -> Option<&str> {
        self.idempotency_key.as_deref()
    }

    /// This spec running `argv` instead of its own command.
    pub(crate) fn with_argv(&self, argv: Vec<String>) -> JobSpec {
        let mut s = self.clone();
        s.command = Command::Argv(argv);
        s
    }

    /// A field set with [`JobSpec::field`] (or a setter such as `cpu`), by its wire name.
    pub(crate) fn field_value(&self, name: &str) -> Option<&Value> {
        self.fields.get(name)
    }

    /// The command as one line (argv joined with spaces).
    pub(crate) fn line(&self) -> String {
        match &self.command {
            Command::Shell(l) => l.clone(),
            Command::Argv(a) => a.join(" "),
        }
    }

    /// The CUDA libraries the command, packages and sources name.
    pub(crate) fn cuda_libs(&self) -> Vec<crate::cuda_libs::Library> {
        crate::cuda_libs::detect(&self.line(), &self.sources, &self.packages)
    }

    pub(crate) fn package_list(&self) -> &[String] {
        &self.packages
    }

    /// Whether the job's image is a runtime's (not one you named).
    pub(crate) fn runtime_image(&self) -> bool {
        self.image.is_none()
    }

    /// This spec without its packages (a GPU job gets them from a setup job).
    pub(crate) fn without_packages(&self) -> JobSpec {
        let mut s = self.clone();
        s.packages.clear();
        s
    }

    /// This spec on `id` unless it names a runtime or an image.
    pub(crate) fn default_runtime(&self, id: &str) -> JobSpec {
        let mut s = self.clone();
        if s.runtime.is_none() && s.image.is_none() {
            s.runtime = Some(id.into());
        }
        s
    }

    /// Apply the Auto rules with the coordinator's `info` and price the result.
    ///
    /// `mode` is the resolved GPU mode ([`gpu_mode`]): with [`GpuMode::Cpu`], or
    /// [`GpuMode::Auto`] when the code uses CUDA but no GPU fits, the job runs on
    /// CPUs with the CUDA fallback (reason `cuda_fallback`).
    pub(crate) fn auto_plan(
        &self,
        info: &crate::auto::JobSizeInfo,
        mode: Option<GpuMode>,
    ) -> Result<crate::auto::AutoPlan> {
        use crate::auto::{estimate, infer, Facts};
        let line = self.line();
        let explicit_class = self.fields.get("class").and_then(Value::as_str).is_some();
        let explicit_size = self.fields.contains_key("cpu") || self.fields.contains_key("ram_mb");
        let network = self.fields.get("network").and_then(Value::as_str);
        let mut installs = !self.packages.is_empty() || network.is_some_and(|n| n != "none");
        if let Some(r) = self.runtime.as_deref().and_then(|id| runtime(id).ok()) {
            installs |= !r.packages.is_empty();
        }
        let gpu = self.gpu;
        let sizing_fixed = gpu.is_some() || explicit_class;
        let classes = if sizing_fixed || explicit_size || mode == Some(GpuMode::Cpu) {
            &[][..]
        } else {
            &info.gpu_classes[..]
        };
        let facts = Facts {
            command: line,
            texts: self.sources.clone(),
            packages: self.packages.clone(),
            installs,
            data_bytes: self.data_bytes,
            default_runtime: "ubuntu".into(),
            ..Default::default()
        };
        let mut plan = infer(&facts, info, classes);
        if sizing_fixed || explicit_size {
            plan.problems.retain(|p| p != "gpu_unpriced");
        }
        // CUDA code that gets no GPU runs on CPUs through the CUDA fallback.
        let cuda_left = |p: &String| p == "gpu_needs_network" || p == "gpu_unpriced";
        let fallback = (mode == Some(GpuMode::Cpu) && !sizing_fixed)
            || (mode == Some(GpuMode::Auto)
                && plan.job_class.is_empty()
                && plan.problems.iter().any(cuda_left));
        if fallback {
            plan.problems.retain(|p| !cuda_left(p));
            plan.reasons.push("cuda_fallback".into());
            if self.runtime.is_none() && self.image.is_none() {
                plan.runtime = "pytorch-cpu".into();
            }
            if !explicit_size {
                let (cpu, ram) = fallback_size(info);
                plan.cpu = plan.cpu.max(cpu);
                plan.ram_mb = plan.ram_mb.max(ram);
            }
        }
        let mut spec = self.with_mode(if fallback { Some(GpuMode::Cpu) } else { None });
        spec.auto = false;
        if spec.runtime.is_none() && spec.image.is_none() {
            spec.runtime = Some(plan.runtime.clone());
        }
        if !sizing_fixed {
            if !plan.job_class.is_empty() && !explicit_size {
                spec.fields.insert("class".into(), json!(plan.job_class));
            } else {
                spec.fields.entry("cpu").or_insert_with(|| json!(plan.cpu));
                spec.fields
                    .entry("ram_mb")
                    .or_insert_with(|| json!(plan.ram_mb));
            }
        }
        // A GPU job gets its packages from a setup job (see Client::submit).
        if spec.named_gpu() {
            spec.packages.clear();
        }
        let (image, command, mut body) = spec.build()?;
        let timeout_s = body
            .get("timeout_s")
            .and_then(Value::as_i64)
            .unwrap_or(3600);
        plan.estimate = match body.get("class").and_then(Value::as_str) {
            Some(c) => estimate(info, 0, 0, c, timeout_s),
            None => estimate(
                info,
                body.get("cpu").and_then(Value::as_i64).unwrap_or(1),
                body.get("ram_mb").and_then(Value::as_i64).unwrap_or(2048),
                "",
                timeout_s,
            ),
        };
        body.insert("image".into(), json!(image));
        body.insert("command".into(), json!(command));
        plan.image = image;
        plan.body = body;
        Ok(plan)
    }

    /// A runtime from [`RUNTIMES`] (default `ubuntu`, or `cuda` with a GPU).
    pub fn runtime(mut self, id: impl Into<String>) -> Self {
        self.runtime = Some(id.into());
        self
    }
    /// Your own image instead of a runtime.
    pub fn image(mut self, image: impl Into<String>) -> Self {
        self.image = Some(image.into());
        self
    }
    /// With [`JobSpec::image`]: install packages with "pip" or "npm".
    pub fn installer(mut self, installer: impl Into<String>) -> Self {
        self.installer = Some(installer.into());
        self
    }
    /// Packages to install when the job starts (one per entry, with an optional version).
    pub fn packages<I, S>(mut self, packages: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.packages.extend(packages.into_iter().map(Into::into));
        self
    }
    /// Run on a GPU of this size. GPU jobs have no network: the client installs
    /// their packages first, in a setup job (see [`crate::gpu_setup`]).
    pub fn gpu(mut self, gpu: Gpu) -> Self {
        self.gpu = Some(gpu);
        self
    }
    /// GPU mode, for code written for an NVIDIA GPU: true runs the job on a GPU
    /// when Pogoro can give it one, and otherwise on CPUs through the CUDA
    /// fallback, so `.cuda()` and the rest still work ([`crate::Job::fallback`]
    /// says why it went to CPUs). With [`JobSpec::gpu`] it is a plain GPU job.
    /// Left unset, the client's setting applies ([`crate::ClientBuilder::gpu_enabled`]
    /// or `PGR_GPU_ENABLED`); false turns it off for this job. Only the client
    /// can resolve it, so [`JobSpec::build`] refuses it without a GPU named.
    pub fn gpu_enabled(mut self, yes: bool) -> Self {
        self.gpu_enabled = Some(yes);
        self
    }
    /// Always run on CPUs with the CUDA fallback, so code written for a GPU runs
    /// there (for tests and CI). An error with [`JobSpec::gpu`] or a GPU class.
    ///
    /// A job on the CUDA fallback uses the `pytorch-cpu` runtime unless the spec
    /// names a runtime or image, and gets 4 CPUs and 8 GiB from the client
    /// unless the spec sets `cpu` or `ram_mb`. Unlike a GPU job, it can install
    /// packages.
    pub fn emulate_gpu(mut self, yes: bool) -> Self {
        self.emulate_gpu = yes;
        self
    }

    /// Whether the spec names a GPU (a size or a GPU class).
    pub(crate) fn named_gpu(&self) -> bool {
        self.gpu.is_some()
            || self
                .fields
                .get("class")
                .and_then(Value::as_str)
                .is_some_and(|c| GPU_CLASSES.contains(&c))
    }

    /// This spec's GPU mode, with `default_enabled` as the client's setting.
    pub(crate) fn gpu_mode(&self, default_enabled: bool) -> Result<Option<GpuMode>> {
        gpu_mode(
            default_enabled,
            self.gpu_enabled,
            self.emulate_gpu,
            self.named_gpu(),
        )
    }

    /// This spec as [`JobSpec::build`] runs a resolved mode: `Cpu` on the CUDA
    /// fallback, `Gpu` on a GPU ([`Gpu::Small`] unless one is named), None as a
    /// plain job. `Auto` is not a final mode.
    pub(crate) fn with_mode(&self, mode: Option<GpuMode>) -> JobSpec {
        let mut s = self.clone();
        s.gpu_enabled = Some(false);
        s.emulate_gpu = mode == Some(GpuMode::Cpu);
        if mode == Some(GpuMode::Gpu) && !s.named_gpu() {
            s.gpu = Some(Gpu::Small);
        }
        s
    }

    pub(crate) fn sized(&self) -> bool {
        self.fields.contains_key("cpu") || self.fields.contains_key("ram_mb")
    }

    /// This spec on the CUDA fallback, sized 4 CPUs and 8 GiB (within the
    /// coordinator's limits) unless it sets `cpu` or `ram_mb`.
    pub(crate) fn on_fallback(&self, info: &crate::auto::JobSizeInfo) -> JobSpec {
        let mut s = self.with_mode(Some(GpuMode::Cpu));
        if !s.sized() {
            let (cpu, ram) = fallback_size(info);
            s.fields.insert("cpu".into(), json!(cpu));
            s.fields.insert("ram_mb".into(), json!(ram));
        }
        s
    }

    /// Whether a GPU submit is worth trying: GPU prices are published, the job
    /// is not sized and needs no network (GPU jobs get none; packages come
    /// from a setup job).
    pub(crate) fn gpu_possible(&self, info: &crate::auto::JobSizeInfo) -> bool {
        if info.gpu_classes.is_empty() || self.sized() {
            return false;
        }
        if self
            .fields
            .get("network")
            .is_some_and(|n| !n.is_null() && n.as_str() != Some("none"))
        {
            return false;
        }
        !self
            .runtime
            .as_deref()
            .and_then(|id| runtime(id).ok())
            .is_some_and(|r| !r.installer.is_empty() && !r.packages.is_empty())
    }

    /// Why [`JobSpec::gpu_possible`] said no, as ": ..." or "".
    pub(crate) fn why_no_gpu(&self, info: &crate::auto::JobSizeInfo) -> &'static str {
        if info.gpu_classes.is_empty() {
            ": Pogoro publishes no GPU price now"
        } else {
            ""
        }
    }

    /// The wire field `class`, such as `cpu.m`.
    pub fn job_class(self, class: impl Into<String>) -> Self {
        self.field("class", json!(class.into()))
    }
    pub fn cpu(self, n: u32) -> Self {
        self.field("cpu", json!(n))
    }
    pub fn ram_mb(self, mb: u32) -> Self {
        self.field("ram_mb", json!(mb))
    }
    pub fn timeout_s(self, s: u64) -> Self {
        self.field("timeout_s", json!(s))
    }
    pub fn network(self, network: impl Into<String>) -> Self {
        self.field("network", json!(network.into()))
    }
    pub fn egress_allow<I, S>(self, hosts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let hosts: Vec<String> = hosts.into_iter().map(Into::into).collect();
        self.field("egress_allow", json!(hosts))
    }
    pub fn env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        let env = self.fields.entry("env").or_insert_with(|| json!({}));
        if let Some(m) = env.as_object_mut() {
            m.insert(key.into(), json!(value.into()));
        }
        self
    }
    pub fn secret(mut self, name: impl Into<String>) -> Self {
        let s = self.fields.entry("secrets").or_insert_with(|| json!([]));
        if let Some(a) = s.as_array_mut() {
            a.push(json!(name.into()));
        }
        self
    }
    /// Any other SubmitJobRequest field, by its wire name.
    pub fn field(mut self, name: impl Into<String>, value: Value) -> Self {
        self.fields.insert(name.into(), value);
        self
    }

    /// `(image, command, other fields)` for POST /v1/jobs. Nothing is sent.
    pub fn build(&self) -> Result<(String, Vec<String>, Map<String, Value>)> {
        let mut f = self.fields.clone();
        if self.runtime.is_some() && self.image.is_some() {
            return Err(invalid("set a runtime or an image, not both"));
        }
        if self.gpu_enabled == Some(true) && !self.emulate_gpu && !self.named_gpu() {
            return Err(invalid(
                "build cannot resolve gpu_enabled; the client does (submit, invoke, plan)",
            ));
        }
        let mut pkgs = Vec::with_capacity(self.packages.len());
        for p in &self.packages {
            let p = p.trim();
            if p.is_empty() {
                return Err(invalid("each package must be a non-empty string"));
            }
            // A leading dash would be read as an installer option (such as --index-url),
            // which could send the install to another registry.
            if p.starts_with('-') || p.chars().any(|c| c.is_whitespace() || c == '\0') {
                return Err(invalid(format!(
                    "{p:?} is not a package name; pass one package (with an optional version) per entry"
                )));
            }
            pkgs.push(p.to_string());
        }
        let explicit = f.get("class").and_then(Value::as_str).map(str::to_string);
        let explicit_gpu = explicit
            .as_deref()
            .is_some_and(|c| GPU_CLASSES.contains(&c));
        let sized = f.contains_key("cpu") || f.contains_key("ram_mb");
        let gpu = self.gpu;
        let mut runtime_id = self.runtime.clone();
        let fallback = self.emulate_gpu;
        if fallback {
            if gpu.is_some() || explicit_gpu {
                return Err(invalid(
                    "emulate_gpu runs on CPUs; leave out gpu and the GPU class",
                ));
            }
            if let Some(r) = runtime_id.as_deref().and_then(|id| runtime(id).ok()) {
                if r.gpu() {
                    if r.id != "pytorch" {
                        return Err(invalid(format!(
                            "the {} runtime needs a GPU; with emulate_gpu use pytorch-cpu or your own image",
                            r.id
                        )));
                    }
                    runtime_id = Some("pytorch-cpu".into());
                }
            }
            if runtime_id.is_none() && self.image.is_none() {
                runtime_id = Some("pytorch-cpu".into());
            }
        }
        if let Some(g) = gpu {
            if let Some(c) = explicit.as_deref().filter(|c| *c != g.class()) {
                return Err(invalid(format!(
                    "gpu asks for {} but the class is {c:?}; set one of them",
                    g.class()
                )));
            }
            if sized {
                return Err(invalid(
                    "a GPU job takes its size from its class; leave out cpu and ram_mb",
                ));
            }
        }

        let (image, rt): (String, Option<Runtime>) = match (&self.image, &runtime_id) {
            (Some(img), _) => {
                if img.trim().is_empty() {
                    return Err(invalid("image must be a non-empty string"));
                }
                (img.clone(), None)
            }
            (None, rid) => {
                let id = rid
                    .as_deref()
                    .unwrap_or(if gpu.is_some() { "cuda" } else { "ubuntu" });
                let r = *runtime(id)?;
                (r.image.to_string(), Some(r))
            }
        };
        let (installer, base_pkgs, rt_class, rt_id): (&str, &[&str], &str, &str) =
            match (&self.installer, rt) {
                (Some(_), Some(_)) => {
                    return Err(invalid(
                        "an installer goes with an image; a runtime already knows its installer",
                    ))
                }
                (Some(i), None) => match i.as_str() {
                    "pip" => ("pip", &[], "", "custom"),
                    "npm" => ("npm", &[], "", "custom"),
                    _ => return Err(invalid("installer must be pip or npm")),
                },
                (None, Some(r)) => (r.installer, r.packages, r.job_class, r.id),
                (None, None) => ("", &[], "", ""),
            };

        if let Some(g) = gpu {
            f.insert("class".into(), json!(g.class()));
        } else if !rt_class.is_empty() && explicit.is_none() && !sized {
            f.insert("class".into(), json!(rt_class));
        }
        let is_gpu = f
            .get("class")
            .and_then(Value::as_str)
            .is_some_and(|c| GPU_CLASSES.contains(&c));

        let (mut argv, line) = match &self.command {
            Command::Shell(l) => {
                if l.trim().is_empty() {
                    return Err(invalid("command is empty"));
                }
                (
                    vec!["sh".to_string(), "-c".to_string(), l.clone()],
                    Some(l.clone()),
                )
            }
            Command::Argv(a) => {
                if a.is_empty() {
                    return Err(invalid("command is empty"));
                }
                (a.clone(), None)
            }
        };

        let mut all: Vec<String> = base_pkgs.iter().map(|s| s.to_string()).collect();
        for p in pkgs {
            if !all.contains(&p) {
                all.push(p);
            }
        }
        if !all.is_empty() {
            if rt_id.is_empty() {
                return Err(invalid(
                    "packages need a runtime (python, node, ...); with your own image, set an installer (pip or npm) or install them in the image",
                ));
            }
            if is_gpu {
                return Err(invalid(
                    "GPU jobs run with no network, so packages cannot be installed when they start; submit the spec with a client, which installs them in a setup job first, or use an image with your packages",
                ));
            }
            if installer.is_empty() {
                return Err(invalid(format!(
                    "the {rt_id} runtime cannot install packages; use your own image"
                )));
            }
            let hosts = installer_hosts(installer);
            match f.get("network").and_then(Value::as_str) {
                None | Some("egress-allowlist") => {}
                Some(n) => {
                    return Err(invalid(format!(
                        "packages are installed from {}, which needs network egress-allowlist (got {n:?})",
                        hosts.join(", ")
                    )))
                }
            }
            f.insert("network".into(), json!("egress-allowlist"));
            let mut allow: Vec<String> = f
                .get("egress_allow")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            for h in hosts {
                if !allow.iter().any(|a| a == h) {
                    allow.push(h.to_string());
                }
            }
            f.insert("egress_allow".into(), json!(allow));
        }
        if !all.is_empty() || fallback {
            let mut rest = match line {
                Some(l) => l,
                None => format!(
                    "exec {}",
                    argv.iter()
                        .map(|a| shell_quote(a))
                        .collect::<Vec<_>>()
                        .join(" ")
                ),
            };
            if !all.is_empty() {
                let quoted: Vec<String> = all.iter().map(|p| shell_quote(p)).collect();
                // Output goes to stderr so it shows in the logs without mixing into stdout.
                let install = if installer == "pip" {
                    format!("python -m pip install --quiet --disable-pip-version-check --no-input --root-user-action=ignore -- {} 1>&2", quoted.join(" "))
                } else {
                    // Under / so every script path finds /node_modules (CommonJS and ESM).
                    format!("npm install --prefix / --no-save --no-audit --no-fund --no-update-notifier --loglevel=error -- {} 1>&2", quoted.join(" "))
                };
                rest = format!("{install} && {rest}");
            }
            if fallback {
                rest = format!("{ACCEL_PREFIX}{rest}");
                let mut env = f
                    .get("env")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                env.extend(accel_env());
                f.insert("env".into(), Value::Object(env));
            }
            argv = vec!["sh".into(), "-c".into(), rest];
        }
        if is_gpu {
            if let Some(n) = f
                .get("network")
                .and_then(Value::as_str)
                .filter(|n| *n != "none")
            {
                return Err(invalid(format!(
                    "GPU jobs run with network none only (got {n:?})"
                )));
            }
        }
        // Splitting is Pogoro's decision: a split field set by hand is dropped,
        // and a program that reads its part is marked.
        for k in SPLIT_FIELDS {
            f.remove(k);
        }
        if reads_parts(&self.line(), &self.sources) {
            mark_parts(&mut f);
        }
        Ok((image, argv, f))
    }
}

/// The coordinator's size for a job that names none.
const SPLIT_DEFAULT_RAM_MB: i64 = 2048;
/// The smallest part the coordinator makes.
const SPLIT_MIN_PART_RAM_MB: i64 = 128;

/// The split fields a caller may no longer set: Pogoro decides.
const SPLIT_FIELDS: [&str; 3] = ["splittable", "min_part_ram_mb", "max_parts"];
const PART_MARKERS: [&str; 2] = ["pgr_part_index", "pgr_part_count"];

/// Whether the command line or a source text names `PGR_PART_INDEX` or
/// `PGR_PART_COUNT` (the same rule the coordinator applies).
pub fn reads_parts(line: &str, sources: &std::collections::BTreeMap<String, String>) -> bool {
    std::iter::once(line)
        .chain(sources.values().map(String::as_str))
        .any(|t| {
            let t = t.to_lowercase();
            PART_MARKERS.iter().any(|m| t.contains(m))
        })
}

/// Sets `splittable` on a CPU job (no class) that is not a live session. The
/// part size and count are left to Pogoro, which splits only when no single
/// machine can run the job whole.
pub fn mark_parts(body: &mut Map<String, Value>) {
    let classed = body.get("class").is_some_and(|c| !c.is_null());
    let live = body.get("interactive").and_then(Value::as_bool) == Some(true);
    if !classed && !live {
        body.insert("splittable".into(), json!(true));
    }
}

/// Deprecated, kept for callers of 0.3: the split fields `JobSpec::parts`
/// used to send. Nothing sends them now; Pogoro chooses the parts.
#[deprecated(note = "Pogoro chooses the parts; nothing sends these fields")]
pub fn split_fields(
    parts: i64,
    ram_mb: Option<i64>,
    min_part_ram_mb: Option<i64>,
) -> Result<Map<String, Value>> {
    if parts < 2 {
        return Err(invalid(
            "parts must be 2 or more (the coordinator's limit is job_size().max_parts)",
        ));
    }
    let ram = ram_mb.filter(|r| *r > 0).unwrap_or(SPLIT_DEFAULT_RAM_MB);
    let min = min_part_ram_mb.unwrap_or_else(|| SPLIT_MIN_PART_RAM_MB.max(ram / parts / 64 * 64));
    if min * 2 > ram {
        return Err(invalid(format!(
            "ram_mb {ram} is too small to split: each part needs at least {min} MB; raise ram_mb"
        )));
    }
    let mut m = Map::new();
    m.insert("splittable".into(), json!(true));
    m.insert("max_parts".into(), json!(parts));
    m.insert("min_part_ram_mb".into(), json!(min));
    Ok(m)
}

/// 4 CPUs and 8 GiB (Auto's size for a model on the CPU) for GPU code on CPUs,
/// within the coordinator's limits.
pub(crate) fn fallback_size(info: &crate::auto::JobSizeInfo) -> (i64, i64) {
    let (mut cpu, mut ram) = (crate::FALLBACK_CPU, crate::FALLBACK_RAM_MB);
    if info.max_cpu > 0 {
        cpu = cpu.min(info.max_cpu);
    }
    if info.max_ram_mb > 0 {
        let step = if info.ram_step_mb > 0 {
            info.ram_step_mb
        } else {
            64
        };
        ram = ram.min(info.max_ram_mb / step * step);
    }
    (cpu, ram)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_pinned() {
        let ids: Vec<_> = RUNTIMES.iter().map(|r| r.id).collect();
        assert_eq!(
            ids,
            [
                "python",
                "python-3.12",
                "python-3.13",
                "datascience",
                "node",
                "ubuntu",
                "cuda",
                "pytorch",
                "pytorch-cpu"
            ]
        );
        for r in RUNTIMES {
            let tag = r.image.rsplit(':').next().unwrap();
            assert!(
                tag != "latest" && tag != "3" && !r.image.contains("alpine"),
                "{}",
                r.id
            );
        }
        assert!(runtime("cuda").unwrap().gpu() && runtime("pytorch").unwrap().gpu());
        let cpu = runtime("pytorch-cpu").unwrap();
        assert!(!cpu.gpu() && cpu.installer == "pip");
        assert_eq!(cpu.image, runtime("pytorch").unwrap().image);
    }

    #[test]
    fn shell_and_argv() {
        let (image, argv, f) = JobSpec::shell("echo hi").build().unwrap();
        assert_eq!(
            (image.as_str(), argv, f.len()),
            (
                "ubuntu:24.04",
                vec!["sh".into(), "-c".into(), "echo hi".to_string()],
                0
            )
        );
        assert_eq!(
            JobSpec::new(["python", "x.py"])
                .runtime("python")
                .build()
                .unwrap()
                .1,
            ["python", "x.py"]
        );
    }

    #[test]
    fn bad_inputs() {
        let bad = [
            JobSpec::shell("x").runtime("nope"),
            JobSpec::shell("x").runtime("python").image("y"),
            JobSpec::shell("x").image(" "),
            JobSpec::shell("x")
                .runtime("python")
                .packages(["--index-url=http://evil"]),
            JobSpec::shell("x").runtime("python").packages(["a b"]),
            JobSpec::shell("x").runtime("python").packages([""]),
            JobSpec::shell("x").image("debian:12").packages(["a"]),
            JobSpec::shell("x").packages(["a"]),
            JobSpec::shell(""),
            JobSpec::new(Vec::<String>::new()),
            JobSpec::shell("x").gpu(Gpu::Small).job_class("cpu.m"),
            JobSpec::shell("x").gpu(Gpu::Small).cpu(4),
            JobSpec::shell("x")
                .gpu(Gpu::Small)
                .network("egress-allowlist"),
            JobSpec::shell("x")
                .runtime("python")
                .packages(["a"])
                .network("none"),
            JobSpec::shell("x").runtime("python").installer("pip"),
        ];
        for s in bad {
            let e = s.build().unwrap_err();
            assert_eq!(e.code, "invalid_request", "{s:?}");
        }
        let e = JobSpec::shell("x")
            .runtime("python")
            .gpu(Gpu::Small)
            .packages(["numpy"])
            .build()
            .unwrap_err();
        assert!(e.message.contains("no network"), "{}", e.message);
    }

    #[test]
    fn gpu() {
        let (image, _, f) = JobSpec::shell("nvidia-smi")
            .gpu(Gpu::Small)
            .build()
            .unwrap();
        assert_eq!(
            (image.as_str(), &f["class"]),
            (runtime("cuda").unwrap().image, &json!("gpu.s"))
        );
        let (image, _, f) = JobSpec::shell("x")
            .runtime("pytorch")
            .gpu(Gpu::Large)
            .build()
            .unwrap();
        assert_eq!(
            (image.as_str(), &f["class"]),
            (runtime("pytorch").unwrap().image, &json!("gpu.l"))
        );
        assert_eq!(
            JobSpec::shell("x").runtime("cuda").build().unwrap().2["class"],
            "gpu.s"
        );
        assert!(!JobSpec::shell("x")
            .runtime("cuda")
            .cpu(2)
            .build()
            .unwrap()
            .2
            .contains_key("class"));
    }

    #[test]
    fn packages() {
        let (_, argv, f) = JobSpec::new(["python", "-c", "print('it''s')"])
            .runtime("python")
            .packages(["numpy>=2"])
            .egress_allow(["api.example.com"])
            .build()
            .unwrap();
        assert_eq!(f["network"], "egress-allowlist");
        assert_eq!(
            f["egress_allow"],
            json!(["api.example.com", "pypi.org", "files.pythonhosted.org"])
        );
        assert!(argv[2].starts_with("python -m pip install "), "{}", argv[2]);
        let tail = argv[2]
            .split_once(" && ")
            .unwrap()
            .1
            .replacen("exec ", "printf '%s\\n' ", 1);
        let out = std::process::Command::new("sh")
            .args(["-c", &tail])
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8(out.stdout).unwrap(),
            "python\n-c\nprint('it''s')\n"
        );
        let (_, argv, _) = JobSpec::shell("python fit.py")
            .runtime("datascience")
            .packages(["numpy", "xgboost"])
            .build()
            .unwrap();
        assert!(argv[2].ends_with(
            "'numpy' 'pandas' 'scipy' 'scikit-learn' 'matplotlib' 'xgboost' 1>&2 && python fit.py"
        ));
        let (_, argv, f) = JobSpec::shell("node a.js")
            .runtime("node")
            .packages(["lodash@4"])
            .build()
            .unwrap();
        assert!(argv[2].starts_with("npm install --prefix / "));
        assert_eq!(f["egress_allow"], json!(["registry.npmjs.org"]));
        let (image, argv, _) = JobSpec::shell("x")
            .image("me/py:1")
            .installer("pip")
            .packages(["a"])
            .build()
            .unwrap();
        assert_eq!(image, "me/py:1");
        assert!(argv[2].contains("pip install"));
    }

    #[test]
    fn quoting() {
        for s in ["", "a b", "it's", "$(rm -rf /)", "`x`", "\\n"] {
            let out = std::process::Command::new("sh")
                .args(["-c", &format!("printf %s {}", shell_quote(s))])
                .output()
                .unwrap();
            assert_eq!(String::from_utf8(out.stdout).unwrap(), s);
        }
    }

    #[test]
    fn gpu_mode_rules() {
        use GpuMode::*;
        // (client default, spec gpu_enabled, emulate_gpu, GPU named) -> mode
        let cases = [
            (false, None, false, false, None),
            (true, None, false, false, Some(Auto)),
            (true, Some(false), false, false, None),
            (false, Some(true), false, false, Some(Auto)),
            (false, Some(true), false, true, Some(Gpu)),
            (false, None, false, true, None),
            (false, None, true, false, Some(Cpu)),
            (true, Some(false), true, false, Some(Cpu)),
        ];
        for (d, en, em, named, want) in cases {
            assert_eq!(
                gpu_mode(d, en, em, named).unwrap(),
                want,
                "{d} {en:?} {em} {named}"
            );
        }
        assert!(gpu_mode(true, Some(true), true, true).is_err());
    }
}

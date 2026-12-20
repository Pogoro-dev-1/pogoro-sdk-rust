//! CUDA-native libraries: find the ones a job uses, and how each one runs.
//!
//! ```
//! use std::collections::BTreeMap;
//! let sources = BTreeMap::from([("train.py".to_string(), "import cupy\n".to_string())]);
//! for lib in pogoro::cuda_libs::detect("python train.py", &sources, ["numpy"]) {
//!     println!("{} {} {:?}", lib.id, lib.cpu, lib.found);
//! }
//! ```
//!
//! The table is data, `cuda_libs.json` (a copy of the Python SDK's
//! `tests/shared/cuda_libs.json`). Each library says how it runs without a GPU
//! ([`Library::cpu`]):
//!
//! * `standin`: the CUDA fallback gives it a CPU stand-in,
//! * `native`: the library runs on CPUs by itself,
//! * `none`: it needs a real GPU,
//!
//! and what a GPU job installs for it ([`Library::gpu_packages`],
//! [`Library::index_url`]): GPU jobs have no network, so the client installs
//! them in a setup job first (see [`crate::gpu_setup`]).

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::sync::OnceLock;

use serde::Deserialize;

/// How many of the job's files detection reads: at most 16 source files...
pub const MAX_TEXTS: usize = 16;
/// ...and the first 64 KiB of each.
pub const MAX_TEXT_BYTES: usize = 64 << 10;

const SOURCE_EXT: &[&str] = &[
    ".py", ".pyx", ".pyi", ".ipynb", ".sh", ".bash", ".cfg", ".toml", ".yaml", ".yml", ".json",
    ".txt", ".cu", ".cuh", ".cpp", ".cc", ".h",
];
const WORD_SEPS: &str = " \t\n\r;&|()<>'\"`";

#[derive(Debug, Deserialize)]
struct Table {
    #[serde(default)]
    images: BTreeMap<String, Vec<String>>,
    libraries: Vec<Entry>,
}

#[derive(Debug, PartialEq, Deserialize)]
pub(crate) struct Entry {
    id: String,
    title: String,
    cpu: String,
    #[serde(default)]
    standin: String,
    #[serde(default)]
    imports: Vec<String>,
    #[serde(default)]
    uses: Vec<String>,
    #[serde(default)]
    packages: Vec<String>,
    #[serde(default)]
    replace: Vec<String>,
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    commands: Vec<String>,
    #[serde(default)]
    markers: Vec<String>,
    #[serde(default)]
    gpu: GpuEntry,
}

#[derive(Debug, Default, PartialEq, Deserialize)]
struct GpuEntry {
    #[serde(default)]
    packages: Vec<String>,
    #[serde(default)]
    index_url: String,
    #[serde(default)]
    hosts: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    build_isolation: Option<bool>,
    #[serde(default)]
    note: String,
}

fn load() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| {
        serde_json::from_str(include_str!("cuda_libs.json")).expect("cuda_libs.json parses")
    })
}

/// One table entry, and (from [`detect`]) what in the job named it.
#[derive(Debug, Clone, PartialEq)]
pub struct Library {
    pub id: String,
    pub title: String,
    /// "standin", "native" or "none" (needs a real GPU).
    pub cpu: String,
    /// What runs it on CPUs, for "standin".
    pub standin: String,
    /// What a GPU job installs for it (CUDA 12 builds).
    pub gpu_packages: Vec<String>,
    /// An extra package index those come from ("" for PyPI only).
    pub index_url: String,
    /// Extra hosts the install needs.
    pub hosts: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub build_isolation: bool,
    pub note: String,
    /// What named it: "import cupy", "package cupy-cuda12x", "file k.cu", ...
    pub found: Vec<String>,
    /// True when what named it means CUDA (a CUDA-only import, package, file,
    /// command or call), not just a library that also runs on CPUs.
    pub cuda: bool,
    entry: &'static Entry,
}

impl Library {
    /// Whether it needs a real GPU (`cpu` is "none").
    pub fn needs_gpu(&self) -> bool {
        self.cpu == "none"
    }

    /// Package patterns that name this library in a job's packages.
    pub(crate) fn patterns(&self) -> impl Iterator<Item = &str> {
        let e = self.entry;
        e.packages
            .iter()
            .chain(&e.replace)
            .chain(&e.uses)
            .map(String::as_str)
    }

    fn of(entry: &'static Entry, found: Vec<String>, cuda: bool) -> Library {
        let g = &entry.gpu;
        Library {
            id: entry.id.clone(),
            title: entry.title.clone(),
            cpu: entry.cpu.clone(),
            standin: entry.standin.clone(),
            gpu_packages: g.packages.clone(),
            index_url: g.index_url.clone(),
            hosts: g.hosts.clone(),
            env: g.env.clone(),
            build_isolation: g.build_isolation.unwrap_or(true),
            note: g.note.clone(),
            found,
            cuda,
            entry,
        }
    }
}

/// Every library in the table, in order.
pub fn table() -> Vec<Library> {
    load()
        .libraries
        .iter()
        .map(|e| Library::of(e, vec![], false))
        .collect()
}

/// What a runtime image already has, by table id or package name (empty for
/// an image the table does not know).
pub fn image_packages(image: &str) -> Vec<String> {
    load().images.get(image).cloned().unwrap_or_default()
}

// -- reading the job ---------------------------------------------------------

fn norm(name: &str) -> String {
    name.trim().to_lowercase().replace(['_', '.'], "-")
}

/// (name, extras, rest) of a requirement such as "jax[cuda12]>=0.4".
pub(crate) fn split_spec(spec: &str) -> (String, Vec<String>, String) {
    let s = spec.trim();
    let cut = s.find(|c: char| "<>=!~[; @".contains(c)).unwrap_or(s.len());
    let (name, mut rest) = (&s[..cut], &s[cut..]);
    let mut extras = vec![];
    if rest.starts_with('[') {
        if let Some(end) = rest.find(']').filter(|e| *e > 0) {
            extras = rest[1..end]
                .split(',')
                .filter(|x| !x.trim().is_empty())
                .map(norm)
                .collect();
            rest = &rest[end + 1..];
        }
    }
    (name.trim().to_string(), extras, rest.to_string())
}

/// A shell-style match with `*` and `?`, case-sensitive.
fn glob(text: &str, pattern: &str) -> bool {
    let (t, p): (Vec<char>, Vec<char>) = (text.chars().collect(), pattern.chars().collect());
    let (mut ti, mut pi) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            ti += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|c| *c == '*')
}

/// Whether a package spec matches a pattern such as "cupy-cuda*" or
/// "jax[cuda*]" (every extra the pattern names must be present).
pub(crate) fn matches(spec: &str, pattern: &str) -> bool {
    let (name, extras, _) = split_spec(spec);
    let (pname, pextras, _) = split_spec(pattern);
    if !glob(&norm(&name), &norm(&pname)) {
        return false;
    }
    pextras.iter().all(|p| extras.iter().any(|e| glob(e, p)))
}

fn identifier(s: &str) -> bool {
    let mut cs = s.chars();
    cs.next().is_some_and(|c| c == '_' || c.is_alphabetic())
        && cs.all(|c| c == '_' || c.is_alphanumeric())
}

fn dotted(name: &str) -> bool {
    !name.is_empty() && name.split('.').all(identifier)
}

/// Dotted module names a Python source imports (`from a.b import c` gives a.b
/// and a.b.c).
fn imports(text: &str) -> Vec<String> {
    let mut out = vec![];
    for stmt in text.split(['\n', ';']) {
        let stmt = stmt.trim();
        if let Some(rest) = stmt.strip_prefix("import ") {
            for part in rest.split(',') {
                let name = part.trim().split(' ').next().unwrap_or("");
                if dotted(name) {
                    out.push(name.to_string());
                }
            }
        } else if let Some(rest) = stmt.strip_prefix("from ") {
            let rest = rest.replace(['(', ')'], " ");
            let words: Vec<&str> = rest.split_whitespace().collect();
            if words.len() >= 3 && words[1] == "import" && dotted(words[0]) {
                out.push(words[0].to_string());
                for part in words[2..].join(" ").split(',') {
                    let sub = part.trim().split(' ').next().unwrap_or("");
                    if !sub.is_empty() && sub != "*" && identifier(sub) {
                        out.push(format!("{}.{sub}", words[0]));
                    }
                }
            }
        }
    }
    out
}

fn words(line: &str) -> Vec<&str> {
    line.split(|c: char| WORD_SEPS.contains(c))
        .filter(|w| !w.is_empty())
        .collect()
}

fn base_name(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

fn requirements(text: &str) -> Vec<String> {
    text.split('\n')
        .map(|l| l.split(" #").next().unwrap_or("").trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('-'))
        .map(str::to_string)
        .collect()
}

/// The code cells of a notebook (the text itself when it is not JSON, as when
/// only its start was read).
fn notebook_code(text: &str) -> String {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(text) else {
        return text.replace("\\n", "\n").replace('"', "\n");
    };
    let cells = v.get("cells").and_then(|c| c.as_array());
    let mut out = vec![];
    for cell in cells.into_iter().flatten() {
        if cell.get("cell_type").and_then(|t| t.as_str()) != Some("code") {
            continue;
        }
        out.push(match cell.get("source") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(a)) => a
                .iter()
                .map(|x| {
                    x.as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| x.to_string())
                })
                .collect(),
            _ => String::new(),
        });
    }
    out.join("\n")
}

fn cap(text: &str) -> String {
    let mut end = text.len().min(MAX_TEXT_BYTES);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

/// The table's libraries a job uses, in table order.
///
/// `command` is the job's shell line (or its arguments joined with spaces),
/// `sources` its files by path with their text (as [`crate::JobSpec::source`]),
/// `packages` its package specs. Python files are read for imports and calls,
/// `requirements*.txt` for packages, and every path is matched against file
/// patterns such as `*.cu`. At most [`MAX_TEXTS`] sources (by path order) and
/// [`MAX_TEXT_BYTES`] of each are read.
pub fn detect<I, K, V, P>(command: &str, sources: I, packages: P) -> Vec<Library>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
    V: AsRef<str>,
    P: IntoIterator,
    P::Item: AsRef<str>,
{
    let mut all: Vec<(String, String)> = sources
        .into_iter()
        .map(|(k, v)| (k.as_ref().to_string(), v.as_ref().to_string()))
        .collect();
    all.sort();
    let paths: Vec<String> = all.iter().map(|(p, _)| p.clone()).collect();
    let texts = all.into_iter().take(MAX_TEXTS).collect();
    detect_in(command, &paths, texts, &strings(packages))
}

/// [`detect`] with files read from disk: `paths` are matched against file
/// patterns, and source files (by extension, and `requirements*`) are read,
/// at most [`MAX_TEXTS`] of them in path order and [`MAX_TEXT_BYTES`] of each.
pub fn detect_files<I, P>(command: &str, paths: I, packages: P) -> Vec<Library>
where
    I: IntoIterator,
    I::Item: AsRef<Path>,
    P: IntoIterator,
    P::Item: AsRef<str>,
{
    use std::io::Read;
    let mut paths: Vec<String> = paths
        .into_iter()
        .map(|p| p.as_ref().to_string_lossy().into_owned())
        .collect();
    paths.sort();
    let mut texts = BTreeMap::new();
    for p in &paths {
        if texts.len() >= MAX_TEXTS {
            break;
        }
        let base = base_name(&p.replace(std::path::MAIN_SEPARATOR, "/")).to_lowercase();
        if !(SOURCE_EXT.iter().any(|e| base.ends_with(e)) || base.starts_with("requirements")) {
            continue;
        }
        let mut buf = vec![];
        let read = std::fs::File::open(p)
            .and_then(|f| f.take(MAX_TEXT_BYTES as u64).read_to_end(&mut buf));
        if read.is_ok() {
            texts.insert(p.clone(), String::from_utf8_lossy(&buf).into_owned());
        }
    }
    detect_in(command, &paths, texts, &strings(packages))
}

fn strings<P>(packages: P) -> Vec<String>
where
    P: IntoIterator,
    P::Item: AsRef<str>,
{
    packages
        .into_iter()
        .map(|p| p.as_ref().to_string())
        .collect()
}

/// Detection over every path and the texts already read.
pub(crate) fn detect_in(
    line: &str,
    paths: &[String],
    texts: BTreeMap<String, String>,
    packages: &[String],
) -> Vec<Library> {
    let mut mods = imports(&line.replace(['\'', '"'], "\n"));
    let mut pkgs: Vec<String> = packages.to_vec();
    let mut scan = vec![line.to_string()];
    for (p, text) in texts.into_iter().take(MAX_TEXTS) {
        let text = cap(&text);
        let base = base_name(&p.replace(std::path::MAIN_SEPARATOR, "/")).to_lowercase();
        if base.starts_with("requirements") && base.ends_with(".txt") {
            pkgs.extend(requirements(&text));
            continue;
        }
        let text = if base.ends_with(".ipynb") {
            notebook_code(&text)
        } else {
            text
        };
        if [".py", ".pyx", ".ipynb"].iter().any(|e| base.ends_with(e)) {
            mods.extend(imports(&text));
        }
        scan.push(text);
    }
    let words: HashSet<&str> = words(line).into_iter().map(base_name).collect();
    let bases: Vec<String> = paths
        .iter()
        .map(|p| base_name(&p.replace(std::path::MAIN_SEPARATOR, "/")).to_string())
        .collect();
    let imported = |m: &str| {
        mods.iter()
            .any(|x| x == m || x.strip_prefix(m).is_some_and(|r| r.starts_with('.')))
    };
    let mut out = vec![];
    for entry in &load().libraries {
        let mut found: Vec<String> = vec![];
        let mut cuda = false;
        for m in &entry.imports {
            if imported(m) {
                found.push(format!("import {m}"));
                cuda = true;
            }
        }
        for pattern in &entry.packages {
            if let Some(hit) = pkgs.iter().find(|s| matches(s, pattern)) {
                found.push(format!("package {}", split_spec(hit).0));
                cuda = true;
            }
        }
        for pattern in &entry.files {
            if let Some(hit) = bases.iter().find(|b| glob(&b.to_lowercase(), pattern)) {
                found.push(format!("file {hit}"));
                cuda = true;
            }
        }
        for word in &entry.commands {
            if words.contains(word.as_str()) {
                found.push(format!("command {word}"));
                cuda = true;
            }
        }
        for marker in &entry.markers {
            if scan.iter().any(|t| t.contains(marker.as_str())) {
                found.push(format!("uses {marker}"));
                cuda = true;
            }
        }
        for m in &entry.uses {
            if imported(m) {
                found.push(format!("import {m}"));
            } else if pkgs.iter().any(|s| matches(s, m)) {
                found.push(format!("package {m}"));
            }
        }
        if !found.is_empty() {
            let mut seen = BTreeSet::new();
            found.retain(|f| seen.insert(f.clone()));
            out.push(Library::of(entry, found, cuda));
        }
    }
    out
}

/// A package spec as a GPU job installs it: a CPU-only spelling becomes the
/// library's CUDA 12 one with the same version (`cupy==13.3` gives
/// `cupy-cuda12x==13.3`, `onnxruntime` gives `onnxruntime-gpu`); others are
/// kept.
pub fn gpu_spec(spec: &str) -> String {
    for entry in &load().libraries {
        let Some(main) = entry.gpu.packages.first() else {
            continue;
        };
        if entry.replace.iter().any(|p| matches(spec, p)) {
            let (name, extras, rest) = split_spec(spec);
            if norm(&name) == norm(&split_spec(main).0) && !extras.is_empty() {
                return spec.to_string(); // the CUDA spelling already, with its own extras
            }
            return format!("{main}{rest}");
        }
    }
    spec.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs() {
        assert!(glob("cupy-cuda12x", "cupy-cuda*"));
        assert!(glob("a.cu", "*.cu"));
        assert!(!glob("a.cuh", "*.cu"));
        assert!(glob("abc", "a?c"));
        assert!(glob("", "*"));
        assert!(!glob("x", ""));
    }

    #[test]
    fn imports_are_dotted() {
        assert_eq!(
            imports("from a.b import (c, d as e)\nimport x.y as z, w; from q import *"),
            ["a.b", "a.b.c", "a.b.d", "x.y", "w", "q"]
        );
    }
}

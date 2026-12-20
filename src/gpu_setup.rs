//! Packages for GPU jobs.
//!
//! A GPU job runs with no network, so it cannot install packages when it
//! starts. The client installs them first in a setup job: a CPU job on the
//! same image, with network limited to the package registries, that installs
//! the packages (for CUDA 12, with the spellings in [`crate::cuda_libs`]) into
//! a directory and writes it, packed, as two artifacts. The GPU job waits for
//! it (`after`), takes the artifacts as inputs, and a shell prefix unpacks them
//! and puts them on PYTHONPATH, PATH and LD_LIBRARY_PATH before the command
//! runs.
//!
//! The artifacts are named from a hash of the image, architecture and
//! packages, so the next GPU job with the same packages reuses them and needs
//! no setup job. The prefix and the setup job are the same in every Pogoro SDK
//! (pinned in `tests/shared/gpu_setup.json`).

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::cuda_libs::{self, Library};
use crate::error::{Error, Result};
use crate::runtimes::{shell_quote, PYPI_HOSTS};

/// Where the packages are installed in the setup job and unpacked in the GPU job.
pub const PKGS_DIR: &str = "/tmp/pgr-pkgs";
/// The GPU job's inputs: the packed directory in at most two parts.
pub const PARTS: [&str; 2] = ["/work/pgr-pkgs/part0", "/work/pgr-pkgs/part1"];
/// A job file holds at most 256 MiB...
pub const PART_BYTES: u64 = 256 << 20;
/// ...and a job takes in at most 512 MiB.
pub const TOTAL_BYTES: u64 = 512 << 20;
/// The start of every package artifact's name.
pub const ARTIFACT_PREFIX: &str = "pgr-pkgs-";
/// Bumped when the layout of the packed directory changes, so old artifacts
/// are not reused.
pub const LAYOUT: u32 = 1;
const SETUP_CPU: u32 = 2;
const SETUP_RAM_MB: u32 = 4096;
const SETUP_TIMEOUT_S: u32 = 3600;
const DEFAULT_ARCH: &str = "amd64";
/// The longest command argument a job takes.
const MAX_ARG_BYTES: usize = 4096;

/// The setup job's packing step: pack, refuse a pack over the limit, split in two.
const PACK: &str = "import os, sys, tarfile\n\
src, out = '/tmp/pgr-pkgs', '/work/out'\n\
os.makedirs(src, exist_ok=True)\n\
os.makedirs(out, exist_ok=True)\n\
tmp = '/tmp/pgr-pkgs.tgz'\n\
with tarfile.open(tmp, 'w:gz', compresslevel=6) as t:\n    t.add(src, arcname='.')\n\
n = os.path.getsize(tmp)\n\
if n > 536870912:\n    sys.exit('pogoro: the packages take %d MiB packed, over the 512 MiB a job can take in; '\n             'build an image with them and run it with image=' % (n >> 20))\n\
with open(tmp, 'rb') as f:\n    for i in range(2):\n        part = os.path.join(out, 'part%d' % i)\n        with open(part + '.tmp', 'wb') as w:\n            left = 268435456\n            while left:\n                b = f.read(min(left, 1 << 20))\n                if not b:\n                    break\n                w.write(b)\n                left -= len(b)\n        os.replace(part + '.tmp', part)\n\
print('pogoro: packages ready, %d MiB packed' % (n >> 20), file=sys.stderr)\n";

/// The GPU job's prefix: unpack the packages, then point Python, the shell and
/// the loader at them. LD_LIBRARY_PATH keeps what the host set first (the GPU
/// driver's libraries), then the CUDA libraries pip installed; if no directory
/// on it has libcuda.so.1, the first standard place that has it is put first.
pub const UNPACK_PREFIX: &str = "{ mkdir -p /tmp/pgr-pkgs && cat /work/pgr-pkgs/part0 /work/pgr-pkgs/part1 | tar -xzf - -C /tmp/pgr-pkgs && rm -f /work/pgr-pkgs/part0 /work/pgr-pkgs/part1; } || { echo 'pogoro: the packages for this GPU job could not be unpacked' >&2; exit 1; }; for d in /tmp/pgr-pkgs/lib/python3*/site-packages /tmp/pgr-pkgs/lib/python3*/dist-packages /tmp/pgr-pkgs/local/lib/python3*/dist-packages; do [ -d \"$d\" ] || continue; PYTHONPATH=\"$d${PYTHONPATH:+:$PYTHONPATH}\"; for l in \"$d\"/nvidia/*/lib \"$d\"/tensorrt_libs; do [ -d \"$l\" ] && LD_LIBRARY_PATH=\"${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$l\"; done; done; [ -d /tmp/pgr-pkgs/bin ] && PATH=\"/tmp/pgr-pkgs/bin:$PATH\"; c=; for l in $(printf '%s' \"$LD_LIBRARY_PATH\" | tr ':' ' '); do [ -e \"$l/libcuda.so.1\" ] && c=1; done; [ -n \"$c\" ] || for l in /usr/lib/wsl/lib /usr/local/nvidia/lib64 /usr/local/nvidia/lib; do if [ -e \"$l/libcuda.so.1\" ]; then LD_LIBRARY_PATH=\"$l${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\"; break; fi; done; export PYTHONPATH PATH LD_LIBRARY_PATH; ";

/// The packages a GPU job needs installed, and where they come from.
#[derive(Debug, Clone, PartialEq)]
pub struct PackageSet {
    pub image: String,
    pub arch: String,
    pub packages: Vec<String>,
    pub index_urls: Vec<String>,
    pub hosts: Vec<String>,
    pub build_isolation: bool,
    pub env: Vec<(String, String)>,
}

impl PackageSet {
    /// The packages' cache key: a hash of the layout, image, architecture,
    /// packages and where they come from.
    pub fn key(&self) -> String {
        let mut packages = self.packages.clone();
        packages.sort();
        let mut urls = self.index_urls.clone();
        urls.sort();
        let list = |v: &[String]| {
            let items: Vec<String> = v.iter().map(|s| py_json(s)).collect();
            format!("[{}]", items.join(", "))
        };
        // json.dumps(..., sort_keys=True) as the Python SDK writes it.
        let raw = format!(
            "{{\"arch\": {}, \"build_isolation\": {}, \"image\": {}, \"index_urls\": {}, \"layout\": {LAYOUT}, \"packages\": {}}}",
            py_json(&self.arch),
            self.build_isolation,
            py_json(&self.image),
            list(&urls),
            list(&packages)
        );
        Sha256::digest(raw.as_bytes())
            .iter()
            .take(12)
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// The names of the two artifacts that hold the packed packages.
    pub fn artifacts(&self) -> [String; 2] {
        let k = self.key();
        [
            format!("{ARTIFACT_PREFIX}{k}-0"),
            format!("{ARTIFACT_PREFIX}{k}-1"),
        ]
    }
}

/// A JSON string as Python's `json.dumps` writes it (ASCII only).
fn py_json(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if !(' '..='~').contains(&c) => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn host_of(url: &str) -> String {
    let rest = url.split_once("://").map(|x| x.1).unwrap_or(url);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = authority.rsplit('@').next().unwrap_or("");
    host.split(':').next().unwrap_or("").to_lowercase()
}

/// What a GPU job on `image` needs installed: `packages` in their CUDA 12
/// spelling, plus, on a runtime image (`known_image`), the GPU packages of
/// the detected libraries the image does not have. None when there is nothing.
pub fn package_set(
    image: &str,
    packages: &[String],
    libs: &[Library],
    known_image: bool,
    arch: Option<&str>,
) -> Option<PackageSet> {
    let user: Vec<String> = packages.iter().map(|p| cuda_libs::gpu_spec(p)).collect();
    let have: Vec<String> = if known_image {
        cuda_libs::image_packages(image)
    } else {
        vec![]
    };
    let mut pkgs = user.clone();
    let mut used: Vec<&Library> = vec![];
    for lib in libs {
        let listed = packages
            .iter()
            .any(|p| lib.patterns().any(|pat| cuda_libs::matches(p, pat)))
            || user
                .iter()
                .any(|p| lib.gpu_packages.iter().any(|g| cuda_libs::matches(p, g)));
        if listed {
            used.push(lib);
            continue;
        }
        if !known_image || have.contains(&lib.id) || lib.gpu_packages.is_empty() {
            continue;
        }
        if lib
            .gpu_packages
            .iter()
            .all(|g| have.contains(&cuda_libs::split_spec(g).0.to_lowercase()))
        {
            continue;
        }
        used.push(lib);
        for g in &lib.gpu_packages {
            if !pkgs.contains(g) {
                pkgs.push(g.clone());
            }
        }
    }
    if pkgs.is_empty() {
        return None;
    }
    let mut urls: Vec<String> = vec![];
    let mut hosts: Vec<String> = PYPI_HOSTS.iter().map(|h| h.to_string()).collect();
    let mut env = std::collections::BTreeMap::new();
    let mut isolation = true;
    for lib in used {
        if !lib.index_url.is_empty() && !urls.contains(&lib.index_url) {
            urls.push(lib.index_url.clone());
        }
        let index_host = (!lib.index_url.is_empty()).then(|| host_of(&lib.index_url));
        for h in lib.hosts.iter().cloned().chain(index_host) {
            if !h.is_empty() && !hosts.contains(&h) {
                hosts.push(h);
            }
        }
        env.extend(lib.env.clone());
        isolation = isolation && lib.build_isolation;
    }
    Some(PackageSet {
        image: image.to_string(),
        arch: arch.unwrap_or(DEFAULT_ARCH).to_string(),
        packages: pkgs,
        index_urls: urls,
        hosts,
        build_isolation: isolation,
        env: env.into_iter().collect(),
    })
}

/// The setup job's shell line.
pub fn setup_command(ps: &PackageSet) -> String {
    let mut line = format!(
        "python -m pip install --quiet --disable-pip-version-check --no-input --root-user-action=ignore --prefix {}",
        shell_quote(PKGS_DIR)
    );
    for url in &ps.index_urls {
        line.push_str(&format!(" --extra-index-url {}", shell_quote(url)));
    }
    if !ps.build_isolation {
        line.push_str(" --no-build-isolation");
    }
    let quoted: Vec<String> = ps.packages.iter().map(|p| shell_quote(p)).collect();
    line.push_str(&format!(" -- {} 1>&2", quoted.join(" ")));
    format!("set -e; {line}; python -c {}", shell_quote(PACK))
}

/// The POST /v1/jobs body of the setup job.
pub fn setup_job(ps: &PackageSet, project_id: &str) -> Result<Map<String, Value>> {
    let line = setup_command(ps);
    if line.len() > MAX_ARG_BYTES {
        return Err(Error::new(
            0,
            "invalid_request",
            format!(
                "{} packages are too many to install for one GPU job; build an image with them and run it with .image(...)",
                ps.packages.len()
            ),
        ));
    }
    let [a0, a1] = ps.artifacts();
    let v = json!({
        "image": ps.image, "command": ["sh", "-c", line], "cpu": SETUP_CPU,
        "ram_mb": SETUP_RAM_MB, "timeout_s": SETUP_TIMEOUT_S, "arch": ps.arch,
        "network": "egress-allowlist", "egress_allow": ps.hosts, "project_id": project_id,
        "outputs": [{"path": "/work/out/part0", "artifact": a0},
                    {"path": "/work/out/part1", "artifact": a1}],
    });
    Ok(v.as_object().cloned().unwrap_or_default())
}

/// The GPU job's body with the packages as inputs, unpacked before its
/// command runs, and (when a setup job builds them) waiting for it.
pub fn add_packages(
    body: &Map<String, Value>,
    ps: &PackageSet,
    project_id: &str,
    after: Option<&str>,
) -> Result<Map<String, Value>> {
    let mut out = body.clone();
    match out.get("project_id") {
        None | Some(Value::Null) => {}
        Some(p) if p.as_str() == Some(project_id) => {}
        Some(_) => {
            return Err(Error::new(
                0,
                "invalid_request",
                "the job's project_id and the packages' project differ",
            ))
        }
    }
    out.insert("project_id".into(), json!(project_id));
    let mut inputs = out
        .get("inputs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for (a, p) in ps.artifacts().iter().zip(PARTS) {
        inputs.push(json!({"artifact": a, "path": p}));
    }
    out.insert("inputs".into(), Value::Array(inputs));
    if let Some(id) = after {
        let mut a = out
            .get("after")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        a.push(json!(id));
        out.insert("after".into(), Value::Array(a));
    }
    let argv: Vec<String> = out
        .get("command")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|x| x.as_str().unwrap_or("").to_string())
                .collect()
        })
        .unwrap_or_default();
    let line = if argv.len() == 3 && argv[0] == "sh" && argv[1] == "-c" {
        argv[2].clone()
    } else {
        let q: Vec<String> = argv.iter().map(|a| shell_quote(a)).collect();
        format!("exec {}", q.join(" "))
    };
    out.insert(
        "command".into(),
        json!(["sh", "-c", format!("{UNPACK_PREFIX}{line}")]),
    );
    if !ps.env.is_empty() {
        let mut env: Map<String, Value> =
            ps.env.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        if let Some(own) = out.get("env").and_then(Value::as_object) {
            env.extend(own.clone());
        }
        out.insert("env".into(), Value::Object(env));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_json_strings() {
        assert_eq!(py_json("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
        assert_eq!(py_json("é😀"), "\"\\u00e9\\ud83d\\ude00\"");
        assert_eq!(
            host_of("https://u@pypi.nvidia.com:443/simple"),
            "pypi.nvidia.com"
        );
    }
}

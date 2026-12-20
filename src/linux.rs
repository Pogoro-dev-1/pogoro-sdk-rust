//! Running a Rust program from this machine on Linux.
//!
//! [`build_linux`] builds a static Linux executable from a Cargo project,
//! from macOS and Windows too, and [`crate::Client::run_binary`] uploads one
//! and runs it. [`check_linux_binary`] says whether a file is a Linux program
//! that Pogoro can run, and for which processor.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

/// Where an uploaded program is put in the job.
pub const BINARY_DIR: &str = "/work/bin";
/// The start of every uploaded program's artifact name.
pub const BINARY_ARTIFACT_PREFIX: &str = "pgr-bin-";
/// The largest program that can be uploaded: a job file holds at most 256 MiB.
pub const MAX_BINARY_BYTES: u64 = crate::gpu_setup::PART_BYTES;

/// A Linux processor architecture a job runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Arch {
    /// x86_64.
    Amd64,
    /// aarch64.
    Arm64,
}

impl Arch {
    /// The job's `arch` value: `amd64` or `arm64`.
    pub fn name(self) -> &'static str {
        match self {
            Arch::Amd64 => "amd64",
            Arch::Arm64 => "arm64",
        }
    }

    /// The Rust target of a static build: `x86_64-unknown-linux-musl` or
    /// `aarch64-unknown-linux-musl`.
    pub fn rust_target(self) -> &'static str {
        match self {
            Arch::Amd64 => "x86_64-unknown-linux-musl",
            Arch::Arm64 => "aarch64-unknown-linux-musl",
        }
    }

    /// The architecture as Rust names it (`std::env::consts::ARCH`).
    fn rust_arch(self) -> &'static str {
        match self {
            Arch::Amd64 => "x86_64",
            Arch::Arm64 => "aarch64",
        }
    }
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::new(0, "invalid_request", msg)
}

/// The architecture of a 64-bit little-endian Linux executable, or an error
/// that says what the file is instead (a macOS or Windows program, a
/// script, a 32-bit program, ...).
///
/// ```
/// assert!(pogoro::check_linux_binary(b"#!/bin/sh\necho hi\n").is_err());
/// ```
pub fn check_linux_binary(data: &[u8]) -> Result<Arch> {
    let hint =
        "build one with pogoro::build_linux, or cargo build --target x86_64-unknown-linux-musl";
    if !data.starts_with(b"\x7fELF") {
        let what = if data.starts_with(b"MZ") {
            "a Windows program"
        } else if [
            [0xcf, 0xfa, 0xed, 0xfe],
            [0xce, 0xfa, 0xed, 0xfe],
            [0xca, 0xfe, 0xba, 0xbe],
        ]
        .iter()
        .any(|m| data.starts_with(m))
        {
            "a macOS program"
        } else if data.starts_with(b"#!") {
            "a script"
        } else {
            "not a program"
        };
        return Err(invalid(format!(
            "the file is {what}, not a Linux executable; {hint}"
        )));
    }
    if data.len() < 64 {
        return Err(invalid(
            "the file is cut short: not a whole Linux executable",
        ));
    }
    if data[4] != 2 {
        return Err(invalid(format!(
            "the file is a 32-bit program; Pogoro runs 64-bit Linux programs (x86_64 or aarch64); {hint}"
        )));
    }
    if data[5] != 1 {
        return Err(invalid(
            "the file is a big-endian program; Pogoro runs x86_64 and aarch64 Linux programs",
        ));
    }
    // OS ABI: 0 is System V (what Linux linkers write), 3 is Linux.
    if !matches!(data[7], 0 | 3) {
        return Err(invalid(format!(
            "the file is a program for another system (ELF OS ABI {}), not Linux; {hint}",
            data[7]
        )));
    }
    let half = |at: usize| u16::from_le_bytes([data[at], data[at + 1]]);
    // e_type: 2 is an executable, 3 a position-independent one (or a library).
    if !matches!(half(16), 2 | 3) {
        return Err(invalid(
            "the file is not an executable (an object file or a core dump?)",
        ));
    }
    match half(18) {
        62 => Ok(Arch::Amd64),
        183 => Ok(Arch::Arm64),
        m => Err(invalid(format!(
            "the file is built for another processor (ELF machine {m}); Pogoro runs x86_64 and aarch64 Linux programs"
        ))),
    }
}

/// Read a program file, refusing one too large to upload.
pub(crate) fn read_binary(path: &Path) -> Result<Vec<u8>> {
    let meta = std::fs::metadata(path).map_err(|e| read_error(path, e))?;
    check_size(path, meta.len())?;
    std::fs::read(path).map_err(|e| read_error(path, e))
}

pub(crate) fn check_size(path: &Path, len: u64) -> Result<()> {
    if len > MAX_BINARY_BYTES {
        return Err(invalid(format!(
            "{} is {} MiB, over the {} MiB a job file can hold",
            path.display(),
            len >> 20,
            MAX_BINARY_BYTES >> 20
        )));
    }
    Ok(())
}

pub(crate) fn read_error(path: &Path, e: std::io::Error) -> Error {
    Error::new(
        0,
        "invalid_request",
        format!("cannot read {}: {e}", path.display()),
    )
}

/// The program's name in the job: its file name, with characters other than
/// `A-Z a-z 0-9 . _ -` made `_` ("program" when there is none).
pub(crate) fn file_name(path: &Path) -> String {
    let raw = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let name: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let name = name.trim_start_matches('.');
    if name.is_empty() {
        "program".into()
    } else {
        name.chars().take(100).collect()
    }
}

/// The artifact that holds a program: named from a hash of its bytes, so the
/// same program is uploaded once.
pub(crate) fn artifact_name(data: &[u8]) -> String {
    let h = crate::shared::hex(&Sha256::digest(data));
    format!("{BINARY_ARTIFACT_PREFIX}{}", &h[..32])
}

/// The job's command and its input for a program uploaded as `artifact`. The
/// program is made executable (copied to /tmp when its input file cannot be
/// changed) and started with `args` as they are. The input carries the
/// program's size and SHA-256 (the input manifest), so the host checks the
/// bytes before the job runs.
pub(crate) fn job_command(
    name: &str,
    artifact: &str,
    args: &[&str],
    data: &[u8],
) -> (Vec<String>, Value) {
    let path = format!("{BINARY_DIR}/{name}");
    let line = format!(
        "f={path}; chmod 755 \"$f\" 2>/dev/null || {{ cp \"$f\" /tmp/{name} && chmod 755 /tmp/{name} && f=/tmp/{name}; }}; exec \"$f\" \"$@\""
    );
    let mut argv = vec!["sh".to_string(), "-c".to_string(), line, name.to_string()];
    argv.extend(args.iter().map(|a| a.to_string()));
    (
        argv,
        crate::upload::input_with_manifest(artifact, &path, data),
    )
}

/// How [`build_linux`] builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BuildTool {
    /// `cargo build --target ...`.
    Cargo,
    /// `cargo zigbuild --target ...`.
    Zigbuild,
    /// `cross build --target ...`.
    Cross,
}

/// Which tool builds for `arch` on this host: plain cargo on Linux for the
/// same processor when the target is installed, else cargo-zigbuild (needs
/// the target too), else cross, else plain cargo when the target is
/// installed (it may need a linker for the target).
pub(crate) fn pick_build_tool(
    host_os: &str,
    host_arch: &str,
    arch: Arch,
    have_zigbuild: bool,
    have_cross: bool,
    target_installed: bool,
) -> Result<BuildTool> {
    let native = host_os == "linux" && host_arch == arch.rust_arch();
    if native && target_installed {
        return Ok(BuildTool::Cargo);
    }
    if have_zigbuild && target_installed {
        return Ok(BuildTool::Zigbuild);
    }
    if have_cross {
        return Ok(BuildTool::Cross);
    }
    if target_installed {
        return Ok(BuildTool::Cargo);
    }
    let target = arch.rust_target();
    let add = format!("rustup target add {target}");
    let how = if native {
        format!("run `{add}`")
    } else if have_zigbuild {
        format!("run `{add}` (cargo-zigbuild needs it)")
    } else {
        format!(
            "install cargo-zigbuild and Zig (`cargo install cargo-zigbuild`, Zig from ziglang.org or your package manager) and run `{add}`, or install cross (`cargo install cross`; it needs Docker or Podman)"
        )
    };
    Err(Error::new(
        0,
        "build_tool_missing",
        format!("cannot build a Linux program for {target} here: {how}"),
    ))
}

/// Build `bin` of the Cargo project in `manifest_dir` as a static x86_64
/// Linux executable (`x86_64-unknown-linux-musl`, release) and return its
/// path, ready for [`crate::Client::run_binary`]. See [`build_linux_for`].
///
/// ```no_run
/// let path = pogoro::build_linux(".", "simulate")?;
/// # Ok::<(), pogoro::Error>(())
/// ```
pub fn build_linux(manifest_dir: impl AsRef<Path>, bin: &str) -> Result<PathBuf> {
    build_linux_for(manifest_dir, bin, Arch::Amd64)
}

/// [`build_linux`] for `arch`. It uses, in order: plain `cargo build` on Linux
/// for the same processor; `cargo zigbuild` (cargo-zigbuild with Zig, from
/// macOS, Windows or Linux); `cross` (with Docker or Podman); plain `cargo
/// build` when the target is installed. With none of them, the error says what
/// to install. The build's output goes to this program's stderr. The result
/// is checked to be a Linux executable for `arch`.
pub fn build_linux_for(manifest_dir: impl AsRef<Path>, bin: &str, arch: Arch) -> Result<PathBuf> {
    let dir = manifest_dir.as_ref();
    let manifest = dir.join("Cargo.toml");
    if !manifest.is_file() {
        return Err(invalid(format!("no Cargo.toml in {}", dir.display())));
    }
    if bin.is_empty() {
        return Err(invalid("name the binary to build"));
    }
    let target = arch.rust_target();
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let tool = pick_build_tool(
        std::env::consts::OS,
        std::env::consts::ARCH,
        arch,
        runs(Command::new(&cargo).args(["zigbuild", "--version"])),
        runs(Command::new("cross").arg("--version")),
        target_installed(target),
    )?;
    let (mut cmd, shown) = match tool {
        BuildTool::Cargo => (Command::new(&cargo), "cargo build"),
        BuildTool::Zigbuild => {
            let mut c = Command::new(&cargo);
            c.arg("zigbuild");
            (c, "cargo zigbuild")
        }
        BuildTool::Cross => (Command::new("cross"), "cross build"),
    };
    if tool != BuildTool::Zigbuild {
        cmd.arg("build");
    }
    cmd.args([
        "--release",
        "--target",
        target,
        "--bin",
        bin,
        "--manifest-path",
    ])
    .arg(&manifest)
    .stdout(Stdio::inherit())
    .stderr(Stdio::inherit());
    let status = cmd
        .status()
        .map_err(|e| Error::new(0, "build_failed", format!("cannot start {shown}: {e}")))?;
    if !status.success() {
        let mut msg = format!("{shown} --target {target} failed ({status}); see its output above");
        if tool == BuildTool::Cargo && !std::env::consts::OS.eq("linux") {
            msg.push_str("; building for Linux from another system needs a linker for it: cargo-zigbuild or cross bring one");
        }
        return Err(Error::new(0, "build_failed", msg));
    }
    let path = target_dir(&cargo, &manifest)?
        .join(target)
        .join("release")
        .join(bin);
    let data = read_binary(&path)?;
    let got = check_linux_binary(&data)?;
    if got != arch {
        return Err(invalid(format!(
            "{} is built for {}, not {}",
            path.display(),
            got.name(),
            arch.name()
        )));
    }
    Ok(path)
}

/// Whether a command starts and succeeds (its output is dropped).
fn runs(cmd: &mut Command) -> bool {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Whether rustup (or the toolchain) has the standard library for `target`.
fn target_installed(target: &str) -> bool {
    let Ok(out) = Command::new("rustc")
        .args(["--print", "sysroot"])
        .stderr(Stdio::null())
        .output()
    else {
        return false;
    };
    let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_string();
    !sysroot.is_empty()
        && Path::new(&sysroot)
            .join("lib")
            .join("rustlib")
            .join(target)
            .is_dir()
}

/// The project's target directory, from `cargo metadata`.
fn target_dir(cargo: &std::ffi::OsStr, manifest: &Path) -> Result<PathBuf> {
    let out = Command::new(cargo)
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--manifest-path",
        ])
        .arg(manifest)
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| Error::new(0, "build_failed", format!("cannot run cargo metadata: {e}")))?;
    let v: Value = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
    v.get("target_directory")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .ok_or_else(|| {
            Error::new(
                0,
                "build_failed",
                "cargo metadata did not name the target directory",
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The first 64 bytes of an ELF file: class, data, OS ABI, type, machine.
    pub(crate) fn elf(class: u8, data: u8, abi: u8, kind: u16, machine: u16) -> Vec<u8> {
        let mut b = vec![0u8; 64];
        b[..4].copy_from_slice(b"\x7fELF");
        b[4] = class;
        b[5] = data;
        b[6] = 1;
        b[7] = abi;
        b[16..18].copy_from_slice(&kind.to_le_bytes());
        b[18..20].copy_from_slice(&machine.to_le_bytes());
        b
    }

    #[test]
    fn reads_elf_headers() {
        assert_eq!(
            check_linux_binary(&elf(2, 1, 0, 2, 62)).unwrap(),
            Arch::Amd64
        );
        assert_eq!(
            check_linux_binary(&elf(2, 1, 3, 3, 183)).unwrap(),
            Arch::Arm64
        );
        let msg = |b: &[u8]| check_linux_binary(b).unwrap_err().message;
        assert!(msg(&elf(1, 1, 0, 2, 3)).contains("32-bit"));
        assert!(msg(&elf(2, 2, 0, 2, 62)).contains("big-endian"));
        assert!(msg(&elf(2, 1, 9, 2, 62)).contains("another system"));
        assert!(msg(&elf(2, 1, 0, 1, 62)).contains("not an executable"));
        assert!(msg(&elf(2, 1, 0, 2, 243)).contains("another processor"));
        assert!(msg(b"MZ\x90\x00").contains("Windows"));
        assert!(msg(&[0xcf, 0xfa, 0xed, 0xfe, 7, 0, 0, 1]).contains("macOS"));
        assert!(msg(b"#!/bin/sh\n").contains("script"));
        assert!(msg(b"\x7fELF\x02").contains("cut short"));
        assert!(msg(b"").contains("not a program"));
    }

    #[test]
    fn picks_a_build_tool() {
        use BuildTool::*;
        let pick = |os, arch, zig, cross, installed| {
            pick_build_tool(os, arch, Arch::Amd64, zig, cross, installed)
        };
        assert_eq!(pick("linux", "x86_64", true, true, true).unwrap(), Cargo);
        assert_eq!(
            pick("macos", "aarch64", true, true, true).unwrap(),
            Zigbuild
        );
        assert_eq!(pick("macos", "aarch64", true, true, false).unwrap(), Cross);
        assert_eq!(pick("windows", "x86_64", false, true, true).unwrap(), Cross);
        assert_eq!(
            pick("windows", "x86_64", false, false, true).unwrap(),
            Cargo
        );
        assert_eq!(pick("linux", "aarch64", false, false, true).unwrap(), Cargo);
        let e = pick("macos", "aarch64", false, false, false).unwrap_err();
        assert_eq!(e.code, "build_tool_missing");
        assert!(e.message.contains("cargo install cargo-zigbuild"));
        assert!(e.message.contains("cargo install cross"));
        let e = pick("linux", "x86_64", false, false, false).unwrap_err();
        assert!(e
            .message
            .contains("rustup target add x86_64-unknown-linux-musl"));
        let e = pick("macos", "aarch64", true, false, false).unwrap_err();
        assert!(e.message.contains("rustup target add"));
    }

    #[test]
    fn program_names_and_command() {
        assert_eq!(file_name(Path::new("/x/my app")), "my_app");
        assert_eq!(file_name(Path::new("/x/sim")), "sim");
        assert_eq!(file_name(Path::new("/")), "program");
        assert!(artifact_name(b"abc").starts_with("pgr-bin-"));
        assert_eq!(artifact_name(b"abc").len(), "pgr-bin-".len() + 32);
        let (argv, input) = job_command("sim", "pgr-bin-x", &["--n", "it's"], b"abc");
        assert_eq!(&argv[..2], ["sh", "-c"]);
        assert_eq!(&argv[3..], ["sim", "--n", "it's"]);
        assert!(argv[2].ends_with("exec \"$f\" \"$@\""));
        assert_eq!(
            input,
            json!({"artifact": "pgr-bin-x", "path": "/work/bin/sim", "size": 3,
                   "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"})
        );
    }
}

//! Helpers for uploads: the input manifest (size and SHA-256 of an uploaded
//! input) and the pieces of an upload in parts.
//!
//! The input manifest: an
//! input the SDK uploaded from this machine carries `size` and `sha256`, so
//! the host checks the bytes it receives before the job runs (failure reason
//! [`crate::FAILURE_INPUT_DIGEST_MISMATCH`] when they differ). A path the
//! coordinator's rules refuse gets neither field, so the submit still works.
//!
//! Uploads in parts:
//! when the artifact create answer advertises `multipart_above_bytes` and the
//! file is larger, it goes through `POST /v1/artifacts/{id}/multipart`.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// The longest input path the manifest takes, in bytes.
pub(crate) const MAX_PATH_BYTES: usize = 1000;
/// The largest part the coordinator plans.
pub(crate) const MAX_PART_BYTES: u64 = 64 << 20;
/// The most part URLs one `parts` action signs.
pub(crate) const MAX_PARTS_PER_REQUEST: usize = 100;
/// How many times one part PUT is tried; each retry signs a fresh URL.
pub(crate) const PUT_ATTEMPTS: usize = 3;

/// Whether `path` passes the coordinator's input manifest path rules:
/// relative to `/work` or written as
/// `/work/...`, not empty, at most 1000 bytes, no leading, trailing or
/// doubled slash, no backslash, no `.` or `..` segment, no control character.
pub(crate) fn manifest_path_ok(path: &str) -> bool {
    let rel = path.strip_prefix("/work/").unwrap_or(path);
    !rel.is_empty()
        && rel.len() <= MAX_PATH_BYTES
        && !rel.starts_with('/')
        && !rel.ends_with('/')
        && !rel.contains("//")
        && !rel.contains('\\')
        && !rel.split('/').any(|s| s == "." || s == "..")
        && !rel.chars().any(|c| (c as u32) < 0x20 || c as u32 == 0x7f)
}

/// The job input `{artifact, path}`, with the uploaded bytes' size and
/// SHA-256 (64 lower-case hex characters) when the path passes the rules.
pub(crate) fn input_with_manifest(artifact: &str, path: &str, data: &[u8]) -> Value {
    if !manifest_path_ok(path) {
        return json!({"artifact": artifact, "path": path});
    }
    json!({
        "artifact": artifact,
        "path": path,
        "size": data.len() as u64,
        "sha256": crate::shared::hex(&Sha256::digest(data)),
    })
}

/// Whether a file of `size` bytes goes in parts: the coordinator advertised a
/// threshold (`above` > 0) and the file is larger.
pub(crate) fn wanted(above: i64, size: u64) -> bool {
    above > 0 && size > above as u64
}

/// Whether the coordinator's part plan covers exactly `size` bytes.
pub(crate) fn plan_fits(size: u64, part_size: u64, part_count: u64) -> bool {
    part_size > 0
        && part_size <= MAX_PART_BYTES
        && part_count > 0
        && part_count == (size + part_size - 1) / part_size
}

/// The byte range of part `n` (from 1).
pub(crate) fn part_range(size: u64, part_size: u64, n: u64) -> std::ops::Range<usize> {
    let start = (n - 1) * part_size;
    let end = (start + part_size).min(size);
    start as usize..end as usize
}

/// A part's SHA-256 as `x-amz-checksum-sha256` takes it: standard base64.
pub(crate) fn sha256_b64(part: &[u8]) -> String {
    base64(&Sha256::digest(part))
}

pub(crate) fn base64(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((b.len() + 2) / 3 * 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_rules_match_the_coordinator() {
        for ok in [
            "a",
            "/work/bin/my_sim",
            "bin/x.y",
            "a..b",
            ".hidden",
            "/work/a/b",
        ] {
            assert!(manifest_path_ok(ok), "{ok}");
        }
        let long = "a".repeat(MAX_PATH_BYTES + 1);
        for bad in [
            "",
            "/work/",
            "/etc/passwd",
            "/work//a",
            "a/",
            "a//b",
            "a\\b",
            "./a",
            "a/../b",
            "a/.",
            "..",
            "a\nb",
            "a\u{7f}",
            long.as_str(),
        ] {
            assert!(!manifest_path_ok(bad), "{bad:?}");
        }
        assert!(manifest_path_ok(&"a".repeat(MAX_PATH_BYTES)));
    }

    #[test]
    fn manifest_fields_go_together_or_not_at_all() {
        let v = input_with_manifest("a1", "/work/x", b"abc");
        assert_eq!(v["size"], 3);
        assert_eq!(
            v["sha256"],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let v = input_with_manifest("a1", "/work/./x", b"abc");
        assert_eq!(v, json!({"artifact": "a1", "path": "/work/./x"}));
    }

    #[test]
    fn plans_and_ranges() {
        assert!(wanted(10, 11));
        assert!(!wanted(10, 10));
        assert!(!wanted(0, 1 << 40));
        assert!(plan_fits(130, 64, 3));
        assert!(!plan_fits(130, 64, 2));
        assert!(!plan_fits(130, 0, 3));
        assert!(!plan_fits(1, MAX_PART_BYTES + 1, 1));
        assert_eq!(part_range(130, 64, 1), 0..64);
        assert_eq!(part_range(130, 64, 3), 128..130);
    }

    #[test]
    fn base64_matches_the_standard() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
        // sha256("") in base64, as S3 checksums are written.
        assert_eq!(
            sha256_b64(b""),
            "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU="
        );
    }
}

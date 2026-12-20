//! Uploads in parts (`multipart_above_bytes`) and the input manifest.

#![cfg(feature = "blocking")]

mod common;

use common::Fake;
use pogoro::FAILURE_INPUT_DIGEST_MISMATCH;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn b64(b: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for (i, sh) in [18, 12, 6, 0].iter().enumerate() {
            if i <= c.len() {
                out.push(T[(n >> sh) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn hexd(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

fn parts_fake(above: i64, part_size: u64) -> Fake {
    let f = Fake::new();
    f.st().multipart_above = above;
    f.st().part_size = part_size;
    f
}

fn actions(f: &Fake) -> Vec<String> {
    f.st()
        .multipart
        .iter()
        .map(|b| b["action"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn a_file_above_the_threshold_goes_in_parts() {
    let f = parts_fake(10, 4);
    let data = b"hello world".to_vec(); // 11 bytes: parts of 4, 4, 3
    let id = f
        .client
        .upload_artifact("proj-1", "big", "v1", &data)
        .unwrap();
    assert_eq!(id, "a-big");
    let st = f.st();
    assert!(st.uploads.is_empty(), "no single PUT");
    let acts: Vec<&str> = st
        .multipart
        .iter()
        .map(|b| b["action"].as_str().unwrap())
        .collect();
    assert_eq!(acts, ["start", "parts", "complete"]);
    for b in &st.multipart {
        assert_eq!(b["size_bytes"], 11);
    }
    assert_eq!(st.multipart[1]["upload_id"], "up-1");
    let chunks: [&[u8]; 3] = [b"hell", b"o wo", b"rld"];
    let want: Vec<Value> = chunks
        .iter()
        .enumerate()
        .map(|(i, c)| json!({"number": i + 1, "sha256": b64(&Sha256::digest(c))}))
        .collect();
    assert_eq!(st.multipart[1]["parts"], json!(want));
    // Each part went with its own checksum header, and they join to the file.
    let mut joined = vec![];
    for (i, (n, sum, body)) in st.parts.iter().enumerate() {
        assert_eq!(*n, i as u64 + 1);
        assert_eq!(sum, &b64(&Sha256::digest(body)));
        joined.extend_from_slice(body);
    }
    assert_eq!(joined, data);
    let done: Vec<Value> = (1..=3)
        .map(|n| {
            json!({"number": n, "sha256": want[n - 1]["sha256"], "etag": format!("\"etag-{n}\"")})
        })
        .collect();
    assert_eq!(st.multipart[2]["parts"], json!(done));
    assert_eq!(st.multipart[2]["upload_id"], "up-1");
    // Then the artifact is completed with the whole file's digest, as before.
    assert_eq!(
        st.completed[0],
        json!({"digest": format!("sha256:{}", hexd(&data)), "size_bytes": 11})
    );
}

#[test]
fn a_file_at_the_threshold_or_with_parts_off_is_one_put() {
    for above in [0, 11] {
        let f = parts_fake(above, 4);
        f.client
            .upload_artifact("proj-1", "small", "v1", b"hello world")
            .unwrap();
        assert_eq!(f.st().uploads["small"], b"hello world");
        assert!(f.st().multipart.is_empty());
    }
}

#[test]
fn a_failed_part_is_tried_twice_more_with_fresh_urls() {
    let f = parts_fake(1, 4);
    f.st().part_failures.insert(2, 2);
    f.client
        .upload_artifact("proj-1", "big", "v1", b"hello world")
        .unwrap();
    assert_eq!(f.st().part_puts, [1, 2, 2, 2, 3]);
    assert_eq!(
        actions(&f),
        ["start", "parts", "parts", "parts", "complete"]
    );
    let st = f.st();
    assert_eq!(st.multipart[2]["parts"].as_array().unwrap().len(), 1);
    assert_eq!(st.multipart[2]["parts"][0]["number"], 2);
    assert_eq!(st.completed.len(), 1);
}

#[test]
fn a_part_that_keeps_failing_aborts_the_upload() {
    let f = parts_fake(1, 4);
    f.st().part_failures.insert(2, 3);
    let e = f
        .client
        .upload_artifact("proj-1", "big", "v1", b"hello world")
        .unwrap_err();
    assert_eq!(e.status, 500);
    assert!(e.message.contains("multipart part 2"), "{e}");
    assert!(!e.to_string().contains("sig-secret"), "{e}");
    assert!(!format!("{e:?}").contains("sig-secret"), "{e:?}");
    assert_eq!(f.st().part_puts, [1, 2, 2, 2]);
    assert_eq!(actions(&f), ["start", "parts", "parts", "parts", "abort"]);
    assert_eq!(f.st().multipart[4]["upload_id"], "up-1");
    assert!(f.st().completed.is_empty());
}

#[test]
fn parts_are_signed_in_batches_of_at_most_100() {
    let f = parts_fake(1, 1);
    let data: Vec<u8> = (0..250u32).map(|i| i as u8).collect();
    f.client
        .upload_artifact("proj-1", "big", "v1", &data)
        .unwrap();
    let st = f.st();
    let sizes: Vec<usize> = st
        .multipart
        .iter()
        .filter(|b| b["action"] == "parts")
        .map(|b| b["parts"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, [100, 100, 50]);
    assert_eq!(
        st.multipart.last().unwrap()["parts"]
            .as_array()
            .unwrap()
            .len(),
        250
    );
}

#[test]
fn a_part_plan_that_does_not_fit_is_aborted() {
    // Parts larger than 64 MiB are not a plan the coordinator makes.
    let f = parts_fake(1, (64 << 20) + 1);
    let e = f
        .client
        .upload_artifact("proj-1", "big", "v1", b"hello world")
        .unwrap_err();
    assert_eq!(e.code, "decode");
    assert_eq!(actions(&f), ["start", "abort"]);
    assert!(f.st().parts.is_empty());
}

#[test]
fn failure_reasons() {
    assert_eq!(FAILURE_INPUT_DIGEST_MISMATCH, "input_digest_mismatch");
    assert_eq!(
        pogoro::FAILURE_EGRESS_GATEWAY_PREFIX,
        "egress_gateway_unavailable:"
    );
}

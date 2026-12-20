//! The coordinator-signed relay list and the dial guard.
//!
//! The list names each relay by DNS name only, with its ports and the SHA-256
//! pin of its TLS key. It is accepted only when its ed25519 signature checks
//! against a coordinator relay key, with the relay-list domain separation
//! (`"pogoro relay list v1" || 0x00 || payload`), so a splice ticket can never
//! pass as a list. [`Guard`] refuses every name that is not on a list valid
//! now, and every IP literal: the SDK never dials anything else.

use ring::signature::{UnparsedPublicKey, ED25519};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::util::{b64_decode, b64_decode_any, hex_decode, parse_rfc3339, Alphabet, Padding};

/// The domain separation prefix of a signed relay list.
pub(crate) const DOMAIN_RELAY_LIST: &str = "pogoro relay list v1";
/// The most relays one list may name.
pub(crate) const MAX_RELAYS: usize = 64;
/// The largest signed relay list document accepted, in bytes.
pub(crate) const MAX_DOC_BYTES: usize = 64 << 10;
/// The longest validity a list may claim, in nanoseconds (30 days).
const MAX_VALIDITY_NS: i128 = 30 * 24 * 3600 * 1_000_000_000;
/// A list may be issued up to 5 minutes in the future (clock skew).
const ISSUE_SKEW_NS: i128 = 5 * 60 * 1_000_000_000;

/// One relay on a verified list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Relay {
    pub name: String,
    pub quic_port: u16,
    pub tls_port: u16,
    /// SHA-256 of the relay's TLS SubjectPublicKeyInfo.
    pub key_pin: [u8; 32],
    pub region: String,
}

/// A verified relay list.
#[derive(Debug, Clone)]
pub(crate) struct List {
    /// Increases with every list the coordinator publishes (read by tests).
    #[allow(dead_code)]
    pub serial: i64,
    pub issued_at: i128,
    pub expires_at: i128,
    pub relays: Vec<Relay>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SignedDoc {
    #[serde(default)]
    key_id: String,
    #[serde(default)]
    payload: String,
    #[serde(default)]
    signature: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireList {
    #[serde(default)]
    serial: i64,
    #[serde(default)]
    issued_at: Option<String>,
    #[serde(default)]
    expires_at: Option<String>,
    #[serde(default)]
    relays: Vec<WireRelay>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRelay {
    #[serde(default)]
    name: String,
    #[serde(default)]
    quic_port: i64,
    #[serde(default)]
    tls_port: i64,
    #[serde(default)]
    key_pin: String,
    #[serde(default)]
    region: String,
}

/// The id of an ed25519 public key: `rk-` and the hex of the first 8 bytes
/// of its SHA-256.
pub(crate) fn key_id(public: &[u8; 32]) -> [u8; 8] {
    let sum = Sha256::digest(public);
    let mut id = [0u8; 8];
    id.copy_from_slice(&sum[..8]);
    id
}

fn parse_key_id(s: &str) -> Result<[u8; 8], String> {
    let raw = s.trim().strip_prefix("rk-");
    match raw.and_then(hex_decode) {
        Some(b) if b.len() == 8 => Ok(b.try_into().expect("8 bytes")),
        _ => Err(format!(
            "relay key id {s:?}: want rk- and 16 hex characters"
        )),
    }
}

/// A comma-separated list of base64 ed25519 public keys
/// (as in `PGR_RELAY_TICKET_PUBLIC_KEYS`).
pub(crate) fn parse_public_keys(text: &str) -> Result<Vec<[u8; 32]>, String> {
    let mut out = vec![];
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match b64_decode_any(part) {
            Some(b) if b.len() == 32 => out.push(b.try_into().expect("32 bytes")),
            _ => {
                return Err(format!(
                "PGR_RELAY_TICKET_PUBLIC_KEYS: {part:?} is not a base64 32-byte ed25519 public key"
            ))
            }
        }
    }
    Ok(out)
}

/// Whether `name` may be a relay: a lowercase DNS name of at least two labels whose
/// last label is not numeric. IP literals in any spelling are refused.
pub(crate) fn valid_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 253 {
        return Err(format!(
            "relay name {name:?}: want a DNS name of 1 to 253 characters"
        ));
    }
    let trimmed = name.trim_matches(|c| c == '[' || c == ']');
    if trimmed.parse::<std::net::IpAddr>().is_ok() {
        return Err(format!(
            "relay name {name:?}: an IP address is not a relay name"
        ));
    }
    let labels: Vec<&str> = name.split('.').collect();
    if labels.len() < 2 {
        return Err(format!("relay name {name:?}: want a fully qualified name"));
    }
    for l in &labels {
        let b = l.as_bytes();
        if b.is_empty() || b.len() > 63 || b[0] == b'-' || b[b.len() - 1] == b'-' {
            return Err(format!("relay name {name:?}: bad label"));
        }
        if !b
            .iter()
            .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
        {
            return Err(format!(
                "relay name {name:?}: only lowercase letters, digits, hyphens and dots"
            ));
        }
    }
    let last = labels[labels.len() - 1];
    if last.parse::<u64>().is_ok() || last.starts_with("0x") {
        return Err(format!("relay name {name:?}: numeric top label"));
    }
    Ok(())
}

fn validate(w: WireList) -> Result<List, String> {
    if w.serial <= 0 {
        return Err("relaylist: serial must be positive".into());
    }
    let issued = w.issued_at.as_deref().and_then(parse_rfc3339);
    let expires = w.expires_at.as_deref().and_then(parse_rfc3339);
    let (issued, expires) = match (issued, expires) {
        (Some(i), Some(e)) if e > i && e - i <= MAX_VALIDITY_NS => (i, e),
        _ => return Err("relaylist: validity must be positive and at most 720h0m0s".into()),
    };
    if w.relays.is_empty() || w.relays.len() > MAX_RELAYS {
        return Err(format!("relaylist: want 1 to {MAX_RELAYS} relays"));
    }
    let mut relays: Vec<Relay> = Vec::with_capacity(w.relays.len());
    for r in w.relays {
        valid_name(&r.name)?;
        if relays.iter().any(|x| x.name == r.name) {
            return Err(format!("relaylist: {} listed twice", r.name));
        }
        let port = |p: i64| u16::try_from(p).ok().filter(|&p| p >= 1);
        let (Some(quic_port), Some(tls_port)) = (port(r.quic_port), port(r.tls_port)) else {
            return Err(format!("relaylist: {}: ports must be 1 to 65535", r.name));
        };
        let pin = b64_decode(&r.key_pin, Alphabet::Std, Padding::Required)
            .filter(|p| p.len() == 32)
            .ok_or_else(|| format!("relaylist: {}: key_pin must be a base64 SHA-256", r.name))?;
        match r.region.as_str() {
            "" | "east" | "central" | "south" | "west" => {}
            _ => {
                return Err(format!(
                    "relaylist: {}: region must be east, central, south or west",
                    r.name
                ))
            }
        }
        relays.push(Relay {
            name: r.name,
            quic_port,
            tls_port,
            key_pin: pin.try_into().expect("32 bytes"),
            region: r.region,
        });
    }
    Ok(List {
        serial: w.serial,
        issued_at: issued,
        expires_at: expires,
        relays,
    })
}

/// Check a signed document against `keys` and return the
/// list it carries, which must be valid at `now` (nanoseconds since the epoch).
pub(crate) fn verify(keys: &[[u8; 32]], doc: &[u8], now: i128) -> Result<List, String> {
    if doc.len() > MAX_DOC_BYTES {
        return Err(format!("relaylist: document over {MAX_DOC_BYTES} bytes"));
    }
    let signed: SignedDoc = serde_json::from_slice(doc).map_err(|e| format!("relaylist: {e}"))?;
    let id = parse_key_id(&signed.key_id)?;
    let payload = b64_decode(&signed.payload, Alphabet::Std, Padding::Required)
        .ok_or("relaylist: payload is not base64")?;
    let sig = b64_decode(&signed.signature, Alphabet::Std, Padding::Required)
        .ok_or("relaylist: signature is not base64")?;
    let key = keys
        .iter()
        .find(|k| key_id(k) == id)
        .ok_or("relay key: unknown key id")?;
    let mut msg = Vec::with_capacity(DOMAIN_RELAY_LIST.len() + 1 + payload.len());
    msg.extend_from_slice(DOMAIN_RELAY_LIST.as_bytes());
    msg.push(0);
    msg.extend_from_slice(&payload);
    if sig.len() != 64
        || UnparsedPublicKey::new(&ED25519, key)
            .verify(&msg, &sig)
            .is_err()
    {
        return Err("relay key: signature invalid".into());
    }
    let wire: WireList = serde_json::from_slice(&payload).map_err(|e| format!("relaylist: {e}"))?;
    let list = validate(wire)?;
    if now < list.issued_at - ISSUE_SKEW_NS || now >= list.expires_at {
        return Err("relaylist: relay list expired or not yet valid".into());
    }
    Ok(list)
}

/// The dial guard: the only way the SDK picks something to dial.
#[derive(Debug, Clone)]
pub(crate) struct Guard {
    list: List,
}

/// Refusal text of the guard.
pub(crate) const NOT_RELAY: &str = "relaylist: not a relay on the signed relay list; only relay host names from the coordinator's list may be dialed";

impl Guard {
    pub fn new(list: List) -> Self {
        Guard { list }
    }

    /// The listed relay named `name`, valid at `now`.
    pub fn relay(&self, name: &str, now: i128) -> Result<&Relay, String> {
        if now >= self.list.expires_at {
            return Err("relaylist: relay list expired or not yet valid".into());
        }
        if valid_name(name).is_err() {
            return Err(NOT_RELAY.into());
        }
        self.list
            .relays
            .iter()
            .find(|r| r.name == name)
            .ok_or_else(|| NOT_RELAY.into())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::relay::util::b64_encode;
    use ring::signature::{Ed25519KeyPair, KeyPair};

    pub(crate) fn signer(seed: u8) -> (Ed25519KeyPair, [u8; 32]) {
        let kp = Ed25519KeyPair::from_seed_unchecked(&[seed; 32]).unwrap();
        let public: [u8; 32] = kp.public_key().as_ref().try_into().unwrap();
        (kp, public)
    }

    pub(crate) fn sign_with(
        kp: &Ed25519KeyPair,
        public: &[u8; 32],
        domain: &str,
        payload: &str,
    ) -> Vec<u8> {
        let mut msg = domain.as_bytes().to_vec();
        msg.push(0);
        msg.extend_from_slice(payload.as_bytes());
        let sig = kp.sign(&msg);
        let id: String = key_id(public).iter().map(|b| format!("{b:02x}")).collect();
        serde_json::to_vec(&serde_json::json!({
            "key_id": format!("rk-{id}"),
            "payload": b64_encode(payload.as_bytes()),
            "signature": b64_encode(sig.as_ref()),
        }))
        .unwrap()
    }

    const PIN: &str = "Sdb8Dx339jwcqJQ8S5ckqtywceSJE+DZu074nAQoJYk=";

    fn payload(relays: &str) -> String {
        format!(
            r#"{{"serial":3,"issued_at":"2026-12-18T05:00:00Z","expires_at":"2026-12-19T05:00:00Z","relays":[{relays}]}}"#
        )
    }

    fn relay(name: &str) -> String {
        format!(
            r#"{{"name":"{name}","quic_port":443,"tls_port":443,"key_pin":"{PIN}","region":"east"}}"#
        )
    }

    fn at(s: &str) -> i128 {
        parse_rfc3339(s).unwrap()
    }

    #[test]
    fn verifies_and_guards() {
        let (kp, public) = signer(7);
        let doc = sign_with(
            &kp,
            &public,
            DOMAIN_RELAY_LIST,
            &payload(&relay("use1.relay.pogoro.net")),
        );
        let now = at("2026-12-18T06:00:00Z");
        let list = verify(&[public], &doc, now).unwrap();
        assert_eq!(list.serial, 3);
        assert_eq!(list.relays[0].tls_port, 443);
        let g = Guard::new(list);
        assert!(g.relay("use1.relay.pogoro.net", now).is_ok());
        for bad in [
            "other.relay.pogoro.net",
            "127.0.0.1",
            "[::1]",
            "::1",
            "USE1.relay.pogoro.net",
            "",
        ] {
            assert_eq!(g.relay(bad, now).unwrap_err(), NOT_RELAY, "{bad}");
        }
        // Expired list: every name refused.
        assert!(g
            .relay("use1.relay.pogoro.net", at("2026-12-19T05:00:00Z"))
            .unwrap_err()
            .contains("expired"));
    }

    #[test]
    fn refuses_bad_documents() {
        let (kp, public) = signer(7);
        let (_, other) = signer(8);
        let now = at("2026-12-18T06:00:00Z");
        let good = payload(&relay("use1.relay.pogoro.net"));
        // Another key.
        let doc = sign_with(&kp, &public, DOMAIN_RELAY_LIST, &good);
        assert!(verify(&[other], &doc, now)
            .unwrap_err()
            .contains("unknown key"));
        // The ticket domain: a ticket signature never passes as a list.
        let doc = sign_with(&kp, &public, "pogoro relay ticket v1", &good);
        assert!(verify(&[public], &doc, now)
            .unwrap_err()
            .contains("signature invalid"));
        // A changed payload.
        let mut v: serde_json::Value =
            serde_json::from_slice(&sign_with(&kp, &public, DOMAIN_RELAY_LIST, &good)).unwrap();
        v["payload"] = serde_json::json!(b64_encode(good.replace("443", "444").as_bytes()));
        assert!(verify(&[public], &serde_json::to_vec(&v).unwrap(), now).is_err());
        // Unknown fields, IP names, bad ports, regions, pins, duplicates.
        for bad in [
            payload(&relay("1.2.3.4")),
            payload(&relay("localhost")),
            payload(&relay("a.b.123")),
            payload(&format!(
                "{},{}",
                relay("a.relay.test"),
                relay("a.relay.test")
            )),
            payload(&relay("a.relay.test").replace("\"east\"", "\"north\"")),
            payload(&relay("a.relay.test").replace("\"tls_port\":443", "\"tls_port\":0")),
            payload(&relay("a.relay.test").replace(PIN, "AAAA")),
            payload(&relay("a.relay.test").replace("\"region\"", "\"ip\":\"1.2.3.4\",\"region\"")),
            payload(""),
            payload(&relay("a.relay.test")).replace("\"serial\":3", "\"serial\":0"),
            payload(&relay("a.relay.test")).replace("2026-12-19T05", "2027-02-19T05"),
        ] {
            let doc = sign_with(&kp, &public, DOMAIN_RELAY_LIST, &bad);
            assert!(verify(&[public], &doc, now).is_err(), "{bad}");
        }
        // Outside the validity window.
        let doc = sign_with(&kp, &public, DOMAIN_RELAY_LIST, &good);
        assert!(verify(&[public], &doc, at("2026-12-18T04:54:00Z")).is_err());
        assert!(verify(&[public], &doc, at("2026-12-18T04:56:00Z")).is_ok());
        assert!(verify(&[public], &doc, at("2026-12-19T05:00:00Z")).is_err());
    }

    #[test]
    fn public_keys() {
        let (_, public) = signer(1);
        let text = format!(" {} ,,{}", b64_encode(&public), b64_encode(&public));
        assert_eq!(parse_public_keys(&text).unwrap(), vec![public, public]);
        assert!(parse_public_keys("AAAA").is_err());
        assert!(parse_public_keys("").unwrap().is_empty());
    }

    #[test]
    fn names() {
        for ok in ["use1.relay.pogoro.net", "a.b", "r-1.x0"] {
            assert!(valid_name(ok).is_ok(), "{ok}");
        }
        for bad in [
            "a", "a..b", "-a.b", "a-.b", "A.b", "a_b.c", "a.0x1f", "10.0.0.1", "[::1]", "a.b.",
            "a.b:443",
        ] {
            assert!(valid_name(bad).is_err(), "{bad}");
        }
    }
}

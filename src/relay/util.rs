//! Small codecs the relay code needs without new dependencies: base64 in the
//! alphabets Go's `encoding/base64` uses, RFC 3339 times as Go writes them,
//! and job ids.

/// A base64 alphabet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Alphabet {
    /// `+` and `/` (Go `StdEncoding`).
    Std,
    /// `-` and `_` (Go `URLEncoding`).
    Url,
}

/// Whether `=` padding is required or refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Padding {
    Required,
    None,
}

fn value(c: u8, a: Alphabet) -> Option<u8> {
    Some(match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' if a == Alphabet::Std => 62,
        b'/' if a == Alphabet::Std => 63,
        b'-' if a == Alphabet::Url => 62,
        b'_' if a == Alphabet::Url => 63,
        _ => return None,
    })
}

/// Decode `s` exactly as Go's matching encoding does (newlines aside): the
/// padding must be as asked, and a trailing group of one character is refused.
pub(crate) fn b64_decode(s: &str, a: Alphabet, p: Padding) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    let body = match p {
        Padding::Required => {
            if !b.len().is_multiple_of(4) {
                return None;
            }
            let pad = b.iter().rev().take_while(|&&c| c == b'=').count();
            if pad > 2 {
                return None;
            }
            &b[..b.len() - pad]
        }
        Padding::None => b,
    };
    if p == Padding::Required && !b.is_empty() {
        // With padding, the body length fixes the pad count.
        let want = match body.len() % 4 {
            0 => 0,
            2 => 2,
            3 => 1,
            _ => return None,
        };
        if b.len() - body.len() != want {
            return None;
        }
    }
    if body.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    for chunk in body.chunks(4) {
        let mut n: u32 = 0;
        for (i, &c) in chunk.iter().enumerate() {
            n |= (value(c, a)? as u32) << (18 - 6 * i);
        }
        out.push((n >> 16) as u8);
        if chunk.len() > 2 {
            out.push((n >> 8) as u8);
        }
        if chunk.len() > 3 {
            out.push(n as u8);
        }
    }
    Some(out)
}

/// Any of Go's four base64 encodings (standard or URL, padded or not), after
/// trimming spaces: how relay keys are read.
pub(crate) fn b64_decode_any(s: &str) -> Option<Vec<u8>> {
    let s = s.trim();
    for (a, p) in [
        (Alphabet::Std, Padding::Required),
        (Alphabet::Std, Padding::None),
        (Alphabet::Url, Padding::Required),
        (Alphabet::Url, Padding::None),
    ] {
        if let Some(b) = b64_decode(s, a, p) {
            return Some(b);
        }
    }
    None
}

/// Standard base64 with padding.
pub(crate) fn b64_encode(b: &[u8]) -> String {
    crate::upload::base64(b)
}

/// Nanoseconds since the Unix epoch of an RFC 3339 time (`2026-12-18T05:00:00Z`,
/// with optional fractional seconds and a `Z` or `+hh:mm` offset).
pub(crate) fn parse_rfc3339(s: &str) -> Option<i128> {
    let b = s.as_bytes();
    if b.len() < 20 || b[4] != b'-' || b[7] != b'-' || !(b[10] == b'T' || b[10] == b't') {
        return None;
    }
    if b[13] != b':' || b[16] != b':' {
        return None;
    }
    let num = |r: std::ops::Range<usize>| -> Option<i64> {
        let t = s.get(r)?;
        if !t.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        t.parse().ok()
    };
    let (y, mo, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let (h, mi, sec) = (num(11..13)?, num(14..16)?, num(17..19)?);
    if !(1..=12).contains(&mo) || d < 1 || d > days_in_month(y, mo) || h > 23 || mi > 59 || sec > 59
    {
        return None;
    }
    let mut i = 19;
    let mut nanos: i128 = 0;
    if b.get(i) == Some(&b'.') {
        i += 1;
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let frac = &s[start..i];
        if frac.is_empty() || frac.len() > 9 {
            return None;
        }
        nanos = format!("{frac:0<9}").parse::<i128>().ok()?;
    }
    let offset: i64 = match b.get(i) {
        Some(b'Z') | Some(b'z') if i + 1 == b.len() => 0,
        Some(&sign) if (sign == b'+' || sign == b'-') && i + 6 == b.len() && b[i + 3] == b':' => {
            let oh = num(i + 1..i + 3)?;
            let om = num(i + 4..i + 6)?;
            let o = oh * 3600 + om * 60;
            if sign == b'+' {
                o
            } else {
                -o
            }
        }
        _ => return None,
    };
    let days = days_from_civil(y, mo, d);
    let secs = days * 86400 + h * 3600 + mi * 60 + sec - offset;
    Some(secs as i128 * 1_000_000_000 + nanos)
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        _ => 28,
    }
}

/// Days since 1970-01-01 of a proleptic Gregorian date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Now, in nanoseconds since the Unix epoch.
pub(crate) fn now_nanos() -> i128 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(e) => -(e.duration().as_nanos() as i128),
    }
}

/// The 16 bytes of a job id written as a UUID (36 characters with hyphens,
/// or 32 hex characters).
pub(crate) fn parse_uuid(s: &str) -> Option<[u8; 16]> {
    let hex: String = match s.len() {
        36 => {
            let b = s.as_bytes();
            if b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
                return None;
            }
            s.chars().filter(|&c| c != '-').collect()
        }
        32 => s.to_string(),
        _ => return None,
    };
    let bytes = hex_decode(&hex)?;
    bytes.try_into().ok()
}

/// Lower- or upper-case hex.
pub(crate) fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_like_go() {
        let std = |s: &str| b64_decode(s, Alphabet::Std, Padding::Required);
        assert_eq!(std("Zm9vYmFy").unwrap(), b"foobar");
        assert_eq!(std("Zm8=").unwrap(), b"fo");
        assert_eq!(std("Zg==").unwrap(), b"f");
        assert_eq!(std("").unwrap(), b"");
        assert!(std("Zm8").is_none());
        assert!(std("Zg=").is_none());
        assert!(std("Z===").is_none());
        assert!(std("-_8=").is_none());
        let raw_url = |s: &str| b64_decode(s, Alphabet::Url, Padding::None);
        assert_eq!(raw_url("-_8").unwrap(), vec![0xfb, 0xff]);
        assert!(raw_url("-_8=").is_none());
        assert!(raw_url("A").is_none());
        assert_eq!(b64_decode_any(" -_8 ").unwrap(), vec![0xfb, 0xff]);
        assert_eq!(b64_decode_any("+/8=").unwrap(), vec![0xfb, 0xff]);
        for n in 0..40u8 {
            let data: Vec<u8> = (0..n).map(|i| i.wrapping_mul(37)).collect();
            assert_eq!(std(&b64_encode(&data)).unwrap(), data);
        }
    }

    #[test]
    fn rfc3339_like_go() {
        assert_eq!(parse_rfc3339("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(
            parse_rfc3339("2026-12-18T05:00:00Z"),
            Some(1_797_570_000 * 1_000_000_000)
        );
        assert_eq!(
            parse_rfc3339("2026-12-18T06:00:00.5+01:00"),
            Some(1_797_570_000 * 1_000_000_000 + 500_000_000)
        );
        assert_eq!(
            parse_rfc3339("2024-02-29T00:00:00Z"),
            Some(1_709_164_800 * 1_000_000_000)
        );
        assert!(parse_rfc3339("2025-02-29T00:00:00Z").is_none());
        assert!(parse_rfc3339("2026-12-18 05:00:00Z").is_none());
        assert!(parse_rfc3339("2026-12-18T05:00:00").is_none());
    }

    #[test]
    fn uuids() {
        let id = parse_uuid("0a1b2c3d-4e5f-6071-8293-a4b5c6d7e8f9").unwrap();
        assert_eq!(id[0], 0x0a);
        assert_eq!(id[15], 0xf9);
        assert!(parse_uuid("0a1b2c3d4e5f-6071-8293-a4b5c6d7e8f9x").is_none());
        assert!(parse_uuid("zz1b2c3d-4e5f-6071-8293-a4b5c6d7e8f9").is_none());
    }
}

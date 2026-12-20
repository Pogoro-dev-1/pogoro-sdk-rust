//! The framing of a relayed transfer, sender side: one manifest (path,
//! size, SHA-256 per file), 4 MiB chunks with offsets, at most 4 chunks unacknowledged, and a resume from
//! the receiver's acknowledged offsets on every new stream.
//!
//! Messages (integers big endian):
//!
//! ```text
//! STATE 1 | u32 n | n x u64 offset     receiver: where each file stands
//! DATA  2 | u32 file | u64 offset | u32 len | payload   sender
//! ACK   3 | u32 file | u64 offset      receiver
//! DONE  4                              receiver: every file verified
//! ERROR 5 | u8 code                    either side
//! ```

use std::fs::File as FsFile;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

/// The size of one data chunk.
pub(crate) const CHUNK_SIZE: usize = 4 << 20;
/// How many chunks may be unacknowledged.
pub(crate) const WINDOW: usize = 4;
const MAX_PATH_BYTES: usize = 1024;
const MAX_NAME_BYTES: usize = 255;

const MSG_STATE: u8 = 1;
const MSG_DATA: u8 = 2;
const MSG_ACK: u8 = 3;
const MSG_DONE: u8 = 4;
const MSG_ERROR: u8 = 5;

/// Error codes of the transfer protocol.
pub(crate) const CODE_PROTOCOL: u8 = 1;
pub(crate) const CODE_DIGEST_MISMATCH: u8 = 2;
pub(crate) const CODE_LIMIT: u8 = 3;
pub(crate) const CODE_LOCAL: u8 = 4;

/// One manifest entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct File {
    /// Relative to the job's scratch area (`/work`), '/'-separated.
    pub path: String,
    pub size: u64,
    pub sha256: [u8; 32],
}

/// Whether `p` may be a transfer path: the artifact name rules, plus no colon.
pub(crate) fn validate_path(p: &str) -> Result<(), String> {
    let bad = |why: &str| Err(format!("xfer: path not allowed: {p:?}: {why}"));
    if p.is_empty() || p.len() > MAX_PATH_BYTES {
        return bad(&format!("want 1 to {MAX_PATH_BYTES} bytes"));
    }
    if p.starts_with('/') || p.ends_with('/') || p.contains("//") {
        return bad("absolute, trailing or doubled slash");
    }
    if p.contains('\\') || p.contains(':') {
        return bad("backslash or colon");
    }
    if p.chars()
        .any(|c| (c as u32) < 0x20 || c as u32 == 0x7f || (0x80..0xa0).contains(&(c as u32)))
    {
        return bad("control character");
    }
    for seg in p.split('/') {
        if seg == "." || seg == ".." {
            return bad("dot segment");
        }
        if seg.len() > MAX_NAME_BYTES {
            return bad(&format!("a segment over {MAX_NAME_BYTES} bytes"));
        }
    }
    Ok(())
}

/// Check a manifest against the transfer limits (the manifest's own count
/// and sizes): every path, no two paths that differ only in case, and no path
/// under another file.
pub(crate) fn validate_manifest(m: &[File]) -> Result<(), String> {
    let mut seen = std::collections::HashSet::new();
    for f in m {
        validate_path(&f.path)?;
        if !seen.insert(f.path.to_lowercase()) {
            return Err(format!("xfer: path not allowed: {:?} named twice", f.path));
        }
    }
    for f in m {
        let key = f.path.to_lowercase();
        for (i, _) in key.match_indices('/') {
            if seen.contains(&key[..i]) {
                return Err(format!(
                    "xfer: path not allowed: {:?} is under the file {:?}",
                    f.path,
                    &key[..i]
                ));
            }
        }
    }
    Ok(())
}

/// Why a send ended.
#[derive(Debug)]
pub(crate) enum XferError {
    /// The receiver stopped the transfer with this code.
    Remote(u8),
    /// The receiver broke the framing.
    Protocol(String),
    /// A local file could not be read (it changed since the manifest?).
    Local(String),
    /// The stream failed.
    Io(io::Error),
}

impl std::fmt::Display for XferError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            XferError::Remote(c) => write!(
                f,
                "xfer: the other end stopped the transfer: {}",
                match *c {
                    CODE_PROTOCOL => "protocol",
                    CODE_DIGEST_MISMATCH => "input_digest_mismatch",
                    CODE_LIMIT => "limit",
                    CODE_LOCAL => "local_error",
                    _ => "unknown",
                }
            ),
            XferError::Protocol(m) => write!(f, "xfer: protocol violation: {m}"),
            XferError::Local(m) => f.write_str(m),
            XferError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl From<io::Error> for XferError {
    fn from(e: io::Error) -> Self {
        XferError::Io(e)
    }
}

enum Msg {
    State(Vec<u64>),
    Ack(u32, u64),
    Done,
    Error(u8),
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_be_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_be_bytes(b))
}

/// One message from the receiver. DATA from the receiver is a protocol error.
fn read_message<R: Read>(r: &mut R, max_files: usize) -> Result<Msg, XferError> {
    let mut t = [0u8; 1];
    r.read_exact(&mut t)?;
    Ok(match t[0] {
        MSG_STATE => {
            let n = read_u32(r)? as usize;
            if n > max_files {
                return Err(XferError::Protocol(format!("state for {n} files")));
            }
            let mut offsets = Vec::with_capacity(n);
            for _ in 0..n {
                offsets.push(read_u64(r)?);
            }
            Msg::State(offsets)
        }
        MSG_ACK => Msg::Ack(read_u32(r)?, read_u64(r)?),
        MSG_DONE => Msg::Done,
        MSG_ERROR => {
            let mut c = [0u8; 1];
            r.read_exact(&mut c)?;
            Msg::Error(c[0])
        }
        other => return Err(XferError::Protocol(format!("unexpected message {other}"))),
    })
}

fn send_error<W: Write>(w: &mut W, code: u8) {
    let _ = w.write_all(&[MSG_ERROR, code]);
    let _ = w.flush();
}

/// Sends the files of a manifest; the paths of the local files are in the
/// same order. It keeps no state between streams: the receiver says where
/// each file stands, so a send on a new stream after a dropped link resumes.
pub(crate) struct Sender<'a> {
    pub manifest: &'a [File],
    pub local: &'a [PathBuf],
    /// Payload bytes of every chunk written, for the caller's count.
    pub sent: u64,
}

impl<'a> Sender<'a> {
    pub fn new(manifest: &'a [File], local: &'a [PathBuf]) -> Self {
        Sender {
            manifest,
            local,
            sent: 0,
        }
    }

    /// Send whatever the receiver lacks over `conn` and return once it
    /// reports every file verified.
    pub fn send<C: Read + Write>(&mut self, conn: &mut C) -> Result<(), XferError> {
        let m = self.manifest;
        let first = read_message(conn, m.len())?;
        let offsets = match first {
            Msg::Error(c) => return Err(XferError::Remote(c)),
            Msg::State(o) if o.len() == m.len() => o,
            _ => {
                send_error(conn, CODE_PROTOCOL);
                return Err(XferError::Protocol("expected the receiver's state".into()));
            }
        };
        if offsets.iter().zip(m).any(|(&o, f)| o > f.size) {
            send_error(conn, CODE_PROTOCOL);
            return Err(XferError::Protocol("state past the end of a file".into()));
        }
        let mut acked = offsets.clone();
        let mut sent = offsets.clone();
        let mut in_flight = 0usize;
        let mut buf = vec![0u8; 17 + CHUNK_SIZE];
        for (i, f) in m.iter().enumerate() {
            let mut off = offsets[i];
            if off >= f.size {
                continue;
            }
            let mut file = match FsFile::open(&self.local[i]) {
                Ok(file) => file,
                Err(e) => {
                    send_error(conn, CODE_LOCAL);
                    return Err(XferError::Local(format!("xfer: open {:?}: {e}", f.path)));
                }
            };
            if let Err(e) = file.seek(SeekFrom::Start(off)) {
                send_error(conn, CODE_LOCAL);
                return Err(XferError::Local(format!("xfer: seek {:?}: {e}", f.path)));
            }
            while off < f.size {
                let n = (CHUNK_SIZE as u64).min(f.size - off) as usize;
                buf[0] = MSG_DATA;
                buf[1..5].copy_from_slice(&(i as u32).to_be_bytes());
                buf[5..13].copy_from_slice(&off.to_be_bytes());
                buf[13..17].copy_from_slice(&(n as u32).to_be_bytes());
                if let Err(e) = file.read_exact(&mut buf[17..17 + n]) {
                    send_error(conn, CODE_LOCAL);
                    return Err(XferError::Local(format!(
                        "xfer: read {:?}: {e} (the file changed since the manifest was made?)",
                        f.path
                    )));
                }
                // Wait for a slot in the window.
                while in_flight >= WINDOW {
                    match read_message(conn, m.len())? {
                        Msg::Ack(file, offset) => {
                            ack(&mut acked, &sent, &mut in_flight, file, offset)?
                        }
                        Msg::Done => {
                            return Err(XferError::Protocol("receiver finished early".into()))
                        }
                        Msg::Error(c) => return Err(XferError::Remote(c)),
                        Msg::State(_) => {
                            return Err(XferError::Protocol("unexpected message 1".into()))
                        }
                    }
                }
                sent[i] = off + n as u64;
                conn.write_all(&buf[..17 + n])?;
                conn.flush()?;
                in_flight += 1;
                self.sent += n as u64;
                off += n as u64;
            }
        }
        loop {
            match read_message(conn, m.len())? {
                Msg::Ack(file, offset) => ack(&mut acked, &sent, &mut in_flight, file, offset)?,
                Msg::Done => return Ok(()),
                Msg::Error(c) => return Err(XferError::Remote(c)),
                Msg::State(_) => return Err(XferError::Protocol("unexpected message 1".into())),
            }
        }
    }
}

fn ack(
    acked: &mut [u64],
    sent: &[u64],
    in_flight: &mut usize,
    file: u32,
    offset: u64,
) -> Result<(), XferError> {
    let i = file as usize;
    if i >= acked.len() || offset > sent[i] || offset <= acked[i] {
        return Err(XferError::Protocol("bad acknowledgement".into()));
    }
    if *in_flight == 0 {
        return Err(XferError::Protocol(
            "acknowledgement with nothing in flight".into(),
        ));
    }
    acked[i] = offset;
    *in_flight -= 1;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::collections::VecDeque;

    #[test]
    fn paths() {
        for ok in ["a", "data/x.csv", "a b/ü.txt"] {
            assert!(validate_path(ok).is_ok(), "{ok}");
        }
        for bad in [
            "",
            "/a",
            "a/",
            "a//b",
            "a\\b",
            "c:x",
            "a/../b",
            "./a",
            "a\u{1}",
            "a\u{85}",
            &"x".repeat(256),
        ] {
            assert!(validate_path(bad).is_err(), "{bad:?}");
        }
        let f = |p: &str| File {
            path: p.into(),
            size: 1,
            sha256: [0; 32],
        };
        assert!(validate_manifest(&[f("a"), f("b/c")]).is_ok());
        assert!(validate_manifest(&[f("A"), f("a")]).is_err());
        assert!(validate_manifest(&[f("a"), f("a/b")]).is_err());
        assert!(validate_manifest(&[f("x/y"), f("X/Y/z")]).is_err());
    }

    /// A scripted receiver: replies queued per DATA message.
    struct Fake {
        inbox: VecDeque<u8>,
        written: Vec<u8>,
        on_data: Box<dyn FnMut(u32, u64, u32) -> Vec<u8>>,
    }
    impl Read for Fake {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            let n = b.len().min(self.inbox.len());
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
            }
            for x in b.iter_mut().take(n) {
                *x = self.inbox.pop_front().unwrap();
            }
            Ok(n)
        }
    }
    impl Write for Fake {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            if b.len() >= 17 && b[0] == MSG_DATA {
                let file = u32::from_be_bytes(b[1..5].try_into().unwrap());
                let off = u64::from_be_bytes(b[5..13].try_into().unwrap());
                let len = u32::from_be_bytes(b[13..17].try_into().unwrap());
                let reply = (self.on_data)(file, off, len);
                self.inbox.extend(reply);
            }
            self.written.extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn state(offs: &[u64]) -> Vec<u8> {
        let mut b = vec![MSG_STATE];
        b.extend_from_slice(&(offs.len() as u32).to_be_bytes());
        for o in offs {
            b.extend_from_slice(&o.to_be_bytes());
        }
        b
    }
    fn ackmsg(file: u32, off: u64) -> Vec<u8> {
        let mut b = vec![MSG_ACK];
        b.extend_from_slice(&file.to_be_bytes());
        b.extend_from_slice(&off.to_be_bytes());
        b
    }

    fn files(dir: &std::path::Path, sizes: &[usize]) -> (Vec<File>, Vec<PathBuf>) {
        let mut m = vec![];
        let mut p = vec![];
        for (i, &s) in sizes.iter().enumerate() {
            let data: Vec<u8> = (0..s).map(|k| (k * 31 + i) as u8).collect();
            let path = dir.join(format!("f{i}"));
            std::fs::write(&path, &data).unwrap();
            m.push(File {
                path: format!("f{i}"),
                size: s as u64,
                sha256: Sha256::digest(&data).into(),
            });
            p.push(path);
        }
        (m, p)
    }

    #[test]
    fn sends_resumes_and_reads_errors() {
        let dir = std::env::temp_dir().join(format!("pogoro-xfer-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (m, p) = files(&dir, &[10, CHUNK_SIZE + 5, 0]);
        let total: u64 = m.iter().map(|f| f.size).sum();

        // Fresh: every chunk acknowledged, then done.
        let sizes: Vec<u64> = m.iter().map(|f| f.size).collect();
        let mut fake = Fake {
            inbox: state(&[0, 0, 0]).into(),
            written: vec![],
            on_data: Box::new(move |file, off, len| {
                let end = off + len as u64;
                let mut r = ackmsg(file, end);
                if file == 1 && end == sizes[1] {
                    r.push(MSG_DONE);
                }
                r
            }),
        };
        let mut s = Sender::new(&m, &p);
        s.send(&mut fake).unwrap();
        assert_eq!(s.sent, total);

        // Resume: the receiver has the first file and 4 MiB of the second.
        let mut fake = Fake {
            inbox: state(&[10, CHUNK_SIZE as u64, 0]).into(),
            written: vec![],
            on_data: Box::new(|file, off, len| {
                assert_eq!((file, off, len), (1, CHUNK_SIZE as u64, 5));
                let mut r = ackmsg(1, off + 5);
                r.push(MSG_DONE);
                r
            }),
        };
        let mut s = Sender::new(&m, &p);
        s.send(&mut fake).unwrap();
        assert_eq!(s.sent, 5);

        // A digest mismatch from the receiver.
        let mut fake = Fake {
            inbox: state(&[0, 0, 0]).into(),
            written: vec![],
            on_data: Box::new(|file, off, len| {
                if file == 1 {
                    vec![MSG_ERROR, CODE_DIGEST_MISMATCH]
                } else {
                    ackmsg(file, off + len as u64)
                }
            }),
        };
        let err = Sender::new(&m, &p).send(&mut fake).unwrap_err();
        assert!(
            matches!(err, XferError::Remote(CODE_DIGEST_MISMATCH)),
            "{err}"
        );

        // A bad state and a bad ack are protocol errors.
        let mut fake = Fake {
            inbox: state(&[0, 0]).into(),
            written: vec![],
            on_data: Box::new(|_, _, _| vec![]),
        };
        assert!(matches!(
            Sender::new(&m, &p).send(&mut fake),
            Err(XferError::Protocol(_))
        ));
        assert_eq!(&fake.written, &[MSG_ERROR, CODE_PROTOCOL]);
        let mut fake = Fake {
            inbox: state(&[0, 0, 0]).into(),
            written: vec![],
            on_data: Box::new(|file, off, len| ackmsg(file, off + len as u64 + 1)),
        };
        assert!(matches!(
            Sender::new(&m, &p).send(&mut fake),
            Err(XferError::Protocol(_))
        ));

        // A file shorter than its manifest entry: a local error, and the receiver is told.
        std::fs::write(&p[1], b"short").unwrap();
        let mut fake = Fake {
            inbox: state(&[10, 0, 0]).into(),
            written: vec![],
            on_data: Box::new(|_, _, _| vec![]),
        };
        assert!(matches!(
            Sender::new(&m, &p).send(&mut fake),
            Err(XferError::Local(_))
        ));
        assert_eq!(&fake.written, &[MSG_ERROR, CODE_LOCAL]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn window_bounds_unacknowledged_chunks() {
        let dir = std::env::temp_dir().join(format!("pogoro-xfer-w-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (m, p) = files(&dir, &[CHUNK_SIZE * 6]);
        // Acknowledge nothing until the window is full, then everything.
        let held = std::rc::Rc::new(std::cell::RefCell::new(vec![]));
        let h = held.clone();
        let mut fake = Fake {
            inbox: state(&[0]).into(),
            written: vec![],
            on_data: Box::new(move |file, off, len| {
                let mut h = h.borrow_mut();
                h.push((file, off + len as u64));
                assert!(h.len() <= WINDOW, "more than {WINDOW} chunks in flight");
                if h.len() == WINDOW || off + len as u64 == (CHUNK_SIZE * 6) as u64 {
                    let mut r = vec![];
                    for (f, o) in h.drain(..) {
                        r.extend(ackmsg(f, o));
                    }
                    if off + len as u64 == (CHUNK_SIZE * 6) as u64 {
                        r.push(MSG_DONE);
                    }
                    r
                } else {
                    vec![]
                }
            }),
        };
        Sender::new(&m, &p).send(&mut fake).unwrap();
        assert!(held.borrow().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

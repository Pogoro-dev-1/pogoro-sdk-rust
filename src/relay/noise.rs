//! End-to-end encryption of a relayed transfer, byte for byte as the Pogoro
//! host speaks it: `Noise_KK_25519_AESGCM_SHA256`.
//!
//! - Static keys: the client's is the job's own key (made per job, so no host
//!   can link two jobs to one customer); the host's is its transfer key,
//!   pinned by the coordinator. Nobody in the middle can finish the handshake
//!   without one of the two private keys.
//! - Prologue: `"pogoro relay transfer v1\0" || job id (16 bytes) || attempt
//!   (u16 big endian)`, so a stream cannot move to another job or attempt.
//! - Records: a 2-byte big-endian length and the bytes. Each handshake record
//!   starts with the version byte 1. After the handshake every record is an
//!   AES-256-GCM sealed frame whose nonce is a per-direction counter (4 zero
//!   bytes and the counter, big endian), so a dropped, replayed, reordered or
//!   altered frame ends the stream.
//! - Key confirmation: the client first sends one empty sealed frame.
//!
//! The SDK is only ever the client (the Noise initiator).

use std::io::{self, Read, Write};

use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use ring::hmac;
use ring::rand::{SecureRandom, SystemRandom};
use sha2::{Digest, Sha256};
use x25519_dalek::{PublicKey, StaticSecret};

/// The end-to-end protocol version byte.
pub(crate) const VERSION: u8 = 1;
const TAG: usize = 16;
/// The largest plaintext of one frame.
pub(crate) const MAX_PAYLOAD: usize = 65535 - TAG;
const PROTOCOL: &[u8] = b"Noise_KK_25519_AESGCM_SHA256";

/// An X25519 key pair.
#[derive(Clone)]
pub(crate) struct Key {
    private: [u8; 32],
    pub public: [u8; 32],
}

impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Key")
            .field("public", &self.public)
            .finish_non_exhaustive()
    }
}

impl Key {
    /// A fresh key pair: one per job.
    pub fn generate() -> io::Result<Key> {
        let mut private = [0u8; 32];
        SystemRandom::new()
            .fill(&mut private)
            .map_err(|_| io::Error::new(io::ErrorKind::Other, "no system randomness"))?;
        Ok(Key::from_private(private))
    }

    pub fn from_private(private: [u8; 32]) -> Key {
        let public = PublicKey::from(&StaticSecret::from(private)).to_bytes();
        Key { private, public }
    }

    fn dh(&self, remote: &[u8; 32]) -> io::Result<[u8; 32]> {
        let shared = StaticSecret::from(self.private)
            .diffie_hellman(&PublicKey::from(*remote))
            .to_bytes();
        // Go's curve25519.X25519 refuses a low-order point (all-zero output).
        if shared == [0u8; 32] {
            return Err(handshake_error());
        }
        Ok(shared)
    }
}

/// The error every failed handshake returns.
pub(crate) fn handshake_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "e2e: the other end of the relayed stream did not prove the pinned key",
    )
}

fn hmac256(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let k = hmac::Key::new(hmac::HMAC_SHA256, key);
    let mut ctx = hmac::Context::with_key(&k);
    for p in parts {
        ctx.update(p);
    }
    ctx.sign().as_ref().try_into().expect("32 bytes")
}

/// Noise's HKDF with two outputs.
fn hkdf2(ck: &[u8; 32], ikm: &[u8]) -> ([u8; 32], [u8; 32]) {
    let temp = hmac256(ck, &[ikm]);
    let o1 = hmac256(&temp, &[&[1]]);
    let o2 = hmac256(&temp, &[&o1, &[2]]);
    (o1, o2)
}

/// One direction's AES-256-GCM key and counter.
pub(crate) struct Cipher {
    key: LessSafeKey,
    n: u64,
}

impl Cipher {
    fn new(k: &[u8; 32]) -> Cipher {
        Cipher {
            key: LessSafeKey::new(UnboundKey::new(&AES_256_GCM, k).expect("32-byte key")),
            n: 0,
        }
    }

    fn nonce(&mut self) -> io::Result<Nonce> {
        if self.n == u64::MAX {
            return Err(io::Error::new(io::ErrorKind::Other, "e2e: nonce exhausted"));
        }
        let mut b = [0u8; 12];
        b[4..].copy_from_slice(&self.n.to_be_bytes());
        self.n += 1;
        Ok(Nonce::assume_unique_for_key(b))
    }

    /// Seal `plain` with `ad`, appending ciphertext and tag to `out`.
    fn seal(&mut self, ad: &[u8], plain: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
        let nonce = self.nonce()?;
        let start = out.len();
        out.extend_from_slice(plain);
        let tag = self
            .key
            .seal_in_place_separate_tag(nonce, Aad::from(ad), &mut out[start..])
            .map_err(|_| io::Error::new(io::ErrorKind::Other, "e2e: seal failed"))?;
        out.extend_from_slice(tag.as_ref());
        Ok(())
    }

    /// Open `sealed` (ciphertext and tag) in place; the plaintext length.
    fn open(&mut self, ad: &[u8], sealed: &mut [u8]) -> io::Result<usize> {
        let nonce = self.nonce()?;
        let plain = self
            .key
            .open_in_place(nonce, Aad::from(ad), sealed)
            .map_err(|_| handshake_error())?;
        Ok(plain.len())
    }
}

/// The handshake's symmetric state.
struct Symmetric {
    ck: [u8; 32],
    h: [u8; 32],
    k: Option<Cipher>,
}

impl Symmetric {
    fn new(prologue: &[u8]) -> Symmetric {
        let mut h = [0u8; 32];
        h[..PROTOCOL.len()].copy_from_slice(PROTOCOL);
        let mut s = Symmetric { ck: h, h, k: None };
        s.mix_hash(prologue);
        s
    }

    fn mix_hash(&mut self, data: &[u8]) {
        let mut d = Sha256::new();
        d.update(self.h);
        d.update(data);
        self.h = d.finalize().into();
    }

    fn mix_key(&mut self, ikm: &[u8; 32]) {
        let (ck, k) = hkdf2(&self.ck, ikm);
        self.ck = ck;
        self.k = Some(Cipher::new(&k));
    }

    fn encrypt_and_hash(&mut self, plain: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
        let start = out.len();
        match self.k.as_mut() {
            Some(c) => c.seal(&self.h.clone(), plain, out)?,
            None => out.extend_from_slice(plain),
        }
        let ct = out[start..].to_vec();
        self.mix_hash(&ct);
        Ok(())
    }

    fn decrypt_and_hash(&mut self, sealed: &[u8]) -> io::Result<Vec<u8>> {
        let mut buf = sealed.to_vec();
        let n = match self.k.as_mut() {
            Some(c) => {
                if buf.len() < TAG {
                    return Err(handshake_error());
                }
                c.open(&self.h.clone(), &mut buf)?
            }
            None => buf.len(),
        };
        self.mix_hash(sealed);
        buf.truncate(n);
        Ok(buf)
    }

    fn split(&self) -> (Cipher, Cipher) {
        let (a, b) = hkdf2(&self.ck, &[]);
        (Cipher::new(&a), Cipher::new(&b))
    }
}

/// `e2e`'s prologue.
pub(crate) fn prologue(job: &[u8; 16], attempt: u16) -> Vec<u8> {
    let mut b = b"pogoro relay transfer v1\x00".to_vec();
    b.extend_from_slice(job);
    b.extend_from_slice(&attempt.to_be_bytes());
    b
}

fn write_record<W: Write>(w: &mut W, b: &[u8]) -> io::Result<()> {
    if b.len() > 0xffff {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "e2e: record too long",
        ));
    }
    let mut out = Vec::with_capacity(2 + b.len());
    out.extend_from_slice(&(b.len() as u16).to_be_bytes());
    out.extend_from_slice(b);
    w.write_all(&out)?;
    w.flush()
}

fn read_record<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
    let mut hdr = [0u8; 2];
    r.read_exact(&mut hdr)?;
    let mut b = vec![0u8; u16::from_be_bytes(hdr) as usize];
    r.read_exact(&mut b)?;
    Ok(b)
}

/// One encrypted stream over `S`.
pub(crate) struct Conn<S> {
    raw: S,
    send: Cipher,
    recv: Cipher,
    rbuf: Vec<u8>,
    rpos: usize,
    wbuf: Vec<u8>,
}

/// Run the handshake as the client (Noise initiator) with the job key
/// `local` against the host's pinned key `remote`, then send the key
/// confirmation frame.
pub(crate) fn client_handshake<S: Read + Write>(
    mut raw: S,
    local: &Key,
    remote: &[u8; 32],
    job: &[u8; 16],
    attempt: u16,
) -> io::Result<Conn<S>> {
    if remote == &[0u8; 32] {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "e2e: no pinned remote key",
        ));
    }
    let e = Key::generate()?;
    client_handshake_with(&mut raw, local, remote, job, attempt, e)
        .map(|(send, recv)| Conn {
            raw,
            send,
            recv,
            rbuf: vec![],
            rpos: 0,
            wbuf: vec![],
        })
        .and_then(|mut c| {
            // Key confirmation: the host reads this before it accepts the stream.
            c.write_frame(&[])?;
            c.raw.flush()?;
            Ok(c)
        })
}

fn client_handshake_with<S: Read + Write>(
    raw: &mut S,
    s: &Key,
    rs: &[u8; 32],
    job: &[u8; 16],
    attempt: u16,
    e: Key,
) -> io::Result<(Cipher, Cipher)> {
    let mut sym = Symmetric::new(&prologue(job, attempt));
    // Pre-messages: -> s, <- s (initiator's first).
    sym.mix_hash(&s.public);
    sym.mix_hash(rs);
    // -> e, es, ss
    let mut msg = vec![VERSION];
    msg.extend_from_slice(&e.public);
    sym.mix_hash(&e.public);
    sym.mix_key(&e.dh(rs)?);
    sym.mix_key(&s.dh(rs)?);
    sym.encrypt_and_hash(&[], &mut msg)?;
    write_record(raw, &msg)?;
    // <- e, ee, se
    let input = read_record(raw)?;
    if input.len() < 1 + 32 + TAG || input[0] != VERSION {
        return Err(handshake_error());
    }
    let re: [u8; 32] = input[1..33].try_into().expect("32 bytes");
    sym.mix_hash(&re);
    sym.mix_key(&e.dh(&re)?);
    sym.mix_key(&s.dh(&re)?);
    sym.decrypt_and_hash(&input[33..])?;
    Ok(sym.split())
}

impl<S: Read + Write> Conn<S> {
    fn write_frame(&mut self, p: &[u8]) -> io::Result<()> {
        let mut frame = Vec::with_capacity(2 + p.len() + TAG);
        frame.extend_from_slice(&[0, 0]);
        self.send.seal(&[], p, &mut frame)?;
        let n = (frame.len() - 2) as u16;
        frame[..2].copy_from_slice(&n.to_be_bytes());
        self.raw.write_all(&frame)
    }

    fn read_frame(&mut self) -> io::Result<()> {
        let mut sealed = read_record(&mut self.raw)?;
        if sealed.len() < TAG {
            return Err(handshake_error());
        }
        let n = self.recv.open(&[], &mut sealed)?;
        sealed.truncate(n);
        self.rbuf = sealed;
        self.rpos = 0;
        Ok(())
    }

    /// The stream under the encryption.
    pub fn get_mut(&mut self) -> &mut S {
        &mut self.raw
    }
}

impl<S: Read + Write> Read for Conn<S> {
    fn read(&mut self, p: &mut [u8]) -> io::Result<usize> {
        if p.is_empty() {
            return Ok(0);
        }
        while self.rpos >= self.rbuf.len() {
            self.read_frame()?;
        }
        let n = p.len().min(self.rbuf.len() - self.rpos);
        p[..n].copy_from_slice(&self.rbuf[self.rpos..self.rpos + n]);
        self.rpos += n;
        Ok(n)
    }
}

impl<S: Read + Write> Write for Conn<S> {
    /// Buffered: frames of at most [`MAX_PAYLOAD`] go out on `flush`, or as
    /// soon as a full frame is buffered.
    fn write(&mut self, mut p: &[u8]) -> io::Result<usize> {
        let total = p.len();
        if !self.wbuf.is_empty() {
            let take = (MAX_PAYLOAD - self.wbuf.len()).min(p.len());
            self.wbuf.extend_from_slice(&p[..take]);
            p = &p[take..];
            if self.wbuf.len() == MAX_PAYLOAD {
                let frame = std::mem::take(&mut self.wbuf);
                self.write_frame(&frame)?;
            }
        }
        while p.len() >= MAX_PAYLOAD {
            self.write_frame(&p[..MAX_PAYLOAD])?;
            p = &p[MAX_PAYLOAD..];
        }
        self.wbuf.extend_from_slice(p);
        Ok(total)
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.wbuf.is_empty() {
            let frame = std::mem::take(&mut self.wbuf);
            self.write_frame(&frame)?;
        }
        self.raw.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A loopback "stream": reads from `input`, writes to `output`.
    struct Pipe {
        input: io::Cursor<Vec<u8>>,
        output: Vec<u8>,
    }
    impl Read for Pipe {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            self.input.read(b)
        }
    }
    impl Write for Pipe {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            self.output.write(b)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// A minimal responder (KK, as the host runs it), to
    /// check the initiator against the same algorithm from the other side.
    fn responder(
        first: &[u8],
        s: &Key,
        rs: &[u8; 32],
        job: &[u8; 16],
        e: &Key,
    ) -> (Vec<u8>, Cipher, Cipher) {
        let mut sym = Symmetric::new(&prologue(job, 1));
        sym.mix_hash(rs);
        sym.mix_hash(&s.public);
        assert_eq!(first[0], VERSION);
        let re: [u8; 32] = first[1..33].try_into().unwrap();
        sym.mix_hash(&re);
        sym.mix_key(&s.dh(&re).unwrap());
        sym.mix_key(&s.dh(rs).unwrap());
        sym.decrypt_and_hash(&first[33..]).unwrap();
        let mut msg = vec![VERSION];
        msg.extend_from_slice(&e.public);
        sym.mix_hash(&e.public);
        sym.mix_key(&e.dh(&re).unwrap());
        sym.mix_key(&e.dh(rs).unwrap());
        sym.encrypt_and_hash(&[], &mut msg).unwrap();
        let (c1, c2) = sym.split();
        (msg, c2, c1)
    }

    #[test]
    fn handshake_and_frames_round_trip() {
        let client = Key::from_private([1; 32]);
        let host = Key::from_private([2; 32]);
        let ce = Key::from_private([3; 32]);
        let he = Key::from_private([4; 32]);
        let job = [9u8; 16];
        // The client's first record.
        let mut sym_probe = Pipe {
            input: io::Cursor::new(vec![]),
            output: vec![],
        };
        let _ = client_handshake_with(&mut sym_probe, &client, &host.public, &job, 1, ce.clone());
        let first = sym_probe.output[2..].to_vec();
        assert_eq!(first.len(), 1 + 32 + 16);
        let (reply, mut hsend, mut hrecv) = responder(&first, &host, &client.public, &job, &he);
        let mut input = (reply.len() as u16).to_be_bytes().to_vec();
        input.extend_from_slice(&reply);
        // A host frame after the handshake.
        let mut sealed = vec![];
        hsend.seal(&[], b"hello client", &mut sealed).unwrap();
        input.extend_from_slice(&(sealed.len() as u16).to_be_bytes());
        input.extend_from_slice(&sealed);
        let mut pipe = Pipe {
            input: io::Cursor::new(input),
            output: vec![],
        };
        let (send, recv) =
            client_handshake_with(&mut pipe, &client, &host.public, &job, 1, ce).unwrap();
        let mut c = Conn {
            raw: pipe,
            send,
            recv,
            rbuf: vec![],
            rpos: 0,
            wbuf: vec![],
        };
        c.write_frame(&[]).unwrap();
        let big = vec![7u8; MAX_PAYLOAD + 10];
        c.write_all(&big).unwrap();
        c.flush().unwrap();
        let mut got = [0u8; 12];
        c.read_exact(&mut got).unwrap();
        assert_eq!(&got, b"hello client");
        // The host opens the key confirmation, then two frames.
        let out = c.raw.output.clone();
        let mut r = io::Cursor::new(&out[2 + first.len()..]);
        let mut frames = vec![];
        while let Ok(mut f) = read_record(&mut r) {
            let n = hrecv.open(&[], &mut f).unwrap();
            frames.push(n);
        }
        assert_eq!(frames, vec![0, MAX_PAYLOAD, 10]);
    }

    #[test]
    fn wrong_host_key_fails() {
        let client = Key::from_private([1; 32]);
        let host = Key::from_private([2; 32]);
        let impostor = Key::from_private([5; 32]);
        let job = [9u8; 16];
        let ce = Key::from_private([3; 32]);
        let mut probe = Pipe {
            input: io::Cursor::new(vec![]),
            output: vec![],
        };
        let _ = client_handshake_with(&mut probe, &client, &host.public, &job, 1, ce.clone());
        let first = probe.output[2..].to_vec();
        // The impostor answers as if it were the pinned host.
        let mut sym = Symmetric::new(&prologue(&job, 1));
        sym.mix_hash(&client.public);
        sym.mix_hash(&host.public);
        let he = Key::from_private([4; 32]);
        let re: [u8; 32] = first[1..33].try_into().unwrap();
        sym.mix_hash(&re);
        sym.mix_key(&impostor.dh(&re).unwrap());
        sym.mix_key(&impostor.dh(&client.public).unwrap());
        let _ = sym.decrypt_and_hash(&first[33..]);
        let mut reply = vec![VERSION];
        reply.extend_from_slice(&he.public);
        sym.mix_hash(&he.public);
        sym.mix_key(&he.dh(&re).unwrap());
        sym.mix_key(&he.dh(&client.public).unwrap());
        sym.encrypt_and_hash(&[], &mut reply).unwrap();
        let mut input = (reply.len() as u16).to_be_bytes().to_vec();
        input.extend_from_slice(&reply);
        let mut pipe = Pipe {
            input: io::Cursor::new(input),
            output: vec![],
        };
        let err = client_handshake_with(&mut pipe, &client, &host.public, &job, 1, ce)
            .err()
            .unwrap();
        assert!(err.to_string().contains("did not prove"));
    }

    #[test]
    fn low_order_point_refused() {
        let k = Key::from_private([1; 32]);
        assert!(k.dh(&[0u8; 32]).is_err());
    }
}

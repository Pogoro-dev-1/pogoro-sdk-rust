//! The client's connection to a relay: TLS 1.3 over TCP, the relay
//! authenticated only by the SHA-256 pin of its key from the signed list,
//! then the relay hello and status, after which the stream is an opaque pipe
//! to the host. QUIC is not spoken: the TLS listener carries the same framing.
//!
//! A splice ticket is parsed (never verified: that is the relay's job) only to
//! learn which relay it is for.

use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{verify_tls12_signature, verify_tls13_signature, CryptoProvider};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{ClientConfig, ClientConnection, DigitallySignedStruct, SignatureScheme, StreamOwned};
use sha2::{Digest, Sha256};

use super::list::{valid_name, Relay};

/// The relay protocol's ALPN.
pub(crate) const ALPN: &[u8] = b"pgr-relay/1";
/// How long the TLS handshake with a relay may take.
pub(crate) const TLS_TIMEOUT: Duration = Duration::from_secs(10);
/// How long to wait for the host to join.
pub(crate) const JOIN_TIMEOUT: Duration = Duration::from_secs(90);
/// How long a read or a write may wait once the splice is up: a stream with
/// nothing moving either way for this long is dropped. The relay closes a
/// splice idle for 30 s, so this only bounds a hang.
pub(crate) const IO_TIMEOUT: Duration = Duration::from_secs(60);

/// The longest encoded splice ticket.
pub(crate) const TICKET_MAX: usize =
    4 + 8 + 16 + 2 + 16 + 16 + 1 + 2 * (1 + 253) + 32 + 32 + 8 + 8 + 8 + 16 + 64;
const TICKET_TTL_S: i64 = 60;

/// Relay status values that the client tells apart.
pub(crate) const STATUS_PEER_TIMEOUT: u8 = 8;

/// The fields of a splice ticket the client reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ticket {
    pub job: [u8; 16],
    pub attempt: u16,
    pub role: u8,
    pub client_relay: String,
    pub host_relay: String,
}

impl Ticket {
    /// The relay the ticket's holder connects to (`Ticket.Relay`).
    pub fn relay(&self) -> &str {
        if self.role == 1 {
            &self.client_relay
        } else {
            &self.host_relay
        }
    }
}

/// Parse a splice ticket: the fixed layout
/// `"PRT1" | key id 8 | job 16 | attempt u16 | node 16 | lease 16 | role u8 |
/// client relay (u8 len, name) | host relay (u8 len, name) | client key 32 |
/// host key 32 | max bytes u64 | issued i64 | expires i64 | nonce 16 | sig 64`,
/// with the claims' own checks.
pub(crate) fn parse_ticket(raw: &[u8]) -> Result<Ticket, String> {
    const BAD: &str = "ticket: malformed";
    if raw.len() > TICKET_MAX || raw.len() < 4 + 64 {
        return Err(BAD.into());
    }
    let mut r = &raw[..raw.len() - 64];
    let mut take = |n: usize| -> Result<&[u8], String> {
        if n > r.len() {
            return Err(BAD.into());
        }
        let (a, b) = r.split_at(n);
        r = b;
        Ok(a)
    };
    if take(4)? != b"PRT1" {
        return Err(BAD.into());
    }
    take(8)?;
    let job: [u8; 16] = take(16)?.try_into().expect("16");
    let attempt = u16::from_be_bytes(take(2)?.try_into().expect("2"));
    let node = take(16)?.to_vec();
    let lease = take(16)?.to_vec();
    let role = take(1)?[0];
    let n = take(1)?[0] as usize;
    let client_relay = String::from_utf8_lossy(take(n)?).into_owned();
    let n = take(1)?[0] as usize;
    let host_relay = String::from_utf8_lossy(take(n)?).into_owned();
    let ck = take(32)?.to_vec();
    let hk = take(32)?.to_vec();
    let max = i64::from_be_bytes(take(8)?.try_into().expect("8"));
    let issued = i64::from_be_bytes(take(8)?.try_into().expect("8"));
    let expires = i64::from_be_bytes(take(8)?.try_into().expect("8"));
    take(16)?;
    if !r.is_empty() {
        return Err(BAD.into());
    }
    let zero = |b: &[u8]| b.iter().all(|&x| x == 0);
    let ok = !zero(&job)
        && !zero(&node)
        && !zero(&lease)
        && attempt >= 1
        && (role == 1 || role == 2)
        && valid_name(&client_relay).is_ok()
        && valid_name(&host_relay).is_ok()
        && !zero(&ck)
        && !zero(&hk)
        && max > 0
        && max <= 1 << 40
        && expires.wrapping_sub(issued) == TICKET_TTL_S;
    if !ok {
        return Err(BAD.into());
    }
    Ok(Ticket {
        job,
        attempt,
        role,
        client_relay,
        host_relay,
    })
}

/// The hello of `wire`: `"PGRL" | version 1 | kind 1 (join) | u16 len | ticket`.
pub(crate) fn hello(ticket: &[u8]) -> Result<Vec<u8>, String> {
    if ticket.is_empty() || ticket.len() > TICKET_MAX {
        return Err("relay wire: malformed hello".into());
    }
    let mut b = Vec::with_capacity(8 + ticket.len());
    b.extend_from_slice(b"PGRL");
    b.push(1);
    b.push(1);
    b.extend_from_slice(&(ticket.len() as u16).to_be_bytes());
    b.extend_from_slice(ticket);
    Ok(b)
}

/// The text of a relay status.
pub(crate) fn status_text(s: u8) -> String {
    match s {
        0 => "ok".into(),
        1 => "ticket refused".into(),
        2 => "ticket expired".into(),
        3 => "ticket already used".into(),
        4 => "ticket is for another relay".into(),
        5 => "this side of the splice is already connected".into(),
        6 => "rate limited".into(),
        7 => "connection from outside the allowed countries".into(),
        8 => "the other side did not join in time".into(),
        9 => "relay could not reach the host's relay".into(),
        10 => "relay shutting down".into(),
        n => format!("status {n}"),
    }
}

/// The DER SubjectPublicKeyInfo of an X.509 certificate (Go's
/// `RawSubjectPublicKeyInfo`): the seventh field of the TBS certificate, or
/// the sixth when the version is left out.
pub(crate) fn spki(cert: &[u8]) -> Option<&[u8]> {
    fn tlv(b: &[u8]) -> Option<(u8, usize, usize)> {
        let tag = *b.first()?;
        let first = *b.get(1)? as usize;
        let (len, hdr) = if first < 0x80 {
            (first, 2)
        } else {
            let n = first & 0x7f;
            if n == 0 || n > 4 {
                return None;
            }
            let mut len = 0usize;
            for i in 0..n {
                len = (len << 8) | *b.get(2 + i)? as usize;
            }
            (len, 2 + n)
        };
        if hdr + len > b.len() {
            return None;
        }
        Some((tag, hdr, len))
    }
    let (tag, h, l) = tlv(cert)?;
    if tag != 0x30 {
        return None;
    }
    let body = &cert[h..h + l];
    let (tag, h, l) = tlv(body)?;
    if tag != 0x30 {
        return None;
    }
    let mut tbs = &body[h..h + l];
    let mut fields = vec![];
    while !tbs.is_empty() && fields.len() < 7 {
        let (tag, h, l) = tlv(tbs)?;
        fields.push((tag, &tbs[..h + l]));
        tbs = &tbs[h + l..];
    }
    let skip = usize::from(fields.first()?.0 == 0xa0);
    let (tag, raw) = *fields.get(skip + 5)?;
    (tag == 0x30).then_some(raw)
}

/// Accepts exactly the certificate whose key matches the list's pin; the
/// handshake signature is still checked against that key.
#[derive(Debug)]
struct PinVerifier {
    pin: [u8; 32],
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for PinVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        match spki(end_entity.as_ref()) {
            Some(k) if Sha256::digest(k).as_slice() == self.pin => {
                Ok(ServerCertVerified::assertion())
            }
            _ => Err(rustls::Error::General(
                "relay transport: relay key does not match the signed relay list".into(),
            )),
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// The client TLS config: TLS 1.3, the relay ALPN, the relay's key pinned.
fn client_config(r: &Relay) -> Result<ClientConfig, String> {
    // ring's provider: the one reqwest's `rustls` feature already uses. Newer
    // rustls marks it deprecated for lacking post-quantum key exchange; the
    // relay's TLS only authenticates the relay (job data is sealed end to end
    // by Noise inside it).
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut c = ClientConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| e.to_string())?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(PinVerifier {
            pin: r.key_pin,
            provider,
        }))
        .with_no_client_auth();
    c.alpn_protocols = vec![ALPN.to_vec()];
    Ok(c)
}

/// Resolves a relay name to addresses. Only ever called with a name from the
/// verified list.
pub(crate) type Resolve = Arc<dyn Fn(&str) -> Vec<IpAddr> + Send + Sync>;

pub(crate) fn resolve(r: &Relay, port: u16, with: Option<&Resolve>) -> io::Result<Vec<SocketAddr>> {
    let addrs: Vec<SocketAddr> = match with {
        Some(f) => f(&r.name)
            .into_iter()
            .map(|ip| SocketAddr::new(ip, port))
            .collect(),
        None => (r.name.as_str(), port).to_socket_addrs()?.collect(),
    };
    if addrs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("resolve {}: no address", r.name),
        ));
    }
    Ok(addrs)
}

/// A TLS stream to a relay.
pub(crate) type Stream = StreamOwned<ClientConnection, TcpStream>;

/// Connect to the relay's TLS port and finish the
/// handshake against the pinned key.
pub(crate) fn dial(r: &Relay, with: Option<&Resolve>) -> io::Result<Stream> {
    let addrs = resolve(r, r.tls_port, with)?;
    let mut last = io::Error::new(
        io::ErrorKind::NotFound,
        "relay transport: no address for relay",
    );
    for a in addrs {
        match dial_one(r, a) {
            Ok(s) => return Ok(s),
            Err(e) => last = e,
        }
    }
    Err(last)
}

fn dial_one(r: &Relay, addr: SocketAddr) -> io::Result<Stream> {
    let deadline = Instant::now() + TLS_TIMEOUT;
    let tcp = TcpStream::connect_timeout(&addr, TLS_TIMEOUT)?;
    let _ = tcp.set_nodelay(true);
    let left = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(1));
    tcp.set_read_timeout(Some(left))?;
    tcp.set_write_timeout(Some(left))?;
    let config = client_config(r).map_err(io::Error::other)?;
    let name = ServerName::try_from(r.name.clone())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    let conn = ClientConnection::new(Arc::new(config), name)
        .map_err(|e| io::Error::other(e.to_string()))?;
    let mut s = StreamOwned::new(conn, tcp);
    while s.conn.is_handshaking() {
        s.conn.complete_io(&mut s.sock)?;
    }
    Ok(s)
}

/// Why joining a splice failed.
#[derive(Debug)]
pub(crate) enum JoinError {
    /// The relay refused with this status.
    Status(u8),
    Io(io::Error),
}

/// Send the hello and wait for the relay's status (the
/// host present), then leave a long read timeout for the transfer.
pub(crate) fn join(s: &mut Stream, ticket: &[u8]) -> Result<(), JoinError> {
    let h =
        hello(ticket).map_err(|e| JoinError::Io(io::Error::new(io::ErrorKind::InvalidInput, e)))?;
    let set = |s: &mut Stream, d: Duration| {
        s.sock.set_read_timeout(Some(d))?;
        s.sock.set_write_timeout(Some(d))
    };
    set(s, JOIN_TIMEOUT).map_err(JoinError::Io)?;
    s.write_all(&h).map_err(JoinError::Io)?;
    s.flush().map_err(JoinError::Io)?;
    let mut b = [0u8; 1];
    s.read_exact(&mut b).map_err(JoinError::Io)?;
    if b[0] != 0 {
        return Err(JoinError::Status(b[0]));
    }
    set(s, IO_TIMEOUT).map_err(JoinError::Io)
}

/// The TCP connect time to a relay's TLS port, one
/// round trip, from the first address of its listed name.
pub(crate) fn probe(r: &Relay, with: Option<&Resolve>) -> io::Result<Duration> {
    let addr = resolve(r, r.tls_port, with)?[0];
    let start = Instant::now();
    let c = TcpStream::connect_timeout(&addr, Duration::from_secs(3))?;
    let rtt = start.elapsed();
    drop(c);
    Ok(rtt)
}

/// Probe every relay at once; those that answered, fastest
/// first (by name on a tie).
pub(crate) fn rank(relays: &[Relay], with: Option<&Resolve>) -> Vec<String> {
    let mut got: Vec<(Duration, String)> = std::thread::scope(|s| {
        let hs: Vec<_> = relays
            .iter()
            .map(|r| s.spawn(move || probe(r, with).ok().map(|d| (d, r.name.clone()))))
            .collect();
        hs.into_iter()
            .filter_map(|h| h.join().ok().flatten())
            .collect()
    });
    got.sort();
    got.into_iter().map(|(_, n)| n).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ticket(role: u8, client: &str, host: &str, ttl: i64) -> Vec<u8> {
        let mut b = b"PRT1".to_vec();
        b.extend_from_slice(&[1; 8]);
        b.extend_from_slice(&[2; 16]);
        b.extend_from_slice(&1u16.to_be_bytes());
        b.extend_from_slice(&[3; 16]);
        b.extend_from_slice(&[4; 16]);
        b.push(role);
        b.push(client.len() as u8);
        b.extend_from_slice(client.as_bytes());
        b.push(host.len() as u8);
        b.extend_from_slice(host.as_bytes());
        b.extend_from_slice(&[5; 32]);
        b.extend_from_slice(&[6; 32]);
        b.extend_from_slice(&1000i64.to_be_bytes());
        b.extend_from_slice(&100i64.to_be_bytes());
        b.extend_from_slice(&(100 + ttl).to_be_bytes());
        b.extend_from_slice(&[7; 16]);
        b.extend_from_slice(&[8; 64]);
        b
    }

    #[test]
    fn tickets() {
        let t = parse_ticket(&ticket(1, "a.relay.test", "b.relay.test", 60)).unwrap();
        assert_eq!(t.relay(), "a.relay.test");
        assert_eq!(t.attempt, 1);
        assert_eq!(t.job, [2; 16]);
        let t = parse_ticket(&ticket(2, "a.relay.test", "b.relay.test", 60)).unwrap();
        assert_eq!(t.relay(), "b.relay.test");
        assert!(parse_ticket(&ticket(3, "a.relay.test", "b.relay.test", 60)).is_err());
        assert!(parse_ticket(&ticket(1, "10.0.0.1", "b.relay.test", 60)).is_err());
        assert!(parse_ticket(&ticket(1, "a.relay.test", "b.relay.test", 61)).is_err());
        let mut long = ticket(1, "a.relay.test", "b.relay.test", 60);
        long.insert(10, 0);
        assert!(parse_ticket(&long).is_err());
        assert!(parse_ticket(&[0; 10]).is_err());
    }

    #[test]
    fn hellos() {
        let h = hello(b"tick").unwrap();
        assert_eq!(h, b"PGRL\x01\x01\x00\x04tick");
        assert!(hello(b"").is_err());
        assert_eq!(status_text(8), "the other side did not join in time");
    }

    #[test]
    fn spki_of_a_certificate() {
        // A minimal hand-built certificate: SEQ { SEQ tbs { [0] v3, INT, SEQ alg,
        // SEQ issuer, SEQ validity, SEQ subject, SEQ spki }, ... }.
        let fields: Vec<Vec<u8>> = vec![
            vec![0xa0, 3, 2, 1, 2],
            vec![2, 1, 1],
            vec![0x30, 0],
            vec![0x30, 0],
            vec![0x30, 0],
            vec![0x30, 0],
            vec![0x30, 3, 1, 2, 3],
            vec![0xa3, 0],
        ];
        let tbs_body: Vec<u8> = fields.concat();
        let mut tbs = vec![0x30, tbs_body.len() as u8];
        tbs.extend_from_slice(&tbs_body);
        let mut body = tbs.clone();
        body.extend_from_slice(&[0x30, 0, 3, 1, 0]);
        let mut cert = vec![0x30, 0x81, body.len() as u8];
        cert.extend_from_slice(&body);
        assert_eq!(spki(&cert).unwrap(), &[0x30, 3, 1, 2, 3]);
        // Without the version field.
        let tbs_body: Vec<u8> = fields[1..].concat();
        let mut cert = vec![0x30, (tbs_body.len() + 2) as u8, 0x30, tbs_body.len() as u8];
        cert.extend_from_slice(&tbs_body);
        assert_eq!(spki(&cert).unwrap(), &[0x30, 3, 1, 2, 3]);
        assert!(spki(&[0x30, 5, 1]).is_none());
    }
}

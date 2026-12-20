//! The `tracing` feature: spans for submit, wait and follow, events for
//! retries and fallbacks, and never the API key.

#![cfg(all(feature = "tracing", feature = "blocking"))]

mod common;

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use common::{err, Fake};
use pogoro::{InvokeOptions, JobSpec};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

/// Records span names and each event's fields as text.
#[derive(Clone, Default)]
struct Recorder {
    spans: Arc<Mutex<Vec<String>>>,
    events: Arc<Mutex<Vec<String>>>,
    next: Arc<AtomicU64>,
}

struct Text<'a>(&'a mut String);

impl Visit for Text<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let _ = write!(self.0, "{}={:?} ", field.name(), value);
    }
}

impl Subscriber for Recorder {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let mut s = span.metadata().name().to_string();
        s.push(' ');
        span.record(&mut Text(&mut s));
        self.spans.lock().unwrap().push(s);
        Id::from_u64(self.next.fetch_add(1, Ordering::SeqCst) + 1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut s = format!(
            "{} {} ",
            event.metadata().target(),
            event.metadata().level()
        );
        event.record(&mut Text(&mut s));
        self.events.lock().unwrap().push(s);
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

#[test]
fn spans_and_events_without_secrets() {
    let rec = Recorder::default();
    let f = Fake::with(|b| b);
    f.st().script.push_back(err(503, "unavailable", "busy"));
    tracing::subscriber::with_default(rec.clone(), || {
        f.client
            .invoke(
                &JobSpec::shell("echo top-secret-arg"),
                InvokeOptions::default(),
            )
            .unwrap();
    });
    let spans = rec.spans.lock().unwrap().join("\n");
    let events = rec.events.lock().unwrap().join("\n");
    assert!(spans.contains("pogoro.submit"), "{spans}");
    assert!(spans.contains("pogoro.follow job_id=j"), "{spans}");
    assert!(events.contains("retrying a request"), "{events}");
    assert!(events.contains("status=503"), "{events}");
    assert!(events.contains("submitted a job"), "{events}");
    assert!(events.contains("the job ended"), "{events}");
    assert!(events.lines().all(|l| l.starts_with("pogoro ")), "{events}");
    // The fake's API key is "k"; no field may hold it, or the command.
    for text in [&spans, &events] {
        assert!(!text.contains("Bearer"), "{text}");
        assert!(!text.contains("top-secret-arg"), "{text}");
    }
}

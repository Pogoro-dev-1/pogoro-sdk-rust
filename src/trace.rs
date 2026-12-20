//! Spans and events for the `tracing` feature; without it they compile to nothing.
//!
//! Fields never carry the API key, a command, environment values or a
//! presigned URL.

/// An event at a `tracing` level: `event!(info, job_id = %id, "submitted")`.
#[cfg(feature = "tracing")]
macro_rules! event {
    ($level:ident, $($rest:tt)*) => {
        tracing::$level!(target: "pogoro", $($rest)*)
    };
}

#[cfg(not(feature = "tracing"))]
macro_rules! event {
    ($level:ident, $($rest:tt)*) => {};
}

/// A future run inside an info span: `in_span!(fut, "wait", job_id = %id)`.
#[cfg(feature = "tracing")]
macro_rules! in_span {
    ($fut:expr, $($span:tt)*) => {
        tracing::Instrument::instrument($fut, tracing::info_span!(target: "pogoro", $($span)*))
    };
}

#[cfg(not(feature = "tracing"))]
macro_rules! in_span {
    ($fut:expr, $($span:tt)*) => {
        $fut
    };
}

pub(crate) use {event, in_span};

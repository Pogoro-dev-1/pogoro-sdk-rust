//! Compile-time checks: the clients are `Send + Sync + Clone`, and the async
//! client's futures and log stream are `Send`, so they can be spawned.

#[allow(dead_code)]
fn send_sync_clone<T: Send + Sync + Clone + 'static>() {}

#[allow(dead_code)]
fn send<T: Send>(_: &T) {}

#[test]
fn clients_are_send_sync_and_clone() {
    #[cfg(feature = "blocking")]
    send_sync_clone::<pogoro::Client>();
    #[cfg(feature = "async")]
    send_sync_clone::<pogoro::AsyncClient>();
    send_sync_clone::<pogoro::JobSpec>();
    send_sync_clone::<pogoro::Error>();
    send_sync_clone::<pogoro::Job>();
    send_sync_clone::<pogoro::ClientBuilder>();
}

/// Never run: it only has to compile.
#[cfg(feature = "async")]
#[allow(dead_code)]
fn async_futures_are_send(c: &pogoro::AsyncClient, spec: &pogoro::JobSpec) {
    use pogoro::{InvokeOptions, RunManyOptions, WaitOptions};
    send(&c.invoke(spec, InvokeOptions::default()));
    send(&c.invoke_json::<serde_json::Value>(spec, InvokeOptions::default()));
    send(&c.submit(spec));
    send(&c.follow("j", InvokeOptions::default()));
    send(&c.wait("j", WaitOptions::default()));
    send(&c.run_many(std::slice::from_ref(spec), RunManyOptions::default()));
    send(&c.run_binary("app", &[], spec));
    send(&c.logs("j", 0, 10));
    send(&c.create_key("k", None, &Default::default()));
}

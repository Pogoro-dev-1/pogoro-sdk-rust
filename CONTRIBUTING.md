# Contributing

Thanks for helping. Bug reports and pull requests are welcome at
https://github.com/Pogoro-dev-1/pogoro-sdk-rust. For a security problem,
follow [SECURITY.md](SECURITY.md) instead of opening an issue.

## Build and test

You need Rust 1.88 or newer. The tests use a loopback server and need no
network or Pogoro account.

```sh
cargo test                                         # blocking client (default features)
cargo test --all-features
cargo test --no-default-features --features async,rustls
cargo clippy --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo fmt --check
```

`cargo test --doc --all-features` also compiles every example in the
README. CI runs all of this on Linux and macOS, builds on the minimum Rust
version, and runs `cargo audit`.

## Rules for a change

- Keep the blocking and async clients the same: the logic lives once, in
  `src/shared.rs`, over a small transport. A new call goes there, then on both
  clients.
- Add a test for each fix, against the fake coordinator in `tests/common`.
- No `unsafe` code (the crate forbids it).
- Never put the API key, a presigned URL or a command's environment in an
  error message or a `tracing` event.
- Do not edit `src/accel_shim.b64`, `src/accel_shim.json`,
  `src/cuda_libs.json`, or `tests/shared/*.json` by hand. They come from
  [pogoro-sdk-python](https://github.com/Pogoro-dev-1/pogoro-sdk-python) (see
  "Tests" in the README), and the tests check every copy.
- A 0.4.x release only adds things. A change that breaks the API waits for
  0.5; note it in the CHANGELOG.
- Run `cargo fmt`, and add a line to `CHANGELOG.md` under the next version.

## License

By contributing you agree that your contribution is licensed under the
Apache License, Version 2.0 (see [LICENSE](LICENSE)).

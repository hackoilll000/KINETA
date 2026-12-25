# Contributing to KINETA

Thank you for contributing to KINETA!

## Guidelines

1. **Zero Stubs or Telemetry**: All submitted modules must be complete, offline-first, and free of tracking or external paid dependencies.
2. **Determinism First**: Any easing, noise, or shader logic must depend strictly on `frameIndex`, `fps`, and explicit project seeds—never `Date.now()` or `Math.random()`.
3. **Code Checks**:
   - TypeScript: `npm run lint` and `npm run build`
   - Rust: `cargo clippy --all-targets -- -D warnings` and `cargo test`
   - Python: Python 3.10+ stdlib only in `plugins/kineta-bridge`

## Credits

Created and maintained by **AYUSH MONDAL** · YouTube: [TRB FIREOPS](https://youtube.com/@trbfireops)


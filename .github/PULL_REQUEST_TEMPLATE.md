## Summary

## Verification Checklist
- [ ] `npm run lint` and `npm run build` pass
- [ ] `cargo clippy --all-targets -- -D warnings` passes (if Rust changed)
- [ ] All frame evaluation remains deterministic (no `Date.now()` or unseeded `Math.random()`)
- [ ] Offline-first (zero external paid APIs or telemetry)

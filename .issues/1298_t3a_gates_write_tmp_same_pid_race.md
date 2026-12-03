# Issue 1298: t3a spectra gates flaky at multi-thread — write_tmp same-pid shared path races the create-truncate

**Status:** Open — filed 2026-12-04 (zed-e821112a@amo, found during the i1273 foreign-WIP verification pass; PRE-EXISTING defect, not the WIP's).
**Repos:** [infer]

## The defect

`tests/i1221_t3a_spectra_gates.rs` — every `loaded_weights()` call writes the synthetic GGUF through `write_tmp("i1221_t3a_synth", &bytes)` (`tests/common/synth_bonsai2.rs:538`), whose path is `{name}_{pid}.gguf` — **pid only, no thread/counter**. All 5+ test threads in one test binary share the SAME path, so at the default multi-thread runner they race `File::create` (truncate) vs the other threads' open-read:

```
synth dory loads: Gguf(GGUF parse: unexpected end of file reading u32 at offset 0)
```

— a DIFFERENT test fails each run (observed: `lens_premise…`, `halter_posture…`, `last_exit_identity…`, `prefill_refactor…` across 6 runs at default threads; `--test-threads=1` green 4/4). Reproduce: `cargo test --features dory --test i1221_t3a_spectra_gates` (run twice; failure is probabilistic).

Ironic detail: the same file's `tmp_path()` helper does it RIGHT — `i1221_t3a_{tag}_{pid}_{n}` with a `TMP_SEQ: AtomicU64` counter, carrying a comment that names the exact law write_tmp violates ("the shared-temp-path law: safe against sibling tests in one binary AND another process running the same test"). `write_tmp` predates that helper.

Exposure: any rig/CI run at default threads; the 12-04 i1273 verification pass hit it 4/6 runs. Not WIP-caused: `git log -1` on both files predates the foreign tree; the WIP diff touches only assert wrapping in this file.

## Fix shape (small, mechanical)

- `write_tmp` takes the counter: add a `TMP_SEQ: AtomicU64` in `synth_bonsai2.rs` and fold it into the name — `{name}_{pid}_{n}.gguf` — OR accept an explicit tag. All 10 call-site files (bonsai2_rotation_load, issue028_disaggregated_handoff, mtp_*_gates, i1221_*, plan623_multi_host_g1, flashmemory_decode_g1) keep working unchanged (the name only grows a suffix).
- Alternatively `loaded_weights()` switches to the file's own `tmp_path("synth")` + `std::fs::write`.

## Gates

- `cargo test --features dory --test i1221_t3a_spectra_gates` green at default threads, 5 consecutive runs.
- The other write_tmp consumers still green (one `cargo test --features bonsai2_hadamard --test mtp_draft_block_gates` pass suffices for the shared-helper change).

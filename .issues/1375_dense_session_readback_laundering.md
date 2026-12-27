# 1375 — the qwen38 dense wgpu session turns a failed device read into token 0
**Status:** OPEN — filed 2026-12-27 (katgpt-rs-e2@amo) from the [Issue 1243](1243_qda_gguf_checkpoint_consumption_and_calib_arms.md) booking-#18 verdict. Defect confirmed in source at `703ef7e4`; not yet reproduced on a device.
**Claimed:** katgpt-rs-e2@amo, 1798334269, expires 2026-12-28T01:17:49Z

## Defect

`Qwen38WgpuForward::read_logits` ends in `unwrap_or_default()`, so a failed read becomes an empty `Vec`. `argmax_first(&[])` is 0, and `forward_token` returns `Ok(0)`. A row of all zeros or all NaN also reads as token 0.

The same file replaces failed reads with zeros in `checkpoint_state`, `layer_state_bytes` and the chunk-path residual capture.

Known cost: the Issue 1243 harvest on the 4090 wrote 512 pinned traces that are content-suspect. The per-trace BLAKE3 covers the line, not whether the tokens came from the model. Only the later replay on another box caught it. `forward_token_capture` got a fence for its capture rows; the logits path never did.

## Tasks

- [ ] T1 one fence at the readback seam: a failed read, a short read, or a logits row with fewer than two distinct finite values is an `Err`. The degenerate-row rule is off under ablation, where stale buffers are intended.
- [ ] T2 the infallible accessors return `Result`; every caller propagates or panics with the message.
- [ ] T3 unit tests for each refusal, plus clippy on the feature sets that compile the callers.
- [ ] T4 real-model check on Metal: greedy tokens unchanged against the parent commit.

## Not covered

This makes the 4090 failure loud. It does not repair that box's readbacks, and it does not make the old traces valid.

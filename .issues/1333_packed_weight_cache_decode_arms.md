# Issue 1333 — packed-weight cache for the bytepatch decode arms (the pack_nt16 per-call repack lever)

**Status:** LANDED 2026-12-15 (zed-05dd6a40@amo) — the session cache (`decode_pack.rs`:
`OmniDecodePack` / `PixelDrawPack` through `gemm_nt_packed`) is armed by default in
`generate_impl` / `generate_pixels` / `generate_text`, demote `RIIR_BYTEPATCH_PACKED_DECODE=0`.
Delegated verdict round 1 AGREE (session `24190b7d`, 2026-12-15): posture stands; its
conditions executed — cpd/mega follow-on filed as `.issues/1334`, G4 restated in the
record as a reduction (not alloc-free).
Gates: bit-identity (cached == plain per step, `to_bits`), armed-vs-plain generation
string identity, full crate suite green (63/0), G3 ref-arm unmoved, G4 census plain
8252 allocs/740 MiB vs cached 4157/149 MiB over 8 steps. Cells (Bench 1339): omni kv
median 305.5→147.2 ms (2.08×, cell speedup 2.38→4.93×), pixel kv median 71.0→35.2 ms
(2.02×, speedup 2.32→4.66×), pack build 5.2–5.4 ms once per session, pack resident
≈37 MB omni / ≈15 MB pixel. Follow-on: cpd/megabyte step paths keep the per-call
repack (out of the two named arms).
Filed 2026-12-15 (zed-99b0b705@amo) from the
i1330 true-KV lane's landing records (both benches name it as the next lever; filing is
routing — this file is the lane's home).

**Lease closed:** zed-05dd6a40@amo, 1797306089, expires 2026-12-17T03:41:29Z — work landed + recorded (Bench 1339, commit `08f3836c`) 2026-12-15; delegated verdict round 1 AGREE (session `24190b7d`) — posture stands; follow-on filed as `.issues/1334`

## The measured wall

`gemm_nt` calls `pack_nt16(w, k, n)` on EVERY call (aarch64): it re-packs the ENTIRE
weight matrix k-major into 16-column blocks — an O(k·n) alloc + scatter per call, per
layer, per decode step. The incremental decode arms pay it at m=1 where nothing
amortizes:

- omni decoder step: 4 gemm_nt/layer × 6 layers (+ the 256-wide head gemms ×3) — the
  measured ~5–6.5 ms/step wall ([Bench 1337](../.benchmarks/1337_i1330_omni_true_kv_decode_lane.md)
  §engine notes) is mostly repack, not math.
- pixel-LM draw: same shape at h=384/L=4 — ~1.5 ms/draw ([Bench 1338](../.benchmarks/1338_i1330_pixel_lm_true_kv_decode_lane.md)
  §engine notes).

The FULL forward pays the same repacks but amortizes over t rows; the decode arms are
where it dominates. The incumbent pre-KV loops paid it too — so the 2.42×/2.34× wins are
WITH the repack tax still in both arms.

## The lever

Pack each layer's weights ONCE (qkv/proj/f1/f2 + the head tables), hold the packed form
beside the parameters for the lifetime of a decode session, and route the decode-step
GEMMs through the packed form. Trunk/full-pass calls keep the current shape (their repack
amortizes; a shared cache must not change their bytes — the packed form is identical by
construction, but the G4/parity gates re-pin either way).

Design constraints:
- **Cache identity**: keyed on the parameter slice's lifetime (a session object the
  caller owns and drops with the model — never a global; the zero-dep fence holds).
- **Parity**: the packed form is bit-identical input to the tiles (same kernel), so the
  gate bar is the standing one (1e-4 hidden deltas + pick identity) — expect exact.
- **Rng/init paths untouched**; `pack_nt16` itself unchanged.
- Cells: the two decode arms' walls re-measured pre/post (Bench-1337/1338 examples
  re-run verbatim), the full-forward posture re-measured for no-regression, G4-style
  alloc census on the step path (the cache's one-time pack excluded as warmup).

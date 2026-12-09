# Issue 1318: the `rope_freqs.weight` GGUF loader arm — the read never wired; llama3 rope-scaled checkpoints silently run plain frequencies

**Status:** OPEN — filed 2026-12-09 (zed-glm-m3@m3) by the i1254 close verdict (session `62cc5e88`, round 1 REVISE): the 1254 issue file was the only place recording this gap and it is closing — the gap moves here with an owner and a home.

**Claimed:** zed-glm-m3@m3, 1797197000, expires 2026-12-16T17:00:00+00:00

## The defect

Both llama GGUF loader paths hard-code `rope_freq_weights: None`
(`src/gguf_loader.rs:1731` the llama loader, `:1930` the second llama path —
the struct field + `build_rope_freq_table` consumer exist; **the tensor read
does not** — this file's `rope_freqs.weight` read exists in no ref). The only
`Some` in the repo is one unit test (`src/transformer/llama.rs:990`). A
rope-scaled checkpoint (llama3-class: llama-3.2-3B) **silently runs plain
RoPE frequencies** — not the model as trained. The riir-ai 932 record found
the half-landing and its fix `67b3d542` only made it compile.

**Measured consequence (recorded here because 1298/1308/1317 never mention
rope):** the i1254 A1 cross-arch arm's recipient was llama-3.2-3B — it ran
plain-RoPE, `rope_factors=false`, effect unmeasured (probably small at the
clamped context length; nobody measured). The 1298 verdict of record is
unaffected (ControlsUnclean was a refusal under the registered bars — a
stronger recipient can only move floors), but the condition belongs in the
record and this arm is a **prerequisite for any honest A1 retry** (the
retry-law NEW pre-registration would load its recipient through this path).

## The gate

- [x] The tensor read wired at BOTH loader sites (`365ca2f3`, 2026-12-09): `try_dequant_f16_to_f32("rope_freqs.weight")` — `None` = plain table, the pre-field behavior byte-identical (a plain-RoPE checkpoint never moves; the all-ones identity pinned by rope.rs's own fixture). Loader-arm integration gate 4/4 release green + clippy -D (tests/i1318_rope_freqs_loader_arm.rs): armed loads Some + the weighted table bit-exact vs `1/theta^(2i/hd)·w[i]`; absent stays None+plain; wrong-length refuses loud at LOAD (data out of bounds — the F32 slice bound); qwen2 shares the arm. Note: llama.cpp writes `rope_freqs.weight` F32; the read goes through the F16-typed `try_dequant_f16_to_f32`, whose F32 match arm handles it — the fixture pins that spelling.
- [x] **Gate-1 SEMANTIC CORRECTION (2026-12-09, this lane): the arm landed with the op INVERTED — the tensor is a DIVISOR, not a multiplier.** Found during gate-2 fixture staging by reading the REAL checkpoint bytes before any download commitment (bartowski `Llama-3.2-1B-Instruct-Q8_0.gguf`, header range-fetch + tensor-info walk): `rope_freqs.weight` is F32[32] at data offset 0 (head_dim 64), values `[1.0 ×15, 1.6513, 3.2923, 9.6667, …, 32.0, 32.0]` — exactly the llama3 rope-scaling divisor table (`factor` 32, low/high freq 1/4, orig ctx 8192). Under llama.cpp's ROPE `freq_factors` semantics (`theta/ff`, ggml-cpu ops.cpp `ggml_rope_cache_init`) every one of the 32 stored values reproduces the HF llama3-scaled `inv_freq`: unchanged dims carry 1.0, fully-scaled dims carry 32.0, interpolation dims carry the reciprocal of the blend factor (1/0.6056 = 1.6513 = stored). The landed arm computed `freq[i] = theta^(-2i/hd) · w[i]` (MULTIPLY) — on this checkpoint that runs inv×32 instead of inv/32 on the scaled dims (a 1024× frequency error at the extreme dim) and would have PASSED gate 1's synthetic fixture (the fixture pins the op, not the semantics — the multiply reading of the test's own `base·w` formula). Fix: `new_weighted` divides (`*f /= w`), all pins flipped to the `base/w` form, docs corrected to `theta/ff`; g3 2/2 + integration 4/4 release green + clippy -D clean. The wrong-length refusal, absent-tensor identity, and qwen2 sharing are unchanged. The lesson lands with the gate-2 design note: a synthetic fixture cannot adjudicate SIGN/direction — only a real checkpoint (or reading the reference kernel) can; gate 2 was never optional.
Gate-2 plan note (hygiene lane read, no code): the e2e llama.cpp parity fixture on a REAL rope-scaled llama3 checkpoint needs (a) a llama3-class GGUF with `rope_freqs.weight` present — no llama-family GGUF is staged in riir-train/data today (Bonsai/gemma/qwen only; BASE_MODELS.md names no llama3 pin), so the cell starts with an HF fetch + sha256 pin row (data-lane law: verify-then-atomic-install), and (b) a llama.cpp reference next-token run on the 4090 (the repo vendors .raw/llama.cpp precedent from the IQ golden lane). Runnable as one rig job `--est 30m` once the fixture is staged; left to the claimant rather than half-fetched from a hygiene lane. (zed-c142cfaa@m3, 2026-12-09)
Gate-2 design amendment (this lane, 2026-12-09): the reference run need NOT be on the 4090 — m3 has the llama.cpp source clone (`~/git/llama.cpp` @ b12552) and the checkpoint is 1B-class (CPU prefill is seconds); the cell runs on m3 (quiet-box rules apply to any quoted timing; this is a correctness cell, contention-immune). **The discriminator position range is decided by the scaling's own geometry: the scaled dims are the LONG-wavelength ones (dims 15-31), whose rotation angles at short positions are ~0 under BOTH the plain and scaled tables — a short-context cell cannot discriminate armed vs disarmed vs the WRONG (multiply) arm.** The cell must run at positions where the buggy arm's angles are O(0.1–1 rad) (freq_wrong(31) = 9.6e-5 → pos ≈ 1–4k), so the prompt is a ~2–4k-token real-text slice (`.raw/wikitext2` is staged); the A/B structure (armed ≈ llama.cpp, disarmed ≉ llama.cpp, and disarmed ≈ the buggy arm's would-be world) proves direction, loading and routing in one read.

- [ ] Gate 2: the end-to-end llama.cpp parity fixture on a REAL rope-scaled llama3 checkpoint (next-token parity at short context, the G5 shape) — needs a llama3 GGUF (riir-train data lane or HF fetch) + a llama.cpp reference run; the loader arm alone is compile-gated complete.
- [ ] Gate 3 note: covered by the absent-tensor test (byte-identical) + the wrong-length refusal; a separate arm is not owed.

## Conditions recorded (Bench 1317's disposition + the 1298 rider)

- i1254 A1 ran `rope_factors=false` on the recipient; recorded in the 1254
  close row (HISTORY) + the Bench 1298 disposition rider.
- "Loader arm landed" is the THIRD re-open trigger on the 1254 record (next
  to the consumer-lane + self-map-ceiling triggers).

## Fixes referenced by the closing 1254 file

Both `gguf_loader.rs` comments now point at THIS issue (the close commit).

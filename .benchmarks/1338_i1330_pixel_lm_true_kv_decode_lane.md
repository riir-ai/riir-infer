# Bench 1338 — the pixel-LM true-KV decode lane (i1330's Rgb unit)

**Landing:** the omni-port pixel LM's generation (`PixelModel::generate_pixels`
/ `generate_text` → `draw_pixel`) re-encoded the WHOLE context window per
draw (`Layout::encode_pixels`, blocks discarded) — O(T²) per draw, O(T³)
cumulative. The lane's Rgb unit brings the same incremental K/V pattern as
Bench 1337's omni half: `PixelModel::draw_hidden_kv` (the pub parity seam)
seeds from one full forward over the prompt window (blocks KEPT —
`encode_pixels` discards them, so the seed calls `stack_forward` directly),
then one position per draw via `eval::decode_step_spelled` at this surface's
own spellings (**`softmax_row_omni`** — the omni port's model surface — and
1e-5 LN epsilons; NOT the pixel.rs port's `softmax_row`).

**Window law:** the incumbent re-numbers positions from 0 at every
`max_pos` slide, which invalidates cached rows (position embeddings are
baked into the cached K/V). The arm draws incrementally within the window
and falls back to the incumbent's own full encode at the first draw past a
slide — byte-identical work to the incumbent there, never slower.

**Provenance:** amo (M5 Ultra), `power=AC Power load=3.63 swap=3397.19M
canary=skipped powermode=0(auto) ane=ok` — bench_preflight PASSED at cell
time; medians over 3 interleaved pairs, identity asserted per pair; release
profile, isolated `CARGO_TARGET_DIR=/tmp/i1330kv`.

## The cell (`examples/pixel_kv_ab.rs`)

Pixel LM h=384, 4 layers, max_pos=64, greedy, prompt 4px:

| generated px | regime | ref median | kv median | speedup |
|---|---|---|---|---|
| 48 | all in-window | 169.3 ms | 72.3 ms | **2.34×** |
| 90 | 60 in-window + 30 slides | 354.3 ms | 203.3 ms | **1.74×** |

Pair ratios 0.426–0.427 (48px) and 0.573–0.578 (90px) — the win is the
in-window share exactly as the window law predicts; the slide posture
degenerates to incumbent cost, never slower.

## Parity gates (`tests/pixel_kv_parity.rs`)

1. **Per-draw hidden deltas ≤ 1e-4** on a fixed byte history, walked t=1..16
   (window edge at 12 + four slides; measured ~5e-7 in-window, exact 0.0 on
   the slide fallback — it IS the incumbent's encode).
2. **Greedy byte identity** for `generate_pixels` across five
   prompt/length shapes (in-window, window edge, past-window slides).
3. **Text entry point identity** (partial-pixel remainder + trim path).
4. **Sampled streams identical or diverging only at near-ties** — the
   reference chain carries a per-pick top-2 gap census; the first
   divergent pick must sit below a 1e-3 gap (measured: identical on both
   seeds after the harness's own two test-side bugs were fixed — a sampled
   reference built with do_sample=true against a greedy arm, and a fresh
   per-draw rng desyncing the stream; the engine never moved).

Full suite 69/69 (the 4 new pixel gates + the 3 omni gates + 62 standing);
clippy `-D warnings` at default AND `sparse_utf8`; wasm32 clean; rustfmt.

## FINDING routed (not fixed here — the 1329 row-3 owner lane)

**`Layout::encode_pixels` (the pixel-LM GENERATION encode) carries no stem
arm.** `pixel.rs::forward` (the training/eval path) runs the dw4 stem when
the layout arms it (1329 row 3, Bench 1317, `PIXEL_STEM=dw4`); the
generation path never did — a stem-carrying artifact generates stem-less.
The true-KV arm matches the INCUMBENT generation behavior exactly (no
stem), so parity holds; the quality question (Bench 1317's dw4 artifact
generating without its stem) belongs to the stem lane. Recorded on
riir-ai Issue 1329 row 3.

## Engine notes

- `draw_pixel` (the incumbent full-re-encode draw) is deleted — its loop
  shape lives verbatim in the test's `reference_draw` and in
  `examples/pixel_kv_ab.rs::reference_generate`; git history carries the
  original. The entry points `generate_pixels`/`generate_text` keep their
  signatures and now maintain the kv state.
- The seed allocates K/V rows at the DECLARED `tmax = max_pos + 1`, not the
  current `t_keep` — the incremental write at `pos = t_keep` must stay in
  bounds (the first run's OOB panic was exactly this).
- The `pack_nt16` per-call repack lever (Bench 1337's note) applies here
  too — per_draw kv is ~1.5 ms at h=384/L=4, mostly repack + the head
  gemms; a packed-weight cache would compress both decode arms further.

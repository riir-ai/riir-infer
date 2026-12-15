# Bench 1337 — the omni true-KV decode lane (i1330's named future lane)

**Landing:** the omni generation loop (`generate_impl`) decoded the WHOLE
growing context per pixel — one full `decode(.., true)` re-forward per pixel
(`stack_forward` over all t1 rows, the block caches discarded) — O(T²) work
per pixel, O(T³) cumulative for a T-pixel generation. The lane brings the
eval arm's incremental K/V pattern to the omni decoder: one position per
pixel through the decoder stack over the cached K/V
(`eval::decode_step_spelled` at the omni spelling: internal LNs 1e-5, final
LN `layer_norm_eps`, `softmax_row_omni`), the existing cross-attention
already per-pixel (`tq=1`) and untouched.

**Provenance:** amo (M5 Ultra), `power=AC Power load=5.67 swap=3413.19M
canary=skipped powermode=0(auto) ane=ok` — riir-reflex bench_preflight PASSED
at cell time; medians over interleaved pairs (the ref pair spread at T=64,
888 ms → 1499 ms, is box-load noise; the ratio held 0.41–0.45 across pairs).
Release profile, isolated `CARGO_TARGET_DIR=/tmp/i1330kv`.

## The cell (`examples/omni_kv_ab.rs`)

Two cells; every pair asserts STRING IDENTITY between the engines before its
walls are counted:

- **Cell A** — per-position decode walls over a fixed deterministic byte
  history (no model picks; the hidden-delta assert ≤ 1e-4 fires per
  position). Isolates the O(t) vs O(t²) shape from the stream.
- **Cell B** — the real greedy generation (EOS-terminated; this fixture runs
  the full budget), `generate_text`-equivalent loop vs the frozen pre-KV
  reference loop, encode hoisted outside both walls.

| T (pixels) | Cell A sum ref | Cell A sum kv | speedup | last-pos ratio | Cell B ref median | Cell B kv median | speedup |
|---|---|---|---|---|---|---|---|
| 16 | 324 ms* | 177 ms* | 1.83× | — | 331 ms | 277 ms | 1.19× |
| 32 | 324 ms | 177 ms | 1.83× | 1.96× | 308 ms | 172 ms | 1.79× |
| 64 | 904 ms | 377 ms | **2.40×** | **2.30×** | 1384 ms | 572 ms | **2.42×** |

*the 16-pixel cell-A row predates the two-cell restructure (shared encode
inside the walls) — superseded by the 32/64 rows; kept for the trend only.

The win grows with length exactly as the O(T)-vs-O(T³)-cumulative law
predicts; a 128-pixel generation (the comon-renderer class) extrapolates
past 3× on this box's measurements.

## Parity gates (`tests/omni_kv_parity.rs`)

Never a bit claim: the incumbent recomputed every prefix row at every
iteration, so its own cached-row bits were recompute-path dependent (a row's
tile/scalar GEMM path flips as the context grows — `nn_block`/`nt_block`
process 4-row groups, remainder rows scalar; the query row's membership
alternates with t1 mod 4). A cache freezes one bit-set per row. The gates:

1. **Per-step hidden deltas ≤ 1e-4** on a fixed byte history, b=2, 12
   positions (measured deltas ~1e-6..1e-5).
2. **Greedy pick identity** — picked-stream + string equality vs the frozen
   reference loop, b ∈ {1,2}, whole-pixel and mid-pixel budgets (7-byte
   budget included). The COMMITTED omni golden
   (`omni_goldens_replay_bit_identically`, 32-byte greedy generate_text)
   replays through the new engine UNCHANGED.
3. **Sampled streams identical** across seeds {3,17} × b {1,2} — zero
   near-tie flips fired (the gate's bar was divergence-only-at-near-ties
   with a 1e-3 top-2 gap bound; no divergence occurred).
4. Determinism: `seeded_decode_is_deterministic` now exercises the
   incremental engine and holds.

Full suite: 65/65 green (40 lib + 9 parity goldens + 4 + 7 + 2 + the new 3),
clippy `-D warnings` at default AND `sparse_utf8` postures, wasm32 check
clean, rustfmt applied.

## Engine notes (for the next lane that touches this)

- `eval::decode_step` keeps its exact signature (pixel wrapper:
  1e-5/1e-5/`softmax_row`); the spelled variant
  (`decode_step_spelled`, ln_eps + final_eps + softmax) is the shared
  engine — omni is its second consumer. `greedy_incremental`'s behavior is
  byte-identical (wrapper).
- The m=1 step's wall (~5–6.5 ms/step at this model size) is dominated by
  `pack_nt16` re-packing each layer's weights per `gemm_nt` call — a cost
  the incumbent paid too (24+ repacks per pixel either arm). A packed-weight
  cache across decode steps is the named NEXT lever (its own lane: cache
  keyed on the parameter vector's lifetime, the m≥4 trunk passes keep the
  current shape).
- The Rgb-LM surface (`model.rs` `draw_pixel`, "full re-encode per step")
  is the lane's remaining unit — its own parity cell (the pixel surface's
  stem + chained head make the incremental embedding the design work);
  unclaimed in i1330's lease scope.

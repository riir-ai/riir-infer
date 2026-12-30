# Plan 646 — i1393 A-T0: published-delta validation on qwen2.5-7b (4090)

**Status:** IN FLIGHT — Lane A of riir-infer `.issues/1393` (lease `katop@4090` exp 2027-01-01T12:54Z). Issue text revised per verdict rounds 1–3; this plan operationalizes A-T0 only.

- [ ] P-T0.1 — fixtures on disk: BOTH qwen2.5-7b deltas + paper qwen7b report.json (HF `HassamGani/weight-space-double-dissociation`); stock Qwen2.5-7B-Instruct (15 GB, D:/tmp/i1393/); eval env (torch 2.5.1+cu121, transformers 4.46.3, datasets 3.2.0) in D:/tmp/i1393/env; paper repo re-clone `.raw/wsdd` @ pin `f008211c` (apply/eval scripts unmodified)
  - DONE 2026-12-30: deltas 75/90 MB; report 23 KB; model DL DONE 20:04:59; env setup DONE 20:05:49, cuda True RTX 4090.
- [ ] P-T0.2 — control synthesis (the issue's one allowed new machinery): seeded per-layer location draws matching the published per-layer counts (`layer_anatomy.n_selected_{mem,math}_mlp` → down_proj column indices over d_ff=18944), BF16 `delta_cols` values REUSED from the published deltas at the drawn locations (values-not-noise reading of "size-matched"; recorded as our reading — the paper's own control values are unpublished). 3 seeds × 2 families.
  - DONE 2026-12-30: `.raw/i1393_control_synth.py` (draws) + `.raw/i1393_control_build.py` (safetensors writer, shift-back identity guard PASS over every delta_cols tensor); 6 control files (114/152 MB).
  - Scope gap recorded: published qwen2.5-7b deltas carry NO o_proj keys (down_proj-only) though the paper's anatomy counts heads (16 mem / 20 math) — our MLP-only controls are count-faithful to the published deltas, not to the paper's full head+MLP control arm; the paper's control DROPS include a head component we cannot synthesize. Disclosed in the reconcile report.
- [ ] P-T0.3 — run the 8-cell battery (the paper's unmodified `evaluate_dissociation.py`, paper's item slices/counts) in a booked exclusive window: math_delta, memory_delta, 3 math controls, 3 memory controls — all @ scale 1.0
  - Driver `.raw/i1393_at0_driver.py` (refuses without I1393_EXCLUSIVE=1; per-cell reports under D:/tmp/i1393/cells/, logs under logs/, resume skips existing reports).
  - BLOCKED on the exclusive window: 4090 queue has i1376 w11 regen running (188+ min), then i785 REBOOK-8b ISO (est 12h) + i720 R0b (est 3h) queued ahead. Booked via rig-run once; wake armed.
- [ ] P-T0.4 — reconcile vs the paper (`.raw/i1393_reconcile.py`): per-axis delta_pp ours-vs-theirs, 8pp tolerance GATED on TriviaQA + GSM8K only (issue law); MMLU/prose reported ungated; exit 1 = miss ⇒ correct `.research/073` before further spend
  - Harness self-check done (all cells MISSING, verdict line fires).

## Cost estimate (A-4 wall-clock, set BEFORE any cell)

Per cell: base suite (200 trivia @24tok + 150 gsm8k @384tok + 100 arith @16tok, batch 8, plus 240 1-token MMLU + prose) ≈ 20–40 min on the 4090 at bf16 (the gsm8k leg dominates). 8 cells ≈ 3–5 h exclusive. Budget: one exclusive window ≤ 6 h; if a cell exceeds 60 min wall (stall), the driver keeps other cells running; cost yields — if the window shrinks, cut CONTROL seeds first (3→2→1), never the two published-delta cells, never n, never M.

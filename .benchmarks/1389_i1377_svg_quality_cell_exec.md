# 1389 — i1377: the SVG-content quality cell (exec arm, real prompt, strict gate PASS)

**Status:** RECORD — the 1377 acceptance leg "real-SVG output passes the
hostile-input gate", served by the cell's exec backend (`0cd5f20e`, flag
surface `783ae4bf`, `--perf` + both-stream parse `0208ed35`+`030363d5`).
Companion to [1388](1388_i1377_bmo_serving_row_stock_metal.md) (the serving
row this cell rides). NON-SCORING, NAL attribution as 1388. Session:
seal-tactics@amo, epoch 2026-12-28, jobs `01a2bbec`/`01a2bbf0`/`01a2bbf3`
(retry1–4: two lane bugs, one flag refusal, one fetch miss — all mine, all
fixed in-record) / `01a2bbf5` (final) / `01a2bbf6` (retry5, the closer).

## Posture

- bmo, Shared lane (quality evidence, never a latency claim — the rates are
  1388's), stock llama.cpp `1.2.0-dev` `5f85959` Metal via the cell's exec
  backend: the pinned style contract rendered through
  `muse_glimmer_chat::render` (BLAKE3 asserted vs the policy digest inside
  the cell), greedy decode (`--temp 0`), `--special`, `--no-display-prompt`,
  `-ngl 999 -t 8`, raw completion (`-p`, no template application), full
  window `-n 2048`.
- Strict gate ON (the cell bails on a self-check refusal — three runs bailed
  nothing).

## Rows

| metric | value |
|---|---|
| svg_extracted | **true** (×3 runs) |
| gate_selfcheck | **PASS, zero refusals** (×3); tags circle/path/rect/svg |
| svg_bytes | **2814 B**, blake3 `0cb46dbac90ce3d9…` — **byte-identical across three independent runs** (greedy determinism) |
| wall (shared lane) | 30.4 s / 30.7 s / 65.6 s (the 65.6 is lane contention; the rate claim stays 1388's exclusive rows) |
| exec prompt/eval tokens | **null** — the `5f85959` build emitted no perf lines to either stream under this invocation (`--perf` passed; stderr empty; stdout parse empty). Disclosed known-unknown: the job-lane wrap can add `--log-file` when it wants t/s; serving-rate claims cite 1388, never this cell |

## The content finding (honest)

The extracted SVG is a coherent flat-vector potion icon (viewBox, dark plate
rect, liquid circle, glass ring, neck path, highlight shard) — and it
carries the model's REASONING FRAGMENTS inside legal SVG comments
(`<!-- glass outline ring? -->` plus scratch prose lines between shapes).
Comments are gate-legal (the allowlist gates elements, not text nodes), so
this is not a refusal — it is a QUALITY observation with two consequences:
(1) the sanitizer's byte/node caps hold regardless (the prose rides inside
the extracted span and counts toward them); (2) if the mint-side wants
comment-free icons, that is a style-contract wording change (the policy
module owns it), never a sanitizer change. Also observed: the model
re-plans mid-output (visible scratch prose) yet still converges on a valid
closed SVG — the extraction cut takes first `<svg` … last `</svg>`, so the
plan-under-comments survives into the artifact.

## What this closes

The 1377 acceptance leg "real-SVG output passes the hostile-input gate" is
**MET** on the serving arm (self-check form ×3; the authoritative mint-side
sanitizer runs at every pack-back regardless of generator, per the holder's
gate-check record `35e1fb30`). Remaining for the v1 swap: the flip deploy
(`cc27c8c` knob, owner-credential Touch lane) — the wire never moves.

## Reproduce

```
ssh bmo 'cd /Users/katopz/git/riir-infer && git worktree add --detach /tmp/wt 030363d5 && \
  cd /tmp/wt && CARGO_TARGET_DIR=/tmp/i1377q-target cargo build --release \
  -p riir-infer-core --bin i1377-icon-service-cell --features muse_glimmer_inference && \
  /tmp/i1377q-target/release/i1377-icon-service-cell --backend exec \
  --llama-cli /Users/katopz/i1365-t4/stock/build/bin/llama-cli \
  --gguf /Users/katopz/i1365-t4/models/Loyal-Puli-1.5-30B-Q4_K_M.gguf \
  --out /tmp/q.json --svg-out /tmp/q.svg'
```

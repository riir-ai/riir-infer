# Plan 629 — CQ3 league prep cycle (issue 1186 T2b: matched-calibration harness + opponent arm)

**Status:** CLOSED-NEGATIVE 2026-11-28 — the lane closed before this plan's remaining boxes: the T3 Metal bout falsifier FIRED (decode 0.241/0.222 vs the ≥0.95 bar; verdict `7990f63f`, issue file removed at close `d0ce9f7f`, HISTORY row is the record). Cell 2 (cudarc) + the retention cell were DISCHARGED UNUSED — a second-backend re-ask of a fired falsifier is the forbidden re-tune shape — so the boxes below are moot, kept as history. Re-open trigger = a CLASS change in the never-unpack GEMV primitive; the prep artifacts (BF16 split, CQ3 quantizations, Q3_K opponent variants, capture dirs) were torn down at close per the cleanup law; `bout_metal_cell1/report.json` + ledger.json + the recipe logs are the kept evidence.

Executes the league-prep window of `.issues/1186_cq3_qwen38_dense_league_cell.md` (T2b). The

Executes the league-prep window of `.issues/1186_cq3_qwen38_dense_league_cell.md` (T2b). The
pre-registered gate there is law: **the matched-calibration arm is the validity condition for
quoting any CQ3 margin** — T2a measured the GPTQ-class residual's gain as a
calibration-objective gain (+23% held-out rel-RMS at n_cal/d_in = 2:1), so every margin this
cell produces comes from matched budgets or is marked record-only.

## Pre-registered protocol (frozen before any artifact lands)

### Sources + boxes

| field | pin |
|---|---|
| model source | `unsloth/Qwen3.8-27B-GGUF` `BF16/` split (2 shards), LFS sha256 `b9966e82b7a4d87028b5eae061d578ee826305ebf8baea5bfc6e09bad0ba191f` + `92e3943c4f9bd6292a7bef82369f65fed9bfed088b9df0fb2fa2ce17c9edfa02`; upstream weights = `Qwen/Qwen3.8-27B` |
| opponent build | `PrismML-Eng/llama.cpp` @ tag `prism-b12128-d7b2896` (the Bench 1155 scored tag) |
| prep box | **amo** (m5 ultra, 96 GB unified — the 54.66 GB BF16 fits; the 4090's 32 GB RAM cannot hold it without disk thrash, measured rig: i7-13700K / 32 GB / 24 GB VRAM) |
| perf cell box (T3, later) | 4090, run ALONE, Bout law, `PROVENANCE:` line |
| box-crossing disclosure | prep artifacts are BLAKE3-shipped, never measured on the prep box; the FairnessManifest pins artifact hashes, not prep-box clocks |

### Calibration corpora (text lane; equal modality mix = both text by construction)

| corpus | bytes | sha256 | budget |
|---|---|---|---|
| v1 | 262,144 | `a6fb9133e3a675b42cca96f726fa4b386c07ca93eca80d18689504b715c3d316` | the league's pinned `bpb_corpus_v1.txt` (Moby-Dick prefix) — ≈65K tokens ≈128×512-token windows ≈ the vendor's own 128-sample posture |
| v2 | 1,256,465 | `a3df73ada8719d77323a2f2e81d5592af407941194288c86845e1514d0ef51c7` | v1's exact bytes + a continuation from the 2026-11-09 Gutenberg `pg2701.txt` fetch, aligned at v1's final sentence (the 09-15 fetch this box no longer has is unreproducible byte-exactly — Gutenberg re-typesets; divergence measured at byte 23,724). Disclosed derivation; v1 stays byte-exact. |

Chunking: `llama-imatrix -c 512` windows; ours-side capture consumes the same 512-token
chunks in the same order (tokenizers differ slightly across engines — recorded in the row,
not hidden). Retention/perplexity eval NEVER reads the calibration corpora — a held-out
corpus gets pinned when the T3 cell lands.

### Arms

| arm | ours budget | opp budget | status |
|---|---|---|---|
| **b1** (matched, min) | v1 | v1 | **the transferable row** |
| **b2** (matched, ~5×) | v2 | v2 | transferable; directly tests T2a's overfit finding at higher n_cal |
| a (asymmetric, record-only) | v2 | v1 | the vendor's flattering shape — never quoted as a margin |
| a′ (reverse, record-only) | v1 | v2 | same two artifacts, zero extra runs |
| rtn (record-only) | v1 | none (plain quantize) | the uncalibrated opponent floor |

### bpw match

Ours: g=32, b=3 → `b_eff = b + 16/g = 3.5` vs opponent `Q3_K` (uniform class — ours is
uniform too; no Q3_K_M mixed tensors). Q3_K ≈ 3.44 bpw → ours +1.7% HEAVIER: conservative
direction, disclosed in every row. A win at equal-or-hearser bpw is a real win.

### Ledger

Every row carries: corpus file + sha256, window count (from the imatrix log, not estimated),
model source shards + sha256, opponent build tag + commit, quantize log bpw, artifact
BLAKE3, box name. Lands as `.benchmarks/<N>_issue1186_t2b_opp_arm.md` when the job returns.

## Tasks

- [x] Claim re-pinned in the parseable `**Claimed:**` shape (the prose-only claim was unregistered) — `412ef2a7`
- [x] Rig probe: 4090 = i7-13700K/32 GB/24 GB VRAM, fork at scored tag, imatrix/quantize/bench built; BF16 absent-to-fit → prep routes amo
- [x] Corpus v2 derived (v1-prefix property held) + pinned; HF source identified + shard shas pinned
- [x] Plan pre-registered (this file, before any artifact exists)
- [ ] amo prep job (queued via `agent-mail rig run`): clone fork@tag → build Metal Release → download BF16 (sha256-verify both shards) → `llama-imatrix` @v1 + @v2 → `llama-quantize` Q3_K(v1), Q3_K(v2), Q3_K(rtn) → BLAKE3 all artifacts + ledger JSON — script `scripts/cq3_league/prep_opponent_arm.sh`
- [ ] Ledger bench record landed from the job output (window counts, bpw, hashes)
- [ ] Ours-side capture seam (per-tensor Gram accumulation, sequential layer-local) + `cq3_quantize` GGUF→CQ3 driver — next cycle. **SCOPED 2026-11-09** (hook sites verified on the wgpu/CubeCL dense lane `crates/riir-infer-gpu/src/qwen38_dense_cubecl.rs`). **CODE LANDED 2026-11-16 `7448b321`** (the 11-16 paper-first design SUPERSEDES the Gram-accumulation sketch: the capture pass writes per-(layer, site) raw activation rows — `.cq3cap` v1 — and the driver fits H from the rows at quantize time; same T2a APIs, the raw-rows shape the issue file pins; ~288 files, budget = a PIN, ledger.json with corpus BLAKE3 + state posture). REMAINING: the capture RUN + the quantize RUN (heavy, post-walk quiet window).
  - Precedent to follow: the census hook pattern — `census_li: Option<usize>` + `census_mark(cli, "mlp_act", &act_hz)` ride `prefill_mlp` (:2830) and the attention twin `prefill_attn_layer` (:2643) as pure read-back instrumentation; `ingest_capture` (:1909) shows the caller-side capture-plumbing shape (Option params threading `forward_token_inner`, :1449).
  - Seam: a `calib_mark(site, handles)` beside `census_mark` — reads back the named batch handles (`norm_x_b` = gate/up GEMM input; `hidden_b` = down GEMM input; the attn q/k/v input + o input in `prefill_attn_layer`), accumulates per (layer, matrix) host-side Grams `H += XᵀX` (f64 or f32, column-summed per chunk — rows arrive chunked at `p`×d).
  - Feature: `cq3_calibrate` (opt-in; implies `cq3`) on `riir-infer-gpu`; the hooks compile to nothing when off (the census pattern's zero-cost posture).
  - Driver: `cargo run --features cq3_calibrate --bin cq3_quantize -- <bf16.gguf> <corpus.txt> --budget v1|v2 --out <artifact>` — sequential layer-local: ingest chunk → per-layer read-back → quantize that layer's matrices (fit_smooth + rotation + LUT + residual) → propagate quantized weights before the next chunk (GPTQ sequential law; the dequant-CQ3 weights replace f16 in the running forward so downstream sees the quantized upstream).
  - VRAM note: 27B on amo's 96 GB unified — weights stay resident (wgpu Metal); chunk buffers reused; Gram storage per layer ~2-4 GB transient (16K² f32 FFN twins), freed after the layer quantizes.
  - Artifact: `.cq3` sidecar or GGUF-extended container — DECISION AT IMPLEMENTATION, pinned in the ledger row either way; per-family retention cells consume the same container's dequant path.
- [ ] Ours artifacts at b1 + b2 budgets (same corpora, same chunk order)
- [ ] T3 cells: perf (pp2048/pp4096 + decode vs Q3_K(b1), 4090 ALONE) + per-family retention (held-out corpus, pinned then) — gated on the capture seam + a CUDA CQ3 GEMV arm
- [ ] T4 verdict per the league law (GOAT gate; demote-only env on win; loss → recorded verdict + corpus note)

## Constraints carried from the issue

- Opt-in until T3 passes (never in the release set before a GOAT); linear mixes only, no softmax.
- League model naming law: ours keep full lineage names, never a bare colliding stem.
- T2a's finding stands: no margin is quoted from arm (a)/(a′)/rtn alone — b1/b2 only.

## Post-close addendum 2026-12-04 (session amo-i1186t3@amo — stale-inbox re-feed processed, no lane change)

This inbox was re-fed its pre-close backlog (the zed-44ddcbf5 handover mails describe the
lane as of 6569e4f0 / Nov 24-25) and briefly booked against the stale state: the T3 cell 1
bout (twice — `01a23efa` unnotified, cancelled; `01a23eff` with --notify, cancelled) and
planned the A2 typecheck+battery job on the 4090. Both are MOOT per the record above; no
lease is taken on a closed lane. Recorded so the next feed does not rebook:

- **A2 (the cq3_cuda typecheck + G1 battery) is ALREADY SATISFIED, pre-close**: the arc ran
  on the 4090 across A2v2b→A2v2f — first real compile class (`32d241a9`/`767a6a7c`), the
  params-ABI + gemv row-bit-offset runtime class (`dd9f53f9`), the quant shuffle-broadcast
  class (`6cbf05e4`), **A2v2f GREEN 4/4 (job `0bd23064`, `c2d61542`)** — and the (a2)
  dense-cudarc intercepts gate loop r1–r9 closed GREEN (`9fa38396`/`0d6d8125`). All are
  ancestors of develop HEAD `fc355ba0`; nothing in the cq3_cuda posture changed after the
  GREEN gate. No HEAD regression ping is booked (per the delegated-owner verdict session
  `932e4c07`: REVISE — the "never typechecked" premise was false, verified against git;
  a repeat run is zero-information). Re-arm a ping only if a cudarc/kernels change lands
  post-`0d6d8125`.
- **Corpus-law triage** (the tunazip distill pointer, riir-refine Research 449 / plan 414;
  laws kernel_opt gpu_83 + rust_perf entries_104): for any future re-open under the
  class-change trigger, the nvrtc cure ladder is — rung 0: `CompileOptions::fmad =
  Some(false)` (cudarc 0.19.9 pushes NO `--fmad` flag when the field is unset, so nvrtc's
  documented default contraction=ON governs the authored posture); rung 1: gpu_83's riding
  law — per-intrinsic `__dmul_rn`/`__dadd_rn` + hex-float literals (the operation-level
  instance of the build-level flag law). entries_104 (operand-mantissa-bound exact
  accumulation) is INAPPLICABLE: the CQ3 dot is an exact int32 chain; the only fp freedom
  is the final f32 fold, which the shared-memory de-scale store + the `fma(y,1,c)` spelling
  already pin — and G1 went GREEN 4/4 under exactly that posture, so the ladder is insurance
  for the re-open, not a defect.

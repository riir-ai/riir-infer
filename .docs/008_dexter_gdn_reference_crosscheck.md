# 008 — Dexter-1's MLX gated-delta Metal kernel: the GDN decode-scan reference cross-check (lane record)

**Status:** RECORD — the lane adjudication of riir-infer Issue 1325 (lane intel filed 2026-12-12 from the Dexter-1 distill). Issue closed with this doc as the citation target.

## Source

`Steelman-Labs/dexter` @ `959f53a545d23359ad28ee374ba9b7fcd1718692` (Apache-2.0; Dexter-1 0.8B VLA motor model, released 2026-12-10). Read at the pin, HEAD == pin verified. Surfaces: `server/src/dexter_mlx/gated_delta.py` (60 lines, the `mx.fast.metal_kernel` builder + host numerics) + the embedded MSL `SOURCE` in `dexter_mlx/config.py` (92 lines) + `dexter_mlx/decoder.py` `GatedDeltaNet.__call__` (gate derivation). Clone `.raw/dexter` removed after the read (restore: `git clone https://github.com/Steelman-Labs/dexter .raw/dexter && git -C .raw/dexter checkout 959f53a5`).

## The kernel (Dexter side)

Grid `(SIMD_WIDTH=32, Dv, B·Hv)`, threadgroup `(32, gcd(Dv, VALUE_ROWS_PER_GROUP=4))` — one thread per (batch·value-head, value column), 32 lanes per simdgroup. The state row for value column `dv` (a `Dk`-wide fp32 row) is sharded across the 32 lanes: `d = PER_LANE·lane + i`, `PER_LANE = ceil(Dk/32)` (4 at Dk=128), held in a `float state[PER_LANE]` register array. Per timestep t:

1. decay-multiply the lane's state chunk (`state[i] *= gate`, gate = `decay_[t·Hv]`, one scalar per head per t);
2. recall: `memory = simd_sum(state · k[t])` over the lane's chunk;
3. delta: `δ = (v[t][dv] − memory) · β[t]`;
4. rank-1 update: `state[i] += k[t][d] · δ`;
5. readout: `out = simd_sum(state · q[t])`, lane 0 writes `y[t][dv]`.

State in/out: `state_in`/`state_out` arrays laid out `(n·Dv + dv)·Dk` — the full fp32 state matrix per (batch, head) crosses the kernel boundary once (register-resident across the whole T loop; one entry load, one exit store per row). Zero threadgroup barriers, zero smem — both cross-lane reductions are `simd_sum`.

Host-side numerics (Python, fp32): q and k L2-normalized (`x · rsqrt(sum(x²) + 1e-6)`, `L2_EPS = 1e-6`), q scaled `1/sqrt(Dk)` BEFORE the kernel; `decay = exp(log_decay)` computed host-side per (b, t, hv); v/β/state cast fp32. Gate derivation (decoder.py): `β = sigmoid(in_proj_b)`, `log_decay = −exp(A_log) · softplus(in_proj_a + dt_bias)` (MLX stable softplus, no clamp).

## The cross-check (our side)

Our register-resident decode scan: `deltanet_recurrence_f32_rowpar` (Issue 619, per-token dispatch) and `deltanet_recurrence_multi_token_f32` (Issue 734 T4, the whole-P loop inside one dispatch — the shipping sequential path, bit-identical to rowpar). `crates/riir-infer-gpu/src/deltanet_cubecl.rs`.

| axis | ours (rowpar / multi-token) | Dexter |
|---|---|---|
| decomposition | one cube per (head, state row); the readout for that row IS value column `row` | one thread per (value column dv) — the state-row ↔ value-column duality makes this the SAME decomposition |
| lane→state map | strided: `c = lane + k·32` (four coalesced 32-lane segments at Dk=128) | contiguous: `d = PER_LANE·lane + i` (one 512 B span at Dk=128) |
| per-token steps | decay → `plane_sum(S·k)` → `δ = β(v − mem)` → rank-1 update → `plane_sum(S·q)` → lane 0 writes | the identical 5 steps with `simd_sum` |
| reductions per token | 2 full 32-lane butterflies | 2 full 32-lane butterflies |
| state residency | 4 registers/lane across the whole P loop; one load + one store | `PER_LANE` registers/lane across the whole T loop; one load + one store |
| q scale | readout-side: `(Σ S·q) · 1/√Dk` | host-folded into q before the kernel |
| L2 norm | `1/sqrt(sum)` with the zero-guard (`sq_sum > 0` else 0 — Issue 673 Bug D), no eps, own kernel | `rsqrt(sum + 1e-6)` host-side |
| beta/decay | device kernel `deltanet_beta_decay_f32`: `β = sigmoid(b)`, `g = a_log·softplus(a + dt_bias)` with a ±20 clamp, `decay = exp(g)` | host: same math, MLX stable softplus (no clamp), `decay = exp` host-side |
| state carriage | fp32 global per head `[hd × hd]`, in/out | fp32 global per (batch, head) `(Dv, Dk)`, in/out — same class |

## Verdict

**Third-plus independent implementation of the SAME decode-scan family — zero new mechanism.** The kernel_opt corpus's `whole-sequence-zero-barrier-single-dispatch-scan` (entries_gpu_09: one simdgroup per (v-head, dv) state row, lane-owned register slices, every reduction simd-local, zero barriers) is structurally THIS shape, already carried with instances from mlx-lm (origin), ds4 (B114/B118), ggml-Metal #292, llama.cpp CUDA #30087, and the vLLM MTP faces (B407). Dexter is the next stack instance. Notable family positioning: Dexter's contiguous lane→column map is the row-packing rule's clause-(b) contiguous-slice form at `LANES_PER_ROW = 32` — the UNPACKED pole; the packing lever (`simdgroup-row-packing-reduction-amortization`, lanes_per_row < 32) is exactly what Dexter does NOT apply (its threadgroup packs ≤4 simdgroups for scheduling only). Distill verdict MARGINAL C corpus / lane-intel HIGH stands: at most a face in a future external-source batch, never a batch trigger.

## The two micro-classes worth keeping (lane intel)

1. **q-scale placement class** — host-folded (Dexter, the fla lineage: `q · Dk^(−1/2)` before the dot) vs readout-side (ours: `(Σ S·q) · Dk^(−1/2)`, matched to our CPU reference). Same value modulo fold order; a cross-checkpoint parity cell must pin WHICH order the checkpoint class expects before comparing bits.
2. **L2 eps class** — `rsqrt(sum + 1e-6)` vs our zero-guard `1/sqrt(sum)`. At the degenerate pole both output zero (0 · rsqrt(eps) = 0); near-zero vectors differ slightly. No action; do not port the eps into our lane (it would move our bit-parity with the CPU reference).

## Grounding caveats (honest)

- Dexter's softplus has no ±20 clamp (MLX stable form); ours clamps. Degenerate-input class only.
- Dexter's `GatedDeltaNet` defines NO per-layer q/k RMSNorm — the forward relies on L2-norm alone, while the Qwen3-Next lineage applies q_norm/k_norm RMSNorm to GDN q/k before the L2 norm, and Dexter's `FP32_SUFFIXES` lists `q_norm.weight`/`k_norm.weight` (possibly the attention layers' only). Whether the Dexter GDN checkpoint carries GDN-side q_norm/k_norm is a checkpoint-class census question, NOT adjudicable from the code alone — if a Dexter-class forward ever lands, the checkpoint census decides which norm chain is exact; do NOT assume the l2norm-only form.

## Scope law (unchanged)

The Dexter forward-port stays unscheduled: it opens only if the desktop-body react spike (`../riir-react` issue 002) passes and demands Mac-local serving. The sizing (vision tower + 3-axis mrope + three action heads + `state_proj`) is in Issue 1325's filing; this doc adds only the decode-scan adjudication above.

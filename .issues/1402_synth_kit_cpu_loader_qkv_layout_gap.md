# Issue 1402: synth_bonsai2 kit × the CPU f32 loader — the attn_qkv layout mismatch when n_k ≠ n_v, and the debug-only Proj::dense assert turns it into a release OOB

**Status:** OPEN — filed 2027-01-02 by the i1353 T-A/T-B gate lane (zed-5aed7885@amo) after the gate's CPU-parity leg panicked on the 4090.
**Claimed:** zed-5aed7885@amo, 1798906876, expires 2027-01-04T16:21:16+00:00

## The finding (two defects, one composite)

`tests/common/synth_bonsai2.rs` (the `synth_tensors_old` / `synth_tensors_bonsai2` class) writes the per-layer GDN `attn_qkv` tensor with
`rows = key_dim*2 + value_dim = 2·(n_k·state) + n_v·state`
(the q+k+v interleaving q = k = n_k·state, v = n_v·state), while
`load_qwen_deltanet_weights_gguf` (the CPU f32 loader, `gguf_loader.rs` L2219) builds the projection at
`l_qkv_out = lkh·lhd + 2·lvh·lhd = n_k·state + 2·n_v·state`.
The two formulas agree iff **n_k == n_v**; the kit consts are `N_K=4, N_V=8` → tensor 2048 rows vs loader 2560 rows (`assert: data.len() 2097152 != rows*cols 2560*1024`).

**Defect (a) — the fixture contract gap:** every consumer of the kit to date rides the TERNARY loader + the GPU lane, which consume TENSOR-class dims (2048) — the mismatch was invisible until a CPU-loader consumer pointed at the kit. The kit class and the CPU loader's layout formula disagree for every n_k ≠ n_v model; no kit tensor satisfies both today.

**Defect (b) — the silent direction:** `Proj::dense`'s shape check is `debug_assert_eq!` (`deltanet/weights.rs` L72). Debug (amo repro) dies loud AT LOAD with the real numbers; **release (the 4090 gate) builds the wrong-shape Proj silently and dies later with an `get_unchecked` OOB in `simd_dot_f32`** (`dot.rs:879`, range end 2098176 = 2049·1024 — row 2048 of the 2048-row tensor read at the loader's rows=2560), inside `forward_deltanet_layer` under `prefill_qwen_deltanet_pruned_into` — a panic site three frames away from the defect. A shape contract violated at construction must refuse at construction in EVERY profile.

## The reproducer

`load_qwen_deltanet_weights_gguf` on a `synth_metadata(false)` + `synth_tensors_old()` file (n_k=4, n_v=8, state=128, n_embd=1024): debug → `Proj::dense: data.len() 2097152 != rows*cols 2560*1024` at weights.rs:72; release → the forward's OOB above. (The i1353 gate lane's scratch example carried both arms; deleted per the teardown law — the numbers are recorded here.)

## Why the GPU lane never saw it

The ternary loader + the GPU forward size every mirror from the CONFIG's deltanet dims the same way, but the kit's tensor rows match the GPU-side qkv width (`q_dim + q_dim + v_dim = 2048` from `n_k=4: 512+512+1024`) — i.e. the GPU's consumed width and the kit's tensor agree; only the CPU loader's `l_qkv_out` formula (2560) differs. The K=full bit-identity + uncut-residual gates PASSED on the 4090 before the CPU leg panicked — the GPU-side composition (i1353 T-A/T-B) is unaffected.

## Fix directions (owner/lane of record decides)

1. **The loader check**: `Proj::dense`'s shape check should be an unconditional `assert_eq!` (or the loader should shape-check at the call site) — a debug-only shape assert on a hot-path projection is the 1264-class silent-garbage door. The load-time refusal naming (tensor, expected, got) turns this class loud everywhere.
2. **The kit**: either pin `N_K = N_V` (makes both formulas agree — but that changes the fixture shape for EVERY existing consumer: the 028 battery, rotation-load goldens, the keybias walks — a shared-fixture change needing its own sweep) or add a `synth_tensors_cpu_loader_compatible()` variant that writes `l_qkv_out`-shaped tensors, so CPU-loader consumers get a legal file without touching the pinned shapes.
3. **The consumer side (done in the i1353 lane)**: the ternary pruned gate's CPU-parity leg is fixture-gated OFF for this kit class and moves to the real-model preflight (the dense-Metal lane's 27B precedent — parity on a file class both loaders accept).

## Boundary notes

- Zero new deps; kit + loader live in this repo; the fix is owner-routed (shared fixture — not the i1353 lane's to reshape unilaterally).
- The i1353 gate records the gap and proceeds on the GPU-side gates (its own issue 1353 carries the scope).

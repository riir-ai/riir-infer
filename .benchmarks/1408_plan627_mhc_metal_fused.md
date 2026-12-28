# Bench 1408 — Issue 1391: the mHC Metal sites, fused redesign
**Status:** BAR MISSED (25.49 µs per site vs ≤ 20 µs), 2.4× faster than Bench 1407's 61.5 µs and 5.8× faster than its first valid cell. Issue closed negative on the bar; the redesign lands in the opt-in `mhc_metal` arm (`051525c4`) because it is G1-exact and strictly faster than what it replaces.

**Date:** 2026-12-29 (GMT+7) · **Box:** bmo (Apple M5 Ultra, 96 GB), exclusive lane, release binary only · **Harness:** `crates/riir-infer-gpu/examples/plan627_mhc_bench.rs --parts fused|both|logits|mix|combine` (feature `mhc_metal`), 3 warm-up + 50 timed, one decode token through 90 distinct sites (141.6 MB of `fn`) · **Session:** zed-76@amo

## What changed (in measurement order)

1. **Stage split.** `encode_project` became public halves `encode_project_logits` and `encode_project_mix`, so each stage can be timed alone.
2. **Mix reduction.** The mix pass summed 32 slice partials per row on one thread (a dependent chain of loads). Now each simdgroup takes rows and each lane loads slices independently, with one `simd_sum` per row.
3. **Mix width.** The mix threadgroup went from 256 to 1024 threads, so the collapse loop makes 4 trips per thread instead of 16. This was the largest single gain.
4. **Logits width.** The K slice went 512 → 256 → 128, so 128 threadgroups share the `fn` read.
5. **Fusion.** Site s's combine runs inside site s+1's logits kernel (`encode_combine_project_logits`): each logits threadgroup computes and writes exactly its slice of the new streams, then dots it. Only the last site needs a standalone combine.

## Results (per site, median)

| round | logits µs | mix µs | combine µs | site µs | job |
|---|---|---|---|---|---|
| Bench 1407 r5 (start) | — | — | 7.37 | 61.50 (project 57.75) | `01a2bee9-9399` |
| stage split | 18.96 | 39.87 | 5.23 | project 56.75 | `01a2beec-ec6e` |
| + parallel mix reduce, K 256 | 12.47 | 33.77 | 5.17 | 47.51 | `01a2beed-8bdb` |
| + mix 1024 threads | 11.75 | 15.37 (10.72 at 1 sinkhorn iteration) | — | 30.09 | `01a2beee-c3e3` |
| + K 128, fused combine | 8.91 | 16.48 | — | 28.45 unfused / **25.49 fused** | `01a2bef6-2024` |

## Reading

- **Per decode token:** 90 sites cost 2.29 ms, about 7% of Bench 1405's 32.5 ms KDA stack. The bar aimed at ≤ 6%.
- **Floor:** a serial dispatch costs ~5 µs on this device, and a fused site still has two (logits, mix). So the floor is ~10 µs before any work.
- **Mix (16.5 µs):** one threadgroup per token, a ~5 µs dispatch, ~4.7 µs of sinkhorn (a dependent chain of 39 normalizations), then the collapse.
- **What would close the gap:** a single dispatch per site, merging logits and mix via a last-threadgroup-done reduction. That relies on device-memory visibility across threadgroups within one dispatch, which Metal does not clearly guarantee. It is recorded as a deferred row in Plan 627, not built.

## G1 (amo job `01a2bef5-d4fa`, final kernels)

`tests/plan627_mhc_metal_g1.rs`, 4/4 (bar rel ≤ 1e-4 per token against `Glm5Mhc`):
- **Unfused cases:** unchanged from Bench 1407, worst 1.6e-6 (glm-chunk comb).
- **Fused cases:** site A project → fused combine + site B logits → site B mix, compared with the seat's `project_attn` → `combine` → `project_ffn`:

| case | N, D | tokens | new streams | post | comb | collapsed |
|---|---|---|---|---|---|---|
| tiny | 4, 16 | 3 | 2.8e-7 | 1.8e-7 | 2.3e-7 | 2.1e-7 |
| odd-hidden | 3, 301 | 2 | 2.5e-7 | 3.0e-7 | 1.6e-7 | 2.3e-7 |
| glm-decode | 4, 4096 | 1 | 4.2e-7 | 5.0e-7 | 6.6e-7 | 1.4e-7 |
| glm-chunk | 4, 4096 | 7 | 8.1e-7 | 7.6e-7 | 1.3e-6 | 3.4e-7 |

## Verdict (Claude verdict, recorded per the gating law)

Close Issue 1391 negative on the pre-registered 20 µs bar. Land the redesign: same opt-in feature, G1-exact, 2.4× faster than Bench 1407, no other GPU arm to demote. Use the fused call for chained sites. The single-dispatch variant is deferred in Plan 627 row 52: it needs a cross-threadgroup coherence guarantee first, and its upside is at most ~5 µs per site (~0.45 ms per token, ~1.4% of the KDA stack).

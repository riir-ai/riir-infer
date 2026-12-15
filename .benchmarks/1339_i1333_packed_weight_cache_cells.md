# Bench 1339 — i1333 packed-weight cache cells (the omni + pixel true-KV decode arms)

**Status:** LANDED — all four gate classes PASS; the session-cache posture arms by default with the exact-literal demote `RIIR_BYTEPATCH_PACKED_DECODE=0` (env-switch law). Delegated verdict session `24190b7d-0351-42ed-aa9f-fe157a72ed0e`, round 1 **AGREE** (2026-12-15): the landed posture stands with no further promotion step; its three conditions executed same-commit — the cpd/mega follow-on filed as `.issues/1334`, this record carries the verdict + the G4 restatement below.

**PROVENANCE:** power=AC Power load=3.21 swap=3356.25M canary=skipped powermode=0(auto) ane=ok (riir-reflex `scripts/bench_preflight.sh`, amo, 2026-12-15T04:1xZ; release binaries, one exclusive managed job running elsewhere on the box — disclosed; PRE/POST interleaved rounds in one window, both arms same-window per round).

## The lever (riir-infer `.issues/1333`, claimed + landed this session)

`gemm_nt` re-packed EVERY weight matrix per call (`pack_nt16`: O(k·n) alloc + scatter), which the m=1 decode arms pay per step per layer where nothing amortizes. The lane packs each decode-path weight ONCE per session (`OmniDecodePack` / `PixelDrawPack`, caller-owned, dropped with the model — never a global) and routes the decode-step GEMMs through `gemm_nt_packed` — the SAME tile body on the SAME packed bytes (bit-identical by construction). Trunk/full-pass shapes untouched (`None` → the plain per-call path; their repack amortizes over t rows).

## Cells (Bench-1337/1338 examples re-run verbatim; PRE = pre-change binary at `84f22556`, POST = the landed tree; release, `--pixels 64 --pairs 3` omni / `--pixels 48 --pairs 3` pixel)

### Omni (`omni_kv_ab`; the kv arm drives the session API — the example's disclosed body edit; the ref arm is the untouched full-re-forward)

| round | arm | Cell A speedup | Cell B kv median | Cell B speedup |
|---|---|---|---|---|
| 1 | PRE | 2.41× | 305.5 ms | 2.38× |
| 1 | POST | **5.04×** | **147.2 ms** | **4.93×** |
| 2 | PRE | 2.41× | 306.7 ms | 2.37× |
| 2 | POST | **5.05×** | **149.2 ms** | **4.87×** |

- The decode wall **halved** vs the incumbent kv arm (305.5→147.2 / 306.7→149.2 ms ≈ **2.08×** on the arm itself); last-position ratio 2.16×→4.44×.
- Session pack build: **5.2–5.4 ms once per session** (≈ one step's old repack tax; the 64-pixel generation pays ~192 steps → ~0.6% amortized; disclosed inside the Cell B wall, outside the Cell A per-position walls).
- PRE numbers reproduce Bench 1337's recorded 2.42×/2.34× class (two-box corroboration: the incumbent cell is now amo + the original box).

### Pixel (`pixel_kv_ab`; drives `generate_pixels` — armed internally, zero example edits needed)

| round | arm | kv median | speedup vs ref | per-draw |
|---|---|---|---|---|
| 1 | PRE | 71.0 ms | 2.32× | 1479 µs |
| 1 | POST | **35.2 ms** | **4.66×** | **733 µs** |
| 2 | PRE | 70.9 ms | 2.32× | 1478 µs |
| 2 | POST | **35.2 ms** | **4.66×** | **734 µs** |

- The draw wall **halved** (71.0→35.2 ms ≈ **2.02×**); PRE reproduces Bench 1338's recorded 2.34× class.

### Demote cell (`RIIR_BYTEPATCH_PACKED_DECODE=0`, POST binary)

- pixel: kv_median 70.5 ms / speedup 2.33× / per-draw 1468 µs — byte-class identical to PRE (the exact literal restores the incumbent; the pixel example arms through `generate_pixels`, so the env governs it).
- omni example: the kv arm drives the session API directly (a cell harness measuring the lever), so the env does not re-route it — the demoted generate path IS the plain `None` branch, bit-identity-gated by `tests/decode_pack_gates.rs`. Disclosure, not a gap.

## Gates

- **G1 (parity, exact):** `tests/decode_pack_gates.rs` — cached vs plain omni step (hidden row + all three score channels) and pixel draw: **bit-identical** (`to_bits` equality, 16 positions/draws), never a tolerance claim — the packed bytes are `pack_nt16`'s own over the same slices.
- **Generation identity:** armed `generate_text` == the plain per-call loop's strings (greedy, same seed/memory); every pre-existing decode test (`omni_kv_parity`, `pixel_kv_parity`, `parity_goldens`) now exercises the armed path and stayed green — the full crate suite 63 tests / 0 fail.
- **G2 (perf):** the cells above — both arms ≥ 2× on the wall, stable across rounds.
- **G3 (no regression):** the full-forward reference arm unmoved both postures (ref_median ~726 ms omni / ~164 ms pixel PRE==POST); trunk/full-pass code paths byte-untouched; the crate's parity goldens green.
- **G4 (alloc census):** 8 omni decode steps — plain **8252 allocs / 740 MiB** vs cached **4157 allocs / 149 MiB** (the deleted ~590 MiB is the per-step pack scatter; the residual is the compute buffers themselves). **A REDUCTION, not alloc-free** (the verdict's wording note): the decode step keeps its compute-path allocations by design — the census asserts the pack-side deltas are gone, never a zero-alloc claim.

## Memory disclosure

The packed forms sit beside the parameters for the session: omni ≈ **37 MB** (dec 31.9 + cross 4.1 + heads 1.2 + emb), pixel L4/ffn384 ≈ **15 MB**. Built lazily at session start, dropped with the model/generation.

## Scope + follow-ons

- cpd/megabyte decode-ish paths (`block_step`, `advance`, `step_generate`) keep the per-call repack — out of the two named arms (the issue's scope); the same lever applies as a follow-on issue if their walls matter.
- Non-aarch64: `PackedNt16` is empty there and `gemm_nt_packed` runs the plain kernel — byte-identical incumbent by construction (no measured arm on this box).
- riir-train-bytepatch (the one-way consumer) calls none of the changed surfaces (gemm/kernels/cpd/mega consumption unchanged; `PixelModel`/`Omni` gained no fields) — its tree was mid-edit by a live lane this session, so the sibling check is by API surface read, not a build.

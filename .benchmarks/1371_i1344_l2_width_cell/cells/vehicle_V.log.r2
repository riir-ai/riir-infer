
running 1 test
test t809_flash_cmma_e2e_ab ... [Issue 1154] ARMED posture: zero-copy tensor GEMM armed pre-construction; tensor attention per RIIR_PREFILL_ATTN_METAL_TENSOR
═══════════════════════════════════════════════════════════
  Bench 1016 — Issue 771 cmma flash · e2e A/B (alternating arms)
  lengths [32768] · 1 passes per arm · flip_only false
═══════════════════════════════════════════════════════════
[809] loaded in 3.3s
CubeCL runtime initialized: wgpu<msl>
[Issue 864] attention KV working set = 4096 MiB (block_size 32768 × kvd 1024 × K+V × 16 attention layers) — above the 256 MiB warn line. If the workload never drives this many positions, clamp `config.block_size` to the real sequence bound BEFORE construction (the riir-train driver pattern); the unbounded variant measured a ~50 s first-touch burst at a 262,144-token context (riir-train Bench 573). Steady-state throughput is unaffected.
[Issue 727] metal-rs GEMM cache skipped (PREFILL_USE_METAL_TENSOR off at construction; set it BEFORE new() to A/B this path)
[Issue 657] wgpu MSL passthrough GEMM initialized (zero-copy)
[Issue 1146] matmul2d relaxed_precision = true
[Issue 663 T5] zero-copy raw-Metal GEMM initialized (device=0x105e6dab0, queue=0x105e73ad0)
[Issue 663 T5] zero-copy raw-Metal weight cache complete.
[809] forward constructed, weights resident
[Issue 1146] prefill attention = matmul2d tensor arm
    [default/warm]   49.01s →  668.59 tok/s (fnv caee5a651a765062 · argmax 248046)
    [cmma/warm]   55.58s →  589.51 tok/s (fnv caee5a651a765062 · argmax 248046)
    [armed/warm]   55.11s →  594.64 tok/s (fnv caee5a651a765062 · argmax 248046)
  P=32768: 1 measured ARMED passes ──
    [armed]   54.61s →  600.03 tok/s (fnv caee5a651a765062 · argmax 248046)
    [engagement] tensor-attention launches 384 → 512
P=32768: ARMED median  600.03 tok/s · fnv armed caee5a651a765062 · argmax 248046 · tensor launches 512 · (1 passes)
═══════════════════════════════════════════════════════════
  SUMMARY
  P=32768: ARMED median  600.03 tok/s · fnv armed caee5a651a765062 · argmax 248046 · tensor launches 512 · (1 passes)
═══════════════════════════════════════════════════════════
ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 5 filtered out; finished in 221.88s


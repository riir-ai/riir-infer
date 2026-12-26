[tail] loaded layers [32, 64) of 64, n_embd 5120, vocab 248320 in 4.7s (backend gpu, ctx 33024)
CubeCL runtime initialized: wgpu<msl>
[Issue 864] attention KV working set = 2064 MiB (block_size 33024 × kvd 1024 × K+V × 8 attention layers) — above the 256 MiB warn line. If the workload never drives this many positions, clamp `config.block_size` to the real sequence bound BEFORE construction (the riir-train driver pattern); the unbounded variant measured a ~50 s first-touch burst at a 262,144-token context (riir-train Bench 573). Steady-state throughput is unaffected.
[Issue 727] metal-rs GEMM cache skipped (PREFILL_USE_METAL_TENSOR off at construction; set it BEFORE new() to A/B this path)
[Issue 657] wgpu MSL passthrough GEMM initialized (zero-copy)
[Issue 663 T5] zero-copy raw-Metal GEMM initialized (device=0x1049e6f50, queue=0x1049edb10)
[i1225] f16b twin compiled (patched B-side half; cast kernel armed)
[Issue 663 T5] zero-copy raw-Metal weight cache complete.
[tail] sock-buf snd 0 rcv 0
[tail] layers [32, 64) × 1 stream(s) listening on 127.0.0.1:17661
[tail] head connected from 127.0.0.1:60267 (session 0)
step-timing[tail]: n=64 wall=48438.1ms submit=0.0 finish=0.0 send=0.0 recv=23943.1 fwd=0.0 pfwd=24443.6 enc=14.2 | per-step ms: submit 0.000 finish 0.000 send 0.001 recv 374.110 fwd 0.000
step-timing[tail]: n=64 wall=48438.3ms submit=0.0 finish=0.0 send=0.0 recv=23943.1 fwd=0.0 pfwd=24443.6 enc=14.2 | per-step ms: submit 0.000 finish 0.000 send 0.001 recv 374.110 fwd 0.000
[tail] served 32768 positions, clean shutdown (session 0)

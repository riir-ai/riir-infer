[head] loaded layers [0, 32) of 64, n_embd 5120, vocab 248320 in 4.8s (backend gpu, ctx 33024)
CubeCL runtime initialized: wgpu<msl>
[Issue 864] attention KV working set = 2064 MiB (block_size 33024 × kvd 1024 × K+V × 8 attention layers) — above the 256 MiB warn line. If the workload never drives this many positions, clamp `config.block_size` to the real sequence bound BEFORE construction (the riir-train driver pattern); the unbounded variant measured a ~50 s first-touch burst at a 262,144-token context (riir-train Bench 573). Steady-state throughput is unaffected.
[Issue 727] metal-rs GEMM cache skipped (PREFILL_USE_METAL_TENSOR off at construction; set it BEFORE new() to A/B this path)
[Issue 657] wgpu MSL passthrough GEMM initialized (zero-copy)
[Issue 663 T5] zero-copy raw-Metal GEMM initialized (device=0x1068630a0, queue=0x10686a3d0)
[i1225] f16b twin compiled (patched B-side half; cast kernel armed)
[Issue 663 T5] zero-copy raw-Metal weight cache complete.
[head] sock-buf snd 0 rcv 0
step-timing[head]: n=64 wall=57210.7ms submit=0.0 finish=0.0 send=347.7 recv=31084.8 fwd=0.0 pfwd=25757.7 enc=20.1 | per-step ms: submit 0.000 finish 0.000 send 5.433 recv 485.700 fwd 0.000
prompt: 32768 tokens × 1 stream(s)
stream 0: decode 0.00 tok/s (0 steps) prefill 57.210s
generated: [254]
text: "�"
prefill 32768 tok in 57.210s · decode 0.00 tok/s (0 steps)

# Bench 1327 — i1266 T2 smoke cell (the census runner's first real-pin run)

- **Posture:** amo, release, --features loop_census, 1 prompt × seq-len 8 × steps 4 × γ1-4, NO provenance (bench_preflight REFUSED at load ~10-25 — the timing columns are null; the verdicts are acceptance statistics, load-insensitive)
- **Pin:** NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf blake3 f946e530236859ff…, sha256 96080be4…660e0 == the BASE_MODELS pin (T0c)
- **Receipts (both TRUE, bit-identical):** lens ≡ plain final logits; exit_4 ≡ full logits at every position
- **Census:** a_sampled=[0.555, 0.756, 0.784, 1.000] (depth-4 TV exactly 0 — the lens premise's own truth), greedy_agree=[0.500, 0.750, 0.750, 1.000], k-gate mean 2.75 max 4; schedule grids pick d<R (the d=R vacuous candidate is excluded runner-side)
- **Arms (the falsifier's first live read, 1 prompt — NOT a deciding cell):** greedy |Δ| 0.167/0.250/0.306/0.583 (REPORTED — the issue pre-registers no greedy bar); sampled γ=1 bar_mean|Δ|=0.1121 FAIL (verdict typed, disclosed), γ≥2 UNDECIDABLE — the long-stream capture's lazy judged set is not round-major (the smoke exposed this; the arm was redesigned to single-round runs with exact per-pair indicators, landed in the same commit)
- **Deciding cell:** booked bmo 01a262f0-916e (3 prompts × γ1-4 × 24 runs, steps 12) — the bars adjudicate THERE, never here

- Session: zed-21db7bc4@amo, 1796928826 · rows.jsonl = the raw run

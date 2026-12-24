# Issue 1367 — i1365 T4: Puli opponent-side reference cells (llama-bench, both quant classes, NON-SCORING)

**Status:** open — T4 of `.issues/1365_muse_glimmer_arch_lane_puli_league_candidate.md` executed as this child issue (1365 is LIVE-LEASED by zed-amo-i1365-t3@amo for T3 through 2026-12-26T14:14Z; the child issue keeps the lease ledger clean, 1365 folds the pointer at close). NON-SCORING by the 1365 law — never cited as a league row; opponent-side reference only.

**Claimed:** zed-4e3849b1@m3, 1798121200, expires 2026-12-27T00:00:00Z

- [x] Resolve HF artifacts: dense class = `paulccg/Loyal-Puli-1.5-30B-GGUF` → `Loyal-Puli-1.5-30B-Q4_K_M.gguf` (19.25 GB); ternary class = `aliuider/Loyal-Puli-30B-GGUF` → `Loyal-Puli-30B-PULI_T1.gguf` (7.50 GB, v1 — the 1.5 PULI_T1 is NOT yet on HF; re-target when it lands, disclosed asymmetry dense=1.5 / ternary=v1)
- [x] Runner script `scripts/i1365_t4_reference_cells.sh` — box-state gate (df ≥ 45 GB, AC, load), durable `$HOME/i1365-t4/` (never /tmp — the long-runs law), resume-able downloads with sha256 record (LANDED `4ae9610e`; WORK path absolute — bmo rig jobs run with HOME=/Users/kat)
- [x] Stock llama.cpp at tag `b13685` = `5f85959287ca` — Metal carry CONFIRMED via the bench backend column (MTL,BLAS; the REPL-boot grep false-alarmed, fixed `ee37a96f`)
- [x] Fork `github.com/aliuider/llama.cpp` = `1737ee5ff539` — CPU-only build (type 43 has NO Metal mul_mat kernel: nil-pipeline abort measured retry2; the abort trace is the finding)
- [x] llama-bench matrix DONE (bench `1365`): dense MTL pp512 1189.42 / pp2048 1166.81 / tg128 49.56 (retry2 agrees within noise); ternary CPU pp512 46.53 / pp2048 35.08 / tg128 0.25 — CUDA leg deferred (1367 last row)
- [x] Bench record `.benchmarks/1365_i1365_t4_puli_reference_cells.md` — T5 precondition "T4 cells exist" MET

**Laws this rides under:** non-scoring (never a league row); box state beside every number (the Issue-021 law — runner rig, AC, load quoted); NAL attribution rides every derived artifact; no league-model retarget/demote claim may cite these cells (T5's law, owner-visible act, Research-043 precedent).

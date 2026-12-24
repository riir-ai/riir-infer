# Issue 1367 — i1365 T4: Puli opponent-side reference cells (llama-bench, both quant classes, NON-SCORING)

**Status:** open — T4 of `.issues/1365_muse_glimmer_arch_lane_puli_league_candidate.md` executed as this child issue (1365 is LIVE-LEASED by zed-amo-i1365-t3@amo for T3 through 2026-12-26T14:14Z; the child issue keeps the lease ledger clean, 1365 folds the pointer at close). NON-SCORING by the 1365 law — never cited as a league row; opponent-side reference only.

**Claimed:** zed-4e3849b1@m3, 1798121200, expires 2026-12-27T00:00:00Z

- [x] Resolve HF artifacts: dense class = `paulccg/Loyal-Puli-1.5-30B-GGUF` → `Loyal-Puli-1.5-30B-Q4_K_M.gguf` (19.25 GB); ternary class = `aliuider/Loyal-Puli-30B-GGUF` → `Loyal-Puli-30B-PULI_T1.gguf` (7.50 GB, v1 — the 1.5 PULI_T1 is NOT yet on HF; re-target when it lands, disclosed asymmetry dense=1.5 / ternary=v1)
- [ ] Runner script `scripts/i1365_t4_reference_cells.sh` — box-state gate (df ≥ 45 GB, AC, load), durable `$HOME/i1365-t4/` (never /tmp — the long-runs law), resume-able downloads with sha256 record
- [ ] Stock llama.cpp at tag `b13685` (the T1/T2 parity opponent build era; the amo lane's local "-2" clone is theirs, tag pin is portable) — Metal build, `muse_glimmer_text` Metal-carry verification at boot (paulccg tested CPU-Linux only — the 1365 T4 box-routing law)
- [ ] Fork `github.com/aliuider/llama.cpp` — clone, record resolved HEAD sha, build (Metal if the fork carries it, else CPU — disclosed), llama-bench the PULI_T1 file
- [ ] llama-bench matrix: dense `-p 512,2048 -n 128 -t 8` on stock+Metal; ternary `-p 512,2048 -n 128 -t 8` on the fork; results.md with PROVENANCE (power, powermode, load, mem, disk, every build's commit)
- [ ] Bench record `.benchmarks/` at results landing (fetch + `.highwater` at write time), citing 1365 T4 + this issue; 4090 CUDA cells ride later when the 4090 queue frees (days-deep as of 2026-12-24 — NOT this issue's blocker)

**Laws this rides under:** non-scoring (never a league row); box state beside every number (the Issue-021 law — runner rig, AC, load quoted); NAL attribution rides every derived artifact; no league-model retarget/demote claim may cite these cells (T5's law, owner-visible act, Research-043 precedent).

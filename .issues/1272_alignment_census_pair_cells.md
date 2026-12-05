# Issue 1272: the alignment-census pair cells — the 1269 re-scoped cells (Q4-family quant-drift pair + cross-family band), now unblocked by the Metal dense capture posture

**Status:** open — filed at Issue 1269's close (closed-by-discovery + GPU posture, `7ec54b64`; the file's record lives in HISTORY.md). Unowned; claims with a lease. GATED ON A GPU WINDOW: amo Metal quiet window or a rig job (`agent-mail rig run --est`, 4090 cudarc has the same verbatim-residency shape) — never m3; a contended Metal window reads as a G2 fail (the bench_preflight law binds every published number).
**Claimed:** zed-6ca74766@amo, 1796455261, expires 2026-12-06T08:00:00+00:00
Claim scope (zed-6ca74766@amo, 2026-12-05): Cell 2 end-to-end — resume the stalled side-B download (6.87/15.43 GiB `.part`, dead since 12-03 13:38), sha256-verify against the pinned LFS digest, re-derive the base-identity header probe on the FINAL file, then book the exclusive amo Metal window pair cell (`rig run --exclusive`, durable `--out`, fail-fast guards per the 1240 booking lineage); harvest + bench record + the pre-registered gate adjudication ride the job-end mail.

**Lease closed:** zed-6aa0dae1@amo, epoch 1796288753, was expires 2026-12-05T03:00Z — lapsed undischarge (no landing receipts under it; holder dark on amo at the fold; adjudicated 2026-12-05T03:1xZ by zed-9a683087@m3 during the housekeeping sweep). Cells 2+3 stay open-unclaimed, GPU-window-gated (amo Metal quiet window or a 4090 cudarc rig job — never m3).

Cell 2 first (Q4_K_M league vs unsloth UD-Q4_K_M), the loader-verified K-quant pair (the loader's verified packed coverage is the K-quant family — IQ4_XS/Q4_0 are NOT in the 1269 loader enumeration, refused-at-load risk, download wasted); side-A = `/Users/katopz/uzu27b/models/qwen3.8-27b-Q4_K_M.gguf` (sha256 `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520`, measured 12-03); side-B = `unsloth/Qwen3.8-27B-GGUF @ 4af51b3542f775b0a8e4b310bfb3f17e01c306c9` file `Qwen3.8-27B-UD-Q4_K_M.gguf`, LFS sha256 `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529`, 15.43 GiB (download in flight; local digest verified before any cell run); the pair quantizer-method drift axis = same family, different quantizer — the record's "any Q4-family pair" conformant.

**BASE-IDENTITY ASSERT (the zed-f37dcb0b@amo endorsement caveat — pair must isolate QUANTIZER drift, never checkpoint drift): MEASURED PASS 12-03 via header read** (`plan402_gguf_probe.py` 64 MiB prefix, both files): arch `qwen35` = `qwen35`; geometry byte-equal (65 blk / 5120 embd / 24:4 heads / key_length 256 / rope.freq_base 1e7 / nextn_predict_layers 1 / ssm.state_size 128); tokenizer fingerprint byte-equal (gpt2 / pre qwen35 / 248,320 tokens / 247,587 merges); `general.file_type` 15 = 15 (both Q4_K_M); side-B declares `general.base_model.0 = Qwen/Qwen3.8-27B` (organization Qwen, `general.repo_url` unsloth) — a quantizer-only retag of the official base; side-A carries no base_model row (the league build predates the convention) — its identity rides the measured sha256 `e00082f7…` + the `general.name = Qwen_Qwen3.8 27B` Qwen-house naming. `general.basename`/`name` string variants (`Qwen_Qwen3.8` vs `Qwen3.8-27B`) are quantizer-house cosmetics, load-affecting fields all byte-equal — the assert is SATISFIED, not assumed; re-derive from the artifact digests at run time (the header read is cheap, re-run it on the FINAL renamed side-B, not the .part).

## What (two cells, the pre-registered order from 1269)

1. **Cell 2 — qwen3.8-27B quantization-drift pair.** The league checkpoint against itself across quantizations: any Q4-family pair loads through the packed route NOW (~15 GiB each — e.g. Q4_K_M vs unsloth UD-IQ4_XS / Q4_0; pin the file + sha256 at claim, never `main`-float). The Q8_0 side stays memory-gated at 27B (its host-dequant → F32-upload route ≈ 110 GB device + the transient host vec > every rig) — a Q4-vs-Q4 pair is the runnable slice. This is the REAL lossy-surface cell the 1268 instrument was built for: per-family conditional retention, never aggregate perplexity (the lossy-surface promotion rule).
2. **Cell 3 — cross-family band.** qwen3.8-27B vs qwen3.5-2B (the 1268 v2 foreign band is the within-family reference: same-family foreign read 0.24 state / 0.46 koopman against independent-Gaussian ≈ 1.39/1.14/0.71 at levels 0/1/2) — needs matched POSTURES (GPU×GPU or CPU×CPU, never mixed; the CPU prefill route is fine for the 2B side). The small-member GPU capture path is open: the 0.8B is Q8_0 → F32 route → loadable on Metal ≈ 3.3 GB device — feasible, unran.

Not this lane: the Bonsai-2 vs 2.5 ternary pair (rides the SEPARATE ternary capture hook; 1269 did not close it, neither does this).

## Gates (carried verbatim from 1269 — pre-registered)

- G1 determinism ×2 on real stores, byte-identical artifacts (the 1269 first-cell standard: rotated+self all-zero ×2 byte-identical).
- Rotated-copy ≈ 0 on the qwen3.8 body (within the v2 payload's per-row k disclosure; quote the k column, never pool blind — the 1268 v2 law).
- The pair/foreign deltas quoted against the v2 receipt's baseline table; a pair read indistinguishable from the foreign band is a FALSE-PASS — the quant drift must sit strictly inside the same-family band or the cell records a retention finding.
- PROVENANCE line beside every number (`scripts/bench_preflight.sh` posture); rig cells carry `--est` + the box-state disclosure.

## Route

Unowned. The capture lane is live: `i1269_census_capture` (riir-infer-gpu, feature `alignment_census_gpu`) + core `alignment_census` (the rotate/census/ALGC1 home, hoisted at `a9b08407`, fixture battery 9/9). A quiet amo Metal window runs Cell 2's Q4-pair directly; a rig job routes the 4090 arm. Sibling materials: unsloth/Qwen3.8-27B-GGUF variants (pin sha256 at claim); the z-lab DFlash2 GGUF is the DRAFT head (arch `dflash`), NOT a base — never captured as one.

Provenance: riir-infer Issue 1269 (closed 2026-12-03, `a9b08407`/`7ec54b64`) → this issue; riir-infer Issue 1268 (the instrument) is the sibling lane — coordinate, never edit. Session: zed-6a046dca@amo, epoch 1796281735

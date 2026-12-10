# Issue 1320: unembedding-cache serving arm — the per-read rank-one unembedding cache (In-Context Weights E1)

**Status:** Open — unclaimed. Distilled from katgpt-rs Research 707 (source: "In-Context Weights", dangxingyu.github.io/in-context-weights/, 2026-12-08, blog-only). Proof path lives in this file; no GOAT talk before the cell runs.
**Claimed:** zed-d391acc3@m3, 1796918614, expires 2026-12-12T16:03:00+00:00

**The rule (training-free):** per READ token, append one cache entry `(key = last-layer hidden state − mean-state, value = next token)`; at each prediction, one gated mix of the nearest-key cached tokens added to the logits; below the match threshold the gate falls to a NUL arm and the prediction is **byte-identical to the incumbent** (typed abstain, never a guess). Framing: a rank-one LoRA-on-the-unembedding applied per read through an append-only cache — no backward pass, no weight mutation, decline-by-default.

**Class provenance (published — novelty is the paper's deltas, not the class):** continuous cache (Grave et al., arXiv:1612.04426 — store past hidden states as keys → retrieve next word → convex combination), kNN-LM (arXiv:1911.00172), dynamic evaluation (arXiv:1709.07432). The paper's deltas: key CENTERING (state − mean; load-bearing because matching is inner-product-based), gated abstain (NUL), **composition with retrieval** (paper: rule+retrieval 1.144 < direct-read-last-32k 1.164 < rule-alone 1.243 on 64k-token material), and **keys-only storage** (values derivable from the retained doc stream: position i's value is token i+1 — memory = keys + text).

**Workspace deltas (sweep, Research 707 §5):** zero serving-cache presence in reflex/rethink/instinct/refine; reflex `Lz4FlexDrafter` is the FIXED-boot-corpus compression cousin (engine.rs:15 "corpus-is-the-model"); the per-read append axis and the logit-mix axis are both absent.

## Tasks

- [ ] **T1 — harness cell (0 serving-path cost).** Offline bin (the `si_zero_shot_ppl` posture or a sibling): frozen 32k/64k-token doc + code reads over a league checkpoint (Qwen3.8 or Bonsai-class GGUF), last-layer states captured at prefill; implement the rule + the THREE floor implementations (kNN-LM, continuous-cache, dynamic-eval) on the SAME frozen read. **Falsifiers (all must run):**
  - **F1 beyond-window gain** — paired ΔNLL vs baseline with LB95 > 0 attributable to cache entries OUTSIDE the attention window (the unambiguous memory proof);
  - **F2 shuffled-value control** — permute values among cached keys, gain must vanish (key→token binding, not "any cache helps");
  - **F3 random-key control** — no gain;
  - **F4 echo gate** — report the fraction of mixed tokens that are copies of in-window tokens; the beyond-window contribution must carry the gain (grammar-not-answers doctrine).
  - **Floor law:** the arm is judged against OUR kNN-LM + continuous-cache + dynamic-eval implementations on the same read — never against "the rule as described". **Composition leg:** cache-alone + retrieval-alone + composed, composed < both alone (paper target shape: 1.144 < 1.164).
- [ ] **T2 — feature-gated serving arm** `unembed_cache` (opt-in; off = byte-identical by construction — the arm gates arithmetic, never a weight path): append hook at last-layer state read + gated mix head at prediction. **Gates:**
  - **G1** cache-off byte-identity on a fixed decode walk;
  - **G2** added decode-step latency ≤ **5%** (PRE-REGISTERED kill bar — the scan is a bandwidth-bound N×d gemv per prediction; ~8 KB/token f16 keys at d=4096 → a 64k-token doc ≈ 512 MiB; measure on a quiet rig with `scripts/bench_preflight.sh` PROVENANCE quoted; if the bar kills it at scale, the arm dies honestly or retreats to the offline/lane posture);
  - **G3** no-cache traffic unchanged (NUL-by-construction);
  - **G4** per-doc memory disclosed + byte cap/LRU; retention disclosure (cached keys are derived model states of read content — serving lanes must disclose).
  - **Gate shape (house law):** the match/no-match gate (the NUL abstain) is a **SIGMOID of the key-match score** with a typed threshold — never a softmax across the mix. The comparison-floor implementations may keep their own softmax-over-distances (that is kNN-LM's published form); OUR arm never does.
  - **Determinism (Issue-940 law):** top-k tie rule = first-index; sequential mix fold pinned; no platform-lane SIMD fold on the sync-crossing reduction.
- [ ] **T3 — optional cost arms (only if T1/T2 pass):** deterministic seeded random-projection of keys (lossy — per-family retention gate, disclosed); single-active-doc cache (the common serving case).
- [ ] **T4 — optional sub-arms from the same identity (only if T1 passes, separate verdicts, never pooled with the main arm):** (a) the **one-position surgical edit** — a single appended `(k,v)` entry (or a single rank-one GDN state delta) moving a targeted probe's next-token distribution; judged on target flip-rate vs collateral flips against a random-position control (the paper's one-forward-pass ≈ 20-optimization-steps ordering law, 90.9% vs 91.2%, is the prior that justifies trying the single write first); (b) the **rank-reduced cache** — cluster read-states, store centroid keys + pooled values; judged on gain retained at k/N memory vs the full cache on the same frozen read.

**Costs (projections — measure before quoting):** append = one f16 key write (values free via the stream); scan = one N×d gemv per prediction, ~3–10 ms CPU / ~0.5–1 ms GPU-class at N=64k; contexts with no attached cache cost zero.

**Discipline:** paper numbers (1.410→1.243 etc.) are pre-registered TARGETS to reproduce or miss, never a bar we inherit; a miss demotes the arm in the same commit that records it.

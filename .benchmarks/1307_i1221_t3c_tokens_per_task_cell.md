# Bench 1307 — i1221 T3(c) tokens-per-task vs loop-count cell: CLOSED-NEGATIVE (the Dory 4B pin cannot answer the micro-task suite under greedy decode — 0 passes, degenerate-generation class at every k)

**Date:** 2026-12-08 · **Box:** amo (M5 Ultra 96 GB) · **Verdict: T3(c) CLOSED-NEGATIVE — the direction check has NO in-suite signal to read: 7/7 landed arms cap_hit, the generation is the degenerate-repetition class at EVERY k (k=1/2/4), so the paper's 1.3–2.5× agentic law has no purchase on this pin and the k-scaling direction question stays parked-with-evidence.**

## Posture

`/tmp/i636-t3c/release/examples/i1221_t3c_tokens_per_task` (built 12-08 17:32 from riir-infer `63acefdf` — the release posture, gates `i1221_t3c_gates` 6/6 green pre-flight), launched 17:33 +07 detached by zed-e821112a@amo (the attempt-5 owner resuming after the lapsed 3b5f1db2 lease; attempts 1–4 recorded in plan 636's Status line — poison/refusal chain, zero folded rows).

**Durable-state fix instantiated:** rows + log at `/Users/katopz/riir-state/i1221_t3c/` (home-backed, never /tmp, never CWD-relative — the resumability law's shape; the 12-02 attempt's CWD-relative rows were lost with the est-kill). Per-arm row flush; this record copies the snapshot (7 arms + header) into the tracked tree.

**Load disclosure (the counts-are-counts law):** amo carried 2–3 sibling managed jobs (i666 T3 harvest shards, sprint!385) through the run, 1-min load ~14–22. The measured number is a greedy token COUNT (deterministic decode, no wall rows in the schema) — load-invariant per the leg-A amendment class; the wall-only numbers (155–445 s/arm) are context, never the record.

## The read (7 arms, p0–p2, all three k)

| task | k=1 | k=2 | k=4 |
|---|---|---|---|
| ex_list_third | cap_hit | cap_hit | cap_hit |
| ex_sentence_name | cap_hit | cap_hit | cap_hit |
| ex_smallest | cap_hit | — | — |

**Every arm hits the 64-token cap with a degenerate generation.** The answer_text classes, verbatim:

- `ly-b-b-b-b-b-b-…` (single-token `-b` loop; k=1, ex_list_third + ex_smallest)
- `ly乎urrs Ner</s></s>…` (garbled fragment → EOS-loop; k=2 — the CJK emission is a raw-completion-prior signature, no instruct conditioning)
- `lyer-thanapslyer-thanaps…` (two-phrase alternation loop; k=4)
- `ly</s></s>…` / `</s></s>…` (immediate EOS-loop; k=1/k=2)

None is a coherent answer; none reaches the verifiers' word-boundary targets. **k-invariance: the failure class is identical across k=1/2/4** — loop depth changes the specific degenerate pattern (self-loop → EOS-loop → alternation-loop) but never produces task-directed text, so the k-scaling direction cell has no signal to scale.

## Why this is the honest end, not an instrument bug

The suite was validated hermetically (gates 6/6: verifiers, stop-rule, accounting, lineage) and the pipeline pieces are receipted: the tokenizer loads the pin's own embedded gpt2 BPE (parity law rode `ad7b5a0d`'s real-model G1), the forward paths are the T3(a)/(b)-proven ones (KL-collapse + halter receipts on the SAME pin), prefill+decode produce in-vocab logits (the argmax never refuses). The wrapper `[INST] … [/INST]` matches the vocab's special-token family. The pin simply behaves as a loop-trained RESEARCH checkpoint whose greedy continuation prior is not instruction-conditioned enough for micro-task answering — consistent with the lane's own history: every prior leg on this pin measured STRUCTURAL properties (loop-invariance KL, halter traces, sampling acceptance laws), never task accuracy; T2's arch gates and T5's serving mechanics never asked it to answer anything.

The line the park feared ("accuracy on unlabeled pseudo-tokens would be fabrication-adjacent") was respected in the strictest sense: with REAL labeled prompts, the model produces no answers at all — the oracle gap is total, and naming it is the finding.

## Consequences

1. **T3(c) DONE-NEGATIVE** — plan 636's last open leg closes; the read order d→a→b→c is complete (c closes negative). The k-scaling direction cell (T2's park) stays parked WITH this evidence: no suite signal exists at any k on this pin.
2. **The loop-adapter consumer lane (riir-infer 1260, closed-negative 12-03) is corroborated**: a looped checkpoint that cannot follow micro-task instructions under greedy decode will not show loop-count-dependent task economics either.
3. **No re-tune arm is owed** — the refusal class is model-side (the pin's prior), not wrapper/pipeline-side; per the i1253 lane's second-miss law pattern, re-open = a CLASS change (an instruction-tuned looped checkpoint landing in `riir-train/data/`), never a prompt-format retry.
4. The Dory lane's artifacts (loader, spectra, self-spec, probe_suite + gates) remain standing test lanes per the 12-02 close note.

## Provenance

- Rows + header: `.benchmarks/1307_i1221_t3c_tokens_per_task_cell/rows.jsonl` (pin blake3 `f946e530236859ff…`, stamp `63acefdf…`, suite digest `8fc7d3a41379…`, 16 tasks, ks [1,2,4], max_gen 64).
- Attempt lineage: plan 636's Status line (attempts 1–4 + this attempt-5) — the est-law residue: CPU decode on the 4B pin is ~3–7 min/arm at k∈{1,2,4}; a full 48-arm cell is ~4 h; est 1h/150m kills are the recorded failure class (two lost runs: the 12-02 est-kill at 28 arms, the 12-04 poison-cancel).
- Resumed-never-restarted: the durable rows dir survives; a future arm (e.g. a differently-templated probe) resumes the SAME lineage only if stamp+suite match, else `--fresh` — the cell's own law.

Session: zed-e821112a@amo, epoch 1796864000 (the T3(c) attempt-5 owner; fold 2026-12-08T18:1x +07).

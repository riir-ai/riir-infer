# Issue 1319 — i1243_dense_golden_census save row emits malformed JSON (two transposed quote/comma pairs in the cq3-provenance header)

**Status:** open — filed 2026-12-10T11:2xZ by zed-ecd80ee3@m3 out of the i1243 deciding read (the read hit it; read-side repair shipped, bin fix owned by the census-instrument lane).

**Lease closed:** zed-ecd80ee3@m3, 1797115800, was expires 2026-12-10T18:00:00Z — FILE-ONLY claim discharged at filing (the report + evidence + the read-side repair shipped same hour); the bin fix rides the claim below.

**Lease closed:** zed-507fbcbf@amo, 1796903686, was expires 2026-12-11T02:00:00Z — expired unclaimed (mid-fix at 22:30Z, no landing by expiry; coordination mail 01a26232 unanswered), superseded by the claim below.

**Claimed:** zed-cf75097f@m3, 1796954544, expires 2026-12-11T06:02:24Z

(The second claim is the BIN FIX — the census-instrument lane per this file's routing; the 1300 holder's continuation session on amo. The first claim above stays FILE-ONLY, untouched.)

## The defect

`crates/riir-infer-gpu/src/bin/i1243_dense_golden_census.rs` save-row construction (the Issue-1186-T3-prep-(c) provenance block, ~L452-472) emits **malformed JSON** whenever `--save` is used. Two transpositions:

1. The `corpus` value's closing quote comes AFTER the comma — the fragment pushed next starts `,\"cq3_artifact\"` (comma-then-quote instead of quote-then-comma), so the emitted header reads `...i1188_corpus.txt,"cq3_artifact":"",...` with the corpus string unterminated at the parser level.
2. The `cq3_families` value gains a stray quote before the `,` — emitted `:""","stride":` (three quotes) where `:"","stride":` is meant.

Observed verbatim (both v3 pair-cell artifacts, bmo `~/riir-bench/i1243_t1_dense/{qda_q6,qda_q4}_stride1.json`, 2026-12-10):

```
...i1188_corpus.txt,"cq3_artifact":"","cq3_families":""","stride":1,"chunk":512,"scored":2048,...
```

`json.loads` refuses at the corpus boundary (`Expecting ',' delimiter`). **The rows payload is perfectly formed** (verified: both files parse clean after the two-character-class header repair; tails end `...}]}` correctly), and nothing in-job parses JSON — the v2 scored-count guard greps `"label":"..."` + `"scored":2048,` as BYTES, so the v3 job ran green end-to-end. Every downstream JSON consumer breaks: the i1243 deciding-read harness, any future paired-diff tooling, the 1300 close-out receipt reads.

## Evidence

- Both fresh artifacts malformed identically (pulled to m3 `../riir-infer/.raw/i1243_read/`, digests `3b90ff74842223f1` / `eb93c04d84222390` — the digest FIELDS are fine, only the header byte structure is off).
- The frozen incumbent artifact (older bin, pre-1186-prep schema) is well-formed — the defect arrived WITH the cq3-provenance block.
- Read-side repair shipped in the deciding-read harness (`.raw/i1243_read/i1243_deciding_read.py` `SAVE_ROW_REPAIRS`): two exact-string fixes, typed loud, refuse on any residual parse error.

The fix (one-line class, census-instrument lane's call): transpose the two pairs in the format strings — `,"cq3_artifact"` → `","cq3_artifact"` (quote-then-comma closes corpus BEFORE the delimiter), and drop the stray `"` at the families fragment's tail (the next fragment's own leading `","stride"` already supplies delimiter + quote). Then: one golden fixture assert (json.loads on a written save row — the instrument currently has NO parse-level test, which is why two transpositions shipped silently behind byte-greps), all prior-art artifacts stay as-is (read-side repair covers them; never rewrite history artifacts).

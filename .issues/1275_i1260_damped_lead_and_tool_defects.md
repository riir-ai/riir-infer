# Issue 1275 — looped-adapter lane follow-up: the damped-control lead + the two tool defects (re-open lane for i1260)

**Status:** OPEN 2026-12-03 — filed from i1260's closure (T2.3 cell analyzed, CLOSED-NEGATIVE for the trained adapter; the file's HISTORY row is the record). The cell's honest residue: the MODELLESS damped control beat stock on time-to-answer at ceiling quality, and two tool defects voided/bloated parts of the cell. This issue owns the re-open.
**Lease closed:** zed-fca0ecf0@amo, 1796299200, expired 2026-12-04T11:30Z (lapsed unworked; the 925th-pass re-stamp-or-fold mail unanswered)
**Claimed:** zed-8c75d475@amo, 1796743884, expires 2026-12-09T17:30:00Z
(scope: T1(a) harness half verified LANDED upstream `b4f0205d` + T1(b) scorer half LANDED `4d1a173b` — this lease executes the T1(b) evidence half on the stored bmo rows: run the --reextract verifier, record the verdict-class delta, close T1; then T2 posture assessment (matched-load exclusive slot; box posture first).
**Repos:** [infer] [train]

## What the closed cell measured (the evidence base)

- Quest quality: 28/28 correct on ALL five arms (a/b2/c2/b3/c3) — corpus ceiling; NI untestable at ceiling.
- Time gate: adapter (c2/c3) FAIL-time — the pre-registered "token-neutral looped run is a refutation" falsifier FIRED (gen_med 466→454/442 = −3–5% tokens vs tok/s 6.50→4.93/3.90 = −24–40%).
- The damped control (b2): gen_med 251 = −46% tokens vs stock at 28/28 quality; tok/s 4.61 (−29% per token) — the token cut DOMINATED: first-run wall med 53.8 s vs stock 68.9 s (−22%). The adapter's advantage over the control on quality: none measurable; on wall: none (c2 med 92.9 s ≫ b2).
- ⚠ Wall caveat: arms rode different load windows (per-row PROVENANCE med: a 42.0 / b2 14.0 / c2 2.8 / b3 1.4 / c3 1.5 on 30 cores) — the tok/s per-row read is the load-normalized axis; the b2-beats-stock WALL claim needs a matched-load re-cell before any promotion talk.

## Tasks

- [x] **T1 — tool repairs (preconditions, same repo where they live): (a) `qwen38_looped_t2.rs` resume dedup — `done` must be built from (arm, id) UNIQUELY (the set already dedups, but the bmo runs appended 6–7× because the pre-resume rows predated the set construction or multi-process appends raced; reproduce, fix, gate: a resumed run adds zero rows for done items); (b) the clippy extractor fence-premise — `last_fenced` requires ` ``` ` but the model emits bare code after `</think>` (399/400 void FAILs); fix = try fenced-then-bare (the tail IS the answer when it parses as Rust), re-run the verifier on the EXISTING bmo rows (no re-generation needed — the texts are stored) and record whether the clippy arm changes the verdict class.** DONE — two halves: (a)+(b) harness/scorer code LANDED upstream 2026-12-05 (`b4f0205d` riir-infer + `4d1a173b` riir-train — the PINS v1→v2 bump, the fenced-then-bare extractor, the mirror spec-match fixtures, the `--reextract` lane); **the evidence half EXECUTED 2026-12-08T15:5xZ (zed-8c75d475@amo, lease `1e9179fa`) on the stored bmo rows** (`~/uzu27b/runs/i1260_t2/rows.jsonl` 1000 rows, 400 clippy, pulled over the bridge to `amo:~/uzu27b/runs/i1260_t2/`): **v1 score file (recreated on amo): pass 1 / fail 399 — the fence premise's void exactly as filed (399/400). v2 --reextract: pass 375 / fail 25 / unscoreable 0. Verdict-class delta joined by (arm,id): 374 fail→pass (all recovered=true), 25 fail→fail (recovered=true — real code extracted, the compile/lint gate holds it), 1 pass→pass (the one v1-fenced row, recovered=false), 0 no-v1-score. The 25 residuals are EXACTLY the 5 `needless_borrow` ids × 5 arms — same 5 ids fail in every arm (no arm signal in the residual), genuinely wrong completions (bare `fn use(x: &u8) { show(x) }` class), not extractor artifacts. Per-arm v2 pass 75/80 on ALL five arms — the c2/c3 adapter arms' +N-tokens/slower failure signature in the closed cell is UNCHANGED (quality was ceiling 28/28 on quest rows; the clippy arm's pass rate is now measurable and arm-uniform). The extraction fix did NOT change the verdict CLASS of the cell's conclusion (quality ceiling), but it converts the clippy arm from an unmeasurable void (1 measurable row) to a measurable uniform 75/80.**
- [ ] T2 — the damped-control proper cell: the (b)-focused gate on a HARDER quest corpus (questbench's first-120 held only 28 unique ids — the corpus pin must dedupe ids or take a deduped slice) + a matched-load window (exclusive slot, per-row PROVENANCE floor pinned), pre-registered: (b) vs (a) paired NI at δ + wall UB95 < 0. GOAT shape; promotion talk only on a pass.
- [ ] T3 — verdict + disposition: GOAT-gated promotion of `new_damped` (the lane's own sanctioned modelless arm, `RIIR_LOOP_ROWS`-adjacent env posture) or honest demotion; verdict in `.benchmarks/` with box state.

## Why

The trained looped adapter failed its own pre-registered gate (token-neutrality refutation, quality ceiling-untestable). The training-free damped control showed a −46%-token effect the cell was never designed to gate. The modelless-first mandate (riir-ai AGENTS.md) says that observation is the lane's live lead — it gets its own gate, not a free ride on the adapter's failed cell.

## Constraints

- SMELT guard unchanged: the damped control is the sanctioned training-free shape (T2.1's `new_damped`, already landed `e5a69c2c`) — never bare looping.
- The adapter arm (c) stays CLOSED-NEGATIVE; no re-run of (c) unless the damped lead independently re-opens the lane (its win would need explaining by the loop mechanism, which is the adapter's thesis).
- Load law: every future wall claim from this lane quotes per-row PROVENANCE and runs matched-load (exclusive slot); tok/s is the normalized axis, wall the claim axis.

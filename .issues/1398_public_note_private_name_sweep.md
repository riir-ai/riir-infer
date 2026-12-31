# Issue 1398: public-note private-name sweep — riir-infer research notes naming the private decision-engine repo's file surfaces

**Status:** open. Found by the round-1 verdict reviewer of Research 077 (session `dcbf9859`, 2026-12-31): THIS session's note carried the private repo's ESC-plane file names in its fusion map and was fixed pre-commit (077 now says "private decision-engine surface"); the reviewer counts **~10 already-COMMITTED research notes in this public repo** (11 under a wider pattern) that name the private decision-engine repo's internal file surfaces. The boundary of that repo (riir-rethink) is private-forever — its internal file names do not belong in a public repo's notes, even as grep evidence. **This issue deliberately does not spell out the patterns**: committing them here would leak surfaces that no committed file names today. The pattern list is held in the private repo — the claimant derives it from a private checkout (or the riir-rethink BOUNDARY's own-surface inventory), never from this file.
**Claimed:** katgpt-rs-15@amo, 1798736717, expires 2027-01-02T16:55:17Z

- [ ] T0 — Sweep `.research/` (the reviewer's count is confined there) with the private-held pattern list; classify each hit: committed-note edit vs already-recorded lineage (a historical quote may stay if the note predates the carve and says so).
- [ ] T1 — Edit: replace private file names with class labels ("the private decision-engine surface (ESC plane)"); keep repo-qualified issue/bench citations (identifiers and numbers are fine — the boundary names files, not identifiers).
- [ ] T2 — Repin anything that cites an edited line; re-run the citation/numbering sweeps if a bench cites an edited note.
- [ ] T3 — History row.

**Deliberately out of scope:** renaming anything in the private repo; editing katgpt-rs (its public `.research/` may carry hits too — flag any found as a routed finding to that repo's own sweep, never edited from here).

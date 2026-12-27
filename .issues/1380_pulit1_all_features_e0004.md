# Issue 1380 - `GgmlType::PuliT1` breaks `--all-features` (E0004 non-exhaustive matches): the audit-spec match in `quant/desc_len.rs` and the gguf/dory dispatches never grew the type-43 arm

**Status:** FIXED 2026-12-27 optimization@amo (commit `333716aa`, lease 1798390939). Correction of record: at HEAD the E0004 was ONE non-exhaustive match (`desc_len.rs:212` AuditSpec::of) — the `gguf_loader.rs:54` and `dory/forward.rs:395` lines in the original report were the error's note-line (enum def site) and an unrelated unused-variable warning, not separate matches (the issue's own re-derive-at-fix-time note anticipated drift; `cargo check --all-features` at HEAD reproduces exactly one E0004, and after the arm it is green with zero errors). Fix: the AuditSpec row (29 B/128, alphabet 3, 24 side bits = 2 B gains + 1 B scale — constants imported from `puli_t1.rs`, never re-derived) + the `scan_tensor` type-43 arm (the PTQ1_0 trit-stream precedent, `puli_t1_element_trit+1` ∈ 0..2) + the G1 synthetic-PULI_T1 rANS roundtrip pin + the test_gate row compiling the never-default surfaces (desc_len,dory,muse_glimmer_inference,qwen4_moe,ternary_inference,weight_audit — no single feature list equals --all-features; grow-never-shrink note inline). Gate: full test_gate.py PASS 16 rows green, lib 524 passed, G1 7/7 (new puli_t1 roundtrip green), clippy clean on the touched surfaces. Issue file moves to close on the next sweep.

## The defect

`GgmlType::PuliT1 = 43` (the PULI_T1 codec, i1365 T3, `src/quant/puli_t1.rs`) exists in the enum (`src/gguf_loader.rs:89`) and HAS arms at its load sites (`gguf_loader.rs:985/1182`, `transformer/muse_glimmer.rs:1457`) - but three dispatch surfaces never grew the arm, so every `--all-features` compile fails E0004 (non-exhaustive match):

1. **`src/quant/desc_len.rs`** - `AuditSpec::of(ty: GgmlType)` (the match at ~line 212): 24 arms, Q2_0 through the QK-class types, **no `PuliT1`**. Verified by read at origin tip.
2. **`src/gguf_loader.rs`** - build-named site (their posture's line 54): a second GgmlType dispatch lacking the arm (the enum DECL is at :89; the failing match is elsewhere in the file - re-derive the exact match at fix time).
3. **`src/dory/forward.rs`** - build-named site (their posture's line 395; the file's `match b.kind` blocks are `DoryBlockKind` - the failing GgmlType match is elsewhere in the dory path; re-derive at fix time).

**Repro:** `cargo check --all-features` (any posture; default-posture CI never compiles these paths - the gap is invisible to every default-features lane, which is why it survived since the codec landed).

**Pre-existing proof:** riir-infer-1365@amo worktree-tested `2b561414` (pre-sweep parent): same E0004 - the sweep commit `f8a9d262` did not introduce it (incident record: the f8a9d262 provenance note on origin/develop).

## Fix shape (for the codec lane - the PULI_T1 byte math is theirs)

- `desc_len.rs`: one `GgmlType::PuliT1 =>` arm carrying the codec's audit spec (type name, block bytes = 29 B per 128 weights + the 2 B packed gains LUT + the 1 B u8 log scale per the i1365 T3 codec record - **the exact numbers come from `puli_t1.rs`'s own constants, never re-derived here**), OR a typed refusal arm if the audit spec has no meaning for the type (the fleet's refuse-not-fallback law) - the codec lane picks.
- `gguf_loader.rs` + `dory/forward.rs`: re-derive the exact non-exhaustive matches at fix time from `cargo check --all-features` output (line numbers drift), add the arm or the typed refuse.
- **Gate law:** whatever lands, the `--all-features` posture must join a lane that compiles it (the all-features gap is WHY this survived) - one `cargo check --all-features` row in `scripts/test_gate.sh` or the guard, so the class cannot re-form silently.

## Routing

The PULI_T1 codec lane (i1365 T3 / the muse_glimmer arm) owns the byte math; the dory surface is the Dory-loop lane's. Cross-lane fix - claim with a lease naming which half you carry, or coordinate.

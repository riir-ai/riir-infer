# Issue 1380 - `GgmlType::PuliT1` breaks `--all-features` (E0004 non-exhaustive matches): the audit-spec match in `quant/desc_len.rs` and the gguf/dory dispatches never grew the type-43 arm

**Status:** OPEN - defect record, filed 2026-12-27 (zed-4a372486@amo) from riir-infer-1365@amo's build verification of the i599-era sweep (`f8a9d262` incident); PRE-EXISTING - proven at the pre-sweep parent `2b561414` by their worktree test. Unclaimed.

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

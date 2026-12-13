//! The zero-dep fence (Issue 1330): this crate carries no dependencies
//! beyond std — the frozen ports are zero-dep by design and the runtime
//! keeps that law (wasm32-class portability stays open, unmeasured;
//! Proposal 067 §C.3). Reads this crate's own Cargo.toml and refuses any
//! `[dependencies]`/`[dev-dependencies]` table or `dep:` activation. A
//! future dep needs a BOUNDARY.md row in the same commit (and this test
//! rewritten to pin it).

#[test]
fn cargo_manifest_declares_no_dependencies() {
    let manifest = include_str!("../Cargo.toml");
    for line in manifest.lines() {
        let trimmed = line.trim();
        assert!(
            !trimmed.starts_with("[dependencies]"),
            "zero-dep fence: a [dependencies] table appeared — the BOUNDARY row + fence rewrite must land in the same commit"
        );
        assert!(
            !trimmed.starts_with("[dev-dependencies]"),
            "zero-dep fence: a [dev-dependencies] table appeared — the BOUNDARY row + fence rewrite must land in the same commit"
        );
        assert!(
            !trimmed.contains("dep:"),
            "zero-dep fence: a `dep:` feature activation appeared — the BOUNDARY row + fence rewrite must land in the same commit"
        );
    }
    // the declared-fence comment must stay (the manifest is the contract's text)
    assert!(
        manifest.contains("No [dependencies] table BY CONTRACT"),
        "zero-dep fence: the contract comment was removed from Cargo.toml"
    );
}

#[test]
fn no_target_specific_dependency_tables() {
    let manifest = include_str!("../Cargo.toml");
    for line in manifest.lines() {
        let trimmed = line.trim();
        assert!(
            !trimmed.starts_with("[target."),
            "zero-dep fence: a target-scoped dependency table appeared — the BOUNDARY row + fence rewrite must land in the same commit"
        );
    }
}

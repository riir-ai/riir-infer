//! The weave8b lane's P1 gates (plan 645): the scaffold's typed refusals
//! + the digest-law arms + the pin-shape guards.
//!
//! The required-features row rides the same commit (the P30 law); unarmed
//! builds compile this file to nothing.

use riir_infer_core::weave8b::{
    CALIBRATION_SHA256, HEAD_SHA256, HF_COMMIT, SHARD_NAMES, SHARD_SHA256, Weave8b, Weave8bError,
    verify_sha256,
};

/// The scaffold's typed refusal: `new` refuses honest until P2's loader
/// lands — never a half-built forward.
#[test]
fn the_scaffold_refuses_until_the_loader_lands() {
    let err = Weave8b::new().unwrap_err();
    assert!(matches!(err, Weave8bError::MissingArtifact { .. }));
    assert!(err.to_string().contains("P2 loader"));
}

/// The digest law's refusal shape exercised on a temp file (no model
/// bytes in the repo — the third-party-art law).
#[test]
fn a_digest_mismatch_refuses_loud() {
    let dir = std::env::temp_dir().join(format!("weave8b_gate_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("probe.bin");
    std::fs::write(&f, b"not the pinned bytes").unwrap();
    let err = verify_sha256(&f, HEAD_SHA256).unwrap_err();
    match err {
        Weave8bError::DigestMismatch { file, expected } => {
            assert!(file.ends_with("probe.bin"));
            assert_eq!(expected, HEAD_SHA256);
        }
        other => panic!("wrong variant: {other:?}"),
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A missing file refuses MISSING-ARTIFACT, never a synthetic digest.
#[test]
fn a_missing_file_refuses_missing_artifact() {
    let f = std::env::temp_dir().join(format!("weave8b_absent_{}_none.bin", std::process::id()));
    let err = verify_sha256(&f, HEAD_SHA256).unwrap_err();
    assert!(matches!(err, Weave8bError::MissingArtifact { .. }));
}

/// The ACTUAL pinned small artifact — `signed_calibration.json` fetched
/// fresh from the pinned commit — verifies clean. Skipped loud when the
/// fetch fails (offline box / token roll — a deferral, never a green
/// zero); 227 B, no model bytes enter the repo.
#[test]
fn the_pinned_calibration_digest_verifies_clean() {
    let url = format!(
        "https://huggingface.co/eltokh7/weave-8b-v0.1/resolve/{HF_COMMIT}/signed_calibration.json"
    );
    let dir = std::env::temp_dir().join(format!("weave8b_gate_net_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("signed_calibration.json");
    let status = std::process::Command::new("curl")
        .args(["-sfL", &url, "-o"])
        .arg(&f)
        .status()
        .expect("curl present on the dev box");
    if !status.success() {
        std::fs::remove_dir_all(&dir).ok();
        eprintln!(
            "SKIP LOUD: the HF fetch failed (offline box / token roll) — deferral, never a pass"
        );
        return;
    }
    verify_sha256(&f, CALIBRATION_SHA256).expect("the pinned artifact must verify");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every pinned digest line is a 64-hex sha256 and every shard name is
/// the pinned spelling (a typo'd pin fails here, not at load time on a
/// 15 GB read).
#[test]
fn the_pins_are_sha256_hex_shapes() {
    for (name, pin) in SHARD_NAMES.iter().zip(SHARD_SHA256.iter()) {
        assert!(name.starts_with("backbone/model-0000"));
        assert!(name.ends_with(".safetensors"));
        assert_eq!(pin.len(), 64);
        assert!(pin.chars().all(|c| c.is_ascii_hexdigit()));
    }
    assert_eq!(HEAD_SHA256.len(), 64);
    assert!(HEAD_SHA256.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(CALIBRATION_SHA256.len(), 64);
    assert!(CALIBRATION_SHA256.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(HF_COMMIT, "9130527e");
}

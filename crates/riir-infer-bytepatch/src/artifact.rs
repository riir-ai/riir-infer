//! The checkpoint artifact intake contract (Issue 1330 / Proposal 067 PD8).
//!
//! A checkpoint crosses from the trainer (riir-train Issue 742 mints it) as
//! a BLAKE3-pinned FILE, never a dep: digest + exact size verified BEFORE
//! any parse, typed refusal on every mismatch, and the error is the caller's
//! to demote on (an absent artifact = the unarmed posture — the runtime
//! behaves byte-identically when the intake is never invoked; wiring the env
//! seam is the consumer's, per the env-switch law).
//!
//! The verification order is load-bearing: size first (cheap), digest second
//! (the parse-trust gate), format last (the typed refusal battery). A file
//! that fails ANY step is never constructed into a model.

use crate::blake3;
use crate::checkpoint::{MAGIC, load_omni, load_pixel};
use crate::omni::model::PixelModel;
use crate::omni::{Omni, OmniConfig};

/// Typed intake refusals. Every variant names what disagreed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArtifactError {
    /// Bytes shorter than the caller-pinned exact size.
    SizeMismatch { expected: u64, actual: u64 },
    /// BLAKE3 digest differs from the pinned hex.
    DigestMismatch {
        expected_hex: String,
        actual_hex: String,
    },
    /// Not a byte-patch checkpoint at all (the POMNI1 magic is absent).
    BadMagic,
    /// The magic is present but the kind/config does not fit the requested
    /// loader (omni vs pixel, a wrong config field).
    Format(String),
    /// The payload truncates mid-section.
    Truncated(String),
}

impl std::fmt::Display for ArtifactError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArtifactError::SizeMismatch { expected, actual } => {
                write!(
                    f,
                    "artifact size mismatch: expected {expected} bytes, got {actual}"
                )
            }
            ArtifactError::DigestMismatch {
                expected_hex,
                actual_hex,
            } => write!(
                f,
                "artifact digest mismatch: expected blake3:{expected_hex}, got blake3:{actual_hex}"
            ),
            ArtifactError::BadMagic => write!(f, "not a byte-patch checkpoint (bad magic)"),
            ArtifactError::Format(msg) => write!(f, "artifact format: {msg}"),
            ArtifactError::Truncated(msg) => write!(f, "artifact truncated: {msg}"),
        }
    }
}

impl std::error::Error for ArtifactError {}

/// Verify a checkpoint artifact against its pin (exact size + BLAKE3 hex)
/// BEFORE any parse. Returns the borrowed bytes on success.
pub fn verify_artifact<'a>(
    bytes: &'a [u8],
    expected_blake3_hex: &str,
    expected_len: u64,
) -> Result<&'a [u8], ArtifactError> {
    let actual_len = bytes.len() as u64;
    if actual_len != expected_len {
        return Err(ArtifactError::SizeMismatch {
            expected: expected_len,
            actual: actual_len,
        });
    }
    let actual_hex = blake3::hex(&blake3::hash(bytes));
    if actual_hex != expected_blake3_hex {
        return Err(ArtifactError::DigestMismatch {
            expected_hex: expected_blake3_hex.to_owned(),
            actual_hex,
        });
    }
    if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
        return Err(ArtifactError::BadMagic);
    }
    Ok(bytes)
}

/// Verify + load an Omni checkpoint artifact (the trainer's minting).
pub fn load_omni_artifact(
    bytes: &[u8],
    expected_blake3_hex: &str,
    expected_len: u64,
) -> Result<Omni, ArtifactError> {
    let verified = verify_artifact(bytes, expected_blake3_hex, expected_len)?;
    load_omni(verified).map_err(|e| {
        if e.contains("truncated") {
            ArtifactError::Truncated(e)
        } else {
            ArtifactError::Format(e)
        }
    })
}

/// Verify + load a pixel LM checkpoint artifact (the warm-start input).
pub fn load_pixel_artifact(
    bytes: &[u8],
    expected_blake3_hex: &str,
    expected_len: u64,
) -> Result<PixelModel, ArtifactError> {
    let verified = verify_artifact(bytes, expected_blake3_hex, expected_len)?;
    load_pixel(verified).map_err(|e| {
        if e.contains("truncated") {
            ArtifactError::Truncated(e)
        } else {
            ArtifactError::Format(e)
        }
    })
}

/// The config a caller may pin alongside the digest (the checkpoint's own
/// config is authoritative after load; this helper lets a consumer assert
/// the shape BEFORE running).
pub fn assert_omni_config(model: &Omni, expected: &OmniConfig) -> Result<(), ArtifactError> {
    if model.cfg != *expected {
        return Err(ArtifactError::Format(format!(
            "checkpoint config does not match the pinned config (got {:?})",
            model.cfg
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::save_omni;
    use crate::omni::init_omni;
    use crate::omni::{OmniConfig, OmniLayout};
    use crate::rng::Rng;

    fn demo_model() -> (Vec<u8>, OmniConfig) {
        let cfg = OmniConfig {
            hidden_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            intermediate_size: 64,
            num_encoder_layers: 1,
            max_source_patches: 32,
            max_position_embeddings: 8,
            image_size: 16,
            patch_size: 8,
            max_frames: 2,
            text_patch_pixels: 1,
            ..Default::default()
        };
        let l = OmniLayout::new(cfg.clone());
        let mut rng = Rng::new(11);
        let dec_p = crate::layout::init_params(&l.dec, &mut rng);
        let mut rng = Rng::new(7);
        let om = init_omni(&l, &mut rng);
        let model = crate::omni::Omni {
            cfg: cfg.clone(),
            layout: l,
            dec_p,
            om,
        };
        (save_omni(&model), cfg)
    }

    #[test]
    fn clean_intake_round_trips() {
        let (bytes, cfg) = demo_model();
        let digest = blake3::hex(&blake3::hash(&bytes));
        let model = load_omni_artifact(&bytes, &digest, bytes.len() as u64).unwrap();
        assert_omni_config(&model, &cfg).unwrap();
        // param identity spot checks (Omni carries no Debug/PartialEq by design)
        assert_eq!(model.dec_p.len(), model.layout.dec.total);
        assert_eq!(model.om.len(), model.layout.offs.total);
    }

    #[test]
    fn size_mismatch_refuses_before_digest() {
        let (bytes, _) = demo_model();
        let digest = blake3::hex(&blake3::hash(&bytes));
        let err = load_omni_artifact(&bytes[..bytes.len() - 1], &digest, bytes.len() as u64);
        match err {
            Err(ArtifactError::SizeMismatch { expected, actual }) => {
                assert_eq!(expected, bytes.len() as u64);
                assert_eq!(actual, (bytes.len() - 1) as u64);
            }
            Err(other) => panic!("expected size mismatch, got {other}"),
            Ok(_) => panic!("expected size mismatch, got a clean intake"),
        }
    }

    #[test]
    fn digest_mismatch_refuses_before_parse() {
        let (bytes, _) = demo_model();
        let err = load_omni_artifact(
            &bytes,
            "0000000000000000000000000000000000000000000000000000000000000000",
            bytes.len() as u64,
        );
        match err {
            Err(ArtifactError::DigestMismatch { actual_hex, .. }) => {
                assert_eq!(actual_hex, blake3::hex(&blake3::hash(&bytes)));
            }
            Err(other) => panic!("expected digest mismatch, got {other}"),
            Ok(_) => panic!("expected digest mismatch, got a clean intake"),
        }
    }

    #[test]
    fn corrupted_payload_refuses_on_digest_even_if_parseable() {
        let (mut bytes, _) = demo_model();
        let digest = blake3::hex(&blake3::hash(&bytes));
        let n = bytes.len();
        bytes[n - 4] ^= 0x01; // flip one weight bit
        // the SIZE still matches and the bytes may even parse — the DIGEST gate
        // refuses first
        match load_omni_artifact(&bytes, &digest, n as u64) {
            Err(ArtifactError::DigestMismatch {
                expected_hex,
                actual_hex,
            }) => {
                assert_eq!(expected_hex, digest);
                assert_eq!(actual_hex, blake3::hex(&blake3::hash(&bytes)));
            }
            Err(other) => panic!("expected digest mismatch, got {other}"),
            Ok(_) => panic!("expected digest mismatch, got a clean intake"),
        }
    }

    #[test]
    fn bad_magic_refuses_after_digest_ok() {
        let (mut bytes, _) = demo_model();
        bytes[0] = b'X';
        let digest = blake3::hex(&blake3::hash(&bytes));
        assert!(matches!(
            load_omni_artifact(&bytes, &digest, bytes.len() as u64),
            Err(ArtifactError::BadMagic)
        ));
    }
}

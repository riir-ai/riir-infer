//! The Weave-8B forward: the `eltokh7/weave-8b-v0.1` backbone + relational
//! head as a Rust transcription over the pinned safetensors.
//!
//! Contract of record: rethink plan 024 (the serving-posture
//! pre-registration; addendum A = the T0 census) + this repo's plan 645
//! (the implementation plan). Layer 1 laws this lane carries:
//!
//! - **Backbone**: vanilla Qwen3 dense (36 layers, hidden 4096, 32 Q / 8 KV
//!   heads × 128, SwiGLU 12288, rms eps 1e-6, rope theta 1e6, QK per-head
//!   RMSNorm), consumed ENCODER-ONLY — no `lm_head` ships; pooling is the
//!   designated last-token positions. Six per-layer delta families modify
//!   the cross-attention phase: `weave_ssmax_scale` (the scalable-softmax
//!   score multiplier `exp(1.5·tanh(scale·log_t_foreign/1.5))`),
//!   `weave_len_bias` (subtracted `·log_key_len`), `weave_cross_gate`
//!   (tanh-gated cross output), and the analytic null-key sink
//!   (`weave_null_key` [32,1,128] + `weave_null_bias`/`weave_null_cnt`).
//! - **Pair half**: pairformer (3 layers: axial row/col attention + three
//!   triangle-update paths each with witness gates + hint machinery) over
//!   d=128; intrinsic branch + evo FiLM feedback at the pinned layers
//!   (16/20); phrase cross-scorer; 9 relation heads; the f64 choo-siow
//!   link matcher (4 warm + 30 main iterations, residual REPORTED never
//!   silenced). Dtype law: backbone bf16→f32 at load, pair half f32,
//!   choo-siow f64 (addendum A.4 item 6).
//! - **Packing**: one sequence per block = shared header (segment 0) then
//!   item segments (1..n); positions run continuously; header text
//!   `"Instruct: {criterion}\nQuery: "` encoded `add_special_tokens=false`,
//!   truncated at 512; items at their lane cap; each item pools at its
//!   last token; hints are 4 classes (UNKNOWN=0, YES=1, NO=2, OPPOSE=3)
//!   obeying the mode's symmetry law; modes same=0/link=1/order=2/edge=3/
//!   signed_edge=4.
//! - **Calibration**: `signed_calibration.json`, bucket `n2` when n == 2
//!   else `graph`; `pl/pres_temp + pres_bias`, `sl/sign_temp + sign_bias`
//!   in f64, then `sigmoid(clamp(±30))` → `[support, against, none]`.
//!
//! License wall (plan 024 T4): the checkpoint is CC-BY-NC-4.0 —
//! measurement/research ONLY; never a product surface, never a commercial
//! distillation teacher. Digest law: every load streams sha256 over the
//! pinned shards + head file and refuses loud on any mismatch (the
//! external pins live in plan 024 addendum A.1; sha2 verifies the
//! EXTERNAL fact's own alphabet per BOUNDARY row 159, blake3 stays the
//! house digest for our artifacts).
//!
//! OFFLINE measurement lane, NATIVE-ONLY, opt-in `weave8b` — unarmed
//! builds compile this module to nothing; never a serving path.

/// Verify one file's sha256 against a pinned hex digest while streaming
/// The typed refusal surface. Every variant names what moved or what is
/// missing — never a fallback drawing (the "a fallback is refused" law).
#[derive(Debug)]
pub enum Weave8bError {
    /// A pinned digest mismatched at load — the C3 law: refuse loud,
    /// never read a wrong model.
    DigestMismatch { file: String, expected: String },
    /// The checkpoint dir was missing a pinned artifact by NAME.
    MissingArtifact { path: String },
    /// A safetensors row family the census does not map — refuse loud
    /// with a count (the P11 discipline: unknown names refuse, never
    /// silently drop).
    UnknownTensorRows { count: usize, sample: String },
    /// A config value the pinned contract does not cover (the lane pins
    /// THIS checkpoint's constants; drift refuses, never adapts).
    ConfigDrift {
        key: String,
        got: String,
        want: String,
    },
}

impl std::fmt::Display for Weave8bError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DigestMismatch { file, expected } => write!(
                f,
                "weave8b: digest mismatch on {file} (expected pin {expected})"
            ),
            Self::MissingArtifact { path } => {
                write!(f, "weave8b: missing pinned artifact {path}")
            }
            Self::UnknownTensorRows { count, sample } => write!(
                f,
                "weave8b: {count} tensor row(s) outside the census map, sample: {sample}"
            ),
            Self::ConfigDrift { key, got, want } => {
                write!(f, "weave8b: config drift at {key}: got {got}, pin {want}")
            }
        }
    }
}

impl std::error::Error for Weave8bError {}

/// The pinned checkpoint identity (plan 024 addendum A.1). The loader
/// verifies each artifact's sha256 against these during the read.
pub const HF_COMMIT: &str = "9130527e";

/// Pinned sha256 of `weave_head.safetensors` (== the HF LFS oid).
pub const HEAD_SHA256: &str = "d11545eaa2c84522e2da2714b434e213185fcffdad8936073cb505484f372481";
/// Pinned sha256 of `signed_calibration.json`.
pub const CALIBRATION_SHA256: &str =
    "70e2090fdbb3c2a73cf0a4ec39e5fab0c9d92a678ed04d12810480aba1e6e31d";
/// Pinned sha256 of the four backbone shards, in shard order (the HF LFS
/// oids at the pinned commit — the shard bytes' own identity).
pub const SHARD_SHA256: [&str; 4] = [
    "0bca7a64cc8cf9e86ada30568fbf973dbc0172ed5d20cdfa954dbeb056e323a5",
    "28607d875cd3041d9076eadf35d4c80ff83e4455c195fd3c7e5c887eaf23f58c",
    "31b80c1bbcc8e360ca28293dd87cb25f054d24ff71380124fb8f94266181a1f3",
    "f03a4ba3131e8e2f9b3a612dd909fd006940cf35ef5967020fc43fa4a510e78d",
];
/// The pinned backbone shard file names, in the same order as
/// [`SHARD_SHA256`].
pub const SHARD_NAMES: [&str; 4] = [
    "backbone/model-00001-of-00004.safetensors",
    "backbone/model-00002-of-00004.safetensors",
    "backbone/model-00003-of-00004.safetensors",
    "backbone/model-00004-of-00004.safetensors",
];

/// Verify one file's sha256 against a pinned hex digest while streaming
/// the bytes through (the load reads them anyway; the hash adds one
/// pass at sha2 throughput). Refuses [`Weave8bError::DigestMismatch`]
/// naming the file and the pin — the C3 law.
pub fn verify_sha256(path: &std::path::Path, pin: &str) -> Result<(), Weave8bError> {
    use sha2::Digest;
    let file = std::fs::File::open(path).map_err(|_| Weave8bError::MissingArtifact {
        path: path.display().to_string(),
    })?;
    let mut reader = std::io::BufReader::with_capacity(1 << 20, file);
    let mut hasher = sha2::Sha256::new();
    std::io::copy(&mut reader, &mut hasher).map_err(|_| Weave8bError::MissingArtifact {
        path: path.display().to_string(),
    })?;
    let got = format!("{:x}", hasher.finalize());
    if got != pin {
        return Err(Weave8bError::DigestMismatch {
            file: path.display().to_string(),
            expected: pin.to_string(),
        });
    }
    Ok(())
}

/// P1 scaffold seam: the typed refusal arm. The real constructor lands
/// with P2 (the loader); until then every construction refuses honest —
/// never a half-built forward.
#[allow(dead_code)]
#[derive(Debug)]
pub struct Weave8b;

#[allow(dead_code)]
impl Weave8b {
    /// Refuses until P2's loader lands (the honest-refusal law).
    pub fn new() -> Result<Self, Weave8bError> {
        Err(Weave8bError::MissingArtifact {
            path: "P2 loader not landed (plan 645)".to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trigger_vote_safetensors::StShardSet;

    /// The scaffold's typed refusal: `new` refuses honest with the P2
    /// pointer, never a half-built forward.
    #[test]
    fn the_scaffold_refuses_until_the_loader_lands() {
        let err = Weave8b::new().unwrap_err();
        assert!(matches!(err, Weave8bError::MissingArtifact { .. }));
        assert!(err.to_string().contains("P2 loader"));
    }

    /// The digest law's refusal shape: a mismatched stream refuses loud
    /// naming the file + the pin (exercised on a temp file — no model
    /// bytes in the repo, the third-party-art law).
    #[test]
    fn a_digest_mismatch_refuses_loud() {
        let dir = std::env::temp_dir().join(format!("weave8b_p1_{}", std::process::id()));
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

    /// The digest law's positive arm: the ACTUAL pinned small artifact —
    /// `signed_calibration.json` fetched fresh from the pinned commit —
    /// verifies clean. Skipped loud when the fetch fails (a deferral,
    /// never a green zero); 227 B, no model bytes enter the repo.
    #[test]
    fn the_pinned_calibration_digest_verifies_clean() {
        let url = format!(
            "https://huggingface.co/eltokh7/weave-8b-v0.1/resolve/{HF_COMMIT}/signed_calibration.json"
        );
        let dir = std::env::temp_dir().join(format!("weave8b_p1_net_{}", std::process::id()));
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

    /// Every pinned shard digest line is a 64-hex sha256 (shape guard on
    /// the pins themselves — a typo'd pin refuses at compile-time shape,
    /// not at load time on a 15 GB read).
    #[test]
    fn the_pins_are_sha256_hex_shapes() {
        for (name, pin) in SHARD_NAMES.iter().zip(SHARD_SHA256.iter()) {
            assert!(name.starts_with("backbone/model-0000"));
            assert_eq!(pin.len(), 64);
            assert!(pin.chars().all(|c| c.is_ascii_hexdigit()));
        }
        assert_eq!(HEAD_SHA256.len(), 64);
        assert_eq!(CALIBRATION_SHA256.len(), 64);
    }

    /// The `StFile`/`StShardSet` substrate compiles into this lane's
    /// surface (the consumption proof — the reader is consumed, never
    /// forked; the type is reachable from the weave8b module).
    #[test]
    fn the_safetensors_substrate_is_reachable() {
        let _consumer: Option<&crate::trigger_vote_safetensors::StFile> = None;
        let _shards: Option<&StShardSet> = None;
    }
}

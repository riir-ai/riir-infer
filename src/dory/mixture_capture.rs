//! Issue 1361 T1 Stage A - the final-loop-mixture capture core (the
//! mint lane's training-fuel writer; katgpt-rs Research 722).
//!
//! Walks a token stream through the Dory forward once per slice and
//! emits, per token position: the FINAL-SEAM state `u = N(s + x)`
//! (the mixture head's mount seam, `DoryForward::prefill_capture`),
//! the NEXT token (the training target), the branch-0 logit AT that
//! target, and the branch-0 logsumexp over the vocabulary - the four
//! quantities the mixture log-loss needs for branch 0 (branch 1 is
//! computed live in the mint's torch pass; full branch-0 distributions
//! are NOT dumped - the frozen read recomputes them, the firehose
//! stays bounded). Report-only, offline, deterministic: sequential f64
//! folds (ascending index - the Issue-940 law), BLAKE3 digest per
//! artifact row, and the manifest CARRIES THE PINNED LOOP COUNT k the
//! capture ran at (seam states are k-dependent; the checkpoint's
//! `num_loops` default is the provisional pin - if the serving posture
//! shifts, the capture re-runs).

use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::Serialize;

use super::DoryWeights;
use super::forward::{DoryForward, DoryForwardError, DoryKvCache};

/// Artifact format version (bump on any payload/manifest change; a
/// reader refuses a foreign version loud).
pub const CAPTURE_FORMAT_VERSION: u32 = 1;

/// One slice's captured payload row (the JSONL line; the on-disk
/// `.bin` layout is documented on `write_slice_payload`).
#[derive(Debug, Clone, Serialize)]
pub struct SliceRow {
    /// Slice ordinal (0-based, corpus order).
    pub slice: usize,
    /// Token offset of this slice's first token in the stream.
    pub token_offset: usize,
    /// Tokens consumed by the slice (the forward window length).
    pub tokens_in_slice: usize,
    /// Emitted positions = tokens_in_slice - 1 (the last position has
    /// no in-slice next token).
    pub positions: usize,
    /// The pinned loop count this capture ran at (the manifest law).
    pub k_pin: usize,
    /// BLAKE3 digest (hex) of the slice's `.bin` payload.
    pub payload_blake3: String,
    /// Mean seam-state RMS over the slice's emitted positions (the
    /// rho-init's measured-seam input; f64 text).
    pub seam_rms_mean: f64,
    /// Max seam-state RMS (outlier witness).
    pub seam_rms_max: f64,
    /// Mean branch-0 logsumexp (the loss's normalization axis).
    pub lse_mean: f64,
}

/// The capture manifest: the identity + geometry + digest ledger the
/// mint reads before trusting any slice payload.
#[derive(Debug, Clone, Serialize)]
pub struct CaptureManifest {
    pub format_version: u32,
    /// The PINNED loop count (the filer's law: the manifest carries it;
    /// seam states are k-dependent).
    pub k_pin: usize,
    /// Served-bytes identity: the GGUF's byte length + BLAKE3 digest
    /// (the bind - the mount refuses on mismatch).
    pub gguf_len: u64,
    pub gguf_blake3: String,
    pub vocab_size: usize,
    pub n_embd: usize,
    /// The token stream's length + packed-LE BLAKE3 digest.
    pub stream_len: usize,
    pub stream_blake3: String,
    pub slice_len: usize,
    pub slices: Vec<SliceRow>,
    /// Corpus text bytes digest (the token stream's provenance).
    pub corpus_bytes_blake3: String,
}

/// The capture walk's typed failures: the forward's own refusals plus
/// the filesystem leg (mapped to a string payload - the row digests
/// name the exact slice).
#[derive(Debug)]
pub enum CaptureError {
    Forward(DoryForwardError),
    Io(String),
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forward(e) => write!(f, "forward: {e}"),
            Self::Io(e) => write!(f, "io: {e}"),
        }
    }
}

/// Hash a byte slice to hex.
fn blake3_hex(bytes: &[u8]) -> String {
    blake3::Hasher::new()
        .update(bytes)
        .finalize()
        .to_hex()
        .to_string()
}

/// Branch-0 per-token scalars: the target's logit and the vocabulary
/// logsumexp (single ascending-index online fold, f64 - the Issue-940
/// law; deterministic across platforms).
pub fn target_logit_and_lse(logits_row: &[f32], target: u32) -> (f32, f64) {
    let target = target as usize;
    assert!(target < logits_row.len(), "target out of vocab");
    let mut m: f64 = f64::NEG_INFINITY;
    let mut acc: f64 = 0.0;
    let mut have_m = false;
    for &l in logits_row.iter() {
        let l = l as f64;
        if !have_m {
            m = l;
            acc = 1.0;
            have_m = true;
        } else if l > m {
            acc = acc * (m - l).exp() + 1.0;
            m = l;
        } else {
            acc += (l - m).exp();
        }
    }
    let lse = m + acc.ln();
    (logits_row[target], lse)
}

/// One slice's capture: run the forward once and assemble the payload.
/// Payload layout (`slice_NNNNNN.bin`): `[u32; 2]` header (format
/// version, k_pin, LE) + `t*n_embd` f32 LE seam rows + `(t-1)` pairs
/// of `[u32 target][f32 logit_at_target]` LE (the last position is
/// DROPPED - it has no in-slice next token). The logsumexp lives in
/// the row (f64 text), the loss reads it from there.
pub fn capture_slice(
    fwd: &DoryForward<'_>,
    weights: &DoryWeights,
    k_pin: usize,
    slice: usize,
    token_offset: usize,
    tokens: &[u32],
) -> Result<(SliceRow, Vec<u8>), DoryForwardError> {
    let t = tokens.len();
    let mut cache = DoryKvCache::new(weights, k_pin);
    let mut snaps: Vec<Vec<f32>> = Vec::new();
    let mut seam: Vec<f32> = Vec::new();
    let logits = super::spectra::run_lens_seam(fwd, tokens, &mut cache, &mut snaps, &mut seam)?;
    debug_assert_eq!(snaps.len(), k_pin);
    let n_embd = seam.len() / t;
    let positions = t - 1;

    let mut payload = Vec::with_capacity(8 + seam.len() * 4 + positions * 8);
    payload.extend_from_slice(&CAPTURE_FORMAT_VERSION.to_le_bytes());
    payload.extend_from_slice(&(k_pin as u32).to_le_bytes());
    for v in &seam {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let mut rms_sum: f64 = 0.0;
    let mut rms_max: f64 = 0.0;
    let mut lse_sum: f64 = 0.0;
    for p in 0..positions {
        let target = tokens[p + 1];
        let (logit_target, lse) = target_logit_and_lse(&logits[p], target);
        payload.extend_from_slice(&target.to_le_bytes());
        payload.extend_from_slice(&logit_target.to_le_bytes());
        lse_sum += lse;
        let row_u = &seam[p * n_embd..(p + 1) * n_embd];
        let ss: f64 = row_u.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let rms = ss.sqrt();
        rms_sum += rms;
        if rms > rms_max {
            rms_max = rms;
        }
    }

    let row = SliceRow {
        slice,
        token_offset,
        tokens_in_slice: t,
        positions,
        k_pin,
        payload_blake3: blake3_hex(&payload),
        seam_rms_mean: rms_sum / positions as f64,
        seam_rms_max: rms_max,
        lse_mean: lse_sum / positions as f64,
    };
    Ok((row, payload))
}

/// Write one slice's payload (`.tmp` then rename; the capture is
/// re-runnable and a torn tail refuses at read time via the digest).
pub fn write_slice_payload(
    out_dir: &Path,
    slice: usize,
    payload: &[u8],
) -> std::io::Result<PathBuf> {
    let path = out_dir.join(format!("slice_{slice:06}.bin"));
    let tmp = out_dir.join(format!("slice_{slice:06}.bin.tmp"));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(payload)?;
        f.flush()?;
    }
    fs::rename(&tmp, &path)?;
    Ok(path)
}

/// The full capture walk: slice, run, write, manifest. The caller owns
/// tokenization + GGUF identity (the served-bytes bind).
#[allow(clippy::too_many_arguments)]
pub fn capture_stream(
    fwd: &DoryForward<'_>,
    weights: &DoryWeights,
    k_pin: usize,
    stream: &[u32],
    slice_len: usize,
    max_slices: Option<usize>,
    out_dir: &Path,
    gguf_len: u64,
    gguf_blake3: String,
    vocab_size: usize,
    corpus_bytes_blake3: String,
    mut on_slice: impl FnMut(&SliceRow),
) -> Result<CaptureManifest, CaptureError> {
    let stream_blake3 = {
        let mut packed = Vec::with_capacity(stream.len() * 4);
        for v in stream {
            packed.extend_from_slice(&v.to_le_bytes());
        }
        blake3_hex(&packed)
    };
    let total_slices = stream.len().saturating_sub(1) / slice_len;
    let effective = match max_slices {
        Some(m) => total_slices.min(m),
        None => total_slices,
    };
    let mut slices = Vec::with_capacity(effective);
    fs::create_dir_all(out_dir)
        .map_err(|e| CaptureError::Io(format!("create_dir {}: {e}", out_dir.display())))?;
    for si in 0..effective {
        let start = si * slice_len;
        let toks = &stream[start..start + slice_len];
        let (row, payload) =
            capture_slice(fwd, weights, k_pin, si, start, toks).map_err(CaptureError::Forward)?;
        write_slice_payload(out_dir, si, &payload)
            .map_err(|e| CaptureError::Io(format!("slice {si}: {e}")))?;
        on_slice(&row);
        slices.push(row);
    }
    Ok(CaptureManifest {
        format_version: CAPTURE_FORMAT_VERSION,
        k_pin,
        gguf_len,
        gguf_blake3,
        vocab_size,
        n_embd: weights.dims.n_embd,
        stream_len: stream.len(),
        stream_blake3,
        slice_len,
        slices,
        corpus_bytes_blake3,
    })
}

/// Reader-side refusal: re-digest a slice payload against its row (the
/// torn-tail / corrupted-payload loud refusal).
pub fn verify_slice_payload(path: &Path, row: &SliceRow) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("slice {}: read: {e}", row.slice))?;
    let got = blake3_hex(&bytes);
    if got != row.payload_blake3 {
        return Err(format!(
            "slice {}: payload digest mismatch (manifest {} vs disk {got}) - torn or corrupted capture",
            row.slice, row.payload_blake3
        ));
    }
    Ok(())
}

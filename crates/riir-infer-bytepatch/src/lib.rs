//! The byte-patch LM runtime — inference half of the byte-patch engine
//! extraction (riir-infer Issue 1330, riir-ai Proposal 067 Part C C4 / PD8).
//!
//! A tokenizer-free byte-patch language model: UTF-8 text generated from any
//! combination of text, images, audio and video. The numeric surface is a
//! port of the frozen public reference ports — [`pixel-rs`] (the base Pixel
//! port of Summer110622/Pixel, MIT, frozen @ `6a8ae41`) and [`pixel-omni-rs`]
//! (the Omni port of Summer110622/PixelOmni, MIT, frozen @ `842a650`), whose
//! freeze banners are riir-ai Proposal 067 C2. The trainer half (backward,
//! optimizers, checkpoint minting, resident-buffer Metal arm) lives in
//! riir-train (Issue 742) and consumes this crate's shared forward kernels —
//! this crate never deps the trainer (PD8: consumers dep riir-infer ONLY).
//!
//! [`pixel-rs`]: https://github.com/Summer110622/Pixel
//! [`pixel-omni-rs`]: https://github.com/Summer110622/PixelOmni
//!
//! # Scope (runtime half only)
//!
//! - the transformer trunk ([`trunk::stack_forward`]) + the base-model
//!   forward ([`pixel`]: the fixed 3-byte-patch input path, RGB chain-rule
//!   head, next-byte / BPE token heads),
//! - the Omni runtime ([`omni`]: bidirectional source encoder, cross
//!   attention, text patch packing, media paths, 257-way channel+EOS scores,
//!   UTF-8-transition masked decoding),
//! - decode: the ports' KV-cached incremental decode ([`eval`]) and the
//!   growing-context re-forward reference (`Omni::decode`) — a true KV cache
//!   beyond the ports' arm stays a parity-gated future optimization, never a
//!   silent swap,
//! - the decode arms' packed-weight session cache ([`decode_pack`], Issue
//!   1333): every decode-path `pack_nt16` form built ONCE per session and
//!   routed through `gemm_nt_packed` — bit-identical by construction (same
//!   tile body, same packed bytes); `RIIR_BYTEPATCH_PACKED_DECODE=0` demotes
//!   to the per-call repack byte-identically,
//! - the UTF-8 mask battery ([`utf8`]) + the byte-pixel codec ([`encoding`]),
//! - the slot-copy check (Proposal 067 §C.4 cell 2 / G1: "100% verbatim slot
//!   copy; failed copy → template fallback, counted and reported") as a
//!   runnable surface the consumer harness drives ([`slot_check`]),
//! - the artifact intake contract ([`artifact`]): a BLAKE3-pinned checkpoint
//!   verified (digest + exact size) BEFORE use, typed refusal on mismatch.
//!   Absent artifact = the caller's unarmed posture — the runtime behaves
//!   byte-identically when the intake is never invoked (the env-switch law's
//!   unarmed shape; wiring the env seam is the consumer's).
//!
//! # Bit-parity posture
//!
//! The parity bar (Issue 1330 G1) is bit-identity against the frozen ports on
//! one box at fixed seed/weights — the committed fixtures under `tests/`
//! carry the recorded logits/bpb/decodes from the ports at their pins. The
//! numeric core (GEMM tiles, NEON exp/erf/softmax, LayerNorm) is ported with
//! its reduction orders pinned; exp/erf/softmax are vectorized + reassociated
//! in the ports themselves (documented ~1e-6 drift vs a scalar reference —
//! deterministic per lane, still bit-identical to the ports' own runs).
//!
//! # Zero-dep law
//!
//! No dependencies beyond std (the ports are zero-dep by design; the fence
//! test reads this crate's Cargo.toml and refuses one). BLAKE3 for the
//! artifact intake is an in-crate portable implementation ([`blake3`]) with
//! official CLI-verified vectors.

pub mod artifact;
pub mod blake3;
#[cfg(feature = "bytegram")]
pub mod bytegram;
pub mod chained_head;
pub mod checkpoint;
pub mod cpd;
pub mod decode_pack;
pub mod encoding;
pub mod eval;
pub mod gemm;
pub mod kernels;
pub mod layout;
pub mod media;
pub mod megabyte;
pub mod omni;
pub mod pixel;
pub mod processor;
pub mod rng;
pub mod slot_check;
pub mod trunk;
pub mod utf8;

pub use encoding::{decode_pixels, decode_pixels_f32, encode_text, encode_text_len};
pub use layout::{Kind, Layout};
pub use rng::Rng;
pub use utf8::{EOS, IGNORE, Transitions, decode_stream};

/// Worker threads for the GEMM batch sharding (`THREADS` env, default 2 —
/// the reference ports' benchmark posture). Bit-parity note: GEMM row
/// sharding keeps per-row results unchanged only while the 4-row tile /
/// remainder split is (the ports' `forward_eval` guards this); the default
/// 2 is the recorded parity posture.
pub fn threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&t| t >= 1)
            .unwrap_or(2)
    })
}

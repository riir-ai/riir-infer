//! Quantization formats for inference weight compression.
//!
//! GGML-ecosystem k-quants (GGUF side) for reduced memory bandwidth during
//! GPU decode inference — plus, behind the `exl3` feature, the first
//! safetensors-side format: EXL3 trellis-coded weights (Issue 001), kept
//! loader-decoupled from `GgmlType` per the T2 seam decision there.

#[cfg(feature = "exl3")]
pub mod exl3;
#[cfg(feature = "exl3")]
pub mod exl3_pack;
// Issue 1352 T1 — the soma TCQ8 trellis transcription (bounded: packed layer
// + Viterbi encode + super-LUT decode GEMV + the KM-15 dense arm). Opt-in
// (`tcq8`); the Issue-1352 league-cell arm substrate, never a serving path
// — bars + falsifier pre-registered in `.issues/1352`.
#[cfg(feature = "tcq8")]
pub mod tcq8;
// Issue 036 T1/T2 — the LittleBit-derived init-only sub-1-bit PTQ transform
// (seeded Halko SVD + Dual-SVID init + residual restack). Opt-in (`svd_lbit`);
// measurement-only per the lossy-surface law, never a serving path.
pub mod lut_grid;
pub mod ptq1_0;
// Issue 1365 T3 — the Loyal Puli 30B ternary block codec (GGML type 43,
// 1.8125 bpw, aliuider fork @ `80478e053` pin). The bonsai2_hadamard
// family's second instance; the muse-glimmer PULI_T1 posture consumes it.
pub mod puli_t1;
pub mod q2_0;
#[cfg(feature = "svd_lbit")]
pub mod svd_lbit;
// Issue 040 — the description-length (MDL floor) audit lane: per-tensor
// histogram entropy of the stored symbols vs stored bits, two-part honest
// (side-info split). Report-only; opt-in per the measurement-only law.
#[cfg(feature = "desc_len")]
pub mod desc_len;
pub mod affine32;
pub mod iq3s;
pub mod iq4nl;
pub mod iq4xs;
#[cfg(feature = "kvarn_kvq_ternary")]
pub mod kvarn_kvq;
pub mod kvq_ab;
pub mod kvq_harness;
pub mod q2k;
pub mod q3k;
pub mod q4k;
pub mod q5k;
pub mod q6k;
pub mod q8kv;
// Issue 1243 T5-p1 — the scale-clip requant helper (Q6_K only, round 1;
// the census lane's clip knob) + the RIIR_QWEN38_SCALE_CLIP spec. Offline
// instrument per the measurement-only law, never a serving path.
pub mod scale_clip;

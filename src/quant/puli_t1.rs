//! `PULI_T1` — the Loyal Puli 30B ternary GGUF block codec (GGML type 43).
//!
//! NAL attribution (the issue-1365 law, required on every derived
//! artifact): **Based on Loyal Puli 30B by Loyal** (NAL v1.0;
//! transcription-only lane, never a shipped artifact).
//!
//! Transcribed from the aliuider llama.cpp fork at the pinned commit
//! `122db2b140d0c1e6d151844e1f643ecc513ea252` tip commit `80478e053`
//! ("CUDA: add PULI_T1 ternary model support", branch `puli-ternary`,
//! base `ce8caa6e6`): `ggml/src/ggml-common.h` (`block_puli_t1`),
//! `ggml/src/ggml-quants.c` (`dequantize_row_puli_t1`) and
//! `docs/puli.md`. Never guess the bit layout — the fork source is the
//! authority.
//!
//! One block is 29 bytes for 128 weights (1.8125 bpw):
//!
//! | field | bytes | meaning |
//! |---|---:|---|
//! | `qs` | 26 | 130 base-3 trits, 5 per byte; the last 2 trits are padding (0) |
//! | `g` | 2 | eight 2-bit gain indices, LUT `{0.62, 0.86, 1.12, 1.48}`, one gain per 16 weights |
//! | `s` | 1 | uint8 log scale, factor `2^((s - 128) / 24)` |
//!
//! A dequantized weight is `trit * gain * 2^((s-128)/24)`; the per-row
//! `.ref` F16 aux tensor (a separate GGUF tensor, not part of the block)
//! scales the matmul output row — the muse forward wires it, not the codec.
//!
//! Type id 43 sits after the current upstream enum values and can COLLIDE
//! with a future upstream type (the fork's own caveat) — same class as this
//! crate's Prism `PTQ1_0 = 143` id.

/// Block size: 128 elements per block (`QK_PULI_T1` in the fork).
pub const PULI_T1_BLOCK_SIZE: usize = 128;

/// `qs` bytes per block: `(128 + 4) / 5 = 26` — 130 trit slots at 5 per
/// byte; slots 128..130 are padding written as 0 by the converter.
pub const QS_BYTES: usize = 26;

/// `g` bytes per block: `128 / 64 = 2` — eight 2-bit gain indices packed
/// four per byte (byte `g[j / 64]`, shift `2 * ((j / 16) % 4)`).
pub const G_BYTES: usize = 2;

/// Size of one `PULI_T1` block in bytes (26 + 2 + 1 = 29; 1.8125 bpw).
pub const BLOCK_BYTES: usize = QS_BYTES + G_BYTES + 1;

/// The fork's gain LUT (`gain_lut[4]`, `ggml-quants.c`).
pub const GAIN_LUT: [f32; 4] = [0.62, 0.86, 1.12, 1.48];

/// A `PULI_T1` quantization block — 128 ternary weights. Layout matches the
/// fork's `block_puli_t1` field order (`qs`, `g`, then `s` LAST) for mmap
/// zero-copy compatibility.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BlockPuliT1 {
    /// 26 B — 130 base-3 trits, 5 per byte (slots 128..130 are 0 padding).
    pub qs: [u8; QS_BYTES],
    /// 2 B — eight 2-bit gain indices into [`GAIN_LUT`].
    pub g: [u8; G_BYTES],
    /// uint8 log-scale code: factor `2^((s - 128) / 24)`.
    pub s: u8,
}
const _: () = assert!(std::mem::size_of::<BlockPuliT1>() == BLOCK_BYTES);

/// `3ⁿ` for the linear digit extraction (plain integer divide + mod — this
/// codec does NOT use the PTQ1_0 multiplicative mod-256 trick).
const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Log-scale factor for a block's `s` code: `2^((s - 128) / 24)` — the
/// fork's `exp2f((float)(x[i].s - 128) / 24.0f)`.
#[inline]
pub fn puli_t1_log_scale(s: u8) -> f32 {
    f32::exp2((s as i32 - 128) as f32 / 24.0)
}

/// Unscaled trit for element `j` of `block` ∈ `{−1, 0, +1}` — the fork's
/// `(qs[j / 5] / pow3[j % 5]) % 3 - 1` (linear divide + mod on u8).
#[inline]
pub fn puli_t1_element_trit(block: &BlockPuliT1, j: usize) -> i8 {
    debug_assert!(j < PULI_T1_BLOCK_SIZE);
    let byte = block.qs[j / 5];
    let d = byte / POW3[j % 5];
    (d % 3) as i8 - 1
}

/// Gain index (0..4) for element `j` — the fork's
/// `(g[j / 64] >> (2 * ((j / 16) % 4))) & 3` (one gain per 16 weights,
/// four gains per `g` byte).
#[inline]
pub fn puli_t1_element_gain(block: &BlockPuliT1, j: usize) -> usize {
    debug_assert!(j < PULI_T1_BLOCK_SIZE);
    ((block.g[j / 64] >> (2 * ((j / 16) % 4))) & 3) as usize
}

// ── Dequantize ──────────────────────────────────────────────────

/// Dequantize `PULI_T1` blocks to f32 values (element order preserved).
///
/// `dst` must be at least `blocks.len() × 128` long; each block writes
/// `dst[i·128 ..][..128]`. Weight = `trit * gain * 2^((s-128)/24)` — the
/// per-row `.ref` scale is a matmul-side aux, deliberately NOT folded here
/// (the fork's `dequantize_row_puli_t1` matches: ref rides the graph).
pub fn dequantize_row_puli_t1(blocks: &[BlockPuliT1], dst: &mut [f32]) {
    assert!(
        dst.len() >= blocks.len() * PULI_T1_BLOCK_SIZE,
        "puli_t1 dequantize: dst.len() {} < {} blocks × 128",
        dst.len(),
        blocks.len()
    );
    for (i, block) in blocks.iter().enumerate() {
        let d = puli_t1_log_scale(block.s);
        let out = &mut dst[i * PULI_T1_BLOCK_SIZE..][..PULI_T1_BLOCK_SIZE];
        for (j, o) in out.iter_mut().enumerate() {
            let trit = puli_t1_element_trit(block, j) as f32;
            let gain = GAIN_LUT[puli_t1_element_gain(block, j)];
            *o = trit * gain * d;
        }
    }
}

// ── Reference quantizer (round-trip oracle) ─────────────────────

/// Encode one 128-float block (the converter's `pack_puli_t1` traversal,
/// `conversion/puli-to-gguf.py`, as the independent test-side oracle:
/// `digits = (q // POW3) % 3` per 5-trit byte, the last 2 slots padded 0,
/// gains as raw 2-bit indices, `s` the nearest log code for the block's
/// scale factor).
///
/// Test-side oracle: the decoder above and this encoder are INDEPENDENT
/// transcriptions (fork C decoder vs converter Python packer), so their
/// round-trip is evidence, not tautology.
#[cfg(test)]
pub(crate) fn quantize_row_puli_t1_ref(
    trits: &[i8],
    gains: &[u8],
    scale_factor: f32,
) -> BlockPuliT1 {
    assert!(trits.len() >= PULI_T1_BLOCK_SIZE);
    assert!(gains.len() >= PULI_T1_BLOCK_SIZE / 16);
    let mut out = BlockPuliT1 {
        qs: [0; QS_BYTES],
        g: [0; G_BYTES],
        s: 0,
    };
    // 130 trit slots at 5 per byte; slots 128..130 stay digit-0 (the padding).
    for byte_idx in 0..QS_BYTES {
        let mut b = 0u8;
        for (n, p) in POW3.iter().enumerate() {
            let slot = byte_idx * 5 + n;
            let digit = if slot < PULI_T1_BLOCK_SIZE {
                // digit = trit + 1 (the decoder's `d % 3 - 1` inverse);
                // add in i8 BEFORE the cast — `(-1i8) as u8` wraps.
                (trits[slot].clamp(-1, 1) + 1) as u8
            } else {
                0 // padding digits are 0 (decodes to trit −1, never read)
            };
            b += digit * p;
        }
        out.qs[byte_idx] = b;
    }
    for (gi, gchunk) in gains.chunks(4).enumerate() {
        let mut b = 0u8;
        for (k, &g) in gchunk.iter().take(4).enumerate() {
            b |= (g & 3) << (2 * k);
        }
        out.g[gi] = b;
    }
    // Nearest log code: s = 128 + 24 * round(log2(factor)) — the inverse of
    // the decoder's factor map, clamped to the u8 domain.
    let lg = scale_factor.max(f32::MIN_POSITIVE).log2();
    out.s = (128.0 + 24.0 * lg).round().clamp(0.0, 255.0) as u8;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fork's `docs/puli.md` byte-geometry pins.
    #[test]
    fn block_geometry_matches_the_fork() {
        assert_eq!(PULI_T1_BLOCK_SIZE, 128);
        assert_eq!(QS_BYTES, 26);
        assert_eq!(G_BYTES, 2);
        assert_eq!(BLOCK_BYTES, 29);
        // 1.8125 bpw
        assert!((BLOCK_BYTES as f64 * 8.0 / PULI_T1_BLOCK_SIZE as f64 - 1.8125).abs() < 1e-9);
    }

    /// Independent encoder/decoder round-trip: trits + gains survive
    /// exactly; the log scale round-trips through the nearest code.
    #[test]
    fn round_trip_ref_encoder() {
        // Deterministic pseudo-random ternary + gain streams.
        let mut seed = 0x2026_1217u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        let trits: Vec<i8> = (0..PULI_T1_BLOCK_SIZE)
            .map(|_| (next() % 3) as i8 - 1)
            .collect();
        let gains: Vec<u8> = (0..PULI_T1_BLOCK_SIZE / 16)
            .map(|_| (next() % 4) as u8)
            .collect();
        let block = quantize_row_puli_t1_ref(&trits, &gains, 1.0);
        assert_eq!(block.s, 128, "factor 1.0 ↔ s code 128");

        let mut dst = [0f32; PULI_T1_BLOCK_SIZE];
        dequantize_row_puli_t1(&[block], &mut dst);
        let d = puli_t1_log_scale(block.s);
        for j in 0..PULI_T1_BLOCK_SIZE {
            let want = trits[j] as f32 * GAIN_LUT[gains[j / 16] as usize] * d;
            assert_eq!(dst[j], want, "element {j}");
        }
    }

    /// Every field exercised on a hand-computed block: all four gains, the
    /// trit alphabet, and both `g` bytes. Note a zero `qs` byte decodes to
    /// trit −1 (digit 0), and the log scale stays 1.0 at s = 128.
    #[test]
    fn hand_computed_block_known_answer() {
        let mut block = BlockPuliT1 {
            qs: [0; QS_BYTES],
            g: [0; G_BYTES],
            s: 128,
        };
        // Trits [+1, 0, −1, +1, 0] → digits [2, 1, 0, 2, 1] → 2 + 1·3 + 0·9 + 2·27 + 1·81 = 140.
        block.qs[0] = 140;
        // Gains [0,1,2,3] (one per 16 elements): 0 | 1<<2 | 2<<4 | 3<<6 = 0xE4.
        block.g[0] = 0xE4;
        // Gains [3,2,1,0]: 3 | 2<<2 | 1<<4 | 0<<6 = 0x1B.
        block.g[1] = 0x1B;

        let mut dst = [0f32; PULI_T1_BLOCK_SIZE];
        dequantize_row_puli_t1(&[block], &mut dst);
        // d = 2^0 = 1 at s = 128; elements 0..16 share gain 0 (0.62).
        assert_eq!(dst[0], 0.62); // trit +1
        assert_eq!(dst[1], 0.0); // trit 0
        assert_eq!(dst[2], -0.62); // trit −1
        assert_eq!(dst[3], 0.62); // trit +1
        assert_eq!(dst[4], 0.0); // trit 0
        assert_eq!(dst[15], -0.62, "zero byte qs[3] → trit −1, same gain 0");
        assert_eq!(dst[16], -0.86, "gain 1 covers 16..32; zero byte → trit −1");
        assert_eq!(dst[32], -1.12, "gain 2 covers 32..48");
        assert_eq!(dst[48], -1.48, "gain 3 covers 48..64");
        assert_eq!(dst[64], -1.48, "g[1] takes over at 64, gains [3,2,1,0]");
        assert_eq!(dst[112], -0.62, "g[1] gain 0 covers 112..128");
    }

    /// The log-scale codes: s = 128 → 1.0, s = 152 → 2.0, s = 104 → 0.5.
    #[test]
    fn log_scale_codes() {
        assert_eq!(puli_t1_log_scale(128), 1.0);
        assert!((puli_t1_log_scale(152) - 2.0).abs() < 1e-6);
        assert!((puli_t1_log_scale(104) - 0.5).abs() < 1e-6);
        assert!((puli_t1_log_scale(0) - f32::exp2(-128.0 / 24.0)).abs() < 1e-9);
        assert!((puli_t1_log_scale(255) - f32::exp2(127.0 / 24.0)).abs() < 1e-6);
    }

    /// Determinism: the same block dequantizes to identical bits twice.
    #[test]
    fn determinism() {
        let block = quantize_row_puli_t1_ref(
            &[-1i8, 0, 1]
                .iter()
                .copied()
                .cycle()
                .take(128)
                .collect::<Vec<_>>(),
            &[1, 2, 3, 0, 1, 2, 3, 0],
            1.5,
        );
        let mut a = [0f32; 128];
        let mut b = [0f32; 128];
        dequantize_row_puli_t1(&[block], &mut a);
        dequantize_row_puli_t1(&[block], &mut b);
        assert_eq!(a, b);
    }
}

//! Host half of the Q4_1 GEMV that shares launches with PULI_T1 (Issue
//! 1375): the Puli files keep `attn_k`, `attn_v` and `output` in Q4_1.
//!
//! The device multiplies by the same Q8 activations as the ternary kernel
//! (ggml's own Q4_1 pairing), so [`mirror_q4_1_row`] is bit-exact against it,
//! while the CPU forward's f32-activation walk is only close.

use crate::puli_t1_host::{PULI_T1_BLOCK_SIZE, f16_bits_to_f32};

/// ggml `block_q4_1`: f16 scale, f16 offset, 16 nibble bytes.
pub const Q4_1_BLOCK_BYTES: usize = 20;
/// Weights per Q4_1 block, one activation window.
pub const Q4_1_BLOCK_SIZE: usize = 32;
/// Q4_1 blocks per 128-wide activation block.
pub const Q4_1_PER_BLOCK: usize = PULI_T1_BLOCK_SIZE / Q4_1_BLOCK_SIZE;

/// A Q4_1 matrix as two planes indexed `window·rows + row`.
#[derive(Debug, Clone)]
pub struct Q41SoaHost {
    pub rows: usize,
    /// 128-wide activation blocks per row (K / 128).
    pub nblk: usize,
    /// The 32 nibbles: low nibble of byte `j` is weight `j`, high is `j + 16`.
    pub nibbles: Vec<[u32; 4]>,
    /// f16 bits: scale in the low half, offset in the high half.
    pub scale_offset: Vec<u32>,
}

/// Transpose row-major ggml blocks into the device planes. `None` when
/// `raw` is not exactly `rows · nblk · 4` blocks.
pub fn repack_q4_1_blocks(raw: &[u8], rows: usize, nblk: usize) -> Option<Q41SoaHost> {
    let windows = nblk * Q4_1_PER_BLOCK;
    if raw.len() != rows * windows * Q4_1_BLOCK_BYTES {
        return None;
    }
    let mut out = Q41SoaHost {
        rows,
        nblk,
        nibbles: vec![[0; 4]; rows * windows],
        scale_offset: vec![0; rows * windows],
    };
    for (at, block) in raw.as_chunks::<Q4_1_BLOCK_BYTES>().0.iter().enumerate() {
        let to = at % windows * rows + at / windows;
        let words: [u32; 5] = core::array::from_fn(|i| {
            u32::from_le_bytes(core::array::from_fn(|b| block[i * 4 + b]))
        });
        out.scale_offset[to] = words[0];
        out.nibbles[to].copy_from_slice(&words[1..]);
    }
    Some(out)
}

impl Q41SoaHost {
    /// (scale, offset, nibble values) of one block.
    fn block(&self, at: usize) -> (f32, f32, [i32; Q4_1_BLOCK_SIZE]) {
        let so = self.scale_offset[at];
        let nibbles = core::array::from_fn(|i| {
            let byte = self.nibbles[at][i % 16 / 4] >> (8 * (i % 4));
            (byte >> (4 * (i / 16)) & 15) as i32
        });
        (
            f16_bits_to_f32(so as u16),
            f16_bits_to_f32((so >> 16) as u16),
            nibbles,
        )
    }
}

/// The device's association for one row: windows ascending inside each
/// `chunk_blocks`-block chunk, then the chunk partials ascending.
pub fn mirror_q4_1_row(
    w: &Q41SoaHost,
    row: usize,
    q: &[i8],
    d_bits: &[u16],
    chunk_blocks: usize,
) -> f32 {
    let mut total = 0f32;
    for start in (0..w.nblk).step_by(chunk_blocks) {
        let mut partial = 0f32;
        let end = (start + chunk_blocks).min(w.nblk);
        for window in start * Q4_1_PER_BLOCK..end * Q4_1_PER_BLOCK {
            let (scale, offset, nibbles) = w.block(window * w.rows + row);
            let qw = &q[window * Q4_1_BLOCK_SIZE..][..Q4_1_BLOCK_SIZE];
            let dot: i32 = nibbles.iter().zip(qw).map(|(n, &v)| n * i32::from(v)).sum();
            let sum: i32 = qw.iter().map(|&v| i32::from(v)).sum();
            partial = scale
                .mul_add(dot as f32, offset * sum as f32)
                .mul_add(f16_bits_to_f32(d_bits[window]), partial);
        }
        total += partial;
    }
    total
}

/// (Σ w·x, Σ |w·x|) in f64 over the dequantized weights: the oracle and its
/// error scale.
pub fn oracle_q4_1_row(w: &Q41SoaHost, row: usize, q: &[i8], d_bits: &[u16]) -> (f64, f64) {
    let (mut dot, mut abs) = (0f64, 0f64);
    for window in 0..w.nblk * Q4_1_PER_BLOCK {
        let (scale, offset, nibbles) = w.block(window * w.rows + row);
        let d = f64::from(f16_bits_to_f32(d_bits[window]));
        for (i, n) in nibbles.into_iter().enumerate() {
            let weight = f64::from(scale) * f64::from(n) + f64::from(offset);
            let term = weight * f64::from(q[window * Q4_1_BLOCK_SIZE + i]) * d;
            dot += term;
            abs += term.abs();
        }
    }
    (dot, abs)
}

/// Deterministic row-major blocks with ordinary scales and offsets.
pub fn synthetic_q4_1(rng: &mut crate::puli_t1_host::TestRng, blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(blocks * Q4_1_BLOCK_BYTES);
    for _ in 0..blocks {
        // f16 in [2^-6, 2^-5), offset negative like ggml's (the minimum).
        let bits = rng.next_u32();
        raw.extend((0x2400 | (bits & 0x3FF) as u16).to_le_bytes());
        raw.extend((0xA800 | (bits >> 10 & 0x3FF) as u16).to_le_bytes());
        raw.extend((0..4).flat_map(|_| rng.next_u32().to_le_bytes()));
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::puli_t1_host::{TestRng, quantize_activations_q8_1};

    /// The planes decode to ggml's own reading of the raw blocks, and the f32
    /// mirror stays inside the kernel gate's bound at every chunk size.
    #[test]
    fn q4_1_repack_and_mirror_match_the_raw_blocks() {
        let (rows, nblk) = (5, 9);
        let mut rng = TestRng::new(0x1375_0400);
        let raw = synthetic_q4_1(&mut rng, rows * nblk * Q4_1_PER_BLOCK);
        let w = repack_q4_1_blocks(&raw, rows, nblk).expect("repack");
        let x: Vec<f32> = (0..nblk * PULI_T1_BLOCK_SIZE)
            .map(|_| (rng.next_u32() % 2000) as f32 / 100.0 - 10.0)
            .collect();
        let (q, d_bits) = quantize_activations_q8_1(&x);
        for row in 0..rows {
            let mut want = 0f64;
            for window in 0..nblk * Q4_1_PER_BLOCK {
                let at = (row * nblk * Q4_1_PER_BLOCK + window) * Q4_1_BLOCK_BYTES;
                let block = &raw[at..at + Q4_1_BLOCK_BYTES];
                let half = |i| {
                    f64::from(f16_bits_to_f32(u16::from_le_bytes([
                        block[i],
                        block[i + 1],
                    ])))
                };
                let d = f64::from(f16_bits_to_f32(d_bits[window]));
                for j in 0..Q4_1_BLOCK_SIZE {
                    let byte = block[4 + j % 16];
                    let n = if j < 16 { byte & 15 } else { byte >> 4 };
                    want += (half(0) * f64::from(n) + half(2))
                        * f64::from(q[window * Q4_1_BLOCK_SIZE + j])
                        * d;
                }
            }
            let (oracle, abs) = oracle_q4_1_row(&w, row, &q, &d_bits);
            assert!(
                (oracle - want).abs() <= 1e-12 * abs,
                "row {row}: {oracle} vs {want}"
            );
            for chunk in [1, 4, 8, 64] {
                let got = f64::from(mirror_q4_1_row(&w, row, &q, &d_bits, chunk));
                assert!(
                    (got - oracle).abs() <= 1e-5 * abs,
                    "row {row} chunk {chunk}"
                );
            }
        }
        assert!(repack_q4_1_blocks(&raw[1..], rows, nblk).is_none());
    }
}

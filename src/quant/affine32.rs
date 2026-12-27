//! One packed form for GGUF weights that are `scale * q - offset` over groups
//! of 32 values with an 8-bit `q` (Issue 1243).
//!
//! `Q5_K`, `IQ4_XS` and `Q8_0` all decompose this way without loss, so one GPU
//! kernel can serve the three at 1.25 bytes per weight instead of the 4 an f32
//! copy needs. The unpacked value is the block dequantizer's, bit for bit.

use half::f16;

use super::iq4xs::{BlockIq4Xs, KVALUES_IQ4NL, sub_block_dl};
use super::q4k::get_scale_min_k4;
use super::q5k::BlockQ5K;
use super::q8kv::BlockQ8_0;

/// Values that share one scale and offset.
pub const GROUP: usize = 32;
/// Added to `q` so it is stored unsigned; the kernel subtracts it.
pub const Q_BIAS: i32 = 128;

/// A quantization block made of whole 32-value groups.
pub trait Affine32Block {
    /// Groups per block.
    const GROUPS: usize;

    /// Write group `g`'s signed quants to `q`; returns `(scale, offset)`.
    fn group(&self, g: usize, q: &mut [i8; GROUP]) -> (f32, f32);
}

impl Affine32Block for BlockQ5K {
    const GROUPS: usize = 8;

    fn group(&self, g: usize, q: &mut [i8; GROUP]) -> (f32, f32) {
        let low = &self.qs[(g / 2) * GROUP..][..GROUP];
        let nibble = 4 * (g % 2);
        for ((q, low), high) in q.iter_mut().zip(low).zip(&self.qh) {
            *q = (((low >> nibble) & 0xF) | (((high >> g) & 1) << 4)) as i8;
        }
        let (scale, min) = get_scale_min_k4(g, &self.scales);
        (
            f16::from_bits(self.d).to_f32() * f32::from(scale),
            f16::from_bits(self.dmin).to_f32() * f32::from(min),
        )
    }
}

impl Affine32Block for BlockIq4Xs {
    const GROUPS: usize = 8;

    fn group(&self, g: usize, q: &mut [i8; GROUP]) -> (f32, f32) {
        let (low, high) = q.split_at_mut(GROUP / 2);
        let packed = &self.qs[g * GROUP / 2..];
        for ((low, high), byte) in low.iter_mut().zip(high).zip(packed) {
            *low = KVALUES_IQ4NL[(byte & 0xF) as usize];
            *high = KVALUES_IQ4NL[(byte >> 4) as usize];
        }
        (sub_block_dl(self, g, f16::from_bits(self.d).to_f32()), 0.0)
    }
}

impl Affine32Block for BlockQ8_0 {
    const GROUPS: usize = 1;

    fn group(&self, _g: usize, q: &mut [i8; GROUP]) -> (f32, f32) {
        *q = self.qs;
        (f16::from_bits(self.d).to_f32(), 0.0)
    }
}

/// Packed weights in block order.
pub struct Affine32 {
    /// One biased quant per weight.
    pub q: Vec<u8>,
    /// `[scale, offset]` per group.
    pub scale_offset: Vec<[f32; 2]>,
}

impl Affine32 {
    /// Repack a run of blocks.
    #[must_use]
    pub fn from_blocks<B: Affine32Block>(blocks: &[B]) -> Self {
        let groups = blocks.len() * B::GROUPS;
        let mut out = Self {
            q: Vec::with_capacity(groups * GROUP),
            scale_offset: Vec::with_capacity(groups),
        };
        let mut q = [0i8; GROUP];
        for block in blocks {
            for g in 0..B::GROUPS {
                let (scale, offset) = block.group(g, &mut q);
                out.q
                    .extend(q.iter().map(|&q| (i32::from(q) + Q_BIAS) as u8));
                out.scale_offset.push([scale, offset]);
            }
        }
        out
    }

    /// The weight at `i` — the kernel's arithmetic, and the test oracle.
    #[must_use]
    pub fn weight(&self, i: usize) -> f32 {
        let [scale, offset] = self.scale_offset[i / GROUP];
        scale * (i32::from(self.q[i]) - Q_BIAS) as f32 - offset
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{iq4xs, q5k, q8kv};
    use bytemuck::Pod;

    /// Blocks of random bytes (every bit field exercised), with the f16
    /// super-scales at the given `u16` positions replaced by finite values.
    fn blocks<B: Pod>(n: usize, f16_at: &[usize]) -> Vec<B> {
        let size = size_of::<B>();
        let mut rng = fastrand::Rng::with_seed(1243);
        let mut out = vec![B::zeroed(); n];
        for block in bytemuck::cast_slice_mut::<B, u8>(&mut out).chunks_mut(size) {
            rng.fill(block);
            for &at in f16_at {
                let v = f16::from_f32(rng.f32() * 0.02 - 0.01).to_bits();
                block[at * 2..at * 2 + 2].copy_from_slice(&v.to_ne_bytes());
            }
        }
        out
    }

    fn assert_exact<B: Affine32Block>(blocks: &[B], dequant: impl Fn(&[B], &mut [f32])) {
        let mut want = vec![0.0f32; blocks.len() * B::GROUPS * GROUP];
        dequant(blocks, &mut want);
        let packed = Affine32::from_blocks(blocks);
        assert_eq!(packed.q.len(), want.len());
        for (i, w) in want.iter().enumerate() {
            // `==`, not bits: `x - 0.0` may differ from `x` in the sign of zero.
            assert_eq!(packed.weight(i), *w, "weight {i}");
        }
        assert!(want.iter().any(|w| *w != 0.0));
    }

    #[test]
    fn q5_k_is_exact() {
        assert_exact(&blocks::<BlockQ5K>(64, &[0, 1]), q5k::dequantize_row_q5_k);
    }

    #[test]
    fn iq4_xs_is_exact() {
        assert_exact(
            &blocks::<BlockIq4Xs>(64, &[0]),
            iq4xs::dequantize_row_iq4_xs,
        );
    }

    #[test]
    fn q8_0_is_exact() {
        assert_exact(&blocks::<BlockQ8_0>(64, &[0]), q8kv::dequantize_row_q8_0);
    }
}

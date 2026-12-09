//! `IQ4_NL` (i-quant 4-bit non-linear) quantization format.
//!
//! Ported from llama.cpp's `ggml-common.h` `block_iq4_nl` + `ggml-quants.c`
//! `dequantize_row_iq4_nl` (reference checkout `.raw/llama.cpp` @ `19ab5a5`).
//! The unsloth UD-Q4_K_M recipe carries 9 main-stream IQ4_NL tensors (the
//! i1272 Cell-2 re-fire #1 open refusal: `unknown GGML type 20` at
//! `blk.1.ffn_down`) — this module closes that parse/decode gap; the decode
//! rides the same host-dequant route the IQ4_XS lane landed (Issue 1243).
//!
//! # Block Layout (18 bytes for 32 elements = 4.5 bpw)
//!
//! ```text
//! Offset  Size  Field
//! 0       2     d   — f16 block scale
//! 2       16    qs  — 4-bit codebook indices (low nibble first per byte)
//! ```
//!
//! Value decode: `d * kvalues_iq4nl[nibble]` — the SAME 16-entry non-linear
//! codebook IQ4_XS uses ([`crate::quant::iq4xs::KVALUES_IQ4NL`], shared
//! verbatim; IQ4_XS = this codebook + per-sub-block scales, IQ4_NL = one
//! f16 scale per 32). Low nibble of each byte → `y[j]`, high → `y[j+16]`.

use super::iq4xs::KVALUES_IQ4NL;
use half::f16;

/// Block size: 32 elements per block (upstream `QK4_NL`).
pub const QK4_NL: usize = 32;

/// An `IQ4_NL` quantization block: 32 weights in 18 bytes.
///
/// Layout matches llama.cpp's `block_iq4_nl` byte-for-byte (no padding:
/// 2 + 16 = 18).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BlockIq4Nl {
    /// Block scale (f16 bits).
    pub d: u16,
    /// 4-bit packed codebook indices (2 per byte, low nibble first).
    pub qs: [u8; QK4_NL / 2],
}

const _: () = assert!(std::mem::size_of::<BlockIq4Nl>() == 18);

/// Dequantize one 32-weight block into `dst` (which must hold `QK4_NL`
/// values). Upstream `dequantize_row_iq4_nl` inner loop, sequential order.
pub fn dequantize_block_iq4_nl(block: &BlockIq4Nl, dst: &mut [f32]) {
    let d = f16::from_bits(block.d).to_f32();
    for j in 0..QK4_NL / 2 {
        let q = block.qs[j];
        dst[j] = d * f32::from(KVALUES_IQ4NL[(q & 0xf) as usize]);
        dst[j + QK4_NL / 2] = d * f32::from(KVALUES_IQ4NL[(q >> 4) as usize]);
    }
}

/// Dequantize a row of blocks (each 32 weights) into `dst`.
pub fn dequantize_row_iq4_nl(src: &[BlockIq4Nl], dst: &mut [f32]) {
    for (block, out) in src.iter().zip(dst.as_chunks_mut::<QK4_NL>().0) {
        dequantize_block_iq4_nl(block, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hand-built block pinning both nibble directions, the f16 scale
    /// path, and the byte-for-byte on-disk layout.
    #[test]
    fn test_hand_built_block_decodes_to_the_upstream_formula() {
        let block = BlockIq4Nl {
            d: f16::from_f32(2.0).to_bits(),
            // Codebook: [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
            // nibble 3 → -65 (d·-65 = -130.0), nibble 9 → 13 (d·13 = 26.0)
            qs: [0x93; 16], // low nibble 3, high nibble 9
        };
        let mut out = [0.0f32; QK4_NL];
        dequantize_block_iq4_nl(&block, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], 2.0 * -65.0);
            assert_eq!(out[j + 16], 2.0 * 13.0);
        }
    }

    /// The 18-byte on-disk layout is the raw struct bytes (no padding) —
    /// the `gguf_loader` casts mmap'd slices onto this struct.
    #[test]
    fn test_on_disk_layout_is_the_raw_struct_bytes() {
        let block = BlockIq4Nl {
            d: 0x4800, // 8.0 in f16
            qs: [0xAB; 16],
        };
        let bytes: &[u8] = bytemuck::bytes_of(&block);
        assert_eq!(bytes.len(), 18);
        assert_eq!(&bytes[0..2], &[0x00, 0x48]); // f16 LE
        assert_eq!(&bytes[2..18], &[0xAB; 16]);

        let mut out = [0.0f32; QK4_NL];
        let round: &BlockIq4Nl = bytemuck::from_bytes(bytes);
        dequantize_block_iq4_nl(round, &mut out);
        assert_eq!(out[0], 8.0 * f32::from(KVALUES_IQ4NL[0xB]));
        assert_eq!(out[16], 8.0 * f32::from(KVALUES_IQ4NL[0xA]));
    }

    /// A row of two blocks decodes sequentially — the row function's fold.
    #[test]
    fn test_row_decodes_sequentially() {
        let blocks = [
            BlockIq4Nl {
                d: f16::from_f32(1.0).to_bits(),
                qs: [0x00; 16],
            },
            BlockIq4Nl {
                d: f16::from_f32(4.0).to_bits(),
                qs: [0xFF; 16],
            },
        ];
        let mut out = [0.0f32; 64];
        dequantize_row_iq4_nl(&blocks, &mut out);
        assert_eq!(out[0], f32::from(KVALUES_IQ4NL[0]));
        assert_eq!(out[32], 4.0 * f32::from(KVALUES_IQ4NL[15]));
    }
}

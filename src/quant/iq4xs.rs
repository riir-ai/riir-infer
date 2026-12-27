//! `IQ4_XS` (i-quant 4-bit extra-small) quantization format.
//!
//! Ported from llama.cpp's `ggml-common.h` + `ggml-quants.c` (the upstream
//! `dequantize_row_iq4_xs`). The QDA-Q4 checkpoint's mixed-storage subsets
//! (82 of 866 tensors — ffn/gate/up/ssm/attn) are IQ4_XS; the dense golden
//! census refused loud on them until this module landed (Issue 1243 re-fire
//! #3 root cause 2026-12-03: type 23 measured 0.53125 B/elem = 4.25 bpw).
//!
//! # Block Layout (136 bytes for 256 elements = 4.25 bpw)
//!
//! ```text
//! Offset  Size   Field
//! 0       2      d         — f16 super-block scale
//! 2       2      scales_h  — high 2 bits of each of the 8 sub-block scales
//! 4       4      scales_l  — low 4 bits of each of the 8 sub-block scales
//!                          (2 sub-blocks packed per byte, low nibble first)
//! 8       128    qs        — 4-bit nibble codes (low nibble first per byte)
//! ```
//!
//! # Sub-block Layout
//!
//! Each super-block holds 8 sub-blocks of 32 elements. Sub-block `ib`'s
//! scale is `((scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((scales_h >> 2*ib) & 3) << 4)`
//! (a 6-bit value); the sub-block scale factor is `d * (ls - 32)` — the
//! -32 offset is part of the format, not a bug.
//!
//! Value decode: `dl * kvalues_iq4nl[nibble]` — a 16-entry non-linear codebook
//! (`KVALUES_IQ4NL`), NOT a plain 4-bit integer. The low nibble of each byte
//! yields `y[j]`, the high nibble `y[j+16]`.

use half::f16;

/// Super-block size: 256 elements per block.
pub const QK_K: usize = 256;

/// Sub-blocks per super-block (8 × 32 elements).
const N_SUB_BLOCKS: usize = 8;

/// Elements per sub-block.
const SUB_BLOCK_SIZE: usize = QK_K / N_SUB_BLOCKS;

/// The IQ4_NL non-linear 4-bit codebook (upstream `kvalues_iq4nl`, 16 i8).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// An `IQ4_XS` quantization block: 256 weights in 136 bytes.
///
/// Layout matches llama.cpp's `block_iq4_xs` byte-for-byte (no padding:
/// 2 + 2 + 4 + 128 = 136).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BlockIq4Xs {
    /// Super-block scale (f16 bits).
    pub d: u16,
    /// High 2 bits of each of the 8 sub-block scales.
    pub scales_h: u16,
    /// Low 4 bits of the 8 sub-block scales (2 per byte, low nibble first).
    pub scales_l: [u8; QK_K / 64],
    /// 4-bit packed codebook indices (2 per byte, low nibble first).
    pub qs: [u8; QK_K / 2],
}

const _: () = assert!(std::mem::size_of::<BlockIq4Xs>() == 136);

/// Sub-block scale factor: `d * (ls - 32)` where `ls` is the 6-bit scale
/// (upstream `dequantize_row_iq4_xs`, the `ls`/`dl` lines, verbatim).
#[inline]
pub(crate) fn sub_block_dl(block: &BlockIq4Xs, ib: usize, d: f32) -> f32 {
    let ls = (((block.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as u16)
        | (((block.scales_h >> (2 * ib)) & 3) << 4);
    d * (i32::from(ls) - 32) as f32
}

/// Dequantize one 256-weight super-block into `dst` (which must hold `QK_K`
/// values). Upstream `dequantize_row_iq4_xs` inner loop, sequential fold order.
pub fn dequantize_block_iq4_xs(block: &BlockIq4Xs, dst: &mut [f32]) {
    let d = f16::from_bits(block.d).to_f32();
    let qs = &block.qs;
    for ib in 0..N_SUB_BLOCKS {
        let dl = sub_block_dl(block, ib, d);
        let base = ib * SUB_BLOCK_SIZE;
        // 16 bytes per 32-element sub-block: low nibble → y[j], high → y[j+16].
        for j in 0..SUB_BLOCK_SIZE / 2 {
            let q = qs[base / 2 + j];
            dst[base + j] = dl * f32::from(KVALUES_IQ4NL[(q & 0xf) as usize]);
            dst[base + j + SUB_BLOCK_SIZE / 2] = dl * f32::from(KVALUES_IQ4NL[(q >> 4) as usize]);
        }
    }
}

/// Dequantize a row of blocks (each 256 weights) into `dst`.
pub fn dequantize_row_iq4_xs(src: &[BlockIq4Xs], dst: &mut [f32]) {
    for (block, out) in src.iter().zip(dst.as_chunks_mut::<QK_K>().0) {
        dequantize_block_iq4_xs(block, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hand-built block whose bytes pin every decode decision: scale
    /// extraction (both nibble halves + both scales_h lanes), the -32 offset,
    /// and both nibble directions of the codebook.
    #[test]
    fn test_hand_built_block_decodes_to_the_upstream_formula() {
        let mut block = BlockIq4Xs {
            d: f16::from_f32(2.0).to_bits(),
            scales_h: 0,
            scales_l: [0; 4],
            qs: [0; 128],
        };
        // Sub-block 0: ls = 0x03 → dl = 2.0 * (3 - 32) = -58.0
        // Sub-block 1: ls = 0x42 (scales_l[0] = 0x32: low nibble 2, high 3)
        //   low half → sub-block 0 gets 2, high half → sub-block 1 gets 3;
        //   scales_h bit lanes 0-1 carry the <<4 halves.
        block.scales_l[0] = 0x32; // ib0 low nibble = 2, ib1 low nibble = 3
        block.scales_h = 0x0001; // ib0 high bits = 1 → ls0 = 1 << 4 | 2 = 18; ib1 = 3
        // ib0: ls = ((0x32 >> 0) & 0xf) | (((0x0001 >> 0) & 3) << 4) = 2 | 16 = 18
        //   dl0 = 2.0 * (18 - 32) = -28.0
        // ib1: ls = ((0x32 >> 4) & 0xf) | (((0x0001 >> 2) & 3) << 4) = 3 | 0 = 3
        //   dl1 = 2.0 * (3 - 32) = -58.0
        // First byte of qs: low nibble 0 → -127, high nibble 1 → -104.
        block.qs[0] = 0x10;
        let mut out = [0.0f32; QK_K];
        dequantize_block_iq4_xs(&block, &mut out);
        assert!(
            (out[0] - (-28.0 * -127.0)).abs() < 1e-3,
            "y[0] = {}",
            out[0]
        );
        assert!(
            (out[16] - (-28.0 * -104.0)).abs() < 1e-3,
            "y[16] = {}",
            out[16]
        );
        // Sub-block 1's first byte sits at qs[16].
        block.qs[16] = 0xF2; // low nibble 2 → 83? no: index 2 = -83; high 15 → 113
        dequantize_block_iq4_xs(&block, &mut out);
        assert!(
            (out[32] - (-58.0 * -83.0)).abs() < 1e-3,
            "y[32] = {}",
            out[32]
        );
        assert!(
            (out[48] - (-58.0 * 113.0)).abs() < 1e-3,
            "y[48] = {}",
            out[48]
        );
    }

    /// Scale-lane sweep: every sub-block reads its own 6-bit lane —
    /// mutate one lane and exactly that sub-block's output moves.
    #[test]
    fn test_scale_lanes_are_per_sub_block() {
        let mut block = BlockIq4Xs {
            d: f16::from_f32(1.0).to_bits(),
            scales_h: 0xFFFF,
            scales_l: [0xFF; 4],
            qs: [0x88; 128], // both nibbles = 8 → kvalues[8] = 1
        };
        let mut out = [0.0f32; QK_K];
        dequantize_block_iq4_xs(&block, &mut out);
        // All 8 lanes decode ls = 0x3F = 63 → dl = 31 → y = 31.0
        for (i, v) in out.iter().enumerate() {
            assert!((v - 31.0).abs() < 1e-3, "lane {i}: {v}");
        }
        // Flip sub-block 3's low lane only: scales_l[1] low nibble.
        block.scales_l[1] = 0x0F; // ib2 low = 0xF (15), ib3 low = 0
        dequantize_block_iq4_xs(&block, &mut out);
        // ib3: ls = ((0x0F >> 4) & 0xf) | (((0xFFFF >> 6) & 3) << 4) = 0 | (3 << 4) = 48
        //   dl = 48 - 32 = 16 → y = 16.0 — sub-block 3 (y[96..128]) only.
        for (i, v) in out.iter().enumerate() {
            let want = if (96..128).contains(&i) { 16.0 } else { 31.0 };
            assert!((v - want).abs() < 1e-3, "lane {i}: {v} want {want}");
        }
    }

    /// Byte-level layout pin: a block built from raw bytes (the on-disk
    /// order) decodes identically to the struct — no field reordering.
    #[test]
    fn test_on_disk_byte_layout() {
        // d = 1.0 f16 (0x3C00 LE), scales_h = 0x0001 LE, scales_l = [0x32,...],
        // qs[0] = 0x10.
        let mut bytes = vec![0x00u8, 0x3C, 0x01, 0x00, 0x32, 0x00, 0x00, 0x00];
        bytes.resize(136, 0x10); // qs all 0x10 → low nibble 0 (-127), high 1 (-104)
        let block: &BlockIq4Xs = bytemuck::from_bytes(&bytes);
        let mut out = [0.0f32; QK_K];
        dequantize_block_iq4_xs(block, &mut out);
        // dl0 = 1.0 * (18 - 32) = -14 → y[0] = -14 * -127 = 1778; y[16] = -14 * -104 = 1456
        assert!((out[0] - 1778.0).abs() < 1e-2, "y[0] = {}", out[0]);
        assert!((out[16] - 1456.0).abs() < 1e-2, "y[16] = {}", out[16]);
    }

    /// Round-trip through the upstream-identical quantize is out of scope
    /// here (the golden authority is upstream bytes); instead pin the
    /// 136-byte / 256-weight arithmetic: tensor_bytes parity with the
    /// loader's block_info row.
    #[test]
    fn test_block_geometry() {
        assert_eq!(std::mem::size_of::<BlockIq4Xs>(), 136);
        assert_eq!(QK_K / 2, 128);
        assert_eq!(QK_K / 64, 4);
        // 136 bytes per 256 weights = 0.53125 B/elem (the measured 4.25 bpw
        // that identified the format).
        assert_eq!(136.0 / QK_K as f64, 0.53125);
    }
}

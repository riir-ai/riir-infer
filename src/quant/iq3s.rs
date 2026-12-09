//! `IQ3_S` (i-quant 3.4375-bit) quantization format.
//!
//! Ported from llama.cpp's `ggml-common.h` `block_iq3_s` + `ggml-quants.c`
//! `dequantize_row_iq3_s` (reference checkout `.raw/llama.cpp` @ `19ab5a5`).
//! The unsloth UD-Q4_K_M recipe carries 2 main-stream IQ3_S tensors (the
//! i1272 standing IQ-family lane; IQ4_NL + IQ4_XS close the rest of the
//! file). Decode rides the same host-dequant route the IQ4_XS lane landed
//! (Issue 1243).
//!
//! # Block Layout (110 bytes for 256 elements = 3.4375 bpw)
//!
//! ```text
//! Offset  Size  Field
//! 0       2     d      \u2014 f16 super-block scale
//! 2       64    qs     \u2014 64 grid indices (one byte per 4-element group)
//! 66      8     qh     \u2014 high bit (bit 8) of each grid index
//! 74      32    signs  \u2014 sign bits, 1 per element (kmask_iq2xs lanes)
//! 106     4     scales \u2014 4-bit scale per 32-element sub-block
//! ```
//!
//! # Decode (upstream `dequantize_row_iq3_s`, verbatim)
//!
//! Per pair of 32-element sub-blocks (`ib32` steps by 2 over 8): scales
//! `db1 = d * (1 + 2*(scales[ib32/2] & 0xf))`, `db2 = d * (1 + 2*(scales
//! [ib32/2] >> 4))`. `qs` carries 8 grid indices per 32-element sub-block;
//! `qh` supplies bit 8 of each index (`qh[0]` the first 4 groups, `qh[1]`
//! the second 4, shift lanes `8-2*l` / `7-2*l` masked to bit 8). Each grid
//! index selects a 4-value row of [`IQ3S_GRID`] (a packed u32 of four i8);
//! signs apply per element (bit `j` of `signs[l]` negates `y[j+4*l..]`'s
//! first four, bit `j+4` its last four).

use half::f16;

/// Super-block size: 256 elements per block.
pub const QK_K: usize = 256;

/// The sign-bit mask lanes (upstream `kmask_iq2xs`).
const KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

/// An `IQ3_S` quantization block: 256 weights in 110 bytes.
///
/// Layout matches llama.cpp's `block_iq3_s` byte-for-byte (no padding:
/// 2 + 64 + 8 + 32 + 4 = 110; upstream asserts the same size).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BlockIq3S {
    /// Super-block scale (f16 bits).
    pub d: u16,
    /// Grid indices (low 8 bits of each 9-bit index).
    pub qs: [u8; QK_K / 4],
    /// Bit 8 of each grid index (2 bytes per 64-element half).
    pub qh: [u8; QK_K / 32],
    /// Sign bits (1 per element, [`KMASK_IQ2XS`] lanes).
    pub signs: [u8; QK_K / 8],
    /// 4-bit scale per 32-element sub-block (2 per byte, low nibble first).
    pub scales: [u8; QK_K / 64],
}

const _: () = assert!(std::mem::size_of::<BlockIq3S>() == 110);

/// The IQ3 codebook: 512 rows of four i8 values packed into one u32
/// (upstream `iq3s_grid`, verbatim \u2014 little-endian bytes are the four
/// values).
pub static IQ3S_GRID: [u32; 512] = [
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
];

#[inline]
fn grid_row(index: u32) -> [i8; 4] {
    let g = IQ3S_GRID[index as usize];
    [
        g as u8 as i8,
        (g >> 8) as u8 as i8,
        (g >> 16) as u8 as i8,
        (g >> 24) as u8 as i8,
    ]
}

/// Dequantize one 256-weight super-block into `dst` (which must hold `QK_K`
/// values). Upstream `dequantize_row_iq3_s` inner loop, sequential order.
pub fn dequantize_block_iq3_s(block: &BlockIq3S, dst: &mut [f32]) {
    let d = f16::from_bits(block.d).to_f32();
    let mut y = 0usize;
    let mut qs = 0usize;
    let mut qh = 0usize;
    let mut signs = 0usize;
    for ib32 in (0..QK_K / 32).step_by(2) {
        let db1 = d * (1 + 2 * i32::from(block.scales[ib32 / 2] & 0xf)) as f32;
        let db2 = d * (1 + 2 * i32::from(block.scales[ib32 / 2] >> 4)) as f32;
        // The halves are WHOLE 32-element sub-blocks, not 4+4 interleaves:
        // the first half scales BOTH grids by db1 (scales low nibble), the
        // second half scales BOTH by db2 (high nibble) under qh[1]. Caught
        // by the i1272 real-file golden after same-misreading fixtures passed.
        for l in 0..4 {
            let idx1 = block.qs[qs + 2 * l] as u32 | (((block.qh[qh] as u32) << (8 - 2 * l)) & 256);
            let idx2 =
                block.qs[qs + 2 * l + 1] as u32 | (((block.qh[qh] as u32) << (7 - 2 * l)) & 256);
            let g1 = grid_row(idx1);
            let g2 = grid_row(idx2);
            let sgn = block.signs[signs + l];
            for j in 0..4 {
                dst[y + j] =
                    db1 * f32::from(g1[j]) * if sgn & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                dst[y + j + 4] = db1
                    * f32::from(g2[j])
                    * if sgn & KMASK_IQ2XS[j + 4] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
            }
            y += 8;
        }
        qs += 8;
        signs += 4;
        for l in 0..4 {
            let idx1 =
                block.qs[qs + 2 * l] as u32 | (((block.qh[qh + 1] as u32) << (8 - 2 * l)) & 256);
            let idx2 = block.qs[qs + 2 * l + 1] as u32
                | (((block.qh[qh + 1] as u32) << (7 - 2 * l)) & 256);
            let g1 = grid_row(idx1);
            let g2 = grid_row(idx2);
            let sgn = block.signs[signs + l];
            for j in 0..4 {
                dst[y + j] =
                    db2 * f32::from(g1[j]) * if sgn & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                dst[y + j + 4] = db2
                    * f32::from(g2[j])
                    * if sgn & KMASK_IQ2XS[j + 4] != 0 {
                        -1.0
                    } else {
                        1.0
                    };
            }
            y += 8;
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

/// Dequantize a row of blocks (each 256 weights) into `dst`.
pub fn dequantize_row_iq3_s(src: &[BlockIq3S], dst: &mut [f32]) {
    for (block, out) in src.iter().zip(dst.as_chunks_mut::<QK_K>().0) {
        dequantize_block_iq3_s(block, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grid_table_shape_and_known_rows() {
        assert_eq!(IQ3S_GRID.len(), 512);
        // The C reads the u32's MEMORY BYTES (LSB first on every target this
        // crate ships): row 3 = 0x0101010b -> [0x0b, 1, 1, 1] = [11, 1, 1, 1].
        assert_eq!(grid_row(0), [1, 1, 1, 1]);
        assert_eq!(grid_row(3), [11, 1, 1, 1]);
    }

    /// A hand-built super-block pinning every decode decision: the scale
    /// nibble halves (+1/+2 offset law), the qh bit-8 lanes, the sign
    /// masks, the qs stride (16 indices per ib32 pair), and the HALVES
    /// law — db1 scales BOTH grids of the first sub-block, db2 BOTH of
    /// the second (the 4+4-interleave reading is wrong; the i1272
    /// real-file golden caught it).
    #[test]
    fn test_hand_built_block_decodes_to_the_upstream_formula() {
        let mut block = BlockIq3S {
            d: f16::from_f32(2.0).to_bits(),
            qs: [0; 64],
            qh: [0; 8],
            signs: [0; 32],
            scales: [0; 4],
        };
        // scales[0] = 0x23: low nibble 3 -> db1 = 2*(1+2*3) = 14.0,
        // high nibble 2 -> db2 = 2*(1+2*2) = 10.0.
        block.scales[0] = 0x23;
        // qs[0] = 3 -> grid row 3 = [1,1,1,11]; qs[1] = 0 -> [1,1,1,1].
        block.qs[0] = 3;
        // qh[0] bit0 set -> idx1 = 3 | 256 = 259; bit1 clear -> idx2 = 0.
        block.qh[0] = 0b0000_0001;
        // signs[0] = 0b0000_0011: y[0], y[1] negative; y[2..8] positive.
        block.signs[0] = 0b0000_0011;
        let mut out = [0.0f32; QK_K];
        dequantize_block_iq3_s(&block, &mut out);
        // First half, l = 0: qh[0] bit0 set -> idx1 = 3 | 256 = 259,
        // idx2 = 0 (bit1 clear). grid_row(259) = [3, 9, 9, 5],
        // grid_row(0) = [1, 1, 1, 1] (LSB-first memory bytes).
        // BOTH lanes scale by db1 = 14.0 in the first half.
        assert_eq!(out[0], 14.0 * -3.0); // sign bit 0 set
        assert_eq!(out[1], 14.0 * -9.0); // sign bit 1 set
        assert_eq!(out[2], 14.0 * 9.0); // bit 2 clear
        assert_eq!(out[3], 14.0 * 5.0);
        assert_eq!(out[4], 14.0); // grid2 lane, ALSO db1 (not db2)
        assert_eq!(out[7], 14.0);
        // l = 1 of the same half: qh lane (8-2) -> bit 2 of qh[0] (clear),
        // so idx1 = qs byte = 0 -> all ones; signs[0] bit lanes 2/3 clear.
        assert_eq!(out[8], 14.0);
        assert_eq!(out[12], 14.0); // grid2 lane, db1 again
        // Setting qh[0] bit 2 sends l=1's idx1 to row 256 (grid [7, 5, 9, 5])
        // with signs[0] bit 2 still clear -> positive 7·14.
        block.qh[0] = 0b0000_0100;
        dequantize_block_iq3_s(&block, &mut out);
        assert_eq!(grid_row(256), [7, 5, 9, 5]);
        assert_eq!(out[8], 14.0 * 7.0);
        // The SECOND half starts at y = 32 and scales BOTH lanes by
        // db2 = 10.0 (scales[0] high nibble) under qh[1] = 0, signs[1] = 0:
        assert_eq!(out[32], 10.0);
        assert_eq!(out[36], 10.0); // grid2 lane of the second half, db2
        // ...and the second half's l-groups read signs[4..8] (bytes 4+1 for l=1):
        block.signs[5] = 0b0000_0001;
        dequantize_block_iq3_s(&block, &mut out);
        assert_eq!(out[40], 10.0 * -1.0); // second half l=1, j=0
    }

    /// The 110-byte on-disk layout is the raw struct bytes (no padding).
    #[test]
    fn test_on_disk_layout_is_the_raw_struct_bytes() {
        let block = BlockIq3S {
            d: 0x3C00, // 1.0 in f16
            qs: [0; 64],
            qh: [0; 8],
            signs: [0; 32],
            scales: [0x11; 4],
        };
        let bytes: &[u8] = bytemuck::bytes_of(&block);
        assert_eq!(bytes.len(), 110);
        assert_eq!(&bytes[0..2], &[0x00, 0x3C]); // f16 LE
        assert_eq!(bytes[66], 0); // qh starts at 66 (2 + 64)
        assert_eq!(bytes[74], 0); // signs at 74
        assert_eq!(bytes[106], 0x11); // scales at 106

        let round: &BlockIq3S = bytemuck::from_bytes(bytes);
        let mut out = [0.0f32; QK_K];
        dequantize_block_iq3_s(round, &mut out);
        // scales 0x11 -> db = 1*(1+2*1) = 3.0; all indices 0, no signs.
        assert_eq!(out[0], 3.0);
        assert_eq!(out[255], 3.0);
    }

    /// A row of two blocks decodes sequentially.
    #[test]
    fn test_row_decodes_sequentially() {
        let blocks = [
            BlockIq3S {
                d: f16::from_f32(1.0).to_bits(),
                qs: [0; 64],
                qh: [0; 8],
                signs: [0; 32],
                scales: [0; 4],
            },
            BlockIq3S {
                d: f16::from_f32(2.0).to_bits(),
                qs: [0; 64],
                qh: [0; 8],
                signs: [0; 32],
                scales: [0xFF; 4],
            },
        ];
        let mut out = [0.0f32; 512];
        dequantize_row_iq3_s(&blocks, &mut out);
        // scales 0 -> db = 1*(1+0) = 1.0 (first block), 2*(1+2*15) = 62.0 (second).
        assert_eq!(out[0], 1.0);
        assert_eq!(out[256], 62.0);
    }
}

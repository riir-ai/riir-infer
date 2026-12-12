//! Issue 1243 T5-p1 — the scale-clip requant helper (Q6_K only, round 1).
//!
//! Per-super-block value-clip at `c ×` that super-block's max |value|,
//! then a same-format requant through the existing
//! [`quantize_row_q6_k`] encoder. Clipping an outlier super-block's
//! extreme values before the requant lets the block's sub-block scales
//! re-fit to the clipped distribution — the non-outlier weights get a
//! finer grid, at the cost of a bounded distortion on the clipped
//! outliers themselves (bounded by `(1 − c) × block-max` plus the
//! requant grid).
//!
//! Contract (the pinned preregistration, riir-infer issue 1243 T5-p0):
//! - `c = 1.0` is the round-trip control: the clip is a no-op, so
//!   `clip_requant(blocks, 1.0)` is byte-identical to a plain requant of
//!   the dequantized blocks (fixture-pinned).
//! - Q6_K only (round 1): other storage classes refuse at the caller.
//! - Deterministic: pure per-block function, sequential, no cross-block
//!   state (Issue-940: local folds only).
//!
//! Offline instrument — the clip rides the census lane's load seam, it
//! is never a serving path and never writes a GGUF.

use crate::family_census::Family;
use crate::quant::q6k::{BlockQ6K, QK_K, dequantize_row_q6_k, quantize_row_q6_k};
use bytemuck::Zeroable as _;

/// Clip each Q6_K super-block's dequantized values at `c ×` that
/// super-block's max |value|, then requantize same-format into `dst`.
///
/// `src` and `dst` must have the same length (the operation is per
/// super-block — no cross-block state). `c` must lie in `(0, 1]`.
pub fn clip_requant_q6_k(src: &[BlockQ6K], dst: &mut [BlockQ6K], c: f32) {
    assert!(
        c > 0.0 && c <= 1.0,
        "clip factor c must be in (0, 1], got {c}"
    );
    assert!(
        src.len() == dst.len(),
        "clip_requant: src/dst length mismatch ({} vs {})",
        src.len(),
        dst.len()
    );
    let mut vals = [0.0_f32; QK_K];
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        dequantize_row_q6_k(std::slice::from_ref(s), &mut vals);
        let mut max = 0.0_f32;
        for &v in &vals {
            let a = v.abs();
            if a > max {
                max = a;
            }
        }
        let ceiling = c * max;
        for v in vals.iter_mut() {
            *v = v.clamp(-ceiling, ceiling);
        }
        let mut one = [BlockQ6K::zeroed()];
        quantize_row_q6_k(&vals, &mut one);
        *d = one[0];
    }
}

/// The allocating form — a fresh patched copy of `blocks` at clip `c`.
pub fn clip_requant_q6_k_vec(blocks: &[BlockQ6K], c: f32) -> Vec<BlockQ6K> {
    let mut out = vec![BlockQ6K::zeroed(); blocks.len()];
    clip_requant_q6_k(blocks, &mut out, c);
    out
}

/// A parsed `RIIR_QWEN38_SCALE_CLIP` arming: which families clip, at
/// which factor.
///
/// Grammar: a comma-separated `family=c` list over the
/// [`family_census::Family`] slugs (the codebase's census vocabulary —
/// the preregistration's tensor-vocabulary names translate 1:1:
/// `attn_qkv`→`gdn_qkv`, `ssm_out`→`gdn_out`, `attn_output`→`attn_out`).
/// Strict: unknown slugs, out-of-range factors (`(0, 1]`), empty
/// entries and duplicate families all refuse — an ambiguous or
/// ineffective arm is a false-green class.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipSpec {
    entries: Vec<(Family, f32)>,
}

impl ClipSpec {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let mut entries: Vec<(Family, f32)> = Vec::new();
        for part in raw.split(',') {
            let part = part.trim();
            let (slug, c_raw) = part
                .split_once('=')
                .ok_or_else(|| format!("scale_clip: entry '{part}' is not family=c"))?;
            let slug = slug.trim();
            let c_raw = c_raw.trim();
            let family = Family::parse(slug).ok_or_else(|| {
                format!("scale_clip: unknown family slug '{slug}' (see family_census::Family::ALL)")
            })?;
            let c: f32 = c_raw
                .parse()
                .map_err(|_| format!("scale_clip: factor '{c_raw}' for {slug} is not f32"))?;
            if !(c > 0.0 && c <= 1.0) {
                return Err(format!(
                    "scale_clip: factor {c} for {slug} out of range — must be in (0, 1]"
                ));
            }
            if entries.iter().any(|(f, _)| *f == family) {
                return Err(format!("scale_clip: family {slug} armed twice"));
            }
            entries.push((family, c));
        }
        if entries.is_empty() {
            return Err(
                "scale_clip: empty arming (set the env to a family=c csv, or unset it)".into(),
            );
        }
        Ok(Self { entries })
    }

    /// The clip factor for a tensor name, if the name classifies into an
    /// armed family. Unclassifiable names default-deny (never guess —
    /// the family_census law).
    pub fn c_for_name(&self, tensor_name: &str) -> Option<f32> {
        let classified = crate::family_census::classify(tensor_name)?;
        self.c_for_family(classified.family)
    }

    /// The clip factor armed for a family, if any.
    pub fn c_for_family(&self, family: Family) -> Option<f32> {
        self.entries
            .iter()
            .find(|(f, _)| *f == family)
            .map(|(_, c)| *c)
    }

    /// Whether the family is armed at all.
    pub fn targets(&self, family: Family) -> bool {
        self.c_for_family(family).is_some()
    }

    /// The armed (family, factor) pairs, spec order.
    pub fn entries(&self) -> &[(Family, f32)] {
        &self.entries
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::q6k::dequantize_row_q6_k;

    /// A deterministic LCG row (the q6k test fixture's shape): values in
    /// ±8 with one planted 100× outlier super-block.
    fn synthetic_row(n: usize) -> Vec<f32> {
        let mut s: u64 = 0x1243_5CA1_E000_0001;
        let mut row = vec![0.0_f32; n];
        for v in row.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = (((s >> 33) as i32 % 1600) as f32) / 100.0;
        }
        // Planted outliers in super-block 1: two extreme values the clip
        // must pull in.
        row[QK_K + 3] = 640.0;
        row[QK_K + 130] = -480.0;
        row
    }

    fn blocks_bytes(b: &[BlockQ6K]) -> &[u8] {
        bytemuck::cast_slice(b)
    }

    /// Gate 1 (the prereg's round-trip control): clip at c = 1.0 is a
    /// no-op clip, so the result is byte-identical to a plain requant of
    /// the dequantized blocks — the clip machinery adds zero distortion
    /// and routes through the SAME encoder as the plain requant.
    #[test]
    fn clip_c1_roundtrip_is_plain_requant() {
        let row = synthetic_row(2 * QK_K);
        let mut a = vec![BlockQ6K::zeroed(); 2];
        quantize_row_q6_k(&row, &mut a);

        let mut b = vec![BlockQ6K::zeroed(); 2];
        clip_requant_q6_k(&a, &mut b, 1.0);

        // Plain requant of the dequantized blocks:
        let mut deq = vec![0.0_f32; 2 * QK_K];
        dequantize_row_q6_k(&a, &mut deq);
        let mut c = vec![BlockQ6K::zeroed(); 2];
        quantize_row_q6_k(&deq, &mut c);

        assert_eq!(
            blocks_bytes(&b),
            blocks_bytes(&c),
            "clip(c=1.0) must byte-match a plain requant of the dequantized blocks"
        );
    }

    /// Gate 2 (the prereg's bounded-error assertion): at c < 1 the
    /// dequantized result respects the clip ceiling (plus a small
    /// requant-fit overshoot) and the planted outliers are pulled in.
    #[test]
    fn clip_c_below_one_bounds_error() {
        let row = synthetic_row(2 * QK_K);
        let mut a = vec![BlockQ6K::zeroed(); 2];
        quantize_row_q6_k(&row, &mut a);

        let clip = 0.5_f32;
        let b = clip_requant_q6_k_vec(&a, clip);

        let mut da = vec![0.0_f32; 2 * QK_K];
        dequantize_row_q6_k(&a, &mut da);
        let mut db = vec![0.0_f32; 2 * QK_K];
        dequantize_row_q6_k(&b, &mut db);

        // Per-super-block max of the ORIGINAL blocks (the ceiling source).
        let mut ceiling_of_block1 = 0.0_f32;
        for sb in 0..2 {
            let base = sb * QK_K;
            let block_max = da[base..base + QK_K]
                .iter()
                .fold(0.0_f32, |m, &v| m.max(v.abs()));
            let ceiling = clip * block_max;
            if sb == 1 {
                ceiling_of_block1 = ceiling;
            }
            // The requant fit may overshoot the ceiling slightly (LSQ
            // scale fit, ±9-step search): 5% + the grid epsilon.
            let bound = ceiling * 1.05 + 1e-3;
            for (i, &v) in db[base..base + QK_K].iter().enumerate() {
                assert!(
                    v.abs() <= bound,
                    "sb{sb} v[{i}] = {v} exceeds the clip bound {bound} (ceiling {ceiling})"
                );
            }
        }
        // The planted outliers move toward the super-block ceiling: the
        // +640 outlier (this block's max) is pulled in decisively (to
        // ≈ c × block-max); the −480 one (same super-block) clamps to the
        // SAME ceiling — per-super-block semantics, both bounded by it.
        assert!(
            db[QK_K + 3].abs() < da[QK_K + 3].abs() * 0.6,
            "block-max outlier not clipped: {} -> {}",
            da[QK_K + 3],
            db[QK_K + 3]
        );
        assert!(
            db[QK_K + 130].abs() < da[QK_K + 130].abs(),
            "in-block outlier not pulled to the ceiling: {} -> {}",
            da[QK_K + 130],
            db[QK_K + 130]
        );
        assert!(
            (db[QK_K + 130].abs() - ceiling_of_block1).abs() <= ceiling_of_block1 * 0.1,
            "in-block outlier should land at the super-block ceiling: {} vs ceiling {}",
            db[QK_K + 130].abs(),
            ceiling_of_block1
        );
    }

    #[test]
    #[should_panic(expected = "clip factor c must be in (0, 1]")]
    fn clip_rejects_zero_c() {
        let blocks = [BlockQ6K::zeroed()];
        let mut dst = [BlockQ6K::zeroed()];
        clip_requant_q6_k(&blocks, &mut dst, 0.0);
    }

    #[test]
    #[should_panic(expected = "clip factor c must be in (0, 1]")]
    fn clip_rejects_c_above_one() {
        let blocks = [BlockQ6K::zeroed()];
        let mut dst = [BlockQ6K::zeroed()];
        clip_requant_q6_k(&blocks, &mut dst, 1.2);
    }

    /// Determinism: the same blocks + the same c produce the same bytes
    /// (pure per-block function — Issue-940 local folds only).
    #[test]
    fn clip_is_deterministic() {
        let row = synthetic_row(2 * QK_K);
        let mut a = vec![BlockQ6K::zeroed(); 2];
        quantize_row_q6_k(&row, &mut a);
        let b1 = clip_requant_q6_k_vec(&a, 0.8);
        let b2 = clip_requant_q6_k_vec(&a, 0.8);
        assert_eq!(blocks_bytes(&b1), blocks_bytes(&b2));
    }

    /// Gate 3 (family-mask routing): strict parse + classify routing —
    /// armed families admit their tensors, un-armed classify to None,
    /// unclassifiable names default-deny.
    #[test]
    fn clip_spec_parse_and_routing() {
        let spec = ClipSpec::parse("gdn_qkv=0.9, ffn_down=0.8").expect("csv parses");
        assert_eq!(spec.entries().len(), 2);
        assert_eq!(spec.c_for_family(Family::GdnQkv), Some(0.9));
        assert_eq!(spec.c_for_family(Family::FfnDown), Some(0.8));
        assert_eq!(spec.c_for_family(Family::AttnGate), None);
        // Routing through real qwen35 tensor names.
        assert_eq!(spec.c_for_name("blk.3.attn_qkv.weight"), Some(0.9));
        assert_eq!(spec.c_for_name("blk.7.ffn_down.weight"), Some(0.8));
        assert_eq!(spec.c_for_name("blk.7.ffn_up.weight"), None);
        assert_eq!(spec.c_for_name("blk.3.attn_gate.weight"), None);
        // Unclassifiable names default-deny.
        assert_eq!(spec.c_for_name("some.foreign.tensor.weight"), None);

        // Strict refusals.
        assert!(ClipSpec::parse("nope=0.9").is_err(), "unknown slug");
        assert!(ClipSpec::parse("gdn_qkv=1.2").is_err(), "c out of range");
        assert!(ClipSpec::parse("gdn_qkv=0").is_err(), "c=0 refused");
        assert!(ClipSpec::parse("gdn_qkv").is_err(), "missing =c");
        assert!(
            ClipSpec::parse("gdn_qkv=0.9,gdn_qkv=0.8").is_err(),
            "duplicate"
        );
        assert!(ClipSpec::parse("  ").is_err(), "empty arming");
        assert!(ClipSpec::parse("").is_err(), "empty arming");
    }
}

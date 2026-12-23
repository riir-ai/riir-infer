//! The LAYAMASK1 mask artifact + the Wanda-class unit saliency
//! (riir-train Issue 782 T2.2 / Plan 771 artifact P2).
//!
//! Per FFN GLU unit `i ∈ [0, I)` — the unit owns fused-`wi` rows
//! `{i, I+i}` (row `i` is the gelu'd input half, row `I+i` the gate
//! half — `ops::glu_gelu_gate_rows`' split) and `mlp_wo` column `i` —
//! the unit score ranks by the Wanda-class entry saliency
//! `|w_ij| · sqrt(acc_j / tokens)` (kinship:
//! `riir-infer/src/adapter/wanda.rs` IWANDA1 — the SAME formula and the
//! SAME f64 order-pinned fold discipline; that substrate is qwen-bound
//! through `HybridForwardScratch`, the laya tensors ride the pairs
//! artifact, so this is kinship-cited, never forked). The unit score
//! aggregates the unit's two `wi` rows and scales by the unit's output
//! gain `‖mlp_wo[:, i]‖₂` — the path-product form: the unit's response
//! to typical inputs (`wi` half) times how loudly it writes back into
//! the residual (`wo` half).
//!
//! DETERMINISM LAW (Issue 940): the `acc_j` fold is sequential ascending
//! position order, plain f64 adds (the caller's half — this module
//! receives the finished accumulator); the unit sum is sequential
//! ascending `j`, per-`j` the input-half entry then the gate-half entry,
//! f32 products widened once to f64; the `wo` column norm is sequential
//! ascending `k` in f64. Equal unit scores: the HIGHER unit index is
//! masked first (lower index survives) — the pinned tie rule, so the
//! bitset rebuilds byte-identically on any box.
//!
//! The artifact (`LAYAMASK1\x01`) carries per layer BOTH the bitset at
//! the requested τ AND the ranked scores, so any τ can be re-sliced
//! without re-running the saliency (the G5 byte table's re-pricing
//! half). Bit polarity: bit set = unit MASKED (frozen-zero rows/column,
//! not stored); survivors are zero bits.
//!
//! Pure math + codec — no forward, no backend, no I/O; the `laya-mask`
//! bin (this crate, feature `twt_profile`) wires the pairs artifact and
//! the checkpoint. OFFLINE calibration tooling — never a serving path.

use std::cmp::Ordering;

/// The mask artifact magic (the `LAYAPAIR1\x01` shape, M for mask).
pub const MASK_MAGIC: &[u8; 10] = b"LAYAMASK1\x01";
pub const MASK_FORMAT_VERSION: u32 = 1;

/// The pinned unit-score formula — this exact string rides every
/// artifact header so the consumer reads the semantics from the bytes.
pub const UNIT_SCORE_FORMULA: &str = "unit_score_i = (sum_{j<d} f32(|wi[i,j]|*cn_j + |wi[i+I,j]|*cn_j) widened f64) \
     * sqrt(sum_{k<d} (mlp_wo[k,i] as f64)^2); \
     cn_j = sqrt(acc_j / tokens), acc_j = sum_positions x_j^2, \
     x = layer_norm_nobias(mid, mlp_norm, eps)";

/// The per-column RMS input norm `sqrt(acc_j / tokens)` — the IWANDA1
/// kinship's `column_norms`, mirror-exact (`tokens.max(1)` guard, f64
/// division then sqrt, one f32 narrowing per entry).
#[must_use]
pub fn column_norms(acc: &[f64], tokens: u64) -> Vec<f32> {
    let n = tokens.max(1) as f64;
    acc.iter().map(|a| (a / n).sqrt() as f32).collect()
}

/// The per-unit scores (ascending unit index), `Err` naming the first
/// non-finite unit. Fold orders pinned in the module doc — see
/// [`UNIT_SCORE_FORMULA`].
///
/// # Errors
/// Shape asserts (extents) panic per the ops module's convention; a
/// non-finite product or score is a typed `Err`.
pub fn unit_scores(
    wi: &[f32],
    mlp_wo: &[f32],
    colnorm: &[f32],
    d: usize,
    i_sz: usize,
) -> Result<Vec<f64>, String> {
    assert_eq!(wi.len(), 2 * i_sz * d, "wi extent");
    assert_eq!(mlp_wo.len(), d * i_sz, "mlp_wo extent");
    assert_eq!(colnorm.len(), d, "colnorm extent");
    let mut scores = Vec::with_capacity(i_sz);
    for i in 0..i_sz {
        // Ascending j; per j the input-half entry (row i) then the
        // gate-half entry (row I+i); the f32 pair product is widened to
        // f64 once per j.
        let mut wi_sum = 0.0f64;
        for j in 0..d {
            let cn = colnorm[j];
            let p_in = wi[i * d + j].abs() * cn;
            let p_gate = wi[(i_sz + i) * d + j].abs() * cn;
            wi_sum += f64::from(p_in + p_gate);
        }
        // Ascending k in f64 — the output-gain half.
        let mut wo_sq = 0.0f64;
        for k in 0..d {
            let w = f64::from(mlp_wo[k * i_sz + i]);
            wo_sq += w * w;
        }
        let score = wi_sum * wo_sq.sqrt();
        if !score.is_finite() {
            return Err(format!("unit {i}: non-finite score ({score})"));
        }
        scores.push(score);
    }
    Ok(scores)
}

/// A selected mask: the packed bitset plus how many units it masks.
#[derive(Debug)]
pub struct MaskBitset {
    /// `ceil(n / 64)` u64 words, little-endian on the wire; bit `k`
    /// (word `k / 64`, bit `k % 64`) set = unit `k` MASKED.
    pub words: Vec<u64>,
    pub masked_count: usize,
}

/// Rank ascending by score (tie: higher unit index first), mask the
/// lowest `round(tau · n)` units. Deterministic: the sort key is a
/// total order (score, then distinct indices), so stability is moot.
///
/// # Errors
/// Non-finite/`tau` outside (0, 1), empty scores, a zero or whole mask.
pub fn select_mask(scores: &[f64], tau: f64) -> Result<MaskBitset, String> {
    if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
        return Err(format!("tau {tau} outside (0, 1)"));
    }
    if scores.is_empty() {
        return Err("empty scores".to_string());
    }
    for (i, s) in scores.iter().enumerate() {
        if !s.is_finite() {
            return Err(format!("unit {i}: non-finite score ({s})"));
        }
    }
    let n = scores.len();
    let count = (tau * n as f64).round() as usize;
    if count == 0 {
        return Err(format!(
            "tau {tau} rounds to 0 masked units of {n} — raise tau"
        ));
    }
    if count >= n {
        return Err(format!("tau {tau} masks all {n} units — lower tau"));
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(Ordering::Equal)
            .then(b.cmp(&a))
    });
    let mut words = vec![0u64; n.div_ceil(64)];
    for &i in &order[..count] {
        words[i / 64] |= 1u64 << (i % 64);
    }
    Ok(MaskBitset {
        words,
        masked_count: count,
    })
}

/// One layer's mask record for [`build_mask_bytes`].
pub struct LayerMask<'a> {
    pub words: &'a [u64],
    pub scores: &'a [f64],
}

/// BLAKE3 over the exact weight tensors the saliency read — the
/// checkpoint-identity half of the artifact header (identity from
/// METADATA, never filename). Fold order: layers ascending, per layer
/// the fused `wi` f32-as-bits LE then `mlp_wo` f32-as-bits LE.
#[must_use]
pub fn weights_digest<'a>(layers: impl IntoIterator<Item = (&'a [f32], &'a [f32])>) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    let mut scratch: Vec<u8> = Vec::with_capacity(64 * 1024);
    for (wi, wo) in layers {
        fold_f32_le(&mut h, wi, &mut scratch);
        fold_f32_le(&mut h, wo, &mut scratch);
    }
    *h.finalize().as_bytes()
}

fn fold_f32_le(h: &mut blake3::Hasher, vals: &[f32], scratch: &mut Vec<u8>) {
    scratch.clear();
    scratch.reserve(vals.len() * 4);
    for v in vals {
        scratch.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    h.update(scratch);
}

/// The canonical artifact: magic + u32 LE header length + JSON header +
/// per layer (bitset words u64 LE, then unit scores f64 LE).
#[must_use]
pub fn build_mask_bytes(header: &serde_json::Value, layers: &[LayerMask<'_>]) -> Vec<u8> {
    let header_bytes = serde_json::to_vec(header).expect("mask header serializes");
    let mut out = Vec::new();
    out.extend_from_slice(MASK_MAGIC);
    out.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for l in layers {
        for w in l.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for s in l.scores {
            out.extend_from_slice(&s.to_le_bytes());
        }
    }
    out
}

/// One layer's parsed mask record: the packed bitset words + the unit
/// scores (both in ascending unit order).
pub type LayerRecord = (Vec<u64>, Vec<f64>);

/// The artifact reader — the roundtrip half for the gate test and the
/// refit-side cross-check. Returns the parsed header and the per-layer
/// [`LayerRecord`]s; refuses a wrong magic, a short/truncated body, or
/// trailing bytes (the layout is exact, never best-effort).
///
/// # Errors
/// Typed `String` refusals naming the violated check.
pub fn read_mask_bytes(bytes: &[u8]) -> Result<(serde_json::Value, Vec<LayerRecord>), String> {
    if bytes.len() < MASK_MAGIC.len() + 4 {
        return Err(format!(
            "{} bytes: shorter than the fixed header",
            bytes.len()
        ));
    }
    if &bytes[..MASK_MAGIC.len()] != MASK_MAGIC {
        return Err("bad magic (not LAYAMASK1\\x01)".to_string());
    }
    let header_len = u32::from_le_bytes(
        bytes[MASK_MAGIC.len()..MASK_MAGIC.len() + 4]
            .try_into()
            .expect("4 bytes"),
    ) as usize;
    let body_at = MASK_MAGIC.len() + 4;
    if bytes.len() < body_at + header_len {
        return Err("truncated header".to_string());
    }
    let header: serde_json::Value = serde_json::from_slice(&bytes[body_at..body_at + header_len])
        .map_err(|e| format!("header json: {e}"))?;
    let d = header
        .get("d")
        .and_then(serde_json::Value::as_u64)
        .ok_or("header: no d")? as usize;
    let i_sz = header
        .get("intermediate")
        .and_then(serde_json::Value::as_u64)
        .ok_or("header: no intermediate")? as usize;
    let layers = header
        .get("layers")
        .and_then(serde_json::Value::as_u64)
        .ok_or("header: no layers")? as usize;
    let words_per_layer = i_sz.div_ceil(64);
    let layer_bytes = (words_per_layer + i_sz) * 8;
    let expect = body_at + header_len + layers * layer_bytes;
    if bytes.len() != expect {
        return Err(format!(
            "body extent {} != expected {expect} (layers {layers}, words {words_per_layer}, scores {i_sz})",
            bytes.len()
        ));
    }
    let mut records = Vec::with_capacity(layers);
    let mut at = body_at + header_len;
    for _ in 0..layers {
        let mut words = Vec::with_capacity(words_per_layer);
        for _ in 0..words_per_layer {
            words.push(u64::from_le_bytes(
                bytes[at..at + 8].try_into().expect("8 bytes"),
            ));
            at += 8;
        }
        let mut scores = Vec::with_capacity(i_sz);
        for _ in 0..i_sz {
            scores.push(f64::from_le_bytes(
                bytes[at..at + 8].try_into().expect("8 bytes"),
            ));
            at += 8;
        }
        records.push((words, scores));
    }
    if d == 0 {
        return Err("header: d is 0".to_string());
    }
    Ok((header, records))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_norms_mirror_the_wanda_kinship() {
        // sqrt(mean of squares) per column; tokens.max(1) guard.
        let acc = [8.0f64, 2.0];
        let cn = column_norms(&acc, 2);
        assert_eq!(
            cn,
            vec![
                (8.0f64 / 2.0f64).sqrt() as f32,
                (2.0f64 / 2.0f64).sqrt() as f32
            ]
        );
        let one = column_norms(&[5.0], 0);
        assert_eq!(one, vec![(5.0f64).sqrt() as f32]);
    }

    #[test]
    fn unit_scores_known_answer_and_half_symmetry() {
        let d = 2usize;
        let i_sz = 2usize;
        // wi [2I, d] row-major: rows = [in0, in1, gate0, gate1].
        let wi = vec![1.0f32, 2.0, 0.5, 0.0, 3.0, 1.0, 0.0, 4.0];
        // mlp_wo [d, I]: (k, i) at k*I + i.
        let wo = vec![1.0f32, 2.0, 3.0, 4.0];
        let cn = vec![2.0f32, 0.5];
        let scores = unit_scores(&wi, &wo, &cn, d, i_sz).expect("scores");
        // unit0: j0 (|1|*2 + |3|*2)=8.0, j1 (|2|*.5 + |1|*.5)=1.5 → 9.5;
        // wo col0 = [1, 3] → sqrt(10).
        let e0 = 9.5f64 * 10.0f64.sqrt();
        // unit1: j0 (|0.5|*2 + 0)=1.0, j1 (0 + |4|*.5)=2.0 → 3.0;
        // wo col1 = [2, 4] → sqrt(20).
        let e1 = 3.0f64 * 20.0f64.sqrt();
        assert_eq!(scores, vec![e0, e1]);
        // Swapping the input/gate halves is score-invariant (the unit
        // aggregates both halves symmetrically).
        let mut swapped = wi.clone();
        swapped[..2].clone_from_slice(&wi[4..6]);
        swapped[4..6].clone_from_slice(&wi[..2]);
        swapped[2..4].clone_from_slice(&wi[6..8]);
        swapped[6..8].clone_from_slice(&wi[2..4]);
        let s2 = unit_scores(&swapped, &wo, &cn, d, i_sz).expect("scores");
        assert_eq!(scores, s2, "half swap must not move a unit score");
    }

    #[test]
    fn unit_scores_refuses_non_finite() {
        let d = 1usize;
        let i_sz = 1usize;
        let wi = vec![f32::INFINITY, 1.0];
        let wo = vec![1.0f32];
        let cn = vec![1.0f32];
        let err = unit_scores(&wi, &wo, &cn, d, i_sz).expect_err("inf refused");
        assert!(err.contains("non-finite"), "{err}");
    }

    #[test]
    fn select_mask_ranks_and_breaks_ties_high_index_first() {
        // Tie at the lowest score: unit 2 masks, unit 0 survives.
        let sel = select_mask(&[1.0, 2.0, 1.0], 1.0 / 3.0).expect("mask");
        assert_eq!(sel.masked_count, 1);
        assert_eq!(sel.words, vec![0b100u64]);
        // Ascending rank across a word boundary: n=70, mask {0, 69}.
        let mut scores = vec![5.0f64; 70];
        scores[0] = 1.0;
        scores[69] = 1.5;
        let sel = select_mask(&scores, 2.0 / 70.0).expect("mask");
        assert_eq!(sel.masked_count, 2);
        assert_eq!(sel.words.len(), 2);
        assert_eq!(sel.words[0], 1u64);
        assert_eq!(sel.words[1], 1u64 << 5);
        // Survivors are the zero bits.
        assert_eq!(sel.words[1] & !(1u64 << 5), 0);
    }

    #[test]
    fn select_mask_refuses_degenerate_requests() {
        assert!(select_mask(&[], 0.5).is_err());
        assert!(select_mask(&[1.0], 0.0).is_err());
        assert!(select_mask(&[1.0], 1.0).is_err());
        assert!(select_mask(&[1.0], f64::NAN).is_err());
        // round(tau·n) == 0
        assert!(select_mask(&[1.0, 2.0, 3.0], 0.1).is_err());
        // round(tau·n) == n
        assert!(select_mask(&[1.0, 2.0, 3.0], 0.99).is_err());
        // NaN score refused by name
        let err = select_mask(&[1.0, f64::NAN], 0.5).expect_err("nan");
        assert!(err.contains("non-finite"), "{err}");
    }

    #[test]
    fn artifact_roundtrips_and_refuses_damage() {
        let header = serde_json::json!({
            "format_version": MASK_FORMAT_VERSION,
            "d": 2, "intermediate": 70, "layers": 2,
            "unit_score_formula": UNIT_SCORE_FORMULA,
        });
        let words_a = [0b101u64, 1u64 << 6];
        let scores_a: Vec<f64> = (0..70).map(|i| 1.0 + i as f64 * 0.01).collect();
        let words_b = [0u64, 1u64 << 63];
        let scores_b: Vec<f64> = (0..70).map(|i| 0.25 + i as f64 * 0.01).collect();
        let bytes = build_mask_bytes(
            &header,
            &[
                LayerMask {
                    words: &words_a,
                    scores: &scores_a,
                },
                LayerMask {
                    words: &words_b,
                    scores: &scores_b,
                },
            ],
        );
        let (h2, recs) = read_mask_bytes(&bytes).expect("roundtrip");
        assert_eq!(h2, header);
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].0, words_a);
        assert_eq!(recs[0].1, scores_a);
        assert_eq!(recs[1].0, words_b);
        assert_eq!(recs[1].1, scores_b);
        assert_eq!(recs[0].1.len(), 70);
        assert_eq!(recs[0].0.len(), 2);
        // Determinism: same inputs → identical bytes.
        let again = build_mask_bytes(
            &header,
            &[
                LayerMask {
                    words: &words_a,
                    scores: &scores_a,
                },
                LayerMask {
                    words: &words_b,
                    scores: &scores_b,
                },
            ],
        );
        assert_eq!(bytes, again);
        // Damage arms.
        assert!(read_mask_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(read_mask_bytes(b"XXXXXXXX\x01\x00\x00\x00\x00").is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(read_mask_bytes(&trailing).is_err());
    }

    #[test]
    fn weights_digest_is_order_pinned_and_deterministic() {
        let l0 = (vec![1.0f32, 2.0], vec![3.0f32]);
        let l1 = (vec![4.0f32, 5.0], vec![6.0f32]);
        let a = weights_digest([
            (l0.0.as_slice(), l0.1.as_slice()),
            (l1.0.as_slice(), l1.1.as_slice()),
        ]);
        let b = weights_digest([
            (l0.0.as_slice(), l0.1.as_slice()),
            (l1.0.as_slice(), l1.1.as_slice()),
        ]);
        assert_eq!(a, b, "same fold → same digest");
        let swapped = weights_digest([
            (l1.0.as_slice(), l1.1.as_slice()),
            (l0.0.as_slice(), l0.1.as_slice()),
        ]);
        assert_ne!(a, swapped, "layer order is load-bearing");
        // A one-entry weight change moves the digest.
        let l0b = (vec![1.0f32, 2.5], vec![3.0f32]);
        let c = weights_digest([
            (l0b.0.as_slice(), l0b.1.as_slice()),
            (l1.0.as_slice(), l1.1.as_slice()),
        ]);
        assert_ne!(a, c);
    }

    #[test]
    fn full_pipeline_determinism_two_runs_bit_identical() {
        // scores → select → artifact bytes, twice, byte-identical.
        let scores: Vec<f64> = (0..129).map(|i| ((i * 37) % 97) as f64 / 97.0).collect();
        let run = || {
            let sel = select_mask(&scores, 0.5).expect("mask");
            let header = serde_json::json!({"d": 4, "intermediate": 129, "layers": 1});
            build_mask_bytes(
                &header,
                &[LayerMask {
                    words: &sel.words,
                    scores: &scores,
                }],
            )
        };
        assert_eq!(run(), run());
    }
}

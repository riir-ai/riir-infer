//! Plan 645 P4c slices 2+3 — the 9-heads composition (`WeaveModel::_finalize_heads`,
//! `keltokhy/weave` @ `e7641e6f`, `src/weave/model.py` L2766-2960) with full
//! `PhrasePairCrossScorer` and `IntrinsicPairBranch` delta wiring + link
//! calibration (`calibrate_link_nm_logits`, `model.py` L2025-2029).

use super::feedback::intrinsic_compute_signed_deltas;
use super::pairformer::{gelu_erf, layernorm, linear, linear_bias};
use super::types::{
    CHOO_SIOW_ITERS, IntrinsicOutput, PAIR_DIM, PairScores, PairformerOutput, PhraseOutput,
    WeaveHeadWeights,
};
use super::{apply_signed_calibration, choo_siow_log_matching};

/// Backwards-compatible P4c slice-2 entrypoint (`phrase_out = None`,
/// `intrinsic_out = None`, all items valid).
pub fn compose_pair_scores(
    w: &WeaveHeadWeights,
    pf: &PairformerOutput,
    header_state: &[f32],
    item_states: &[Vec<f32>],
    pair_hints: &[Vec<i32>],
    hidden: usize,
) -> PairScores {
    compose_pair_scores_with_extras(
        w,
        pf,
        header_state,
        item_states,
        pair_hints,
        hidden,
        None,
        None,
        None,
    )
}

/// Full P4c slice-3 heads composition (`WeaveModel::_finalize_heads`, batch=1):
/// wires `phrase_out` (`phrase_pres_logit`, `phrase_sign_logit`) and
/// `intrinsic_out` (`compute_signed_deltas`) into `edge_pres_logits` and
/// `edge_sign_logits` before signed calibration, computes the exact scalar
/// block DEC curl ratio (`model.py` L2850-2856), and applies all linear biases.
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
pub fn compose_pair_scores_with_extras(
    w: &WeaveHeadWeights,
    pf: &PairformerOutput,
    header_state: &[f32],
    item_states: &[Vec<f32>],
    pair_hints: &[Vec<i32>],
    hidden: usize,
    phrase_out: Option<&PhraseOutput>,
    intrinsic_out: Option<&IntrinsicOutput>,
    item_mask_opt: Option<&[bool]>,
) -> PairScores {
    let n = item_states.len();
    let c = PAIR_DIM;
    let d = hidden;
    let item_mask: Vec<bool> = match item_mask_opt {
        Some(m) => m.to_vec(),
        None => vec![true; n],
    };

    // cos_mat: L2-normalized item states' cosine (f32, dtype law).
    let mut norms = vec![0.0f32; n];
    for i in 0..n {
        norms[i] = (item_states[i].iter().map(|v| v * v).sum::<f32>())
            .sqrt()
            .max(1e-12);
    }
    let cos_mat = |i: usize, j: usize| -> f32 {
        let dot: f32 = item_states[i]
            .iter()
            .zip(item_states[j].iter())
            .map(|(x, y)| x * y)
            .sum();
        dot / (norms[i] * norms[j])
    };

    // Hint-cos 5-feature stack (model.py L2785-2805).
    let mut yes_m = vec![vec![false; n]; n];
    let mut no_m = vec![vec![false; n]; n];
    for i in 0..n {
        for j in 0..n {
            if !(item_mask[i] && item_mask[j] && i != j) {
                continue;
            }
            let h = pair_hints[i][j];
            if h == 1 {
                yes_m[i][j] = true;
            }
            if h == 2 || h == 3 {
                no_m[i][j] = true;
            }
        }
    }
    let cnt_yes: f32 = yes_m
        .iter()
        .map(|r| r.iter().filter(|&&b| b).count())
        .sum::<usize>() as f32;
    let cnt_no: f32 = no_m
        .iter()
        .map(|r| r.iter().filter(|&&b| b).count())
        .sum::<usize>() as f32;
    let has_yes = (cnt_yes > 0.0) as u32 as f32;
    let has_no = (cnt_no > 0.0) as u32 as f32;
    let has_hints = ((cnt_yes + cnt_no) > 0.0) as u32 as f32;
    let mu_yes_cos = if cnt_yes > 0.0 {
        let mut s = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                if yes_m[i][j] {
                    s += cos_mat(i, j);
                }
            }
        }
        s / cnt_yes.max(1.0)
    } else {
        0.0
    };
    let mu_no_cos = if cnt_no > 0.0 {
        let mut s = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                if no_m[i][j] {
                    s += cos_mat(i, j);
                }
            }
        }
        s / cnt_no.max(1.0)
    } else {
        0.0
    };
    let delta_cos = has_yes * mu_yes_cos - has_no * mu_no_cos;
    let cos_hint_feats = [
        mu_yes_cos * has_yes,
        mu_no_cos * has_no,
        delta_cos,
        has_yes,
        has_no,
    ];
    let mut hc_mod = [0.0f32; 4];
    {
        let mut h1 = vec![0.0f32; 32];
        linear_bias(
            &mut h1,
            &w.hint_cos_mod.w1,
            Some(&w.hint_cos_mod.b1),
            &cos_hint_feats,
            32,
            5,
        );
        for (o, v) in h1.iter_mut().enumerate() {
            *v = gelu_erf(*v + 0.0);
            let _ = o;
        }
        // Bias added above in linear_bias; wait: gelu_erf must run AFTER bias!
        // Recompute cleanly:
        crate::types::matmul(&mut h1, &w.hint_cos_mod.w1, &cos_hint_feats, 32, 5);
        for (o, v) in h1.iter_mut().enumerate() {
            *v = gelu_erf(*v + w.hint_cos_mod.b1[o]);
        }
        linear_bias(
            &mut hc_mod,
            &w.hint_cos_mod.w2,
            Some(&w.hint_cos_mod.b2),
            &h1,
            4,
            32,
        );
    }
    let same_scale_eff = w.same_cos_scale * (1.0 + has_hints * hc_mod[0].tanh());
    let same_bias_eff = w.same_cos_bias + has_hints * hc_mod[1];
    let link_scale_eff = w.link_cos_scale * (1.0 + has_hints * hc_mod[2].tanh());
    let link_bias_eff = w.link_cos_bias + has_hints * hc_mod[3];

    // same: 0.5*(raw + raw^T) + same_scale_eff*cos + same_bias_eff + sym(sub_direct_delta).
    let mut raw_same = vec![vec![0.0f32; n]; n];
    let mut o = [0.0f32; 1];
    for i in 0..n {
        for j in 0..n {
            linear_bias(&mut o, &w.head_same.0, Some(&w.head_same.1), &pf.z[i][j], 1, c);
            raw_same[i][j] = o[0];
        }
    }
    let mut sub_delta = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut lin_o = [0.0f32; 1];
            linear(
                &mut lin_o,
                &w.hint_subspace_direct_lin,
                &pf.sub_feat[i][j],
                1,
                64,
            );
            sub_delta[i][j] =
                w.hint_subspace_direct_scale * pf.direct_sub_score[i][j] + lin_o[0];
        }
    }
    let mut same_logits = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let sym = 0.5 * (raw_same[i][j] + raw_same[j][i]);
            let sd = 0.5 * (sub_delta[i][j] + sub_delta[j][i]);
            same_logits[i][j] = sym + same_scale_eff * cos_mat(i, j) + same_bias_eff + sd;
        }
    }

    // Order branch (`meta.json` pins `order_block_center = false`, model.py L2826-2845).
    let mut hh_n = header_state.to_vec();
    layernorm(&mut hh_n, &w.order_norm.0, &w.order_norm.1);
    let mut o_dir = vec![0.0f32; 256];
    linear(&mut o_dir, &w.order_hdr_proj, &hh_n, 256, d);
    {
        let x = &pf.w_asym_s[0];
        let mut hint_dir = vec![0.0f32; 256];
        linear(&mut hint_dir, &w.order_hint_to_dir, x, 256, 128);
        for k in 0..256 {
            o_dir[k] += hint_dir[k];
        }
    }
    let o_norm = (o_dir.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
    for v in o_dir.iter_mut() {
        *v /= o_norm;
    }
    let mut ok = vec![vec![0.0f32; 256]; n];
    for i in 0..n {
        let mut hi = item_states[i].clone();
        layernorm(&mut hi, &w.order_norm.0, &w.order_norm.1);
        let mut row = vec![0.0f32; 256];
        linear(&mut row, &w.order_item_proj, &hi, 256, d);
        let r = (row.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
        for v in row.iter_mut() {
            *v /= r;
        }
        ok[i] = row;
    }
    let mut raw_order = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            linear_bias(
                &mut o,
                &w.head_order.0,
                Some(&w.head_order.1),
                &pf.z[i][j],
                1,
                c,
            );
            raw_order[i][j] = o[0];
        }
    }
    let mut o_pot = vec![0.0f32; n];
    for i in 0..n {
        let mut dot = 0.0f32;
        for k in 0..256 {
            dot += o_dir[k] * ok[i][k];
        }
        o_pot[i] = dot;
    }
    let mut order_logits = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let pot_diff = o_pot[i] - o_pot[j];
            order_logits[i][j] = 0.5 * (raw_order[i][j] - raw_order[j][i])
                + w.order_direct_scale * pot_diff
                + w.order_hint_direct_scale * pf.direct_order_hint_score[i][j];
        }
    }

    // Exact block-level DEC curl ratio (`model.py` L2850-2856):
    //   order_masked = order_logits * pair_mask_f
    //   order_scores[i] = sum_j order_masked[i][j] / max(n_valid, 1)
    //   order_grad[i][j] = (order_scores[i] - order_scores[j]) * pair_mask_f
    //   order_curl = order_masked - order_grad
    //   curl_ratio = ||order_curl||_2 / (||order_masked||_2 + 1e-6)
    let n_valid = item_mask.iter().filter(|&&b| b).count().max(1) as f32;
    let mut order_masked = vec![vec![0.0f32; n]; n];
    let mut order_scores = vec![0.0f32; n];
    for i in 0..n {
        let mut row_sum = 0.0f32;
        for j in 0..n {
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            let v = order_logits[i][j] * pm;
            order_masked[i][j] = v;
            row_sum += v;
        }
        order_scores[i] = row_sum / n_valid;
    }
    let curl_ratio: f64 = {
        let mut num_sq = 0.0f64;
        let mut den_sq = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let pm = if item_mask[i] && item_mask[j] {
                    1.0f32
                } else {
                    0.0f32
                };
                let grad = (order_scores[i] - order_scores[j]) * pm;
                let masked = order_masked[i][j];
                let curl = masked - grad;
                num_sq += (curl as f64) * (curl as f64);
                den_sq += (masked as f64) * (masked as f64);
            }
        }
        num_sq.sqrt() / (den_sq.sqrt() + 1e-6)
    };

    // Relation heads (all with bias, model.py L1902-1908 & L2847-2915).
    let mut raw_comp = vec![vec![0.0f32; n]; n];
    let mut edge_z = vec![vec![0.0f32; n]; n];
    let mut edge_pres_z = vec![vec![0.0f32; n]; n];
    let mut edge_sign_z = vec![vec![0.0f32; n]; n];
    let mut raw_link = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let zcell = &pf.z[i][j];
            linear_bias(&mut o, &w.head_comparable.0, Some(&w.head_comparable.1), zcell, 1, c);
            raw_comp[i][j] = o[0];
            linear_bias(&mut o, &w.head_edge.0, Some(&w.head_edge.1), zcell, 1, c);
            edge_z[i][j] = o[0];
            linear_bias(
                &mut o,
                &w.head_edge_presence.0,
                Some(&w.head_edge_presence.1),
                zcell,
                1,
                c,
            );
            edge_pres_z[i][j] = o[0];
            linear_bias(
                &mut o,
                &w.head_edge_sign.0,
                Some(&w.head_edge_sign.1),
                zcell,
                1,
                c,
            );
            edge_sign_z[i][j] = o[0];
            linear_bias(&mut o, &w.head_link.0, Some(&w.head_link.1), zcell, 1, c);
            raw_link[i][j] = o[0];
        }
    }

    let mut e_cos = [0.0f32; 2];
    w.edge_cos_film.forward_into(header_state, &mut e_cos, 2, d);
    let (e_cos_s, e_cos_b) = (e_cos[0], e_cos[1]);
    let mut ep_cos = [0.0f32; 2];
    w.edge_pres_cos_film
        .forward_into(header_state, &mut ep_cos, 2, d);
    let (ep_cos_s, ep_cos_b) = (ep_cos[0], ep_cos[1]);

    // Stance branch (`meta.json` pins `stance_block_center = false`, model.py L2880-2888).
    let mut s_raw = vec![vec![0.0f32; 512]; n];
    for i in 0..n {
        let mut hi = item_states[i].clone();
        layernorm(&mut hi, &w.stance_norm.0, &w.stance_norm.1);
        linear(&mut s_raw[i], &w.stance_proj, &hi, 512, d);
    }
    let mut s_gate = vec![0.0f32; 512];
    w.stance_film
        .forward_into(header_state, &mut s_gate, 512, d);
    let mut stance_cos = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut a = vec![0.0f32; 512];
            let mut b = vec![0.0f32; 512];
            for k in 0..512 {
                a[k] = s_raw[i][k] * (1.0 + s_gate[k].tanh());
                b[k] = s_raw[j][k] * (1.0 + s_gate[k].tanh());
            }
            let na = (a.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
            let nb = (b.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
            let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            stance_cos[i][j] = dot / (na * nb);
        }
    }

    // P4c slice-3: IntrinsicPairBranch signed deltas (`model.py` L2895-2900).
    let (int_pres_delta, int_sign_delta) = match intrinsic_out {
        Some(int_out) => intrinsic_compute_signed_deltas(w, &pf.z, int_out, &item_mask),
        None => (vec![vec![0.0f32; n]; n], vec![vec![0.0f32; n]; n]),
    };

    // Compose all pair logit grids (exact model.py L2867-2915).
    let mut order_comparable = vec![vec![0.0f32; n]; n];
    let mut edge_logits = vec![vec![0.0f32; n]; n];
    let mut edge_pres_logits = vec![vec![0.0f32; n]; n];
    let mut edge_sign_logits = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let cm = cos_mat(i, j);
            order_comparable[i][j] = 0.5 * (raw_comp[i][j] + raw_comp[j][i]);
            edge_logits[i][j] = edge_z[i][j] + e_cos_s * cm + e_cos_b;
            let ph_pres = phrase_out.map(|p| p.phrase_pres_logit[i][j]).unwrap_or(0.0);
            let ph_sign = phrase_out.map(|p| p.phrase_sign_logit[i][j]).unwrap_or(0.0);
            edge_pres_logits[i][j] =
                edge_pres_z[i][j] + ep_cos_s * cm + ep_cos_b + ph_pres + int_pres_delta[i][j];
            edge_sign_logits[i][j] = edge_sign_z[i][j]
                + w.stance_scale * stance_cos[i][j]
                + w.stance_bias
                + ph_sign
                + int_sign_delta[i][j];
        }
    }
    for i in 0..n {
        for j in 0..n {
            raw_link[i][j] = raw_link[i][j]
                + link_scale_eff * cos_mat(i, j)
                + link_bias_eff
                + w.hint_subspace_link_scale * pf.direct_sub_score[i][j];
        }
    }

    let mut u_left_all = vec![0.0f32; n];
    let mut u_right_all = vec![0.0f32; n];
    for i in 0..n {
        w.head_unmatched_left
            .forward_into(&item_states[i], &mut u_left_all[i..], 1, d);
        w.head_unmatched_right
            .forward_into(&item_states[i], &mut u_right_all[i..], 1, d);
    }

    // Signed calibration (`engine.py` contract).
    let pl_f32: Vec<Vec<f64>> = edge_pres_logits
        .iter()
        .map(|r| r.iter().map(|&v| v as f64).collect())
        .collect();
    let sl_f64: Vec<Vec<f64>> = edge_sign_logits
        .iter()
        .map(|r| r.iter().map(|&v| v as f64).collect())
        .collect();
    let signed_edge_probs =
        apply_signed_calibration(&pl_f32, &sl_f64, n, &w.cal_graph, &w.cal_n2);

    // Pair-read 1x1 choo-siow diagnostic (uses unmatched heads).
    let link_max_residual = if n == 2 {
        let logw = vec![vec![(raw_link[0][1] - u_left_all[0] - u_right_all[1]) as f64]];
        let (_lp, _i0, _j0, res) = choo_siow_log_matching(&logw, CHOO_SIOW_ITERS);
        Some(res)
    } else {
        None
    };

    let to_f64 = |g: &[Vec<f32>]| -> Vec<Vec<f64>> {
        g.iter()
            .map(|r| r.iter().map(|&v| v as f64).collect())
            .collect()
    };

    PairScores {
        signed_edge_probs,
        same_logits: to_f64(&same_logits),
        order_logits: to_f64(&order_logits),
        order_comparable_logits: to_f64(&order_comparable),
        edge_logits: to_f64(&edge_logits),
        edge_pres_logits: pl_f32,
        edge_sign_logits: sl_f64,
        raw_link_logits: to_f64(&raw_link),
        curl_ratio,
        link_max_residual,
    }
}

/// Exact transcription of `WeaveModel::calibrate_link_nm_logits` (`model.py` L2025-2029).
pub fn calibrate_link_nm_logit(w: &WeaveHeadWeights, raw_net: f64) -> f64 {
    let scale = (w.link_nm_log_scale.clamp(-2.5, 2.5)).exp() as f64;
    let bias = w.link_nm_bias as f64;
    scale * raw_net + bias
}

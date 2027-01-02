//! Plan 645 P4c slice 3 — `IntrinsicPairBranch`, `PhrasePairCrossScorer`,
//! `EvoformerPairFeedback`, and `RecurrentLoopBridge` (verbatim transcriptions
//! of `keltokhy/weave` @ `e7641e6f`, `src/weave/model.py` L1462-1880).

use super::pairformer::{gelu_erf, layernorm, linear, linear_bias, sigmoid_f32};
use super::types::{
    EVO_DIM, INT_PROJ_DIM, IntrinsicOutput, LOOP_LATENT_DIM, PAIR_DIM, PHRASE_DIM, PHRASE_HEADS,
    PHRASE_MAX_BINS, PHRASE_VAL_DIM, PhraseOutput, WeaveBatch, WeaveEvoFeedback, WeaveHeadWeights,
    WeavePairBias, WeaveTriPathD64,
};

/// L2-normalize a vector into a new Vec (`F.normalize(x, p=2, dim=-1)` with
/// PyTorch's default `eps=1e-12`).
#[allow(clippy::needless_range_loop)]
fn l2_normalize(x: &[f32]) -> Vec<f32> {
    let sq: f32 = x.iter().map(|v| v * v).sum();
    let norm = sq.sqrt().max(1e-12);
    x.iter().map(|v| v / norm).collect()
}

#[allow(clippy::needless_range_loop)]
fn l2_normalize_sub(seg: &mut [f32]) {
    let sq: f32 = seg.iter().map(|v| v * v).sum();
    let norm = sq.sqrt().max(1e-12);
    for v in seg.iter_mut() {
        *v /= norm;
    }
}

// ── IntrinsicPairBranch (model.py L1767-1880) ─────────────────────────

/// `IntrinsicPairBranch.compute_local` (eval mode: aux heads stay `None`).
///
/// Runs on the PRE-upper backbone hidden states (`h_split` at `split_layer`).
/// When `active == false` (i.e. `eff_cross_start < split_layer`, `n_items <= 4`
/// at batch=1 per `model.py` L2721-2734), returns zeroed `z_local` + `active: false`
/// so `project_z0`, `fuse`, and `compute_signed_deltas` contribute exact zeros.
#[allow(clippy::needless_range_loop)]
pub fn compute_intrinsic_local(
    w: &WeaveHeadWeights,
    hidden_pre: &[Vec<f32>],
    batch: &WeaveBatch,
    item_mask: &[bool],
    hidden: usize,
    active: bool,
) -> IntrinsicOutput {
    let n = batch.n_items();
    let d = hidden;
    let p = INT_PROJ_DIM;
    let c = PAIR_DIM;

    if n == 0 || !active {
        return IntrinsicOutput {
            z_local: vec![vec![vec![0.0f32; c]; n]; n],
            active: false,
        };
    }

    let hdr_pos = batch.header_pos();
    let mut hi = vec![0.0f32; n * d];
    for i in 0..n {
        let pos = batch.item_pool_positions[i];
        hi[i * d..(i + 1) * d].copy_from_slice(&hidden_pre[pos]);
        layernorm(&mut hi[i * d..(i + 1) * d], &w.int_norm_item.0, &w.int_norm_item.1);
    }
    let mut hh = hidden_pre[hdr_pos].clone();
    layernorm(&mut hh, &w.int_norm_hdr.0, &w.int_norm_hdr.1);

    // hn = F.normalize(hi, p=2, dim=-1); cos_pre[i, j] = <hn_i, hn_j>
    let mut hn = vec![0.0f32; n * d];
    for i in 0..n {
        let normed = l2_normalize(&hi[i * d..(i + 1) * d]);
        hn[i * d..(i + 1) * d].copy_from_slice(&normed);
    }

    // gamma = 1 + film_scale(hh); beta = film_shift(hh)
    let mut film_s = vec![0.0f32; p];
    let mut film_b = vec![0.0f32; p];
    linear_bias(&mut film_s, &w.int_film_scale.0, Some(&w.int_film_scale.1), &hh, p, d);
    linear_bias(&mut film_b, &w.int_film_shift.0, Some(&w.int_film_shift.1), &hh, p, d);
    let gamma: Vec<f32> = film_s.iter().map(|v| 1.0 + v).collect();

    // ua[i] = proj_a(hi[i]) * gamma + beta; ub[i] = proj_b(hi[i]) * gamma + beta
    let mut ua = vec![0.0f32; n * p];
    let mut ub = vec![0.0f32; n * p];
    for i in 0..n {
        let x = &hi[i * d..(i + 1) * d];
        linear(&mut ua[i * p..(i + 1) * p], &w.int_proj_a, x, p, d);
        linear(&mut ub[i * p..(i + 1) * p], &w.int_proj_b, x, p, d);
        for k in 0..p {
            ua[i * p + k] = ua[i * p + k] * gamma[k] + film_b[k];
            ub[i * p + k] = ub[i * p + k] * gamma[k] + film_b[k];
        }
    }

    // local_mlp: LN(3*256+1=769) -> Linear(769->256) -> GELU -> Linear(256->128)
    let feat_dim = 3 * p + 1;
    let mid_dim = w.int_local_mlp.fc1.1.len();
    let mut z_local = vec![vec![vec![0.0f32; c]; n]; n];
    let mut feat = vec![0.0f32; feat_dim];
    let mut h1 = vec![0.0f32; mid_dim];
    for i in 0..n {
        for j in 0..n {
            feat[..p].copy_from_slice(&ua[i * p..(i + 1) * p]);
            feat[p..2 * p].copy_from_slice(&ub[j * p..(j + 1) * p]);
            for k in 0..p {
                feat[2 * p + k] = ua[i * p + k] * ub[j * p + k];
            }
            let mut cos_ij = 0.0f32;
            for k in 0..d {
                cos_ij += hn[i * d + k] * hn[j * d + k];
            }
            feat[3 * p] = cos_ij;

            layernorm(&mut feat, &w.int_local_mlp.ln.0, &w.int_local_mlp.ln.1);
            linear_bias(
                &mut h1,
                &w.int_local_mlp.fc1.0,
                Some(&w.int_local_mlp.fc1.1),
                &feat,
                mid_dim,
                feat_dim,
            );
            for v in h1.iter_mut() {
                *v = gelu_erf(*v);
            }
            linear_bias(
                &mut z_local[i][j],
                &w.int_local_mlp.fc2.0,
                Some(&w.int_local_mlp.fc2.1),
                &h1,
                c,
                mid_dim,
            );
            layernorm(&mut z_local[i][j], &w.int_norm_local.0, &w.int_norm_local.1);
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            for k in 0..c {
                z_local[i][j][k] *= pm;
            }
        }
    }

    IntrinsicOutput {
        z_local,
        active: true,
    }
}

/// `IntrinsicPairBranch.project_z0`: `to_z0(z_local) * pair_mask`.
#[allow(clippy::needless_range_loop)]
pub fn intrinsic_project_z0(
    w: &WeaveHeadWeights,
    intrinsic: &IntrinsicOutput,
    item_mask: &[bool],
) -> Vec<Vec<Vec<f32>>> {
    let n = intrinsic.z_local.len();
    let c = PAIR_DIM;
    let mut out = vec![vec![vec![0.0f32; c]; n]; n];
    if !intrinsic.active || n == 0 {
        return out;
    }
    for i in 0..n {
        for j in 0..n {
            if intrinsic.z_local[i][j].len() == c {
                linear(&mut out[i][j], &w.int_to_z0, &intrinsic.z_local[i][j], c, c);
                let pm = if item_mask[i] && item_mask[j] {
                    1.0f32
                } else {
                    0.0f32
                };
                for k in 0..c {
                    out[i][j][k] *= pm;
                }
            }
        }
    }
    out
}

/// `IntrinsicPairBranch.fuse`:
/// `z_ctx + fuse_out([z_local, z_ctx, z_local * z_ctx]) * pair_mask`.
#[allow(clippy::needless_range_loop)]
pub fn intrinsic_fuse(
    w: &WeaveHeadWeights,
    z_ctx: &mut [Vec<Vec<f32>>],
    intrinsic: &IntrinsicOutput,
    item_mask: &[bool],
) {
    let n = z_ctx.len();
    let c = PAIR_DIM;
    if !intrinsic.active || n == 0 || w.int_fuse_out.fc1.1.is_empty() {
        return;
    }
    let mut cat = vec![0.0f32; 3 * c];
    let mid_dim = w.int_fuse_out.fc1.1.len();
    let mut h1 = vec![0.0f32; mid_dim];
    let mut delta = vec![0.0f32; c];
    for i in 0..n {
        for j in 0..n {
            let zl = &intrinsic.z_local[i][j];
            let zc = &z_ctx[i][j];
            cat[..c].copy_from_slice(zl);
            cat[c..2 * c].copy_from_slice(zc);
            for k in 0..c {
                cat[2 * c + k] = zl[k] * zc[k];
            }
            layernorm(&mut cat, &w.int_fuse_out.ln.0, &w.int_fuse_out.ln.1);
            linear_bias(
                &mut h1,
                &w.int_fuse_out.fc1.0,
                Some(&w.int_fuse_out.fc1.1),
                &cat,
                mid_dim,
                3 * c,
            );
            for v in h1.iter_mut() {
                *v = gelu_erf(*v);
            }
            linear_bias(
                &mut delta,
                &w.int_fuse_out.fc2.0,
                Some(&w.int_fuse_out.fc2.1),
                &h1,
                c,
                mid_dim,
            );
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            for k in 0..c {
                z_ctx[i][j][k] += delta[k] * pm;
            }
        }
    }
}

/// `IntrinsicPairBranch.compute_signed_deltas`:
/// `pres_res_head([z_local | z_ctx]) * pm`, `sign_res_head([z_local | z_ctx]) * pm`.
#[allow(clippy::needless_range_loop)]
pub fn intrinsic_compute_signed_deltas(
    w: &WeaveHeadWeights,
    z_ctx: &[Vec<Vec<f32>>],
    intrinsic: &IntrinsicOutput,
    item_mask: &[bool],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let n = z_ctx.len();
    let mut d_pres = vec![vec![0.0f32; n]; n];
    let mut d_sign = vec![vec![0.0f32; n]; n];
    if !intrinsic.active || n == 0 || w.int_pres_res_head.1.is_empty() {
        return (d_pres, d_sign);
    }
    let c = PAIR_DIM;
    let mut feat = vec![0.0f32; 2 * c];
    for i in 0..n {
        for j in 0..n {
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            if pm == 0.0 {
                continue;
            }
            feat[..c].copy_from_slice(&intrinsic.z_local[i][j]);
            feat[c..].copy_from_slice(&z_ctx[i][j]);
            let mut p_out = [0.0f32; 1];
            let mut s_out = [0.0f32; 1];
            linear_bias(
                &mut p_out,
                &w.int_pres_res_head.0,
                Some(&w.int_pres_res_head.1),
                &feat,
                1,
                2 * c,
            );
            linear_bias(
                &mut s_out,
                &w.int_sign_res_head.0,
                Some(&w.int_sign_res_head.1),
                &feat,
                1,
                2 * c,
            );
            d_pres[i][j] = p_out[0] * pm;
            d_sign[i][j] = s_out[0] * pm;
        }
    }
    (d_pres, d_sign)
}

// ── PhrasePairCrossScorer (model.py L1462-1631) ───────────────────────

/// Exact transcription of `PhrasePairCrossScorer::forward` (eval mode: aux
/// heads are train-only and not returned).
#[allow(clippy::needless_range_loop)]
pub fn run_phrase_scorer(
    w: &WeaveHeadWeights,
    hidden: &[Vec<f32>],
    batch: &WeaveBatch,
    item_mask: &[bool],
    hidden_dim: usize,
) -> PhraseOutput {
    let n = batch.n_items();
    let d = hidden_dim;
    let c = PAIR_DIM;
    if n == 0 || w.ph_topic_proj.is_empty() {
        return PhraseOutput {
            phrase_to_pair: vec![vec![vec![0.0f32; c]; n]; n],
            phrase_pres_logit: vec![vec![0.0f32; n]; n],
            phrase_sign_logit: vec![vec![0.0f32; n]; n],
            tok_sim_top: vec![vec![0.0f32; n]; n],
        };
    }

    let seq_len = batch.segment_ids.len();
    let h_cnt = PHRASE_HEADS;
    let t_hd = PHRASE_DIM / h_cnt; // 32
    let v_hd = PHRASE_VAL_DIM / h_cnt; // 16
    let v_dim = PHRASE_VAL_DIM; // 64

    // h_tn = norm(hidden); t_all = topic_proj(h_tn); v_all = val_norm(val_proj(h_tn))
    let mut t_all = vec![0.0f32; seq_len * PHRASE_DIM];
    let mut v_all = vec![0.0f32; seq_len * v_dim];
    let mut h_buf = vec![0.0f32; d];
    let mut v_tmp = vec![0.0f32; v_dim];
    for pos in 0..seq_len {
        h_buf.copy_from_slice(&hidden[pos]);
        layernorm(&mut h_buf, &w.ph_norm.0, &w.ph_norm.1);
        linear(
            &mut t_all[pos * PHRASE_DIM..(pos + 1) * PHRASE_DIM],
            &w.ph_topic_proj,
            &h_buf,
            PHRASE_DIM,
            d,
        );
        linear(&mut v_tmp, &w.ph_val_proj, &h_buf, v_dim, d);
        layernorm(&mut v_tmp, &w.ph_val_norm.0, &w.ph_val_norm.1);
        v_all[pos * v_dim..(pos + 1) * v_dim].copy_from_slice(&v_tmp);
    }

    // Per-item start/end spans and effective lengths (model.py L1536-1560).
    let mut s_pos = vec![seq_len; n];
    let mut e_pos = vec![None::<usize>; n];
    for (pos, &seg) in batch.segment_ids.iter().enumerate() {
        if seg >= 1 {
            let idx = (seg - 1) as usize;
            if idx < n {
                if pos < s_pos[idx] {
                    s_pos[idx] = pos;
                }
                e_pos[idx] = Some(pos);
            }
        }
    }
    let mut eff_lens = vec![0usize; n];
    for i in 0..n {
        let raw_len = match e_pos[i] {
            Some(e) if e >= s_pos[i] && item_mask[i] => e - s_pos[i] + 1,
            _ => 0,
        };
        eff_lens[i] = if raw_len > 1 { raw_len - 1 } else { raw_len };
    }
    let max_eff = eff_lens.iter().copied().max().unwrap_or(1).max(1);
    let k_bins = PHRASE_MAX_BINS.min(max_eff);

    // Bin pooling: [n, k_bins, PHRASE_DIM] and [n, k_bins, v_dim].
    let total_bins = n * k_bins;
    let mut t_sum = vec![0.0f32; total_bins * PHRASE_DIM];
    let mut v_sum = vec![0.0f32; total_bins * v_dim];
    let mut b_cnt = vec![0.0f32; total_bins];
    for (pos, &seg) in batch.segment_ids.iter().enumerate() {
        if seg < 1 {
            continue;
        }
        let i = (seg - 1) as usize;
        if i >= n || !item_mask[i] {
            continue;
        }
        let el = eff_lens[i];
        if pos < s_pos[i] || pos >= s_pos[i] + el {
            continue;
        }
        let local_u = pos - s_pos[i];
        let tok_l = el.max(1);
        let bin_idx = if tok_l > k_bins {
            (local_u * k_bins) / tok_l
        } else {
            local_u.min(k_bins - 1)
        }
        .min(k_bins - 1);
        let flat = i * k_bins + bin_idx;
        for k in 0..PHRASE_DIM {
            t_sum[flat * PHRASE_DIM + k] += t_all[pos * PHRASE_DIM + k];
        }
        for k in 0..v_dim {
            v_sum[flat * v_dim + k] += v_all[pos * v_dim + k];
        }
        b_cnt[flat] += 1.0;
    }

    let mut m_tok = vec![false; total_bins];
    let mut t_item = vec![0.0f32; total_bins * PHRASE_DIM];
    let mut v_item = vec![0.0f32; total_bins * v_dim];
    for flat in 0..total_bins {
        if b_cnt[flat] > 0.5 {
            m_tok[flat] = true;
            let denom = b_cnt[flat].max(1.0);
            for k in 0..PHRASE_DIM {
                t_item[flat * PHRASE_DIM + k] = t_sum[flat * PHRASE_DIM + k] / denom;
            }
            for k in 0..v_dim {
                v_item[flat * v_dim + k] = v_sum[flat * v_dim + k] / denom;
            }
        }
    }

    // Head split + L2 normalize on topic heads: t_h[i][h][k][t_hd], v_h[i][h][k][v_hd].
    let mut t_h = vec![0.0f32; n * h_cnt * k_bins * t_hd];
    let mut v_h = vec![0.0f32; n * h_cnt * k_bins * v_hd];
    for i in 0..n {
        for k in 0..k_bins {
            let flat = i * k_bins + k;
            for h in 0..h_cnt {
                let dst_t = ((i * h_cnt + h) * k_bins + k) * t_hd;
                l2_normalize_sub(
                    &mut t_item[flat * PHRASE_DIM + h * t_hd..flat * PHRASE_DIM + (h + 1) * t_hd],
                );
                // Only copy valid bins (zero otherwise).
                if m_tok[flat] {
                    t_h[dst_t..dst_t + t_hd].copy_from_slice(
                        &t_item[flat * PHRASE_DIM + h * t_hd..flat * PHRASE_DIM + (h + 1) * t_hd],
                    );
                    let dst_v = ((i * h_cnt + h) * k_bins + k) * v_hd;
                    v_h[dst_v..dst_v + v_hd].copy_from_slice(
                        &v_item[flat * v_dim + h * v_hd..flat * v_dim + (h + 1) * v_hd],
                    );
                }
            }
        }
    }

    let align_temp = w.ph_align_log_temp.exp().clamp(1.0, 30.0);
    let pool_temp = w.ph_pool_log_temp.exp().clamp(1.0, 30.0);

    // Pairwise phrase cross-attention + comparison MLP.
    let mut f_dir = vec![vec![vec![0.0f32; 2 * v_dim]; n]; n];
    let mut sim_dir = vec![vec![vec![0.0f32; 2 + h_cnt]; n]; n];

    let mut sim_buf = vec![0.0f32; k_bins];
    let mut a_buf_all = vec![vec![vec![0.0f32; k_bins]; h_cnt]; k_bins];
    let mut max_sim_uh_all = vec![vec![0.0f32; h_cnt]; k_bins];
    let mut max_sim_u = vec![0.0f32; k_bins];
    let mut w_u = vec![0.0f32; k_bins];
    let mut cmp_in = vec![0.0f32; 4 * v_dim];
    let cmp_mid = w.ph_cmp_mlp.fc1.1.len(); // 96
    let mut cmp_h1 = vec![0.0f32; cmp_mid];
    let mut f_u = vec![0.0f32; v_dim];
    let mut c_ij = vec![0.0f32; v_dim];

    for i in 0..n {
        for j in 0..n {
            // Pass 1: compute sim_uv, attention weights a_uv, and per-(u,h) max similarities.
            for u in 0..k_bins {
                if !m_tok[i * k_bins + u] {
                    continue;
                }
                let mut mean_head_max = 0.0f32;
                for h in 0..h_cnt {
                    let tq_base = ((i * h_cnt + h) * k_bins + u) * t_hd;
                    let tq = &t_h[tq_base..tq_base + t_hd];
                    let mut mx = f32::NEG_INFINITY;
                    let mut any_k = false;
                    for l in 0..k_bins {
                        if !m_tok[j * k_bins + l] {
                            sim_buf[l] = -1e4;
                            continue;
                        }
                        any_k = true;
                        let tk_base = ((j * h_cnt + h) * k_bins + l) * t_hd;
                        let tk = &t_h[tk_base..tk_base + t_hd];
                        let mut dot = 0.0f32;
                        for dd in 0..t_hd {
                            dot += tq[dd] * tk[dd];
                        }
                        let s = dot * align_temp;
                        sim_buf[l] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    if !any_k {
                        max_sim_uh_all[u][h] = -1.0;
                        continue;
                    }
                    let mut den = 0.0f32;
                    for l in 0..k_bins {
                        if m_tok[j * k_bins + l] {
                            let e = (sim_buf[l] - mx).exp();
                            a_buf_all[u][h][l] = e;
                            den += e;
                        } else {
                            a_buf_all[u][h][l] = 0.0;
                        }
                    }
                    let inv = 1.0 / den;
                    let mut best_raw = f32::NEG_INFINITY;
                    for l in 0..k_bins {
                        if m_tok[j * k_bins + l] {
                            a_buf_all[u][h][l] *= inv;
                            let raw_s = sim_buf[l] / align_temp;
                            if raw_s > best_raw {
                                best_raw = raw_s;
                            }
                        }
                    }
                    let clamped = best_raw.clamp(-1.0, 1.0);
                    max_sim_uh_all[u][h] = clamped;
                    mean_head_max += clamped;
                }
                max_sim_u[u] = mean_head_max / h_cnt as f32;
            }

            // w_u = softmax(max_sim_u * pool_temp over valid query bins u)
            let mut mx_u = f32::NEG_INFINITY;
            let mut mq_cnt = 0.0f32;
            for u in 0..k_bins {
                if m_tok[i * k_bins + u] {
                    let s = max_sim_u[u] * pool_temp;
                    w_u[u] = s;
                    if s > mx_u {
                        mx_u = s;
                    }
                    mq_cnt += 1.0;
                } else {
                    w_u[u] = -1e4;
                }
            }
            if mq_cnt == 0.0 {
                continue;
            }
            let mut den_u = 0.0f32;
            for u in 0..k_bins {
                if m_tok[i * k_bins + u] {
                    let e = (w_u[u] - mx_u).exp();
                    w_u[u] = e;
                    den_u += e;
                } else {
                    w_u[u] = 0.0;
                }
            }
            let inv_u = 1.0 / den_u;
            for u in 0..k_bins {
                w_u[u] *= inv_u;
            }

            // top_sim, mean_sim, head_sim (exact model.py L1604-1607).
            let mut top_sim = 0.0f32;
            let mut mean_sim = 0.0f32;
            for u in 0..k_bins {
                if m_tok[i * k_bins + u] {
                    top_sim += w_u[u] * max_sim_u[u];
                    mean_sim += max_sim_u[u];
                }
            }
            mean_sim /= mq_cnt.max(1.0);
            sim_dir[i][j][0] = top_sim;
            sim_dir[i][j][1] = mean_sim;
            for h in 0..h_cnt {
                let mut hs = 0.0f32;
                for u in 0..k_bins {
                    if m_tok[i * k_bins + u] {
                        hs += w_u[u] * max_sim_uh_all[u][h];
                    }
                }
                sim_dir[i][j][2 + h] = hs;
            }

            // Pass 2: c_ij = a_uv @ v_h -> cmp_mlp -> f_top + f_mean.
            for u in 0..k_bins {
                if !m_tok[i * k_bins + u] {
                    continue;
                }
                let v_q = &v_item[(i * k_bins + u) * v_dim..(i * k_bins + u + 1) * v_dim];
                c_ij.fill(0.0);
                for h in 0..h_cnt {
                    for l in 0..k_bins {
                        let weight = a_buf_all[u][h][l];
                        if weight == 0.0 {
                            continue;
                        }
                        let vh_base = ((j * h_cnt + h) * k_bins + l) * v_hd;
                        for dd in 0..v_hd {
                            c_ij[h * v_hd + dd] += weight * v_h[vh_base + dd];
                        }
                    }
                }
                cmp_in[0..v_dim].copy_from_slice(v_q);
                cmp_in[v_dim..2 * v_dim].copy_from_slice(&c_ij);
                for k in 0..v_dim {
                    cmp_in[2 * v_dim + k] = v_q[k] - c_ij[k];
                    cmp_in[3 * v_dim + k] = v_q[k] * c_ij[k];
                }
                layernorm(&mut cmp_in, &w.ph_cmp_mlp.ln.0, &w.ph_cmp_mlp.ln.1);
                linear_bias(
                    &mut cmp_h1,
                    &w.ph_cmp_mlp.fc1.0,
                    Some(&w.ph_cmp_mlp.fc1.1),
                    &cmp_in,
                    cmp_mid,
                    4 * v_dim,
                );
                for v in cmp_h1.iter_mut() {
                    *v = gelu_erf(*v);
                }
                linear_bias(
                    &mut f_u,
                    &w.ph_cmp_mlp.fc2.0,
                    Some(&w.ph_cmp_mlp.fc2.1),
                    &cmp_h1,
                    v_dim,
                    cmp_mid,
                );
                for v in f_u.iter_mut() {
                    *v = gelu_erf(*v);
                }
                let wu = w_u[u];
                let inv_cnt = 1.0 / mq_cnt.max(1.0);
                for k in 0..v_dim {
                    f_dir[i][j][k] += wu * f_u[k];
                    f_dir[i][j][v_dim + k] += inv_cnt * f_u[k];
                }
            }
        }
    }

    // Symmetrize: f_sym = 0.5 * (f_dir + f_dir^T) * pm; sim_sym = 0.5 * (sim_dir + sim_dir^T) * pm.
    let mut phrase_to_pair = vec![vec![vec![0.0f32; c]; n]; n];
    let mut phrase_sign_logit = vec![vec![0.0f32; n]; n];
    let mut phrase_pres_logit = vec![vec![0.0f32; n]; n];
    let mut tok_sim_top = vec![vec![0.0f32; n]; n];

    let mut f_sym = vec![0.0f32; 2 * v_dim];
    let mut pres_in = vec![0.0f32; 2 * v_dim + 2 + h_cnt]; // 134
    for i in 0..n {
        for j in 0..n {
            if !(item_mask[i] && item_mask[j]) {
                continue;
            }
            for k in 0..(2 * v_dim) {
                f_sym[k] = 0.5 * (f_dir[i][j][k] + f_dir[j][i][k]);
            }
            for k in 0..(2 + h_cnt) {
                let s = 0.5 * (sim_dir[i][j][k] + sim_dir[j][i][k]);
                pres_in[2 * v_dim + k] = s;
                if k == 0 {
                    tok_sim_top[i][j] = s;
                }
            }
            pres_in[..2 * v_dim].copy_from_slice(&f_sym);

            linear(&mut phrase_to_pair[i][j], &w.ph_to_pair, &f_sym, c, 2 * v_dim);

            let mut s_out = [0.0f32; 1];
            linear_bias(
                &mut s_out,
                &w.ph_sign_head.0,
                Some(&w.ph_sign_head.1),
                &f_sym,
                1,
                2 * v_dim,
            );
            phrase_sign_logit[i][j] = s_out[0];

            let mut p_out = [0.0f32; 1];
            linear_bias(
                &mut p_out,
                &w.ph_pres_head.0,
                Some(&w.ph_pres_head.1),
                &pres_in,
                1,
                2 * v_dim + 2 + h_cnt,
            );
            phrase_pres_logit[i][j] = p_out[0];
        }
    }

    PhraseOutput {
        phrase_to_pair,
        phrase_pres_logit,
        phrase_sign_logit,
        tok_sim_top,
    }
}

// ── EvoformerPairFeedback (model.py L1634-1708) ───────────────────────

/// One d=64 triangle update (`exclude_diag = true`, `mode = "path"`, no witness).
#[allow(clippy::needless_range_loop)]
fn tri_update_d64(
    z: &mut [Vec<Vec<f32>>],
    n: usize,
    item_mask: &[bool],
    lw: &WeaveTriPathD64,
    inv_n: f32,
) {
    let c = EVO_DIM;
    let mut xz = vec![vec![vec![0.0f32; c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            xz[i][j] = z[i][j].clone();
            layernorm(&mut xz[i][j], &lw.norm_in.0, &lw.norm_in.1);
        }
    }

    // a, b: proj * sigmoid(gate) * m_src (pair_mask & off_diag)
    let mut a = vec![vec![vec![0.0f32; c]; n]; n];
    let mut b = vec![vec![vec![0.0f32; c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            if !(item_mask[i] && item_mask[j] && i != j) {
                continue;
            }
            let mut pa = vec![0.0f32; c];
            let mut ga = vec![0.0f32; c];
            let mut pb = vec![0.0f32; c];
            let mut gb = vec![0.0f32; c];
            linear_bias(&mut pa, &lw.proj_a.0, Some(&lw.proj_a.1), &xz[i][j], c, c);
            linear_bias(&mut ga, &lw.gate_a.0, Some(&lw.gate_a.1), &xz[i][j], c, c);
            linear_bias(&mut pb, &lw.proj_b.0, Some(&lw.proj_b.1), &xz[i][j], c, c);
            linear_bias(&mut gb, &lw.gate_b.0, Some(&lw.gate_b.1), &xz[i][j], c, c);
            for k in 0..c {
                a[i][j][k] = pa[k] * sigmoid_f32(ga[k]);
                b[i][j][k] = pb[k] * sigmoid_f32(gb[k]);
            }
        }
    }

    let valid_tri = inv_n > 0.0;
    for i in 0..n {
        for j in 0..n {
            let mut tri = vec![0.0f32; c];
            if valid_tri {
                for kk in 0..n {
                    if kk == i || kk == j {
                        continue;
                    }
                    for k in 0..c {
                        tri[k] += a[i][kk][k] * b[kk][j][k];
                    }
                }
                for k in 0..c {
                    tri[k] *= inv_n;
                }
            }
            let mut po = vec![0.0f32; c];
            let mut go = vec![0.0f32; c];
            linear_bias(&mut po, &lw.proj_out.0, Some(&lw.proj_out.1), &tri, c, c);
            linear_bias(&mut go, &lw.gate_out.0, Some(&lw.gate_out.1), &xz[i][j], c, c);
            let pm = if valid_tri && item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            for k in 0..c {
                z[i][j][k] += po[k] * sigmoid_f32(go[k]) * pm;
            }
        }
    }
}

/// Exact transcription of `EvoformerPairFeedback::forward(..., return_grid=True)`
/// (`model.py` L1655-1702): runs on `input_layernorm(h)` at layer `EVO_LAYER` (20),
/// returns the `(n + 1) × (n + 1)` pair-grid bias (`grid[0, *] = grid[*, 0] = 0`).
#[allow(clippy::needless_range_loop)]
pub fn compute_evo_feedback(
    w: &WeaveEvoFeedback,
    hidden_mid_ln: &[Vec<f32>],
    batch: &WeaveBatch,
    mode_id: usize,
    item_mask: &[bool],
    hidden: usize,
) -> Option<WeavePairBias> {
    let n = batch.n_items();
    if n == 0 || w.bias_head.1.is_empty() {
        return None;
    }
    let d = hidden;
    let c = EVO_DIM;

    let h_hdr = &hidden_mid_ln[batch.header_pos()];
    let mut h_items = vec![vec![0.0f32; d]; n];
    for i in 0..n {
        h_items[i].copy_from_slice(&hidden_mid_ln[batch.item_pool_positions[i]]);
    }
    let h_norm: Vec<Vec<f32>> = h_items.iter().map(|v| l2_normalize(v)).collect();

    let mut hi = vec![0.0f32; n * d];
    for i in 0..n {
        hi[i * d..(i + 1) * d].copy_from_slice(&h_items[i]);
        layernorm(&mut hi[i * d..(i + 1) * d], &w.norm_item.0, &w.norm_item.1);
    }
    let mut hh = h_hdr.clone();
    layernorm(&mut hh, &w.norm_hdr.0, &w.norm_hdr.1);

    let mut film_s = vec![0.0f32; c];
    let mut film_b = vec![0.0f32; c];
    linear_bias(&mut film_s, &w.film_scale.0, Some(&w.film_scale.1), &hh, c, d);
    linear_bias(&mut film_b, &w.film_shift.0, Some(&w.film_shift.1), &hh, c, d);
    let gamma: Vec<f32> = film_s.iter().map(|v| 1.0 + v).collect();

    let mut proj_i = vec![0.0f32; n * c];
    let mut proj_j = vec![0.0f32; n * c];
    let mut bilin_a = vec![0.0f32; n * c];
    let mut bilin_b = vec![0.0f32; n * c];
    for i in 0..n {
        let x = &hi[i * d..(i + 1) * d];
        linear(&mut proj_i[i * c..(i + 1) * c], &w.proj_i, x, c, d);
        linear(&mut proj_j[i * c..(i + 1) * c], &w.proj_j, x, c, d);
        linear(&mut bilin_a[i * c..(i + 1) * c], &w.bilin_a, x, c, d);
        linear(&mut bilin_b[i * c..(i + 1) * c], &w.bilin_b, x, c, d);
    }

    let n_valid = item_mask.iter().filter(|&&b| b).count();
    let inv_n = if n_valid > 2 {
        1.0 / (n_valid - 2) as f32
    } else {
        0.0
    };

    let mut z_mid = vec![vec![vec![0.0f32; c]; n]; n];
    let mut cos_cp = vec![0.0f32; c];
    for i in 0..n {
        for j in 0..n {
            let mut cos_ij = 0.0f32;
            for k in 0..d {
                cos_ij += h_norm[i][k] * h_norm[j][k];
            }
            linear_bias(
                &mut cos_cp,
                &w.cos_proj.0,
                Some(&w.cos_proj.1),
                &[cos_ij],
                c,
                1,
            );
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            for k in 0..c {
                let inter = (bilin_a[i * c + k] * bilin_b[j * c + k]) * gamma[k] + film_b[k];
                let val = proj_i[i * c + k]
                    + proj_j[j * c + k]
                    + inter
                    + cos_cp[k]
                    + w.mode_embed[mode_id * c + k];
                z_mid[i][j][k] = val * pm;
            }
        }
    }

    tri_update_d64(&mut z_mid, n, item_mask, &w.tri, inv_n);

    let stride = n + 1;
    let mut grid = vec![0.0f32; stride * stride];
    let mut z_out = vec![0.0f32; c];
    for i in 0..n {
        for j in 0..n {
            if !(item_mask[i] && item_mask[j]) {
                continue;
            }
            z_out.copy_from_slice(&z_mid[i][j]);
            layernorm(&mut z_out, &w.norm_out.0, &w.norm_out.1);
            let mut b_val = [0.0f32; 1];
            linear_bias(&mut b_val, &w.bias_head.0, Some(&w.bias_head.1), &z_out, 1, c);
            grid[(i + 1) * stride + (j + 1)] = 6.0 * (b_val[0] / 6.0).tanh();
        }
    }

    Some(WeavePairBias {
        n_items: n,
        grid,
    })
}

// ── RecurrentLoopBridge (model.py L1710-1765) ─────────────────────────

/// Exact transcription of `RecurrentLoopBridge::compute_latent_delta` (`model.py`
/// L1727-1734). In eval mode, returns zeros immediately when `latent_gate == 0.0`
/// (the reference `_latent_gate_nonzero` fast path).
#[allow(clippy::needless_range_loop)]
pub fn compute_loop_latent_delta(
    w: &WeaveHeadWeights,
    h_prev: &[Vec<f32>],
    hidden: usize,
) -> Vec<Vec<f32>> {
    let t = h_prev.len();
    let d = hidden;
    if t == 0 || w.loop_latent_gate == 0.0 || w.loop_latent_down.is_empty() {
        return vec![vec![0.0f32; d]; t];
    }
    let lat = LOOP_LATENT_DIM;
    let g = w.loop_latent_gate.tanh();
    let mut x = vec![0.0f32; d];
    let mut down = vec![0.0f32; lat];
    let mut up = vec![0.0f32; d];
    let mut out = vec![vec![0.0f32; d]; t];
    for p in 0..t {
        x.copy_from_slice(&h_prev[p]);
        layernorm(&mut x, &w.loop_latent_norm_in.0, &w.loop_latent_norm_in.1);
        linear(&mut down, &w.loop_latent_down, &x, lat, d);
        for v in down.iter_mut() {
            *v = gelu_erf(*v);
        }
        linear(&mut up, &w.loop_latent_up, &down, d, lat);
        layernorm(&mut up, &w.loop_latent_norm_out.0, &w.loop_latent_norm_out.1);
        for k in 0..d {
            out[p][k] = g * up[k];
        }
    }
    out
}

/// Exact transcription of `RecurrentLoopBridge::compute_pair_recycle(..., return_grid=True)`
/// (`model.py` L1736-1759): returns `(grid [n+1][n+1], z0_rec [n][n][PAIR_DIM])`.
#[allow(clippy::needless_range_loop)]
pub fn compute_loop_pair_recycle(
    w: &WeaveHeadWeights,
    z_prev: &[Vec<Vec<f32>>],
    item_mask: &[bool],
) -> (WeavePairBias, Vec<Vec<Vec<f32>>>) {
    let n = z_prev.len();
    let c = PAIR_DIM;
    let stride = n + 1;
    let mut grid = vec![0.0f32; stride * stride];
    let mut z0_rec = vec![vec![vec![0.0f32; c]; n]; n];
    if n == 0 || w.loop_pair_bias_head.1.is_empty() {
        return (
            WeavePairBias {
                n_items: n,
                grid,
            },
            z0_rec,
        );
    }
    let mut zn = vec![0.0f32; c];
    for i in 0..n {
        for j in 0..n {
            if !(item_mask[i] && item_mask[j]) {
                continue;
            }
            zn.copy_from_slice(&z_prev[i][j]);
            layernorm(&mut zn, &w.loop_pair_norm.0, &w.loop_pair_norm.1);
            linear(&mut z0_rec[i][j], &w.loop_pair_z_proj, &zn, c, c);
            let mut b_val = [0.0f32; 1];
            linear_bias(
                &mut b_val,
                &w.loop_pair_bias_head.0,
                Some(&w.loop_pair_bias_head.1),
                &zn,
                1,
                c,
            );
            grid[(i + 1) * stride + (j + 1)] = 6.0 * (b_val[0] / 6.0).tanh();
        }
    }
    (
        WeavePairBias {
            n_items: n,
            grid,
        },
        z0_rec,
    )
}

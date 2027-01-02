//! Plan 645 P4b + P4c — `MiniPairformer` transcription (`keltokhy/weave` @
//! `e7641e6f`, `src/weave/model.py` L962-1376) with selective witness, linear
//! biases, `extra_z0` (phrase + intrinsic `project_z0` + loop recycle), and
//! post-layer `IntrinsicPairBranch::fuse`.

use super::feedback::{intrinsic_fuse, intrinsic_project_z0};
use super::types::{
    HINT_ASYMDIM, HINT_SYMDIM, N_SUBSPACES, PAIR_DIM, PF_HEADS, PairformerExtras,
    PairformerInput, PairformerOutput, SUBSPACE_DIM, WeaveTriPath,
};

pub(crate) fn gelu_erf(v: f32) -> f32 {
    (libm::erff(v * std::f32::consts::FRAC_1_SQRT_2) + 1.0) * 0.5 * v
}

/// LayerNorm over the whole slice: mean/var + gamma·xhat + beta
/// (`nn.LayerNorm(elementwise_affine=true)` with biased variance, eps = 1e-5).
pub(crate) fn layernorm(x: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let n = x.len();
    let mean = x.iter().sum::<f32>() / n as f32;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = (*v - mean) * inv * gamma[i] + beta[i];
    }
}

/// Bias-free Linear `[out_dim, in_dim]` row-major.
pub(crate) fn linear(out: &mut [f32], w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) {
    crate::types::matmul(out, w, x, out_dim, in_dim);
}

/// Affine Linear `[out_dim, in_dim]` row-major with optional `[out_dim]` bias.
pub(crate) fn linear_bias(
    out: &mut [f32],
    w: &[f32],
    b: Option<&[f32]>,
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
) {
    crate::types::matmul(out, w, x, out_dim, in_dim);
    if let Some(bias) = b {
        for (o, slot) in out.iter_mut().enumerate().take(out_dim) {
            *slot += bias[o];
        }
    }
}

/// Stable logistic — `1 / (1 + exp(-x))`.
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Backwards-compatible P4b entrypoint (no `extra_z0` / no intrinsic fusion).
pub fn run_pairformer(inp: &PairformerInput<'_>) -> PairformerOutput {
    run_pairformer_with_extras(inp, None)
}

/// Full P4c pairformer forward (`MiniPairformer::forward` + `IntrinsicPairBranch`
/// `project_z0` / `fuse`, `model.py` L1255-1375 & L2648-2682).
#[allow(clippy::needless_range_loop)]
pub fn run_pairformer_with_extras(
    inp: &PairformerInput<'_>,
    extras: Option<&PairformerExtras<'_>>,
) -> PairformerOutput {
    let w = inp.w;
    let n = inp.item_states.len();
    let d = inp.hidden;
    let c = PAIR_DIM;
    let item_mask: Vec<bool> = match inp.item_mask {
        Some(m) => m.to_vec(),
        None => vec![true; n],
    };

    // LayerNorm the item/header states.
    let mut hi = vec![0.0f32; n * d];
    for (i, s) in inp.item_states.iter().enumerate() {
        hi[i * d..(i + 1) * d].copy_from_slice(s);
        layernorm(
            &mut hi[i * d..(i + 1) * d],
            &w.pf_norm_item.0,
            &w.pf_norm_item.1,
        );
    }
    let mut hh: Vec<f32> = inp.header_state.to_vec();
    layernorm(&mut hh, &w.pf_norm_hdr.0, &w.pf_norm_hdr.1);

    // z_base = proj_i(hi)[:, None] + proj_j(hi)[None, :] + (a*b)*gamma + beta
    let mut proj_i = vec![0.0f32; n * c];
    let mut proj_j = vec![0.0f32; n * c];
    let mut bilin_a = vec![0.0f32; n * c];
    let mut bilin_b = vec![0.0f32; n * c];
    let mut film_s = vec![0.0f32; c];
    let mut film_b = vec![0.0f32; c];
    for i in 0..n {
        let x = &hi[i * d..(i + 1) * d];
        linear(&mut proj_i[i * c..(i + 1) * c], &w.pf_proj_i, x, c, d);
        linear(&mut proj_j[i * c..(i + 1) * c], &w.pf_proj_j, x, c, d);
        linear(&mut bilin_a[i * c..(i + 1) * c], &w.pf_bilin_a, x, c, d);
        linear(&mut bilin_b[i * c..(i + 1) * c], &w.pf_bilin_b, x, c, d);
    }
    linear_bias(
        &mut film_s,
        &w.pf_film_scale.0,
        Some(&w.pf_film_scale.1),
        &hh,
        c,
        d,
    );
    linear_bias(
        &mut film_b,
        &w.pf_film_shift.0,
        Some(&w.pf_film_shift.1),
        &hh,
        c,
        d,
    );

    let mut z = vec![vec![vec![0.0f32; c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..c {
                let a = bilin_a[i * c + k];
                let b = bilin_b[j * c + k];
                let inter = (a * b) * (1.0 + film_s[k]) + film_b[k];
                z[i][j][k] = proj_i[i * c + k] + proj_j[j * c + k] + inter;
            }
        }
    }
    let z_base = z.clone(); // hint-rule MLP reads the PRE-modulation base

    // Hint masks + counts (off-diagonal valid pairs only, model.py L1278-1288).
    let mut yes_m = vec![vec![false; n]; n];
    let mut no_m = vec![vec![false; n]; n];
    for i in 0..n {
        for j in 0..n {
            if !(item_mask[i] && item_mask[j] && i != j) {
                continue;
            }
            let h = inp.pair_hints[i][j];
            if h == 1 {
                yes_m[i][j] = true;
            }
            if h == 2 || h == 3 {
                no_m[i][j] = true;
            }
        }
    }
    let cnt_yes: usize = yes_m.iter().map(|r| r.iter().filter(|&&b| b).count()).sum();
    let cnt_no: usize = no_m.iter().map(|r| r.iter().filter(|&&b| b).count()).sum();
    let has_yes = cnt_yes > 0;
    let has_no = cnt_no > 0;
    let has_hints = has_yes || has_no;
    let f_has_hints = has_hints as u32 as f32;

    // hint_rule_mlp: LayerNorm(384) -> Linear(384,256) -> GELU -> Linear(256,256).
    let mut hint_feat = vec![0.0f32; 3 * c];
    if has_yes {
        for k in 0..c {
            let mut s = 0.0f32;
            for i in 0..n {
                for j in 0..n {
                    if yes_m[i][j] {
                        s += z_base[i][j][k];
                    }
                }
            }
            hint_feat[k] = s / (cnt_yes as f32).max(1.0);
        }
    }
    if has_no {
        for k in 0..c {
            let mut s = 0.0f32;
            for i in 0..n {
                for j in 0..n {
                    if no_m[i][j] {
                        s += z_base[i][j][k];
                    }
                }
            }
            hint_feat[c + k] = s / (cnt_no as f32).max(1.0);
        }
    }
    for k in 0..c {
        hint_feat[2 * c + k] = hint_feat[k] - hint_feat[c + k];
    }
    layernorm(
        &mut hint_feat,
        &w.pf_hint_rule_mlp0.0,
        &w.pf_hint_rule_mlp0.1,
    );
    let mut m1 = vec![0.0f32; 2 * c];
    linear_bias(
        &mut m1,
        &w.pf_hint_rule_mlp1.0,
        Some(&w.pf_hint_rule_mlp1.1),
        &hint_feat,
        2 * c,
        3 * c,
    );
    for v in m1.iter_mut() {
        *v = gelu_erf(*v);
    }
    let mut rule = vec![0.0f32; 2 * c];
    linear_bias(
        &mut rule,
        &w.pf_hint_rule_mlp3.0,
        Some(&w.pf_hint_rule_mlp3.1),
        &m1,
        2 * c,
        2 * c,
    );
    for i in 0..n {
        for j in 0..n {
            for k in 0..c {
                let h_scale = rule[k];
                let h_shift = rule[c + k];
                z[i][j][k] = z[i][j][k] * (1.0 + f_has_hints * h_scale) + f_has_hints * h_shift;
            }
        }
    }

    // hint_sym: r_sym = u_i ⊙ u_j over [n, n, 256] (model.py L1297-1304).
    let mut u_sym = vec![0.0f32; n * HINT_SYMDIM];
    for i in 0..n {
        let x = &hi[i * d..(i + 1) * d];
        linear(
            &mut u_sym[i * HINT_SYMDIM..(i + 1) * HINT_SYMDIM],
            &w.pf_hint_sym_proj,
            x,
            HINT_SYMDIM,
            d,
        );
        layernorm(
            &mut u_sym[i * HINT_SYMDIM..(i + 1) * HINT_SYMDIM],
            &w.pf_hint_sym_norm.0,
            &w.pf_hint_sym_norm.1,
        );
    }
    let mut w_sym = vec![0.0f32; HINT_SYMDIM];
    if has_hints {
        for k in 0..HINT_SYMDIM {
            let mut mu_y = 0.0f32;
            let mut mu_n = 0.0f32;
            if cnt_yes > 0 {
                let mut s = 0.0f32;
                for i in 0..n {
                    for j in 0..n {
                        if yes_m[i][j] {
                            s += u_sym[i * HINT_SYMDIM + k] * u_sym[j * HINT_SYMDIM + k];
                        }
                    }
                }
                mu_y = s / cnt_yes as f32;
            }
            if cnt_no > 0 {
                let mut s = 0.0f32;
                for i in 0..n {
                    for j in 0..n {
                        if no_m[i][j] {
                            s += u_sym[i * HINT_SYMDIM + k] * u_sym[j * HINT_SYMDIM + k];
                        }
                    }
                }
                mu_n = s / cnt_no as f32;
            }
            w_sym[k] = (has_yes as u32 as f32) * mu_y - (has_no as u32 as f32) * mu_n;
        }
        let norm = w_sym.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cap = norm.tanh();
        for v in w_sym.iter_mut() {
            *v = (*v / (norm + 1e-4)) * cap;
        }
    }
    let mut r_sym = vec![0.0f32; HINT_SYMDIM];
    let mut hint_out = vec![0.0f32; c];
    for i in 0..n {
        for j in 0..n {
            for k in 0..HINT_SYMDIM {
                r_sym[k] = u_sym[i * HINT_SYMDIM + k] * u_sym[j * HINT_SYMDIM + k] * w_sym[k];
            }
            linear(&mut hint_out, &w.pf_hint_sym_out, &r_sym, c, HINT_SYMDIM);
            for k in 0..c {
                z[i][j][k] += hint_out[k];
            }
        }
    }

    // hint_asym: r_asym = v_i - v_j over [n, n, 128]; produces shared w_asym_s [1, 128]
    // + direct_order_hint_score (model.py L1306-1313, L1335-1337).
    let mut v_asym = vec![0.0f32; n * HINT_ASYMDIM];
    for i in 0..n {
        let x = &hi[i * d..(i + 1) * d];
        linear(
            &mut v_asym[i * HINT_ASYMDIM..(i + 1) * HINT_ASYMDIM],
            &w.pf_hint_asym_proj,
            x,
            HINT_ASYMDIM,
            d,
        );
        layernorm(
            &mut v_asym[i * HINT_ASYMDIM..(i + 1) * HINT_ASYMDIM],
            &w.pf_hint_asym_norm.0,
            &w.pf_hint_asym_norm.1,
        );
    }
    let mut w_asym = vec![0.0f32; HINT_ASYMDIM];
    if has_hints {
        for k in 0..HINT_ASYMDIM {
            let mut mu_y = 0.0f32;
            let mut mu_n = 0.0f32;
            if cnt_yes > 0 {
                let mut s = 0.0f32;
                for i in 0..n {
                    for j in 0..n {
                        if yes_m[i][j] {
                            s += v_asym[i * HINT_ASYMDIM + k] - v_asym[j * HINT_ASYMDIM + k];
                        }
                    }
                }
                mu_y = s / cnt_yes as f32;
            }
            if cnt_no > 0 {
                let mut s = 0.0f32;
                for i in 0..n {
                    for j in 0..n {
                        if no_m[i][j] {
                            s += v_asym[i * HINT_ASYMDIM + k] - v_asym[j * HINT_ASYMDIM + k];
                        }
                    }
                }
                mu_n = s / cnt_no as f32;
            }
            w_asym[k] = (has_yes as u32 as f32) * mu_y - (has_no as u32 as f32) * mu_n;
        }
        let norm = w_asym.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cap = norm.tanh();
        for v in w_asym.iter_mut() {
            *v = (*v / (norm + 1e-4)) * cap;
        }
    }
    // w_asym_s is per-block [bsz=1, 128] (`model.py` L1312 & L2829).
    let w_asym_s = vec![w_asym];
    let mut direct_order_hint_score = vec![vec![0.0f32; n]; n];
    let mut r_asym = vec![0.0f32; HINT_ASYMDIM];
    let inv_sqrt_128 = 1.0 / (HINT_ASYMDIM as f32).sqrt();
    for i in 0..n {
        for j in 0..n {
            let mut dot = 0.0f32;
            for k in 0..HINT_ASYMDIM {
                let r = (v_asym[i * HINT_ASYMDIM + k] - v_asym[j * HINT_ASYMDIM + k])
                    * w_asym_s[0][k];
                r_asym[k] = r;
                dot += r;
            }
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            direct_order_hint_score[i][j] = dot * inv_sqrt_128 * pm;
            linear(&mut hint_out, &w.pf_hint_asym_out, &r_asym, c, HINT_ASYMDIM);
            for k in 0..c {
                z[i][j][k] += hint_out[k];
            }
        }
    }

    // hint_subspace: u_sub [n, 32, 16] L2-normalized; exact model.py L1315-1333.
    let mut u_sub = vec![0.0f32; n * N_SUBSPACES * SUBSPACE_DIM];
    for i in 0..n {
        let x = &hi[i * d..(i + 1) * d];
        let dst = i * N_SUBSPACES * SUBSPACE_DIM;
        linear(
            &mut u_sub[dst..dst + N_SUBSPACES * SUBSPACE_DIM],
            &w.pf_hint_subspace_proj,
            x,
            N_SUBSPACES * SUBSPACE_DIM,
            d,
        );
        for hsub in 0..N_SUBSPACES {
            let seg = &mut u_sub[dst + hsub * SUBSPACE_DIM..dst + (hsub + 1) * SUBSPACE_DIM];
            let nn = (seg.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
            for v in seg.iter_mut() {
                *v /= nn;
            }
        }
    }
    let mut mu_yes_h = [0.0f32; N_SUBSPACES];
    let mut mu_no_h = [0.0f32; N_SUBSPACES];
    let mut delta_h = [0.0f32; N_SUBSPACES];
    let mut mid_h = [0.0f32; N_SUBSPACES];
    for hsub in 0..N_SUBSPACES {
        if cnt_yes > 0 {
            let mut s = 0.0f32;
            for i in 0..n {
                for j in 0..n {
                    if yes_m[i][j] {
                        s += sub_at(&u_sub, i, j, hsub);
                    }
                }
            }
            mu_yes_h[hsub] = s / cnt_yes as f32;
        }
        if cnt_no > 0 {
            let mut s = 0.0f32;
            for i in 0..n {
                for j in 0..n {
                    if no_m[i][j] {
                        s += sub_at(&u_sub, i, j, hsub);
                    }
                }
            }
            mu_no_h[hsub] = s / cnt_no as f32;
        }
        delta_h[hsub] = (has_yes as u32 as f32) * mu_yes_h[hsub]
            - (has_no as u32 as f32) * mu_no_h[hsub];
        mid_h[hsub] = if has_yes && has_no {
            0.5 * (mu_yes_h[hsub] + mu_no_h[hsub])
        } else {
            0.0
        };
    }

    let mut sub_feat = vec![vec![vec![0.0f32; N_SUBSPACES * 2]; n]; n];
    let mut direct_sub_score = vec![vec![0.0f32; n]; n];
    for i in 0..n {
        for j in 0..n {
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            for hsub in 0..N_SUBSPACES {
                let sim = sub_at(&u_sub, i, j, hsub);
                let centered = sim - mid_h[hsub];
                sub_feat[i][j][hsub] = centered * delta_h[hsub] * pm;
                sub_feat[i][j][N_SUBSPACES + hsub] = sim * delta_h[hsub] * pm;
            }
        }
    }
    // Softmax(temp * delta_h) * tanh(4 * relu(delta_h)) — exact model.py L1331-1332.
    let temp = w.pf_hint_subspace_log_temp.exp().clamp(1.0, 25.0);
    let mut w_h = [0.0f32; N_SUBSPACES];
    {
        let mx = (0..N_SUBSPACES)
            .map(|h| temp * delta_h[h])
            .fold(f32::NEG_INFINITY, f32::max);
        let mut denom = 0.0f32;
        let mut es = [0.0f32; N_SUBSPACES];
        for hsub in 0..N_SUBSPACES {
            let e = (temp * delta_h[hsub] - mx).exp();
            es[hsub] = e;
            denom += e;
        }
        for hsub in 0..N_SUBSPACES {
            w_h[hsub] = (es[hsub] / denom) * (4.0 * delta_h[hsub].max(0.0)).tanh();
        }
    }
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0f32;
            for hsub in 0..N_SUBSPACES {
                let sim = sub_at(&u_sub, i, j, hsub);
                let centered = sim - mid_h[hsub];
                s += centered * w_h[hsub];
            }
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            direct_sub_score[i][j] = s * pm;
        }
    }
    for i in 0..n {
        for j in 0..n {
            linear(
                &mut hint_out,
                &w.pf_hint_subspace_out,
                &sub_feat[i][j],
                c,
                N_SUBSPACES * 2,
            );
            for k in 0..c {
                z[i][j][k] += hint_out[k];
            }
        }
    }

    // Embeddings + diag + extra_z0 (phrase_to_pair + recycle_z0 + intrinsic z0)
    // + pair_mask zeroing (model.py L1339-1353 & L2663-2679).
    for i in 0..n {
        for j in 0..n {
            let side_pair_idx = (inp.item_sides[i] * 2 + inp.item_sides[j]) as usize;
            let hint = inp.pair_hints[i][j].clamp(0, 3) as usize;
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            for k in 0..c {
                let mut val = z[i][j][k]
                    + w.pf_mode_embed[inp.mode_id * c + k]
                    + w.pf_side_pair_embed[side_pair_idx * c + k]
                    + w.pf_hint_embed[hint * c + k];
                if i == j {
                    val += w.pf_diag_embed[k];
                }
                if let Some(ex) = extras {
                    if let Some(p2p) = ex.phrase_to_pair {
                        val += p2p[i][j][k];
                    }
                    if let Some(rec) = ex.recycle_z0 {
                        val += rec[i][j][k];
                    }
                }
                z[i][j][k] = val * pm;
            }
        }
    }
    if let Some(int_out) = extras.and_then(|ex| ex.intrinsic) {
        let int_z0 = intrinsic_project_z0(w, int_out, &item_mask);
        for i in 0..n {
            for j in 0..n {
                for k in 0..c {
                    z[i][j][k] += int_z0[i][j][k];
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            for k in 0..c {
                z[i][j][k] *= pm;
            }
        }
    }

    // inv_n (exclude_diag_in_triangles = true): n > 2 -> 1/(n-2), else 0.
    let n_valid = item_mask.iter().filter(|&&b| b).count();
    let inv_n = if n_valid > 2 {
        1.0 / (n_valid - 2) as f32
    } else {
        0.0
    };

    // 3 layers (tri_path -> tri_out -> tri_in -> row_attn -> col_attn -> FFN).
    for lw in &w.pf_layers {
        tri_update(&mut z, n, &item_mask, &lw.tri_path, "path", inv_n);
        tri_update(&mut z, n, &item_mask, &lw.tri_out, "outgoing", inv_n);
        tri_update(&mut z, n, &item_mask, &lw.tri_in, "incoming", inv_n);
        axial(
            &mut z,
            n,
            &item_mask,
            &lw.row_attn_qkv,
            &lw.row_attn_out,
            &lw.row_attn_norm,
            &lw.row_attn_gate,
            "row",
        );
        axial(
            &mut z,
            n,
            &item_mask,
            &lw.col_attn_qkv,
            &lw.col_attn_out,
            &lw.col_attn_norm,
            &lw.col_attn_gate,
            "col",
        );
        // FFN: LayerNorm(128) -> Linear(128,256)+b -> GELU -> Linear(256,128)+b -> +z*pm.
        let mut z_next = z.clone();
        let mut f = vec![0.0f32; c];
        let mut up = vec![0.0f32; 2 * c];
        let mut down = vec![0.0f32; c];
        for i in 0..n {
            for j in 0..n {
                f.copy_from_slice(&z[i][j]);
                layernorm(&mut f, &lw.ffn_norm.0, &lw.ffn_norm.1);
                linear_bias(&mut up, &lw.ffn_up.0, Some(&lw.ffn_up.1), &f, 2 * c, c);
                for v in up.iter_mut() {
                    *v = gelu_erf(*v);
                }
                linear_bias(&mut down, &lw.ffn_down.0, Some(&lw.ffn_down.1), &up, c, 2 * c);
                let pm = if item_mask[i] && item_mask[j] {
                    1.0f32
                } else {
                    0.0f32
                };
                for k in 0..c {
                    z_next[i][j][k] = z[i][j][k] + down[k] * pm;
                }
            }
        }
        z = z_next;
    }

    // norm_final * pair_mask (model.py L1366).
    for i in 0..n {
        for j in 0..n {
            layernorm(&mut z[i][j], &w.pf_norm_final.0, &w.pf_norm_final.1);
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            for k in 0..c {
                z[i][j][k] *= pm;
            }
        }
    }

    // Post-pairformer IntrinsicPairBranch::fuse (model.py L2680-2681).
    if let Some(int_out) = extras.and_then(|ex| ex.intrinsic) {
        intrinsic_fuse(w, &mut z, int_out, &item_mask);
    }

    PairformerOutput {
        z,
        sub_feat,
        direct_sub_score,
        w_asym_s,
        direct_order_hint_score,
    }
}

fn sub_at(u: &[f32], i: usize, j: usize, hsub: usize) -> f32 {
    let base = SUBSPACE_DIM;
    let off_i = i * N_SUBSPACES * base + hsub * base;
    let off_j = j * N_SUBSPACES * base + hsub * base;
    let a = &u[off_i..off_i + base];
    let b = &u[off_j..off_j + base];
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Copy)]
enum TriMode {
    Path,
    Outgoing,
    Incoming,
}

/// One `TriangleUpdate` with `exclude_diag = true` and `use_selective_witness = true`
/// (`model.py` L962-1083).
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
fn tri_update(
    z: &mut [Vec<Vec<f32>>],
    n: usize,
    item_mask: &[bool],
    lw: &WeaveTriPath,
    mode: &str,
    inv_n: f32,
) {
    let mode = match mode {
        "path" => TriMode::Path,
        "outgoing" => TriMode::Outgoing,
        _ => TriMode::Incoming,
    };
    let c = PAIR_DIM;
    let mut xz = vec![vec![vec![0.0f32; c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            xz[i][j] = z[i][j].clone();
            layernorm(&mut xz[i][j], &lw.norm_in.0, &lw.norm_in.1);
        }
    }

    // a, b: proj * sigmoid(gate) * m_src (pair_mask & off_diag, model.py L1007-1017).
    let mut m_src = vec![vec![false; n]; n];
    let mut a = vec![vec![vec![0.0f32; c]; n]; n];
    let mut b = vec![vec![vec![0.0f32; c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            if !(item_mask[i] && item_mask[j] && i != j) {
                continue;
            }
            m_src[i][j] = true;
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

    // tri[i][j][k] = sum_{kk != i, kk != j} (...) * inv_n (exact exclude_diag).
    let valid_tri = inv_n > 0.0;
    let mut tri = vec![vec![vec![0.0f32; c]; n]; n];
    if valid_tri {
        for i in 0..n {
            for j in 0..n {
                for kk in 0..n {
                    if kk == i || kk == j {
                        continue;
                    }
                    match mode {
                        TriMode::Path => {
                            for k in 0..c {
                                tri[i][j][k] += a[i][kk][k] * b[kk][j][k];
                            }
                        }
                        TriMode::Outgoing => {
                            for k in 0..c {
                                tri[i][j][k] += a[i][kk][k] * b[j][kk][k];
                            }
                        }
                        TriMode::Incoming => {
                            for k in 0..c {
                                tri[i][j][k] += a[kk][i][k] * b[kk][j][k];
                            }
                        }
                    }
                }
                for k in 0..c {
                    tri[i][j][k] *= inv_n;
                }
            }
        }
    }

    // Selective witness branch (precompute sa/sb/wa/wb once per tri_update).
    let h_w = 4usize;
    let d_h = c / h_w;
    let mut sa = vec![vec![[0.0f32; 4]; n]; n];
    let mut sb = vec![vec![[0.0f32; 4]; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut ta = [0.0f32; 4];
            let mut tb = [0.0f32; 4];
            linear_bias(
                &mut ta,
                &lw.witness_score_a.0,
                Some(&lw.witness_score_a.1),
                &xz[i][j],
                h_w,
                c,
            );
            linear_bias(
                &mut tb,
                &lw.witness_score_b.0,
                Some(&lw.witness_score_b.1),
                &xz[i][j],
                h_w,
                c,
            );
            for h in 0..h_w {
                sa[i][j][h] = 4.0 * (ta[h] / 4.0).tanh();
                sb[i][j][h] = 4.0 * (tb[h] / 4.0).tanh();
            }
        }
    }

    // Safe softmax per exact model.py L1042-1062:
    //   path:     wa = softmax(sa, dim=2) [i][h][kk], wb = softmax(sb, dim=1) [j][h][kk]
    //   outgoing: wa = softmax(sa, dim=2) [i][h][kk], wb = softmax(sb, dim=2) [j][h][kk]
    //   incoming: wa = softmax(sa, dim=1) [i][h][kk], wb = softmax(sb, dim=1) [j][h][kk]
    //     (for incoming, wa[i][h][kk] = softmax over first idx of sa[kk][i][h])
    let mut wa = vec![vec![[0.0f32; 4]; n]; n];
    let mut wb = vec![vec![[0.0f32; 4]; n]; n];
    for h in 0..h_w {
        // wa
        for i in 0..n {
            let mut mx = f32::NEG_INFINITY;
            let mut any = false;
            for kk in 0..n {
                let valid = match mode {
                    TriMode::Path | TriMode::Outgoing => m_src[i][kk],
                    TriMode::Incoming => m_src[kk][i],
                };
                if !valid {
                    continue;
                }
                any = true;
                let v = match mode {
                    TriMode::Path | TriMode::Outgoing => sa[i][kk][h],
                    TriMode::Incoming => sa[kk][i][h],
                };
                if v > mx {
                    mx = v;
                }
            }
            if !any {
                continue;
            }
            let mut den = 0.0f32;
            let mut es = [0.0f32; 64];
            let mut use_heap = n > 64;
            let mut es_vec = if use_heap { vec![0.0f32; n] } else { Vec::new() };
            for kk in 0..n {
                let valid = match mode {
                    TriMode::Path | TriMode::Outgoing => m_src[i][kk],
                    TriMode::Incoming => m_src[kk][i],
                };
                if !valid {
                    continue;
                }
                let v = match mode {
                    TriMode::Path | TriMode::Outgoing => sa[i][kk][h],
                    TriMode::Incoming => sa[kk][i][h],
                };
                let e = (v - mx).max(-80.0).exp();
                if use_heap {
                    es_vec[kk] = e;
                } else {
                    es[kk] = e;
                }
                den += e;
            }
            let inv = 1.0 / den.max(1e-30);
            for kk in 0..n {
                let e = if use_heap { es_vec[kk] } else { es[kk] };
                wa[i][kk][h] = e * inv;
            }
            let _ = &mut use_heap;
        }
        // wb
        for j in 0..n {
            let mut mx = f32::NEG_INFINITY;
            let mut any = false;
            for kk in 0..n {
                let valid = match mode {
                    TriMode::Path | TriMode::Incoming => m_src[kk][j],
                    TriMode::Outgoing => m_src[j][kk],
                };
                if !valid {
                    continue;
                }
                any = true;
                let v = match mode {
                    TriMode::Path | TriMode::Incoming => sb[kk][j][h],
                    TriMode::Outgoing => sb[j][kk][h],
                };
                if v > mx {
                    mx = v;
                }
            }
            if !any {
                continue;
            }
            let mut den = 0.0f32;
            let mut es = [0.0f32; 64];
            let mut es_vec = if n > 64 { vec![0.0f32; n] } else { Vec::new() };
            for kk in 0..n {
                let valid = match mode {
                    TriMode::Path | TriMode::Incoming => m_src[kk][j],
                    TriMode::Outgoing => m_src[j][kk],
                };
                if !valid {
                    continue;
                }
                let v = match mode {
                    TriMode::Path | TriMode::Incoming => sb[kk][j][h],
                    TriMode::Outgoing => sb[j][kk][h],
                };
                let e = (v - mx).max(-80.0).exp();
                if n > 64 {
                    es_vec[kk] = e;
                } else {
                    es[kk] = e;
                }
                den += e;
            }
            let inv = 1.0 / den.max(1e-30);
            for kk in 0..n {
                let e = if n > 64 { es_vec[kk] } else { es[kk] };
                wb[j][kk][h] = e * inv;
            }
        }
    }

    let n_valid = item_mask.iter().filter(|&&b| b).count() as f32;
    let support = (n_valid - 1.0).max(1.0);
    let n_eff_off = support * support / (n_valid - 2.0).max(1.0);

    let mut po = vec![0.0f32; c];
    let mut go = vec![0.0f32; c];
    let mut tri_sel = vec![0.0f32; c];
    let mut sel_in = vec![0.0f32; c + h_w];
    let mut sel_out = vec![0.0f32; c];

    for i in 0..n {
        for j in 0..n {
            linear_bias(&mut po, &lw.proj_out.0, Some(&lw.proj_out.1), &tri[i][j], c, c);
            linear_bias(&mut go, &lw.gate_out.0, Some(&lw.gate_out.1), &xz[i][j], c, c);

            // Selective witness [tri_sel | r_ij[0..4]] per cell (model.py L1030-1079).
            tri_sel.fill(0.0);
            let mut denom = [0.0f32; 4];
            for h in 0..h_w {
                let mut s = [0.0f32; 64]; // d_h == 32 <= 64
                let mut d_acc = 0.0f32;
                for kk in 0..n {
                    let w_a = wa[i][kk][h];
                    let w_b = wb[j][kk][h];
                    let prod = w_a * w_b;
                    if prod == 0.0 {
                        continue;
                    }
                    d_acc += prod;
                    let (ai, bj) = match mode {
                        TriMode::Path => ((i, kk), (kk, j)),
                        TriMode::Outgoing => ((i, kk), (j, kk)),
                        TriMode::Incoming => ((kk, i), (kk, j)),
                    };
                    for dd in 0..d_h {
                        let col = h * d_h + dd;
                        s[dd] += a[ai.0][ai.1][col] * w_a * b[bj.0][bj.1][col] * w_b;
                    }
                }
                denom[h] = d_acc;
                let denom_safe = d_acc.max(1e-30);
                for dd in 0..d_h {
                    tri_sel[h * d_h + dd] = s[dd] / denom_safe;
                }
                // Exact per-head r_ij[h] (model.py L1066-1077):
                let n_eff = if valid_tri {
                    if i != j { n_eff_off } else { support }
                } else {
                    1.0
                };
                let r_h = if valid_tri && denom[h] > 1e-25 {
                    (denom[h].max(1e-30) * n_eff).max(1e-30).ln().clamp(-6.0, 6.0)
                } else {
                    0.0
                };
                sel_in[c + h] = r_h;
            }
            sel_in[..c].copy_from_slice(&tri_sel);
            linear_bias(
                &mut sel_out,
                &lw.proj_sel_out.0,
                Some(&lw.proj_sel_out.1),
                &sel_in,
                c,
                c + h_w,
            );

            // exclude_diag gate + pair_mask (model.py L1081-1083).
            let pm = if valid_tri && item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            for k in 0..c {
                z[i][j][k] += (po[k] + sel_out[k]) * sigmoid_f32(go[k]) * pm;
            }
        }
    }
}

/// One `AxialAttention2D` (`model.py` L1086-1136): LayerNorm -> QKV (kept
/// intact while heads attend!) -> out_proj+b * sigmoid(gate+b) * pair_mask.
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
fn axial(
    z: &mut [Vec<Vec<f32>>],
    n: usize,
    item_mask: &[bool],
    qkv: &[f32],
    attn_out: &(Vec<f32>, Vec<f32>),
    attn_norm: &(Vec<f32>, Vec<f32>),
    attn_gate: &(Vec<f32>, Vec<f32>),
    axis: &str,
) {
    let c = PAIR_DIM;
    let hd = c / PF_HEADS;
    let scale = 1.0 / (hd as f32).sqrt();

    let mut xz = vec![vec![vec![0.0f32; c]; n]; n];
    let mut qkv_all = vec![vec![vec![0.0f32; 3 * c]; n]; n];
    for i in 0..n {
        for j in 0..n {
            xz[i][j] = z[i][j].clone();
            layernorm(&mut xz[i][j], &attn_norm.0, &attn_norm.1);
            linear(&mut qkv_all[i][j], qkv, &xz[i][j], 3 * c, c);
        }
    }

    // Attention output buffer SEPARATE from qkv_all so queries are never overwritten.
    let mut attn_cat = vec![vec![vec![0.0f32; c]; n]; n];
    for a1 in 0..n {
        for h in 0..PF_HEADS {
            for a2q in 0..n {
                let (iq, jq) = if axis == "col" { (a2q, a1) } else { (a1, a2q) };
                let q = &qkv_all[iq][jq][h * hd..(h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                let mut sc = vec![f32::NEG_INFINITY; n];
                let mut any = false;
                for a2k in 0..n {
                    if !item_mask[a2k] {
                        continue;
                    }
                    any = true;
                    let (ik, jk) = if axis == "col" { (a2k, a1) } else { (a1, a2k) };
                    let k = &qkv_all[ik][jk][c + h * hd..c + (h + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[d] * k[d];
                    }
                    let s = dot * scale;
                    sc[a2k] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut acc = vec![0.0f32; hd];
                if !any {
                    // Exact model.py L1124-1129: when all keys are masked,
                    // `safe_key_valid` unmasks all keys -> uniform 1/n softmax.
                    let inv = 1.0 / n as f32;
                    for a2k in 0..n {
                        let (ik, jk) = if axis == "col" { (a2k, a1) } else { (a1, a2k) };
                        let v = &qkv_all[ik][jk][2 * c + h * hd..2 * c + (h + 1) * hd];
                        for d in 0..hd {
                            acc[d] += v[d] * inv;
                        }
                    }
                } else {
                    let mut denom = 0.0f32;
                    for a2k in 0..n {
                        let s = sc[a2k];
                        if s == f32::NEG_INFINITY {
                            continue;
                        }
                        let e = (s - mx).exp();
                        denom += e;
                        let (ik, jk) = if axis == "col" { (a2k, a1) } else { (a1, a2k) };
                        let v = &qkv_all[ik][jk][2 * c + h * hd..2 * c + (h + 1) * hd];
                        for d in 0..hd {
                            acc[d] += e * v[d];
                        }
                    }
                    let inv = 1.0 / denom;
                    for d in 0..hd {
                        acc[d] *= inv;
                    }
                }
                attn_cat[iq][jq][h * hd..(h + 1) * hd].copy_from_slice(&acc);
            }
        }
    }

    // Compose: out_proj(attn_cat) * sigmoid(gate(xz)) * pair_mask + z.
    let mut op = vec![0.0f32; c];
    let mut gt = vec![0.0f32; c];
    for i in 0..n {
        for j in 0..n {
            linear_bias(
                &mut op,
                &attn_out.0,
                Some(&attn_out.1),
                &attn_cat[i][j],
                c,
                c,
            );
            linear_bias(
                &mut gt,
                &attn_gate.0,
                Some(&attn_gate.1),
                &xz[i][j],
                c,
                c,
            );
            let pm = if item_mask[i] && item_mask[j] {
                1.0f32
            } else {
                0.0f32
            };
            for k in 0..c {
                z[i][j][k] += op[k] * sigmoid_f32(gt[k]) * pm;
            }
        }
    }
}

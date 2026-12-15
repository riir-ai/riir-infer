//! Held-out evaluation + decode: bits-per-byte, greedy suffix, and the
//! KV-cached incremental decode.
//!
//! Ported from the frozen pixel-rs port's `eval.rs`. The KV arm
//! ([`decode_step`]) is the ports' own: "same math as the last row of a full
//! `forward` at t = pos + 1 — a full re-forward recomputes every prefix row
//! only to discard it". The growing-context RE-FORWARD stays the reference
//! decode ([`forward_eval`] per step, the `PIXEL_EVAL=full` posture); the KV
//! arm is the parity-gated fast path — never a silent swap (Issue 1330).

use crate::kernels::{argmax_row, bias_rows, gelu_inplace, layernorm_fwd, softmax_row, vadd_slice};
use crate::layout::Kind;
use crate::pixel::forward;
use crate::trunk::{BkCache, Fwd};

// ───────── evaluate + suffix ─────────
/// Eval-only forward, batch-sharded across 2 threads when `th >= 2`.
/// Rows are independent and each half is a multiple of 4 rows (so the GEMM
/// 4-row tile / remainder split is unchanged): the concatenated logits are
/// bit-identical to `forward` over the whole batch. The cache is not kept.
#[allow(clippy::too_many_arguments)] // port signature: flat args keep the ported call shape readable
pub fn forward_eval(
    l: &crate::Layout,
    p: &[f32],
    x3: &[f32],
    ids: &[u32],
    b: usize,
    t: usize,
    th: usize,
    keep_kv: bool,
) -> Fwd {
    let half = b / 2;
    if th < 2 || b < 2 || !b.is_multiple_of(2) || !(half * t).is_multiple_of(4) {
        return forward(l, p, x3, ids, b, t, th);
    }
    let (xa, xb) = if x3.is_empty() {
        (x3, x3)
    } else {
        x3.split_at(half * t * 3)
    };
    let (ia, ib) = if ids.is_empty() {
        (ids, ids)
    } else {
        ids.split_at(half * t)
    };
    let (fa, fb) = std::thread::scope(|s| {
        let hb = s.spawn(|| forward(l, p, xb, ib, half, t, 1));
        let fa = forward(l, p, xa, ia, half, t, 1);
        (fa, hb.join().unwrap())
    });
    let cat = |a: &[f32], b: &[f32]| {
        let mut v = Vec::with_capacity(a.len() + b.len());
        v.extend_from_slice(a);
        v.extend_from_slice(b);
        v
    };
    let lg3 = [
        cat(&fa.lg3[0], &fb.lg3[0]),
        cat(&fa.lg3[1], &fb.lg3[1]),
        cat(&fa.lg3[2], &fb.lg3[2]),
    ];
    let lg1 = cat(&fa.lg1, &fb.lg1);
    // the incremental decoder seeds its K/V cache from this pass's qkv rows
    let blocks: Vec<BkCache> = if keep_kv {
        fa.cache
            .blocks
            .iter()
            .zip(&fb.cache.blocks)
            .map(|(x, y)| BkCache {
                x_in: Vec::new(),
                n1: Vec::new(),
                qkv: cat(&x.qkv, &y.qkv),
                probs: Vec::new(),
                attn: Vec::new(),
                x_mid: Vec::new(),
                n2: Vec::new(),
                f1: Vec::new(),
                f1pre: Vec::new(),
            })
            .collect()
    } else {
        Vec::new()
    };
    Fwd {
        lg3,
        lg1,
        cache: crate::trunk::Cache {
            b,
            t,
            x_final: Vec::new(),
            blocks,
            xn: Vec::new(),
            gh: Vec::new(),
            bh: Vec::new(),
            rsel: Vec::new(),
            gsel: Vec::new(),
            cx3: Vec::new(),
        },
    }
}

/// Per-layer K/V rows of the positions decoded so far: `[layer][b][tmax][h]`.
pub struct KvCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub tmax: usize,
}

impl KvCache {
    /// Seed positions `0..t0` from a teacher-forced pass over the same prefix
    /// (`blocks[li].qkv` is `[b * t_used][3h]`; causal attention makes those
    /// rows independent of everything at or after `t0`).
    pub fn seed(
        l: &crate::Layout,
        blocks: &[BkCache],
        b: usize,
        t_used: usize,
        t0: usize,
        tmax: usize,
    ) -> KvCache {
        let h = l.h;
        let mut k = Vec::with_capacity(l.layers);
        let mut v = Vec::with_capacity(l.layers);
        for bc in blocks {
            let mut kc = vec![0.0f32; b * tmax * h];
            let mut vc = vec![0.0f32; b * tmax * h];
            for bi in 0..b {
                for j in 0..t0 {
                    let src = (bi * t_used + j) * 3 * h;
                    let dst = (bi * tmax + j) * h;
                    kc[dst..dst + h].copy_from_slice(&bc.qkv[src + h..src + 2 * h]);
                    vc[dst..dst + h].copy_from_slice(&bc.qkv[src + 2 * h..src + 3 * h]);
                }
            }
            k.push(kc);
            v.push(vc);
        }
        KvCache { k, v, tmax }
    }
}

/// Pixel-surface spelling of [`decode_step_spelled`] (the ports' LN epsilon
/// and the pixel softmax reduction).
pub fn decode_step(
    l: &crate::Layout,
    p: &[f32],
    x: Vec<f32>,
    pos: usize,
    kv: &mut KvCache,
    b: usize,
) -> Vec<f32> {
    decode_step_spelled(l, p, x, pos, kv, b, 1e-5, 1e-5, softmax_row, None)
}

/// One decode step for all `b` rows: `x` is the new position's input
/// (`[b][h]`, embedding + position already added) at index `pos`; attends
/// over the cached positions `0..pos` plus itself and returns the final-LN
/// states. Same math as the last row of a full `forward` at t = pos + 1 — a
/// full re-forward recomputes every prefix row only to discard it.
///
/// `ln_eps` is the block LayerNorm epsilon (the trunk's hardcoded 1e-5),
/// `final_eps` the final LN's (the omni config carries its own), and
/// `softmax` the surface's reduction (`softmax_row` pixel/shared-eval,
/// `softmax_row_omni` omni). The omni decode lane (Issue 1330 true-KV) runs
/// this at the omni spelling; parity is the 1e-4-logit + greedy-identity
/// bit claim, the incumbent's per-iteration recompute makes its
/// own cached-row bits recompute-path dependent — a cache must freeze one).
///
/// `pack` routes the four per-layer GEMMs through a session packed-weight
/// cache ([`crate::decode_pack::DecoderPack`], Issue 1333) — bit-identical
/// outputs by construction (the packed bytes are the per-call pack's own);
/// `None` keeps the per-call repack (the trunk/reference shape).
#[allow(clippy::too_many_arguments)] // deliberate: the spelled step carries the surface's two eps + softmax reduction + the optional session pack
pub fn decode_step_spelled(
    l: &crate::Layout,
    p: &[f32],
    mut x: Vec<f32>,
    pos: usize,
    kv: &mut KvCache,
    b: usize,
    ln_eps: f32,
    final_eps: f32,
    softmax: fn(&mut [f32]),
    pack: Option<&crate::decode_pack::DecoderPack>,
) -> Vec<f32> {
    let h = l.h;
    let heads = l.heads;
    let dh = h / heads;
    let ffn = l.ffn;
    let sq = (dh as f32).sqrt();
    let t = pos + 1;
    let tmax = kv.tmax;
    let mut sc = vec![0.0f32; t];
    for li in 0..l.layers {
        let base = 3 + li * 12;
        let (ln1w, ln1b) = (l.off(base), l.off(base + 1));
        let qkvwi = l.off(base + 2);
        let projwi = l.off(base + 4);
        let (ln2w, ln2b) = (l.off(base + 6), l.off(base + 7));
        let (f1wi, f1bi) = (l.off(base + 8), l.off(base + 9));
        let (f2wi, f2bi) = (l.off(base + 10), l.off(base + 11));
        let lp = pack.map(|pk| &pk.layers[li]);
        let mut n1 = x.clone();
        layernorm_fwd(&mut n1, &p[ln1w..ln1w + h], &p[ln1b..ln1b + h], h, ln_eps);
        let mut qkv = vec![0.0f32; b * 3 * h];
        step_nt(
            &n1,
            &p[qkvwi..qkvwi + 3 * h * h],
            lp.map(|w| &w.qkv),
            b,
            h,
            3 * h,
            &mut qkv,
        );
        let mut attn = vec![0.0f32; b * h];
        let (kc, vc) = (&mut kv.k[li], &mut kv.v[li]);
        for bi in 0..b {
            let row = &qkv[bi * 3 * h..(bi + 1) * 3 * h];
            let dst = (bi * tmax + pos) * h;
            kc[dst..dst + h].copy_from_slice(&row[h..2 * h]);
            vc[dst..dst + h].copy_from_slice(&row[2 * h..3 * h]);
            for hd in 0..heads {
                let off = hd * dh;
                let q = &row[off..off + dh];
                for (j, s) in sc.iter_mut().enumerate() {
                    let kr = &kc[(bi * tmax + j) * h + off..(bi * tmax + j) * h + off + dh];
                    let mut acc = 0.0f32;
                    for (qv, kvv) in q.iter().zip(kr) {
                        acc = qv.mul_add(*kvv, acc);
                    }
                    *s = acc / sq;
                }
                softmax(&mut sc);
                let o = &mut attn[bi * h + off..bi * h + off + dh];
                for (j, &pj) in sc.iter().enumerate() {
                    let vr = &vc[(bi * tmax + j) * h + off..(bi * tmax + j) * h + off + dh];
                    for (ov, vv) in o.iter_mut().zip(vr) {
                        *ov = pj.mul_add(*vv, *ov);
                    }
                }
            }
        }
        let mut po = vec![0.0f32; b * h];
        step_nt(
            &attn,
            &p[projwi..projwi + h * h],
            lp.map(|w| &w.proj),
            b,
            h,
            h,
            &mut po,
        );
        vadd_slice(&mut x, &po);
        let mut n2 = x.clone();
        layernorm_fwd(&mut n2, &p[ln2w..ln2w + h], &p[ln2b..ln2b + h], h, ln_eps);
        let mut f1 = vec![0.0f32; b * ffn];
        step_nt(
            &n2,
            &p[f1wi..f1wi + ffn * h],
            lp.map(|w| &w.f1),
            b,
            h,
            ffn,
            &mut f1,
        );
        bias_rows(&mut f1, ffn, &p[f1bi..f1bi + ffn]);
        gelu_inplace(&mut f1);
        let mut f2o = vec![0.0f32; b * h];
        step_nt(
            &f1,
            &p[f2wi..f2wi + h * ffn],
            lp.map(|w| &w.f2),
            b,
            ffn,
            h,
            &mut f2o,
        );
        bias_rows(&mut f2o, h, &p[f2bi..f2bi + h]);
        vadd_slice(&mut x, &f2o);
    }
    let lnfw = l.off(3 + l.layers * 12);
    let lnfb = l.off(4 + l.layers * 12);
    layernorm_fwd(&mut x, &p[lnfw..lnfw + h], &p[lnfb..lnfb + h], h, final_eps);
    x
}

/// The decode step's GEMM entry: the session pack's packed form when one is
/// carried ([`crate::gemm::gemm_nt_packed`], bit-identical by construction),
/// else the per-call repack (the incumbent shape). Same 1-thread posture as
/// the incumbent body.
fn step_nt(
    a: &[f32],
    w: &[f32],
    packed: Option<&crate::gemm::PackedNt16>,
    m: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
) {
    match packed {
        Some(pk) => crate::gemm::gemm_nt_packed(a, w, pk, m, k, n, c, 1),
        None => crate::gemm::gemm_nt(a, w, m, k, n, c, 1),
    }
}

/// Greedy-decode `steps` tokens per row after a gold prefix of `t0` tokens,
/// reusing the teacher-forced pass `fw` (over `t_used >= t0` gold tokens per
/// row): step 0's logits are `fw`'s row `t0 - 1` verbatim, later steps run
/// one position through `decode_step`. Returns `[b][steps]` row-major.
pub fn greedy_incremental(
    l: &crate::Layout,
    p: &[f32],
    fw: &Fwd,
    b: usize,
    t_used: usize,
    t0: usize,
    steps: usize,
) -> Vec<u32> {
    let h = l.h;
    let (emb_w, _) = l.s(0);
    let (pos_i, _) = l.s(2);
    let hwi = l.off(5 + l.layers * 12);
    let hbi = l.off(6 + l.layers * 12);
    let mut kv = KvCache::seed(l, &fw.cache.blocks, b, t_used, t0, t0 + steps);
    let mut out = vec![0u32; b * steps];
    for r in 0..b {
        let mrow = r * t_used + t0 - 1;
        out[r * steps] = argmax_row(&fw.lg1[mrow * l.v..(mrow + 1) * l.v]) as u32;
    }
    let mut lg = vec![0.0f32; b * l.v];
    for s in 1..steps {
        let pos = t0 + s - 1;
        let mut x = vec![0.0f32; b * h];
        for r in 0..b {
            let id = out[r * steps + s - 1] as usize;
            x[r * h..(r + 1) * h].copy_from_slice(&p[emb_w + id * h..emb_w + (id + 1) * h]);
        }
        bias_rows(&mut x, h, &p[pos_i + pos * h..pos_i + (pos + 1) * h]);
        let xn = decode_step(l, p, x, pos, &mut kv, b);
        lg.fill(0.0);
        crate::gemm::gemm_nt(&xn, &p[hwi..hwi + l.v * h], b, h, l.v, &mut lg, 1);
        bias_rows(&mut lg, l.v, &p[hbi..hbi + l.v]);
        for r in 0..b {
            out[r * steps + s] = argmax_row(&lg[r * l.v..(r + 1) * l.v]) as u32;
        }
    }
    out
}

// ───────── targets + nats-only scoring (the eval half of the ports' CE) ─────────
/// Eval targets for the corpus rows: (m_row, class) pairs, the ports' shape.
pub fn build_targets(
    l: &crate::Layout,
    b: usize,
    t: usize,
    rows: &[Vec<u8>],
    ids_full: &[u32],
    tok: usize,
) -> (Vec<(usize, u32)>, usize) {
    let mut tg = Vec::with_capacity(b);
    match l.kind {
        Kind::Rgb => {
            let n = rows[0].len();
            let tt = n - 3;
            for (r, row) in rows.iter().enumerate().take(b) {
                for ti in 0..tt {
                    let pos = ti / 3;
                    let ch = ti % 3;
                    let byte = row[3 + ti];
                    tg.push((r * t + pos, (ch * 256 + byte as usize) as u32));
                }
            }
            (tg, tt)
        }
        Kind::Token => {
            if l.v == 256 {
                for r in 0..b {
                    for ti in 0..45usize {
                        let p = ti + 2; // logits row predicting position p+1
                        tg.push((r * t + p, ids_full[r * 48 + 3 + ti]));
                    }
                }
                (tg, 45)
            } else {
                let tt = tok - 1;
                for r in 0..b {
                    for ti in 0..tt {
                        tg.push((r * t + ti, ids_full[r * tok + ti + 1]));
                    }
                }
                (tg, tt)
            }
        }
    }
}

/// Summed nats over the target slots (the eval-only CE arm: `scale = 0` in
/// the ports — no dlogits, the trainer half owns those).
pub fn nats_only(l: &crate::Layout, fw: &Fwd, targets: &[(usize, u32)]) -> f64 {
    let mut nats = 0.0f64;
    let mut sm = Vec::with_capacity(257);
    for &(m, code) in targets {
        let row: &[f32] = match l.kind {
            Kind::Rgb => {
                let ch = (code / 256) as usize;
                let cls = (code % 256) as usize;
                let _ = cls;
                &fw.lg3[ch][m * 256..(m + 1) * 256]
            }
            Kind::Token => &fw.lg1[m * l.v..(m + 1) * l.v],
        };
        sm.clear();
        sm.extend_from_slice(row);
        softmax_row(&mut sm);
        let cls = match l.kind {
            Kind::Rgb => (code % 256) as usize,
            Kind::Token => code as usize,
        };
        nats -= (sm[cls] as f64).ln();
    }
    nats
}

/// Held-out evaluation: (bits-per-byte, greedy-suffix correct rows).
///
/// The decode posture is env-switched exactly like the port: the fast KV
/// arm by default, the upstream-shaped full re-forward per generated token
/// on the exact literal `PIXEL_EVAL=full` (the like-for-like work arm —
/// never a silent swap).
#[allow(clippy::too_many_arguments)] // port signature: flat args keep the ported call shape readable
pub fn evaluate(
    l: &crate::Layout,
    p: &[f32],
    rows: &[Vec<u8>],
    ids_full: &[u32],
    tok: usize,
    bpe: &crate::rng::Bpe,
    th: usize,
    _step_done: bool,
) -> (f64, usize) {
    let b = rows.len();
    let fast = std::env::var("PIXEL_EVAL")
        .map(|v| v != "full")
        .unwrap_or(true);
    let (t_used, x3, ids) = match l.kind {
        Kind::Rgb => (16usize, Vec::new(), Vec::new()),
        Kind::Token if l.v == 256 => (47usize, Vec::new(), ids_full.to_vec()),
        Kind::Token => (tok - 1, Vec::new(), ids_full.to_vec()),
    };
    let x3c: Vec<f32> = if l.kind == Kind::Rgb {
        let mut x = Vec::with_capacity(b * 48);
        for r in rows {
            for &byte in r.iter() {
                x.push(byte as f32 / 127.5 - 1.0);
            }
        }
        x
    } else {
        Vec::new()
    };
    let x3ref: &[f32] = if l.kind == Kind::Rgb { &x3c } else { &x3 };
    let dummy: Vec<u32> = Vec::new();
    // row-aligned: take exactly t_used ids from each row (stride may exceed t_used)
    let mut ids_ra: Vec<u32> = Vec::with_capacity(b * t_used);
    if l.kind == Kind::Token {
        let st = if l.v == 256 { 48usize } else { tok };
        for r in 0..b {
            ids_ra.extend_from_slice(&ids[r * st..r * st + t_used]);
        }
    }
    let ids_ref: &[u32] = if l.kind == Kind::Token {
        &ids_ra
    } else {
        &dummy
    };
    let fw = forward_eval(
        l,
        p,
        x3ref,
        ids_ref,
        b,
        t_used,
        th,
        fast && l.kind == Kind::Token,
    );
    let (targets, _) = build_targets(l, b, t_used, rows, ids_full, tok);
    let nats = nats_only(l, &fw, &targets);
    let bpb = nats / (b as f64 * 45.0 * std::f64::consts::LN_2);
    // suffix
    let mut correct = 0usize;
    match l.kind {
        Kind::Rgb => {
            // context = 14 pixels (42 bytes); 2 greedy pixels — generated
            // stored per row (gen buffer), context rebuilt row-aligned each step
            let mut gen_n = vec![0u8; b * 6];
            for ctx_t in 14usize..16 {
                if fast {
                    // the context is the GOLD prefix at both steps, so the logits
                    // are rows ctx_t-1 of the teacher-forced pass already computed
                    for r in 0..b {
                        let mrow = r * t_used + ctx_t - 1;
                        for c in 0..3 {
                            gen_n[r * 6 + (ctx_t - 14) * 3 + c] =
                                argmax_row(&fw.lg3[c][mrow * 256..(mrow + 1) * 256]) as u8;
                        }
                    }
                    continue;
                }
                let mut xc = Vec::with_capacity(b * ctx_t * 3);
                for r in 0..b {
                    xc.extend_from_slice(&x3c[r * 48..r * 48 + ctx_t * 3]);
                }
                let fw = forward_eval(l, p, &xc, &[], b, ctx_t, th, false);
                for r in 0..b {
                    let mrow = r * ctx_t + ctx_t - 1;
                    for c in 0..3 {
                        let row = &fw.lg3[c][mrow * 256..(mrow + 1) * 256];
                        let mut am = 0usize;
                        for (i, &v) in row.iter().enumerate() {
                            if v > row[am] {
                                am = i;
                            }
                        }
                        gen_n[r * 6 + (ctx_t - 14) * 3 + c] = am as u8;
                    }
                }
            }
            for r in 0..b {
                if gen_n[r * 6..r * 6 + 6] == rows[r][42..48] {
                    correct += 1;
                }
            }
        }
        Kind::Token if l.v == 256 => {
            let mut ctx: Vec<u32> = Vec::with_capacity(b * 48);
            for r in 0..b {
                ctx.extend_from_slice(&ids_full[r * 48..r * 48 + 42]);
            }
            let mut t = 42usize;
            if fast {
                let g = greedy_incremental(l, p, &fw, b, t_used, 42, 6);
                let mut grown = Vec::with_capacity(b * (t + 6));
                for r in 0..b {
                    grown.extend_from_slice(&ctx[r * t..r * t + t]);
                    grown.extend_from_slice(&g[r * 6..r * 6 + 6]);
                }
                ctx = grown;
                t += 6;
            }
            for _ in 0..if fast { 0 } else { 6 } {
                let fw = forward_eval(l, p, &[], &ctx, b, t, th, false);
                // collect next ids, then splice them into their ROW slots (row-major)
                let mut nxt = vec![0u32; b];
                for (r, nx) in nxt.iter_mut().enumerate() {
                    let mrow = r * t + t - 1;
                    let row = &fw.lg1[mrow * 256..(mrow + 1) * 256];
                    let mut am = 0usize;
                    for (i, &v) in row.iter().enumerate() {
                        if v > row[am] {
                            am = i;
                        }
                    }
                    *nx = am as u32;
                }
                let mut grown = Vec::with_capacity(b * (t + 1));
                for (r, &nx) in nxt.iter().enumerate() {
                    grown.extend_from_slice(&ctx[r * t..r * t + t]);
                    grown.push(nx);
                }
                ctx = grown;
                t += 1;
            }
            for r in 0..b {
                if ctx[r * 48..r * 48 + 48] == ids_full[r * 48..r * 48 + 48] {
                    correct += 1;
                }
            }
        }
        Kind::Token => {
            // per-row start boundary + 6 greedy tokens; startswith on decoded tails
            let mut all_ok = true;
            // per-row start offsets (token boundary at byte 42 of each row)
            let starts: Vec<usize> = rows
                .iter()
                .take(b)
                .map(|row| bpe.encode(&row[..42]).len())
                .collect();
            // batched row-aligned generation
            let min_start = *starts.iter().min().unwrap();
            let mut ctx: Vec<u32> = Vec::with_capacity(b * (min_start + 6));
            for r in 0..b {
                ctx.extend_from_slice(&ids_full[r * tok..r * tok + starts[r]]);
            }
            let mut t = min_start;
            // the incremental path needs row-aligned gold prefixes of one length
            let inc = fast
                && min_start >= 1
                && min_start <= t_used
                && starts.iter().all(|&s| s == min_start);
            if inc {
                let g = greedy_incremental(l, p, &fw, b, t_used, min_start, 6);
                let mut grown = Vec::with_capacity(b * (t + 6));
                for r in 0..b {
                    grown.extend_from_slice(&ctx[r * t..r * t + t]);
                    grown.extend_from_slice(&g[r * 6..r * 6 + 6]);
                }
                ctx = grown;
                t += 6;
            }
            for _ in 0..if inc { 0 } else { 6 } {
                let fw = forward_eval(l, p, &[], &ctx, b, t, th, false);
                let mut nxt = vec![0u32; b];
                for (r, nx) in nxt.iter_mut().enumerate() {
                    let mrow = r * t + t - 1;
                    let row = &fw.lg1[mrow * l.v..(mrow + 1) * l.v];
                    let mut am = 0usize;
                    for (i, &v) in row.iter().enumerate() {
                        if v > row[am] {
                            am = i;
                        }
                    }
                    *nx = am as u32;
                }
                let mut grown = Vec::with_capacity(b * (t + 1));
                for (r, &nx) in nxt.iter().enumerate() {
                    grown.extend_from_slice(&ctx[r * t..r * t + t]);
                    grown.push(nx);
                }
                ctx = grown;
                t += 1;
            }
            for r in 0..b {
                // generated tokens for row r live at ctx[r*t .. r*t + 6]; the
                // last (t - starts[r]) of them overlap the gold tail positions
                let gen_tail = bpe.decode(&ctx[r * t + starts[r]..r * t + t]);
                let gold_tail = bpe.decode(&ids_full[r * tok + starts[r]..r * tok + tok]);
                if !gen_tail.starts_with(&gold_tail) {
                    all_ok = false;
                }
            }
            if all_ok {
                correct = b;
            }
        }
    }
    (bpb, correct)
}

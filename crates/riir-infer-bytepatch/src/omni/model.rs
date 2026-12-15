//! The Omni port's model surface: forward with the Omni decoder's
//! conditioning semantics (greedy own-channel vs teacher-forced), sampling,
//! the pixel encoder helpers, and the pixel LM wrapper.
//!
//! Ported from the frozen pixel-omni-rs port's `model.rs`; the trunk
//! ([`crate::trunk::stack_forward`]), layout ([`crate::layout`]) and numeric
//! core are the shared modules — the block loop here was verified identical
//! to the pixel port's (the `/sq` vs reciprocal spelling is bit-exact for
//! every dh in play).

use crate::decode_pack::{PixelDrawPack, packed_decode_armed};
use crate::gemm::{gemm_nt, gemm_nt_packed};
use crate::kernels::{argmax_row, bias_rows, layernorm_fwd, softmax_row_omni, vadd_slice};
use crate::layout::{Kind, Layout, init_params};
use crate::rng::Rng;
use crate::trunk::{Cache, Fwd, stack_forward};

/// `greedy_conditioning` selects the upstream labels=None semantics: G/B
/// condition on each channel's own greedy argmax at the same position
/// (`channel_choice` with `rgb_targets=None`). With `false` (teacher
/// forcing) G/B condition on the observed next input byte, greedy at the
/// last position — the training path (labels = the shifted input).
#[allow(clippy::too_many_arguments)] // deliberate: too_many_arguments flagged here
pub fn forward(
    l: &Layout,
    p: &[f32],
    x3: &[f32],
    ids: &[u32],
    b: usize,
    t: usize,
    th: usize,
    greedy_conditioning: bool,
) -> Fwd {
    let h = l.h;
    let heads = l.heads;
    let _dh = h / heads;
    let _ffn = l.ffn;
    let m = b * t;
    let (emb_w, emb_b) = l.s(0);
    let (pos_i, _) = l.s(2);
    let mut x0 = vec![0.0f32; m * h];
    match l.kind {
        Kind::Rgb => {
            gemm_nt(&x3[..m * 3], &p[emb_w..emb_w + h * 3], m, 3, h, &mut x0, th);
            bias_rows(&mut x0, h, &p[emb_b..emb_b + h]);
        }
        Kind::Token => {
            for r in 0..m {
                let id = ids[r] as usize;
                x0[r * h..(r + 1) * h].copy_from_slice(&p[emb_w + id * h..emb_w + (id + 1) * h]);
            }
        }
    }
    for r in 0..m {
        let pos = r % t;
        bias_rows(
            &mut x0[r * h..(r + 1) * h],
            h,
            &p[pos_i + pos * h..pos_i + (pos + 1) * h],
        );
    }
    let (xf, blocks) = stack_forward(l, p, x0, b, t, th, softmax_row_omni);
    let lnfw = l.off(3 + l.layers * 12);
    let lnfb = l.off(4 + l.layers * 12);
    let mut xn = xf.clone();
    layernorm_fwd(&mut xn, &p[lnfw..lnfw + h], &p[lnfb..lnfb + h], h, 1e-5);
    let head_base = 5 + l.layers * 12;
    let mut lg3 = [Vec::new(), Vec::new(), Vec::new()];
    let mut lg1 = Vec::new();
    let (mut gh, mut bh, mut rsel, mut gsel) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    match l.kind {
        Kind::Rgb => {
            // p(R,G,B | ctx) = p(R|ctx) p(G|ctx,R) p(B|ctx,R,G) (upstream PR #4):
            // position p conditions G/B on the OBSERVED next pixel p+1 (teacher
            // forcing), the last position on its own greedy R then G.
            let head = |c: usize, x: &[f32]| {
                let hwi = l.off(head_base + c * 2);
                let hbi = l.off(head_base + c * 2 + 1);
                let mut lg = vec![0.0f32; m * 256];
                gemm_nt(x, &p[hwi..hwi + 256 * h], m, h, 256, &mut lg, th);
                bias_rows(&mut lg, 256, &p[hbi..hbi + 256]);
                lg
            };
            let byte_at = |r: usize, pos: usize, ch: usize| -> u8 {
                ((x3[(r * t + pos) * 3 + ch] + 1.0) * 127.5)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            let pick = |lg: &[f32], ch: usize, row: usize, out: &mut Vec<u8>| {
                for ri in 0..row {
                    for pos in 0..t {
                        let mrow = ri * t + pos;
                        out.push(if greedy_conditioning {
                            argmax_row(&lg[mrow * 256..(mrow + 1) * 256]) as u8
                        } else if pos + 1 < t {
                            byte_at(ri, pos + 1, ch)
                        } else {
                            argmax_row(&lg[mrow * 256..(mrow + 1) * 256]) as u8
                        });
                    }
                }
            };
            let er = l.off(head_base + 6);
            let eg = l.off(head_base + 7);
            let red = head(0, &xn);
            pick(&red, 0, b, &mut rsel);
            gh = xn.clone();
            for (mi, &rv) in rsel.iter().enumerate() {
                let e = er + rv as usize * h;
                vadd_slice(&mut gh[mi * h..(mi + 1) * h], &p[e..e + h]);
            }
            let green = head(1, &gh);
            pick(&green, 1, b, &mut gsel);
            bh = gh.clone();
            for (mi, &gv) in gsel.iter().enumerate() {
                let e = eg + gv as usize * h;
                vadd_slice(&mut bh[mi * h..(mi + 1) * h], &p[e..e + h]);
            }
            let blue = head(2, &bh);
            lg3 = [red, green, blue];
        }
        Kind::Token => {
            let hwi = l.off(head_base);
            let hbi = l.off(head_base + 1);
            lg1 = vec![0.0f32; m * l.v];
            gemm_nt(&xn, &p[hwi..hwi + l.v * h], m, h, l.v, &mut lg1, th);
            bias_rows(&mut lg1, l.v, &p[hbi..hbi + l.v]);
        }
    }
    Fwd {
        lg3,
        lg1,
        cache: Cache {
            b,
            t,
            x_final: xf,
            blocks,
            xn,
            gh,
            bh,
            rsel,
            gsel,
            cx3: Vec::new(),
        },
    }
}

// ───────── sampling + generation (upstream modeling_pixel.py) ─────────

/// Greedy or temperature/top-k sampling over one logits row (upstream `_sample`).
pub fn sample_row(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    do_sample: bool,
    rng: &mut Rng,
) -> usize {
    if !do_sample {
        return argmax_row(logits);
    }
    let n = logits.len();
    let top_k = top_k.min(n);
    let mut idx: Vec<usize> = (0..n).collect();
    if top_k > 0 && top_k < n {
        idx.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        idx.truncate(top_k);
    }
    let mut probs = vec![0.0f32; idx.len()];
    let mut max = f32::NEG_INFINITY;
    for (i, &ix) in idx.iter().enumerate() {
        probs[i] = logits[ix];
        max = max.max(probs[i]);
    }
    for v in probs.iter_mut() {
        *v = ((*v - max) / temperature).exp();
    }
    let total: f32 = probs.iter().sum();
    let target = (rng.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0) * total as f64;
    let mut acc = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        acc += p as f64;
        if acc >= target {
            return idx[i];
        }
    }
    idx[idx.len() - 1]
}

pub struct GenOptions {
    pub max_new_pixels: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub do_sample: bool,
}

impl GenOptions {
    /// Upstream `_generation_options` defaults.
    pub fn new(max_new_pixels: usize, temperature: f32, top_k: usize, do_sample: bool) -> Self {
        if !temperature.is_finite() || temperature <= 0.0 {
            panic!("temperature must be positive and finite");
        }
        GenOptions {
            max_new_pixels,
            temperature,
            top_k: top_k.min(256),
            do_sample,
        }
    }
}

#[allow(dead_code)] // deliberate: dead_code flagged here
fn byte_at(x3: &[f32], t: usize, pos: usize, ch: usize) -> u8 {
    (((x3[(t + pos) * 3 + ch] + 1.0) * 127.5)
        .round()
        .clamp(0.0, 255.0)) as u8
}

impl Layout {
    /// Encode an already-validated window (upstream `_encode`): input
    /// projection + position + causal blocks + final LayerNorm.
    pub fn encode_pixels(&self, p: &[f32], x3: &[f32], t: usize, th: usize) -> Vec<f32> {
        let h = self.h;
        let m = x3.len() / 3;
        let (emb_w, emb_b) = self.s(0);
        let (pos_i, _) = self.s(2);
        let mut x0 = vec![0.0f32; m * h];
        gemm_nt(x3, &p[emb_w..emb_w + h * 3], m, 3, h, &mut x0, th);
        bias_rows(&mut x0, h, &p[emb_b..emb_b + h]);
        for r in 0..m {
            let pos = r % t;
            bias_rows(
                &mut x0[r * h..(r + 1) * h],
                h,
                &p[pos_i + pos * h..pos_i + (pos + 1) * h],
            );
        }
        let (xf, _blocks) = stack_forward(self, p, x0, m / t, t, th, softmax_row_omni);
        let lnfw = self.off(3 + self.layers * 12);
        let lnfb = self.off(4 + self.layers * 12);
        let mut xn = xf;
        layernorm_fwd(&mut xn, &p[lnfw..lnfw + h], &p[lnfb..lnfb + h], h, 1e-5);
        xn
    }

    /// The three conditional channel logits for hidden rows given the
    /// per-row conditioning choices (upstream `_channel_logits`).
    pub fn channel_logits(
        &self,
        p: &[f32],
        hidden: &[f32],
        choices: &[u8],
        th: usize,
    ) -> [Vec<f32>; 3] {
        let h = self.h;
        let m = hidden.len() / h;
        let head_base = 5 + self.layers * 12;
        let head = |c: usize, x: &[f32]| -> Vec<f32> {
            let hwi = self.off(head_base + c * 2);
            let hbi = self.off(head_base + c * 2 + 1);
            let mut lg = vec![0.0f32; m * 256];
            gemm_nt(x, &p[hwi..hwi + 256 * h], m, h, 256, &mut lg, th);
            bias_rows(&mut lg, 256, &p[hbi..hbi + 256]);
            lg
        };
        let (er, eg) = (self.off(head_base + 6), self.off(head_base + 7));
        let red = head(0, hidden);
        let mut gh = hidden.to_vec();
        for (mi, &rv) in choices.iter().enumerate() {
            let e = er + rv as usize * h;
            vadd_slice(&mut gh[mi * h..(mi + 1) * h], &p[e..e + h]);
        }
        let green = head(1, &gh);
        let mut bh = gh;
        for (mi, &gv) in choices.iter().enumerate() {
            let e = eg + gv as usize * h;
            vadd_slice(&mut bh[mi * h..(mi + 1) * h], &p[e..e + h]);
        }
        let blue = head(2, &bh);
        [red, green, blue]
    }
}

impl PixelModel {
    /// The true-KV arm's hidden row for the context's last position — the
    /// parity/measurement seam beside [`Omni::decode_step_row`] (pub for the
    /// gate cells). `st` carries the cache plus the context length it was
    /// seeded at; see [`Self::draw_pixel_kv`] for the seed/slide contract.
    pub fn draw_hidden_kv(
        &self,
        context_bytes: &[u8],                           // flat [t][3]
        st: &mut Option<(crate::eval::KvCache, usize)>, // cache + the t it was seeded at
    ) -> Vec<f32> {
        self.draw_hidden_kv_impl(context_bytes, st, None)
    }

    /// [`Self::draw_hidden_kv`] against the session pack (Issue 1333): the
    /// incremental branch's embed + decoder-stack GEMMs run on the packed
    /// forms (bit-identical by construction); the seed/slide branch stays on
    /// the trunk path (its repack amortizes over t rows).
    pub fn draw_hidden_kv_with(
        &self,
        pack: &PixelDrawPack,
        context_bytes: &[u8],                           // flat [t][3]
        st: &mut Option<(crate::eval::KvCache, usize)>, // cache + the t it was seeded at
    ) -> Vec<f32> {
        self.draw_hidden_kv_impl(context_bytes, st, Some(pack))
    }

    fn draw_hidden_kv_impl(
        &self,
        context_bytes: &[u8],                           // flat [t][3]
        st: &mut Option<(crate::eval::KvCache, usize)>, // cache + the t it was seeded at
        pack: Option<&PixelDrawPack>,
    ) -> Vec<f32> {
        let h = self.layout.h;
        let t = context_bytes.len() / 3;
        let t_keep = t.min(self.layout.max_pos());
        let ctx = &context_bytes[(t - t_keep) * 3..];
        let incremental =
            matches!(st, Some((_, seed_t)) if *seed_t + 1 == t && t <= self.layout.max_pos());
        if incremental {
            // the row appended since the last draw, at position t-1
            let (kv, seed_t) = st.as_mut().unwrap();
            let pos = *seed_t;
            let px = &ctx[(t_keep - 1) * 3..t_keep * 3];
            let mut x3row = [0.0f32; 3];
            for (i, &by) in px.iter().enumerate() {
                x3row[i] = by as f32 / 127.5 - 1.0;
            }
            let (emb_w, emb_b) = self.layout.s(0);
            let (pos_i, _) = self.layout.s(2);
            let mut x0 = vec![0.0f32; h];
            match pack {
                Some(pk) => gemm_nt_packed(
                    &x3row,
                    &self.params[emb_w..emb_w + h * 3],
                    &pk.emb,
                    1,
                    3,
                    h,
                    &mut x0,
                    1,
                ),
                None => gemm_nt(
                    &x3row,
                    &self.params[emb_w..emb_w + h * 3],
                    1,
                    3,
                    h,
                    &mut x0,
                    1,
                ),
            }
            bias_rows(&mut x0, h, &self.params[emb_b..emb_b + h]);
            bias_rows(
                &mut x0,
                h,
                &self.params[pos_i + pos * h..pos_i + (pos + 1) * h],
            );
            let xn = crate::eval::decode_step_spelled(
                &self.layout,
                &self.params,
                x0,
                pos,
                kv,
                1,
                1e-5,
                1e-5,
                softmax_row_omni,
                pack.map(|p| &p.dec),
            );
            *seed_t = pos + 1;
            return xn;
        }
        // seed (or slide fallback): the incumbent's encode, blocks kept
        let mut x3 = vec![0.0f32; t_keep * 3];
        for (i, &by) in ctx.iter().enumerate() {
            x3[i] = by as f32 / 127.5 - 1.0;
        }
        let (emb_w, emb_b) = self.layout.s(0);
        let (pos_i, _) = self.layout.s(2);
        let mut x0 = vec![0.0f32; t_keep * h];
        gemm_nt(
            &x3,
            &self.params[emb_w..emb_w + h * 3],
            t_keep,
            3,
            h,
            &mut x0,
            crate::threads(),
        );
        bias_rows(&mut x0, h, &self.params[emb_b..emb_b + h]);
        for r in 0..t_keep {
            bias_rows(
                &mut x0[r * h..(r + 1) * h],
                h,
                &self.params[pos_i + r * h..pos_i + (r + 1) * h],
            );
        }
        let (xf, blocks) = crate::trunk::stack_forward(
            &self.layout,
            &self.params,
            x0,
            1,
            t_keep,
            crate::threads(),
            softmax_row_omni,
        );
        let lnfw = self.layout.off(3 + self.layout.layers * 12);
        let lnfb = self.layout.off(4 + self.layout.layers * 12);
        let mut xn = xf;
        layernorm_fwd(
            &mut xn,
            &self.params[lnfw..lnfw + h],
            &self.params[lnfb..lnfb + h],
            h,
            1e-5,
        );
        // collect the per-layer K/V rows (the seed call's own cache; the
        // rows are sized to the DECLARED tmax so the incremental writes past
        // t_keep stay in bounds)
        let l = &self.layout;
        let tmax = self.layout.max_pos() + 1;
        let mut kcache = Vec::with_capacity(l.layers);
        let mut vcache = Vec::with_capacity(l.layers);
        for bc in &blocks {
            let mut kc = vec![0.0f32; tmax * h];
            let mut vc = vec![0.0f32; tmax * h];
            for j in 0..t_keep {
                let src = j * 3 * h;
                kc[j * h..(j + 1) * h].copy_from_slice(&bc.qkv[src + h..src + 2 * h]);
                vc[j * h..(j + 1) * h].copy_from_slice(&bc.qkv[src + 2 * h..src + 3 * h]);
            }
            kcache.push(kc);
            vcache.push(vc);
        }
        *st = Some((
            crate::eval::KvCache {
                k: kcache,
                v: vcache,
                tmax,
            },
            t_keep,
        ));
        xn[t_keep * h - h..].to_vec()
    }

    /// One K/V-cached draw: the true-KV arm of the pre-KV full-re-encode
    /// draw (the frozen loop lives in `tests/pixel_kv_parity.rs` as
    /// `reference_draw`; git history carries the original) — the omni-port
    /// pixel LM's generation encode spells `softmax_row_omni` and
    /// carries no stem arm — this engine matches the incumbent draw path
    /// exactly on both counts; a stem-carrying layout's generation running
    /// stem-less is the incumbent behavior, recorded on Issue 1329 row 3).
    /// The head phase is the incumbent's own; the hidden row comes from
    /// [`Self::draw_hidden_kv`] (one position per draw within the position
    /// window, the incumbent's full re-encode on the first draw and at every
    /// window slide).
    fn draw_pixel_kv(
        &self,
        context_bytes: &[u8],                           // flat [t][3]
        st: &mut Option<(crate::eval::KvCache, usize)>, // cache + the t it was seeded at
        opts: &GenOptions,
        rng: &mut Rng,
        known: &[u8],
        pack: Option<&PixelDrawPack>,
    ) -> [u8; 3] {
        let h = self.layout.h;
        let hlast_owned = match pack {
            Some(pk) => self.draw_hidden_kv_with(pk, context_bytes, st),
            None => self.draw_hidden_kv(context_bytes, st),
        };
        let hlast = &hlast_owned;
        let head_row = |c: usize, x: &[f32]| -> Vec<f32> {
            let head_base = 5 + self.layout.layers * 12;
            let hwi = self.layout.off(head_base + c * 2);
            let hbi = self.layout.off(head_base + c * 2 + 1);
            let mut lg = vec![0.0f32; 256];
            match pack {
                Some(pk) => gemm_nt_packed(
                    x,
                    &self.params[hwi..hwi + 256 * h],
                    &pk.heads.heads[c],
                    1,
                    h,
                    256,
                    &mut lg,
                    1,
                ),
                None => gemm_nt(x, &self.params[hwi..hwi + 256 * h], 1, h, 256, &mut lg, 1),
            }
            bias_rows(&mut lg, 256, &self.params[hbi..hbi + 256]);
            lg
        };
        let k = known.len();
        let r = if k > 0 {
            known[0] as usize
        } else {
            let lg = head_row(0, hlast);
            sample_row(&lg, opts.temperature, opts.top_k, opts.do_sample, rng)
        };
        let mut hh = hlast.to_vec();
        let er = self.layout.off(5 + self.layout.layers * 12 + 6);
        for (hh_j, p_j) in hh
            .iter_mut()
            .zip(&self.params[er + r * h..er + (r + 1) * h])
        {
            *hh_j += *p_j;
        }
        let g = if k >= 2 {
            known[1] as usize
        } else {
            let lg = head_row(1, &hh);
            sample_row(&lg, opts.temperature, opts.top_k, opts.do_sample, rng)
        };
        let eg = self.layout.off(5 + self.layout.layers * 12 + 7);
        for (hh_j, p_j) in hh
            .iter_mut()
            .zip(&self.params[eg + g * h..eg + (g + 1) * h])
        {
            *hh_j += *p_j;
        }
        let b = {
            let lg = head_row(2, &hh);
            sample_row(&lg, opts.temperature, opts.top_k, opts.do_sample, rng)
        };
        [r as u8, g as u8, b as u8]
    }

    /// Greedy/sampled pixel generation over an existing byte prompt
    /// (upstream `generate_pixels`; the true-KV arm — one position per
    /// pixel within the position window, the incumbent's full re-encode on
    /// the first draw and at every window slide).
    pub fn generate_pixels(&self, prompt: &[u8], opts: &GenOptions, rng: &mut Rng) -> Vec<u8> {
        assert!(!prompt.is_empty(), "a nonempty prompt is required");
        assert_eq!(
            prompt.len() % 3,
            0,
            "prompt must be whole pixels [sequence, 3]"
        );
        let mut out = prompt.to_vec();
        // The decode arms' session pack (Issue 1333): built once per
        // generation, dropped with it; `RIIR_BYTEPATCH_PACKED_DECODE=0`
        // restores the per-call repack byte-identically.
        let pack = packed_decode_armed().then(|| PixelDrawPack::build(&self.layout, &self.params));
        let mut st: Option<(crate::eval::KvCache, usize)> = None;
        for _ in 0..opts.max_new_pixels {
            let px = self.draw_pixel_kv(&out, &mut st, opts, rng, &[], pack.as_ref());
            out.extend_from_slice(&px);
        }
        out
    }

    /// Append up to `3 * max_new_pixels` sampled bytes to a text prompt,
    /// completing a partial trailing pixel from its known channels
    /// (upstream `generate_text`).
    pub fn generate_text(
        &self,
        prompt: &str,
        opts: &GenOptions,
        rng: &mut Rng,
        trim_padding: bool,
    ) -> String {
        let steps = opts.max_new_pixels;
        if steps == 0 {
            return prompt.to_string();
        }
        let raw = prompt.as_bytes();
        if raw.is_empty() {
            panic!("a nonempty prompt is required");
        }
        let split = raw.len() / 3 * 3;
        let remainder = raw.len() - split;
        let mut context: Vec<u8> = if split == 0 {
            vec![0, 0, 0]
        } else {
            raw[..split].to_vec()
        };
        let known: Vec<u8> = raw[split..].to_vec();
        let mut generated: Vec<u8> = Vec::new();
        let steps_total = steps + usize::from(remainder > 0);
        let pack = packed_decode_armed().then(|| PixelDrawPack::build(&self.layout, &self.params));
        let mut st: Option<(crate::eval::KvCache, usize)> = None;
        for step in 0..steps_total {
            let px = self.draw_pixel_kv(
                &context,
                &mut st,
                opts,
                rng,
                if step == 0 && remainder > 0 {
                    &known
                } else {
                    &[]
                },
                pack.as_ref(),
            );
            generated.extend_from_slice(&px);
            context.extend_from_slice(&px);
        }
        let cont = &generated[remainder..remainder + 3 * steps];
        let mut tail = cont.to_vec();
        if trim_padding {
            let end = tail.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
            tail.truncate(end);
        }
        format!("{prompt}{}", String::from_utf8_lossy(&tail))
    }
}

/// The pixel language model: a `Layout` (Rgb input kind) plus its flat
/// parameter vector.
#[derive(Clone)]
pub struct PixelModel {
    pub layout: Layout,
    pub params: Vec<f32>,
}

impl PixelModel {
    pub fn new(layout: Layout, rng: &mut Rng) -> Self {
        let params = init_params(&layout, rng);
        PixelModel { layout, params }
    }
}

//! The MegaByte-style local decoder — riir-ai Issue 1332 T2's arm C (the
//! from-spec port; NO upstream implementation exists, the committed torch
//! reference IS the spec: `tests/fixtures/mega_golden_generator.py`, and the
//! fixture `mega_golden.bin` pins the Rust to it).
//!
//! Contract = the CPD head's exactly (so the trainer machinery is
//! head-swappable): `forward(hidden [b·P, d_model], target [b·P, K]) →
//! logits [b·(P−1)·K, 256]`, slot (t, c) predicting patch t+1's byte c.
//! Weight order mirrors that docstring's `MegaOffs`.
//!
//! Spec decisions (each mirrored 1:1 from the generator's docstring):
//! step t predicts patch t+1 from h_t (the last CONFIRMED patch); slot c's
//! input = SharedProj(slice_c(h_t)) + prev-byte embedding (pad at slot 0);
//! block = Pre-RMSNorm → one qkv over [prev step's final states ; own K
//! states] (cross keys at RoPE K..2K-1, own 0..K-1) → QK-Norm → causal
//! mask (own slot c sees all K cross + own 0..c) → proj + residual;
//! Pre-RMSNorm → SwiGLU + residual; final RMSNorm → tied head (E^T).

use crate::cpd::rmsnorm_rows;
use crate::decode_pack::{PackedSteps, StepBlock, step_nt};
use crate::kernels::softmax_row;
use crate::rng::Rng;

pub const MEGA_CLASSES: usize = 256;

/// The MegaByte-style head's config. `d_model` is the trunk width (64 at
/// the matched arms); `d_g = d_model / k` (remainder dims unused — the
/// 320→106*3+2 pattern); `d_l`, `d_ff`, `n_layers`, `n_heads` carry the
/// report's ratios at the run's own width.
#[derive(Clone, Debug)]
pub struct MegaConfig {
    pub d_model: usize,
    pub k: usize,
    pub d_l: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub max_pos: usize,
}

impl Default for MegaConfig {
    fn default() -> Self {
        MegaConfig {
            d_model: 64,
            k: 3,
            d_l: 32,
            d_ff: 51,
            n_layers: 10,
            n_heads: 4,
            max_pos: 8192,
        }
    }
}

impl MegaConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.d_model == 0 || self.d_l == 0 || self.d_ff == 0 {
            return Err("d_model / d_l / d_ff must be non-zero".into());
        }
        // d_model % k != 0 is FINE — the remainder dims go unused (the
        // upstream's 320→106*3+2 pattern; at d_model 64, d_g = 21 + 1 unused)
        let _unused = self.d_model % self.k;
        if !self.d_l.is_multiple_of(self.n_heads) {
            return Err(format!(
                "d_l {} not divisible by n_heads {}",
                self.d_l, self.n_heads
            ));
        }
        if !self.d_l.is_multiple_of(2) {
            return Err(format!("d_l {} must be even (RoPE pairs)", self.d_l));
        }
        if self.n_layers == 0 || self.max_pos == 0 {
            return Err("n_layers / max_pos must be non-zero".into());
        }
        Ok(())
    }
}

/// One block's parameter ranges (torch-native [out, in] row-major weights).
#[derive(Clone, Debug)]
pub struct MegaBlockOffs {
    pub n1: usize,
    pub qkv_w: usize,
    pub qkv_b: usize,
    pub q_norm: usize,
    pub k_norm: usize,
    pub proj_w: usize,
    pub proj_b: usize,
    pub n2: usize,
    pub gate_w: usize,
    pub gate_b: usize,
    pub up_w: usize,
    pub up_b: usize,
    pub down_w: usize,
    pub down_b: usize,
}

/// The MegaByte-style head's parameter ranges over the flat vector.
#[derive(Clone, Debug)]
pub struct MegaOffs {
    pub pad_emb: usize,
    pub byte_emb: usize,
    pub proj_w: usize,
    pub proj_b: usize,
    pub blocks: Vec<MegaBlockOffs>,
    pub norm: usize,
    pub total: usize,
}

pub struct MegaLayout {
    pub cfg: MegaConfig,
    pub offs: MegaOffs,
}

impl MegaLayout {
    pub fn new(cfg: MegaConfig) -> Self {
        cfg.validate().expect("invalid MegaConfig");
        let dl = cfg.d_l;
        let dg = cfg.d_model / cfg.k;
        let dh = dl / cfg.n_heads;
        let dff = cfg.d_ff;
        let mut o = 0usize;
        let mut push = |len: usize| {
            let start = o;
            o += len;
            start
        };
        let pad_emb = push(256 * dl);
        let byte_emb = push(256 * dl);
        let proj_w = push(dl * dg);
        let proj_b = push(dl);
        let blocks = (0..cfg.n_layers)
            .map(|_| MegaBlockOffs {
                n1: push(dl),
                qkv_w: push(3 * dl * dl),
                qkv_b: push(3 * dl),
                q_norm: push(dh),
                k_norm: push(dh),
                proj_w: push(dl * dl),
                proj_b: push(dl),
                n2: push(dl),
                gate_w: push(dff * dl),
                gate_b: push(dff),
                up_w: push(dff * dl),
                up_b: push(dff),
                down_w: push(dl * dff),
                down_b: push(dl),
            })
            .collect();
        let norm = push(dl);
        MegaLayout {
            cfg,
            offs: MegaOffs {
                pad_emb,
                byte_emb,
                proj_w,
                proj_b,
                blocks,
                norm,
                total: o,
            },
        }
    }
}

// ───────── forward caches (the trainer backward's input — the CPD
// `CpdFwd` precedent: the runtime pays the clones, the backward never
// recomputes a forward op) ─────────

/// One block's activations the trainer's backward consumes.
pub struct MegaBlockCache {
    /// the block's residual input `[b*K, d_l]` (the n1 backward's input)
    pub x_in: Vec<f32>,
    /// n1-normed own states `[b*K, d_l]` — the own qkv GEMM's input
    pub h1: Vec<f32>,
    /// n1-normed previous states `[b*K, d_l]` — the cross qkv GEMM's input
    pub prev_norm: Vec<f32>,
    /// the own PRE-norm qkv `[b*K, 3*d_l]` — the QK-Norm backward's input
    pub qkv: Vec<f32>,
    /// the cross PRE-norm qkv (the previous states through the same qkv
    /// weight) `[b*K, 3*d_l]` — the cross QK-Norm backward's input
    pub prev_qkv: Vec<f32>,
    /// post-QK-Norm + RoPE q, head-major `[b*H*K, dh]`
    pub qh: Vec<f32>,
    /// post-QK-Norm + RoPE k — ALL cross rows then ALL own rows
    /// `[b*H*2K, dh]` (the forward's two-halves layout)
    pub kh: Vec<f32>,
    /// v, the same two-halves layout `[b*H*2K, dh]`
    pub vh: Vec<f32>,
    /// attention probabilities `[b*H*K, 2K]` — masked entries exact zero
    pub probs: Vec<f32>,
    /// the merged attention output `[b*K, d_l]` — the proj GEMM's input
    pub attn: Vec<f32>,
    /// the post-attention residual `[b*K, d_l]` — the n2 backward's input
    pub x_mid: Vec<f32>,
    /// n2-normed states `[b*K, d_l]` — the gate/up GEMMs' input
    pub h2: Vec<f32>,
    /// pre-activation gate arm `[b*K, d_ff]`
    pub gate: Vec<f32>,
    /// pre-activation up arm `[b*K, d_ff]`
    pub up: Vec<f32>,
    /// post-activation `silu(gate)` `[b*K, d_ff]`
    pub sw: Vec<f32>,
}

/// One teacher-forced step's activations (step t predicts patch t+1).
pub struct MegaStepCache {
    /// the shared slot projection's input `[b*K, d_g]`
    pub slices: Vec<f32>,
    /// the block stack's output BEFORE the final norm `[b*K, d_l]`
    pub x_out: Vec<f32>,
    /// the final-norm output `[b*K, d_l]` (= the next step's prev_states)
    pub x_norm: Vec<f32>,
    /// the prev_states the blocks consumed `[b*K, d_l]` (zeros at step 0)
    pub prev_states: Vec<f32>,
    pub blocks: Vec<MegaBlockCache>,
}

/// The teacher-forced forward's cache.
pub struct MegaCache {
    pub b: usize,
    /// patch count L
    pub l: usize,
    /// the target bytes `[b*L, K]` — the embedding scatter's indices
    pub target: Vec<u8>,
    pub steps: Vec<MegaStepCache>,
}

pub struct MegaFwd {
    /// `[b*(L-1)*K, 256]`
    pub logits: Vec<f32>,
    pub cache: MegaCache,
}

/// torch-default init (Linear weights + biases U(±1/√fan_in), Embeddings
/// N(0,1), RMSNorm 1), draw order = the MegaOffs order — the fixture's
/// convention (the generator seeds torch; the Rust fixture test loads the
/// recorded weights, so only the DISTRIBUTION is load-bearing here).
pub fn init_mega(l: &MegaLayout, rng: &mut Rng) -> Vec<f32> {
    fn uniform(rng: &mut Rng, bound: f32) -> f32 {
        let u = ((rng.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0) as f32;
        (2.0 * u - 1.0) * bound
    }
    fn normal(rng: &mut Rng) -> f32 {
        // Box-Muller over the same uniform bit source
        let u1 = ((rng.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0).max(1e-12) as f32;
        let u2 = ((rng.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0) as f32;
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    let cfg = &l.cfg;
    let dl = cfg.d_l;
    let dg = cfg.d_model / cfg.k;
    let dh = dl / cfg.n_heads;
    let dff = cfg.d_ff;
    let o = &l.offs;
    let mut p = vec![0.0f32; o.total];
    let lin = |start: usize, out_: usize, in_: usize, p: &mut [f32], rng: &mut Rng| {
        let bound = 1.0 / (in_ as f32).sqrt();
        for i in 0..out_ * in_ {
            p[start + i] = uniform(rng, bound);
        }
    };
    for i in 0..256 * dl {
        p[o.pad_emb + i] = normal(rng);
    }
    for i in 0..256 * dl {
        p[o.byte_emb + i] = normal(rng);
    }
    lin(o.proj_w, dl, dg, &mut p, rng);
    for i in 0..dl {
        p[o.proj_b + i] = uniform(rng, 1.0 / (dg as f32).sqrt());
    }
    for b in &o.blocks {
        p[b.n1..b.n1 + dl].fill(1.0);
        lin(b.qkv_w, 3 * dl, dl, &mut p, rng);
        let bound = 1.0 / (dl as f32).sqrt();
        for i in 0..3 * dl {
            p[b.qkv_b + i] = uniform(rng, bound);
        }
        p[b.q_norm..b.q_norm + dh].fill(1.0);
        p[b.k_norm..b.k_norm + dh].fill(1.0);
        lin(b.proj_w, dl, dl, &mut p, rng);
        for i in 0..dl {
            p[b.proj_b + i] = uniform(rng, bound);
        }
        p[b.n2..b.n2 + dl].fill(1.0);
        lin(b.gate_w, dff, dl, &mut p, rng);
        let bound_ff = 1.0 / (dl as f32).sqrt();
        for i in 0..dff {
            p[b.gate_b + i] = uniform(rng, bound_ff);
        }
        lin(b.up_w, dff, dl, &mut p, rng);
        for i in 0..dff {
            p[b.up_b + i] = uniform(rng, bound_ff);
        }
        lin(b.down_w, dl, dff, &mut p, rng);
        let bound_down = 1.0 / (dff as f32).sqrt();
        for i in 0..dl {
            p[b.down_b + i] = uniform(rng, bound_down);
        }
    }
    p[o.norm..o.norm + dl].fill(1.0);
    p
}

pub struct Mega {
    pub cfg: MegaConfig,
    pub l: MegaLayout,
    pub p: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Mega {
    pub fn new(cfg: MegaConfig, rng: &mut Rng) -> Self {
        let l = MegaLayout::new(cfg.clone());
        let p = init_mega(&l, rng);
        Mega::from_params(cfg, p).expect("seeded params")
    }

    pub fn from_params(cfg: MegaConfig, p: Vec<f32>) -> Result<Self, String> {
        cfg.validate()?;
        let l = MegaLayout::new(cfg.clone());
        if p.len() != l.offs.total {
            return Err(format!(
                "param vector length {} != layout total {}",
                p.len(),
                l.offs.total
            ));
        }
        let (cos, sin) = rope_tables(2 * cfg.k, cfg.d_l / cfg.n_heads);
        Ok(Mega {
            cfg,
            l,
            p,
            cos,
            sin,
        })
    }

    pub fn num_params(&self) -> usize {
        self.l.offs.total
    }

    /// Teacher-forced forward — the CPD head's contract exactly:
    /// `hidden [b·P, d_model]` (the trunk states, one per patch — the
    /// pooled conditions), `target [b·P, K]` bytes. Logits
    /// `[b·(P−1)·K, 256]`; slot (t, c) predicts patch t+1's byte c.
    pub fn forward(&self, hidden: &[f32], b: usize, l_patches: usize, target: &[u8]) -> Vec<f32> {
        self.forward_cached(hidden, b, l_patches, target).logits
    }

    /// The same forward with the trainer's cache recorded (the backward's
    /// input; one clone per step beyond the bare forward — the CpdCache
    /// precedent).
    pub fn forward_cached(
        &self,
        hidden: &[f32],
        b: usize,
        l_patches: usize,
        target: &[u8],
    ) -> MegaFwd {
        self.forward_inner(None, hidden, b, l_patches, target, None)
    }

    fn forward_inner(
        &self,
        packs: Option<&PackedSteps<'_, Self>>,
        hidden: &[f32],
        b: usize,
        l_patches: usize,
        target: &[u8],
        initial: Option<&[f32]>,
    ) -> MegaFwd {
        let cfg = &self.cfg;
        let k = cfg.k;
        let dm = cfg.d_model;
        let dl = cfg.d_l;
        let dg = dm / k;
        let o = &self.l.offs;
        let p = &self.p;
        let th = crate::threads();
        assert_eq!(hidden.len(), b * l_patches * dm, "hidden shape");
        assert_eq!(target.len(), b * l_patches * k, "target shape");
        assert!(
            k * l_patches <= cfg.max_pos,
            "stream length {} > max_pos {}",
            k * l_patches,
            cfg.max_pos
        );
        let mut logits = vec![0.0f32; b * (l_patches - 1) * k * MEGA_CLASSES];
        let (cos, sin) = (&self.cos, &self.sin);
        let mut prev_states = initial.map_or_else(|| vec![0.0f32; b * k * dl], <[f32]>::to_vec);
        let mut steps = Vec::with_capacity(l_patches.saturating_sub(1));
        for t in 0..l_patches - 1 {
            // slot inputs: proj(slice_c(h_t)) + emb(prev byte), pad at slot 0
            let mut slot_emb = vec![0.0f32; b * k * dl];
            // slot 0 = pad_emb (gather row 0? NO — the pad embedding IS the
            // learned row; gather its row vector for every batch element)
            for bi in 0..b {
                slot_emb[(bi * k) * dl..(bi * k + 1) * dl]
                    .copy_from_slice(&p[o.pad_emb..o.pad_emb + dl]);
            }
            // slots 1..K-1 = byte_emb(target[bi][t+1][c-1])
            for bi in 0..b {
                for c in 1..k {
                    let byte = target[(bi * l_patches + (t + 1)) * k + (c - 1)] as usize;
                    let src = o.byte_emb + byte * dl;
                    let dst = (bi * k + c) * dl;
                    slot_emb[dst..dst + dl].copy_from_slice(&p[src..src + dl]);
                }
            }
            // proj(slice_c(h_t)): slices [b*K, d_g] @ proj_w^T + proj_b
            let mut slices = vec![0.0f32; b * k * dg];
            for bi in 0..b {
                for c in 0..k {
                    let src = (bi * l_patches + t) * dm + c * dg;
                    let dst = (bi * k + c) * dg;
                    slices[dst..dst + dg].copy_from_slice(&hidden[src..src + dg]);
                }
            }
            let mut pr = vec![0.0f32; b * k * dl];
            step_nt(
                packs.map(|p| &p.inputs[0]),
                &slices,
                &p[o.proj_w..o.proj_w + dl * dg],
                b * k,
                dg,
                dl,
                &mut pr,
                th,
            );
            for i in 0..b * k {
                for j in 0..dl {
                    pr[i * dl + j] += p[o.proj_b + j];
                }
            }
            let mut x = vec![0.0f32; b * k * dl];
            for i in 0..b * k * dl {
                x[i] = pr[i] + slot_emb[i];
            }
            let blocks = o
                .blocks
                .iter()
                .enumerate()
                .map(|(li, blk)| {
                    self.block_forward(
                        packs.map(|p| &p.blocks[li]),
                        &mut x,
                        &prev_states,
                        cos,
                        sin,
                        blk,
                        b,
                    )
                })
                .collect::<Vec<MegaBlockCache>>();
            // final norm (in place)
            let x_out = x.clone();
            rmsnorm_rows(&mut x, b * k, dl, &p[o.norm..o.norm + dl]);
            // tied head: logits_c = x_c @ E^T — [b*K, 256]
            let e = &p[o.byte_emb..o.byte_emb + 256 * dl];
            let mut lg = vec![0.0f32; b * k * MEGA_CLASSES];
            step_nt(
                packs.map(|p| &p.outputs[0]),
                &x,
                e,
                b * k,
                dl,
                MEGA_CLASSES,
                &mut lg,
                th,
            );
            // store step t's slots (the prediction of patch t+1)
            let dst0 = t * b * k * MEGA_CLASSES;
            logits[dst0..dst0 + b * k * MEGA_CLASSES].copy_from_slice(&lg);
            steps.push(MegaStepCache {
                slices,
                x_out,
                x_norm: x.clone(),
                prev_states: std::mem::replace(&mut prev_states, x),
                blocks,
            });
        }
        MegaFwd {
            logits,
            cache: MegaCache {
                b,
                l: l_patches,
                target: target.to_vec(),
                steps,
            },
        }
    }

    #[allow(clippy::too_many_arguments)] // mirror signature: the block's flat args keep the port readable
    pub(crate) fn block_forward(
        &self,
        packs: Option<&StepBlock>,
        x: &mut [f32],
        prev_states: &[f32],
        cos: &[f32],
        sin: &[f32],
        blk: &MegaBlockOffs,
        b: usize,
    ) -> MegaBlockCache {
        let cfg = &self.cfg;
        let k = cfg.k;
        let dl = cfg.d_l;
        let dh = dl / cfg.n_heads;
        let h = cfg.n_heads;
        let dff = cfg.d_ff;
        let p = &self.p;
        let th = crate::threads();
        let n = b * k;
        let x_in = x.to_vec();
        // Pre-RMSNorm (x is the residual stream; h1 = norm(x))
        let mut h1 = x.to_vec();
        rmsnorm_rows(&mut h1, n, dl, &p[blk.n1..blk.n1 + dl]);
        let h1_c = h1.clone();
        // own qkv
        let mut qkv = vec![0.0f32; n * 3 * dl];
        step_nt(
            packs.map(|p| &p.qkv),
            &h1,
            &p[blk.qkv_w..blk.qkv_w + 3 * dl * dl],
            n,
            dl,
            3 * dl,
            &mut qkv,
            th,
        );
        for i in 0..n {
            for j in 0..3 * dl {
                qkv[i * 3 * dl + j] += p[blk.qkv_b + j];
            }
        }
        let qkv_c = qkv.clone();
        // previous states ride the SAME qkv (q unused there) — after n1
        let mut prev_norm = prev_states.to_vec();
        rmsnorm_rows(&mut prev_norm, n, dl, &p[blk.n1..blk.n1 + dl]);
        let prev_norm_c = prev_norm.clone();
        let mut prev_qkv = vec![0.0f32; n * 3 * dl];
        step_nt(
            packs.map(|p| &p.qkv),
            &prev_norm,
            &p[blk.qkv_w..blk.qkv_w + 3 * dl * dl],
            n,
            dl,
            3 * dl,
            &mut prev_qkv,
            th,
        );
        for i in 0..n {
            for j in 0..3 * dl {
                prev_qkv[i * 3 * dl + j] += p[blk.qkv_b + j];
            }
        }
        let prev_qkv_c = prev_qkv.clone();
        // assemble per batch: k_all/v_all [b, 2K, dl] = [prev ; own]
        let mut k_all = vec![0.0f32; b * 2 * k * dl];
        let mut v_all = vec![0.0f32; b * 2 * k * dl];
        for bi in 0..b {
            for c in 0..k {
                // prev: prev_qkv row (bi*k + c) — the generator chunks the
                // same qkv as (q, k, v) and uses chunk 0 for keys, chunk 2
                // for values (the q slot is where its k_prev lands)
                let src = (bi * k + c) * 3 * dl;
                let dst = (bi * 2 * k + c) * dl;
                k_all[dst..dst + dl].copy_from_slice(&prev_qkv[src..src + dl]);
                v_all[dst..dst + dl].copy_from_slice(&prev_qkv[src + 2 * dl..src + 3 * dl]);
                // own: qkv row (bi*k + c), k/v = cols [dl..3dl]
                let src2 = (bi * k + c) * 3 * dl;
                let dst2 = (bi * 2 * k + k + c) * dl;
                k_all[dst2..dst2 + dl].copy_from_slice(&qkv[src2 + dl..src2 + 2 * dl]);
                v_all[dst2..dst2 + dl].copy_from_slice(&qkv[src2 + 2 * dl..src2 + 3 * dl]);
            }
        }
        // heads: q [b, H, K, dh]; k/v in TWO CONTIGUOUS HALVES — cross
        // [b·H·K, dh] then own [b·H·K, dh] — so the RoPE slices line up
        // (cross rows rotate at K..2K-1, own at 0..K-1)
        let mut qh = vec![0.0f32; b * h * k * dh];
        let mut kh = vec![0.0f32; b * h * 2 * k * dh];
        let mut vh = vec![0.0f32; b * h * 2 * k * dh];
        for bi in 0..b {
            for pos in 0..k {
                for head in 0..h {
                    for j in 0..dh {
                        qh[((bi * h + head) * k + pos) * dh + j] =
                            qkv[(bi * k + pos) * 3 * dl + head * dh + j];
                        kh[((bi * h + head) * k + pos) * dh + j] =
                            k_all[(bi * 2 * k + pos) * dl + head * dh + j];
                        kh[b * h * k * dh + ((bi * h + head) * k + pos) * dh + j] =
                            k_all[(bi * 2 * k + k + pos) * dl + head * dh + j];
                        vh[((bi * h + head) * k + pos) * dh + j] =
                            v_all[(bi * 2 * k + pos) * dl + head * dh + j];
                        vh[b * h * k * dh + ((bi * h + head) * k + pos) * dh + j] =
                            v_all[(bi * 2 * k + k + pos) * dl + head * dh + j];
                    }
                }
            }
        }
        // QK-Norm per head row (RMSNorm over dh with the block's q/k weights)
        rmsnorm_rows(&mut qh, b * h * k, dh, &p[blk.q_norm..blk.q_norm + dh]);
        rmsnorm_rows(&mut kh, b * h * 2 * k, dh, &p[blk.k_norm..blk.k_norm + dh]);
        // RoPE: own q + own keys at 0..K-1; cross keys at K..2K-1
        rotate_rows(&mut qh, b * h, k, dh, cos, sin, 0);
        rotate_rows(&mut kh[..b * h * k * dh], b * h, k, dh, cos, sin, k);
        rotate_rows(&mut kh[b * h * k * dh..], b * h, k, dh, cos, sin, 0);
        // attention per (batch, head): scores [K, 2K]; cross keys in the
        // first kh half, own in the second
        let scale = 1.0 / (dh as f32).sqrt();
        let mut att = vec![0.0f32; b * h * k * 2 * k];
        for bi in 0..b {
            for head in 0..h {
                let qo = (bi * h + head) * k * dh;
                let ko = (bi * h + head) * k * dh;
                let ko_own = b * h * k * dh + ko;
                let ao = (bi * h + head) * k * 2 * k;
                for pos in 0..k {
                    for key in 0..2 * k {
                        let src = if key < k {
                            ko + key * dh
                        } else {
                            ko_own + (key - k) * dh
                        };
                        let mut dot = 0.0f32;
                        for j in 0..dh {
                            dot += qh[qo + pos * dh + j] * kh[src + j];
                        }
                        att[ao + pos * 2 * k + key] = dot * scale;
                    }
                    // causal: cross keys always visible; own keys 0..pos
                    for key in k..2 * k {
                        if key - k > pos {
                            att[ao + pos * 2 * k + key] = f32::NEG_INFINITY;
                        }
                    }
                    let row = &mut att[ao + pos * 2 * k..ao + (pos + 1) * 2 * k];
                    softmax_row(row);
                }
            }
        }
        let probs = att.clone();
        // out = att @ v → [b, H, K, dh] → merge heads → [b*K, dl]
        let mut out = vec![0.0f32; b * h * k * dh];
        for bi in 0..b {
            for head in 0..h {
                let ao = (bi * h + head) * k * 2 * k;
                let vo = (bi * h + head) * k * dh;
                let oo = (bi * h + head) * k * dh;
                for pos in 0..k {
                    for j in 0..dh {
                        let mut acc = 0.0f32;
                        for key in 0..2 * k {
                            let src = if key < k {
                                vo + key * dh
                            } else {
                                vo + b * h * k * dh + (key - k) * dh
                            };
                            acc += att[ao + pos * 2 * k + key] * vh[src + j];
                        }
                        out[oo + pos * dh + j] = acc;
                    }
                }
            }
        }
        // merge heads: out [b, H, K, dh] → [b*K, dl] (head-major → slot-major)
        let mut merged = vec![0.0f32; b * k * dl];
        for bi in 0..b {
            for pos in 0..k {
                for head in 0..h {
                    for j in 0..dh {
                        merged[(bi * k + pos) * dl + head * dh + j] =
                            out[((bi * h + head) * k + pos) * dh + j];
                    }
                }
            }
        }
        let mut po = vec![0.0f32; n * dl];
        step_nt(
            packs.map(|p| &p.proj),
            &merged,
            &p[blk.proj_w..blk.proj_w + dl * dl],
            n,
            dl,
            dl,
            &mut po,
            th,
        );
        for i in 0..n {
            for j in 0..dl {
                po[i * dl + j] += p[blk.proj_b + j];
            }
        }
        for i in 0..n * dl {
            x[i] += po[i];
        }
        let x_mid = x.to_vec();
        // FFN: Pre-RMSNorm → SwiGLU + residual
        let mut h2 = x.to_vec();
        rmsnorm_rows(&mut h2, n, dl, &p[blk.n2..blk.n2 + dl]);
        let h2_c = h2.clone();
        let mut gate = vec![0.0f32; n * dff];
        let mut up = vec![0.0f32; n * dff];
        step_nt(
            packs.map(|p| &p.gate),
            &h2,
            &p[blk.gate_w..blk.gate_w + dff * dl],
            n,
            dl,
            dff,
            &mut gate,
            th,
        );
        step_nt(
            packs.map(|p| &p.up),
            &h2,
            &p[blk.up_w..blk.up_w + dff * dl],
            n,
            dl,
            dff,
            &mut up,
            th,
        );
        for i in 0..n {
            for j in 0..dff {
                gate[i * dff + j] += p[blk.gate_b + j];
                up[i * dff + j] += p[blk.up_b + j];
            }
        }
        let gate_pre = gate.clone();
        // silu(gate) * up (the product arm rides in `gate`; the cache keeps
        // the pre-activation arms + silu(gate) separately)
        let mut sw = vec![0.0f32; n * dff];
        for i in 0..n * dff {
            let g = gate[i];
            let s = g / (1.0 + (-g).exp());
            sw[i] = s;
            gate[i] = s * up[i];
        }
        let mut dwn = vec![0.0f32; n * dl];
        step_nt(
            packs.map(|p| &p.down),
            &gate,
            &p[blk.down_w..blk.down_w + dl * dff],
            n,
            dff,
            dl,
            &mut dwn,
            th,
        );
        for i in 0..n {
            for j in 0..dl {
                dwn[i * dl + j] += p[blk.down_b + j];
            }
        }
        for i in 0..n * dl {
            x[i] += dwn[i];
        }
        MegaBlockCache {
            x_in,
            h1: h1_c,
            prev_norm: prev_norm_c,
            qkv: qkv_c,
            prev_qkv: prev_qkv_c,
            qh,
            kh,
            vh,
            probs,
            attn: merged,
            x_mid,
            h2: h2_c,
            gate: gate_pre,
            up,
            sw,
        }
    }
}

/// RoPE against the interleaved tables: rows [rows·n, dh], each row's
/// positions pos_off..pos_off+n-1. The tables are [2K, dh] with the first
/// half of each row holding the per-pair angles (the generator's layout).
/// The backward is the SAME rotation with the sine arm negated (the
/// rotation's transpose — the trainer's RoPE backward consumes this).
pub fn rotate_rows(
    x: &mut [f32],
    rows: usize,
    n: usize,
    dh: usize,
    cos: &[f32],
    sin: &[f32],
    pos_off: usize,
) {
    let half = dh / 2;
    for r in 0..rows {
        for pos in 0..n {
            let base = (r * n + pos) * dh;
            let trow = (pos_off + pos) * dh;
            for pair in 0..half {
                let a = x[base + pair * 2];
                let b2 = x[base + pair * 2 + 1];
                let c = cos[trow + pair];
                let s = sin[trow + pair];
                x[base + pair * 2] = a * c - b2 * s;
                x[base + pair * 2 + 1] = b2 * c + a * s;
            }
        }
    }
}

/// The interleaved RoPE tables for 2K positions (theta 10000): row = the
/// dh angles with per-pair entries repeated ([f0,f1,f0,f1]-pattern by pair
/// index — the first half carries each pair's angle, mirrored).
/// Test/diagnostic accessor (the fixture gate's bisect aid).
pub fn rope_tables_pub(n_pos: usize, dh: usize) -> (Vec<f32>, Vec<f32>) {
    rope_tables(n_pos, dh)
}

pub fn rope_tables(n_pos: usize, dh: usize) -> (Vec<f32>, Vec<f32>) {
    let half = dh / 2;
    let mut cos = vec![0.0f32; n_pos * dh];
    let mut sin = vec![0.0f32; n_pos * dh];
    for pos in 0..n_pos {
        for pair in 0..half {
            let freq = 1.0 / 10000.0f32.powf(pair as f32 / half as f32);
            let ang = pos as f32 * freq;
            let (c, s) = (ang.cos(), ang.sin());
            cos[pos * dh + pair] = c;
            cos[pos * dh + pair + half] = c;
            sin[pos * dh + pair] = s;
            sin[pos * dh + pair + half] = s;
        }
    }
    (cos, sin)
}

#[cfg(feature = "step_pack")]
impl Mega {
    /// Build once per immutable model. Err reports required bytes if over budget.
    pub fn packed_steps(&self, budget: usize) -> Result<PackedSteps<'_, Self>, usize> {
        let o = &self.l.offs;
        let cfg = &self.cfg;
        let d = cfg.d_l;
        let inputs = std::iter::once((o.proj_w, cfg.d_model / cfg.k, d));
        let outputs = std::iter::once((o.byte_emb, d, MEGA_CLASSES));
        PackedSteps::build(
            self,
            &self.p,
            budget,
            inputs,
            outputs,
            o.blocks
                .iter()
                .map(|b| [b.qkv_w, b.proj_w, b.gate_w, b.up_w, b.down_w]),
            (d, cfg.d_ff),
        )
    }
}

#[cfg(feature = "step_pack")]
impl PackedSteps<'_, Mega> {
    /// Same single-row recurrent state contract as [Mega::greedy_patch].
    pub fn greedy_patch(&self, hidden: &[f32], previous: &mut [f32]) -> (Vec<u8>, Vec<f32>) {
        self.model().greedy_inner(Some(self), hidden, previous)
    }
}

#[cfg(feature = "step_pack")]
impl Mega {
    /// Generate one greedy patch from one trunk row. Start with K*d_l
    /// zeros and retain the updated state for the next patch of this row.
    /// Logits are in slot order. On ties the lowest byte wins.
    pub fn greedy_patch(&self, hidden: &[f32], previous: &mut [f32]) -> (Vec<u8>, Vec<f32>) {
        self.greedy_inner(None, hidden, previous)
    }

    fn greedy_inner(
        &self,
        packs: Option<&PackedSteps<'_, Self>>,
        hidden: &[f32],
        previous: &mut [f32],
    ) -> (Vec<u8>, Vec<f32>) {
        let k = self.cfg.k;
        let d = self.cfg.d_model;
        assert_eq!(hidden.len(), d);
        assert_eq!(previous.len(), k * self.cfg.d_l);
        // The existing forward consumes hidden[0] and predicts target[1].
        let mut rows = vec![0.; 2 * d];
        rows[..d].copy_from_slice(hidden);
        let mut target = vec![0; 2 * k];
        let mut logits = Vec::with_capacity(k * MEGA_CLASSES);
        for slot in 0..k {
            let step = self.forward_inner(packs, &rows, 1, 2, &target, Some(previous));
            let row = &step.logits[slot * MEGA_CLASSES..(slot + 1) * MEGA_CLASSES];
            let mut best = 0;
            for j in 1..MEGA_CLASSES {
                if row[j] > row[best] {
                    best = j;
                }
            }
            target[k + slot] = best as u8;
            logits.extend_from_slice(row);
            // Slot c consumes byte c-1. Only the final pass sees every
            // input needed for the next patch's recurrent state.
            if slot + 1 == k {
                previous.copy_from_slice(&step.cache.steps[0].x_norm);
            }
        }
        target.copy_within(k.., 0);
        target.truncate(k);
        (target, logits)
    }
}

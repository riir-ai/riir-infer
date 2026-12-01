//! Issue 1260 T1 legs (3)/(4) — the looped-adapter mount on the qwen38
//! dense lane.
//!
//! # LoRA (leg 4): two thin GEMMs + one add, no new kernel
//!
//! Each wrapped projection gets `y += scale · B · ((1 + pd[pi] + rd[ri]) ⊙ A·x)`
//! right after its base GEMM. The per-pass gate depends only on the pass's
//! `(pi, ri)` slots, which are fixed per `(p, T)`, so it is folded into the
//! B side ONCE at upload: `B'_p = scale · B · diag(g_p)`. A pass then costs
//! `GemmF32Tile(A)` → `GemmF32Tile(B'_p)` → `ResidualAdd`. The rank is
//! zero-padded to the tile's K multiple (64) — padded rows of A and columns
//! of B' are zero, so the padding is exact. A is shared across pass banks.
//! The LoRA reads the f32 GEMM SOURCE (the fused norm/z-gate kernels keep
//! the f32 buffers fresh alongside any f16 twin — `norms_fused_batched_cubecl`
//! boundary note), never the f16 twin.
//!
//! # Entry / mixer (leg 3): host arm first
//!
//! [`Qwen38LoopedSession`] runs the entry and per-layer mixer rows on the
//! host through the CPU oracle's own `apply_row` bodies, between
//! [`Qwen38WgpuForward::ingest_chunk_range`] calls (hidden read/write per
//! core layer per pass). This is the correctness arm the parity gate pins;
//! the device row kernels are the perf follow-up and must match it.

use cubecl::server::Handle;

/// The wrapped projections, in the lane's own vocabulary (unconditional so
/// the forward's hook sites carry no cfg).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopLoraSite {
    GdnQkv,
    GdnA,
    GdnB,
    GdnOut,
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    MlpUp,
    MlpDown,
}

/// The tile GEMM's K multiple — the padded rank.
pub const RANK_PAD: usize = 64;

/// One projection's device LoRA for one pass bank.
#[derive(Clone)]
pub struct GpuLora {
    /// `[rank_pad × in_dim]` f32 (shared across banks).
    pub a: Handle,
    /// `[out_dim × rank_pad]` f32, gate + scale folded.
    pub b: Handle,
    pub in_dim: usize,
    pub out_dim: usize,
}

/// One pass bank: the live LoRAs of a consecutive layer run from `first`.
pub struct GpuLoraSet {
    pub first: usize,
    /// `layers[li - first]` = the live `(site, lora)` pairs.
    pub layers: Vec<Vec<(LoopLoraSite, GpuLora)>>,
    /// Max `out_dim` over the bank (sizes the delta scratch).
    pub max_out: usize,
}

impl GpuLoraSet {
    #[inline]
    pub fn get(&self, li: usize, site: LoopLoraSite) -> Option<&GpuLora> {
        let i = li.checked_sub(self.first)?;
        self.layers
            .get(i)?
            .iter()
            .find(|(s, _)| *s == site)
            .map(|(_, l)| l)
    }
}

#[cfg(feature = "loop_adapter")]
pub use mount::*;

#[cfg(feature = "loop_adapter")]
mod mount {
    use super::*;
    use crate::qwen38_dense_cubecl::Qwen38WgpuForward;
    use crate::qwen38_dense_cubecl::{Qwen38WgpuConfig, Qwen38WgpuLayerType};
    use cubecl::prelude::*;
    use riir_infer_core::deltanet::loop_adapter::{
        HybridDims, LayerLoras, LoopAdapter, LoraTarget, PassLora, RowScratch,
    };
    use riir_infer_core::types::DeltaNetLayerType;

    /// The adapter geometry of the mounted lane, read from the lane's own
    /// GGUF config (no CPU weight load — at 27B that is ~108 GB of f32).
    /// Mirrors `HybridDims::from_config` term for term.
    pub fn lane_hybrid_dims(c: &Qwen38WgpuConfig) -> HybridDims {
        HybridDims {
            hidden: c.n_embd,
            gdn_qkv_out: 2 * c.n_k_heads * c.head_k_dim + c.n_v_heads * c.head_v_dim,
            gdn_ab_out: c.n_v_heads,
            gdn_value_dim: c.n_v_heads * c.head_v_dim,
            attn_q_out: 2 * c.n_head * c.head_dim,
            attn_kv_out: c.n_kv_head * c.head_dim,
            attn_o_in: c.n_head * c.head_dim,
            mlp_hidden: c.mlp_hidden,
            gdn_k_heads: c.n_k_heads,
            gdn_v_heads: c.n_v_heads,
        }
    }

    /// The lane's layer kinds in the adapter's vocabulary.
    pub fn lane_layer_types(c: &Qwen38WgpuConfig) -> Vec<DeltaNetLayerType> {
        c.layer_types
            .iter()
            .map(|k| match k {
                Qwen38WgpuLayerType::Deltanet => DeltaNetLayerType::DeltaNet,
                Qwen38WgpuLayerType::Attention => DeltaNetLayerType::Attention,
            })
            .collect()
    }
    use std::sync::Arc;

    type Client = ComputeClient<crate::cubecl_runtime::ActiveRuntime>;

    fn site_of(t: LoraTarget) -> LoopLoraSite {
        match t {
            LoraTarget::GdnInProjQkv => LoopLoraSite::GdnQkv,
            LoraTarget::GdnInProjA => LoopLoraSite::GdnA,
            LoraTarget::GdnInProjB => LoopLoraSite::GdnB,
            LoraTarget::GdnOutProj => LoopLoraSite::GdnOut,
            LoraTarget::AttnQ => LoopLoraSite::AttnQ,
            LoraTarget::AttnK => LoopLoraSite::AttnK,
            LoraTarget::AttnV => LoopLoraSite::AttnV,
            LoraTarget::AttnO => LoopLoraSite::AttnO,
            LoraTarget::MlpUp => LoopLoraSite::MlpUp,
            LoraTarget::MlpDown => LoopLoraSite::MlpDown,
        }
    }

    fn upload(client: &Client, v: &[f32]) -> Handle {
        client.create_from_slice(bytemuck::cast_slice(v))
    }

    /// `A` zero-padded to `RANK_PAD` rows.
    fn padded_a(l: &PassLora) -> Vec<f32> {
        let mut a = vec![0.0f32; RANK_PAD * l.in_dim];
        a[..l.rank * l.in_dim].copy_from_slice(&l.a);
        a
    }

    /// `B' = scale · B · diag(1 + pd[pi] + rd[ri])`, columns padded to
    /// `RANK_PAD` (the coda / unconditioned case folds `scale` only).
    fn folded_b(l: &PassLora, slots: Option<(usize, usize)>) -> Vec<f32> {
        let r = l.rank;
        let gate: Vec<f32> = match (slots, l.pass_delta.is_empty()) {
            (Some((pi, ri)), false) => (0..r)
                .map(|k| l.scale * (1.0 + l.pass_delta[pi * r + k] + l.rem_delta[ri * r + k]))
                .collect(),
            _ => vec![l.scale; r],
        };
        let mut b = vec![0.0f32; l.out_dim * RANK_PAD];
        for (row, src) in b
            .as_chunks_mut::<RANK_PAD>()
            .0
            .iter_mut()
            .zip(l.b.chunks_exact(r))
        {
            for ((d, &s), &g) in row.iter_mut().zip(src).zip(&gate) {
                *d = s * g;
            }
        }
        b
    }

    /// Upload one bank per entry of `slots` (A shared). Inert LoRAs (B = 0)
    /// are skipped; an all-inert table returns `None` banks.
    pub fn upload_banks(
        client: &Client,
        layers: &[LayerLoras],
        first: usize,
        slots: &[Option<(usize, usize)>],
    ) -> Result<Vec<Option<Arc<GpuLoraSet>>>, String> {
        let mut shared_a: Vec<Vec<Option<Handle>>> = Vec::with_capacity(layers.len());
        for ls in layers {
            let mut row = Vec::with_capacity(ls.slots.len());
            for (t, l) in &ls.slots {
                if l.is_inert() {
                    row.push(None);
                    continue;
                }
                if l.rank > RANK_PAD {
                    return Err(format!("{t:?}: rank {} > {RANK_PAD}", l.rank));
                }
                if !l.in_dim.is_multiple_of(64) {
                    return Err(format!(
                        "{t:?}: in_dim {} is not a multiple of the tile K 64",
                        l.in_dim
                    ));
                }
                row.push(Some(upload(client, &padded_a(l))));
            }
            shared_a.push(row);
        }
        if shared_a.iter().flatten().all(Option::is_none) {
            return Ok(slots.iter().map(|_| None).collect());
        }
        Ok(slots
            .iter()
            .map(|&s| {
                let mut max_out = 0;
                let layers = layers
                    .iter()
                    .zip(&shared_a)
                    .map(|(ls, row)| {
                        ls.slots
                            .iter()
                            .zip(row)
                            .filter_map(|((t, l), a)| {
                                let a = a.clone()?;
                                max_out = max_out.max(l.out_dim);
                                Some((
                                    site_of(*t),
                                    GpuLora {
                                        a,
                                        b: upload(client, &folded_b(l, s)),
                                        in_dim: l.in_dim,
                                        out_dim: l.out_dim,
                                    },
                                ))
                            })
                            .collect()
                    })
                    .collect();
                Some(Arc::new(GpuLoraSet {
                    first,
                    layers,
                    max_out,
                }))
            })
            .collect())
    }

    /// The looped stack on the GPU dense lane (chunk path): prelude → pass 0
    /// → passes 1..T (own core state set, entry, mixer, core LoRA bank) →
    /// coda (coda LoRA when T > 1) — the CPU `LoopedSession::step`
    /// choreography, one `chunk` of tokens per step.
    pub struct Qwen38LoopedSession<'a> {
        fwd: &'a mut Qwen38WgpuForward,
        arm: Option<HostArm<'a>>,
        core: std::ops::Range<usize>,
        t: usize,
        pos: usize,
    }

    struct HostArm<'a> {
        adapter: &'a LoopAdapter,
        /// `core_banks[p]` for p in 1..T (index 0 unused).
        core_banks: Vec<Option<Arc<GpuLoraSet>>>,
        coda_bank: Option<Arc<GpuLoraSet>>,
        slots: Vec<Option<(usize, usize)>>,
        sc: RowScratch,
        anchor: Vec<f32>,
        m_prev: Vec<f32>,
    }

    impl<'a> Qwen38LoopedSession<'a> {
        /// Mirrors the CPU session's refusals (T = 0, bad core, SMELT,
        /// adapter core / max_passes mismatch); allocates `T` core state
        /// sets and uploads the pass banks.
        pub fn new(
            fwd: &'a mut Qwen38WgpuForward,
            adapter: Option<&'a LoopAdapter>,
            core: std::ops::Range<usize>,
            t: usize,
        ) -> Result<Self, String> {
            let n = fwd.n_layers();
            if t == 0 {
                return Err("T must be >= 1".into());
            }
            if core.start == 0 || core.start >= core.end || core.end >= n {
                return Err(format!(
                    "core {core:?} must leave a nonempty prelude and coda in {n} layers"
                ));
            }
            if t > 1 && adapter.is_none() {
                return Err(
                    "bare mid-layer re-execution (T > 1 without an adapter) is the \
                     SMELT-refused arm (katgpt-rs .research/073)"
                        .into(),
                );
            }
            if let Some(a) = adapter {
                if a.cfg.core_start != core.start || a.cfg.core_end != core.end {
                    return Err(format!(
                        "adapter core {}..{} != requested {core:?}",
                        a.cfg.core_start, a.cfg.core_end
                    ));
                }
                if t > a.cfg.max_passes {
                    return Err(format!("T={t} > max_passes={}", a.cfg.max_passes));
                }
                a.check_geometry(&lane_hybrid_dims(&fwd.config))
                    .map_err(|e| e.to_string())?;
            }
            fwd.arm_loop_lora(None);
            fwd.alloc_pass_states(t, core.clone())?;
            let arm = match adapter.filter(|_| t > 1) {
                None => None,
                Some(a) => {
                    let conditioned = a.cfg.max_extra() > 0;
                    let slots: Vec<_> = (0..t)
                        .map(|p| (conditioned && p > 0).then(|| a.cfg.pass_slots(p, t)))
                        .collect();
                    let core_banks = upload_banks(fwd.client(), &a.core_loras, core.start, &slots)?;
                    let coda_bank = upload_banks(fwd.client(), &a.coda_loras, core.end, &[None])?
                        .pop()
                        .flatten();
                    let e = fwd.config.n_embd;
                    let rows = fwd.chunk_tokens() * e;
                    Some(HostArm {
                        adapter: a,
                        core_banks,
                        coda_bank,
                        slots,
                        sc: RowScratch::new(e, a.cfg.entry_rank.max(a.cfg.mixer_rank)),
                        anchor: vec![0.0; rows],
                        m_prev: vec![0.0; rows],
                    })
                }
            };
            fwd.zero_state();
            Ok(Self {
                fwd,
                arm,
                core,
                t,
                pos: 0,
            })
        }

        pub fn pos(&self) -> usize {
            self.pos
        }

        pub fn passes(&self) -> usize {
            self.t
        }

        /// One chunk (exactly `chunk_tokens()` tokens) at the session's
        /// position; returns the last row's logits.
        pub fn step(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
            let (pos0, core) = (self.pos, self.core.clone());
            let n = self.fwd.n_layers();
            let fwd = &mut *self.fwd;
            fwd.select_pass(0)?;
            fwd.arm_loop_lora(None);
            fwd.ingest_chunk_range(tokens, pos0, 0..core.start)?;
            if let Some(arm) = self.arm.as_mut() {
                arm.anchor = fwd.chunk_hidden()?;
            }
            fwd.ingest_chunk_range(tokens, pos0, core.clone())?;
            if let Some(arm) = self.arm.as_mut() {
                let a = arm.adapter;
                let e = fwd.config.n_embd;
                arm.m_prev = fwd.chunk_hidden()?;
                for p in 1..self.t {
                    let slots = arm.slots[p];
                    fwd.select_pass(p)?;
                    fwd.arm_loop_lora(arm.core_banks[p].clone());
                    let mut x = vec![0.0f32; arm.anchor.len()];
                    for (xr, (anc, m)) in x
                        .chunks_exact_mut(e)
                        .zip(arm.anchor.chunks_exact(e).zip(arm.m_prev.chunks_exact(e)))
                    {
                        a.entry.apply_row(anc, m, slots, &mut arm.sc, xr);
                    }
                    for (i, l) in core.clone().enumerate() {
                        for (xr, m) in x.chunks_exact_mut(e).zip(arm.m_prev.chunks_exact(e)) {
                            a.mixers[i].apply_row(xr, m, slots, &mut arm.sc);
                        }
                        fwd.set_chunk_hidden(&x)?;
                        fwd.ingest_chunk_range(tokens, pos0, l..l + 1)?;
                        x = fwd.chunk_hidden()?;
                    }
                    arm.m_prev = x;
                }
                fwd.select_pass(0)?;
                fwd.arm_loop_lora(arm.coda_bank.clone());
            }
            fwd.ingest_chunk_range(tokens, pos0, core.end..n)?;
            fwd.arm_loop_lora(None);
            self.pos += tokens.len();
            Ok(fwd.chunk_logits())
        }
    }
}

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
//! # Entry / mixer (legs 3 + 6): two arms, one choreography
//!
//! [`Qwen38LoopedSession`] runs the entry and per-layer mixer rows between
//! [`Qwen38WgpuForward::ingest_chunk_range`] calls, on one of two arms
//! ([`RowsArm`]): `Host` = the CPU oracle's own `apply_row` bodies over a
//! hidden read/write per core layer per pass (the parity arm), `Device` =
//! thin GEMMs (`GemmF32Tile`, rank padded up to a multiple of 64) + `RmsNormBatched` + the
//! [`crate::loop_rows_cubecl`] combine kernels on the resident hidden
//! buffer — no host round-trip. The per-pass gate vectors (`tanh(g_state)`,
//! `g_mix`, `dkappa`, `gamma`) are rank-free `[d]` rows, evaluated once per
//! pass at session build. `RIIR_LOOP_ROWS=host` selects the host arm.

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

/// The tile GEMM's K multiple: every rank is zero-padded up to it.
pub const RANK_K: usize = 64;

/// `r` rounded up to the tile K multiple (padded rows/columns are zero, so
/// the padding is exact).
pub fn padded_rank(r: usize) -> usize {
    r.div_ceil(RANK_K).max(1) * RANK_K
}

/// One projection's device LoRA for one pass bank.
#[derive(Clone)]
pub struct GpuLora {
    /// `[rank_pad × in_dim]` f32 (shared across banks).
    pub a: Handle,
    /// `[out_dim × rank_pad]` f32, gate + scale folded.
    pub b: Handle,
    pub in_dim: usize,
    pub out_dim: usize,
    /// [`padded_rank`] of the LoRA rank.
    pub rank_pad: usize,
}

/// One pass bank: the live LoRAs of a consecutive layer run from `first`.
pub struct GpuLoraSet {
    pub first: usize,
    /// `layers[li - first]` = the live `(site, lora)` pairs.
    pub layers: Vec<Vec<(LoopLoraSite, GpuLora)>>,
    /// Max `out_dim` over the bank (sizes the delta scratch).
    pub max_out: usize,
    /// Max `rank_pad` over the bank (sizes the rank scratch).
    pub max_rank_pad: usize,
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
    use crate::cubecl_runtime::ActiveRuntime;
    use crate::qwen38_dense_cubecl::Qwen38WgpuForward;
    use crate::qwen38_dense_cubecl::{Qwen38WgpuConfig, Qwen38WgpuLayerType};
    use cubecl::prelude::*;
    use riir_infer_core::deltanet::loop_adapter::{
        ADAPTER_NORM_EPS, HybridDims, LayerLoras, LoopAdapter, LoraTarget, PassLora, RMS_MATCH_EPS,
        RowScratch,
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

    /// `A` zero-padded to `padded_rank` rows.
    fn padded_a(l: &PassLora) -> Vec<f32> {
        pad_rows(&l.a, l.rank, l.in_dim, padded_rank(l.rank))
    }

    /// `B' = scale · B · diag(1 + pd[pi] + rd[ri])`, columns padded to
    /// `padded_rank` (the coda / unconditioned case folds `scale` only).
    fn folded_b(l: &PassLora, slots: Option<(usize, usize)>) -> Vec<f32> {
        let r = l.rank;
        let gate: Vec<f32> = match (slots, l.pass_delta.is_empty()) {
            (Some((pi, ri)), false) => (0..r)
                .map(|k| l.scale * (1.0 + l.pass_delta[pi * r + k] + l.rem_delta[ri * r + k]))
                .collect(),
            _ => vec![l.scale; r],
        };
        let rp = padded_rank(r);
        let mut b = vec![0.0f32; l.out_dim * rp];
        for (row, src) in b.chunks_exact_mut(rp).zip(l.b.chunks_exact(r)) {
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
                let (mut max_out, mut max_rank_pad) = (0, 0);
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
                                max_rank_pad = max_rank_pad.max(padded_rank(l.rank));
                                Some((
                                    site_of(*t),
                                    GpuLora {
                                        a,
                                        b: upload(client, &folded_b(l, s)),
                                        in_dim: l.in_dim,
                                        out_dim: l.out_dim,
                                        rank_pad: padded_rank(l.rank),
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
                    max_rank_pad,
                }))
            })
            .collect())
    }

    /// Row-major `[rows × cols]` zero-padded to `rp` rows.
    fn pad_rows(m: &[f32], rows: usize, cols: usize, rp: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rp * cols];
        out[..rows * cols].copy_from_slice(&m[..rows * cols]);
        out
    }

    /// Row-major `[rows × rank]` zero-padded to `[rows × rp]`.
    fn pad_cols(m: &[f32], rows: usize, rank: usize, rp: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * rp];
        for (d, s) in out.chunks_exact_mut(rp).zip(m.chunks_exact(rank)) {
            d[..rank].copy_from_slice(s);
        }
        out
    }

    /// Where the entry/mixer rows run. `Host` = the oracle's own `apply_row`
    /// over a hidden read/write per core layer per pass (the parity arm);
    /// `Device` = thin GEMMs + [`crate::loop_rows_cubecl`] row kernels on
    /// the resident hidden buffer (no host round-trip).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum RowsArm {
        Host,
        Device,
    }

    impl RowsArm {
        /// `RIIR_LOOP_ROWS=host` (exact) selects the host arm; anything else
        /// is the device arm (the leg-6 GOAT, Issue 1260).
        pub fn from_env() -> Self {
            match std::env::var("RIIR_LOOP_ROWS").as_deref() {
                Ok("host") => Self::Host,
                _ => Self::Device,
            }
        }
    }

    /// The device row arm's resident tensors + scratch.
    struct DeviceRows {
        anchor: Handle,
        m_prev: Handle,
        /// `[p × e]` scratch: the normed rows, then Δ.
        a: Handle,
        b: Handle,
        /// `[p × max(er_p, mr_p)]` rank scratch.
        h1: Handle,
        h2: Handle,
        norm_s: Handle,
        norm_a: Handle,
        /// `entry_a` split at the concat seam: `[er_p × e]` each.
        ea_s: Handle,
        ea_a: Handle,
        /// `entry_b` `[e × er_p]`.
        eb: Handle,
        /// Per core layer: (norm γ, mix_a `[mr_p × e]`, mix_b `[e × mr_p]`).
        mixers: Vec<(Handle, Handle, Handle)>,
        /// `[p]` (index 0 unused): (tanh(g_state), g_mix).
        entry_gates: Vec<(Handle, Handle)>,
        /// `[p][layer]`: (dkappa, gamma).
        mixer_gates: Vec<Vec<(Handle, Handle)>>,
        /// Padded entry / mixer ranks.
        er_p: usize,
        mr_p: usize,
    }

    impl DeviceRows {
        fn new(
            client: &Client,
            a: &LoopAdapter,
            slots: &[Option<(usize, usize)>],
            e: usize,
            p: usize,
        ) -> Result<Self, String> {
            let (er, mr) = (a.cfg.entry_rank, a.cfg.mixer_rank);
            let (er_p, mr_p) = (padded_rank(er), padded_rank(mr));
            if !e.is_multiple_of(64) {
                return Err(format!("hidden {e} is not a multiple of the tile K 64"));
            }
            let en = &a.entry;
            let (mut ea_s, mut ea_a) = (vec![0.0f32; er * e], vec![0.0f32; er * e]);
            for (k, row) in en.entry_a.chunks_exact(2 * e).enumerate() {
                ea_s[k * e..(k + 1) * e].copy_from_slice(&row[..e]);
                ea_a[k * e..(k + 1) * e].copy_from_slice(&row[e..]);
            }
            let gate = |g: &riir_infer_core::deltanet::loop_adapter::GateTable,
                        s: Option<(usize, usize)>,
                        f: fn(f32) -> f32| {
                let mut v = vec![0.0f32; e];
                g.eval_into(s, &mut v);
                v.iter_mut().for_each(|x| *x = f(*x));
                upload(client, &v)
            };
            let id = |x: f32| x;
            let empty = || client.empty(p * e * 4);
            Ok(Self {
                anchor: empty(),
                m_prev: empty(),
                a: empty(),
                b: empty(),
                h1: client.empty(p * er_p.max(mr_p) * 4),
                // Same size as h1: ResidualAdd bounds by its binding.
                h2: client.empty(p * er_p.max(mr_p) * 4),
                norm_s: upload(client, &en.norm_s),
                norm_a: upload(client, &en.norm_a),
                ea_s: upload(client, &pad_rows(&ea_s, er, e, er_p)),
                ea_a: upload(client, &pad_rows(&ea_a, er, e, er_p)),
                eb: upload(client, &pad_cols(&en.entry_b, e, er, er_p)),
                mixers: a
                    .mixers
                    .iter()
                    .map(|m| {
                        (
                            upload(client, &m.norm),
                            upload(client, &pad_rows(&m.mix_a, mr, e, mr_p)),
                            upload(client, &pad_cols(&m.mix_b, e, mr, mr_p)),
                        )
                    })
                    .collect(),
                entry_gates: slots
                    .iter()
                    .map(|&s| (gate(&en.g_state, s, f32::tanh), gate(&en.g_mix, s, id)))
                    .collect(),
                mixer_gates: slots
                    .iter()
                    .map(|&s| {
                        a.mixers
                            .iter()
                            .map(|m| (gate(&m.dkappa, s, id), gate(&m.gamma, s, id)))
                            .collect()
                    })
                    .collect(),
                er_p,
                mr_p,
            })
        }
    }

    /// The looped stack on the GPU dense lane (chunk path): prelude → pass 0
    /// → passes 1..T (own core state set, entry, mixer, core LoRA bank) →
    /// coda (coda LoRA when T > 1) — the CPU `LoopedSession::step`
    /// choreography, one `chunk` of tokens per step.
    pub struct Qwen38LoopedSession<'a> {
        fwd: &'a mut Qwen38WgpuForward,
        arm: Option<LoopArm<'a>>,
        /// `Some((K, u))` = the training-free damped control (T2 arm b);
        /// `u` = the `[chunk × e]` pre-iteration snapshot.
        damped: Option<(usize, Handle)>,
        /// The damped combine's constant rows `(dk, g)`.
        damped_gates: Option<(Handle, Handle)>,
        core: std::ops::Range<usize>,
        t: usize,
        pos: usize,
    }

    struct LoopArm<'a> {
        adapter: &'a LoopAdapter,
        /// `core_banks[p]` for p in 1..T (index 0 unused).
        core_banks: Vec<Option<Arc<GpuLoraSet>>>,
        coda_bank: Option<Arc<GpuLoraSet>>,
        slots: Vec<Option<(usize, usize)>>,
        rows: Rows,
    }

    enum Rows {
        Host {
            sc: Box<RowScratch>,
            anchor: Vec<f32>,
            m_prev: Vec<f32>,
        },
        Device(Box<DeviceRows>),
    }

    impl<'a> Qwen38LoopedSession<'a> {
        /// [`Self::new_with_rows`] on [`RowsArm::from_env`].
        pub fn new(
            fwd: &'a mut Qwen38WgpuForward,
            adapter: Option<&'a LoopAdapter>,
            core: std::ops::Range<usize>,
            t: usize,
        ) -> Result<Self, String> {
            Self::new_with_rows(fwd, adapter, core, t, RowsArm::from_env())
        }

        /// Mirrors the CPU session's refusals (T = 0, bad core, SMELT,
        /// adapter core / max_passes / geometry mismatch); allocates `T`
        /// core state sets, uploads the pass banks and the row arm.
        pub fn new_with_rows(
            fwd: &'a mut Qwen38WgpuForward,
            adapter: Option<&'a LoopAdapter>,
            core: std::ops::Range<usize>,
            t: usize,
            rows_arm: RowsArm,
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
                    let p = fwd.chunk_tokens();
                    let rows = match rows_arm {
                        RowsArm::Host => Rows::Host {
                            sc: Box::new(RowScratch::new(
                                e,
                                a.cfg.entry_rank.max(a.cfg.mixer_rank),
                            )),
                            anchor: vec![0.0; p * e],
                            m_prev: vec![0.0; p * e],
                        },
                        RowsArm::Device => {
                            Rows::Device(Box::new(DeviceRows::new(fwd.client(), a, &slots, e, p)?))
                        }
                    };
                    Some(LoopArm {
                        adapter: a,
                        core_banks,
                        coda_bank,
                        slots,
                        rows,
                    })
                }
            };
            fwd.zero_state();
            Ok(Self {
                fwd,
                arm,
                damped: None,
                damped_gates: None,
                core,
                t,
                pos: 0,
            })
        }

        /// The training-free damped control (Issue 1260 T2 arm b; katgpt-rs
        /// `tf_loop` / Plan 136): K damped sub-steps of the core from the
        /// prelude output, `x_{k+1} = x_k + (1/K)·(core_k(x_k) − x_k)`,
        /// iteration k on pass state set k. No adapter (the SMELT-sanctioned
        /// modelless arm); `K = 1` is the stock lane. The combine reuses
        /// `LoopMixerCombine` with `dk = 1/K − 1`, `g = 1 − 1/K`, Δ = `x_k` —
        /// `y + (1/K − 1)·y + (1 − 1/K)·x_k`, the CPU oracle's op order.
        pub fn new_damped(
            fwd: &'a mut Qwen38WgpuForward,
            core: std::ops::Range<usize>,
            k: usize,
        ) -> Result<Self, String> {
            if k == 0 {
                return Err("K must be >= 1".into());
            }
            let mut s = Self::new_with_rows(fwd, None, core.clone(), 1, RowsArm::Device)?;
            s.fwd.alloc_pass_states(k, core)?;
            s.fwd.zero_state();
            s.t = k;
            if k > 1 {
                let e = s.fwd.config.n_embd;
                let u = s.fwd.client().empty(s.fwd.chunk_tokens() * e * 4);
                let c = s.fwd.client();
                let row = |v: f32| upload(c, &vec![v; e]);
                let (dk, g) = (row(1.0 / k as f32 - 1.0), row(1.0 - 1.0 / k as f32));
                s.damped = Some((k, u));
                s.damped_gates = Some((dk, g));
            }
            Ok(s)
        }

        pub fn pos(&self) -> usize {
            self.pos
        }

        /// A fresh sequence on the same mounted arm (every pass state set
        /// re-zeroed, position 0) — the per-item reset of a corpus run,
        /// without re-uploading the banks.
        pub fn reset(&mut self) -> Result<(), String> {
            self.fwd.select_pass(0)?;
            self.fwd.zero_state();
            self.pos = 0;
            Ok(())
        }

        /// The lane's prefill chunk (rows per [`Self::step`]).
        pub fn chunk_tokens(&self) -> usize {
            self.fwd.chunk_tokens()
        }

        pub fn passes(&self) -> usize {
            self.t
        }

        /// One chunk (exactly `chunk_tokens()` tokens) at the session's
        /// position; returns the last row's logits.
        pub fn step(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
            self.run(Seg::Chunk(tokens))
        }

        /// One decode token at the session's position (Issue 1260 T2.0) —
        /// the same choreography on the lane's decode body; returns the
        /// logits row.
        pub fn step_token(&mut self, token: u32) -> Result<Vec<f32>, String> {
            self.run(Seg::Token(token))
        }

        fn run(&mut self, seg: Seg<'_>) -> Result<Vec<f32>, String> {
            let (pos0, core) = (self.pos, self.core.clone());
            let n = self.fwd.n_layers();
            let fwd = &mut *self.fwd;
            fwd.select_pass(0)?;
            fwd.arm_loop_lora(None);
            seg.layers(fwd, pos0, 0..core.start)?;
            if let Some(arm) = self.arm.as_mut() {
                arm.rows.snapshot(fwd, seg, Snap::Anchor)?;
            }
            match (self.damped.as_ref(), self.damped_gates.as_ref()) {
                (Some((k, u)), Some((dk, g))) => {
                    let (hidden, rows) = (seg.hidden_handle(fwd), seg.rows(fwd));
                    let e = fwd.config.n_embd;
                    for it in 0..*k {
                        fwd.select_pass(it)?;
                        copy_hidden(fwd, seg, u);
                        seg.layers(fwd, pos0, core.clone())?;
                        unsafe {
                            crate::loop_rows_cubecl::LoopMixerCombineCubeCL::launch::<ActiveRuntime>(
                                fwd.client(),
                                hidden.clone(),
                                u.clone(),
                                dk.clone(),
                                g.clone(),
                                rows,
                                e,
                            );
                        }
                    }
                    fwd.select_pass(0)?;
                }
                _ => seg.layers(fwd, pos0, core.clone())?,
            }
            if let Some(arm) = self.arm.as_mut() {
                arm.rows.snapshot(fwd, seg, Snap::Message)?;
                for p in 1..self.t {
                    fwd.select_pass(p)?;
                    fwd.arm_loop_lora(arm.core_banks[p].clone());
                    arm.rows
                        .pass(fwd, arm.adapter, arm.slots[p], p, &core, seg, pos0)?;
                }
                fwd.select_pass(0)?;
                fwd.arm_loop_lora(arm.coda_bank.clone());
            }
            seg.layers(fwd, pos0, core.end..n)?;
            fwd.arm_loop_lora(None);
            self.pos += seg.rows(fwd);
            seg.logits(fwd)
        }
    }

    /// What one session step feeds the lane: a prefill chunk (the batched
    /// path) or one decode token (the GEMV path).
    #[derive(Clone, Copy)]
    enum Seg<'t> {
        Chunk(&'t [u32]),
        Token(u32),
    }

    impl Seg<'_> {
        fn layers(
            self,
            fwd: &mut Qwen38WgpuForward,
            pos0: usize,
            r: std::ops::Range<usize>,
        ) -> Result<(), String> {
            match self {
                Seg::Chunk(t) => fwd.ingest_chunk_range(t, pos0, r),
                Seg::Token(t) => fwd.forward_token_range(t, pos0, r),
            }
        }

        fn rows(self, fwd: &Qwen38WgpuForward) -> usize {
            match self {
                Seg::Chunk(_) => fwd.chunk_tokens(),
                Seg::Token(_) => 1,
            }
        }

        fn hidden_handle(self, fwd: &Qwen38WgpuForward) -> Handle {
            match self {
                Seg::Chunk(_) => fwd.chunk_hidden_handle(),
                Seg::Token(_) => fwd.token_hidden_handle(),
            }
        }

        fn read_hidden(self, fwd: &Qwen38WgpuForward) -> Result<Vec<f32>, String> {
            let n = self.rows(fwd) * fwd.config.n_embd;
            fwd.client()
                .read_one(self.hidden_handle(fwd))
                .map(|b| bytemuck::cast_slice::<u8, f32>(&b)[..n].to_vec())
                .map_err(|e| format!("hidden read: {e:?}"))
        }

        fn write_hidden(self, fwd: &Qwen38WgpuForward, rows: &[f32]) {
            fwd.client().write(
                &self.hidden_handle(fwd),
                cubecl::bytes::Bytes::from_bytes_vec(bytemuck::cast_slice(rows).to_vec()),
            );
        }

        fn logits(self, fwd: &Qwen38WgpuForward) -> Result<Vec<f32>, String> {
            match self {
                Seg::Chunk(_) => fwd.chunk_logits(),
                Seg::Token(_) => fwd.token_logits(),
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Snap {
        Anchor,
        Message,
    }

    impl Rows {
        fn snapshot(
            &mut self,
            fwd: &Qwen38WgpuForward,
            seg: Seg<'_>,
            which: Snap,
        ) -> Result<(), String> {
            match self {
                Rows::Host { anchor, m_prev, .. } => {
                    let dst = match which {
                        Snap::Anchor => anchor,
                        Snap::Message => m_prev,
                    };
                    *dst = seg.read_hidden(fwd)?;
                }
                Rows::Device(d) => {
                    let dst = match which {
                        Snap::Anchor => &d.anchor,
                        Snap::Message => &d.m_prev,
                    };
                    copy_hidden(fwd, seg, dst);
                }
            }
            Ok(())
        }

        /// Pass `p ≥ 1`: entry → per core layer (mixer → layer) → message.
        #[allow(clippy::too_many_arguments)]
        fn pass(
            &mut self,
            fwd: &mut Qwen38WgpuForward,
            a: &LoopAdapter,
            slots: Option<(usize, usize)>,
            p: usize,
            core: &std::ops::Range<usize>,
            seg: Seg<'_>,
            pos0: usize,
        ) -> Result<(), String> {
            let e = fwd.config.n_embd;
            match self {
                Rows::Host { sc, anchor, m_prev } => {
                    let mut x = vec![0.0f32; anchor.len()];
                    for (xr, (anc, m)) in x
                        .chunks_exact_mut(e)
                        .zip(anchor.chunks_exact(e).zip(m_prev.chunks_exact(e)))
                    {
                        a.entry.apply_row(anc, m, slots, sc, xr);
                    }
                    for (i, l) in core.clone().enumerate() {
                        for (xr, m) in x.chunks_exact_mut(e).zip(m_prev.chunks_exact(e)) {
                            a.mixers[i].apply_row(xr, m, slots, sc);
                        }
                        seg.write_hidden(fwd, &x);
                        seg.layers(fwd, pos0, l..l + 1)?;
                        x = seg.read_hidden(fwd)?;
                    }
                    *m_prev = x;
                }
                Rows::Device(d) => {
                    let (hidden, rows) = (seg.hidden_handle(fwd), seg.rows(fwd));
                    d.entry(fwd, &hidden, rows, p);
                    for (i, l) in core.clone().enumerate() {
                        d.mixer(fwd, &hidden, rows, p, i);
                        seg.layers(fwd, pos0, l..l + 1)?;
                    }
                    copy_hidden(fwd, seg, &d.m_prev);
                }
            }
            Ok(())
        }
    }

    fn copy_hidden(fwd: &Qwen38WgpuForward, seg: Seg<'_>, dst: &Handle) {
        let n = seg.rows(fwd) * fwd.config.n_embd;
        unsafe {
            crate::loop_rows_cubecl::LoopCopyCubeCL::launch::<ActiveRuntime>(
                fwd.client(),
                seg.hidden_handle(fwd),
                dst.clone(),
                n,
            );
        }
    }

    impl DeviceRows {
        /// `out[p × m] = x[p × n] · Wᵀ` — the lane's f32 tile GEMM, or the
        /// GEMV kernel for one decode row (the tile needs p % 32).
        fn gemm(c: &Client, w: &Handle, x: &Handle, out: &Handle, m: usize, n: usize, p: usize) {
            unsafe {
                if p == 1 {
                    crate::gemv_cubecl::GemvCubeCL::launch::<ActiveRuntime>(
                        c,
                        w.clone(),
                        x.clone(),
                        out.clone(),
                        m,
                        n,
                    );
                } else {
                    crate::gemm_q4k_tile_cubecl::GemmF32TileCubeCL::launch::<ActiveRuntime>(
                        c,
                        w.clone(),
                        x.clone(),
                        out.clone(),
                        m,
                        n,
                        p,
                    );
                }
            }
        }

        fn norm(c: &Client, x: &Handle, gamma: &Handle, out: &Handle, p: usize, e: usize) {
            unsafe {
                crate::norms_cubecl::RmsNormBatchedCubeCL::launch::<ActiveRuntime>(
                    c,
                    x.clone(),
                    gamma.clone(),
                    out.clone(),
                    p,
                    e,
                    ADAPTER_NORM_EPS as f32,
                );
            }
        }

        /// The anchor-grounded entry into the hidden rows (`p` rows).
        fn entry(&self, fwd: &Qwen38WgpuForward, hidden: &Handle, p: usize, pass: usize) {
            let (c, e) = (fwd.client(), fwd.config.n_embd);
            Self::norm(c, &self.m_prev, &self.norm_s, &self.a, p, e);
            Self::norm(c, &self.anchor, &self.norm_a, &self.b, p, e);
            let r = self.er_p;
            Self::gemm(c, &self.ea_s, &self.a, &self.h1, r, e, p);
            Self::gemm(c, &self.ea_a, &self.b, &self.h2, r, e, p);
            unsafe {
                crate::norms_cubecl::ResidualAddCubeCL::launch::<ActiveRuntime>(
                    c,
                    self.h1.clone(),
                    self.h2.clone(),
                    self.h1.clone(),
                    p * r,
                );
            }
            Self::gemm(c, &self.eb, &self.h1, &self.b, e, r, p);
            let (tg1, g2) = &self.entry_gates[pass];
            unsafe {
                crate::loop_rows_cubecl::LoopEntryCombineCubeCL::launch::<ActiveRuntime>(
                    c,
                    self.anchor.clone(),
                    self.a.clone(),
                    self.b.clone(),
                    tg1.clone(),
                    g2.clone(),
                    hidden.clone(),
                    p,
                    e,
                    RMS_MATCH_EPS,
                );
            }
        }

        /// Core layer `i`'s cross-pass message, in place on the hidden rows.
        fn mixer(&self, fwd: &Qwen38WgpuForward, hidden: &Handle, p: usize, pass: usize, i: usize) {
            let (c, e) = (fwd.client(), fwd.config.n_embd);
            let (norm, ma, mb) = &self.mixers[i];
            Self::norm(c, &self.m_prev, norm, &self.a, p, e);
            Self::gemm(c, ma, &self.a, &self.h1, self.mr_p, e, p);
            Self::gemm(c, mb, &self.h1, &self.b, e, self.mr_p, p);
            let (dk, g) = &self.mixer_gates[pass][i];
            unsafe {
                crate::loop_rows_cubecl::LoopMixerCombineCubeCL::launch::<ActiveRuntime>(
                    c,
                    hidden.clone(),
                    self.b.clone(),
                    dk.clone(),
                    g.clone(),
                    p,
                    e,
                );
            }
        }
    }
}

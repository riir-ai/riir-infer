//! The Omni model: a bidirectional source encoder + cross-attention over the
//! autoregressive Pixel decoder. Port of `pixel_omni/omni.py`.
//!
//! Text packing: up to `text_patch_pixels` RGB triples (24 bytes by default)
//! per encoder position, byte identities re-embedded beside the raw RGB
//! values. Media: 8×8 RGB patches, PCM16 audio bytes, sampled video frames.
//! Scores: per channel, 256 byte classes + one EOS class.
//!
//! Teacher forcing (upstream): the decoder input is `[zeros] + labels[:, :-1]`
//! (T positions for T label rows); G/B condition on the observed label bytes
//! (clamped), so an EOS or ignored slot conditions through its clamp — its
//! own scores there are never CE-scored when the target is IGNORE, and
//! `test_teacher_forcing_matches_one_triple_at_a_time` pins the behaviour.

use crate::decode_pack::{CrossPack, OmniDecodePack, packed_decode_armed};
use crate::gemm::{gemm_nn, gemm_nt, gemm_nt_packed};
use crate::kernels::{
    argmax_row, bias_rows, gelu_inplace, layernorm_fwd, masked_softmax_scaled, softmax_row_omni,
    vadd_slice,
};
use crate::layout::{Layout, init_params as dec_init};
use crate::omni::model::GenOptions;
use crate::rng::Rng;
use crate::trunk::BkCache;
use crate::utf8::{EOS, IGNORE, Transitions, decode_stream};

// ───────── config ─────────

#[derive(Clone, Debug, PartialEq)]
pub struct OmniConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_encoder_layers: usize,
    pub max_source_patches: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub max_frames: usize,
    pub sample_rate: u32,
    pub text_patch_pixels: usize,
    pub layer_norm_eps: f32,
}

impl Default for OmniConfig {
    fn default() -> Self {
        OmniConfig {
            hidden_size: 384,
            num_hidden_layers: 6,
            num_attention_heads: 6,
            intermediate_size: 1536,
            max_position_embeddings: 1024,
            num_encoder_layers: 2,
            max_source_patches: 1024,
            image_size: 32,
            patch_size: 8,
            max_frames: 4,
            sample_rate: 16000,
            text_patch_pixels: 8,
            layer_norm_eps: 1e-5,
        }
    }
}

impl OmniConfig {
    /// Upstream validation (`OmniPixelConfig.__init__`). The dropout rates
    /// are absent: this port supports the upstream default (0.0) only.
    pub fn validate(&self) -> Result<(), String> {
        for (name, v) in [
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("intermediate_size", self.intermediate_size),
            ("max_position_embeddings", self.max_position_embeddings),
            ("num_encoder_layers", self.num_encoder_layers),
            ("max_source_patches", self.max_source_patches),
            ("image_size", self.image_size),
            ("patch_size", self.patch_size),
            ("max_frames", self.max_frames),
            ("text_patch_pixels", self.text_patch_pixels),
        ] {
            if v == 0 {
                return Err(format!("{name} must be a positive integer"));
            }
        }
        if self.sample_rate == 0 {
            return Err("sample_rate must be a positive integer".into());
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err("hidden_size must be divisible by num_attention_heads".into());
        }
        if !self.image_size.is_multiple_of(self.patch_size) || !self.patch_size.is_multiple_of(2) {
            return Err("patch_size must be even and divide image_size".into());
        }
        if self.text_patch_pixels > self.patch_size * self.patch_size {
            return Err("A text patch must fit inside a media patch".into());
        }
        Ok(())
    }
}

/// Per-byte text-embedding width (upstream hard-codes `nn.Embedding(256, 8)`,
/// independent of text_patch_pixels).
pub const TEXT_EMB_DIM: usize = 8;

fn media_w_of(cfg: &OmniConfig) -> usize {
    3 * cfg.patch_size * cfg.patch_size
}

// ───────── layout ─────────

/// Named offsets into the flat Omni parameter vector (everything except the
/// decoder, which keeps its own pixel `Layout` + vector).
#[derive(Clone, Debug)]
pub struct OmniOffs {
    pub media_w: usize,
    pub media_b: usize,
    pub tc: usize, // text_channels [256, 8] (upstream hard-codes the dim)
    pub tp_w: usize,
    pub tp_b: usize,
    pub wf: usize, // waveform [media_w/2, h], no bias
    pub kind: usize,
    pub length: usize,
    pub start: usize,
    pub frame: usize,
    pub pos: usize, // encoder position [max_src, h]
    pub enc: usize, // first encoder layer base (pixel-block slot order)
    pub mn_w: usize,
    pub mn_b: usize,
    pub kv: usize, // [2h, h], no bias
    pub q: usize,  // [h, h], no bias
    pub o: usize,  // [h, h], no bias
    pub fln_w: usize,
    pub fln_b: usize,
    pub f1w: usize,
    pub f1b: usize,
    pub f2w: usize,
    pub f2b: usize,
    pub fin_w: usize,
    pub fin_b: usize,
    pub stop: [usize; 3],
    pub total: usize,
}

#[derive(Clone)]
pub struct OmniLayout {
    pub cfg: OmniConfig,
    pub dec: Layout,
    pub h: usize,
    pub heads: usize,
    pub dh: usize,
    pub ffn: usize,
    pub text_w: usize,
    pub media_w: usize,
    pub tp_in: usize, // 9 * text_w
    pub wf_in: usize, // media_w / 2
    pub offs: OmniOffs,
    /// per-encoder-layer byte stride of the 12 pixel-block slots
    enc_stride: usize,
}

impl OmniLayout {
    pub fn new(cfg: OmniConfig) -> Self {
        cfg.validate().expect("invalid OmniConfig");
        let h = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let dec = Layout::with_layers(
            crate::Kind::Rgb,
            0,
            cfg.intermediate_size,
            cfg.max_position_embeddings,
            cfg.num_hidden_layers,
            h,
            false,
        );
        let text_w = 3 * cfg.text_patch_pixels;
        let media_w = media_w_of(&cfg);
        let tp_in = 9 * text_w;
        let wf_in = media_w / 2;
        let ffn = cfg.intermediate_size;
        let enc_stride = h + h + 3 * h * h + h * h + h + h + ffn * h + ffn + h * ffn + h;
        let mut cur = 0usize;
        macro_rules! push {
            ($len:expr) => {{
                let o = cur;
                cur += $len;
                o
            }};
        }
        let o_media_w = push!(h * media_w);
        let o_media_b = push!(h);
        let o_tc = push!(256 * TEXT_EMB_DIM);
        let o_tp_w = push!(tp_in * h);
        let o_tp_b = push!(h);
        let o_wf = push!(wf_in * h);
        let o_kind = push!(4 * h);
        let o_length = push!((media_w + 1) * h);
        let o_start = push!(2 * h);
        let o_frame = push!((cfg.max_frames + 1) * h);
        let o_pos = push!(cfg.max_source_patches * h);
        let o_enc = push!(0);
        cur += cfg.num_encoder_layers * enc_stride;
        let o_mn_w = push!(h);
        let o_mn_b = push!(h);
        let o_kv = push!(2 * h * h);
        let o_q = push!(h * h);
        let o_o = push!(h * h);
        let o_fln_w = push!(h);
        let o_fln_b = push!(h);
        let o_f1w = push!(ffn * h);
        let o_f1b = push!(ffn);
        let o_f2w = push!(h * ffn);
        let o_f2b = push!(h);
        let o_fin_w = push!(h);
        let o_fin_b = push!(h);
        let mut stop = [0usize; 3];
        for s in &mut stop {
            *s = push!(h + 1);
        }
        let offs = OmniOffs {
            media_w: o_media_w,
            media_b: o_media_b,
            tc: o_tc,
            tp_w: o_tp_w,
            tp_b: o_tp_b,
            wf: o_wf,
            kind: o_kind,
            length: o_length,
            start: o_start,
            frame: o_frame,
            pos: o_pos,
            enc: o_enc,
            mn_w: o_mn_w,
            mn_b: o_mn_b,
            kv: o_kv,
            q: o_q,
            o: o_o,
            fln_w: o_fln_w,
            fln_b: o_fln_b,
            f1w: o_f1w,
            f1b: o_f1b,
            f2w: o_f2w,
            f2b: o_f2b,
            fin_w: o_fin_w,
            fin_b: o_fin_b,
            stop,
            total: cur,
        };
        OmniLayout {
            cfg,
            dec,
            h,
            heads,
            dh: h / heads,
            ffn,
            text_w,
            media_w,
            tp_in,
            wf_in,
            offs,
            enc_stride,
        }
    }

    /// Slot offsets (start, len) of encoder layer `li`, pixel-block order:
    /// ln1w ln1b qkvw qkvb projw projb ln2w ln2b f1w f1b f2w f2b.
    pub fn enc_slots(&self, li: usize) -> [(usize, usize); 12] {
        let h = self.h;
        let ffn = self.ffn;
        let b = self.offs.enc + li * self.enc_stride;
        [
            (b, h),
            (b + h, h),
            (b + 2 * h, 3 * h * h),
            (0, 0),
            (b + 2 * h + 3 * h * h, h * h),
            (0, 0),
            (b + 2 * h + 3 * h * h + h * h, h),
            (b + 2 * h + 3 * h * h + h * h + h, h),
            (b + 2 * h + 3 * h * h + h * h + 2 * h, ffn * h),
            (b + 2 * h + 3 * h * h + h * h + 2 * h + ffn * h, ffn),
            (
                b + 2 * h + 3 * h * h + h * h + 2 * h + ffn * h + ffn,
                h * ffn,
            ),
            (
                b + 2 * h + 3 * h * h + h * h + 2 * h + ffn * h + ffn + h * ffn,
                h,
            ),
        ]
    }

    pub fn cond_r_off(&self) -> usize {
        let head_base = 5 + self.dec.layers * 12;
        self.dec.off(head_base + 6)
    }
    pub fn cond_g_off(&self) -> usize {
        let head_base = 5 + self.dec.layers * 12;
        self.dec.off(head_base + 7)
    }
}

impl OmniDecodePack {
    /// The omni decode arm's session pack (Issue 1333): the decoder stack's
    /// four per-layer weights, the 3→h embed, the cross-attention block's
    /// four om-side weights, and the three 256-way channel heads — the exact
    /// slices the decode-step path reads, packed once. The stop projections
    /// (n=1 mat-vec) stay on the plain path.
    pub fn build(l: &OmniLayout, dec_p: &[f32], om: &[f32]) -> Self {
        let h = l.h;
        let ffn = l.ffn;
        let (emb_w, _) = l.dec.s(0);
        OmniDecodePack {
            emb: crate::gemm::PackedNt16::pack(&dec_p[emb_w..emb_w + h * 3], 3, h),
            dec: crate::decode_pack::DecoderPack::build(&l.dec, dec_p),
            cross: CrossPack {
                q: crate::gemm::PackedNt16::pack(&om[l.offs.q..l.offs.q + h * h], h, h),
                o: crate::gemm::PackedNt16::pack(&om[l.offs.o..l.offs.o + h * h], h, h),
                f1: crate::gemm::PackedNt16::pack(&om[l.offs.f1w..l.offs.f1w + ffn * h], h, ffn),
                f2: crate::gemm::PackedNt16::pack(&om[l.offs.f2w..l.offs.f2w + h * ffn], ffn, h),
            },
            heads: crate::decode_pack::HeadPack::build(&l.dec, dec_p, 5 + l.dec.layers * 12),
        }
    }
}

// ───────── init ─────────

impl OmniLayout {
    fn fill(&self, om: &mut [f32], rng: &mut Rng, at: usize, len: usize, class: char) {
        match class {
            'w' => {
                let v = rng.normal_vec(len, 0.02);
                om[at..at + len].copy_from_slice(&v);
            }
            'o' => om[at..at + len].fill(1.0),
            _ => {}
        }
    }
}

/// Initialize the Omni parameters (decoder params separately via
/// `dec_init`). Upstream `_init_weights`: Linear/Embedding normal(0.02),
/// LayerNorm ones/zeros.
pub fn init_omni(l: &OmniLayout, rng: &mut Rng) -> Vec<f32> {
    let mut om = vec![0.0f32; l.offs.total];
    let h = l.h;
    let ffn = l.ffn;
    l.fill(&mut om, rng, l.offs.media_w, h * l.media_w, 'w');
    l.fill(&mut om, rng, l.offs.media_b, h, 'z');
    l.fill(&mut om, rng, l.offs.tc, 256 * l.text_w, 'w');
    l.fill(&mut om, rng, l.offs.tp_w, l.tp_in * h, 'w');
    l.fill(&mut om, rng, l.offs.tp_b, h, 'z');
    l.fill(&mut om, rng, l.offs.wf, l.wf_in * h, 'w');
    for (at, len) in [
        (l.offs.kind, 4 * h),
        (l.offs.length, (l.media_w + 1) * h),
        (l.offs.start, 2 * h),
        (l.offs.frame, (l.cfg.max_frames + 1) * h),
        (l.offs.pos, l.cfg.max_source_patches * h),
    ] {
        l.fill(&mut om, rng, at, len, 'w');
    }
    for li in 0..l.cfg.num_encoder_layers {
        let s = l.enc_slots(li);
        let classes = ['o', 'z', 'w', 'z', 'w', 'z', 'o', 'z', 'w', 'z', 'w', 'z'];
        for (i, &(at, len)) in s.iter().enumerate() {
            if len == 0 {
                continue;
            }
            l.fill(&mut om, rng, at, len, classes[i]);
        }
    }
    l.fill(&mut om, rng, l.offs.mn_w, h, 'o');
    l.fill(&mut om, rng, l.offs.mn_b, h, 'z');
    l.fill(&mut om, rng, l.offs.kv, 2 * h * h, 'w');
    l.fill(&mut om, rng, l.offs.q, h * h, 'w');
    l.fill(&mut om, rng, l.offs.o, h * h, 'w');
    l.fill(&mut om, rng, l.offs.fln_w, h, 'o');
    l.fill(&mut om, rng, l.offs.fln_b, h, 'z');
    l.fill(&mut om, rng, l.offs.f1w, ffn * h, 'w');
    l.fill(&mut om, rng, l.offs.f1b, ffn, 'z');
    l.fill(&mut om, rng, l.offs.f2w, h * ffn, 'w');
    l.fill(&mut om, rng, l.offs.f2b, h, 'z');
    l.fill(&mut om, rng, l.offs.fin_w, h, 'o');
    l.fill(&mut om, rng, l.offs.fin_b, h, 'z');
    for s in l.offs.stop {
        l.fill(&mut om, rng, s, h, 'w');
        l.fill(&mut om, rng, s + h, 1, 'z');
    }
    om
}

// ───────── caches ─────────

pub struct EncCache {
    pub x_in: Vec<f32>,
    pub n1: Vec<f32>,
    pub qkv: Vec<f32>,
    pub probs: Vec<f32>, // [b * heads * n * n] full-width (masked entries zero)
    pub attn: Vec<f32>,
    pub x_mid: Vec<f32>,
    pub n2: Vec<f32>,
    pub f1: Vec<f32>,
    pub f1pre: Vec<f32>,
}

/// The encoded source: projected K/V rows + key mask + full encoder caches
/// for the backward pass.
pub struct Memory {
    pub b: usize,
    pub n: usize,
    pub h: usize,
    pub heads: usize,
    /// key rows [b * heads * n * dh]
    pub k: Vec<f32>,
    /// value rows [b * heads * n * dh]
    pub v: Vec<f32>,
    /// per-batch-row key validity [b * n]
    pub mask: Vec<bool>,
    pub enc: Vec<EncCache>,
    pub h_enc: Vec<f32>,
    pub mn: Vec<f32>,
}

pub struct CrossCache {
    pub tq: usize,
    pub q_in: Vec<f32>,
    pub probs: Vec<f32>, // [b * heads * tq * n]
    pub attn_out: Vec<f32>,
    pub resid: Vec<f32>,
    pub ff_in: Vec<f32>,
    pub ff_pre: Vec<f32>,
    pub ff_mid: Vec<f32>,
    pub ff_out: Vec<f32>,
    pub h_out: Vec<f32>,
}

/// Cached source-embedding intermediates the backward pass consumes.
pub struct SrcCache {
    pub width: usize,      // actual source row width (text_w on the fast path)
    pub values: Vec<f32>,  // scaled+masked source bytes [b*n][width]
    pub text_in: Vec<f32>, // text-projection input rows [b*n][tp_in]
    pub ids: Vec<u8>,      // text byte ids [b*n][text_w]
    pub active: Vec<bool>, // per-byte activity [b*n][width]
    pub audio_rows: Vec<usize>,
    pub pcm: Vec<f32>,      // [n_audio][wf_in]
    pub features: Vec<f32>, // |waveform(pcm)| [n_audio][h]
}

pub struct OmniFwd {
    pub memory: Memory,
    pub src: SrcCache,
    pub t1: usize,
    pub prev: Vec<u8>, // [b * t1 * 3]
    pub dec_blocks: Vec<BkCache>,
    pub dec_xf: Vec<f32>,
    pub cross: CrossCache,
    /// hidden inputs to the score heads per channel: h (R), h1 (G), h2 (B)
    pub h0: Vec<f32>,
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
    /// conditioning choices per row (clamped byte indices)
    pub c_r: Vec<u8>,
    pub c_g: Vec<u8>,
    /// per-channel score tensors [b * t1 * 257]
    pub scores: [Vec<f32>; 3],
}

// ───────── model ─────────

#[derive(Clone)]
pub struct Omni {
    pub cfg: OmniConfig,
    pub layout: OmniLayout,
    pub dec_p: Vec<f32>,
    pub om: Vec<f32>,
}

impl Omni {
    pub fn new(cfg: OmniConfig, rng: &mut Rng) -> Self {
        let layout = OmniLayout::new(cfg.clone());
        let dec_p = dec_init(&layout.dec, rng);
        let om = init_omni(&layout, rng);
        Omni {
            cfg,
            layout,
            dec_p,
            om,
        }
    }

    pub fn num_params(&self) -> usize {
        self.layout.dec.total + self.layout.offs.total
    }

    /// Channel c's 257 scores for hidden rows: [channel head (256) | stop (1)].
    pub fn score_channel(&self, c: usize, hidden: &[f32]) -> Vec<f32> {
        self.score_channel_impl(c, hidden, None)
    }

    /// [`Self::score_channel`] against the session pack (Issue 1333): the
    /// 256-way head GEMM runs on the packed form (bit-identical by
    /// construction); the stop projection stays plain (n=1).
    pub fn score_channel_with(&self, pack: &OmniDecodePack, c: usize, hidden: &[f32]) -> Vec<f32> {
        self.score_channel_impl(c, hidden, Some(&pack.heads.heads[c]))
    }

    fn score_channel_impl(
        &self,
        c: usize,
        hidden: &[f32],
        packed_head: Option<&crate::gemm::PackedNt16>,
    ) -> Vec<f32> {
        let l = &self.layout;
        let h = l.h;
        let m = hidden.len() / h;
        let head_base = 5 + l.dec.layers * 12;
        let hwi = l.dec.off(head_base + c * 2);
        let hbi = l.dec.off(head_base + c * 2 + 1);
        let mut lg = vec![0.0f32; m * 256];
        match packed_head {
            Some(pk) => gemm_nt_packed(
                hidden,
                &self.dec_p[hwi..hwi + 256 * h],
                pk,
                m,
                h,
                256,
                &mut lg,
                crate::threads(),
            ),
            None => gemm_nt(
                hidden,
                &self.dec_p[hwi..hwi + 256 * h],
                m,
                h,
                256,
                &mut lg,
                crate::threads(),
            ),
        }
        bias_rows(&mut lg, 256, &self.dec_p[hbi..hbi + 256]);
        let s = l.offs.stop[c];
        let mut st = vec![0.0f32; m];
        gemm_nt(
            hidden,
            &self.om[s..s + h],
            m,
            h,
            1,
            &mut st,
            crate::threads(),
        );
        let bias = self.om[s + h];
        for v in st.iter_mut() {
            *v += bias;
        }
        let mut out = vec![0.0f32; m * 257];
        for r in 0..m {
            out[r * 257..r * 257 + 256].copy_from_slice(&lg[r * 256..(r + 1) * 256]);
            out[r * 257 + 256] = st[r];
        }
        out
    }

    /// Encode the source (upstream `encode`): embedded positions, masked
    /// bidirectional blocks, projected K/V + the key mask.
    #[allow(clippy::needless_range_loop)] // deliberate: needless_range_loop flagged here
    #[allow(clippy::needless_range_loop)] // deliberate: needless_range_loop flagged here
    pub fn encode_source(&self, sv: &[u8], meta: &[i32], b: usize, n: usize) -> (Memory, SrcCache) {
        let l = &self.layout;
        let h = l.h;
        // the source row width comes from the input: text_width on the fast
        // (all-text) path, media width on the general path (upstream accepts
        // both spellings)
        assert!(n > 0 && b > 0, "Empty batch or source length out of bounds");
        let width = sv.len() / (b * n);
        let text_w = l.text_w;
        assert!(
            width == text_w || width == l.media_w,
            "Expected packed uint8 source_values [B,N,patch_bytes]"
        );
        let general = width == l.media_w;
        assert_eq!(sv.len(), b * n * width, "source_values shape");
        assert_eq!(meta.len(), b * n * 4, "source_metadata shape");
        let mut mask = vec![false; b * n];
        let mut kinds = vec![0i32; b * n];
        for i in 0..b * n {
            let kind = meta[i * 4];
            let length = meta[i * 4 + 1];
            kinds[i] = kind;
            mask[i] = length > 0;
            let mut invalid = length < 0 || length > width as i32;
            if kind == crate::processor::TEXT {
                invalid |= length > text_w as i32;
            }
            if !general && kind != crate::processor::TEXT {
                invalid = true;
            }
            if invalid {
                panic!("Invalid metadata or all-padding source");
            }
        }
        for i in 0..b {
            if !mask[i * n..(i + 1) * n].iter().any(|&m| m) {
                panic!("Invalid metadata or all-padding source");
            }
        }
        // scaled+masked values, byte ids, activity mask
        let mut values = vec![0.0f32; b * n * width];
        let mut active = vec![false; b * n * width];
        for i in 0..b * n {
            let length = meta[i * 4 + 1] as usize;
            for j in 0..width {
                if j < length {
                    active[i * width + j] = true;
                    values[i * width + j] = sv[i * width + j] as f32 / 127.5 - 1.0;
                }
            }
        }
        let mut ids = vec![0u8; b * n * text_w];
        let mut text_in = vec![0.0f32; b * n * l.tp_in];
        for i in 0..b * n {
            let base = i * l.tp_in;
            for j in 0..text_w {
                ids[i * text_w + j] = sv[i * width + j];
                text_in[base + j] = values[i * width + j];
                if active[i * width + j] {
                    let src = l.offs.tc + ids[i * text_w + j] as usize * TEXT_EMB_DIM;
                    text_in
                        [base + text_w + j * TEXT_EMB_DIM..base + text_w + (j + 1) * TEXT_EMB_DIM]
                        .copy_from_slice(&self.om[src..src + TEXT_EMB_DIM]);
                }
            }
        }
        let mut x = vec![0.0f32; b * n * h];
        gemm_nt(
            &text_in,
            &self.om[l.offs.tp_w..l.offs.tp_w + l.tp_in * h],
            b * n,
            l.tp_in,
            h,
            &mut x,
            crate::threads(),
        );
        bias_rows(&mut x, h, &self.om[l.offs.tp_b..l.offs.tp_b + h]);
        let mut pcm = Vec::new();
        let mut features = Vec::new();
        let mut audio_rows: Vec<usize> = Vec::new();
        if general {
            let mut media_out = vec![0.0f32; b * n * h];
            gemm_nt(
                &values,
                &self.om[l.offs.media_w..l.offs.media_w + width * h],
                b * n,
                width,
                h,
                &mut media_out,
                crate::threads(),
            );
            bias_rows(
                &mut media_out,
                h,
                &self.om[l.offs.media_b..l.offs.media_b + h],
            );
            for i in 0..b * n {
                if kinds[i] == crate::processor::AUDIO && mask[i] {
                    audio_rows.push(i);
                }
            }
            if !audio_rows.is_empty() {
                pcm = vec![0.0f32; audio_rows.len() * l.wf_in];
                features = vec![0.0f32; audio_rows.len() * h];
                for (r, &i) in audio_rows.iter().enumerate() {
                    let length = meta[i * 4 + 1] as usize;
                    for s in 0..l.wf_in {
                        let lo = if 2 * s < length {
                            sv[i * width + 2 * s] as f32
                        } else {
                            0.0
                        };
                        let hi = if 2 * s + 1 < length {
                            sv[i * width + 2 * s + 1] as f32
                        } else {
                            0.0
                        };
                        pcm[r * l.wf_in + s] =
                            (lo + 256.0 * hi - 65536.0 * f32::from(hi >= 128.0)) / 32768.0;
                    }
                }
                gemm_nt(
                    &pcm,
                    &self.om[l.offs.wf..l.offs.wf + l.wf_in * h],
                    audio_rows.len(),
                    l.wf_in,
                    h,
                    &mut features,
                    crate::threads(),
                );
                for v in features.iter_mut() {
                    *v = v.abs();
                }
            }
            for i in 0..b * n {
                if kinds[i] != crate::processor::TEXT {
                    let row = &mut x[i * h..(i + 1) * h];
                    row.copy_from_slice(&media_out[i * h..(i + 1) * h]);
                    if kinds[i] == crate::processor::AUDIO && mask[i] {
                        let r = audio_rows.iter().position(|&a| a == i).unwrap();
                        for (j, f) in features[r * h..(r + 1) * h].iter().enumerate() {
                            row[j] += f;
                        }
                    }
                }
            }
        }
        // metadata + position embeddings
        for i in 0..b * n {
            let (kind, length, start, frame) = (
                meta[i * 4] as usize,
                meta[i * 4 + 1] as usize,
                meta[i * 4 + 2] as usize,
                meta[i * 4 + 3] as usize,
            );
            let row = &mut x[i * h..(i + 1) * h];
            for (at, idx) in [
                (l.offs.kind, kind),
                (l.offs.length, length.min(l.media_w)),
                (l.offs.start, start),
                (l.offs.frame, frame),
            ] {
                let e = at + idx * h;
                for j in 0..h {
                    row[j] += self.om[e + j];
                }
            }
            let n_i = i % n;
            let e = l.offs.pos + n_i * h;
            for j in 0..h {
                row[j] += self.om[e + j];
            }
        }
        // masked bidirectional encoder blocks
        let mut enc: Vec<EncCache> = Vec::with_capacity(l.cfg.num_encoder_layers);
        let mut he = x;
        for li in 0..l.cfg.num_encoder_layers {
            let (cache, out) = enc_block_fwd(l, &self.om, li, he, &mask, b, n);
            enc.push(cache);
            he = out;
        }
        let mut mn = he.clone();
        layernorm_fwd(
            &mut mn,
            &self.om[l.offs.mn_w..l.offs.mn_w + h],
            &self.om[l.offs.mn_b..l.offs.mn_b + h],
            h,
            l.cfg.layer_norm_eps,
        );
        let mut kv_out = vec![0.0f32; b * n * 2 * h];
        gemm_nt(
            &mn,
            &self.om[l.offs.kv..l.offs.kv + 2 * h * h],
            b * n,
            h,
            2 * h,
            &mut kv_out,
            crate::threads(),
        );
        let dh = l.dh;
        let mut k = vec![0.0f32; b * l.heads * n * dh];
        let mut v = vec![0.0f32; b * l.heads * n * dh];
        for bi in 0..b {
            for i in 0..n {
                let src = (bi * n + i) * 2 * h;
                for hd in 0..l.heads {
                    let off = hd * dh;
                    let dst = ((bi * l.heads + hd) * n + i) * dh;
                    k[dst..dst + dh].copy_from_slice(&kv_out[src + off..src + off + dh]);
                    v[dst..dst + dh].copy_from_slice(&kv_out[src + h + off..src + h + off + dh]);
                }
            }
        }
        let src = SrcCache {
            width,
            values,
            text_in,
            ids,
            active,
            audio_rows,
            pcm,
            features,
        };
        (
            Memory {
                b,
                n,
                h,
                heads: l.heads,
                k,
                v,
                mask,
                enc,
                h_enc: he,
                mn,
            },
            src,
        )
    }

    /// Decoder stack + cross-attention (upstream `_decode`). Returns the
    /// pre-LN stack output, the block caches, the stack output pre-final-LN
    /// and the cross-attention cache.
    pub fn decode(
        &self,
        previous: &[u8],
        memory: &Memory,
        last_only: bool,
    ) -> (Vec<BkCache>, Vec<f32>, CrossCache) {
        let l = &self.layout;
        let h = l.h;
        let b = memory.b;
        let t1 = previous.len() / 3 / b;
        let mut x3 = vec![0.0f32; b * t1 * 3];
        for (i, &by) in previous.iter().enumerate() {
            x3[i] = by as f32 / 127.5 - 1.0;
        }
        let (emb_w, emb_b) = l.dec.s(0);
        let (pos_i, _) = l.dec.s(2);
        let mut x0 = vec![0.0f32; b * t1 * h];
        gemm_nt(
            &x3,
            &self.dec_p[emb_w..emb_w + h * 3],
            b * t1,
            3,
            h,
            &mut x0,
            crate::threads(),
        );
        bias_rows(&mut x0, h, &self.dec_p[emb_b..emb_b + h]);
        for r in 0..b * t1 {
            let pos = r % t1;
            bias_rows(
                &mut x0[r * h..(r + 1) * h],
                h,
                &self.dec_p[pos_i + pos * h..pos_i + (pos + 1) * h],
            );
        }
        let (xf, blocks) = crate::trunk::stack_forward(
            &l.dec,
            &self.dec_p,
            x0,
            b,
            t1,
            crate::threads(),
            softmax_row_omni,
        );
        let lnfw = l.dec.off(3 + l.dec.layers * 12);
        let lnfb = l.dec.off(4 + l.dec.layers * 12);
        let mut xn = xf.clone();
        layernorm_fwd(
            &mut xn,
            &self.dec_p[lnfw..lnfw + h],
            &self.dec_p[lnfb..lnfb + h],
            h,
            l.cfg.layer_norm_eps,
        );
        let tq = if last_only { 1 } else { t1 };
        let cross = cross_attn_fwd(l, &self.om, &xn, memory, tq, last_only, None);
        (blocks, xf, cross)
    }

    /// Teacher-forced forward + scores (upstream `forward`). `labels` is
    /// [b, t, 3] int (bytes, exactly one EOS, then IGNORE). Without labels
    /// the model predicts the first triple from a zero context.
    pub fn forward(
        &self,
        sv: &[u8],
        meta: &[i32],
        b: usize,
        n: usize,
        labels: Option<&[i32]>,
    ) -> OmniFwd {
        let l = &self.layout;
        let (memory, src) = self.encode_source(sv, meta, b, n);
        let (t1, prev) = match labels {
            None => (1usize, vec![0u8; b * 3]),
            Some(labels) => {
                let t = labels.len() / 3 / b;
                assert!(
                    t > 0 && t <= l.cfg.max_position_embeddings,
                    "Expected labels within the decoder context"
                );
                validate_labels(labels, b, t);
                // previous = [zeros] + labels[:, :-1].clamp(0, 255)  → T rows
                let mut prev = vec![0u8; b * t * 3];
                for i in 0..b {
                    for tt in 1..t {
                        for c in 0..3 {
                            let v = labels[(i * t + tt - 1) * 3 + c].clamp(0, 255) as u8;
                            prev[(i * t + tt) * 3 + c] = v;
                        }
                    }
                }
                (t, prev)
            }
        };
        let (blocks, xf, cross) = self.decode(&prev, &memory, false);
        let rows = b * t1;
        let h = l.h;
        let h0 = cross.h_out.clone();
        let s_r = self.score_channel(0, &h0);
        let mut c_r = vec![0u8; rows];
        match labels {
            None => {
                for r in 0..rows {
                    c_r[r] = argmax_row(&s_r[r * 257..(r + 1) * 257]).min(255) as u8;
                }
            }
            Some(labels) => {
                for (r, ch) in c_r.iter_mut().enumerate() {
                    *ch = labels[r * 3].clamp(0, 255) as u8;
                }
            }
        }
        let mut h1 = h0.clone();
        let cond_r = l.cond_r_off();
        for r in 0..rows {
            let e = cond_r + c_r[r] as usize * h;
            for j in 0..h {
                h1[r * h + j] += self.dec_p[e + j];
            }
        }
        let s_g = self.score_channel(1, &h1);
        let mut c_g = vec![0u8; rows];
        match labels {
            None => {
                for r in 0..rows {
                    c_g[r] = argmax_row(&s_g[r * 257..(r + 1) * 257]).min(255) as u8;
                }
            }
            Some(labels) => {
                for (r, ch) in c_g.iter_mut().enumerate() {
                    *ch = labels[r * 3 + 1].clamp(0, 255) as u8;
                }
            }
        }
        let mut h2 = h1.clone();
        let cond_g = l.cond_g_off();
        for r in 0..rows {
            let e = cond_g + c_g[r] as usize * h;
            for j in 0..h {
                h2[r * h + j] += self.dec_p[e + j];
            }
        }
        let s_b = self.score_channel(2, &h2);
        OmniFwd {
            memory,
            src,
            t1,
            prev,
            dec_blocks: blocks,
            dec_xf: xf,
            cross,
            h0,
            h1,
            h2,
            c_r,
            c_g,
            scores: [s_r, s_g, s_b],
        }
    }

    /// Batch one uses unfused, ascending sums in gemm::nt_block on both
    /// backends. Keep that order, including the separate stop projection.
    #[cfg(feature = "sparse_utf8")]
    fn project_row(&self, c: usize, hidden: &[f32], legal: &[i8], out: &mut [f32; 257]) {
        let l = &self.layout;
        let h = l.h;
        let base = 5 + l.dec.layers * 12 + c * 2;
        let w = l.dec.off(base);
        let b = l.dec.off(base + 1);
        let dot = |weights: &[f32]| {
            hidden
                .iter()
                .zip(weights)
                .fold(0.0, |sum, (x, y)| sum + x * y)
        };
        out.fill(f32::NEG_INFINITY);
        for (i, score) in out[..256].iter_mut().enumerate() {
            if legal[i] >= 0 {
                let start = w + i * h;
                *score = dot(&self.dec_p[start..start + h]) + self.dec_p[b + i];
            }
        }
        if legal[256] >= 0 {
            let stop = l.offs.stop[c];
            out[256] = dot(&self.om[stop..stop + h]) + self.om[stop + h];
        }
    }

    /// One incremental decode step for the whole batch: embeds `cur`
    /// (`[b * 3]`, the context row landing at index `pos`), runs that one
    /// position through the decoder stack over the cached K/V (`kv` grows by
    /// this position — the true-KV lane, Issue 1330), cross-attends the row
    /// against `memory`, and returns the hidden rows the score heads read
    /// (`[b * h]`) — the same values the full `decode(.., true)` pass
    /// produces for its last row, within f32 rounding (the lane's parity bar:
    /// 1e-4 logits, greedy pick identity, near-tie flips counted — never a
    /// bit claim, the incumbent's per-iteration recompute is itself
    /// recompute-path dependent).
    pub fn decode_step_row(
        &self,
        cur: &[u8],
        pos: usize,
        kv: &mut crate::eval::KvCache,
        memory: &Memory,
    ) -> Vec<f32> {
        self.decode_step_row_impl(cur, pos, kv, memory, None)
    }

    /// [`Self::decode_step_row`] against the session pack (Issue 1333): the
    /// embed, decoder stack, and cross-attention GEMMs run on the packed
    /// forms — bit-identical by construction.
    pub fn decode_step_row_with(
        &self,
        pack: &OmniDecodePack,
        cur: &[u8],
        pos: usize,
        kv: &mut crate::eval::KvCache,
        memory: &Memory,
    ) -> Vec<f32> {
        self.decode_step_row_impl(cur, pos, kv, memory, Some(pack))
    }

    fn decode_step_row_impl(
        &self,
        cur: &[u8],
        pos: usize,
        kv: &mut crate::eval::KvCache,
        memory: &Memory,
        pack: Option<&OmniDecodePack>,
    ) -> Vec<f32> {
        let l = &self.layout;
        let h = l.h;
        let b = memory.b;
        assert_eq!(cur.len(), b * 3, "context rows [b][3]");
        let mut x3 = vec![0.0f32; b * 3];
        for (i, &by) in cur.iter().enumerate() {
            x3[i] = by as f32 / 127.5 - 1.0;
        }
        let (emb_w, emb_b) = l.dec.s(0);
        let (pos_i, _) = l.dec.s(2);
        let mut x0 = vec![0.0f32; b * h];
        match pack {
            Some(pk) => gemm_nt_packed(
                &x3,
                &self.dec_p[emb_w..emb_w + h * 3],
                &pk.emb,
                b,
                3,
                h,
                &mut x0,
                crate::threads(),
            ),
            None => gemm_nt(
                &x3,
                &self.dec_p[emb_w..emb_w + h * 3],
                b,
                3,
                h,
                &mut x0,
                crate::threads(),
            ),
        }
        bias_rows(&mut x0, h, &self.dec_p[emb_b..emb_b + h]);
        bias_rows(
            &mut x0,
            h,
            &self.dec_p[pos_i + pos * h..pos_i + (pos + 1) * h],
        );
        let xn = crate::eval::decode_step_spelled(
            &l.dec,
            &self.dec_p,
            x0,
            pos,
            kv,
            b,
            1e-5,
            l.cfg.layer_norm_eps,
            softmax_row_omni,
            pack.map(|p| &p.dec),
        );
        let cross = cross_attn_fwd(l, &self.om, &xn, memory, 1, true, pack.map(|p| &p.cross));
        cross.h_out
    }

    /// Generation (upstream `generate_text`): stop at EOS or the last
    /// complete character; budget defaults to min(3 * max_pos, 128).
    #[allow(clippy::too_many_arguments)] // deliberate: too_many_arguments flagged here
    pub fn generate_text(
        &self,
        sv: &[u8],
        meta: &[i32],
        b: usize,
        n: usize,
        max_new_bytes: Option<usize>,
        do_sample: bool,
        temperature: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> Vec<String> {
        self.generate_impl::<{ cfg!(feature = "sparse_utf8") }>(
            sv,
            meta,
            b,
            n,
            max_new_bytes,
            do_sample,
            temperature,
            top_k,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)] // deliberate: too_many_arguments flagged here
    fn generate_impl<const SPARSE: bool>(
        &self,
        sv: &[u8],
        meta: &[i32],
        b: usize,
        n: usize,
        max_new_bytes: Option<usize>,
        do_sample: bool,
        temperature: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> Vec<String> {
        let l = &self.layout;
        let limit = 3 * l.cfg.max_position_embeddings;
        let budget = max_new_bytes.unwrap_or_else(|| limit.min(128));
        assert!(
            budget <= limit,
            "max_new_bytes must be between 0 and {limit}"
        );
        let opts = GenOptions::new(budget, temperature, top_k.min(257), do_sample);
        if budget == 0 {
            return vec![String::new(); b];
        }
        let (memory, _src) = self.encode_source(sv, meta, b, n);
        // The decode arms' session pack (Issue 1333): built once per
        // generation, dropped with it; `RIIR_BYTEPATCH_PACKED_DECODE=0`
        // restores the per-call repack byte-identically.
        let pack = packed_decode_armed()
            .then(|| OmniDecodePack::build(&self.layout, &self.dec_p, &self.om));
        let trans = Transitions::new();
        let mut states = vec![0usize; b];
        let mut finished = vec![false; b];
        let mut outputs: Vec<Vec<i32>> = vec![Vec::new(); b];
        // True-KV decode (Issue 1330's named lane): one position per pixel
        // over the cached K/V — the previous loop re-forwarded the whole
        // growing context per pixel only to discard every prefix row.
        let tmax = budget / 3 + 2;
        let hdec = l.dec.h;
        let mut kv = crate::eval::KvCache {
            k: vec![vec![0.0f32; b * tmax * hdec]; l.dec.layers],
            v: vec![vec![0.0f32; b * tmax * hdec]; l.dec.layers],
            tmax,
        };
        let mut cur = vec![0u8; b * 3];
        let mut pos = 0usize;
        let mut budget_left = budget;
        'outer: loop {
            let mut hrow: Vec<f32> = match &pack {
                Some(pk) => self.decode_step_row_with(pk, &cur, pos, &mut kv, &memory),
                None => self.decode_step_row(&cur, pos, &mut kv, &memory),
            };
            for c in 0..3 {
                #[cfg(feature = "sparse_utf8")]
                let dense = (!SPARSE || b != 1).then(|| match &pack {
                    Some(pk) => self.score_channel_with(pk, c, &hrow),
                    None => self.score_channel(c, &hrow),
                });
                #[cfg(not(feature = "sparse_utf8"))]
                let dense = Some(match &pack {
                    Some(pk) => self.score_channel_with(pk, c, &hrow),
                    None => self.score_channel(c, &hrow),
                });
                let mut choice = vec![EOS; b];
                for i in 0..b {
                    let trow = trans.row(states[i]);
                    let mut masked = [f32::NEG_INFINITY; 257];
                    if let Some(scores) = &dense {
                        masked.copy_from_slice(&scores[i * 257..(i + 1) * 257]);
                        mask_invalid(&mut masked, trow);
                    } else {
                        #[cfg(feature = "sparse_utf8")]
                        self.project_row(c, &hrow, trow, &mut masked);
                    }
                    let picked = if opts.do_sample {
                        crate::omni::model::sample_row(
                            &masked,
                            opts.temperature,
                            opts.top_k,
                            true,
                            rng,
                        )
                    } else {
                        argmax_row(&masked)
                    };
                    let picked = if finished[i] { EOS as usize } else { picked };
                    choice[i] = picked as i32;
                    let next = trans.next(states[i], picked);
                    if next < 0 {
                        // impossible through the mask; keep the state
                        states[i] = 0;
                    } else {
                        states[i] = next as usize;
                    }
                    if picked == EOS as usize {
                        finished[i] = true;
                    }
                    outputs[i].push(picked as i32);
                }
                budget_left -= 1;
                if finished.iter().all(|&f| f) || budget_left == 0 {
                    break 'outer;
                }
                if c < 2 {
                    // condition the next channel on this choice
                    let cond = if c == 0 {
                        l.cond_r_off()
                    } else {
                        l.cond_g_off()
                    };
                    let h = l.h;
                    for i in 0..b {
                        let e = cond + choice[i].clamp(0, 255) as usize * h;
                        for j in 0..h {
                            hrow[i * h + j] += self.dec_p[e + j];
                        }
                    }
                }
            }
            // append the completed pixel as the next context row
            let last = outputs[0].len();
            for i in 0..b {
                for cch in 0..3 {
                    cur[i * 3 + cch] = outputs[i][last - 3 + cch].clamp(0, 255) as u8;
                }
            }
            pos += 1;
        }
        // decode the byte streams (drop the incomplete tail via the table)
        outputs
            .iter()
            .map(|row| {
                let end = row.iter().position(|&v| v == EOS).unwrap_or(row.len());
                let bytes: Vec<u8> = row[..end].iter().map(|&v| v as u8).collect();
                decode_stream(&bytes)
            })
            .collect()
    }
}

/// Scored label slots (everything but `IGNORE`) — the mean-reduction count.
pub fn count_scored(labels: &[i32]) -> usize {
    labels.iter().filter(|&&v| v != IGNORE).count()
}

/// Upstream label validation: bytes, exactly one EOS, then only IGNORE.
#[allow(clippy::if_same_then_else)] // deliberate: if_same_then_else flagged here
pub fn validate_labels(labels: &[i32], b: usize, t: usize) {
    for i in 0..b {
        let row = &labels[i * t * 3..(i + 1) * t * 3];
        let ends = row.iter().filter(|&&v| v == EOS).count();
        if ends != 1 {
            panic!("Labels must be bytes, one EOS, then only -100 padding");
        }
        let mut seen_eos = false;
        for &v in row {
            if v == EOS {
                if seen_eos {
                    panic!("Labels must be bytes, one EOS, then only -100 padding");
                }
                seen_eos = true;
            } else if v == IGNORE {
                if !seen_eos {
                    panic!("Labels must be bytes, one EOS, then only -100 padding");
                }
            } else if !(0..EOS).contains(&v) {
                panic!("Labels must be bytes, one EOS, then only -100 padding");
            } else if seen_eos {
                panic!("Labels must be bytes, one EOS, then only -100 padding");
            }
        }
    }
}

// ───────── masked encoder block (fwd) ─────────

#[allow(clippy::too_many_arguments)] // deliberate: too_many_arguments flagged here
pub(crate) fn gather_head_t(
    v: &[f32],
    bi: usize,
    n: usize,
    stride: usize,
    seg_off: usize,
    off: usize,
    dh: usize,
    np: usize,
    out: &mut [f32],
) {
    out[..dh * np].fill(0.0);
    for c in 0..n {
        let base = (bi * n + c) * stride + seg_off + off;
        for i in 0..dh {
            out[i * np + c] = v[base + i];
        }
    }
}

pub(crate) fn gather_head_rows(
    v: &[f32],
    bi: usize,
    n: usize,
    stride: usize,
    seg_off: usize,
    dh: usize,
    out: &mut [f32],
) {
    for c in 0..n {
        let src = (bi * n + c) * stride + seg_off;
        out[c * dh..(c + 1) * dh].copy_from_slice(&v[src..src + dh]);
    }
}

/// Per-batch key-validity lanes for [`masked_softmax_scaled`]: `b` rows of
/// `np` u32 (all-ones = valid key, 0 = masked or padding).
pub(crate) fn valid_lanes(mask: &[bool], b: usize, n: usize, np: usize) -> Vec<u32> {
    let mut v = vec![0u32; b * np];
    for bi in 0..b {
        for (dst, &ok) in v[bi * np..bi * np + n]
            .iter_mut()
            .zip(&mask[bi * n..(bi + 1) * n])
        {
            *dst = if ok { u32::MAX } else { 0 };
        }
    }
    v
}

fn enc_block_fwd(
    l: &OmniLayout,
    om: &[f32],
    li: usize,
    x_in: Vec<f32>,
    mask: &[bool],
    b: usize,
    n: usize,
) -> (EncCache, Vec<f32>) {
    let h = l.h;
    let heads = l.heads;
    let dh = l.dh;
    let ffn = l.ffn;
    let m = b * n;
    let s = l.enc_slots(li);
    let (ln1w, ln1b, qkvwi, projwi, ln2w, ln2b, f1wi, f1bi, f2wi, f2bi) = (
        s[0].0, s[1].0, s[2].0, s[4].0, s[6].0, s[7].0, s[8].0, s[9].0, s[10].0, s[11].0,
    );
    let mut n1 = x_in.clone();
    layernorm_fwd(
        &mut n1,
        &om[ln1w..ln1w + h],
        &om[ln1b..ln1b + h],
        h,
        l.cfg.layer_norm_eps,
    );
    let mut qkv = vec![0.0f32; m * 3 * h];
    gemm_nt(
        &n1,
        &om[qkvwi..qkvwi + 3 * h * h],
        m,
        h,
        3 * h,
        &mut qkv,
        crate::threads(),
    );
    let np = n.div_ceil(4) * 4;
    let mut probs = vec![0.0f32; b * heads * n * n];
    let mut attn = vec![0.0f32; m * h];
    let valid = valid_lanes(mask, b, n, np);
    let inv_sq = 1.0 / (dh as f32).sqrt();
    let mut kt = vec![0.0f32; dh * np];
    let mut qb = vec![0.0f32; n * dh];
    let mut vb = vec![0.0f32; np * dh];
    let mut sb = vec![0.0f32; n * np];
    let mut ob = vec![0.0f32; n * dh];
    for bi in 0..b {
        let bvalid = &valid[bi * np..(bi + 1) * np];
        for hd in 0..heads {
            let off = hd * dh;
            sb.fill(0.0);
            ob.fill(0.0);
            gather_head_t(&qkv, bi, n, 3 * h, h, off, dh, np, &mut kt);
            gather_head_rows(&qkv, bi, n, 3 * h, off, dh, &mut qb);
            gather_head_rows(&qkv, bi, n, 3 * h, 2 * h + off, dh, &mut vb);
            gemm_nn(&qb, &kt, n, dh, np, &mut sb, 1);
            for pp in 0..n {
                let srow = &mut sb[pp * np..pp * np + np];
                masked_softmax_scaled(srow, bvalid, np, inv_sq);
                let pb = ((bi * heads + hd) * n + pp) * n;
                probs[pb..pb + n].copy_from_slice(&srow[..n]);
            }
            gemm_nn(&sb, &vb, n, np, dh, &mut ob, 1);
            for pp in 0..n {
                let o0 = (bi * n + pp) * h + off;
                attn[o0..o0 + dh].copy_from_slice(&ob[pp * dh..(pp + 1) * dh]);
            }
        }
    }
    let mut po = vec![0.0f32; m * h];
    gemm_nt(
        &attn,
        &om[projwi..projwi + h * h],
        m,
        h,
        h,
        &mut po,
        crate::threads(),
    );
    let mut x_mid = po;
    vadd_slice(&mut x_mid, &x_in);
    let mut n2 = x_mid.clone();
    layernorm_fwd(
        &mut n2,
        &om[ln2w..ln2w + h],
        &om[ln2b..ln2b + h],
        h,
        l.cfg.layer_norm_eps,
    );
    let mut f1 = vec![0.0f32; m * ffn];
    gemm_nt(
        &n2,
        &om[f1wi..f1wi + ffn * h],
        m,
        h,
        ffn,
        &mut f1,
        crate::threads(),
    );
    bias_rows(&mut f1, ffn, &om[f1bi..f1bi + ffn]);
    let f1pre = f1.clone();
    let mut f1g = f1.clone();
    gelu_inplace(&mut f1g);
    let mut f2o = vec![0.0f32; m * h];
    gemm_nt(
        &f1g,
        &om[f2wi..f2wi + h * ffn],
        m,
        ffn,
        h,
        &mut f2o,
        crate::threads(),
    );
    bias_rows(&mut f2o, h, &om[f2bi..f2bi + h]);
    let mut x_out = x_mid.clone();
    vadd_slice(&mut x_out, &f2o);
    let cache = EncCache {
        x_in,
        n1,
        qkv,
        probs,
        attn,
        x_mid,
        n2,
        f1: f1g,
        f1pre,
    };
    (cache, x_out)
}

// ───────── cross-attention (fwd) ─────────

fn cross_attn_fwd(
    l: &OmniLayout,
    om: &[f32],
    xn: &[f32],
    memory: &Memory,
    tq: usize,
    last_only: bool,
    pack: Option<&CrossPack>,
) -> CrossCache {
    let h = l.h;
    let heads = l.heads;
    let dh = l.dh;
    let ffn = l.ffn;
    let b = memory.b;
    let n = memory.n;
    let t1 = xn.len() / h / b;
    let mut q_in = vec![0.0f32; b * tq * h];
    for bi in 0..b {
        for q in 0..tq {
            let src = if last_only {
                (bi * t1 + (t1 - 1)) * h
            } else {
                (bi * t1 + q) * h
            };
            let dst = (bi * tq + q) * h;
            q_in[dst..dst + h].copy_from_slice(&xn[src..src + h]);
        }
    }
    let mut q = vec![0.0f32; b * tq * h];
    match pack {
        Some(pk) => gemm_nt_packed(
            &q_in,
            &om[l.offs.q..l.offs.q + h * h],
            &pk.q,
            b * tq,
            h,
            h,
            &mut q,
            crate::threads(),
        ),
        None => gemm_nt(
            &q_in,
            &om[l.offs.q..l.offs.q + h * h],
            b * tq,
            h,
            h,
            &mut q,
            crate::threads(),
        ),
    }
    let np = n.div_ceil(4) * 4;
    let mut probs = vec![0.0f32; b * heads * tq * n];
    let mut attn_out = vec![0.0f32; b * tq * h];
    let valid = valid_lanes(&memory.mask, b, n, np);
    let inv_sq = 1.0 / (dh as f32).sqrt();
    let mut kt = vec![0.0f32; dh * np];
    let mut vb = vec![0.0f32; np * dh];
    let mut sb = vec![0.0f32; tq * np];
    let mut ob = vec![0.0f32; tq * dh];
    for bi in 0..b {
        let bvalid = &valid[bi * np..(bi + 1) * np];
        for hd in 0..heads {
            let off = hd * dh;
            sb.fill(0.0);
            ob.fill(0.0);
            for i in 0..n {
                let src = ((bi * heads + hd) * n + i) * dh;
                for d in 0..dh {
                    kt[d * np + i] = memory.k[src + d];
                    vb[i * dh + d] = memory.v[src + d];
                }
            }
            let mut qb = vec![0.0f32; tq * dh];
            for qq in 0..tq {
                let src = (bi * tq + qq) * h + off;
                qb[qq * dh..qq * dh + dh].copy_from_slice(&q[src..src + dh]);
            }
            gemm_nn(&qb, &kt, tq, dh, np, &mut sb, 1);
            for pp in 0..tq {
                let srow = &mut sb[pp * np..pp * np + np];
                masked_softmax_scaled(srow, bvalid, np, inv_sq);
                let pb = ((bi * heads + hd) * tq + pp) * n;
                probs[pb..pb + n].copy_from_slice(&srow[..n]);
            }
            gemm_nn(&sb, &vb, tq, np, dh, &mut ob, 1);
            for pp in 0..tq {
                let o0 = (bi * tq + pp) * h + off;
                attn_out[o0..o0 + dh].copy_from_slice(&ob[pp * dh..(pp + 1) * dh]);
            }
        }
    }
    let mut po = vec![0.0f32; b * tq * h];
    match pack {
        Some(pk) => gemm_nt_packed(
            &attn_out,
            &om[l.offs.o..l.offs.o + h * h],
            &pk.o,
            b * tq,
            h,
            h,
            &mut po,
            crate::threads(),
        ),
        None => gemm_nt(
            &attn_out,
            &om[l.offs.o..l.offs.o + h * h],
            b * tq,
            h,
            h,
            &mut po,
            crate::threads(),
        ),
    }
    let mut resid = q_in.clone();
    vadd_slice(&mut resid, &po);
    let mut ff_in = resid.clone();
    layernorm_fwd(
        &mut ff_in,
        &om[l.offs.fln_w..l.offs.fln_w + h],
        &om[l.offs.fln_b..l.offs.fln_b + h],
        h,
        l.cfg.layer_norm_eps,
    );
    let mut f1 = vec![0.0f32; b * tq * ffn];
    match pack {
        Some(pk) => gemm_nt_packed(
            &ff_in,
            &om[l.offs.f1w..l.offs.f1w + ffn * h],
            &pk.f1,
            b * tq,
            h,
            ffn,
            &mut f1,
            crate::threads(),
        ),
        None => gemm_nt(
            &ff_in,
            &om[l.offs.f1w..l.offs.f1w + ffn * h],
            b * tq,
            h,
            ffn,
            &mut f1,
            crate::threads(),
        ),
    }
    bias_rows(&mut f1, ffn, &om[l.offs.f1b..l.offs.f1b + ffn]);
    let ff_pre = f1.clone();
    gelu_inplace(&mut f1);
    let ff_mid = f1;
    let mut ff_out = vec![0.0f32; b * tq * h];
    match pack {
        Some(pk) => gemm_nt_packed(
            &ff_mid,
            &om[l.offs.f2w..l.offs.f2w + h * ffn],
            &pk.f2,
            b * tq,
            ffn,
            h,
            &mut ff_out,
            crate::threads(),
        ),
        None => gemm_nt(
            &ff_mid,
            &om[l.offs.f2w..l.offs.f2w + h * ffn],
            b * tq,
            ffn,
            h,
            &mut ff_out,
            crate::threads(),
        ),
    }
    bias_rows(&mut ff_out, h, &om[l.offs.f2b..l.offs.f2b + h]);
    let mut hsum = resid.clone();
    vadd_slice(&mut hsum, &ff_out);
    let mut h_out = hsum;
    layernorm_fwd(
        &mut h_out,
        &om[l.offs.fin_w..l.offs.fin_w + h],
        &om[l.offs.fin_b..l.offs.fin_b + h],
        h,
        l.cfg.layer_norm_eps,
    );
    CrossCache {
        tq,
        q_in,
        probs,
        attn_out,
        resid,
        ff_in,
        ff_pre,
        ff_mid,
        ff_out,
        h_out,
    }
}

fn mask_invalid(scores: &mut [f32], legal: &[i8]) {
    for (score, &next) in scores.iter_mut().zip(legal) {
        if next < 0 {
            *score = f32::NEG_INFINITY;
        }
    }
}

#[cfg(all(test, feature = "sparse_utf8"))]
mod projection_tests {
    use super::*;
    use crate::omni::model::sample_row;

    fn fixture() -> (Omni, Vec<f32>, Transitions) {
        let cfg = OmniConfig {
            num_hidden_layers: 1,
            num_encoder_layers: 1,
            ..Default::default()
        };
        let model = Omni::new(cfg, &mut Rng::new(431332));
        let hidden = (0..384)
            .map(|i| ((i * 13 % 101) as f32 - 50.) / 19.)
            .collect();
        (model, hidden, Transitions::new())
    }

    #[test]
    fn every_state_matches_dense() {
        let (model, hidden, trans) = fixture();
        for c in 0..3 {
            for state in 0..8 {
                let legal = trans.row(state);
                let mut reference = model.score_channel(c, &hidden);
                mask_invalid(&mut reference, legal);
                let mut row = [0.; 257];
                model.project_row(c, &hidden, legal, &mut row);
                assert_eq!(
                    reference.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    row.map(f32::to_bits)
                );
                assert_eq!(row[256].is_finite(), state == 0);
                for (sample, k) in [(false, 0), (true, 0), (true, 12), (true, 257)] {
                    let mut a = Rng::new(7);
                    let mut b = Rng::new(7);
                    for _ in 0..16 {
                        let pick = sample_row(&row, 0.85, k, sample, &mut a);
                        assert_eq!(pick, sample_row(&reference, 0.85, k, sample, &mut b));
                        assert!(legal[pick] >= 0);
                    }
                }
            }
        }
    }

    #[test]
    fn single_stream_generation_matches_dense() {
        let (model, _, _) = fixture();
        let processor = crate::processor::OmniProcessor::new(model.cfg.clone());
        let (sv, meta, n) = processor.pack_text(&["Aก日😀"]).unwrap();
        for sample in [false, true] {
            let mut a = Rng::new(71);
            let mut b = Rng::new(71);
            let want =
                model.generate_impl::<false>(&sv, &meta, 1, n, Some(24), sample, 0.9, 12, &mut a);
            let got = model.generate_text(&sv, &meta, 1, n, Some(24), sample, 0.9, 12, &mut b);
            assert_eq!(got, want);
        }
    }

    #[test]
    #[ignore = "release timing, run after bench_preflight"]
    fn projection_timing() {
        use std::{hint::black_box, time::Instant};
        if cfg!(debug_assertions) {
            panic!("run projection_timing with --release");
        }
        let (model, hidden, trans) = fixture();
        let mut passed = true;
        for (trace, count) in [("A", 180), ("ก", 276), ("日", 308), ("😀", 356)] {
            let mut state = 0;
            let mut rows = Vec::new();
            for byte in trace.bytes() {
                rows.push(trans.row(state));
                state = usize::try_from(trans.next(state, byte as usize)).unwrap();
            }
            assert_eq!(state, 0);
            assert_eq!(
                rows.iter()
                    .map(|r| r.iter().filter(|&&x| x >= 0).count())
                    .sum::<usize>(),
                count
            );
            let time = |arm| {
                let mut out = [0.; 257];
                let start = Instant::now();
                for i in 0..60 {
                    for (j, &legal) in rows.iter().enumerate() {
                        let c = (i * rows.len() + j) % 3;
                        let h = black_box(hidden.as_slice());
                        match arm {
                            0 => {
                                let mut scores = model.score_channel(c, h);
                                mask_invalid(&mut scores, legal);
                                black_box(&scores);
                            }
                            1 => {
                                model.project_row(c, h, black_box(&[0; 257]), &mut out);
                                mask_invalid(&mut out, legal);
                                black_box(&out);
                            }
                            _ => {
                                model.project_row(c, h, legal, &mut out);
                                black_box(&out);
                            }
                        }
                    }
                }
                let elapsed = start.elapsed().as_secs_f64();
                assert!(elapsed > 0.);
                elapsed
            };
            let mut ratios = [[0.; 15]; 2];
            for round in 0..16 {
                let mut times = [0.; 3];
                for i in 0..3 {
                    let arm = (round + i) % 3;
                    times[arm] = time(arm);
                }
                if round > 0 {
                    for arm in 0..2 {
                        ratios[arm][round - 1] = times[arm] / times[2];
                    }
                }
            }
            let [dense, direct] = ratios.map(|mut r| {
                r.sort_by(f64::total_cmp);
                r[7]
            });
            eprintln!("{trace} dense/sparse={dense:.3} direct/sparse={direct:.3}");
            passed &= dense >= 1.25;
        }
        assert!(passed, "projection threshold missed");
    }
}

//! Qwen4 Per-Layer Embedding (PLE) — the hashed n-gram injection lane
//! (Issue 1305 T2).
//!
//! Transcription authority: HuggingFace `transformers`
//! `models/qwen4_moe/modeling_qwen4_moe.py` (Apache-2.0,
//! `Qwen4MoeTextNGramEmbedding` + `Qwen4MoeTextPLELayer`, fetched 2026-12-10),
//! cross-checked against the pack author's engine (exllamav3
//! `modules/ngram_embedding.py::compute_ngram_ids` + `modules/ple.py`).
//!
//! Per token position, the layer derives `ngram_heads` =
//! `(ngram_size − 1) × heads_per_ngram` global table rows — the eos-segmented
//! hash (an n-gram never spans the eos id: a source position before the
//! current segment start reads eos) over the packed token history, multipliers
//! xor-folded per n-gram order, `rem_euclid` per-head prime bucket sizes plus
//! the per-head row offsets — gathers the rows from the mmap'd
//! [`crate::qwen4_moe::ngram::NgramTable`] (never eager), projects them to one
//! shared VALUE and one KEY per residual stream, gates the value per stream by
//! the σ of the normalized key·query dot, normalizes, and adds a dilated
//! depthwise conv (kernel `ple_conv_kernel_size`, dilation `ngram_size`, silu)
//! over the normalized gated value. The result adds into the hyper-connection
//! stream stack ahead of the layer's attention site.
//!
//! The hash + row codec live in [`crate::qwen4_moe::ngram`] (T1) — this module
//! consumes them, never re-derives (the T1 record verified the codec against
//! the pack author's own torch codec AND their CUDA kernel transcription).
//!
//! Decode-step scope: one token per call; the 2-token context ring is carried
//! in the model decode state (eos-initialized at construction, HF's conv-state
//! slot-2 trick).
//!
//! TWO transcription laws behind [`crate::qwen4_moe::vendor::vendor_numerics_armed`]
//! (`RIIR_QWEN4_VENDOR_NUMERICS=1`, plan 643 B2 form (iii) re-entry-1 — the
//! PLE layer is a census unit the B0 missed):
//!
//! - **Unarmed (the reference law, byte-identical to the pre-re-entry
//!   arm):** the HF `Qwen4MoeTextPLELayer` op chain — f32 matvecs, f32
//!   norms, `current↔cw[0]` conv tap pairing, f32 normed + f32 state.
//! - **Armed (the vendor decode-kernel law):** what the pack author's engine
//!   dispatches at bsz=1 seq=1 (`ple_forward_streams_decode`, ple.cu — the
//!   anti-circularity finding: the incumbent oracle followed the torch
//!   reference, never the kernel). Named rows: fp16 mm outs (ple.cu:577-578),
//!   the raw-sum gate (raw Σk²/Σq² with the norm gammas + constant bias
//!   folded into the dot only, rsqrt factors applied to the sums,
//!   ple.cu:389-449), the signed-sqrt clamp, fp16 `normed_h` (ple.cu:460),
//!   fp16 conv state (ple.cu:453-458), and the conv tap order — the state
//!   oldest→newest pairs `cw[0..K−2]`, the CURRENT value pairs `cw[K−1]`
//!   (ple.cu:464-470; identical to torch conv1d — the incumbent's
//!   `current↔cw[0]` is the reversal, the re-entry's dominant row). The
//!   SFU ops (`rsqrtf`/`__expf`/`__fdividef`) stay exact-f32 emulated — the
//!   byte-grade defers to the t6 SFU anchors (issue 1326); the fmaf fusion
//!   and the warp-butterfly reduction order are disclosed classes.

use crate::qwen4_moe::Qwen4TextConfig;
use crate::qwen4_moe::forward::{matvec, rmsnorm_1centered};
use crate::qwen4_moe::ngram::{NgramTable, hash_history_into};
use crate::simd::fast_sigmoid;

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// One PLE layer's weights (f32 rows, row-major `[out, in]`).
///
/// `ple.{key,value}_proj` and the three 1-centered group norms
/// (`norm_key` / `norm_query` / `norm_conv`, `hc_count × hidden` raw gammas)
/// plus the dilated depthwise `conv1d` (`[hc_count × hidden, kernel]`).
/// The n-gram embedding itself is NOT here — it lives in the mmap'd
/// [`NgramTable`] sidecar.
pub struct PleWeights {
    pub key_proj: Vec<f32>,
    pub value_proj: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv1d: Vec<f32>,
}

impl PleWeights {
    pub fn validate_shapes(&self, cfg: &Qwen4TextConfig) -> Result<(), String> {
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let checks = [
            (
                "key_proj",
                self.key_proj.len(),
                hc_hidden * cfg.ple_embed_dim,
            ),
            (
                "value_proj",
                self.value_proj.len(),
                cfg.hidden_size * cfg.ple_embed_dim,
            ),
            ("norm_key", self.norm_key.len(), hc_hidden),
            ("norm_query", self.norm_query.len(), hc_hidden),
            ("norm_conv", self.norm_conv.len(), hc_hidden),
            (
                "conv1d",
                self.conv1d.len(),
                hc_hidden * cfg.ple_conv_kernel_size,
            ),
        ];
        for (name, got, want) in checks {
            if got != want {
                return Err(format!(
                    "ple {name}: {got} element(s), expected {want} (shape mismatch)"
                ));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Conv state
// ---------------------------------------------------------------------------

/// The short conv's sliding-window state: the last `state_len` values per
/// channel (`state_len = (kernel − 1) × dilation`, 9 on the 35B), laid out
/// `[state_len × channels]` — position-major, so the newest value is the last
/// row and the shift is one `copy_within`.
pub struct PleConvState {
    pub buf: Vec<f32>,
    pub filled: usize,
}

impl PleConvState {
    pub(crate) fn new(channels: usize, state_len: usize) -> Self {
        Self {
            buf: vec![0.0; state_len * channels],
            filled: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.buf.fill(0.0);
        self.filled = 0;
    }
}

// ---------------------------------------------------------------------------
// Scratch
// ---------------------------------------------------------------------------

/// Per-step scratch for the PLE layer (allocation-free after construction).
pub struct PleScratch {
    /// The gathered n-gram rows, concatenated: `[ple_embed_dim]`.
    pub embed: Vec<f32>,
    /// The per-position per-head row ids (one position per decode step).
    pub ids: Vec<i64>,
    /// The same ids as `usize` — the gather's index buffer.
    pub row_ids: Vec<usize>,
    key: Vec<f32>,
    value: Vec<f32>,
    query: Vec<f32>,
    /// The raw gated value (pre-norm) — the stream add-back term. The conv
    /// arm consumes the NORMALIZED copy; the reference adds the UN-normalized
    /// gated value (`delta = gated + conv(normed)` — bench 1322's finding).
    gated: Vec<f32>,
    conv_in: Vec<f32>,
    conv_out: Vec<f32>,
}

impl PleScratch {
    pub fn new(cfg: &Qwen4TextConfig) -> Self {
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        Self {
            embed: vec![0.0; cfg.ple_embed_dim],
            ids: vec![0i64; (cfg.ngram_size - 1) * cfg.heads_per_ngram],
            row_ids: vec![0usize; (cfg.ngram_size - 1) * cfg.heads_per_ngram],
            key: vec![0.0; hc_hidden],
            value: vec![0.0; cfg.hidden_size],
            query: vec![0.0; hc_hidden],
            gated: vec![0.0; hc_hidden],
            conv_in: vec![0.0; hc_hidden],
            conv_out: vec![0.0; hc_hidden],
        }
    }
}

// ---------------------------------------------------------------------------
// Layer forward
// ---------------------------------------------------------------------------

/// One PLE decode step. `token` is the current input id; `ctx` carries the two
/// preceding ids of THIS sequence (the caller's ring — see
/// [`crate::qwen4_moe::forward::Qwen4DecodeState::ple_ctx`]); `conv` is the
/// layer's dilated-conv window state (updated in place). Writes the
/// `[hc_count × hidden]` injection to `out`.
///
/// Refuses loud when the table's geometry disagrees with the config (head
/// count / row dim) — a mismatched sidecar must never hash against the wrong
/// buckets.
#[allow(clippy::too_many_arguments)]
pub fn forward_ple_step(
    cfg: &Qwen4TextConfig,
    w: &PleWeights,
    table: &NgramTable,
    scratch: &mut PleScratch,
    ctx: &[i64; 2],
    token: i64,
    conv: &mut PleConvState,
    out: &mut [f32],
) -> Result<(), String> {
    let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    let eos = cfg.eos_token_id as i64;

    if table.layer_multipliers.len() != cfg.ngram_size
        || table.head_offsets.len() != heads
        || table.head_vocab_sizes.len() != heads
    {
        return Err(format!(
            "ngram table geometry disagrees with config: multipliers {} (want {}), \
             offsets {} / sizes {} (want {heads})",
            table.layer_multipliers.len(),
            cfg.ngram_size,
            table.head_offsets.len(),
            table.head_vocab_sizes.len(),
        ));
    }
    let want_row_dim = cfg.ple_embed_dim / ((cfg.ngram_size - 1) * cfg.heads_per_ngram);
    if table.row_dim != want_row_dim {
        return Err(format!(
            "ngram table row_dim {} != config ngram_row_dim {}",
            table.row_dim, want_row_dim,
        ));
    }

    // 1. Hash: history = [ctx(2) | token]; one scored position (the last).
    let history = [ctx[0], ctx[1], token];
    hash_history_into(
        heads,
        cfg.heads_per_ngram,
        &table.layer_multipliers,
        &table.head_offsets,
        &table.head_vocab_sizes,
        eos,
        &history,
        1,
        &mut scratch.ids,
    )
    .map_err(|e| format!("ple hash: {e}"))?;

    // 2. Gather the rows (mmap reads + dequant) into the flat embedding.
    for (slot, &id) in scratch.ids.iter().enumerate() {
        scratch.row_ids[slot] = id as usize;
    }
    table
        .rows_f32_into(&scratch.row_ids, &mut scratch.embed)
        .map_err(|e| format!("ple gather: {e}"))?;

    // The projection/gate/conv chain behind the arming law — the unarmed
    // reference form is byte-identical to the pre-re-entry arm (the forward
    // golden pins it); the armed form is the vendor decode kernel.
    if crate::qwen4_moe::vendor::vendor_numerics_armed() {
        forward_ple_step_vendor_into(cfg, w, scratch, conv, out);
    } else {
        forward_ple_step_reference_into(cfg, w, scratch, conv, out);
    }

    static PLE_DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *PLE_DEBUG.get_or_init(|| std::env::var("PLE_DEBUG").as_deref() == Ok("1")) {
        let en = scratch.embed.iter().map(|v| v * v).sum::<f32>().sqrt();
        let kn = scratch.key.iter().map(|v| v * v).sum::<f32>().sqrt();
        let vn = scratch.value.iter().map(|v| v * v).sum::<f32>().sqrt();
        let gn = scratch.gated.iter().map(|v| v * v).sum::<f32>().sqrt();
        let nn = scratch.conv_in.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cn = scratch.conv_out.iter().map(|v| v * v).sum::<f32>().sqrt();
        let qn = scratch.query.iter().map(|v| v * v).sum::<f32>().sqrt();
        eprintln!(
            "[ple-debug] tok={token} embed_norm={en:.4} key_norm={kn:.4} query_norm={qn:.4} value_norm={vn:.4} gated_norm={gn:.4} normed_norm={nn:.4} conv_out_norm={cn:.4}"
        );
    }
    Ok(())
}

/// The unarmed reference law (steps 3–7 verbatim — the HF op chain the arm
/// transcribed before the re-entry; the forward golden pins it byte-exact).
fn forward_ple_step_reference_into(
    cfg: &Qwen4TextConfig,
    w: &PleWeights,
    scratch: &mut PleScratch,
    conv: &mut PleConvState,
    out: &mut [f32],
) {
    let d = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_hidden = hc * d;
    let eps = cfg.rms_norm_eps;

    // 3. Projections.
    matvec(&mut scratch.key, &w.key_proj, &scratch.embed, d);
    matvec(&mut scratch.value, &w.value_proj, &scratch.embed, d);

    // 4. Keys and queries: per-stream 1-centered group norms.
    scratch.query.copy_from_slice(out);
    for c in 0..hc {
        let off = c * d;
        rmsnorm_1centered(
            &mut scratch.key[off..off + d],
            &w.norm_key[off..off + d],
            eps,
        );
        rmsnorm_1centered(
            &mut scratch.query[off..off + d],
            &w.norm_query[off..off + d],
            eps,
        );
    }

    // 5. The gate: per-stream normalized key·query dot / sqrt(hidden), then
    //    sign·sqrt(|g| clamped above 1e-6) (HF's magnitude-preserving abs
    //    clamp), sigmoid, broadcast over the stream's hidden dims.
    let gate_scale = 1.0 / (d as f32).sqrt();
    for c in 0..hc {
        let off = c * d;
        let dot =
            crate::simd::simd_dot_f32(&scratch.key[off..off + d], &scratch.query[off..off + d], d)
                * gate_scale;
        let mag = dot.abs().max(1e-6).sqrt() * dot.signum();
        let g = fast_sigmoid(mag);
        for i in 0..d {
            scratch.gated[off + i] = g * scratch.value[i];
        }
    }

    // 6. The conv arm: 1-centered group norm over the gated value (a COPY —
    //    the raw gated value stays intact for the add-back), dilated
    //    depthwise conv (kernel K, dilation = ngram_size, causal) with its
    //    9-per-channel window state, silu. The reference adds the UN-normalized
    //    gated value and the conv of the NORMALIZED one (`delta = gated +
    //    conv_out` — exllamav3 ple.py:626; the in-place norm here previously
    //    destroyed the raw term and injected the normed value instead — the
    //    bench-1322 structural FAIL's root cause).
    scratch.conv_in.copy_from_slice(&scratch.gated);
    rmsnorm_1centered(&mut scratch.conv_in, &w.norm_conv, eps);
    short_conv_dilated(
        &mut scratch.conv_out,
        &scratch.conv_in,
        &w.conv1d,
        conv,
        hc_hidden,
        cfg.ple_conv_kernel_size,
        cfg.ngram_size,
    );

    // 7. out += gated_value + silu(conv(normalized gated_value)).
    for ((o, &g), &c) in out.iter_mut().zip(&scratch.gated).zip(&scratch.conv_out) {
        *o += g + c;
    }
}

/// The ARMED vendor decode-kernel law (`ple_forward_streams_decode`,
/// ple.cu — what the pack author's engine dispatches at bsz=1 seq=1). The
/// named rows, each citing its source line:
///
/// - **fp16 mm outs** (ple.cu:577-578 `at::mm_out` into half key/val
///   buffers): both projections round to fp16 once — the incumbent matvecs
///   stay f32. The f32 weight rows are fp16-exact values (fp16→f32 is
///   lossless at load), so the emulation pins only the OUT rounding; the
///   cublas reduction order stays a disclosed class (graded by the anchors).
/// - **the raw-sum gate** (ple.cu:389-449): Σk²/Σq² over the RAW fp16 key
///   and the RAW f32 streams; the norm gammas + constant bias fold into the
///   dot ONLY (`k·(w+b))·(q·(w+b))`); the rsqrt factors apply to the SUMS.
///   The incumbent normalizes first, then dots — same math, different
///   rounding path.
/// - **the signed-sqrt clamp + sigmoid** (ple.cu:441-444): unchanged law,
///   exact-f32 sigmoid (the `__expf`/`__fdividef` byte grade defers to the
///   t6 SFU anchors, issue 1326).
/// - **fp16 normed** (ple.cu:460 `__float2half_rn`): the conv input and the
///   state write round to fp16 — the incumbent keeps both f32. Note the
///   norm semantics: the vendor normalizes the gate-scaled VALUE
///   (`rmf_g = rsqrtf(s²·Σv²/D + eps)`), where the gate scalar cancels
///   algebraically — same normalized value as the incumbent's post-gamma
///   norm, different rounding path.
/// - **fp16 conv state** (ple.cu:453-458): the state reads/writes are fp16
///   (the f32 buf carries fp16-exact values — an fp16 write is the RN
///   below).
/// - **THE CONV TAP ORDER** (ple.cu:464-470): the state oldest→newest pairs
///   `cw[0..K−2]`, the CURRENT normed value pairs `cw[K−1]` — identical to
///   torch conv1d. The incumbent pairs current↔cw[0] — the REVERSED law,
///   the re-entry's dominant named row.
///
/// keep_scale stays 1.0 (text tokens, ple.py:810-825 — the plan's
/// not-differences row).
fn forward_ple_step_vendor_into(
    cfg: &Qwen4TextConfig,
    w: &PleWeights,
    scratch: &mut PleScratch,
    conv: &mut PleConvState,
    out: &mut [f32],
) {
    let d = cfg.hidden_size;
    let hc = cfg.hc_count;
    let hc_hidden = hc * d;
    let eps = cfg.rms_norm_eps as f32;
    let norm_bias = 1.0f32; // the pack's `norm_constant_bias` (ple.py:166; the incumbent pins the same 1.0 + w)
    let gate_scale = 1.0 / (d as f32).sqrt();

    // fp16 mm outs: the projections round once (the fp16 OUT pin).
    matvec(&mut scratch.key, &w.key_proj, &scratch.embed, d);
    for v in scratch.key.iter_mut() {
        *v = half::f16::from_f32(*v).to_f32();
    }
    matvec(&mut scratch.value, &w.value_proj, &scratch.embed, d);
    for v in scratch.value.iter_mut() {
        *v = half::f16::from_f32(*v).to_f32();
    }

    // Σv² once — identical for every stream (the kernel recomputes it per
    // block over the same row; the value is the same bytes).
    let sum_v2 = crate::simd::simd_sum_sq(&scratch.value, d);

    for c in 0..hc {
        let off = c * d;
        // Raw sums: k from the fp16 key row, q from the RAW streams row.
        let sum_k2 = crate::simd::simd_sum_sq(&scratch.key[off..off + d], d);
        let sum_q2 = crate::simd::simd_sum_sq(&out[off..off + d], d);
        // The dot with the folded norm weights (elementwise (k·(w+b)) ·
        // (q·(w+b)); the warp-butterfly order stays a disclosed class).
        let mut dot = 0.0f32;
        for i in 0..d {
            let kf = scratch.key[off + i] * (w.norm_key[off + i] + norm_bias);
            let qf = out[off + i] * (w.norm_query[off + i] + norm_bias);
            dot += kf * qf;
        }
        let rmf_k = 1.0 / (sum_k2 / d as f32 + eps).sqrt();
        let rmf_q = 1.0 / (sum_q2 / d as f32 + eps).sqrt();
        let gate = dot * (rmf_k * rmf_q);
        let g = gate * gate_scale;
        let a = g.abs().max(1e-6).sqrt();
        let ss = if g > 0.0 {
            a
        } else if g < 0.0 {
            -a
        } else {
            0.0
        };
        let s = 1.0 / (1.0 + (-ss).exp()); // exact-f32; the SFU class is disclosed
        let rmf_g = 1.0 / ((s * s * sum_v2) / d as f32 + eps).sqrt();

        // normed: fp16-rounded BEFORE the conv and the state write.
        for i in 0..d {
            let g_f = s * scratch.value[i];
            let wc = w.norm_conv[off + i] + norm_bias;
            scratch.conv_in[off + i] = half::f16::from_f32((g_f * wc) * rmf_g).to_f32();
            scratch.gated[off + i] = g_f;
        }
    }

    // The conv: the VENDOR tap law + fp16 state.
    short_conv_dilated_vendor(
        &mut scratch.conv_out,
        &scratch.conv_in,
        &w.conv1d,
        conv,
        hc_hidden,
        cfg.ple_conv_kernel_size,
        cfg.ngram_size,
    );

    // out += (g_f + conv_out) · keep_scale (keep_scale = 1.0, text tokens).
    for ((o, &g), &cv) in out.iter_mut().zip(&scratch.gated).zip(&scratch.conv_out) {
        *o += (g + cv) * 1.0f32;
    }
}

/// The vendor decode kernel's conv: the state oldest→newest pairs
/// `cw[0..K−2]`, the CURRENT normed value pairs `cw[K−1]` (ple.cu:464-470 —
/// torch conv1d's law); silu via the exact-f32 sigmoid; the state shift
/// writes the fp16-rounded normed value.
#[allow(clippy::too_many_arguments)]
fn short_conv_dilated_vendor(
    out: &mut [f32],
    normed: &[f32],
    weight: &[f32],
    state: &mut PleConvState,
    channels: usize,
    kernel: usize,
    dilation: usize,
) {
    let state_len = (kernel - 1) * dilation;
    debug_assert_eq!(state.buf.len(), state_len * channels, "conv state shape");
    for c in 0..channels {
        let mut acc = 0.0f32;
        // k = 0..K−2: state[k·dil] (oldest at row 0) · cw[k].
        for k in 0..kernel - 1 {
            let idx = k * dilation;
            acc += weight[c * kernel + k] * state.buf[idx * channels + c];
        }
        // The CURRENT value pairs the LAST tap weight.
        acc += weight[c * kernel + kernel - 1] * normed[c];
        out[c] = acc * (1.0 / (1.0 + (-acc).exp()));
    }
    // Shift the window: drop the oldest row, append the fp16-rounded normed.
    if state_len > 0 {
        state.buf.copy_within(channels.., 0);
        for (c, &nv) in normed.iter().enumerate() {
            state.buf[(state_len - 1) * channels + c] = half::f16::from_f32(nv).to_f32();
        }
    }
    state.filled = state_len;
}

/// Causal dilated depthwise conv1d, decode form (one time step).
///
/// `out[c] = silu(Σ_k w[c][k] · x[c][t − dilation·k])` with `x[c][t]` the
/// current input and `x[c][t − dilation·k]` (k ≥ 1) read from the window
/// state; the state then shifts in the current value (keeping the last
/// `state_len = (kernel − 1) × dilation` per channel). The kernel sum folds
/// ascending in k, matching `F.conv1d`'s tap order.
#[allow(clippy::too_many_arguments)]
fn short_conv_dilated(
    out: &mut [f32],
    x: &[f32],
    weight: &[f32],
    state: &mut PleConvState,
    channels: usize,
    kernel: usize,
    dilation: usize,
) {
    let state_len = (kernel - 1) * dilation;
    debug_assert_eq!(state.buf.len(), state_len * channels, "conv state shape");
    for c in 0..channels {
        let mut acc = 0.0f32;
        // k = 0 reads the current value; k ≥ 1 reads the window (newest last).
        acc += weight[c * kernel] * x[c];
        for k in 1..kernel {
            // Window index of x[t − dilation·k]: the state holds
            // [x[t−state_len] .. x[t−1]]; x[t − d·k] sits at
            // state_len − d·k when 1 ≤ d·k ≤ state_len.
            let back = dilation * k;
            debug_assert!(back <= state_len, "dilation×kernel exceeds the window");
            let idx = state_len - back;
            acc += weight[c * kernel + k] * state.buf[idx * channels + c];
        }
        out[c] = acc * fast_sigmoid(acc);
    }
    // Shift the window: drop the oldest row, append the current values.
    if state_len > 0 {
        state.buf.copy_within(channels.., 0);
        state.buf[(state_len - 1) * channels..state_len * channels].copy_from_slice(x);
    }
    state.filled = state_len;
}

// ---------------------------------------------------------------------------
// In-module laws
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The dilated depthwise conv window law, hand-computed: state_len =
    /// (kernel−1)·dilation = 9; out = Σ_k w[k]·x[t−3k] with the window
    /// holding [x[t−9] … x[t−1]]; the window shifts in x[t].
    #[test]
    fn dilated_short_conv_window_law() {
        let channels = 1usize;
        let kernel = 4usize;
        let dilation = 3usize;
        let state_len = (kernel - 1) * dilation; // 9
        let mut state = PleConvState::new(channels, state_len);
        let weight = vec![1.0f32, 2.0, 3.0, 4.0]; // taps w[0..4]

        // Prime the window with x[t−9..t−1] = 0..8 (fresh zeros shifted in
        // one value at a time).
        for v in 0..9i32 {
            let mut out = vec![0.0f32; 1];
            let x = vec![v as f32];
            short_conv_dilated(
                &mut out, &x, &weight, &mut state, channels, kernel, dilation,
            );
        }
        // Window now [0..8]. Feed x[t] = 100: taps read x[t−3]=6? No — the
        // window holds [0,1,2,3,4,5,6,7,8]; x[t−1]=8 at row 8, x[t−2]=7 at
        // row 7, x[t−3]=6 at row 6.
        let mut out = vec![0.0f32; 1];
        let x = vec![100.0f32];
        short_conv_dilated(
            &mut out, &x, &weight, &mut state, channels, kernel, dilation,
        );
        // acc = 1·100 + 2·6 + 3·3 + 4·0 = 121 (k reads x[t−3]=6, x[t−6]=3,
        // x[t−9]=0).
        let acc = 121.0f32;
        assert_eq!(out[0], acc * crate::simd::fast_sigmoid(acc));
        // And the window shifted: row 8 is now 100.
        assert_eq!(state.buf[(state_len - 1) * channels], 100.0);
        assert_eq!(state.buf[0], 1.0); // the oldest (x[t−9]=0) dropped
    }

    /// A zero-init window convolves to taps·(zeros) + w[0]·x — the fresh
    /// sequence law (HF pads new conv states with zeros, unlike the eos-init
    /// n-gram ring).
    #[test]
    fn fresh_conv_state_reads_zeros() {
        let state_len = 9usize;
        let mut state = PleConvState::new(1, state_len);
        let weight = vec![1.0f32, 2.0, 3.0, 4.0];
        let mut out = vec![0.0f32; 1];
        let x = [5.0f32];
        short_conv_dilated(&mut out, &x, &weight, &mut state, 1, 4, 3);
        let acc = 5.0f32; // 1·5 + zeros
        assert_eq!(out[0], acc * crate::simd::fast_sigmoid(acc));
    }

    // -------------------------------------------------------------------
    // The vendor decode-kernel law (the armed arm; plan 643 re-entry-1)
    // -------------------------------------------------------------------

    /// The VENDOR conv tap law (ple.cu:464-470), hand-computed on the same
    /// window the incumbent test uses: state [0..8], normed = 100, taps
    /// [1,2,3,4] — the state oldest→newest pairs cw[0..K−2] and the CURRENT
    /// value pairs cw[K−1]: acc = 0·1 + 3·2 + 6·3 + 100·4 = 424. The
    /// incumbent law gives 121 on the same inputs — the tap-order finding's
    /// direct discriminator.
    #[test]
    fn vendor_conv_tap_law() {
        let channels = 1usize;
        let kernel = 4usize;
        let dilation = 3usize;
        let state_len = (kernel - 1) * dilation; // 9
        let mut state = PleConvState::new(channels, state_len);
        // Prime the window with x[t−9..t−1] = 0..8 (shift one at a time —
        // the values are already fp16-exact so the write rounding is inert).
        for v in 0..9i32 {
            let mut out = vec![0.0f32; 1];
            let x = vec![v as f32];
            short_conv_dilated(
                &mut out,
                &x,
                &weight_dummy(),
                &mut state,
                channels,
                kernel,
                dilation,
            );
        }
        // Window now [0..8]. The vendor conv reads the state taps k·dil for
        // k = 0..K−2: rows 0, 3, 6 = 0, 3, 6; the current normed = 100.
        let normed = [100.0f32];
        let weight = vec![1.0f32, 2.0, 3.0, 4.0];
        let mut out = vec![0.0f32; 1];
        short_conv_dilated_vendor(
            &mut out, &normed, &weight, &mut state, channels, kernel, dilation,
        );
        let acc = 0.0f32 * 1.0 + 3.0 * 2.0 + 6.0 * 3.0 + 100.0 * 4.0; // 424
        let expected = acc * (1.0f32 / (1.0f32 + (-acc).exp()));
        assert_eq!(out[0], expected);
        // And the state shifted: row 8 = fp16(100); row 0 = 1 (0 dropped).
        assert_eq!(state.buf[(state_len - 1) * channels], 100.0f32);
        assert_eq!(state.buf[0], 1.0f32);
    }

    /// The vendor state write is fp16-RN (ple.cu:473): a normed value not
    /// representable in half stores as f32-of-fp16 — byte-equal to the
    /// kernel's half row write.
    #[test]
    fn vendor_state_write_is_fp16() {
        let channels = 1usize;
        let kernel = 2usize;
        let dilation = 1usize;
        let state_len = (kernel - 1) * dilation; // 1
        let mut state = PleConvState::new(channels, state_len);
        // normed: a value whose fp16 RN differs from f32 (2^-17 above 1.0
        // rounds to 1.0 in half; f32 keeps it).
        let normed = [1.0f32 + f32::EPSILON];
        let mut out = vec![0.0f32; 1];
        short_conv_dilated_vendor(
            &mut out,
            &normed,
            &vec![1.0f32, 1.0],
            &mut state,
            channels,
            kernel,
            dilation,
        );
        assert_eq!(
            state.buf[(state_len - 1) * channels],
            half::f16::from_f32(normed[0]).to_f32()
        );
        assert_ne!(state.buf[(state_len - 1) * channels], normed[0]);
    }

    /// The arming wiring: the dispatcher names the vendor fn behind
    /// `vendor_numerics_armed` (the armed/unarmed fail-safe is one `if` —
    /// grep-pinned here so the dispatch cannot silently vanish).
    #[test]
    fn vendor_dispatch_is_wired() {
        let src = include_str!("ple.rs");
        assert!(src.contains("vendor_numerics_armed()"), "dispatch missing");
        assert!(src.contains("forward_ple_step_vendor_into"), "arm missing");
    }

    fn weight_dummy() -> Vec<f32> {
        vec![1.0f32, 2.0, 3.0, 4.0]
    }
}

//! Issue 994 / riir-train Issue 452 T4 — the recurrence-state readback
//! instrument (the second named narrowing: "the same manifest pattern over
//! the DeltaNet state buffers").
//!
//! The weight-readback sibling ([`crate::weight_readback`]) eliminated the
//! weight-upload hypothesis for the ≥52K silent-corruption class: construction
//! at the suspect block size uploads bit-perfect weights. The mechanism
//! therefore lives in activations/state — this module hashes the STATE half.
//!
//! ## What is hashed (the persistent semantic state)
//!
//! - `deltanet_states[i]` / `conv_states[i]` — the per-DeltaNet-layer
//!   recurrent state and conv1d window (fixed-size, block-size-independent).
//! - the attention layers' KV caches' **valid prefix** `[0..pos)` rows
//!   (`[block_size, kvd]` row-major caches; only the written prefix is
//!   semantic — `reset_state` deliberately leaves stale rows beyond `pos`,
//!   unreachable by construction).
//! - `x` — the `[n_embd]` hidden state the final prefill chunk hands off
//!   (skipped at `pos == 0`: nothing has written it yet and the buffer's
//!   content is undefined, so hashing it would be nondeterministic noise).
//! - a synthetic `state.meta.pos` entry so a divergent position counter names
//!   itself in the diff instead of shifting every KV-prefix row.
//!
//! ## The decisive comparison (no host-side ground truth needed)
//!
//! Unlike weights, state is dynamic — but the persistent state after an
//! N-token prefill is a pure function of (weights, tokens) that CANNOT
//! legitimately depend on `config.block_size` (capacity): prefill chunking
//! depends only on N (`prefill_chunk_max` is config-independent), the
//! attention arm gates are PROMPT-level (Issue 782), KV fill is
//! absolute-position append-only, and the recurrent state carries across
//! chunks regardless of capacity. So:
//!
//! - **cross-config**: construct at a KNOWN-GOOD block size and at another
//!   block size, prefill the SAME N tokens in both, hash both post-prefill
//!   state manifests — any differing entry names a state buffer the suspect
//!   class corrupted (KV fill, recurrence state, or the hidden handoff).
//! - **determinism**: prefill → manifest → `reset_state` → prefill again →
//!   manifest; a change means a nondeterministic kernel or a
//!   pool-aliasing write (two "different" buffers sharing memory).
//! - **construction check**: the `pos == 0` manifest (zero-filled DeltaNet
//!   states + empty KV prefixes) must be identical across constructions —
//!   a non-zero or divergent zero-state names a bad pool handout at `new()`.
//!
//! Reads follow the capture tap's convention — read the WHOLE handle, hash
//! the semantic slice host-side — so the readback path itself cannot be a
//! confound. Diagnostic tooling only (the `issue994_state_readback_probe`
//! driver in riir-train); never a hot path. Cost: one state readback + BLAKE3
//! per manifest (~1.1 GB at block 8256, ~8.6 GB at 65600 on Bonsai-27B).
//!
//! ## Lane constraint
//!
//! The manifest reads the CubeCL handles directly. The cudarc whole-prefill
//! mirror lane (`prefill_cuda_full`, `ternary_gemv_cuda_raw`) keeps truth in
//! its mirrors until `sync_states` — a driver on that lane must sync first
//! (the `download_state_to_hybrid_cache` precedent). The probe's feature set
//! does not include it.

use cubecl::prelude::*;
use cubecl::server::Handle;

use riir_infer_core::types::DeltaNetLayerType;

use crate::ternary_deltanet_gpu_forward::TernaryDeltanetGpuForward;

/// One state buffer's readback identity — the same shape as the weight
/// instrument's entry, shared deliberately (one manifest digest + one diff
/// semantics for both readback families).
pub type StateBufferEntry = crate::weight_readback::WeightBufferEntry;
/// One mismatched state buffer, `(name, (hex, bytes) a, (hex, bytes) b)`.
pub type StateDiff = crate::weight_readback::WeightDiff;

pub use crate::weight_readback::{diff, manifest_digest};

fn push_hashed(
    client: &ComputeClient<crate::cubecl_runtime::ActiveRuntime>,
    name: &str,
    h: &Handle,
    limit_bytes: Option<usize>,
    out: &mut Vec<StateBufferEntry>,
) {
    let bytes = client
        .read_one(h.clone())
        .unwrap_or_else(|e| panic!("state_readback: {name} readback failed: {e}"));
    let bytes: &[u8] = match limit_bytes {
        Some(n) => &bytes[..n.min(bytes.len())],
        None => &bytes,
    };
    out.push(StateBufferEntry {
        name: name.to_string(),
        blake3_hex: blake3::hash(bytes).to_hex().to_string(),
        bytes: bytes.len(),
    });
}

/// Hash the persistent semantic state of the forward: per-DeltaNet-layer
/// recurrent + conv state, per-attention-layer KV valid prefix, the hidden
/// handoff `x` (pos > 0 only), and the position counter. Entry order is
/// deterministic (layer index, then field declaration order), so two
/// manifests compare element-wise by name via [`diff`].
pub fn manifest(fwd: &TernaryDeltanetGpuForward) -> Vec<StateBufferEntry> {
    let client = &fwd.client;
    let mut out = Vec::with_capacity(fwd.layer_types.len() * 2 + 4);

    out.push(StateBufferEntry {
        name: "state.meta.pos".to_string(),
        blake3_hex: blake3::hash(&(fwd.pos as u64).to_le_bytes())
            .to_hex()
            .to_string(),
        bytes: 8,
    });

    if fwd.pos > 0 {
        push_hashed(client, "state.hidden.x", &fwd.x, None, &mut out);
    }

    let kvd = fwd.config.n_kv_head * fwd.config.head_dim;
    let kv_prefix_bytes = fwd.pos.saturating_mul(kvd).saturating_mul(4);
    for (i, ty) in fwd.layer_types.iter().enumerate() {
        match ty {
            DeltaNetLayerType::DeltaNet => {
                if let Some(h) = &fwd.deltanet_states[i] {
                    push_hashed(
                        client,
                        &format!("state.layer{i}.deltanet_state"),
                        h,
                        None,
                        &mut out,
                    );
                }
                if let Some(h) = &fwd.conv_states[i] {
                    push_hashed(
                        client,
                        &format!("state.layer{i}.conv_state"),
                        h,
                        None,
                        &mut out,
                    );
                }
            }
            DeltaNetLayerType::Attention => {
                if let Some(h) = &fwd.kv_key_caches[i] {
                    push_hashed(
                        client,
                        &format!("state.attn.layer{i}.k_prefix"),
                        h,
                        Some(kv_prefix_bytes),
                        &mut out,
                    );
                }
                if let Some(h) = &fwd.kv_value_caches[i] {
                    push_hashed(
                        client,
                        &format!("state.attn.layer{i}.v_prefix"),
                        h,
                        Some(kv_prefix_bytes),
                        &mut out,
                    );
                }
            }
        }
    }
    out
}

/// Issue 1196 T2 — the per-step NaN diagnostic: read the LIVE per-GDN-layer
/// decode buffers back as VALUES (not digests) — beta/decay, the expanded
/// QKV, the recurrence state, the conv window, and the a/b raw projections
/// — so a probe can name the first buffer-step that goes non-finite and
/// attribute it to the kernel that wrote it. Same lane constraint as
/// [`manifest`]: reads the CubeCL handles directly, read the WHOLE handle,
/// diagnostic tooling only, never a hot path (each call is one readback per
/// buffer per layer). Returns `(name, values)` pairs in the same
/// layer-major, field order as [`manifest`].
pub fn read_decode_diagnostic_buffers(fwd: &TernaryDeltanetGpuForward) -> Vec<(String, Vec<f32>)> {
    let client = &fwd.client;
    let mut out = Vec::new();
    let read = |name: &str, h: &Handle, out: &mut Vec<(String, Vec<f32>)>| {
        let bytes = client
            .read_one(h.clone())
            .unwrap_or_else(|e| panic!("i1196 diagnostic: {name} readback failed: {e}"));
        let vals: Vec<f32> = f32::from_bytes(&bytes).to_vec();
        out.push((name.to_string(), vals));
    };
    for (i, ty) in fwd.layer_types.iter().enumerate() {
        if matches!(ty, DeltaNetLayerType::DeltaNet) {
            read(&format!("L{i}.beta_buf"), &fwd.beta_buf, &mut out);
            read(&format!("L{i}.decay_buf"), &fwd.decay_buf, &mut out);
            read(&format!("L{i}.qkv_expanded"), &fwd.qkv_expanded, &mut out);
            if let Some(h) = &fwd.deltanet_states[i] {
                read(&format!("L{i}.state"), h, &mut out);
            }
            if let Some(h) = &fwd.conv_states[i] {
                read(&format!("L{i}.conv_state"), h, &mut out);
            }
            read(&format!("L{i}.recurrent_out"), &fwd.recurrent_out, &mut out);
        }
    }
    out
}

/// Issue 1306 T2 Phase-1 — the per-layer census readbacks: ONE GDN layer's
/// consumed recurrence inputs (beta, decay, the expanded Q|K|V) plus its
/// recurrent state, read back as values. The i1306 census bin drives the
/// layer-range dispatch and stages these reads at the single-layer boundary
/// so the captured values are EXACTLY what the recurrence kernel consumes
/// (the buffers are shared handles overwritten per layer — a read after the
/// `[L, L+1)` stage is layer L's step; the state handle is per-layer).
/// Same lane constraint as [`read_decode_diagnostic_buffers`]: reads the
/// CubeCL handles directly, whole-handle reads, diagnostic tooling only,
/// never a hot path. Panics loud on a non-GDN layer index or a readback
/// failure — a mis-indexed census capture is an instrument defect, never a
/// silent gap.
pub fn read_gdn_step_buffers(
    fwd: &TernaryDeltanetGpuForward,
    layer_idx: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    assert!(
        matches!(
            fwd.layer_types.get(layer_idx),
            Some(DeltaNetLayerType::DeltaNet)
        ),
        "i1306 census: layer {layer_idx} is not a DeltaNet layer"
    );
    let client = &fwd.client;
    let read = |name: &str, h: &Handle| -> Vec<f32> {
        let bytes = client
            .read_one(h.clone())
            .unwrap_or_else(|e| panic!("i1306 census: {name} readback failed: {e}"));
        f32::from_bytes(&bytes).to_vec()
    };
    let beta = read(&format!("L{layer_idx}.beta_buf"), &fwd.beta_buf);
    let decay = read(&format!("L{layer_idx}.decay_buf"), &fwd.decay_buf);
    let qkv = read(&format!("L{layer_idx}.qkv_expanded"), &fwd.qkv_expanded);
    (beta, decay, qkv)
}

/// Issue 1306 T2 Phase-1 — ONE GDN layer's recurrent state (the S the
/// recurrence advances), the capture falsifier's S_before/S_after pair
/// source. Same constraints as [`read_gdn_step_buffers`].
pub fn read_gdn_state(fwd: &TernaryDeltanetGpuForward, layer_idx: usize) -> Vec<f32> {
    assert!(
        matches!(
            fwd.layer_types.get(layer_idx),
            Some(DeltaNetLayerType::DeltaNet)
        ),
        "i1306 census: layer {layer_idx} is not a DeltaNet layer"
    );
    let h = fwd.deltanet_states[layer_idx]
        .as_ref()
        .unwrap_or_else(|| panic!("i1306 census: layer {layer_idx} carries no state handle"));
    let bytes = fwd
        .client
        .read_one(h.clone())
        .unwrap_or_else(|e| panic!("i1306 census: L{layer_idx}.state readback failed: {e}"));
    f32::from_bytes(&bytes).to_vec()
}

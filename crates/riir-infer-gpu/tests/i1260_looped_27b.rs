#![cfg(feature = "loop_adapter")]
//! Issue 1260 T1 leg (5) — the REAL mount: Qwen3.8-27B Q4_K_M on the dense
//! lane + the trained `looped-qwen38-v3.1` ckpt_200 adapter.
//!
//! The CPU oracle cannot run here (27B f32 ≈ 108 GB), so this leg reads
//! what the lane alone can prove; the oracle parity is leg (3)/(4)'s gate.
//!
//! 1. **T = 1 ≡ the stock lane, bit-identical** — a T = 1 session arms no
//!    bank and only cuts the layer loop at the core bounds (leg 1: a cut is
//!    exact), so every logit must match `ingest` to the bit.
//! 2. **T = 2 / 3 run the trained adapter** — finite logits, the adapter
//!    MOVES them (a mount that silently disarmed would read ≡ T = 1), the
//!    geometry check passes (n_k 16 ≠ n_v 48: the V-head re-lay is live).
//!    Quality is NOT claimed here — that is T2's read.
//! 3. **Leg 6 — device rows ≡ host rows at 27B** — the device entry/mixer
//!    arm agrees with the host arm (argmax identity, relative logit drift
//!    ≤ 1e-3 of the logit scale) and the wall clock of both is printed
//!    (the GOAT read: device must be faster).
//!
//! Posture: packed Q4_K (`RIIR_QWEN38_DENSE_MM2D=0` + `RIIR_QWEN38_ATTN_TENSOR=0` — ~17 GB vs
//! ~54 GB dense-f16). Env: `QWEN38_27B_GGUF`, `RIIR_LOOP_ADAPTER_DIR`
//! (defaults under `~/uzu27b/models`); missing → LOUD skip.

use riir_infer_core::deltanet::loop_adapter::{LoopAdapter, LoopConfig};
use riir_infer_gpu::qwen38_dense_cubecl::Qwen38WgpuForward;
use riir_infer_gpu::qwen38_loop_lora::{
    Qwen38LoopedSession, RowsArm, lane_hybrid_dims, lane_layer_types,
};
use std::path::PathBuf;

const CHUNK: usize = 64;
const STEPS: usize = 2;

fn path_or(env: &str, default_rel: &str) -> Option<PathBuf> {
    let p = std::env::var_os(env).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(default_rel)
    });
    if p.exists() {
        Some(p)
    } else {
        eprintln!("[skip] {env}: {} not found", p.display());
        None
    }
}

fn bit_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

#[test]
fn i1260_looped_27b_mount() {
    let Some(model) = path_or("QWEN38_27B_GGUF", "uzu27b/models/qwen3.8-27b-Q4_K_M.gguf") else {
        return;
    };
    let Some(dir) = path_or("RIIR_LOOP_ADAPTER_DIR", "uzu27b/models/looped-qwen38-v3.1") else {
        return;
    };
    // The packed posture demotes the dense context; the two arms hosted on
    // it (tensor-flash attention, half-B activations) must demote with it —
    // the loader refuses one without the others.
    unsafe {
        std::env::set_var("RIIR_QWEN38_DENSE_MM2D", "0");
        std::env::set_var("RIIR_QWEN38_ATTN_TENSOR", "0");
        std::env::set_var("RIIR_QWEN38_DENSE_MM2D_F16ACT", "0");
    }
    let mut fwd = Qwen38WgpuForward::new(&model, STEPS * CHUNK, CHUNK).expect("27B load");
    let dims = lane_hybrid_dims(&fwd.config);
    assert_eq!(
        (dims.gdn_k_heads, dims.gdn_v_heads),
        (16, 48),
        "27B GDN head split"
    );
    let cfg = LoopConfig::from_ckpt_json(
        &std::fs::read_to_string(dir.join("ckpt_200.json")).expect("ckpt json"),
    )
    .expect("ckpt cfg");
    let core = cfg.core_start..cfg.core_end;
    let adapter = LoopAdapter::load(
        &dir.join("ckpt_200.safetensors"),
        cfg,
        &lane_layer_types(&fwd.config),
        &dims,
    )
    .expect("adapter load");

    let tokens: Vec<u32> = (0..(STEPS * CHUNK) as u32)
        .map(|i| (i * 7919 + 13) % 30_000)
        .collect();

    // Stock reference.
    fwd.alloc_pass_states(1, 0..fwd.n_layers()).expect("stock");
    fwd.zero_state();
    let stock: Vec<Vec<f32>> = tokens
        .as_chunks::<CHUNK>()
        .0
        .iter()
        .enumerate()
        .map(|(i, c)| {
            fwd.ingest(c, i * CHUNK).expect("ingest");
            fwd.chunk_logits().expect("chunk logits")
        })
        .collect();

    let run = |fwd: &mut Qwen38WgpuForward, t: usize, arm: RowsArm| {
        let t0 = std::time::Instant::now();
        let mut s = Qwen38LoopedSession::new_with_rows(fwd, Some(&adapter), core.clone(), t, arm)
            .expect("session");
        let steps: Vec<Vec<f32>> = tokens
            .as_chunks::<CHUNK>()
            .0
            .iter()
            .map(|c| s.step(c).expect("step"))
            .collect();
        let secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "[i1260-27b] T={t} {arm:?}: {} tokens in {secs:.2}s",
            STEPS * CHUNK
        );
        (steps, secs)
    };
    let mut per_t = Vec::new();
    let mut host_t = Vec::new();
    for t in 1..=3 {
        per_t.push(run(&mut fwd, t, RowsArm::Device).0);
        if t > 1 {
            host_t.push(run(&mut fwd, t, RowsArm::Host).0);
        }
    }
    for (ti, host) in host_t.iter().enumerate() {
        for s in 0..STEPS {
            let (d, h) = (&per_t[ti + 1][s], &host[s]);
            let scale = h.iter().fold(0f32, |m, x| m.max(x.abs())).max(1.0);
            let err = d.iter().zip(h).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            eprintln!(
                "[i1260-27b] T={} step {s}: device vs host max|Δ| {err:.3e} (scale {scale:.2}) argmax {} / {}",
                ti + 2,
                argmax(d),
                argmax(h)
            );
            assert_eq!(
                argmax(d),
                argmax(h),
                "T={} step {s}: device rows moved the argmax",
                ti + 2
            );
            assert!(
                err <= 1e-3 * scale,
                "T={} step {s}: device rows drift {err}",
                ti + 2
            );
        }
    }

    for s in 0..STEPS {
        assert!(
            bit_eq(&per_t[0][s], &stock[s]),
            "step {s}: T=1 diverged from stock"
        );
        for (t, steps) in per_t.iter().enumerate().skip(1) {
            let l = &steps[s];
            assert!(
                l.iter().all(|x| x.is_finite()),
                "step {s} T={}: non-finite",
                t + 1
            );
            let moved = l
                .iter()
                .zip(&stock[s])
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            eprintln!(
                "[i1260-27b] step {s} T={}: argmax {} (stock {}) |Δ vs T=1| {moved:.3}",
                t + 1,
                argmax(l),
                argmax(&stock[s])
            );
            assert!(
                moved > 1e-3,
                "step {s} T={}: the trained adapter moved nothing",
                t + 1
            );
        }
    }
}

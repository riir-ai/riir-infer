//! i1262 T1d Stage-1 G1 — the GQA-grouped split-K flash decode arm
//! (`RIIR_ATTN_GQA_SPLIT`, the `qwen_attention_decode_gqa_split_cubecl`
//! module) vs the incumbent Issue-831 split kernel
//! (`QwenAttentionDecodeGatedSplitCubeCL`).
//!
//! The arm's claim is BIT-IDENTITY BY CONSTRUCTION: per head, every
//! floating-point op is the incumbent's own sequence on the same values (the
//! 4-chain K-dot with its fixed fold, the exact max, the same softmax rescale
//! and weight forms, the 4-chain V-accumulate with its folds); only the
//! loads are shared across the 6 group heads, and a load produces the same
//! bytes wherever it is issued. This fixture proves exactly that: both
//! kernels are handed the SAME query/K/V/gate buffers and the partials AND
//! the combine outputs must compare EXACT (no tolerance band — this is not a
//! CPU-parity gate; the Issue-831 split/merge tolerance class governs the
//! split-vs-single merge, not this arm).
//!
//! The COMBINE kernel is untouched by the arm — it is launched over both
//! partials sets anyway, so the fixture also pins the end-to-end pair output
//! (`attn_out`) byte-for-byte.
//!
//! Shapes:
//! - the league geometry (n_head 24, n_kv 4, hd 256, ctx 2048, 8 splits ×
//!   256) — the geometry the scored posture runs;
//! - a tail split (ctx 2049 → 9 splits, the last covers 1 position);
//! - an over-dispatched split (the league ctx launched with n_splits+1 — the
//!   empty-partial contract, exactly-zero combine contribution);
//! - hd 128 (the max-tree pre-step guarded off) at a 12h/2kv geometry with a
//!   partial tail tile;
//! - a smoke (6h/1kv/hd256/ctx512 — every head one lane, 2 splits).
//!
//! Engagement proofs at unit level: NaN-sentinel prefill on both partials
//! buffers (a surviving sentinel proves the kernel never wrote that slot;
//! the over-dispatch case additionally asserts the EXACT empty contract
//! `(-1e30, 0, 0…)`), and the `ATTN_GQA_SPLIT_LAUNCHES` counter delta is the
//! arm-launch reach proof. (The FORWARD's dispatch-site seam is exercised by
//! the Stage-2 screen / GOAT cells, not by this direct-launcher fixture —
//! the C1 blockcontig-G1 pattern.)

#![cfg(all(feature = "cubecl_runtime", target_os = "macos"))]

use riir_infer_gpu::cubecl_runtime::{
    ActiveComputeClient, ActiveRuntime, CubeCLContext, create_f32, read_f32,
};
use riir_infer_gpu::qwen_attention_cubecl::{
    QwenAttentionDecodeGatedCombineCubeCL, QwenAttentionDecodeGatedSplitCubeCL,
    split_decode_geometry,
};
use riir_infer_gpu::qwen_attention_decode_gqa_split_cubecl::{
    QwenAttentionDecodeGqaSplitCubeCL, attn_gqa_split_launch_count, set_attn_gqa_split,
};

/// Deterministic pseudo-random fill in `[lo, hi)` — no RNG dependency, no
/// float ambiguity (the same values feed both kernels).
fn lcg_fill(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0; // [-1, 1)
            lo + v * (hi - lo)
        })
        .collect()
}

struct Geom {
    n_head: usize,
    n_kv: usize,
    hd: usize,
    n_pos: usize,
}

impl Geom {
    /// The HOST's split rule — imported, never reimplemented (a drifted
    /// reimplementation would test a geometry the forward never launches).
    fn splits(&self) -> (usize, usize) {
        split_decode_geometry(self.n_pos, self.hd, 64)
    }
}

/// Run one geometry: incumbent split + combine, arm split + combine, compare
/// partials and outputs bit-exact.
fn run_case(client: &ActiveComputeClient, name: &str, g: &Geom, extra_splits: usize) {
    let (n_splits_geo, split_len) = g.splits();
    let n_splits = n_splits_geo + extra_splits;
    let pstride = g.hd + 2;
    let partial_len = g.n_head * n_splits * pstride;

    let q = lcg_fill(0x1262, g.n_head * g.hd, -2.0, 2.0);
    let k = lcg_fill(0x831, g.n_pos * g.n_kv * g.hd, -1.0, 1.0);
    let v = lcg_fill(0x832, g.n_pos * g.n_kv * g.hd, -1.0, 1.0);
    let gate = lcg_fill(0x917, g.n_head * g.hd, -2.0, 2.0);

    let q_h = create_f32(client, &q);
    let k_h = create_f32(client, &k);
    let v_h = create_f32(client, &v);
    let gate_h = create_f32(client, &gate);

    // Two fresh partials buffers, NaN-prefilled (engagement proof: no stale
    // byte can pass as a kernel write). Two fresh out buffers, NaN-prefilled.
    let nan_partials = vec![f32::NAN; partial_len];
    let nan_out = vec![f32::NAN; g.n_head * g.hd];
    let inc_partials_h = create_f32(client, &nan_partials);
    let arm_partials_h = create_f32(client, &nan_partials);
    let inc_out_h = create_f32(client, &nan_out);
    let arm_out_h = create_f32(client, &nan_out);

    // Incumbent pair.
    unsafe {
        QwenAttentionDecodeGatedSplitCubeCL::launch::<ActiveRuntime>(
            client,
            q_h.clone(),
            k_h.clone(),
            v_h.clone(),
            inc_partials_h.clone(),
            g.hd,
            g.n_head,
            g.n_kv,
            g.n_pos,
            n_splits,
            split_len,
        );
        QwenAttentionDecodeGatedCombineCubeCL::launch::<ActiveRuntime>(
            client,
            inc_partials_h.clone(),
            gate_h.clone(),
            inc_out_h.clone(),
            g.hd,
            g.n_head,
            n_splits,
        );
    }

    // Arm pair — the combine is the SAME kernel; the split is the arm's.
    let launches_before = attn_gqa_split_launch_count();
    unsafe {
        QwenAttentionDecodeGqaSplitCubeCL::launch::<ActiveRuntime>(
            client,
            q_h.clone(),
            k_h.clone(),
            v_h.clone(),
            arm_partials_h.clone(),
            g.hd,
            g.n_head,
            g.n_kv,
            g.n_pos,
            n_splits,
            split_len,
        );
        QwenAttentionDecodeGatedCombineCubeCL::launch::<ActiveRuntime>(
            client,
            arm_partials_h.clone(),
            gate_h.clone(),
            arm_out_h.clone(),
            g.hd,
            g.n_head,
            n_splits,
        );
    }
    let launches_after = attn_gqa_split_launch_count();
    assert_eq!(
        launches_after - launches_before,
        1,
        "the arm launch counter must move by exactly 1 per arm launch (vacuous-guard seam)"
    );

    let inc_p = read_f32(client, inc_partials_h).expect("read incumbent partials");
    let arm_p = read_f32(client, arm_partials_h).expect("read arm partials");
    let inc_o = read_f32(client, inc_out_h).expect("read incumbent out");
    let arm_o = read_f32(client, arm_out_h).expect("read arm out");

    // Bit-exact partials (m, l, out) — the arm's whole claim.
    assert_eq!(inc_p.len(), arm_p.len(), "partials length");
    let mut mismatches = 0usize;
    let mut first_mismatch = None;
    for (i, (a, b)) in inc_p.iter().zip(arm_p.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            mismatches += 1;
            if first_mismatch.is_none() {
                first_mismatch = Some((i, *a, *b));
            }
        }
    }
    assert_eq!(
        mismatches,
        0,
        "{name}: partials diverge at {first_mismatch:?} ({mismatches} of {} slots)",
        inc_p.len()
    );

    // Bit-exact pair output.
    assert_eq!(inc_o.len(), arm_o.len(), "attn_out length");
    for (i, (a, b)) in inc_o.iter().zip(arm_o.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{name}: attn_out[{i}] diverges (incumbent {a}, arm {b})"
        );
    }

    // Engagement: nothing NaN survived (every slot the kernels own was
    // written), and real work happened (the head-0/split-0 max is not the
    // empty contract).
    assert!(
        inc_p.iter().all(|x| !x.is_nan()),
        "{name}: incumbent partials retain a NaN sentinel — a slot was never written"
    );
    assert!(
        arm_p.iter().all(|x| !x.is_nan()),
        "{name}: arm partials retain a NaN sentinel — a slot was never written"
    );
    assert!(
        inc_o.iter().all(|x| !x.is_nan()) && arm_o.iter().all(|x| !x.is_nan()),
        "{name}: attn_out retains a NaN sentinel"
    );
    assert!(
        inc_p[0] > -1e29f32,
        "{name}: head-0/split-0 max reads the empty contract — the fixture did no real work"
    );

    if extra_splits > 0 {
        // The over-dispatched split's slots hold the EXACT empty contract:
        // m == -1e30, l == 0, out == 0 (bit-level, both kernels).
        for s in n_splits_geo..n_splits {
            for h in 0..g.n_head {
                let base = (h * n_splits + s) * pstride;
                assert_eq!(
                    inc_p[base].to_bits(),
                    (-1e30f32).to_bits(),
                    "{name}: over-dispatched incumbent empty-m at head {h} split {s}"
                );
                assert_eq!(
                    arm_p[base].to_bits(),
                    (-1e30f32).to_bits(),
                    "{name}: over-dispatched arm empty-m at head {h} split {s}"
                );
                assert_eq!(inc_p[base + 1], 0.0f32, "{name}: empty-l incumbent");
                assert_eq!(arm_p[base + 1], 0.0f32, "{name}: empty-l arm");
                for d in 0..g.hd {
                    let slot = base + 2 + d;
                    assert_eq!(inc_p[slot], 0.0f32, "{name}: empty-out incumbent");
                    assert_eq!(arm_p[slot], 0.0f32, "{name}: empty-out arm");
                }
            }
        }
    }

    eprintln!(
        "  {name}: OK — partials {} slots + attn_out {} slots bit-exact, counters +1",
        inc_p.len(),
        inc_o.len()
    );
}

#[test]
#[ignore = "GPU G1 gate; ~1 min on a Metal box (5 shapes x pair runs)"]
fn i1262_t1d_gqa_split_g1() {
    let ctx = CubeCLContext::new().expect("Metal ctx");
    assert!(ctx.is_metal_adapter(), "the gate REQUIRES Metal");
    let client: ActiveComputeClient = ctx.client();

    // The seams are process-global; force the OFF posture (the fixture
    // launches the kernels directly — the env must not leak state in).
    set_attn_gqa_split(false);

    run_case(
        &client,
        "league 24h/4kv/hd256/ctx2048 (8x256 splits)",
        &Geom {
            n_head: 24,
            n_kv: 4,
            hd: 256,
            n_pos: 2048,
        },
        0,
    );
    run_case(
        &client,
        "tail 24h/4kv/hd256/ctx2049 (9 splits, last = 1 pos)",
        &Geom {
            n_head: 24,
            n_kv: 4,
            hd: 256,
            n_pos: 2049,
        },
        0,
    );
    run_case(
        &client,
        "over-dispatched split (league ctx, n_splits+1)",
        &Geom {
            n_head: 24,
            n_kv: 4,
            hd: 256,
            n_pos: 2048,
        },
        1,
    );
    run_case(
        &client,
        "hd128 12h/2kv/ctx600 (tree pre-step off, partial tail tile)",
        &Geom {
            n_head: 12,
            n_kv: 2,
            hd: 128,
            n_pos: 600,
        },
        0,
    );
    run_case(
        &client,
        "smoke 6h/1kv/hd256/ctx512",
        &Geom {
            n_head: 6,
            n_kv: 1,
            hd: 256,
            n_pos: 512,
        },
        0,
    );

    // Restore the default posture (unset = OFF; the setter pinned it above
    // and this process ends here anyway).
    set_attn_gqa_split(false);
    eprintln!("i1262 T1d Stage-1 G1: ALL SHAPES BIT-EXACT");
}

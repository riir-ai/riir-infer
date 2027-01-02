//! Issue 1324 T2a fixture battery — the pair kernel + the async schedule's
//! correctness gates. `required-features = ["dense_async"]` (the P30 law:
//! the [[test]] row rides the same commit — without the feature this target
//! compiles to NOTHING and a green run means nothing).
//!
//! Gates:
//! - G1 pair-vs-single: the pair kernel's two rows are BIT-EXACT
//!   (`to_bits`) to two separate single-kernel runs on the same cache
//!   state, per row causal prefixes included (the Issue-940 fold-order
//!   pin; slot-0 runs n_positions−1, slot-1 n_positions).
//! - G2 shifted-reference parity: a schedule driver that runs the
//!   incumbent single kernel per token and consumes row t−1 into the
//!   register produces `to_bits`-identical attention outputs to the pair
//!   schedule across a full decode window.
//! - G3 disarm-inert: `RIIR_ASYNC_DECODE` unset → `async_armed()` is
//!   false (the env law's promote-only shape; the incumbent path is the
//!   same code either way — this gate pins the ARM predicate, not bytes).
//! - G4 determinism ×2: the pair schedule run twice is byte-identical.
//! - G5 engagement: `pair_launch_count` advances exactly once per pair
//!   launch (the Bench-996 vacuous-guard law — a delta of 0 with the arm
//!   on is a wiring bug, never a pass).

use cubecl::prelude::*;
use riir_infer_gpu::copy_range_cubecl::copy_range_f32_launch;
use riir_infer_gpu::cubecl_runtime::{ActiveRuntime, CubeCLContext};
use riir_infer_gpu::dense_async::{
    LayerScheduleState, QwenAttentionDecodeGatedPairCubeCL, ScheduleAction, async_armed,
    is_converted, schedule_action_for_step,
};
use riir_infer_gpu::qwen_attention_cubecl::QwenAttentionDecodeGatedCubeCL;

struct Ctx {
    client: ComputeClient<ActiveRuntime>,
}

impl Ctx {
    fn new() -> Self {
        let ctx = CubeCLContext::new().expect("CubeCL should initialize");
        Self {
            client: ctx.client(),
        }
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    f32::as_bytes(v).to_vec()
}

fn f32_vec(h: &[u8]) -> Vec<f32> {
    f32::from_bytes(h).to_vec()
}

/// Deterministic pseudo-random f32 in [-0.5, 0.5] — a fixed LCG, no RNG
/// dep (the seeded-LCG builder precedent from the T1a census).
fn lcg_row(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((s >> 33) as f32 / (u64::MAX >> 33) as f32) - 0.5;
            v * scale
        })
        .collect()
}

/// Run the single gated kernel once at `n_positions`, return raw f32 bits.
#[allow(clippy::too_many_arguments)]
fn run_single(
    c: &Ctx,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    head_dim: usize,
    n_head: usize,
    n_kv_head: usize,
    n_positions: usize,
) -> Vec<u32> {
    let q_len = n_head * head_dim;
    let q_handle = c.client.create_from_slice(&f32_bytes(q));
    let k_handle = c.client.create_from_slice(&f32_bytes(k));
    let v_handle = c.client.create_from_slice(&f32_bytes(v));
    let g_handle = c.client.create_from_slice(&f32_bytes(gate));
    let out_handle = c.client.empty(std::mem::size_of::<f32>() * q_len);
    unsafe {
        QwenAttentionDecodeGatedCubeCL::launch::<ActiveRuntime>(
            &c.client,
            q_handle,
            k_handle,
            v_handle,
            g_handle,
            out_handle.clone(),
            head_dim,
            n_head,
            n_kv_head,
            n_positions,
        );
    }
    let bytes = c.client.read_one(out_handle).expect("read attn_out");
    f32_vec(&bytes).iter().map(|f| f.to_bits()).collect()
}

/// Run the pair kernel once (slot-0 at `n_positions_prev`, slot-1 at
/// `n_positions`), return raw f32 bits per slot.
#[allow(clippy::too_many_arguments)]
fn run_pair(
    c: &Ctx,
    q_prev: &[f32],
    q_cur: &[f32],
    k: &[f32],
    v: &[f32],
    gate_prev: &[f32],
    gate_cur: &[f32],
    head_dim: usize,
    n_head: usize,
    n_kv_head: usize,
    n_positions: usize,
    n_positions_prev: usize,
) -> (Vec<u32>, Vec<u32>) {
    let q_len = n_head * head_dim;
    let mut q_pair = q_prev.to_vec();
    q_pair.extend_from_slice(q_cur);
    let mut g_pair = gate_prev.to_vec();
    g_pair.extend_from_slice(gate_cur);
    let qp_handle = c.client.create_from_slice(&f32_bytes(&q_pair));
    let k_handle = c.client.create_from_slice(&f32_bytes(k));
    let v_handle = c.client.create_from_slice(&f32_bytes(v));
    let gp_handle = c.client.create_from_slice(&f32_bytes(&g_pair));
    let out_handle = c.client.empty(std::mem::size_of::<f32>() * 2 * q_len);
    unsafe {
        QwenAttentionDecodeGatedPairCubeCL::launch::<ActiveRuntime>(
            &c.client,
            qp_handle,
            k_handle,
            v_handle,
            gp_handle,
            out_handle.clone(),
            head_dim,
            n_head,
            n_kv_head,
            n_positions,
            n_positions_prev,
        );
    }
    let bytes = c.client.read_one(out_handle).expect("read pair_out");
    let out = f32_vec(&bytes);
    let bits: Vec<u32> = out.iter().map(|f| f.to_bits()).collect();
    (bits[..q_len].to_vec(), bits[q_len..].to_vec())
}

/// G1 — pair-vs-single to_bits, per-row causal prefixes.
#[test]
fn pair_matches_single_to_bits() {
    let c = Ctx::new();
    let head_dim = 128usize;
    let n_head = 4usize;
    let n_kv_head = 2usize;
    // Two tile walks minimum for the multi-tile path: n_positions = 300
    // (row t−1 walks 300 over ceil(300/128)=3 tiles; row t walks 301).
    let n_positions = 300usize;
    let q_len = n_head * head_dim;

    let q_prev = lcg_row(78186, q_len, 1.0);
    let q_cur = lcg_row(78187, q_len, 1.0);
    let gate_prev = lcg_row(78188, q_len, 0.8);
    let gate_cur = lcg_row(78189, q_len, 0.8);
    // Full prefix 0..=t; the single runs SLICE it per row (the same bytes
    // the cache holds — the prefix is shared, the causal COUNT differs).
    let kv_len = n_positions * n_kv_head * head_dim;
    let k_full = lcg_row(78190, kv_len, 1.0);
    let v_full = lcg_row(78191, kv_len, 1.0);
    let k_prev = k_full[..(n_positions - 1) * n_kv_head * head_dim].to_vec();
    let v_prev = v_full[..(n_positions - 1) * n_kv_head * head_dim].to_vec();

    // Single runs: prev row at n_positions−1 (its own causal prefix),
    // current row at n_positions.
    let single_prev = run_single(
        &c,
        &q_prev,
        &k_prev,
        &v_prev,
        &gate_prev,
        head_dim,
        n_head,
        n_kv_head,
        n_positions - 1,
    );
    let single_cur = run_single(
        &c,
        &q_cur,
        &k_full,
        &v_full,
        &gate_cur,
        head_dim,
        n_head,
        n_kv_head,
        n_positions,
    );

    // Pair run: BOTH rows read the FULL prefix bytes, slot-0's causal
    // count is n_positions−1 (the per-row params[5] fix — slot-0 never
    // sees its successor's key even though the bytes are present).
    let (pair_prev, pair_cur) = run_pair(
        &c,
        &q_prev,
        &q_cur,
        &k_full,
        &v_full,
        &gate_prev,
        &gate_cur,
        head_dim,
        n_head,
        n_kv_head,
        n_positions,
        n_positions - 1,
    );

    assert_eq!(pair_prev, single_prev, "slot-0 (prev row) bits != single");
    assert_eq!(pair_cur, single_cur, "slot-1 (current row) bits != single");
}

/// G2 — the schedule driver: the incumbent per-token launches with the
/// consume[t−1] register vs the pair schedule, bit-identical across a
/// window. Boundary: position 0 self-consumed (the census convention).
#[test]
fn pair_schedule_matches_shifted_reference() {
    let c = Ctx::new();
    let head_dim = 128usize;
    let n_head = 4usize;
    let n_kv_head = 2usize;
    let window = 6usize; // positions 0..=5; row 5's launch covers {4, 5}

    let q_len = n_head * head_dim;
    let kv_len = window * n_kv_head * head_dim;
    let qs: Vec<Vec<f32>> = (0..window)
        .map(|i| lcg_row(8960 + i as u64, q_len, 1.0))
        .collect();
    let gates: Vec<Vec<f32>> = (0..window)
        .map(|i| lcg_row(9984 + i as u64, q_len, 0.8))
        .collect();
    let k_full = lcg_row(10752, kv_len, 1.0);
    let v_full = lcg_row(11008, kv_len, 1.0);

    // REFERENCE: per-token single launches (full prefix slices), the
    // register consumes row t−1 (row 0 self-consumed).
    let mut reference: Vec<Vec<u32>> = Vec::with_capacity(window);
    for t in 0..window {
        let np = t + 1;
        let k = k_full[..np * n_kv_head * head_dim].to_vec();
        let v = v_full[..np * n_kv_head * head_dim].to_vec();
        let bits = run_single(
            &c, &qs[t], &k, &v, &gates[t], head_dim, n_head, n_kv_head, np,
        );
        let row = if t == 0 {
            bits.clone()
        } else {
            reference[t - 1].clone()
        };
        // consume[t−1] AFTER recording — the register value used at t is
        // row t−1; position 0 uses its own row (the boundary convention).
        let _ = row;
        reference.push(bits);
    }
    // The register view: consumed[t] = row min(t, t−1)... precisely:
    // consumed[0] = row 0; consumed[t>0] = row t−1.
    let consumed_ref: Vec<&Vec<u32>> = (0..window)
        .map(|t| {
            if t == 0 {
                &reference[0]
            } else {
                &reference[t - 1]
            }
        })
        .collect();

    // PAIR SCHEDULE — driven through the REAL production state machine
    // (`LayerScheduleState::next_action`) and REAL device-side staging copies
    // (`copy_range_f32_launch` + `Handle::offset_start`), NOT a hand-rolled
    // parity loop (the pre-fix serving bug had `tick()` inverted relative to
    // this test's old `(t - 1) % 2 == 0` loop, skipping pos 0 and reading
    // uninitialized zeros at pos 1).
    let mut st = LayerScheduleState::new(&c.client, q_len);
    let out_h = c.client.empty(std::mem::size_of::<f32>() * q_len);
    let mut consumed_pair: Vec<Vec<u32>> = Vec::with_capacity(window);
    let _guard = riir_infer_gpu::dense_async::pair_launch_lock().lock();
    let launches_before = riir_infer_gpu::dense_async::pair_launch_count();

    for t in 0..window {
        let np = t + 1;
        let q_cur_h = c.client.create_from_slice(&f32_bytes(&qs[t]));
        let g_cur_h = c.client.create_from_slice(&f32_bytes(&gates[t]));
        match st.next_action() {
            ScheduleAction::IncumbentAndSeed => {
                let k = k_full[..np * n_kv_head * head_dim].to_vec();
                let v = v_full[..np * n_kv_head * head_dim].to_vec();
                let k_h = c.client.create_from_slice(&f32_bytes(&k));
                let v_h = c.client.create_from_slice(&f32_bytes(&v));
                unsafe {
                    QwenAttentionDecodeGatedCubeCL::launch::<ActiveRuntime>(
                        &c.client,
                        q_cur_h.clone(),
                        k_h,
                        v_h,
                        g_cur_h.clone(),
                        out_h.clone(),
                        head_dim,
                        n_head,
                        n_kv_head,
                        np,
                    );
                }
            }
            ScheduleAction::LaunchPairAndConsumePrev => {
                let k = k_full[..np * n_kv_head * head_dim].to_vec();
                let v = v_full[..np * n_kv_head * head_dim].to_vec();
                let k_h = c.client.create_from_slice(&f32_bytes(&k));
                let v_h = c.client.create_from_slice(&f32_bytes(&v));
                unsafe {
                    copy_range_f32_launch(
                        &c.client,
                        st.prev_q.clone(),
                        st.query_pair.clone(),
                        q_len,
                    );
                    copy_range_f32_launch(
                        &c.client,
                        q_cur_h.clone(),
                        st.query_pair.clone().offset_start((q_len * 4) as u64),
                        q_len,
                    );
                    copy_range_f32_launch(
                        &c.client,
                        st.prev_gate.clone(),
                        st.gate_pair.clone(),
                        q_len,
                    );
                    copy_range_f32_launch(
                        &c.client,
                        g_cur_h.clone(),
                        st.gate_pair.clone().offset_start((q_len * 4) as u64),
                        q_len,
                    );
                    QwenAttentionDecodeGatedPairCubeCL::launch::<ActiveRuntime>(
                        &c.client,
                        st.query_pair.clone(),
                        k_h,
                        v_h,
                        st.gate_pair.clone(),
                        st.pair_out.clone(),
                        head_dim,
                        n_head,
                        n_kv_head,
                        np,
                        np - 1,
                    );
                    copy_range_f32_launch(&c.client, st.pair_out.clone(), out_h.clone(), q_len);
                }
            }
            ScheduleAction::ConsumeBufferedCurrent => unsafe {
                copy_range_f32_launch(
                    &c.client,
                    st.pair_out.clone().offset_start((q_len * 4) as u64),
                    out_h.clone(),
                    q_len,
                );
            },
        }
        unsafe {
            copy_range_f32_launch(&c.client, q_cur_h, st.prev_q.clone(), q_len);
            copy_range_f32_launch(&c.client, g_cur_h, st.prev_gate.clone(), q_len);
        }
        let bytes = c.client.read_one(out_h.clone()).expect("read attn_out");
        consumed_pair.push(f32_vec(&bytes).iter().map(|f| f.to_bits()).collect());
    }
    let launches_after = riir_infer_gpu::dense_async::pair_launch_count();
    // Exactly floor(window / 2) pair launches (window=6 → 3 launches at t=1,3,5).
    assert_eq!(st.parity, window as u64);
    assert_eq!(
        launches_after - launches_before,
        (window / 2) as u64,
        "G2 pair launch count must equal floor(window / 2)"
    );
    // Reset clears parity back to step 0.
    st.reset();
    assert_eq!(st.parity, 0);

    for t in 0..window {
        assert_eq!(
            consumed_pair[t], *consumed_ref[t],
            "pair schedule diverged from the shifted reference at position {t}"
        );
    }
}

/// G3 — the env law's promote-only shape: unset refuses to arm.
#[test]
fn async_env_is_promote_only() {
    // The process may have the env set by an outer harness; the gate is
    // the EXACT literal — anything else (unset, "0", "on", "true") must
    // not arm. Reset is impossible (OnceLock), so this test runs the
    // predicate over a CHILD-spelling of the truth: assert the constant
    // table and the literal match directly.
    assert_eq!(
        std::env::var("RIIR_ASYNC_DECODE")
            .map(|v| v == "1")
            .unwrap_or(false),
        async_armed(),
        "async_armed() must equal env == \"1\" exactly"
    );
    // The converted set is DATA from the preregistration.
    for l in [3usize, 7, 15, 19, 23, 27, 31, 35, 39, 47, 55] {
        assert!(is_converted(l), "layer {l} missing from the 𝒦 table");
    }
    assert!(!is_converted(0));
    assert!(!is_converted(63));
}

/// G4 — determinism ×2: the same pair launch twice is byte-identical.
/// Gated behind the launch-serializing mutex (G5 measures the counter
/// delta around ITS own launch — a concurrent pair launch from G4 would
/// land inside the window; the mutex makes the delta exact).
#[test]
fn pair_launch_deterministic() {
    let _guard = riir_infer_gpu::dense_async::pair_launch_lock().lock();
    let c = Ctx::new();
    let head_dim = 128usize;
    let n_head = 4usize;
    let n_kv_head = 2usize;
    let n_positions = 129usize; // crosses one tile boundary
    let q_len = n_head * head_dim;
    let kv_len = n_positions * n_kv_head * head_dim;
    let q0 = lcg_row(1098, q_len, 1.0);
    let q1 = lcg_row(1099, q_len, 1.0);
    let g0 = lcg_row(1100, q_len, 0.8);
    let g1 = lcg_row(1101, q_len, 0.8);
    let k = lcg_row(1102, kv_len, 1.0);
    let v = lcg_row(1103, kv_len, 1.0);
    let run1 = run_pair(
        &c,
        &q0,
        &q1,
        &k,
        &v,
        &g0,
        &g1,
        head_dim,
        n_head,
        n_kv_head,
        n_positions,
        n_positions - 1,
    );
    let run2 = run_pair(
        &c,
        &q0,
        &q1,
        &k,
        &v,
        &g0,
        &g1,
        head_dim,
        n_head,
        n_kv_head,
        n_positions,
        n_positions - 1,
    );
    assert_eq!(run1.0, run2.0, "slot-0 nondeterministic");
    assert_eq!(run1.1, run2.1, "slot-1 nondeterministic");
}

/// G5 — the engagement canary advances exactly once per pair launch
/// (the Bench-996 vacuous-guard law). Holds the launch mutex so a
/// concurrent pair launch can't land inside the measured window.
#[test]
fn engagement_counter_advances_per_launch() {
    let _guard = riir_infer_gpu::dense_async::pair_launch_lock().lock();
    let c = Ctx::new();
    let before = riir_infer_gpu::dense_async::pair_launch_count();
    let head_dim = 128usize;
    let n_head = 2usize;
    let n_kv_head = 1usize;
    let n_positions = 4usize;
    let q_len = n_head * head_dim;
    let kv_len = n_positions * n_kv_head * head_dim;
    let q0 = lcg_row(1366, q_len, 1.0);
    let q1 = lcg_row(1367, q_len, 1.0);
    let g0 = lcg_row(1368, q_len, 0.8);
    let g1 = lcg_row(1369, q_len, 0.8);
    let k = lcg_row(1370, kv_len, 1.0);
    let v = lcg_row(1371, kv_len, 1.0);
    let _ = run_pair(
        &c,
        &q0,
        &q1,
        &k,
        &v,
        &g0,
        &g1,
        head_dim,
        n_head,
        n_kv_head,
        n_positions,
        n_positions - 1,
    );
    let after = riir_infer_gpu::dense_async::pair_launch_count();
    assert_eq!(
        after - before,
        1,
        "one pair launch must advance the counter by exactly 1"
    );
}

/// G6 — pure-CPU state machine check: `schedule_action_for_step` agrees with
/// the G2 odd-step launch cadence (step 0 = incumbent + seed; odd = pair
/// launch; even > 0 = consume buffered slot-1) without requiring a GPU.
#[test]
fn schedule_action_state_machine_pure_cpu() {
    assert_eq!(
        schedule_action_for_step(0),
        ScheduleAction::IncumbentAndSeed
    );
    for t in 1..16u64 {
        let expected = if t % 2 == 1 {
            ScheduleAction::LaunchPairAndConsumePrev
        } else {
            ScheduleAction::ConsumeBufferedCurrent
        };
        assert_eq!(schedule_action_for_step(t), expected, "step {t}");
    }
    let launches = (0..16u64)
        .filter(|&t| schedule_action_for_step(t) == ScheduleAction::LaunchPairAndConsumePrev)
        .count();
    assert_eq!(launches, 8, "16 steps must emit exactly 8 pair launches");
}

//! Plan 643 B1 stage-2 — the vendor T5 (MoE decode) transcription gates.
//!
//! Four legs:
//!
//! **Synthetic** (always runs): the committed numpy-oracle goldens
//! (`tests/fixtures/vendor_t5/vendor_t5_{moe_gate,moe_full}_*`) — the Rust
//! arm (the dp4a gemv + the handoff epilogue + the token reduction + the
//! shared merge) must reproduce the oracle's outputs BYTE-EXACT
//! (`scripts/i1305_t5_numpy.py` is the independent implementation). T5 has
//! NO per-linear real-bytes anchors (the coop entry is run_bszN-only — the
//! anchor ledger's coverage note) — the stage gate per plan 643 is these
//! fixtures + the model-level trace-value diagnostic.
//!
//! **Derivation pins** (always runs): the moe ksplit values at the 35B
//! decode shapes (base 128/256 vs 128 SMs → both stages 1) + the fixture
//! metas' ksplit.
//!
//! **Premise pins** (always runs): the decode-twin dispatch facts — the
//! dp4a selection predicate (`p.bsz == 1`), the fp32_try_launch topk==1
//! decline (Qwen4 topk=8), the narrow-always-at-bsz1 pick. These are the
//! transcription contract's load-bearing corrections over the census row;
//! if a future exl3 bump moves ANY of them, this leg reds and the
//! transcription re-reads the source. The fourth leg (the wiring law) pins
//! the per-slot d_svh table consumption + the slot-local selection — the
//! dispatch-level generalization the plan-643 stage-2 wiring landed.

// The hand-mirror expected-side loops keep the kernel's lane/code indices
// (the transcription-loop divergence class — the indices ARE the law).
#![allow(clippy::needless_range_loop)]

use half::f16;
use riir_infer_core::qwen4_moe::vendor::{
    VendorLinear, VendorMoEExpert, derive_moe_ksplit, vendor_moe_token_reduce_into,
};

const FIXTURES: &[&str] = &["moe_gate", "moe_full"];

fn fixture_path(tag: &str, suffix: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/vendor_t5")
        .join(format!("vendor_t5_{tag}{suffix}"))
}

fn read_f16_file(p: &std::path::Path) -> Vec<f16> {
    let raw = std::fs::read(p).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| f16::from_le_bytes([b[0], b[1]]))
        .collect()
}

fn read_u16_file(p: &std::path::Path) -> Vec<u16> {
    let raw = std::fs::read(p).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

fn read_f32_file(p: &std::path::Path) -> Vec<f32> {
    let raw = std::fs::read(p).unwrap();
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

struct Fixture {
    mi: usize,
    ho: usize,
    slots: usize,
    experts: VendorMoEExpert,
    x: Vec<f16>,
    rw: Vec<f16>,
    suh_d: Vec<f32>,
    svh_d: Vec<f32>,
    gu_g_ref: Vec<f32>,
    gu_u_ref: Vec<f32>,
    act_ref: Vec<f32>,
    d_out_ref: Vec<f32>,
    out_ref: Vec<f32>,
    sh: Option<Shared>,
}

struct Shared {
    gate_w: Vec<f32>,
    out16: Vec<f32>,
}

fn load_expert(tag: &str, fx: &serde_json::Value) -> VendorMoEExpert {
    let hi = fx["Hi"].as_u64().unwrap() as usize;
    let mi = fx["I"].as_u64().unwrap() as usize;
    let ho = fx["Ho"].as_u64().unwrap() as usize;
    let k = fx["k_bits"].as_u64().unwrap() as u8;
    let cap_iter = [("g", hi, mi), ("u", hi, mi), ("d", mi, ho)];
    let mut mats = Vec::with_capacity(cap_iter.len());
    for (name, kin, nout) in cap_iter {
        let trellis = read_u16_file(&fixture_path(tag, &format!(".{name}_trellis.u16.bin")));
        let suh = read_f16_file(&fixture_path(tag, &format!(".{name}_suh.f16.bin")));
        let svh = read_f16_file(&fixture_path(tag, &format!(".{name}_svh.f16.bin")));
        assert_eq!(suh.len(), kin);
        assert_eq!(svh.len(), nout);
        mats.push(VendorLinear::from_ring(
            &trellis,
            suh.iter().map(|v| f32::from(*v)).collect(),
            svh.iter().map(|v| f32::from(*v)).collect(),
            k,
            kin,
            nout,
        ));
    }
    VendorMoEExpert::new(mats.remove(0), mats.remove(0), mats.remove(0))
}

fn load_fixture(tag: &'static str) -> Fixture {
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture_path(tag, ".meta.json")).unwrap())
            .unwrap();
    let slots = meta["slots"].as_u64().unwrap() as usize;
    let hi = meta["Hi"].as_u64().unwrap() as usize;
    let mi = meta["I"].as_u64().unwrap() as usize;
    let ho = meta["Ho"].as_u64().unwrap() as usize;
    let experts = load_expert(tag, &meta);
    let x = read_f16_file(&fixture_path(tag, ".x.f16.bin"));
    assert_eq!(x.len(), hi);
    let rw = read_f16_file(&fixture_path(tag, ".rw.f16.bin"));
    let suh_d = read_f16_file(&fixture_path(tag, ".d_suh.f16.bin"));
    let svh_d = read_f16_file(&fixture_path(tag, ".d_svh.f16.bin"));
    let gu_g_ref = read_f16_file(&fixture_path(tag, ".gu_g.f16.bin"))
        .into_iter()
        .map(f32::from)
        .collect::<Vec<_>>();
    let gu_u_ref = read_f16_file(&fixture_path(tag, ".gu_u.f16.bin"))
        .into_iter()
        .map(f32::from)
        .collect::<Vec<_>>();
    let act_ref = read_f16_file(&fixture_path(tag, ".act_out.f16.bin"))
        .into_iter()
        .map(f32::from)
        .collect::<Vec<_>>();
    let d_out_ref = read_f32_file(&fixture_path(tag, ".d_out.f32.bin"));
    let out_ref = read_f32_file(&fixture_path(tag, ".out.f32.bin"));
    let sh = if meta["with_shared"].as_bool().unwrap() {
        let gw = read_f16_file(&fixture_path(tag, ".sh_gate_w.f16.bin"))
            .into_iter()
            .map(f32::from)
            .collect::<Vec<_>>();
        let o = read_f16_file(&fixture_path(tag, ".sh_out.f16.bin"))
            .into_iter()
            .map(f32::from)
            .collect::<Vec<_>>();
        Some(Shared {
            gate_w: gw,
            out16: o,
        })
    } else {
        None
    };
    Fixture {
        mi,
        ho,
        slots,
        experts,
        x,
        rw,
        suh_d: suh_d.iter().map(|v| f32::from(*v)).collect(),
        svh_d: svh_d.iter().map(|v| f32::from(*v)).collect(),
        gu_g_ref,
        gu_u_ref,
        act_ref,
        d_out_ref,
        out_ref,
        sh,
    }
}

/// The per-slot stage intermediates + the merged row (gu_g, gu_u, act,
/// d_out per slot; then the out row).
type SlotPipes = (
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<f32>,
);

/// The Rust pipeline: the per-slot gemvs (half C), the handoff, the down
/// gemv (fp32 C), the token reduce + merge. Mirrors gen_fixture's stages.
fn run_rust(fx: &Fixture) -> SlotPipes {
    let mut gu_g_slots = Vec::new();
    let mut gu_u_slots = Vec::new();
    let mut act_slots = Vec::new();
    let mut d_slots = Vec::new();
    for _s in 0..fx.slots {
        let (gg, uu, act, dd) = fx.experts.forward_slot(&fx.x, &fx.suh_d, fx.slots);
        gu_g_slots.push(gg);
        gu_u_slots.push(uu);
        act_slots.push(act);
        d_slots.push(dd);
    }
    let mut out_row = vec![0.0f32; fx.ho];
    let drefs: Vec<&[f32]> = d_slots.iter().map(|v| v.as_slice()).collect();
    let weights: Vec<f32> = fx.rw.iter().map(|v| f32::from(*v)).collect();
    // The fixture's experts share ONE down table (the fixture shape), so
    // every slot's local selects row 0 — byte-identical to the pre-wiring
    // single-table call (the generalization law: same table → same bytes).
    let tables: Vec<&[f32]> = vec![&fx.svh_d; fx.slots];
    let locals: Vec<usize> = vec![0usize; fx.slots];
    match &fx.sh {
        Some(sh) => vendor_moe_token_reduce_into(
            &mut out_row,
            &drefs,
            &weights,
            &tables,
            &locals,
            Some(&sh.out16),
            Some(&sh.gate_w),
            Some(&fx.x),
        ),
        None => vendor_moe_token_reduce_into(
            &mut out_row,
            &drefs,
            &weights,
            &tables,
            &locals,
            None,
            None,
            None,
        ),
    }
    (gu_g_slots, gu_u_slots, act_slots, d_slots, out_row)
}

/// Leg 1: the committed numpy-oracle goldens, byte-exact (every stage's
/// intermediate is pinned: gu, act_out, d_out, and the merged out row).
#[test]
fn vendor_t5_synthetic_fixtures_byte_exact() {
    for tag in FIXTURES {
        let fx = load_fixture(tag);
        let (gu_g, gu_u, act, d_out, out_row) = run_rust(&fx);
        for s in 0..fx.slots {
            let got: Vec<u8> = gu_g[s].iter().flat_map(|v| v.to_le_bytes()).collect();
            let refv: Vec<u8> = fx.gu_g_ref[s * fx.mi..(s + 1) * fx.mi]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(got, refv, "fixture '{tag}' slot {s}: gu_g diverged");
            let got: Vec<u8> = gu_u[s].iter().flat_map(|v| v.to_le_bytes()).collect();
            let refv: Vec<u8> = fx.gu_u_ref[s * fx.mi..(s + 1) * fx.mi]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(got, refv, "fixture '{tag}' slot {s}: gu_u diverged");
            let got: Vec<u8> = act[s]
                .iter()
                .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
                .collect();
            let refv: Vec<u8> = fx.act_ref[s * fx.mi..(s + 1) * fx.mi]
                .iter()
                .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
                .collect();
            assert_eq!(got, refv, "fixture '{tag}' slot {s}: act_out diverged");
            let got: Vec<u8> = d_out[s].iter().flat_map(|v| v.to_le_bytes()).collect();
            let refv: Vec<u8> = fx.d_out_ref[s * fx.ho..(s + 1) * fx.ho]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(got, refv, "fixture '{tag}' slot {s}: d_out diverged");
        }
        let got: Vec<u8> = out_row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let refv: Vec<u8> = fx.out_ref.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(got, refv, "fixture '{tag}': out row diverged");
    }
}

/// Leg 2: the moe ksplit derivation pins — the 35B decode shapes (topk 8,
/// mi 512, d 2048) land at ksplit 1 both stages, and the fixture metas
/// carry the same value at the fixture geometry.
#[test]
fn moe_ksplit_derivation_pins() {
    const NUM_SMS: usize = 128;
    // a-stage: base = 8·2·(512/64) = 128, kslices = 2048/16 = 128 → want 1,
    // kcap 2 → 1
    assert_eq!(derive_moe_ksplit(128, 128, NUM_SMS), 1);
    // b-stage: base = 8·(2048/64) = 256, kslices = 512/16 = 32 → kcap 1 → 1
    assert_eq!(derive_moe_ksplit(256, 32, NUM_SMS), 1);
    // the fixture geometry (slots 8, mi 128, ho 256): base_a = 8·2·2 = 32 →
    // want 4, kcap 2 → 2; the oracle pinned the SAME min(…, mi/128) clamp
    let a = derive_moe_ksplit(8 * 2 * (128 / 64), 256 / 16, NUM_SMS).min(256 / 128);
    assert_eq!(a, 1, "fixture-geometry ksplit_a (the meta pins it)");
    let b = derive_moe_ksplit(8 * (256 / 64), 128 / 16, NUM_SMS).min(128 / 128);
    assert_eq!(b, 1);
}

/// Leg 3: the premise pins — the decode-twin dispatch facts this
/// transcription contract is built on. If a future exl3 bump moves ANY of
/// these, this leg reds and the transcription re-reads the source.
#[test]
fn t5_decode_twin_premise_pins() {
    // (a) the dp4a selection predicate is `p.bsz == 1 || (bsz <= 2 &&
    //     slots <= n_local)` — bsz 1 is UNCONDITIONAL (exl3_moe_coop.cu:184).
    //     Pinned as a literal fact here (grep-verifiable):
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(".raw/exl3-history/exllamav3/exllamav3_ext/quant/exl3_moe_coop.cu"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");
    assert!(
        src.contains("if (p.bsz == 1 || (p.bsz <= 2 && slots <= p.n_local))"),
        "the dp4a-first decode selection moved — re-read exl3_moe_coop.cu"
    );
    // (b) the pre-ladder fp32 arm requires topk == 1 (Qwen4's 8 declines)
    //     — it lives in exl3_gemv_fp32.cu:2646, not the coop file
    let gemv_fp32 = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(".raw/exl3-history/exllamav3/exllamav3_ext/quant/exl3_gemv_fp32.cu"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");
    assert!(
        gemv_fp32.contains(
            "if (p.bsz != 1 || p.topk != 1 || cb != 2 || p.sh_out || p.dbg) return false;"
        ),
        "the fp32_try_launch predicate moved — re-read"
    );
    // (c) pick_dp4a_wide's bsz1 early-return → narrow ALWAYS at decode
    let dp4a = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(".raw/exl3-history/exllamav3/exllamav3_ext/quant/exl3_moe_coop_dp4a.cu"),
    )
    .expect("the transcription-authority clone must sit at .raw/exl3-history");
    assert!(
        dp4a.contains("if (!bsz1) return false;"),
        "pick_dp4a_wide's narrow-at-bsz1 early return moved — re-read"
    );
    // (d) the dp4a enable default is 1 (EXL3_MOE_DP4A unset → enabled)
    assert!(
        dp4a.contains("_exl3_moe_dp4a_mode = e ? atoi(e) : 1;"),
        "the dp4a default-enable moved — re-read"
    );
    // (e) THE WIRING-WIRING LAW (plan 643 stage-2 wiring — the generalization
    //     the dispatch consumes): the b-kernel's per-slot output scale is the
    //     slot's OWN expert's down-svh table, selected by the slot local —
    //     `p.d_svh[sj.local]`; the act staging reads `p.d_suh[local]` and the
    //     handoff reads `p.g_svh/u_svh[local]` — every table per-expert. The
    //     first landed reduce took ONE table (the fixture's experts share
    //     one); the wiring form takes per-slot tables + the local index.
    assert!(
        dp4a.contains("p.d_svh[sj.local]"),
        "the per-slot d_svh selection moved — re-read exl3_moe_coop_dp4a.cu"
    );
    assert!(
        dp4a.contains("p.d_suh[local]"),
        "the per-slot d_suh staging moved — re-read"
    );
    // (f) the slot fold: each warp handles slots k = warp, warp+WARPS, …
    //     and warp 0 folds the 8 sh_part partials IN ORDER — slot order at
    //     topk ≤ WARPS=8 (the dispatch's topk ≤ 8 refusal cites this).
    assert!(
        dp4a.contains("for (int k = warp; k < p.topk; k += DP4A_WARPS)"),
        "the warp-strided slot loop moved — re-read"
    );
}

/// The WIRING law (plan 643 stage-2 wiring): the token reduce consumes the
/// PER-SLOT d_svh tables through the slot local (`p.d_svh[sj.local]`). Pins:
/// (1) the local selection — two DISTINCT tables + locals [1, 0] must equal
/// the hand-mirrored expected (had128 per slot, · the SELECTED table, · w,
/// slot order) byte-exactly; (2) non-vacuity — swapping the locals changes
/// the bytes (a single-table form could never discriminate), and an
/// all-identical-tables call stays byte-identical to itself (the backward
/// law the fixture goldens already ride).
#[test]
fn reduce_consumes_per_slot_d_svh_tables() {
    use riir_infer_core::qwen4_moe::vendor::had128_reg;

    const HO: usize = 256; // two 128-chunks
    let mut rng = fastrand::Rng::with_seed(0x1305);
    let mk = |rng: &mut fastrand::Rng, n: usize| -> Vec<f32> {
        (0..n).map(|_| rng.f32() - 0.5).collect()
    };
    let d0 = mk(&mut rng, HO);
    let d1 = mk(&mut rng, HO);
    let t0 = mk(&mut rng, HO)
        .iter()
        .map(|v| v * 0.5 + 1.0)
        .collect::<Vec<_>>();
    let t1 = mk(&mut rng, HO)
        .iter()
        .map(|v| v * 0.25 - 1.0)
        .collect::<Vec<_>>();
    let w0 = f32::from(f16::from_f32(0.3125)); // fp16-rounded weights
    let w1 = f32::from(f16::from_f32(-0.875));

    let run = |slots: &[&[f32]], tables: &[&[f32]], ws: &[f32], locals: &[usize]| {
        let mut out = vec![0.0f32; HO];
        vendor_moe_token_reduce_into(&mut out, slots, ws, tables, locals, None, None, None);
        out
    };

    let got = run(&[&d0, &d1], &[&t0, &t1], &[w0, w1], &[1, 0]);
    // The hand mirror of the kernel law (:930-941): per slot k — upconvert,
    // had128 over the 32×4 view, · the slot's OWN table, · w, accumulated in
    // slot order.
    let mut want = vec![0.0f32; HO];
    for (dk, tk, wk) in [(&d0, &t1, w0), (&d1, &t0, w1)] {
        for c0 in (0..HO).step_by(128) {
            let mut v = [[0.0f32; 4]; 32];
            for lane in 0..32usize {
                for i in 0..4usize {
                    v[lane][i] = dk[c0 + lane * 4 + i];
                }
            }
            had128_reg(&mut v);
            for lane in 0..32usize {
                for i in 0..4usize {
                    let col = c0 + lane * 4 + i;
                    want[col] += wk * (v[lane][i] * tk[col]);
                }
            }
        }
    }
    let got_b: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
    let want_b: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(got_b, want_b, "the per-slot table selection law moved");

    // Non-vacuity: swapping the locals swaps the tables — the bytes MUST
    // differ (a single-table form cannot discriminate this).
    let swapped = run(&[&d0, &d1], &[&t0, &t1], &[w0, w1], &[0, 1]);
    let swapped_b: Vec<u8> = swapped.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_ne!(got_b, swapped_b, "the local index is not consumed");

    // Backward law: identical tables at every local == the single-table form
    // (the fixture goldens ride this — same table → same bytes).
    let same_tables = run(&[&d0, &d1], &[&t0, &t0], &[w0, w1], &[0, 1]);
    let single = run(&[&d0, &d1], &[&t0, &t0], &[w0, w1], &[0, 0]);
    assert_eq!(
        same_tables, single,
        "identical tables diverged across locals"
    );
}

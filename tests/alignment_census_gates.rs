//! The Issue-1268 alignment census gates: the fixture battery (the same
//! `run_all()` the `alignment-census --self-test` bin posture drives) plus
//! the TEST-LOCAL katgpt-spectral cross-check (the i1254 boundary note
//! verbatim: `katgpt-spectral` is not in this repo's PRODUCTION dep
//! allowlist — the census is test-local until its first passing cell, and
//! a production promotion adds the allowlist row + BOUNDARY.md edit in the
//! SAME commit as the dep; this dev-dep is that test-local posture).
#![cfg(feature = "alignment_census")]

use riir_infer_core::alignment_census::{procrustes_distance, CensusConfig, ModelStore};

#[test]
fn fixture_battery_passes() {
    let n = riir_infer_core::alignment_census_fixture::run_all().expect("fixture battery");
    assert!(
        n >= 9,
        "the fixture battery must run its full arm set (incl. the G9 per-level distinctness arm), ran {n}"
    );
    riir_infer_core::alignment_census_fixture::foreign_store_is_distinct()
        .expect("foreign store distinctness");
}

#[test]
fn alignment_instruments_agree_with_the_spectral_fit_kernel() {
    // The cross-model agreement gate: katgpt-spectral's orthogonal
    // Procrustes (the Bench-562 GOAT fit kernel — its RESIDUAL is the fit
    // view) and this census's token-space nuclear-norm distance (the
    // measurement view) must AGREE on the verdict class of a pair:
    //   aligned rotation  → residual ≈ 0 AND d_Proc ≈ 0
    //   independent batch → residual high AND d_Proc high
    //   degradation ladder → both strictly monotone in the same direction
    // Consume, never fork: the kernel is called as shipped.
    use katgpt_spectral::procrustes::{orthogonal_procrustes, ProcrustesConfig, ProcrustesScratch};

    const N: usize = 128;
    const D: usize = 16;
    let mut rng = riir_infer_core::alignment_census_fixture::SplitMix64(0x1268_0000_5E1F);

    // A fixed feature-space rotation R (a Givens chain, seeded).
    let mut rot = vec![0.0f32; D * D];
    for i in 0..D {
        rot[i * D + i] = 1.0;
    }
    for _ in 0..(2 * D) {
        let i = (rng.next_u64() as usize) % D;
        let j = (rng.next_u64() as usize) % D;
        if i == j {
            continue;
        }
        let angle = 0.1 * std::f64::consts::PI + 0.3 * std::f64::consts::PI * rng.unit().abs();
        let (c, s) = (angle.cos() as f32, angle.sin() as f32);
        for r in 0..D {
            let xi = rot[r * D + i];
            let xj = rot[r * D + j];
            rot[r * D + i] = c * xi - s * xj;
            rot[r * D + j] = s * xi + c * xj;
        }
    }

    // Anchor matrix A [N × D] (row-major), Gaussian.
    let mut a_states = vec![0.0f32; N * D];
    for x in &mut a_states {
        *x = rng.gaussian() as f32;
    }

    let cfg = CensusConfig::default();

    // Arm 1 — the aligned pair: B = A·Rᵀ. Both instruments must certify it.
    {
        let mut b_states = vec![0.0f32; N * D];
        for r in 0..N {
            for j in 0..D {
                let mut acc = 0.0f32;
                for t in 0..D {
                    acc += a_states[r * D + t] * rot[t * D + j];
                }
                b_states[r * D + j] = acc;
            }
        }
        let mut rotation = [0.0f32; D * D];
        let mut scratch = ProcrustesScratch::new(N, D);
        let report = orthogonal_procrustes(
            &a_states,
            &b_states,
            N,
            D,
            &mut rotation,
            &mut scratch,
            &ProcrustesConfig::default(),
        )
        .expect("fit kernel on an aligned pair");
        assert!(
            report.residual < 1e-3,
            "aligned pair: the fit kernel must certify (residual {})",
            report.residual
        );
        let d = procrustes_distance(&a_states, D, &b_states, D, N, cfg.k_max)
            .expect("census distance on an aligned pair");
        assert!(
            d < 1e-4,
            "aligned pair: the census distance must certify (d = {d})"
        );
    }

    // Arm 2 — the degradation ladder: B_ε = A·Rᵀ + ε·noise climbs strictly
    // in BOTH instruments' readings, in the same direction.
    let ladder_eps = [0.05f32, 0.25, 0.5];
    let rms: f32 = {
        let acc: f64 = a_states.iter().map(|&x| (x as f64) * (x as f64)).sum();
        (acc / a_states.len() as f64).sqrt() as f32
    };
    let mut residual_ladder = Vec::with_capacity(ladder_eps.len());
    let mut dist_ladder = Vec::with_capacity(ladder_eps.len());
    for &eps in &ladder_eps {
        let mut b_states = vec![0.0f32; N * D];
        for r in 0..N {
            for j in 0..D {
                let mut acc = 0.0f32;
                for t in 0..D {
                    acc += a_states[r * D + t] * rot[t * D + j];
                }
                b_states[r * D + j] = acc + (eps * rms) * (rng.gaussian() as f32);
            }
        }
        let mut rotation = [0.0f32; D * D];
        let mut scratch = ProcrustesScratch::new(N, D);
        let report = orthogonal_procrustes(
            &a_states,
            &b_states,
            N,
            D,
            &mut rotation,
            &mut scratch,
            &ProcrustesConfig::default(),
        )
        .expect("fit kernel on a degraded pair");
        let d = procrustes_distance(&a_states, D, &b_states, D, N, cfg.k_max)
            .expect("census distance on a degraded pair");
        residual_ladder.push(report.residual);
        dist_ladder.push(d as f32);
    }
    for w in residual_ladder.windows(2) {
        assert!(w[1] > w[0], "fit residual must climb strictly ({w:?})");
    }
    for w in dist_ladder.windows(2) {
        assert!(w[1] > w[0], "census distance must climb strictly ({w:?})");
    }

    // Arm 3 — the independent pair: a fresh Gaussian batch. Both
    // instruments must reject it as unaligned.
    {
        let mut b_states = vec![0.0f32; N * D];
        for x in &mut b_states {
            *x = rng.gaussian() as f32;
        }
        let mut rotation = [0.0f32; D * D];
        let mut scratch = ProcrustesScratch::new(N, D);
        let report = orthogonal_procrustes(
            &a_states,
            &b_states,
            N,
            D,
            &mut rotation,
            &mut scratch,
            &ProcrustesConfig::default(),
        )
        .expect("fit kernel on an independent pair");
        let d = procrustes_distance(&a_states, D, &b_states, D, N, cfg.k_max)
            .expect("census distance on an independent pair");
        assert!(
            report.residual > 0.5,
            "independent pair: the fit residual must be high ({})",
            report.residual
        );
        assert!(
            d > 0.5,
            "independent pair: the census distance must be high ({d})"
        );
    }
}

#[test]
fn store_width_invariance_is_exercised_at_fixture_scale() {
    // The G5 fixture arm pairs widths 64 vs 48; pin that pairing directly
    // here so a future fixture refactor cannot silently make both widths
    // equal (the width-invariance law is the design decision of record).
    let a: ModelStore = riir_infer_core::alignment_census_fixture::synth_store(
        0x1268_0000_0000_0001,
        riir_infer_core::alignment_census_fixture::FIX_EMBD_A,
        &"aa".repeat(32),
    );
    let b: ModelStore = riir_infer_core::alignment_census_fixture::synth_store(
        0x1268_0000_0000_00F0,
        riir_infer_core::alignment_census_fixture::FIX_EMBD_B,
        &"cc".repeat(32),
    );
    assert_ne!(
        a.n_embd, b.n_embd,
        "the fixture foreign pair must be cross-width"
    );
    let art = riir_infer_core::alignment_census::run_census(
        &a,
        &b,
        &CensusConfig {
            k_max: 16,
            matched_depths: 4,
            kl_temperature: 1.0,
        },
        &"00".repeat(32),
    )
    .expect("cross-width census");
    assert!(art.embd_a != art.embd_b, "payload must carry both widths");
}

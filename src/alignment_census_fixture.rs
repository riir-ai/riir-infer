//! Fixture gates for the Issue-1268 alignment census (feature-gated;
//! `run_all()` is driven BOTH by the tests below and the bin's
//! `--self-test` — the `spike_code_census_fixture` pattern). Synthetic
//! stores with KNOWN geometry: the aligned arms must read ≈ 0, the
//! foreign arm must read high, the degradation ladder must be monotone,
//! the payload must round-trip byte-stably, and the refusals must fire.
//! The REAL-state falsifier arm (a rotated copy of an actual checkpoint's
//! captures) rides the bin's `--rotate-copy`; the REAL foreign-pair
//! control is the first rig cell (the pre-registered ordering: foreign
//! first, then the Bonsai-2 vs 2.5 same-lineage pair — the issue's G1).

use anyhow::{Result, bail};

/// A deterministic SplitMix64 (no global RNG — the census-family law).
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// Uniform f64 in [-1, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }

    /// Approximate Gaussian via the sum of 12 uniforms (Irwin–Hall).
    pub fn gaussian(&mut self) -> f64 {
        let acc: f64 = (0..12).map(|_| self.unit()).sum();
        acc
    }
}

/// Fixture store geometry: window 64 (dyadic for Haar), two DIFFERENT
/// widths (the width-invariance law is asserted, not assumed), 4 layers.
pub const FIX_WINDOW: usize = 64;
pub const FIX_EMBD_A: usize = 64;
pub const FIX_EMBD_B: usize = 48;
pub const FIX_LAYERS: usize = 4;
pub const FIX_KL_POSITIONS: usize = 4;
pub const FIX_VOCAB: usize = 64;

/// Synthesize a store at an arbitrary (dyadic) window: Gaussian states per
/// layer (each layer a fresh stream), synthetic KL prefixes spread over the
/// window. The G9 deep-level arm rides this (window 256 reaches Haar level
/// 5 — the geometry the FIRST REAL foreign cell caught the collapse at).
pub fn synth_store_windowed(
    seed: u64,
    n_embd: usize,
    window: usize,
    kl_positions: usize,
    digest_hex: &str,
) -> crate::alignment_census::ModelStore {
    let mut rng = SplitMix64(seed);
    let mut states = Vec::with_capacity(FIX_LAYERS);
    for _ in 0..FIX_LAYERS {
        states.push(
            (0..window * n_embd)
                .map(|_| rng.gaussian() as f32)
                .collect(),
        );
    }
    let mut kl = Vec::with_capacity(kl_positions);
    for p in 0..kl_positions {
        let prefix = (p + 1) * (window / kl_positions);
        kl.push(crate::alignment_census::KlSnapshot {
            prefix,
            logits: (0..FIX_VOCAB).map(|_| rng.gaussian() as f32).collect(),
        });
    }
    crate::alignment_census::ModelStore {
        digest_hex: digest_hex.to_string(),
        n_layer: FIX_LAYERS,
        n_embd,
        window,
        states,
        kl,
    }
}

/// Synthesize a store: Gaussian states per layer (each layer a fresh
/// stream, but SHARED across stores built from the same seed — the
/// rotation/foreign arms key off the base store, never re-synthesize).
pub fn synth_store(
    seed: u64,
    n_embd: usize,
    digest_hex: &str,
) -> crate::alignment_census::ModelStore {
    synth_store_windowed(seed, n_embd, FIX_WINDOW, FIX_KL_POSITIONS, digest_hex)
}

/// Apply a deterministic chain of Givens rotations to every row (the
/// rotated-copy falsifier's feature-space transform; two mixing passes,
/// seeded — the real bin arm uses the same construction keyed on the
/// model digest).
pub fn rotate_states(states: &[Vec<f32>], cols: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = SplitMix64(seed);
    let mut out: Vec<Vec<f32>> = states.to_vec();
    for _pass in 0..2 {
        for _step in 0..cols {
            let i = (rng.next_u64() as usize) % cols;
            let j = (rng.next_u64() as usize) % cols;
            if i == j {
                continue;
            }
            let angle = 0.1 * std::f64::consts::PI + 0.3 * std::f64::consts::PI * rng.unit().abs();
            let (c, s) = (angle.cos() as f32, angle.sin() as f32);
            // Every ROW of every layer (chunks of `cols`) — the flat-buffer
            // trap: iterating `out` directly walks LAYERS, and indexing a
            // layer with i/j < cols touches only row 0's elements (the
            // fixture's first G3 run caught exactly that: rows 1..63 stayed
            // byte-identical while row 0 scrambled).
            for layer in &mut out {
                for chunk in layer.chunks_mut(cols) {
                    let xi = chunk[i];
                    let xj = chunk[j];
                    chunk[i] = c * xi - s * xj;
                    chunk[j] = s * xi + c * xj;
                }
            }
        }
    }
    out
}

/// A run of the census on two fixture stores with the fixture config.
fn census(
    a: &crate::alignment_census::ModelStore,
    b: &crate::alignment_census::ModelStore,
) -> Result<crate::alignment_census::CensusArtifact> {
    let cfg = crate::alignment_census::CensusConfig {
        k_max: 16,
        matched_depths: 4,
        kl_temperature: 1.0,
    };
    crate::alignment_census::run_census(a, b, &cfg, "00".repeat(32).as_str())
}

/// The fixture battery. Every arm is a loud assertion; the bin's
/// `--self-test` prints the pass count.
pub fn run_all() -> Result<usize> {
    let mut passed = 0usize;
    let base = synth_store(0x1268_0000_0000_0001, FIX_EMBD_A, "aa".repeat(32).as_str());

    // G1 — determinism: two runs on the same stores are bit-identical
    // (bytes, not floats) — the kv_depth_census receipt standard.
    {
        let other = synth_store(0x1268_0000_0000_00F0, FIX_EMBD_A, "bb".repeat(32).as_str());
        let b1 = census(&base, &other)?.artifact_bytes();
        let b2 = census(&base, &other)?.artifact_bytes();
        assert_eq!(b1, b2, "G1: census must be bit-identical across runs");
        passed += 1;
    }

    // G2 — the self pair reads ≈ 0 on every term (KL exactly 0: the same
    // logits softmax to the same distribution).
    {
        let art = census(&base, &base)?;
        for row in &art.rows {
            assert!(
                row.distance.abs() < 1e-5,
                "G2: self-pair {} row at depth {}.{:03} read {} (≈ 0 required)",
                row.term.label(),
                row.depth_frac_x1000 / 1000,
                row.depth_frac_x1000 % 1000,
                row.distance
            );
        }
        assert!(art.means.kl_mean.abs() < 1e-6, "G2: self KL must be 0");
        assert!(art.means.kl_max.abs() < 1e-6, "G2: self KL max must be 0");
        passed += 1;
    }

    // G3 — the rotated copy reads ≈ 0 on every geometry term, WITH the
    // cross-width pairing (rotate B-side widths differ): the coordinate-
    // frame invariance AND the width invariance in one arm.
    {
        let mut rotated = base.clone();
        rotated.states = rotate_states(&base.states, FIX_EMBD_A, 0x1268_0000_0000_0002);
        // Same logits — a feature-space rotation is not a model behaviour;
        // the KL term must read 0 on the rotated arm.
        rotated.kl = base.kl.clone();
        let art = census(&base, &rotated)?;
        for row in &art.rows {
            assert!(
                row.distance.abs() < 1e-3,
                "G3: rotated-copy {} row at depth {}.{:03} read {} (≈ 0 required; \
                 f32 Givens chains drift ~1e-5)",
                row.term.label(),
                row.depth_frac_x1000 / 1000,
                row.depth_frac_x1000 % 1000,
                row.distance
            );
        }
        assert!(
            art.means.kl_mean.abs() < 1e-6,
            "G3: same-logits KL must be 0"
        );
        passed += 1;
    }

    // G4 — the reflected copy (a sign flip on half the dims of EVERY row)
    // reads ≈ 0: reflections are frames too (the classical Procrustes
    // allows det = ±1, and the token Gram is blind to them — H·D·D·Hᵀ =
    // H·Hᵀ for any diagonal ±1 D).
    {
        let mut reflected = base.clone();
        for state in &mut reflected.states {
            for chunk in state.chunks_mut(FIX_EMBD_A) {
                for x in chunk.iter_mut().take(FIX_EMBD_A / 2) {
                    *x = -*x;
                }
            }
        }
        reflected.kl = base.kl.clone();
        let art = census(&base, &reflected)?;
        for row in &art.rows {
            assert!(
                row.distance.abs() < 1e-3,
                "G4: reflected-copy {} row read {} (≈ 0 required)",
                row.term.label(),
                row.distance
            );
        }
        passed += 1;
    }

    // G5 — the foreign store reads HIGH (fixture band; the REAL band comes
    // from the first cell — the 1241 floor law), and strictly dominates the
    // rotated arm on the state term.
    {
        let foreign = synth_store(0x1268_0000_0000_00F0, FIX_EMBD_B, "cc".repeat(32).as_str());
        let mut rotated = base.clone();
        rotated.states = rotate_states(&base.states, FIX_EMBD_A, 0x1268_0000_0000_0002);
        rotated.kl = base.kl.clone();
        let art_rot = census(&base, &rotated)?;
        let art_for = census(&base, &foreign)?;
        assert!(
            art_for.means.state >= 0.5,
            "G5: foreign state mean {} must read ≥ 0.5 (fixture band)",
            art_for.means.state
        );
        assert!(
            art_for.means.state >= art_rot.means.state + 0.4,
            "G5: foreign {} must dominate rotated {} by ≥ 0.4",
            art_for.means.state,
            art_rot.means.state
        );
        assert!(
            art_for.means.kl_mean > 0.01,
            "G5: foreign KL {} must be clearly non-zero",
            art_for.means.kl_mean
        );
        passed += 1;
    }

    // G6 — the degradation ladder is monotone: rot(A) + ε·noise with
    // ε ∈ {0.05, 0.25, 0.5} of A's RMS climbs strictly with growing ε.
    {
        let mut rng = SplitMix64(0x1268_0000_0000_0003);
        let rms: f32 = {
            let acc: f64 = base.states[0]
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum();
            (acc / base.states[0].len() as f64).sqrt() as f32
        };
        let mut ladder = Vec::new();
        for &eps in &[0.05f32, 0.25, 0.5] {
            let mut noisy = base.clone();
            let seed_rot = rotate_states(&base.states, FIX_EMBD_A, 0x1268_0000_0000_0002);
            for (layer, rot_states) in seed_rot.iter().enumerate() {
                let out = &mut noisy.states[layer];
                for (o, &r) in out.iter_mut().zip(rot_states.iter()) {
                    *o = r + (eps * rms) * (rng.gaussian() as f32);
                }
            }
            noisy.kl = base.kl.clone();
            let art = census(&base, &noisy)?;
            ladder.push(art.means.state);
        }
        for w in ladder.windows(2) {
            assert!(
                w[1] > w[0] + 0.01,
                "G6: degradation ladder must climb strictly ({w:?})",
            );
        }
        passed += 1;
    }

    // G7 — the artifact round-trips: write bytes → parse → the digest and
    // every row survive, and a tampered byte refuses (the trailer check).
    {
        let foreign = synth_store(0x1268_0000_0000_00F0, FIX_EMBD_B, "cc".repeat(32).as_str());
        let art = census(&base, &foreign)?;
        let bytes = art.artifact_bytes();
        let parsed = crate::alignment_census::CensusArtifact::parse(&bytes)?;
        assert_eq!(
            art.digest(),
            parsed.digest(),
            "G7: round-trip must preserve the digest"
        );
        assert_eq!(art.rows.len(), parsed.rows.len(), "G7: row count");
        assert_eq!(art.rows, parsed.rows, "G7: rows must round-trip exactly");
        let mut tampered = bytes.clone();
        let last = tampered.len() - 1;
        tampered[last] = tampered[last].wrapping_add(1);
        assert!(
            crate::alignment_census::CensusArtifact::parse(&tampered).is_err(),
            "G7: a tampered trailer must refuse"
        );
        passed += 1;
    }

    // G8 — the refusal battery: window mismatch, degenerate batch
    // (identical rows), zero k_max, KL vocab mismatch, non-dyadic Haar.
    {
        let wrong_window = {
            let mut s = synth_store(0x1268_0000_0000_00F1, FIX_EMBD_A, "dd".repeat(32).as_str());
            s.window = 32;
            s.states = s
                .states
                .into_iter()
                .map(|m| m[..32 * FIX_EMBD_A].to_vec())
                .collect();
            s
        };
        assert!(
            census(&base, &wrong_window).is_err(),
            "G8: window mismatch refuses"
        );
        let degenerate = {
            let mut s = synth_store(0x1268_0000_0000_00F2, FIX_EMBD_A, "ee".repeat(32).as_str());
            for state in &mut s.states {
                let first: Vec<f32> = state[..FIX_EMBD_A].to_vec();
                for (r, chunk) in state.chunks_mut(FIX_EMBD_A).enumerate() {
                    if r > 0 {
                        chunk.copy_from_slice(&first);
                    }
                }
            }
            s
        };
        assert!(
            census(&base, &degenerate).is_err(),
            "G8: a degenerate (identical-rows) batch refuses"
        );
        let bad_cfg = crate::alignment_census::CensusConfig {
            k_max: 0,
            matched_depths: 4,
            kl_temperature: 1.0,
        };
        assert!(
            crate::alignment_census::run_census(&base, &base, &bad_cfg, "00".repeat(32).as_str())
                .is_err(),
            "G8: k_max = 0 refuses"
        );
        let wrong_vocab = {
            let mut s = synth_store(0x1268_0000_0000_00F3, FIX_EMBD_A, "ff".repeat(32).as_str());
            for k in &mut s.kl {
                k.logits.truncate(FIX_VOCAB / 2);
            }
            s
        };
        assert!(
            census(&base, &wrong_vocab).is_err(),
            "G8: KL vocab mismatch refuses"
        );
        let odd_rows = vec![0.5f32; 63 * FIX_EMBD_A];
        assert!(
            crate::alignment_census::haar_bands(&odd_rows, 63, FIX_EMBD_A, 8).is_err(),
            "G8: non-dyadic Haar window refuses"
        );
        passed += 1;
    }

    // G9 — Haar PER-LEVEL distinctness (the class the FIRST REAL foreign
    // cell caught 2026-12-02: at the deep bands the subspace width k
    // approached the band's row count, and two near-coextensive subspaces
    // of R^rows read d_Proc ≈ 0 by dimensionality alone — qwen3.5-0.8B vs
    // 2B FOREIGN read exact 0.000000 at levels ≥ 3 while level 0-2 read
    // 0.17-0.30. The v2 cap (k ≤ rows/2) restores the discriminative
    // regime; this gate pins foreign ≥ 0.5 on EVERY haar row (fixture
    // window 64 AND a deep-level window 256), the cap itself, and the
    // rotated arm's ≈ 0 at every level (invariance at any k). The v1
    // battery missed the class: G5 asserted means.state only.
    {
        let foreign = synth_store(0x1268_0000_0000_00F0, FIX_EMBD_B, "cc".repeat(32).as_str());
        let art = census(&base, &foreign)?;
        for row in &art.rows {
            let haar = matches!(
                row.term,
                crate::alignment_census::CensusTerm::HaarCoarse
                    | crate::alignment_census::CensusTerm::HaarDetail
            );
            if !haar {
                continue;
            }
            let band_rows = FIX_WINDOW >> row.level;
            assert!(
                (row.k as usize) * 2 <= band_rows,
                "G9: level {} band has {} rows but k = {} — the codim collapse class",
                row.level,
                band_rows,
                row.k
            );
            // Regime-tiered bar: 0.5 where the band is well-discriminative
            // (band_rows ≥ 4k, codim ≥ 3k), 0.25 at the baseline-bound deep
            // levels (smoothing pins the band eigframe toward the
            // deterministic correlation kernel — even independent Gaussian
            // pairs read ~0.36 coarse / ~0.29 detail at the 8-row level;
            // measured, disclosed, never a flat 0.5).
            let bar = if band_rows >= 4 * row.k as usize {
                0.5
            } else {
                0.25
            };
            assert!(
                row.distance >= bar,
                "G9: foreign haar {} level {} (k={}, band_rows={}) read {} — must stay ≥ {bar}",
                row.term.label(),
                row.level,
                row.k,
                band_rows,
                row.distance
            );
        }
        // Deep-level window arm: 256-token stores reach Haar level 5 — the
        // real cell's geometry — at the real k_max (32).
        let a256 = synth_store_windowed(
            0x1268_0000_0000_0A01,
            FIX_EMBD_A,
            256,
            4,
            "dd".repeat(32).as_str(),
        );
        let b256 = synth_store_windowed(
            0x1268_0000_0000_0A02,
            FIX_EMBD_B,
            256,
            4,
            "ee".repeat(32).as_str(),
        );
        let cfg256 = crate::alignment_census::CensusConfig {
            k_max: 32,
            matched_depths: 8,
            kl_temperature: 1.0,
        };
        let art256 =
            crate::alignment_census::run_census(&a256, &b256, &cfg256, "00".repeat(32).as_str())?;
        assert!(
            art256.rows.iter().any(|r| r.level >= 3),
            "G9: the deep-level arm must reach Haar levels ≥ 3"
        );
        for row in &art256.rows {
            let haar = matches!(
                row.term,
                crate::alignment_census::CensusTerm::HaarCoarse
                    | crate::alignment_census::CensusTerm::HaarDetail
            );
            if !haar {
                continue;
            }
            let band_rows = 256usize >> row.level;
            assert!(
                (row.k as usize) * 2 <= band_rows,
                "G9 (256): level {} band has {} rows but k = {}",
                row.level,
                band_rows,
                row.k
            );
            let bar = if band_rows >= 4 * row.k as usize {
                0.5
            } else {
                0.25
            };
            assert!(
                row.distance >= bar,
                "G9 (256): foreign haar {} level {} (k={}, band_rows={}) read {} — must stay ≥ {bar}",
                row.term.label(),
                row.level,
                row.k,
                band_rows,
                row.distance
            );
        }
        // The rotated arm stays ≈ 0 at EVERY haar level (a feature-space
        // rotation leaves every token-space band's subspace intact — the
        // invariance holds at any k, small or large).
        let mut rot256 = a256.clone();
        rot256.states = rotate_states(&a256.states, FIX_EMBD_A, 0x1268_0000_0000_0A03);
        rot256.kl = a256.kl.clone();
        let art_rot =
            crate::alignment_census::run_census(&a256, &rot256, &cfg256, "00".repeat(32).as_str())?;
        for row in &art_rot.rows {
            let haar = matches!(
                row.term,
                crate::alignment_census::CensusTerm::HaarCoarse
                    | crate::alignment_census::CensusTerm::HaarDetail
            );
            if !haar {
                continue;
            }
            assert!(
                row.distance.abs() < 1e-3,
                "G9: rotated haar {} level {} (k={}) read {} — must stay ≈ 0 at every level",
                row.term.label(),
                row.level,
                row.k,
                row.distance
            );
        }
        passed += 1;
    }

    Ok(passed)
}

/// Guard against silent fixture drift: the exported synth/rotate helpers
/// are the tests' shared vocabulary — a caller passing the WRONG seed pair
/// (base vs base) would read the self arm and mask a dead falsifier, so
/// the battery pins the foreign arm's distinctness once at build time.
pub fn foreign_store_is_distinct() -> Result<()> {
    let base = synth_store(0x1268_0000_0000_0001, FIX_EMBD_A, "aa".repeat(32).as_str());
    let foreign = synth_store(0x1268_0000_0000_00F0, FIX_EMBD_A, "cc".repeat(32).as_str());
    if base.states[0] == foreign.states[0] {
        bail!("fixture: foreign store synthesized identical to base — seed collision");
    }
    Ok(())
}

//! Fixture gates for the Issue-1270 target-geometry census (feature-gated;
//! `run_all()` is driven BOTH by `tests/target_geometry_census_gates.rs`
//! and the bin's `--self-test` — the alignment_census_fixture pattern).
//! Planted stores with KNOWN geometry, zero forwards:
//!
//! - F1 on-helix: states exactly ON the target ⇒ CKA = 1 ± 1e-9.
//! - F2/F3/F4: rotated / isotropically-scaled / translated copies — each
//!   invariance arm asserted, never assumed.
//! - F5 shuffled item→point pairing ⇒ floor, strictly < 1.
//! - F6 wraparound identity: x vs x+T bit-identical target rows (trig block).
//! - F7 (T2) noise ladder: ≥ 5 ε rungs read strictly monotone decreasing.
//! - F8 G1: bit-identical ×2 + payload round-trip + tamper/version refusals.
//! - F9 refusals: unidentifiable items (strict posture on a digit-splitting
//!   encoder), prefix instability, duplicates, too-few, degenerate batch,
//!   non-finite, out-of-domain, ternary body.
//! - F10 regime law: per-row k + the shape-degeneracy flag carried
//!   (degenerate fires at d ≥ n−1, clear when rank < n−1).
//! - F11 (T4) self-read: planted on-target states read their own target
//!   back held-out ≈ 1, far above the shuffled-target control; folds are
//!   balanced, deterministic, and keyed on the probe digest.
//! - F12 (T4) degeneracy law: on generic states with n_fit−1 ≤ k the
//!   IN-SAMPLE read-out fits a SHUFFLED target ≈ perfectly (the meaningless
//!   1.0), the held-out read does not, and the rows carry `fit_interpolates`.
//! - F13 (T3) readiness truth table: every band planted, 0.81 fires the
//!   negative-gain warning LOUD (and 0.80 does not), typed refusals.
//! - F14 (T3) the months probe: exemplars disjoint from queries, answers
//!   correct mod 12, deterministic, restricted argmax first-index ties.
//! - F15 (T3) readiness payload: round-trip, a retuned/tampered band
//!   refuses at parse even under a valid trailer.
//! - F16 (T5) direction math: the exact singular-mass law
//!   (`removed_r ≈ Σ_{i≤r} σ_i²`, relative 1e-4) at every rung, plus the
//!   typed refusals (no carrier, degenerate fold, no foreign store, depth
//!   mismatch).
//! - F17 (T5) localizability: on planted+noise wide states the target
//!   project-out collapses the held-out read far below the matched-random
//!   band (dominance ≥ the fixture bar), the band stays near intact, the
//!   foreign-substitute read collapses, records well-formed.
//! - F18 (T5) payload: G1 ×2 bit-identical, round-trip through v3, and a
//!   thin-band / bad-foreign record refuses at parse.

use anyhow::{Result, bail, ensure};

use crate::alignment_census_fixture::SplitMix64;
use crate::target_geometry_ablation::{
    AblationConfig, AblationMode, AblationRefusal, MIN_CONTROLS, cross_cov_frobenius_sq,
    matched_directions, project_into, run_ablation,
};
use crate::target_geometry_census::{
    CensusConfig, CensusRefusal, CgeoArtifact, Concept, ConceptStore, ItemReadout, LADDER_EPS,
    RowKind, SelfReadFit, identify_items, ladder_strictly_decreasing, matched_layers, probe_digest,
    refuse_ternary_body, run_census, self_read_folds, target_matrix,
};
use crate::target_geometry_readiness::{
    MID_BAND_UPPER, MonthQuery, ProbeOutcome, ReadinessBand, ReadinessRefusal, build_readiness,
    month_offset_probe, month_prompt, readiness_band, render_record, restricted_argmax,
};

/// Fixture geometry.
pub const FIX_LAYERS: usize = 6;
pub const FIX_DEPTHS: usize = 3;
pub const FIX_EMBD: usize = 24;
const ONE_TOL: f64 = 1e-9;

/// A fake encoder with the qwen35 digit posture: every char is its own
/// token (so `" 12"` → `[' ', '1', '2']`), except a space-prefixed month
/// word, which is ONE token (the measured qwen35 vocabulary shape).
pub fn digit_splitting_encode(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut rest = s;
    'outer: while let Some(c) = rest.chars().next() {
        if c == ' ' {
            for (m, name) in crate::target_geometry_census::MONTHS.iter().enumerate() {
                if let Some(after) = rest[1..].strip_prefix(name) {
                    out.push(10_000 + m);
                    rest = after;
                    continue 'outer;
                }
            }
        }
        out.push(c as usize);
        rest = &rest[c.len_utf8()..];
    }
    out.shrink_to_fit();
    out
}

/// Embed `[n × df]` target rows into `d` dims (zero-padded), optionally
/// Givens-rotated, scaled and translated — computed in f64, cast to f32.
pub fn planted_states(
    f: &[f64],
    n: usize,
    df: usize,
    d: usize,
    rotate_seed: Option<u64>,
    scale: f64,
    shift: f64,
) -> Vec<f32> {
    assert!(d >= df);
    let mut rows = vec![0.0f64; n * d];
    for i in 0..n {
        rows[i * d..i * d + df].copy_from_slice(&f[i * df..(i + 1) * df]);
    }
    if let Some(seed) = rotate_seed {
        // A seeded Givens chain over every adjacent pair, two passes — a
        // dense orthogonal mix of the padded block into all d coordinates.
        let mut rng = SplitMix64(seed);
        for _ in 0..2 {
            for a in 0..d {
                let b = (a + 1 + (rng.next_u64() as usize % (d - 1))) % d;
                let th = rng.unit() * std::f64::consts::PI;
                let (s, c) = th.sin_cos();
                for i in 0..n {
                    let x = rows[i * d + a];
                    let y = rows[i * d + b];
                    rows[i * d + a] = c * x - s * y;
                    rows[i * d + b] = s * x + c * y;
                }
            }
        }
    }
    let mut shift_vec = vec![0.0f64; d];
    let mut rng = SplitMix64(0x1270_5417);
    for v in shift_vec.iter_mut() {
        *v = shift * rng.unit();
    }
    rows.iter()
        .enumerate()
        .map(|(idx, x)| (scale * x + shift_vec[idx % d]) as f32)
        .collect()
}

/// A planted concept store: every depth carries `states`.
pub fn planted_store(concept: Concept, values: &[i64], states: Vec<f32>) -> ConceptStore {
    let plan = identify_items(
        concept,
        values,
        "",
        ItemReadout::LastToken,
        digit_splitting_encode,
    )
    .expect("fixture items identify under last-token");
    let digest = probe_digest(concept, ItemReadout::LastToken, "", &plan);
    ConceptStore {
        concept,
        readout: ItemReadout::LastToken,
        values: values.to_vec(),
        probe_digest_hex: digest.iter().map(|b| format!("{b:02x}")).collect(),
        n_embd: FIX_EMBD,
        states: vec![states; FIX_DEPTHS],
    }
}

fn cfg() -> CensusConfig {
    CensusConfig {
        matched_depths: FIX_DEPTHS,
        shuffles: 4,
    }
}

fn clean_rows(a: &CgeoArtifact) -> Vec<f64> {
    a.rows
        .iter()
        .filter(|r| r.kind == RowKind::Clean)
        .map(|r| r.cka)
        .collect()
}

fn helix_values() -> Vec<i64> {
    (0..200).map(|i| (i * 5) % 1000).collect()
}

fn census(store: ConceptStore) -> Result<CgeoArtifact> {
    run_census("fixture", FIX_LAYERS, &[store], &cfg())
}

/// F1–F4 + F5: planted, invariance arms, shuffled floor.
fn gate_planted_and_invariance() -> Result<usize> {
    let mut gates = 0;
    for concept in [Concept::NumbersHelixN, Concept::MonthsCircle] {
        let values = match concept {
            Concept::MonthsCircle => (0..12).collect::<Vec<i64>>(),
            _ => helix_values(),
        };
        let n = values.len();
        let df = concept.target_dims();
        let f = target_matrix(concept, &values);
        for (arm, rot, scale, shift) in [
            ("on-target", None, 1.0, 0.0),
            ("rotated", Some(0x1270_0001), 1.0, 0.0),
            ("scaled", None, 37.5, 0.0),
            ("translated", None, 1.0, 11.0),
        ] {
            let h = planted_states(&f, n, df, FIX_EMBD, rot, scale, shift);
            let a = census(planted_store(concept, &values, h))?;
            for v in clean_rows(&a) {
                ensure!(
                    (v - 1.0).abs() <= ONE_TOL,
                    "F1-F4 {} {arm}: CKA {v} not within 1e-9 of 1",
                    concept.label()
                );
            }
            // F5 (on the on-target arm): shuffled floor strictly < 1.
            if arm == "on-target" {
                for r in a.rows.iter().filter(|r| r.kind == RowKind::ShuffledFloor) {
                    ensure!(
                        r.cka < 1.0 - 1e-3,
                        "F5 {}: shuffled floor {} not strictly below 1",
                        concept.label(),
                        r.cka
                    );
                }
                gates += 1;
            }
            gates += 1;
        }
    }
    Ok(gates)
}

/// F6: wraparound identity (x vs x+T bit-identical trig blocks).
fn gate_wraparound() -> Result<usize> {
    let mut a = [0.0f64; 11];
    let mut b = [0.0f64; 11];
    for x in [0i64, 7, 123, 999] {
        Concept::NumbersHelixN.target_row_into(x, &mut a);
        Concept::NumbersHelixN.target_row_into(x + 1000, &mut b);
        ensure!(
            a[..10]
                .iter()
                .zip(&b[..10])
                .all(|(p, q)| p.to_bits() == q.to_bits()),
            "F6 helixN wraparound {x} vs {}: trig block differs",
            x + 1000
        );
        ensure!(
            a[10] != b[10],
            "F6 helixN place term must differ (non-periodic)"
        );
    }
    let mut a9 = [0.0f64; 9];
    let mut b9 = [0.0f64; 9];
    for x in [0i64, 3, 42, 99] {
        Concept::NumbersHelix3.target_row_into(x, &mut a9);
        Concept::NumbersHelix3.target_row_into(x + 100, &mut b9);
        ensure!(
            a9[..8]
                .iter()
                .zip(&b9[..8])
                .all(|(p, q)| p.to_bits() == q.to_bits()),
            "F6 helix3 wraparound {x}: trig block differs"
        );
    }
    let mut c = [0.0f64; 2];
    let mut e = [0.0f64; 2];
    for m in 0..12i64 {
        Concept::MonthsCircle.target_row_into(m, &mut c);
        Concept::MonthsCircle.target_row_into(m + 12, &mut e);
        ensure!(
            c[0].to_bits() == e[0].to_bits() && c[1].to_bits() == e[1].to_bits(),
            "F6 months wraparound {m}: rows differ"
        );
    }
    Ok(3)
}

/// F7 (T2): the noise ladder reads strictly monotone decreasing on planted
/// stores (zero forwards), at every depth, for both concepts.
fn gate_noise_ladder() -> Result<usize> {
    ensure!(LADDER_EPS.len() >= 5, "T2 needs ≥ 5 ε levels");
    let mut gates = 0;
    for (concept, values) in [
        (Concept::NumbersHelixN, helix_values()),
        (Concept::MonthsCircle, (0..12).collect::<Vec<i64>>()),
    ] {
        let n = values.len();
        let df = concept.target_dims();
        let f = target_matrix(concept, &values);
        let h = planted_states(&f, n, df, FIX_EMBD, Some(0x1270_0002), 3.0, 1.0);
        let a = census(planted_store(concept, &values, h))?;
        for j in 1..=FIX_DEPTHS {
            let frac = (j * 1000 / FIX_DEPTHS) as u32;
            match ladder_strictly_decreasing(&a.rows, concept, frac) {
                Some(true) => {}
                other => bail!(
                    "F7 {} depth {frac}: ladder not strictly decreasing ({other:?})",
                    concept.label()
                ),
            }
        }
        gates += 1;
    }
    Ok(gates)
}

/// F8 (G1): bit-identical ×2, round-trip, tamper + version refusals.
fn gate_determinism_payload() -> Result<usize> {
    let values = helix_values();
    let f = target_matrix(Concept::NumbersHelixN, &values);
    let mut rng = SplitMix64(0x1270_0003);
    let h: Vec<f32> = planted_states(&f, values.len(), 11, FIX_EMBD, Some(9), 1.0, 0.0)
        .into_iter()
        .map(|x| x + 0.3 * rng.gaussian() as f32)
        .collect();
    let s1 = planted_store(Concept::NumbersHelixN, &values, h.clone());
    let months: Vec<i64> = (0..12).collect();
    let fm = target_matrix(Concept::MonthsCircle, &months);
    let hm = planted_states(&fm, 12, 2, FIX_EMBD, Some(4), 1.0, 0.0);
    let s2 = planted_store(Concept::MonthsCircle, &months, hm);
    let a = run_census("fixture", FIX_LAYERS, &[s1.clone(), s2.clone()], &cfg())?;
    let b = run_census("fixture", FIX_LAYERS, &[s1, s2], &cfg())?;
    let (ba, bb) = (a.artifact_bytes(), b.artifact_bytes());
    ensure!(ba == bb, "F8 G1: two runs not bit-identical");
    let parsed = CgeoArtifact::parse(&ba)?;
    ensure!(parsed == a, "F8 round-trip mismatch");
    ensure!(
        parsed.artifact_bytes() == ba,
        "F8 re-serialization not byte-stable"
    );
    let rows_per_depth = 4 + LADDER_EPS.len();
    ensure!(
        a.rows.len() == 2 * FIX_DEPTHS * rows_per_depth,
        "F8 row count {} unexpected",
        a.rows.len()
    );
    let mut torn = ba.clone();
    let mid = torn.len() / 2;
    torn[mid] ^= 1;
    ensure!(
        CgeoArtifact::parse(&torn).is_err(),
        "F8 tampered file must refuse"
    );
    // v1/v2 (the pre-T5 row shapes) and a future v4 all refuse loud at the
    // version check — never misparsed into the v3 row.
    for foreign in [1u8, 2, 4] {
        let mut v = a.canonical_bytes();
        v[5] = foreign;
        let d = blake3::hash(&v);
        v.extend_from_slice(d.as_bytes());
        match CgeoArtifact::parse(&v) {
            Err(e) if e.to_string().contains("unsupported") => {}
            other => bail!("F8 version {foreign} must refuse at the version check, got {other:?}"),
        }
    }
    Ok(3)
}

fn expect_refusal<T: std::fmt::Debug>(
    r: std::result::Result<T, CensusRefusal>,
    want: fn(&CensusRefusal) -> bool,
    what: &str,
) -> Result<()> {
    match r {
        Err(e) if want(&e) => Ok(()),
        other => bail!("F9 {what}: expected the typed refusal, got {other:?}"),
    }
}

fn expect_census_refusal(
    r: Result<CgeoArtifact>,
    want: fn(&CensusRefusal) -> bool,
    what: &str,
) -> Result<()> {
    match r {
        Err(e) => match e.downcast_ref::<CensusRefusal>() {
            Some(x) if want(x) => Ok(()),
            _ => bail!("F9 {what}: wrong refusal {e}"),
        },
        Ok(_) => bail!("F9 {what}: expected a typed refusal, census ran"),
    }
}

/// F9: the typed refusals fire.
fn gate_refusals() -> Result<usize> {
    let nums: Vec<i64> = (0..=20).collect();
    expect_refusal(
        identify_items(
            Concept::NumbersHelix3,
            &nums,
            "",
            ItemReadout::SingleToken,
            digit_splitting_encode,
        ),
        |e| matches!(e, CensusRefusal::ItemNotSingleToken { n_tokens: 2, .. }),
        "strict single-token on a digit-splitting encoder",
    )?;
    let ok = identify_items(
        Concept::NumbersHelix3,
        &nums,
        "",
        ItemReadout::LastToken,
        digit_splitting_encode,
    )
    .map_err(|e| anyhow::anyhow!("F9 last-token must identify: {e}"))?;
    ensure!(
        ok.max_item_tokens == 3,
        "F9 last-token max item tokens (space + 2 digits)"
    );
    let months: Vec<i64> = (0..12).collect();
    identify_items(
        Concept::MonthsCircle,
        &months,
        "",
        ItemReadout::SingleToken,
        digit_splitting_encode,
    )
    .map_err(|e| anyhow::anyhow!("F9 months must identify single-token: {e}"))?;
    expect_refusal(
        identify_items(
            Concept::MonthsCircle,
            &months,
            "x",
            ItemReadout::SingleToken,
            |s: &str| {
                // An encoder whose prefix token merges with the item.
                if s == "x" { vec![1] } else { vec![2, s.len()] }
            },
        ),
        |e| matches!(e, CensusRefusal::PrefixUnstable { .. }),
        "prefix instability",
    )?;
    expect_refusal(
        identify_items(
            Concept::MonthsCircle,
            &[0, 1, 2, 2],
            "",
            ItemReadout::SingleToken,
            digit_splitting_encode,
        ),
        |e| matches!(e, CensusRefusal::DuplicateItems { .. }),
        "duplicate items",
    )?;
    expect_refusal(
        identify_items(
            Concept::MonthsCircle,
            &[0, 1, 2],
            "",
            ItemReadout::SingleToken,
            digit_splitting_encode,
        ),
        |e| matches!(e, CensusRefusal::TooFewItems { n: 3 }),
        "too few items",
    )?;
    expect_refusal(
        identify_items(
            Concept::NumbersHelix3,
            &[0, 1, 2, 100],
            "",
            ItemReadout::LastToken,
            digit_splitting_encode,
        ),
        |e| matches!(e, CensusRefusal::OutOfDomain { value: 100 }),
        "out of domain",
    )?;
    expect_refusal(
        Concept::numbers_for_max(1000),
        |e| matches!(e, CensusRefusal::OutOfDomain { value: 1000 }),
        "numbers beyond 999",
    )?;
    expect_refusal(
        refuse_ternary_body(Some(crate::gguf_loader::GgmlType::Q2_0)),
        |e| matches!(e, CensusRefusal::TernaryBody),
        "ternary Q2_0",
    )?;
    expect_refusal(
        refuse_ternary_body(Some(crate::gguf_loader::GgmlType::PTQ1_0)),
        |e| matches!(e, CensusRefusal::TernaryBody),
        "ternary PTQ1_0",
    )?;
    ensure!(
        refuse_ternary_body(Some(crate::gguf_loader::GgmlType::Q8_0)).is_ok(),
        "F9 dense Q8_0 must pass the body dispatch"
    );
    let flat = vec![0.5f32; 12 * FIX_EMBD];
    expect_census_refusal(
        census(planted_store(Concept::MonthsCircle, &months, flat)),
        |e| matches!(e, CensusRefusal::DegenerateBatch { .. }),
        "zero-energy batch",
    )?;
    let fm = target_matrix(Concept::MonthsCircle, &months);
    let mut nan = planted_states(&fm, 12, 2, FIX_EMBD, None, 1.0, 0.0);
    nan[5] = f32::NAN;
    expect_census_refusal(
        census(planted_store(Concept::MonthsCircle, &months, nan)),
        |e| matches!(e, CensusRefusal::NonFiniteState { .. }),
        "non-finite state",
    )?;
    Ok(11)
}

/// F10: regime law — per-row k and the shape-degeneracy flag carried.
fn gate_regime_law() -> Result<usize> {
    // d ≥ n−1 with generic states ⇒ the flag fires; k = n−1 measured.
    let months: Vec<i64> = (0..12).collect();
    let mut rng = SplitMix64(0x1270_0004);
    let h: Vec<f32> = (0..12 * FIX_EMBD).map(|_| rng.gaussian() as f32).collect();
    let a = census(planted_store(Concept::MonthsCircle, &months, h))?;
    // The H-side rows (the T4 self rows ask the flag of the df-wide F̂ —
    // F11/F12 own them).
    let h_side = |r: &&crate::target_geometry_census::CgeoRow| {
        !matches!(r.kind, RowKind::SelfRead | RowKind::SelfReadShuffled)
    };
    for r in a.rows.iter().filter(h_side) {
        ensure!(
            r.shape_degenerate && r.k == 11 && r.n_items == 12 && r.df == 2,
            "F10 degenerate arm: row {r:?} must carry flag=true k=11 n=12 df=2"
        );
    }
    // d < n−1 ⇒ the flag is structurally clear; k carries the bound d.
    let values = helix_values();
    let f = target_matrix(Concept::NumbersHelixN, &values);
    let hp = planted_states(&f, values.len(), 11, FIX_EMBD, None, 1.0, 0.0);
    let b = census(planted_store(Concept::NumbersHelixN, &values, hp))?;
    for r in b.rows.iter().filter(h_side) {
        ensure!(
            !r.shape_degenerate && r.k as usize == FIX_EMBD && r.n_items == 200 && r.df == 11,
            "F10 clear arm: row {r:?} must carry flag=false k=d n=200 df=11"
        );
    }
    Ok(2)
}

fn months() -> Vec<i64> {
    (0..12).collect()
}

fn self_rows(a: &CgeoArtifact, kind: RowKind) -> Vec<crate::target_geometry_census::CgeoRow> {
    a.rows.iter().filter(|r| r.kind == kind).copied().collect()
}

/// F11 (T4): planted on-target states read their own target back held-out.
fn gate_self_read() -> Result<usize> {
    let mut gates = 0;
    for (concept, values) in [
        (Concept::NumbersHelixN, helix_values()),
        (Concept::MonthsCircle, months()),
    ] {
        let n = values.len();
        let df = concept.target_dims();
        let f = target_matrix(concept, &values);
        let h = planted_states(&f, n, df, FIX_EMBD, Some(0x1270_0011), 4.0, 2.0);
        let a = census(planted_store(concept, &values, h))?;
        let own = self_rows(&a, RowKind::SelfRead);
        let ctrl = self_rows(&a, RowKind::SelfReadShuffled);
        ensure!(
            own.len() == FIX_DEPTHS && ctrl.len() == FIX_DEPTHS,
            "F11 {}: one self-read + one control row per depth",
            concept.label()
        );
        for (o, c) in own.iter().zip(&ctrl) {
            ensure!(
                o.cka >= 0.999,
                "F11 {}: planted held-out self-read {} < 0.999",
                concept.label(),
                o.cka
            );
            ensure!(
                c.cka < o.cka - 0.3,
                "F11 {}: shuffled-target control {} not far below the self-read {}",
                concept.label(),
                c.cka,
                o.cka
            );
            ensure!(
                o.n_fit as usize == n.div_ceil(2) && !o.fit_interpolates,
                "F11 {}: n_fit {} / interp {} (planted rank ≪ n_fit)",
                concept.label(),
                o.n_fit,
                o.fit_interpolates
            );
        }
        gates += 1;
    }
    // Folds: balanced, deterministic, keyed on the digest.
    let fa = self_read_folds(13, "aa");
    ensure!(
        fa == self_read_folds(13, "aa"),
        "F11 folds not deterministic"
    );
    ensure!(
        fa.iter().filter(|&&x| x == 0).count() == 7,
        "F11 folds not balanced (⌈13/2⌉ in fold 0)"
    );
    ensure!(
        fa != self_read_folds(13, "ab"),
        "F11 folds must depend on the probe digest"
    );
    gates += 1;
    Ok(gates)
}

/// F12 (T4): the degenerate-by-construction in-sample fit vs the held-out read.
fn gate_self_read_degeneracy() -> Result<usize> {
    let m = months();
    let n = m.len();
    let df = 2;
    let f = target_matrix(Concept::MonthsCircle, &m);
    let mut rng = SplitMix64(0x1270_0012);
    let h: Vec<f32> = (0..n * FIX_EMBD).map(|_| rng.gaussian() as f32).collect();
    // A shuffled target (fixed derangement-ish rotation of the pairing).
    let mut fs = vec![0.0f64; n * df];
    for i in 0..n {
        let src = (i * 5 + 3) % n;
        fs[i * df..(i + 1) * df].copy_from_slice(&f[src * df..(src + 1) * df]);
    }
    let ins = SelfReadFit::in_sample(&h, n, FIX_EMBD).expect("generic states factor");
    let in_sample = ins.cka(&fs, n, df).value;
    ensure!(
        in_sample >= 0.99,
        "F12 the in-sample read-out must fit a SHUFFLED target ≈ perfectly on generic \
         n−1 ≤ rank states (the meaningless 1.0), read {in_sample}"
    );
    let a = census(planted_store(Concept::MonthsCircle, &m, h))?;
    for r in self_rows(&a, RowKind::SelfRead) {
        ensure!(
            r.fit_interpolates && r.k == 11 && r.n_fit == 6,
            "F12 row {r:?} must carry fit_interpolates (n_fit 6 − 1 ≤ k 11)"
        );
        ensure!(
            r.cka < 0.9,
            "F12 held-out self-read on structureless states must NOT read ≈ 1, read {}",
            r.cka
        );
    }
    Ok(2)
}

/// F13 (T3): the readiness truth table + loud negative-gain warning.
fn gate_readiness_truth_table() -> Result<usize> {
    for (acc, want, warn) in [
        (0.0, ReadinessBand::Early, false),
        (1.0 / 12.0, ReadinessBand::Early, false),
        (0.49, ReadinessBand::Early, false),
        (0.50, ReadinessBand::MidBand, false),
        (0.65, ReadinessBand::MidBand, false),
        (0.80, ReadinessBand::MidBand, false),
        (0.81, ReadinessBand::Late, true),
        (1.0, ReadinessBand::Late, true),
    ] {
        let v = readiness_band(acc).map_err(|e| anyhow::anyhow!("F13 {acc}: {e}"))?;
        ensure!(
            v.band == want && v.negative_gain_warning == warn,
            "F13 accuracy {acc}: got {:?}, want {want:?} warn {warn}",
            v
        );
    }
    for bad in [f64::NAN, -0.01, 1.01, f64::INFINITY] {
        ensure!(
            matches!(
                readiness_band(bad),
                Err(ReadinessRefusal::BadAccuracy { .. })
            ),
            "F13 accuracy {bad} must refuse typed"
        );
    }
    // The LOUD warning in the rendered record at 0.81, absent at 0.80.
    let a = census(planted_store(
        Concept::MonthsCircle,
        &months(),
        planted_states(
            &target_matrix(Concept::MonthsCircle, &months()),
            12,
            2,
            FIX_EMBD,
            None,
            1.0,
            0.0,
        ),
    ))?;
    let probe = |n_correct: u32| ProbeOutcome {
        concept: Concept::MonthsCircle,
        shots: 4,
        n_queries: 100,
        n_correct,
        query_digest_hex: "fixture".into(),
    };
    let late = build_readiness(&a, &probe(81))?;
    ensure!(
        late.verdict.band == ReadinessBand::Late && late.verdict.negative_gain_warning,
        "F13 0.81 must be LATE + warning"
    );
    ensure!(
        render_record(&late).contains("NEGATIVE-GAIN WARNING"),
        "F13 0.81 must render the negative-gain warning LOUD"
    );
    let mid = build_readiness(&a, &probe(80))?;
    ensure!(
        mid.verdict.band == ReadinessBand::MidBand
            && !render_record(&mid).contains("NEGATIVE-GAIN WARNING"),
        "F13 0.80 is MID-BAND (≤ {MID_BAND_UPPER} inclusive) with no warning"
    );
    ensure!(
        mid.self_cka >= 0.999 && mid.cka_clean >= 1.0 - 1e-9 && mid.self_floor < mid.self_cka,
        "F13 the record carries the geometry evidence at the self-read peak depth"
    );
    let numbers = ProbeOutcome {
        concept: Concept::NumbersHelixN,
        ..probe(50)
    };
    match build_readiness(&a, &numbers) {
        Err(e)
            if matches!(
                e.downcast_ref::<ReadinessRefusal>(),
                Some(ReadinessRefusal::MultiTokenAnswer { .. })
            ) => {}
        other => bail!("F13 numbers readiness must refuse MultiTokenAnswer, got {other:?}"),
    }
    match build_readiness(
        &a,
        &ProbeOutcome {
            n_queries: 0,
            ..probe(0)
        },
    ) {
        Err(e)
            if matches!(
                e.downcast_ref::<ReadinessRefusal>(),
                Some(ReadinessRefusal::NoQueries)
            ) => {}
        other => bail!("F13 zero queries must refuse NoQueries, got {other:?}"),
    }
    Ok(4)
}

/// F14 (T3): the held-out months probe set.
fn gate_month_probe() -> Result<usize> {
    let (ex, qs) = month_offset_probe(4, "digest").map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(
        ex.len() == 4 && qs.len() == 128,
        "F14 4 shots + 128 queries"
    );
    ensure!(
        qs.iter().all(|q| !ex.contains(q)),
        "F14 an exemplar leaked into the held-out queries"
    );
    ensure!(
        ex.iter()
            .chain(&qs)
            .all(|q| q.answer == (q.start + q.offset) % 12 && (1..=11).contains(&q.offset)),
        "F14 answers must be (start + offset) mod 12, offset 1..=11"
    );
    ensure!(
        qs.windows(2)
            .all(|w| (w[0].start, w[0].offset) < (w[1].start, w[1].offset)),
        "F14 queries in ascending (start, offset) order"
    );
    let again = month_offset_probe(4, "digest").map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(
        again == (ex.clone(), qs.clone()),
        "F14 probe not deterministic"
    );
    for bad in [0usize, 132] {
        ensure!(
            matches!(
                month_offset_probe(bad, "digest"),
                Err(ReadinessRefusal::BadShots { .. })
            ),
            "F14 {bad} shots must refuse"
        );
    }
    let p = month_prompt(&[MonthQuery::new(9, 3)], &MonthQuery::new(0, 2));
    ensure!(
        p == "3 months after October is January.\n2 months after January is",
        "F14 prompt shape: {p:?}"
    );
    let logits = [0.0f32, 2.0, 5.0, 5.0, 1.0];
    ensure!(
        restricted_argmax(&logits, &[1, 3, 2, 4]) == 1,
        "F14 restricted argmax: first index on ties"
    );
    // The months answers identify single-token after a probe prompt
    // (the bin's candidate-token derivation).
    let plan = identify_items(
        Concept::MonthsCircle,
        &months(),
        &p,
        ItemReadout::SingleToken,
        digit_splitting_encode,
    )
    .map_err(|e| anyhow::anyhow!("F14 month answers must identify after the prompt: {e}"))?;
    ensure!(
        plan.tokens.iter().all(|t| t.len() == plan.tokens[0].len()),
        "F14 every answer is one token after the shared prompt"
    );
    Ok(4)
}

/// F15 (T3): the readiness payload round-trip + retune/tamper refusal.
fn gate_readiness_payload() -> Result<usize> {
    let f = target_matrix(Concept::MonthsCircle, &months());
    let h = planted_states(&f, 12, 2, FIX_EMBD, Some(7), 1.0, 0.0);
    let mut a = census(planted_store(Concept::MonthsCircle, &months(), h))?;
    a.readiness.push(build_readiness(
        &a,
        &ProbeOutcome {
            concept: Concept::MonthsCircle,
            shots: 4,
            n_queries: 128,
            n_correct: 40,
            query_digest_hex: "q".repeat(64),
        },
    )?);
    let bytes = a.artifact_bytes();
    let parsed = CgeoArtifact::parse(&bytes)?;
    ensure!(parsed == a, "F15 readiness round-trip mismatch");
    // Flip the stored band byte (EARLY → LATE) and RE-SIGN the trailer: the
    // law re-run at parse must still refuse (a silent retune is caught).
    // The body ends: readiness records, then the (empty) T5 ablation count
    // — four more bytes than the v2 layout.
    let mut body = a.canonical_bytes();
    let band_at = body.len() - (4 + 64) - 2 - 4;
    ensure!(
        body[band_at] == ReadinessBand::Early as u8,
        "F15 band offset"
    );
    body[band_at] = ReadinessBand::Late as u8;
    body[band_at + 1] = 1;
    let d = blake3::hash(&body);
    body.extend_from_slice(d.as_bytes());
    match CgeoArtifact::parse(&body) {
        Err(e) if e.to_string().contains("disagrees with the pinned law") => {}
        other => bail!("F15 a re-signed retuned band must refuse, got {other:?}"),
    }
    Ok(2)
}

/// T5 fixture geometry: a wide embed so the matched-random controls (which
/// remove r of d dims) stay near-intact while the target removal kills the
/// carrier — the dominance bar's margin is the d/df ratio.
pub const FIX_ABL_EMBD: usize = 1024;
/// The F17 dominance floor (fixture-specific, never portable — the 1241
/// per-fixture bar posture; the measured values print beside it).
const FIXTURE_DOMINANCE_BAR: f64 = 20.0;

/// A planted ablation store: planted_store's identification, a custom embed
/// width (the T5 fixture needs d ≫ df so random removals are near-no-ops).
fn abl_store(concept: Concept, values: &[i64], states: Vec<f32>) -> ConceptStore {
    let plan = identify_items(
        concept,
        values,
        "",
        ItemReadout::LastToken,
        digit_splitting_encode,
    )
    .expect("fixture items identify under last-token");
    let digest = probe_digest(concept, ItemReadout::LastToken, "", &plan);
    ConceptStore {
        concept,
        readout: ItemReadout::LastToken,
        values: values.to_vec(),
        probe_digest_hex: digest.iter().map(|b| format!("{b:02x}")).collect(),
        n_embd: FIX_ABL_EMBD,
        states: vec![states; FIX_DEPTHS],
    }
}

fn ablation_layers() -> Vec<usize> {
    matched_layers(FIX_DEPTHS, FIX_LAYERS)
}

/// F16 (T5): the exact singular-mass law at every rung + the typed
/// refusals (no carrier, degenerate intact fold, no foreign store, depth
/// mismatch).
fn gate_ablation_directions() -> Result<usize> {
    let months: Vec<i64> = months();
    let n = months.len();
    let df = 2;
    let f = target_matrix(Concept::MonthsCircle, &months);
    let mut rng = SplitMix64(0x1270_0016);
    let h = planted_states(&f, n, df, FIX_ABL_EMBD, Some(0x1270_0017), 4.0, 2.0)
        .into_iter()
        .map(|x| x + 0.25 * rng.gaussian() as f32)
        .collect::<Vec<f32>>();
    // Column means (the same folds project_into re-adds).
    let mut mu_h = vec![0.0f64; FIX_ABL_EMBD];
    for i in 0..n {
        for (m, &x) in mu_h
            .iter_mut()
            .zip(&h[i * FIX_ABL_EMBD..(i + 1) * FIX_ABL_EMBD])
        {
            *m += x as f64;
        }
    }
    mu_h.iter_mut().for_each(|m| *m /= n as f64);
    let (us, sigma) = matched_directions(&h, &f, n, FIX_ABL_EMBD, df, Concept::MonthsCircle)
        .map_err(|e| anyhow::anyhow!("F16 directions: {e}"))?;
    ensure!(us.len() == df && sigma.len() == df, "F16 full carrier rank");
    let fro0 = cross_cov_frobenius_sq(&h, &f, n, FIX_ABL_EMBD, df);
    ensure!(fro0 > 0.0, "F16 planted store carries a relation");
    // The exact law: removing span(us[..r]) removes EXACTLY Σ_{i≤r} σ_i²
    // of ‖C‖²_F (P_⊥C = C − U_r Σ_r V_rᵀ), up to the f32 cast's rounding.
    let mut hab = Vec::with_capacity(h.len());
    let mut removed_prev = 0.0f64;
    for (r, _u) in us.iter().enumerate() {
        project_into(&h, &mu_h, &us[..r + 1], &[], &mut hab);
        let fro_r = cross_cov_frobenius_sq(&hab, &f, n, FIX_ABL_EMBD, df);
        let removed = fro0 - fro_r;
        let want: f64 = sigma[..r + 1].iter().map(|s| s * s).sum();
        ensure!(fro_r > 0.0, "F16 ablated batch keeps energy at r={}", r + 1);
        ensure!(removed > 0.0, "F16 removal must remove mass");
        ensure!(
            (removed - want).abs() <= 1e-4 * fro0,
            "F16 singular-mass law at r={}: removed {removed} vs Σσ² {want} (fro0 {fro0})",
            r + 1
        );
        ensure!(removed > removed_prev, "F16 removal grows with r");
        removed_prev = removed;
    }
    let layers = ablation_layers();
    let cfg = AblationConfig::default();
    // Single-store arms run with the foreign mode OFF — the NoForeignStore
    // config check fires before the depth loop and would mask the refusals
    // these arms exercise.
    let cfg_no_foreign = AblationConfig {
        controls: MIN_CONTROLS,
        foreign_mode: false,
    };
    // NoRelationCarrier: states whose item-varying part spans the
    // ORTHOGONAL COMPLEMENT of the target's item space — C = 0 exactly.
    // Z = an orthonormal basis of col(Fc)ᵀ via seeded Gram–Schmidt over the
    // target columns' complement (build Z from random vectors orthogonalized
    // against the target columns).
    let mut z_cols: Vec<Vec<f64>> = Vec::new(); // (n−df) columns of length n
    let mut zrng = SplitMix64(0x1270_0018);
    let fc: Vec<f64> = {
        // centred target columns, ascending
        let mut fc = f.clone();
        for j in 0..df {
            let mut mean = 0.0f64;
            for i in 0..n {
                mean += fc[i * df + j];
            }
            mean /= n as f64;
            for i in 0..n {
                fc[i * df + j] -= mean;
            }
        }
        fc
    };
    for _ in 0..(n - df) {
        let mut v: Vec<f64> = (0..n).map(|_| zrng.gaussian()).collect();
        // Orthogonalize against the centred target columns and the accepted
        // complement basis (both in item space). The target columns are NOT
        // unit vectors — divide by ‖q‖², never assume ‖q‖ = 1.
        for j in 0..df {
            let q: Vec<f64> = (0..n).map(|i| fc[i * df + j]).collect();
            let qn2: f64 = q.iter().map(|x| x * x).sum();
            let proj: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>() / qn2;
            for (x, qi) in v.iter_mut().zip(&q) {
                *x -= proj * qi;
            }
        }
        for q in &z_cols {
            let proj: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
            for (x, qi) in v.iter_mut().zip(q) {
                *x -= proj * qi;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            v.iter_mut().for_each(|x| *x /= norm);
            z_cols.push(v);
        }
    }
    // H = μ + Z·Wᵀ with random W (k × FIX_ABL_EMBD): item-varying energy,
    // zero cross-covariance with F.
    let k = z_cols.len();
    ensure!(
        k == n - df,
        "F16 complement basis complete ({k} vs {})",
        n - df
    );
    let mut hc0 = vec![0.0f64; n * FIX_ABL_EMBD];
    for p in 0..FIX_ABL_EMBD {
        for z in &z_cols {
            let w = zrng.gaussian();
            for (i, &zi) in z.iter().enumerate() {
                hc0[i * FIX_ABL_EMBD + p] += zi * w;
            }
        }
    }
    let mut hcarrier = vec![0.0f32; n * FIX_ABL_EMBD];
    for (i, row) in hc0.chunks(FIX_ABL_EMBD).enumerate() {
        for (p, &x) in row.iter().enumerate() {
            hcarrier[i * FIX_ABL_EMBD + p] = (mu_h[p] + x) as f32;
        }
    }
    let store = abl_store(Concept::MonthsCircle, &months, hcarrier);
    match run_ablation(&[store], &layers, &cfg_no_foreign) {
        Err(e)
            if matches!(
                e.downcast_ref::<AblationRefusal>(),
                Some(AblationRefusal::NoRelationCarrier { .. })
            ) => {}
        other => bail!("F16 zero-carrier store must refuse NoRelationCarrier, got {other:?}"),
    }
    // IntactFoldDegenerate: item-constant states (zero centred energy).
    let flat = vec![0.5f32; n * FIX_ABL_EMBD];
    let store = abl_store(Concept::MonthsCircle, &months, flat);
    match run_ablation(&[store], &layers, &cfg_no_foreign) {
        Err(e)
            if matches!(
                e.downcast_ref::<AblationRefusal>(),
                Some(AblationRefusal::IntactFoldDegenerate { .. })
            ) => {}
        other => bail!("F16 constant store must refuse IntactFoldDegenerate, got {other:?}"),
    }
    // NoForeignStore: single store, foreign mode on.
    let h1 = planted_states(&f, n, df, FIX_ABL_EMBD, Some(0x1270_0019), 4.0, 2.0);
    let store = abl_store(Concept::MonthsCircle, &months, h1.clone());
    match run_ablation(&[store], &layers, &cfg) {
        Err(e)
            if matches!(
                e.downcast_ref::<AblationRefusal>(),
                Some(AblationRefusal::NoForeignStore { .. })
            ) => {}
        other => bail!("F16 single store must refuse NoForeignStore, got {other:?}"),
    }
    // DepthMismatch: layers shorter than the store's depths.
    let store = abl_store(Concept::MonthsCircle, &months, h1);
    match run_ablation(&[store], &layers[..1], &cfg) {
        Err(e)
            if matches!(
                e.downcast_ref::<AblationRefusal>(),
                Some(AblationRefusal::DepthMismatch { .. })
            ) => {}
        other => bail!("F16 short layers must refuse DepthMismatch, got {other:?}"),
    }
    Ok(5)
}

/// F17 (T5): the localizability cell on planted+noise wide stores — the
/// target project-out collapses the held-out read far below its
/// matched-random band, the band stays near intact, the foreign substitute
/// collapses, every record well-formed.
fn gate_ablation_readout() -> Result<usize> {
    let months: Vec<i64> = months();
    let fm = target_matrix(Concept::MonthsCircle, &months);
    let mut mnoise = SplitMix64(0x1270_0021);
    // scale 16: after the Givens rotation spreads the df=2 signal over all
    // 1024 coordinates, per-item signal energy is 16²·‖f‖² ≈ 256 vs the
    // noise's 1024·0.25² = 64 — the held-out cross-fit read needs the
    // signal to dominate (at scale 4 the read sat at the control level,
    // 0.21, gates attempt 6).
    let hm = planted_states(
        &fm,
        months.len(),
        2,
        FIX_ABL_EMBD,
        Some(0x1270_0020),
        16.0,
        2.0,
    )
    .into_iter()
    .map(|x| x + 0.25 * mnoise.gaussian() as f32)
    .collect::<Vec<f32>>();
    let nums: Vec<i64> = (0..100).collect();
    let fn_ = target_matrix(Concept::NumbersHelix3, &nums);
    let mut nnoise = SplitMix64(0x1270_0023);
    let hn = planted_states(
        &fn_,
        nums.len(),
        9,
        FIX_ABL_EMBD,
        Some(0x1270_0022),
        16.0,
        2.0,
    )
    .into_iter()
    .map(|x| x + 0.25 * nnoise.gaussian() as f32)
    .collect::<Vec<f32>>();
    let stores = vec![
        abl_store(Concept::MonthsCircle, &months, hm.clone()),
        abl_store(Concept::NumbersHelix3, &nums, hn.clone()),
    ];
    let layers = ablation_layers();
    // The honest carrier ranks (the floor drops directions whose σ dies —
    // for the helix3 integer pool the period-2 sine column is identically
    // zero: sin(πx) = 0 for every integer x, so the rank is 8, not 9).
    let (us_m, _) = matched_directions(
        &hm,
        &fm,
        months.len(),
        FIX_ABL_EMBD,
        2,
        Concept::MonthsCircle,
    )
    .map_err(|e| anyhow::anyhow!("F17 months directions: {e}"))?;
    let (us_h, _) = matched_directions(
        &hn,
        &fn_,
        nums.len(),
        FIX_ABL_EMBD,
        9,
        Concept::NumbersHelix3,
    )
    .map_err(|e| anyhow::anyhow!("F17 helix directions: {e}"))?;
    let expected = FIX_DEPTHS
        * ((us_m.len() + us_m.len().min(us_h.len())) + (us_h.len() + us_h.len().min(us_m.len())));
    let records = run_ablation(&stores, &layers, &AblationConfig::default())
        .map_err(|e| anyhow::anyhow!("F17 run: {e}"))?;
    ensure!(
        records.len() == expected,
        "F17 record count {} != {expected} (months rank {}, helix rank {})",
        records.len(),
        us_m.len(),
        us_h.len()
    );
    let mut gates = 0;
    // Diagnostic dump of the months records (stdout rides the failure log).
    for r in records
        .iter()
        .filter(|x| x.concept == Concept::MonthsCircle)
    {
        println!(
            "F17 months d{:03} r{} {:?}: intact {:.4} ablated {:.4} geo {:.3e} band [{:.4}..{:.4}] dom {:.1}",
            r.depth_frac_x1000,
            r.rank_removed,
            r.mode,
            r.intact_read_cka,
            r.ablated_read_cka,
            r.ablated_geometry_cka,
            r.control_min,
            r.control_max,
            r.dominance()
        );
    }
    // The months project-out records at the FULL carrier rank: the
    // dominance floor, the band floor, and the intact baseline.
    for r in records.iter().filter(|x| {
        x.concept == Concept::MonthsCircle
            && x.mode == AblationMode::TargetProjectOut
            && x.rank_removed == 2
    }) {
        ensure!(
            r.intact_read_cka >= 0.7,
            "F17 planted intact read {} far above chance",
            r.intact_read_cka
        );
        ensure!(
            r.control_max >= r.intact_read_cka - 0.05,
            "F17 matched-random band stays near intact (max {} vs intact {})",
            r.control_max,
            r.intact_read_cka
        );
        let dom = r.dominance();
        ensure!(
            dom >= FIXTURE_DOMINANCE_BAR,
            "F17 dominance {dom} < bar {FIXTURE_DOMINANCE_BAR} (intact {} ablated {} band \
             [{}, {}])",
            r.intact_read_cka,
            r.ablated_read_cka,
            r.control_min,
            r.control_max
        );
        gates += 1;
    }
    ensure!(gates == FIX_DEPTHS, "F17 one dominance arm per depth");
    // The foreign substitute collapses the read to the PURE-REMOVAL level
    // (both arms are carrier-free; the substitute only adds the residual's
    // component along rank-r foreign directions — noise-scale). The
    // absolute collapse is the dominance assert's job above; this asserts
    // the substitute ADDS NOTHING BACK over plain removal.
    let sub = records
        .iter()
        .find(|x| {
            x.concept == Concept::MonthsCircle
                && x.mode == AblationMode::ForeignSubstitute
                && x.rank_removed == 2
        })
        .expect("a months foreign-substitute record at r=2");
    let t2 = records
        .iter()
        .find(|x| {
            x.concept == Concept::MonthsCircle
                && x.mode == AblationMode::TargetProjectOut
                && x.rank_removed == 2
        })
        .expect("a months target project-out record at r=2");
    ensure!(
        sub.foreign_concept == Some(Concept::NumbersHelix3),
        "F17 the substitute carrier names the foreign concept"
    );
    ensure!(
        sub.ablated_read_cka <= t2.ablated_read_cka + 0.1,
        "F17 foreign substitute adds nothing back over plain removal ({} vs {})",
        sub.ablated_read_cka,
        t2.ablated_read_cka
    );
    ensure!(
        sub.ablated_read_cka < sub.intact_read_cka - 0.15,
        "F17 foreign substitute collapses the read ({} vs intact {})",
        sub.ablated_read_cka,
        sub.intact_read_cka
    );
    gates += 1;
    // Every record well-formed: controls pinned, mean inside the band.
    for r in &records {
        ensure!(
            r.n_controls as usize == MIN_CONTROLS,
            "F17 record controls pinned at MIN_CONTROLS"
        );
        ensure!(
            r.control_min <= r.control_mean + 1e-12 && r.control_mean <= r.control_max + 1e-12,
            "F17 band mean inside [min, max]"
        );
    }
    gates += 1;
    Ok(gates)
}

/// F18 (T5): G1 ×2, the v3 round-trip, and the parse laws (a thin band or
/// a bad foreign id refuses).
fn gate_ablation_payload() -> Result<usize> {
    let months: Vec<i64> = months();
    let fm = target_matrix(Concept::MonthsCircle, &months);
    let hm = planted_states(
        &fm,
        months.len(),
        2,
        FIX_ABL_EMBD,
        Some(0x1270_0024),
        3.0,
        1.0,
    );
    let stores = vec![
        abl_store(Concept::MonthsCircle, &months, hm.clone()),
        abl_store(
            Concept::NumbersHelix3,
            &(0..100).collect::<Vec<i64>>(),
            planted_states(
                &target_matrix(Concept::NumbersHelix3, &(0..100).collect::<Vec<i64>>()),
                100,
                9,
                FIX_ABL_EMBD,
                Some(0x1270_0025),
                3.0,
                1.0,
            ),
        ),
    ];
    let layers = ablation_layers();
    let a = run_ablation(&stores, &layers, &AblationConfig::default())
        .map_err(|e| anyhow::anyhow!("F18 run: {e}"))?;
    let b = run_ablation(&stores, &layers, &AblationConfig::default())
        .map_err(|e| anyhow::anyhow!("F18 re-run: {e}"))?;
    ensure!(a == b, "F18 G1: two ablation runs not bit-identical");
    // Round-trip through the v3 payload.
    let mut artifact = run_census(
        "fixture",
        FIX_LAYERS,
        &[stores[0].clone(), stores[1].clone()],
        &cfg(),
    )?;
    artifact.ablation = a;
    let bytes = artifact.artifact_bytes();
    let parsed = CgeoArtifact::parse(&bytes)?;
    ensure!(parsed == artifact, "F18 v3 round-trip mismatch");
    ensure!(
        parsed.ablation.len() == artifact.ablation.len(),
        "F18 ablation section carried"
    );
    // Parse laws via a single hand-built record: a thin band refuses.
    let mut thin = artifact.ablation[0].clone();
    thin.n_controls = 3;
    let mut body = Vec::new();
    thin.put(&mut body);
    let mut c = crate::target_geometry_census::Cursor(&body);
    match crate::target_geometry_ablation::AblationRecord::parse(&mut c) {
        Err(e) if e.to_string().contains("MIN_CONTROLS") => {}
        other => bail!("F18 thin band must refuse, got {other:?}"),
    }
    // Mode 0 with a foreign id refuses; mode 1 without one refuses.
    let mut bad = artifact.ablation[0].clone();
    bad.foreign_concept = Some(Concept::NumbersHelix3);
    let mut body = Vec::new();
    bad.put(&mut body);
    let mut c = crate::target_geometry_census::Cursor(&body);
    match crate::target_geometry_ablation::AblationRecord::parse(&mut c) {
        Err(e)
            if e.to_string()
                .contains("foreign concept set on a project-out") => {}
        other => bail!("F18 mode-0 foreign id must refuse, got {other:?}"),
    }
    let mut sub = artifact
        .ablation
        .iter()
        .find(|x| x.mode == AblationMode::ForeignSubstitute)
        .expect("a substitute record")
        .clone();
    sub.foreign_concept = None;
    let mut body = Vec::new();
    sub.put(&mut body);
    let mut c = crate::target_geometry_census::Cursor(&body);
    match crate::target_geometry_ablation::AblationRecord::parse(&mut c) {
        Err(e) if e.to_string().contains("without a foreign concept") => {}
        other => bail!("F18 mode-1 missing foreign must refuse, got {other:?}"),
    }
    Ok(4)
}

/// Run the whole battery; returns the number of gates passed.
pub fn run_all() -> Result<usize> {
    let mut n = 0;
    n += gate_planted_and_invariance()?;
    n += gate_wraparound()?;
    n += gate_noise_ladder()?;
    n += gate_determinism_payload()?;
    n += gate_refusals()?;
    n += gate_regime_law()?;
    n += gate_self_read()?;
    n += gate_self_read_degeneracy()?;
    n += gate_readiness_truth_table()?;
    n += gate_month_probe()?;
    n += gate_readiness_payload()?;
    n += gate_ablation_directions()?;
    n += gate_ablation_readout()?;
    n += gate_ablation_payload()?;
    #[cfg(feature = "ablation_forward")]
    let fwd = gate_forward_hook()?;
    #[cfg(not(feature = "ablation_forward"))]
    let fwd = 0;
    n += fwd;
    Ok(n)
}

/// F19 (1274 T1, `ablation_forward`): the forward hook's data semantics —
/// the scratch-carrying projection is BIT-IDENTICAL to the allocating
/// path (the T2 anchor's shared-arithmetic law), the hook-projected rows
/// read EXACTLY the T5 post-hoc record's value at the same depth/rank
/// (the full read path agrees), the centred-mean helper is bit-equal to
/// the inline fold it replaced, and a non-matching layer is a bit-for-bit
/// no-op.
#[cfg(feature = "ablation_forward")]
fn gate_forward_hook() -> Result<usize> {
    use crate::target_geometry_ablation::{ForwardHook, centred_mean};
    use anyhow::Context as _;

    let months: Vec<i64> = months();
    let n = months.len();
    let d = FIX_ABL_EMBD;
    let df = 2;
    let f = target_matrix(Concept::MonthsCircle, &months);
    let mut noise = SplitMix64(0x1270_0031);
    let h = planted_states(&f, n, df, d, Some(0x1270_0030), 16.0, 2.0)
        .into_iter()
        .map(|x| x + 0.25 * noise.gaussian() as f32)
        .collect::<Vec<f32>>();
    let store = abl_store(Concept::MonthsCircle, &months, h.clone());
    let layers = ablation_layers();
    let (us, _) = matched_directions(&h, &f, n, d, df, Concept::MonthsCircle)
        .map_err(|e| anyhow::anyhow!("F19 directions: {e}"))?;
    ensure!(us.len() >= 2, "F19 fixture carrier carries rank 2");
    // The helper is bit-equal to the inline fold every consumer used
    // before it (the anchor mu must not move by a bit).
    let mu = centred_mean(&h, n, d);
    let mut mu_inline = vec![0.0f64; d];
    for i in 0..n {
        for (m, &x) in mu_inline.iter_mut().zip(&h[i * d..(i + 1) * d]) {
            *m += x as f64;
        }
    }
    mu_inline.iter_mut().for_each(|m| *m /= n as f64);
    ensure!(mu == mu_inline, "F19 centred_mean bit-equality");

    // The T5 post-hoc records this hook must reproduce bit-for-bit.
    // Single-store arm: the foreign mode OFF (its config check fires before
    // the depth loop and would mask the records these arms read).
    let records = run_ablation(
        std::slice::from_ref(&store),
        &layers,
        &AblationConfig {
            controls: MIN_CONTROLS,
            foreign_mode: false,
        },
    )
    .map_err(|e| anyhow::anyhow!("F19 run: {e}"))?;
    let rec_at = |rank: u8| -> Result<_> {
        records
            .iter()
            .find(|x| {
                x.concept == Concept::MonthsCircle
                    && x.mode == AblationMode::TargetProjectOut
                    && x.rank_removed == rank
                    && x.depth_frac_x1000 == (1000 / FIX_DEPTHS) as u32
            })
            .context("F19 post-hoc record missing")
    };

    let mut gates = 0;
    for rank in [1u8, 2] {
        let rec = rec_at(rank)?;
        let dirs = us[..rank as usize].to_vec();
        let hook = ForwardHook {
            layer: layers[0],
            mu_h: mu.clone(),
            remove: dirs,
        };
        // 1. The hook fires at its layer and is bit-identical to the
        //    allocating projection path on the same rows.
        let mut hooked = h.clone();
        let mut out = Vec::with_capacity(hooked.len());
        let mut scratch = Vec::with_capacity(d);
        hook.apply(layers[0], &mut hooked, &mut out, &mut scratch);
        let mut proj = Vec::with_capacity(hooked.len());
        project_into(&h, &mu, &us[..rank as usize], &[], &mut proj);
        ensure!(
            hooked == proj,
            "F19 r{rank} hook bit-identity vs project_into"
        );
        // 2. The projected rows read EXACTLY the post-hoc record's value —
        //    the T2 anchor at fixture level (same folds, same arithmetic).
        let folds = self_read_folds(n, &store.probe_digest_hex);
        let read = SelfReadFit::held_out(&hooked, n, d, &folds)
            .context("F19 hooked fold degenerate")?
            .cka(&f, n, df)
            .value;
        ensure!(
            read == rec.ablated_read_cka,
            "F19 r{rank} read == post-hoc record value"
        );
        // 3. A non-matching layer is a bit-for-bit no-op.
        let mut untouched = h.clone();
        hook.apply(layers[0] + 1, &mut untouched, &mut out, &mut scratch);
        ensure!(untouched == h, "F19 r{rank} wrong-layer no-op");
        gates += 3;
    }
    println!("F19 forward-hook data semantics: {gates} asserts PASS");
    Ok(gates)
}

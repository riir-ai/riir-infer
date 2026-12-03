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

use anyhow::{Result, bail, ensure};

use crate::alignment_census_fixture::SplitMix64;
use crate::target_geometry_census::{
    CensusConfig, CensusRefusal, CgeoArtifact, Concept, ConceptStore, ItemReadout, LADDER_EPS,
    RowKind, identify_items, ladder_strictly_decreasing, probe_digest, refuse_ternary_body,
    run_census, target_matrix,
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
    let rows_per_depth = 2 + LADDER_EPS.len();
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
    let mut v2 = a.canonical_bytes();
    v2[5] = 2;
    let d = blake3::hash(&v2);
    v2.extend_from_slice(d.as_bytes());
    ensure!(
        CgeoArtifact::parse(&v2).is_err(),
        "F8 foreign version must refuse"
    );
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
    for r in &a.rows {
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
    for r in &b.rows {
        ensure!(
            !r.shape_degenerate && r.k as usize == FIX_EMBD && r.n_items == 200 && r.df == 11,
            "F10 clear arm: row {r:?} must carry flag=false k=d n=200 df=11"
        );
    }
    Ok(2)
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
    Ok(n)
}

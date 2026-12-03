//! The Issue-1270 T3 readiness verdict cell: measured target-geometry CKA
//! (the census rows) + a HELD-OUT few-shot probe accuracy (inference-only)
//! → a typed `EARLY / MID-BAND / LATE` verdict per the paper's capability
//! inverted-U law. Report-only evidence for riir-train Issue 729 (whether a
//! designed-manifold prior is IN its benefit window for this checkpoint) —
//! never a serving-path claim, never a training decision by itself.
//!
//! # The pinned constants (paper-derived provenance, NOT measured here)
//!
//! arXiv:2611.38504 ("Manifold Pretraining Engineering", Hong/Ma/Zhao
//! 2026-11-28) as distilled in riir-train Research 509 §1 ("Fine-tuning"
//! row + TL;DR) and §4 component 5: the prior's benefit is an INVERTED-U in
//! the model's capability on the task — peak gain (+11.7 pts) in the 50–75%
//! band, NEGATIVE above high capability. Research 509 quotes the negative
//! edge twice (TL;DR "above ~80%", §1 row "above ~90%"); Issue 1270
//! pre-registered the CONSERVATIVE 0.80 edge ("accuracy 0.81 must fire the
//! negative-gain warning"), pinned here. The lower edge is "set by data
//! amount" in the paper — no capability number — so 0.50 (the low end of the
//! published peak band, Research 509's "0.5/0.8 capability bands") is the
//! pinned EARLY/MID boundary.
//!
//! ⛔ **Falsified on first consumer cell, never silently retuned**: a
//! consumer cell (riir-train 729) reading a gain sign that contradicts the
//! band re-opens this issue; the constants change only with a recorded
//! falsification + a FORMAT_VERSION bump, never a quiet edit.
//!
//! # CKA's role (honest scope)
//!
//! The paper pins no CKA band for readiness — its CKA law is the noise
//! ordering of the TARGET (CKA-to-clean 0.95 → 0.29 maps +11.8 → −6.9 pts).
//! So the band is decided by the accuracy alone; the record CARRIES the
//! measured geometry evidence at the T4-peak depth (clean CKA + its
//! shuffled floor + the held-out self-read + its shuffled control) beside
//! it, and the render prints the provenance-interpolated zero-gain line for
//! the self-read target as a PROVENANCE note — never a verdict input.
//!
//! # The months probe (the honest set)
//!
//! Month-offset arithmetic (`"3 months after October is"` → `" January"`)
//! — the computation the circle geometry serves (cyclic addition). Every
//! answer is ONE token in the qwen35 vocabulary (identified through the
//! census's own `identify_items` with the prompt as prefix — typed refusal
//! otherwise), scored by a RESTRICTED argmax over the 12 month tokens
//! (first index on ties, the Issue-940 strict rule) — chance = 1/12. The
//! few-shot exemplars are a fixed deterministic draw (SplitMix64 keyed on
//! the months probe digest); the queries are EVERY other (start, offset ∈
//! 1..=11) pair — held out by construction. The numbers concept is REFUSED
//! typed: qwen35 splits digits, so a numeric answer is multi-token and a
//! first-token argmax is not the concept's accuracy.

use anyhow::{Result, bail};

use crate::alignment_census_fixture::SplitMix64;
use crate::target_geometry_census::{
    CgeoArtifact, CgeoRow, Concept, Cursor, ItemReadout, MONTHS, RowKind,
};

/// EARLY / MID-BAND boundary (capability, inclusive into MID-BAND). See the
/// module docs for the citation.
pub const MID_BAND_LOWER: f64 = 0.50;
/// MID-BAND / LATE boundary (inclusive into MID-BAND; anything ABOVE is
/// LATE and fires the negative-gain warning). See the module docs.
pub const MID_BAND_UPPER: f64 = 0.80;
/// The paper's peak band + peak gain (PROVENANCE row only).
pub const PAPER_PEAK_BAND: (f64, f64, f64) = (0.50, 0.75, 11.7);
/// Default few-shot exemplar count.
pub const DEFAULT_SHOTS: usize = 4;
/// Domain tag for the exemplar draw (separate from every census stream).
const EXEMPLAR_SEED_TAG: u64 = 0x1270_7303_E8E8_0000;

/// The typed readiness band.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadinessBand {
    /// Capability below the peak band — the prior's gain is still rising.
    Early = 0,
    /// The peak band — the prior's benefit window.
    MidBand = 1,
    /// Above the negative-gain edge — the prior is predicted to HURT.
    Late = 2,
}

impl ReadinessBand {
    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::Early),
            1 => Some(Self::MidBand),
            2 => Some(Self::Late),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Early => "EARLY",
            Self::MidBand => "MID-BAND",
            Self::Late => "LATE",
        }
    }
}

/// The typed readiness refusals.
#[derive(Clone, Debug, PartialEq)]
pub enum ReadinessRefusal {
    /// Accuracy outside [0, 1] or non-finite.
    BadAccuracy { accuracy: f64 },
    /// No held-out queries.
    NoQueries,
    /// The concept's answer is not one token — a first-token argmax is not
    /// the concept's accuracy (qwen35 splits digits).
    MultiTokenAnswer { concept: &'static str },
    /// The artifact carries no T4 self-read rows for the concept.
    NoSelfRead { concept: &'static str },
    /// Exemplar count leaves no held-out query (or none at all).
    BadShots { shots: usize },
}

impl std::fmt::Display for ReadinessRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadAccuracy { accuracy } => {
                write!(f, "accuracy {accuracy} is not a finite value in [0, 1]")
            }
            Self::NoQueries => write!(f, "no held-out probe queries"),
            Self::MultiTokenAnswer { concept } => write!(
                f,
                "{concept}: the answer is multi-token under this tokenizer (qwen35 splits \
                 digits) — a first-token argmax is not the concept's accuracy; the readiness \
                 cell runs on the months concept only"
            ),
            Self::NoSelfRead { concept } => {
                write!(f, "{concept}: no T4 self-read rows in the artifact")
            }
            Self::BadShots { shots } => {
                write!(f, "{shots} shots leaves no held-out query (need 1..=131)")
            }
        }
    }
}

impl std::error::Error for ReadinessRefusal {}

/// The verdict: band + the loud negative-gain flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadinessVerdict {
    pub band: ReadinessBand,
    /// `band == Late` — the prior is predicted to HURT (paper: gain < 0
    /// above the capability edge). Rendered LOUD, never a quiet field.
    pub negative_gain_warning: bool,
}

/// The pure band law over a measured accuracy.
pub fn readiness_band(accuracy: f64) -> Result<ReadinessVerdict, ReadinessRefusal> {
    if !accuracy.is_finite() || !(0.0..=1.0).contains(&accuracy) {
        return Err(ReadinessRefusal::BadAccuracy { accuracy });
    }
    let band = if accuracy < MID_BAND_LOWER {
        ReadinessBand::Early
    } else if accuracy <= MID_BAND_UPPER {
        ReadinessBand::MidBand
    } else {
        ReadinessBand::Late
    };
    Ok(ReadinessVerdict {
        band,
        negative_gain_warning: band == ReadinessBand::Late,
    })
}

/// One month-offset probe item: `offset` months after `start` is `answer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MonthQuery {
    pub start: u8,
    pub offset: u8,
    pub answer: u8,
}

impl MonthQuery {
    pub fn new(start: u8, offset: u8) -> Self {
        Self {
            start,
            offset,
            answer: (start + offset) % 12,
        }
    }

    fn stem(&self) -> String {
        format!(
            "{} months after {} is",
            self.offset, MONTHS[self.start as usize]
        )
    }
}

/// The held-out month probe: `shots` exemplars (a deterministic draw on the
/// months probe digest) + every OTHER `(start, offset ∈ 1..=11)` pair as a
/// query, in ascending (start, offset) order.
pub fn month_offset_probe(
    shots: usize,
    months_probe_digest_hex: &str,
) -> Result<(Vec<MonthQuery>, Vec<MonthQuery>), ReadinessRefusal> {
    let mut all: Vec<MonthQuery> = (0..12u8)
        .flat_map(|s| (1..=11u8).map(move |o| MonthQuery::new(s, o)))
        .collect();
    if shots == 0 || shots >= all.len() {
        return Err(ReadinessRefusal::BadShots { shots });
    }
    let seed = u64::from_le_bytes(
        blake3::hash(months_probe_digest_hex.as_bytes()).as_bytes()[..8]
            .try_into()
            .expect("8 bytes"),
    ) ^ EXEMPLAR_SEED_TAG;
    let mut rng = SplitMix64(seed);
    // Partial Fisher–Yates: the first `shots` slots are the exemplars.
    for i in 0..shots {
        let j = i + (rng.next_u64() % (all.len() - i) as u64) as usize;
        all.swap(i, j);
    }
    let exemplars = all[..shots].to_vec();
    let mut queries = all[shots..].to_vec();
    queries.sort_by_key(|q| (q.start, q.offset));
    Ok((exemplars, queries))
}

/// The few-shot prompt for `q` (answer withheld; the next token is the
/// answer's space-prefixed month word).
pub fn month_prompt(exemplars: &[MonthQuery], q: &MonthQuery) -> String {
    let mut s = String::new();
    for e in exemplars {
        s.push_str(&format!("{} {}.\n", e.stem(), MONTHS[e.answer as usize]));
    }
    s.push_str(&q.stem());
    s
}

/// Restricted argmax over `candidates` (token ids) — first index on ties
/// (the Issue-940 strict rule). Returns the candidate INDEX.
pub fn restricted_argmax(logits: &[f32], candidates: &[usize]) -> usize {
    let mut best = 0usize;
    for (i, &t) in candidates.iter().enumerate().skip(1) {
        if logits[t] > logits[candidates[best]] {
            best = i;
        }
    }
    best
}

/// BLAKE3 over the probe set's canonical description (exemplars, queries,
/// every prompt's token sequence + candidate tokens) — the record's key.
pub fn query_set_digest(
    exemplars: &[MonthQuery],
    queries: &[MonthQuery],
    prompts: &[Vec<usize>],
    candidates: &[Vec<usize>],
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"CGEO-READY");
    for q in exemplars.iter().chain(queries) {
        h.update(&[q.start, q.offset, q.answer]);
    }
    for (p, c) in prompts.iter().zip(candidates) {
        h.update(&(p.len() as u64).to_le_bytes());
        for &t in p {
            h.update(&(t as u64).to_le_bytes());
        }
        for &t in c {
            h.update(&(t as u64).to_le_bytes());
        }
    }
    h.finalize().to_hex().to_string()
}

/// The measured probe outcome handed to [`build_readiness`].
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeOutcome {
    pub concept: Concept,
    pub shots: u8,
    pub n_queries: u32,
    pub n_correct: u32,
    pub query_digest_hex: String,
}

/// One readiness record (payload v2 trailing section).
#[derive(Clone, Debug, PartialEq)]
pub struct ReadinessRecord {
    pub concept: Concept,
    pub readout: ItemReadout,
    /// The depth the geometry evidence is read at: argmax held-out
    /// self-read CKA (first on ties — the non-degenerate T4 read).
    pub depth_frac_x1000: u32,
    pub layer: u16,
    pub shots: u8,
    pub n_queries: u32,
    pub n_correct: u32,
    pub cka_clean: f64,
    pub cka_floor: f64,
    pub self_cka: f64,
    pub self_floor: f64,
    pub verdict: ReadinessVerdict,
    pub query_digest_hex: String,
}

impl ReadinessRecord {
    pub fn accuracy(&self) -> f64 {
        self.n_correct as f64 / self.n_queries as f64
    }

    pub(crate) fn put(&self, b: &mut Vec<u8>) {
        b.push(self.concept.id());
        b.push(self.readout.id());
        b.extend_from_slice(&self.depth_frac_x1000.to_le_bytes());
        b.extend_from_slice(&self.layer.to_le_bytes());
        b.push(self.shots);
        b.extend_from_slice(&self.n_queries.to_le_bytes());
        b.extend_from_slice(&self.n_correct.to_le_bytes());
        for v in [
            self.cka_clean,
            self.cka_floor,
            self.self_cka,
            self.self_floor,
        ] {
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        b.push(self.verdict.band as u8);
        b.push(self.verdict.negative_gain_warning as u8);
        b.extend_from_slice(&(self.query_digest_hex.len() as u32).to_le_bytes());
        b.extend_from_slice(self.query_digest_hex.as_bytes());
    }

    /// Parse one record; the stored band/warning must AGREE with the law
    /// re-run on the stored counts — a tampered or retuned verdict refuses
    /// loud.
    pub(crate) fn parse(c: &mut Cursor<'_>) -> Result<Self> {
        let Some(concept) = Concept::from_id(c.u8()?) else {
            bail!("CGEO readiness: unknown concept id");
        };
        let Some(readout) = ItemReadout::from_id(c.u8()?) else {
            bail!("CGEO readiness: unknown readout id");
        };
        let depth_frac_x1000 = c.u32()?;
        let layer = c.u16()?;
        let shots = c.u8()?;
        let n_queries = c.u32()?;
        let n_correct = c.u32()?;
        let cka_clean = c.f64()?;
        let cka_floor = c.f64()?;
        let self_cka = c.f64()?;
        let self_floor = c.f64()?;
        let Some(band) = ReadinessBand::from_id(c.u8()?) else {
            bail!("CGEO readiness: unknown band id");
        };
        let warn = match c.u8()? {
            0 => false,
            1 => true,
            x => bail!("CGEO readiness: bad warning flag {x}"),
        };
        let query_digest_hex = c.string()?;
        if n_queries == 0 || n_correct > n_queries {
            bail!("CGEO readiness: counts {n_correct}/{n_queries} invalid");
        }
        let law = readiness_band(n_correct as f64 / n_queries as f64)?;
        if law.band != band || law.negative_gain_warning != warn {
            bail!(
                "CGEO readiness: stored verdict {} (warn {warn}) disagrees with the pinned law \
                 ({} warn {}) — tampered or silently retuned",
                band.label(),
                law.band.label(),
                law.negative_gain_warning
            );
        }
        Ok(Self {
            concept,
            readout,
            depth_frac_x1000,
            layer,
            shots,
            n_queries,
            n_correct,
            cka_clean,
            cka_floor,
            self_cka,
            self_floor,
            verdict: law,
            query_digest_hex,
        })
    }
}

/// Build the readiness record from the census rows + a measured probe.
pub fn build_readiness(artifact: &CgeoArtifact, probe: &ProbeOutcome) -> Result<ReadinessRecord> {
    if matches!(
        probe.concept,
        Concept::NumbersHelix3 | Concept::NumbersHelixN
    ) {
        return Err(ReadinessRefusal::MultiTokenAnswer {
            concept: probe.concept.label(),
        }
        .into());
    }
    if probe.n_queries == 0 {
        return Err(ReadinessRefusal::NoQueries.into());
    }
    let verdict = readiness_band(probe.n_correct as f64 / probe.n_queries as f64)?;
    let at = |kind: RowKind, frac: u32| {
        artifact
            .rows
            .iter()
            .find(|r| r.kind == kind && r.concept == probe.concept && r.depth_frac_x1000 == frac)
            .map(|r| r.cka)
            .unwrap_or(f64::NAN)
    };
    let mut peak: Option<&CgeoRow> = None;
    for r in artifact
        .rows
        .iter()
        .filter(|r| r.kind == RowKind::SelfRead && r.concept == probe.concept)
    {
        if peak.is_none_or(|p| r.cka > p.cka) {
            peak = Some(r);
        }
    }
    let Some(peak) = peak else {
        return Err(ReadinessRefusal::NoSelfRead {
            concept: probe.concept.label(),
        }
        .into());
    };
    let frac = peak.depth_frac_x1000;
    Ok(ReadinessRecord {
        concept: probe.concept,
        readout: peak.readout,
        depth_frac_x1000: frac,
        layer: peak.layer,
        shots: probe.shots,
        n_queries: probe.n_queries,
        n_correct: probe.n_correct,
        cka_clean: at(RowKind::Clean, frac),
        cka_floor: at(RowKind::ShuffledFloor, frac),
        self_cka: peak.cka,
        self_floor: at(RowKind::SelfReadShuffled, frac),
        verdict,
        query_digest_hex: probe.query_digest_hex.clone(),
    })
}

/// The provenance-interpolated zero-gain CKA: the straight line through the
/// paper's two noise-law endpoints crosses zero gain here (PROVENANCE note
/// only — two published points, a linear read between them, never a
/// verdict input).
pub fn provenance_zero_gain_cka() -> f64 {
    let [(c_hi, g_hi), (c_lo, g_lo)] = crate::target_geometry_census::PAPER_PROVENANCE;
    c_lo + (0.0 - g_lo) * (c_hi - c_lo) / (g_hi - g_lo)
}

/// The deterministic text block for one record (the LOUD warning included).
pub fn render_record(r: &ReadinessRecord) -> String {
    let mut out = format!(
        "  READINESS {} [{}]: accuracy {}/{} = {:.4} (chance {:.4}, {} shots, held-out) → {}\n\
         \x20   geometry @ depth {}.{:03} (layer {}): clean CKA {:.6} vs shuffled floor {:.6}; \
         held-out self-read {:.6} vs self-shuffled {:.6}\n\
         \x20   bands (PINNED, arXiv:2611.38504 via riir-train Research 509): EARLY < {:.2} ≤ MID-BAND ≤ {:.2} < LATE; \
         paper peak {:.0}–{:.0}% (+{:.1} pts) — PROVENANCE, not measured here\n\
         \x20   query set digest {}\n",
        r.concept.label(),
        r.readout.label(),
        r.n_correct,
        r.n_queries,
        r.accuracy(),
        1.0 / 12.0,
        r.shots,
        r.verdict.band.label(),
        r.depth_frac_x1000 / 1000,
        r.depth_frac_x1000 % 1000,
        r.layer,
        r.cka_clean,
        r.cka_floor,
        r.self_cka,
        r.self_floor,
        MID_BAND_LOWER,
        MID_BAND_UPPER,
        PAPER_PEAK_BAND.0 * 100.0,
        PAPER_PEAK_BAND.1 * 100.0,
        PAPER_PEAK_BAND.2,
        r.query_digest_hex,
    );
    out.push_str(&format!(
        "    PROVENANCE: a self-read target at CKA-to-clean {:.4} sits {} the paper-endpoint \
         line's zero-gain point {:.4} (linear read between two published points; not a verdict input)\n",
        r.self_cka,
        if r.self_cka >= provenance_zero_gain_cka() {
            "above"
        } else {
            "BELOW"
        },
        provenance_zero_gain_cka()
    ));
    if r.verdict.negative_gain_warning {
        out.push_str(&format!(
            "  ⚠⚠ NEGATIVE-GAIN WARNING: accuracy {:.4} > {:.2} — LATE band; the paper's inverted-U \
             law predicts a designed-manifold prior HURTS this checkpoint on this concept ⚠⚠\n",
            r.accuracy(),
            MID_BAND_UPPER
        ));
    }
    out
}

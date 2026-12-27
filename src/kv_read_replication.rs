//! Issue 1356 T7: the replication battery over the KVREAD2–6 payloads.
//!
//! Compares two canonical payloads of the SAME arm taken over different
//! context samples and classes every headline row by the paper's 1.5×
//! taxonomy (arXiv:2611.36917): replicates in sign and magnitude, same
//! sign but varying, or not replicated. Input is the payload text, so a
//! committed artifact can be re-adjudicated without the checkpoint.

/// Largest `max/min` magnitude ratio still classed as a replication.
pub const REPLICATION_RATIO: f64 = 1.5;
/// First token of the replication payload.
pub const KVREAD7_MAGIC: &str = "kvread7";

/// `key=value` tokens that identify a row (the rest are measurements).
const ID_KEYS: [&str; 4] = ["layer", "head", "reach", "kept"];
/// The headline measurements. `true` = a ratio, whose sign is its side of 1.
const HEADLINE: [(&str, bool); 9] = [
    ("overall", false),
    ("first_over_last", true),
    ("prev", false),
    ("first", false),
    ("lift", true),
    ("mean_nll", false),
    ("mean_dnll", false),
    ("hits", false),
    ("bits_per_byte", false),
];
/// Line kinds that carry headline rows. `induction_head` is absent: it runs
/// on the seeded known-answer corpus, which does not vary with the sample.
const ROW_KINDS: [&str; 6] = ["arm", "ratio", "text_head", "class", "overall", "band"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplicationClass {
    Replicates,
    SameSignVarying,
    NotReplicated,
}

impl ReplicationClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::Replicates => "replicates",
            Self::SameSignVarying => "same_sign_varying",
            Self::NotReplicated => "not_replicated",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReplicationRow {
    /// Row identity plus metric, e.g. `arm mask_zero reach=16 overall`.
    pub key: String,
    pub a: f64,
    pub b: f64,
    pub class: ReplicationClass,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReplicationReport {
    pub magic: String,
    pub digest_a: String,
    pub digest_b: String,
    pub rows: Vec<ReplicationRow>,
}

impl ReplicationReport {
    pub fn count(&self, class: ReplicationClass) -> usize {
        self.rows.iter().filter(|r| r.class == class).count()
    }
}

/// Class one pair of readings. An exact tie replicates (two exact-zero null
/// arms agree); a zero against a nonzero reading has no shared sign.
pub fn classify_pair(a: f64, b: f64, is_ratio: bool) -> ReplicationClass {
    if a == b {
        return ReplicationClass::Replicates;
    }
    let pivot = if is_ratio { 1.0 } else { 0.0 };
    if (a - pivot) * (b - pivot) <= 0.0 {
        return ReplicationClass::NotReplicated;
    }
    let (lo, hi) = (a.abs().min(b.abs()), a.abs().max(b.abs()));
    if hi <= lo * REPLICATION_RATIO {
        ReplicationClass::Replicates
    } else {
        ReplicationClass::SameSignVarying
    }
}

struct Parsed {
    magic: String,
    n: String,
    rows: Vec<(String, f64, bool)>,
}

fn parse_payload(text: &str) -> Result<Parsed, String> {
    let mut lines = text.lines();
    let mut header = lines.next().unwrap_or_default().split_whitespace();
    let magic = header.next().unwrap_or_default().to_string();
    if !matches!(
        magic.as_str(),
        "kvread2" | "kvread3" | "kvread4" | "kvread5" | "kvread6"
    ) {
        return Err(format!("replication: not a KVREAD2–6 payload: {magic:?}"));
    }
    let n = header
        .find_map(|t| t.strip_prefix("n="))
        .ok_or("replication: header carries no n=")?
        .to_string();
    let mut rows = Vec::new();
    let mut controls = false;
    for line in lines {
        let mut tokens = line.split_whitespace().peekable();
        let Some(kind) = tokens.next() else { continue };
        if matches!(kind, "controls" | "control") {
            if line.contains("FAIL") {
                return Err(format!("replication: input failed a control: {line}"));
            }
            controls = true;
        }
        if !ROW_KINDS.contains(&kind) {
            continue;
        }
        let mut id = kind.to_string();
        let mut metrics = Vec::new();
        for token in tokens {
            match token.split_once('=') {
                None => id = format!("{id} {token}"),
                Some((key, _)) if ID_KEYS.contains(&key) => id = format!("{id} {token}"),
                Some((key, value)) => {
                    let Some(&(_, is_ratio)) = HEADLINE.iter().find(|(name, _)| *name == key)
                    else {
                        continue;
                    };
                    if value == "NA" {
                        continue;
                    }
                    let v: f64 = value
                        .parse()
                        .map_err(|e| format!("replication: {token:?} in {line:?}: {e}"))?;
                    if !v.is_finite() {
                        return Err(format!("replication: non-finite {token:?} in {line:?}"));
                    }
                    metrics.push((key, v, is_ratio));
                }
            }
        }
        rows.extend(
            metrics
                .into_iter()
                .map(|(key, v, is_ratio)| (format!("{id} {key}"), v, is_ratio)),
        );
    }
    if rows.is_empty() || !controls {
        return Err(format!(
            "replication: torn {magic} payload ({} headline rows, controls line {})",
            rows.len(),
            if controls { "present" } else { "absent" }
        ));
    }
    Ok(Parsed { magic, n, rows })
}

/// Pair two payloads row by row. Refuses payloads of different arms, windows
/// or row sets: a row present on one side only is a changed instrument.
pub fn replicate(a: &str, b: &str) -> Result<ReplicationReport, String> {
    let (pa, pb) = (parse_payload(a)?, parse_payload(b)?);
    if (&pa.magic, &pa.n) != (&pb.magic, &pb.n) {
        return Err(format!(
            "replication: {} n={} vs {} n={}",
            pa.magic, pa.n, pb.magic, pb.n
        ));
    }
    if pa.rows.len() != pb.rows.len() {
        return Err(format!(
            "replication: {} vs {} headline rows",
            pa.rows.len(),
            pb.rows.len()
        ));
    }
    let rows = pa
        .rows
        .into_iter()
        .zip(pb.rows)
        .map(|((key, a, is_ratio), (key_b, b, _))| {
            if key != key_b {
                return Err(format!("replication: row {key:?} vs {key_b:?}"));
            }
            let class = classify_pair(a, b, is_ratio);
            Ok(ReplicationRow { key, a, b, class })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ReplicationReport {
        magic: pa.magic,
        digest_a: blake3::hash(a.as_bytes()).to_hex().to_string(),
        digest_b: blake3::hash(b.as_bytes()).to_hex().to_string(),
        rows,
    })
}

/// The fixed-precision payload; the caller pins its BLAKE3.
pub fn replication_canonical_payload(r: &ReplicationReport) -> String {
    let mut s = format!(
        "{KVREAD7_MAGIC} arm={} bar={REPLICATION_RATIO:.3} a={} b={}\n",
        r.magic, r.digest_a, r.digest_b
    );
    for row in &r.rows {
        s.push_str(&format!(
            "row {} a={:.9} b={:.9} class={}\n",
            row.key,
            row.a,
            row.b,
            row.class.label()
        ));
    }
    s.push_str(&format!(
        "tally rows={} replicates={} same_sign_varying={} not_replicated={}\n",
        r.rows.len(),
        r.count(ReplicationClass::Replicates),
        r.count(ReplicationClass::SameSignVarying),
        r.count(ReplicationClass::NotReplicated)
    ));
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use ReplicationClass::{NotReplicated, Replicates, SameSignVarying};

    const A: &str = "kvread3 n=8 fa=3:7 kept=1 plain_nll=4.0\n\
        control selfmap=EXACT null=EXACT\n\
        arm keep_last kept=1 overall=8.0 bands=1:2:3:4 events=8\n\
        arm keep_first kept=1 overall=-2.0 bands=1:2:3:4 events=8\n\
        ratio kept=1 first_over_last=0.25\n\
        paper_pair m=1 first=2 last=1 ratio=0.5\n";

    #[test]
    fn classes_at_and_past_the_bar() {
        for (a, b, ratio, want) in [
            (1.0, 1.5, false, Replicates),
            (1.5, 1.0, false, Replicates),
            (-1.0, -1.5, false, Replicates),
            (1.0, 1.500001, false, SameSignVarying),
            (1.0, -1.0, false, NotReplicated),
            (0.0, 0.0, false, Replicates),
            (0.0, 1e-9, false, NotReplicated),
            // A ratio's sign is its side of 1, however close the magnitudes.
            (0.95, 1.05, true, NotReplicated),
            (0.95, 1.05, false, Replicates),
            (1.0, 1.05, true, NotReplicated),
            (2.0, 2.5, true, Replicates),
            (0.2, 0.9, true, SameSignVarying),
        ] {
            assert_eq!(classify_pair(a, b, ratio), want, "{a} {b} {ratio}");
        }
    }

    #[test]
    fn self_copy_is_all_replicates() {
        let r = replicate(A, A).unwrap();
        assert_eq!(r.rows.len(), 3);
        assert_eq!(r.count(Replicates), 3);
        assert_eq!(r.digest_a, r.digest_b);
    }

    #[test]
    fn rows_are_keyed_and_classed() {
        let b = A
            .replace("overall=8.0", "overall=20.0")
            .replace("overall=-2.0", "overall=2.0")
            .replace("first_over_last=0.25", "first_over_last=0.3");
        let r = replicate(A, &b).unwrap();
        let got: Vec<_> = r.rows.iter().map(|x| (x.key.as_str(), x.class)).collect();
        assert_eq!(
            got,
            [
                ("arm keep_last kept=1 overall", SameSignVarying),
                ("arm keep_first kept=1 overall", NotReplicated),
                ("ratio kept=1 first_over_last", Replicates),
            ]
        );
        let p = replication_canonical_payload(&r);
        assert!(p.starts_with("kvread7 arm=kvread3 bar=1.500 "));
        assert!(p.ends_with("tally rows=3 replicates=1 same_sign_varying=1 not_replicated=1\n"));
    }

    #[test]
    fn refuses_mismatched_failed_and_torn_inputs() {
        for (why, b) in [
            ("arm", A.replace("kvread3", "kvread4")),
            ("window", A.replace("n=8", "n=9")),
            ("identity payload", A.replace("kvread3", "kvread1")),
            ("row set", A.replace("arm keep_first", "arm other")),
            ("missing row", A.replace("ratio kept", "note kept")),
            ("failed control", A.replace("null=EXACT", "null=FAIL")),
            ("no controls", A.replace("control ", "note ")),
            ("not a number", A.replace("overall=8.0", "overall=x")),
            ("non-finite", A.replace("overall=8.0", "overall=NaN")),
            ("empty", String::new()),
        ] {
            assert!(replicate(A, &b).is_err(), "{why} was accepted");
        }
    }
}

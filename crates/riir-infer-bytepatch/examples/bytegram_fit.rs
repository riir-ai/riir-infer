//! The bytegram fit driver (Issue 1349) — fits the correction table
//! out-of-tree by the engramer-rs mass-balance method and writes the
//! canonical `BYTGRAM1` artifact. OFFLINE by construction: never a serving
//! path, never linked into the runtime bins.
//!
//! Corpus intake: the vibe miss-corpus dump (`vibe_miss_corpus.txt`, the
//! 48-byte-row writer example's format — riir-ai Issue 1330 T1, corpus
//! BLAKE3 pinned in its manifest). Rows are split by the corpus's own rule
//! (`SPLIT_RULE`: row_index % 10 == 7 -> test); ONLY train rows enter the
//! fit — the leakage fence (the frozen test split shares no row with the
//! fit epoch). Row parse: the last non-zero byte is the gold class byte
//! (control codes 0x01..=0x05 never occur in the UTF-8 utterance text),
//! everything before it is the miss utterance.
//!
//! Fit (transcribed, provenance below): for every train row and every
//! suffix order k in `--min-order..=--max-order`, the utterance's last-k
//! bytes count toward the gold class. Each context's counts normalize to an
//! empirical distribution f over the classifier's OUTPUT class space (the
//! corpus's CLASS_MAP, 5 command classes) and the row weights are the
//! uniform-reference mass-balance solve (`uniform_into`): log-space weights
//! within an L1 ball around uniform, so ambiguous contexts (the corpus has
//! many — measured: order-2 suffixes collide ~35%) clamp weak and pure
//! contexts clamp strong. Contexts under `--min-count` skip entirely — the
//! engramer singleton law (a singleton context compiles to a
//! uniform-weight row, which is prior noise, not a correction).
//!
//! Provenance: `uniform_into` + the solve structure are TRANSCRIBED from
//! `engramer-rs/src/lib.rs` (`Memory::fit` / `compile`, MIT, the reflex
//! i146 corrections lane's method) — the shared-kernel option was closed
//! NEGATIVE VALUE by the i1349 verdict (scope fence E2), transcription with
//! provenance is the house pattern. The reference-backed residual arm
//! (`residual()` there) is deliberately NOT transcribed yet: out-of-tree
//! the host classifier's scores are unavailable; the uniform-reference
//! posture is the honest v1 and the value cell reads it as-is.
//!
//! Usage:
//!
//! ```sh
//! cargo run --release -p riir-infer-bytepatch --features bytegram \
//!   --example bytegram_fit -- <corpus.txt> <out.bytgram> \
//!   [--min-order 1] [--max-order 7] [--l1 0.10] [--min-count 2]
//! ```

use riir_infer_bytepatch::blake3;
use riir_infer_bytepatch::bytegram::{BytegramBuilder, BytegramTable, RowEntry, Verdict};

use std::path::PathBuf;
use std::process::ExitCode;

/// The corpus row contract (the writer example's, do not deviate).
const ROW_LEN: usize = 48;
/// The corpus's own split rule — re-stated here and asserted against the
/// manifest the writer emits (the fence is the fit reading train rows only).
const SPLIT_RULE: &str = "row_index % 10 == 7 -> test";
const TEST_MOD: usize = 7;

/// TRANSCRIBED from engramer-rs `uniform_into` (MIT) — the
/// uniform-reference mass-balance: solve the per-token log-weights within
/// the L1 ball so the corrected mixture matches the empirical distribution.
/// Only OBSERVED tokens carry weights (unobserved classes stand at the
/// host's own score — the engramer lookup contract).
fn uniform_into(f: &[(u32, f64)], vocab: usize, l1: f64, out: &mut Vec<RowEntry>) {
    let l = l1;
    let v = vocab;
    let free = v - f.iter().filter(|p| p.1 > l).count();
    let mut a = f.iter().map(|p| p.1.min(l)).sum::<f64>() / free.max(1) as f64;
    if free == 0 || f.iter().any(|&(_, x)| (x > l && x - l < a) || x + l < a) {
        let (mut lo, mut hi) = (l / v as f64, 1.0_f64);
        for _ in 0..52 {
            let m = lo.sqrt() * hi.sqrt();
            let mass = (v - f.len()) as f64 * m
                + f.iter().map(|&(_, x)| m.clamp(x - l, x + l)).sum::<f64>();
            if mass < 1. { lo = m } else { hi = m }
        }
        a = hi;
    }
    out.extend(f.iter().filter_map(|&(t, x)| {
        let w = a.clamp(x - l, x + l).ln() - a.ln();
        (w.abs() >= 1e-12).then_some(RowEntry {
            class: t,
            weight: w as f32,
        })
    }));
}

/// Split the row into (utterance, gold class). The last non-zero byte is
/// the class byte; the utterance is everything before it.
fn parse_row(row: &[u8]) -> Option<(&[u8], u32)> {
    let end = row.iter().rposition(|&b| b != 0)?;
    let class = *row.get(end)?;
    if !(0x01..=0x05).contains(&class) {
        return None;
    }
    Some((&row[..end], class as u32))
}

struct Args {
    corpus: PathBuf,
    out: PathBuf,
    min_order: u8,
    max_order: u8,
    l1: f64,
    min_count: u64,
    /// The shuffled-suffix control (Issue 1349's mandatory control): when
    /// set, the fitted rows' SUFFIX KEYS are deterministically permuted
    /// with this SplitMix64 seed before building — same counts, same
    /// entries, different keys. The cell's gain must vanish under it.
    shuffle_key_seed: Option<u64>,
}

fn parse_args() -> Option<Args> {
    let mut it = std::env::args().skip(1);
    let corpus = PathBuf::from(it.next()?);
    let out = PathBuf::from(it.next()?);
    let mut a = Args {
        corpus,
        out,
        min_order: 1,
        max_order: 7,
        l1: 0.10,
        min_count: 2,
        shuffle_key_seed: None,
    };
    while let Some(flag) = it.next() {
        let mut val =
            |name: &str| -> Option<String> { if flag == name { it.next() } else { None } };
        if let Some(v) = val("--min-order") {
            a.min_order = v.parse().ok()?;
        } else if let Some(v) = val("--max-order") {
            a.max_order = v.parse().ok()?;
        } else if let Some(v) = val("--l1") {
            a.l1 = v.parse().ok()?;
        } else if let Some(v) = val("--min-count") {
            a.min_count = v.parse().ok()?;
        } else {
            let v = val("--shuffle-key-seed")?;
            a.shuffle_key_seed = Some(v.parse().ok()?);
        }
    }
    Some(a)
}

fn verify_mode() -> ExitCode {
    let mut it = std::env::args().skip(2);
    let (Some(corpus_path), Some(artifact_path)) =
        (it.next().map(PathBuf::from), it.next().map(PathBuf::from))
    else {
        eprintln!("usage: bytegram_fit --verify <corpus.txt> <artifact.bytgram>");
        return ExitCode::from(2);
    };
    let Ok(artifact_bytes) = std::fs::read(&artifact_path) else {
        eprintln!("cannot read {:?}", artifact_path);
        return ExitCode::from(1);
    };
    let digest = blake3::hex(&blake3::hash(&artifact_bytes));
    // The REAL intake (size -> digest -> format): the pin rides the receipt.
    let table =
        match BytegramTable::from_verified(&artifact_bytes, &digest, artifact_bytes.len() as u64) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("artifact refuses: {e:?}");
                return ExitCode::from(1);
            }
        };
    let Ok(bytes) = std::fs::read(&corpus_path) else {
        eprintln!("cannot read {:?}", corpus_path);
        return ExitCode::from(1);
    };
    let mut top_match = 0usize;
    let mut declined = 0usize;
    let mut applied = 0usize;
    let mut gold_in_row = 0usize;
    let mut test_rows = 0usize;
    for (index, row) in bytes.chunks(ROW_LEN).enumerate() {
        if index % 10 != TEST_MOD {
            continue; // the fence cuts BOTH ways: verify reads test rows only
        }
        let Some((utterance, gold)) = parse_row(row) else {
            continue;
        };
        test_rows += 1;
        let mut logits = [0f32; 5];
        match table.apply(&mut logits, utterance) {
            Ok(Verdict::Declined) => declined += 1,
            Ok(Verdict::Applied { .. }) => {
                applied += 1;
                let top = (0..5)
                    .max_by(|a, b| logits[*a].total_cmp(&logits[*b]))
                    .unwrap();
                if top as u32 + 1 == gold {
                    top_match += 1;
                }
                if logits[gold as usize - 1] > 0.0 {
                    gold_in_row += 1;
                }
            }
            Err(e) => {
                eprintln!("apply refuses: {e:?}");
                return ExitCode::from(1);
            }
        }
    }
    println!("bytegram verify smoke (held-out test rows only)");
    println!(
        "  artifact blake3 {digest}, {} rows {} entries",
        table.rows(),
        table.entries()
    );
    println!("  test rows: {test_rows} — applied {applied} (declined {declined})");
    println!(
        "  applied: top-class matches gold {top_match} ({:.1}%), gold carries mass {gold_in_row}",
        if applied > 0 {
            top_match as f64 / applied as f64 * 100.0
        } else {
            0.0
        }
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    // --verify mode: the smoke read — load the artifact through the REAL
    // runtime intake and walk the HELD-OUT test rows only, reporting how
    // often the applied correction's top class matches the gold class and
    // the decline rate. This is a snapshot, never the value cell (that is
    // the paired LB95 one-frozen-read harness, host-in-the-loop).
    if std::env::args().nth(1) == Some("--verify".to_string()) {
        return verify_mode();
    }
    let Some(args) = parse_args() else {
        eprintln!(
            "usage: bytegram_fit <corpus.txt> <out.bytgram> [--min-order N] [--max-order N] [--l1 F] [--min-count N]\n       bytegram_fit --verify <corpus.txt> <artifact.bytgram>"
        );
        return ExitCode::from(2);
    };
    fit(args)
}

fn fit(args: Args) -> ExitCode {
    if args.min_order == 0 || args.min_order > args.max_order {
        eprintln!("refusing: need 1 <= min_order <= max_order");
        return ExitCode::from(2);
    }
    let Ok(bytes) = std::fs::read(&args.corpus) else {
        eprintln!("cannot read {:?}", args.corpus);
        return ExitCode::from(1);
    };
    if bytes.len() % ROW_LEN != 0 {
        eprintln!(
            "corpus size {} is not a multiple of the 48-byte row contract",
            bytes.len()
        );
        return ExitCode::from(1);
    }
    let rows: Vec<&[u8]> = bytes.chunks(ROW_LEN).collect();
    let total = rows.len();
    let corpus_digest = blake3::hex(&blake3::hash(&bytes));

    // The leakage fence: ONLY train rows enter the fit.
    let mut fit_rows = 0usize;
    let mut test_rows_skipped = 0usize;
    let mut parse_failures = 0usize;
    // (order, suffix bytes) -> [count; 5] over the CLASS_MAP class space.
    let mut counts: std::collections::HashMap<(u8, Vec<u8>), [u64; 5]> =
        std::collections::HashMap::new();
    let mut rows_covered = 0usize;
    for (index, row) in rows.iter().enumerate() {
        if index % 10 == TEST_MOD {
            test_rows_skipped += 1;
            continue;
        }
        let Some((utterance, class)) = parse_row(row) else {
            parse_failures += 1;
            continue;
        };
        fit_rows += 1;
        let mut touched = false;
        for order in args.min_order..=args.max_order {
            if utterance.len() < order as usize {
                continue;
            }
            let suffix = &utterance[utterance.len() - order as usize..];
            let slot = counts.entry((order, suffix.to_vec())).or_default();
            slot[class as usize - 1] += 1;
            touched = true;
        }
        if touched {
            rows_covered += 1;
        }
    }
    if parse_failures != 0 {
        eprintln!("refusing: {parse_failures} rows failed the row contract parse");
        return ExitCode::from(1);
    }

    // Mass-balance per context (transcribed solve), min-count floor first.
    let class_count = 5u32; // CLASS_MAP: goto/attack/pickup/flee/stop
    let mut builder = BytegramBuilder::new(class_count);
    let mut contexts_kept = 0usize;
    let mut contexts_floored = 0usize;
    let mut entries_total = 0usize;
    let mut sorted: Vec<_> = counts.into_iter().collect();
    sorted.sort();
    // The mandatory control: deterministically permute the suffix KEYS
    // within each order class (same counts, same entries, broken
    // key→entry association). SplitMix64 transcription (the corpus's own
    // PRNG, the V8-derived constants) — fixed seed, no platform RNG.
    if let Some(seed) = args.shuffle_key_seed {
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        };
        let mut by_order: std::collections::BTreeMap<u8, Vec<usize>> = Default::default();
        for (i, ((order, _), _)) in sorted.iter().enumerate() {
            by_order.entry(*order).or_default().push(i);
        }
        for (_, idxs) in by_order {
            // Shuffle the group's KEYS (Fisher–Yates, the corpus's own
            // SplitMix64 constants), then re-key each row from the shuffled
            // list — same entries, broken key→entry association. Reading
            // and writing through the same index permutation is the
            // identity (measured: the first draft produced the unshuffled
            // blake3 verbatim), so the KEYS move, never the indices.
            let mut keys: Vec<(u8, Vec<u8>)> = idxs.iter().map(|&i| sorted[i].0.clone()).collect();
            let n = keys.len();
            for i in (1..n).rev() {
                let j = (next() as usize) % (i + 1);
                keys.swap(i, j);
            }
            for (slot, &row_i) in idxs.iter().enumerate() {
                sorted[row_i].0 = keys[slot].clone();
            }
        }
        sorted.sort();
    }
    for ((order, suffix), tally) in sorted {
        let total_count: u64 = tally.iter().sum();
        if total_count < args.min_count {
            contexts_floored += 1;
            continue;
        }
        let mut f: Vec<(u32, f64)> = tally
            .iter()
            .enumerate()
            .filter(|(_, c)| **c > 0)
            // The table's class space is the classifier's 0-based output
            // index; the corpus's class byte is 1-based (0x01..=0x05).
            .map(|(i, &c)| (i as u32, c as f64 / total_count as f64))
            .collect();
        f.sort_unstable_by_key(|p| p.0);
        if f.len() == 1 {
            // A single observed class is a pure context — still fit through
            // the solve (the L1 clamp bounds its strength; no special case).
        }
        let mut entries = Vec::new();
        uniform_into(&f, class_count as usize, args.l1, &mut entries);
        if entries.is_empty() {
            contexts_floored += 1;
            continue;
        }
        entries_total += entries.len();
        contexts_kept += 1;
        if let Err(e) = builder.insert(order, &suffix, entries) {
            eprintln!("refusing: builder rejected order-{order} row: {e}");
            return ExitCode::from(1);
        }
    }

    let table: BytegramTable = match builder.finish(args.max_order) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("refusing: {e}");
            return ExitCode::from(1);
        }
    };
    let artifact = table.encode();
    let digest = blake3::hex(&table.digest());
    assert_eq!(blake3::hex(&blake3::hash(&artifact)), digest);
    if std::fs::write(&args.out, &artifact).is_err() {
        eprintln!("cannot write {:?}", args.out);
        return ExitCode::from(1);
    }

    // Receipt — the fit epoch's provenance (artifact blake3, corpus blake3,
    // the split rule, the fence counts). One frozen read consumes this.
    println!("bytegram fit receipt");
    println!("  corpus: {} rows, blake3 {corpus_digest}", total);
    println!(
        "  split: {SPLIT_RULE} — train {fit_rows} fitted, {test_rows_skipped} test rows EXCLUDED (leakage fence)"
    );
    println!("  rows covered by >=1 context: {rows_covered}");
    println!("  orders {}..={}", args.min_order, args.max_order);
    println!("  l1 {} min_count {}", args.l1, args.min_count);
    println!(
        "  contexts: kept {contexts_kept} (floored {contexts_floored}), entries {entries_total}"
    );
    println!(
        "  artifact: {} rows {} entries, {} bytes, blake3 {digest}",
        table.rows(),
        table.entries(),
        artifact.len()
    );
    println!("  wrote {}", args.out.display());
    ExitCode::SUCCESS
}

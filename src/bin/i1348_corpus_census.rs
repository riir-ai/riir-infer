//! Issue 1348 T1/T2 — corpus-fit suffix-table census for the league
//! specdec lane (Research 716 F1's speed-side question).
//!
//! Machinery and posture are reused verbatim from the Bench 895 driver
//! (`rollout_history_probe.rs`: the league GGUF, the CPU reference
//! forward, the plan-461 prompt grid, master seed `0x1122`, the greedy
//! determinism control). Bins cannot cross-import, so the forward
//! machinery is copied; the greedy control pins any drift loud.
//!
//! ONE arm is added (the issue's whole delta over Bench 895): a suffix
//! table fit OFFLINE from the static T5.4 chat corpus by the out-of-tree
//! `../engramer-rs` checkout (`examples/fit_export.rs`, fit config
//! min=1 max=8 l1=0.05 min_count=1, league tokenizer, no cargo dep on
//! this side). Lookup EXCLUDES in-context table mixing per the issue:
//! the table is static, purely corpus-derived — the request's own tokens
//! are never recorded into it (the 895 history arm's channel is absent
//! by construction). The committed prefix (prompt + generated) is used
//! ONLY as the lookup key, exactly the matching surface
//! `measure_alpha_seeded` gives its history arm (the prompt tail
//! participates on both sides there).
//!
//! A greedy draft consumes the TOP token per row (Research 716: the
//! mass-balance fit is monotone in the stored weight, since the row's
//! scalar `a` cancels in log(p_i/a)); informative-row fall-through is
//! the longest-suffix scan itself. Two reads per target:
//!   - Read A (row-native, K=1): draft = matched row's top token.
//!   - Read B (chained, K=2): draft = [top(prefix), top(prefix+top)] —
//!     the family's K=2 shape, the GENEROUS posture: the K=2 breakeven
//!     (alpha >= 0.58, `ngram_drafter.rs` module doc) is the family's
//!     stated bar AND the easier one (chain economics: E[commit] =
//!     1 + alpha + alpha^2 at K=2 vs 1 + alpha at K=1). The T2 early
//!     exit applies the bar to Read B; Read A is reported for the
//!     distribution.
//!
//! TRUE acceptance (the Bench-696 lesson): drafts match the TARGET's own
//! token stream, never a corpus proxy. Held-out posture: the census
//! prompts are the Bench 895 arithmetic grid — domain-disjoint from the
//! chat corpus by construction.
//!
//! Usage:
//!   cargo run --release --features deltanet_ternary_inference,bonsai2_hadamard \
//!     --bin i1348_corpus_census -- --gguf ../riir-train/data/Ternary-Bonsai-2-27B-PQ2_0.gguf \
//!     --table .raw/issue1348/table.bin [--max-new 96] [--seed 0x1122] [--out .raw/issue1348]

use anyhow::Context;
use riir_infer_core::deltanet::{
    HybridCache, HybridForwardScratch, QwenDeltaNetTernaryWeights, forward_qwen_deltanet_ternary,
};
use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_ternary_weights_gguf};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::types::Config;
use std::collections::HashMap;
use std::path::PathBuf;

/// The K=2 breakeven bar from the family's own module doc
/// (`ngram_drafter.rs`): net-positive only at alpha >= 0.58 for K=2.
const BREAKEVEN_ALPHA_K2: f64 = 0.58;

struct Args {
    gguf: PathBuf,
    table: PathBuf,
    max_new: usize,
    seed: u64,
    out: PathBuf,
}

fn parse_args() -> anyhow::Result<Args> {
    let args: Vec<String> = std::env::args().collect();
    let mut a = Args {
        gguf: PathBuf::new(),
        table: PathBuf::new(),
        max_new: 96,
        seed: 0x1122,
        out: PathBuf::from(".raw/issue1348"),
    };
    let mut i = 1;
    while i < args.len() {
        let name: &str = &args[i];
        let value = || args[i + 1].clone();
        match name {
            "--gguf" => a.gguf = value().into(),
            "--table" => a.table = value().into(),
            "--max-new" => a.max_new = value().parse()?,
            "--seed" => a.seed = value().parse()?,
            "--out" => a.out = value().into(),
            _ => anyhow::bail!("unknown arg {name} (see the module doc)"),
        }
        i += 2;
    }
    anyhow::ensure!(
        !a.gguf.as_os_str().is_empty() && !a.table.as_os_str().is_empty(),
        "--gguf and --table are required"
    );
    anyhow::ensure!(a.max_new > 4, "max-new must exceed a handful of tokens");
    Ok(a)
}

// ── the corpus suffix table (the census's ONE added arm) ──────────────

/// Binary layout (written by ../engramer-rs examples/fit_export.rs):
/// u32 min_order, u32 max_order, u64 row_count, then per row:
/// u8 key_len, key_len × u32 LE key, u32 row_len,
/// row_len × (u32 token LE, u32 weight-bits LE).
struct CorpusTable {
    min_order: usize,
    max_order: usize,
    rows: HashMap<Vec<u32>, Vec<(u32, f32)>>,
}

impl CorpusTable {
    fn load(path: &PathBuf, vocab_size: usize) -> anyhow::Result<(Self, String)> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let digest = blake3::hash(&bytes).to_string();
        let mut pos = 0usize;
        let take_u32 = |pos: &mut usize| -> anyhow::Result<u32> {
            let s = *pos;
            anyhow::ensure!(s + 4 <= bytes.len(), "table truncated (u32 at {s})");
            *pos += 4;
            Ok(u32::from_le_bytes(bytes[s..s + 4].try_into()?))
        };
        let take_u64 = |pos: &mut usize| -> anyhow::Result<u64> {
            let s = *pos;
            anyhow::ensure!(s + 8 <= bytes.len(), "table truncated (u64 at {s})");
            *pos += 8;
            Ok(u64::from_le_bytes(bytes[s..s + 8].try_into()?))
        };
        let min_order = take_u32(&mut pos)? as usize;
        let max_order = take_u32(&mut pos)? as usize;
        let row_count = take_u64(&mut pos)?;
        let mut rows = HashMap::with_capacity(row_count.min(64) as usize * 2);
        for _ in 0..row_count {
            anyhow::ensure!(pos < bytes.len(), "table truncated (row header)");
            let key_len = bytes[pos] as usize;
            pos += 1;
            anyhow::ensure!(pos + key_len * 4 <= bytes.len(), "table truncated (key)");
            let mut key = Vec::with_capacity(key_len);
            for c in bytes[pos..pos + key_len * 4].as_chunks::<4>().0 {
                key.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            pos += key_len * 4;
            let row_len = take_u32(&mut pos)? as usize;
            anyhow::ensure!(
                pos + row_len * 8 <= bytes.len(),
                "table truncated (row body)"
            );
            let mut row = Vec::with_capacity(row_len);
            for _ in 0..row_len {
                let token = take_u32(&mut pos)?;
                let bits = take_u32(&mut pos)?;
                let weight = f32::from_bits(bits);
                anyhow::ensure!(
                    (token as usize) < vocab_size,
                    "table token {token} out of vocab {vocab_size} — cross-vocab table refused"
                );
                anyhow::ensure!(weight.is_finite(), "table weight not finite");
                row.push((token, weight));
            }
            rows.insert(key, row);
        }
        anyhow::ensure!(
            pos == bytes.len(),
            "trailing bytes in table ({pos}/{})",
            bytes.len()
        );
        Ok((
            Self {
                min_order,
                max_order,
                rows,
            },
            digest,
        ))
    }

    /// The matched row for the committed prefix: longest suffix in
    /// [min_order, max_order] present in the table (LONG→SHORT scan —
    /// informative-row fall-through is this scan itself).
    fn lookup_row(&self, prefix: &[u32]) -> Option<&[(u32, f32)]> {
        if prefix.is_empty() {
            return None;
        }
        let hi = self.max_order.min(prefix.len());
        if hi < self.min_order {
            return None;
        }
        let mut order = hi;
        loop {
            let key = &prefix[prefix.len() - order..];
            if let Some(row) = self.rows.get(key) {
                return Some(row);
            }
            if order == self.min_order {
                return None;
            }
            order -= 1;
        }
    }

    /// The row's greedy draft: highest weight, tie → lowest token id
    /// (pinned; the fit is monotone in weight per row, so this is the
    /// mass-balance distribution's argmax).
    fn top_token(&self, prefix: &[u32]) -> Option<u32> {
        let row = self.lookup_row(prefix)?;
        let mut best = row[0];
        for &(t, w) in row.iter().skip(1) {
            if w > best.1 || (w == best.1 && t < best.0) {
                best = (t, w);
            }
        }
        Some(best.0)
    }
}

/// One acceptance measurement of the corpus drafter on one target stream.
#[derive(Clone, Copy, Default)]
struct AlphaRead {
    target_len: usize,
    cycles: usize,
    drafted_total: usize,
    accepted_total: usize,
    alpha: f64,
    tokens_per_forward: f64,
}

/// The verify-cycle walk, shared by both reads (the 895 estimator's
/// semantics with the corpus row as the draft source): accepted = common
/// prefix of draft vs the target's remaining tokens; the cycle commits
/// accepted + 1 tokens (the +1 forced correction every chain-verify
/// cycle pays).
fn measure_corpus(table: &CorpusTable, seed: &[u32], target: &[u32], chained: bool) -> AlphaRead {
    let mut read = AlphaRead::default();
    if target.is_empty() {
        return read;
    }
    let mut committed: Vec<u32> = seed.to_vec();
    committed.reserve(target.len());
    let mut pos = 0usize;
    while pos < target.len() {
        committed.truncate(seed.len() + pos);
        let mut drafted: Vec<u32> = Vec::with_capacity(2);
        if let Some(t1) = table.top_token(&committed) {
            drafted.push(t1);
            if chained {
                committed.push(t1);
                if let Some(t2) = table.top_token(&committed) {
                    drafted.push(t2);
                }
                committed.truncate(seed.len() + pos);
            }
        }
        let accepted = drafted
            .iter()
            .zip(target[pos..].iter())
            .take_while(|(d, t)| d == t)
            .count();
        read.drafted_total += drafted.len();
        read.accepted_total += accepted;
        read.cycles += 1;
        pos += accepted + 1;
    }
    read.target_len = target.len();
    read.alpha = if read.drafted_total == 0 {
        0.0
    } else {
        f64::from(read.accepted_total as u32) / f64::from(read.drafted_total as u32)
    };
    read.tokens_per_forward = f64::from(target.len() as u32) / f64::from(read.cycles.max(1) as u32);
    read
}

// ── forward machinery copied verbatim from rollout_history_probe.rs ───

const TEMPLATE: &str = "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n";

const PROBLEM_SEEDS: [(&str, i64, i64); 4] = [
    (
        "Nadia has {a} marbles. She buys {b} more bags with 6 marbles each, then gives 9 away. How many marbles does she have now? End with `Answer: <number>`",
        24,
        3,
    ),
    (
        "A crate holds {a} bottles. {b} full crates are delivered, then 17 bottles break. How many bottles are there? End with `Answer: <number>`",
        12,
        5,
    ),
    (
        "Liam walks {a} meters, then {b} times that distance again, then 15 meters back. How far is he from the start? End with `Answer: <number>`",
        40,
        2,
    ),
    (
        "A printer outputs {a} pages per minute for {b} minutes, then jams for 4 minutes. How many pages did it print? End with `Answer: <number>`",
        18,
        7,
    ),
];

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

fn sample_token(logits: &[f32], temp: f32, rng: &mut SplitMix64) -> usize {
    if temp <= 1e-4 {
        let mut best = 0usize;
        for (i, l) in logits.iter().enumerate() {
            if *l > logits[best] {
                best = i;
            }
        }
        return best;
    }
    let inv = 1.0_f64 / f64::from(temp);
    let mut max = f32::NEG_INFINITY;
    for l in logits {
        if *l > max {
            max = *l;
        }
    }
    let mut total = 0f64;
    for l in logits {
        total += (f64::from(*l - max) * inv).exp();
    }
    let pick = rng.next_f64() * total;
    let mut acc = 0f64;
    for (i, l) in logits.iter().enumerate() {
        acc += (f64::from(*l - max) * inv).exp();
        if acc >= pick {
            return i;
        }
    }
    logits.len() - 1
}

struct ProbeCtx {
    config: Config,
    weights: QwenDeltaNetTernaryWeights,
    tok: BpeTokenizer,
    rope: RopeFreqTable,
}

impl ProbeCtx {
    fn sample(
        &self,
        prompt: &str,
        max_new: usize,
        temp: f32,
        seed: u64,
    ) -> anyhow::Result<Vec<usize>> {
        let prompt_ids: Vec<usize> = self.tok.encode(prompt);
        let end_id: usize = self
            .tok
            .encode("<|im_end|>")
            .first()
            .copied()
            .unwrap_or(151_645);
        let mut cache = HybridCache::with_layer_types_bounded(
            &self.config,
            &self.weights.layer_types,
            prompt_ids.len() + max_new + 2,
        );
        let mut scratch = HybridForwardScratch::new(&self.config);
        let mut x = vec![0.0f32; self.config.vocab_size.max(self.config.n_embd)];
        let mut rng = SplitMix64(seed);
        let mut ids = prompt_ids.clone();
        for _step in 0..max_new {
            let last_token = *ids.last().expect("non-empty ids");
            let logits = forward_qwen_deltanet_ternary(
                &mut x,
                &self.weights,
                &mut cache,
                last_token,
                ids.len() - 1,
                &self.config,
                &mut scratch,
                &self.rope,
            );
            let next = sample_token(logits, temp, &mut rng);
            ids.push(next);
            if next == end_id {
                break;
            }
        }
        Ok(ids[prompt_ids.len()..].to_vec())
    }
}

fn main() -> anyhow::Result<()> {
    let args = parse_args()?;
    std::fs::create_dir_all(&args.out)?;
    println!("[1348] gguf: {}", args.gguf.display());
    println!("[1348] table: {}", args.table.display());
    let gguf = GgufFile::open(&args.gguf)?;
    let (config, weights) = load_qwen_deltanet_ternary_weights_gguf(&args.gguf)
        .with_context(|| format!("load {}", args.gguf.display()))?;
    let rope = RopeFreqTable::new(config.rope_theta, config.head_dim);
    let tok = BpeTokenizer::from_gguf(&gguf).context("gpt2 BPE tokenizer from gguf")?;
    println!(
        "[1348] loaded: layers={} embd={} vocab={}",
        config.n_layer, config.n_embd, config.vocab_size
    );
    let (table, table_digest) = CorpusTable::load(&args.table, config.vocab_size)?;
    println!(
        "[1348] table blake3={:.16} rows={} orders={}-{}",
        table_digest,
        table.rows.len(),
        table.min_order,
        table.max_order
    );
    let ctx = ProbeCtx {
        config,
        weights,
        tok,
        rope,
    };

    // ── prompt grid (identical derivation to the 895 driver) ──
    let mut prompts: Vec<(String, String)> = Vec::new();
    for (tpl, a, b) in PROBLEM_SEEDS {
        prompts.push((
            tpl.replacen("{a}", &a.to_string(), 1)
                .replacen("{b}", &b.to_string(), 1),
            format!("{a}x{b}"),
        ));
    }

    // ── greedy determinism control (temp 0, twice, same prompt) ──
    let control_prompt = TEMPLATE.replacen("{s}", &prompts[0].0, 1);
    let g1 = ctx.sample(&control_prompt, args.max_new, 0.0, args.seed)?;
    let g2 = ctx.sample(&control_prompt, args.max_new, 0.0, args.seed)?;
    if g1 != g2 {
        anyhow::bail!(
            "greedy control DIVERGED (len {} vs {}) — the forward is nondeterministic; refusing the measurement",
            g1.len(),
            g2.len()
        );
    }
    println!("[1348] CONTROL greedy x2: len={} identical OK", g2.len());

    // ── targets: greedy (the standing verify posture) + one seeded
    //    temp-0.7 sample per prompt (the 895 sampled posture) ──
    let mut targets: Vec<(String, String, f32, Vec<u32>)> = Vec::new();
    for (idx, (problem, tag)) in prompts.iter().enumerate() {
        let prompt = TEMPLATE.replacen("{s}", problem, 1);
        let greedy = ctx.sample(&prompt, args.max_new, 0.0, args.seed)?;
        targets.push((
            tag.clone(),
            "greedy".into(),
            0.0,
            greedy.iter().map(|&t| t as u32).collect(),
        ));
        let seed = args.seed ^ ((idx as u64) << 32);
        let sampled = ctx.sample(&prompt, args.max_new, 0.7, seed)?;
        targets.push((
            tag.clone(),
            "temp0.7".into(),
            0.7,
            sampled.iter().map(|&t| t as u32).collect(),
        ));
        println!(
            "[1348] target p{idx} ({tag}): greedy={} sampled={}",
            greedy.len(),
            sampled.len()
        );
    }

    // ── measure both reads per target; the prompt tail is the lookup
    //    seed (measure_alpha_seeded's matching surface) ──
    let mut prompt_rows = String::new();
    for (p, tag) in &prompts {
        prompt_rows.push_str(&format!("{tag}\t{p}\n"));
    }
    std::fs::write(args.out.join("prompts.tsv"), prompt_rows)?;

    let mut log = String::new();
    log.push_str(&format!(
        "{{\"table_blake3\":\"{table_digest}\",\"table_rows\":{},\"seed\":{:#x},\"max_new\":{},\"breakeven_alpha_k2\":{BREAKEVEN_ALPHA_K2}}}\n",
        table.rows.len(),
        args.seed,
        args.max_new
    ));

    let mut totals = [(0usize, 0usize); 2]; // (drafted, accepted) per read
    for (tag, posture, temp, toks) in &targets {
        // The lookup seed: the prompt tail the target continued from —
        // the same seed surface the 895 seeded estimator matches on.
        let (problem, _) = prompts.iter().find(|(_, t)| t == tag).unwrap_or_else(|| {
            panic!(
                "[1348] census: target tag {tag:?} not found in prompt tags {:?}",
                prompts.iter().map(|(_, t)| t).collect::<Vec<_>>()
            )
        });
        let prompt = TEMPLATE.replacen("{s}", problem, 1);
        let seed_ids: Vec<u32> = ctx.tok.encode(&prompt).iter().map(|&t| t as u32).collect();
        let mut reports = [AlphaRead::default(); 2];
        for (ri, chained) in [false, true].into_iter().enumerate() {
            let r = measure_corpus(&table, &seed_ids, toks, chained);
            totals[ri].0 += r.drafted_total;
            totals[ri].1 += r.accepted_total;
            reports[ri] = r;
        }
        println!(
            "[1348] p{tag}/{posture}: K=1 alpha={:.4} (d={}) | K=2 alpha={:.4} (d={}) tpf2={:.3}",
            reports[0].alpha,
            reports[0].drafted_total,
            reports[1].alpha,
            reports[1].drafted_total,
            reports[1].tokens_per_forward
        );
        log.push_str(&format!(
            "{{\"prompt_tag\":\"{tag}\",\"posture\":\"{posture}\",\"temp\":{temp},\"tokens\":{:?},\"k1\":{{\"drafted\":{},\"accepted\":{},\"alpha\":{:.6},\"tpf\":{:.6}}},\"k2\":{{\"drafted\":{},\"accepted\":{},\"alpha\":{:.6},\"tpf\":{:.6}}}}}\n",
            toks,
            reports[0].drafted_total,
            reports[0].accepted_total,
            reports[0].alpha,
            reports[0].tokens_per_forward,
            reports[1].drafted_total,
            reports[1].accepted_total,
            reports[1].alpha,
            reports[1].tokens_per_forward
        ));
    }

    println!("\n================ ISSUE 1348 T2 CENSUS VERDICT ================");
    for (ri, label) in ["K=1 row-native", "K=2 chained"].iter().enumerate() {
        let (drafted, accepted) = totals[ri];
        let alpha = if drafted == 0 {
            0.0
        } else {
            accepted as f64 / drafted as f64
        };
        println!(
            "{label}: alpha={:.4} (accepted {accepted} / drafted {drafted}) — {}",
            alpha,
            if alpha >= BREAKEVEN_ALPHA_K2 {
                "CLEARS breakeven"
            } else {
                "below breakeven"
            }
        );
    }
    let k2_alpha = if totals[1].0 == 0 {
        0.0
    } else {
        totals[1].1 as f64 / totals[1].0 as f64
    };
    println!(
        "T2 bar: K=2 alpha >= {BREAKEVEN_ALPHA_K2} (the family's stated, EASIER bar) → {}",
        if k2_alpha >= BREAKEVEN_ALPHA_K2 {
            "CLEARS — T3 three-arm comparison owed"
        } else {
            "NOT CLEARED — STOP: close NEGATIVE citing Bench 895 + this census (no retune, no re-fit sweep — the class-change law)"
        }
    );
    println!("=======================================================\n");

    std::fs::write(args.out.join("samples.jsonl"), log)?;
    println!("[1348] artifacts: {}", args.out.display());
    Ok(())
}

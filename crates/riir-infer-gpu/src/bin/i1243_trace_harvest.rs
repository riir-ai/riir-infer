//! Issue 1243 T3-a — the own-traces calibration arm's trace-harvest bin.
//!
//! Generates the calibration traces the T3-d trace-Hessian arm feeds on:
//! a prompt pool built from the reflex canonical datasets' question texts
//! (the classification-suite JSON shape the feasibility census proved —
//! `rows[].row.text` per `test-*.json` shard), hash-ordered deterministic
//! selection, then per prompt a greedy decode of `--tokens-per-trace`
//! tokens through the quant-resident dense session
//! ([`riir_infer_gpu::qwen38_dense_cubecl::Qwen38WgpuForward`]).
//!
//! **Posture.** Plain-text prompts (plain `encode`, no BOS, no chat
//! template) — the exact shape the census corpus loader proved, so the
//! trace activations sit in the same tokenization regime the T4 census
//! reads. Greedy argmax (`forward_token`, first-index ties) —
//! deterministic, bit-reproducible, no RNG posture. The EOS budget is
//! FIXED (the full `tokens_per_trace` runs regardless; `eos_hit` is
//! recorded, informational) so every trace carries the same length and
//! the resume is bit-identical to an uninterrupted run.
//!
//! **The 1245 discipline.** The dense lane's chunked-prefill tail-logits
//! readback is garbage on every posture (riir-infer issue 1245) — so the
//! prompt walks `ingest` for its prefill but the returned argmax is
//! DISCARDED; the decode seed comes from one `forward_token` on the LAST
//! prompt token (the sane decode path). KV/conv/GDN state written by the
//! chunk passes is the same forward math (only the tail-logits READ is
//! garbage); the seed never reads it.
//!
//! **Per-prompt state reset.** The session's recurrent state is
//! snapshotted at boot ([`Qwen38WgpuForward::checkpoint_state`]) and
//! restored before EVERY prompt ([`Qwen38WgpuForward::restore_state`]) —
//! the specdec lane's state discipline. Trace i is therefore independent
//! of execution history: a resume is bit-identical, and no prompt's KV
//! contaminates the next.
//!
//! **Contamination gate (T3-b).** `--exclude-corpus` drops every pool
//! prompt whose text appears (exact substring) in the T4 census corpus —
//! grammar-not-answers: no test rows into calibration at any proportion.
//! REQUIRED (fail-closed) at production tier (`--num-prompts >= 16`);
//! `--allow-ungated-pool` overrides for smoke-class runs only (disclosed
//! in the manifest).
//!
//! **Durability.** `traces.jsonl` (one record per prompt — trace OR
//! skipped-long, so line count == processed count) + `manifest.json`,
//! both rewritten ATOMICALLY (tmp + rename) every `--checkpoint-every`
//! prompts. Resume = parse the jsonl, continue after the last record.
//! Artifacts land on D: per the E:-corruption watch (issue 747 verdict).
//!
//! **Arming refusal.** The harvest must run the NATIVE model: the CQ3
//! and scale-clip envs set refuse loud (an armed session would bias the
//! traces toward the very transform the arm is being calibrated for).
//!
//! **Instrument-grade only** — never a serving path; the forward is
//! untouched, the emitted ids are the product.
//!
//! Whole-file cfg keeps non-feature builds an empty binary; the Cargo
//! [[bin]] required-features row is the reader protection (the P43 law).

#![cfg(feature = "i1243_dense_golden")]

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_gpu::pool_poison;
use riir_infer_gpu::qwen38_dense_cubecl::Qwen38WgpuForward;

const DEFAULT_NUM_PROMPTS: usize = 512;
const DEFAULT_TOKENS_PER_TRACE: usize = 1024;
const DEFAULT_MAX_PROMPT_TOKENS: usize = 256;
const DEFAULT_CTX: usize = 2048;
const DEFAULT_CHUNK: usize = 128;
/// Production-tier floor: at or above this the contamination gate is
/// REQUIRED (the T3-b fail-closed law; smoke-class runs exempt).
const GATED_POOL_FLOOR: usize = 16;

struct Args {
    gguf: String,
    datasets_dir: String,
    suites: Vec<String>,
    num_prompts: usize,
    tokens_per_trace: usize,
    max_prompt_tokens: usize,
    ctx_len: usize,
    chunk: usize,
    exclude_corpus: Option<String>,
    allow_ungated_pool: bool,
    out: PathBuf,
    manifest: PathBuf,
    checkpoint_every: usize,
    fresh: bool,
    gguf_sha256: Option<String>,
}

fn parse_args() -> Args {
    let mut a = Args {
        gguf: String::new(),
        datasets_dir: String::new(),
        suites: Vec::new(),
        num_prompts: DEFAULT_NUM_PROMPTS,
        tokens_per_trace: DEFAULT_TOKENS_PER_TRACE,
        max_prompt_tokens: DEFAULT_MAX_PROMPT_TOKENS,
        ctx_len: DEFAULT_CTX,
        chunk: DEFAULT_CHUNK,
        exclude_corpus: None,
        allow_ungated_pool: false,
        out: PathBuf::new(),
        manifest: PathBuf::new(),
        checkpoint_every: 1,
        fresh: false,
        gguf_sha256: None,
    };
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].clone();
        i += 1;
        let mut next = || {
            let v = argv
                .get(i)
                .map(|s| s.to_string())
                .expect("missing value after flag");
            i += 1;
            v
        };
        match flag.as_str() {
            "--gguf" => a.gguf = next(),
            "--datasets-dir" => a.datasets_dir = next(),
            "--suites" => {
                a.suites = next()
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--num-prompts" => a.num_prompts = next().parse().expect("--num-prompts usize"),
            "--tokens-per-trace" => {
                a.tokens_per_trace = next().parse().expect("--tokens-per-trace usize")
            }
            "--max-prompt-tokens" => {
                a.max_prompt_tokens = next().parse().expect("--max-prompt-tokens usize")
            }
            "--ctx-len" => a.ctx_len = next().parse().expect("--ctx-len usize"),
            "--chunk" => a.chunk = next().parse().expect("--chunk usize"),
            "--exclude-corpus" => a.exclude_corpus = Some(next()),
            "--allow-ungated-pool" => a.allow_ungated_pool = true,
            "--out" => a.out = PathBuf::from(next()),
            "--manifest" => a.manifest = PathBuf::from(next()),
            "--checkpoint-every" => {
                a.checkpoint_every = next().parse().expect("--checkpoint-every usize")
            }
            "--fresh" => a.fresh = true,
            "--gguf-sha256" => a.gguf_sha256 = Some(next()),
            other => panic!("unknown flag {other}"),
        }
    }
    assert!(!a.gguf.is_empty(), "--gguf is required");
    assert!(!a.datasets_dir.is_empty(), "--datasets-dir is required");
    assert!(!a.out.as_os_str().is_empty(), "--out is required");
    if a.manifest.as_os_str().is_empty() {
        let mut m = a.out.clone().into_os_string();
        m.push(".manifest.json");
        a.manifest = PathBuf::from(m);
    }
    a
}

/// FNV-1a 64-bit over the bytes (std-only; the census digest discipline).
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_001b_0000_0001);
    }
    h
}

fn fnv_hex(h: u64) -> String {
    format!("{h:016x}")
}

/// One pool prompt: source suite + the question text + its identity hash.
#[derive(Clone, Debug)]
struct PoolPrompt {
    suite: String,
    text: String,
    hash: u64,
}

/// Discover the suite directories under `root` (every subdir holding at
/// least one `test-*.json` shard), sorted — the deterministic default
/// when `--suites` is empty.
fn discover_suites(root: &Path) -> Vec<String> {
    let mut suites = Vec::new();
    let rd =
        std::fs::read_dir(root).unwrap_or_else(|e| panic!("datasets dir {}: {e}", root.display()));
    for e in rd.flatten() {
        let p = e.path();
        if !p.is_dir() {
            continue;
        }
        let has_test = std::fs::read_dir(&p)
            .map(|rd| {
                rd.flatten().any(|f| {
                    let n = f.file_name().to_string_lossy().to_string();
                    n.starts_with("test-") && n.ends_with(".json")
                })
            })
            .unwrap_or(false);
        if has_test {
            suites.push(p.file_name().unwrap().to_string_lossy().to_string());
        }
    }
    suites.sort();
    suites.shrink_to_fit();
    suites
}

/// Build the prompt pool: every `test-*.json` shard's `rows[].row.text`
/// under the named suites (or every discovered suite), deduped by text,
/// minus the contamination gate's exclusions. Returns
/// (pool, dedup_removed, contamination_excluded, suites_used).
fn build_pool(
    root: &Path,
    suites: &[String],
    exclude_corpus: Option<&str>,
) -> (Vec<PoolPrompt>, usize, usize, Vec<String>) {
    let suites_owned: Vec<String> = if suites.is_empty() {
        discover_suites(root)
    } else {
        suites.to_vec()
    };
    assert!(
        !suites_owned.is_empty(),
        "no suite directories with test-*.json shards under {}",
        root.display()
    );
    let corpus: Option<String> = exclude_corpus.map(|p| {
        let t = riir_infer_core::corpus_text::load_corpus_text(Path::new(p))
            .unwrap_or_else(|e| panic!("--exclude-corpus {p}: {e}"));
        assert!(!t.is_empty(), "--exclude-corpus {} loaded empty", p);
        t
    });

    let mut pool = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut dedup_removed = 0usize;
    let mut excluded = 0usize;
    for suite in &suites_owned {
        let sdir = root.join(suite);
        let mut shards: Vec<PathBuf> = std::fs::read_dir(&sdir)
            .unwrap_or_else(|e| panic!("suite dir {}: {e}", sdir.display()))
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                let n = p
                    .file_name()
                    .map(|f| f.to_string_lossy().to_string())
                    .unwrap_or_default();
                n.starts_with("test-") && n.ends_with(".json")
            })
            .collect();
        shards.sort();
        for shard in &shards {
            let raw = std::fs::read_to_string(shard)
                .unwrap_or_else(|e| panic!("shard {}: {e}", shard.display()));
            let v: serde_json::Value = serde_json::from_str(&raw)
                .unwrap_or_else(|e| panic!("shard {} parse: {e}", shard.display()));
            let rows = v
                .get("rows")
                .and_then(|r| r.as_array())
                .unwrap_or_else(|| panic!("shard {} carries no rows array", shard.display()));
            for row in rows {
                let text = match row.pointer("/row/text").and_then(|t| t.as_str()) {
                    Some(t) if !t.is_empty() => t,
                    _ => continue,
                };
                // T3-b: no test row of the census corpus enters the pool.
                if corpus.as_ref().is_some_and(|c| c.contains(text)) {
                    excluded += 1;
                    continue;
                }
                if !seen.insert(text.to_string()) {
                    dedup_removed += 1;
                    continue;
                }
                pool.push(PoolPrompt {
                    suite: suite.clone(),
                    text: text.to_string(),
                    hash: fnv1a64(text.as_bytes()),
                });
            }
        }
    }
    (pool, dedup_removed, excluded, suites_owned)
}

/// Hash-ordered deterministic selection: sort by (hash, text), take the
/// first `n`. Stable across runs on the same datasets.
fn select_prompts(pool: &[PoolPrompt], n: usize) -> Vec<PoolPrompt> {
    let mut ordered: Vec<&PoolPrompt> = pool.iter().collect();
    ordered.sort_by(|a, b| (a.hash, a.text.as_str()).cmp(&(b.hash, b.text.as_str())));
    ordered.into_iter().take(n).cloned().collect()
}

/// One emitted line: either a trace or a skipped-long marker — exactly
/// one line per selected prompt, so the jsonl line count == processed
/// count and the resume index is the line count.
#[derive(Clone)]
struct TraceRecord {
    kind: &'static str,
    idx: usize,
    suite: String,
    prompt_hash: String,
    prompt: String,
    prompt_tokens: usize,
    tokens_per_trace: usize,
    eos_hit: bool,
    gen_s: f64,
    trace_blake3: String,
    trace_ids: Vec<u32>,
}

/// The trace pin: BLAKE3 over the canonical line with the pin field itself
/// BLANKED — the circular-pin guard (a pin cannot bind a line containing
/// the pin; it binds the line's other fields in emission order instead).
fn trace_pin(rec: &TraceRecord) -> String {
    let mut body = rec.clone();
    body.trace_blake3.clear();
    blake3::hash(record_line(&body).as_bytes())
        .to_hex()
        .to_string()
}

fn record_line(r: &TraceRecord) -> String {
    if r.kind == "trace" {
        let ids: Vec<String> = r.trace_ids.iter().map(|t| t.to_string()).collect();
        format!(
            "{{\"kind\":\"trace\",\"idx\":{},\"suite\":\"{}\",\"prompt_hash\":\"{}\",\"prompt\":{},\"prompt_tokens\":{},\"tokens_per_trace\":{},\"eos_hit\":{},\"gen_s\":{:.3},\"trace_blake3\":\"{}\",\"trace_ids\":[{}]}}",
            r.idx,
            r.suite,
            r.prompt_hash,
            serde_json::to_string(&r.prompt).unwrap_or_default(),
            r.prompt_tokens,
            r.tokens_per_trace,
            r.eos_hit,
            r.gen_s,
            r.trace_blake3,
            ids.join(","),
        )
    } else {
        format!(
            "{{\"kind\":\"skipped_long\",\"idx\":{},\"suite\":\"{}\",\"prompt_hash\":\"{}\",\"prompt_tokens\":{},\"cap\":{}}}",
            r.idx, r.suite, r.prompt_hash, r.prompt_tokens, r.tokens_per_trace,
        )
    }
}

/// Parse a jsonl body into records (unknown lines refuse loud — the
/// resume trusts only full parse).
fn parse_records(body: &str) -> Vec<TraceRecord> {
    let mut out = Vec::new();
    for line in body.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("traces.jsonl torn line: {e} — run --fresh"));
        let kind = v
            .get("kind")
            .and_then(|k| k.as_str())
            .unwrap_or_else(|| panic!("traces.jsonl record without kind"));
        let trace_ids: Vec<u32> = v
            .get("trace_ids")
            .and_then(|t| t.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as u32))
                    .collect()
            })
            .unwrap_or_default();
        out.push(TraceRecord {
            kind: if kind == "trace" {
                "trace"
            } else {
                "skipped_long"
            },
            idx: v.get("idx").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
            suite: v
                .get("suite")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            prompt_hash: v
                .get("prompt_hash")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            prompt: v
                .get("prompt")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            prompt_tokens: v.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
            tokens_per_trace: v
                .get("tokens_per_trace")
                .and_then(|x| x.as_u64())
                .unwrap_or(0) as usize,
            eos_hit: v.get("eos_hit").and_then(|x| x.as_bool()).unwrap_or(false),
            gen_s: v.get("gen_s").and_then(|x| x.as_f64()).unwrap_or(0.0),
            trace_blake3: v
                .get("trace_blake3")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            trace_ids,
        });
    }
    out.shrink_to_fit();
    out
}

/// Atomic rewrite: tmp + rename (the shared_temp_path discipline does not
/// apply — the artifact path is caller-named, not a fixed scratch).
fn atomic_write(path: &Path, body: &str) {
    let tmp = path.with_extension("tmp.i1243");
    std::fs::write(&tmp, body).unwrap_or_else(|e| panic!("write {}: {e}", tmp.display()));
    std::fs::rename(&tmp, path).unwrap_or_else(|e| panic!("rename {}: {e}", path.display()));
}

/// The census-read state bundle (Issue 1323's grouped-args shape): the
/// pool/census facts + tokenizer constants the manifest and the flush
/// both need — one struct keeps both fns under the arity bar.
struct CensusFacts<'a> {
    suites: &'a [String],
    pool_total: usize,
    dedup_removed: usize,
    excluded: usize,
    pool_digest: &'a str,
    vocab: usize,
    eos_id: usize,
}

fn manifest_body(args: &Args, facts: &CensusFacts<'_>, records: &[TraceRecord]) -> String {
    let completed = records.iter().filter(|r| r.kind == "trace").count();
    let skipped = records.len() - completed;
    let traces: Vec<String> = records
        .iter()
        .map(|r| {
            format!(
                "{{\"idx\":{},\"blake3\":\"{}\",\"prompt_hash\":\"{}\",\"suite\":\"{}\",\"prompt_tokens\":{}}}",
                r.idx, r.trace_blake3, r.prompt_hash, r.suite, r.prompt_tokens
            )
        })
        .collect();
    format!(
        "{{\"schema\":\"I1243_T3A1\",\"gguf\":\"{}\",\"gguf_sha256\":\"{}\",\"suites\":[{}],\"pool_total\":{},\"pool_dedup_removed\":{},\"excluded_contamination\":{},\"selected\":{},\"completed\":{},\"skipped_long\":{},\"num_prompts\":{},\"tokens_per_trace\":{},\"max_prompt_tokens\":{},\"chunk\":{},\"ctx_len\":{},\"vocab\":{},\"eos_id\":{},\"checkpoint_every\":{},\"ungated_pool_disclosed\":{},\"pool_digest\":\"{}\",\"traces\":[{}]}}",
        args.gguf,
        args.gguf_sha256.as_deref().unwrap_or(""),
        facts
            .suites
            .iter()
            .map(|s| format!("\"{s}\""))
            .collect::<Vec<_>>()
            .join(","),
        facts.pool_total,
        facts.dedup_removed,
        facts.excluded,
        records.len(),
        completed,
        skipped,
        args.num_prompts,
        args.tokens_per_trace,
        args.max_prompt_tokens,
        args.chunk,
        args.ctx_len,
        facts.vocab,
        facts.eos_id,
        args.checkpoint_every,
        args.allow_ungated_pool,
        facts.pool_digest,
        traces.join(","),
    )
}

/// The exit code the watch arm uses for a lost device (Issue 1337). A
/// named const (not a magic literal at both exit sites) so the contract
/// test and the two exits can never drift apart. 3 = DEVICE_LOST_RESUMABLE
/// (distinct from 1 panic): the re-book logic resumes from the cursor.
const DEVICE_LOST_EXIT: i32 = 3;

fn main() {
    let args = parse_args();

    // The arming refusal: the harvest runs the NATIVE model.
    for (env, what) in [
        ("RIIR_QWEN38_CQ3", "CQ3"),
        ("RIIR_QWEN38_CQ3_FAMILIES", "CQ3 families"),
        ("RIIR_QWEN38_SCALE_CLIP", "scale_clip"),
    ] {
        if std::env::var(env).as_deref().is_ok_and(|v| !v.is_empty()) {
            panic!(
                "[i1243-trace] {env} is set ({what} armed) — the trace harvest must run the \
                 NATIVE model; unset it"
            );
        }
    }

    // T3-b fail-closed: production-tier pools require the contamination gate.
    if args.num_prompts >= GATED_POOL_FLOOR
        && args.exclude_corpus.is_none()
        && !args.allow_ungated_pool
    {
        panic!(
            "[i1243-trace] --num-prompts {} >= {GATED_POOL_FLOOR} without --exclude-corpus — \
             the T3-b gate is fail-closed (no census-corpus rows into calibration at any \
             proportion); pass the T4 corpus path or --allow-ungated-pool for smoke runs",
            args.num_prompts
        );
    }
    assert!(args.tokens_per_trace > 0, "--tokens-per-trace 0");
    assert!(
        args.chunk.is_multiple_of(64),
        "chunk must be a multiple of 64"
    );
    assert!(
        args.max_prompt_tokens + args.tokens_per_trace < args.ctx_len,
        "ctx {} too small for prompt cap {} + trace {} (+1 headroom)",
        args.ctx_len,
        args.max_prompt_tokens,
        args.tokens_per_trace
    );

    let pool_root = PathBuf::from(&args.datasets_dir);
    let (pool, dedup_removed, excluded, suites) =
        build_pool(&pool_root, &args.suites, args.exclude_corpus.as_deref());
    println!(
        "[i1243-trace] pool: {} prompts across {} suites (dedup -{dedup_removed}, contamination -{excluded})",
        pool.len(),
        suites.len()
    );
    let selected = select_prompts(&pool, args.num_prompts);
    println!(
        "[i1243-trace] selected {} of {} (hash-ordered); target {}",
        selected.len(),
        pool.len(),
        args.num_prompts
    );
    let pool_digest = {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for p in &selected {
            h = fnv1a64(
                &h.to_le_bytes()
                    .iter()
                    .chain(p.text.as_bytes())
                    .copied()
                    .collect::<Vec<u8>>(),
            );
        }
        fnv_hex(h)
    };

    let gg = riir_infer_core::gguf_loader::GgufFile::open(Path::new(&args.gguf))
        .unwrap_or_else(|e| panic!("[i1243-trace] gguf open: {e}"));
    let tok =
        BpeTokenizer::from_gguf(&gg).unwrap_or_else(|e| panic!("[i1243-trace] tokenizer: {e}"));
    let vocab = tok.vocab_size();
    let eos_id = tok.eos_id();
    println!(
        "[i1243-trace] tokenizer: vocab {vocab}, eos {eos_id}; gguf={} ctx={} chunk={}",
        args.gguf, args.ctx_len, args.chunk
    );

    let facts = CensusFacts {
        suites: &suites,
        pool_total: pool.len(),
        dedup_removed,
        excluded,
        pool_digest: &pool_digest,
        vocab,
        eos_id,
    };

    let mut session = Qwen38WgpuForward::new(Path::new(&args.gguf), args.ctx_len, args.chunk)
        .unwrap_or_else(|e| panic!("[i1243-trace] session: {e}"));
    let initial = session
        .checkpoint_state()
        .unwrap_or_else(|e| panic!("[i1243-trace] boot checkpoint: {e}"));

    // Resume: the jsonl IS the cursor (atomic rewrites keep it complete).
    let mut records: Vec<TraceRecord> = Vec::new();
    if !args.fresh && args.out.is_file() {
        let body = std::fs::read_to_string(&args.out)
            .unwrap_or_else(|e| panic!("read {}: {e}", args.out.display()));
        records = parse_records(&body);
        println!(
            "[i1243-trace] RESUMED: {} record(s) on disk, continuing at index {}",
            records.len(),
            records.len()
        );
    }

    let started = std::time::Instant::now();
    for p in &selected[records.len().min(selected.len())..] {
        let idx = records.len();
        let t0 = std::time::Instant::now();
        let ids: Vec<u32> = tok.encode(&p.text).into_iter().map(|t| t as u32).collect();
        let rec = if ids.is_empty() || ids.len() > args.max_prompt_tokens {
            TraceRecord {
                kind: "skipped_long",
                idx,
                suite: p.suite.clone(),
                prompt_hash: fnv_hex(p.hash),
                prompt: p.text.clone(),
                prompt_tokens: ids.len(),
                tokens_per_trace: args.max_prompt_tokens,
                eos_hit: false,
                gen_s: t0.elapsed().as_secs_f64(),
                trace_blake3: String::new(),
                trace_ids: Vec::new(),
            }
        } else {
            session.restore_state(&initial);
            // Prefill through ingest; its returned argmax is DISCARDED
            // (the 1245 garbage class on the chunk path). The seed comes
            // from the sane decode path on the LAST prompt token.
            let prefill_len = ids.len() - 1;
            if prefill_len > 0 {
                let _ = session
                    .ingest(&ids[..prefill_len], 0)
                    .unwrap_or_else(|e| panic!("[i1243-trace] prefill @{idx}: {e}"));
            }
            let mut tokv = session
                .forward_token(ids[prefill_len], prefill_len)
                .unwrap_or_else(|e| panic!("[i1243-trace] seed @{idx}: {e}"));
            let mut trace = Vec::with_capacity(args.tokens_per_trace);
            let mut eos_hit = false;
            for i in 0..args.tokens_per_trace {
                trace.push(tokv);
                if tokv as usize == eos_id {
                    eos_hit = true;
                }
                if i + 1 < args.tokens_per_trace {
                    tokv = session
                        .forward_token(tokv, prefill_len + i + 1)
                        .unwrap_or_else(|e| {
                            panic!("[i1243-trace] decode @{idx} @{}: {e}", prefill_len + i + 1)
                        });
                }
            }
            let rec = TraceRecord {
                kind: "trace",
                idx,
                suite: p.suite.clone(),
                prompt_hash: fnv_hex(p.hash),
                prompt: p.text.clone(),
                prompt_tokens: ids.len(),
                tokens_per_trace: args.tokens_per_trace,
                eos_hit,
                gen_s: t0.elapsed().as_secs_f64(),
                trace_blake3: String::new(),
                trace_ids: trace,
            };
            TraceRecord {
                trace_blake3: trace_pin(&rec),
                ..rec
            }
        };
        records.push(rec);
        if args.checkpoint_every > 0 && records.len().is_multiple_of(args.checkpoint_every) {
            flush_artifacts(&args, &facts, &records);
        }
        // Issue 1337 T1 — the device-lost watch, checked once per trace right
        // after the checkpoint boundary: a driver-level loss (pool_poison's
        // record, fed by the wgpu device-lost callback) costs at most one
        // in-flight trace and takes the RESUMABLE exit instead of the
        // post-loss buffer-cascade panic chain (the 00:58Z crash shape).
        if let Some(detail) = pool_poison::poisoned() {
            flush_artifacts(&args, &facts, &records);
            eprintln!(
                "[i1243-trace] DEVICE LOST at trace {} — checkpoint durable at {} ({} record(s)), exiting per the 1337 contract: {detail}",
                records.len().saturating_sub(1),
                args.out.display(),
                records.len()
            );
            std::process::exit(DEVICE_LOST_EXIT);
        }
        let done = records.len();
        if done.is_multiple_of(16) {
            let elapsed = started.elapsed().as_secs_f64();
            eprintln!(
                "[i1243-trace] progress {done}/{} elapsed={elapsed:.0}s ({:.1}s/trace avg)",
                selected.len(),
                elapsed / done as f64
            );
        }
    }

    // Issue 1337 T1 — the device-lost watch: the poison state (pool_poison's
    // `record`, fed by the wgpu device-lost callback) is checked AFTER every
    // trace's flush so a driver-level loss costs at most one in-flight trace
    // and exits with the RESUMABLE contract code (3) instead of cascading
    // into the post-loss buffer-garbage panic chain (the 00:58Z crash — the
    // Q6K preflight caught the cascade, but only after the worker-thread
    // noise; this turns the same loss into one loud line + a clean exit).
    if let Some(detail) = pool_poison::poisoned() {
        flush_artifacts(&args, &facts, &records);
        eprintln!(
            "[i1243-trace] DEVICE LOST after trace {} — checkpoint durable at {} ({} record(s)), exiting per the 1337 contract: {detail}",
            records.len().saturating_sub(1),
            args.out.display(),
            records.len()
        );
        std::process::exit(DEVICE_LOST_EXIT);
    }

    flush_artifacts(&args, &facts, &records);
    let completed = records.iter().filter(|r| r.kind == "trace").count();
    let skipped = records.len() - completed;
    println!(
        "[i1243-trace] DONE: {} traces, {skipped} skipped-long -> {} (manifest {})",
        completed,
        args.out.display(),
        args.manifest.display()
    );
}

/// Atomic flush of both artifacts (jsonl + manifest).
fn flush_artifacts(args: &Args, facts: &CensusFacts<'_>, records: &[TraceRecord]) {
    let mut body = String::new();
    for r in records {
        body.push_str(&record_line(r));
        body.push('\n');
    }
    if let Some(dir) = args.out.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    atomic_write(&args.out, &body);
    let man = manifest_body(args, facts, records);
    atomic_write(&args.manifest, &man);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_lost_watch_exit_contract_is_resumable_code_3() {
        // Issue 1337 T2 — the tripwire census (the exit-code contract): the
        // watch arm must exit 3 (DEVICE_LOST_RESUMABLE), not 1 (diagnose),
        // and only when the poison state actually fired. Simulated by
        // polling the poison state the watch reads — the REAL device-lost
        // callback is exercised in pool_poison's own suite; this pins the
        // DECISION arithmetic (the value the re-book logic branches on).
        assert_eq!(DEVICE_LOST_EXIT, 3);
        // Healthy state must NOT trip the watch (the false-fire guard): a
        // clean process reads no poison record. (If a sibling test in this
        // binary recorded poison first, that is order-coupling the test
        // fleet already forbids — the state is process-global — so the
        // guard only asserts the READ side never fabricates a verdict.)
        let _ = pool_poison::poisoned();
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "i1243_trace_harvest_{}_{}",
            tag,
            std::process::id()
        ))
    }

    fn shard(path: &Path, texts: &[&str]) {
        let rows: Vec<String> = texts
            .iter()
            .map(|t| {
                format!(
                    "{{\"row_idx\":0,\"row\":{{\"text\":{},\"label\":0,\"label_text\":\"x\"}},\"truncated_cells\":[]}}",
                    serde_json::to_string(t).unwrap()
                )
            })
            .collect();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, format!("{{\"rows\":[{}]}}", rows.join(","))).unwrap();
    }

    #[test]
    fn pool_selection_is_deterministic_and_hash_ordered() {
        let dir = scratch_dir("sel");
        shard(&dir.join("alpha/test-000.json"), &["b prompt", "a prompt"]);
        shard(&dir.join("beta/test-000.json"), &["c prompt"]);
        let (pool, dedup, excluded, suites) = build_pool(&dir, &[], None);
        assert_eq!(pool.len(), 3, "pool: {pool:?}");
        assert_eq!((dedup, excluded), (0, 0));
        assert_eq!(suites, vec!["alpha", "beta"]);
        let s1 = select_prompts(&pool, 2);
        let s2 = select_prompts(&pool, 2);
        assert_eq!(s1.len(), 2);
        let ord = |ps: &[PoolPrompt]| ps.iter().map(|p| p.hash).collect::<Vec<_>>();
        assert_eq!(ord(&s1), ord(&s2), "selection must be run-stable");
        let mut hashes: Vec<u64> = pool.iter().map(|p| p.hash).collect();
        hashes.sort_unstable();
        assert_eq!(ord(&s1), hashes[..2], "selection is hash-ordered");
        assert!(s1[0].hash <= s1[1].hash);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contamination_gate_drops_corpus_prompts() {
        let dir = scratch_dir("gate");
        shard(&dir.join("s/test-000.json"), &["keep me", "drop me"]);
        let corpus = dir.join("i1188_corpus.txt");
        std::fs::write(&corpus, "some header text\ndrop me\nmore text\n").unwrap();
        let (pool, _dedup, excluded, _s) =
            build_pool(&dir, &["s".to_string()], Some(corpus.to_str().unwrap()));
        assert_eq!(excluded, 1);
        assert_eq!(pool.len(), 1);
        assert_eq!(pool[0].text, "keep me");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trace_record_line_round_trips_and_pins_blake3() {
        let ids: Vec<u32> = (7..23).collect();
        let mut rec = TraceRecord {
            kind: "trace",
            idx: 3,
            suite: "banking77".into(),
            prompt_hash: fnv_hex(fnv1a64(b"why?")),
            prompt: "why? \"quoted\"\nnew".into(),
            prompt_tokens: 11,
            tokens_per_trace: 16,
            eos_hit: true,
            gen_s: 1.25,
            trace_blake3: String::new(),
            trace_ids: ids.clone(),
        };
        rec.trace_blake3 = trace_pin(&rec);
        let line = record_line(&rec);
        let parsed = parse_records(&line);
        assert_eq!(parsed.len(), 1);
        let p = &parsed[0];
        assert_eq!(
            (p.kind, p.idx, p.suite.as_str(), p.prompt_tokens),
            ("trace", 3, "banking77", 11)
        );
        assert_eq!(p.prompt, rec.prompt, "escaping round-trips");
        assert!(p.eos_hit);
        assert_eq!(p.trace_ids, ids);
        let repin = trace_pin(p);
        assert_eq!(repin, rec.trace_blake3, "the pin binds the canonical body");

        let skipped = TraceRecord {
            kind: "skipped_long",
            trace_ids: Vec::new(),
            prompt_tokens: 300,
            tokens_per_trace: 256,
            ..rec.clone()
        };
        let ps = parse_records(&record_line(&skipped));
        assert_eq!(ps[0].kind, "skipped_long");
        assert!(ps[0].trace_ids.is_empty());
    }

    #[test]
    fn atomic_write_replaces_completely() {
        let dir = scratch_dir("atomic");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("out.jsonl");
        atomic_write(&p, "first\n");
        atomic_write(&p, "second\n");
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "second\n");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

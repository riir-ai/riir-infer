//! Issue 1397 T1 — the reader-share capture legs (the CPU control
//! posture; `kv_read_census` feature, beside the census modules). One
//! ARMED pass per question does the whole leg — the capture posture is
//! identity-proven bit-identical per step (the sink_audit side-band
//! law), so the same forward walk records the per-token NLL series, the
//! post-RoPE K/V rows and the post-RoPE Q rows at the answer-predicting
//! positions, and the greedy generation rides the same cache after the
//! prefill. The T2 scorer later reads the stored rows through
//! `attn_prob_row_from_rows` — the capture record shapes here are its
//! input contract (the Bonsai 32K GPU arm reuses them, never a fork).
//!
//! State law (the issue-1241 precedent): everything durable lives under
//! the state dir (`--rs-state`, default `~/i1397-state/reader-share`),
//! NEVER /tmp; legs land as `legs/<length>/<task>/leg_N.row` (metadata,
//! one bespoke line) + `leg_N.bin` (the raw f32 rows, BLAKE3-digested in
//! the row); the row is written only AFTER the bin is renamed into
//! place, so a torn leg is always detectable and a re-run is idempotent.
//! The `readshare1` summary payload is the T1a readout; the T3 artifact
//! lands in its own pass.

use crate::deltanet::forward::{HybridCache, HybridForwardScratch};
use crate::deltanet::sink_audit::{SinkAuditKVCapture, SinkAuditQCapture};
use crate::golden_nll::GoldenNllScratch;
use crate::kv_read_census::ReadCensusBody;
use crate::kv_token_class::{
    ReaderShareTask, ReaderShareTokenSpans, ReaderShareTrial, argmax_first, score_generation,
};
use crate::rope::RopeFreqTable;
use crate::types::{Config, kv_dim};
use blake3::Hasher;
use std::io::Write as IoWrite;

/// The capture record magic (version-refusing readers, the KVREAD class).
pub const CAPTURE_MAGIC: &[u8; 9] = b"I1397CAP1";

/// The summary payload magic (READER1-style fixed-precision text; the
/// T3 artifact pass may bump it — the digest pins whatever shipped).
pub const READSHARE_MAGIC: &str = "readshare1";

/// One completed leg's capture — the T2 scorer's input rows. K rows run
/// over the WHOLE walk (`n_written` = prompt + generated − 1: the causal
/// window of the last generated position covers every written row); Q
/// rows are stored ONLY at the answer-predicting positions (the last
/// prompt row predicts gen[0]; each generated row predicts the next
/// token) — full-window Q rows are megabyte-scale and the scorer never
/// reads them.
pub struct ReaderShareCapture {
    pub attn_layers: Vec<usize>,
    pub n_written: usize,
    /// Per full-attention slot: `n_written × kv_dim` row-major post-RoPE
    /// K rows (the cache's own bytes).
    pub k_rows: Vec<Vec<f32>>,
    /// Per full-attention slot: `q_positions.len() × q_dim` post-RoPE Q
    /// rows at the answer-predicting positions.
    pub q_rows: Vec<Vec<f32>>,
    /// The positions the Q rows were captured at, ascending.
    pub q_positions: Vec<usize>,
    pub kv_dim: usize,
    pub head_dim: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
}

impl ReaderShareCapture {
    /// The canonical byte form: header + raw little-endian f32 rows.
    pub fn write_le<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        w.write_all(CAPTURE_MAGIC)?;
        let hdr: [u32; 7] = [
            self.attn_layers.len() as u32,
            self.n_written as u32,
            self.kv_dim as u32,
            self.head_dim as u32,
            self.n_head as u32,
            self.n_kv_head as u32,
            self.q_positions.len() as u32,
        ];
        for v in hdr {
            w.write_all(&v.to_le_bytes())?;
        }
        for &l in &self.attn_layers {
            w.write_all(&(l as u32).to_le_bytes())?;
        }
        for &p in &self.q_positions {
            w.write_all(&(p as u32).to_le_bytes())?;
        }
        let mut buf = Vec::with_capacity(64 * 1024);
        for slot in 0..self.attn_layers.len() {
            buf.clear();
            for v in &self.k_rows[slot] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&buf)?;
            buf.clear();
            for v in &self.q_rows[slot] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        Ok(())
    }

    /// Parse the canonical byte form (the T2 scorer's reader). A short
    /// read or a wrong magic refuses — never a torn-parse.
    pub fn read_le(r: &mut dyn std::io::Read) -> Result<Self, String> {
        let mut magic = [0u8; 9];
        r.read_exact(&mut magic)
            .map_err(|e| format!("capture header read: {e}"))?;
        if &magic != CAPTURE_MAGIC {
            return Err(format!(
                "capture magic {:?} is not {:?}",
                magic, CAPTURE_MAGIC
            ));
        }
        let n_slots = read_u32le(r)? as usize;
        let n_written = read_u32le(r)? as usize;
        let kv_dim_v = read_u32le(r)? as usize;
        let head_dim = read_u32le(r)? as usize;
        let n_head = read_u32le(r)? as usize;
        let n_kv_head = read_u32le(r)? as usize;
        let n_q = read_u32le(r)? as usize;
        let mut attn_layers = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            attn_layers.push(read_u32le(r)? as usize);
        }
        let mut q_positions = Vec::with_capacity(n_q);
        for _ in 0..n_q {
            q_positions.push(read_u32le(r)? as usize);
        }
        let q_dim = n_head * head_dim;
        let mut k_rows = Vec::with_capacity(n_slots);
        let mut q_rows = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            let mut k = vec![0.0f32; n_written * kv_dim_v];
            read_f32_le(r, &mut k)?;
            let mut q = vec![0.0f32; n_q * q_dim];
            read_f32_le(r, &mut q)?;
            k_rows.push(k);
            q_rows.push(q);
        }
        Ok(Self {
            attn_layers,
            n_written,
            k_rows,
            q_rows,
            q_positions,
            kv_dim: kv_dim_v,
            head_dim,
            n_head,
            n_kv_head,
        })
    }

    /// The BLAKE3 of the canonical byte form (streamed — the Hasher is
    /// an `io::Write`).
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Hasher::new();
        let _ = self.write_le(&mut h);
        *h.finalize().as_bytes()
    }

    /// The same digest as hex (the row/payload spelling).
    pub fn digest_hex(&self) -> String {
        let mut h = Hasher::new();
        let _ = self.write_le(&mut h);
        h.finalize().to_hex().to_string()
    }
}

fn read_u32le(r: &mut dyn std::io::Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)
        .map_err(|e| format!("capture header read: {e}"))
        .map(|()| u32::from_le_bytes(b))
}

fn read_f32_le(r: &mut dyn std::io::Read, dst: &mut [f32]) -> Result<(), String> {
    let mut buf = vec![0u8; dst.len() * 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("capture row read: {e}"))?;
    for (i, v) in dst.iter_mut().enumerate() {
        *v = f32::from_le_bytes([buf[i * 4], buf[i * 4 + 1], buf[i * 4 + 2], buf[i * 4 + 3]]);
    }
    Ok(())
}

/// One completed leg's model-side results (everything the row + the T2
/// scorer need).
pub struct ReaderShareLeg {
    pub prompt_tokens: usize,
    pub spans: ReaderShareTokenSpans,
    pub gen_ids: Vec<usize>,
    pub gen_text: String,
    pub exact: bool,
    pub mean_prompt_nll: f64,
    pub nll_count: usize,
    pub capture: ReaderShareCapture,
}

/// One leg = ONE armed forward walk: prefill (per-token NLL, Q rows
/// captured every position), then the greedy generation continues the
/// SAME cache in the same posture — the capture is a side-band write,
/// so generation is bit-identical to the plain posture by the identity
/// law (the per-length identity gate proves it once, not per leg).
#[allow(clippy::too_many_arguments)] // the leg's declarative shape
pub fn run_reader_share_leg(
    body: &ReadCensusBody<'_>,
    config: &Config,
    rope_freq: &RopeFreqTable,
    tokens: &[usize],
    spans: ReaderShareTokenSpans,
    gen_len: usize,
    decode: &dyn Fn(&[usize]) -> String,
    gold: &str,
) -> Result<ReaderShareLeg, String> {
    if tokens.is_empty() {
        return Err("reader-share leg: empty prompt".to_string());
    }
    if gen_len == 0 {
        return Err("reader-share leg: zero generation length".to_string());
    }
    let layer_types = body.layer_types().to_vec();
    let l = tokens.len();
    let total = l + gen_len;
    let mut census_config = config.clone();
    census_config.block_size = total;
    let kvd = kv_dim(config);
    let mut cache = HybridCache::with_layer_types_bounded(&census_config, &layer_types, total);
    let mut scratch = HybridForwardScratch::new(&census_config);
    scratch.sink_audit_q = Some(SinkAuditQCapture::new(&census_config, &layer_types, total));
    let mut logits = vec![0.0f32; census_config.vocab_size];
    let mut golden = GoldenNllScratch::with_vocab(census_config.vocab_size);
    let mut nlls: Vec<f64> = Vec::with_capacity(l.saturating_sub(1));
    let mut gen_ids: Vec<usize> = Vec::with_capacity(gen_len);
    for pos in 0..l {
        if let Some(cap) = scratch.sink_audit_q.as_mut() {
            cap.pos = pos;
        }
        let out = body.forward_step(
            &mut logits,
            &mut cache,
            tokens[pos],
            pos,
            &census_config,
            &mut scratch,
            rope_freq,
        );
        if pos + 1 < l {
            let reading = golden.read_target(out, tokens[pos + 1]);
            nlls.push(reading.nll);
        } else {
            gen_ids.push(argmax_first(out));
        }
    }
    let mut cur = gen_ids[0];
    for g in 1..gen_len {
        let pos = l + g - 1;
        if let Some(cap) = scratch.sink_audit_q.as_mut() {
            cap.pos = pos;
        }
        let out = body.forward_step(
            &mut logits,
            &mut cache,
            cur,
            pos,
            &census_config,
            &mut scratch,
            rope_freq,
        );
        cur = argmax_first(out);
        gen_ids.push(cur);
    }

    // Harvest BEFORE any scoring — a torn capture refuses the leg.
    let qcap = scratch
        .sink_audit_q
        .take()
        .ok_or_else(|| "reader-share capture vanished".to_string())?;
    let attn_layers = qcap.attn_layers.clone();
    let n_written = l + gen_len - 1;
    let kv = SinkAuditKVCapture::extract(
        &attn_layers,
        |slot| {
            let layer = &cache.kv_cache.layers[attn_layers[slot]];
            (layer.key.as_slice(), layer.value.as_slice())
        },
        n_written,
        kvd,
        census_config.n_kv_head,
        census_config.head_dim,
    );
    let q_positions: Vec<usize> = (l - 1..l + gen_len - 1).collect();
    let q_dim = census_config.n_head * census_config.head_dim;
    let mut q_rows = Vec::with_capacity(attn_layers.len());
    for slot in 0..attn_layers.len() {
        let mut rows = Vec::with_capacity(q_positions.len() * q_dim);
        for &p in &q_positions {
            let off = p * q_dim;
            rows.extend_from_slice(&qcap.q_rows[slot][off..off + q_dim]);
        }
        q_rows.push(rows);
    }

    let gen_text = decode(&gen_ids);
    let exact = score_generation(&gen_text, gold).exact;
    let mean = nlls.iter().sum::<f64>() / nlls.len().max(1) as f64;
    Ok(ReaderShareLeg {
        prompt_tokens: l,
        spans,
        gen_ids,
        gen_text,
        exact,
        mean_prompt_nll: mean,
        nll_count: nlls.len(),
        capture: ReaderShareCapture {
            attn_layers,
            n_written,
            k_rows: kv.key_rows,
            q_rows,
            q_positions,
            kv_dim: kvd,
            head_dim: census_config.head_dim,
            n_head: census_config.n_head,
            n_kv_head: census_config.n_kv_head,
        },
    })
}

/// The task row order (fixed everywhere — payload rows and the leg walk).
pub const READER_SHARE_TASKS: [ReaderShareTask; 2] =
    [ReaderShareTask::SingleKey, ReaderShareTask::MultiKey];

/// One frozen corpus row as parsed from the corpus file (the trial plus
/// its advisory token spans — advisory because the tokenizer that derived
/// them is recorded in the file header, never assumed).
#[derive(Debug, Clone)]
pub struct FrozenTrial {
    pub index: usize,
    pub trial: ReaderShareTrial,
    pub prompt_tokens: usize,
    pub spans: ReaderShareTokenSpans,
}

/// Serialize the frozen corpus (bespoke line format, zero deps):
/// header, then one `trial ...` line + one `TEXT ...` line per trial.
/// The trial text is a single line by construction (fillers are line
/// slices, the needles and the question carry no newline).
pub fn freeze_corpus(trials: &[FrozenTrial], length: usize) -> String {
    let mut s = String::with_capacity(1 << 16);
    s.push_str(&format!(
        "i1397-corpus-1 length={length} trials={} tokenizer=qwen-bpe\n",
        trials.len()
    ));
    for t in trials {
        let sp = &t.trial;
        s.push_str(&format!(
            "trial i={} task={} band={} keys={} gold={} ptoks={} nc={}:{} gc={}:{} qc={}:{} tn={}:{} tg={}:{} tq={}:{}\n",
            t.index,
            sp.task.name(),
            sp.band,
            sp.key_count,
            sp.gold,
            t.prompt_tokens,
            sp.needle_char_span.0,
            sp.needle_char_span.1,
            sp.gold_char_span.0,
            sp.gold_char_span.1,
            sp.query_char_span.0,
            sp.query_char_span.1,
            t.spans.needle.0,
            t.spans.needle.1,
            t.spans.gold.0,
            t.spans.gold.1,
            t.spans.query.0,
            t.spans.query.1,
        ));
        s.push_str("TEXT ");
        s.push_str(&t.trial.text);
        s.push('\n');
    }
    s
}

/// Parse the frozen corpus. A malformed line refuses (the frozen bytes
/// are the truth — never a best-effort parse).
pub fn parse_frozen_corpus(bytes: &str) -> Result<(usize, Vec<FrozenTrial>), String> {
    let mut lines = bytes.lines();
    let header = lines
        .next()
        .ok_or("frozen corpus is empty")?
        .trim()
        .to_string();
    let mut parts = header.split_whitespace();
    if parts.next() != Some("i1397-corpus-1") {
        return Err(format!(
            "frozen corpus header {:?} is not i1397-corpus-1",
            header
        ));
    }
    let mut length = None;
    for p in parts {
        if let Some(v) = p.strip_prefix("length=") {
            length = v.parse::<usize>().ok();
        }
    }
    let length = length.ok_or("frozen corpus header missing length=")?;
    let mut trials = Vec::new();
    let mut pending: Option<(usize, ReaderShareTrial, usize, ReaderShareTokenSpans)> = None;
    for line in lines {
        if let Some(rest) = line.strip_prefix("TEXT ") {
            let (idx, mut trial, ptoks, spans) =
                pending.take().ok_or("TEXT line without a trial line")?;
            trial.text = rest.to_string();
            trials.push(FrozenTrial {
                index: idx,
                trial,
                prompt_tokens: ptoks,
                spans,
            });
            continue;
        }
        if line.starts_with("trial ") {
            if pending.is_some() {
                return Err("trial line without its TEXT line".to_string());
            }
            pending = Some(parse_trial_line(line)?);
        }
    }
    if pending.is_some() {
        return Err("trailing trial line without its TEXT line".to_string());
    }
    Ok((length, trials))
}

#[allow(clippy::too_many_lines)] // the flat record grammar, one arm per field
fn parse_trial_line(
    line: &str,
) -> Result<(usize, ReaderShareTrial, usize, ReaderShareTokenSpans), String> {
    let mut index = None;
    let mut task = None;
    let mut band = None;
    let mut keys = None;
    let mut gold = None;
    let mut ptoks = None;
    let mut nc = None;
    let mut gc = None;
    let mut qc = None;
    let mut tn = None;
    let mut tg = None;
    let mut tq = None;
    for tok in line.split_whitespace().skip(1) {
        let (k, v) = tok
            .split_once('=')
            .ok_or_else(|| format!("trial field {tok:?} has no '='"))?;
        match k {
            "task" => task = Some(ReaderShareTask::parse(v).ok_or("bad task spelling")?),
            "gold" => gold = Some(v.to_string()),
            "ptoks" => ptoks = v.parse::<usize>().ok(),
            "keys" => keys = v.parse::<usize>().ok(),
            "band" => band = v.parse::<usize>().ok(),
            "i" => index = v.parse::<usize>().ok(),
            "nc" => nc = Some(parse_span(v)?),
            "gc" => gc = Some(parse_span(v)?),
            "qc" => qc = Some(parse_span(v)?),
            "tn" => tn = Some(parse_span(v)?),
            "tg" => tg = Some(parse_span(v)?),
            "tq" => tq = Some(parse_span(v)?),
            _ => return Err(format!("unknown trial field {k:?}")),
        }
    }
    Ok((
        index.ok_or("trial line missing i=")?,
        ReaderShareTrial {
            task: task.ok_or("trial line missing task=")?,
            key_count: keys.ok_or("trial line missing keys=")?,
            band: band.ok_or("trial line missing band=")?,
            text: String::new(),
            gold: gold.ok_or("trial line missing gold=")?,
            needle_char_span: nc.ok_or("trial line missing nc=")?,
            gold_char_span: gc.ok_or("trial line missing gc=")?,
            query_char_span: qc.ok_or("trial line missing qc=")?,
        },
        ptoks.ok_or("trial line missing ptoks=")?,
        ReaderShareTokenSpans {
            needle: tn.ok_or("trial line missing tn=")?,
            gold: tg.ok_or("trial line missing tg=")?,
            query: tq.ok_or("trial line missing tq=")?,
        },
    ))
}

fn parse_span(v: &str) -> Result<(usize, usize), String> {
    let (a, b) = v
        .split_once(':')
        .ok_or_else(|| format!("span {v:?} has no ':'"))?;
    Ok((
        a.parse::<usize>()
            .map_err(|_| format!("span {v:?} start"))?,
        b.parse::<usize>().map_err(|_| format!("span {v:?} end"))?,
    ))
}

// ── the durable state dir (the issue-1241 law: never /tmp) ─────────

/// One leg's metadata row (one bespoke line; `gentext=` runs to end of
/// line — the decoded generation is digits, never a newline).
#[derive(Debug, Clone, PartialEq)]
pub struct LegRow {
    pub index: usize,
    pub task: ReaderShareTask,
    pub band: usize,
    pub key_count: usize,
    pub gold: String,
    pub prompt_tokens: usize,
    pub gen_len: usize,
    pub gen_ids: Vec<usize>,
    pub exact: bool,
    pub mean_prompt_nll: f64,
    pub nll_count: usize,
    pub char_spans: [(usize, usize); 3],
    pub tok_spans: [(usize, usize); 3],
    pub capture_digest: String,
    pub corpus_digest: String,
    pub model_digest: String,
    pub gen_text: String,
}

/// The one-line leg row.
#[must_use]
pub fn leg_row_line(r: &LegRow) -> String {
    let sp3 = |s: &[(usize, usize); 3]| {
        s.iter()
            .map(|(a, b)| format!("{a}:{b}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let ids = r
        .gen_ids
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "leg i={} task={} band={} keys={} gold={} ptoks={} genlen={} genids={} exact={} \
         nllmean={:.9} nlln={} spans={} tspans={} krows={} corpus={} model={} gentext={}",
        r.index,
        r.task.name(),
        r.band,
        r.key_count,
        r.gold,
        r.prompt_tokens,
        r.gen_len,
        ids,
        usize::from(r.exact),
        r.mean_prompt_nll,
        r.nll_count,
        sp3(&r.char_spans),
        sp3(&r.tok_spans),
        r.capture_digest,
        r.corpus_digest,
        r.model_digest,
        r.gen_text,
    )
}

/// Parse one leg row.
pub fn parse_leg_row(line: &str) -> Result<LegRow, String> {
    let (head, gen_text) = line
        .split_once(" gentext=")
        .ok_or("leg row missing gentext=")?;
    let mut index = None;
    let mut task = None;
    let mut band = None;
    let mut keys = None;
    let mut gold = None;
    let mut ptoks = None;
    let mut genlen = None;
    let mut gen_ids = Vec::new();
    let mut exact = None;
    let mut nllmean = None;
    let mut nlln = None;
    let mut spans = None;
    let mut tspans = None;
    let mut krows = None;
    let mut corpus = None;
    let mut model = None;
    for tok in head.split_whitespace().skip(1) {
        let (k, v) = tok
            .split_once('=')
            .ok_or_else(|| format!("leg field {tok:?} has no '='"))?;
        match k {
            "i" => index = v.parse::<usize>().ok(),
            "task" => task = Some(ReaderShareTask::parse(v).ok_or("bad task spelling")?),
            "band" => band = v.parse::<usize>().ok(),
            "keys" => keys = v.parse::<usize>().ok(),
            "gold" => gold = Some(v.to_string()),
            "ptoks" => ptoks = v.parse::<usize>().ok(),
            "genlen" => genlen = v.parse::<usize>().ok(),
            "genids" => {
                gen_ids = v
                    .split(',')
                    .map(|x| x.parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "bad genids".to_string())?;
            }
            "exact" => exact = v.parse::<usize>().ok().map(|x| x == 1),
            "nllmean" => nllmean = v.parse::<f64>().ok(),
            "nlln" => nlln = v.parse::<usize>().ok(),
            "spans" => spans = Some(parse_span3(v)?),
            "tspans" => tspans = Some(parse_span3(v)?),
            "krows" => krows = Some(v.to_string()),
            "corpus" => corpus = Some(v.to_string()),
            "model" => model = Some(v.to_string()),
            _ => return Err(format!("unknown leg field {k:?}")),
        }
    }
    Ok(LegRow {
        index: index.ok_or("leg row missing i=")?,
        task: task.ok_or("leg row missing task=")?,
        band: band.ok_or("leg row missing band=")?,
        key_count: keys.ok_or("leg row missing keys=")?,
        gold: gold.ok_or("leg row missing gold=")?,
        prompt_tokens: ptoks.ok_or("leg row missing ptoks=")?,
        gen_len: genlen.ok_or("leg row missing genlen=")?,
        gen_ids,
        exact: exact.ok_or("leg row missing exact=")?,
        mean_prompt_nll: nllmean.ok_or("leg row missing nllmean=")?,
        nll_count: nlln.ok_or("leg row missing nlln=")?,
        char_spans: spans.ok_or("leg row missing spans=")?,
        tok_spans: tspans.ok_or("leg row missing tspans=")?,
        capture_digest: krows.ok_or("leg row missing krows=")?,
        corpus_digest: corpus.unwrap_or_default(),
        model_digest: model.unwrap_or_default(),
        gen_text: gen_text.to_string(),
    })
}

fn parse_span3(v: &str) -> Result<[(usize, usize); 3], String> {
    let parts: Vec<&str> = v.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("span triple {v:?} does not carry 3 entries"));
    }
    Ok([
        parse_span(parts[0])?,
        parse_span(parts[1])?,
        parse_span(parts[2])?,
    ])
}

/// The resumable state dir: durable rows + capture bins + the frozen
/// corpus copies + the summary payload. Every write lands tmp+rename;
/// a leg's row is the commit point and its bin's BLAKE3 is verified on
/// resume.
pub struct ReaderShareState {
    pub root: std::path::PathBuf,
}

impl ReaderShareState {
    pub fn open(root: &std::path::Path) -> Result<Self, String> {
        std::fs::create_dir_all(root).map_err(|e| format!("state dir {}: {e}", root.display()))?;
        Ok(Self {
            root: root.to_path_buf(),
        })
    }

    pub fn corpus_path(&self, length: usize) -> std::path::PathBuf {
        self.root.join(format!("corpus_{length}.txt"))
    }

    pub fn identity_payload_path(&self, length: usize) -> std::path::PathBuf {
        self.root.join(format!("identity_{length}.payload"))
    }

    pub fn identity_row_path(&self, length: usize) -> std::path::PathBuf {
        self.root.join(format!("identity_{length}.row"))
    }

    pub fn leg_dir(&self, length: usize, task: ReaderShareTask) -> std::path::PathBuf {
        self.root
            .join("legs")
            .join(length.to_string())
            .join(task.name())
    }

    fn leg_paths(
        &self,
        length: usize,
        task: ReaderShareTask,
        i: usize,
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let dir = self.leg_dir(length, task);
        (
            dir.join(format!("leg_{i:03}.row")),
            dir.join(format!("leg_{i:03}.bin")),
        )
    }

    /// The next leg index to run: the first index whose row is missing
    /// or whose bin digest does not verify (a torn bin is re-run, never
    /// trusted).
    pub fn next_leg_index(&self, length: usize, task: ReaderShareTask) -> usize {
        let mut i = 0usize;
        loop {
            let (row_path, bin_path) = self.leg_paths(length, task, i);
            let Ok(row_text) = std::fs::read_to_string(&row_path) else {
                return i;
            };
            let Ok(row) = parse_leg_row(row_text.trim()) else {
                return i;
            };
            let Ok(bin) = std::fs::read(&bin_path) else {
                return i;
            };
            let digest = blake3::hash(&bin).to_hex().to_string();
            if digest != row.capture_digest {
                return i;
            }
            i += 1;
        }
    }

    /// Write one leg: capture bin first (tmp+rename), then the metadata
    /// row (tmp+rename) — the row is the commit point.
    pub fn write_leg(
        &self,
        length: usize,
        task: ReaderShareTask,
        row: &LegRow,
        capture: &ReaderShareCapture,
    ) -> Result<(), String> {
        let dir = self.leg_dir(length, task);
        std::fs::create_dir_all(&dir).map_err(|e| format!("leg dir {}: {e}", dir.display()))?;
        let (row_path, bin_path) = self.leg_paths(length, task, row.index);
        let tmp = bin_path.with_extension("bin.tmp");
        {
            let f = std::fs::File::create(&tmp)
                .map_err(|e| format!("create {}: {e}", tmp.display()))?;
            let mut w = std::io::BufWriter::new(f);
            capture
                .write_le(&mut w)
                .map_err(|e| format!("write capture: {e}"))?;
            w.flush().map_err(|e| format!("flush capture: {e}"))?;
        }
        std::fs::rename(&tmp, &bin_path).map_err(|e| format!("rename {}: {e}", tmp.display()))?;
        let row_tmp = row_path.with_extension("row.tmp");
        std::fs::write(&row_tmp, leg_row_line(row)).map_err(|e| format!("write row: {e}"))?;
        std::fs::rename(&row_tmp, &row_path).map_err(|e| format!("rename row: {e}"))?;
        Ok(())
    }

    /// Read one leg row, verifying its capture bin's digest (a torn bin
    /// reads as absent).
    pub fn read_leg(&self, length: usize, task: ReaderShareTask, i: usize) -> Option<LegRow> {
        let (row_path, bin_path) = self.leg_paths(length, task, i);
        let row_text = std::fs::read_to_string(&row_path).ok()?;
        let row = parse_leg_row(row_text.trim()).ok()?;
        let bin = std::fs::read(&bin_path).ok()?;
        let digest = blake3::hash(&bin).to_hex().to_string();
        (digest == row.capture_digest).then_some(row)
    }

    /// All valid leg rows for (length, task), index-ordered until the
    /// first gap.
    pub fn read_all_legs(&self, length: usize, task: ReaderShareTask, want: usize) -> Vec<LegRow> {
        let mut rows = Vec::with_capacity(want);
        for i in 0..want {
            match self.read_leg(length, task, i) {
                Some(r) => rows.push(r),
                None => break,
            }
        }
        rows
    }

    /// Atomic write (tmp+rename) for rows, payloads, summaries.
    pub fn write_atomic(&self, path: &std::path::Path, bytes: &str) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", tmp.display()))?;
        Ok(())
    }
}

// ── the readshare1 summary payload ─────────────────────────────────────

/// One (task, band) aggregate row of the T1a summary.
#[derive(Debug, Clone, PartialEq)]
pub struct SummaryRow {
    pub task: ReaderShareTask,
    pub band: usize,
    pub trials: usize,
    pub exact_hits: usize,
    pub mean_bits: Option<f64>,
}

/// The T1a summary: what ran, what it scored, the controls.
#[derive(Debug, Clone, PartialEq)]
pub struct ReaderShareSummary {
    pub length: usize,
    pub model_digest: String,
    pub corpus_digest: String,
    pub identity_passed: bool,
    pub identity_digest: String,
    pub rows: Vec<SummaryRow>,
    pub legs_per_task: Vec<(ReaderShareTask, usize)>,
    pub wanted_per_task: usize,
    /// `None` = the determinism anchors have not run yet (a later pass
    /// or flag); `Some(ok)` = both task anchors ran and agreed (or not).
    pub anchor_ok: Option<bool>,
    pub parse_null: usize,
}

/// The canonical `readshare1` payload — fixed precision, deterministic
/// layout, BLAKE3-digested by the bin.
#[must_use]
pub fn reader_share_summary_payload(s: &ReaderShareSummary) -> String {
    let mut out = String::with_capacity(2048);
    let id16 = |h: &str| h.get(..16).unwrap_or(h).to_string();
    out.push_str(&format!(
        "{} length={} model={} corpus={} identity={}:{}\n",
        READSHARE_MAGIC,
        s.length,
        id16(&s.model_digest),
        id16(&s.corpus_digest),
        if s.identity_passed { "PASS" } else { "FAIL" },
        id16(&s.identity_digest),
    ));
    for r in &s.rows {
        let b = r
            .mean_bits
            .map(|x| format!("{x:.9}"))
            .unwrap_or_else(|| "NA".to_string());
        out.push_str(&format!(
            "task {} band {} trials={} hits={} bits={}\n",
            r.task.name(),
            r.band,
            r.trials,
            r.exact_hits,
            b
        ));
    }
    for (task, have) in &s.legs_per_task {
        out.push_str(&format!(
            "legs {}={}/{}\n",
            task.name(),
            have,
            s.wanted_per_task
        ));
    }
    match s.anchor_ok {
        None => out.push_str("anchor pending\n"),
        Some(true) => out.push_str("anchor PASS\n"),
        Some(false) => out.push_str("anchor FAIL\n"),
    }
    out.push_str(&format!("controls parse_null={}\n", s.parse_null));
    out
}

/// The BLAKE3 pin over the `readshare1` payload.
#[must_use]
pub fn reader_share_summary_digest(s: &ReaderShareSummary) -> [u8; 32] {
    *blake3::hash(reader_share_summary_payload(s).as_bytes()).as_bytes()
}

/// Aggregate leg rows into the (task, band) summary rows (the gold
/// bits/byte axis recomputed from the stored generations — never
/// hand-typed).
#[must_use]
pub fn aggregate_summary_rows(rows: &[LegRow]) -> Vec<SummaryRow> {
    let mut out = Vec::new();
    for task in READER_SHARE_TASKS {
        for band in 0..3usize {
            let sel: Vec<&LegRow> = rows
                .iter()
                .filter(|r| r.task == task && r.band == band)
                .collect();
            if sel.is_empty() {
                continue;
            }
            let hits = sel.iter().filter(|r| r.exact).count();
            let bits: Vec<f64> = sel
                .iter()
                .filter_map(|r| score_generation(&r.gen_text, &r.gold).gold_bits_per_byte)
                .collect();
            let mean = (!bits.is_empty()).then(|| bits.iter().sum::<f64>() / bits.len() as f64);
            out.push(SummaryRow {
                task,
                band,
                trials: sel.len(),
                exact_hits: hits,
                mean_bits: mean,
            });
        }
    }
    out
}

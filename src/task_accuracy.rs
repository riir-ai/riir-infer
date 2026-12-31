//! task_accuracy — i1394 Lane B B-T1: the base-accuracy admissibility
//! harness over the Qwen3.5-0.8B dense control (plan 647 P-T1.1/P-T1.1a).
//!
//! **Posture (the prereg's pre-cell correction):** the admissibility
//! verdict binds the posture B-T2's deltas will read — riir-infer's own
//! dense forward over `Qwen3.5-0.8B-Base-Q8_0.gguf` (the census control,
//! dequantized f32 weights), scored through `golden_nll`'s f64 reader
//! with the pinned fold order (Issue 940). A python/bf16 side-read can
//! corroborate but can never produce the verdict (Bench-023's
//! same-posture law).
//!
//! **Axes** (the five A-T0 mini sets, 1393's counts): 1-token
//! MMLU-Knowledge n=120 + MMLU-Reasoning n=120 (letter-token NLL at the
//! post-`Answer:` position, one forward per item), direct arithmetic
//! n=100 (the FULL single-digit space — every `a+b ≤ 9` and `a-b ≥ 0`
//! pair exactly once — answer-position logits ranked over the in-context
//! digit-token map), TriviaQA n=200 (candidate answers ranked by their
//! per-answer NLL SUM — the recipe's frozen observable; disclosed length
//! bias: shorter candidates sum less), GSM8K n=150 (greedy short-CoT
//! generation + the reflex gold-parse discipline — expected
//! INADMISSIBLE on a 0.8B base, recorded not worked around), and one
//! prose sample (per-token NLL readout only — no accuracy window).
//!
//! **Admissibility ladder** (1393 A-1 verbatim):
//! `INSTRUMENT-FAIL > INADMISSIBLE > SATISFIED`, per axis: SATISFIED iff
//! `0.25 ≤ acc ≤ 0.95`; below `0.15 + observed_control_drop_floor` is
//! INADMISSIBLE-FLOOR (the floor-effect guard — a required ≥15pp
//! targeted drop over the best control must stay arithmetically
//! reachable); the window remainder is INADMISSIBLE. At P-T1.1 the
//! control floor is 0.0 (pre-control stage — B-T2's controls observe
//! it later; the parameter exists so the rule is one function).
//!
//! **Determinism laws:** item files are frozen BLAKE3 at first build
//! with option/letter/digit tokens PRE-ENCODED by the model's own
//! tokenizer (the harness consumes ids only — no re-tokenization drift);
//! every NLL sum is an f64 sequential `+=` over ascending positions; a
//! pick's argmin/argmax walks ascending with the strict-first-index tie
//! rule. Report-only, feature-gated, never a serving path.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::deltanet::weights::QwenDeltaNetWeights;
use crate::deltanet::{
    HybridCache, HybridForwardScratch, PrefillContext, effective_rotary_dim, forward_qwen_deltanet,
    prefill_qwen_deltanet_into,
};
use crate::golden_nll::GoldenNllScratch;
use crate::rope::RopeFreqTable;
use crate::tokenizer::BpeTokenizer;
use crate::types::Config;

// ── Axes ────────────────────────────────────────────────────────────────

/// The six P-T1.1 axes (five accuracy mini sets + the prose NLL readout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    MmluKnowledge,
    MmluReasoning,
    DirectArith,
    Trivia,
    Gsm8k,
    Prose,
}

impl Axis {
    /// Every axis the battery knows, ladder-report order.
    pub const ALL: [Axis; 6] = [
        Axis::MmluKnowledge,
        Axis::MmluReasoning,
        Axis::DirectArith,
        Axis::Trivia,
        Axis::Gsm8k,
        Axis::Prose,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            Axis::MmluKnowledge => "mmlu_knowledge",
            Axis::MmluReasoning => "mmlu_reasoning",
            Axis::DirectArith => "direct_arith",
            Axis::Trivia => "trivia",
            Axis::Gsm8k => "gsm8k",
            Axis::Prose => "prose",
        }
    }

    pub fn parse(s: &str) -> Option<Axis> {
        Axis::ALL.iter().copied().find(|a| a.name() == s)
    }

    /// The prereg's per-axis item count (0 = not counted).
    pub fn n_target(&self) -> usize {
        match self {
            Axis::MmluKnowledge | Axis::MmluReasoning => 120,
            Axis::DirectArith => 100,
            Axis::Trivia => 200,
            Axis::Gsm8k => 150,
            Axis::Prose => 1,
        }
    }

    /// Accuracy-windowed axes (prose is the NLL readout — recorded,
    /// never windowed).
    pub fn is_accuracy(&self) -> bool {
        *self != Axis::Prose
    }

    /// The axes whose scoring consumes per-item option token lists.
    pub fn uses_options(&self) -> bool {
        matches!(
            self,
            Axis::MmluKnowledge | Axis::MmluReasoning | Axis::Trivia
        )
    }
}

// ── Admissibility (1393 A-1, pre-registered — never moved post-hoc) ─────

/// The accuracy window (1393's rule, Bench 023's).
pub const ACC_WINDOW: (f64, f64) = (0.25, 0.95);
/// The floor-guard base: below `FLOOR_BASE + control_drop_floor` the
/// required ≥15pp-over-control drop is arithmetically unreachable.
pub const FLOOR_BASE: f64 = 0.15;

/// Per-axis base-accuracy verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Admissibility {
    Satisfied,
    /// Out of the [0.25, 0.95] window (ceiling included — a saturated
    /// base cannot show a drop either).
    InadmissibleWindow,
    /// Below the floor guard: the axis cannot host a 15pp-over-control
    /// required drop from this base.
    InadmissibleFloor,
}

impl Admissibility {
    pub fn label(&self) -> &'static str {
        match self {
            Admissibility::Satisfied => "SATISFIED",
            Admissibility::InadmissibleWindow => "INADMISSIBLE",
            Admissibility::InadmissibleFloor => "INADMISSIBLE-FLOOR",
        }
    }
}

/// The pre-registered rule. Floor checked first: it names the mechanism
/// (a base that cannot host the bar is a different verdict than a merely
/// out-of-window one).
pub fn admissibility_verdict(acc: f64, control_drop_floor: f64) -> Admissibility {
    if acc < FLOOR_BASE + control_drop_floor {
        Admissibility::InadmissibleFloor
    } else if !(ACC_WINDOW.0..=ACC_WINDOW.1).contains(&acc) {
        Admissibility::InadmissibleWindow
    } else {
        Admissibility::Satisfied
    }
}

// ── Item files (frozen BLAKE3 at build; ids only at run) ────────────────

/// One scored option: its frozen text + the pre-encoded continuation
/// tokens (letters: exactly 1; trivia candidates: ≥1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccuracyOption {
    pub text: String,
    pub tokens: Vec<usize>,
}

/// One frozen item. The token fields are build-time encodings — the run
/// lane consumes ids only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccuracyItem {
    pub id: String,
    pub prompt: String,
    /// Option texts + tokens (MMLU letters / trivia candidates).
    #[serde(default)]
    pub options: Vec<AccuracyOption>,
    /// Gold option index (letters/candidates) or digit 0..9 (arith).
    #[serde(default)]
    pub gold: usize,
    /// Per-option letter token (MMLU axes only; one per option).
    #[serde(default)]
    pub letter_tokens: Vec<usize>,
    /// GSM8K only: the parsed gold integer (the reflex discipline).
    #[serde(default)]
    pub gold_int: Option<i64>,
    /// Prose only: the frozen passage tokens.
    #[serde(default)]
    pub passage_tokens: Vec<usize>,
    /// MMLU only: the dataset category (split provenance).
    #[serde(default)]
    pub category: String,
}

/// One axis's frozen item file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItemSet {
    pub axis: Axis,
    /// The prereg's n this build targeted (the ladder reads it).
    pub n_target: usize,
    /// Frozen prompt-format tag (recorded verbatim in the report).
    pub prompt_style: String,
    /// Build notes: dropped items, parse fallbacks — never silently
    /// empty.
    #[serde(default)]
    pub build_notes: Vec<String>,
    /// The arith axis's in-context digit-token map (set-level — one
    /// tokenizer + one reference context).
    #[serde(default)]
    pub digit_tokens: [usize; 10],
    pub items: Vec<AccuracyItem>,
}

impl ItemSet {
    pub fn items_file_name(axis: Axis) -> String {
        format!("{}_items.jsonl", axis.name())
    }
}

/// Load one frozen item file. A missing file is a TYPED refusal naming
/// the build hint — never a silent pass.
pub fn load_item_set(path: &Path) -> Result<ItemSet> {
    if !path.exists() {
        bail!(
            "missing item file {} — run `i1394_base_accuracy --build` first",
            path.display()
        );
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let set: ItemSet = serde_json::from_str(&text)
        .with_context(|| format!("parse item file {}", path.display()))?;
    Ok(set)
}

/// Frozen BLAKE3 hex of an item file (the manifest stamp).
pub fn item_set_digest(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

// ── Deterministic selection (the house key-sort — no RNG) ──────────────

/// FNV-1a (the house constant).
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The seeded key for one item id: `fnv("{salt}:{id}")` — a stable
/// shuffle/selection key on any box.
pub fn fnv_key(salt: u64, id: &str) -> u64 {
    fnv1a(format!("{salt}:{id}").as_bytes())
}

/// Select `n` of `items` by ascending key (ties keep dataset order —
/// stable sort), where `id_of` names each item's stable id.
pub fn select_seeded<T>(
    items: Vec<T>,
    n: usize,
    salt: u64,
    id_of: &dyn Fn(&T) -> String,
) -> Vec<T> {
    if items.len() <= n {
        return items;
    }
    let mut keyed: Vec<(u64, usize, T)> = items
        .into_iter()
        .enumerate()
        .map(|(i, t)| (fnv_key(salt, &id_of(&t)), i, t))
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    keyed.truncate(n);
    keyed.sort_by_key(|(_, i, _)| *i);
    keyed.into_iter().map(|(_, _, t)| t).collect()
}

// ── Dataset pages (the datasets-server envelope) ───────────────────────

/// One datasets-server page file: `{"features":…, "rows":[{"row_idx":…,
/// "row":{…}}], "num_rows_total":…}`. Only `rows` is read.
#[derive(Debug, Clone, Deserialize)]
pub struct DatasetPage {
    pub rows: Vec<PageRow>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PageRow {
    pub row_idx: serde_json::Value,
    pub row: serde_json::Value,
}

/// Load every `*.json` page in `dir` in sorted filename order; page
/// files are FROZEN inputs — the reader never writes them.
pub fn load_pages(dir: &Path) -> Result<Vec<DatasetPage>> {
    if !dir.is_dir() {
        bail!(
            "missing dataset page dir {} — fetch it first",
            dir.display()
        );
    }
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("read {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|e| e.to_str()) == Some("json")
                && p.file_stem().and_then(|s| s.to_str()).is_some_and(|s| {
                    s.rsplit_once('-').is_some_and(|(_, tail)| {
                        !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit())
                    })
                })
        })
        .collect();
    paths.sort();
    if paths.is_empty() {
        bail!("no dataset pages in {} — fetch them first", dir.display());
    }
    let mut pages = Vec::with_capacity(paths.len());
    for p in paths {
        let text = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let page: DatasetPage = serde_json::from_str(&text)
            .with_context(|| format!("parse dataset page {}", p.display()))?;
        pages.push(page);
    }
    Ok(pages)
}

// ── Prompt formats (frozen constants — stamped into the item files) ────

pub const PROMPT_STYLE_MMLU: &str = "mmlu_pro_letter_v1";
pub const PROMPT_STYLE_TRIVIA: &str = "trivia_qa_continuation_v1";
pub const PROMPT_STYLE_ARITH: &str = "direct_arith_few3_v1";
pub const PROMPT_STYLE_GSM8K: &str = "gsm8k_few5_from_rows_v1";
pub const PROMPT_STYLE_PROSE: &str = "prose_passage_v1";

/// The MMLU letter universe (MMLU-Pro carries 4..=10 options).
pub const MMLU_LETTERS: [char; 10] = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'];

/// The direct-arith few-shot prefix (frozen — three single-digit
/// exemplars teach the `a op b = d` shape; every exemplar answer is one
/// digit so the format never previews a multi-digit answer).
pub const ARITH_EXEMPLARS: &str = "2 + 5 = 7\n9 - 3 = 6\n4 + 4 = 8\n\n";

/// The digit-map reference context: the exemplars + one in-format
/// prompt; digits appended to THIS text derive the answer-position
/// surface (the grafts in-context derivation).
pub fn arith_digit_reference() -> String {
    format!("{ARITH_EXEMPLARS}1 + 2 = ")
}

/// The prose passage: a fixed public-domain excerpt (Austen, Pride and
/// Prejudice ch. 1 — PD-US/PD-world), ~120 words. NLL readout only.
pub const PROSE_PASSAGE: &str = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters. My dear Mr. Bennet, said his lady to him one day, have you heard that Netherfield Park is let at last? Mr. Bennet replied that he had not. But it is, returned she; for Mrs. Long has just been here, and she told me all about it.";

// ── Builders (pure; encode steps separated for determinism) ────────────

/// GSM8K gold parse — the reflex discipline verbatim (`gsm8k_gold_of`):
/// the number after the LAST `####`, thousands separators stripped.
pub fn gsm8k_gold_of(answer: &str) -> Option<i64> {
    answer
        .rsplit_once("####")
        .and_then(|(_, tail)| tail.trim().replace(',', "").parse::<i64>().ok())
}

/// GSM8K prediction parse: the text after the last `####` first, else
/// the LAST integer run in the generation (the standard lenient
/// fallback; parse failures are wrong, never skipped).
pub fn gsm8k_parse_prediction(text: &str) -> Option<i64> {
    if let Some((_, tail)) = text.rsplit_once("####")
        && let Ok(v) = tail.trim().replace(',', "").parse::<i64>()
    {
        return Some(v);
    }
    last_integer_run(text)
}

/// The last maximal ASCII-digit run in `text` (no sign — GSM8K golds are
/// non-negative), scanned right-to-left deterministically.
pub fn last_integer_run(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    let mut end = bytes.len();
    while end > 0 {
        let start = bytes[..end]
            .iter()
            .rposition(|b| b.is_ascii_digit())
            .map(|p| p + 1)
            .unwrap_or(0);
        let run_start = {
            let mut s = start;
            while s > 0 && bytes[s - 1].is_ascii_digit() {
                s -= 1;
            }
            s
        };
        if run_start < start {
            let digits = &text[run_start..start];
            // Bound the parse width (i64 overflow on a degenerate run).
            if (digits.len() <= 18)
                && let Ok(v) = digits.parse::<i64>()
            {
                return Some(v);
            }
            end = run_start;
        } else {
            return None;
        }
    }
    None
}

/// Strip the GSM8K calculator annotations (`<<…>>`) from a CoT answer —
/// the few-shot prompt renders the plain arithmetic.
pub fn strip_calculator_annotations(answer: &str) -> String {
    let mut out = String::with_capacity(answer.len());
    let mut rest = answer;
    while let Some((head, tail)) = rest.split_once("<<") {
        out.push_str(head);
        match tail.split_once(">>") {
            Some((_, after)) => rest = after,
            None => {
                // Unclosed span: keep the literal tail (never guess).
                out.push_str("<<");
                out.push_str(tail);
                rest = "";
                break;
            }
        }
    }
    out.push_str(rest);
    out
}

/// MMLU item draft (pre-tokenization): prompt/gold/category frozen text.
#[derive(Debug, Clone)]
pub struct MmluDraft {
    pub id: String,
    pub prompt: String,
    pub gold: usize,
    pub category: String,
}

/// Build MMLU drafts from dataset rows. `reasoning` selects the
/// `math` category (the 073 paper's Knowledge/Math mapping — disclosed
/// in the report); knowledge = every other category. Options render
/// A..k; a row with > 10 options refuses typed (the letter universe
/// bound).
pub fn build_mmlu_drafts(
    rows: Vec<serde_json::Value>,
    reasoning: bool,
    n: usize,
    salt: u64,
) -> Result<Vec<MmluDraft>> {
    let mut pool: Vec<MmluDraft> = Vec::new();
    for row in rows {
        let category = row
            .get("category")
            .and_then(|v| v.as_str())
            .context("mmlu row missing category")?
            .to_string();
        let is_math = category == "math";
        if is_math != reasoning {
            continue;
        }
        let question = row
            .get("question")
            .and_then(|v| v.as_str())
            .context("mmlu row missing question")?
            .trim()
            .to_string();
        let options: Vec<String> = row
            .get("options")
            .and_then(|v| v.as_array())
            .context("mmlu row missing options")?
            .iter()
            .map(|o| o.as_str().unwrap_or_default().trim().to_string())
            .collect();
        if options.is_empty() || options.len() > MMLU_LETTERS.len() {
            bail!(
                "mmlu row carries {} options (need 1..={})",
                options.len(),
                MMLU_LETTERS.len()
            );
        }
        let gold_idx = row
            .get("answer_index")
            .and_then(|v| v.as_i64())
            .context("mmlu row missing answer_index")?;
        if gold_idx < 0 || gold_idx as usize >= options.len() {
            bail!("mmlu gold index {} out of range", gold_idx);
        }
        let qid = row
            .get("question_id")
            .map(value_id_string)
            .unwrap_or_else(|| "unknown".to_string());
        let mut prompt = question.clone();
        prompt.push('\n');
        for (i, opt) in options.iter().enumerate() {
            prompt.push_str(&format!("{}. {}\n", MMLU_LETTERS[i], opt));
        }
        prompt.push_str("Answer:");
        pool.push(MmluDraft {
            id: qid,
            prompt,
            gold: gold_idx as usize,
            category,
        });
    }
    Ok(select_seeded(pool, n, salt, &|d: &MmluDraft| d.id.clone()))
}

/// TriviaQA item draft (pre-tokenization).
#[derive(Debug, Clone)]
pub struct TriviaDraft {
    pub id: String,
    pub prompt: String,
    pub gold: String,
    pub distractors: Vec<String>,
}

/// Build trivia drafts: prompt `Question: {q}\nAnswer:`, gold =
/// `answer.value`, distractors = 3 DISTINCT golds of OTHER selected
/// items (seeded key-sort walk; a gold equal to this item's own gold or
/// already-picked is skipped — the walk is deterministic).
pub fn build_trivia_drafts(
    rows: Vec<serde_json::Value>,
    n: usize,
    salt: u64,
) -> Result<Vec<TriviaDraft>> {
    struct RawTrivia {
        id: String,
        question: String,
        gold: String,
    }
    let mut pool: Vec<RawTrivia> = Vec::new();
    for row in rows {
        let question = row
            .get("question")
            .and_then(|v| v.as_str())
            .context("trivia row missing question")?
            .trim()
            .to_string();
        let gold = row
            .get("answer")
            .and_then(|a| a.get("value"))
            .and_then(|v| v.as_str())
            .context("trivia row missing answer.value")?
            .trim()
            .to_string();
        if question.is_empty() || gold.is_empty() {
            continue;
        }
        let id = row
            .get("question_id")
            .map(value_id_string)
            .unwrap_or_else(|| format!("row{}", fnv1a(question.as_bytes())));
        pool.push(RawTrivia { id, question, gold });
    }
    let selected = select_seeded(pool, n, salt, &|r: &RawTrivia| r.id.clone());
    if selected.len() < 4 {
        bail!(
            "trivia build: {} usable rows — need ≥4 for the distractor pool",
            selected.len()
        );
    }
    let mut drafts = Vec::with_capacity(selected.len());
    for (i, item) in selected.iter().enumerate() {
        // Distractor walk: other items in selection order, keyed by the
        // item's own salt+id; 3 distinct, none equal to this gold.
        let mut keyed: Vec<(u64, usize, &str)> = selected
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(j, other)| {
                (
                    fnv_key(salt.wrapping_add(0x9E37), &other.id),
                    j,
                    other.gold.as_str(),
                )
            })
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut distractors: Vec<String> = Vec::with_capacity(3);
        for (_, _, gold) in keyed {
            if distractors.len() == 3 {
                break;
            }
            if gold == item.gold || distractors.iter().any(|d| d == gold) {
                continue;
            }
            distractors.push(gold.to_string());
        }
        if distractors.len() != 3 {
            bail!(
                "trivia item {}: only {} distinct distractors",
                item.id,
                distractors.len()
            );
        }
        drafts.push(TriviaDraft {
            id: item.id.clone(),
            prompt: format!("Question: {}\nAnswer:", item.question),
            gold: item.gold.clone(),
            distractors,
        });
    }
    Ok(drafts)
}

/// Direct-arith items: the FULL single-digit space — every `a+b ≤ 9`
/// (55 pairs) and every `a−b ≥ 1` (45 pairs) — exactly 100 items, no
/// sampling. Order = seeded key-sort (the paper's n=100 at full
/// coverage; every gold is one digit).
pub fn build_arith_drafts(salt: u64) -> Vec<(String, String, usize)> {
    let mut items: Vec<(String, String, u64, usize)> = Vec::new();
    for a in 0..=9i64 {
        for b in 0..=9i64 {
            if a + b <= 9 {
                items.push((
                    format!("add{a}+{b}"),
                    format!("{a} + {b} = "),
                    fnv_key(salt, &format!("add:{a}:{b}")),
                    (a + b) as usize,
                ));
            }
            if b < a {
                items.push((
                    format!("sub{a}-{b}"),
                    format!("{a} - {b} = "),
                    fnv_key(salt, &format!("sub:{a}:{b}")),
                    (a - b) as usize,
                ));
            }
        }
    }
    let mut keyed: Vec<(u64, usize, (String, String, usize))> = items
        .into_iter()
        .enumerate()
        .map(|(i, (id, prompt, key, gold))| (key, i, (id, prompt, gold)))
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    keyed
        .into_iter()
        .map(|(_, _, (id, prompt, gold))| (id, prompt, gold))
        .collect()
}

/// GSM8K drafts: the fixed 5-shot prefix from the dataset's FIRST five
/// rows in file order (deterministic, stamped by the item digest), then
/// `Question: {q}\nAnswer:` items; gold via [`gsm8k_gold_of`].
pub fn build_gsm8k_drafts(
    rows: Vec<serde_json::Value>,
    n: usize,
    salt: u64,
) -> Result<Vec<(String, String, i64)>> {
    #[derive(Clone)]
    struct RawGsm {
        row_idx: String,
        question: String,
        gold: i64,
        cot: String,
    }
    let mut pool: Vec<RawGsm> = Vec::new();
    for row in rows {
        let question = row
            .get("question")
            .and_then(|v| v.as_str())
            .context("gsm8k row missing question")?
            .trim()
            .to_string();
        let answer = row
            .get("answer")
            .and_then(|v| v.as_str())
            .context("gsm8k row missing answer")?;
        let Some(gold) = gsm8k_gold_of(answer) else {
            continue;
        };
        let cot = strip_calculator_annotations(answer);
        let row_idx = row
            .get("row_idx")
            .map(value_id_string)
            .unwrap_or_else(|| format!("row{}", pool.len()));
        pool.push(RawGsm {
            row_idx,
            question,
            gold,
            cot,
        });
    }
    if pool.len() < 5 {
        bail!(
            "gsm8k build: {} usable rows — need ≥5 for the few-shot prefix",
            pool.len()
        );
    }
    // The few-shot prefix: the first five rows in DATASET order.
    let mut prefix = String::new();
    for ex in &pool[..5] {
        prefix.push_str(&format!(
            "Question: {}\nAnswer: {} #### {}\n\n",
            ex.question,
            ex.cot.trim(),
            ex.gold
        ));
    }
    // Items: everything after the five exemplars, seeded-select n.
    let item_pool = &pool[5..];
    let selected = select_seeded(item_pool.to_vec(), n, salt, &|r: &RawGsm| r.row_idx.clone());
    Ok(selected
        .into_iter()
        .map(|r| {
            (
                r.row_idx,
                format!("{prefix}Question: {}\nAnswer:", r.question),
                r.gold,
            )
        })
        .collect())
}

fn value_id_string(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

// ── Tokenizer encode steps (build lane only) ───────────────────────────

/// Encode one single-letter continuation: `prompt + letter` must extend
/// `encode(prompt)` by EXACTLY one token (the 1-token MMLU law).
pub fn encode_letter(tok: &BpeTokenizer, prompt: &str, letter: char) -> Result<usize> {
    let base = tok.encode(prompt);
    let with = tok.encode(&format!("{prompt}{letter}"));
    if with.len() != base.len() + 1 {
        bail!(
            "letter '{letter}' continues the prompt with {} tokens (need exactly 1)",
            with.len() - base.len()
        );
    }
    Ok(with[with.len() - 1])
}

/// The letter continuation forms tried in preference order (the first
/// that yields suffix==1 for ALL of a block's letters wins — recorded
/// in the item set's build notes). The bare-letter form fails on
/// BPEs whose tokenizer folds `:`+letter into one token (the measured
/// Qwen class); the leading-space form (" A") is lm-eval's convention.
pub const LETTER_FORMS: [&str; 3] = [" ", "\n", ""];

/// Encode a full letter block (A..k): tries [`LETTER_FORMS`] in order,
/// requiring EVERY letter to continue with exactly one token and all k
/// ids distinct (the answer surface's ambiguity guard). Returns the
/// winning form prefix + the k ids.
pub fn encode_letters_block(
    tok: &BpeTokenizer,
    prompt: &str,
    k: usize,
) -> Result<(&'static str, Vec<usize>)> {
    for form in LETTER_FORMS {
        let mut ids = Vec::with_capacity(k);
        let mut ok = true;
        for &letter in MMLU_LETTERS.iter().take(k) {
            match encode_letter(tok, &format!("{prompt}{form}"), letter) {
                Err(_) => {
                    ok = false;
                    break;
                }
                Ok(id) => ids.push(id),
            }
        }
        if ok && ids.iter().collect::<std::collections::BTreeSet<_>>().len() == k {
            return Ok((form, ids));
        }
    }
    bail!(
        "no letter continuation form works for this prompt (tried {:?})",
        LETTER_FORMS
    )
}

/// Encode one candidate continuation: `prompt + " " + text` must share
/// `encode(prompt)` as a strict prefix, with ≥1 suffix tokens (the
/// clean-boundary law — no cross-boundary BPE merge).
pub fn encode_candidate(tok: &BpeTokenizer, prompt: &str, text: &str) -> Result<Vec<usize>> {
    let base = tok.encode(prompt);
    let with = tok.encode(&format!("{prompt} {text}"));
    if with.len() <= base.len() || with[..base.len()] != base[..] {
        bail!("candidate '{text}' merges across the prompt boundary (no clean prefix)");
    }
    Ok(with[base.len()..].to_vec())
}

// ── The scorer ─────────────────────────────────────────────────────────

/// Reusable scoring runner over one (config, weights) host: the prompt
/// prefill + one-token decode steps, the golden f64 reader, and the
/// pinned first-index picks. Zero per-call allocation beyond the option
/// NLL vectors.
pub struct AccuracyScorer<'a> {
    config: &'a Config,
    weights: &'a QwenDeltaNetWeights,
    rope: RopeFreqTable,
    cache: HybridCache,
    scratch: HybridForwardScratch,
    prefill_ctx: PrefillContext,
    nll: GoldenNllScratch,
    logits: Vec<f32>,
    max_positions: usize,
}

/// One option's reading: the summed NLL + per-token values (f64).
#[derive(Debug, Clone, PartialEq)]
pub struct OptionReading {
    pub total_nll: f64,
    pub per_token: Vec<f64>,
}

impl<'a> AccuracyScorer<'a> {
    pub fn new(config: &'a Config, weights: &'a QwenDeltaNetWeights, max_positions: usize) -> Self {
        let layer_types = if weights.layer_types.is_empty() {
            vec![crate::types::DeltaNetLayerType::Attention; config.n_layer.max(1)]
        } else {
            weights.layer_types.clone()
        };
        let cache = HybridCache::with_layer_types_bounded(config, &layer_types, max_positions);
        let scratch = HybridForwardScratch::new(config);
        let prefill_ctx = PrefillContext::new(config, max_positions);
        let n = GoldenNllScratch::with_vocab(config.vocab_size);
        // The forward uses the logits buffer as its FULL activation
        // buffer (x[..n_embd] embeddings + the vocab logits tail) — the
        // generate_greedy sizing law (buf = max(n_embd, vocab)).
        let logits = vec![0.0f32; config.vocab_size.max(config.n_embd)];
        let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(config));
        Self {
            config,
            weights,
            rope,
            cache,
            scratch,
            prefill_ctx,
            nll: n,
            logits,
            max_positions,
        }
    }

    fn check_positions(&self, prompt_len: usize, extra: usize) -> Result<()> {
        if prompt_len == 0 {
            bail!("empty prompt (prefill asserts ≥1 token)");
        }
        if prompt_len + extra > self.max_positions {
            bail!(
                "prompt {} + {} steps exceeds the cache bound {}",
                prompt_len,
                extra,
                self.max_positions
            );
        }
        Ok(())
    }

    /// Prefill the prompt (fresh cache); logits = last position.
    pub fn run_prompt(&mut self, tokens: &[usize]) -> Result<()> {
        self.check_positions(tokens.len(), 0)?;
        self.cache.reset();
        prefill_qwen_deltanet_into(
            self.weights,
            self.config,
            &mut self.cache,
            tokens,
            &mut self.scratch,
            &self.rope,
            &mut self.prefill_ctx,
            &mut self.logits,
            None,
        );
        Ok(())
    }

    /// One decode step: process `token` at `pos`, logits updated.
    pub fn step_token(&mut self, token: usize, pos: usize) {
        forward_qwen_deltanet(
            &mut self.logits,
            self.weights,
            &mut self.cache,
            token,
            pos,
            self.config,
            &mut self.scratch,
            &self.rope,
        );
    }

    pub fn read_nll(&mut self, target: usize) -> f64 {
        self.nll.read_target(&self.logits, target).nll
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Arm the column push for BOTH forward paths (the i1394 pilot/B-T2
    /// posture): the prefill hook (`PrefillContext.census_column_scale`,
    /// the Issue-1241 field) + the decode twin (the scratch field). Both
    /// carry the same `(layer, column, scale)` tuple so a pushed cell
    /// reads one posture end to end. Without the `neuron_census` feature
    /// this is a typed refusal: the pilot cannot run on a build that
    /// cannot push (a silent no-op would fake dose cells).
    pub fn arm_decode_push(&mut self, layer: usize, column: u32, scale: f32) -> Result<()> {
        self.arm_block_push(layer, column, column, scale)
    }

    /// The P-T1.3b contiguous-block arm: `[col_start, col_end_incl]`
    /// scaled together on both paths. Bounds-checked at arm time against
    /// the config's MLP width (a typed refusal, never a clamped silent
    /// push — an out-of-range block would silently read as a no-op cell).
    pub fn arm_block_push(
        &mut self,
        layer: usize,
        col_start: u32,
        col_end_incl: u32,
        scale: f32,
    ) -> Result<()> {
        let mlp = self.config.mlp_hidden;
        if col_start > col_end_incl {
            bail!("block push col_start {col_start} > col_end {col_end_incl}");
        }
        if col_end_incl as usize >= mlp {
            bail!(
                "block push col_end {col_end_incl} out of range (mlp_hidden {mlp})"
            );
        }
        #[cfg(feature = "neuron_census")]
        {
            self.scratch.decode_column_scale = Some((layer, col_start, col_end_incl, scale));
            self.prefill_ctx.census_column_scale = Some((layer, col_start, col_end_incl, scale));
            Ok(())
        }
        #[cfg(not(feature = "neuron_census"))]
        {
            let _ = (layer, scale);
            bail!("decode push requires the neuron_census feature (the hook is compiled out)")
        }
    }

    /// Disarm the push on both paths (the base posture).
    pub fn disarm_decode_push(&mut self) {
        #[cfg(feature = "neuron_census")]
        {
            self.scratch.decode_column_scale = None;
            self.prefill_ctx.census_column_scale = None;
        }
        #[cfg(not(feature = "neuron_census"))]
        {}
    }

    /// MMLU letters: one prompt forward; the k letter tokens read at the
    /// final position; pick = MIN NLL (strict, ascending → first-index
    /// tie). Requires ≥1 letter, all distinct ids (the 1-token law).
    pub fn score_letters(
        &mut self,
        tok: &BpeTokenizer,
        item: &AccuracyItem,
    ) -> Result<(usize, Vec<f64>)> {
        if item.letter_tokens.is_empty() {
            bail!("item {}: no letter tokens (build bug)", item.id);
        }
        let mut seen = std::collections::BTreeSet::new();
        for (i, &t) in item.letter_tokens.iter().enumerate() {
            if !seen.insert(t) {
                bail!("item {}: letter {} shares another letter's id", item.id, i);
            }
        }
        let prompt = tok.encode(&item.prompt);
        self.run_prompt(&prompt)?;
        let mut nlls = Vec::with_capacity(item.letter_tokens.len());
        for &letter in &item.letter_tokens {
            nlls.push(self.read_nll(letter));
        }
        let picked = argmin_first_index(&nlls);
        Ok((picked, nlls))
    }

    /// Candidates (trivia): per option — fresh cache, prefill the
    /// prompt, then step the option's tokens; the option's NLL is the
    /// f64 sequential sum of `read_target` over its positions (the
    /// frozen per-answer NLL SUM observable). Pick = MIN total.
    pub fn score_candidates(
        &mut self,
        tok: &BpeTokenizer,
        item: &AccuracyItem,
    ) -> Result<(usize, Vec<f64>)> {
        if item.options.is_empty() {
            bail!("item {}: no candidate options (build bug)", item.id);
        }
        let prompt = tok.encode(&item.prompt);
        self.check_positions(prompt.len(), 0)?;
        let mut totals = Vec::with_capacity(item.options.len());
        for option in &item.options {
            if option.tokens.is_empty() {
                bail!(
                    "item {}: option '{}' carries no tokens",
                    item.id,
                    option.text
                );
            }
            totals.push(
                self.score_one_continuation(&prompt, &option.tokens)?
                    .total_nll,
            );
        }
        let picked = argmin_first_index(&totals);
        Ok((picked, totals))
    }

    /// The stepped per-position reader. Also the joint-NLL identity
    /// gate's arm A (the gate's arm B re-reads each position from a
    /// prefix prefill — `score_continuation_by_prefix_prefills`).
    pub fn score_one_continuation(
        &mut self,
        prompt: &[usize],
        cont: &[usize],
    ) -> Result<OptionReading> {
        self.check_positions(prompt.len(), cont.len())?;
        self.cache.reset();
        prefill_qwen_deltanet_into(
            self.weights,
            self.config,
            &mut self.cache,
            prompt,
            &mut self.scratch,
            &self.rope,
            &mut self.prefill_ctx,
            &mut self.logits,
            None,
        );
        let mut per_token = Vec::with_capacity(cont.len());
        per_token.push(self.read_nll(cont[0]));
        for (i, &tok) in cont.iter().enumerate().skip(1) {
            self.step_token(cont[i - 1], prompt.len() + i - 1);
            per_token.push(self.read_nll(tok));
        }
        // f64 sequential ascending fold (Issue 940).
        let total = per_token.iter().fold(0.0f64, |acc, &v| acc + v);
        Ok(OptionReading {
            total_nll: total,
            per_token,
        })
    }

    /// The prefix-prefill twin of [`Self::score_one_continuation`]:
    /// position i's NLL read from a FRESH prefill of
    /// `prompt + cont[..i]` (the prefill mechanism, never the decode
    /// stepper). The gates pin stepped ≡ prefix within f64 noise —
    /// the joint-NLL identity.
    pub fn score_continuation_by_prefix_prefills(
        &mut self,
        prompt: &[usize],
        cont: &[usize],
    ) -> Result<OptionReading> {
        self.check_positions(prompt.len(), cont.len())?;
        let mut per_token = Vec::with_capacity(cont.len());
        for (i, &tok) in cont.iter().enumerate() {
            let mut prefix = Vec::with_capacity(prompt.len() + i);
            prefix.extend_from_slice(prompt);
            prefix.extend_from_slice(&cont[..i]);
            self.run_prompt(&prefix)?;
            per_token.push(self.read_nll(tok));
        }
        let total = per_token.iter().fold(0.0f64, |acc, &v| acc + v);
        Ok(OptionReading {
            total_nll: total,
            per_token,
        })
    }

    /// Direct-arith digits: one prompt forward; the answer pick is the
    /// argmax of the final logits RESTRICTED to the 10 in-context digit
    /// ids (strict >, ascending → first-index tie). `digit_map[d]` is
    /// digit d's id; duplicates refuse typed.
    pub fn score_digits(
        &mut self,
        tok: &BpeTokenizer,
        item: &AccuracyItem,
        digit_map: &[usize; 10],
    ) -> Result<usize> {
        let mut seen = std::collections::BTreeSet::new();
        for &t in digit_map.iter() {
            if !seen.insert(t) {
                bail!("digit map has duplicate ids — ambiguous answer surface");
            }
        }
        let prompt = tok.encode(&item.prompt);
        self.run_prompt(&prompt)?;
        let mut best_d = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (d, &id) in digit_map.iter().enumerate() {
            let v = self.logits[id];
            if v > best_v {
                best_v = v;
                best_d = d;
            }
        }
        Ok(best_d)
    }

    /// Greedy short-CoT generation with the REUSED bounded cache: pinned
    /// first-index argmax, stop on either in-tree stop token (the
    /// generate_greedy EOS 151645 or the tokenizer's own eos).
    pub fn generate(
        &mut self,
        prompt: &[usize],
        max_new: usize,
        eos_ids: &[usize],
    ) -> Result<Vec<usize>> {
        self.check_positions(prompt.len(), max_new)?;
        self.run_prompt(prompt)?;
        let mut out = Vec::with_capacity(max_new);
        for step in 0..max_new {
            let next = argmax_first_index_f32(self.logits());
            if eos_ids.contains(&next) {
                break;
            }
            let pos = prompt.len() + step;
            out.push(next);
            if step + 1 == max_new {
                break;
            }
            self.step_token(next, pos);
        }
        Ok(out)
    }

    /// Prose NLL readout: teacher-forced pass over the passage's own
    /// tokens; position 0 has no conditioning context so its read is
    /// SKIPPED (disclosed: n = len − 1). f64 sequential fold.
    pub fn score_prose(&mut self, tokens: &[usize]) -> Result<(f64, usize)> {
        if tokens.len() < 2 {
            bail!("prose passage needs ≥2 tokens (got {})", tokens.len());
        }
        self.cache.reset();
        prefill_qwen_deltanet_into(
            self.weights,
            self.config,
            &mut self.cache,
            &tokens[..1],
            &mut self.scratch,
            &self.rope,
            &mut self.prefill_ctx,
            &mut self.logits,
            None,
        );
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for i in 1..tokens.len() {
            self.step_token(tokens[i - 1], i - 1);
            sum += self.read_nll(tokens[i]);
            n += 1;
        }
        Ok((sum / n.max(1) as f64, n))
    }
}

// ── Pinned picks ────────────────────────────────────────────────────────

/// argmin, strict `<`, ascending walk → FIRST index wins ties.
pub fn argmin_first_index(xs: &[f64]) -> usize {
    let mut best = 0usize;
    let mut bv = f64::INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v < bv {
            bv = v;
            best = i;
        }
    }
    best
}

/// argmax over f32, strict `>`, ascending walk → FIRST index wins ties.
pub fn argmax_first_index_f32(xs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best
}

// ── Reports + ladder ────────────────────────────────────────────────────

/// One axis's battery row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisReport {
    pub axis: String,
    pub kind: String,
    pub n_scored: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_target: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correct: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acc: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_nll: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_scored: Option<usize>,
    pub verdict: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Ladder severity rank (higher = more severe; report order descending).
pub fn ladder_rank(verdict: &str) -> u8 {
    match verdict {
        "INSTRUMENT-FAIL" => 3,
        "INADMISSIBLE-FLOOR" | "INADMISSIBLE" => 2,
        "SATISFIED" => 1,
        _ => 0, // RECORDED and friends
    }
}

/// The stdout ladder (`INSTRUMENT-FAIL > INADMISSIBLE > SATISFIED >
/// verdict`, 1393 A-1) + the overall verdict line.
pub fn ladder_lines(reports: &[AxisReport]) -> Vec<String> {
    let mut sorted: Vec<&AxisReport> = reports.iter().collect();
    sorted.sort_by(|a, b| {
        ladder_rank(&b.verdict)
            .cmp(&ladder_rank(&a.verdict))
            .then(a.axis.cmp(&b.axis))
    });
    let mut lines = Vec::with_capacity(sorted.len());
    lines.push("ladder (INSTRUMENT-FAIL > INADMISSIBLE > SATISFIED):".to_string());
    for r in &sorted {
        let metric = if let Some(acc) = r.acc {
            format!("acc={acc:.3}")
        } else if let Some(nll) = r.mean_nll {
            format!("mean_nll={nll:.4}")
        } else {
            String::new()
        };
        lines.push(format!(
            "  {:<17} {} n={} {}{}",
            r.verdict,
            r.axis,
            r.n_scored,
            metric,
            r.note
                .as_ref()
                .map(|n| format!(" ({n})"))
                .unwrap_or_default()
        ));
    }
    let accuracy: Vec<&AxisReport> = reports.iter().filter(|r| r.acc.is_some()).collect();
    let satisfied: Vec<String> = accuracy
        .iter()
        .filter(|r| r.verdict == "SATISFIED")
        .map(|r| r.axis.clone())
        .collect();
    let failed: Vec<&AxisReport> = reports
        .iter()
        .filter(|r| r.verdict == "INSTRUMENT-FAIL")
        .collect();
    let overall = if !failed.is_empty() {
        format!(
            "verdict: INSTRUMENT-FAIL on [{}] — the battery is invalid, fix the harness before any prereg",
            failed
                .iter()
                .map(|r| r.axis.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    } else {
        let inadmissible: Vec<String> = accuracy
            .iter()
            .filter(|r| r.verdict != "SATISFIED")
            .map(|r| r.axis.clone())
            .collect();
        let floor_list: Vec<String> = accuracy
            .iter()
            .filter(|r| r.verdict == "INADMISSIBLE-FLOOR")
            .map(|r| r.axis.clone())
            .collect();
        let mut v = format!(
            "verdict: {}/{} accuracy axes SATISFIED — prereg proceeds on [{}]",
            satisfied.len(),
            accuracy.len(),
            satisfied.join(", ")
        );
        if !inadmissible.is_empty() {
            v.push_str(&format!(
                "; inadmissible recorded honestly: [{}]",
                inadmissible.join(", ")
            ));
        }
        if !floor_list.is_empty() {
            v.push_str(&format!(
                " (floor effects: [{}] — a required 15pp-over-control drop is arithmetically unreachable there, never a Lane B failure)",
                floor_list.join(", ")
            ));
        }
        v
    };
    lines.push(overall);
    lines.shrink_to_fit();
    lines
}

//! kv-read-census — the Issue-1356 front: T1 (the KV layer-READING census's
//! capture + identity-control cell), behind `--reach` T2 (the read-REACH
//! sweep), behind `--depth` T3 (the read-DEPTH sweep), behind `--lesion`
//! T4 (the KV-write lesion battery), and behind `--heads` T5 (the per-head
//! role taxonomy) over a frozen checkpoint.
//!
//! ```bash
//! cargo run --release --features kv_read_census --bin kv-read-census -- \
//!     ../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf \
//!     --corpus <text> --n 512 --out .benchmarks/i1356_t1/kvread1.txt
//! cargo run --release --features kv_read_census --bin kv-read-census -- \
//!     ../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf --corpus <text> --n 512 \
//!     --reach --reach-out .benchmarks/i1356_t2/kvread2.txt
//! cargo run --release --features kv_read_census --bin kv-read-census -- \
//!     ../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf --corpus <text> --n 512 \
//!     --depth --depth-out .benchmarks/i1356_t3/kvread3.txt
//! cargo run --release --features kv_read_census --bin kv-read-census -- --self-test
//! ```
//!
//! The run: two teacher-forced passes over the SAME corpus slice (the
//! plain forward vs the census posture — window-sized cache + the armed
//! Q capture), paired f64 golden NLLs, the identity gate
//! (mean |Δnll| ≤ 1e-4 — the `spike_census_t3_kv_ab` G0 pattern), then
//! the capture summary and the KVREAD1 canonical payload with its
//! BLAKE3 pin. **A failed identity gate refuses the run LOUD** (exit 1):
//! the instrument is indicted, never the checkpoint.
//!
//! Scope: qwen3.5-hybrid bodies (dense + ternary) — the issue's first
//! cell class. The dense-transformer bodies (gemma2/llama) refuse with
//! a typed message in T1.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

use riir_infer_core::corpus_text::load_corpus_text;
use riir_infer_core::deltanet::effective_rotary_dim;
use riir_infer_core::gguf_loader::{
    GgmlType, GgufFile, load_qwen_deltanet_ternary_weights_gguf, load_qwen_deltanet_weights_gguf,
};
use riir_infer_core::kv_head_taxonomy::{
    BigramIndex, HeadRow, HeadTaxonomy, INDUCTION_KNOWN_ANSWER_BAR, KVREAD5_MAGIC,
    TaxonomyPairReport, derive_roster, head_row_over_queries, induction_corpus, layer_rosters,
    taxonomy_canonical_payload,
};
use riir_infer_core::kv_read_census::{
    ArmResult, CalibrationMean, DepthArm, DepthArmResult, DepthPairResult, DepthSweepReport,
    IDENTITY_TOLERANCE, IdentityReport, KVREAD1_MAGIC, KVREAD2_MAGIC, KVREAD3_MAGIC, KVREAD4_MAGIC,
    LayerNormRow, LesionSweepReport, N_BANDS, ReachArm, ReachSweepReport, ReadCensusBody,
    ReadCensusReport, attn_prob_row_from_rows, band_of, canonical_payload, corruption_target,
    depth_arm_result_from_series, depth_canonical_payload, depth_read_map, fa_layers,
    identity_gate, lesion_arm_result_from_series, lesion_canonical_payload, ordering_verdict,
    reach_canonical_payload, run_census_capture, run_depth_sweep, run_identity_pair,
    run_lesion_sweep, run_reach_sweep, summarize, write_replacement_row,
};
use riir_infer_core::kv_read_engine::CpuCensusEngine;
use riir_infer_core::kv_read_replication::{
    ReplicationClass, replicate, replication_canonical_payload,
};
use riir_infer_core::kv_token_class::{
    KVREAD6_MAGIC, build_retrieval_grid, tokclass_canonical_payload,
};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;

const DEFAULT_CORPUS: &str = "../riir-train/data/chat_probe";
const DEFAULT_N: usize = 512;

struct Args {
    model: PathBuf,
    corpus: PathBuf,
    n: usize,
    out: Option<PathBuf>,
    /// T2: run the read-REACH sweep after the identity gate passes.
    reach: bool,
    reach_set: Vec<usize>,
    cal_rows: usize,
    reach_out: Option<PathBuf>,
    /// T3: run the read-DEPTH sweep after the identity gate passes.
    depth: bool,
    depth_kept: Vec<usize>,
    depth_out: Option<PathBuf>,
    /// T4: run the KV-write lesion battery after the identity gate passes.
    lesion: bool,
    lesion_rows: usize,
    lesion_out: Option<PathBuf>,
    /// T5: run the per-head role taxonomy after the identity gate passes
    /// (the text roster + the induction known-answer corpus).
    heads: bool,
    heads_out: Option<PathBuf>,
    /// T6: run the token-class decomposition + the retrieval arm after
    /// the identity gate passes.
    tokclass: bool,
    tokclass_out: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        model: PathBuf::from("../riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf"),
        corpus: PathBuf::from(DEFAULT_CORPUS),
        n: DEFAULT_N,
        out: None,
        reach: false,
        reach_set: vec![16, 64, 256, 1024],
        cal_rows: 256,
        reach_out: None,
        depth: false,
        depth_kept: Vec::new(),
        depth_out: None,
        lesion: false,
        lesion_rows: 256,
        lesion_out: None,
        heads: false,
        heads_out: None,
        tokclass: false,
        tokclass_out: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(f) = it.next() {
        let mut val = |name: &str| -> String {
            it.next()
                .unwrap_or_else(|| panic!("--{name} needs a value"))
        };
        match f.as_str() {
            "--n" => a.n = val("n").parse().unwrap(),
            "--corpus" => a.corpus = val("corpus").into(),
            "--out" => a.out = Some(val("out").into()),
            "--reach" => a.reach = true,
            "--reach-set" => {
                a.reach_set = val("reach-set")
                    .split(',')
                    .map(|s| s.parse().unwrap())
                    .collect();
            }
            "--cal-rows" => a.cal_rows = val("cal-rows").parse().unwrap(),
            "--reach-out" => a.reach_out = Some(val("reach-out").into()),
            "--depth" => a.depth = true,
            "--depth-kept" => {
                a.depth_kept = val("depth-kept")
                    .split(',')
                    .map(|s| s.parse().unwrap())
                    .collect();
            }
            "--depth-out" => a.depth_out = Some(val("depth-out").into()),
            "--lesion" => a.lesion = true,
            "--lesion-rows" => a.lesion_rows = val("lesion-rows").parse().unwrap(),
            "--lesion-out" => a.lesion_out = Some(val("lesion-out").into()),
            "--heads" => a.heads = true,
            "--heads-out" => a.heads_out = Some(val("heads-out").into()),
            "--tokclass" => a.tokclass = true,
            "--tokclass-out" => a.tokclass_out = Some(val("tokclass-out").into()),
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other if other.starts_with('-') => bail!("unknown arg {other}"),
            other => a.model = other.into(),
        }
    }
    Ok(a)
}

fn print_help() {
    println!(
        "kv-read-census <model.gguf> [--corpus PATH] [--n N] [--out FILE] \
         [--reach [--reach-set 16,64,256,1024] [--cal-rows 256] [--reach-out FILE]] \
         [--depth [--depth-kept 1,2,3,...] [--depth-out FILE]] \
         [--lesion [--lesion-rows 256] [--lesion-out FILE]] \
         [--heads [--heads-out FILE]] [--tokclass [--tokclass-out FILE]] | --self-test \
         | --replicate A.txt B.txt [--out FILE]\n\n\
         Issue 1356 T1: the KV layer-READING census's capture + identity cell \
         over the first N tokens (full-attention layers only). Two teacher-forced \
         passes (plain vs census posture), paired f64 golden NLLs, the identity \
         gate (mean |dnll| <= 1e-4), then the KVREAD1 payload + BLAKE3. A failed \
         identity refuses the run loud: the INSTRUMENT is indicted, never the \
         checkpoint.\n\n\
         --reach: after the identity gate PASSES, run the T2 read-REACH sweep — \
         nearest-N KV-content restriction (mask-to-zero + held-out calibration \
         mean-replace arms), banded dnll, the null/liveness/ordering/determinism \
         controls, and the KVREAD2 payload + BLAKE3. Any failed control refuses \
         the run loud (exit 1).\n\n\
         --depth: after the identity gate PASSES, run the T3 read-DEPTH sweep — \
         keep-last-k vs keep-first-k KV levels (dropped FA levels read the nearest \
         kept level), the self-map + null + engagement + liveness + determinism \
         controls, and the KVREAD3 payload + BLAKE3. Any failed control refuses \
         the run loud (exit 1). --depth-kept defaults to every non-trivial k.\n\n\
         --lesion: after the identity gate PASSES, run the T4 KV-WRITE lesion \
         battery — zero / held-out-calibration-mean replacement of ONE FA layer's \
         K/V rows before the store, swept over all FA layers, the null/engagement/ \
         read-back/positive-control/liveness/determinism controls, and the KVREAD4 \
         payload + BLAKE3. Any failed control refuses the run loud (exit 1).\n\n\
         --heads: after the identity gate PASSES, run the T5 per-head role \
         taxonomy — previous-token mass, first-token mass, induction lift per FA \
         head over the text corpus AND the seeded repeated-random known-answer \
         corpus (splitmix 0x1356_0000_0005), the sink/record/matcher roster per \
         layer, the mass-conservation + fixture-exact-lift + determinism controls, \
         and the KVREAD5 payload + BLAKE3. Any failed control refuses the run loud \
         (exit 1); the real-model lift >= 100 row is a disclosed shape, never a \
         refusal.\n\n\
         --tokclass: after the identity gate PASSES, run the T6 token-class \
         decomposition (per-class NLL + the nearest-64 mask dnll slice: induction / \
         first-occurrence / repeat-at-distance) AND the retrieval arm — multi-key \
         NIAH + passkey by depth band over a seeded filler grid, greedy generation, \
         accuracy + gold bits/byte, the determinism anchors + the early-band \
         liveness control, and the KVREAD6 payload + BLAKE3. The 16K/32K bands are \
         out of scope for the CPU control cell (the lane window is 512). Any failed \
         control refuses the run loud (exit 1).\n\n\
         --replicate: class every headline row of two KVREAD2-6 payloads of one arm \
         by the 1.5x taxonomy (no model); prints the KVREAD7 payload + BLAKE3.\n\n\
         --self-test: the hermetic fixture battery (no model)."
    );
}

// ── the hermetic fixture battery (no model) ────────────────────────────

fn self_test() -> Result<()> {
    let mut failed = 0usize;
    let mut check = |name: &str, ok: bool| {
        if ok {
            println!("self-test: {name} ok");
        } else {
            eprintln!("self-test: {name} FAILED");
            failed += 1;
        }
    };

    // 1. The map reader: uniform scores → 1/n each, deterministic ×2.
    let q = [1.0f32, 1.0, 1.0, 1.0];
    let mut keys = Vec::new();
    for _ in 0..3 {
        keys.extend_from_slice(&q);
    }
    let mut s1 = Vec::new();
    let mut d1 = Vec::new();
    let mut s2 = Vec::new();
    let mut d2 = Vec::new();
    let hd = q.len();
    let r1 = attn_prob_row_from_rows(&q, &keys, 2, hd, 0, hd, 10.0, &mut s1, &mut d1);
    let r2 = attn_prob_row_from_rows(&q, &keys, 2, hd, 0, hd, 10.0, &mut s2, &mut d2);
    let uniform_ok = r1.is_ok()
        && r2.is_ok()
        && d1.len() == 3
        && d1
            .iter()
            .zip(d2.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
        && d1.iter().all(|p| (p - 1.0 / 3.0).abs() < 1e-12)
        && ((d1.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    check("attn_prob_row uniform + determinism", uniform_ok);

    // 2. The dominant-key known answer.
    let q = [1.0f32];
    let keys = vec![1.0f32, 0.0, 0.0];
    let mut s = Vec::new();
    let mut d = Vec::new();
    let dom_ok = attn_prob_row_from_rows(&q, &keys, 2, 1, 0, 1, 10.0, &mut s, &mut d).is_ok()
        && d[0] > 0.999;
    check("attn_prob_row dominant key", dom_ok);

    // 3. Torn/NaN refusals.
    let q_nan = [f32::NAN];
    let keys = vec![1.0f32];
    let mut s3 = Vec::new();
    let mut d3 = Vec::new();
    let refuse_ok = attn_prob_row_from_rows(&q, &keys, 2, 1, 0, 1, 10.0, &mut s3, &mut d3).is_err()
        && attn_prob_row_from_rows(&q_nan, &keys, 0, 1, 0, 1, 10.0, &mut s3, &mut d3).is_err();
    check("attn_prob_row torn/NaN refusals", refuse_ok);

    // 4. The identity gate: identical pass / over-bar fail / refusals.
    let plain = vec![1.0f64, 2.0, 3.0, 4.0];
    let r = identity_gate(&plain, &plain, IDENTITY_TOLERANCE);
    let over: Vec<f64> = plain.iter().map(|v| v + 1e-3).collect();
    let gate_ok = r
        .as_ref()
        .is_ok_and(|g| g.passed && g.mean_abs_delta == 0.0)
        && identity_gate(&plain, &over, IDENTITY_TOLERANCE).is_ok_and(|g| !g.passed)
        && identity_gate(&plain, &plain[..3], IDENTITY_TOLERANCE).is_err()
        && identity_gate(&[], &[], IDENTITY_TOLERANCE).is_err();
    check("identity_gate verdicts + refusals", gate_ok);

    // 5. The canonical payload: deterministic + content-sensitive.
    let report = fixture_report();
    let a = canonical_payload(&report);
    let b = canonical_payload(&fixture_report());
    let mut c = fixture_report();
    c.identity.passed = false;
    let payload_ok = a == b && a.starts_with(KVREAD1_MAGIC) && a != canonical_payload(&c);
    check("canonical_payload determinism", payload_ok);

    // 6. T2 corruption schedule + band math.
    let sched_ok = corruption_target(15, 16).is_none()
        && corruption_target(16, 16) == Some(0)
        && corruption_target(511, 1024).is_none()
        && corruption_target(7, 0).is_none()
        && band_of(128, 512) == 1
        && band_of(511, 512) == 3
        && band_of(0, 512) == 0;
    check("corruption schedule + bands", sched_ok);

    // 7. T2 write + ordering + payload.
    let mut rows = vec![1.0f32; 8];
    let write_ok = write_replacement_row(&mut rows, 1, 4, None).is_ok()
        && rows[4..8].iter().all(|&x| x.to_bits() == 0)
        && write_replacement_row(&mut rows, 2, 4, None).is_err();
    check("write_replacement_row", write_ok);

    let reaches = [16usize, 64];
    let mut arms = Vec::new();
    for &r in &reaches {
        let v = 1.0 / r as f64;
        for (arm, scale) in [(ReachArm::MaskZero, 1.0), (ReachArm::MeanReplace, 0.5)] {
            arms.push(ArmResult {
                arm,
                reach: r,
                overall_mean_dnll: v * scale,
                per_band_mean_dnll: [v * scale; N_BANDS],
            });
        }
    }
    let ord = ordering_verdict(&reaches, &arms);
    let reach_report = ReachSweepReport {
        n_positions: 64,
        reaches: reaches.to_vec(),
        plain_mean_nll: 4.25,
        arms,
        ordering: ord,
        null_control_exact: true,
        null_control_checked: true,
        liveness_ok: true,
        readback_ok: true,
        determinism_ok: true,
        calibration: CalibrationMean {
            rows_k: vec![vec![1.0f32, 2.0]],
            rows_v: vec![vec![0.5f32, 0.25]],
            n_rows: 32,
        },
        cal_offset: 65,
    };
    let ra = reach_canonical_payload(&reach_report);
    let rb = reach_canonical_payload(&reach_report);
    let reach_ok = ra == rb
        && ra.starts_with(KVREAD2_MAGIC)
        && ra.contains("ordering agreed=true")
        && ra.contains("controls null=EXACT liveness=PASS readback=PASS determinism=PASS");
    check("reach payload determinism + controls", reach_ok);

    // 8. T3 read-map shapes + refusals.
    let fa6 = [3usize, 7, 11, 15, 19, 23];
    let map_ok = depth_read_map(DepthArm::KeepLast, 2, &fa6, 26).is_ok_and(|m| {
        m[3] == Some(19)
            && m[7] == Some(19)
            && m[11] == Some(19)
            && m[15] == Some(19)
            && m[19].is_none()
            && m[23].is_none()
            && m[0].is_none()
    }) && depth_read_map(DepthArm::KeepFirst, 3, &fa6, 26)
        .is_ok_and(|m| m[15] == Some(11) && m[23] == Some(11) && m[11].is_none())
        && depth_read_map(DepthArm::KeepLast, 0, &fa6, 26).is_err()
        && depth_read_map(DepthArm::KeepLast, 6, &fa6, 26).is_err();
    check("depth_read_map shapes + refusals", map_ok);

    // 9. T3 arm folding + NA ratio + payload determinism.
    let fold = depth_arm_result_from_series(
        DepthArm::KeepFirst,
        2,
        &[1.0f64; 8],
        &[2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        8,
        16,
    );
    let pair = DepthPairResult {
        kept: 2,
        last: fold.clone().expect("folds"),
        first: DepthArmResult {
            arm: DepthArm::KeepFirst,
            kept: 2,
            overall_mean_dnll: 1.0,
            per_band_mean_dnll: [1.0; N_BANDS],
            events: 16,
        },
        ratio_first_over_last: None, // denominator exactly zero → NA
    };
    let depth_report = DepthSweepReport {
        n_positions: 512,
        fa_slots: fa6.to_vec(),
        kept_counts: vec![2],
        plain_mean_nll: 4.25,
        pairs: vec![pair],
        paper_pairs: Vec::new(),
        selfmap_exact: true,
        null_exact: true,
        engagement_ok: true,
        liveness_ok: true,
        determinism_ok: true,
    };
    let da = depth_canonical_payload(&depth_report);
    let db = depth_canonical_payload(&depth_report);
    let depth_ok = fold
        .as_ref()
        .is_ok_and(|f| f.overall_mean_dnll == 0.0 && f.events == 16)
        && da == db
        && da.starts_with(KVREAD3_MAGIC)
        && da.contains("ratio kept=2 first_over_last=NA")
        && da.contains("control selfmap=EXACT null=EXACT")
        && da.contains("controls liveness=PASS engagement=PASS determinism=PASS");
    check("depth arm fold + NA ratio + payload", depth_ok);

    // 10. T4 lesion arm folding + payload determinism + controls line.
    let lfold = lesion_arm_result_from_series(3, true, &[1.0f64; 8], &[3.0; 8], 8, 8, true);
    let lesion_report = LesionSweepReport {
        n_positions: 512,
        fa_slots: fa6.to_vec(),
        plain_mean_nll: 4.25,
        arms: vec![
            riir_infer_core::kv_read_census::LesionArmResult {
                layer: 3,
                zero: true,
                overall_mean_dnll: 2.0,
                per_band_mean_dnll: [2.0; N_BANDS],
                events: 512,
                readback_ok: true,
            },
            riir_infer_core::kv_read_census::LesionArmResult {
                layer: 3,
                zero: false,
                overall_mean_dnll: 1.0,
                per_band_mean_dnll: [1.0; N_BANDS],
                events: 512,
                readback_ok: true,
            },
        ],
        null_exact: true,
        engagement_ok: true,
        readback_ok: true,
        positive_control_ok: true,
        liveness_ok: true,
        determinism_ok: true,
        calibration: CalibrationMean {
            rows_k: vec![vec![1.0f32, 2.0]; 6],
            rows_v: vec![vec![0.5f32, 0.25]; 6],
            n_rows: 32,
        },
        cal_offset: 513,
    };
    let la = lesion_canonical_payload(&lesion_report);
    let lb = lesion_canonical_payload(&lesion_report);
    let lesion_ok = lfold
        .as_ref()
        .is_ok_and(|f| f.overall_mean_dnll == 2.0 && f.events == 8 && f.readback_ok)
        && la == lb
        && la.starts_with(KVREAD4_MAGIC)
        && la.contains("arm zero layer=3 overall=2.000000000")
        && la.contains(
            "controls null=EXACT engagement=PASS readback=PASS positive=match liveness=PASS determinism=PASS",
        );
    check("lesion arm fold + payload + controls", lesion_ok);

    // 11. T5 bigram index + induction corpus determinism.
    let tokens = vec![1usize, 2, 3, 4, 1, 2, 3, 4, 1];
    let bigram = BigramIndex::build(&tokens, 8).expect("index");
    let torn_refused = BigramIndex::build(&tokens[..5], 8).is_err();
    let bigram_ok = bigram.targets(5, &tokens) == [1]
        && bigram.targets(6, &tokens) == [2]
        && bigram.targets(4, &tokens).is_empty()
        && bigram.targets(0, &tokens).is_empty()
        && torn_refused;
    check("bigram index strictly-earlier targets", bigram_ok);

    let ca = induction_corpus(64, 151_936);
    let cb = induction_corpus(64, 151_936);
    let corpus_ok = ca == cb && ca.len() == 65 && ca.iter().all(|&t| (1024..151_936).contains(&t));
    check("induction corpus deterministic + special-safe", corpus_ok);

    // 12. T5 known-answer lift: the fixture-exact matcher (positions 1-3
    // score ln 3, pos 0 scores 0, 4-7 underflow) reads the analytic
    // pooled lift 0.9 / (1/6+1/7+1/8) and clears the matcher bar.
    let n = 8usize;
    let ln3 = (3.0f64.ln() as f32) / 10.0;
    let q_for: Vec<Vec<f32>> = (0..n).map(|_| vec![1.0f32]).collect();
    let keys_for: Vec<Vec<f32>> = (0..n)
        .map(|pos| {
            vec![match pos {
                0 => 0.0f32,
                1..=3 => ln3,
                _ => -100.0,
            }]
        })
        .collect();
    let mut max_dev = 0.0f64;
    let row = head_row_over_queries(
        3,
        0,
        n,
        &tokens,
        &bigram,
        |q, dst| {
            let mut keys = Vec::new();
            for k in keys_for.iter().take(q + 1) {
                keys.extend_from_slice(k);
            }
            attn_prob_row_from_rows(&q_for[q], &keys, q, 1, 0, 1, 10.0, &mut Vec::new(), dst)
        },
        &mut max_dev,
    )
    .expect("row folds");
    let want_lift = 0.9 / (1.0 / 6.0 + 1.0 / 7.0 + 1.0 / 8.0);
    let lift_ok = row.eligible_queries == 3
        && max_dev < 1e-9
        && row
            .induction_lift()
            .is_some_and(|l| (l - want_lift).abs() < 1e-6)
        && row.is_matcher();
    check("known-answer induction lift", lift_ok);

    // 13. T5 roster derivation + payload determinism.
    let mk_row = |head: usize| HeadRow {
        layer: 3,
        head,
        prev_mass: 0.1 + head as f64 * 0.01,
        first_mass: 0.9 - head as f64 * 0.2,
        induction_mass: 1.5 + head as f64,
        induction_baseline: 0.5,
        eligible_queries: 1,
    };
    let rows: Vec<HeadRow> = (0..3).map(mk_row).collect();
    let roster = derive_roster(&rows).expect("roster");
    let tax = HeadTaxonomy {
        corpus_kind: "text",
        n_positions: 512,
        mass_max_dev: 1e-13,
        rosters: layer_rosters(&rows),
        rows: rows.clone(),
    };
    let ind_tax = HeadTaxonomy {
        corpus_kind: "induction",
        n_positions: 512,
        mass_max_dev: 1e-13,
        rosters: layer_rosters(&rows),
        rows,
    };
    let pair = TaxonomyPairReport {
        text: tax,
        induction: ind_tax,
        known_answer_ok: true,
        determinism_ok: true,
    };
    let ta = taxonomy_canonical_payload(&pair);
    let tb = taxonomy_canonical_payload(&pair);
    let roster_ok = roster.sink_head == 0
        && roster.record_head == 2
        && roster.matchers == vec![0, 1, 2]
        && ta == tb
        && ta.starts_with(KVREAD5_MAGIC)
        && ta.contains("bar=2.000000000")
        && ta.contains("controls mass_dev=1.000e-13 known_answer=PASS determinism=PASS");
    check("roster derivation + taxonomy payload", roster_ok);

    // 14. T6 classes + grid determinism + scoring + payload.
    let tokens6 = vec![1usize, 2, 3, 4, 1, 2, 3, 4, 9];
    let classes6 =
        riir_infer_core::kv_token_class::QueryClasses::build(&tokens6, 8).expect("classes");
    let class_ok = classes6
        .induction
        .iter()
        .zip(classes6.first_occurrence.iter())
        .filter(|(i, _)| **i)
        .count()
        == 3
        && riir_infer_core::kv_token_class::argmax_first(&[2.0f32, 2.0, 1.0]) == 0
        && riir_infer_core::kv_token_class::score_generation(" x4831x", "4831").exact;
    check("token classes + argmax + scoring", class_ok);

    let filler = (0..40)
        .map(|i| {
            format!(
                "Chapter {i} opens with a long descriptive sentence that easily clears the eighty character floor for the filler pool."
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let g1 = build_retrieval_grid(&filler);
    let g2 = build_retrieval_grid(&filler);
    let grid_ok = g1.len() == 48
        && g1 == g2
        && g1[5].text.matches("The code number for").count() == 3
        && g1[5].text.contains(&format!("is {}.", g1[5].gold));
    check("retrieval grid determinism + multi-key", grid_ok);

    let class6 = riir_infer_core::kv_token_class::ClassReport {
        n_positions: 8,
        rows: vec![riir_infer_core::kv_token_class::ClassRow {
            name: "induction",
            count: 3,
            mean_nll: Some(1.5),
            mean_dnll: Some(0.25),
        }],
        overall_mean_nll: 3.25,
        overall_mean_dnll: 0.1,
    };
    let retrieval6 = riir_infer_core::kv_token_class::RetrievalReport {
        gen_len: 8,
        bands: vec![riir_infer_core::kv_token_class::BandRow {
            arm: "niah",
            band: 0,
            trials: 8,
            exact_hits: 8,
            mean_bits_per_byte: Some(0.5),
        }],
        determinism_ok: true,
        liveness_ok: true,
        parse_null: 0,
        smoke_generation: "a 4831 b".to_string(),
    };
    let t6a = tokclass_canonical_payload(&class6, &retrieval6);
    let t6b = tokclass_canonical_payload(&class6, &retrieval6);
    let t6_ok = t6a == t6b
        && t6a.starts_with(KVREAD6_MAGIC)
        && t6a.contains("class induction count=3 mean_nll=1.500000000")
        && t6a.contains("controls determinism=PASS liveness=PASS parse_null=0");
    check("tokclass payload determinism + controls", t6_ok);

    if failed == 0 {
        println!("self-test: ALL PASS");
        Ok(())
    } else {
        bail!("self-test: {failed} fixture arm(s) FAILED")
    }
}

fn fixture_report() -> ReadCensusReport {
    ReadCensusReport {
        n_positions: 8,
        attn_layers: vec![2, 6],
        n_head: 4,
        n_kv_head: 2,
        head_dim: 16,
        kv_dim: 32,
        identity: IdentityReport {
            scored: 8,
            plain_mean_nll: 3.25,
            census_mean_nll: 3.25,
            mean_abs_delta: 0.0,
            max_abs_delta: 0.0,
            tolerance: IDENTITY_TOLERANCE,
            passed: true,
        },
        per_layer: vec![
            LayerNormRow {
                layer: 2,
                k_l2_mean: 4.5,
                v_l2_mean: 3.5,
            },
            LayerNormRow {
                layer: 6,
                k_l2_mean: 5.5,
                v_l2_mean: 4.5,
            },
        ],
    }
}

// ── the T2 reach cell (identity gate must already have PASSED) ────────

fn run_reach_cell(
    body: &ReadCensusBody<'_>,
    config: &riir_infer_core::types::Config,
    rope_freq: &riir_infer_core::rope::RopeFreqTable,
    tokens: &[usize],
    n: usize,
    reach_set: &[usize],
    cal_rows: usize,
) -> Result<ReachSweepReport> {
    let t1 = std::time::Instant::now();
    println!(
        "# reach sweep: plain + cal({cal_rows} rows @ {cal_off}) + {} arm passes",
        reach_set.len() * ReachArm::ALL.len(),
        cal_off = n + 1,
    );
    let report = run_reach_sweep(
        &mut engine(body, config, rope_freq),
        tokens,
        n,
        reach_set,
        n + 1,
        cal_rows,
    )
    .map_err(anyhow::Error::msg)
    .context("reach sweep")?;
    println!("# reach sweep: {:.1}s", t1.elapsed().as_secs_f32());
    for arm in &report.arms {
        println!(
            "# arm {} reach={} overall_dnll={:.9} bands={:.9}:{:.9}:{:.9}:{:.9}",
            arm.arm.name(),
            arm.reach,
            arm.overall_mean_dnll,
            arm.per_band_mean_dnll[0],
            arm.per_band_mean_dnll[1],
            arm.per_band_mean_dnll[2],
            arm.per_band_mean_dnll[3],
        );
    }
    println!(
        "# ordering: agreed={} mask_rank={:?} mean_rank={:?} band_flips={}",
        report.ordering.agreed,
        report.ordering.mask_rank,
        report.ordering.mean_rank,
        report.ordering.band_flips.len(),
    );
    println!(
        "# controls: null={} liveness={} readback={} determinism={} plain_nll={:.9}",
        if !report.null_control_checked {
            "absent"
        } else if report.null_control_exact {
            "EXACT"
        } else {
            "FAIL"
        },
        if report.liveness_ok { "PASS" } else { "FAIL" },
        if report.readback_ok { "PASS" } else { "FAIL" },
        if report.determinism_ok {
            "PASS"
        } else {
            "FAIL"
        },
        report.plain_mean_nll,
    );
    if report.null_control_checked && !report.null_control_exact {
        bail!(
            "NULL CONTROL FAILED: a reach >= the window moved the per-token NLLs — \
             the intervention machinery is not a no-op when idle"
        );
    }
    if !report.liveness_ok {
        bail!(
            "LIVENESS CANARY FAILED: the smallest reach's mask-zero arm scored EXACT zero — \
             either the intervention never reached the forward or the checkpoint reads \
             nothing beyond it; both refuse the run"
        );
    }
    if !report.readback_ok {
        bail!(
            "READ-BACK FAILED: a corrupted row did not survive its pass — the forward re-clobbers the cache"
        );
    }
    if !report.determinism_ok {
        bail!("DETERMINISM FAILED: the anchor arm re-run diverged bit-wise");
    }
    if !report.ordering.agreed {
        bail!(
            "ORDERING CONTROL FAILED: mask ranks {:?} vs mean ranks {:?} — the two replacement \
             arms rank the reach set differently; the instrument is indicted (never the checkpoint)",
            report.ordering.mask_rank,
            report.ordering.mean_rank
        );
    }
    Ok(report)
}

fn engine<'a>(
    body: &ReadCensusBody<'a>,
    config: &'a riir_infer_core::types::Config,
    rope_freq: &'a RopeFreqTable,
) -> CpuCensusEngine<'a> {
    CpuCensusEngine {
        body: *body,
        config,
        rope_freq,
    }
}

// ── the T3 depth cell (identity gate must already have PASSED) ────────

fn run_depth_cell(
    body: &ReadCensusBody<'_>,
    config: &riir_infer_core::types::Config,
    rope_freq: &riir_infer_core::rope::RopeFreqTable,
    tokens: &[usize],
    n: usize,
    kept_counts: &[usize],
    fa_n: usize,
) -> Result<DepthSweepReport> {
    let kept: Vec<usize> = if kept_counts.is_empty() {
        (1..fa_n).collect() // every non-trivial kept count
    } else {
        kept_counts.to_vec()
    };
    let t1 = std::time::Instant::now();
    println!(
        "# depth sweep: plain + selfmap + null + {} arm passes (fa={fa_n}, kept={kept:?})",
        kept.len() * 2,
    );
    let report = run_depth_sweep(&mut engine(body, config, rope_freq), tokens, n, &kept)
        .map_err(anyhow::Error::msg)
        .context("depth sweep")?;
    println!("# depth sweep: {:.1}s", t1.elapsed().as_secs_f32());
    for pair in &report.pairs {
        for res in [&pair.last, &pair.first] {
            println!(
                "# arm {} kept={} overall_dnll={:.9} bands={:.9}:{:.9}:{:.9}:{:.9} events={}",
                res.arm.name(),
                res.kept,
                res.overall_mean_dnll,
                res.per_band_mean_dnll[0],
                res.per_band_mean_dnll[1],
                res.per_band_mean_dnll[2],
                res.per_band_mean_dnll[3],
                res.events,
            );
        }
        println!(
            "# ratio kept={} first_over_last={}",
            pair.kept,
            match pair.ratio_first_over_last {
                Some(v) => format!("{v:.9}"),
                None => "NA".to_string(),
            },
        );
    }
    for (m, ratio) in &report.paper_pairs {
        println!(
            "# paper_pair m={m} first={} last={m} ratio={}",
            m + 1,
            match ratio {
                Some(v) => format!("{v:.9}"),
                None => "NA".to_string(),
            },
        );
    }
    println!(
        "# controls: selfmap={} null={} liveness={} engagement={} determinism={} plain_nll={:.9}",
        if report.selfmap_exact {
            "EXACT"
        } else {
            "FAIL"
        },
        if report.null_exact { "EXACT" } else { "FAIL" },
        if report.liveness_ok { "PASS" } else { "FAIL" },
        if report.engagement_ok { "PASS" } else { "FAIL" },
        if report.determinism_ok {
            "PASS"
        } else {
            "FAIL"
        },
        report.plain_mean_nll,
    );
    if !report.selfmap_exact {
        bail!(
            "SELF-MAP CONTROL FAILED: mapping every FA level to itself through the substituted \
             path moved the per-token NLLs — the substituted step's arithmetic diverges from the \
             incumbent; the instrument is indicted (never the checkpoint)"
        );
    }
    if !report.null_exact {
        bail!(
            "NULL CONTROL FAILED: the identity map (hook armed, no entries) moved the per-token \
             NLLs — the dispatch is not a no-op when idle"
        );
    }
    if !report.engagement_ok {
        bail!(
            "ENGAGEMENT CENSUS FAILED: a restricted pass counted zero substituted layer-steps — \
             the hook never fired; dead instrument"
        );
    }
    if !report.liveness_ok {
        bail!(
            "LIVENESS CANARY FAILED: at kept=1 BOTH arms scored EXACT zero with engagement proven — \
             either every FA level's KV is interchangeably readable (extraordinary; disclose and \
             re-run with the full battery) or the read substitution is a no-op; both refuse the run"
        );
    }
    if !report.determinism_ok {
        bail!("DETERMINISM FAILED: the anchor arm re-run diverged bit-wise");
    }
    Ok(report)
}

// ── the T4 lesion cell (identity gate must already have PASSED) ─────

fn run_lesion_cell(
    body: &ReadCensusBody<'_>,
    config: &riir_infer_core::types::Config,
    rope_freq: &riir_infer_core::rope::RopeFreqTable,
    tokens: &[usize],
    n: usize,
    cal_rows: usize,
    fa_n: usize,
) -> Result<LesionSweepReport> {
    let t1 = std::time::Instant::now();
    println!(
        "# lesion battery: plain + null + cal({cal_rows} rows @ {cal_off}) + {} lesion passes",
        fa_n * 2,
        cal_off = n + 1,
    );
    let report = run_lesion_sweep(
        &mut engine(body, config, rope_freq),
        tokens,
        n,
        n + 1,
        cal_rows,
    )
    .map_err(anyhow::Error::msg)
    .context("lesion battery")?;
    println!("# lesion battery: {:.1}s", t1.elapsed().as_secs_f32());
    for arm in &report.arms {
        println!(
            "# arm {} layer={} overall_dnll={:.9} bands={:.9}:{:.9}:{:.9}:{:.9} events={} readback={}",
            if arm.zero { "zero" } else { "mean" },
            arm.layer,
            arm.overall_mean_dnll,
            arm.per_band_mean_dnll[0],
            arm.per_band_mean_dnll[1],
            arm.per_band_mean_dnll[2],
            arm.per_band_mean_dnll[3],
            arm.events,
            if arm.readback_ok { "ok" } else { "FAIL" },
        );
    }
    println!(
        "# controls: null={} engagement={} readback={} positive={} liveness={} determinism={} plain_nll={:.9}",
        if report.null_exact { "EXACT" } else { "FAIL" },
        if report.engagement_ok { "PASS" } else { "FAIL" },
        if report.readback_ok { "PASS" } else { "FAIL" },
        // The dense ordering prior — DISCLOSED SHAPE since amendment 1
        // (the T4 refuse set is the mechanical controls only; the
        // earliest-costliest prior contradicts the landed T3 depth arm's
        // independent measurement on this checkpoint class).
        if report.positive_control_ok {
            "match"
        } else {
            "INVERTED"
        },
        if report.liveness_ok { "PASS" } else { "FAIL" },
        if report.determinism_ok {
            "PASS"
        } else {
            "FAIL"
        },
        report.plain_mean_nll,
    );
    if !report.null_exact {
        bail!(
            "NULL CONTROL FAILED: the empty lesion set moved the per-token NLLs — the dispatch \
             is not a no-op when idle"
        );
    }
    if !report.engagement_ok {
        bail!(
            "ENGAGEMENT CENSUS FAILED: a lesioned pass counted the wrong number of lesion steps — \
             dead or mis-wired instrument"
        );
    }
    if !report.readback_ok {
        bail!(
            "READ-BACK FAILED: a lesioned layer's cache did not hold the null bytes (or a \
             non-lesioned FA layer's rows were nulled) — the intervention wrote the wrong place"
        );
    }
    if !report.liveness_ok {
        bail!(
            "LIVENESS CANARY FAILED: every zero-arm lesion scored EXACT zero — dead instrument \
             or a checkpoint with no KV-write dependence anywhere; both refuse the run"
        );
    }
    if !report.determinism_ok {
        bail!("DETERMINISM FAILED: the anchor arm re-run diverged bit-wise");
    }
    Ok(report)
}

// ── the T5 heads cell (identity gate must already have PASSED) ────────

fn run_heads_cell(
    text_read: &riir_infer_core::kv_read_census::ReadCensus,
    text_tokens: &[usize],
    body: &ReadCensusBody<'_>,
    config: &riir_infer_core::types::Config,
    rope_freq: &riir_infer_core::rope::RopeFreqTable,
    n: usize,
) -> Result<TaxonomyPairReport> {
    let t1 = std::time::Instant::now();
    println!("# heads: text taxonomy over the identity capture + one induction-corpus pass");

    // ── the text roster (no extra forward — the capture is shared) ──
    let text = HeadTaxonomy::over(text_read, text_tokens, "text")
        .map_err(anyhow::Error::msg)
        .context("text taxonomy")?;

    // ── the induction known-answer corpus + its capture pass ──
    let ind_tokens = induction_corpus(n, config.vocab_size);
    let ind_bigram = riir_infer_core::kv_head_taxonomy::BigramIndex::build(&ind_tokens, n)
        .map_err(anyhow::Error::msg)
        .context("induction bigram index")?;
    let eligible = (1..n)
        .filter(|&t| !ind_bigram.targets(t, &ind_tokens).is_empty())
        .count();
    if eligible == 0 {
        bail!(
            "INDUCTION CORPUS DEGENERATE: zero eligible queries in a seeded \
             repeated-random window — the corpus generator or the bigram index \
             is broken"
        );
    }
    println!(
        "# heads: induction corpus n={} eligible_queries={eligible}",
        ind_tokens.len() - 1
    );
    let (ind_read, _ind_nlls) = run_census_capture(body, config, rope_freq, &ind_tokens, n)
        .map_err(anyhow::Error::msg)
        .context("induction capture pass")?;
    let induction = HeadTaxonomy::over(&ind_read, &ind_tokens, "induction")
        .map_err(anyhow::Error::msg)
        .context("induction taxonomy")?;

    let max_lift = induction.max_lift();
    let known_answer_ok = max_lift.is_some_and(|l| l >= INDUCTION_KNOWN_ANSWER_BAR);
    let determinism_ok =
        TaxonomyPairReport::check_determinism(text_read, text_tokens, &ind_read, &ind_tokens)
            .map_err(anyhow::Error::msg)
            .context("taxonomy determinism re-run")?;
    println!("# heads: {:.1}s", t1.elapsed().as_secs_f32());

    for roster in &text.rosters {
        println!(
            "# text_roster layer={} sink={}:{} record={}:{} matchers={}",
            roster.layer,
            roster.sink_head,
            format_args!("{:.6}", roster.sink_first_mass),
            roster.record_head,
            format_args!("{:.6}", roster.record_prev_mass),
            if roster.matchers.is_empty() {
                "none".to_string()
            } else {
                roster
                    .matchers
                    .iter()
                    .map(|h| h.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            },
        );
    }
    for roster in &induction.rosters {
        println!(
            "# ind_roster layer={} sink={}:{} record={}:{} matchers={}",
            roster.layer,
            roster.sink_head,
            format_args!("{:.6}", roster.sink_first_mass),
            roster.record_head,
            format_args!("{:.6}", roster.record_prev_mass),
            if roster.matchers.is_empty() {
                "none".to_string()
            } else {
                roster
                    .matchers
                    .iter()
                    .map(|h| h.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            },
        );
    }
    println!(
        "# ind max_lift={} known_answer(>=100)={}",
        match max_lift {
            Some(l) => format!("{l:.6}"),
            None => "NA".to_string(),
        },
        if known_answer_ok {
            "true"
        } else {
            "BELOW-BAR (disclosed shape)"
        },
    );
    println!(
        "# controls: mass_dev={:.3e} determinism={} eligible={}",
        text.mass_max_dev.max(induction.mass_max_dev),
        if determinism_ok { "PASS" } else { "FAIL" },
        eligible,
    );

    let worst_dev = text.mass_max_dev.max(induction.mass_max_dev);
    if worst_dev > 1e-9 {
        bail!(
            "MASS CONSERVATION FAILED: worst |sum(p) − 1| = {worst_dev:.3e} > 1e-9 — \
             a probability row drifted off its softmax; the reader is indicted"
        );
    }
    if !determinism_ok {
        bail!("DETERMINISM FAILED: the taxonomy re-run over the same captures diverged bit-wise");
    }

    Ok(TaxonomyPairReport {
        text,
        induction,
        known_answer_ok,
        determinism_ok,
    })
}

// ── the T6 tokclass cell (identity gate must already have PASSED) ────

#[allow(clippy::too_many_arguments)] // the cell's declarative shape
fn run_tokclass_cell(
    body: &ReadCensusBody<'_>,
    config: &riir_infer_core::types::Config,
    rope_freq: &riir_infer_core::rope::RopeFreqTable,
    tok: &riir_infer_core::tokenizer::BpeTokenizer,
    tokens: &[usize],
    corpus_text: &str,
    n: usize,
) -> anyhow::Result<(
    riir_infer_core::kv_token_class::ClassReport,
    riir_infer_core::kv_token_class::RetrievalReport,
)> {
    let t1 = std::time::Instant::now();
    // The plain NLL series: the census posture's series (identity-proven
    // bit-identical — the gate above just passed at exactly zero).
    println!(
        "# tokclass: plain-series pass + reach-64 slice + {} retrieval trials",
        3 * 2 * riir_infer_core::kv_token_class::TRIALS_PER_BAND
    );
    let (_read, plain_nlls) =
        riir_infer_core::kv_read_census::run_census_capture(body, config, rope_freq, tokens, n)
            .map_err(anyhow::Error::msg)
            .context("tokclass plain-series pass")?;
    let (class, retrieval) = riir_infer_core::kv_token_class::run_tokclass_cell(
        body,
        config,
        rope_freq,
        tokens,
        n,
        &plain_nlls,
        corpus_text,
        &|text| tok.encode(text),
        &|ids| tok.decode(ids),
    )
    .map_err(anyhow::Error::msg)
    .context("tokclass cell")?;
    println!("# tokclass: {:.1}s", t1.elapsed().as_secs_f32());
    for row in &class.rows {
        let f = |v: Option<f64>| {
            v.map(|x| format!("{x:.6}"))
                .unwrap_or_else(|| "NA".to_string())
        };
        println!(
            "# class {} count={} mean_nll={} mean_dnll64={}",
            row.name,
            row.count,
            f(row.mean_nll),
            f(row.mean_dnll),
        );
    }
    println!(
        "# overall mean_nll={:.6} mean_dnll64={:.6}",
        class.overall_mean_nll, class.overall_mean_dnll
    );
    for b in &retrieval.bands {
        let bits = b
            .mean_bits_per_byte
            .map(|x| format!("{x:.6}"))
            .unwrap_or_else(|| "NA".to_string());
        println!(
            "# band {} {} trials={} hits={} bits_per_byte={}",
            b.arm, b.band, b.trials, b.exact_hits, bits
        );
    }
    println!("# smoke gen: {:?}", retrieval.smoke_generation);
    println!(
        "# controls: determinism={} liveness={} parse_null={}",
        if retrieval.determinism_ok {
            "PASS"
        } else {
            "FAIL"
        },
        if retrieval.liveness_ok {
            "PASS"
        } else {
            "FAIL"
        },
        retrieval.parse_null,
    );
    if !retrieval.determinism_ok {
        bail!("DETERMINISM FAILED: an anchor generation re-run diverged bit-wise");
    }
    if !retrieval.liveness_ok {
        bail!(
            "LIVENESS FAILED: early-band NIAH scored exact zero with the needle verbatim in \
             the prefill — the harness is indicted (template/parse), never the checkpoint"
        );
    }
    Ok((class, retrieval))
}

// ── T7: the replication battery (no model) ─────────────────────────────

fn run_replicate(argv: &[String]) -> Result<()> {
    let (a, b, out) = match argv {
        [a, b] => (a, b, None),
        [a, b, flag, out] if flag == "--out" => (a, b, Some(out)),
        _ => bail!("usage: kv-read-census --replicate A.txt B.txt [--out FILE]"),
    };
    let read = |p: &String| std::fs::read_to_string(p).with_context(|| format!("read {p}"));
    let (a, b) = (read(a)?, read(b)?);
    // The self-copy control: each input must replicate itself on every row.
    for (name, text) in [("A", &a), ("B", &b)] {
        let own = replicate(text, text).map_err(anyhow::Error::msg)?;
        if own.count(ReplicationClass::Replicates) != own.rows.len() {
            bail!("SELF-COPY FAILED on {name}: the classifier is indicted");
        }
    }
    let report = replicate(&a, &b).map_err(anyhow::Error::msg)?;
    let payload = replication_canonical_payload(&report);
    print!("{payload}");
    println!(
        "blake3(KVREAD7 payload): {}",
        blake3::hash(payload.as_bytes()).to_hex()
    );
    if let Some(out) = out {
        std::fs::write(out, &payload).with_context(|| format!("write {out}"))?;
    }
    Ok(())
}

// ── the real cell ──────────────────────────────────────────────────────

fn main() -> Result<()> {
    if std::env::args().any(|a| a == "--self-test") {
        return self_test();
    }
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().is_some_and(|a| a == "--replicate") {
        return run_replicate(&argv[1..]);
    }
    let args = parse_args()?;

    // Body dispatch FIRST (the sink_audit law: the dense loader mis-shapes
    // a PQ2_0 ternary file). T1's identity lane covers the qwen3.5-hybrid
    // bodies; the dense-transformer bodies refuse typed.
    let probe =
        GgufFile::open(&args.model).with_context(|| format!("open {}", args.model.display()))?;
    if matches!(probe.architecture(), Some("gemma2" | "llama")) {
        bail!(
            "kv-read-census T1: the dense-transformer body {:?} is not wired — \
             the identity lane covers the qwen3.5-hybrid bodies (dense | ternary)",
            probe.architecture()
        );
    }
    let is_ternary = probe
        .tensor_info("token_embd.weight")
        .map(|info| matches!(info.ggml_type, GgmlType::Q2_0 | GgmlType::PTQ1_0))
        .unwrap_or(false);

    let corpus_text = load_corpus_text(&args.corpus)
        .with_context(|| format!("load corpus {}", args.corpus.display()))?;
    let tok = BpeTokenizer::from_gguf(&probe).context("gpt2 BPE tokenizer from gguf")?;
    let tokens = tok.encode(&corpus_text);
    if tokens.len() < args.n + 1 {
        bail!(
            "corpus encodes {} tokens < the identity window {} (n scored predictions need n+1 tokens)",
            tokens.len(),
            args.n
        );
    }
    if args.reach && tokens.len() < args.n + 1 + args.cal_rows {
        bail!(
            "--reach needs {} tokens (scored window {} + 1 + calibration {}); corpus encodes {}",
            args.n + 1 + args.cal_rows,
            args.n,
            args.cal_rows,
            tokens.len()
        );
    }
    println!(
        "# corpus: {} | {} tokens encoded (need {}) | body={}",
        args.corpus.display(),
        tokens.len(),
        args.n + 1,
        if is_ternary { "ternary" } else { "dense" }
    );

    // Each branch owns its weights (the body enum borrows them for the
    // pair's two passes) and returns the owned report + the optional T2
    // reach cell + the optional T3 depth cell + the optional T4 lesion
    // battery.
    let t0 = std::time::Instant::now();
    let (report, reach_report, depth_report, lesion_report, heads_report, tokclass_report) =
        if is_ternary {
            let (config, weights) = load_qwen_deltanet_ternary_weights_gguf(&args.model)
                .with_context(|| format!("load (ternary) {}", args.model.display()))?;
            println!(
                "# model: qwen35 hybrid | body=ternary | layers={} fa_layers={} heads={} kv_heads={} hd={} folded={} activations={}",
                config.n_layer,
                fa_layers(&weights.layer_types).len(),
                config.n_head,
                config.n_kv_head,
                config.head_dim,
                weights.rotation.is_some(),
                if riir_infer_core::deltanet::ternary_weights::ternary_q8_act() {
                    "8-bit"
                } else {
                    "f32"
                }
            );
            let rope_freq = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
            let (read, identity) = run_identity_pair(
                &ReadCensusBody::Ternary(&weights),
                &config,
                &rope_freq,
                &tokens,
                args.n,
            )
            .map_err(anyhow::Error::msg)
            .context("identity pair")?;
            println!(
                "# identity pair: {:.1}s (plain + census passes)",
                t0.elapsed().as_secs_f32()
            );
            let report = summarize(&read, &identity).map_err(anyhow::Error::msg)?;
            let reach = (args.reach && report.identity.passed)
                .then(|| {
                    run_reach_cell(
                        &ReadCensusBody::Ternary(&weights),
                        &config,
                        &rope_freq,
                        &tokens,
                        args.n,
                        &args.reach_set,
                        args.cal_rows,
                    )
                })
                .transpose()?;
            let depth = (args.depth && report.identity.passed)
                .then(|| {
                    run_depth_cell(
                        &ReadCensusBody::Ternary(&weights),
                        &config,
                        &rope_freq,
                        &tokens,
                        args.n,
                        &args.depth_kept,
                        fa_layers(&weights.layer_types).len(),
                    )
                })
                .transpose()?;
            let lesion = (args.lesion && report.identity.passed)
                .then(|| {
                    run_lesion_cell(
                        &ReadCensusBody::Ternary(&weights),
                        &config,
                        &rope_freq,
                        &tokens,
                        args.n,
                        args.lesion_rows,
                        fa_layers(&weights.layer_types).len(),
                    )
                })
                .transpose()?;
            let heads = (args.heads && report.identity.passed)
                .then(|| {
                    run_heads_cell(
                        &read,
                        &tokens,
                        &ReadCensusBody::Ternary(&weights),
                        &config,
                        &rope_freq,
                        args.n,
                    )
                })
                .transpose()?;
            let tokclass = (args.tokclass && report.identity.passed)
                .then(|| {
                    run_tokclass_cell(
                        &ReadCensusBody::Ternary(&weights),
                        &config,
                        &rope_freq,
                        &tok,
                        &tokens,
                        &corpus_text,
                        args.n,
                    )
                })
                .transpose()?;
            (report, reach, depth, lesion, heads, tokclass)
        } else {
            let (config, weights) = load_qwen_deltanet_weights_gguf(&args.model)
                .with_context(|| format!("load {}", args.model.display()))?;
            println!(
                "# model: qwen35 hybrid | body=dense | layers={} fa_layers={} heads={} kv_heads={} hd={}",
                config.n_layer,
                fa_layers(&weights.layer_types).len(),
                config.n_head,
                config.n_kv_head,
                config.head_dim
            );
            let rope_freq = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
            let (read, identity) = run_identity_pair(
                &ReadCensusBody::Dense(&weights),
                &config,
                &rope_freq,
                &tokens,
                args.n,
            )
            .map_err(anyhow::Error::msg)
            .context("identity pair")?;
            println!(
                "# identity pair: {:.1}s (plain + census passes)",
                t0.elapsed().as_secs_f32()
            );
            let report = summarize(&read, &identity).map_err(anyhow::Error::msg)?;
            let reach = (args.reach && report.identity.passed)
                .then(|| {
                    run_reach_cell(
                        &ReadCensusBody::Dense(&weights),
                        &config,
                        &rope_freq,
                        &tokens,
                        args.n,
                        &args.reach_set,
                        args.cal_rows,
                    )
                })
                .transpose()?;
            let depth = (args.depth && report.identity.passed)
                .then(|| {
                    run_depth_cell(
                        &ReadCensusBody::Dense(&weights),
                        &config,
                        &rope_freq,
                        &tokens,
                        args.n,
                        &args.depth_kept,
                        fa_layers(&weights.layer_types).len(),
                    )
                })
                .transpose()?;
            let lesion = (args.lesion && report.identity.passed)
                .then(|| {
                    run_lesion_cell(
                        &ReadCensusBody::Dense(&weights),
                        &config,
                        &rope_freq,
                        &tokens,
                        args.n,
                        args.lesion_rows,
                        fa_layers(&weights.layer_types).len(),
                    )
                })
                .transpose()?;
            let heads = (args.heads && report.identity.passed)
                .then(|| {
                    run_heads_cell(
                        &read,
                        &tokens,
                        &ReadCensusBody::Dense(&weights),
                        &config,
                        &rope_freq,
                        args.n,
                    )
                })
                .transpose()?;
            let tokclass = (args.tokclass && report.identity.passed)
                .then(|| {
                    run_tokclass_cell(
                        &ReadCensusBody::Dense(&weights),
                        &config,
                        &rope_freq,
                        &tok,
                        &tokens,
                        &corpus_text,
                        args.n,
                    )
                })
                .transpose()?;
            (report, reach, depth, lesion, heads, tokclass)
        };

    // The gate decides the run: a miss is the instrument's indictment.
    let identity = &report.identity;
    println!(
        "# identity: scored={} plain_nll={:.9} census_nll={:.9} mean_abs_delta={:.9} \
         max_abs_delta={:.9} tolerance={:.1e} -> {}",
        identity.scored,
        identity.plain_mean_nll,
        identity.census_mean_nll,
        identity.mean_abs_delta,
        identity.max_abs_delta,
        identity.tolerance,
        if identity.passed { "PASS" } else { "FAIL" }
    );
    if !identity.passed {
        bail!(
            "IDENTITY GATE FAILED: mean |dnll| {:.3e} > {:.1e} over {} tokens — \
             the census instrument is indicted (never the checkpoint)",
            identity.mean_abs_delta,
            identity.tolerance,
            identity.scored
        );
    }

    for row in &report.per_layer {
        println!(
            "# layer {} k_l2_mean={:.6} v_l2_mean={:.6}",
            row.layer, row.k_l2_mean, row.v_l2_mean
        );
    }

    let payload = canonical_payload(&report);
    let hash = blake3::hash(payload.as_bytes()).to_hex().to_string();
    println!("blake3(canonical payload): {hash}");
    if let Some(out) = args.out.clone() {
        if let Some(dir) = out.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
        }
        std::fs::write(&out, &payload).with_context(|| format!("write {}", out.display()))?;
        println!("# payload: {}", out.display());
    }

    if let Some(reach) = reach_report {
        let payload = reach_canonical_payload(&reach);
        let hash = blake3::hash(payload.as_bytes()).to_hex().to_string();
        println!("blake3(KVREAD2 payload): {hash}");
        if let Some(out) = args.reach_out.clone() {
            if let Some(dir) = out.parent() {
                std::fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
            }
            std::fs::write(&out, &payload).with_context(|| format!("write {}", out.display()))?;
            println!("# reach payload: {}", out.display());
        }
    }

    if let Some(depth) = depth_report {
        let payload = depth_canonical_payload(&depth);
        let hash = blake3::hash(payload.as_bytes()).to_hex().to_string();
        println!("blake3(KVREAD3 payload): {hash}");
        if let Some(out) = args.depth_out.clone() {
            if let Some(dir) = out.parent() {
                std::fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
            }
            std::fs::write(&out, &payload).with_context(|| format!("write {}", out.display()))?;
            println!("# depth payload: {}", out.display());
        }
    }

    if let Some(lesion) = lesion_report {
        let payload = lesion_canonical_payload(&lesion);
        let hash = blake3::hash(payload.as_bytes()).to_hex().to_string();
        println!("blake3(KVREAD4 payload): {hash}");
        if let Some(out) = args.lesion_out.clone() {
            if let Some(dir) = out.parent() {
                std::fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
            }
            std::fs::write(&out, &payload).with_context(|| format!("write {}", out.display()))?;
            println!("# lesion payload: {}", out.display());
        }
    }

    if let Some(heads) = heads_report {
        let payload = taxonomy_canonical_payload(&heads);
        let hash = blake3::hash(payload.as_bytes()).to_hex().to_string();
        println!("blake3(KVREAD5 payload): {hash}");
        if let Some(out) = args.heads_out.clone() {
            if let Some(dir) = out.parent() {
                std::fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
            }
            std::fs::write(&out, &payload).with_context(|| format!("write {}", out.display()))?;
            println!("# heads payload: {}", out.display());
        }
    }

    if let Some((class, retrieval)) = tokclass_report {
        let payload = tokclass_canonical_payload(&class, &retrieval);
        let hash = blake3::hash(payload.as_bytes()).to_hex().to_string();
        println!("blake3(KVREAD6 payload): {hash}");
        if let Some(out) = args.tokclass_out.clone() {
            if let Some(dir) = out.parent() {
                std::fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
            }
            std::fs::write(&out, &payload).with_context(|| format!("write {}", out.display()))?;
            println!("# tokclass payload: {}", out.display());
        }
    }
    Ok(())
}

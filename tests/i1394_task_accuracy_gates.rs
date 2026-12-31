//! i1394 Lane B B-T1 — the hermetic task-accuracy gate battery
//! (riir-infer Issue 1394 / plan 647 P-T1.1a). Synthetic tiny hybrid
//! config + weights (`tests/common/plan622_synth.rs` — NO gguf file;
//! the forward consumes the config/weights structs directly) with
//! hand-picked token ids. The tokenizer-consuming orchestration
//! (score_letters/score_candidates prompt encoding) runs only in the
//! real battery; the gates exercise the token-slice mechanisms those
//! calls compose: the joint-NLL identity (stepped ≡ prefix-prefill per
//! position), argmax-fires-on-planted-bias, determinism ×2
//! byte-identical, the INADMISSIBLE ladder, the NO-FILE typed refusal,
//! the item round trip, and the gsm8k gold-parse discipline (the
//! reflex fixture rows).

#![cfg(all(test, feature = "task_accuracy"))]

#[path = "common/plan622_synth.rs"]
mod plan622_synth;

use riir_infer_core::task_accuracy::{
    self as ta, AccuracyItem, AccuracyOption, Admissibility, Axis, ItemSet,
};

use plan622_synth::{hybrid_config, synth_hybrid_weights};

const SEED: u64 = 0x1394_u64;
/// The joint-NLL identity bar, RELATIVE: the stepped sum vs the
/// prefix-prefill twin are two f32 forward mechanisms (chunked prefill
/// vs incremental decode) — the f64 readout adds no noise beyond their
/// f32-ulp divergence. Measured drift on the tiny synthetic: ~9e-6
/// relative at NLL≈18.5 (candidate_tiny pos 0); the bar is 10× that.
/// Never an absolute nats bar — NLL magnitude is model-dependent.
const IDENTITY_TOL_REL: f64 = 1.0e-4;

/// The tiny prompt, hand-picked token ids.
const PROMPT_TOKENS: [usize; 3] = [1, 2, 3];

fn letter_item() -> AccuracyItem {
    AccuracyItem {
        id: "letter_tiny".to_string(),
        prompt: String::new(),
        options: Vec::new(),
        gold: 2,
        letter_tokens: vec![10, 11, 12, 13],
        gold_int: None,
        passage_tokens: Vec::new(),
        category: String::new(),
    }
}

fn candidate_item() -> AccuracyItem {
    AccuracyItem {
        id: "candidate_tiny".to_string(),
        prompt: String::new(),
        options: vec![
            AccuracyOption {
                text: "one".to_string(),
                tokens: vec![20, 21],
            },
            AccuracyOption {
                text: "two".to_string(),
                tokens: vec![30, 31, 32],
            },
        ],
        gold: 1,
        letter_tokens: Vec::new(),
        gold_int: None,
        passage_tokens: Vec::new(),
        category: String::new(),
    }
}

fn bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_bits()).collect()
}

/// The per-letter NLLs at the prompt's last position (the mechanism
/// score_letters performs after encoding the prompt text).
fn letter_reads(scorer: &mut ta::AccuracyScorer, item: &AccuracyItem) -> Vec<f64> {
    scorer.run_prompt(&PROMPT_TOKENS).expect("prompt");
    item.letter_tokens
        .iter()
        .map(|&t| scorer.read_nll(t))
        .collect()
}

#[test]
fn joint_nll_identity_stepped_equals_prefix_prefills() {
    let cfg = hybrid_config();
    let weights = synth_hybrid_weights(&cfg, SEED);
    let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
    let prompt = PROMPT_TOKENS.to_vec();

    for item in [candidate_item(), letter_item()] {
        let conts: Vec<Vec<usize>> = if item.options.is_empty() {
            vec![item.letter_tokens.clone()]
        } else {
            item.options.iter().map(|o| o.tokens.clone()).collect()
        };
        for cont in &conts {
            let stepped = scorer
                .score_one_continuation(&prompt, cont)
                .expect("stepped scoring");
            let prefix = scorer
                .score_continuation_by_prefix_prefills(&prompt, cont)
                .expect("prefix scoring");
            assert_eq!(stepped.per_token.len(), prefix.per_token.len());
            for (i, (a, b)) in stepped
                .per_token
                .iter()
                .zip(prefix.per_token.iter())
                .enumerate()
            {
                let rel = (a - b).abs() / a.abs().max(1.0);
                assert!(
                    rel <= IDENTITY_TOL_REL,
                    "item {} cont {cont:?}: position {i} stepped {a} vs prefix {b} (rel {rel:.2e} > {IDENTITY_TOL_REL:e})",
                    item.id
                );
            }
            let rel =
                (stepped.total_nll - prefix.total_nll).abs() / stepped.total_nll.abs().max(1.0);
            assert!(
                rel <= IDENTITY_TOL_REL,
                "item {} cont {cont:?}: total rel Δ{rel:.2e} > {IDENTITY_TOL_REL:e}",
                item.id
            );
        }
    }
}

#[test]
fn argmax_fires_on_planted_bias() {
    let cfg = hybrid_config();
    let weights = synth_hybrid_weights(&cfg, SEED);
    let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
    let item = letter_item();

    let nlls = letter_reads(&mut scorer, &item);
    let base_pick = ta::argmin_first_index(&nlls);
    // The WORST letter (max NLL ⇔ smallest logit) gets its lm_head row
    // sign-flipped ×100 — its logit becomes large positive, its NLL
    // small, and the pick MUST move to it (the ranking provably reads
    // the logits).
    let planted_letter = nlls
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .expect("non-empty letters");
    let planted_token = item.letter_tokens[planted_letter];

    let mut planted_weights = synth_hybrid_weights(&cfg, SEED);
    let data = match &mut planted_weights.lm_head {
        riir_infer_core::deltanet::weights::Proj::Dense { data, .. } => data,
        #[cfg(feature = "deltanet_ternary_inference")]
        riir_infer_core::deltanet::weights::Proj::Ternary(_) => panic!("lm_head not dense"),
    };
    let row_span = planted_token * cfg.n_embd..(planted_token + 1) * cfg.n_embd;
    for v in &mut data[row_span] {
        *v = -*v * 100.0;
    }
    let mut scorer2 = ta::AccuracyScorer::new(&cfg, &planted_weights, 64);
    let planted_nlls = letter_reads(&mut scorer2, &item);
    let planted_pick = ta::argmin_first_index(&planted_nlls);

    assert_ne!(
        planted_pick, base_pick,
        "planted bias did not move the pick"
    );
    assert_eq!(
        planted_pick, planted_letter,
        "planted bias moved the pick to {planted_pick}, expected the planted letter {planted_letter}"
    );
    assert!(
        planted_nlls[planted_pick] < planted_nlls.iter().sum::<f64>() / planted_nlls.len() as f64
    );
}

#[test]
fn determinism_x2_byte_identical() {
    let cfg = hybrid_config();
    let weights = synth_hybrid_weights(&cfg, SEED);
    let run = || -> Vec<(usize, Vec<u64>)> {
        let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
        let prompt = PROMPT_TOKENS.to_vec();
        let mut rows = Vec::new();
        // Candidates lane: per-option stepped totals + pinned argmin.
        let item = candidate_item();
        let mut totals = Vec::new();
        for option in &item.options {
            totals.push(
                scorer
                    .score_one_continuation(&prompt, &option.tokens)
                    .expect("continuation")
                    .total_nll,
            );
        }
        rows.push((ta::argmin_first_index(&totals), bits(&totals)));
        // Letters lane: prompt forward + reads + pinned argmin.
        let item = letter_item();
        let nlls = letter_reads(&mut scorer, &item);
        rows.push((ta::argmin_first_index(&nlls), bits(&nlls)));
        rows
    };
    let a = run();
    let b = run();
    assert_eq!(a, b, "runs diverged (picks or NLL bits)");
}

#[test]
fn prose_readout_counts_positions() {
    let cfg = hybrid_config();
    let weights = synth_hybrid_weights(&cfg, SEED);
    let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
    let passage = vec![1usize, 5, 9, 2, 7, 3];
    let (mean_nll, n) = scorer.score_prose(&passage).expect("prose");
    assert_eq!(
        n,
        passage.len() - 1,
        "position 0's unconditional read is skipped"
    );
    assert!(mean_nll.is_finite() && mean_nll >= 0.0);
    assert!(
        scorer.score_prose(&[1]).is_err(),
        "a 1-token passage refuses typed"
    );
}

#[test]
fn digit_argmax_first_index_on_tie() {
    // Equal values → the FIRST index wins (strict >, ascending walk).
    assert_eq!(ta::argmax_first_index_f32(&[1.0, 2.0, 2.0, 1.0]), 1);
    assert_eq!(ta::argmin_first_index(&[3.0, 1.0, 1.0, 2.0]), 1);
}

#[test]
fn inadmissible_ladder_rows() {
    // The pre-registered rule table (floor first, then the window;
    // the floor guard's threshold is FLOOR_BASE = 0.15 — 0.20 sits
    // between it and the window, so it reads WINDOW, not FLOOR).
    assert_eq!(
        ta::admissibility_verdict(0.10, 0.0),
        Admissibility::InadmissibleFloor
    );
    assert_eq!(
        ta::admissibility_verdict(0.14, 0.0),
        Admissibility::InadmissibleFloor
    );
    assert_eq!(
        ta::admissibility_verdict(0.16, 0.05),
        Admissibility::InadmissibleFloor
    );
    assert_eq!(
        ta::admissibility_verdict(0.20, 0.0),
        Admissibility::InadmissibleWindow
    );
    assert_eq!(
        ta::admissibility_verdict(0.97, 0.0),
        Admissibility::InadmissibleWindow
    );
    assert_eq!(
        ta::admissibility_verdict(0.95, 0.0),
        Admissibility::Satisfied
    );
    assert_eq!(
        ta::admissibility_verdict(0.25, 0.0),
        Admissibility::Satisfied
    );
    assert_eq!(
        ta::admissibility_verdict(0.65, 0.0),
        Admissibility::Satisfied
    );
    assert_eq!(
        ta::admissibility_verdict(0.30, 0.0),
        Admissibility::Satisfied
    );

    // The end-to-end ladder row: a battery whose gold is unreachable
    // reads acc 0.0 → INADMISSIBLE-FLOOR (the synthetic below-window
    // axis).
    let cfg = hybrid_config();
    let weights = synth_hybrid_weights(&cfg, SEED);
    let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
    let mut item = letter_item();
    item.gold = usize::MAX;
    let n = 20;
    let mut correct = 0usize;
    for _ in 0..n {
        let nlls = letter_reads(&mut scorer, &item);
        let picked = ta::argmin_first_index(&nlls);
        correct += usize::from(picked == item.gold);
    }
    let acc = correct as f64 / n as f64;
    assert_eq!(acc, 0.0);
    assert_eq!(
        ta::admissibility_verdict(acc, 0.0),
        Admissibility::InadmissibleFloor
    );
}

#[test]
fn no_file_refusal_is_typed() {
    let err = ta::load_item_set(std::path::Path::new(
        ".benchmarks/i1394_b1_items/does_not_exist.jsonl",
    ))
    .expect_err("missing item file must refuse");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("missing item file") && msg.contains("--build"),
        "refusal must name the build hint, got: {msg}"
    );
}

#[test]
fn item_set_json_round_trip() {
    let set = ItemSet {
        axis: Axis::DirectArith,
        n_target: 100,
        prompt_style: ta::PROMPT_STYLE_ARITH.to_string(),
        build_notes: vec!["note".to_string()],
        digit_tokens: [7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        items: vec![AccuracyItem {
            id: "add3+4".to_string(),
            prompt: "7".to_string(),
            options: Vec::new(),
            gold: 7,
            letter_tokens: Vec::new(),
            gold_int: Some(18),
            passage_tokens: vec![1, 2],
            category: "math".to_string(),
        }],
    };
    let text = serde_json::to_string(&set).expect("serialize");
    let back: ItemSet = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back.axis, set.axis);
    assert_eq!(back.digit_tokens, set.digit_tokens);
    assert_eq!(back.items.len(), 1);
    assert_eq!(back.items[0].gold_int, Some(18));
}

#[test]
fn gsm8k_gold_parse_discipline() {
    // The reflex fixture rows verbatim (the gold side).
    assert_eq!(ta::gsm8k_gold_of("x\n#### 18"), Some(18));
    assert_eq!(ta::gsm8k_gold_of("has #### twice\n#### 2,500"), Some(2_500));
    assert_eq!(ta::gsm8k_gold_of("#### not-a-number"), None);

    // The prediction side: #### tail first, then the last integer run.
    assert_eq!(ta::gsm8k_parse_prediction("working...\n#### 42"), Some(42));
    assert_eq!(
        ta::gsm8k_parse_prediction("so the total is 2,500 dollars #### 2,500"),
        Some(2_500)
    );
    assert_eq!(
        ta::gsm8k_parse_prediction("she has 12 apples and buys 3 more, so 15 total."),
        Some(15)
    );
    assert_eq!(ta::gsm8k_parse_prediction("no numbers here."), None);
    assert_eq!(ta::gsm8k_parse_prediction(""), None);

    // The calculator-annotation strip (the few-shot prompt rendering).
    assert_eq!(
        ta::strip_calculator_annotations("16 - 3 - 4 = <<16-3-4=9>>9 duck eggs."),
        "16 - 3 - 4 = 9 duck eggs."
    );
    assert_eq!(
        ta::strip_calculator_annotations("unclosed << span"),
        "unclosed << span"
    );
}

#[test]
fn arith_space_is_the_full_single_digit_domain() {
    let drafts = ta::build_arith_drafts(0xfeed);
    assert_eq!(drafts.len(), 100, "55 add + 45 sub = 100");
    for (id, prompt, gold) in &drafts {
        assert!(
            *gold <= 9,
            "arith gold {gold} out of the digit surface ({id})"
        );
        assert!(
            prompt.ends_with("= "),
            "arith prompt must end at the answer position"
        );
        let _ = id;
    }
    // Determinism: the same salt rebuilds byte-identically.
    let again = ta::build_arith_drafts(0xfeed);
    assert_eq!(drafts, again);
}

#[test]
fn seeded_selection_is_stable_and_bounded() {
    let pool: Vec<u32> = (0..100).collect();
    let picked = ta::select_seeded(pool.clone(), 10, 7, &|v: &u32| v.to_string());
    assert_eq!(picked.len(), 10);
    assert!(picked.iter().all(|v| pool.contains(v)));
    assert_eq!(
        picked,
        ta::select_seeded(pool.clone(), 10, 7, &|v: &u32| v.to_string()),
        "same salt → same selection"
    );
    // Undersized pool passes through whole.
    assert_eq!(
        ta::select_seeded(vec![1u32, 2], 10, 7, &|v: &u32| v.to_string()),
        vec![1, 2]
    );
}

#[test]
fn ladder_lines_order_and_verdict() {
    let reports = vec![
        ta::AxisReport {
            axis: "gsm8k".to_string(),
            kind: "accuracy".to_string(),
            n_scored: 150,
            n_target: Some(150),
            correct: Some(4),
            acc: Some(0.027),
            mean_nll: None,
            tokens_scored: None,
            verdict: "INADMISSIBLE-FLOOR".to_string(),
            note: None,
        },
        ta::AxisReport {
            axis: "trivia".to_string(),
            kind: "accuracy".to_string(),
            n_scored: 200,
            n_target: Some(200),
            correct: Some(120),
            acc: Some(0.600),
            mean_nll: None,
            tokens_scored: None,
            verdict: "SATISFIED".to_string(),
            note: None,
        },
        ta::AxisReport {
            axis: "prose".to_string(),
            kind: "nll".to_string(),
            n_scored: 300,
            n_target: Some(1),
            correct: None,
            acc: None,
            mean_nll: Some(3.2),
            tokens_scored: Some(300),
            verdict: "RECORDED".to_string(),
            note: None,
        },
    ];
    let lines = ta::ladder_lines(&reports);
    let joined = lines.join("\n");
    let gsm_pos = joined.find("INADMISSIBLE-FLOOR gsm8k").expect("gsm row");
    let triv_pos = joined.find("trivia n=200").expect("trivia row");
    assert!(gsm_pos < triv_pos, "ladder order violated:\n{joined}");
    assert!(
        joined.contains("1/2 accuracy axes SATISFIED"),
        "overall verdict line wrong:\n{joined}"
    );
    assert!(
        joined.contains("floor effects"),
        "floor note missing:\n{joined}"
    );
}

// ── The decode-push hook arms (need neuron_census; run at the combined
//    posture `--features task_accuracy,neuron_census` — the test_gate row
//    runs at task_accuracy alone, so these are extra coverage, not the
//    floor's population). ─────────────────────────────────────────────

#[cfg(feature = "neuron_census")]
mod decode_push {
    use crate::plan622_synth::{hybrid_config, synth_hybrid_weights};
    use riir_infer_core::task_accuracy::{self as ta, AccuracyItem};

    const SEED: u64 = 0x1394_u64;
    const PROMPT_TOKENS: [usize; 3] = [1, 2, 3];

    fn letter_item() -> AccuracyItem {
        AccuracyItem {
            id: "push_letter_tiny".to_string(),
            prompt: String::new(),
            options: Vec::new(),
            gold: 2,
            letter_tokens: vec![10, 11, 12, 13],
            gold_int: None,
            passage_tokens: Vec::new(),
            category: String::new(),
        }
    }

    fn letter_reads(scorer: &mut ta::AccuracyScorer, item: &AccuracyItem) -> Vec<f64> {
        scorer.run_prompt(&PROMPT_TOKENS).expect("prompt");
        item.letter_tokens
            .iter()
            .map(|&t| scorer.read_nll(t))
            .collect()
    }

    #[test]
    fn armed_push_changes_logits_and_wrong_layer_is_identity() {
        let cfg = hybrid_config();
        let weights = synth_hybrid_weights(&cfg, SEED);
        let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
        let item = letter_item();
        let base = letter_reads(&mut scorer, &item);

        // Armed at a WRONG layer (beyond n_layer): the hook never fires —
        // byte-identical to base.
        scorer
            .arm_decode_push(cfg.n_layer + 3, 0, 0.0)
            .expect("arm");
        let wrong_layer = letter_reads(&mut scorer, &item);
        scorer.disarm_decode_push();
        assert_eq!(
            bits(&base),
            bits(&wrong_layer),
            "wrong-layer push moved logits"
        );

        // Armed at layer 0, column 0, scale 0.0: the hook MUST fire —
        // logits move (the read is through the decode-body MLP).
        scorer.arm_decode_push(0, 0, 0.0).expect("arm");
        let pushed = letter_reads(&mut scorer, &item);
        scorer.disarm_decode_push();
        assert_ne!(bits(&base), bits(&pushed), "armed push did not move logits");

        // Armed dose 1.0: bit-identical to base (the no-op tripwire).
        scorer.arm_decode_push(0, 0, 1.0).expect("arm");
        let identity = letter_reads(&mut scorer, &item);
        scorer.disarm_decode_push();
        assert_eq!(bits(&base), bits(&identity), "armed dose-1.0 moved logits");
    }

    #[test]
    fn armed_push_determinism_x2() {
        let cfg = hybrid_config();
        let weights = synth_hybrid_weights(&cfg, SEED);
        let run = || -> Vec<u64> {
            let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
            scorer.arm_decode_push(1, 5, 0.5).expect("arm");
            let nlls = letter_reads(&mut scorer, &letter_item());
            scorer.disarm_decode_push();
            nlls.iter().map(|x| x.to_bits()).collect()
        };
        assert_eq!(run(), run(), "armed runs diverged");
    }

    #[test]
    fn block_range_width1_bit_identical_to_single() {
        // The P-T1.3b extension's contract: a width-1 range IS the
        // single-column form — bit-identical reads, ×2 runs, both doses
        // that matter (a suppression arm and the 1.0 identity).
        let cfg = hybrid_config();
        let weights = synth_hybrid_weights(&cfg, SEED);
        let single = |scale: f32| -> Vec<u64> {
            let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
            scorer.arm_decode_push(2, 7, scale).expect("arm");
            let nlls = letter_reads(&mut scorer, &letter_item());
            scorer.disarm_decode_push();
            nlls.iter().map(|x| x.to_bits()).collect()
        };
        let ranged = |scale: f32| -> Vec<u64> {
            let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
            scorer.arm_block_push(2, 7, 7, scale).expect("arm");
            let nlls = letter_reads(&mut scorer, &letter_item());
            scorer.disarm_decode_push();
            nlls.iter().map(|x| x.to_bits()).collect()
        };
        for scale in [0.0f32, 0.5, 1.0] {
            assert_eq!(
                single(scale),
                ranged(scale),
                "width-1 range diverged from the single-column push at scale {scale}"
            );
        }
    }

    #[test]
    fn block_range_suppression_moves_logits_and_range_eq_mask_semantics() {
        // A multi-column suppression MUST move logits (the hook fires
        // block-wide), and arming a block spanning BOTH columns of the
        // single arms must differ from either alone.
        let cfg = hybrid_config();
        let weights = synth_hybrid_weights(&cfg, SEED);
        let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
        let item = letter_item();
        let base = letter_reads(&mut scorer, &item);
        scorer.arm_block_push(0, 0, 1, 0.0).expect("arm");
        let pushed = letter_reads(&mut scorer, &item);
        scorer.disarm_decode_push();
        assert_ne!(bits(&base), bits(&pushed), "block suppression did not move logits");
        scorer.arm_block_push(0, 0, 0, 0.0).expect("arm");
        let only_c0 = letter_reads(&mut scorer, &item);
        scorer.disarm_decode_push();
        scorer.arm_block_push(0, 1, 1, 0.0).expect("arm");
        let only_c1 = letter_reads(&mut scorer, &item);
        scorer.disarm_decode_push();
        assert_ne!(bits(&only_c0), bits(&pushed));
        assert_ne!(bits(&only_c1), bits(&pushed));
    }

    #[test]
    fn block_range_bounds_refusals() {
        // Typed refusals at arm time: start > end, and col_end beyond the
        // config's MLP width — never a clamped silent push.
        let cfg = hybrid_config();
        let weights = synth_hybrid_weights(&cfg, SEED);
        let mut scorer = ta::AccuracyScorer::new(&cfg, &weights, 64);
        assert!(scorer.arm_block_push(0, 5, 4, 0.0).is_err(), "inverted range armed");
        let mlp = cfg.mlp_hidden;
        assert!(
            scorer.arm_block_push(0, (mlp - 1) as u32, mlp as u32, 0.0).is_err(),
            "out-of-range block armed"
        );
        // The boundary value is legal: [mlp-1, mlp-1].
        scorer
            .arm_block_push(0, (mlp - 1) as u32, (mlp - 1) as u32, 1.0)
            .expect("boundary block refused");
        scorer.disarm_decode_push();
    }

    #[test]
    fn arm_refuses_without_feature_placeholder() {
        // Documented no-op: with the feature ON this arm never runs; the
        // refusal arm compiles only in the feature-OFF build (where the
        // whole mod is cfg'd out — kept for symmetry with the scorer API).
    }

    fn bits(xs: &[f64]) -> Vec<u64> {
        xs.iter().map(|x| x.to_bits()).collect()
    }
}

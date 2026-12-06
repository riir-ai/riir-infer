//! Issue 1301 T0 gates — the budgeted allocation-search lane's fixture
//! battery (synthetic, no model). Arms:
//!
//! - **mask determinism** — same candidate corpus → byte-identical
//!   artifacts ×2, and a shuffled corpus digest identical to the
//!   canonical one (the search is input-order free).
//! - **budget law** — the running net never exceeds the declared budget
//!   (drops only relax it).
//! - **identity arm** — an empty mask, and a mask whose only tier rows
//!   restate each tensor's current type, plan ZERO edits (the
//!   apply-path pre-condition; the forward-level ≡-base proof is the
//!   T2 leg against the real apply lanes).
//! - **anti-leak arms** — the corrupted-objective masks (flipped
//!   marginals, reversed-assignment marginals) are REFUSED by the
//!   acceptance gate fed the TRUE scores, while the true-objective mask
//!   is ACCEPTED. The fixture's disclosed construction: every
//!   negative-marginal row is byte-cheap (free or byte-freeing), every
//!   positive-marginal row is byte-expensive — so a misaimed search
//!   provably cannot afford the winners it skipped. Every seed and
//!   constant is pinned (the global-RNG law).
//! - **refusal battery** — magic/version/flags/base/truncation/tamper/
//!   trailing/duplicate/conflict/bad-tier/foreign-corpus/budget-drift.
//! - **kill/resume** — resume from a truncated ledger reproduces the
//!   unbroken run's artifact bytes + ledger digest (stateless oracle).
//!
//! Everything runs at the `deletion_mask` posture (the artifact family's
//! feature); no forward, no checkpoint.

#![cfg(feature = "deletion_mask")]

use std::collections::BTreeMap;

use riir_infer_core::adapter::mask_codec::SigningKey;
use riir_infer_core::adapter::mask_search::{
    AllocKind, AllocMask, AllocRow, Candidate, EpisodeOutcome, GateBars, GateRefusal,
    MaskSearchError, SearchLedger, TensorIndexEntry, accept_gate, corpus_digest, decode, plan,
    resume_greedy, search_greedy, search_surrogate,
};

const BASE: [u8; 32] = [0xA1u8; 32];
const BUDGET: u64 = 1000;
/// The fixture's disclosed measurement semantics: one marginal unit =
/// 30 pp of teacher-match uplift over the uniform control (synthetic —
/// the real lane measures the marginal at the census posture).
const MARGINAL_TO_MATCH: f64 = 0.30;
/// The uniform-at-matched-bytes control's fixture match.
const UNIFORM_MATCH: f64 = 0.85;

fn row(name: &str, kind: AllocKind, group: u32, payload: u32) -> AllocRow {
    AllocRow::new(name, kind, group, payload).expect("valid row")
}

/// The candidate corpus of the fixture: 10 rows over 4 tensors, mixed
/// cost signs (two drops free bytes), mixed marginal signs — the
/// negative marginals deliberately ride byte-cheap rows (disclosed
/// above). Deltas and marginals are synthetic constants; the
/// allocators consume pre-measured rows, this fixture measures nothing.
fn fixture_candidates() -> Vec<Candidate> {
    [
        ("w4", AllocKind::Tier, 0, 14u32, 900i64, 0.95f64),
        ("w1", AllocKind::Tier, 0, 12, 400, 0.50),
        ("w2", AllocKind::Tier, 0, 12, 250, 0.45),
        ("w3", AllocKind::Tier, 1, 8, 250, 0.40),
        ("w2", AllocKind::Switch, 3, 0, 0, 0.30),
        ("w1", AllocKind::Switch, 5, 0, 0, 0.20),
        ("w1", AllocKind::Drop, 2, 0, -150, -0.10),
        ("w2", AllocKind::Drop, 1, 0, -100, -0.30),
        ("w3", AllocKind::Switch, 7, 0, 0, -0.60),
        ("w4", AllocKind::Switch, 9, 0, 0, -0.80),
    ]
    .into_iter()
    .map(|(name, kind, group, payload, delta, marginal)| {
        Candidate::new(row(name, kind, group, payload), delta, marginal).expect("candidate")
    })
    .collect()
}

/// The TRUE-objective score of a mask over the fixture: the sum of the
/// accepted candidates' true marginals (the additive law the gate's
/// inputs are built from in T0).
fn true_score(mask: &AllocMask, cands: &[Candidate]) -> f64 {
    let mut by_target = std::collections::BTreeMap::new();
    for c in cands {
        by_target.insert(
            (c.row.tensor_name.as_str(), c.row.kind, c.row.group_index),
            c.marginal,
        );
    }
    mask.rows
        .iter()
        .map(|r| {
            by_target
                .get(&(r.tensor_name.as_str(), r.kind, r.group_index))
                .copied()
                .unwrap_or(0.0)
        })
        .sum()
}

fn match_of(score: f64) -> f64 {
    UNIFORM_MATCH + score * MARGINAL_TO_MATCH
}

#[test]
fn t01_mask_determinism_x2_and_input_order_free() {
    let cands = fixture_candidates();
    let (m1, l1) = search_greedy(BASE, BUDGET, &cands, |_| Ok(())).expect("search");
    let (m2, l2) = search_greedy(BASE, BUDGET, &cands, |_| Ok(())).expect("search");
    assert_eq!(
        m1.pack(None).unwrap(),
        m2.pack(None).unwrap(),
        "same corpus + budget → byte-identical artifact ×2"
    );
    assert_eq!(l1.ledger_digest(), l2.ledger_digest());

    let mut shuffled = fixture_candidates();
    shuffled.reverse();
    let (m3, l3) = search_greedy(BASE, BUDGET, &shuffled, |_| Ok(())).expect("search");
    assert_eq!(
        m1.pack(None).unwrap(),
        m3.pack(None).unwrap(),
        "shuffled input order cannot move the artifact"
    );
    assert_eq!(l1.ledger_digest(), l3.ledger_digest());
    assert_eq!(corpus_digest(&cands), corpus_digest(&shuffled));

    // The surrogate constructor is order-free too.
    let (s1, _) = search_surrogate(BASE, BUDGET, &cands).expect("search");
    let (s2, _) = search_surrogate(BASE, BUDGET, &shuffled).expect("search");
    assert_eq!(s1.pack(None).unwrap(), s2.pack(None).unwrap());
}

#[test]
fn t02_budget_never_exceeded() {
    for budget in [BUDGET, 400] {
        let cands = fixture_candidates();
        let (_, ledger) = search_greedy(BASE, budget, &cands, |_| Ok(())).expect("search");
        for ep in &ledger.episodes {
            assert!(
                ep.accepted_bytes_after <= budget as i64,
                "budget {budget}: episode {} ran to {}",
                ep.step,
                ep.accepted_bytes_after
            );
        }
        let (_, surrogate) = search_surrogate(BASE, budget, &cands).expect("search");
        for ep in &surrogate.episodes {
            assert!(ep.accepted_bytes_after <= budget as i64);
        }
    }
}

#[test]
fn t03_anti_leak_true_accepted_corrupted_refused() {
    let cands = fixture_candidates();

    // Arm A — TRUE objective: the greedy maximizes the true marginal.
    // Trace (budget 1000): w4t(+900, .95) → w2s/w1s (free) → the two
    // drops (byte-frees, enabler-gated) → w3s/w4s (free losers, taken
    // only while winners stay live) → w2t(+250) in round 2; w1t/w3t
    // never fit. Score +0.10 → +3.0 pp over the control → the gate
    // ACCEPTS (bar +2.0 pp).
    let (true_mask, _) = search_greedy(BASE, BUDGET, &cands, |_| Ok(())).expect("search");
    let true_sum = true_score(&true_mask, &cands);
    assert!(true_sum > 0.0, "true mask beats base: {true_sum}");
    accept_gate(
        match_of(true_sum),
        UNIFORM_MATCH,
        0.004,
        0.003,
        &GateBars::I1301_T1,
    )
    .expect("true mask clears the gate");

    // Arm B — FLIPPED marginals (the anti-truth oracle): the search
    // maximizes the NEGATED objective; the enabler rule stops it once
    // no positive flipped-marginal row remains live, so it lands a
    // loser-only set whose true score collapses below base.
    let flipped: Vec<Candidate> = cands
        .iter()
        .map(|c| Candidate::new(c.row.clone(), c.delta_bytes, -c.marginal).expect("candidate"))
        .collect();
    let (flipped_mask, _) = search_greedy(BASE, BUDGET, &flipped, |_| Ok(())).expect("search");
    assert!(
        !flipped_mask.is_identity(),
        "the flipped search must actually pick rows for the arm to bite"
    );
    assert_ne!(
        flipped_mask.pack(None).unwrap(),
        true_mask.pack(None).unwrap(),
        "the misaimed mask must differ from the true one"
    );
    let flipped_true = true_score(&flipped_mask, &cands);
    assert!(
        flipped_true <= 0.0,
        "flipped-objective mask must not beat base: {flipped_true}"
    );
    assert!(matches!(
        accept_gate(
            match_of(flipped_true),
            UNIFORM_MATCH,
            0.004,
            0.003,
            &GateBars::I1301_T1,
        ),
        Err(GateRefusal::BelowControl { .. })
    ));

    // Arm C — SHUFFLED objective: the reversed-assignment corruption
    // (each row carries the true marginal of its mirror row in the true
    // ranking — the disclosed construction). The misaimed search burns
    // its budget on cheap losers and never affords the top winner.
    let ranked: Vec<&Candidate> = {
        let mut v: Vec<&Candidate> = cands.iter().collect();
        v.sort_by(|a, b| {
            b.marginal
                .partial_cmp(&a.marginal)
                .expect("finite")
                .then_with(|| {
                    (&a.row.tensor_name, a.row.kind, a.row.group_index).cmp(&(
                        &b.row.tensor_name,
                        b.row.kind,
                        b.row.group_index,
                    ))
                })
        });
        v
    };
    let shuffled: Vec<Candidate> = cands
        .iter()
        .map(|c| {
            let rank = ranked
                .iter()
                .position(|r| r.row == c.row)
                .expect("fixture row ranks");
            let donor = &ranked[ranked.len() - 1 - rank];
            Candidate::new(c.row.clone(), c.delta_bytes, donor.marginal).expect("candidate")
        })
        .collect();
    let (shuffled_mask, _) = search_greedy(BASE, BUDGET, &shuffled, |_| Ok(())).expect("search");
    assert!(!shuffled_mask.is_identity());
    assert_ne!(
        shuffled_mask.pack(None).unwrap(),
        true_mask.pack(None).unwrap()
    );
    let shuffled_true = true_score(&shuffled_mask, &cands);
    assert!(
        shuffled_true <= 0.0,
        "shuffled-objective mask must not beat base: {shuffled_true}"
    );
    assert!(matches!(
        accept_gate(
            match_of(shuffled_true),
            UNIFORM_MATCH,
            0.004,
            0.003,
            &GateBars::I1301_T1,
        ),
        Err(GateRefusal::BelowControl { .. })
    ));
}

#[test]
fn t04_identity_arm_empty_mask_and_noop_tiers_plan_zero_edits() {
    let mut index = BTreeMap::new();
    index.insert(
        "w1".to_owned(),
        TensorIndexEntry {
            group_count: 8,
            row_count: 256,
            ggml_type: 8,
        },
    );
    index.insert(
        "w3".to_owned(),
        TensorIndexEntry {
            group_count: 8,
            row_count: 256,
            ggml_type: 12,
        },
    );

    let empty = AllocMask::new(BASE, BUDGET, vec![]).unwrap();
    assert!(empty.is_identity());
    let p = plan(&empty, &index).expect("plan");
    assert!(p.noop());

    // Noop tiers (restating each tensor's current GGML type) plan zero
    // edits — the packed-artifact form of the identity arm.
    let noop = AllocMask::new(
        BASE,
        BUDGET,
        vec![
            row("w1", AllocKind::Tier, 3, 8),
            row("w3", AllocKind::Tier, 7, 12),
        ],
    )
    .unwrap();
    let p = plan(&noop, &index).expect("plan");
    assert!(p.noop());
    assert_eq!(p.noop_rows, 2);

    // Empty-mask artifact round-trips as identity through decode too.
    let bytes = empty.pack(None).unwrap();
    let back = decode(&bytes, &BASE, None).expect("roundtrip");
    assert!(back.is_identity());
}

#[test]
fn t05_refusal_battery() {
    let mask = AllocMask::new(
        BASE,
        BUDGET,
        vec![
            row("w1", AllocKind::Tier, 0, 12),
            row("w3", AllocKind::Switch, 2, 0),
        ],
    )
    .unwrap();
    let bytes = mask.pack(None).unwrap();

    let mut magic = bytes.clone();
    magic[3] = b'Q';
    assert!(matches!(
        decode(&magic, &BASE, None),
        Err(MaskSearchError::BadMagic(_))
    ));

    let mut version = bytes.clone();
    version[8] = 2;
    assert!(matches!(
        decode(&version, &BASE, None),
        Err(MaskSearchError::UnknownVersion { found: 2, .. })
    ));

    let mut flags = bytes.clone();
    flags[12] = 7;
    assert!(matches!(
        decode(&flags, &BASE, None),
        Err(MaskSearchError::BadFlags(7))
    ));

    let other = [0x5Eu8; 32];
    assert!(matches!(
        decode(&bytes, &other, None),
        Err(MaskSearchError::BaseMismatch { .. })
    ));

    assert!(matches!(
        decode(&bytes[..20], &BASE, None),
        Err(MaskSearchError::TruncatedHeader)
    ));

    let mut tampered = bytes.clone();
    tampered[48] ^= 0x80; // inside the budget field — structurally inert,
    // so the refusal must come from the digest, not the row grammar
    assert!(matches!(
        decode(&tampered, &BASE, None),
        Err(MaskSearchError::PayloadTampered { .. })
    ));
    // A tampered ROW byte may refuse at the grammar first — either way
    // it refuses loud, never decodes.
    let mut tampered_row = bytes.clone();
    let row_at = tampered_row.len() - 32 - 4 - 1;
    tampered_row[row_at] ^= 0x80;
    assert!(matches!(
        decode(&tampered_row, &BASE, None),
        Err(MaskSearchError::PayloadTampered { .. } | MaskSearchError::BadPayload { .. })
    ));

    let mut trailing = bytes.clone();
    trailing.extend_from_slice(b"junk");
    assert!(matches!(
        decode(&trailing, &BASE, None),
        Err(MaskSearchError::TrailingBytes(4))
    ));

    // Format-level refusals at construction.
    assert!(matches!(
        AllocRow::new("blk.0.ffn_gate_inp.weight", AllocKind::Drop, 0, 0),
        Err(MaskSearchError::RouterTensorRefused(_))
    ));
    assert!(matches!(
        AllocMask::new(
            BASE,
            BUDGET,
            vec![
                row("w1", AllocKind::Drop, 1, 0),
                row("w1", AllocKind::Drop, 1, 0)
            ]
        ),
        Err(MaskSearchError::DuplicateRow { .. })
    ));
    assert!(matches!(
        AllocMask::new(
            BASE,
            BUDGET,
            vec![
                row("w1", AllocKind::Tier, 1, 12),
                row("w1", AllocKind::Drop, 1, 0)
            ]
        ),
        Err(MaskSearchError::ConflictingRows { .. })
    ));
    assert!(matches!(
        Candidate::new(row("w1", AllocKind::Drop, 0, 0), 0, f64::INFINITY),
        Err(MaskSearchError::NonFiniteMarginal { .. })
    ));
    let dup_target = vec![
        Candidate::new(row("w1", AllocKind::Drop, 0, 0), 1, 0.5).unwrap(),
        Candidate::new(row("w1", AllocKind::Drop, 0, 0), 2, 0.9).unwrap(),
    ];
    assert!(matches!(
        search_greedy(BASE, BUDGET, &dup_target, |_| Ok(())),
        Err(MaskSearchError::DuplicateTarget { .. })
    ));
}

#[test]
fn t06_kill_resume_bit_identity_and_foreign_corpus_refusal() {
    let cands = fixture_candidates();
    let (full, lfull) = search_greedy(BASE, BUDGET, &cands, |_| Ok(())).expect("search");
    assert_eq!(lfull.episodes.len(), 8, "fixture trace: 8 probe episodes");

    // Interrupt at the third episode boundary (a "kill" mid-run).
    let mut interrupted = SearchLedger {
        corpus_digest: lfull.corpus_digest,
        budget_bytes: BUDGET,
        episodes: lfull.episodes[..3].to_vec(),
        final_mask_digest: [0u8; 32],
    };
    let probe_calls = std::cell::Cell::new(0u32);
    let (resumed, lresumed) = resume_greedy(BASE, BUDGET, &cands, &interrupted, |_| {
        probe_calls.set(probe_calls.get() + 1);
        Ok(())
    })
    .expect("resume");
    // The continuation probes only the remaining candidates (accepted
    // prefix rows are never re-probed).
    assert_eq!(
        probe_calls.get(),
        (lfull.episodes.len() - interrupted.episodes.len()) as u32,
        "resume re-probes exactly the un-decided candidates"
    );
    assert_eq!(
        full.pack(None).unwrap(),
        resumed.pack(None).unwrap(),
        "resume reproduces the unbroken artifact"
    );
    assert_eq!(lfull.ledger_digest(), lresumed.ledger_digest());
    // And the resumed ledger IS the interrupted ledger's continuation —
    // the saved prefix rows appear verbatim.
    assert_eq!(
        &lresumed.episodes[..interrupted.episodes.len()],
        interrupted.episodes.as_slice()
    );
    interrupted.final_mask_digest = lresumed.final_mask_digest;
    assert_eq!(interrupted.final_mask_digest, lfull.final_mask_digest);

    // Foreign corpus / budget drift refuse loud.
    let short: Vec<Candidate> = cands[..4].to_vec();
    assert!(matches!(
        resume_greedy(BASE, BUDGET, &short, &lfull, |_| Ok(())),
        Err(MaskSearchError::ForeignCorpus { .. })
    ));
    assert!(matches!(
        resume_greedy(BASE, BUDGET / 2, &cands, &lfull, |_| Ok(())),
        Err(MaskSearchError::BudgetDrift { .. })
    ));
}

#[test]
fn t07_veto_ledger_records_every_probe_once() {
    let cands = fixture_candidates();
    let mut vetoes = 0u32;
    let (mask, ledger) = search_greedy(BASE, BUDGET, &cands, |_| {
        vetoes += 1;
        if vetoes > 2 {
            Err("retention floor".to_owned())
        } else {
            Ok(())
        }
    })
    .expect("search");
    // Trace: the two top picks pass, every later pick is vetoed (the
    // greedy never re-picks a blacklisted row); the infeasible winners
    // are skipped WITHOUT a probe, so the episode count is 7, not 10.
    assert_eq!(ledger.episodes.len(), 7);
    let vetoed = ledger
        .episodes
        .iter()
        .filter(|e| matches!(e.outcome, EpisodeOutcome::Vetoed(_)))
        .count();
    assert_eq!(vetoed, 5);
    assert_eq!(mask.rows.len(), 2);
    // Vetoed rows are recorded with the oracle's reason.
    assert!(
        ledger.episodes[2]
            .outcome
            .eq(&EpisodeOutcome::Vetoed("retention floor".to_owned()))
    );
}

#[test]
fn t08_signed_artifact_lifecycle() {
    const SEED: [u8; 32] = [0x13u8; 32];
    let key = SigningKey::from_bytes(&SEED);
    let cands = fixture_candidates();
    let (mask, _) = search_greedy(BASE, BUDGET, &cands, |_| Ok(())).expect("search");
    let signed = mask.pack(Some(&key)).unwrap();
    let vk = key.verifying_key();
    let decoded = decode(&signed, &BASE, Some(&vk)).expect("signed decode");
    assert_eq!(decoded, mask);
    // Signed artifact without a trusted key: accepted, carried
    // unverified (the RIMSK contract — trusting is opt-in).
    assert!(decode(&signed, &BASE, None).is_ok());
    // Unsigned + trusted key refuses.
    let unsigned = mask.pack(None).unwrap();
    assert!(matches!(
        decode(&unsigned, &BASE, Some(&vk)),
        Err(MaskSearchError::UnsignedArtifact)
    ));
}

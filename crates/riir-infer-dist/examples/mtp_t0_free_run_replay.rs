//! Plan 727 T0 — the zero-GPU wiring replay (the i1253 free-run triage).
//!
//! Leg B measured 0/256 free-run draft acceptance on the real Bonsai-2.5
//! `-mtp` twin (Bench 1278 leg B, 2026-11-28) beside 0.5139 teacher-forced
//! chain acceptance (leg A). Two worlds:
//! 1. a free-run VERIFY-path wiring defect (stale hidden hand-off after a
//!    rejected draft, KV/state cursor drift post-rollback, verify-side
//!    commit mismatch) — the TF harness never exercises rollback, so it
//!    would NOT see it;
//! 2. the drafter genuinely does not track the model's own free-run
//!    distribution at draft distance >= 1 (the Bench-924 lesson, measured
//!    on the vendor twin).
//!
//! THIS replay decides which world at ~zero GPU: run the model's own
//! free-run greedy trajectory (the ordinary-decode arm — the drafter never
//! touches that path), then score the drafter's chains TEACHER-FORCED
//! along that trajectory (leg A's exact scoring posture, ground truth =
//! the trajectory's own continuation). The free-run verify path is never
//! exercised, so the read isolates agreement-from-distribution:
//! - TF-along-free-run >= 0.4353 (the lane's bar (a)) -> WORLD 1: the
//!   drafter agrees with the model's own picks; leg B's 0/256 was wiring.
//! - TF-along-free-run ~ 0 AND Wilson 95% upper bound < 0.05 at n = 256
//!   -> WORLD 2: genuine gap.
//! - between -> MIXED (the wiring audit decides; Phase 1 stays un-armed).
//!
//! The TF walk here is the leg-A machinery verbatim (same seed hand-off,
//! same argmax rule, same chain scoring) with the chat roll replaced by
//! the free-run trajectory. Provenance caveats ride the output: box state
//! + build stamp. Fires no GPU (CPU reference posture).
//!
//! ```text
//! cargo run --release -p riir-infer-dist \
//!   --features mtp_draft_block,deltanet_ternary_inference,bonsai2_hadamard \
//!   --example mtp_t0_free_run_replay
//!   # env: MTP_GGUF, MTP_CHAT_TOKENS, T0_PROMPT (256), T0_GEN (256)
//! ```

use std::path::PathBuf;
use std::sync::Arc;

use riir_infer_core::deltanet::forward::{HybridCache, HybridForwardScratch, effective_rotary_dim};
use riir_infer_core::deltanet::rotation::rotate_inverse_inplace;
use riir_infer_core::deltanet::ternary_forward::forward_qwen_deltanet_ternary;
use riir_infer_core::gguf_loader::{
    GgufFile, load_mtp_draft_block, load_qwen_deltanet_ternary_from_gguf,
};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_dist::spec_mtp_block::{MtpDraftBlockDrafter, MtpDraftPreset};

const CHAIN_K: usize = 8;
/// KV position cap (the Issue-929 seam; prompt + gen + K << 8192).
const CACHE_CAP: usize = 8192;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// The arm-5 pairing's main-side argmax rule (NaN below every real,
/// equal reals LAST-wins) — inlined verbatim from the harness.
fn argmax_last_ties(row: &[f32]) -> usize {
    let key = |a: f32| if a.is_nan() { f32::NEG_INFINITY } else { a };
    let mut best = 0usize;
    for (i, &l) in row.iter().enumerate() {
        if key(l).total_cmp(&key(row[best])) != std::cmp::Ordering::Less {
            best = i;
        }
    }
    best
}

/// Wilson 95% score interval UPPER bound for k hits in n trials.
fn wilson_upper(k: usize, n: usize) -> f64 {
    let z = 1.959_963_984_540_054_f64; // z_{0.975}
    let nf = n as f64;
    let kf = k as f64;
    let p = kf / nf;
    let denom = 1.0 + z * z / nf;
    let center = p + z * z / (2.0 * nf);
    let half = z * (p * (1.0 - p) / nf + z * z / (4.0 * nf * nf)).sqrt();
    (center + half) / denom
}

fn main() {
    let prompt_len = env_usize("T0_PROMPT", 256);
    let gen_cap = env_usize("T0_GEN", 256);

    let twin = PathBuf::from(
        std::env::var("MTP_GGUF")
            .unwrap_or_else(|_| "../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf".into()),
    );
    let Some(twin) = twin.canonicalize().ok() else {
        eprintln!("SKIP: the 2.5 -mtp GGUF is not on this box (MTP_GGUF names it)");
        std::process::exit(2);
    };
    let tokens_path = PathBuf::from(
        std::env::var("MTP_CHAT_TOKENS")
            .unwrap_or_else(|_| "../riir-train/data/bonsai_mtp/tokens.chat.tokens".into()),
    );
    let Ok(tokens_bytes) = std::fs::read(&tokens_path) else {
        eprintln!(
            "SKIP: the chat token file is absent at {}",
            tokens_path.display()
        );
        std::process::exit(2);
    };
    assert!(
        tokens_bytes.as_chunks::<4>().1.is_empty(),
        "the chat token file is u32-LE"
    );
    let tokens: Vec<usize> = tokens_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b) as usize)
        .collect();
    let build = (
        env!("CARGO_PKG_VERSION"),
        // The caller pins the head: RIIR_INFER_HEAD=<short sha> cargo run ...
        // (a compile-time env read would bake stale provenance into a reused
        // target dir; the caller knows its checkout). Falls back honest.
        std::env::var("RIIR_INFER_HEAD").unwrap_or_else(|_| "unknown".into()),
    );
    eprintln!(
        "T0 replay: chat transcript {} tokens from {} | prompt {prompt_len} gen {gen_cap} | pkg {} head {}",
        tokens.len(),
        tokens_path.display(),
        build.0,
        build.1
    );

    let gguf = GgufFile::open(&twin).expect("open the real twin");
    let (config, weights) =
        load_qwen_deltanet_ternary_from_gguf(&gguf, "").expect("main stack loads");
    let weights = Arc::new(weights);
    let block = Arc::new(load_mtp_draft_block(&gguf, &config).expect("draft block admits"));
    let rotary_dim = effective_rotary_dim(&config);
    let rope = RopeFreqTable::new(config.rope_theta, rotary_dim);
    let n = config.n_embd;
    let v = config.vocab_size;
    let rot = weights
        .rotation
        .as_ref()
        .expect("the league twin is folded");
    let signs = rot.signs_for_width(n).map(|s| s.to_vec());
    let block_size = rot.block_size;

    let mut cache_cfg = config.clone();
    if cache_cfg.block_size > CACHE_CAP {
        cache_cfg.block_size = CACHE_CAP;
    }
    let mut cache =
        HybridCache::with_layer_types_bounded(&cache_cfg, &weights.layer_types, CACHE_CAP);
    let mut scratch = HybridForwardScratch::new(&config);
    let mut x = vec![0.0f32; v.max(n)];

    let preset = MtpDraftPreset::apple(CHAIN_K).expect("the K=8 chain preset");
    let mut drafter = MtpDraftBlockDrafter::new(block, weights.clone(), cache_cfg.clone(), preset)
        .expect("seat the draft block");
    let mut h_prev: Vec<f32> = vec![0.0; n];

    // -------- Phase 1: the model's own free-run trajectory ----------
    // The ordinary-decode arm (the harness's leg-B arm-1): greedy from the
    // chat prompt; the drafter is not seated into this walk's decisions.
    let prompt = prompt_len.min(tokens.len());
    cache.reset();
    let mut last = tokens[prompt - 1];
    for (pos, &tok) in tokens[..prompt].iter().enumerate() {
        forward_qwen_deltanet_ternary(
            &mut x,
            &weights,
            &mut cache,
            tok,
            pos,
            &config,
            &mut scratch,
            &rope,
        );
        if pos == prompt - 1 {
            last = argmax_last_ties(&x[..v]);
        }
    }
    let mut picks: Vec<usize> = Vec::with_capacity(gen_cap);
    for pos in prompt..prompt + gen_cap {
        forward_qwen_deltanet_ternary(
            &mut x,
            &weights,
            &mut cache,
            last,
            pos,
            &config,
            &mut scratch,
            &rope,
        );
        last = argmax_last_ties(&x[..v]);
        picks.push(last);
    }
    eprintln!(
        "phase 1: {} free-run picks recorded (first 8: {:?})",
        picks.len(),
        &picks[..8.min(picks.len())]
    );

    // -------- Phase 2: the TF walk over the model's own path --------
    // The leg-A machinery verbatim over [prompt tokens ++ picks]: at each
    // position the chain is seeded from (h_prev primal, the token AT pos)
    // and scored against the walk's own argmaxes (greedy[p] predicts slot
    // p+1 — here the slots ARE the trajectory's continuation).
    let traj_len = prompt + picks.len();
    cache.reset();
    drafter.reset();
    let mut have_h_prev = false;
    let mut greedy = vec![0usize; traj_len];
    let mut chains: Vec<Vec<(u32, f32)>> = vec![Vec::new(); traj_len];
    for (pos, &tok) in tokens[..prompt].iter().enumerate() {
        forward_qwen_deltanet_ternary(
            &mut x,
            &weights,
            &mut cache,
            tok,
            pos,
            &config,
            &mut scratch,
            &rope,
        );
        greedy[pos] = argmax_last_ties(&x[..v]);
        if have_h_prev {
            drafter.seed(&h_prev, tok as u32, pos).expect("seed (TF)");
            chains[pos] = drafter.draft_chain();
        }
        h_prev.copy_from_slice(&scratch.hidden_copy[..n]);
        if let Some(s) = &signs {
            rotate_inverse_inplace(&mut h_prev[..n], Some(s), block_size);
        }
        have_h_prev = true;
    }
    for (i, &tok) in picks.iter().enumerate() {
        let pos = prompt + i;
        forward_qwen_deltanet_ternary(
            &mut x,
            &weights,
            &mut cache,
            tok,
            pos,
            &config,
            &mut scratch,
            &rope,
        );
        greedy[pos] = argmax_last_ties(&x[..v]);
        drafter
            .seed(&h_prev, tok as u32, pos)
            .expect("seed (TF free-run)");
        chains[pos] = drafter.draft_chain();
        h_prev.copy_from_slice(&scratch.hidden_copy[..n]);
        if let Some(s) = &signs {
            rotate_inverse_inplace(&mut h_prev[..n], Some(s), block_size);
        }
    }

    // -------- Phase 3: the leg-A scoring + the cut point -------------
    let mut slot_agree = [0usize; CHAIN_K];
    let mut slot_total = [0usize; CHAIN_K];
    let mut cond_agree = [0usize; CHAIN_K];
    let mut cond_total = [0usize; CHAIN_K];
    let mut sum_m_apple = 0u64;
    let mut full_chain_positions = 0usize;
    let mut sampled_positions = 0usize;
    for (pos, chain) in chains.iter().enumerate().take(traj_len).skip(1) {
        if chain.is_empty() {
            continue;
        }
        sampled_positions += 1;
        let ag: Vec<Option<bool>> = chain
            .iter()
            .enumerate()
            .map(|(j, (tok_c, _))| (pos + j < traj_len).then(|| *tok_c as usize == greedy[pos + j]))
            .collect();
        if let Some(a0) = ag.first().and_then(|a| *a) {
            slot_total[0] += 1;
            if a0 {
                slot_agree[0] += 1;
            }
        }
        let mut prefix_ok = true;
        for j in 1..chain.len() {
            match ag.get(j).and_then(|a| *a) {
                Some(hit) => {
                    slot_total[j] += 1;
                    if hit {
                        slot_agree[j] += 1;
                    }
                    if prefix_ok {
                        cond_total[j] += 1;
                        if hit {
                            cond_agree[j] += 1;
                        }
                    }
                    if !hit {
                        prefix_ok = false;
                    }
                }
                None => prefix_ok = false,
            }
        }
        // Full-chain m: every drafted slot scoreable in-trajectory.
        if pos + CHAIN_K - 1 < traj_len {
            // the Apple posture keeps the whole chain
            let mut m = 0u64;
            for j in 1..chain.len() {
                match ag.get(j).and_then(|a| *a) {
                    Some(true) => m += 1,
                    Some(false) => break,
                    None => unreachable!("in-window guarded above"),
                }
            }
            sum_m_apple += m;
            full_chain_positions += 1;
        }
    }

    // The T0 read (the registration-faithful set): the lane's bar (a) was
    // leg A's slot-0 (echo) read (Bench 1278: 0.5404 >= 0.4353), so the
    // cut point compares the slot-0-class read per segment; slot-1 rides
    // beside it as the draft-distance-1 read (the leg-B comparable).
    let (mut fr_s0_hit, mut fr_s0_total) = (0usize, 0usize);
    let (mut fr1_hit, mut fr1_total) = (0usize, 0usize);
    let (mut fr_hit, mut fr_total) = (0usize, 0usize);
    for (pos, chain) in chains.iter().enumerate().take(traj_len).skip(prompt) {
        if chain.is_empty() {
            continue;
        }
        let ag: Vec<Option<bool>> = chain
            .iter()
            .enumerate()
            .map(|(j, (tok_c, _))| (pos + j < traj_len).then(|| *tok_c as usize == greedy[pos + j]))
            .collect();
        if let Some(Some(hit)) = ag.first() {
            fr_s0_total += 1;
            if *hit {
                fr_s0_hit += 1;
            }
        }
        if let Some(Some(hit)) = ag.get(1) {
            fr1_total += 1;
            if *hit {
                fr1_hit += 1;
            }
        }
        for j in 1..chain.len() {
            if let Some(Some(hit)) = ag.get(j) {
                fr_total += 1;
                if *hit {
                    fr_hit += 1;
                }
            }
        }
    }

    println!("=== T0 replay — TF chains along the model's own free-run path ===");
    println!(
        "sampled TF positions {} (prompt {} + picks {}) | full-chain positions {}",
        sampled_positions,
        prompt,
        picks.len(),
        full_chain_positions
    );
    println!(
        "slot 0 (echo read): {}/{} = {:.4}",
        slot_agree[0],
        slot_total[0],
        slot_agree[0] as f64 / slot_total[0].max(1) as f64
    );
    for j in 1..CHAIN_K {
        if slot_total[j] > 0 {
            println!(
                "slot {j}: agree {}/{} = {:.4} | conditional {}/{} = {:.4}",
                slot_agree[j],
                slot_total[j],
                slot_agree[j] as f64 / slot_total[j].max(1) as f64,
                cond_agree[j],
                cond_total[j],
                cond_agree[j] as f64 / cond_total[j].max(1) as f64
            );
        }
    }
    let mean_m = sum_m_apple as f64 / full_chain_positions.max(1) as f64;
    println!(
        "E[m] apple8 sample-mean {mean_m:.3} over {full_chain_positions} full-chain positions"
    );
    let rate0 = fr_s0_hit as f64 / fr_s0_total.max(1) as f64;
    let ub0 = wilson_upper(fr_s0_hit, fr_s0_total);
    let rate1 = fr1_hit as f64 / fr1_total.max(1) as f64;
    let ub1 = wilson_upper(fr1_hit, fr1_total);
    println!(
        "FREE-RUN segment slot-0 (the bar-(a)-class read): {fr_s0_hit}/{fr_s0_total} = {rate0:.4} (Wilson95 UB {ub0:.4})"
    );
    println!(
        "FREE-RUN segment slot-1 (draft distance 1, the leg-B comparable): {fr1_hit}/{fr1_total} = {rate1:.4} (Wilson95 UB {ub1:.4}) | \
         all drafted slots: {fr_hit}/{fr_total} = {:.4}",
        fr_hit as f64 / fr_total.max(1) as f64
    );

    // The pre-registered cut point (plan 727 T0.2, round-2 verdict), on
    // the bar-(a)-class read (slot-0) with slot-1 disclosed beside it:
    // >= 0.4353 -> world 1; below AND statistically at zero (Wilson 95%
    // UB < 0.05 at the pre-registered n) -> world 2; between -> mixed.
    let read = rate0;
    let ub_read = ub0;
    let n_read = fr_s0_total;
    if read >= 0.4353 {
        println!(
            "T0 VERDICT: WORLD 1 (wiring defect) — TF-along-free-run slot-0 {rate0:.4} >= 0.4353"
        );
    } else if ub_read < 0.05 {
        println!(
            "T0 VERDICT: WORLD 2 (genuine gap) — slot-0 {fr_s0_hit}/{n_read}, Wilson95 UB {ub_read:.4} < 0.05"
        );
    } else {
        println!(
            "T0 VERDICT: MIXED — slot-0 {fr_s0_hit}/{n_read} = {rate0:.4}, UB {ub_read:.4}; \
             the wiring audit decides, Phase 1 stays un-armed"
        );
    }
    println!(
        "PROVENANCE: CPU reference posture; quote bench_preflight or the uptime load class beside any timing; pkg {} riir-infer head {}",
        build.0, build.1
    );

    // The repetition census — the distance-2-6 agreement shape needs its
    // mechanism named before the record lands: does the model's own path
    // repeat tokens (the picks' self-repetition at lags 1-7), and does
    // the CHAIN repeat one token across steps (a chain of [t,t,t,...]
    // turns distance-j agreement into P(the model emits t at lag j))?
    let mut pick_lag_hit = [0usize; 8];
    for lag in 1..8 {
        for i in lag..picks.len() {
            if picks[i] == picks[i - lag] {
                pick_lag_hit[lag] += 1;
            }
        }
    }
    let mut chain_uniform = 0usize;
    let mut chain_total = 0usize;
    let mut first_slot_marginal = 0usize;
    for chain in chains.iter().take(traj_len).skip(prompt) {
        if chain.len() < 2 {
            continue;
        }
        chain_total += 1;
        if chain[1..].iter().all(|(t, _)| *t == chain[1].0) {
            chain_uniform += 1;
        }
        if chain[1].0 == 248046 {
            first_slot_marginal += 1; // the newline token — the marginal-candidate check
        }
    }
    println!(
        "REPETITION CENSUS — picks self-repetition: {}",
        (1..8)
            .map(|lag| format!(
                "lag{lag} {}/{} = {:.3}",
                pick_lag_hit[lag],
                picks.len().saturating_sub(lag),
                pick_lag_hit[lag] as f64 / picks.len().saturating_sub(lag).max(1) as f64
            ))
            .collect::<Vec<_>>()
            .join(" | ")
    );
    println!(
        "REPETITION CENSUS — chains uniform after the echo: {chain_uniform}/{chain_total} = {:.3} | chain slot-1 emits the newline token: {first_slot_marginal}/{chain_total}",
        chain_uniform as f64 / chain_total.max(1) as f64
    );
}

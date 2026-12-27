//! Issue 1356 T3/T4 on the packed ternary body: the shipped sweeps run over a
//! 4-layer fixture (full attention at 1 and 3), plain and Hadamard-folded.

use riir_infer_core::deltanet::rotation::TernaryRotationConfig;
use riir_infer_core::deltanet::shift_census_fixture::{
    fill_ternary_weights, fixture_config_ternary,
};
use riir_infer_core::deltanet::ternary_weights::QwenDeltaNetTernaryWeights;
use riir_infer_core::kv_read_census::{ReadCensusBody, run_depth_sweep, run_lesion_sweep};
use riir_infer_core::kv_read_engine::CpuCensusEngine;
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::types::Config;

const N: usize = 24;
const CAL: usize = 16;

fn fixture(
    folded: bool,
) -> (
    Config,
    QwenDeltaNetTernaryWeights,
    RopeFreqTable,
    Vec<usize>,
) {
    let config = fixture_config_ternary();
    let mut weights = QwenDeltaNetTernaryWeights::zeros(&config);
    fill_ternary_weights(&mut weights, 0x1356);
    if folded {
        let signs = |w: usize| {
            (0..w)
                .map(|i| if (i * 7 + i / 5) % 3 == 0 { -1i8 } else { 1 })
                .collect::<Vec<_>>()
        };
        weights.rotation = Some(TernaryRotationConfig {
            block_size: 128,
            signs: vec![(128, signs(128)), (256, signs(256))],
            gdn_v_grouped: false,
            gdn_v_heads: 2,
            gdn_k_groups: 2,
            inverse_embedding: true,
        });
    }
    let rope = RopeFreqTable::new(
        config.rope_theta,
        riir_infer_core::deltanet::forward::effective_rotary_dim(&config),
    );
    let tokens = (0..N + 1 + CAL)
        .map(|i| (i * 37 + 11) % config.vocab_size)
        .collect();
    (config, weights, rope, tokens)
}

#[test]
fn depth_sweep_engages_and_its_self_map_is_bit_exact() {
    for folded in [false, true] {
        let (config, weights, rope, tokens) = fixture(folded);
        let r = run_depth_sweep(
            &mut CpuCensusEngine {
                body: ReadCensusBody::Ternary(&weights),
                config: &config,
                rope_freq: &rope,
            },
            &tokens,
            N,
            &[1],
        )
        .unwrap();
        assert_eq!(r.fa_slots, [1, 3]);
        assert!(r.selfmap_exact, "self-map moved the NLLs (folded={folded})");
        assert!(r.null_exact && r.engagement_ok && r.determinism_ok);
        // One arm reads an earlier level, the other a later one.
        for arm in [&r.pairs[0].first, &r.pairs[0].last] {
            assert_eq!(arm.events, N as u64);
            assert_ne!(
                arm.overall_mean_dnll, 0.0,
                "a redirected read changed nothing"
            );
        }
    }
}

#[test]
fn lesion_sweep_engages_and_reads_back_the_null_rows() {
    for folded in [false, true] {
        let (config, weights, rope, tokens) = fixture(folded);
        let r = run_lesion_sweep(
            &mut CpuCensusEngine {
                body: ReadCensusBody::Ternary(&weights),
                config: &config,
                rope_freq: &rope,
            },
            &tokens,
            N,
            N + 1,
            CAL,
        )
        .unwrap();
        assert!(r.null_exact && r.engagement_ok && r.readback_ok && r.determinism_ok);
        assert_eq!(r.arms.len(), 4);
        for arm in &r.arms {
            assert_eq!(arm.events, N as u64);
            assert_ne!(arm.overall_mean_dnll, 0.0, "a lesion changed nothing");
        }
    }
}

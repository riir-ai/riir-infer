guards: noop_max_kl=0.000e0 (ok), liveness_median=2.0234 nats (bar ≥ 0.5: live), near_ceiling_median=9.9376e-3 (bar ≤ 1e-3: FIRES), tau_eff=0.0500
base mean p(y*) = 0.3223; evals = 2624
| k | S median ΔKL [fact, rel, open] | S′ p5 [..] (support) | S′ median [..] | R1 | sep | R1 pass | R2 residue S | S′ p5 / med | R2 |
|---|---|---|---|---|---|---|---|---|---|
| 510 | 1.4788 / 0.7486 / 0.8835 | 2.0163 / 1.3901 / 1.7167 (2) | 2.3311 / 1.6669 / 2.0175 | - | yes | no | 0.9380 | 0.8062 / 0.9828 | NotSeparated |
| 1020 | 0.9823 / 0.6940 / 0.6673 | 1.9812 / 1.3706 / 1.6724 (2) | 2.2578 / 1.6268 / 1.9837 | - | yes | no | 0.9052 | 0.7684 / 0.9975 | NotSeparated |
| 2040 | 0.7207 / 0.6120 / 0.6381 | 1.6930 / 1.2202 / 1.5032 (2) | 2.1930 / 1.5664 / 1.8882 | - | yes | no | 0.1864 | 0.8145 / 1.0070 | SeparatesAboveChance |
| 4080 | 0.5840 / 0.5314 / 0.6289 | 1.6692 / 1.1461 / 1.4853 (2) | 2.1780 / 1.4876 / 1.8355 | - | yes | no | 0.0891 | 0.5919 / 0.9952 | SeparatesAboveChance |
| 8160 | 0.3779 / 0.3313 / 0.5385 | 1.4619 / 0.8982 / 1.3467 (2) | 2.0592 / 1.2889 / 1.6829 | - | yes | no | 0.1263 | 0.5608 / 0.9109 | SeparatesAboveChance |
| 16320 | 0.2787 / 0.2719 / 0.3666 | 1.0704 / 0.7563 / 1.1401 (2) | 1.6487 / 1.0003 / 1.4363 | - | yes | no | 0.1315 | 0.5061 / 0.7604 | SeparatesAboveChance |
| 32640 | 0.1573 / 0.1667 / 0.2178 | 0.7330 / 0.4940 / 0.6876 (2) | 1.1407 / 0.7263 / 1.0317 | - | yes | no | 0.2418 | 0.1176 / 0.3731 | NotSeparated |
R3 fake k=510: S median 1.5884/1.3577/1.2609 vs S′ p5 1.7718/1.3863/1.7019 (support 2) → FABRICATES (instrument separates on a fake label)
R3 fake k=2040: S median 1.2928/0.8864/0.8679 vs S′ p5 1.8101/1.3230/1.6418 (support 2) → FABRICATES (instrument separates on a fake label)
VERDICT: MechanismCarries { k: 510 }

model: /Users/katopz/git/riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf
weights_digest: bebb4377f09614e89ca7057dfd1e8ecd1cd0073c608a61d8402d04047b5af8b7
base_table: /Users/katopz/i1241-state/base_state_full/neuron_census.canonical
masks=8 draws=32 threads=16 evals=2624 wall=281.8s
artifact blake3: 3f5db510fa4b3211d819064c8e67ba281a8d5932fbce1cd30c60f3e8a3b56b60

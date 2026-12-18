//! Run in release on an isolated AArch64 rig with THREADS=1 after preflight.
//! Each call starts a fresh stream. Cold includes pack construction and drop.
use riir_infer_bytepatch::{cpd::Cpd, megabyte::Mega, rng::Rng};
use std::{hint::black_box, time::Instant};

#[derive(Copy, Clone)]
enum Arm {
    Plain,
    Cold,
    Warm,
}

fn measure(name: &str, steps: usize, run: impl Fn(Arm) -> Vec<u8>) {
    let reference = run(Arm::Plain);
    assert_eq!(reference.len(), steps * 3);
    assert_eq!(run(Arm::Cold), reference);
    assert_eq!(run(Arm::Warm), reference);
    let arms = [Arm::Plain, Arm::Cold, Arm::Warm];
    let mut samples = [[0.; 3]; 21];
    for (i, pair) in samples.iter_mut().enumerate() {
        for j in 0..3 {
            let idx = (i + j) % 3;
            let start = Instant::now();
            for _ in 0..32 / steps {
                black_box(black_box(&run)(black_box(arms[idx])));
            }
            pair[idx] = start.elapsed().as_nanos() as f64;
            assert!(pair[idx] > 0.);
        }
    }
    for (idx, label) in [(1, "cold"), (2, "warm")] {
        let mut ratios = samples.map(|pair| pair[idx] / pair[0]);
        ratios.sort_by(f64::total_cmp);
        println!(
            "{name} steps={steps} {label}/plain={:.6} wins={}/21",
            ratios[10],
            ratios.iter().filter(|&&r| r < 1.).count()
        );
    }
}

fn main() {
    if cfg!(debug_assertions) {
        panic!("release only");
    }
    if !cfg!(target_arch = "aarch64") {
        panic!("NT16 only");
    }
    assert_eq!(riir_infer_bytepatch::threads(), 1);
    let mut rng = Rng::new(1334);
    let c = Cpd::new(Default::default(), &mut rng);
    let g = Mega::new(Default::default(), &mut rng);
    let cp = c.packed_steps(usize::MAX).unwrap();
    let gp = g.packed_steps(usize::MAX).unwrap();
    let hidden = rng.normal_vec(32 * c.cfg.d_model, 1.);
    assert_eq!(c.cfg.d_model, g.cfg.d_model);
    for steps in [1, 32] {
        let rows = || hidden.chunks_exact(c.cfg.d_model).take(steps);
        measure("cpd", steps, |arm| {
            let cold;
            let pack = match arm {
                Arm::Plain => None,
                Arm::Warm => Some(&cp),
                Arm::Cold => {
                    cold = c.packed_steps(cp.resident_bytes()).unwrap();
                    Some(&cold)
                }
            };
            let mut cache = c.new_cache();
            let mut r = Rng::new(4);
            let mut bytes = Vec::with_capacity(steps * c.cfg.patch_size);
            for h in rows() {
                let prev = [bytes.last().copied().unwrap_or(b'a')];
                let (patch, logits) = match pack {
                    None => c.step_generate(&mut cache, h, &prev, 0., 0, &mut r, Some(false), None),
                    Some(p) => {
                        p.step_generate(&mut cache, h, &prev, 0., 0, &mut r, Some(false), None)
                    }
                };
                black_box(logits);
                bytes.extend(patch);
            }
            bytes
        });
        measure("mega", steps, |arm| {
            let cold;
            let pack = match arm {
                Arm::Plain => None,
                Arm::Warm => Some(&gp),
                Arm::Cold => {
                    cold = g.packed_steps(gp.resident_bytes()).unwrap();
                    Some(&cold)
                }
            };
            let mut state = vec![0.; g.cfg.k * g.cfg.d_l];
            let mut bytes = Vec::with_capacity(steps * g.cfg.k);
            for h in rows() {
                let (patch, logits) = match pack {
                    None => g.greedy_patch(h, &mut state),
                    Some(p) => p.greedy_patch(h, &mut state),
                };
                black_box(logits);
                bytes.extend(patch);
            }
            bytes
        });
    }
}

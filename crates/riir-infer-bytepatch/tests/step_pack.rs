//! One test owns the process-wide allocation counters.
use riir_infer_bytepatch::{cpd::Cpd, megabyte::Mega, rng::Rng};
include!("common/pack_census.rs");

fn exact(a: &[f32], b: &[f32]) {
    assert!(!a.is_empty() && a.iter().all(|x| x.is_finite()));
    assert!(
        a.iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits()))
    );
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    census_reset();
    let out = f();
    (
        out,
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    )
}
fn check_cost(name: &str, plain: (usize, usize), packed: (usize, usize), payload: usize) {
    println!("{name} plain={plain:?} packed={packed:?}");
    if cfg!(target_arch = "aarch64") {
        assert!(packed.0 < plain.0);
        assert!(plain.1 >= packed.1 + payload);
    }
}

#[test]
fn session_contract() {
    let mut r = Rng::new(1334);
    let c = Cpd::new(Default::default(), &mut r);
    let g = Mega::new(Default::default(), &mut r);
    let steps = 16;
    let mut hidden = r.normal_vec((steps + 1) * c.cfg.d_model, 1.);
    let full = c
        .forward(
            &hidden,
            1,
            steps + 1,
            &vec![0; (steps + 1) * c.cfg.patch_size],
        )
        .logits;
    let (err, allocs, _) = measure(|| c.packed_steps(0).err().unwrap());
    assert_eq!(allocs, 0);
    assert_eq!(c.packed_steps(err - 1).err(), Some(err));
    let (cp, _, allocated) = measure(|| c.packed_steps(err).unwrap());
    assert_eq!(allocated + size_of_val(&cp), err);
    assert_eq!(cp.resident_bytes(), err);
    let cost = g.packed_steps(0).err().unwrap();
    assert_eq!(g.packed_steps(cost - 1).err(), Some(cost));
    let (gp, _, allocated) = measure(|| g.packed_steps(cost).unwrap());
    assert_eq!(allocated + size_of_val(&gp), cost);
    assert_eq!(gp.resident_bytes(), cost);
    println!("resident CPD={err} Mega={cost}");
    if cfg!(target_arch = "aarch64") {
        assert_eq!(
            err,
            527360 + 16 * size_of::<riir_infer_bytepatch::gemm::PackedNt16>() + size_of_val(&cp)
        );
        assert_eq!(
            cost,
            387456 + 52 * size_of::<riir_infer_bytepatch::gemm::PackedNt16>() + size_of_val(&gp)
        );
    }
    exact(
        &full,
        &c.forward(
            &hidden,
            1,
            steps + 1,
            &vec![0; (steps + 1) * c.cfg.patch_size],
        )
        .logits,
    );
    let (mut x, mut y) = (c.new_cache(), c.new_cache());
    let (mut a, mut b) = (Rng::new(7), Rng::new(7));
    let mut last = *b"a";
    let mut seq = Vec::new();
    for h in hidden.chunks_exact(c.cfg.d_model).take(steps) {
        let ((u, l), n, m) =
            measure(|| c.step_generate(&mut x, h, &last, 0., 0, &mut a, Some(true), None));
        let ((v, r), i, j) =
            measure(|| cp.step_generate(&mut y, h, &last, 0., 0, &mut b, Some(true), None));
        if seq.is_empty() {
            check_cost("cpd", (n, m), (i, j), 527360);
        }
        assert_eq!(u, v);
        exact(&l, &r);
        last[0] = *u.last().unwrap();
        seq.extend(u);
    }
    assert!(seq.len() > c.cfg.window);
    assert_eq!(x.utf8_states, y.utf8_states);
    assert_eq!(x.pos, y.pos);
    for (l, r) in x.layers.iter().zip(&y.layers) {
        exact(&l.k, &r.k);
        exact(&l.v, &r.v);
    }
    hidden = r.normal_vec((steps + 1) * g.cfg.d_model, 1.);
    let mut prev = vec![0.; g.cfg.k * g.cfg.d_l];
    let mut packed = prev.clone();
    let mut target = vec![0; g.cfg.k];
    let mut scores = Vec::new();
    for h in hidden.chunks_exact(g.cfg.d_model).take(steps) {
        let ((u, l), n, m) = measure(|| g.greedy_patch(h, &mut prev));
        let ((v, r), i, j) = measure(|| gp.greedy_patch(h, &mut packed));
        if scores.is_empty() {
            check_cost("mega", (n, m), (i, j), 387456);
        }
        assert_eq!(u, v);
        exact(&l, &r);
        exact(&prev, &packed);
        scores.extend(l);
        target.extend(u);
    }
    let reference = g.forward_cached(&hidden, 1, steps + 1, &target);
    exact(&scores, &reference.logits);
    exact(&packed, &reference.cache.steps.last().unwrap().x_norm);
    shared_sessions(&cp, &gp);
}

// Run after the allocation checks so worker allocations cannot contaminate
// their process-wide counters. Each worker has independent decode state.
fn shared_sessions(
    cp: &riir_infer_bytepatch::decode_pack::PackedSteps<'_, Cpd>,
    gp: &riir_infer_bytepatch::decode_pack::PackedSteps<'_, Mega>,
) {
    let (c, g) = (cp.model(), gp.model());
    std::thread::scope(|s| {
        for seed in [73, 81] {
            s.spawn(move || {
                let mut rng = Rng::new(seed);
                let mut x = c.new_cache();
                let mut y = c.new_cache();
                let mut prev = vec![0.; g.cfg.k * g.cfg.d_l];
                let mut other = prev.clone();
                let mut last = [seed as u8];
                for _ in 0..3 {
                    let h = rng.normal_vec(c.cfg.d_model, 1.);
                    let (a, l) =
                        c.step_generate(&mut x, &h, &last, 0., 0, &mut rng, Some(false), None);
                    let (b, r) =
                        cp.step_generate(&mut y, &h, &last, 0., 0, &mut rng, Some(false), None);
                    assert_eq!(a, b);
                    exact(&l, &r);
                    last[0] = *a.last().unwrap();
                    let (a, l) = g.greedy_patch(&h, &mut prev);
                    let (b, r) = gp.greedy_patch(&h, &mut other);
                    assert_eq!(a, b);
                    exact(&l, &r);
                }
            });
        }
    });
}

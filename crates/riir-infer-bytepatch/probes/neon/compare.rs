//! Run build.sh first for parity. Run compare --time only after quiet preflight.
use std::{hint::black_box, time::Instant};

type Run<'a, const C: usize> = Box<dyn FnMut() -> [Vec<f32>; C] + 'a>;
const NAMES: [&str; 5] = ["4x16", "2x2", "positions", "4x4", "2x2-wide"];
const ROUNDS: usize = 40;

fn median(mut values: [f64; ROUNDS]) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[ROUNDS / 2 - 1] + values[ROUNDS / 2]) * 0.5
}

fn check<const C: usize>(label: &str, mut runs: [Run<'_, C>; 5], count: usize, reps: usize) {
    let expected: Vec<_> = runs[0]().into_iter().flatten().collect();
    assert_eq!(expected.len(), count);
    assert!(expected.iter().all(|v| v.is_finite()) && expected.iter().any(|&v| v != 0.0));
    for (i, run) in runs.iter_mut().enumerate().skip(1) {
        let out: Vec<_> = run().into_iter().flatten().collect();
        assert_eq!(out.len(), count);
        for (j, (a, b)) in expected.iter().zip(out).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label} {} output {j}", NAMES[i]);
        }
    }
    println!("{label} parity {count} floats");
    if reps == 0 {
        return;
    }
    // Balanced Williams design: each arm in every slot with every predecessor.
    let mut times = [[0.; ROUNDS]; 5];
    for round in 0..ROUNDS + 10 {
        let mut order = [0, 1, 4, 2, 3].map(|i| (i + round) % 5);
        if round % 10 >= 5 {
            order.reverse();
        }
        for i in order {
            let start = Instant::now();
            for _ in 0..reps {
                black_box(black_box(&mut runs[i])());
            }
            let ns = start.elapsed().as_nanos();
            assert!(ns > 0);
            if round >= 10 {
                times[i][round - 10] = ns as f64 / reps as f64;
            }
        }
    }
    for (i, row) in times.iter().enumerate() {
        let ratios = std::array::from_fn(|j| row[j] / times[0][j]);
        println!(
            "{label} {} median_ns={:.0} paired_ratio={:.4} wins={}/{ROUNDS}",
            NAMES[i],
            median(*row),
            median(ratios),
            ratios.iter().filter(|&&x| x < 1.).count()
        );
        if std::env::var_os("RAW").is_some() {
            println!("{row:?}");
        }
    }
}

fn data(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = base::Rng::new(seed);
    (0..len)
        .map(|_| rng.next_u64() as i64 as f32 / i64::MAX as f32)
        .collect()
}

fn packed(m: usize, k: usize, n: usize, reps: usize) {
    let a = data(m * k, 11);
    let w = data(n * k, 31);
    macro_rules! run {
        ($arm:ident) => {{
            let pack = $arm::gemm::PackedNt16::pack(&w, k, n);
            let (a, w) = (&a, &w);
            Box::new(move || {
                let mut c = vec![0.; m * n];
                $arm::gemm::gemm_nt_packed(
                    black_box(a),
                    black_box(w),
                    black_box(&pack),
                    m,
                    k,
                    n,
                    &mut c,
                    1,
                );
                [c]
            })
        }};
    }
    check(
        &format!("packed {m}x{k}x{n}"),
        [
            run!(base),
            run!(two),
            run!(positions),
            run!(four),
            run!(wide),
        ],
        m * n,
        reps,
    );
}

fn rgb(m: usize, threads: usize, reps: usize) {
    let x = data(m * 64, 17);
    let red: Vec<_> = (0..m).map(|i| (i * 73) as u8).collect();
    let green: Vec<_> = red.iter().rev().copied().collect();
    macro_rules! run {
        ($arm:ident) => {{
            let l = $arm::Layout::pixel($arm::Kind::Rgb, 0, 96, 48, false);
            assert_eq!(l.h, 64);
            let p = $arm::layout::init_params(&l, &mut $arm::Rng::new(9));
            let tabs = $arm::chained_head::ChainedTables::build(&l, &p);
            let (x, r, g) = (&x, &red, &green);
            Box::new(move || {
                $arm::chained_head::fused_chained_head(
                    &l,
                    &p,
                    &tabs,
                    black_box(x),
                    r,
                    g,
                    m,
                    threads,
                )
            })
        }};
    }
    check(
        &format!("rgb {m} t{threads}"),
        [
            run!(base),
            run!(two),
            run!(positions),
            run!(four),
            run!(wide),
        ],
        m * 768,
        reps,
    );
}

fn main() {
    let time = std::env::args().nth(1).as_deref() == Some("--time");
    for shape in [
        (1, 64, 768),
        (4, 1, 16),
        (7, 63, 21),
        (11, 97, 47),
        (64, 128, 256),
    ] {
        packed(shape.0, shape.1, shape.2, 0);
    }
    rgb(13, 1, 0);
    for (m, reps) in [(4, 300), (48, 36), (192, 10)] {
        packed(m, 64, 768, if time { reps } else { 0 });
    }
    // Plan 644's scoring pin and the two edges of its mid-band.
    for m in [32, 64, 128] {
        for th in [1, 4] {
            rgb(m, th, if time { 8 } else { 0 });
        }
    }
    for th in [1, 3] {
        rgb(192, th, if time { 6 } else { 0 });
    }
}

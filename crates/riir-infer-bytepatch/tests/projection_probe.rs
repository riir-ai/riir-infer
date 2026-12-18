use riir_infer_bytepatch::{
    Kind, Layout, Rng,
    chained_head::{ChainedTables, fused_chained_head, single_pass_head},
    layout::init_params,
    pixel::{forward, token_logits_at},
};
use std::{hint::black_box, time::Instant};

fn bits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "logit {i}");
    }
}

#[test]
fn token_all_logits() {
    for (t, v, th) in [(48, 256, 1), (7, 259, 2), (67, 256, 3)] {
        let l = Layout::pixel(Kind::Token, v, 96, t, false);
        let p = init_params(&l, &mut Rng::new(7));
        let ids: Vec<_> = (0..t).map(|i| ((i * 137) % v) as u32).collect();
        let full = forward(&l, &p, &[], &ids, 1, t, th);
        for pos in [0, 3, t / 3, t / 3 + 1, t / 2, t - 2, t - 1] {
            bits(
                &full.lg1[pos * v..(pos + 1) * v],
                &token_logits_at(&l, &p, &ids, pos, th),
            );
        }
    }
}

#[test]
fn borrowed_record_views() {
    fn check<const N: usize>(raw: &[u8]) {
        let (blocks, tail) = raw.as_chunks::<N>();
        assert_eq!(blocks.as_flattened().as_ptr(), raw.as_ptr());
        assert!(blocks.as_flattened().iter().chain(tail).eq(raw));
    }
    let bytes: Vec<u8> = (0..=255).chain([0, 0]).collect();
    for n in 0..=bytes.len() {
        let record = &bytes[bytes.len() - n..];
        check::<3>(record);
        check::<4>(record);
        check::<16>(record);
    }
}

fn rgb_case(timed: bool) {
    let m = 192;
    let l = Layout::pixel(Kind::Rgb, 0, 96, 48, false);
    let mut rng = Rng::new(9);
    let p = init_params(&l, &mut rng);
    let tabs = ChainedTables::build(&l, &p);
    let x: Vec<_> = (0..m * l.h)
        .map(|_| rng.next_u64() as i64 as f32 / i64::MAX as f32)
        .collect();
    let r: Vec<_> = (0..m).map(|i| (i * 73) as u8).collect();
    let g: Vec<_> = r.iter().rev().copied().collect();
    for th in [1, 3] {
        let old = || fused_chained_head(&l, &p, &tabs, &x, &r, &g, m, th);
        let new = || single_pass_head(&l, &p, &tabs, &x, &r, &g, m, th);
        for (a, b) in old().iter().zip(new()) {
            bits(a, &b);
        }
        if timed {
            paired(&format!("rgb th={th}"), old, new);
        }
    }
}

#[test]
fn rgb_order() {
    rgb_case(false);
}

fn paired<A, B>(label: &str, a: impl Fn() -> A, b: impl Fn() -> B) {
    fn sample<T>(f: &impl Fn() -> T) -> u128 {
        let start = Instant::now();
        for _ in 0..32 {
            black_box(black_box(f)());
        }
        let ns = start.elapsed().as_nanos();
        assert!(ns > 0);
        ns
    }
    let mut ratios = Vec::with_capacity(26);
    for i in 0..26 {
        let (x, y) = if i % 2 == 0 {
            (sample(&a), sample(&b))
        } else {
            let y = sample(&b);
            (sample(&a), y)
        };
        if i >= 2 {
            ratios.push(y as f64 / x as f64);
        }
    }
    ratios.sort_by(f64::total_cmp);
    println!(
        "{label} candidate/base median={} wins={}/24 ratios={ratios:?}",
        (ratios[11] + ratios[12]) / 2.,
        ratios.iter().filter(|&&x| x < 1.).count()
    );
}

#[test]
#[ignore = "exclusive release measurement"]
fn paired_release() {
    assert!(!std::hint::black_box(cfg!(debug_assertions)));
    let l = Layout::pixel(Kind::Token, 256, 96, 48, false);
    let p = init_params(&l, &mut Rng::new(7));
    let ids: Vec<_> = (0..48).collect();
    paired(
        "token 48",
        || forward(&l, &p, &[], &ids, 1, 48, 1),
        || token_logits_at(&l, &p, &ids, 23, 1),
    );
    rgb_case(true);
}

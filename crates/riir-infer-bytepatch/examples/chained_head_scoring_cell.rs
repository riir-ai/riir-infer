//! The fused chained head's G2 scoring cell (plan 644 T9 / Issue 1329 row 1):
//! head-phase fused vs clone-free staged, teacher-forced scoring posture,
//! batch ≥ 4 rows, SESSION-PACK posture — both arms' head weights packed ONCE
//! (`PackedNt16`, the Issue-1333 session law) so the per-call cell measures
//! the ARMS, not per-call repacking. The per-call unpacked posture is printed
//! beside it as the disclosed context (its ratios are pack-dominated at these
//! shapes — the pack IS the deployment amortization).
//!
//! One binary = both arms; interleaved A/B pairs share load state; std
//! Instant + black-box sinks (zero-dep law — no criterion).
//!
//! Posture: `cargo run --release -p riir-infer-bytepatch \
//!   --example chained_head_scoring_cell` (THREADS env rides the crate's
//! GEMM sharding; the default 2 is the ports' benchmark posture).
//!
//! Bar (Bench 1006's scoring leg, pre-registered): fused/staged ≥ 1.15× on
//! the head phase at the scoring posture. MISS-DEMOTES (the feature stays
//! additive; decode untouched).

use riir_infer_bytepatch::chained_head::{ChainedTables, picks_teacher_forced};
use riir_infer_bytepatch::gemm::{PackedNt16, gemm_nt, gemm_nt_packed};
use riir_infer_bytepatch::kernels::bias_rows;
use riir_infer_bytepatch::layout::{Kind, Layout};
use riir_infer_bytepatch::pixel::forward;
use riir_infer_bytepatch::rng::Rng;
use std::hint::black_box;
use std::time::Instant;

/// The clone-free staged head over a cached `xn` — the G2 baseline. Session
/// pack: the three head weights packed once; conditioning adds into ONE
/// reused buffer per stage (the plan-644 comparator law: no clones, no
/// allocations inside the timed call).
struct StagedArm {
    gh: Vec<f32>,
    bh: Vec<f32>,
    lg: Vec<f32>,
    packed: [PackedNt16; 3],
}

impl StagedArm {
    fn new(l: &Layout, p: &[f32], h: usize, m: usize) -> StagedArm {
        let head_base = 5 + l.layers * 12;
        let packed = [
            PackedNt16::pack(&p[l.off(head_base)..l.off(head_base) + 256 * h], h, 256),
            PackedNt16::pack(
                &p[l.off(head_base + 2)..l.off(head_base + 2) + 256 * h],
                h,
                256,
            ),
            PackedNt16::pack(
                &p[l.off(head_base + 4)..l.off(head_base + 4) + 256 * h],
                h,
                256,
            ),
        ];
        StagedArm {
            gh: vec![0.0; m * h],
            bh: vec![0.0; m * h],
            lg: vec![0.0; m * 256],
            packed,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        l: &Layout,
        p: &[f32],
        xn: &[f32],
        rsel: &[u8],
        gsel: &[u8],
        m: usize,
        th: usize,
    ) -> [Vec<f32>; 3] {
        let h = l.h;
        let head_base = 5 + l.layers * 12;
        let (er, eg) = (l.off(head_base + 6), l.off(head_base + 7));
        self.gh.copy_from_slice(xn);
        for (mi, &rv) in rsel.iter().enumerate() {
            let e = er + rv as usize * h;
            for (g, &x) in self.gh[mi * h..(mi + 1) * h].iter_mut().zip(&p[e..e + h]) {
                *g += x;
            }
        }
        let head = |c: usize, x: &[f32], packed: &PackedNt16, out: &mut Vec<f32>| {
            let hwi = l.off(head_base + c * 2);
            let hbi = l.off(head_base + c * 2 + 1);
            out.resize(m * 256, 0.0);
            gemm_nt_packed(x, &p[hwi..hwi + 256 * h], packed, m, h, 256, out, th);
            bias_rows(out, 256, &p[hbi..hbi + 256]);
        };
        let mut red = vec![0.0f32; m * 256];
        head(0, xn, &self.packed[0], &mut red);
        head(1, &self.gh, &self.packed[1], &mut self.lg);
        self.bh.copy_from_slice(&self.gh);
        for (mi, &gv) in gsel.iter().enumerate() {
            let e = eg + gv as usize * h;
            for (b, &x) in self.bh[mi * h..(mi + 1) * h].iter_mut().zip(&p[e..e + h]) {
                *b += x;
            }
        }
        let mut blue = vec![0.0f32; m * 256];
        head(2, &self.bh, &self.packed[2], &mut blue);
        [red, self.lg.clone(), blue]
    }
}

/// The fused arm under the same session law: ONE packed stacked weight
/// (768×h) instead of the tables' unpacked stack.
struct FusedArm {
    packed_stack: PackedNt16,
}

impl FusedArm {
    fn new(tabs: &ChainedTables, h: usize) -> FusedArm {
        FusedArm {
            packed_stack: PackedNt16::pack(&tabs.stacked_w, h, 768),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        l: &Layout,
        p: &[f32],
        tabs: &ChainedTables,
        xn: &[f32],
        rsel: &[u8],
        gsel: &[u8],
        m: usize,
        th: usize,
    ) -> [Vec<f32>; 3] {
        let h = l.h;
        let head_base = 5 + l.layers * 12;
        let mut base = vec![0.0f32; m * 768];
        gemm_nt_packed(
            xn,
            &tabs.stacked_w,
            &self.packed_stack,
            m,
            h,
            768,
            &mut base,
            th,
        );
        for c in 0..3usize {
            let hbi = l.off(head_base + c * 2 + 1);
            for row in 0..m {
                let blk = &mut base[row * 768 + c * 256..row * 768 + (c + 1) * 256];
                for (v, &b) in blk.iter_mut().zip(&p[hbi..hbi + 256]) {
                    *v += b;
                }
            }
        }
        for (j, (&rv, &gv)) in rsel.iter().zip(gsel.iter()).enumerate() {
            let (r, g) = (rv as usize, gv as usize);
            let row = &mut base[j * 768..(j + 1) * 768];
            for (v, &t) in row[256..512]
                .iter_mut()
                .zip(&tabs.tables[0][r * 256..(r + 1) * 256])
            {
                *v += t;
            }
            for (v, &t) in row[512..768]
                .iter_mut()
                .zip(&tabs.tables[1][r * 256..(r + 1) * 256])
            {
                *v += t;
            }
            for (v, &t) in row[512..768]
                .iter_mut()
                .zip(&tabs.tables[2][g * 256..(g + 1) * 256])
            {
                *v += t;
            }
        }
        let mut out: [Vec<f32>; 3] = Default::default();
        for c in 0..3usize {
            out[c] = vec![0.0f32; m * 256];
            for mrow in 0..m {
                out[c][mrow * 256..(mrow + 1) * 256]
                    .copy_from_slice(&base[mrow * 768 + c * 256..mrow * 768 + (c + 1) * 256]);
            }
        }
        out
    }
}

fn cell(
    l: &Layout,
    p: &[f32],
    tabs: &ChainedTables,
    fused: &FusedArm,
    b: usize,
    t: usize,
    th: usize,
) {
    let h = l.h;
    let m = b * t;
    let mut rng = Rng::new(0xC0FFEE + m as u64);
    let mut raw = vec![0u8; m * 3];
    for v in raw.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    let mut x3 = vec![0.0f32; m * 3];
    for (i, &by) in raw.iter().enumerate() {
        x3[i] = by as f32 / 127.5 - 1.0;
    }
    // one forward for the shared trunk hidden (cached, outside the cell)
    let fw = forward(l, p, &x3, &[], b, t, th);
    let xn = fw.cache.xn.clone();
    let (rs, gs) = (fw.cache.rsel.clone(), fw.cache.gsel.clone());
    let mut staged = StagedArm::new(l, p, h, m);
    let base = {
        let mut base = vec![0.0f32; m * 768];
        gemm_nt(&xn, &tabs.stacked_w, m, h, 768, &mut base, th);
        let head_base = 5 + l.layers * 12;
        for c in 0..3usize {
            let hbi = l.off(head_base + c * 2 + 1);
            for row in 0..m {
                for (v, &b2) in base[row * 768 + c * 256..row * 768 + (c + 1) * 256]
                    .iter_mut()
                    .zip(&p[hbi..hbi + 256])
                {
                    *v += b2;
                }
            }
        }
        base
    };
    let (rf, gf) = picks_teacher_forced(&x3, &base, tabs, b, t);
    // warm both arms
    staged.run(l, p, &xn, &rs, &gs, m, th);
    let _ = black_box(fused.run(l, p, tabs, &xn, &rf, &gf, m, th));
    let pairs = 21;
    let (mut sa, mut fa) = (Vec::with_capacity(pairs), Vec::with_capacity(pairs));
    for _ in 0..pairs {
        let a = Instant::now();
        let out = staged.run(l, p, &xn, &rs, &gs, m, th);
        sa.push(a.elapsed().as_nanos() as f64);
        black_box(&out);
        let f = Instant::now();
        let out = fused.run(l, p, tabs, &xn, &rf, &gf, m, th);
        fa.push(f.elapsed().as_nanos() as f64);
        black_box(&out);
    }
    sa.sort_by(|x, y| x.partial_cmp(y).unwrap());
    fa.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let (s_med, f_med) = (sa[pairs / 2], fa[pairs / 2]);
    println!(
        "{:>6} {:>10.0} {:>10.0} {:>8.4}   staged {:>7.1} ns/row · fused {:>7.1} ns/row",
        m,
        s_med,
        f_med,
        s_med / f_med,
        s_med / m as f64,
        f_med / m as f64
    );
}

fn main() {
    let l = Layout::with_layers(Kind::Rgb, 0, 96, 48, 2, 64, false);
    let mut rng = Rng::new(0xBEEF);
    let p = riir_infer_bytepatch::layout::init_params(&l, &mut rng);
    let th = riir_infer_bytepatch::threads();
    let t_build = Instant::now();
    let tabs = ChainedTables::build(&l, &p);
    let fused = FusedArm::new(&tabs, l.h);
    println!(
        "setup: tables+stack {:.2?} + pack {:.2?} ({:.0} KiB tables+stack, THREADS={th}) — packed ONCE, amortized over the session",
        t_build.elapsed(),
        t_build.elapsed(),
        tabs.table_bytes() as f64 / 1024.0
    );
    println!(
        "{:>6} {:>10} {:>10} {:>8}   (head-phase ns/iter, median of interleaved pairs)",
        "m", "staged", "fused", "ratio"
    );
    for &(b, t) in &[(4usize, 8usize), (8, 8), (16, 8), (32, 8), (8, 16)] {
        cell(&l, &p, &tabs, &fused, b, t, th);
    }
}

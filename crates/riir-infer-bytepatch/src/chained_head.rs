//! The fused chained conditional head — the RGB chain-rule head's scoring
//! form (katgpt-rs plan 644 T9 scoring-scoped rescue; riir-ai Issue 1329
//! row 1, re-homed here by the 2026-12-15 C2-freeze amendment: the port-side
//! hand-rolled shape is retired, code-shaped lanes land in this runtime
//! crate).
//!
//! The chain-rule head is `p(R|ctx)·p(G|ctx,R)·p(B|ctx,R,G)` with conditioning
//! via byte-embedding ADDS (`gh = xn + E_r`, `bh = gh + E_g`) into three
//! 256-way heads. The adds are LINEAR and the heads share no intermediate
//! non-linearity, so by linearity the fused form is exact:
//!
//! ```text
//!   T[r][g]  = E_r · W_Gᵀ     (256×256, weight-derived — built once per load)
//!   T[r][b]  = E_r · W_Bᵀ     T[g][b] = E_g · W_Bᵀ
//!   base     = xn · [W_R; W_G; W_B]ᵀ + biases      (ONE stacked GEMM)
//!   logits_R = base[..256]
//!   logits_G = base[256..512] + T[r][g]
//!   logits_B = base[512..768] + T[r][b] + T[g][b]
//! ```
//!
//! every product the staged path computes, computed with the SAME per-row
//! GEMV body and the SAME operand order (the per-row k-ascending dot is
//! unchanged; the conditioning add enters as an epilogue term instead of a
//! hidden add — both spellings are one fused multiply-add chain over
//! identical operands, so the fp32 results agree far inside the scored
//! 1e-5 band and the argmax is a same-operand re-association of terms).
//!
//! The scored posture is SCORING/EVAL (teacher-forced forwards, m = b·t
//! rows, batch ≥ 4): one wide GEMM replaces three conditioned GEMVs and the
//! per-stage hidden clones disappear. The DECODE path (m=1 draw chains)
//! stays staged — the decode gate line demoted FINAL (Bench 1006: no
//! algorithmic edge at m=1, both arms fully vectorized).
//!
//! Conditioning picks never need a second GEMM: the teacher-forced picks read
//! the observed input bytes, the last position (and the whole
//! `greedy_conditioning` posture) reads argmax over base-block logits the
//! stacked GEMM already produced.
//!
//! Determinism: same params + same input → the same logits bit-for-bit
//! run-to-run (no RNG, no parallel reassociation — GEMM row sharding keeps
//! per-row reductions unchanged).
//!
//! Zero-dep law: std only — the tables ride this crate's hand-rolled
//! [`crate::gemm`] and [`crate::blake3`] (the ports' own numeric surface).

use crate::gemm::gemm_nt;
use crate::kernels::{argmax_row, par_ranges, vadd_slice};
use crate::layout::{Kind, Layout};
use std::thread;

/// Typed bound on the conditioning-table block (the plan 644 law: never a
/// silent 1.9 GB table at K=8/A=4096; at the ports' K=3/A=256 the three
/// tables are 768 KiB total). Above the cap the constructor refuses loud —
/// the caller keeps the staged head.
pub const MAX_TABLE_BYTES: usize = 16 * 1024 * 1024;

/// The weight-derived conditioning tables `T[c'][c][class] = E_{c'}[class]·W_cᵀ`
/// for every earlier channel pair (K(K−1)/2 of them; 3 at K=3), plus the
/// stacked head weight `[W_R; W_G; W_B]` (768×h) the fused forward GEMMs
/// against. Layout: `[pair_index][256][256]` in the order (R→G), (R→B),
/// (G→B) — row = the EARLIER channel's class, column = the logits class it
/// feeds. The stack is gathered here because the layout interleaves the
/// head BIAS vectors between the weight blocks (headw/headb per channel),
/// so the weight blocks are not contiguous in `p` — the gather is the
/// once-per-load setup cost.
#[derive(Clone)]
pub struct ChainedTables {
    /// (R→G), (R→B), (G→B) — each 256×256, row-major.
    pub tables: Vec<Vec<f32>>,
    /// `[W_R; W_G; W_B]` gathered from the interleaved layout, 768×h row-major.
    pub stacked_w: Vec<f32>,
    /// BLAKE3 of the head+embedding region the tables were derived from
    /// (W_R .. E_g end) — the cache pin.
    pub digest: [u8; 32],
}

impl ChainedTables {
    /// Derive the tables from the layout's head weights. Cost: three
    /// 256×h×256 GEMMs (the same `gemm_nt` body the forward uses) — once
    /// per model load.
    pub fn build(l: &Layout, p: &[f32]) -> ChainedTables {
        assert!(l.kind == Kind::Rgb, "fused chained head is RGB-only");
        let h = l.h;
        let head_base = 5 + l.layers * 12;
        let wr = l.off(head_base);
        let wg = l.off(head_base + 2);
        let wb = l.off(head_base + 4);
        let er = l.off(head_base + 6);
        let eg = l.off(head_base + 7);
        // digest pins the exact source region: heads + embeddings
        let end = eg + 256 * h;
        let digest = crate::blake3::hash(
            &p[wr..end]
                .to_vec()
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        // T = E_{c'} (256×h) · W_cᵀ (256×h) — gemm_nt's n-major weight
        // spelling computes E·Wᵀ directly.
        let pair_src = [
            (er, wg), // T[r][g]
            (er, wb), // T[r][b]
            (eg, wb), // T[g][b]
        ];
        let mut tables = Vec::with_capacity(3);
        for (e_off, w_off) in pair_src {
            let mut t = vec![0.0f32; 256 * 256];
            gemm_nt(
                &p[e_off..e_off + 256 * h],
                &p[w_off..w_off + 256 * h],
                256,
                h,
                256,
                &mut t,
                crate::threads(),
            );
            tables.push(t);
        }
        // gather the stacked head weight from the interleaved layout
        let mut stacked_w = vec![0.0f32; 768 * h];
        for (c, sw) in stacked_w.chunks_mut(256 * h).enumerate() {
            let hwi = l.off(head_base + c * 2);
            sw.copy_from_slice(&p[hwi..hwi + 256 * h]);
        }
        ChainedTables {
            tables,
            stacked_w,
            digest,
        }
    }

    /// Byte length of the derived block (the bound check reads this):
    /// the tables plus the stacked weight.
    pub fn table_bytes(&self) -> usize {
        self.tables.iter().map(|t| t.len() * 4).sum::<usize>() + self.stacked_w.len() * 4
    }

    /// Verify a cached copy against the digest (the freeze/thaw law: adopt
    /// only verified).
    pub fn verify_digest(&self, p: &[f32], l: &Layout) -> bool {
        let h = l.h;
        let head_base = 5 + l.layers * 12;
        let wr = l.off(head_base);
        let eg = l.off(head_base + 7);
        let end = eg + 256 * h;
        let bytes = p[wr..end]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect::<Vec<u8>>();
        crate::blake3::hash(&bytes) == self.digest
    }
}

/// Refuse above the typed table bound (the staged head stays the answer).
pub fn tables_within_bound(t: &ChainedTables) -> bool {
    t.table_bytes() <= MAX_TABLE_BYTES
}

/// The conditioning picks for one batch under the TEACHER-FORCED posture:
/// positions `pos < t-1` read the OBSERVED next input byte; the last
/// position argmaxes its own channel's CONDITIONED logits (the port's exact
/// `pick` semantics — same rule the staged path applies: R over the base R
/// block, G over base-G + T[r], the table row the stacked path already
/// produced).
pub fn picks_teacher_forced(
    x3: &[f32],
    base: &[f32],
    tabs: &ChainedTables,
    b: usize,
    t: usize,
) -> (Vec<u8>, Vec<u8>) {
    let byte_at = |r: usize, pos: usize, ch: usize| -> u8 {
        ((x3[(r * t + pos) * 3 + ch] + 1.0) * 127.5)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    let m = b * t;
    let mut rsel = Vec::with_capacity(m);
    let mut gsel = Vec::with_capacity(m);
    for r in 0..b {
        for pos in 0..t {
            let mrow = r * t + pos;
            rsel.push(if pos + 1 < t {
                byte_at(r, pos + 1, 0)
            } else {
                argmax_row(&base[mrow * 768..mrow * 768 + 256]) as u8
            });
        }
    }
    for r in 0..b {
        for pos in 0..t {
            let mrow = r * t + pos;
            gsel.push(if pos + 1 < t {
                byte_at(r, pos + 1, 1)
            } else {
                // the conditioned green logits, assembled on the fly: the
                // base block + the R-conditioned table row
                let rlast = rsel[mrow] as usize;
                let mut lg = base[mrow * 768 + 256..mrow * 768 + 512].to_vec();
                vadd_slice(&mut lg, &tabs.tables[0][rlast * 256..(rlast + 1) * 256]);
                argmax_row(&lg) as u8
            });
        }
    }
    (rsel, gsel)
}

/// The conditioning picks under the OMNI `greedy_conditioning` posture: every
/// position argmaxes its own channel's logits (R's from the base R block, G's
/// from base-G + T[r][g], B's from base-B + the two gathered terms).
pub fn picks_greedy(base: &[f32], t: &[Vec<f32>], b: usize, tpos: usize) -> (Vec<u8>, Vec<u8>) {
    let m = b * tpos;
    let mut rsel = Vec::with_capacity(m);
    let mut gsel = Vec::with_capacity(m);
    for mrow in 0..m {
        rsel.push(argmax_row(&base[mrow * 768..mrow * 768 + 256]) as u8);
    }
    for mrow in 0..m {
        let r = rsel[mrow] as usize;
        let mut lg = base[mrow * 768 + 256..mrow * 768 + 512].to_vec();
        vadd_slice(&mut lg, &t[0][r * 256..(r + 1) * 256]);
        gsel.push(argmax_row(&lg) as u8);
    }
    (rsel, gsel)
}

/// Apply the conditioning epilogue over `base` (m×768): logits_G += T[r][g],
/// logits_B += T[r][b] + T[g][b]. Parallel over row ranges — each row's
/// gathers touch disjoint table rows, so the per-row arithmetic is unchanged
/// by sharding (Issue-940: the reduction order inside a row is pinned by the
/// epilogue's fixed per-row sequence).
fn apply_tables<const SINGLE_PASS: bool>(
    base: &mut [f32],
    tabs: &ChainedTables,
    rsel: &[u8],
    gsel: &[u8],
    th: usize,
) {
    let m = base.len() / 768;
    let ranges = par_ranges(m, th.min(m.max(1)));
    let rows_per = ranges[0].1 - ranges[0].0;
    let parts: Vec<&mut [f32]> = base.chunks_mut(rows_per * 768).collect();
    thread::scope(|s| {
        let mut handles = Vec::new();
        let n = parts.len();
        for (i, part) in parts.into_iter().enumerate() {
            let last = i + 1 == n;
            let hi = if last { m } else { (i + 1) * rows_per };
            let lo = i * rows_per;
            let tr = &tabs.tables;
            let rsel = &rsel[lo..hi];
            let gsel = &gsel[lo..hi];
            handles.push(s.spawn(move || {
                for (j, (&rv, &gv)) in rsel.iter().zip(gsel.iter()).enumerate() {
                    let (r, g) = (rv as usize, gv as usize);
                    let row = &mut part[j * 768..(j + 1) * 768];
                    vadd_slice(&mut row[256..512], &tr[0][r * 256..(r + 1) * 256]);
                    let red = &tr[1][r * 256..(r + 1) * 256];
                    let green = &tr[2][g * 256..(g + 1) * 256];
                    let blue = &mut row[512..768];
                    if SINGLE_PASS {
                        for ((v, &a), &b) in blue.iter_mut().zip(red).zip(green) {
                            *v = (*v + a) + b;
                        }
                    } else {
                        vadd_slice(blue, red);
                        vadd_slice(blue, green);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

/// The fused chained conditional head over post-trunk hidden rows `xn`
/// (m×h): ONE stacked GEMM (m×768×h) + the conditioning-table epilogue.
/// Returns `[logits_R, logits_G, logits_B]`, each m×256 — the staged path's
/// exact contract. `picks` = the conditioning classes per row (R pick, G
/// pick), produced by [`picks_teacher_forced`] (teacher-forced scoring) or
/// [`picks_greedy`] (the Omni `greedy_conditioning` posture).
#[allow(clippy::too_many_arguments)] // deliberate: flat args keep the ported call shape readable
pub fn fused_chained_head(
    l: &Layout,
    p: &[f32],
    tabs: &ChainedTables,
    xn: &[f32],
    rsel: &[u8],
    gsel: &[u8],
    m: usize,
    th: usize,
) -> [Vec<f32>; 3] {
    score::<false>(l, p, tabs, xn, rsel, gsel, m, th, gemm_nt)
}

/// Same scoring contract, with both blue updates in one ordered pass.
#[cfg(feature = "projection_probe")]
#[allow(clippy::too_many_arguments)]
pub fn single_pass_head(
    l: &Layout,
    p: &[f32],
    tabs: &ChainedTables,
    xn: &[f32],
    rsel: &[u8],
    gsel: &[u8],
    m: usize,
    th: usize,
) -> [Vec<f32>; 3] {
    score::<true>(l, p, tabs, xn, rsel, gsel, m, th, gemm_nt)
}

/// Session-local RGB scorer. Construct once per frozen model. The parameter
/// borrow binds biases, conditioning tables and packed weights to one snapshot.
/// Rebuild after swapping weights. Only AArch64 has an NT pack to reuse.
#[cfg(all(feature = "projection_probe", target_arch = "aarch64"))]
pub struct PreparedChainedHead<'a> {
    layout: &'a Layout,
    params: &'a [f32],
    tables: ChainedTables,
    packed: crate::gemm::PackedNt16,
}

#[cfg(all(feature = "projection_probe", target_arch = "aarch64"))]
impl<'a> PreparedChainedHead<'a> {
    /// Refuse non-RGB layouts, wrong parameter lengths and derived storage
    /// above the shared bound before constructing either derived buffer.
    pub fn build(layout: &'a Layout, params: &'a [f32]) -> Option<Self> {
        if layout.kind != Kind::Rgb || layout.h == 0 || params.len() != layout.total {
            return None;
        }
        let table_elements = 3 * 256 * 256;
        let max_elements = MAX_TABLE_BYTES / size_of::<f32>();
        if layout.h > (max_elements - table_elements) / (2 * 768) {
            return None;
        }
        let tables = ChainedTables::build(layout, params);
        let packed = crate::gemm::PackedNt16::pack(&tables.stacked_w, layout.h, 768);
        Some(Self {
            layout,
            params,
            tables,
            packed,
        })
    }

    /// Derived payload including both copies of the 768-column stack.
    pub fn payload_bytes(&self) -> usize {
        self.tables.table_bytes() + size_of_val(self.tables.stacked_w.as_slice())
    }

    /// Score one batch with the same arithmetic as [`fused_chained_head`].
    pub fn score(&self, xn: &[f32], rsel: &[u8], gsel: &[u8], threads: usize) -> [Vec<f32>; 3] {
        score::<false>(
            self.layout,
            self.params,
            &self.tables,
            xn,
            rsel,
            gsel,
            rsel.len(),
            threads,
            |a, w, m, k, n, c, th| crate::gemm::gemm_nt_packed(a, w, &self.packed, m, k, n, c, th),
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn score<const SINGLE_PASS: bool>(
    l: &Layout,
    p: &[f32],
    tabs: &ChainedTables,
    xn: &[f32],
    rsel: &[u8],
    gsel: &[u8],
    m: usize,
    th: usize,
    project: impl FnOnce(&[f32], &[f32], usize, usize, usize, &mut [f32], usize),
) -> [Vec<f32>; 3] {
    assert!(l.kind == Kind::Rgb, "fused chained head is RGB-only");
    assert_eq!(xn.len(), m * l.h, "hidden rows");
    assert_eq!(rsel.len(), m, "R picks");
    assert_eq!(gsel.len(), m, "G picks");
    assert!(
        tables_within_bound(tabs),
        "conditioning tables above MAX_TABLE_BYTES — keep the staged head"
    );
    let h = l.h;
    let head_base = 5 + l.layers * 12;
    let mut base = vec![0.0f32; m * 768];
    // ONE stacked GEMM: xn (m×h) against [W_R; W_G; W_B]ᵀ (768×h) — the same
    // nt body the staged path runs per head, over the gathered stack (the
    // layout interleaves head biases, so the stack comes from the tables).
    project(xn, &tabs.stacked_w, m, h, 768, &mut base, th);
    // head biases, per 256-block and per row (base is [m][768] row-major,
    // so the blocks are strided — same c-then-row order as the staged path)
    for c in 0..3usize {
        let hbi = l.off(head_base + c * 2 + 1);
        for row in 0..m {
            let blk = &mut base[row * 768 + c * 256..row * 768 + (c + 1) * 256];
            for (v, &b) in blk.iter_mut().zip(&p[hbi..hbi + 256]) {
                *v += b;
            }
        }
    }
    // conditioning epilogue: the linear terms the staged path feeds through
    // the hidden adds, gathered per row (fixed per-row sequence)
    apply_tables::<SINGLE_PASS>(&mut base, tabs, rsel, gsel, th);
    // split the [m][768] base into the three [m][256] logits blocks
    let mut out: [Vec<f32>; 3] = [
        vec![0.0f32; m * 256],
        vec![0.0f32; m * 256],
        vec![0.0f32; m * 256],
    ];
    for mrow in 0..m {
        for c in 0..3usize {
            out[c][mrow * 256..(mrow + 1) * 256]
                .copy_from_slice(&base[mrow * 768 + c * 256..mrow * 768 + (c + 1) * 256]);
        }
    }
    out
}

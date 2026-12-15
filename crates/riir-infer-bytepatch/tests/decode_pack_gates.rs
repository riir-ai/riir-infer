//! The decode arms' packed-weight session cache gates (Issue 1333): the
//! cached path (session `OmniDecodePack`/`PixelDrawPack` through
//! `gemm_nt_packed`) vs the per-call repack (`gemm_nt`) — bit-identity per
//! step (the packed bytes are `pack_nt16`'s own over the same slices, so the
//! outputs must be EXACT, not within tolerance), generation string identity
//! of the armed default against a plain-loop drive, and the G4-style alloc
//! census (the per-step pack allocs + scatter bytes gone).

use riir_infer_bytepatch::decode_pack::{OmniDecodePack, PixelDrawPack};
use riir_infer_bytepatch::eval::KvCache;
use riir_infer_bytepatch::omni::model::PixelModel;
use riir_infer_bytepatch::omni::{Omni, OmniConfig};
use riir_infer_bytepatch::rng::Rng;
use riir_infer_bytepatch::utf8::{EOS, Transitions};

/// The plain per-pixel omni loop (the incumbent drive shape, outside
/// `generate_text` so the pack cannot arm): decode_step_row + score_channel,
/// greedy, no sampling.
fn plain_generate_strings(
    model: &Omni,
    memory: &riir_infer_bytepatch::omni::Memory,
    b: usize,
    budget: usize,
) -> Vec<String> {
    let h = model.layout.h;
    let tmax = budget / 3 + 2;
    let trans = Transitions::new();
    let mut cache = KvCache {
        k: vec![vec![0.0f32; b * tmax * h]; model.layout.dec.layers],
        v: vec![vec![0.0f32; b * tmax * h]; model.layout.dec.layers],
        tmax,
    };
    let mut cur = vec![0u8; b * 3];
    let mut pos = 0usize;
    let mut states = vec![0usize; b];
    let mut finished = vec![false; b];
    let mut outputs: Vec<Vec<i32>> = vec![Vec::new(); b];
    let mut budget_left = budget;
    loop {
        let mut hrow = model.decode_step_row(&cur, pos, &mut cache, memory);
        for ch in 0..3 {
            let dense = model.score_channel(ch, &hrow);
            let mut choice = vec![EOS; b];
            for i in 0..b {
                let trow = trans.row(states[i]);
                let mut masked = [f32::NEG_INFINITY; 257];
                masked.copy_from_slice(&dense[i * 257..(i + 1) * 257]);
                for (score, &next) in masked.iter_mut().zip(trow) {
                    if next < 0 {
                        *score = f32::NEG_INFINITY;
                    }
                }
                let picked = riir_infer_bytepatch::kernels::argmax_row(&masked);
                let picked = if finished[i] { EOS as usize } else { picked };
                choice[i] = picked as i32;
                let next = trans.next(states[i], picked);
                states[i] = if next < 0 { 0 } else { next as usize };
                if picked == EOS as usize {
                    finished[i] = true;
                }
                outputs[i].push(picked as i32);
            }
            budget_left -= 1;
            if finished.iter().all(|&f| f) || budget_left == 0 {
                return outputs
                    .iter()
                    .map(|row| {
                        let e = row.iter().position(|&v| v == EOS).unwrap_or(row.len());
                        riir_infer_bytepatch::utf8::decode_stream(
                            &row[..e].iter().map(|&v| v as u8).collect::<Vec<u8>>(),
                        )
                    })
                    .collect();
            }
            if ch < 2 {
                let cond = if ch == 0 {
                    model.layout.cond_r_off()
                } else {
                    model.layout.cond_g_off()
                };
                for i in 0..b {
                    let e = cond + choice[i].clamp(0, 255) as usize * h;
                    for (hj, pj) in hrow[i * h..i * h + h]
                        .iter_mut()
                        .zip(&model.dec_p[e..e + h])
                    {
                        *hj += *pj;
                    }
                }
            }
        }
        let last = outputs[0].len();
        for i in 0..b {
            for cch in 0..3 {
                cur[i * 3 + cch] = outputs[i][last - 3 + cch].clamp(0, 255) as u8;
            }
        }
        pos += 1;
    }
}

fn omni_fixture() -> (
    Omni,
    riir_infer_bytepatch::omni::Memory,
    Vec<u8>,
    Vec<i32>,
    usize,
    usize,
) {
    let cfg = OmniConfig::default();
    let mut rng = Rng::new(7);
    let model = Omni::new(cfg.clone(), &mut rng);
    let processor = riir_infer_bytepatch::processor::OmniProcessor::new(cfg);
    let (sv, meta, n) = processor.pack_text(&["The hero hid the coin."]).unwrap();
    let (memory, _src) = model.encode_source(&sv, &meta, 1, n);
    (model, memory, sv, meta, 192, n) // budget 192 bytes = 64 pixels, the cell posture
}

#[test]
fn omni_cached_step_is_bit_identical_to_plain() {
    let (model, memory, _sv, _meta, budget, _n) = omni_fixture();
    let h = model.layout.h;
    let tmax = budget / 3 + 2;
    let pack = OmniDecodePack::build(&model.layout, &model.dec_p, &model.om);
    let mut kv_plain = KvCache {
        k: vec![vec![0.0f32; tmax * h]; model.layout.dec.layers],
        v: vec![vec![0.0f32; tmax * h]; model.layout.dec.layers],
        tmax,
    };
    let mut kv_cached = KvCache {
        k: vec![vec![0.0f32; tmax * h]; model.layout.dec.layers],
        v: vec![vec![0.0f32; tmax * h]; model.layout.dec.layers],
        tmax,
    };
    let mut cur = vec![0u8; 3];
    for pos in 0..16 {
        let plain = model.decode_step_row(&cur, pos, &mut kv_plain, &memory);
        let cached = model.decode_step_row_with(&pack, &cur, pos, &mut kv_cached, &memory);
        assert_eq!(plain.len(), cached.len(), "pos={pos}: hidden row length");
        assert!(
            plain
                .iter()
                .zip(&cached)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "pos={pos}: cached hidden row diverged from the per-call repack"
        );
        for c in 0..3 {
            let sp = model.score_channel(c, &plain);
            let sc = model.score_channel_with(&pack, c, &cached);
            assert!(
                sp.iter().zip(&sc).all(|(a, b)| a.to_bits() == b.to_bits()),
                "pos={pos} ch={c}: cached score row diverged"
            );
        }
        // append the same deterministic pixel to both histories
        for (cch, slot) in cur.iter_mut().enumerate() {
            *slot = ((pos * 7 + cch) % 251) as u8;
        }
    }
}

#[test]
fn omni_armed_generation_matches_plain_loop_strings() {
    let (model, memory, sv, meta, budget, n) = omni_fixture();
    // armed default (the session pack arms inside generate_text)
    let armed = model.generate_text(
        &sv,
        &meta,
        1,
        n,
        Some(budget),
        false,
        1.0,
        1,
        &mut Rng::new(99),
    );
    // the plain per-call repack loop over the SAME memory
    let plain = plain_generate_strings(&model, &memory, 1, budget);
    assert_eq!(armed, plain, "armed generate diverged from the plain loop");
}

#[test]
fn pixel_cached_draw_is_bit_identical_to_plain() {
    let layout = riir_infer_bytepatch::layout::Layout::with_layers(
        riir_infer_bytepatch::layout::Kind::Rgb,
        0,
        384,
        64,
        4,
        384,
        false,
    );
    let mut rng = Rng::new(7);
    let model = PixelModel::new(layout, &mut rng);
    let pack = PixelDrawPack::build(&model.layout, &model.params);
    let mut st_plain: Option<(KvCache, usize)> = None;
    let mut st_cached: Option<(KvCache, usize)> = None;
    let mut ctx: Vec<u8> = vec![12, 200, 77];
    for step in 0..16 {
        let plain = model.draw_hidden_kv(&ctx, &mut st_plain);
        let cached = model.draw_hidden_kv_with(&pack, &ctx, &mut st_cached);
        assert!(
            plain
                .iter()
                .zip(&cached)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "step={step}: cached draw hidden diverged from the per-call repack"
        );
        for cch in 0..3 {
            ctx.push(((step * 13 + cch * 5) % 251) as u8);
        }
    }
}

// ───────── the G4-style alloc census (a test-binary counting allocator) ─────────

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(new_size, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn census_reset() {
    ALLOCS.store(0, Ordering::Relaxed);
    BYTES.store(0, Ordering::Relaxed);
}

#[test]
fn alloc_census_cached_step_pays_no_pack() {
    let (model, memory, _sv, _meta, _budget, _n) = omni_fixture();
    let h = model.layout.h;
    let tmax = 32;
    let pack = OmniDecodePack::build(&model.layout, &model.dec_p, &model.om);
    let steps = 8;
    let cur = vec![0u8; 3];
    let mut kv_plain = KvCache {
        k: vec![vec![0.0f32; tmax * h]; model.layout.dec.layers],
        v: vec![vec![0.0f32; tmax * h]; model.layout.dec.layers],
        tmax,
    };
    let mut kv_cached = KvCache {
        k: vec![vec![0.0f32; tmax * h]; model.layout.dec.layers],
        v: vec![vec![0.0f32; tmax * h]; model.layout.dec.layers],
        tmax,
    };
    // warm both paths (first-call lazies out of the census) and seed pos 0
    let _ = model.decode_step_row(&cur, 0, &mut kv_plain, &memory);
    let _ = model.decode_step_row_with(&pack, &cur, 0, &mut kv_cached, &memory);
    census_reset();
    for pos in 1..=steps {
        let _ = model.decode_step_row(&cur, pos, &mut kv_plain, &memory);
    }
    let plain_allocs = ALLOCS.load(Ordering::Relaxed);
    let plain_bytes = BYTES.load(Ordering::Relaxed);
    census_reset();
    for pos in 1..=steps {
        let _ = model.decode_step_row_with(&pack, &cur, pos, &mut kv_cached, &memory);
    }
    let cached_allocs = ALLOCS.load(Ordering::Relaxed);
    let cached_bytes = BYTES.load(Ordering::Relaxed);
    println!(
        "alloc census · {steps} omni decode steps: plain {plain_allocs} allocs / {} KiB · cached {cached_allocs} allocs / {} KiB",
        plain_bytes / 1024,
        cached_bytes / 1024
    );
    assert!(
        cached_allocs < plain_allocs,
        "cached step allocs {cached_allocs} >= plain {plain_allocs}"
    );
    assert!(
        cached_bytes * 4 < plain_bytes,
        "cached step bytes {cached_bytes} not << plain {plain_bytes} (the pack scatter should dominate)"
    );
}

//! Issue 1368 front — the alderson-port cell.
//!
//! Modes:
//! - `--self-test`: hermetic gates (synthetic weights; no bundle needed).
//! - `--parity <fixture.bin> [--bundle <dir>]`: the G1 parity cell —
//!   runs the Rust forward over the fixture's pinned ORT outputs and
//!   reports max-abs per output + the tier-argmax identity. Exits 1 on
//!   a bar miss (the instrument is indicted, never the model).
//! - `--bench-subprocess --bucket N --batch B --iters N`: the G2 arm —
//!   runs the Rust forward N times after warmup and prints per-iter
//!   times as one JSON line (the interleaved driver pairs it against
//!   the ORT session).
//!
//! Posture: opt-in `alderson_port`; never a serving path.

use anyhow::{Context, Result, bail, ensure};
use riir_infer_core::alderson::{
    AldersonModel, EncoderInput, EncoderScratch, RELEASES, StateStepInput, StateStepScratch,
};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--state-trace") {
        let bundle = args
            .iter()
            .position(|a| a == "--bundle")
            .map(|p| args[p + 1].clone())
            .unwrap_or_else(default_bundle);
        let model = AldersonModel::load_bundle(std::path::Path::new(&bundle))?;
        // step 0 of the fixture, batch of 8
        let fx = Fixture::open(".raw/alderson/g1_fixture.bin")?;
        let u = fx.f32("st0.u")?;
        let f = fx.f32("st0.f")?;
        let dt = fx.f32("st0.dt")?;
        let st = fx.f32("st0.state")?;
        let z = fx.f32("st0.z")?;
        let mut ssc = StateStepScratch::default();
        let out = model.state.step(
            &StateStepInput {
                u_t: u,
                f_t: f,
                dt_t: dt,
                state_prev: st,
                z_base_t: z,
            },
            &mut ssc,
        )?;
        println!("rust x[0..8]        = {:?}", &ssc.debug_x[..8]);
        println!("rust x[284]         = {}", ssc.debug_x[284]);
        println!("rust beta[0..8]     = {:?}", &ssc.debug_beta[..8]);
        println!("rust wgate[0..8]    = {:?}", &ssc.debug_wgate[..8]);
        println!("rust mem_new[0..8]  = {:?}", &ssc.debug_mem_new[..8]);
        // widest diff scan against the ORT fixture next_state head 0 mem part
        let ns_ref = fx.f32("st0.next_state")?;
        let mut worst = (0usize, 0usize, 0.0f64); // (flat, idx, diff)
        for r in 0..8 {
            for hs in 0..4 {
                for off in 0..208 {
                    let a = ssc.debug_mem_new[r * 832 + hs * 208 + off] as f64;
                    let b = ns_ref[r * 1024 + hs * 256 + off] as f64;
                    let d = (a - b).abs();
                    if d > worst.2 {
                        worst = (r * 832 + hs * 208 + off, r * 1024 + hs * 256 + off, d);
                    }
                }
                for off in 0..48 {
                    let a = ssc.debug_aux_new[r * 192 + hs * 48 + off] as f64;
                    let b = ns_ref[r * 1024 + hs * 256 + 208 + off] as f64;
                    let d = (a - b).abs();
                    if d > worst.2 {
                        worst = (r * 192 + hs * 48 + off, r * 1024 + hs * 256 + 208 + off, d);
                    }
                }
            }
        }
        println!(
            "rust next_state worst vs ORT: diff {:.4e} (rust flat {}, ort flat {})",
            worst.2, worst.0, worst.1
        );
        println!(
            "rust val = {}",
            if worst.0 < 832 * 8 {
                ssc.debug_mem_new[worst.0]
            } else {
                ssc.debug_aux_new[worst.0 - 832 * 8]
            }
        );
        println!("ort  val = {}", ns_ref[worst.1]);
        println!("rust read[0..8]     = {:?}", &ssc.debug_read[..8]);
        println!("rust att[0,0,:8]    = {:?}", &ssc.debug_att[..8]);
        // raw ingredients for hand-checking mem_new element (0, i=0, j=1)
        // state_prev[0,0,1], vm(tanh+v-normed)[0,0,1], kn[0], we[1], beta[1]
        println!("rust d[0,:4]        = {:?}", &ssc.debug_d[..4]);
        println!("rust aux_new[0..8]  = {:?}", &ssc.debug_aux_new[..8]);
        println!("rust next_state[0..8] = {:?}", &out.next_state[..8]);
        println!("rust event_logit[0] = {}", out.event_logit[0]);
        return Ok(());
    }
    if args.iter().any(|a| a == "--self-test") {
        self_test()?;
        return Ok(());
    }
    if args.iter().any(|a| a == "--trace") {
        // debug: Rust pipeline intermediates for fixture event 0, bucket 64
        let bundle = args
            .iter()
            .position(|a| a == "--bundle")
            .map(|p| args[p + 1].clone())
            .unwrap_or_else(default_bundle);
        let fixture = args
            .iter()
            .position(|a| a == "--parity")
            .map(|p| args[p + 1].clone())
            .unwrap_or_else(|| ".raw/alderson/g1_fixture.bin".into());
        let model = AldersonModel::load_bundle(std::path::Path::new(&bundle))?;
        let fx = Fixture::open(&fixture)?;
        let s = 64usize;
        let ids = fx.i64(&format!("enc{s}.ids"))?;
        let mask = fx.u8(&format!("enc{s}.mask"))?;
        let inp = EncoderInput {
            ids: ids[..s].to_vec(),
            mask: mask[..s].iter().map(|&m| m != 0).collect(),
        };
        // per-stage trace by re-running pieces is intrusive; print the
        // final emb + a few projections' checksums via the public path
        let mut sc = EncoderScratch::default();
        let out = model.encoder.forward(std::slice::from_ref(&inp), &mut sc)?;
        let emb = &out.event_emb;
        println!(
            "rust emb[0..8] = {:?}\nrust base = {}",
            &emb[..8],
            out.base_logit[0]
        );
        let h0 = sc.last_block0();
        let mixed = sc.last_mixed();
        ensure!(!h0.is_empty(), "--trace taps exist for a v1 bundle only");
        println!("rust h0[0..8]     = {:?}", &h0[..8]);
        println!("rust mixed[0..8]  = {:?}", &mixed[..8]);
        println!("rust ln_emb[0..8] = {:?}", &sc.debug_ln_emb[..8]);
        println!("rust qkv0[0..8]   = {:?}", &sc.debug_qkv0[..8]);
        println!("rust qkv0 row1 [0..8]    = {:?}", &sc.debug_qkv0[768..776]);
        println!(
            "rust qkv0 row1 [256..264]= {:?}",
            &sc.debug_qkv0[768 + 256..768 + 264]
        );
        println!(
            "rust qkv0 row1 [512..520]= {:?}",
            &sc.debug_qkv0[768 + 512..768 + 520]
        );
        println!(
            "rust qr_pre row1 [0..8]  = {:?}",
            &sc.debug_qr_pre[256..264]
        );
        println!(
            "rust qr_pre row1 [32..40]= {:?}",
            &sc.debug_qr_pre[256 + 32..256 + 40]
        );
        let ids8: Vec<i64> = inp.ids[8..16].to_vec();
        println!("fixture ids[8..16] = {:?}", ids8);
        for row in 8..13 {
            println!(
                "row{row}: qkv0[{}] = {:?}  qr_pre[{}] = {:?}",
                row * 768,
                &sc.debug_qkv0[row * 768..row * 768 + 4],
                row * 256,
                &sc.debug_qr_pre[row * 256..row * 256 + 4]
            );
        }
        println!("rust qr0[0][0..8] = {:?}", &sc.debug_qr0[..8]);
        println!("rust kr0[1][0..8] = {:?}", &sc.debug_kr0[256..264]);
        println!("rust qr0[1][0..8] = {:?}", &sc.debug_qr0[256..264]);
        println!("rust sc0[0][0..8] = {:?}", &sc.debug_sc0[..8]);
        println!(
            "numpy h0[0][0..8]     = [-0.0466615, -2.2279916, 0.55987805, -1.9119418, 0.3657133, 0.11837067, 1.6549852, 0.2219145]"
        );
        println!(
            "numpy mixed[0][0..8]  = [1.204239, 0.1868557, -0.02878969, -1.7525306, -0.5543804, -0.8406233, 3.14602, -0.59541076]"
        );
        return Ok(());
    }
    if let Some(pos) = args.iter().position(|a| a == "--parity") {
        let fixture = args
            .get(pos + 1)
            .context("--parity needs the fixture path")?
            .clone();
        let bundle = args
            .iter()
            .position(|a| a == "--bundle")
            .map(|p| args[p + 1].clone())
            .unwrap_or_else(default_bundle);
        parity(&fixture, &bundle)?;
        return Ok(());
    }
    if args.iter().any(|a| a == "--bench-subprocess") {
        bench_subprocess(&args)?;
        return Ok(());
    }
    eprintln!(
        "usage: alderson-cell --self-test | --parity <fixture.bin> [--bundle <dir>] | --bench-subprocess --bucket N --batch B --iters N"
    );
    bail!("no mode given");
}

fn default_bundle() -> String {
    // the lane's working bundle: gitignored, re-downloadable from HF
    // divergentlabs/alderson (Apache-2.0)
    let here = std::env::current_dir().unwrap_or_default();
    here.join(".raw/alderson").to_string_lossy().into_owned()
}

// ---------------------------------------------------------------------------
// fixture reader (the T2 dump format: u32 header len + JSON header + raw
// little-endian arrays in the header's `entries` order)
// ---------------------------------------------------------------------------

struct Fixture {
    header: serde_json::Value,
    data: Vec<u8>,
}

impl Fixture {
    fn open(path: &str) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("reading {path}"))?;
        ensure!(raw.len() > 4, "fixture too short");
        let hlen = u32::from_le_bytes(raw[..4].try_into().expect("header len")) as usize;
        ensure!(4 + hlen <= raw.len(), "fixture header overruns file");
        let header: serde_json::Value =
            serde_json::from_slice(&raw[4..4 + hlen]).context("parsing fixture header")?;
        Ok(Self {
            header,
            data: raw[4 + hlen..].to_vec(),
        })
    }

    fn entry(&self, name: &str) -> Result<(usize, usize, &'static str)> {
        let entries = self
            .header
            .get("entries")
            .and_then(|e| e.as_array())
            .context("fixture entries")?;
        for (i, e) in entries.iter().enumerate() {
            if e.get("name").and_then(|n| n.as_str()) == Some(name) {
                let shape: Vec<usize> = e
                    .get("shape")
                    .and_then(|s| s.as_array())
                    .map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect())
                    .unwrap_or_default();
                let dt = e.get("dtype").and_then(|d| d.as_str()).unwrap_or("");
                let n: usize = shape.iter().product();
                let bytes = match dt {
                    "<f4" => n * 4,
                    "<i8" => n * 8,
                    "|u1" => n,
                    "<f2" => n * 2,
                    other => bail!("fixture dtype {other} unsupported"),
                };
                // offset = sum of prior entry byte lengths
                let mut off = 0usize;
                for e in entries.iter().take(i) {
                    let shape: Vec<usize> = e
                        .get("shape")
                        .and_then(|s| s.as_array())
                        .map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect())
                        .unwrap_or_default();
                    let n: usize = shape.iter().product();
                    off += match e.get("dtype").and_then(|d| d.as_str()).unwrap_or("") {
                        "<f4" => n * 4,
                        "<i8" => n * 8,
                        "|u1" => n,
                        "<f2" => n * 2,
                        _ => 0,
                    };
                }
                ensure!(
                    off + bytes <= self.data.len(),
                    "fixture entry {name} overruns"
                );
                return Ok((off, n, dt_static(dt)));
            }
        }
        bail!("fixture entry {name} missing")
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (off, n, _) = self.entry(name)?;
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let b = &self.data[off + i * 4..off + i * 4 + 4];
            v.push(f32::from_le_bytes(b.try_into().expect("f32")));
        }
        Ok(v)
    }

    fn i64(&self, name: &str) -> Result<Vec<i64>> {
        let (off, n, _) = self.entry(name)?;
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let b = &self.data[off + i * 8..off + i * 8 + 8];
            v.push(i64::from_le_bytes(b.try_into().expect("i64")));
        }
        Ok(v)
    }

    fn u8(&self, name: &str) -> Result<Vec<u8>> {
        let (off, n, _) = self.entry(name)?;
        Ok(self.data[off..off + n].to_vec())
    }
}

fn dt_static(dt: &str) -> &'static str {
    match dt {
        "<f4" => "<f4",
        "<i8" => "<i8",
        "|u1" => "|u1",
        _ => "?",
    }
}

fn max_abs(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| ((*x as f64) - (*y as f64)).abs())
        .fold(0.0f64, f64::max)
}

// ---------------------------------------------------------------------------
// G1 parity
// ---------------------------------------------------------------------------

fn parity(fixture_path: &str, bundle_dir: &str) -> Result<()> {
    let model = AldersonModel::load_bundle(std::path::Path::new(bundle_dir))?;
    let fx = Fixture::open(fixture_path)?;
    let buckets: Vec<usize> = fx
        .header
        .get("buckets")
        .and_then(|b| b.as_array())
        .map(|a| a.iter().map(|x| x.as_u64().unwrap() as usize).collect())
        .context("fixture buckets")?;
    let n_events = fx
        .header
        .get("n_events")
        .and_then(|n| n.as_u64())
        .context("n_events")? as usize;

    // a fixture without the field is the v1 one
    let fx_version = fx
        .header
        .get("bundle_version")
        .and_then(|v| v.as_str())
        .unwrap_or("1.0.0");
    let release = model.config.release;
    ensure!(
        RELEASES
            .iter()
            .any(|p| p.release == release && p.version == fx_version),
        "the fixture was captured from {fx_version}, the bundle is {release:?}"
    );

    println!("== G1 encoder parity ==");
    let mut worst_emb = 0.0f64;
    let mut worst_base = 0.0f64;
    let mut argmax_total = 0usize;
    let mut argmax_match = 0usize;
    let mut sc = EncoderScratch::default();
    for &s in &buckets {
        let ids = fx.i64(&format!("enc{s}.ids"))?;
        let mask = fx.u8(&format!("enc{s}.mask"))?;
        let emb_ref = fx.f32(&format!("enc{s}.emb"))?;
        let base_ref = fx.f32(&format!("enc{s}.base"))?;
        for i in 0..n_events {
            let inp = EncoderInput {
                ids: ids[i * s..(i + 1) * s].to_vec(),
                mask: mask[i * s..(i + 1) * s].iter().map(|&m| m != 0).collect(),
            };
            let out = model.encoder.forward(std::slice::from_ref(&inp), &mut sc)?;
            let e = max_abs(&out.event_emb, &emb_ref[i * 256..(i + 1) * 256]);
            let b = ((out.base_logit[0] as f64) - (base_ref[i] as f64)).abs();
            worst_emb = worst_emb.max(e);
            worst_base = worst_base.max(b);
            // tier argmax identity on the two thresholds (the decision the
            // model serves): 2-way sign agreement of (logit vs thresholds)
            for th in [
                model.config.default_threshold,
                model.config.inline_threshold,
            ] {
                argmax_total += 1;
                let a = out.base_logit[0] >= th;
                let r = base_ref[i] >= th;
                if a == r {
                    argmax_match += 1;
                }
            }
        }
        println!(
            "  bucket {s:3}: worst emb {e:.3e} base {b:.3e} over {n} events",
            e = worst_emb,
            b = worst_base,
            n = n_events
        );
    }
    // batched cases
    for ci in 0..2 {
        let ids = fx.i64(&format!("batch{ci}.ids"))?;
        let mask = fx.u8(&format!("batch{ci}.mask"))?;
        let emb_ref = fx.f32(&format!("batch{ci}.emb"))?;
        let base_ref = fx.f32(&format!("batch{ci}.base"))?;
        let rows = emb_ref.len() / 256;
        let s = ids.len() / rows;
        let inputs: Vec<EncoderInput> = (0..rows)
            .map(|i| EncoderInput {
                ids: ids[i * s..(i + 1) * s].to_vec(),
                mask: mask[i * s..(i + 1) * s].iter().map(|&m| m != 0).collect(),
            })
            .collect();
        let out = model.encoder.forward(&inputs, &mut sc)?;
        let e = max_abs(&out.event_emb, &emb_ref);
        let bb = max_abs(&out.base_logit, &base_ref);
        worst_emb = worst_emb.max(e);
        worst_base = worst_base.max(bb);
        println!("  batch{ci} (B={rows}, S={s}): emb {e:.3e} base {bb:.3e}");
    }

    let emb_bar = 1e-3f64;
    let base_bar = 1e-3f64;
    let state_bar = 1e-4f64;
    let identity = argmax_match as f64 / argmax_total.max(1) as f64;
    let enc_pass = worst_emb <= emb_bar && worst_base <= base_bar;
    println!(
        "encoder: emb {worst_emb:.3e} (bar {emb_bar:e}) base {worst_base:.3e} (bar {base_bar:e}) tier identity {identity:.6} — {}",
        if enc_pass { "PASS" } else { "FAIL" }
    );

    println!("== G1 state-step parity ==");
    let n_steps = fx
        .header
        .get("n_steps")
        .and_then(|n| n.as_u64())
        .context("n_steps")? as usize;
    let sb = fx
        .header
        .get("state_batch")
        .and_then(|n| n.as_u64())
        .context("state_batch")? as usize;
    let mut worst = [
        ("event_logit", 0.0f64),
        ("entity_logit", 0.0),
        ("stage", 0.0),
        ("surprise", 0.0),
        ("next_state", 0.0),
    ];
    let mut ssc = StateStepScratch::default();
    for i in 0..n_steps {
        let u = fx.f32(&format!("st{i}.u"))?;
        let f = fx.f32(&format!("st{i}.f"))?;
        let dt = fx.f32(&format!("st{i}.dt"))?;
        let st = fx.f32(&format!("st{i}.state"))?;
        let z = fx.f32(&format!("st{i}.z"))?;
        let out = model.state.step(
            &StateStepInput {
                u_t: u,
                f_t: f,
                dt_t: dt.clone(),
                state_prev: st,
                z_base_t: z,
            },
            &mut ssc,
        )?;
        worst[0].1 = worst[0].1.max(max_abs(
            &out.event_logit,
            &fx.f32(&format!("st{i}.event_logit"))?,
        ));
        worst[1].1 = worst[1].1.max(max_abs(
            &out.entity_logit,
            &fx.f32(&format!("st{i}.entity_logit"))?,
        ));
        worst[2].1 = worst[2].1.max(max_abs(
            &out.stage_logits,
            &fx.f32(&format!("st{i}.stage"))?,
        ));
        worst[3].1 = worst[3].1.max(max_abs(
            &out.surprise_norm,
            &fx.f32(&format!("st{i}.surprise"))?,
        ));
        let ns_ref = fx.f32(&format!("st{i}.next_state"))?;
        let ns_err = max_abs(&out.next_state, &ns_ref);
        worst[4].1 = worst[4].1.max(ns_err);
        if ns_err > 1e-4 {
            let idx = out
                .next_state
                .iter()
                .zip(ns_ref.iter())
                .enumerate()
                .max_by(|(_, (a, b)), (_, (c, d))| {
                    ((*a - *b) as f64)
                        .abs()
                        .total_cmp(&((*c - *d) as f64).abs())
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            println!(
                "  step {i}: next_state err {ns_err:.3e} at idx {idx} (head {} off {}) rust {} ort {} dt {}",
                idx / 256,
                idx % 256,
                out.next_state[idx],
                ns_ref[idx],
                dt[idx / 256]
            );
        }
    }
    let _ = sb;
    let state_pass = worst.iter().all(|(_, v)| *v <= state_bar);
    for (nm, v) in &worst {
        println!(
            "  {nm:12} {v:.3e} (bar {state_bar:e}) — {}",
            if *v <= state_bar { "PASS" } else { "FAIL" }
        );
    }
    let pass = enc_pass && state_pass && identity >= 0.999;
    println!(
        "G1 VERDICT: {} (tier identity {:.6}, bar 0.999)",
        if pass { "PASS" } else { "FAIL" },
        identity
    );
    if !pass {
        bail!("G1 parity bars missed");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// G2 bench arm (subprocess; the driver interleaves against ORT)
// ---------------------------------------------------------------------------

fn bench_subprocess(args: &[String]) -> Result<()> {
    let get = |k: &str| -> Result<usize> {
        let p = args
            .iter()
            .position(|a| a == k)
            .with_context(|| format!("{k} required"))?;
        args[p + 1]
            .parse::<usize>()
            .with_context(|| format!("{k} value"))
    };
    let bucket = get("--bucket")?;
    let batch = get("--batch")?;
    let iters = get("--iters")?;
    let warmup = args
        .iter()
        .position(|a| a == "--warmup")
        .map(|p| args[p + 1].parse::<usize>().unwrap_or(3))
        .unwrap_or(3);
    let bundle = args
        .iter()
        .position(|a| a == "--bundle")
        .map(|p| args[p + 1].clone())
        .unwrap_or_else(default_bundle);
    let model = AldersonModel::load_bundle(std::path::Path::new(&bundle))?;

    // deterministic synthetic inputs (no fixture dependency for timing)
    let mut seed = 0x1368u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as i64).rem_euclid(50280)
    };
    if batch == 0 {
        // state-step timing arm
        let mut ssc = StateStepScratch::default();
        let st_in = StateStepInput {
            u_t: (0..256).map(|_| 0.1).collect(),
            f_t: (0..28).map(|_| 0.05).collect(),
            dt_t: vec![60.0],
            state_prev: (0..4 * 256).map(|i| (i % 7) as f32 * 0.01).collect(),
            z_base_t: vec![0.3],
        };
        // batch via duplicated entities is the driver's choice; here B=1
        let mut times = Vec::with_capacity(iters);
        for _ in 0..warmup {
            model.state.step(&st_in, &mut ssc)?;
        }
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let out = model.state.step(&st_in, &mut ssc)?;
            let dt = t0.elapsed().as_nanos() as f64 / 1e6;
            std::hint::black_box(&out);
            times.push(dt);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "{}",
            serde_json::json!({
                "arm": "rust_state_b1", "iters": iters,
                "p50_ms": times[iters / 2], "p99_ms": times[(iters * 99 / 100).min(iters - 1)],
                "min_ms": times[0], "max_ms": times[iters - 1],
            })
        );
        return Ok(());
    }
    let inputs: Vec<EncoderInput> = (0..batch)
        .map(|_| EncoderInput::bucketed(&(0..bucket).map(|_| next()).collect::<Vec<_>>(), bucket))
        .collect();
    let mut sc = EncoderScratch::default();
    for _ in 0..warmup {
        let out = model.encoder.forward(&inputs, &mut sc)?;
        std::hint::black_box(&out);
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        let out = model.encoder.forward(&inputs, &mut sc)?;
        let ms = t0.elapsed().as_nanos() as f64 / 1e6;
        std::hint::black_box(&out);
        times.push(ms);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{}",
        serde_json::json!({
            "arm": format!("rust_enc_b{batch}_s{bucket}"), "iters": iters,
            "p50_ms": times[iters / 2], "p99_ms": times[(iters * 99 / 100).min(iters - 1)],
            "min_ms": times[0], "max_ms": times[iters - 1],
        })
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// hermetic self-test (no bundle)
// ---------------------------------------------------------------------------

fn self_test() -> Result<()> {
    println!("alderson-cell self-test (hermetic)");
    // 1. rope table formula check: freq[i] ≈ 160000^(-i/32)
    let theta = 160000.0f64;
    for (i, f) in riir_infer_core::alderson::ROT_FREQ.iter().enumerate() {
        let want = theta.powf(-(i as f64) / 32.0);
        let err = ((*f as f64) - want).abs() / want;
        ensure!(err < 1e-5, "ROT_FREQ[{i}] {f} vs formula {want} rel {err}");
    }
    println!("  rope table formula: PASS (32 freqs within 1e-5 of θ^(-i/32), θ=160000)");
    // 2. gelu sanity at known points (scipy-verified in the T2 harness)
    let g0 = riir_infer_core::alderson::gelu_pub(0.0);
    ensure!(g0 == 0.0);
    let g1 = riir_infer_core::alderson::gelu_pub(1.0);
    ensure!((g1 - 0.8413447).abs() < 1e-5, "gelu(1) {g1}");
    println!("  gelu_erf known points: PASS");
    // 3. synthetic state step: keep-gate drives slot-3 aux growth
    let sw = synthetic_state_weights()?;
    let mut ssc = StateStepScratch::default();
    let z_hi = StateStepInput {
        u_t: vec![0.0; 256],
        f_t: vec![0.0; 28],
        dt_t: vec![0.0],
        state_prev: vec![0.0; 4 * 256],
        z_base_t: vec![6.0], // strongly negative logit → s≈0 → keep≈1
    };
    let out = sw.step(&z_hi, &mut ssc)?;
    ensure!(
        out.surprise_norm.iter().all(|&v| v == 0.0),
        "zero memory must give zero surprise"
    );
    ensure!(out.next_state[832 + 72] >= 0.0, "slot-3 aux must be ≥ 0");
    println!("  state-step zero-memory invariants: PASS");
    // 4. determinism ×2 (same inputs, bit-identical outputs)
    let sw2 = synthetic_state_weights()?;
    let a = sw.step(&z_hi, &mut ssc)?;
    let mut ssc2 = StateStepScratch::default();
    let b = sw2.step(&z_hi, &mut ssc2)?;
    ensure!(
        a.next_state == b.next_state && a.event_logit == b.event_logit,
        "state step not deterministic"
    );
    println!("  determinism ×2: PASS");
    println!("self-test PASS");
    Ok(())
}

/// Small deterministic synthetic weights for the hermetic gates (tiny
/// magnitudes keep every path finite).
fn synthetic_state_weights() -> Result<riir_infer_core::alderson::StateStepWeights> {
    use riir_infer_core::alderson::StateStepWeights;
    // fill every field with small deterministic values
    let v = |n: usize, m: usize| -> Vec<f32> {
        (0..n * m).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect()
    };
    let vb = |n: usize| -> Vec<f32> { (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.01).collect() };
    Ok(StateStepWeights {
        log_tau_base: [3.4, 6.4, 10.0, 13.3],
        base_scale_raw: 0.3,
        base_bias: -0.2,
        mdyn_scale: 0.25,
        film0_w: v(128, 28),
        film0_b: vb(128),
        film2_w: v(512, 128),
        film2_b: vb(512),
        film_norm_w: vb(256),
        film_norm_b: vb(256),
        ped0_w: v(96, 285),
        ped0_b: vb(96),
        ped3_w: v(1, 96),
        ped3_b: vb(1),
        tau_w: v(4, 285),
        tau_b: vb(4),
        q_w: v(64, 285),
        q_b: vb(64),
        k_w: v(64, 285),
        k_b: vb(64),
        v_w: v(52, 285),
        v_b: vb(52),
        beta_w: v(52, 285),
        beta_b: vb(52),
        write_w: v(52, 285),
        write_b: vb(52),
        out_gate_w: v(52, 285),
        out_gate_b: vb(52),
        reg_write_w: v(96, 285),
        reg_write_b: vb(96),
        reg2_event_w: v(96, 285),
        reg2_event_b: vb(96),
        prior_w: v(4, 24 * 24),
        fuse0_w: v(224, 533),
        fuse0_b: vb(224),
        fuse1_w: vb(224),
        fuse1_b: vb(224),
        fuse4_w: v(128, 224),
        fuse4_b: vb(128),
        fuse5_w: vb(128),
        fuse5_b: vb(128),
        event_refine_w: v(1, 128),
        event_refine_b: vb(1),
        chain_gate_w: v(1, 128),
        chain_gate_b: vb(1),
        chain_delta_w: v(1, 128),
        chain_delta_b: vb(1),
        stage_w: v(8, 128),
        stage_b: vb(8),
    })
}

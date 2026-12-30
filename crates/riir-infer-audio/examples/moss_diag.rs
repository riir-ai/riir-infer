//! i1392 T2 diagnostic cells (m3 2026-12-31, zed-b234b9a0@m3):
//! (1) cross-device hidden-state delta — prefill_256 hidden/K/V on
//!     CpuAndNe vs CpuOnly, element-wise abs + fp16-ULP stats;
//! (2) sampler-internal delta — the SAME NE prefill hidden state fed to
//!     the frame graph on BOTH postures with zero noise and greedy
//!     settings (top_p=1, inverse temperature 100) — isolates the
//!     sampler graph's own cross-device numerics from the hidden delta;
//! (3) end-to-end greedy codes — zero noise on both postures; matching
//!     sequences would locate the sampled-generation divergence in noise
//!     amplification through the razor-edge top-p mask, not arithmetic.
//! Arguments: pinned package root, prompt root (moss_prompts.py output),
//! fresh output dir.
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("macOS required");
    std::process::exit(2)
}
#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    diag::run()
}
#[cfg(target_os = "macos")]
mod diag {
    use half::f16;
    use riir_infer_ane::{ComputeUnits, LoadedModel, TensorInput as I, TensorOutput as O};
    use riir_infer_audio::tts::moss::Stage;
    use std::{
        fs,
        io::Write,
        path::{Path, PathBuf},
        sync::OnceLock,
        time::Instant,
    };
    type R<T> = Result<T, Box<dyn std::error::Error>>;

    fn bits(x: f64) -> u16 {
        f16::from_f64(x).to_bits()
    }
    fn f(x: u16) -> f32 {
        f16::from_bits(x).to_f32()
    }

    /// fp16-ULP distance via the monotone order-preserving integer map.
    fn ulp_dist(a: u16, b: u16) -> u32 {
        let ia = a as i16;
        let ib = b as i16;
        (ia.max(ib) as i32 - ia.min(ib) as i32).unsigned_abs()
    }

    #[allow(clippy::type_complexity)]
    fn delta(a: &[u16], b: &[u16]) -> (f32, f64, u32, usize, bool) {
        assert_eq!(a.len(), b.len(), "same shape");
        let mut max_abs = 0f32;
        let mut mean_abs = 0f64;
        let mut max_ulp = 0u32;
        let mut differing = 0usize;
        let mut finite = true;
        for (xb, yb) in a.iter().zip(b.iter()) {
            let (x, y) = (f(*xb), f(*yb));
            if !x.is_finite() || !y.is_finite() {
                finite = false;
                continue;
            }
            let abs = (x - y).abs();
            mean_abs += abs as f64;
            if abs > max_abs {
                max_abs = abs;
            }
            max_ulp = max_ulp.max(ulp_dist(*xb, *yb));
            differing += usize::from(xb != yb);
        }
        mean_abs /= a.len() as f64;
        (max_abs, mean_abs, max_ulp, differing, finite)
    }

    fn report(name: &str, d: (f32, f64, u32, usize, bool)) {
        println!(
            "{name}: max_abs={:.3e} mean_abs={:.3e} max_ulp={} differing={} finite={}",
            d.0, d.1, d.2, d.3, d.4
        );
    }

    fn load(s: Stage, units: ComputeUnits) -> R<LoadedModel> {
        let (m, p) = s.load(&root(), units)?;
        println!("  load {s:?} {units:?} {p:?}");
        Ok(m)
    }

    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    fn root() -> PathBuf {
        ROOT.get().expect("root set").clone()
    }

    pub fn run() -> R<()> {
        let mut args = std::env::args_os().skip(1).map(PathBuf::from);
        let root = args.next().ok_or("packages")?;
        let prompts = args.next().ok_or("prompts")?;
        let out = args.next().ok_or("output")?;
        ROOT.set(root).ok();
        fs::create_dir(&out)?;

        let rows_all: Vec<(usize, usize, Vec<i32>)> = (0..3)
            .map(|case| {
                let data = fs::read(prompts.join(format!("{case}.bin")))?;
                let valid = u32::from_le_bytes(data[..4].try_into()?) as usize;
                let rows = data[4..4 + 256 * 68]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(i32::from_le_bytes)
                    .collect::<Vec<_>>();
                Ok((case, valid, rows))
            })
            .collect::<R<Vec<_>>>()?;

        if std::env::var("MOSS_DIAG_ONLY").as_deref() == Ok("6") {
            return cell6(&rows_all, &out);
        }

        // ---- cell 1: prefill hidden/K/V cross-device delta
        println!("== cell 1: prefill_256 hidden/K/V cross-device delta ==");
        for units in [ComputeUnits::CpuAndNe, ComputeUnits::CpuOnly] {
            let pre = load(Stage::Prefill256, units)?;
            let tag = if matches!(units, ComputeUnits::CpuOnly) {
                "cpu"
            } else {
                "ne"
            };
            for (case, valid, rows) in &rows_all {
                let mut hidden = vec![0u16; 256 * 768];
                let mut k = vec![0u16; 144 * 256 * 64];
                let mut v = vec![0u16; k.len()];
                pre.predict_mixed(
                    &[("rows", &[256, 17], I::I32(rows))],
                    &mut [
                        ("hidden", &[256, 768], O::F16(&mut hidden)),
                        ("keys", &[12, 12, 256, 64], O::F16(&mut k)),
                        ("values", &[12, 12, 256, 64], O::F16(&mut v)),
                    ],
                )?;
                let state = hidden[(valid - 1) * 768..valid * 768].to_vec();
                let mut blob = state;
                blob.extend_from_slice(&k);
                blob.extend_from_slice(&v);
                let bytes: Vec<u8> = blob.iter().flat_map(|x| x.to_le_bytes()).collect();
                fs::write(out.join(format!("c1-{tag}-{case}.bin")), bytes)?;
            }
        }
        for case in 0..3 {
            let read = |tag: &str, len: usize| -> R<Vec<u16>> {
                let raw = fs::read(out.join(format!("c1-{tag}-{case}.bin")))?;
                Ok(raw[..len * 2]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect())
            };
            let (ns, nk) = (768, 144 * 256 * 64);
            let ne = read("ne", ns + 2 * nk)?;
            let cpu = read("cpu", ns + 2 * nk)?;
            report(
                &format!("case={case} hidden[valid-1]"),
                delta(&ne[..ns], &cpu[..ns]),
            );
            report(
                &format!("case={case} keys"),
                delta(&ne[ns..ns + nk], &cpu[ns..ns + nk]),
            );
            report(
                &format!("case={case} values"),
                delta(&ne[ns + nk..], &cpu[ns + nk..]),
            );
        }

        // ---- cell 2: sampler graph, same NE hidden, zero noise, greedy
        println!("== cell 2: frame_16, same NE hidden, zero noise, greedy ==");
        let frame_ne = load(Stage::Frame16, ComputeUnits::CpuAndNe)?;
        let frame_cpu = load(Stage::Frame16, ComputeUnits::CpuOnly)?;
        let greedy = [1., 100., 25., 1., 1.2, 1. / 1.2].map(bits);
        for (case, _, _) in &rows_all {
            let raw = fs::read(out.join(format!("c1-ne-{case}.bin")))?;
            let state: Vec<u16> = raw[..768 * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            let seen = vec![0u16; 16 * 1024];
            let zero = vec![0u16; 16 * 32];
            let tg = [bits(0.); 2];
            for (tag, arm) in [("ne", &frame_ne), ("cpu", &frame_cpu)] {
                let mut end = [0u16; 1];
                let mut sampled = [0u16; 16];
                arm.predict_mixed(
                    &[
                        ("hidden", &[1, 768], I::F16(&state)),
                        ("seen", &[16, 1024], I::F16(&seen)),
                        ("text_gumbel", &[1, 2], I::F16(&tg)),
                        ("settings", &[1, 6], I::F16(&greedy)),
                        ("gumbel", &[16, 32], I::F16(&zero)),
                    ],
                    &mut [
                        ("end", &[1, 1], O::F16(&mut end)),
                        ("codes", &[1, 16], O::F16(&mut sampled)),
                    ],
                )?;
                let codes: Vec<i32> = sampled.iter().map(|x| f(*x) as i32).collect();
                println!("case={case} arm={tag} end={} codes={:?}", f(end[0]), codes);
            }
        }

        // ---- cell 3: end-to-end greedy codes, both postures.
        // Non-termination is a finding, not a crash: greedy TTS decoding
        // relies on sampling diversity to reach the end flag.
        println!("== cell 3: end-to-end greedy codes ==");
        let mut greedy_result: std::collections::HashMap<(String, usize), Option<Vec<[i32; 16]>>> =
            Default::default();
        for units in [ComputeUnits::CpuAndNe, ComputeUnits::CpuOnly] {
            let pre = load(Stage::Prefill256, units)?;
            let step = load(Stage::Step512, units)?;
            let frame = load(Stage::Frame16, units)?;
            let codec = load(Stage::Chunk, units)?;
            let tag = if matches!(units, ComputeUnits::CpuOnly) {
                "cpu"
            } else {
                "ne"
            };
            for (case, valid, rows) in &rows_all {
                let codes = match greedy_generate(&pre, &step, &frame, rows, *valid) {
                    Ok(c) => {
                        println!(
                            "{tag} case={case} greedy frames={} first={:?}",
                            c.len(),
                            c.first().map(|r| r.to_vec())
                        );
                        fs::write(
                            out.join(format!("c3-{tag}-{case}.codes")),
                            c.iter()
                                .flat_map(|r| r.iter().flat_map(|x| x.to_le_bytes()))
                                .collect::<Vec<u8>>(),
                        )?;
                        decode(
                            &codec,
                            &c,
                            fs::File::create(out.join(format!("c3-{tag}-{case}.f16")))?,
                        )?;
                        Some(c)
                    }
                    Err(e) => {
                        println!("{tag} case={case} greedy FAILED: {e}");
                        None
                    }
                };
                greedy_result.insert((tag.to_string(), *case), codes);
            }
        }
        for case in 0..3 {
            match (
                greedy_result.get(&("ne".into(), case)),
                greedy_result.get(&("cpu".into(), case)),
            ) {
                (Some(Some(ne)), Some(Some(cpu))) => {
                    let nb: Vec<u8> = ne
                        .iter()
                        .flat_map(|r| r.iter().flat_map(|x| x.to_le_bytes()))
                        .collect();
                    let cb: Vec<u8> = cpu
                        .iter()
                        .flat_map(|r| r.iter().flat_map(|x| x.to_le_bytes()))
                        .collect();
                    println!(
                        "case={case} greedy codes identical: {} (ne={} cpu={} bytes)",
                        nb == cb,
                        nb.len(),
                        cb.len()
                    );
                }
                (a, b) => println!(
                    "case={case} greedy terminated: ne={:?} cpu={:?}",
                    a.is_some(),
                    b.is_some()
                ),
            }
        }

        // ---- cell 4: multi-seed sampled generation, both arms — the
        // product-quality cell (whisper round-trip runs on the .f16s).
        println!("== cell 4: multi-seed sampled generation ==");
        const SEEDS: [u64; 3] = [1392, 0xBEEF, 0xC0FFEE];
        for units in [ComputeUnits::CpuAndNe, ComputeUnits::CpuOnly] {
            let pre = load(Stage::Prefill256, units)?;
            let step = load(Stage::Step512, units)?;
            let frame = load(Stage::Frame16, units)?;
            let codec = load(Stage::Chunk, units)?;
            let tag = if matches!(units, ComputeUnits::CpuOnly) {
                "cpu"
            } else {
                "ne"
            };
            for seed in SEEDS {
                for (case, valid, rows) in &rows_all {
                    let stem = format!("c4-s{seed:x}-{tag}-{case}");
                    let codes = match sampled_generate(&pre, &step, &frame, rows, *valid, seed, 512)
                    {
                        Ok(c) => c,
                        Err(e) => {
                            println!("{stem} FAILED: {e}");
                            continue;
                        }
                    };
                    println!("{stem} frames={}", codes.len());
                    fs::write(
                        out.join(format!("{stem}.codes")),
                        codes
                            .iter()
                            .flat_map(|r| r.iter().flat_map(|x| x.to_le_bytes()))
                            .collect::<Vec<u8>>(),
                    )?;
                    decode(
                        &codec,
                        &codes,
                        fs::File::create(out.join(format!("{stem}.f16")))?,
                    )?;
                }
            }
        }

        // ---- cell 5: standing G1-v2 gate generation (optional 4th arg =
        // fresh-fixtures dir from scripts/moss_fixtures.py). 24 fixtures ×
        // 4 fresh seeds × both arms; failures are MANIFEST rows, never
        // skips — the scorer counts them as garbles (verdict 2aa35077).
        let Some(fixtures) = args.next() else {
            println!("== cell 5 skipped (no fixtures dir arg) ==");
            return Ok(());
        };
        println!("== cell 5: standing gate generation ==");
        let fx_meta: Vec<(String, usize, Vec<i32>)> = (0..24)
            .map(|fx| {
                let data = fs::read(fixtures.join(format!("{fx}.bin")))?;
                let valid = u32::from_le_bytes(data[..4].try_into()?) as usize;
                let rows = data[4..4 + 256 * 68]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(i32::from_le_bytes)
                    .collect::<Vec<_>>();
                Ok((String::new(), valid, rows))
            })
            .collect::<R<Vec<_>>>()?;
        let fx_meta: Vec<(String, usize, Vec<i32>)> = {
            // Minimal extraction of the "texts" array from the fixture
            // manifest — ASCII sentence list, no JSON dep in this crate.
            let manifest = fs::read_to_string(fixtures.join("manifest.json"))?;
            let start = manifest.find("\"texts\"").ok_or("texts key")?;
            let open = manifest[start..].find('[').ok_or("texts open")? + start;
            let close = manifest[open..].find(']').ok_or("texts close")? + open;
            let body = &manifest[open + 1..close];
            let mut texts = Vec::new();
            let mut rest = body;
            while let Some(a) = rest.find('"') {
                let after = &rest[a + 1..];
                match after.find('"') {
                    Some(b) => {
                        texts.push(after[..b].to_string());
                        rest = &after[b + 1..];
                    }
                    None => break,
                }
            }
            if texts.len() != fx_meta.len() {
                return Err(
                    format!("fixture texts {} != bins {}", texts.len(), fx_meta.len()).into(),
                );
            }
            fx_meta
                .into_iter()
                .zip(texts)
                .map(|((_, valid, rows), text)| (text, valid, rows))
                .collect()
        };
        const GATE_SEEDS: [u64; 4] = [0xA1392, 0x5EED1, 0xD00D2, 0x31337];
        // The G1c standing read (T3) uses four FRESH seeds — override via
        // MOSS_GATE_SEEDS (csv hex); a bad parse refuses the run loud.
        let gate_seeds: [u64; 4] = match std::env::var("MOSS_GATE_SEEDS") {
            Ok(csv) => {
                let parsed: Vec<u64> = csv
                    .split(',')
                    .map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16))
                    .collect::<Result<_, _>>()?;
                if parsed.len() != 4 {
                    return Err(
                        format!("MOSS_GATE_SEEDS needs 4 hex seeds, got {}", parsed.len()).into(),
                    );
                }
                parsed.try_into().expect("checked length")
            }
            Err(_) => GATE_SEEDS,
        };
        // Tier-1 serving guard (verdict 2aa35077 r2): min(375, max(24,
        // 8 × text tokens)) frames per fixture; a trip is a typed refusal
        // and counts as a garble at scoring.
        let tokens: Vec<usize> = {
            let raw = fs::read_to_string(fixtures.join("tokens.json"))?;
            let body = raw.split('[').nth(1).ok_or("tokens.json array")?;
            let end = body.rfind(']').ok_or("tokens.json close")?;
            body[..end]
                .split(',')
                .filter_map(|x| x.trim().parse().ok())
                .collect()
        };
        if tokens.len() != fx_meta.len() {
            return Err(format!("tokens {} != fixtures {}", tokens.len(), fx_meta.len()).into());
        }
        let guards: Vec<usize> = tokens.iter().map(|t| 375.min((*t * 8).max(24))).collect();
        let mut lines = String::new();
        for units in [ComputeUnits::CpuAndNe, ComputeUnits::CpuOnly] {
            let pre = load(Stage::Prefill256, units)?;
            let step = load(Stage::Step512, units)?;
            let frame = load(Stage::Frame16, units)?;
            let codec = load(Stage::Chunk, units)?;
            let tag = if matches!(units, ComputeUnits::CpuOnly) {
                "cpu"
            } else {
                "ne"
            };
            for seed in gate_seeds {
                for (fx, (text, valid, rows)) in fx_meta.iter().enumerate() {
                    let guard = guards[fx];
                    let stem = format!("g-s{seed:x}-{tag}-{fx}");
                    match sampled_generate(&pre, &step, &frame, rows, *valid, seed, guard) {
                        Ok(codes) => {
                            decode(
                                &codec,
                                &codes,
                                fs::File::create(out.join(format!("{stem}.f16")))?,
                            )?;
                            println!("{stem} frames={}", codes.len());
                            lines.push_str(&format!(
                                "{{\"stem\":\"{stem}\",\"ok\":true,\"frames\":{},\"text\":\"{}\"}}\n",
                                codes.len(),
                                text.replace('\\', "\\\\").replace('"', "\\\"")
                            ));
                        }
                        Err(e) => {
                            println!("{stem} FAILED: {e}");
                            lines.push_str(&format!(
                                "{{\"stem\":\"{stem}\",\"ok\":false,\"error\":\"{}\"}}\n",
                                e.to_string().replace('\\', "\\\\").replace('"', "\\\"")
                            ));
                        }
                    }
                }
            }
        }
        fs::write(out.join("gate_manifest.jsonl"), lines)?;
        Ok(())
    }

    fn greedy_generate(
        pre: &LoadedModel,
        step: &LoadedModel,
        frame: &LoadedModel,
        rows: &[i32],
        valid: usize,
    ) -> R<Vec<[i32; 16]>> {
        let mut hidden = vec![0u16; 256 * 768];
        let mut k = vec![0u16; 144 * 256 * 64];
        let mut v = vec![0u16; k.len()];
        pre.predict_mixed(
            &[("rows", &[256, 17], I::I32(rows))],
            &mut [
                ("hidden", &[256, 768], O::F16(&mut hidden)),
                ("keys", &[12, 12, 256, 64], O::F16(&mut k)),
                ("values", &[12, 12, 256, 64], O::F16(&mut v)),
            ],
        )?;
        let mut state = hidden[(valid - 1) * 768..valid * 768].to_vec();
        let mut keys = vec![0u16; 144 * 512 * 64];
        let mut values = vec![0u16; keys.len()];
        for (dst, src) in [(&mut keys, &k), (&mut values, &v)] {
            for (a, b) in dst
                .as_chunks_mut::<32768>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<16384>().0)
            {
                a[..valid * 64].copy_from_slice(&b[..valid * 64]);
            }
        }
        let greedy = [1., 100., 25., 1., 1.2, 1. / 1.2].map(bits);
        let mut codes = Vec::new();
        let mut seen = vec![0u16; 16 * 1024];
        let mut mask = [bits(-30000.); 512];
        mask[..valid].fill(0);
        let zero = vec![0u16; 16 * 32];
        for pos in valid..512 {
            let mut end = [0u16; 1];
            let mut sampled = [0u16; 16];
            let tg = [bits(0.); 2];
            frame.predict_mixed(
                &[
                    ("hidden", &[1, 768], I::F16(&state)),
                    ("seen", &[16, 1024], I::F16(&seen)),
                    ("text_gumbel", &[1, 2], I::F16(&tg)),
                    ("settings", &[1, 6], I::F16(&greedy)),
                    ("gumbel", &[16, 32], I::F16(&zero)),
                ],
                &mut [
                    ("end", &[1, 1], O::F16(&mut end)),
                    ("codes", &[1, 16], O::F16(&mut sampled)),
                ],
            )?;
            match f(end[0]) {
                1. if !codes.is_empty() => return Ok(codes),
                0. => {}
                x => return Err(format!("unexpected end flag {x} at {pos}").into()),
            }
            let mut row = [9i32; 17];
            for (i, id) in sampled.iter().enumerate() {
                let x = f(*id);
                if !(0.0..1024.).contains(&x) || x.fract() != 0. {
                    return Err("bad audio code".into());
                }
                row[i + 1] = x as i32;
                seen[i * 1024 + x as usize] = bits(1.);
            }
            codes.push(row[1..].try_into()?);
            let angles: [f64; 64] =
                std::array::from_fn(|j| pos as f64 * 10000f64.powf(-((j % 32) as f64) / 32.));
            let cos = angles.map(|x| bits(x.cos()));
            let sin = angles.map(|x| bits(x.sin()));
            let mut dk = [0u16; 144 * 64];
            let mut dv = [0u16; 144 * 64];
            step.predict_mixed(
                &[
                    ("row", &[1, 17], I::I32(&row)),
                    ("key_cache", &[12, 12, 512, 64], I::F16(&keys)),
                    ("value_cache", &[12, 12, 512, 64], I::F16(&values)),
                    ("mask", &[1, 512], I::F16(&mask)),
                    ("cos", &[1, 64], I::F16(&cos)),
                    ("sin", &[1, 64], I::F16(&sin)),
                ],
                &mut [
                    ("hidden", &[1, 768], O::F16(&mut state)),
                    ("key", &[12, 12, 1, 64], O::F16(&mut dk)),
                    ("value", &[12, 12, 1, 64], O::F16(&mut dv)),
                ],
            )?;
            for (dst, src) in [(&mut keys, &dk), (&mut values, &dv)] {
                for (a, b) in dst
                    .as_chunks_mut::<32768>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<64>().0)
                {
                    a[pos * 64..pos * 64 + 64].copy_from_slice(b)
                }
            }
            mask[pos] = 0;
        }
        Err("no end before context limit".into())
    }

    fn noise(seed: &mut u64) -> u16 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*seed >> 32) as f64 + 0.5) / 4294967296.;
        bits(-(-u.ln()).ln())
    }

    /// moss_wave's sampled generate with a caller seed and no cross-feed:
    /// publisher settings (temp 0.8, top_k 25, top_p 0.95, rep 1.2),
    /// 32 Gumbel draws per book + the text stream, `seen` one-hot updated.
    /// `guard_frames` (the tier-1 serving guard, verdict 2aa35077 r2:
    /// min(375, max(24, 8 × text tokens))) replaces the 512 context cap —
    /// a trip is a TYPED refusal, never a silent stop.
    fn sampled_generate(
        pre: &LoadedModel,
        step: &LoadedModel,
        frame: &LoadedModel,
        rows: &[i32],
        valid: usize,
        seed0: u64,
        guard_frames: usize,
    ) -> R<Vec<[i32; 16]>> {
        let mut hidden = vec![0u16; 256 * 768];
        let mut k = vec![0u16; 144 * 256 * 64];
        let mut v = vec![0u16; k.len()];
        pre.predict_mixed(
            &[("rows", &[256, 17], I::I32(rows))],
            &mut [
                ("hidden", &[256, 768], O::F16(&mut hidden)),
                ("keys", &[12, 12, 256, 64], O::F16(&mut k)),
                ("values", &[12, 12, 256, 64], O::F16(&mut v)),
            ],
        )?;
        let mut state = hidden[(valid - 1) * 768..valid * 768].to_vec();
        let mut keys = vec![0u16; 144 * 512 * 64];
        let mut values = vec![0u16; keys.len()];
        for (dst, src) in [(&mut keys, &k), (&mut values, &v)] {
            for (a, b) in dst
                .as_chunks_mut::<32768>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<16384>().0)
            {
                a[..valid * 64].copy_from_slice(&b[..valid * 64]);
            }
        }
        let mut seed = seed0;
        let mut extra_seed = seed0.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
        let settings = [1., 1.25, 25., 0.95, 1.2, 1. / 1.2].map(bits);
        let mut codes = Vec::new();
        let mut seen = vec![0u16; 16 * 1024];
        let mut mask = [bits(-30000.); 512];
        mask[..valid].fill(0);
        for pos in valid..valid.saturating_add(guard_frames) {
            let mut g = [0u16; 16 * 32];
            for book in g.as_chunks_mut::<32>().0 {
                book.fill_with(|| noise(&mut seed));
            }
            let tg: [u16; 2] = std::array::from_fn(|_| noise(&mut seed));
            let _ = &mut extra_seed;
            let mut end = [0u16; 1];
            let mut sampled = [0u16; 16];
            frame.predict_mixed(
                &[
                    ("hidden", &[1, 768], I::F16(&state)),
                    ("seen", &[16, 1024], I::F16(&seen)),
                    ("text_gumbel", &[1, 2], I::F16(&tg)),
                    ("settings", &[1, 6], I::F16(&settings)),
                    ("gumbel", &[16, 32], I::F16(&g)),
                ],
                &mut [
                    ("end", &[1, 1], O::F16(&mut end)),
                    ("codes", &[1, 16], O::F16(&mut sampled)),
                ],
            )?;
            match f(end[0]) {
                1. if !codes.is_empty() => return Ok(codes),
                0. => {}
                x => return Err(format!("unexpected end flag {x} at {pos}").into()),
            }
            let mut row = [9i32; 17];
            for (i, id) in sampled.iter().enumerate() {
                let x = f(*id);
                if !(0.0..1024.).contains(&x) || x.fract() != 0. {
                    return Err("bad audio code".into());
                }
                row[i + 1] = x as i32;
                seen[i * 1024 + x as usize] = bits(1.);
            }
            codes.push(row[1..].try_into()?);
            let angles: [f64; 64] =
                std::array::from_fn(|j| pos as f64 * 10000f64.powf(-((j % 32) as f64) / 32.));
            let cos = angles.map(|x| bits(x.cos()));
            let sin = angles.map(|x| bits(x.sin()));
            let mut dk = [0u16; 144 * 64];
            let mut dv = [0u16; 144 * 64];
            step.predict_mixed(
                &[
                    ("row", &[1, 17], I::I32(&row)),
                    ("key_cache", &[12, 12, 512, 64], I::F16(&keys)),
                    ("value_cache", &[12, 12, 512, 64], I::F16(&values)),
                    ("mask", &[1, 512], I::F16(&mask)),
                    ("cos", &[1, 64], I::F16(&cos)),
                    ("sin", &[1, 64], I::F16(&sin)),
                ],
                &mut [
                    ("hidden", &[1, 768], O::F16(&mut state)),
                    ("key", &[12, 12, 1, 64], O::F16(&mut dk)),
                    ("value", &[12, 12, 1, 64], O::F16(&mut dv)),
                ],
            )?;
            for (dst, src) in [(&mut keys, &dk), (&mut values, &dv)] {
                for (a, b) in dst
                    .as_chunks_mut::<32768>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<64>().0)
                {
                    a[pos * 64..pos * 64 + 64].copy_from_slice(b)
                }
            }
            mask[pos] = 0;
        }
        Err(format!("no end flag before the {guard_frames}-frame guard cap").into())
    }

    fn decode(codec: &LoadedModel, codes: &[[i32; 16]], file: impl Write) -> R<()> {
        let mut writer = std::io::BufWriter::new(file);
        let names = [
            "keys_0", "values_0", "keys_1", "values_1", "keys_2", "values_2", "keys_3", "values_3",
        ];
        let next = names.map(|n| format!("new_{n}"));
        let dims = names.map(|n| match n.as_bytes().last() {
            Some(b'0') => [4usize, 4, 499, 64],
            Some(b'1') => [2, 4, 799, 64],
            Some(b'2') => [2, 4, 1199, 64],
            _ => [4, 4, 1599, 64],
        });
        let mut cache = dims.map(|s| vec![0u16; s.iter().product()]);
        let mut target = cache.clone();
        let mut pcm = vec![0u16; 2 * 46080];
        for (i, chunk) in codes.chunks(12).enumerate() {
            let mut input = [0u16; 192];
            for (a, b) in input.iter_mut().zip(chunk.as_flattened()) {
                *a = bits(*b as f64);
            }
            let past = [bits((12 * i) as f64)];
            let mut ins = vec![
                ("codes", &[12usize, 16][..], I::F16(&input)),
                ("past_frames", &[1, 1][..], I::F16(&past)),
            ];
            let mut outs = vec![("audio", &[2usize, 46080][..], O::F16(&mut pcm))];
            for (j, buf) in target.iter_mut().enumerate() {
                ins.push((names[j], &dims[j], I::F16(&cache[j])));
                outs.push((&next[j], &dims[j], O::F16(buf)));
            }
            codec.predict_mixed(&ins, &mut outs)?;
            std::mem::swap(&mut cache, &mut target);
            for t in 0..chunk.len() * 3840 {
                for value in [pcm[t], pcm[t + 46080]] {
                    writer.write_all(&value.to_le_bytes())?;
                }
            }
        }
        writer.flush()?;
        Ok(())
    }

    /// Cell 6 — T2 streaming parity (issue 1392): the library `MossSynth`
    /// stream vs this example's buffered generate+decode oracle, same seed
    /// and guard. Proves (a) the library generation port matches the
    /// example's codes and (b) incremental decode is byte-identical to
    /// decode-at-end. NE arm only (the serving posture); time-to-first-audio
    /// printed per run. `MOSS_DIAG_ONLY=6` jumps straight here.
    fn cell6(rows_all: &[(usize, usize, Vec<i32>)], out: &Path) -> R<()> {
        use riir_infer_audio::tts::moss_synth::MossSynth;
        const PARITY_SEEDS: [u64; 2] = [1392, 0xBEEF];
        const GUARD: usize = 375;
        let units = ComputeUnits::CpuAndNe;
        let (synth, placements) = MossSynth::load(&root(), units)?;
        println!("cell6 placements {placements:?}");
        let pre = synth.stage(Stage::Prefill256);
        let step = synth.stage(Stage::Step512);
        let frame = synth.stage(Stage::Frame16);
        let codec = synth.stage(Stage::Chunk);
        let mut fails = 0usize;
        for seed in PARITY_SEEDS {
            for (case, valid, rows) in rows_all {
                let stem = format!("c6-s{seed:x}-ne-{case}");
                let t0 = Instant::now();
                let mut ttfa = None;
                let mut streamed: Vec<u8> = Vec::new();
                let mut stream_frames = 0usize;
                let mut stream_err = None;
                for chunk in synth.stream(rows, *valid, seed, GUARD) {
                    match chunk {
                        Ok(c) => {
                            if ttfa.is_none() {
                                ttfa = Some(t0.elapsed());
                            }
                            stream_frames += c.frames;
                            for w in &c.pcm {
                                streamed.extend_from_slice(&w.to_le_bytes());
                            }
                        }
                        Err(e) => {
                            stream_err = Some(e.to_string());
                            break;
                        }
                    }
                }
                let oracle = sampled_generate(pre, step, frame, rows, *valid, seed, GUARD);
                match (oracle, stream_err) {
                    (Ok(codes), None) => {
                        let mut oracle_pcm = Vec::new();
                        decode(codec, &codes, &mut oracle_pcm)?;
                        let synth_codes = synth.synthesize_codes(rows, *valid, seed, GUARD)?;
                        let codes_match = synth_codes == codes;
                        let pcm_match = streamed == oracle_pcm;
                        // provenance artifacts: the streamed bytes + codes, the
                        // cross-box cross-check against the landed amo c4 files
                        fs::write(out.join(format!("{stem}.f16")), &streamed)?;
                        fs::write(
                            out.join(format!("{stem}.codes")),
                            codes
                                .iter()
                                .flat_map(|r| r.iter().flat_map(|x| x.to_le_bytes()))
                                .collect::<Vec<u8>>(),
                        )?;
                        println!(
                            "{stem} frames={stream_frames} oracle={} ttfa={ttfa:?} total={:?} codes_match={codes_match} pcm_match={pcm_match}",
                            codes.len(),
                            t0.elapsed()
                        );
                        if !codes_match || !pcm_match || stream_frames != codes.len() {
                            fails += 1;
                        }
                    }
                    (Err(e), Some(se)) => {
                        println!("{stem} both refused: oracle=\"{e}\" stream=\"{se}\"");
                    }
                    (Ok(c), Some(se)) => {
                        println!(
                            "{stem} MISMATCH: oracle ok {}f, stream refused: {se}",
                            c.len()
                        );
                        fails += 1;
                    }
                    (Err(e), None) => {
                        println!(
                            "{stem} MISMATCH: oracle refused ({e}), stream ok {stream_frames}f"
                        );
                        fails += 1;
                    }
                }
            }
        }
        if fails > 0 {
            return Err(format!("cell6 parity FAILS: {fails}").into());
        }
        println!("cell6 parity PASS");
        Ok(())
    }
}

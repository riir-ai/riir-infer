//! Optional fourth argument: pinned Id.mlpackage from scripts/moss_id_noise.py.
//! Generated G1 fixtures only. Arguments: pinned package root, prompt root, new output dir.
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("macOS required");
    std::process::exit(2)
}
#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    wave::run()
}
#[cfg(target_os = "macos")]
mod wave {
    use half::f16;
    use riir_infer_ane::{
        ComputeUnits, LoadedModel, TensorInput as I, TensorOutput as O, verify_dir_digest,
    };
    use riir_infer_audio::tts::moss::Stage;
    use std::{fs, io::Write, path::PathBuf};
    type R<T> = Result<T, Box<dyn std::error::Error>>;
    fn h(x: f64) -> u16 {
        f16::from_f64(x).to_bits()
    }
    fn noise(seed: &mut u64) -> u16 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*seed >> 32) as f64 + 0.5) / 4294967296.;
        h(-(-u.ln()).ln())
    }
    pub fn run() -> R<()> {
        let mut args = std::env::args_os().skip(1).map(PathBuf::from);
        let root = args.next().ok_or("packages")?;
        let prompts = args.next().ok_or("prompts")?;
        let out = args.next().ok_or("output")?;
        let id_package = args.next();
        if args.next().is_some() {
            return Err("unexpected argument".into());
        }
        verify_dir_digest(
            &prompts,
            "60ee74ec41f54431faa8ef08e32023439ce3d787d05c3c5e5b53c888faa795fb",
            5,
            137220,
            "run moss_prompts.py",
        )?;
        fs::create_dir(&out)?;
        let mut initial = [const { Vec::new() }; 3];
        let mut control_codes: Vec<Vec<[i32; 16]>> = Vec::new();
        for (arm, units) in [
            ("ne", ComputeUnits::CpuAndNe),
            ("cpu", ComputeUnits::CpuOnly),
        ] {
            let load = |s: Stage| -> R<LoadedModel> {
                let (m, p) = s.load(&root, units)?;
                println!("{arm} {s:?} {p:?}");
                Ok(m)
            };
            let pre = load(Stage::Prefill256)?;
            let step = load(Stage::Step512)?;
            let (frame, width) = if let Some(path) = &id_package {
                use riir_infer_ane::{ArtifactPin, PlanWalk, load_model};
                let pin = ArtifactPin {
                    digest: "5935b137ee11c4d9960521e9390ed47d8cce994a067fc2810536d40f2841a3fe"
                        .into(),
                    files: 3,
                    bytes: 63580084,
                };
                let (m, p) = load_model(
                    path,
                    &pin,
                    units,
                    Some("frame_16"),
                    "RIIR_MOSS_CACHE",
                    "riir-infer/moss",
                    "run scripts/moss_id_noise.py",
                    PlanWalk::Verify,
                )?;
                println!("{arm} ID sampler {p:?}");
                (m, 1024)
            } else {
                (load(Stage::Frame16)?, 32)
            };
            let codec = load(Stage::Chunk)?;
            for case in 0..3 {
                let data = fs::read(prompts.join(format!("{case}.bin")))?;
                let valid = u32::from_le_bytes(data[..4].try_into()?) as usize;
                let rows = data[4..4 + 256 * 68]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(i32::from_le_bytes)
                    .collect::<Vec<_>>();
                let codes = generate(&pre, &step, &frame, &rows, valid, &mut initial[case], width)?;
                if arm == "ne" {
                    control_codes.push(codes.clone());
                } else {
                    decode(
                        &codec,
                        &control_codes[case],
                        fs::File::create_new(out.join(format!("replay-{case}.f16")))?,
                    )?;
                }
                println!("{arm} case={case} frames={}", codes.len());
                let base = out.join(format!("{arm}-{case}"));
                let mut file = fs::File::create_new(base.with_extension("codes"))?;
                for row in &codes {
                    for id in row {
                        file.write_all(&id.to_le_bytes())?
                    }
                }
                decode(
                    &codec,
                    &codes,
                    fs::File::create_new(base.with_extension("f16"))?,
                )?;
            }
        }
        Ok(())
    }
    fn generate(
        pre: &LoadedModel,
        step: &LoadedModel,
        frame: &LoadedModel,
        rows: &[i32],
        valid: usize,
        initial: &mut Vec<u16>,
        width: usize,
    ) -> R<Vec<[i32; 16]>> {
        let mut hidden = vec![0; 256 * 768];
        let mut k = vec![0; 144 * 256 * 64];
        let mut v = vec![0; k.len()];
        pre.predict_mixed(
            &[("rows", &[256, 17], I::I32(rows))],
            &mut [
                ("hidden", &[256, 768], O::F16(&mut hidden)),
                ("keys", &[12, 12, 256, 64], O::F16(&mut k)),
                ("values", &[12, 12, 256, 64], O::F16(&mut v)),
            ],
        )?;
        let mut state = hidden[(valid - 1) * 768..valid * 768].to_vec();
        let mut keys = vec![0; 144 * 512 * 64];
        let mut values = vec![0; keys.len()];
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
        let mut seed = 1392;
        let mut extra_seed = 0x1392_0000_0000_0001;
        let mut g = vec![0; 16 * width];
        let mut seen = vec![0; 16 * 1024];
        let settings = [1., 1.25, 25., 0.95, 1.2, 1. / 1.2].map(h);
        let mut codes = Vec::new();
        let mut mask = [h(-30000.); 512];
        mask[..valid].fill(0);
        let names: [String; 16] = std::array::from_fn(|i| format!("noise_{i}"));
        for pos in valid..512 {
            // Preserve the baseline 32 draws per book and the end-token stream.
            for book in g.chunks_exact_mut(width) {
                let (original, extra) = book.split_at_mut(32);
                original.fill_with(|| noise(&mut seed));
                extra.fill_with(|| noise(&mut extra_seed));
            }
            let tg: [u16; 2] = std::array::from_fn(|_| noise(&mut seed));
            let sample = |input: &[u16]| -> R<([u16; 1], [u16; 16])> {
                let mut end = [0];
                let mut sampled = [0; 16];
                let mut inputs: [(&str, &[usize], I<'_>); 20] =
                    std::array::from_fn(|_| ("", &[][..], I::F16(&[])));
                inputs[0] = ("hidden", &[1, 768], I::F16(input));
                inputs[1] = ("seen", &[16, 1024], I::F16(&seen));
                inputs[2] = ("text_gumbel", &[1, 2], I::F16(&tg));
                inputs[3] = ("settings", &[1, 6], I::F16(&settings));
                let count = if width == 32 {
                    inputs[4] = ("gumbel", &[16, 32], I::F16(&g));
                    5
                } else {
                    for (i, book) in g.as_chunks::<1024>().0.iter().enumerate() {
                        inputs[4 + i] = (&names[i], &[1, 1024], I::F16(book));
                    }
                    20
                };
                frame.predict_mixed(
                    &inputs[..count],
                    &mut [
                        ("end", &[1, 1], O::F16(&mut end)),
                        ("codes", &[1, 16], O::F16(&mut sampled)),
                    ],
                )?;
                Ok((end, sampled))
            };
            let (end, sampled) = sample(&state)?;
            if pos == valid {
                if initial.is_empty() {
                    initial.extend_from_slice(&state)
                } else {
                    let (stop, cross) = sample(initial)?;
                    println!(
                        "first frame CPU sampler using NE prefill: end={} codes={:?}",
                        f16::from_bits(stop[0]),
                        cross.map(|x| f16::from_bits(x).to_f32() as i32)
                    );
                }
            }
            match f16::from_bits(end[0]).to_f32() {
                1. if !codes.is_empty() => return Ok(codes),
                0. => {}
                x => return Err(format!("unexpected end flag {x} at {pos}").into()),
            }
            let mut row = [9; 17];
            for (i, id) in sampled.iter().enumerate() {
                let x = f16::from_bits(*id).to_f32();
                if !(0.0..1024.).contains(&x) || x.fract() != 0. {
                    return Err("bad audio code".into());
                }
                row[i + 1] = x as i32;
                seen[i * 1024 + x as usize] = h(1.);
            }
            codes.push(row[1..].try_into()?);
            let angles: [f64; 64] =
                std::array::from_fn(|j| pos as f64 * 10000f64.powf(-((j % 32) as f64) / 32.));
            let cos = angles.map(|x| h(x.cos()));
            let sin = angles.map(|x| h(x.sin()));
            let mut dk = [0; 144 * 64];
            let mut dv = [0; 144 * 64];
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
    fn decode(codec: &LoadedModel, codes: &[[i32; 16]], file: fs::File) -> R<()> {
        let mut writer = std::io::BufWriter::new(file);
        let names = [
            "keys_0", "values_0", "keys_1", "values_1", "keys_2", "values_2", "keys_3", "values_3",
        ];
        let next = names.map(|n| format!("new_{n}"));
        let dims = names.map(|n| match n.as_bytes().last() {
            Some(b'0') => [4, 4, 499, 64],
            Some(b'1') => [2, 4, 799, 64],
            Some(b'2') => [2, 4, 1199, 64],
            _ => [4, 4, 1599, 64],
        });
        let mut cache = dims.map(|s| vec![0; s.iter().product()]);
        let mut target = cache.clone();
        let mut pcm = vec![0; 2 * 46080];
        for (i, chunk) in codes.chunks(12).enumerate() {
            let mut input = [0; 192];
            for (a, b) in input.iter_mut().zip(chunk.as_flattened()) {
                *a = h(*b as f64)
            }
            let past = [h((12 * i) as f64)];
            let mut ins = vec![
                ("codes", &[12, 16][..], I::F16(&input)),
                ("past_frames", &[1, 1][..], I::F16(&past)),
            ];
            let mut outs = vec![("audio", &[2, 46080][..], O::F16(&mut pcm))];
            for (j, buf) in target.iter_mut().enumerate() {
                ins.push((names[j], &dims[j], I::F16(&cache[j])));
                outs.push((&next[j], &dims[j], O::F16(buf)));
            }
            codec.predict_mixed(&ins, &mut outs)?;
            std::mem::swap(&mut cache, &mut target);
            for t in 0..chunk.len() * 3840 {
                for value in [pcm[t], pcm[t + 46080]] {
                    writer.write_all(&value.to_le_bytes())?
                }
            }
        }
        writer.flush()?;
        Ok(())
    }
}

//! After scripts/moss_split.py, pass the original and split package roots.
//! Optional third argument: fixture directory from scripts/moss_prompts.py. No audio quality claim.
#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use riir_infer_ane::{TensorInput as I, TensorOutput as O};
    use std::path::PathBuf;
    let mut args = std::env::args_os().skip(1);
    let original =
        PathBuf::from(args.next().ok_or("missing original")?).join("GlobalDecoder.mlpackage");
    let split = PathBuf::from(args.next().ok_or("missing split")?).join("GlobalDecoder.mlpackage");
    if let Some(dir) = args.next() {
        return replay(&original, &split, &PathBuf::from(dir));
    }
    let mut passed = true;
    let mut table = Vec::new();
    for (function, n, ctx) in [
        ("prefill_128", 128, 0),
        ("step_256", 1, 256),
        ("prefill_256", 256, 0),
        ("prefill_512", 512, 0),
        ("step_512", 1, 512),
        ("step_1024", 1, 1024),
    ] {
        let rows: Vec<i32> = (0..n * 17)
            .map(|i| {
                if i % 17 == 0 {
                    (i * 97 % 16384) as i32
                } else {
                    (i * 73 % 1025) as i32
                }
            })
            .collect();
        let step = ctx != 0;
        let cache = vec![0u16; 12 * 12 * ctx * 64];
        let mask = vec![0u16; ctx];
        let mut reference = None;
        for derived in [false, true] {
            let model = load(&original, &split, derived, function)?;
            let path = &split;
            let shape = [n, 17];
            let gathered_shape = [n, 17, 768];
            let gathered;
            let first = if derived {
                if table.is_empty() {
                    table = read_table(path)?;
                }
                gathered = gather(&rows, &table)?;
                (
                    if step {
                        "var_306_cast_fp16"
                    } else {
                        "var_304_cast_fp16"
                    },
                    &gathered_shape[..],
                    I::F16(&gathered),
                )
            } else {
                (if step { "row" } else { "rows" }, &shape[..], I::I32(&rows))
            };
            let mut inputs = vec![first];
            let dims = [12, 12, ctx, 64];
            let mask_dims = [1, ctx];
            if step {
                inputs.extend([
                    ("key_cache", &dims[..], I::F16(&cache)),
                    ("value_cache", &dims[..], I::F16(&cache)),
                    ("mask", &mask_dims[..], I::F16(&mask)),
                    ("cos", &[1, 64][..], I::F16(&[0x3c00; 64])),
                    ("sin", &[1, 64][..], I::F16(&[0; 64])),
                ]);
            }
            let mut hidden = vec![0u16; n * 768];
            let mut key = vec![0u16; 12 * 12 * n * 64];
            let mut value = vec![0u16; key.len()];
            model.predict_mixed(
                &inputs,
                &mut [
                    ("hidden", &[n, 768], O::F16(&mut hidden)),
                    (
                        if step { "key" } else { "keys" },
                        &[12, 12, n, 64],
                        O::F16(&mut key),
                    ),
                    (
                        if step { "value" } else { "values" },
                        &[12, 12, n, 64],
                        O::F16(&mut value),
                    ),
                ],
            )?;
            let outputs = [hidden, key, value];
            for buf in &outputs {
                if !buf.iter().any(|v| v & 0x7fff != 0) || buf.iter().any(|v| v & 0x7c00 == 0x7c00)
                {
                    return Err("silent or nonfinite tensor".into());
                }
            }
            if let Some(previous) = reference.as_ref() {
                let equal = previous == &outputs;
                println!("{function} bit_equal={equal}");
                passed &= equal;
            }
            reference = Some(outputs);
        }
    }
    if !passed {
        return Err("placement or parity failed".into());
    }
    Ok(())
}

// Offset schedule from the pinned export: one text partition followed
// by sixteen audio partitions (1024 codes and one padding ID each).
#[cfg(target_os = "macos")]
fn gather(rows: &[i32], table: &[u16]) -> Result<Vec<u16>, &'static str> {
    if rows.is_empty() || !rows.len().is_multiple_of(17) {
        return Err("incomplete token row");
    }
    let mut out = Vec::with_capacity(rows.len() * 768);
    for row in rows.as_chunks::<17>().0 {
        for (column, &id) in row.iter().enumerate() {
            let (offset, limit) = if column == 0 {
                (0, 16384)
            } else {
                (16384 + (column - 1) * 1025, 1025)
            };
            if !(0..limit).contains(&id) {
                return Err("invalid token");
            }
            let start = (offset + id as usize) * 768;
            out.extend_from_slice(
                table
                    .get(start..start + 768)
                    .ok_or("short embedding table")?,
            );
        }
    }
    Ok(out)
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn token_boundaries() {
    assert_eq!(gather(&[0; 16], &[]), Err("incomplete token row"));
    for id in [-1, 16384] {
        let mut row = [0; 17];
        row[0] = id;
        assert_eq!(gather(&row, &[]), Err("invalid token"));
    }
    let mut row = [0; 17];
    row[1] = 1025;
    assert_eq!(gather(&row, &[0; 768]), Err("invalid token"));
    row[1] = 1024;
    assert_eq!(gather(&row, &[0; 768]), Err("short embedding table"));
}
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("requires macOS");
    std::process::exit(2)
}

#[cfg(target_os = "macos")]
type R<T> = Result<T, Box<dyn std::error::Error>>;
#[cfg(target_os = "macos")]
use std::path::Path;
#[cfg(target_os = "macos")]
fn load(
    original: &Path,
    split: &Path,
    derived: bool,
    function: &str,
) -> R<riir_infer_ane::LoadedModel> {
    use riir_infer_ane::{ArtifactPin, ComputeUnits, PlanWalk, load_model};
    let (path, digest, bytes) = if derived {
        (
            split,
            "6d5fa664df77899323c078cfa9290c4449cb26de3a3faa56ce315f685bdd01f3",
            222262890,
        )
    } else {
        (
            original,
            "2c850a49245a3c3acf25036bee6e65354e60e671c853f948363d780b8b8c61a9",
            222272622,
        )
    };
    let (model, placement) = load_model(
        path,
        &ArtifactPin {
            digest: digest.into(),
            files: 3,
            bytes,
        },
        ComputeUnits::CpuAndNe,
        Some(function),
        "RIIR_MOSS_CACHE",
        "riir-infer/moss",
        "run scripts/moss_split.py",
        PlanWalk::Verify,
    )?;
    println!("{function} split={derived} {placement:?}");
    if derived && (!placement.passes()) {
        return Err("split placement failed".into());
    }
    Ok(model)
}
#[cfg(target_os = "macos")]
fn read_table(path: &Path) -> R<Vec<u16>> {
    let mut table = Vec::new();
    use std::io::{Read, Seek, SeekFrom};
    let mut weights = std::fs::File::open(path.join("Data/com.apple.CoreML/weights/weight.bin"))?;
    weights.seek(SeekFrom::Start(320))?;
    let mut bytes = vec![0; 32784 * 1536];
    weights.read_exact(&mut bytes)?;
    table.extend(
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes),
    );
    Ok(table)
}

// Optional third argument: directory generated by scripts/moss_prompts.py.
// Each arm feeds its own cache back. Teacher forcing fixes only the next code row.
#[cfg(target_os = "macos")]
fn replay(original: &Path, split: &Path, dir: &Path) -> R<()> {
    use riir_infer_ane::{TensorInput as I, TensorOutput as O, verify_dir_digest};
    verify_dir_digest(
        dir,
        "60ee74ec41f54431faa8ef08e32023439ce3d787d05c3c5e5b53c888faa795fb",
        5,
        137220,
        "regenerate with scripts/moss_prompts.py",
    )?;
    let mut reference = Vec::new();
    for derived in [false, true] {
        let prefill = load(original, split, derived, "prefill_256")?;
        let step = load(original, split, derived, "step_256")?;
        let table = if derived {
            read_table(split)?
        } else {
            Vec::new()
        };
        for case in 0..5 {
            let fixture = std::fs::read(dir.join(format!("{case}.bin")))?;
            let mut data = fixture.as_slice();
            let valid =
                u32::from_le_bytes(data.split_off(..4).ok_or("short length")?.try_into()?) as usize;
            if !(129..=244).contains(&valid) {
                return Err("invalid length".into());
            }
            let mut keys = vec![0; 144 * 256 * 64];
            let mut values = vec![0; keys.len()];
            for tick in 0..=12 {
                let first = tick == 0;
                let n = if first { 256 } else { 1 };
                let rows: Vec<i32> = data
                    .split_off(..n * 68)
                    .ok_or("short rows")?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(i32::from_le_bytes)
                    .collect();
                let gathered;
                let dims = [n, 17];
                let wide = [n, 17, 768];
                let input = if derived {
                    gathered = gather(&rows, &table)?;
                    (
                        if first {
                            "var_304_cast_fp16"
                        } else {
                            "var_306_cast_fp16"
                        },
                        &wide[..],
                        I::F16(&gathered),
                    )
                } else {
                    (if first { "rows" } else { "row" }, &dims[..], I::I32(&rows))
                };
                let mut inputs = vec![input];
                let params;
                if !first {
                    params = data
                        .split_off(..768)
                        .ok_or("short rotary inputs")?
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .copied()
                        .map(u16::from_le_bytes)
                        .collect::<Vec<_>>();
                    inputs.extend([
                        ("key_cache", &[12, 12, 256, 64][..], I::F16(&keys)),
                        ("value_cache", &[12, 12, 256, 64][..], I::F16(&values)),
                        ("mask", &[1, 256][..], I::F16(&params[128..])),
                        ("cos", &[1, 64][..], I::F16(&params[..64])),
                        ("sin", &[1, 64][..], I::F16(&params[64..128])),
                    ]);
                }
                let mut hidden = vec![0; n * 768];
                let mut k = vec![0; 144 * n * 64];
                let mut v = vec![0; k.len()];
                let model = if first { &prefill } else { &step };
                model.predict_mixed(
                    &inputs,
                    &mut [
                        ("hidden", &[n, 768], O::F16(&mut hidden)),
                        (
                            if first { "keys" } else { "key" },
                            &[12, 12, n, 64],
                            O::F16(&mut k),
                        ),
                        (
                            if first { "values" } else { "value" },
                            &[12, 12, n, 64],
                            O::F16(&mut v),
                        ),
                    ],
                )?;
                // Counterfactuals: remove the prompt at tick one, then remove
                // only the eleven appended frames at tick twelve.
                if tick == 1 || tick == 12 {
                    let mut empty_keys = keys.clone();
                    let mut empty_values = values.clone();
                    let from = if tick == 1 { 0 } else { valid };
                    for cache in [&mut empty_keys, &mut empty_values] {
                        for head in cache.as_chunks_mut::<{ 256 * 64 }>().0 {
                            head[from * 64..].fill(0);
                        }
                    }
                    inputs[1].2 = I::F16(&empty_keys);
                    inputs[2].2 = I::F16(&empty_values);
                    let mut control = vec![0; 768];
                    model.predict_mixed(
                        &inputs,
                        &mut [("hidden", &[1, 768], O::F16(&mut control))],
                    )?;
                    if control == hidden || control.iter().any(|x| x & 0x7c00 == 0x7c00) {
                        return Err(format!("cache control failed case={case} tick={tick}").into());
                    }
                }
                let output = [hidden, k, v];
                if output.iter().any(|a| {
                    a.iter().all(|x| x & 0x7fff == 0) || a.iter().any(|x| x & 0x7c00 == 0x7c00)
                }) {
                    return Err(format!("nonfinite or silent case={case} tick={tick}").into());
                }
                if derived && reference[case * 13 + tick] != output {
                    return Err(format!("drift case={case} tick={tick}").into());
                }
                for (cache, source) in [(&mut keys, &output[1]), (&mut values, &output[2])] {
                    let count = if first { valid } else { 1 };
                    let pos = if first { 0 } else { valid + tick - 1 };
                    for (head, src) in cache
                        .as_chunks_mut::<{ 256 * 64 }>()
                        .0
                        .iter_mut()
                        .zip(source.chunks_exact(n * 64))
                    {
                        head[pos * 64..(pos + count) * 64].copy_from_slice(&src[..count * 64]);
                    }
                }
                if !derived {
                    reference.push(output);
                }
            }
            if !data.is_empty() {
                return Err("extra fixture bytes".into());
            }
            println!("case={case} valid={valid} split={derived} steps=12");
        }
    }
    println!("PASS: five prefills and sixty cached steps, exact hidden/key/value bits");
    Ok(())
}

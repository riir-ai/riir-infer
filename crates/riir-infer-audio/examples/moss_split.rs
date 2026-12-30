//! After scripts/moss_split.py, pass the original and split package roots.
//! Structural parity on synthetic token rows, never a speech quality result.
#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use riir_infer_ane::{
        ArtifactPin, ComputeUnits, PlanWalk, TensorInput as I, TensorOutput as O, load_model,
    };
    use std::path::PathBuf;
    let mut args = std::env::args_os().skip(1);
    let original =
        PathBuf::from(args.next().ok_or("missing original")?).join("GlobalDecoder.mlpackage");
    let split = PathBuf::from(args.next().ok_or("missing split")?).join("GlobalDecoder.mlpackage");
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
            let (path, digest, bytes) = if derived {
                (
                    &split,
                    "6d5fa664df77899323c078cfa9290c4449cb26de3a3faa56ce315f685bdd01f3",
                    222262890,
                )
            } else {
                (
                    &original,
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
            if derived {
                passed &= placement.passes();
            }
            let shape = [n, 17];
            let gathered_shape = [n, 17, 768];
            let gathered;
            let first = if derived {
                if table.is_empty() {
                    use std::io::{Read, Seek, SeekFrom};
                    let mut weights =
                        std::fs::File::open(path.join("Data/com.apple.CoreML/weights/weight.bin"))?;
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

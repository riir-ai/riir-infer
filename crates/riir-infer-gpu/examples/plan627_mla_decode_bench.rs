//! Plan 627 — decode perf cell for the Metal absorbed MLA kernel at the
//! GLM-5.3 geometry (64 heads, d_h 256, d_c 512, v_h 256, no rope).
//!
//! Per cache length: buffers are uploaded once, then each step is one command
//! buffer (encode, commit, wait) — the decode-loop posture. Prints per-step
//! wall time (median, p10, p90 over `--reps`) and two bandwidths:
//! - unique: W_UK + W_UV + the latent cache read once, over the median time
//!   (the roofline-comparable figure);
//! - issued: the bytes the kernel actually reads (each head group's
//!   threadgroups read the latent cache twice: scoring and accumulation).
//!
//! ```sh
//! cargo build -p riir-infer-gpu --release --features mla_metal_decode \
//!   --example plan627_mla_decode_bench
//! plan627_mla_decode_bench --seqs 4096,65536,1048576 --reps 20
//! ```

#[cfg(all(feature = "mla_metal_decode", target_os = "macos"))]
fn main() -> Result<(), String> {
    bench::run()
}

#[cfg(not(all(feature = "mla_metal_decode", target_os = "macos")))]
fn main() {
    eprintln!("plan627_mla_decode_bench needs --features mla_metal_decode on macOS");
    std::process::exit(2);
}

#[cfg(all(feature = "mla_metal_decode", target_os = "macos"))]
mod bench {
    use std::time::Instant;

    use metal::foreign_types::ForeignType;
    use metal::{Buffer, Device, MTLResourceOptions};
    use riir_infer_gpu::{
        MlaCacheElement,
        MLA_DECODE_HEAD_GROUP, MetalMlaDecodeAbsorbed, MlaDecodeBuffers, MlaDecodePartials,
        MlaDecodeShape,
    };

    const N_HEADS: usize = 64;
    const HEAD_DIM: usize = 256;
    const LATENT_DIM: usize = 512;
    const VALUE_DIM: usize = 256;
    const WARMUP: usize = 3;

    struct Options {
        seqs: Vec<usize>,
        reps: usize,
        cache: MlaCacheElement,
    }

    fn parse_options() -> Result<Options, String> {
        let mut options = Options {
            seqs: vec![4096, 16_384, 65_536, 262_144, 1_048_576],
            reps: 20,
            cache: MlaCacheElement::F32,
        };
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let value = args.next().ok_or(format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--seqs" => {
                    options.seqs = value
                        .split(',')
                        .map(|seq| seq.trim().parse::<usize>().map_err(|error| format!("--seqs {seq}: {error}")))
                        .collect::<Result<_, _>>()?;
                }
                "--cache" => {
                    options.cache = parse_cache(&value)?;
                }
                "--reps" => {
                    options.reps = value.parse().map_err(|error| format!("--reps: {error}"))?;
                }
                other => return Err(format!("unknown flag {other}")),
            }
        }
        if options.reps == 0 || options.seqs.is_empty() {
            return Err("need --reps > 0 and at least one --seqs entry".into());
        }
        Ok(options)
    }

    /// Deterministic uniform `[-amp, amp)` written straight into a shared
    /// buffer (a fixture, not a sampler).
    fn filled_buffer(device: &Device, elements: usize, seed: u64, amp: f32) -> Buffer {
        let buffer = device.new_buffer(
            (elements.max(1) * std::mem::size_of::<f32>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let values = unsafe { std::slice::from_raw_parts_mut(buffer.contents() as *mut f32, elements) };
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        for value in values.iter_mut() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *value = ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp;
        }
        buffer
    }

    fn parse_cache(name: &str) -> Result<MlaCacheElement, String> {
        match name.trim() {
            "f32" => Ok(MlaCacheElement::F32),
            #[cfg(feature = "mla_metal_f16_cache")]
            "f16" => Ok(MlaCacheElement::F16),
            other => Err(format!("--cache {other}: expected f32 (or f16 with mla_metal_f16_cache)")),
        }
    }

    /// The fixture of [`filled_buffer`] stored as `cache` elements.
    fn cache_buffer(device: &Device, cache: MlaCacheElement, elements: usize, seed: u64) -> Buffer {
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let values: Vec<f32> = (0..elements)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
            })
            .collect();
        cache.upload(device, &values)
    }

    fn empty_buffer(device: &Device, elements: usize) -> Buffer {
        device.new_buffer(
            (elements.max(1) * std::mem::size_of::<f32>()) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn percentile(sorted: &[f64], fraction: f64) -> f64 {
        let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
        sorted[index.min(sorted.len() - 1)]
    }

    pub fn run() -> Result<(), String> {
        let options = parse_options()?;
        let device = Device::system_default().ok_or("no Metal device")?;
        let kernel = MetalMlaDecodeAbsorbed::new_with_device_and_cache(device.as_ptr() as usize, options.cache)?;
        let queue = device.new_command_queue();
        println!(
            "P627_MLA_BENCH device={} reps={} cache={:?}",
            device.name(),
            options.reps,
            options.cache
        );

        let weight_amp = 1.0 / (LATENT_DIM as f32).sqrt();
        let q_content = filled_buffer(&device, N_HEADS * HEAD_DIM, 1, 1.0);
        let q_rope = empty_buffer(&device, 0);
        let w_uk = filled_buffer(&device, N_HEADS * HEAD_DIM * LATENT_DIM, 2, weight_amp);
        let w_uv = filled_buffer(&device, N_HEADS * VALUE_DIM * LATENT_DIM, 3, weight_amp);
        let out = empty_buffer(&device, N_HEADS * VALUE_DIM);
        let q_absorbed = empty_buffer(&device, N_HEADS * LATENT_DIM);
        let weight_bytes = ((N_HEADS * (HEAD_DIM + VALUE_DIM) * LATENT_DIM) * 4) as f64;

        for &seq_len in &options.seqs {
            let shape = MlaDecodeShape {
                n_heads: N_HEADS,
                head_dim: HEAD_DIM,
                latent_dim: LATENT_DIM,
                rope_dim: 0,
                value_dim: VALUE_DIM,
                seq_len,
            };
            shape.validate()?;
            let latent_cache = cache_buffer(&device, options.cache, seq_len * LATENT_DIM, 4 + seq_len as u64);
            let rope_cache = empty_buffer(&device, 0);
            let scores = empty_buffer(&device, N_HEADS * seq_len);
            let buffers = MlaDecodeBuffers {
                q_content: &q_content,
                q_rope: &q_rope,
                w_uk: &w_uk,
                w_uv: &w_uv,
                latent_cache: &latent_cache,
                rope_cache: &rope_cache,
                scores: &scores,
                out: &out,
                q_absorbed: &q_absorbed,
            };
            let n_splits = shape.split_count();
            let partial_max = empty_buffer(&device, N_HEADS * n_splits);
            let partial_sum = empty_buffer(&device, N_HEADS * n_splits);
            let partial_latent = empty_buffer(&device, N_HEADS * n_splits * LATENT_DIM);
            let partials = MlaDecodePartials {
                max: &partial_max,
                sum: &partial_sum,
                latent: &partial_latent,
            };

            let step = || -> Result<f64, String> {
                let started = Instant::now();
                let command_buffer = queue.new_command_buffer();
                let encoder = command_buffer.new_compute_command_encoder();
                let encoded = kernel.encode(encoder, &buffers, &partials, &shape, n_splits);
                encoder.end_encoding();
                encoded?;
                command_buffer.commit();
                command_buffer.wait_until_completed();
                match command_buffer.status() {
                    metal::MTLCommandBufferStatus::Completed => Ok(started.elapsed().as_secs_f64()),
                    status => Err(format!("command buffer ended {status:?}")),
                }
            };
            for _ in 0..WARMUP {
                step()?;
            }
            let mut times = (0..options.reps).map(|_| step()).collect::<Result<Vec<f64>, String>>()?;
            times.sort_by(f64::total_cmp);
            let median = percentile(&times, 0.5);
            let latent_bytes = (seq_len * LATENT_DIM * options.cache.size()) as f64;
            let unique_gbps = (weight_bytes + latent_bytes) / median / 1e9;
            let head_groups = (N_HEADS / MLA_DECODE_HEAD_GROUP) as f64;
            let issued_gbps = (weight_bytes + 2.0 * head_groups * latent_bytes) / median / 1e9;
            println!(
                "P627_MLA_BENCH seq={seq_len} splits={n_splits} median_ms={:.3} p10_ms={:.3} p90_ms={:.3} unique_GBps={unique_gbps:.1} issued_GBps={issued_gbps:.1}",
                median * 1e3,
                percentile(&times, 0.1) * 1e3,
                percentile(&times, 0.9) * 1e3,
            );
        }
        Ok(())
    }
}

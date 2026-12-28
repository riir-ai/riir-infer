//! Plan 627 — chunk-prefill perf cell for the Metal absorbed MLA prefill
//! kernel at the GLM-5.3 geometry (64 heads, d_h 256, d_c 512, v_h 256, no
//! rope), against the alternative on the same GPU: the landed decode kernel
//! dispatched once per chunk row (each at its causal length) in one command
//! buffer.
//!
//! Per prefix length: buffers are uploaded once, then each timed step is one
//! command buffer for the whole chunk. Prints median / p10 / p90 ms per
//! chunk over `--reps`, chunk tokens/s, and the attention GFLOP/s
//! (2 FLOP per multiply-add over absorb, scores, accumulation and W_UV).
//!
//! ```sh
//! cargo build -p riir-infer-gpu --release \
//!   --features mla_metal_prefill,mla_metal_decode --example plan627_mla_prefill_bench
//! plan627_mla_prefill_bench --chunk 512 --prefixes 0,4096,16384,65536 --reps 10
//! ```

#[cfg(all(feature = "mla_metal_prefill", feature = "mla_metal_decode", target_os = "macos"))]
fn main() -> Result<(), String> {
    bench::run()
}

#[cfg(not(all(feature = "mla_metal_prefill", feature = "mla_metal_decode", target_os = "macos")))]
fn main() {
    eprintln!("plan627_mla_prefill_bench needs --features mla_metal_prefill,mla_metal_decode on macOS");
    std::process::exit(2);
}

#[cfg(all(feature = "mla_metal_prefill", feature = "mla_metal_decode", target_os = "macos"))]
mod bench {
    use std::time::Instant;

    use metal::foreign_types::ForeignType;
    use metal::{Buffer, CommandQueue, ComputeCommandEncoderRef, Device, MTLResourceOptions};
    use riir_infer_gpu::{
        MlaCacheElement,
        MetalMlaDecodeAbsorbed, MetalMlaPrefillAbsorbed, MlaDecodeBuffers, MlaDecodePartials,
        MlaDecodeShape, MlaPrefillBuffers, MlaPrefillShape,
    };

    const N_HEADS: usize = 64;
    const HEAD_DIM: usize = 256;
    const LATENT_DIM: usize = 512;
    const VALUE_DIM: usize = 256;
    const WARMUP: usize = 2;

    struct Options {
        chunk: usize,
        prefixes: Vec<usize>,
        reps: usize,
        cache: MlaCacheElement,
        arms: Vec<String>,
    }

    fn parse_options() -> Result<Options, String> {
        let mut options = Options {
            chunk: 512,
            prefixes: vec![0, 4096, 16_384, 65_536],
            reps: 10,
            cache: MlaCacheElement::F32,
            arms: vec!["prefill".into(), "decode-loop".into()],
        };
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let value = args.next().ok_or(format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--chunk" => {
                    options.chunk = value.parse().map_err(|error| format!("--chunk: {error}"))?;
                }
                "--prefixes" => {
                    options.prefixes = value
                        .split(',')
                        .map(|prefix| {
                            prefix
                                .trim()
                                .parse::<usize>()
                                .map_err(|error| format!("--prefixes {prefix}: {error}"))
                        })
                        .collect::<Result<_, _>>()?;
                }
                "--cache" => {
                    options.cache = parse_cache(&value)?;
                }
                "--reps" => {
                    options.reps = value.parse().map_err(|error| format!("--reps: {error}"))?;
                }
                "--arms" => {
                    options.arms = value.split(',').map(|arm| arm.trim().to_string()).collect();
                    if let Some(bad) = options
                        .arms
                        .iter()
                        .find(|arm| !matches!(arm.as_str(), "prefill" | "decode-loop"))
                    {
                        return Err(format!("--arms {bad}: expected prefill or decode-loop"));
                    }
                }
                other => return Err(format!("unknown flag {other}")),
            }
        }
        if options.reps == 0 || options.chunk == 0 || options.prefixes.is_empty() || options.arms.is_empty() {
            return Err("need --reps > 0, --chunk > 0, and at least one --prefixes and --arms entry".into());
        }
        Ok(options)
    }

    /// Deterministic uniform `[-amp, amp)` written straight into a shared
    /// buffer (a fixture, not a sampler).
    fn filled_buffer(device: &Device, elements: usize, seed: u64, amp: f32) -> Buffer {
        let buffer = empty_buffer(device, elements);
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

    fn time_steps(
        queue: &CommandQueue,
        reps: usize,
        encode: &dyn Fn(&ComputeCommandEncoderRef) -> Result<(), String>,
    ) -> Result<Vec<f64>, String> {
        let step = || -> Result<f64, String> {
            let started = Instant::now();
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            let encoded = encode(encoder);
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
        let mut times = (0..reps).map(|_| step()).collect::<Result<Vec<f64>, String>>()?;
        times.sort_by(f64::total_cmp);
        Ok(times)
    }

    pub fn run() -> Result<(), String> {
        let options = parse_options()?;
        let device = Device::system_default().ok_or("no Metal device")?;
        let device_ptr = device.as_ptr() as usize;
        let prefill = MetalMlaPrefillAbsorbed::new_with_device_and_cache(device_ptr, options.cache)?;
        let decode = MetalMlaDecodeAbsorbed::new_with_device_and_cache(device_ptr, options.cache)?;
        let queue = device.new_command_queue();
        let chunk = options.chunk;
        println!(
            "P627_MLA_PREFILL_BENCH device={} chunk={chunk} reps={} cache={:?}",
            device.name(),
            options.reps,
            options.cache
        );

        let weight_amp = 1.0 / (LATENT_DIM as f32).sqrt();
        let rows = chunk * N_HEADS;
        let q_content = filled_buffer(&device, rows * HEAD_DIM, 1, 1.0);
        let empty = empty_buffer(&device, 0);
        let w_uk = filled_buffer(&device, N_HEADS * HEAD_DIM * LATENT_DIM, 2, weight_amp);
        let w_uv = filled_buffer(&device, N_HEADS * VALUE_DIM * LATENT_DIM, 3, weight_amp);
        let out = empty_buffer(&device, rows * VALUE_DIM);
        let q_absorbed = empty_buffer(&device, rows * LATENT_DIM);
        // The decode loop reads row t's queries from its own buffer (its
        // `encode` binds whole buffers).
        let row_queries: Vec<Buffer> = (0..chunk)
            .map(|row| filled_buffer(&device, N_HEADS * HEAD_DIM, 100 + row as u64, 1.0))
            .collect();

        for &prefix_len in &options.prefixes {
            let shape = MlaPrefillShape {
                n_heads: N_HEADS,
                head_dim: HEAD_DIM,
                latent_dim: LATENT_DIM,
                rope_dim: 0,
                value_dim: VALUE_DIM,
                n_queries: chunk,
                prefix_len,
            };
            shape.validate()?;
            let cache_len = shape.cache_len();
            let latent_cache = cache_buffer(&device, options.cache, cache_len * LATENT_DIM, 4 + prefix_len as u64);
            // Keys attended over the chunk: Σ_t (prefix + t + 1).
            let keys = (chunk * prefix_len + chunk * (chunk + 1) / 2) as f64;
            let per_row = (2 * (HEAD_DIM + VALUE_DIM) * LATENT_DIM) as f64;
            let flops = N_HEADS as f64 * (chunk as f64 * per_row + keys * 4.0 * LATENT_DIM as f64);

            for arm in &options.arms {
                let times = match arm.as_str() {
                    "prefill" => {
                        let buffers = MlaPrefillBuffers {
                            q_content: &q_content,
                            q_rope: &empty,
                            w_uk: &w_uk,
                            w_uv: &w_uv,
                            latent_cache: &latent_cache,
                            rope_cache: &empty,
                            out: &out,
                            q_absorbed: &q_absorbed,
                        };
                        time_steps(&queue, options.reps, &|encoder| {
                            prefill.encode(encoder, &buffers, &shape)
                        })?
                    }
                    _ => {
                        let max_shape = MlaDecodeShape {
                            n_heads: N_HEADS,
                            head_dim: HEAD_DIM,
                            latent_dim: LATENT_DIM,
                            rope_dim: 0,
                            value_dim: VALUE_DIM,
                            seq_len: cache_len,
                        };
                        let max_splits = max_shape.split_count();
                        let scores = empty_buffer(&device, N_HEADS * cache_len);
                        let decode_out = empty_buffer(&device, N_HEADS * VALUE_DIM);
                        let decode_q_absorbed = empty_buffer(&device, N_HEADS * LATENT_DIM);
                        let partial_max = empty_buffer(&device, N_HEADS * max_splits);
                        let partial_sum = empty_buffer(&device, N_HEADS * max_splits);
                        let partial_latent = empty_buffer(&device, N_HEADS * max_splits * LATENT_DIM);
                        let partials = MlaDecodePartials {
                            max: &partial_max,
                            sum: &partial_sum,
                            latent: &partial_latent,
                        };
                        time_steps(&queue, options.reps, &|encoder| {
                            for (row, q_row) in row_queries.iter().enumerate() {
                                let row_shape = MlaDecodeShape {
                                    seq_len: prefix_len + row + 1,
                                    ..max_shape
                                };
                                let buffers = MlaDecodeBuffers {
                                    q_content: q_row,
                                    q_rope: &empty,
                                    w_uk: &w_uk,
                                    w_uv: &w_uv,
                                    latent_cache: &latent_cache,
                                    rope_cache: &empty,
                                    scores: &scores,
                                    out: &decode_out,
                                    q_absorbed: &decode_q_absorbed,
                                };
                                decode.encode(encoder, &buffers, &partials, &row_shape, row_shape.split_count())?;
                            }
                            Ok(())
                        })?
                    }
                };
                let median = percentile(&times, 0.5);
                println!(
                    "P627_MLA_PREFILL_BENCH arm={arm} prefix={prefix_len} median_ms={:.3} p10_ms={:.3} p90_ms={:.3} tok_per_s={:.0} attn_GFLOPs={:.1}",
                    median * 1e3,
                    percentile(&times, 0.1) * 1e3,
                    percentile(&times, 0.9) * 1e3,
                    chunk as f64 / median,
                    flops / median / 1e9,
                );
            }
        }
        Ok(())
    }
}

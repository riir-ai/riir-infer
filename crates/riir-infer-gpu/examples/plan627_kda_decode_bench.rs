//! Plan 627 / Issue 1388 — decode perf cell for one glm5 KDA layer on
//! Metal: hidden 4096, 64 heads × 128, conv 4, f32 weights. Each timed step
//! is one command buffer (four passes) for one token; the state carries
//! across steps as in decode. Prints the bandwidth over the layer's weight
//! bytes + 2 × state bytes (Issue 1388's bar).
//!
//! `--prefill T` adds the Issue 1389 cell: a T-token chunk through
//! `encode_prefill` against the decode loop over the same T tokens (T decode
//! steps recorded into one command buffer, the loop's best case), both from
//! a reset state; the last token's outputs are cross-checked.
//!
//! ```sh
//! cargo build -p riir-infer-gpu --release --features kda_metal_decode \
//!   --example plan627_kda_decode_bench
//! plan627_kda_decode_bench --reps 50 --prefill 512
//! ```

#[cfg(all(feature = "kda_metal_decode", target_os = "macos"))]
fn main() -> Result<(), String> {
    bench::run()
}

#[cfg(not(all(feature = "kda_metal_decode", target_os = "macos")))]
fn main() {
    eprintln!("plan627_kda_decode_bench needs --features kda_metal_decode on macOS");
    std::process::exit(2);
}

#[cfg(all(feature = "kda_metal_decode", target_os = "macos"))]
mod bench {
    use std::time::Instant;

    use metal::foreign_types::ForeignType;
    use metal::{Device, MTLResourceOptions};
    use riir_infer_gpu::{KdaDecodeShape, KdaDecodeWeights, MetalKdaDecode};

    const WARMUP: usize = 5;

    fn fill(n: usize, seed: u64, amp: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn percentile(sorted: &[f64], fraction: f64) -> f64 {
        sorted[((sorted.len() - 1) as f64 * fraction).round() as usize]
    }

    pub fn run() -> Result<(), String> {
        let mut reps = 50usize;
        let mut prefill = 0usize;
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let value = args.next().ok_or(format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--reps" => reps = value.parse().map_err(|error| format!("--reps: {error}"))?,
                "--prefill" => {
                    prefill = value.parse().map_err(|error| format!("--prefill: {error}"))?
                }
                other => return Err(format!("unknown flag {other}")),
            }
        }
        if reps == 0 {
            return Err("--reps must be > 0".into());
        }
        let shape = KdaDecodeShape {
            hidden: 4096,
            n_heads: 64,
            head_dim: 128,
            conv_kernel: 4,
            gate_bound: -5.0,
            alpha_eps: 1e-5,
            rms_eps: 1e-5,
        };
        let (d, p, dk, h, ks) = (4096usize, 64 * 128usize, 128usize, 64usize, 4usize);
        let inv = 1.0 / (d as f32).sqrt();
        let host = [
            fill(p * d, 1, inv),
            fill(p * d, 2, inv),
            fill(p * d, 3, inv),
            fill(p * ks, 4, 0.5),
            fill(p * ks, 5, 0.5),
            fill(p * ks, 6, 0.5),
            fill(h, 7, 1.0),
            fill(dk * d, 8, inv),
            fill(p * dk, 9, 0.3),
            fill(p, 10, 1.0),
            fill(h * d, 11, inv),
            fill(p * d, 12, inv),
            fill(dk, 13, 1.0),
            fill(d * p, 14, 1.0 / (p as f32).sqrt()),
        ];
        let device = Device::system_default().ok_or("no Metal device")?;
        let kernel = MetalKdaDecode::new_with_device(device.as_ptr() as usize)?;
        let layer = kernel.upload_layer(
            &shape,
            &KdaDecodeWeights {
                q_proj: &host[0],
                k_proj: &host[1],
                v_proj: &host[2],
                q_conv: &host[3],
                k_conv: &host[4],
                v_conv: &host[5],
                a_log: &host[6],
                f_a_proj: &host[7],
                f_b_proj: &host[8],
                dt_bias: &host[9],
                beta_proj: &host[10],
                g_proj: &host[11],
                o_norm: &host[12],
                o_proj: &host[13],
            },
        )?;
        drop(host);
        let queue = device.new_command_queue();
        let shared = MTLResourceOptions::StorageModeShared;
        let inputs: Vec<metal::Buffer> = (0..16)
            .map(|batch| {
                let x = fill(d, 100 + batch, 1.0);
                device.new_buffer_with_data(x.as_ptr() as *const _, (d * 4) as u64, shared)
            })
            .collect();
        let out = device.new_buffer((d * 4) as u64, shared);
        let mut next = 0usize;
        let mut step = || -> Result<f64, String> {
            next = (next + 1) % inputs.len();
            let started = Instant::now();
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            let encoded = kernel.encode(encoder, &layer, &inputs[next], &out);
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
        let median = percentile(&times, 0.5);
        let bytes = (shape.weight_bytes() + 2 * shape.state_bytes()) as f64;
        // SAFETY: shared buffer of d f32, read after the last step completed.
        let output = unsafe { std::slice::from_raw_parts(out.contents() as *const f32, d) };
        if output.iter().any(|value| !value.is_finite()) {
            return Err("non-finite layer output".into());
        }
        println!(
            "P627_KDA_BENCH device={} reps={reps} weight_MB={:.1} state_MB={:.1} median_ms={:.3} p10_ms={:.3} p90_ms={:.3} GBps={:.1} layers34_ms={:.2}",
            device.name(),
            shape.weight_bytes() as f64 / 1e6,
            shape.state_bytes() as f64 / 1e6,
            median * 1e3,
            percentile(&times, 0.1) * 1e3,
            percentile(&times, 0.9) * 1e3,
            bytes / median / 1e9,
            34.0 * median * 1e3,
        );
        if prefill > 0 {
            prefill_cell(&device, &queue, &kernel, &layer, d, prefill, reps.min(10))?;
        }
        Ok(())
    }

    /// Times `tokens` tokens through the chunked prefill and through the
    /// decode loop, each rep from a reset state.
    fn prefill_cell(
        device: &Device,
        queue: &metal::CommandQueue,
        kernel: &MetalKdaDecode,
        layer: &riir_infer_gpu::MetalKdaLayer,
        d: usize,
        tokens: usize,
        reps: usize,
    ) -> Result<(), String> {
        let shared = MTLResourceOptions::StorageModeShared;
        let rows = fill(tokens * d, 500, 1.0);
        let chunk = device.new_buffer_with_data(rows.as_ptr() as *const _, (rows.len() * 4) as u64, shared);
        let token_inputs: Vec<metal::Buffer> = rows
            .chunks_exact(d)
            .map(|row| device.new_buffer_with_data(row.as_ptr() as *const _, (d * 4) as u64, shared))
            .collect();
        let chunk_out = device.new_buffer((rows.len() * 4) as u64, shared);
        let token_out = device.new_buffer((d * 4) as u64, shared);
        let buffers = kernel.prefill_buffers(layer.shape(), tokens)?;
        let timed = |record: &dyn Fn(&metal::ComputeCommandEncoderRef) -> Result<(), String>| -> Result<f64, String> {
            MetalKdaDecode::reset(layer);
            let started = Instant::now();
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            let encoded = record(encoder);
            encoder.end_encoding();
            encoded?;
            command_buffer.commit();
            command_buffer.wait_until_completed();
            match command_buffer.status() {
                metal::MTLCommandBufferStatus::Completed => Ok(started.elapsed().as_secs_f64()),
                status => Err(format!("command buffer ended {status:?}")),
            }
        };
        let prefill = |encoder: &metal::ComputeCommandEncoderRef| {
            kernel.encode_prefill(encoder, layer, &buffers, &chunk, &chunk_out, tokens)
        };
        let decode_loop = |encoder: &metal::ComputeCommandEncoderRef| {
            token_inputs
                .iter()
                .try_for_each(|input| kernel.encode(encoder, layer, input, &token_out))
        };
        let measure = |record: &dyn Fn(&metal::ComputeCommandEncoderRef) -> Result<(), String>| -> Result<f64, String> {
            timed(record)?;
            let mut times = (0..reps).map(|_| timed(record)).collect::<Result<Vec<f64>, String>>()?;
            times.sort_by(f64::total_cmp);
            Ok(percentile(&times, 0.5))
        };
        let decode_s = measure(&decode_loop)?;
        // SAFETY: shared buffer of d f32, read after the last loop completed.
        let loop_last = unsafe { std::slice::from_raw_parts(token_out.contents() as *const f32, d) }.to_vec();
        let prefill_s = measure(&prefill)?;
        // SAFETY: shared buffer of tokens × d f32, read after the last chunk
        // completed.
        let chunk_last = unsafe {
            std::slice::from_raw_parts((chunk_out.contents() as *const f32).add((tokens - 1) * d), d)
        };
        let max_ref = loop_last.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let max_diff = loop_last
            .iter()
            .zip(chunk_last)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        if !max_ref.is_finite() || !max_diff.is_finite() || max_ref == 0.0 {
            return Err("degenerate or non-finite outputs in the prefill cell".into());
        }
        println!(
            "P627_KDA_PREFILL tokens={tokens} reps={reps} decode_loop_ms={:.3} prefill_ms={:.3} decode_tok_s={:.0} prefill_tok_s={:.0} speedup={:.2} last_token_rel={:.3e}",
            decode_s * 1e3,
            prefill_s * 1e3,
            tokens as f64 / decode_s,
            tokens as f64 / prefill_s,
            decode_s / prefill_s,
            max_diff / max_ref,
        );
        Ok(())
    }
}

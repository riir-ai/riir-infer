//! Plan 627 / Issue 1390 — the mHC decode cell at glm5 dims (N = 4,
//! D = 4096): one token through 90 distinct sites (45 layers × attn/ffn),
//! each a project + combine, all encoded into one command buffer. The
//! block between project and combine is stood in by a fixed output buffer
//! (feeding the collapsed input back would grow the streams geometrically,
//! up to 2 · N per site, and overflow f32 within 90 sites); the streams
//! ping-pong between two buffers. Prints
//! the median per site (Issue 1390's bar: ≤ 20 µs).
//!
//! ```sh
//! cargo build -p riir-infer-gpu --release --features mhc_metal --example plan627_mhc_bench
//! plan627_mhc_bench --reps 50
//! ```

#[cfg(all(feature = "mhc_metal", target_os = "macos"))]
fn main() -> Result<(), String> {
    bench::run()
}

#[cfg(not(all(feature = "mhc_metal", target_os = "macos")))]
fn main() {
    eprintln!("plan627_mhc_bench needs --features mhc_metal on macOS");
    std::process::exit(2);
}

#[cfg(all(feature = "mhc_metal", target_os = "macos"))]
mod bench {
    use std::time::Instant;

    use metal::foreign_types::ForeignType;
    use metal::{Device, MTLResourceOptions};
    use riir_infer_gpu::{MetalMhc, MhcShape};

    const SITES: usize = 90;
    const WARMUP: usize = 3;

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
        let mut parts = String::from("both");
        let mut iters = 20usize;
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let value = args.next().ok_or(format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--reps" => reps = value.parse().map_err(|error| format!("--reps: {error}"))?,
                "--parts" => parts = value,
                "--iters" => iters = value.parse().map_err(|error| format!("--iters: {error}"))?,
                other => return Err(format!("unknown flag {other}")),
            }
        }
        if reps == 0 {
            return Err("--reps must be > 0".into());
        }
        // (logits, mix, combine)
        let fused = parts == "fused";
        let (logits, mix, combine) = match parts.as_str() {
            "both" | "fused" => (true, true, true),
            "project" => (true, true, false),
            "logits" => (true, false, false),
            "mix" => (false, true, false),
            "combine" => (false, false, true),
            other => {
                return Err(format!(
                    "--parts {other}: expected both, fused, project, logits, mix or combine"
                ));
            }
        };
        let shape = MhcShape {
            n_streams: 4,
            hidden: 4096,
            sinkhorn_iters: iters,
            eps: 1e-6,
            rms_eps: 1e-5,
        };
        let (rows, width, d) = (shape.fn_rows(), shape.width(), shape.hidden);
        let device = Device::system_default().ok_or("no Metal device")?;
        let kernel = MetalMhc::new_with_device(device.as_ptr() as usize)?;
        let sites = (0..SITES as u64)
            .map(|site| {
                let fn_w = fill(rows * width, 10 + site, 1.0 / (width as f32).sqrt());
                let base = fill(rows, 1000 + site, 1.0);
                kernel.upload_site(&shape, &fn_w, &base, [0.8, 1.1, 1.7])
            })
            .collect::<Result<Vec<_>, String>>()?;
        let buffers = kernel.buffers(&shape, 1)?;
        let shared = MTLResourceOptions::StorageModeShared;
        let start = fill(width, 7, 1.0);
        let ping = device.new_buffer_with_data(start.as_ptr() as *const _, (width * 4) as u64, shared);
        let pong = device.new_buffer((width * 4) as u64, shared);
        let block_host = fill(d, 9, 0.1);
        let block = device.new_buffer_with_data(block_host.as_ptr() as *const _, (d * 4) as u64, shared);
        let queue = device.new_command_queue();
        let step = || -> Result<f64, String> {
            let started = Instant::now();
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            let mut encoded = Ok(());
            if fused {
                // Site 0 projects; every later site's logits carry the
                // previous combine; the last combine stands alone.
                let pair = |index: usize| if index.is_multiple_of(2) { (&ping, &pong) } else { (&pong, &ping) };
                let mut encoded = kernel.encode_project(encoder, &sites[0], &buffers, &ping, 1);
                for (index, site) in sites.iter().enumerate().skip(1) {
                    let (from, to) = pair(index - 1);
                    encoded = encoded
                        .and_then(|()| {
                            kernel.encode_combine_project_logits(encoder, &buffers, &block, from, to, site, &buffers, 1)
                        })
                        .and_then(|()| kernel.encode_project_mix(encoder, site, &buffers, to, 1));
                }
                let (from, to) = pair(SITES - 1);
                encoded = encoded.and_then(|()| kernel.encode_combine(encoder, &buffers, &block, from, to, 1));
                encoder.end_encoding();
                encoded?;
                command_buffer.commit();
                command_buffer.wait_until_completed();
                return match command_buffer.status() {
                    metal::MTLCommandBufferStatus::Completed => Ok(started.elapsed().as_secs_f64()),
                    status => Err(format!("command buffer ended {status:?}")),
                };
            }
            for (index, site) in sites.iter().enumerate() {
                let (from, to) = if index.is_multiple_of(2) { (&ping, &pong) } else { (&pong, &ping) };
                encoded = Ok(());
                if logits {
                    encoded = kernel.encode_project_logits(encoder, site, &buffers, from, 1);
                }
                if mix && encoded.is_ok() {
                    encoded = kernel.encode_project_mix(encoder, site, &buffers, from, 1);
                }
                if combine && encoded.is_ok() {
                    encoded = kernel.encode_combine(encoder, &buffers, &block, from, to, 1);
                }
                if encoded.is_err() {
                    break;
                }
            }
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
        // SAFETY: shared buffer of `width` f32, read after the last step.
        let streams = unsafe { std::slice::from_raw_parts(ping.contents() as *const f32, width) };
        if streams.iter().any(|value| !value.is_finite()) {
            return Err("non-finite streams after the cell".into());
        }
        let weight_mb = (SITES * rows * width * 4) as f64 / 1e6;
        println!(
            "P627_MHC_BENCH device={} parts={parts} iters={iters} sites={SITES} reps={reps} weight_MB={weight_mb:.1} median_ms={:.3} p10_ms={:.3} p90_ms={:.3} per_site_us={:.2} GBps={:.1}",
            device.name(),
            median * 1e3,
            percentile(&times, 0.1) * 1e3,
            percentile(&times, 0.9) * 1e3,
            median * 1e6 / SITES as f64,
            weight_mb / 1e3 / median,
        );
        Ok(())
    }
}

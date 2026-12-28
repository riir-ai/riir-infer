//! Plan 627 / Issue 1385 — perf cell for the glm5 MoE dispatch kernels
//! (`--paths decode,grouped`: slice A per-token dispatch, slice B grouped
//! prefill GEMM): hidden 4096, routed and shared intermediate 2048, top-8,
//! f32 weights, `--experts` routed experts resident (default 32; a token
//! reads only its 8 + 1 experts, so the per-token traffic matches the
//! 288-expert model).
//!
//! Issue 1386 arms: `--weight bf16` uploads the expert weights as bfloat16
//! (bar: one token ≤ 0.70 ms, ≥ 1.8× Bench 1399's 1.289 ms, bmo exclusive);
//! `--tile 64` runs the grouped prefill over 64-row tiles (bar: ≥ 1.25×
//! Bench 1401's 13,776 tok/s at 512 tokens, same precision).
//!
//! Each timed step is one command buffer (route, gate/up, down) for
//! `--tokens` tokens. Steps cycle through `--inputs` distinct token batches
//! so routing changes between steps, as in real decode, instead of
//! re-reading the same 9 experts from cache. For one token it prints the weight bandwidth over the
//! 9 experts' bytes plus the router: the number Issue 1385's bar reads.
//! With both paths it also prints the grouped/decode throughput ratio and
//! the worst per-token relative gap between their outputs on input batch 0
//! (slice B's bar: ≥ 4× at 512 tokens, ≤ 1e-5).
//!
//! ```sh
//! cargo build -p riir-infer-gpu --release --features moe_metal_dispatch \
//!   --example plan627_moe_dispatch_bench
//! plan627_moe_dispatch_bench --tokens 1,4,16 --reps 20
//! plan627_moe_dispatch_bench --tokens 512 --experts 64 --paths decode,grouped --reps 5
//! ```

#[cfg(all(feature = "moe_metal_dispatch", target_os = "macos"))]
fn main() -> Result<(), String> {
    bench::run()
}

#[cfg(not(all(feature = "moe_metal_dispatch", target_os = "macos")))]
fn main() {
    eprintln!("plan627_moe_dispatch_bench needs --features moe_metal_dispatch on macOS");
    std::process::exit(2);
}

#[cfg(all(feature = "moe_metal_dispatch", target_os = "macos"))]
mod bench {
    use std::time::Instant;

    use metal::foreign_types::ForeignType;
    use metal::{Device, MTLResourceOptions};
    use riir_infer_gpu::{
        MetalMoeDispatch, MoeDispatchBuffers, MoeDispatchShape, MoeDispatchWeights,
        MoeGroupedBuffers, MoeGroupedTile, MoeRoute, MoeWeightElement,
    };

    const HIDDEN: usize = 4096;
    const INTER: usize = 2048;
    const TOP_K: usize = 8;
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
        let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
        sorted[index.min(sorted.len() - 1)]
    }

    pub fn run() -> Result<(), String> {
        let mut tokens = vec![1usize, 4, 16];
        let mut reps = 20usize;
        let mut experts = 32usize;
        let mut inputs = 16usize;
        let mut paths = vec!["decode".to_string()];
        let mut weight_flag = "f32".to_string();
        let mut tile_rows = 32usize;
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let value = args.next().ok_or(format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--tokens" => {
                    tokens = value
                        .split(',')
                        .map(|t| t.trim().parse::<usize>().map_err(|error| format!("--tokens {t}: {error}")))
                        .collect::<Result<_, _>>()?;
                }
                "--reps" => reps = value.parse().map_err(|error| format!("--reps: {error}"))?,
                "--experts" => experts = value.parse().map_err(|error| format!("--experts: {error}"))?,
                "--inputs" => inputs = value.parse().map_err(|error| format!("--inputs: {error}"))?,
                "--paths" => paths = value.split(',').map(|path| path.trim().to_string()).collect(),
                "--weight" => weight_flag = value.trim().to_string(),
                "--tile" => {
                    tile_rows = value
                        .trim()
                        .parse::<usize>()
                        .map_err(|error| format!("--tile: {error}"))?
                }
                other => return Err(format!("unknown flag {other}")),
            }
        }
        if reps == 0 || inputs == 0 || tokens.is_empty() || experts < TOP_K {
            return Err("need --reps > 0, --inputs > 0, --tokens entries and --experts ≥ 8".into());
        }
        if let Some(path) = paths.iter().find(|path| !matches!(path.as_str(), "decode" | "grouped")) {
            return Err(format!("unknown --paths entry {path} (decode | grouped)"));
        }

        let element = match weight_flag.as_str() {
            "f32" => MoeWeightElement::F32,
            #[cfg(feature = "moe_metal_bf16")]
            "bf16" => MoeWeightElement::Bf16,
            #[cfg(not(feature = "moe_metal_bf16"))]
            "bf16" => return Err("--weight bf16 needs --features moe_metal_bf16".into()),
            other => return Err(format!("unknown --weight {other} (f32 | bf16)")),
        };
        let tile = match tile_rows {
            32 => MoeGroupedTile::M32,
            64 => MoeGroupedTile::M64,
            other => return Err(format!("--tile {other} unsupported (32 | 64)")),
        };
        let device = Device::system_default().ok_or("no Metal device")?;
        let kernel =
            MetalMoeDispatch::new_with_device_for(device.as_ptr() as usize, element, tile)?;
        let queue = device.new_command_queue();
        let shape = MoeDispatchShape {
            hidden: HIDDEN,
            inter: INTER,
            shared_inter: INTER,
            n_experts: experts,
            top_k: TOP_K,
            routed_scaling: 2.5,
            swiglu_limit: 10.0,
        };
        let inv = 1.0 / (HIDDEN as f32).sqrt();
        let expert_elements = experts * INTER * HIDDEN;
        let host = (
            fill(experts * HIDDEN, 1, 4.0 * inv),
            fill(experts, 2, 1.0),
            fill(expert_elements, 3, inv),
            fill(expert_elements, 4, inv),
            fill(expert_elements, 5, 1.0 / (INTER as f32).sqrt()),
            fill(INTER * HIDDEN, 6, inv),
            fill(INTER * HIDDEN, 7, inv),
            fill(HIDDEN * INTER, 8, 1.0 / (INTER as f32).sqrt()),
        );
        let weights = kernel.upload_weights(
            &shape,
            &MoeDispatchWeights {
                router: &host.0,
                bias: &host.1,
                gate: &host.2,
                up: &host.3,
                down: &host.4,
                shared_gate: &host.5,
                shared_up: &host.6,
                shared_down: &host.7,
            },
        )?;
        drop(host);
        println!(
            "P627_MOE_BENCH device={} weight={} tile={} experts={experts} inputs={inputs} reps={reps}",
            device.name(),
            match element {
                MoeWeightElement::F32 => "f32",
                #[cfg(feature = "moe_metal_bf16")]
                MoeWeightElement::Bf16 => "bf16",
            },
            tile.rows(),
        );

        let shared = MTLResourceOptions::StorageModeShared;
        // (top_k + 1) experts × (gate + up + down) weights in the storage
        // element, plus the always-f32 router.
        let token_bytes = ((TOP_K + 1) * 3 * INTER * HIDDEN) as f64 * element.size() as f64
            + (experts * HIDDEN) as f64 * 4.0;
        for &n_tokens in &tokens {
            let batches: Vec<metal::Buffer> = (0..inputs)
                .map(|batch| {
                    let x_host = fill(n_tokens * HIDDEN, 1_000 + (n_tokens * inputs + batch) as u64, 1.0);
                    device.new_buffer_with_data(
                        x_host.as_ptr() as *const _,
                        std::mem::size_of_val(x_host.as_slice()) as u64,
                        shared,
                    )
                })
                .collect();
            let routing = device.new_buffer((n_tokens * TOP_K * std::mem::size_of::<MoeRoute>()) as u64, shared);
            let pairs = n_tokens * (TOP_K + 1);
            let hidden_act = device.new_buffer((pairs * INTER * 4) as u64, shared);
            let expert_out = device.new_buffer((pairs * HIDDEN * 4) as u64, shared);
            let pair_list = device.new_buffer((pairs * 4) as u64, shared);
            let tiles = device.new_buffer(MetalMoeDispatch::grouped_tile_bytes(&shape, n_tokens) as u64, shared);
            let indirect = device.new_buffer(24, shared);
            let out = device.new_buffer((n_tokens * HIDDEN * 4) as u64, shared);
            let run_batch = |path: &str, batch: usize| -> Result<f64, String> {
                let started = Instant::now();
                let command_buffer = queue.new_command_buffer();
                let encoder = command_buffer.new_compute_command_encoder();
                let encoded = if path == "grouped" {
                    let buffers = MoeGroupedBuffers {
                        x: &batches[batch],
                        routing: &routing,
                        hidden_act: &hidden_act,
                        expert_out: &expert_out,
                        pairs: &pair_list,
                        tiles: &tiles,
                        indirect: &indirect,
                        out: &out,
                    };
                    kernel.encode_grouped(encoder, &weights, &buffers, n_tokens)
                } else {
                    let buffers = MoeDispatchBuffers {
                        x: &batches[batch],
                        routing: &routing,
                        hidden_act: &hidden_act,
                        out: &out,
                    };
                    kernel.encode(encoder, &weights, &buffers, n_tokens)
                };
                encoder.end_encoding();
                encoded?;
                command_buffer.commit();
                command_buffer.wait_until_completed();
                match command_buffer.status() {
                    metal::MTLCommandBufferStatus::Completed => Ok(started.elapsed().as_secs_f64()),
                    status => Err(format!("command buffer ended {status:?}")),
                }
            };
            let read_out = || -> Vec<f32> {
                // SAFETY: shared-storage buffer of n_tokens × HIDDEN f32,
                // read after its command buffer completed.
                unsafe { std::slice::from_raw_parts(out.contents() as *const f32, n_tokens * HIDDEN) }
                    .to_vec()
            };
            let mut throughput = Vec::new();
            let mut outputs = Vec::new();
            for path in &paths {
                run_batch(path, 0)?;
                outputs.push(read_out());
                let mut next = 0usize;
                let mut step = || {
                    next = (next + 1) % inputs;
                    run_batch(path, next)
                };
                for _ in 0..WARMUP {
                    step()?;
                }
                let mut times = (0..reps).map(|_| step()).collect::<Result<Vec<f64>, String>>()?;
                times.sort_by(f64::total_cmp);
                let median = percentile(&times, 0.5);
                let tok_per_s = n_tokens as f64 / median;
                throughput.push(tok_per_s);
                // 9 experts × 3 GEMMs × 2 flops per weight element per token.
                let gflops = (n_tokens * (TOP_K + 1) * 3 * INTER * HIDDEN * 2) as f64 / median / 1e9;
                println!(
                    "P627_MOE_BENCH path={path} tokens={n_tokens} median_ms={:.3} p10_ms={:.3} p90_ms={:.3} tok_per_s={tok_per_s:.0} expert_GFLOPs={gflops:.0} one_token_weight_GBps={:.1}",
                    median * 1e3,
                    percentile(&times, 0.1) * 1e3,
                    percentile(&times, 0.9) * 1e3,
                    token_bytes / median / 1e9,
                );
            }
            if let (Some(decode), Some(grouped)) = (
                paths.iter().position(|path| path == "decode"),
                paths.iter().position(|path| path == "grouped"),
            ) {
                let worst = (0..n_tokens)
                    .map(|token| {
                        let span = token * HIDDEN..(token + 1) * HIDDEN;
                        let reference = &outputs[decode][span.clone()];
                        let max_ref = reference.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
                        let max_diff = outputs[grouped][span]
                            .iter()
                            .zip(reference)
                            .fold(0.0f64, |m, (&g, &d)| m.max((f64::from(g) - f64::from(d)).abs()));
                        max_diff / max_ref.max(f64::MIN_POSITIVE)
                    })
                    .fold(0.0f64, f64::max);
                println!(
                    "P627_MOE_BENCH tokens={n_tokens} grouped_over_decode={:.2}x worst_token_rel={worst:.3e}",
                    throughput[grouped] / throughput[decode],
                );
            }
        }
        Ok(())
    }
}

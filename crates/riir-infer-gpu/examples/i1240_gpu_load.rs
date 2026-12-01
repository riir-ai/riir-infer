//! Issue 1240 T2 — the asymmetry arms' GPU partner: a duration-bounded synthetic Metal load
//! in one of two CLASSES, run beside the ANE batch-encode load so the ENCODER's own delta
//! can be read per class (anemll V8.1's arbitration result: memory-heavy GPU loads hurt the
//! ANE partner, matrix/ALU work barely does — the asymmetry T2 checks on our silicon).
//!
//! - `stream` — memory-bound: every thread reads `float4`s from a buffer far larger than the
//!   SLC (1 GiB default) and folds them, so the kernel's cost is DRAM bandwidth.
//! - `alu` — compute-bound: a register-resident FMA chain over a tiny buffer (no DRAM
//!   traffic beyond the launch), so the kernel's cost is the shader ALUs.
//!
//! Both are raw MSL compiled at start (no cubecl), dispatched back to back with a commit +
//! wait per dispatch until the deadline. Prints `READY` once warm (the cell gates its
//! partner on it), then one `RATE <class> <value> <unit> t=<unix_ms>` line per second (the
//! stamp lets a cell keep only the seconds that overlapped its partner), and a final
//! `SUMMARY <class> <mean> <unit> dispatches=<n>` — the load's OWN delivered rate, so a
//! co-run that starves the load is visible from this side too.
//!
//! Run: cargo run --release -p riir-infer-gpu --features metal_tensor_gemm,ternary_gemv \
//!        --example i1240_gpu_load -- <stream|alu> <seconds> [stream_mib]
#![cfg(all(
    target_os = "macos",
    feature = "metal_tensor_gemm",
    feature = "ternary_gemv"
))]

use metal::{CompileOptions, Device, MTLResourceOptions, MTLSize};
use std::time::{Duration, Instant};

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Memory-bound: grid-stride float4 reads, one store per thread (keeps the loads live).
kernel void stream_read(device const float4* src [[buffer(0)]],
                        device float* out [[buffer(1)]],
                        constant uint& n4 [[buffer(2)]],
                        uint gid [[thread_position_in_grid]],
                        uint grid [[threads_per_grid]]) {
    float4 acc = float4(0.0);
    for (uint i = gid; i < n4; i += grid) { acc += src[i]; }
    out[gid] = acc.x + acc.y + acc.z + acc.w;
}

// Compute-bound: a dependent FMA chain on registers (4 independent lanes for ILP).
kernel void alu_fma(device float* out [[buffer(0)]],
                    constant uint& iters [[buffer(1)]],
                    uint gid [[thread_position_in_grid]]) {
    float a = float(gid) * 1e-6, b = a + 1.0, c = a + 2.0, d = a + 3.0;
    for (uint i = 0; i < iters; ++i) {
        a = fma(a, 0.999991, 0.5);
        b = fma(b, 0.999993, 0.25);
        c = fma(c, 0.999995, 0.125);
        d = fma(d, 0.999997, 0.0625);
    }
    out[gid] = a + b + c + d;
}
"#;

/// Threads per dispatch: enough to fill every core of an M5 Ultra many times over.
const GRID: u64 = 1 << 20;
const TG: u64 = 256;
/// FMA iterations per thread per `alu` dispatch (4 FMAs each) — ~tens of ms per dispatch.
const ALU_ITERS: u32 = 4096;

fn main() {
    let mut args = std::env::args().skip(1);
    let class = args.next().unwrap_or_else(|| usage());
    let secs: u64 = args
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| usage());
    let stream_mib: u64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(1024);
    if class != "stream" && class != "alu" {
        usage();
    }

    let device = Device::system_default().expect("a Metal device");
    let lib = device
        .new_library_with_source(SRC, &CompileOptions::new())
        .unwrap_or_else(|e| panic!("MSL compile: {e}"));
    let name = if class == "stream" {
        "stream_read"
    } else {
        "alu_fma"
    };
    let func = lib.get_function(name, None).expect("kernel function");
    let pso = device
        .new_compute_pipeline_state_with_function(&func)
        .unwrap_or_else(|e| panic!("pipeline: {e}"));
    let queue = device.new_command_queue();

    let out = device.new_buffer(GRID * 4, MTLResourceOptions::StorageModePrivate);
    let src_bytes = stream_mib * 1024 * 1024;
    let src = (class == "stream")
        .then(|| device.new_buffer(src_bytes, MTLResourceOptions::StorageModePrivate));
    let n4 = u32::try_from(src_bytes / 16).expect("float4 count fits u32");

    // Per dispatch: bytes read (stream) or FLOPs (alu, 2 per FMA).
    let per_dispatch = if class == "stream" {
        src_bytes as f64
    } else {
        GRID as f64 * f64::from(ALU_ITERS) * 4.0 * 2.0
    };
    let unit = if class == "stream" { "GB/s" } else { "GFLOP/s" };

    let dispatch = || {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        if let Some(src) = &src {
            enc.set_buffer(0, Some(src), 0);
            enc.set_buffer(1, Some(&out), 0);
            enc.set_bytes(2, 4, std::ptr::from_ref(&n4).cast());
        } else {
            enc.set_buffer(0, Some(&out), 0);
            enc.set_bytes(1, 4, std::ptr::from_ref(&ALU_ITERS).cast());
        }
        enc.dispatch_threads(MTLSize::new(GRID, 1, 1), MTLSize::new(TG, 1, 1));
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    };

    // Warm: pipeline + first-touch of the private buffer.
    for _ in 0..3 {
        dispatch();
    }
    println!("READY {class}");

    let deadline = Instant::now() + Duration::from_secs(secs);
    let (mut total, mut window_n) = (0u64, 0u64);
    let mut window = Instant::now();
    let mut rates = Vec::new();
    while Instant::now() < deadline {
        dispatch();
        total += 1;
        window_n += 1;
        let el = window.elapsed();
        if el >= Duration::from_secs(1) {
            let rate = per_dispatch * window_n as f64 / el.as_secs_f64() / 1e9;
            let t_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis());
            println!("RATE {class} {rate:.1} {unit} t={t_ms}");
            rates.push(rate);
            window = Instant::now();
            window_n = 0;
        }
    }
    let mean = if rates.is_empty() {
        0.0
    } else {
        rates.iter().sum::<f64>() / rates.len() as f64
    };
    println!("SUMMARY {class} {mean:.1} {unit} dispatches={total}");
}

fn usage() -> ! {
    eprintln!("usage: i1240_gpu_load <stream|alu> <seconds> [stream_mib]");
    std::process::exit(2)
}

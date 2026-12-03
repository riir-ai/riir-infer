//! Issue 1240 T2 — the asymmetry arms' GPU partner: a duration-bounded synthetic Metal load
//! in one of two CLASSES, run beside the ANE batch-encode load so the ENCODER's own delta
//! can be read per class (anemll V8.1's arbitration result: memory-heavy GPU loads hurt the
//! ANE partner, matrix/ALU work barely does — the asymmetry T2 checks on our silicon).
//!
//! - `stream` — memory-bound: every thread reads `float4`s from a buffer far larger than the
//!   SLC (1 GiB default) and folds them, so the kernel's cost is DRAM bandwidth.
//! - `alu` — compute-bound: a register-resident FMA chain over a tiny buffer (no DRAM
//!   traffic beyond the launch), so the kernel's cost is the shader ALUs.
//! - `stream_lift` (T2b) — `stream` plus a light `alu` keep-alive on a SECOND command queue
//!   (small grid, short chain): Apple's DVFS starves a memory-bound stream alone (~330 GB/s
//!   at ~360 MHz measured, bench 1294), so the keep-alive lifts the clock state for a valid
//!   bandwidth ceiling. It contends too — disclosed, never hidden. The RATE is the stream's.
//! - `cpu` (T2b) — CPU-only, no Metal: N threads (3rd arg, default 6 — the ANE encode
//!   load's host side measured ~5.5 cores busy) streaming private 32 MiB f32 buffers with an
//!   FMA fold: the matched-CPU partner that separates "the ANE's memory traffic" from "the
//!   ANE host's CPU" (bench 1294 amendment 5/6). The RATE is host GB/s touched.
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
    let third: Option<u64> = args.next().and_then(|s| s.parse().ok());
    match class.as_str() {
        "cpu" => return cpu_load(secs, third.unwrap_or(6) as usize),
        "stream" | "alu" | "stream_lift" => {}
        _ => usage(),
    }
    let stream_mib = third.unwrap_or(1024);
    let lift = class == "stream_lift";
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let keepalive = lift.then(|| {
        let stop = std::sync::Arc::clone(&stop);
        std::thread::spawn(move || keep_alive(&stop))
    });

    let device = Device::system_default().expect("a Metal device");
    let lib = device
        .new_library_with_source(SRC, &CompileOptions::new())
        .unwrap_or_else(|e| panic!("MSL compile: {e}"));
    let streaming = class != "alu";
    let name = if streaming { "stream_read" } else { "alu_fma" };
    let func = lib.get_function(name, None).expect("kernel function");
    let pso = device
        .new_compute_pipeline_state_with_function(&func)
        .unwrap_or_else(|e| panic!("pipeline: {e}"));
    let queue = device.new_command_queue();

    let out = device.new_buffer(GRID * 4, MTLResourceOptions::StorageModePrivate);
    let src_bytes = stream_mib * 1024 * 1024;
    let src =
        streaming.then(|| device.new_buffer(src_bytes, MTLResourceOptions::StorageModePrivate));
    let n4 = u32::try_from(src_bytes / 16).expect("float4 count fits u32");

    // Per dispatch: bytes read (stream) or FLOPs (alu, 2 per FMA).
    let per_dispatch = if streaming {
        src_bytes as f64
    } else {
        GRID as f64 * f64::from(ALU_ITERS) * 4.0 * 2.0
    };
    let unit = if streaming { "GB/s" } else { "GFLOP/s" };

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
            println!("RATE {class} {rate:.1} {unit} t={}", now_ms());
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
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Some(h) = keepalive {
        h.join().expect("keep-alive thread");
    }
}

fn now_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

/// The `stream_lift` keep-alive: its own device handle, queue and pipeline (nothing shared
/// with the stream), a small ALU dispatch back to back until `stop`.
fn keep_alive(stop: &std::sync::atomic::AtomicBool) {
    const KA_GRID: u64 = 1 << 14;
    const KA_ITERS: u32 = 256;
    let device = Device::system_default().expect("a Metal device");
    let lib = device
        .new_library_with_source(SRC, &CompileOptions::new())
        .unwrap_or_else(|e| panic!("MSL compile: {e}"));
    let func = lib.get_function("alu_fma", None).expect("alu_fma");
    let pso = device
        .new_compute_pipeline_state_with_function(&func)
        .unwrap_or_else(|e| panic!("pipeline: {e}"));
    let queue = device.new_command_queue();
    let out = device.new_buffer(KA_GRID * 4, MTLResourceOptions::StorageModePrivate);
    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&out), 0);
        enc.set_bytes(1, 4, std::ptr::from_ref(&KA_ITERS).cast());
        enc.dispatch_threads(MTLSize::new(KA_GRID, 1, 1), MTLSize::new(TG, 1, 1));
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
    }
}

/// The `cpu` partner: `threads` workers, each folding a private 32 MiB f32 buffer with an
/// FMA chain (memory + ALU, like a host prep loop); the main thread reports host GB/s.
fn cpu_load(secs: u64, threads: usize) {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    const FLOATS: usize = 8 * 1024 * 1024; // 32 MiB per worker
    let bytes = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let workers: Vec<_> = (0..threads.max(1))
        .map(|w| {
            let (bytes, stop) = (Arc::clone(&bytes), Arc::clone(&stop));
            std::thread::spawn(move || {
                let buf: Vec<f32> = (0..FLOATS).map(|i| (i ^ w) as f32 * 1e-7).collect();
                let mut acc = [0.0f32; 8];
                while !stop.load(Ordering::Relaxed) {
                    for chunk in buf.as_chunks::<8>().0 {
                        for (a, &x) in acc.iter_mut().zip(chunk) {
                            *a = a.mul_add(0.999_99, x);
                        }
                    }
                    bytes.fetch_add((FLOATS * 4) as u64, Ordering::Relaxed);
                }
                std::hint::black_box(acc);
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(300));
    println!("READY cpu threads={}", threads.max(1));
    let deadline = Instant::now() + Duration::from_secs(secs);
    let mut rates = Vec::new();
    let (mut last_b, mut last_t) = (bytes.load(Ordering::Relaxed), Instant::now());
    while Instant::now() < deadline {
        std::thread::sleep(Duration::from_secs(1));
        let (b, t) = (bytes.load(Ordering::Relaxed), Instant::now());
        let rate = (b - last_b) as f64 / (t - last_t).as_secs_f64() / 1e9;
        println!("RATE cpu {rate:.1} GB/s t={}", now_ms());
        rates.push(rate);
        (last_b, last_t) = (b, t);
    }
    stop.store(true, Ordering::Relaxed);
    for h in workers {
        h.join().expect("cpu worker");
    }
    let mean = rates.iter().sum::<f64>() / rates.len().max(1) as f64;
    println!("SUMMARY cpu {mean:.1} GB/s threads={}", threads.max(1));
}

fn usage() -> ! {
    eprintln!(
        "usage: i1240_gpu_load <stream|alu|stream_lift|cpu> <seconds> [stream_mib | cpu_threads]"
    );
    std::process::exit(2)
}

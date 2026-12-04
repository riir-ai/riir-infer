//! The cube literal guard over THIS crate's `#[cube]` kernel population —
//! the same scanner + hazard rule as riir-gpu's `cube_shader_literal_guard`
//! test, re-homed here for the kernels the 2026-09-23 inference carve moved
//! out of riir-gpu (riir-ai Issue 1309 R5 carries the population history).
//!
//! Until this test landed, the moved population — the bulk of the stack's
//! cube kernels — had NO guard: the engine-side copy's floor went stale at
//! the carve and its scan no longer reaches this crate.
//!
//! WHAT IT GUARDS: `f32::INFINITY` / `f32::NEG_INFINITY` / `f32::NAN`
//! literals inside `#[cube]` kernel bodies. These have no WGSL
//! representation — naga fails to emit Metal source, wgpu aborts shader
//! creation, and the kernel SILENTLY NEVER RUNS, leaving the output buffer
//! with whatever it already held (usually 0 — the same class of false-pass
//! it exists to prevent).
//!
//! # The fix when this fires
//!
//! Use a finite sentinel: `f32::new(-1e30f32)` for a max-reduction seed,
//! `f32::new(1e30f32)` for a min-reduction seed. For real logits and
//! activations these are indistinguishable from ±infinity.

use std::fs;
use std::path::{Path, PathBuf};

/// Literals with no WGSL representation.
const HAZARDS: &[&str] = &["NEG_INFINITY", "INFINITY", "NAN"];

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs(&path, out)
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// `(fn_name, 1-based line, body)` for every `#[cube...]`-annotated function.
fn cube_bodies(text: &str) -> Vec<(String, usize, String)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel) = text[cursor..].find("#[cube") {
        let attr = cursor + rel;
        cursor = attr + 6;

        // The `fn` may be preceded by further attributes (`#[allow]`, `#[cfg]`).
        // NOTE: `continue`, never `break` — a single unmatched `#[cube` must not
        // abort the scan and silently skip every kernel after it.
        let Some(frel) = text[attr..].find("fn ") else {
            continue;
        };
        let name_start = attr + frel + 3;
        let name: String = text[name_start..]
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();

        let Some(brel) = text[name_start..].find('{') else {
            continue;
        };
        let body_start = name_start + brel;

        let mut depth = 0i32;
        let mut i = body_start;
        while i < bytes.len() {
            match bytes[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        let body_end = (i + 1).min(text.len());
        let line = text[..name_start].lines().count();
        out.push((name, line, text[body_start..body_end].to_string()));
        cursor = body_end;
    }
    out.shrink_to_fit();
    out
}

#[test]
fn no_infinity_or_nan_literal_in_cube_kernels() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    assert!(
        src.is_dir(),
        "riir-infer-gpu/src not found at {}",
        src.display()
    );

    let mut files = Vec::new();
    collect_rs(&src, &mut files);
    files.sort();
    assert!(
        !files.is_empty(),
        "no .rs files found under {}",
        src.display()
    );

    let mut scanned = 0usize;
    let mut violations: Vec<String> = Vec::new();

    for path in &files {
        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        if !text.contains("#[cube") {
            continue;
        }
        for (name, line, body) in cube_bodies(&text) {
            scanned += 1;
            for (off, raw) in body.lines().enumerate() {
                let code = raw.trim();
                // Comments are fine — the fix is documented in prose next to it.
                if code.starts_with("//") || code.starts_with("/*") || code.starts_with('*') {
                    continue;
                }
                // One finding per line: `NEG_INFINITY` also contains `INFINITY`,
                // so a per-pattern loop would report the same line twice.
                if HAZARDS.iter().any(|h| code.contains(h)) {
                    violations.push(format!(
                        "  {}:{} fn {name}\n      {}",
                        path.strip_prefix(env!("CARGO_MANIFEST_DIR"))
                            .unwrap_or(path)
                            .display(),
                        line + off,
                        code,
                    ));
                }
            }
        }
    }

    // A degraded scan would make this test pass vacuously, so gate on coverage.
    // 300 resolvable kernels measured at landing (2026-12-04); the floor sits
    // well under that. Raise it as kernels are added. If this fires, the
    // SCANNER regressed — do not "fix" it by lowering the number. Do NOT
    // compare against a raw `grep -c '#\[cube'`: textual occurrences include
    // doc-comment mentions and impl-block attributes (330 raw sites at
    // landing); the cursor-advance in `cube_bodies` resolves fewer, honestly.
    assert!(
        scanned >= 250,
        "only {scanned} #[cube] kernels resolved (expected >=250) — the scanner \
         regressed; the codebase is not simply clean"
    );

    assert!(
        violations.is_empty(),
        "{} #[cube] kernel(s) use an infinity/NaN literal, which WGSL cannot \
         represent. naga will fail to emit Metal source, wgpu will abort shader \
         creation, and the kernel will SILENTLY NEVER RUN — leaving the output \
         buffer with whatever it already held (usually 0).\n\n{}\n\n\
         Fix: use a finite sentinel, e.g. `f32::new(-1e30f32)` to seed a max \
         reduction or `f32::new(1e30f32)` for a min reduction.\n\
         ({scanned} kernels scanned)",
        violations.len(),
        violations.join("\n"),
    );

    eprintln!("cube shader literal guard: {scanned} kernels scanned, 0 violations");
}

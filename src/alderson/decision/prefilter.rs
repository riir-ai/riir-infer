// Ported from github.com/divergentlabsxyz/alderson at
// a50e14e5fd0a83da9aae372c83bf3b37ed9cc5ab, rust/aldersond/src/waf_lexers.rs section 5.
// Licensed under the Apache License, Version 2.0; see licenses/alderson-APACHE-2.0.txt.
// Changed: the file is read through a sha256 pin, and the scratch lives in the
// struct instead of a thread-local.

//! Stage 1.5: the hashed character n-gram prefilter.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use half::f16;

use super::DecisionError;
use crate::alderson::sha256_hex;

const PF_FNV_OFFSET: u32 = 2166136261;
const PF_FNV_PRIME: u32 = 16777619;

struct PfScratch {
    counts: Vec<f32>,
    seen_gen: Vec<u32>,
    touched: Vec<usize>,
    gen_id: u32,
}

impl PfScratch {
    fn new(dim: usize) -> Self {
        Self {
            counts: vec![0.0f32; dim],
            seen_gen: vec![0u32; dim],
            touched: Vec::with_capacity(2048),
            gen_id: 0,
        }
    }
}

pub struct Stage1Prefilter {
    pub bias: f32,
    pub safe_threshold: f32,
    weights: Vec<f32>,
    scratch: PfScratch,
}

impl Stage1Prefilter {
    /// Read `path`, refusing before any parse unless its sha256 is `pin`.
    pub fn load_pinned(path: &Path, pin: &str, override_thr: Option<f32>) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let got = sha256_hex(&raw);
        if !got.eq_ignore_ascii_case(pin.trim()) {
            return Err(DecisionError::PrefilterDigest {
                file: path.display().to_string(),
                expected: pin.to_owned(),
                got,
            }
            .into());
        }
        Self::parse(&raw, override_thr).with_context(|| format!("parsing {}", path.display()))
    }

    /// `ALPF`, u32 dim, f32 bias, f32 threshold, then `dim` f16 weights (LE).
    pub fn parse(raw: &[u8], override_thr: Option<f32>) -> Result<Self> {
        ensure!(
            raw.len() >= 16 && &raw[0..4] == b"ALPF",
            "invalid stage1_prefilter magic"
        );
        let word = |at: usize| [raw[at], raw[at + 1], raw[at + 2], raw[at + 3]];
        let dim = u32::from_le_bytes(word(4)) as usize;
        ensure!(
            dim.is_power_of_two() && dim <= (1 << 24),
            "invalid stage1_prefilter dim {dim}"
        );
        let bias = f32::from_le_bytes(word(8));
        let file_thr = f32::from_le_bytes(word(12));
        ensure!(
            raw.len() == 16 + dim * 2,
            "stage1_prefilter size mismatch: expected {}, got {}",
            16 + dim * 2,
            raw.len()
        );
        let weights = raw[16..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect();
        Ok(Self {
            bias,
            safe_threshold: override_thr.unwrap_or(file_thr),
            weights,
            scratch: PfScratch::new(dim),
        })
    }

    #[inline]
    pub fn score_canon(&mut self, canon: &str) -> f32 {
        let lower = canon.to_ascii_lowercase();
        let bytes = lower.as_bytes();
        let n = bytes.len().min(1024);
        let mask = self.weights.len() - 1;

        let sc = &mut self.scratch;
        sc.gen_id = sc.gen_id.wrapping_add(1);
        if sc.gen_id == 0 {
            sc.seen_gen.fill(0);
            sc.gen_id = 1;
        }
        let g = sc.gen_id;
        sc.touched.clear();

        let mut add = |h: u32, weight: f32| {
            let idx = (h as usize) & mask;
            let sign = if ((h >> 16) & 1) == 0 {
                weight
            } else {
                -weight
            };
            if sc.seen_gen[idx] != g {
                sc.seen_gen[idx] = g;
                sc.counts[idx] = sign;
                sc.touched.push(idx);
            } else {
                sc.counts[idx] += sign;
            }
        };

        // Char 3, 4, 5-grams (bit-exact with Python `extract_hashed_features_py`)
        for ng in [3usize, 4, 5] {
            if n < ng {
                continue;
            }
            for i in 0..=(n - ng) {
                let mut h = (PF_FNV_OFFSET ^ (ng as u32)).wrapping_mul(PF_FNV_PRIME);
                for &b in &bytes[i..i + ng] {
                    h = (h ^ (b as u32)).wrapping_mul(PF_FNV_PRIME);
                }
                add(h, 1.0);
            }
        }

        // Word tokens (prefix tag 1, weight 1.5)
        let mut start: Option<usize> = None;
        for i in 0..=n {
            let is_tok = i < n
                && (bytes[i].is_ascii_lowercase()
                    || bytes[i].is_ascii_digit()
                    || matches!(bytes[i], b'_' | b'-' | b'.' | b'/'));
            match (is_tok, start) {
                (true, None) => start = Some(i),
                (false, Some(st)) => {
                    let len = i - st;
                    if (2..=48).contains(&len) {
                        let mut h = (PF_FNV_OFFSET ^ 1u32).wrapping_mul(PF_FNV_PRIME);
                        for &b in &bytes[st..i] {
                            h = (h ^ (b as u32)).wrapping_mul(PF_FNV_PRIME);
                        }
                        add(h, 1.5);
                    }
                    start = None;
                }
                _ => {}
            }
        }

        let mut dot = 0.0f32;
        let mut norm_sq = 0.0f32;
        for &idx in &sc.touched {
            let v = sc.counts[idx];
            dot += v * self.weights[idx];
            norm_sq += v * v;
        }
        if norm_sq > 1e-16 {
            self.bias + dot / norm_sq.sqrt()
        } else {
            self.bias
        }
    }
}

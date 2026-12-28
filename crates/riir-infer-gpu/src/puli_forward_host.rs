//! Host half of the muse_glimmer (Loyal Puli) GPU forwards (Issue 1375),
//! shared by the CUDA and Metal lanes: what they accept, the matrix order,
//! the embedding, and the test that holds each of them to the CPU forward.

use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::transformer::muse_glimmer::{
    BlockQ4_1, MuseGlimmerLayerWeights, MuseGlimmerParams, MuseGlimmerTransformerWeights,
    PULI_HADAMARD_N, PuliAux, PuliWeights, QuantMat,
};

use crate::puli_t1_host::f16_bits_to_f32;

/// Threads per group of the vector passes, and the only head width they run.
pub(crate) const WIDTH: usize = 128;
/// The post-attention and post-FFN norms' epsilon (the CPU forward's).
pub(crate) const POST_NORM_EPS: f32 = 1e-8;

/// A GPU decode forward: one token per call, greedy.
pub trait PuliForward {
    type Error: std::error::Error + 'static;

    /// Run `token` at the next position and return the greedy next token.
    fn step(&mut self, token: usize) -> Result<usize, Self::Error>;

    /// Ingest `tokens` at successive positions. The state afterwards is
    /// exactly as if each token had been stepped in order; the caller drives
    /// the answer through `step`/`logits`. The default loops `step`, so every
    /// driver starts correct; a batched override (the i1379 prefill lane)
    /// must keep the state step-identical, which the gate pins across the
    /// sliding-window wrap and a replay after reset.
    fn prefill(&mut self, tokens: &[usize]) -> Result<(), Self::Error> {
        for &token in tokens {
            self.step(token)?;
        }
        Ok(())
    }

    /// The last step's logits (scaled and soft-capped).
    fn logits(&self) -> Result<Vec<f32>, Self::Error>;

    /// Forget the sequence.
    fn reset(&mut self);
}

/// Matrix slots of a layer, in pass order: q, k, v, gate | attn_output |
/// ffn_gate, ffn_up | ffn_down. The head comes after the last layer.
pub(crate) const WO: usize = 4;
pub(crate) const FFN_GATE: usize = 5;
pub(crate) const FFN_DOWN: usize = 7;
pub(crate) const LAYER_SLOTS: usize = 8;

/// The layer's matrices with their aux vectors, by slot.
pub(crate) fn layer_matrices(
    layer: &MuseGlimmerLayerWeights,
) -> [(&QuantMat, &PuliAux); LAYER_SLOTS] {
    let p = &layer.puli;
    [
        (&layer.attn_wq, &p.wq),
        (&layer.attn_wk, &p.wk),
        (&layer.attn_wv, &p.wv),
        (&layer.attn_gate, &p.gate),
        (&layer.attn_wo, &p.wo),
        (&layer.ffn_gate, &p.ffn_gate),
        (&layer.ffn_up, &p.ffn_up),
        (&layer.ffn_down, &p.ffn_down),
    ]
}

/// A model the GPU forwards can run, checked.
pub(crate) struct Model<'a> {
    /// (rows, K) of each layer slot, then of the head.
    pub(crate) shapes: [(usize, usize); LAYER_SLOTS + 1],
    /// The magnitude of every Hadamard entry.
    pub(crate) h0: f32,
    pub(crate) head: (&'a QuantMat, &'a PuliAux),
    pub(crate) embedding: Embedding,
}

impl<'a> Model<'a> {
    pub(crate) fn check(
        p: &MuseGlimmerParams,
        weights: &'a MuseGlimmerTransformerWeights,
        max_positions: usize,
    ) -> Result<Self, String> {
        let puli = weights
            .puli
            .as_ref()
            .ok_or("the file has no puli.hadamard")?;
        let (n, q_dim, kv_dim, n_ff) = (p.n_embd, p.q_dim(), p.kv_dim(), p.n_ff);
        if p.head_dim != WIDTH
            || max_positions == 0
            || weights.layers.is_empty()
            || p.n_kv_head == 0
            || !p.n_head.is_multiple_of(p.n_kv_head)
            || [n, q_dim, n_ff]
                .iter()
                .any(|k| *k == 0 || !k.is_multiple_of(PULI_HADAMARD_N))
        {
            return Err(format!("shape {p:?}"));
        }
        let shapes = [
            (q_dim, n),
            (kv_dim, n),
            (kv_dim, n),
            (q_dim, n),
            (n, q_dim),
            (n_ff, n),
            (n_ff, n),
            (n, n_ff),
            (p.vocab_size, n),
        ];
        let head = (&weights.output, &puli.output);
        for layer in &weights.layers {
            for (slot, matrix) in layer_matrices(layer).into_iter().enumerate() {
                check_matrix(slot, matrix, shapes[slot])?;
            }
            let norms = [
                (&layer.attn_norm, n),
                (&layer.attn_post_norm, n),
                (&layer.ffn_norm, n),
                (&layer.ffn_post_norm, n),
                (&layer.attn_q_norm, WIDTH),
                (&layer.attn_k_norm, WIDTH),
            ];
            if let Some((v, len)) = norms.iter().find(|(v, len)| v.len() != *len) {
                return Err(format!("norm width {} for {len}", v.len()));
            }
        }
        check_matrix(LAYER_SLOTS, head, shapes[LAYER_SLOTS])?;
        let QuantMat::Q41 { blocks, .. } = &weights.tok_embd else {
            return Err("token_embd is not Q4_1".to_string());
        };
        if blocks.len() != p.vocab_size * n / 32
            || puli.tok_embd_d.len() != n
            || weights.output_norm.len() != n
        {
            return Err("token_embd or output_norm size".to_string());
        }
        Ok(Self {
            shapes,
            h0: hadamard_magnitude(puli)?,
            head,
            embedding: Embedding {
                blocks: blocks.clone(),
                sign: puli.tok_embd_d.clone(),
                rope_freq: RopeFreqTable::new(p.rope_theta_swa, WIDTH)
                    .as_slice()
                    .to_vec(),
                x: vec![0.0; n],
                sums: vec![0.0; 4 * n / WIDTH],
                rope: vec![0.0; WIDTH],
            },
        })
    }
}

fn check_matrix(
    slot: usize,
    (mat, aux): (&QuantMat, &PuliAux),
    (rows, k): (usize, usize),
) -> Result<(), String> {
    let fits = (mat.rows(), mat.cols(), aux.d.len()) == (rows, k, k)
        && (aux.ref_.is_empty() || aux.ref_.len() == rows);
    match (fits, mat) {
        (true, QuantMat::PuliT1 { .. } | QuantMat::Q41 { .. }) => Ok(()),
        (true, _) => Err(format!("slot {slot}: weights must be PULI_T1 or Q4_1")),
        (false, _) => Err(format!(
            "slot {slot}: {}x{} for {rows}x{k}, or its aux vectors",
            mat.rows(),
            mat.cols()
        )),
    }
}

/// The host half of the embedding: one Q4_1 row per token.
pub(crate) struct Embedding {
    blocks: Vec<BlockQ4_1>,
    sign: Vec<f32>,
    rope_freq: Vec<f32>,
    pub(crate) x: Vec<f32>,
    /// The exit pass's sums for `x`: only the total of x^2 is set.
    pub(crate) sums: Vec<f32>,
    pub(crate) rope: Vec<f32>,
}

impl Embedding {
    /// Fill `x` with the token's normalized embedding: (row · H) ⊙ sign under
    /// the unweighted RMS norm.
    pub(crate) fn load(&mut self, token: usize, h0: f32, eps: f32) {
        let per_row = self.x.len() / 32;
        let row = &self.blocks[token * per_row..(token + 1) * per_row];
        for (out, block) in self.x.chunks_mut(32).zip(row) {
            let (d, m) = (f16_bits_to_f32(block.d), f16_bits_to_f32(block.m));
            for (j, &byte) in block.qs.iter().enumerate() {
                out[j] = d * f32::from(byte & 15) + m;
                out[j + 16] = d * f32::from(byte >> 4) + m;
            }
        }
        for chunk in self.x.chunks_mut(PULI_HADAMARD_N) {
            walsh_hadamard(chunk, h0);
        }
        let mut sum = 0f64;
        for (v, s) in self.x.iter_mut().zip(&self.sign) {
            *v *= s;
            sum += f64::from(*v) * f64::from(*v);
        }
        let inv = 1.0 / ((sum / self.x.len() as f64 + f64::from(eps)).sqrt() as f32);
        self.x.iter_mut().for_each(|v| *v *= inv);
        self.sums[3] = self
            .x
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>() as f32;
    }

    pub(crate) fn load_rope(&mut self, pos: usize) {
        let half = self.rope.len() / 2;
        for (i, freq) in self.rope_freq.iter().enumerate() {
            let (sin, cos) = (pos as f32 * freq).sin_cos();
            self.rope[i] = cos;
            self.rope[half + i] = sin;
        }
    }
}

/// `x = H x` for the natural-order Walsh matrix whose entries are ±`h0`.
fn walsh_hadamard(x: &mut [f32], h0: f32) {
    let mut half = 1;
    while half < x.len() {
        for pair in x.chunks_mut(2 * half) {
            let (lo, hi) = pair.split_at_mut(half);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    x.iter_mut().for_each(|v| *v *= h0);
}

/// The magnitude every entry of the file's Hadamard matrix shares, after
/// checking that its signs are the natural-order Walsh ones the fast
/// transform computes.
fn hadamard_magnitude(puli: &PuliWeights) -> Result<f32, String> {
    let h0 = puli.hadamard[0];
    let walsh = puli.hadamard.iter().enumerate().all(|(at, &h)| {
        let (i, j) = (at / PULI_HADAMARD_N, at % PULI_HADAMARD_N);
        h == if (i & j).count_ones() & 1 == 1 {
            -h0
        } else {
            h0
        }
    });
    match walsh && h0 > 0.0 {
        true => Ok(h0),
        false => Err("puli.hadamard is not a scaled Walsh matrix".to_string()),
    }
}

/// Every GPU forward against the CPU one, on a small random model.
#[cfg(test)]
pub(crate) mod gate {
    use super::*;
    use crate::puli_q4_1_host::synthetic_q4_1;
    use crate::puli_t1_host::{PULI_T1_BLOCK_SIZE, TestRng};
    use riir_infer_core::quant::puli_t1::BlockPuliT1;
    use riir_infer_core::transformer::muse_glimmer::{
        LayerPuli, MuseGlimmerScratch, build_forward_context, build_kv_cache, forward_muse_glimmer,
    };

    pub(crate) struct Fixture(TestRng);

    impl Fixture {
        fn uniform(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
            (0..len)
                .map(|_| lo + (hi - lo) * (self.0.next_u32() % 4096) as f32 / 4096.0)
                .collect()
        }

        fn signs(&mut self, len: usize) -> Vec<f32> {
            let flip = |v: f32| if v < 0.5 { -1.0 } else { 1.0 };
            self.uniform(len, 0.0, 1.0).into_iter().map(flip).collect()
        }

        fn ternary(&mut self, rows: usize, cols: usize) -> (QuantMat, PuliAux) {
            let mut raw = Vec::new();
            for _ in 0..rows * cols / PULI_T1_BLOCK_SIZE {
                raw.extend((0..26).map(|i| self.0.next_qs_byte(i)));
                raw.extend([0, 8].map(|s| (self.0.next_u32() >> s) as u8));
                raw.push(100 + (self.0.next_u32() % 40) as u8);
            }
            let blocks = bytemuck::pod_collect_to_vec::<u8, BlockPuliT1>(&raw);
            let aux = PuliAux {
                d: self.signs(cols),
                ref_: self.uniform(rows, 0.02, 0.08),
            };
            (QuantMat::PuliT1 { rows, cols, blocks }, aux)
        }

        fn q4_1(&mut self, rows: usize, cols: usize) -> (QuantMat, PuliAux) {
            let raw = synthetic_q4_1(&mut self.0, rows * cols / 32);
            let blocks = bytemuck::pod_collect_to_vec::<u8, BlockQ4_1>(&raw);
            let aux = PuliAux {
                d: self.signs(cols),
                ref_: Vec::new(),
            };
            (QuantMat::Q41 { rows, cols, blocks }, aux)
        }

        fn model(&mut self, p: &MuseGlimmerParams) -> MuseGlimmerTransformerWeights {
            let (n, q, kv) = (p.n_embd, p.q_dim(), p.kv_dim());
            let layers = (0..p.n_layer)
                .map(|il| {
                    let (attn_wq, wq) = self.ternary(q, n);
                    let (attn_wk, wk) = self.q4_1(kv, n);
                    let (attn_wv, wv) = self.q4_1(kv, n);
                    let (attn_wo, wo) = self.ternary(n, q);
                    let (attn_gate, gate) = self.ternary(q, n);
                    let (ffn_gate, gate_aux) = self.ternary(p.n_ff, n);
                    let (ffn_up, up_aux) = self.ternary(p.n_ff, n);
                    let (ffn_down, down_aux) = self.ternary(n, p.n_ff);
                    let mut norm = |len| self.uniform(len, 0.5, 1.5);
                    MuseGlimmerLayerWeights {
                        attn_norm: norm(n),
                        attn_post_norm: norm(n),
                        attn_q_norm: norm(p.head_dim),
                        attn_k_norm: norm(p.head_dim),
                        ffn_norm: norm(n),
                        ffn_post_norm: norm(n),
                        attn_wq,
                        attn_wk,
                        attn_wv,
                        attn_wo,
                        attn_gate,
                        ffn_gate,
                        ffn_up,
                        ffn_down,
                        is_swa: p.is_swa(il),
                        puli: LayerPuli {
                            wq,
                            wk,
                            wv,
                            wo,
                            gate,
                            ffn_gate: gate_aux,
                            ffn_up: up_aux,
                            ffn_down: down_aux,
                        },
                    }
                })
                .collect();
            let (tok_embd, embd_aux) = self.q4_1(p.vocab_size, n);
            let (output, output_aux) = self.q4_1(p.vocab_size, n);
            let h0 = 0.044_189_453; // 1 / sqrt(512) as f16
            let mut hadamard = vec![0.0; PULI_HADAMARD_N * PULI_HADAMARD_N];
            for (i, row) in hadamard.chunks_mut(PULI_HADAMARD_N).enumerate() {
                row[i] = 1.0;
                walsh_hadamard(row, h0);
            }
            MuseGlimmerTransformerWeights {
                tok_embd,
                output_norm: self.uniform(n, 0.5, 1.5),
                output,
                layers,
                puli: Some(PuliWeights {
                    hadamard,
                    tok_embd_d: embd_aux.d,
                    output: output_aux,
                }),
            }
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot = |x: &[f32], y: &[f32]| -> f64 {
            x.iter()
                .zip(y)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum()
        };
        dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
    }

    pub(crate) fn params() -> MuseGlimmerParams {
        MuseGlimmerParams {
            n_layer: 4,
            n_embd: 1024,
            n_head: 8,
            n_kv_head: 2,
            head_dim: WIDTH,
            n_ff: 1536,
            vocab_size: 700,
            sliding_window: 18,
            swa_pattern: 4,
            rms_eps: 1e-5,
            logit_scale: 0.196,
            softcap: 20.0,
            rope_theta_swa: 500_000.0,
        }
    }

    pub(crate) fn model() -> MuseGlimmerTransformerWeights {
        Fixture(TestRng::new(0x1375_1000)).model(&params())
    }

    /// Past the sliding window (the ring wraps) and attention's blocks of 16
    /// positions, through RoPE and full layers, then again from position 0 for the same bits.
    pub(crate) fn follows_the_cpu<F: PuliForward>(
        load: impl Fn(&MuseGlimmerParams, &MuseGlimmerTransformerWeights, usize) -> Result<F, F::Error>,
    ) {
        let p = params();
        let steps = 40;
        let weights = model();
        let mut gpu = load(&p, &weights, steps).expect("load");
        let mut ctx = build_forward_context(&p, steps);
        let mut cache = build_kv_cache(&p, steps);
        let mut scratch = MuseGlimmerScratch::new(&p, steps);
        let tokens: Vec<usize> = (0..steps).map(|i| (i * 211 + 5) % p.vocab_size).collect();
        let mut first = Vec::new();
        for (pos, &token) in tokens.iter().enumerate() {
            let next = gpu.step(token).expect("step");
            let got = gpu.logits().expect("logits");
            let want =
                forward_muse_glimmer(&mut ctx, &weights, &p, &mut cache, &mut scratch, token, pos);
            let cos = cosine(&got, want);
            println!("position {pos}: cosine {cos:.6}");
            assert!(cos > 0.999, "position {pos}: cosine {cos}");
            let top = got.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(Some(next), got.iter().position(|&v| v == top));
            first.push(got);
        }
        assert!(gpu.step(0).is_err(), "past max_positions");
        gpu.reset();

        // The prefill seam (i1379 T1): ingest the prefix, step the rest, and
        // require the same logits as the sequential run above. The seam sits
        // past the sliding window (18), so the ingested prefix wraps the ring
        // and the stepped remainder reads it.
        let seam = 26;
        gpu.prefill(&tokens[..seam]).expect("prefill");
        for (offset, &token) in tokens[seam..].iter().enumerate() {
            let pos = seam + offset;
            let next = gpu.step(token).expect("step after prefill");
            let got = gpu.logits().expect("logits");
            let want = &first[pos];
            assert!(
                got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()),
                "prefill seam at position {pos}"
            );
            let top = want.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(Some(next), want.iter().position(|&v| v == top));
        }

        // Prefill the whole walk in one call, then confirm the capacity
        // bound still holds after it.
        gpu.reset();
        gpu.prefill(&tokens).expect("prefill all");
        assert!(gpu.step(0).is_err(), "past max_positions after prefill");

        // Replay from position 0 for the same bits as the stepped run.
        gpu.reset();
        for (&token, want) in tokens.iter().zip(&first) {
            gpu.step(token).expect("step");
            let got = gpu.logits().expect("logits");
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn puli_forward_refuses_what_it_cannot_run() {
        let p = params();
        let mut weights = model();
        assert!(Model::check(&p, &weights, 4).is_ok());
        assert!(Model::check(&p, &weights, 0).is_err());
        weights.layers[2].attn_norm.pop();
        assert!(Model::check(&p, &weights, 4).is_err(), "norm width");
        weights.layers[2].attn_norm.push(1.0);
        weights.layers[1].puli.wo.d.pop();
        assert!(Model::check(&p, &weights, 4).is_err(), "sign width");
        weights.layers[1].puli.wo.d.push(1.0);
        if let Some(puli) = &mut weights.puli {
            puli.hadamard[513] *= -1.0;
        }
        assert!(Model::check(&p, &weights, 4).is_err(), "not Walsh");
        weights.puli = None;
        assert!(Model::check(&p, &weights, 4).is_err());
    }
}

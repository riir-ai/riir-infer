//! Model layout — the unified parameter-offset table.
//!
//! Ported from the frozen reference ports: the base shape is the Omni port's
//! generalized `Layout` (parameterized h), extended with the pixel port's
//! RGB depthwise-stem arm (issue 1329 row 3) so both frozen surfaces are
//! expressible. Offset order is the bit-parity contract: `init_params`
//! consumes the seeded RNG stream in exactly this order, so any reordering
//! breaks the recorded fixtures.

use crate::rng::Rng;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Rgb,
    Token,
}

/// Stem depth: taps per channel of the causal depthwise conv (pixel port).
pub const STEM_K: usize = 4;

#[derive(Clone)]
pub struct Layout {
    pub kind: Kind,
    pub v: usize, // vocab (token) or 0
    pub ffn: usize,
    pub h: usize,
    pub heads: usize,
    pub layers: usize,
    /// RGB only: the k=4 per-channel causal depthwise stem over the packed
    /// byte stream sits before the 3×h embedding (pixel port, env-armed at
    /// its birthplace; the runtime carries the layout support, the arm reads
    /// OFF unless the caller constructs with `stem = true`).
    pub stem: bool,
    pub offs: Vec<(usize, usize)>, // (start, len) in canonical order
    pub total: usize,
}

impl Layout {
    /// The pixel port's constructor: h = 64, 2 layers, 4 heads.
    pub fn pixel(kind: Kind, v: usize, ffn: usize, p: usize, stem: bool) -> Layout {
        Layout::with_layers(kind, v, ffn, p, 2, 64, stem)
    }
    pub fn with_layers(
        kind: Kind,
        v: usize,
        ffn: usize,
        p: usize,
        layers: usize,
        h: usize,
        stem: bool,
    ) -> Layout {
        Layout::full(kind, v, ffn, p, layers, 4, h, stem)
    }
    #[allow(clippy::too_many_arguments)] // layout table: every knob is load-bearing
    pub fn full(
        kind: Kind,
        v: usize,
        ffn: usize,
        p: usize,
        layers: usize,
        heads: usize,
        h: usize,
        stem: bool,
    ) -> Layout {
        let mut offs: Vec<(usize, usize)> = Vec::new();
        let mut cur = 0usize;
        let push = |len: usize, offs: &mut Vec<(usize, usize)>, cur: &mut usize| {
            offs.push((*cur, len));
            *cur += len;
        };
        match kind {
            Kind::Rgb => {
                push(h * 3, &mut offs, &mut cur);
                push(h, &mut offs, &mut cur);
            }
            Kind::Token => {
                push(v * h, &mut offs, &mut cur);
                push(0, &mut offs, &mut cur);
            }
        }
        push(p * h, &mut offs, &mut cur);
        for _ in 0..layers {
            push(h, &mut offs, &mut cur); // ln1w
            push(h, &mut offs, &mut cur); // ln1b
            push(3 * h * h, &mut offs, &mut cur); // qkvw
            push(0, &mut offs, &mut cur); // qkvb (attention_bias=False)
            push(h * h, &mut offs, &mut cur); // projw
            push(0, &mut offs, &mut cur); // projb (attention_bias=False)
            push(h, &mut offs, &mut cur); // ln2w
            push(h, &mut offs, &mut cur); // ln2b
            push(ffn * h, &mut offs, &mut cur); // f1w
            push(ffn, &mut offs, &mut cur); // f1b
            push(h * ffn, &mut offs, &mut cur); // f2w
            push(h, &mut offs, &mut cur); // f2b
        }
        push(h, &mut offs, &mut cur); // lnfw
        push(h, &mut offs, &mut cur); // lnfb
        let heads_out = match kind {
            Kind::Rgb => 3,
            Kind::Token => 1,
        };
        let out_dim = match kind {
            Kind::Rgb => 256,
            Kind::Token => v,
        };
        for _ in 0..heads_out {
            push(out_dim * h, &mut offs, &mut cur); // headw
            push(out_dim, &mut offs, &mut cur); // headb
        }
        if kind == Kind::Rgb {
            // chain-rule channel head: G conditions on R, B on R and G
            push(256 * h, &mut offs, &mut cur); // condition_r
            push(256 * h, &mut offs, &mut cur); // condition_g
            if stem && kind == Kind::Rgb {
                push(3 * STEM_K, &mut offs, &mut cur); // stem dw taps (identity init)
            }
        }
        Layout {
            kind,
            v,
            ffn,
            h,
            heads,
            layers,
            stem: stem && kind == Kind::Rgb,
            offs,
            total: cur,
        }
    }
    pub fn s(&self, i: usize) -> (usize, usize) {
        self.offs[i]
    }
    pub fn off(&self, i: usize) -> usize {
        self.offs[i].0
    }
    /// Max sequence length (the position table size).
    pub fn max_pos(&self) -> usize {
        self.offs[2].1 / self.h
    }
}

/// Draw the initial parameter vector (the ports' seeded init). Class per
/// slot: `'w'` = N(0, 0.02) draws, `'o'` = ones (LayerNorm scales), `'z'` =
/// zeros (biases). The stem taps boot as the identity kernel `[0, 0, 0, 1]`
/// per channel (the arm boots at the baseline model).
pub fn init_params(layout: &Layout, rng: &mut Rng) -> Vec<f32> {
    let layers = layout.layers;
    let mut params = vec![0.0f32; layout.total];
    for (i, &(start, len)) in layout.offs.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let class = if i == 0 {
            'w' // embedding weight
        } else if i == 1 {
            'z' // rgb embedding bias
        } else if i == 2 {
            'w' // position table
        } else if i == 3 + layers * 12 {
            'o' // final ln weight
        } else if i == 4 + layers * 12 {
            'z' // final ln bias
        } else if layout.stem && i + 1 == layout.offs.len() {
            // stem dw taps: identity kernel [0, 0, 0, 1] per channel
            for c in 0..3 {
                params[start + c * STEM_K + (STEM_K - 1)] = 1.0;
            }
            continue;
        } else {
            let bi = i - 3;
            if bi < layers * 12 {
                match bi % 12 {
                    0 | 6 => 'o',
                    2 | 4 | 8 | 10 => 'w',
                    _ => 'z',
                }
            } else {
                let hi = i - (5 + layers * 12);
                if hi >= 6 || hi.is_multiple_of(2) {
                    'w'
                } else {
                    'z'
                }
            }
        };
        match class {
            'w' => {
                let w = rng.normal_vec(len, 0.02);
                params[start..start + len].copy_from_slice(&w);
            }
            'o' => {
                params[start..start + len].fill(1.0);
            }
            _ => {}
        }
    }
    params
}

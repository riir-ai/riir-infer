//! The decode arms' packed-weight session cache (Issue 1333): every
//! decode-path GEMM's `pack_nt16` form built ONCE per session and routed
//! through [`crate::gemm::gemm_nt_packed`] — the m=1 repack tax (an O(k·n)
//! alloc + scatter per step, per layer, per arm) removed. The packed bytes
//! are `pack_nt16`'s own over the same parameter slices, so the outputs are
//! bit-identical to the per-call pack by construction; the trunk and
//! full-pass shapes stay on the plain `gemm_nt` path (their repack amortizes
//! over t rows and must not change their bytes). The cache is a session
//! object the caller owns and drops with the model — never a global.

use crate::gemm::PackedNt16;
use crate::layout::Layout;

/// One transformer block's four decode-path weights, packed (the slots
/// [`crate::eval::decode_step_spelled`] reads: base = 3 + li*12, qkv = +2,
/// proj = +4, f1 = +8, f2 = +10).
pub struct LayerPack {
    pub qkv: PackedNt16,  // h -> 3h
    pub proj: PackedNt16, // h -> h
    pub f1: PackedNt16,   // h -> ffn
    pub f2: PackedNt16,   // ffn -> h
}

/// A decoder stack's per-layer packed weights, built once per session.
pub struct DecoderPack {
    pub layers: Vec<LayerPack>,
}

impl DecoderPack {
    pub fn build(l: &Layout, p: &[f32]) -> Self {
        let h = l.h;
        let ffn = l.ffn;
        let layers = (0..l.layers)
            .map(|li| {
                let base = 3 + li * 12;
                let qkvwi = l.off(base + 2);
                let projwi = l.off(base + 4);
                let f1wi = l.off(base + 8);
                let f2wi = l.off(base + 10);
                LayerPack {
                    qkv: PackedNt16::pack(&p[qkvwi..qkvwi + 3 * h * h], h, 3 * h),
                    proj: PackedNt16::pack(&p[projwi..projwi + h * h], h, h),
                    f1: PackedNt16::pack(&p[f1wi..f1wi + ffn * h], h, ffn),
                    f2: PackedNt16::pack(&p[f2wi..f2wi + h * ffn], ffn, h),
                }
            })
            .collect();
        DecoderPack { layers }
    }
}

/// The score heads' packed weights (h -> 256 per channel). The stop
/// projections are n=1 mat-vec calls — no pack, plain path.
pub struct HeadPack {
    pub heads: [PackedNt16; 3],
}

impl HeadPack {
    /// `head_base` is the Layout slot of the first head's weight (the R
    /// channel); G and B follow at +2, +4.
    pub fn build(l: &Layout, p: &[f32], head_base: usize) -> Self {
        let h = l.h;
        let heads = std::array::from_fn(|c| {
            let hwi = l.off(head_base + c * 2);
            PackedNt16::pack(&p[hwi..hwi + 256 * h], h, 256)
        });
        HeadPack { heads }
    }
}

/// The pixel-LM draw arm's session pack (Issue 1333): the 3→h embed, the
/// decoder stack, and the three 256-way channel heads.
pub struct PixelDrawPack {
    pub emb: PackedNt16, // 3 -> h (Layout slot 0)
    pub dec: DecoderPack,
    pub heads: HeadPack,
}

impl PixelDrawPack {
    pub fn build(l: &Layout, p: &[f32]) -> Self {
        let (emb_w, _) = l.s(0);
        let h = l.h;
        PixelDrawPack {
            emb: PackedNt16::pack(&p[emb_w..emb_w + h * 3], 3, h),
            dec: DecoderPack::build(l, p),
            heads: HeadPack::build(l, p, 5 + l.layers * 12),
        }
    }
}

/// The omni decode arm's cross-attention block's four om-side weights,
/// packed (the slots `cross_attn_fwd` reads: q, o, f1w, f2w).
pub struct CrossPack {
    pub q: PackedNt16,  // h -> h
    pub o: PackedNt16,  // h -> h
    pub f1: PackedNt16, // h -> ffn
    pub f2: PackedNt16, // ffn -> h
}

/// The omni decode arm's session pack (Issue 1333): the 3→h embed, the
/// decoder stack, the cross-attention block, and the three channel heads.
/// Built from the omni layout's decoder `Layout` + the two parameter vectors
/// (the build impl lives beside the omni layout definition).
pub struct OmniDecodePack {
    pub emb: PackedNt16, // 3 -> h (dec slot 0)
    pub dec: DecoderPack,
    pub cross: CrossPack,
    pub heads: HeadPack,
}

/// The exact-literal demote (the env-switch law): `RIIR_BYTEPATCH_PACKED_DECODE=0`
/// restores the per-call repack byte-identically; unset or any other value
/// arms the session cache (the measured default, the lane's bench record).
pub fn packed_decode_armed() -> bool {
    static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ARMED.get_or_init(|| std::env::var("RIIR_BYTEPATCH_PACKED_DECODE").as_deref() != Ok("0"))
}

/// Immutable, model-bound step weights. Construct with `Cpd::packed_steps`
/// or `Mega::packed_steps` under the opt-in `step_pack` feature. Requests
/// can share the weights while keeping independent rolling state.
pub struct PackedSteps<'a, M> {
    model: &'a M,
    pub(crate) inputs: Box<[PackedNt16]>,
    pub(crate) outputs: Box<[PackedNt16]>,
    pub(crate) blocks: Box<[StepBlock]>,
    bytes: usize,
}

pub(crate) struct StepBlock {
    pub qkv: PackedNt16,
    pub proj: PackedNt16,
    pub gate: PackedNt16,
    pub up: PackedNt16,
    pub down: PackedNt16,
}

impl<'a, M> PackedSteps<'a, M> {
    /// The model borrowed for the lifetime of these packs.
    pub fn model(&self) -> &'a M {
        self.model
    }

    /// Requested bytes for this object, descriptors and packed tiles.
    /// Excludes allocator bookkeeping, model parameters and request state.
    pub fn resident_bytes(&self) -> usize {
        self.bytes
    }

    /// Each head is (parameter offset, input width, output width). Walk
    /// without allocating first, so an insufficient budget never builds
    /// even a partial pack. NT packs complete groups of 16 outputs only.
    #[cfg(feature = "step_pack")]
    pub(crate) fn build(
        model: &'a M,
        p: &[f32],
        budget: usize,
        inputs: impl Iterator<Item = (usize, usize, usize)> + Clone,
        outputs: impl Iterator<Item = (usize, usize, usize)> + Clone,
        blocks: impl Iterator<Item = [usize; 5]> + Clone,
        (d, ff): (usize, usize),
    ) -> Result<Self, usize> {
        let blocks = blocks.map(|[qkv, proj, gate, up, down]| {
            [
                (qkv, d, 3 * d),
                (proj, d, d),
                (gate, d, ff),
                (up, d, ff),
                (down, ff, d),
            ]
        });
        let bytes = inputs
            .clone()
            .chain(outputs.clone())
            .chain(blocks.clone().flatten())
            .try_fold(size_of::<Self>(), |total, (_, k, n)| {
                let tiles = if cfg!(target_arch = "aarch64") {
                    n / 16
                } else {
                    0
                };
                total
                    .checked_add(size_of::<PackedNt16>())?
                    .checked_add(tiles.checked_mul(k)?.checked_mul(16 * size_of::<f32>())?)
            })
            .ok_or(usize::MAX)?;
        if bytes > budget {
            return Err(bytes);
        }
        let pack = |(offset, k, n): (usize, usize, usize)| {
            PackedNt16::pack(&p[offset..offset + k * n], k, n)
        };
        Ok(Self {
            model,
            bytes,
            inputs: inputs.map(pack).collect(),
            outputs: outputs.map(pack).collect(),
            blocks: blocks
                .map(|specs| {
                    let [qkv, proj, gate, up, down] = specs.map(pack);
                    StepBlock {
                        qkv,
                        proj,
                        gate,
                        up,
                        down,
                    }
                })
                .collect(),
        })
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_nt(
    packed: Option<&PackedNt16>,
    a: &[f32],
    w: &[f32],
    m: usize,
    k: usize,
    n: usize,
    c: &mut [f32],
    threads: usize,
) {
    match packed {
        Some(pk) => crate::gemm::gemm_nt_packed(a, w, pk, m, k, n, c, threads),
        None => crate::gemm::gemm_nt(a, w, m, k, n, c, threads),
    }
}

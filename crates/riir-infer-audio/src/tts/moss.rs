//! MOSS-TTS-Nano static export at itsmechico/moss-tts-nano-coreml-ane
//! revision abd6964f01c4f024460a93ea9a095d30f557696f (issue 1392).
use riir_infer_ane::{ArtifactPin, ComputeUnits, LoadedModel, Placement, PlanWalk, load_model};
use std::path::Path;

/// Published static functions. Global functions share the same package.
#[derive(Debug, Clone, Copy)]
pub enum Stage {
    Prefill128,
    Prefill256,
    Prefill512,
    Step256,
    Step512,
    Step1024,
    Frame12,
    Frame16,
    Chunk,
}
impl Stage {
    pub const ALL: [Self; 9] = [
        Self::Prefill128,
        Self::Prefill256,
        Self::Prefill512,
        Self::Step256,
        Self::Step512,
        Self::Step1024,
        Self::Frame12,
        Self::Frame16,
        Self::Chunk,
    ];

    /// Report placement even when mixed. Consumers must gate on Placement::passes.
    pub fn probe(self, root: &Path) -> Result<Placement, riir_infer_ane::Error> {
        self.load(root, ComputeUnits::CpuAndNe)
            .map(|(_, placement)| placement)
    }

    /// Load for explicit qualification. Always inspect returned placement before promotion.
    pub fn load(
        self,
        root: &Path,
        units: ComputeUnits,
    ) -> Result<(LoadedModel, Placement), riir_infer_ane::Error> {
        let global = (
            "GlobalDecoder.mlpackage",
            "2c850a49245a3c3acf25036bee6e65354e60e671c853f948363d780b8b8c61a9",
            222272622,
        );
        let local = (
            "LocalDecoder.mlpackage",
            "daa93c8675bbe2c65df3aef62e4ecfacf2e72a7c3027e8c4384124961b2961a0",
            63579560,
        );
        let codec = (
            "CodecDecoder.mlpackage",
            "8f12bc4958ad63ed197d7849fcc2e96cdfb2922e64818daea6b88425d06de7af",
            25933363,
        );
        let ((package, digest, bytes), function) = match self {
            Self::Prefill128 => (global, "prefill_128"),
            Self::Prefill256 => (global, "prefill_256"),
            Self::Prefill512 => (global, "prefill_512"),
            Self::Step256 => (global, "step_256"),
            Self::Step512 => (global, "step_512"),
            Self::Step1024 => (global, "step_1024"),
            Self::Frame12 => (local, "frame_12"),
            Self::Frame16 => (local, "frame_16"),
            Self::Chunk => (codec, "chunk_12"),
        };
        load_model(
            &root.join(package),
            &ArtifactPin {
                digest: digest.into(),
                files: 3,
                bytes,
            },
            units,
            Some(function),
            "RIIR_MOSS_CACHE",
            "riir-infer/moss",
            "restore the pinned MOSS packages from issue 1392",
            PlanWalk::Verify,
        )
    }
}

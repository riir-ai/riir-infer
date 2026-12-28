//! Plan 627 / Issue 1384 — the element type the Metal MLA decode and prefill
//! kernels read the latent and rope caches as.
//!
//! The kernels upcast every cache load to f32; scores, softmax and
//! accumulation stay f32. [`MlaCacheElement::F16`] halves the cache footprint
//! (2 GiB → 1 GiB per DSA layer at 1M context) and the bytes each step reads,
//! at the cost of rounding the cache to f16 when it is written.

#![cfg(all(
    any(feature = "mla_metal_decode", feature = "mla_metal_prefill"),
    target_os = "macos"
))]

use metal::{Buffer, Device, MTLResourceOptions};

/// Storage element of the latent and rope caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MlaCacheElement {
    #[default]
    F32,
    /// IEEE half, behind the opt-in `mla_metal_f16_cache` feature.
    #[cfg(feature = "mla_metal_f16_cache")]
    F16,
}

impl MlaCacheElement {
    /// Bytes per cache element.
    pub fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            #[cfg(feature = "mla_metal_f16_cache")]
            Self::F16 => 2,
        }
    }

    /// The MSL preamble selecting the kernels' `CACHE_T`.
    pub(crate) fn msl_source(self, body: &str) -> String {
        let element = match self {
            Self::F32 => "float",
            #[cfg(feature = "mla_metal_f16_cache")]
            Self::F16 => "half",
        };
        format!("#define CACHE_T {element}\n{body}")
    }

    /// A shared buffer holding `values` in this element type. Metal rejects
    /// zero-length buffers, so an empty slice yields a one-element buffer the
    /// kernels never read.
    pub fn upload(self, device: &Device, values: &[f32]) -> Buffer {
        let length = (values.len().max(1) * self.size()) as u64;
        if values.is_empty() {
            return device.new_buffer(length, MTLResourceOptions::StorageModeShared);
        }
        match self {
            Self::F32 => device.new_buffer_with_data(
                values.as_ptr() as *const _,
                length,
                MTLResourceOptions::StorageModeShared,
            ),
            #[cfg(feature = "mla_metal_f16_cache")]
            Self::F16 => {
                let halves: Vec<half::f16> = values.iter().map(|&x| half::f16::from_f32(x)).collect();
                device.new_buffer_with_data(
                    halves.as_ptr() as *const _,
                    length,
                    MTLResourceOptions::StorageModeShared,
                )
            }
        }
    }

    /// `values` rounded through this element type and back: the cache the
    /// kernels actually see, for references.
    pub fn round_trip(self, values: &[f32]) -> Vec<f32> {
        match self {
            Self::F32 => values.to_vec(),
            #[cfg(feature = "mla_metal_f16_cache")]
            Self::F16 => values
                .iter()
                .map(|&x| half::f16::from_f32(x).to_f32())
                .collect(),
        }
    }
}

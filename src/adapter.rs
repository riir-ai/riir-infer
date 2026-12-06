//! Frozen-weight adapter artifacts (Issue 1208): the deployment half of
//! post-training adapters that write no new weight values.
//!
//! Overlay classes: the deletion mask ([`mask_codec`]) and the
//! allocation mask ([`mask_search`], Issue 1301 — the budgeted
//! search-allocate-gate lane beside it). Hot-swap dispatch is an
//! extension of the existing overlay seam (T2), never a parallel
//! system.

#[cfg(feature = "deltanet_inference")]
pub mod f32_apply;
pub mod fkl;
pub mod geometry;
pub mod hf_ingest;
pub mod mask_codec;
pub mod mask_search;
pub mod mint;
pub mod q2_apply;
pub mod wanda;

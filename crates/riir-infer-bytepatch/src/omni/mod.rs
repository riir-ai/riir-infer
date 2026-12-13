//! The Omni runtime: bidirectional source encoder + cross-attention over the
//! autoregressive byte-patch decoder, UTF-8-transition masked generation.
//!
//! Ported from the frozen pixel-omni-rs port (`omni.rs` + the runtime half of
//! its `model.rs`); provenance and scope notes live in the crate root docs.

pub mod model;

pub use omni_mod::*;

#[path = "omni.rs"]
mod omni_mod;

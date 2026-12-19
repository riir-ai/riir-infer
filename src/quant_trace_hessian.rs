//! Issue 1243 T3-d — the trace-Hessian arm (feature-gated, OFFLINE).
//!
//! The feature gate re-exports the pure-statistics core from
//! [`crate::trace_hessian`] (layer-streamed diagonal-Hessian proxy +
//! per-family requant planning). GPU wiring (forward_token_capture
//! integration) lands in the next slice; this module is the OFFLINE
//! instrument surface, never a serving path.

pub use crate::trace_hessian::{plan_family_requant, FamilyRequantPlan, LayerHessian};

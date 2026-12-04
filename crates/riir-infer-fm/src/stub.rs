//! The stub arm: feature `apple-fm` off, or not macOS. Every call answers
//! `Unavailable(NotBuilt)` so consumers fall through to their next leg.

use std::time::Duration;

use crate::{FmError, UnavailableReason};

pub(crate) fn availability() -> Result<(), UnavailableReason> {
    Err(UnavailableReason::NotBuilt)
}

pub(crate) fn prewarm(_instructions: &str) {}

pub(crate) fn respond(
    _instructions: &str,
    _prompt: &str,
    _max_tokens: u32,
    _deadline: Duration,
) -> Result<String, FmError> {
    Err(FmError::Unavailable(UnavailableReason::NotBuilt))
}

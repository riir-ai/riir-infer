//! The live arm: `foundation-models` 0.12.4 (macOS, feature `apple-fm`).

use std::sync::Once;
use std::time::Duration;

use foundation_models::async_api::AsyncSession;
use foundation_models::{
    Availability, FMError, GenerationOptions, LanguageModelSession, SamplingMode,
    SystemLanguageModel, Unavailability,
};

use crate::{FmError, UnavailableReason, block_on_deadline};

fn reason(u: Unavailability) -> UnavailableReason {
    match u {
        Unavailability::OsTooOld => UnavailableReason::OsTooOld,
        Unavailability::DeviceNotEligible => UnavailableReason::DeviceNotEligible,
        Unavailability::AppleIntelligenceNotEnabled => UnavailableReason::AppleIntelligenceOff,
        Unavailability::ModelNotReady => UnavailableReason::ModelNotReady,
        _ => UnavailableReason::Unknown,
    }
}

pub(crate) fn availability() -> Result<(), UnavailableReason> {
    match SystemLanguageModel::availability() {
        Availability::Available => Ok(()),
        Availability::Unavailable(u) => Err(reason(u)),
        _ => Err(UnavailableReason::Unknown),
    }
}

fn map_err(e: FMError) -> FmError {
    match e {
        FMError::ModelUnavailable { reason: u, .. } => FmError::Unavailable(reason(u)),
        FMError::AssetsUnavailable(_) => FmError::Unavailable(UnavailableReason::ModelNotReady),
        FMError::ConcurrentRequests(_) | FMError::RateLimited(_) => FmError::Busy,
        FMError::GuardrailViolation(m) | FMError::Refusal(m) => FmError::Refused(m.to_string()),
        FMError::ContextWindowExceeded(_) => FmError::ContextWindowExceeded,
        other => FmError::Failed(other.to_string()),
    }
}

/// The framework's warm-up runs on the session object, so the one session
/// that carries it is kept for the process lifetime (one bounded leak,
/// at most once per process).
pub(crate) fn prewarm(instructions: &str) {
    static ONCE: Once = Once::new();
    if availability().is_err() {
        return;
    }
    ONCE.call_once(|| {
        if let Ok(s) = LanguageModelSession::with_instructions(instructions) {
            s.prewarm();
            std::mem::forget(s);
        }
    });
}

pub(crate) fn respond(
    instructions: &str,
    prompt: &str,
    max_tokens: u32,
    deadline: Duration,
) -> Result<String, FmError> {
    availability().map_err(FmError::Unavailable)?;
    let session = LanguageModelSession::with_instructions(instructions).map_err(map_err)?;
    let options = GenerationOptions::new()
        .with_maximum_response_tokens(max_tokens)
        .with_sampling(SamplingMode::Greedy);
    let fut = AsyncSession::new(&session)
        .respond_with_options(prompt, options)
        .map_err(map_err)?;
    match block_on_deadline(fut, deadline) {
        Some(Ok(r)) => Ok(r.content),
        Some(Err(e)) => Err(map_err(e)),
        None => Err(FmError::DeadlineExceeded(deadline)),
    }
}

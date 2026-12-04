//! Apple's on-device FoundationModels LLM as a local one-shot responder
//! (`.issues/1299`, riir-react Proposal 001 T8.2).
//!
//! The consumer is a hint provider: it asks one short question, expects
//! one short line back, and must never hang its decide loop. So the
//! surface is deliberately small:
//!
//! - [`availability`]: can this box answer at all, with a typed reason.
//! - [`FmResponder::respond`]: one prompt in, one string out, bounded by
//!   `max_tokens` AND a wall-clock deadline, with typed refusals
//!   ([`FmError::Unavailable`], [`FmError::Busy`],
//!   [`FmError::DeadlineExceeded`], ...).
//!
//! # Stateless by measurement
//!
//! Every `respond` opens a FRESH framework session. A reused session keeps
//! its transcript, and its latency climbed 205 → 308 ms over 8 identical
//! hints (amo, M5 Ultra, macOS 27.2); fresh sessions stayed flat at
//! 206–211 ms once the model was warm. A hint is one-shot, so history is
//! pure cost. Call [`FmResponder::prewarm`] once to pay the ~2.6 s cold
//! load off the critical path.
//!
//! # Build posture
//!
//! The live arm is feature `apple-fm` on macOS only. The default build and
//! every non-macOS build compile the same typed API with a stub whose
//! every call returns `Unavailable(NotBuilt)`, so a consumer can wire the
//! provider unconditionally and fall through to its next ladder leg.
//!
//! A consumer that links its OWN binary with `apple-fm` on must add the
//! Swift runtime rpath in its build script (cargo does not forward a
//! dependency's link args):
//!
//! ```text
//! println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
//! ```

use core::fmt;
use std::time::Duration;

mod deadline;
pub use deadline::block_on_deadline;

#[cfg(all(feature = "apple-fm", target_os = "macos"))]
mod live;
#[cfg(all(feature = "apple-fm", target_os = "macos"))]
use live as imp;

#[cfg(not(all(feature = "apple-fm", target_os = "macos")))]
mod stub;
#[cfg(not(all(feature = "apple-fm", target_os = "macos")))]
use stub as imp;

/// Why the on-device model cannot answer on this box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum UnavailableReason {
    /// This build carries no live arm (feature `apple-fm` off, or not macOS).
    NotBuilt,
    /// The OS predates FoundationModels (macOS 26).
    OsTooOld,
    /// The hardware cannot run Apple Intelligence (Intel, or too old).
    DeviceNotEligible,
    /// Apple Intelligence is supported but switched off in System Settings.
    AppleIntelligenceOff,
    /// Model assets are still downloading.
    ModelNotReady,
    /// The framework reported a reason this crate does not know.
    Unknown,
}

impl fmt::Display for UnavailableReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotBuilt => "built without the apple-fm arm",
            Self::OsTooOld => "OS older than macOS 26",
            Self::DeviceNotEligible => "device not eligible for Apple Intelligence",
            Self::AppleIntelligenceOff => "Apple Intelligence is off",
            Self::ModelNotReady => "model assets not ready",
            Self::Unknown => "unknown unavailability",
        })
    }
}

/// A typed refusal from [`FmResponder::respond`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FmError {
    /// The model cannot answer on this box; fall through to the next leg.
    Unavailable(UnavailableReason),
    /// Another request is in flight (this responder's own single-flight
    /// guard, or the framework's concurrency / rate limit).
    Busy,
    /// The deadline passed; the in-flight generation was cancelled.
    DeadlineExceeded(Duration),
    /// The model or its guardrails declined the prompt.
    Refused(String),
    /// The prompt plus instructions do not fit the context window.
    ContextWindowExceeded,
    /// Any other generation failure (the framework's message).
    Failed(String),
}

impl fmt::Display for FmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(r) => write!(f, "foundation model unavailable: {r}"),
            Self::Busy => f.write_str("foundation model busy"),
            Self::DeadlineExceeded(d) => write!(f, "foundation model missed its {d:?} deadline"),
            Self::Refused(m) => write!(f, "foundation model refused: {m}"),
            Self::ContextWindowExceeded => f.write_str("prompt exceeds the context window"),
            Self::Failed(m) => write!(f, "foundation model failed: {m}"),
        }
    }
}

impl std::error::Error for FmError {}

/// `Ok(())` when the on-device model can answer now.
///
/// # Errors
/// The typed reason it cannot.
pub fn availability() -> Result<(), UnavailableReason> {
    imp::availability()
}

/// A one-shot responder with fixed instructions (the system prompt).
///
/// Cheap to construct; holds no framework session (see the crate docs).
/// Concurrent calls on one responder get [`FmError::Busy`] rather than
/// queueing behind each other.
pub struct FmResponder {
    instructions: String,
    in_flight: std::sync::atomic::AtomicBool,
}

impl FmResponder {
    /// A responder whose every request carries `instructions`.
    #[must_use]
    pub fn new(instructions: impl Into<String>) -> Self {
        Self {
            instructions: instructions.into(),
            in_flight: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// The instructions every request carries.
    #[must_use]
    pub fn instructions(&self) -> &str {
        &self.instructions
    }

    /// Start loading the model in the background so the first real
    /// `respond` skips the cold load. Returns immediately; a no-op when
    /// the model is unavailable.
    pub fn prewarm(&self) {
        imp::prewarm(&self.instructions);
    }

    /// Answer `prompt` with at most `max_tokens` tokens, greedily sampled,
    /// within `deadline` of the call.
    ///
    /// # Errors
    /// A typed [`FmError`]; on `DeadlineExceeded` the generation has been
    /// cancelled, not abandoned.
    pub fn respond(
        &self,
        prompt: &str,
        max_tokens: u32,
        deadline: Duration,
    ) -> Result<String, FmError> {
        use std::sync::atomic::Ordering;
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Err(FmError::Busy);
        }
        let _release = InFlight(&self.in_flight);
        imp::respond(&self.instructions, prompt, max_tokens, deadline)
    }
}

/// Clears the single-flight flag on every exit path, panics included.
struct InFlight<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_names_every_variant() {
        let all = [
            FmError::Unavailable(UnavailableReason::NotBuilt),
            FmError::Busy,
            FmError::DeadlineExceeded(Duration::from_millis(5)),
            FmError::Refused("x".into()),
            FmError::ContextWindowExceeded,
            FmError::Failed("y".into()),
        ];
        for e in all {
            assert!(!e.to_string().is_empty());
        }
    }

    #[test]
    fn single_flight_flag_is_released_after_respond() {
        let r = FmResponder::new("i");
        // Whatever the arm answers, the flag must be clear afterwards.
        let _ = r.respond("p", 1, Duration::from_millis(1));
        assert!(!r.in_flight.load(std::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn concurrent_call_is_refused_busy() {
        let r = FmResponder::new("i");
        r.in_flight
            .store(true, std::sync::atomic::Ordering::Release);
        assert_eq!(
            r.respond("p", 1, Duration::from_secs(1)),
            Err(FmError::Busy)
        );
    }

    #[cfg(not(all(feature = "apple-fm", target_os = "macos")))]
    #[test]
    fn stub_answers_not_built() {
        assert_eq!(availability(), Err(UnavailableReason::NotBuilt));
        assert_eq!(
            FmResponder::new("i").respond("p", 4, Duration::from_secs(1)),
            Err(FmError::Unavailable(UnavailableReason::NotBuilt))
        );
    }
}

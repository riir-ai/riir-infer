use cubecl_core::server::ServerError;
use cubecl_environment::backtrace::BackTrace;
use cudarc::driver::sys::{CUevent_flags, CUevent_st, CUevent_wait_flags, CUstream_st};

/// A fence is simply an [event](CUevent_st) created on a [stream](CUevent_st) that you can wait
/// until completion.
///
/// This is useful for doing synchronization outside of the compute server, which is normally
/// locked by a mutex or a channel. This allows the server to continue accepting other tasks.
#[derive(Debug)]
pub struct Fence {
    event: *mut CUevent_st,
}

// If we don't close the stream or destroy the event, it is safe.
//
// # Safety
//
// Since streams are never closed and we destroy the event after waiting, which consumes the
// [Fence], it is safe.
unsafe impl Send for Fence {}

#[allow(unused)]
impl Fence {
    /// Create a new [Fence] on the given stream.
    ///
    /// # Notes
    ///
    /// The [stream](CUevent_st) must be initialized.
    ///
    /// riir-train plan 485 fence-fix patch (fork of cubecl-cuda 0.11.0-pre.2,
    /// the sole delta from the published crate): the event is recorded with
    /// [`CU_EVENT_RECORD_EXTERNAL`], not `cuEventRecord`. A plain record on a
    /// stream that is mid-`cuStreamBeginCapture` fails with
    /// `CUDA_ERROR_CAPTURED_EVENT` (event bookkeeping may not join a capture),
    /// which turned every `Fence::new` reachable during a capture window into
    /// an `unwrap()` panic on the server/GC threads — the
    /// `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` cascade that killed the
    /// graph-capture lane (riir-train plan 485 smoke v6). `EXTERNAL` is
    /// defined by the driver as *identical to a plain record* outside a
    /// capture; during one, the event is simply not part of the graph, so
    /// fences stay correct everywhere while capture windows survive them.
    /// Upstream issue: tracel-ai/cubecl (capture-unaware fences); remove this
    /// fork once upstream ships a capture-aware record.
    pub fn new(stream: *mut CUstream_st) -> Self {
        // SAFETY: `stream` must be a valid, initialized CUDA stream (enforced by the doc
        // contract). The event is created and immediately recorded on the stream.
        unsafe {
            let event =
                cudarc::driver::result::event::create(CUevent_flags::CU_EVENT_DEFAULT).unwrap();
            let status = cudarc::driver::sys::cuEventRecordWithFlags(
                event,
                stream,
                cudarc::driver::sys::CUevent_record_flags::CU_EVENT_RECORD_EXTERNAL as core::ffi::c_uint,
            )
            .result();
            if let Err(err) = status {
                // Preserve the historical panic shape on a genuine failure (bad
                // stream handle, driver torn down): callers `unwrap()` this
                // constructor today, and a silent Fence that never fires would
                // corrupt drop-queue lifetimes. Only the capture-path failure
                // class is eliminated by `EXTERNAL` above.
                panic!("Fence::new: cuEventRecordWithFlags failed: {err}");
            }

            Self { event }
        }
    }

    /// Wait for the [Fence] to be reached, ensuring that all previous tasks enqueued to the
    /// [stream](CUstream_st) are completed.
    pub fn wait_sync(self) -> Result<(), ServerError> {
        // SAFETY: `self.event` is a valid event created in `Fence::new`. We synchronize
        // (block) until the event completes, then destroy it. `self` is consumed so the
        // event cannot be double-freed.
        unsafe {
            cudarc::driver::result::event::synchronize(self.event).map_err(|err| {
                ServerError::Generic {
                    reason: format!("{err}"),
                    backtrace: BackTrace::capture(),
                }
            })?;
            cudarc::driver::result::event::destroy(self.event).map_err(|err| {
                ServerError::Generic {
                    reason: format!("{err}"),
                    backtrace: BackTrace::capture(),
                }
            })?;
        }

        Ok(())
    }

    /// Wait for the [Fence] to be reached, ensuring that all previous tasks enqueued to the
    /// [stream](CUstream_st) are completed on the [original stream](CUstream_st) before new tasks
    /// are registered on the [provided stream](CUstream_st).
    ///
    /// # Notes
    ///
    /// The [stream](CUevent_st) must be initialized.
    pub fn wait_async(self, stream: *mut CUstream_st) {
        // SAFETY: `self.event` is a valid event created in `Fence::new`. `stream` must be
        // a valid CUDA stream. The event is destroyed after the wait, and `self` is consumed
        // so the event cannot be used again.
        unsafe {
            cudarc::driver::result::stream::wait_event(
                stream,
                self.event,
                CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
            )
            .unwrap();
            cudarc::driver::result::event::destroy(self.event).unwrap();
        }
    }
}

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
    /// the sole delta from the published crate): the caller states whether the
    /// stream is mid-capture, and the record picks the legal form — plain
    /// `cuEventRecord` outside a window, `cuEventRecordWithFlags(EXTERNAL)`
    /// inside one. A plain record on a capturing stream fails
    /// `CUDA_ERROR_CAPTURED_EVENT` AND the failed attempt itself aborts the
    /// capture (every later op on the stream reads
    /// `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` — smokes v6/v8 measured the
    /// cascade), so capture state must be known BEFORE the record: probing by
    /// failure cannot work here (smoke v8's retry-on-failure variant landed
    /// every retry in the invalidated state). `EXTERNAL` is cuda.h
    /// capture-only ("invalid when used outside of capture" — smoke v7: it
    /// returns `CUDA_ERROR_ILLEGAL_STATE` on a non-capturing stream), so the
    /// plain form is the exact legacy behavior everywhere else. Upstream
    /// issue: tracel-ai/cubecl (capture-unaware fences); remove this fork
    /// once upstream ships a capture-aware record.
    pub fn new(stream: *mut CUstream_st, capture_recording: bool) -> Self {
        // SAFETY: `stream` must be a valid, initialized CUDA stream (enforced by the doc
        // contract). The event is created and immediately recorded on the stream.
        unsafe {
            let event =
                cudarc::driver::result::event::create(CUevent_flags::CU_EVENT_DEFAULT).unwrap();
            let status = if capture_recording {
                // Mid-window: the EXTERNAL record is the ONLY legal form — the
                // event stays out of the graph, so the capture is untouched.
                cudarc::driver::sys::cuEventRecordWithFlags(
                    event,
                    stream,
                    cudarc::driver::sys::CUevent_record_flags::CU_EVENT_RECORD_EXTERNAL
                        as core::ffi::c_uint,
                )
            } else {
                // Outside any window: the plain record, byte-for-byte the
                // published crate's behavior.
                cudarc::driver::sys::cuEventRecord(event, stream)
            }
            .result();
            if let Err(err) = status {
                // Preserve the historical panic shape on a genuine failure (bad
                // stream handle, driver torn down): callers `unwrap()` this
                // constructor today, and a silent Fence that never fires would
                // corrupt drop-queue lifetimes. With capture-awareness passed
                // in, neither failure class (CAPTURED_EVENT mid-window,
                // ILLEGAL_STATE outside) can be produced by state confusion.
                panic!("Fence::new: cuEventRecord failed: {err}");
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
            // An EXTERNAL event recorded MID-WINDOW cannot complete until the
            // capture closes, and `cuEventSynchronize` on it is refused with
            // the capture error family (`CUDA_ERROR_CAPTURED_EVENT` while the
            // window is live — probe v4 measured exactly this through the GC
            // thread; `STREAM_CAPTURE_UNSUPPORTED`/`_INVALIDATED`/`_UNJOINED`
            // once the window fails or closes around it — the post-v4 probe
            // measured the `UNSUPPORTED` shape). The graceful form: skip the
            // sync on the WHOLE family — the data behind such a fence is
            // definitionally not ready and the capture lane's `stop_capture`
            // refusal (the pre-registered backstop) surfaces the whole window
            // as failed; a panic here would only kill the GC thread and wedge
            // every later drop (probe v4's second cascade arm). None of these
            // codes can occur outside a capture, so the wait is byte-for-byte
            // the published crate's behavior everywhere else.
            let sync_result = cudarc::driver::result::event::synchronize(self.event);
            if let Err(err) = sync_result {
                match err.0 {
                    cudarc::driver::sys::CUresult::CUDA_ERROR_CAPTURED_EVENT
                    | cudarc::driver::sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
                    | cudarc::driver::sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
                    | cudarc::driver::sys::CUresult::CUDA_ERROR_STREAM_CAPTURE_UNJOINED => {}
                    _ => {
                        return Err(ServerError::Generic {
                            reason: format!("{err}"),
                            backtrace: BackTrace::capture(),
                        });
                    }
                }
            }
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
    pub fn wait_async(self, stream: *mut CUstream_st, wait_external: bool) {
        // SAFETY: `self.event` is a valid event created in `Fence::new`. `stream` must be
        // a valid CUDA stream. The event is destroyed after the wait, and `self` is consumed
        // so the event cannot be used again.
        unsafe {
            // `CU_EVENT_WAIT_EXTERNAL` is the wait-side mirror of the record
            // flag: cuda.h pins it "invalid when used outside of capture", so
            // it rides the SAME capture-awareness the record got. A default
            // wait on an event whose last record was EXTERNAL mid-window is
            // refused (`CUDA_ERROR_CAPTURED_EVENT`/`STREAM_CAPTURE_UNSUPPORTED`
            // — smoke v8 measured both classes through this arm).
            let flags = if wait_external {
                CUevent_wait_flags::CU_EVENT_WAIT_EXTERNAL
            } else {
                CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT
            };
            cudarc::driver::result::stream::wait_event(stream, self.event, flags).unwrap();
            cudarc::driver::result::event::destroy(self.event).unwrap();
        }
    }
}

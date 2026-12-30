//! AVAudioEngine streaming playback — the tier-1 PCM half (issue 1392 T5).
//! One float32 [`AVAudioPCMBuffer`] is scheduled per synthesis chunk
//! (non-interleaved, the config's rate and channels); completion detection
//! polls the player's rendered-frame count against the frames scheduled.
//! The engine renders on its own realtime threads while synthesis runs on
//! the caller's thread, so `wait` never pumps a run loop here — the
//! AVSpeech main-thread run-loop law does not apply to AVAudioEngine.

use std::cell::Cell;
use std::io::{Error, ErrorKind, Result};
use std::ptr::null_mut;

use half::f16;
use objc2::{AnyThread, rc::Retained};
use objc2_avf_audio::{
    AVAudioCommonFormat, AVAudioEngine, AVAudioFormat, AVAudioPCMBuffer, AVAudioPlayerNode,
};

/// Tier-1 playback is stereo: the MOSS codec decoder emits an interleaved
/// stereo stream and nothing else.
const CHANNELS: usize = 2;

/// Split interleaved f16-bit stereo words into per-channel f32 samples.
/// Pure so the mapping is testable without an audio device; `out_l` and
/// `out_r` must each hold `pcm.len() / 2` samples.
pub fn split_f16_interleaved(pcm: &[u16], out_l: &mut [f32], out_r: &mut [f32]) {
    let frames = pcm.len() / 2;
    debug_assert_eq!(out_l.len(), frames);
    debug_assert_eq!(out_r.len(), frames);
    for (i, pair) in pcm.as_chunks::<2>().0.iter().enumerate() {
        out_l[i] = f16::from_bits(pair[0]).to_f32();
        out_r[i] = f16::from_bits(pair[1]).to_f32();
    }
}

pub struct PcmPlayer {
    engine: Retained<AVAudioEngine>,
    player: Retained<AVAudioPlayerNode>,
    format: Retained<AVAudioFormat>,
    scheduled: Cell<u64>,
}

impl PcmPlayer {
    /// Build the engine graph (player → main mixer → output) at
    /// `sample_rate` × [`CHANNELS`], float32 non-interleaved, and start it.
    /// A refused graph or a failed start is a loud error — never a silent
    /// fallback to another output path.
    pub fn new(sample_rate: f64) -> Result<Self> {
        // SAFETY: the graph is created, wired, and started on this thread;
        // every retained object stays on it (`Retained` is !Send).
        let (engine, player, format) = unsafe {
            let engine = AVAudioEngine::new();
            let player = AVAudioPlayerNode::new();
            let Some(format) = AVAudioFormat::initWithCommonFormat_sampleRate_channels_interleaved(
                AVAudioFormat::alloc(),
                AVAudioCommonFormat::PCMFormatFloat32,
                sample_rate,
                CHANNELS as u32,
                false,
            ) else {
                return Err(Error::other(format!(
                    "AVAudioFormat refused float32 {CHANNELS}-channel non-interleaved at {sample_rate} Hz"
                )));
            };
            engine.attachNode(&player);
            engine.connect_to_format(&player, &engine.mainMixerNode(), Some(&format));
            if let Err(e) = engine.startAndReturnError() {
                return Err(Error::other(format!("AVAudioEngine start failed: {e:?}")));
            }
            (engine, player, format)
        };
        Ok(Self {
            engine,
            player,
            format,
            scheduled: Cell::new(0),
        })
    }

    /// Schedule one interleaved f16-bit stereo chunk. The PCM buffer is
    /// allocated per chunk (bounded — never per sample) and retained by the
    /// engine once scheduled.
    pub fn schedule_f16_stereo(&self, pcm: &[u16]) -> Result<()> {
        if pcm.is_empty() || !pcm.len().is_multiple_of(CHANNELS) {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "expected non-empty interleaved stereo f16 words",
            ));
        }
        let frames = (pcm.len() / CHANNELS) as u32;
        // SAFETY: the buffer is created for exactly `frames` capacity, its
        // frame length set to `frames`, and both channels filled from `pcm`
        // before it is scheduled; the engine retains the buffer after that.
        unsafe {
            let Some(buffer) = AVAudioPCMBuffer::initWithPCMFormat_frameCapacity(
                AVAudioPCMBuffer::alloc(),
                &self.format,
                frames,
            ) else {
                return Err(Error::other("AVAudioPCMBuffer refused the chunk shape"));
            };
            buffer.setFrameLength(frames);
            let channel_ptrs = buffer.floatChannelData();
            let channels = std::slice::from_raw_parts(channel_ptrs, CHANNELS);
            let l = std::slice::from_raw_parts_mut(channels[0].as_ptr(), frames as usize);
            let r = std::slice::from_raw_parts_mut(channels[1].as_ptr(), frames as usize);
            split_f16_interleaved(pcm, l, r);
            // A nil completion handler is documented; progress is polled
            // through `played_frames` instead of blocks.
            self.player
                .scheduleBuffer_completionHandler(&buffer, null_mut());
        }
        self.scheduled.set(self.scheduled.get() + frames as u64);
        Ok(())
    }

    /// Start the player. With an empty queue it renders silence until the
    /// first scheduled buffer arrives.
    pub fn play(&self) {
        // SAFETY: the engine is started; play is legal before any buffer.
        unsafe { self.player.play() }
    }

    /// Frames the player has rendered so far. The count keeps advancing
    /// (rendering silence) once the queue drains, so `played >= scheduled`
    /// is the completion test; it restarts at zero after `stop`.
    pub fn played_frames(&self) -> u64 {
        // SAFETY: read-only render-time queries on the live graph.
        unsafe {
            let Some(node_time) = self.player.lastRenderTime() else {
                return 0;
            };
            let Some(player_time) = self.player.playerTimeForNodeTime(&node_time) else {
                return 0;
            };
            player_time.sampleTime().max(0) as u64
        }
    }

    /// Total frames scheduled so far.
    pub fn scheduled_frames(&self) -> u64 {
        self.scheduled.get()
    }

    /// Stop playback and the engine. Idempotent.
    pub fn stop(&self) {
        // SAFETY: player and engine stop on their creating thread.
        unsafe {
            self.player.stop();
            self.engine.stop();
        }
    }
}

impl Drop for PcmPlayer {
    fn drop(&mut self) {
        self.stop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_mapping_and_shapes() {
        let pcm: Vec<u16> = [0.25f32, -0.5, 1.0, 0.0, -1.0, 0.125]
            .iter()
            .map(|v| f16::from_f32(*v).to_bits())
            .collect();
        let mut l = vec![0.0; 3];
        let mut r = vec![0.0; 3];
        split_f16_interleaved(&pcm, &mut l, &mut r);
        let want = [0.25, 1.0, -1.0];
        let want_r = [-0.5, 0.0, 0.125];
        for (got, want) in l.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{got} != {want}");
        }
        for (got, want) in r.iter().zip(want_r) {
            assert!((got - want).abs() < 1e-6, "{got} != {want}");
        }
    }
}

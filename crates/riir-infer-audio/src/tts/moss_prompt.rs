//! The MOSS text front-end (issue 1392 T5): SentencePiece encoding plus the
//! exported prompt scaffolding, assembled exactly as the pinned fixture
//! generators (`scripts/moss_prompts.py` / `moss_fixtures.py`) build them.
//! The G1c fixtures are this module's byte oracle — the parity gate compares
//! full padded rows, valid counts and guard token counts.
//!
//! Pins: `config.json`, `tokenizer.model` and `voices/<voice>.json` carry
//! raw single-file BLAKE3 pins from the issue-1392 T0 catalog; a mismatched
//! file refuses the load loud. Only the `ava` voice is pinned today.

use std::io::{Error, ErrorKind, Result};
use std::path::Path;

use blake3::Hasher;
use sentencepiece::SentencePieceProcessor;
use serde_json::Value;

use super::moss_synth::MossSynth;

const CONFIG_B3: &str = "57c22147236d8cd3f9dcae736714e1de77a8eede85af9926cce29e7f834c9357";
const TOKENIZER_B3: &str = "40880670738c74580a057026c905c41bd07e9b73bbf4c5cea5bf1bb2bee03e30";
const AVA_B3: &str = "452ba736f495264d1ce39d0beaa4df86a46b5243f42c90f5ce8523ed901e8cb8";

/// The one pinned voice (the reference speaker of the evaluation fixture —
/// the Ava metadata attributes the sample to the upstream repository).
pub const DEFAULT_VOICE: &str = "ava";

/// The pinned prompt window from the fixture generator: `128 < rows <= 244`
/// (the reference-audio prompt keeps the padded 256-row prefill_256 window
/// with generation room; outside the window the export's prompt contract
/// does not hold).
pub const PROMPT_MIN_ROWS: usize = 128;
pub const PROMPT_MAX_ROWS: usize = 244;
/// The padded prompt width the prefill_256 stage consumes.
pub const PROMPT_ROWS: usize = 256;
/// Columns per row: one scaffold token id + 16 audio-codebook slots.
const ROW_WIDTH: usize = 17;
/// The audio codebook width (config `codebooks`).
const CODEBOOKS: usize = 16;

/// One planned utterance: the padded prompt rows, the valid-row count, the
/// generation guard, and the text it speaks (packed chunk text).
pub struct Utterance {
    /// `PROMPT_ROWS * 17` i32 cells, padded with `[pad, audio_pad_id × 16]`.
    pub rows: Vec<i32>,
    pub valid: usize,
    pub guard: usize,
    pub text: String,
}

pub struct MossPrompt {
    sp: SentencePieceProcessor,
    /// `[im_start, *enc(user_prefix + reference_prefix), audio_start]`.
    before: Vec<i32>,
    /// The joined-text encode is per utterance; this is the fixed tail
    /// `[im_end, *enc(assistant_prefix), im_start, *enc(assistant_role),
    /// audio_start]` preceded by the `audio_end` head token.
    after_head: i32,
    after_tail: Vec<i32>,
    after_reference: String,
    user_suffix: String,
    audio_user_slot: i32,
    audio_pad_id: i32,
    pad_id: i32,
    codes: Vec<[i32; 16]>,
    sample_rate: f64,
    channels: u32,
    voice: String,
}

fn pinned(root: &Path, rel: &str, digest: &str) -> Result<Vec<u8>> {
    let bytes = std::fs::read(root.join(rel)).map_err(|e| {
        Error::new(
            e.kind(),
            format!(
                "reading {rel} under {}: {e}; restore the pinned MOSS root per issue 1392",
                root.display()
            ),
        )
    })?;
    let mut h = Hasher::new();
    h.update(&bytes);
    if h.finalize().to_hex().as_str() != digest {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("{rel} does not match its issue-1392 pin"),
        ));
    }
    Ok(bytes)
}

fn encode(sp: &SentencePieceProcessor, s: &str) -> Result<Vec<i32>> {
    sp.encode(s)
        .map(|pieces| pieces.into_iter().map(|p| p.id as i32).collect())
        .map_err(|e| Error::other(format!("sentencepiece encode: {e}")))
}

fn int(doc: &Value, key: &str) -> Result<i32> {
    doc.get(key)
        .and_then(Value::as_i64)
        .map(|v| v as i32)
        .ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidData,
                format!("config {key}: expected an integer"),
            )
        })
}

fn str_field<'a>(doc: &'a Value, key: &str) -> Result<&'a str> {
    doc.get(key).and_then(Value::as_str).ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidData,
            format!("config {key}: expected a string"),
        )
    })
}

impl MossPrompt {
    /// Load the front-end from the pinned MOSS root: `config.json`,
    /// `tokenizer.model` and `voices/<voice>.json` (default [`DEFAULT_VOICE`];
    /// any other name refuses — only pinned voices load).
    pub fn load(root: &Path, voice: Option<&str>) -> Result<Self> {
        let voice = voice.unwrap_or(DEFAULT_VOICE);
        let ava_pin = match voice {
            DEFAULT_VOICE => AVA_B3,
            other => {
                return Err(Error::new(
                    ErrorKind::NotFound,
                    format!(
                        "voice {other:?} has no pin; the issue-1392 catalog pins only {DEFAULT_VOICE:?}"
                    ),
                ));
            }
        };
        let config = pinned(root, "config.json", CONFIG_B3)?;
        let config: Value = serde_json::from_slice(&config)
            .map_err(|e| Error::new(ErrorKind::InvalidData, format!("config.json: {e}")))?;
        let tokenizer = pinned(root, "tokenizer.model", TOKENIZER_B3)?;
        let sp = SentencePieceProcessor::from_serialized_proto(&tokenizer)
            .map_err(|e| Error::new(ErrorKind::InvalidData, format!("tokenizer.model: {e}")))?;
        let codes_doc = pinned(root, &format!("voices/{voice}.json"), ava_pin)?;
        let codes_doc: Value = serde_json::from_slice(&codes_doc)
            .map_err(|e| Error::new(ErrorKind::InvalidData, format!("voices/{voice}.json: {e}")))?;
        let codes = codes_doc
            .get("codes")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidData,
                    "voice codes: expected an array of frames",
                )
            })?
            .iter()
            .map(|frame| {
                let row: Result<[i32; CODEBOOKS]> = {
                    let vals = frame.as_array().ok_or_else(|| {
                        Error::new(
                            ErrorKind::InvalidData,
                            "voice code frame: expected an array",
                        )
                    })?;
                    if vals.len() != CODEBOOKS {
                        return Err(Error::new(
                            ErrorKind::InvalidData,
                            format!("voice code frame: expected {CODEBOOKS} codebooks"),
                        ));
                    }
                    let mut out = [0i32; CODEBOOKS];
                    for (dst, v) in out.iter_mut().zip(vals) {
                        *dst = v.as_i64().ok_or_else(|| {
                            Error::new(ErrorKind::InvalidData, "voice code: expected an integer")
                        })? as i32;
                    }
                    Ok(out)
                };
                row
            })
            .collect::<Result<Vec<_>>>()?;
        if codes.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "voice carries no reference codes",
            ));
        }

        let tokens = config.get("tokens").ok_or_else(|| {
            Error::new(ErrorKind::InvalidData, "config tokens: expected an object")
        })?;
        let prompt = config.get("prompt").ok_or_else(|| {
            Error::new(ErrorKind::InvalidData, "config prompt: expected an object")
        })?;
        let user_prefix = str_field(prompt, "user_prefix")?.to_owned();
        let reference_prefix = str_field(prompt, "reference_prefix")?.to_owned();
        let after_reference = str_field(prompt, "after_reference")?.to_owned();
        let user_suffix = str_field(prompt, "user_suffix")?.to_owned();
        let assistant_prefix = str_field(prompt, "assistant_prefix")?.to_owned();
        let assistant_role = str_field(prompt, "assistant_role")?.to_owned();
        let before = [
            vec![int(tokens, "im_start")?],
            encode(&sp, &(user_prefix + &reference_prefix))?,
            vec![int(tokens, "audio_start")?],
        ]
        .concat();
        let after_tail = [
            vec![int(tokens, "im_end")?],
            encode(&sp, &assistant_prefix)?,
            vec![int(tokens, "im_start")?],
            encode(&sp, &assistant_role)?,
            vec![int(tokens, "audio_start")?],
        ]
        .concat();
        let sample_rate = config
            .get("sample_rate")
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidData,
                    "config sample_rate: expected a number",
                )
            })?;
        let channels = int(&config, "channels")?;
        if channels != 2 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("tier-1 playback is stereo only (config channels = {channels})"),
            ));
        }
        Ok(Self {
            sp,
            before,
            after_head: int(tokens, "audio_end")?,
            after_tail,
            after_reference,
            user_suffix,
            audio_user_slot: int(tokens, "audio_user_slot")?,
            audio_pad_id: int(&config, "audio_pad_id")?,
            pad_id: int(tokens, "pad")?,
            codes,
            sample_rate,
            channels: channels as u32,
            voice: voice.to_owned(),
        })
    }

    pub fn voice(&self) -> &str {
        &self.voice
    }

    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// Padded row count for one utterance text (the packing-budget probe).
    fn rows_len(&self, text: &str) -> Result<usize> {
        let joined = format!("{}{}{}", self.after_reference, text, self.user_suffix);
        let n = encode(&self.sp, &joined)?.len();
        Ok(self.before.len() + self.codes.len() + 1 + n + self.after_tail.len())
    }

    /// Build one utterance's prompt rows for `text` — the fixture
    /// generator's construction verbatim: scaffold rows carry the token id
    /// plus 16 `audio_pad_id` slots; reference rows carry `audio_user_slot`
    /// plus one code frame; the whole prompt pads to [`PROMPT_ROWS`] with
    /// `[pad_id, audio_pad_id × 16]`.
    pub fn build(&self, text: &str) -> Result<Utterance> {
        let joined = format!("{}{}{}", self.after_reference, text, self.user_suffix);
        let joined_ids = encode(&self.sp, &joined)?;
        let text_tokens = encode(&self.sp, text)?.len();
        let valid =
            self.before.len() + self.codes.len() + 1 + joined_ids.len() + self.after_tail.len();
        if valid <= PROMPT_MIN_ROWS || valid > PROMPT_MAX_ROWS {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "prompt of {valid} rows outside the pinned window ({PROMPT_MIN_ROWS}, {PROMPT_MAX_ROWS}]"
                ),
            ));
        }
        let guard = MossSynth::guard_frames(text_tokens);
        let mut rows = Vec::with_capacity(PROMPT_ROWS * ROW_WIDTH);
        let scaffold = |token: i32, rows: &mut Vec<i32>| {
            rows.push(token);
            rows.extend(std::iter::repeat_n(self.audio_pad_id, CODEBOOKS));
        };
        for &t in &self.before {
            scaffold(t, &mut rows);
        }
        for frame in &self.codes {
            rows.push(self.audio_user_slot);
            rows.extend(frame.iter().copied());
        }
        scaffold(self.after_head, &mut rows);
        for &t in &joined_ids {
            scaffold(t, &mut rows);
        }
        for &t in &self.after_tail {
            scaffold(t, &mut rows);
        }
        debug_assert_eq!(rows.len(), valid * ROW_WIDTH);
        while rows.len() < PROMPT_ROWS * ROW_WIDTH {
            scaffold(self.pad_id, &mut rows);
        }
        Ok(Utterance {
            rows,
            valid,
            guard,
            text: text.to_owned(),
        })
    }

    /// Plan the utterances for `text`: sentence chunks (the tier-0 chunker)
    /// pack greedily into prompts within the pinned window; a chunk that
    /// cannot fit any prompt even alone refuses typed.
    pub fn plan(&self, text: &str) -> Result<Vec<Utterance>> {
        let mut out = Vec::new();
        let mut current: Option<String> = None;
        for chunk in super::chunks(text) {
            let Some(c) = current.as_ref() else {
                current = Some(chunk.to_owned());
                continue;
            };
            let candidate = format!("{c} {chunk}");
            if self.rows_len(&candidate)? <= PROMPT_MAX_ROWS {
                current = Some(candidate);
            } else {
                out.push(self.build(c)?);
                if self.rows_len(chunk)? > PROMPT_MAX_ROWS {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        format!(
                            "sentence exceeds the {PROMPT_MAX_ROWS}-row prompt window: {chunk:?}"
                        ),
                    ));
                }
                current = Some(chunk.to_owned());
            }
        }
        if let Some(c) = current.take() {
            out.push(self.build(&c)?);
        }
        if out.is_empty() {
            return Err(Error::new(ErrorKind::InvalidInput, "expected text"));
        }
        Ok(out)
    }
}

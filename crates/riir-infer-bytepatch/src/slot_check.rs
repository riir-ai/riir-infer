//! The slot-copy check — Proposal 067 §C.4 cell 2's G1 surface: "100%
//! verbatim slot copy; failed copy → template fallback, counted and
//! reported, never hidden".
//!
//! A realizer (the questgram surface realizer; the C.4 ladder's cell 2)
//! phrases templates with slot values drawn from fact paths (item names,
//! places, numbers). The G1 bar: every emitted slot span must be a VERBATIM
//! byte copy of its fact value — the model may phrase anything else, but it
//! may never re-type, translate, or invent a slot. This module is the
//! runnable check a consumer harness drives: the realizer records where its
//! slots landed, the harness verifies before the line is shown, a fault
//! sends the line to the template fallback (counted, never hidden).
//!
//! Byte-level by design: the emitted stream is UTF-8 text and the fact
//! values are UTF-8 too, but the check is byte-exact (Thai/emoji surfaces
//! included — no case folding, no normalization, no trimming). A value the
//! realizer needs case-adjusted must be provided pre-adjusted as its own
//! fact value.

/// One claimed slot span in the emitted byte stream: `[start, end)` +
/// which fact value it claims (`value_index` into the provided values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSpan {
    pub start: usize,
    pub end: usize,
    pub value_index: usize,
}

impl SlotSpan {
    pub fn new(start: usize, end: usize, value_index: usize) -> Self {
        SlotSpan {
            start,
            end,
            value_index,
        }
    }
}

/// Typed copy faults (the "counted and reported" half is the caller's:
/// match on the variant, count, fall back to the template).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotFault {
    /// `[start, end)` is not a valid span of the emitted stream.
    SpanOutOfBounds {
        start: usize,
        end: usize,
        len: usize,
    },
    /// No fact value carries `value_index`.
    ValueIndexOutOfBounds { index: usize, count: usize },
    /// The span's bytes are not a verbatim copy of the claimed value.
    NotVerbatim {
        value_index: usize,
        expected_len: usize,
        actual_len: usize,
    },
    /// Two claimed spans overlap — a realizer bug, refused loudly.
    OverlappingSpans {
        first_end: usize,
        second_start: usize,
    },
}

impl std::fmt::Display for SlotFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SlotFault::SpanOutOfBounds { start, end, len } => {
                write!(
                    f,
                    "slot span [{start}, {end}) out of bounds for {len} emitted bytes"
                )
            }
            SlotFault::ValueIndexOutOfBounds { index, count } => {
                write!(f, "slot value index {index} out of bounds ({count} values)")
            }
            SlotFault::NotVerbatim {
                value_index,
                expected_len,
                actual_len,
            } => write!(
                f,
                "slot {value_index} is not a verbatim copy (value {expected_len} bytes, span {actual_len})"
            ),
            SlotFault::OverlappingSpans {
                first_end,
                second_start,
            } => write!(
                f,
                "slot spans overlap (first ends at {first_end}, second starts at {second_start})"
            ),
        }
    }
}

impl std::error::Error for SlotFault {}

/// Verify every claimed slot span in `emitted` is a verbatim byte copy of
/// its fact value. Empty span claims pass trivially (a line with no slots
/// carries nothing to copy). Spans must be ordered and non-overlapping —
/// the realizer emits left to right.
pub fn check_slot_copy(
    emitted: &[u8],
    values: &[&[u8]],
    spans: &[SlotSpan],
) -> Result<(), SlotFault> {
    let mut last_end = 0usize;
    for span in spans {
        if span.start < last_end {
            return Err(SlotFault::OverlappingSpans {
                first_end: last_end,
                second_start: span.start,
            });
        }
        if span.end > emitted.len() || span.start > span.end {
            return Err(SlotFault::SpanOutOfBounds {
                start: span.start,
                end: span.end,
                len: emitted.len(),
            });
        }
        let Some(value) = values.get(span.value_index) else {
            return Err(SlotFault::ValueIndexOutOfBounds {
                index: span.value_index,
                count: values.len(),
            });
        };
        if &emitted[span.start..span.end] != *value {
            return Err(SlotFault::NotVerbatim {
                value_index: span.value_index,
                expected_len: value.len(),
                actual_len: span.end - span.start,
            });
        }
        last_end = span.end;
    }
    Ok(())
}

/// Locate the first verbatim occurrence of `value` in `haystack` and return
/// its span — the realizer's helper for recording where a slot landed.
/// Byte-exact (no normalization); a value the template renders differently
/// (punctuation glued, case shifted) is simply not found — which is the
/// check doing its job.
pub fn find_verbatim(haystack: &[u8], value: &[u8], value_index: usize) -> Option<SlotSpan> {
    if value.is_empty() || value.len() > haystack.len() {
        return None;
    }
    (0..=haystack.len() - value.len())
        .find(|&i| &haystack[i..i + value.len()] == value)
        .map(|start| SlotSpan::new(start, start + value.len(), value_index))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verbatim_copy_passes() {
        let emitted = b"the Jade Wolf hid a Golden Coin";
        let values: [&[u8]; 2] = [b"Jade Wolf", b"Golden Coin"];
        let spans = [SlotSpan::new(4, 13, 0), SlotSpan::new(20, 31, 1)];
        assert_eq!(check_slot_copy(emitted, &values, &spans), Ok(()));
    }

    #[test]
    fn re_typed_digit_fails() {
        // the fact says 42, the line says 43 — the classic invented-number fault
        let emitted = b"you owe 43 gold";
        let values: [&[u8]; 1] = [b"42"];
        let spans = [SlotSpan::new(8, 10, 0)];
        assert_eq!(
            check_slot_copy(emitted, &values, &spans),
            Err(SlotFault::NotVerbatim {
                value_index: 0,
                expected_len: 2,
                actual_len: 2
            })
        );
    }

    #[test]
    fn invented_name_fails() {
        let emitted = b"the shop sells Iron Sword";
        let values: [&[u8]; 1] = [b"Steel Sword"];
        let spans = [SlotSpan::new(15, 25, 0)];
        assert!(matches!(
            check_slot_copy(emitted, &values, &spans),
            Err(SlotFault::NotVerbatim { .. })
        ));
    }

    #[test]
    fn thai_and_emoji_verbatim() {
        let emitted = "พบ หมาป่า ในป่า 🌈".as_bytes();
        let values: [&[u8]; 2] = ["หมาป่า".as_bytes(), "🌈".as_bytes()];
        let s0 = find_verbatim(emitted, values[0], 0).unwrap();
        let s1 = find_verbatim(emitted, values[1], 1).unwrap();
        assert!(s1.start > s0.end);
        assert_eq!(check_slot_copy(emitted, &values, &[s0, s1]), Ok(()));
    }

    #[test]
    fn bounds_and_index_faults_are_typed() {
        let emitted = b"abc";
        let values: [&[u8]; 1] = [b"abc"];
        assert_eq!(
            check_slot_copy(emitted, &values, &[SlotSpan::new(0, 4, 0)]),
            Err(SlotFault::SpanOutOfBounds {
                start: 0,
                end: 4,
                len: 3
            })
        );
        assert_eq!(
            check_slot_copy(emitted, &values, &[SlotSpan::new(0, 3, 7)]),
            Err(SlotFault::ValueIndexOutOfBounds { index: 7, count: 1 })
        );
    }

    #[test]
    fn overlap_refuses_loudly() {
        let emitted = b"abcbc";
        let values: [&[u8]; 2] = [b"ab", b"bc"];
        assert_eq!(
            check_slot_copy(
                emitted,
                &values,
                &[SlotSpan::new(0, 2, 0), SlotSpan::new(1, 3, 1)]
            ),
            Err(SlotFault::OverlappingSpans {
                first_end: 2,
                second_start: 1
            })
        );
    }

    #[test]
    fn empty_claims_pass() {
        assert_eq!(check_slot_copy(b"anything", &[b"x" as &[u8]], &[]), Ok(()));
    }

    #[test]
    fn find_verbatim_misses_glued_or_shifted() {
        let emitted = b"cost: 42gold";
        assert_eq!(find_verbatim(emitted, b"42 gold", 0), None);
        assert_eq!(find_verbatim(emitted, b"42", 0).unwrap().start, 6);
    }
}

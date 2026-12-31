//! The bytegram — a byte-suffix correction table beside the byte-patch
//! classifier (Issue 1349, delegated verdict `cf5d346d`).
//!
//! Rows are keyed by the RAW-BYTE SUFFIX of the input line (orders 1..=15,
//! up to 7 key bytes big-endian); each row carries additive correction
//! weights over the classifier's OUTPUT class space — never the input
//! alphabet. The table is CORRECTIONS-AS-DATA: fitted out-of-tree by the
//! engramer-rs mass-balance method (`engramer-rs/src/lib.rs` `Memory::fit`
//! — per-context rows whose weights sit in an L1 ball around the host's own
//! scores so the corrected mixture matches the empirical miss counts,
//! `uniform_into` fallback for reference-less contexts, a count floor that
//! demotes singleton contexts to prior noise) and shipped as one canonical
//! artifact. Nothing here fits; the runtime consumes fitted rows.
//!
//! Seats (competing arms, the loser demotes — the issue owns the verdict):
//! (a) the correction ADDS to the trained classifier's logits at the miss
//! position (decline-on-miss leaves the logits untouched — byte-identical);
//! (b) the same table answers ahead of the classifier as a counted rung.
//! This module is seat-agnostic: [`BytegramTable::apply`] is the seat-(a)
//! seam; [`BytegramTable::lookup_row`] is seat (b)'s read.
//!
//! Confidence is a SIGMOID on the applied row's margin (top weight minus
//! second weight; a single-entry row's margin is its own weight) — never a
//! softmax. The verdict reports it; the caller gates on it.
//!
//! Zero-dep law: std only. Determinism: no RNG, ordered binary search, and
//! the row's entries are added in stored order — same table + same input →
//! bit-identical logits.

use crate::artifact::ArtifactError;
use crate::blake3;

pub const MAGIC: &[u8; 8] = b"BYTGRAM1";

/// Maximum suffix key depth in bytes (7 bytes fit the 60-bit key body).
pub const MAX_KEY_BYTES: usize = 7;

/// Maximum suffix order (4-bit field; orders 1..=15).
pub const MAX_ORDER: u8 = 15;

/// One fitted correction weight. `class` is an index into the classifier's
/// OUTPUT class space; `weight` adds to that class's logit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowEntry {
    pub class: u32,
    pub weight: f32,
}

/// The loaded correction table. Rows live in three parallel arrays sorted
/// ascending by the packed key, values flattened in row order — the hot
/// path is a binary search plus an in-place gather-add, allocation-free.
#[derive(Clone, Debug)]
pub struct BytegramTable {
    /// The classifier's OUTPUT class count the fit was built against.
    pub class_count: u32,
    /// Longest suffix order present (1..=[`MAX_ORDER`]).
    pub max_order: u8,
    index: Vec<u64>,
    starts: Vec<u32>,
    lens: Vec<u32>,
    values: Vec<RowEntry>,
    digest: [u8; 32],
}

/// What one [`BytegramTable::apply`] did to the logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    /// No row matched any suffix order — the logits are untouched
    /// (byte-identical decline; the unarmed posture reads the same).
    Declined,
    /// A row applied. `margin` = top row weight − second row weight (the
    /// row's own separation; a single-entry row's margin is its weight).
    /// `confidence` = sigmoid(margin).
    Applied { margin: f32, confidence: f32 },
}

/// Stable two-branch logistic — the branch avoids `exp` overflow both ways.
/// The house law for this confidence: sigmoid, never softmax.
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Pack one suffix key: order in the top 4 bits, the big-endian key bytes
/// in the low body. Sorting the packed keys ascending sorts by (order,
/// bytes) — the per-order binary searches share one array.
fn pack_key(order: u8, bytes: &[u8]) -> Option<u64> {
    if order == 0 || order as usize > MAX_KEY_BYTES || bytes.len() != order as usize {
        return None;
    }
    let mut body = 0u64;
    for &b in bytes {
        body = (body << 8) | b as u64;
    }
    Some(((order as u64) << 60) | body)
}

impl BytegramTable {
    /// Intake per the artifact contract (size → digest → format, in that
    /// order; the error is the caller's to demote on — an absent artifact is
    /// the unarmed posture).
    pub fn from_verified(
        bytes: &[u8],
        expected_hex: &str,
        expected_len: u64,
    ) -> Result<Self, ArtifactError> {
        let actual_len = bytes.len() as u64;
        if actual_len != expected_len {
            return Err(ArtifactError::SizeMismatch {
                expected: expected_len,
                actual: actual_len,
            });
        }
        let digest = blake3::hash(bytes);
        let actual_hex = blake3::hex(&digest);
        if actual_hex != expected_hex {
            return Err(ArtifactError::DigestMismatch {
                expected_hex: expected_hex.to_string(),
                actual_hex,
            });
        }
        Self::decode(bytes)
    }

    /// Decode a canonical artifact (no digest check — `from_verified` is the
    /// intake; this is the parse half it delegates to).
    pub fn decode(bytes: &[u8]) -> Result<Self, ArtifactError> {
        if bytes.len() < 8 || &bytes[..8] != MAGIC {
            return Err(ArtifactError::BadMagic);
        }
        let mut o = 8usize;
        let u32le = |o: &mut usize| -> Result<u32, ArtifactError> {
            let s = bytes
                .get(*o..*o + 4)
                .ok_or_else(|| ArtifactError::Truncated("header".into()))?;
            *o += 4;
            Ok(u32::from_le_bytes(s.try_into().unwrap()))
        };
        let class_count = u32le(&mut o)?;
        let max_order = *bytes
            .get(o)
            .ok_or_else(|| ArtifactError::Truncated("header".into()))?;
        o += 1;
        if max_order == 0 || max_order > MAX_ORDER {
            return Err(ArtifactError::Format(format!(
                "max_order {max_order} outside 1..={MAX_ORDER}"
            )));
        }
        if class_count == 0 {
            return Err(ArtifactError::Format("class_count 0".into()));
        }
        let rows = u32le(&mut o)? as usize;
        let entries = u32le(&mut o)? as usize;
        let mut index = Vec::with_capacity(rows);
        let mut starts = Vec::with_capacity(rows);
        let mut lens = Vec::with_capacity(rows);
        for _ in 0..rows {
            let k = u64::from_le_bytes(
                bytes
                    .get(o..o + 8)
                    .ok_or_else(|| ArtifactError::Truncated("index".into()))?
                    .try_into()
                    .unwrap(),
            );
            o += 8;
            let start = u32le(&mut o)?;
            let len = u32le(&mut o)?;
            index.push(k);
            starts.push(start);
            lens.push(len);
        }
        let mut values = Vec::with_capacity(entries);
        for _ in 0..entries {
            let class = u32le(&mut o)?;
            if class >= class_count {
                return Err(ArtifactError::Format(format!(
                    "row class {class} outside class_count {class_count}"
                )));
            }
            let w = bytes
                .get(o..o + 4)
                .ok_or_else(|| ArtifactError::Truncated("values".into()))?;
            o += 4;
            let weight = f32::from_le_bytes(w.try_into().unwrap());
            if !weight.is_finite() {
                return Err(ArtifactError::Format("non-finite weight".into()));
            }
            values.push(RowEntry { class, weight });
        }
        // Row bounds must tile values exactly — a torn tail never loads.
        let mut cursor = 0u32;
        for (i, &len) in lens.iter().enumerate() {
            if starts[i] != cursor {
                return Err(ArtifactError::Format(format!(
                    "row {i} starts at {} expected {cursor}",
                    starts[i]
                )));
            }
            cursor = cursor
                .checked_add(len)
                .ok_or_else(|| ArtifactError::Format("row length overflow".into()))?;
        }
        if cursor as usize != entries {
            return Err(ArtifactError::Format(format!(
                "rows tile {cursor} entries, artifact carries {entries}"
            )));
        }
        for w in index.windows(2) {
            if w[0] >= w[1] {
                return Err(ArtifactError::Format("index not strictly ascending".into()));
            }
        }
        Ok(Self {
            class_count,
            max_order,
            index,
            starts,
            lens,
            values,
            digest: blake3::hash(bytes),
        })
    }

    /// Canonical encoding (the fit driver's writer + the fixtures' builder
    /// both land here; the digest is over these exact bytes).
    pub fn encode(&self) -> Vec<u8> {
        let rows = self.index.len() as u32;
        let entries = self.values.len() as u32;
        let mut out =
            Vec::with_capacity(8 + 4 + 1 + 4 + 4 + rows as usize * 16 + entries as usize * 8);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.class_count.to_le_bytes());
        out.push(self.max_order);
        out.extend_from_slice(&rows.to_le_bytes());
        out.extend_from_slice(&entries.to_le_bytes());
        for i in 0..self.index.len() {
            out.extend_from_slice(&self.index[i].to_le_bytes());
            out.extend_from_slice(&self.starts[i].to_le_bytes());
            out.extend_from_slice(&self.lens[i].to_le_bytes());
        }
        for v in &self.values {
            out.extend_from_slice(&v.class.to_le_bytes());
            out.extend_from_slice(&v.weight.to_le_bytes());
        }
        out
    }

    /// BLAKE3 of the canonical bytes this table decoded from (or was
    /// encoded to) — the provenance pin.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    fn find_row(&self, order: u8, input: &[u8]) -> Option<&[RowEntry]> {
        if input.len() < order as usize {
            return None;
        }
        let suffix = &input[input.len() - order as usize..];
        let key = pack_key(order, suffix)?;
        let i = self.index.binary_search(&key).ok()?;
        let s = self.starts[i] as usize;
        let e = s + self.lens[i] as usize;
        self.values.get(s..e)
    }

    /// Seat (b)'s read: the row for the input's longest matching suffix
    /// (longest order first, `1..=max_order`), or `None` on a miss.
    pub fn lookup_row(&self, input: &[u8]) -> Option<&[RowEntry]> {
        (1..=self.max_order)
            .rev()
            .find_map(|o| self.find_row(o, input))
    }

    /// Seat (a)'s seam: add the matched row's weights into `logits`
    /// (in-place, allocation-free) and report the sigmoid confidence.
    /// A miss leaves `logits` bit-identical and declines.
    ///
    /// `logits.len()` must equal `class_count` — the correction was fitted
    /// against that class space and is meaningless over any other (typed
    /// refusal, never a silent partial add).
    pub fn apply(&self, logits: &mut [f32], input: &[u8]) -> Result<Verdict, ArtifactError> {
        if logits.len() != self.class_count as usize {
            return Err(ArtifactError::Format(format!(
                "logits {} != class_count {}",
                logits.len(),
                self.class_count
            )));
        }
        let Some(row) = self.lookup_row(input) else {
            return Ok(Verdict::Declined);
        };
        let mut top = f32::NEG_INFINITY;
        let mut second = f32::NEG_INFINITY;
        for e in row {
            logits[e.class as usize] += e.weight;
            if e.weight > top {
                second = top;
                top = e.weight;
            } else if e.weight > second {
                second = e.weight;
            }
        }
        let margin = if second == f32::NEG_INFINITY {
            top
        } else {
            top - second
        };
        Ok(Verdict::Applied {
            margin,
            confidence: sigmoid(margin),
        })
    }

    pub fn rows(&self) -> usize {
        self.index.len()
    }

    pub fn entries(&self) -> usize {
        self.values.len()
    }
}

/// Fit-side builder: the out-of-tree driver inserts fitted rows, then
/// `finish` sorts and flattens into the canonical table.
#[derive(Default)]
pub struct BytegramBuilder {
    class_count: u32,
    rows: Vec<(u64, Vec<RowEntry>)>,
}

impl BytegramBuilder {
    pub fn new(class_count: u32) -> Self {
        Self {
            class_count,
            rows: Vec::new(),
        }
    }

    /// Insert one row. `suffix` carries exactly `order` bytes; entries'
    /// classes must sit below `class_count` (the fit owns that contract —
    /// the builder refuses loudly, never truncates).
    pub fn insert(
        &mut self,
        order: u8,
        suffix: &[u8],
        entries: Vec<RowEntry>,
    ) -> Result<(), String> {
        let key = pack_key(order, suffix).ok_or_else(|| {
            format!(
                "suffix/order mismatch: order {order}, {} bytes",
                suffix.len()
            )
        })?;
        for e in &entries {
            if e.class >= self.class_count {
                return Err(format!(
                    "entry class {} outside class_count {}",
                    e.class, self.class_count
                ));
            }
            if !e.weight.is_finite() {
                return Err("non-finite weight".into());
            }
        }
        self.rows.push((key, entries));
        Ok(())
    }

    /// Sort by packed key (ascending (order, bytes)), flatten, encode.
    /// Duplicate keys collapse is NOT done — the fit owns dedup; a
    /// duplicate refuses here rather than silently double-counting.
    pub fn finish(self, max_order: u8) -> Result<BytegramTable, String> {
        if max_order == 0 || max_order > MAX_ORDER {
            return Err(format!("max_order {max_order} outside 1..={MAX_ORDER}"));
        }
        let mut rows = self.rows;
        rows.sort_by_key(|(k, _)| *k);
        if let Some(w) = rows.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(format!("duplicate suffix key {:#x}", w[0].0));
        }
        let mut index = Vec::with_capacity(rows.len());
        let mut starts = Vec::with_capacity(rows.len());
        let mut lens = Vec::with_capacity(rows.len());
        let mut values = Vec::new();
        for (k, entries) in rows {
            let start = values.len() as u32;
            let len = entries.len() as u32;
            index.push(k);
            starts.push(start);
            lens.push(len);
            values.extend(entries);
        }
        let mut table = BytegramTable {
            class_count: self.class_count,
            max_order,
            index,
            starts,
            lens,
            values,
            digest: [0; 32],
        };
        let bytes = table.encode();
        table.digest = blake3::hash(&bytes);
        Ok(table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(class: u32, weight: f32) -> RowEntry {
        RowEntry { class, weight }
    }

    #[test]
    fn pack_key_orders_and_sorts() {
        let a = pack_key(1, &[0xAB]).unwrap();
        let b = pack_key(2, &[0xAB, 0xCD]).unwrap();
        assert!(a < b, "order sorts before bytes");
        assert_eq!(pack_key(1, &[0xAB, 0xCD]), None);
        assert_eq!(pack_key(0, &[]), None);
        assert_eq!(pack_key(8, &[0; 8]), None);
    }

    #[test]
    fn apply_gather_add_and_margin_sigmoid() {
        let mut b = BytegramBuilder::new(4);
        b.insert(2, &[0xDE, 0xAD], vec![entry(1, 2.0), entry(3, 0.5)])
            .unwrap();
        let t = b.finish(2).unwrap();
        let mut logits = [0.0f32; 4];
        let v = t.apply(&mut logits, &[0x01, 0xDE, 0xAD]).unwrap();
        assert_eq!(logits, [0.0, 2.0, 0.0, 0.5]);
        let Verdict::Applied { margin, confidence } = v else {
            panic!("expected applied");
        };
        assert!((margin - 1.5).abs() < 1e-6);
        assert!((confidence - sigmoid(1.5)).abs() < 1e-6);
        assert!(confidence > 0.5 && confidence < 1.0);
    }

    #[test]
    fn decline_leaves_logits_bit_identical() {
        let mut b = BytegramBuilder::new(4);
        b.insert(2, &[0xDE, 0xAD], vec![entry(1, 2.0)]).unwrap();
        let t = b.finish(2).unwrap();
        let mut logits = [0.25f32, -1.5, 3.25, 0.0];
        let before = logits;
        let v = t.apply(&mut logits, &[0x01, 0x02]).unwrap();
        assert_eq!(v, Verdict::Declined);
        assert_eq!(logits, before);
        // A too-short input declines too (order 2 needs 2 bytes).
        let v = t.apply(&mut logits, &[0xAD]).unwrap();
        assert_eq!(v, Verdict::Declined);
        assert_eq!(logits, before);
    }

    #[test]
    fn longest_order_wins_and_confidence_is_sigmoid() {
        let mut b = BytegramBuilder::new(3);
        b.insert(1, &[0xAA], vec![entry(0, 1.0)]).unwrap();
        b.insert(2, &[0xAA, 0xBB], vec![entry(2, 4.0)]).unwrap();
        let t = b.finish(2).unwrap();
        let mut logits = [0.0f32; 3];
        let Verdict::Applied { margin, .. } = t.apply(&mut logits, &[0xAA, 0xBB]).unwrap() else {
            panic!("expected applied");
        };
        assert!((margin - 4.0).abs() < 1e-6, "longest order applies alone");
        assert_eq!(logits, [0.0, 0.0, 4.0]);
        let mut logits = [0.0f32; 3];
        // Suffix keys: this input ends on 0xAA, so order-2 misses and the
        // order-1 row ([0xAA]) applies.
        let Verdict::Applied { margin, .. } = t.apply(&mut logits, &[0xCC, 0xAA]).unwrap() else {
            panic!("expected applied");
        };
        assert!((margin - 1.0).abs() < 1e-6);
        assert_eq!(logits, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn apply_is_deterministic_x2() {
        let mut b = BytegramBuilder::new(256);
        let row: Vec<RowEntry> = (0..16).map(|c| entry(c * 7, 0.25 * c as f32)).collect();
        b.insert(3, &[1, 2, 3], row).unwrap();
        let t = b.finish(3).unwrap();
        let input = [9u8, 1, 2, 3];
        let mut a = [0.5f32; 256];
        let mut c = [0.5f32; 256];
        let va = t.apply(&mut a, &input).unwrap();
        let vc = t.apply(&mut c, &input).unwrap();
        assert_eq!(a, c);
        assert_eq!(va, vc);
    }

    #[test]
    fn logits_width_refuses_typed() {
        let mut b = BytegramBuilder::new(4);
        b.insert(1, &[0x0F], vec![entry(0, 1.0)]).unwrap();
        let t = b.finish(1).unwrap();
        let mut logits = [0.0f32; 256];
        assert!(t.apply(&mut logits, &[0x0F]).is_err());
    }

    #[test]
    fn canonical_round_trip_bit_exact() {
        let mut b = BytegramBuilder::new(8);
        b.insert(1, &[0x10], vec![entry(2, -0.5)]).unwrap();
        b.insert(3, &[1, 2, 3], vec![entry(7, 1.25), entry(0, 0.0)])
            .unwrap();
        let t = b.finish(3).unwrap();
        let bytes = t.encode();
        let t2 = BytegramTable::decode(&bytes).unwrap();
        assert_eq!(t2.class_count, 8);
        assert_eq!(t2.max_order, 3);
        assert_eq!(t2.rows(), 2);
        assert_eq!(t2.entries(), 3);
        assert_eq!(t2.digest(), t.digest());
        let mut a = [0f32; 8];
        let mut c = [0f32; 8];
        t.apply(&mut a, &[9, 1, 2, 3]).unwrap();
        t2.apply(&mut c, &[9, 1, 2, 3]).unwrap();
        assert_eq!(a, c);
    }

    #[test]
    fn intake_refusal_battery() {
        let mut b = BytegramBuilder::new(4);
        b.insert(1, &[0x0F], vec![entry(0, 1.0)]).unwrap();
        let t = b.finish(1).unwrap();
        let bytes = t.encode();
        let hex = crate::blake3::hex(&t.digest());
        assert!(matches!(
            BytegramTable::from_verified(&bytes, &hex, 9999),
            Err(ArtifactError::SizeMismatch { .. })
        ));
        assert!(matches!(
            BytegramTable::from_verified(&bytes, "00", bytes.len() as u64),
            Err(ArtifactError::DigestMismatch { .. })
        ));
        let mut truncated = bytes.clone();
        truncated.truncate(bytes.len() - 2);
        // The truncated bytes need their OWN digest to pass the intake's
        // digest gate and reach the parser's truncation refusal.
        let thex = crate::blake3::hex(&blake3::hash(&truncated));
        assert!(matches!(
            BytegramTable::from_verified(&truncated, &thex, truncated.len() as u64),
            Err(ArtifactError::Truncated(_))
        ));
        let mut magic = bytes.clone();
        magic[0] = b'X';
        let mhex = crate::blake3::hex(&blake3::hash(&magic));
        assert!(matches!(
            BytegramTable::from_verified(&magic, &mhex, magic.len() as u64),
            Err(ArtifactError::BadMagic)
        ));
        assert!(BytegramTable::from_verified(&bytes, &hex, bytes.len() as u64).is_ok());
    }
}

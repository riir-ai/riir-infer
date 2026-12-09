//! The hashed n-gram table reader (Issue 1305 T1) — the mmap-never-eager
//! load path over an `exl3_ngram_trellis` safetensors sidecar.
//!
//! **The file** (Qwen4-35B-A3B's `ngram_embedding.safetensors`, 10.56 GB;
//! format pinned at T0/T1 from the live header + the pack author's own
//! engine, exllamav3 @ dev): a regular safetensors file whose
//! `__metadata__` carries `format: exl3_ngram_trellis, version: 1, K: 4,
//! codebook: mul1, row_dim: 128, rows: 160003584, shard_rows: 1250028`;
//! four SMALL tensors (`head_bias` F16 [16,128], `head_offsets` I64 [16],
//! `head_vocab_sizes` I64 [16], `layer_multipliers` I64 [3]) and the table
//! itself as `shard_N.trellis` I16 [shard_rows, 33] shards back to back
//! (128 shards; the last may be short — "all shards but the last hold
//! `shard_rows` rows").
//!
//! **RAM posture law**: the file is mmap'd once; the small tensors are
//! materialized (KBs); the trellis shards stay mmap-backed and a row is
//! read + dequantized on lookup. The table is NEVER loaded whole.
//!
//! **Row codec** (pinned bit law; verified numerically against upstream's
//! torch `ngram_codec.py` AND their CUDA `ngram_dequant` transcription):
//! each row is `1 + row_dim·K/16` little-endian u16 words — word 0 holds
//! the fp16 row scale, the rest the `row_dim·K`-bit ring stream where
//! stream bits `[i·K, (i+1)·K)` are position i's K-bit trellis symbol
//! (LSB-first). Position i's 16-bit state stacks the K most recent symbols
//! ending at i (mod row_dim): `state_i = Σ_j sym[(i−j) mod row_dim] << (j·K)`
//! over `j < (15+K)/K`, masked to 16 bits. The value is the mul1 codebook
//! decode (consumed from `quant::exl3`'s Issue-001-verified
//! [`crate::quant::exl3::Exl3Codebook::Cb2Mul1`]) in f32, × the fp16 scale,
//! + the row head's fp16 bias — exactly upstream's dequant order (one f16
//!   codebook round, f32 scale/bias epilogue).
//!
//! **Hash** (pinned from upstream's `compute_ngram_ids` + their C++ port;
//! u64 wrapping arithmetic throughout): for n-gram order `n ∈ 2..=ngram_size`,
//! head block `[(n−2)·heads_per_ngram, (n−1)·heads_per_ngram)`:
//! `mixed = ⊕_s (tok_s · mult[s])` (s = 0..n, token at offset s behind the
//! position, eos-clamped), `row[h] = (mixed i64-rem_euclid vocab_sizes[h])
//! + offsets[h]`. The **eos segmentation law**: an n-gram never spans the
//!   eos id — a source position before the current segment start reads eos.
//!   Row → head resolution is the disjoint-ascending-offsets law
//!   (`upper_bound(offsets, row) − 1`).

use std::collections::BTreeMap;
use std::path::Path;

use half::f16;
use memmap2::Mmap;

use crate::quant::exl3::{Exl3Codebook, codebook_lut};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// N-gram table refusals — all loud, all naming what is wrong.
#[derive(Debug, thiserror::Error)]
pub enum NgramError {
    #[error("ngram table {0}")]
    Io(String),
    #[error("ngram table header: {0}")]
    Header(String),
    #[error("ngram table format: {0}")]
    Format(String),
    #[error("ngram row: {0}")]
    Row(String),
}

// ---------------------------------------------------------------------------
// Safetensors header (local minimal parse — the mmap-backed reader's own)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    /// Byte offsets RELATIVE to the start of the data block (post-header).
    data_start: usize,
    data_end: usize,
}

/// A parsed safetensors header: `(header_json_len, metadata, tensors)`.
type SafetensorsHeader = (
    usize,
    BTreeMap<String, String>,
    BTreeMap<String, TensorMeta>,
);

/// Parse a safetensors header from the mmap's first bytes.
fn parse_header(mmap: &[u8]) -> Result<SafetensorsHeader, NgramError> {
    if mmap.len() < 8 {
        return Err(NgramError::Io(format!(
            "file too small for a safetensors header ({} bytes)",
            mmap.len()
        )));
    }
    let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(hlen)
        .ok_or_else(|| NgramError::Header("header length overflows".into()))?;
    if mmap.len() < header_end {
        return Err(NgramError::Header(format!(
            "truncated: need {header_end} bytes, have {}",
            mmap.len()
        )));
    }
    let header: serde_json::Value = serde_json::from_slice(&mmap[8..header_end])
        .map_err(|e| NgramError::Header(format!("not valid JSON: {e}")))?;
    let obj = header
        .as_object()
        .ok_or_else(|| NgramError::Header("not a JSON object".into()))?;

    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    for (name, value) in obj {
        if name == "__metadata__" {
            let m = value
                .as_object()
                .ok_or_else(|| NgramError::Header("__metadata__ not an object".into()))?;
            for (k, v) in m {
                let s = v
                    .as_str()
                    .ok_or_else(|| NgramError::Header(format!("__metadata__.{k} not a string")))?;
                metadata.insert(k.clone(), s.to_string());
            }
            continue;
        }
        let dtype = value
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| NgramError::Header(format!("tensor '{name}' has no dtype")))?
            .to_string();
        let shape: Vec<usize> = value
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| NgramError::Header(format!("tensor '{name}' has no shape")))?
            .iter()
            .map(|d| {
                d.as_u64().map(|x| x as usize).ok_or_else(|| {
                    NgramError::Header(format!("tensor '{name}' shape not integers"))
                })
            })
            .collect::<Result<_, _>>()?;
        let offs = value
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| NgramError::Header(format!("tensor '{name}' has no data_offsets")))?;
        if offs.len() != 2 {
            return Err(NgramError::Header(format!(
                "tensor '{name}' data_offsets not a pair"
            )));
        }
        let read_off = |i: usize| -> Result<usize, NgramError> {
            offs[i]
                .as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| NgramError::Header(format!("tensor '{name}' offset not an integer")))
        };
        tensors.insert(
            name.clone(),
            TensorMeta {
                dtype,
                shape,
                data_start: read_off(0)?,
                data_end: read_off(1)?,
            },
        );
    }
    Ok((hlen, metadata, tensors))
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    f32::from(f16::from_bits(bits))
}

fn read_i64_tensor(bytes: &[u8], what: &str) -> Result<Vec<i64>, NgramError> {
    if !bytes.len().is_multiple_of(8) {
        return Err(NgramError::Header(format!(
            "{what}: byte length {} not a multiple of 8",
            bytes.len()
        )));
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect())
}

fn read_f16_tensor(bytes: &[u8], what: &str) -> Result<Vec<f32>, NgramError> {
    if !bytes.len().is_multiple_of(2) {
        return Err(NgramError::Header(format!(
            "{what}: byte length {} not a multiple of 2",
            bytes.len()
        )));
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
        .collect())
}

// ---------------------------------------------------------------------------
// Table
// ---------------------------------------------------------------------------

/// An opened `exl3_ngram_trellis` table: mmap-backed, never eager.
pub struct NgramTable {
    mmap: Mmap,
    /// The file's own metadata (`format`, `K`, `codebook`, …), carried so
    /// provenance questions answer from the file.
    pub metadata: BTreeMap<String, String>,
    /// Trellis bitrate (4 on the 35B).
    pub k: u8,
    /// Row width per head embedding (128 on the 35B; the metadata's
    /// `row_dim`).
    pub row_dim: usize,
    /// Words per packed row = `1 + row_dim·K/16` (33 at K=4, dim=128).
    pub row_words: usize,
    /// Total rows across all shards.
    pub num_rows: usize,
    /// Rows per shard (all shards but the last hold exactly this many).
    pub rows_per_shard: usize,
    /// Per-head bias, decoded to f32 (`head_bias` F16 [num_heads, row_dim]).
    pub head_bias: Vec<f32>,
    /// Per-head row-range starts (`head_offsets` I64 [num_heads], ascending).
    pub head_offsets: Vec<i64>,
    /// Per-head bucket counts (`head_vocab_sizes` I64 [num_heads], all > 0).
    pub head_vocab_sizes: Vec<i64>,
    /// The hash multipliers, one per n-gram position (`layer_multipliers`
    /// I64 [ngram_size]).
    pub layer_multipliers: Vec<i64>,
    /// Whether the head ranges are strictly ascending + disjoint — the
    /// `upper_bound` head-resolution law's precondition (upstream
    /// `_check_disjoint_heads`).
    pub disjoint_heads: bool,
    /// File offset where the contiguous row array starts (the constructor
    /// verified shards are laid out back to back and end in bounds).
    trellis_start: usize,
    lut: &'static [f32; 65536],
}

impl NgramTable {
    /// Open + verify (format law) + mmap. The small tensors are read once;
    /// the trellis shards stay mmap-backed.
    pub fn open(path: &Path) -> Result<Self, NgramError> {
        let file = std::fs::File::open(path)
            .map_err(|e| NgramError::Io(format!("open {}: {e}", path.display())))?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| NgramError::Io(format!("mmap {}: {e}", path.display())))?;
        let (hlen, metadata, tensors) = parse_header(&mmap)?;

        // — the format law —
        let format = metadata
            .get("format")
            .ok_or_else(|| NgramError::Format("metadata has no 'format'".into()))?;
        if format != "exl3_ngram_trellis" {
            return Err(NgramError::Format(format!(
                "expected 'exl3_ngram_trellis', got '{format}'"
            )));
        }
        let version = metadata
            .get("version")
            .ok_or_else(|| NgramError::Format("metadata has no 'version'".into()))?;
        if version != "1" {
            return Err(NgramError::Format(format!(
                "unsupported version '{version}' (this reader pins version 1)"
            )));
        }
        let k = metadata
            .get("K")
            .ok_or_else(|| NgramError::Format("metadata has no 'K'".into()))?
            .parse::<u8>()
            .map_err(|e| NgramError::Format(format!("'K' not an integer: {e}")))?;
        if !(1..=8).contains(&k) {
            return Err(NgramError::Format(format!("K {k} outside 1..=8")));
        }
        let codebook = metadata
            .get("codebook")
            .ok_or_else(|| NgramError::Format("metadata has no 'codebook'".into()))?;
        if codebook != "mul1" {
            return Err(NgramError::Format(format!(
                "codebook '{codebook}' not supported (this reader pins mul1)"
            )));
        }
        let row_dim = metadata
            .get("row_dim")
            .ok_or_else(|| NgramError::Format("metadata has no 'row_dim'".into()))?
            .parse::<usize>()
            .map_err(|e| NgramError::Format(format!("'row_dim' not an integer: {e}")))?;
        let rows_declared = metadata
            .get("rows")
            .ok_or_else(|| NgramError::Format("metadata has no 'rows'".into()))?
            .parse::<usize>()
            .map_err(|e| NgramError::Format(format!("'rows' not an integer: {e}")))?;
        if row_dim == 0 || row_dim % 16 != 0 {
            return Err(NgramError::Format(format!(
                "row_dim {row_dim} is 0 or not a multiple of 16 (whole-word packing)"
            )));
        }
        if !(row_dim * k as usize).is_multiple_of(16) {
            return Err(NgramError::Format(format!(
                "row_dim {row_dim} at K {k} does not pack into whole words"
            )));
        }
        let row_words = 1 + row_dim * k as usize / 16;
        let data_base = 8 + hlen;

        // — the small tensors (materialized; KBs) —
        // The suffix-resolution law (upstream NgramTableReader): tolerate
        // both the model-prefixed keys of current converter output
        // ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding
        // .head_bias") and bare "head_bias" — resolve by UNIQUE suffix.
        let small = |suffix: &str| -> Result<&TensorMeta, NgramError> {
            let hits: Vec<(&String, &TensorMeta)> = tensors
                .iter()
                .filter(|(n, _)| n.ends_with(suffix))
                .collect();
            match hits.len() {
                1 => Ok(hits[0].1),
                0 => Err(NgramError::Format(format!(
                    "no *{suffix} tensor in the file"
                ))),
                _ => Err(NgramError::Format(format!(
                    "expected one *{suffix} tensor, found {}",
                    hits.len()
                ))),
            }
        };
        let slice = |t: &TensorMeta| -> Result<&[u8], NgramError> {
            mmap.get(data_base + t.data_start..data_base + t.data_end)
                .ok_or_else(|| NgramError::Io("tensor bytes out of file bounds".into()))
        };

        let bias_meta = small(".head_bias")?;
        let offs_meta = small(".head_offsets")?;
        let sizes_meta = small(".head_vocab_sizes")?;
        let mult_meta = small(".layer_multipliers")?;
        if bias_meta.dtype != "F16" {
            return Err(NgramError::Format(format!(
                "head_bias dtype {} (expected F16)",
                bias_meta.dtype
            )));
        }
        let head_bias = read_f16_tensor(slice(bias_meta)?, "head_bias")?;
        let head_offsets = read_i64_tensor(slice(offs_meta)?, "head_offsets")?;
        let head_vocab_sizes = read_i64_tensor(slice(sizes_meta)?, "head_vocab_sizes")?;
        let layer_multipliers = read_i64_tensor(slice(mult_meta)?, "layer_multipliers")?;
        let num_heads = head_offsets.len();
        if head_bias.len() != num_heads * row_dim {
            return Err(NgramError::Format(format!(
                "head_bias holds {} values, expected num_heads {num_heads} x row_dim {row_dim}",
                head_bias.len()
            )));
        }
        if head_vocab_sizes.len() != num_heads || layer_multipliers.is_empty() {
            return Err(NgramError::Format(format!(
                "head_vocab_sizes {} / layer_multipliers {} vs head_offsets {num_heads}",
                head_vocab_sizes.len(),
                layer_multipliers.len()
            )));
        }
        if head_vocab_sizes.iter().any(|&s| s <= 0) {
            return Err(NgramError::Format(
                "a head_vocab_sizes entry is <= 0 (empty hash table)".into(),
            ));
        }
        // The disjoint-heads law (upstream _check_disjoint_heads): strictly
        // ascending, non-overlapping [offset, offset + size) ranges.
        let disjoint_heads = head_offsets
            .windows(2)
            .zip(head_vocab_sizes.windows(2))
            .all(|(o, s)| o[0] + s[0] <= o[1]);

        // — the trellis shards —
        let mut shard_keys: Vec<(&String, &TensorMeta)> = tensors
            .iter()
            .filter(|(n, _)| n.ends_with(".trellis") && n.contains(".shard_"))
            .collect();
        if shard_keys.is_empty() {
            // Unsharded spelling: one `<prefix>.trellis`.
            shard_keys = tensors
                .iter()
                .filter(|(n, _)| n.ends_with(".trellis"))
                .collect();
            if shard_keys.len() != 1 {
                return Err(NgramError::Format(
                    "no shard_N.trellis tensors and no single .trellis".into(),
                ));
            }
        }
        shard_keys.sort_by_key(|(n, _)| {
            n.rsplit(".shard_")
                .next()
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(usize::MAX)
        });
        let mut num_rows = 0usize;
        let mut rows_per_shard = 0usize;
        let mut first = true;
        for (name, t) in &shard_keys {
            if t.dtype != "I16" {
                return Err(NgramError::Format(format!(
                    "shard '{name}' dtype {} (expected I16)",
                    t.dtype
                )));
            }
            if t.shape.len() != 2 || t.shape[1] != row_words {
                return Err(NgramError::Format(format!(
                    "shard '{name}' shape {:?} does not hold [rows, {row_words}]",
                    t.shape
                )));
            }
            if first {
                rows_per_shard = t.shape[0];
                first = false;
            } else if t.shape[0] > rows_per_shard {
                return Err(NgramError::Format(format!(
                    "shard '{name}' holds {} rows > shard_rows {rows_per_shard}",
                    t.shape[0]
                )));
            }
            num_rows += t.shape[0];
        }
        if num_rows != rows_declared {
            return Err(NgramError::Format(format!(
                "shards hold {num_rows} rows vs metadata 'rows' {rows_declared}"
            )));
        }
        // The row array must be ONE contiguous span (upstream asserts the
        // shards are laid out back to back; we derive the span and verify).
        let first_meta = shard_keys[0].1;
        let last_meta = shard_keys[shard_keys.len() - 1].1;
        let trellis_start = data_base + first_meta.data_start;
        let trellis_end = data_base + last_meta.data_end;
        let span_bytes = num_rows * row_words * 2;
        if trellis_end - trellis_start != span_bytes {
            return Err(NgramError::Format(format!(
                "shards are not contiguous: span {} bytes vs {} rows x {} words x 2",
                trellis_end - trellis_start,
                num_rows,
                row_words
            )));
        }
        if mmap.len() < trellis_end {
            return Err(NgramError::Io(format!(
                "file truncated: trellis ends at {trellis_end}, file has {} bytes",
                mmap.len()
            )));
        }

        Ok(Self {
            mmap,
            metadata,
            k,
            row_dim,
            row_words,
            num_rows,
            rows_per_shard,
            head_bias,
            head_offsets,
            head_vocab_sizes,
            layer_multipliers,
            disjoint_heads,
            trellis_start,
            lut: codebook_lut(Exl3Codebook::Cb2Mul1),
        })
    }

    /// Which head a global row id belongs to (the disjoint-ascending-offsets
    /// law: `upper_bound(offsets, row) − 1`, clamped to the last head).
    pub fn head_of_row(&self, row: usize) -> usize {
        let row = row as i64;
        match self.head_offsets.binary_search(&row) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        }
        .min(self.head_offsets.len() - 1)
    }

    /// Decode one packed row into `out[..row_dim]` (f32, head `head`'s bias
    /// applied). The pinned bit law — see the module docs.
    pub fn decode_row_into(&self, packed: &[u8], head: usize, out: &mut [f32]) {
        let k = self.k as usize;
        let dim = self.row_dim;
        debug_assert_eq!(out.len(), dim);
        debug_assert_eq!(packed.len(), self.row_words * 2);
        debug_assert!(head < self.head_offsets.len());
        let words: &[u16] = bytemuck::cast_slice(packed);
        let scale = f16_bits_to_f32(words[0]);
        let stream = &words[1..];
        let n_stream_words = stream.len();
        let bias_row = &self.head_bias[head * dim..(head + 1) * dim];
        for i in 0..dim {
            // The 16-bit state: stack the k most recent symbols ending at i
            // (ring order), LSB-first out of the two-word window.
            let mut state: u32 = 0;
            for j in 0..(15 + k) / k {
                let pos = (i + dim - j) % dim;
                let bit = pos * k;
                let w0 = stream[bit >> 4] as u32;
                let w1 = stream[((bit >> 4) + 1) % n_stream_words] as u32;
                let window = w0 | (w1 << 16);
                let sym = (window >> (bit & 15)) & ((1u32 << k) - 1);
                state |= sym << (j * k);
            }
            let state = (state & 0xFFFF) as usize;
            out[i] = self.lut[state] * scale + bias_row[i];
        }
    }

    /// The mmap'd byte slice of one packed row.
    fn packed_bytes(&self, row: usize) -> Result<&[u8], NgramError> {
        if row >= self.num_rows {
            return Err(NgramError::Row(format!(
                "{row} outside the table (num_rows {})",
                self.num_rows
            )));
        }
        let row_bytes = self.row_words * 2;
        let start = self.trellis_start + row * row_bytes;
        self.mmap
            .get(start..start + row_bytes)
            .ok_or_else(|| NgramError::Io("row bytes out of file bounds".into()))
    }

    /// Read + decode one global row id into `out[..row_dim]`.
    pub fn row_f32_into(&self, row: usize, out: &mut [f32]) -> Result<(), NgramError> {
        if out.len() != self.row_dim {
            return Err(NgramError::Row(format!(
                "out len {} != row_dim {}",
                out.len(),
                self.row_dim
            )));
        }
        let packed = self.packed_bytes(row)?;
        let head = self.head_of_row(row);
        self.decode_row_into(packed, head, out);
        Ok(())
    }

    /// Read + decode one global row id (allocates the output; batch callers
    /// use [`Self::rows_f32_into`]).
    pub fn row_f32(&self, row: usize) -> Result<Vec<f32>, NgramError> {
        let mut out = vec![0.0f32; self.row_dim];
        self.row_f32_into(row, &mut out)?;
        Ok(out)
    }

    /// Read + decode a batch of row ids into `out` ([n, row_dim],
    /// row-major). Sorted ids make the mmap reads coalesced.
    pub fn rows_f32_into(&self, rows: &[usize], out: &mut [f32]) -> Result<(), NgramError> {
        if out.len() != rows.len() * self.row_dim {
            return Err(NgramError::Row(format!(
                "out len {} != {} rows x row_dim {}",
                out.len(),
                rows.len(),
                self.row_dim
            )));
        }
        for (n, &row) in rows.iter().enumerate() {
            self.row_f32_into(row, &mut out[n * self.row_dim..(n + 1) * self.row_dim])?;
        }
        Ok(())
    }

    // ————————————————————————————————————————————————————————————————————
    // The n-gram hash (the pinned upstream law) against this table's own
    // hash parameters.
    // ————————————————————————————————————————————————————————————————————

    /// Hash a history and return the per-position per-head global row ids
    /// ([out_len][num_heads], row-major). `history` carries the token ids
    /// INCLUDING the (ngram_size − 1) tokens preceding the scored window;
    /// the last `out_len` positions are hashed. See [`hash_history_into`]
    /// for the law.
    pub fn hash_history(
        &self,
        eos_token: i64,
        heads_per_ngram: usize,
        history: &[i64],
        out_len: usize,
    ) -> Result<Vec<i64>, NgramError> {
        let num_heads = self.head_offsets.len();
        let mut out = vec![0i64; out_len * num_heads];
        hash_history_into(
            num_heads,
            heads_per_ngram,
            &self.layer_multipliers,
            &self.head_offsets,
            &self.head_vocab_sizes,
            eos_token,
            history,
            out_len,
            &mut out,
        )?;
        Ok(out)
    }

    /// The composed lookup: hash the history, then read + dequantize every
    /// referenced row into `[out_len, num_heads x row_dim]` (f32). Rows are
    /// deduped before reading (a decode pass touches num_heads × seq rows;
    /// the unique set is far smaller on real text).
    pub fn embed_history(
        &self,
        eos_token: i64,
        heads_per_ngram: usize,
        history: &[i64],
        out_len: usize,
    ) -> Result<Vec<f32>, NgramError> {
        let ids = self.hash_history(eos_token, heads_per_ngram, history, out_len)?;
        let mut unique = ids.clone();
        unique.sort_unstable();
        unique.dedup();
        let mut rows = vec![0.0f32; unique.len() * self.row_dim];
        let unique_usize: Vec<usize> = unique.iter().map(|&r| r as usize).collect();
        self.rows_f32_into(&unique_usize, &mut rows)?;
        let mut rank: BTreeMap<i64, usize> = BTreeMap::new();
        for (i, &r) in unique.iter().enumerate() {
            rank.insert(r, i);
        }
        let mut out = Vec::with_capacity(ids.len() * self.row_dim);
        for &id in &ids {
            let r = rank[&id] * self.row_dim;
            out.extend_from_slice(&rows[r..r + self.row_dim]);
        }
        Ok(out)
    }
}

/// The eos-segmented n-gram hash for ONE history row.
///
/// `history` carries the token ids including the (ngram_size − 1) tokens
/// preceding the scored window; the last `out_len` positions are hashed.
/// Writes `out_len * num_heads` ids to `out`, laid out
/// `[position][head]` row-major.
///
/// Exact transcription of upstream's `compute_ngram_ids` + their C++ port:
/// u64 wrapping multiply / xor, i64 floored remainder (`rem_euclid`), and
/// the eos segmentation law — an n-gram never spans the eos id, so a source
/// position before the current segment start reads eos.
#[allow(clippy::too_many_arguments)] // the upstream kernel's own parameter list (ngram.cu)
pub fn hash_history_into(
    num_heads: usize,
    heads_per_ngram: usize,
    layer_multipliers: &[i64],
    head_offsets: &[i64],
    head_vocab_sizes: &[i64],
    eos_token: i64,
    history: &[i64],
    out_len: usize,
    out: &mut [i64],
) -> Result<(), NgramError> {
    let ngram_size = layer_multipliers.len();
    let law_heads = (ngram_size - 1) * heads_per_ngram;
    if num_heads != law_heads {
        return Err(NgramError::Row(format!(
            "head count {num_heads} != (ngram_size {ngram_size} - 1) x heads_per_ngram {heads_per_ngram}"
        )));
    }
    if head_offsets.len() != num_heads || head_vocab_sizes.len() != num_heads {
        return Err(NgramError::Row(format!(
            "offsets {} / sizes {} vs num_heads {num_heads}",
            head_offsets.len(),
            head_vocab_sizes.len()
        )));
    }
    if out.len() < out_len * num_heads {
        return Err(NgramError::Row(format!(
            "out len {} < out_len {out_len} x num_heads {num_heads}",
            out.len()
        )));
    }
    if out_len > history.len() {
        return Err(NgramError::Row(format!(
            "out_len {out_len} > history len {}",
            history.len()
        )));
    }
    let len = history.len();
    let seq_lo = len - out_len;
    for p in seq_lo..len {
        // Segment start: one past the last eos strictly before p.
        let seg_start = history[..p]
            .iter()
            .rposition(|&t| t == eos_token)
            .map_or(0, |q| q + 1);
        let mut mixed: u64 = (history[p] as u64).wrapping_mul(layer_multipliers[0] as u64);
        for (s, &mult) in layer_multipliers.iter().enumerate().skip(1) {
            let tok = if p >= s && p - s >= seg_start {
                history[p - s]
            } else {
                eos_token
            };
            mixed ^= (tok as u64).wrapping_mul(mult as u64);
            let lo = (s - 1) * heads_per_ngram;
            for h in lo..lo + heads_per_ngram {
                let m = (mixed as i64).rem_euclid(head_vocab_sizes[h]);
                out[(p - seq_lo) * num_heads + h] = m + head_offsets[h];
            }
        }
    }
    Ok(())
}

// ————————————————————————————————————————————————————————————————————————————
// Tests (fixture-level: a synthetic table in the exact file format)
// ————————————————————————————————————————————————————————————————

#[cfg(test)]
mod tests {
    use super::*;

    /// Round-trip the bit law through an INDEPENDENT encode: pick ring
    /// symbols, derive the encoder-consistent states, pack LSB-first, open
    /// the file, decode, and require the mul1 codebook values + head biases
    /// back. The same verification the upstream laws were checked with
    /// before landing (see the module docs).
    #[test]
    fn row_codec_hash_and_refusals_on_a_synth_table() {
        let k = 4usize;
        let dim = 32usize;
        let row_words = 1 + dim * k / 16;
        let heads = 2usize;
        let rows = 6usize;

        // xorshift64* — a local deterministic symbol source (no rand dep).
        let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            rng_state
        };
        let syms: Vec<Vec<u32>> = (0..rows)
            .map(|_| (0..dim).map(|_| (next() % 16) as u32).collect())
            .collect();

        // Pack: word 0 = fp16 scale bits, then symbols LSB-first.
        let mut packed = vec![0u16; rows * row_words];
        for r in 0..rows {
            packed[r * row_words] = 0x3C00; // fp16 1.0
            for (i, &sym) in syms[r].iter().enumerate() {
                for b in 0..k {
                    let bit = i * k + b;
                    if (sym >> b) & 1 == 1 {
                        packed[r * row_words + 1 + (bit >> 4)] |= 1 << (bit & 15);
                    }
                }
            }
        }

        // File assembly (small tensors first, then the shard — the
        // StreamingSafetensorsWriter layout).
        let mut bias = vec![0f32; heads * dim];
        for h in 0..heads {
            for d in 0..dim {
                bias[h * dim + d] = 0.25 * (h + 1) as f32;
            }
        }
        let offsets = [0i64, 3i64];
        let sizes = [3i64, 3i64];
        let mult = [7i64, 11i64, 13i64];

        let bias_bytes: Vec<u8> = bias
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
            .collect();
        let offs_bytes: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sizes_bytes: Vec<u8> = sizes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mult_bytes: Vec<u8> = mult.iter().flat_map(|v| v.to_le_bytes()).collect();
        let packed_bytes: Vec<u8> = packed.iter().flat_map(|v| v.to_le_bytes()).collect();

        // Assemble the file with the given metadata spellings (the refusal
        // arms rebuild with mutated parameters — the DATA section is binary,
        // so post-hoc string edits are unusable).
        let assemble_impl =
            |codebook: &str, version: &str, prefix: &str, duplicate: bool| -> Vec<u8> {
                let name = |stem: &str| format!("{prefix}.{stem}");
                let mut header = serde_json::Map::new();
                let meta = serde_json::json!({
                    "format": "exl3_ngram_trellis",
                    "version": version,
                    "K": k.to_string(),
                    "codebook": codebook,
                    "row_dim": dim.to_string(),
                    "rows": rows.to_string(),
                    "shard_rows": rows.to_string(),
                });
                header.insert("__metadata__".into(), meta);
                let mut offset = 0usize;
                let put = |h: &mut serde_json::Map<String, serde_json::Value>,
                           name: &str,
                           dtype: &str,
                           shape: Vec<usize>,
                           len: usize,
                           offset: &mut usize| {
                    h.insert(
                        name.into(),
                        serde_json::json!({
                            "dtype": dtype,
                            "shape": shape,
                            "data_offsets": [*offset, *offset + len],
                        }),
                    );
                    *offset += len;
                };
                put(
                    &mut header,
                    &name("head_bias"),
                    "F16",
                    vec![heads, dim],
                    bias_bytes.len(),
                    &mut offset,
                );
                put(
                    &mut header,
                    &name("head_offsets"),
                    "I64",
                    vec![heads],
                    offs_bytes.len(),
                    &mut offset,
                );
                put(
                    &mut header,
                    &name("head_vocab_sizes"),
                    "I64",
                    vec![heads],
                    sizes_bytes.len(),
                    &mut offset,
                );
                put(
                    &mut header,
                    &name("layer_multipliers"),
                    "I64",
                    vec![3],
                    mult_bytes.len(),
                    &mut offset,
                );
                put(
                    &mut header,
                    &name("shard_0.trellis"),
                    "I16",
                    vec![rows, row_words],
                    packed_bytes.len(),
                    &mut offset,
                );
                if duplicate {
                    // A second table's worth of the same suffixes (the ambiguous
                    // file the resolution law refuses).
                    put(
                        &mut header,
                        &format!("other.{prefix}.head_bias"),
                        "F16",
                        vec![heads, dim],
                        bias_bytes.len(),
                        &mut offset,
                    );
                }
                let mut file: Vec<u8> = Vec::new();
                let mut hj = serde_json::to_string(&serde_json::Value::Object(header))
                    .unwrap()
                    .into_bytes();
                let pad = (8 - hj.len() % 8) % 8;
                hj.extend(std::iter::repeat_n(b' ', pad));
                file.extend_from_slice(&(hj.len() as u64).to_le_bytes());
                file.extend_from_slice(&hj);
                file.extend_from_slice(&bias_bytes);
                file.extend_from_slice(&offs_bytes);
                file.extend_from_slice(&sizes_bytes);
                file.extend_from_slice(&mult_bytes);
                file.extend_from_slice(&packed_bytes);
                if duplicate {
                    file.extend_from_slice(&bias_bytes);
                }
                file
            };
        let assemble = |codebook: &str, version: &str| -> Vec<u8> {
            assemble_impl(codebook, version, "", false)
        };
        let assemble_prefixed = |codebook: &str, version: &str| -> Vec<u8> {
            assemble_impl(
                codebook,
                version,
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
                false,
            )
        };
        let assemble_ambiguous = || assemble_impl("mul1", "1", "tbl", true);

        let file = assemble("mul1", "1");

        let dir = std::env::temp_dir().join(format!(
            "i1305_ngram_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ngram_embedding.safetensors");
        std::fs::write(&path, &file).unwrap();

        let t = NgramTable::open(&path).expect("opens");
        assert_eq!(t.k, 4);
        assert_eq!(t.row_dim, 32);
        assert_eq!(t.row_words, row_words);
        assert_eq!(t.num_rows, rows);
        assert_eq!(t.rows_per_shard, rows);
        assert!(t.disjoint_heads);

        // THE decode law: element i = codebook[state_i] * scale + head bias,
        // state_i = the 4-symbol stack ending at i.
        for (r, row_syms) in syms.iter().enumerate() {
            let want_head = if r < 3 { 0 } else { 1 };
            assert_eq!(t.head_of_row(r), want_head);
            let row = t.row_f32(r).unwrap();
            for i in 0..dim {
                let mut state = 0u32;
                for j in 0..4 {
                    state |= row_syms[(i + dim - j) % dim] << (j * 4);
                }
                let base = Exl3Codebook::Cb2Mul1.decode_f16(state as u16);
                let want = f32::from(base) + 0.25 * (want_head + 1) as f32;
                assert_eq!(row[i], want, "row {r} elem {i}");
            }
        }

        // The hash law against an inline brute-force reference.
        // heads_per_ngram = 1 (2 heads over 2 orders: bigram = head 0,
        // trigram = head 1).
        let eos = 99i64;
        let history = [5, eos, 7, 8, 9];
        let ids = t.hash_history(eos, 1, &history, 3).unwrap();
        let mut want = Vec::new();
        for p in (history.len() - 3)..history.len() {
            let seg_start = history[..p]
                .iter()
                .rposition(|&x| x == eos)
                .map_or(0, |q| q + 1);
            let mut mixed = (history[p] as u64).wrapping_mul(mult[0] as u64);
            for (s, &m) in mult.iter().enumerate().skip(1) {
                let tok = if p >= s && p - s >= seg_start {
                    history[p - s]
                } else {
                    eos
                };
                mixed ^= (tok as u64).wrapping_mul(m as u64);
                let lo = s - 1; // heads_per_ngram = 1
                for h in lo..lo + 1 {
                    want.push((mixed as i64).rem_euclid(sizes[h]) + offsets[h]);
                }
            }
        }
        assert_eq!(ids, want);

        // Composed embed: dedup + scatter returns [out_len x heads x dim].
        let emb = t.embed_history(eos, 1, &history, 1).unwrap();
        assert_eq!(emb.len(), 2 * dim);
        let ids_one = t.hash_history(eos, 1, &history, 1).unwrap();
        for (h, &id) in ids_one.iter().enumerate() {
            let row = t.row_f32(id as usize).unwrap();
            let got = &emb[h * dim..(h + 1) * dim];
            assert_eq!(got, &row[..], "head {h}");
        }

        // Refusals: out-of-range row; non-mul1 codebook; wrong version.
        assert!(t.row_f32(rows).is_err());
        // The suffix-resolution law: the REAL file carries model-prefixed
        // tensor names (model.language_model.layers.1.ple.ple_embedding.
        // ngram_embedding.head_bias …); the reader resolves by unique
        // suffix, so a prefixed rebuild opens identically.
        let prefixed = assemble_prefixed("mul1", "1");
        let p_path = dir.join("prefixed.safetensors");
        std::fs::write(&p_path, &prefixed).unwrap();
        let tp = NgramTable::open(&p_path).expect("prefixed names open");
        assert_eq!(tp.row_f32(0).unwrap(), t.row_f32(0).unwrap());
        // Ambiguous suffixes (two tables in one file) refuse.
        let ambiguous = assemble_ambiguous();
        let a_path = dir.join("ambiguous.safetensors");
        std::fs::write(&a_path, &ambiguous).unwrap();
        let e = match NgramTable::open(&a_path) {
            Ok(_) => panic!("ambiguous suffixes must refuse"),
            Err(e) => e,
        };
        assert!(e.to_string().contains("expected one"), "{e}");
        let bad = assemble("mcg", "1");
        let bad_path = dir.join("bad.safetensors");
        std::fs::write(&bad_path, &bad).unwrap();
        let e = match NgramTable::open(&bad_path) {
            Ok(_) => panic!("non-mul1 codebook must refuse"),
            Err(e) => e,
        };
        assert!(e.to_string().contains("mul1"), "{e}");
        let badv = assemble("mul1", "2");
        let badv_path = dir.join("badv.safetensors");
        std::fs::write(&badv_path, &badv).unwrap();
        let e = match NgramTable::open(&badv_path) {
            Ok(_) => panic!("version 2 must refuse"),
            Err(e) => e,
        };
        assert!(e.to_string().contains("version"), "{e}");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&bad_path);
        let _ = std::fs::remove_file(&badv_path);
        let _ = std::fs::remove_dir(&dir);
    }
}

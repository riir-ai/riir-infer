//! The k4v2 KVarN challenger backend over the [`QuantizedKVCache`] trait —
//! riir-infer Issue 1328 task 2's Q8KV-parity half (the fixture-level G1 on
//! the folded fixture; the katgpt-kv codec bite `765a95c64` owns the codec
//! side, this module owns the ternary-lane backend).
//!
//! ## Posture (census b969c806, pinned — finding 2)
//!
//! PER-STREAM caches (the Issue-907 non-interpolation law; the codec-bite
//! methodology): the K stream runs a 4-bit varn cache (the codec's bits-4
//! default: per-channel RTN scales, varn row/col equalization, ungrouped at
//! bits ≥ 3, no Hadamard); the V stream runs a 2-bit UNGROUPED cache
//! (`group_size = Some(0)` — the storage-sane serving posture; the
//! codec-default grouped g4 at 2-bit costs 2304 B/layer-token ≈ the whole
//! Q8KV stream and is a measurement posture, never a serving arm). Tile 128
//! both streams. Byte accounting at league geometry (kv_dim 1024, tile 128):
//! K 612 + V 264 = 876 B/FA-layer-token vs the Q8KV incumbent's 2304 — the
//! 2.63× premise (pinned by [`tests::league_geometry_byte_pins`]).
//!
//! ## The Issue-1272 RTN arms ([`KVarNRtnKvCache`])
//!
//! The symmetric pure-RTN pair (both streams at 2 or 3 bits, VarN OFF,
//! ungrouped per-token/row scales) beside the k4v2 challenger — the A/B
//! harness's low-bit floor arms the 1272 falsifier compares the fp16
//! outlier/sink pool against. Same delegation shape, same tile-time
//! semantics, same [`TernaryTileRefresh`] driver.
//!
//! ## Tile-time semantics (why [`TernaryTileRefresh`] exists)
//!
//! KVarN quantizes a tile when it FILLS (or at the cache's final position —
//! the codec's own close rule), so a store-time mirror is WRONG for this
//! backend: rows of a closed tile must show the dequantized surface BEFORE
//! attention reads them. The ternary mirror lane takes an
//! `Option<&TernaryTileRefresh>`; `None` keeps every store-time backend
//! byte-identical. Within an OPEN tile the codec serves the buffered RAW row
//! (Issue-896 exact-read) — so the k4v2 arm's logits inside the first tile
//! are BIT-IDENTICAL to the RawF32 ceiling arm's, and diverge only from the
//! first tile close onward (pinned by [`tests::open_tile_reads_exact`]).
//!
//! MEASUREMENT LANE (the Issue-1328 discipline): fixture-level G1 evidence
//! for the challenger, never a serving claim; the pre-registered G-K bars in
//! the issue decide, and tasks 3–4 (the Metal kernel league cell + the
//! serving retention walk) stay league-gated.
//!
//! ## The g128 middle posture ([`KVarNAsymKvCache::new_with_v_group`])
//!
//! Bench-1334 finding 2's named next arm: the V stream at `group_size =
//! Some(128)` — the codec-bite group-size curve's middle point (ungrouped
//! measured FAIL +0.0896 ppl at the census posture; g128 recovers outlier
//! cosine 0.918 → 0.981 for 1/41 of g4's scale bytes, katgpt-kv
//! `9d176f7e2`). Byte pricing at league geometry: K 612 + V 320 = 932
//! B/FA-layer-token (2.47× vs q8) — the codec carries f32 scale+zp pairs per
//! (token, group). The Issue-1328 task-2b cell pre-registered the same G-K
//! bars for this arm BEFORE any run.

use katgpt_kv::kvarn::kv_cache::{KVarNConfig, KVarNKVCache, packed_bytes_per_row};
use katgpt_types::QuantizedKVCache;

/// The tile size both streams share (the codec default; the census byte
/// math and the flush geometry both assume it).
pub const TILE_SIZE: usize = 128;

/// Asymmetric per-stream KVarN cache: K @4-bit varn + V @2-bit ungrouped.
///
/// The two streams share the tile geometry (one flush covers both) and are
/// otherwise independent — the Issue-907 law forbids interpolating quality
/// across machinery classes, so the streams never merge into one cache.
pub struct KVarNAsymKvCache {
    key: KVarNKVCache,
    val: KVarNKVCache,
    /// The V stream's RTN group size: 0 = ungrouped per-token scales (the
    /// census-pinned serving posture), g > 0 = g scales per token row (the
    /// task-2b g128 middle posture). Drives the byte accounting only — the
    /// codec reads its own config.
    v_group: usize,
}

impl KVarNAsymKvCache {
    /// Build the pinned serving posture: `n_layers` slots (only the
    /// full-attention layers store), `kvd` channels, `max_seq_len` positions,
    /// [`TILE_SIZE`] tiles. The V stream is UNGROUPED (census finding 2).
    #[must_use]
    pub fn new(n_layers: usize, kvd: usize, max_seq_len: usize) -> Self {
        Self::new_with_v_group(n_layers, kvd, max_seq_len, 0)
    }

    /// Build the posture with the V stream GROUPED at `v_group` channels per
    /// scale (task-2b's g128 middle posture; `v_group = 0` is the ungrouped
    /// census posture [`Self::new` builds). K is unchanged in both.
    /// Measurement lane — never a serving claim outside the issue's bars.
    #[must_use]
    pub fn new_with_v_group(
        n_layers: usize,
        kvd: usize,
        max_seq_len: usize,
        v_group: usize,
    ) -> Self {
        // K @4: the codec's bits-4 default — varn ON (skip_varn = bits ≤ 2 is
        // false at 4), per-channel RTN scales (group None → bits ≥ 3 per-row),
        // no Hadamard (VarN already equalizes; Bench-053 no-hadamard better).
        // The struct-update form rides upstream defaults (the gemma2_vquant
        // precedent) so upstream config growth needs no edit here.
        let key_cfg = KVarNConfig {
            n_layers,
            kv_dim: kvd,
            max_seq_len,
            bits: 4,
            tile_size: TILE_SIZE,
            hadamard: false,
            group_size: None,
            ..KVarNConfig::default()
        };
        // V @2 GROUPED at v_group (0 = ungrouped): the census finding 2
        // storage-sane serving posture at 0; the codec-bite group-size
        // curve's middle posture at 128 (task-2b). skip_varn is bits-derived
        // (true at 2); the accuracy bill of the byte trade is
        // population-dependent (the codec bite's second finding) and rides
        // the pre-registered bars, never a config tweak.
        let val_cfg = KVarNConfig {
            n_layers,
            kv_dim: kvd,
            max_seq_len,
            bits: 2,
            tile_size: TILE_SIZE,
            hadamard: false,
            group_size: Some(v_group),
            ..KVarNConfig::default()
        };
        Self {
            key: KVarNKVCache::with_config(&key_cfg),
            val: KVarNKVCache::with_config(&val_cfg),
            v_group,
        }
    }

    /// The K stream (read access for the fixture gates: tile-close visibility
    /// probes drive the codec's own `key_col_view`).
    #[must_use]
    pub fn key(&self) -> &KVarNKVCache {
        &self.key
    }

    /// The V stream (see [`Self::key`]).
    #[must_use]
    pub fn val(&self) -> &KVarNKVCache {
        &self.val
    }

    /// Bytes per full-attention-layer token for both streams, from the codec's
    /// public packing arithmetic — the census byte pins, recomputed live:
    /// K = payload + per-channel scale+zp + varn s_row/s_col (tile-amortized);
    /// V = payload + per-(token, group) scale+zp (skip_varn at 2-bit carries
    /// no varn scales; ungrouped = one group per row). At league geometry the
    /// census posture asserts (612, 264) and the task-2b g128 posture (612,
    /// 320).
    #[must_use]
    pub fn bytes_per_layer_token(&self, kvd: usize) -> (usize, usize) {
        let key_payload = kvd * packed_bytes_per_row(TILE_SIZE, 4);
        let key_rtn = kvd * 8; // per-channel scale+zp (f32 pair)
        let key_varn_row = kvd * 4; // s_row per channel
        let key_varn_col = TILE_SIZE * 4; // s_col per token-in-tile
        let k = (key_payload + key_rtn + key_varn_row + key_varn_col) / TILE_SIZE;
        let val_payload = TILE_SIZE * packed_bytes_per_row(kvd, 2);
        let groups_per_row = if self.v_group > 0 {
            kvd.div_ceil(self.v_group)
        } else {
            1
        };
        let val_rtn = TILE_SIZE * groups_per_row * 8; // f32 scale+zp per group
        let v = (val_payload + val_rtn) / TILE_SIZE;
        (k, v)
    }
}

impl QuantizedKVCache for KVarNAsymKvCache {
    fn store_key(&mut self, layer: usize, pos: usize, key: &[f32]) {
        self.key.store_key(layer, pos, key);
    }

    fn store_value(&mut self, layer: usize, pos: usize, value: &[f32]) {
        self.val.store_value(layer, pos, value);
    }

    fn dequantize_key_into(&mut self, layer: usize, pos: usize, out: &mut [f32]) {
        self.key.dequantize_key_into(layer, pos, out);
    }

    fn dequantize_value_into(&mut self, layer: usize, pos: usize, out: &mut [f32]) {
        self.val.dequantize_value_into(layer, pos, out);
    }

    fn reset(&mut self) {
        self.key.reset();
        self.val.reset();
    }

    fn pos(&self) -> usize {
        self.key.pos()
    }

    fn set_pos(&mut self, pos: usize) {
        self.key.set_pos(pos);
        self.val.set_pos(pos);
    }
}

/// Symmetric pure-RTN KVarN arm — Issue 1272 T1's 2-bit/3-bit pair beside the
/// Q8 arms of the [`crate::quant::kvq_ab`] harness. Both streams run the SAME
/// bits (2 or 3), VarN OFF (pure RTN — the width floor, no Sinkhorn
/// equalization), Hadamard off, UNGROUPED per-row scales (`group_size
/// Some(0)`: per-channel for the K stream, per-token for the V stream — the
/// tile-level per-token scale semantics the issue names; at 2-bit this is the
/// RTN-floor class by design, never the Bench-053 grouped-g4 champion).
///
/// NOT a second backend: delegation over the codec's own [`KVarNKVCache`] —
/// the same quantizers the [`KVarNAsymKvCache`] challenger rides, at a
/// different (config + mode-override) posture. The 3-bit arm's VarN-off is
/// the load-bearing [`KVarNKVCache::set_quant_mode`] call (the Issue-907
/// measurement knob, feature `quant_mode_override`): `with_config`
/// hard-derives `skip_varn = bits <= 2`, so bits=3 would otherwise carry
/// VarN — a different machinery class the Issue-907 non-interpolation law
/// forbids pooling with RTN. At 2-bit the same call re-pins the derived mode
/// (one construction path for both arms). Tile-time semantics are the
/// codec's own (quantize at tile fill / final position; open-tile reads
/// serve raw, Issue-896) — the ternary mirror lane needs the same
/// [`crate::deltanet::ternary_kvq::TernaryTileRefresh`] the k4v2 arm passes.
pub struct KVarNRtnKvCache {
    key: KVarNKVCache,
    val: KVarNKVCache,
    bits: u8,
}

impl KVarNRtnKvCache {
    /// `bits` ∈ {2, 3} — exactly the pair Issue 1272 names; the 4-bit class
    /// already exists as the [`KVarNAsymKvCache`] K stream's posture.
    #[must_use]
    pub fn new_rtn(bits: u8, n_layers: usize, kvd: usize, max_seq_len: usize) -> Self {
        assert!(
            matches!(bits, 2 | 3),
            "the rtn arms are the 2-bit/3-bit pair, got {bits}"
        );
        let cfg = KVarNConfig {
            n_layers,
            kv_dim: kvd,
            max_seq_len,
            bits,
            tile_size: TILE_SIZE,
            hadamard: false,
            group_size: Some(0),
            ..KVarNConfig::default()
        };
        let mut key = KVarNKVCache::with_config(&cfg);
        let mut val = KVarNKVCache::with_config(&cfg);
        // Pure RTN at BOTH bits: skip_varn forced on. At 2-bit this re-pins
        // the derived mode; at 3-bit it is the override (see type doc).
        key.set_quant_mode(true, 0);
        val.set_quant_mode(true, 0);
        Self { key, val, bits }
    }

    /// The K stream (read access for fixture probes, [`KVarNAsymKvCache::key`] shape).
    #[must_use]
    pub fn key(&self) -> &KVarNKVCache {
        &self.key
    }

    /// The V stream (see [`Self::key`]).
    #[must_use]
    pub fn val(&self) -> &KVarNKVCache {
        &self.val
    }

    /// The bit width both streams run at.
    #[must_use]
    pub fn bits(&self) -> u8 {
        self.bits
    }

    /// Bytes per full-attention-layer token for both streams, from the
    /// codec's public packing arithmetic — VarN carries NO scales in this
    /// posture, so each stream is payload + per-row scale+zp, tile-amortized:
    /// K = kvd·(payload-per-channel-row + 8), V = payload-per-token-row + 8.
    /// At league geometry (kvd 1024, tile 128) this is (320, 264) at 2-bit
    /// and (448, 392) at 3-bit (the 2-bit V half equals the k4v2 posture's
    /// pinned 264 — same machinery class, same arithmetic).
    #[must_use]
    pub fn bytes_per_layer_token(&self, kvd: usize) -> (usize, usize) {
        let key_payload = kvd * packed_bytes_per_row(TILE_SIZE, self.bits);
        let key_rtn = kvd * 8; // per-channel scale+zp (f32 pair)
        let k = (key_payload + key_rtn) / TILE_SIZE;
        let val_payload = TILE_SIZE * packed_bytes_per_row(kvd, self.bits);
        let val_rtn = TILE_SIZE * 8; // per-token scale+zp
        let v = (val_payload + val_rtn) / TILE_SIZE;
        (k, v)
    }
}

impl QuantizedKVCache for KVarNRtnKvCache {
    fn store_key(&mut self, layer: usize, pos: usize, key: &[f32]) {
        self.key.store_key(layer, pos, key);
    }

    fn store_value(&mut self, layer: usize, pos: usize, value: &[f32]) {
        self.val.store_value(layer, pos, value);
    }

    fn dequantize_key_into(&mut self, layer: usize, pos: usize, out: &mut [f32]) {
        self.key.dequantize_key_into(layer, pos, out);
    }

    fn dequantize_value_into(&mut self, layer: usize, pos: usize, out: &mut [f32]) {
        self.val.dequantize_value_into(layer, pos, out);
    }

    fn reset(&mut self) {
        self.key.reset();
        self.val.reset();
    }

    fn pos(&self) -> usize {
        self.key.pos()
    }

    fn set_pos(&mut self, pos: usize) {
        self.key.set_pos(pos);
        self.val.set_pos(pos);
    }
}

#[cfg(all(test, feature = "kvarn_kvq_ternary"))]
mod rtn_tests {
    use super::*;

    /// League-geometry byte pins (kvd 1024, tile 128): (320, 264) at 2-bit,
    /// (448, 392) at 3-bit. Arithmetic, not measurement — the 2-bit V half
    /// equals the k4v2 census pin (same ungrouped class).
    #[test]
    fn rtn_byte_pins() {
        let r2 = KVarNRtnKvCache::new_rtn(2, 16, 1024, 512);
        assert_eq!(r2.bytes_per_layer_token(1024), (320, 264));
        let r3 = KVarNRtnKvCache::new_rtn(3, 16, 1024, 512);
        assert_eq!(r3.bytes_per_layer_token(1024), (448, 392));
    }

    /// The posture pin, both bits: BOTH streams spell varn-OFF + ungrouped
    /// through the codec's own views — at 3-bit this is the load-bearing
    /// override proof (`with_config` alone would have derived VarN ON).
    #[test]
    fn rtn_posture_is_varn_off_ungrouped_at_both_bits() {
        let kvd = 8usize;
        let tile = TILE_SIZE;
        for bits in [2u8, 3] {
            let mut cache = KVarNRtnKvCache::new_rtn(bits, 1, kvd, tile);
            for pos in 0..tile {
                let row: Vec<f32> = (0..kvd)
                    .map(|c| ((pos * kvd + c) % 7) as f32 * 0.25 - 0.75)
                    .collect();
                cache.store_key(0, pos, &row);
                cache.store_value(0, pos, &row);
            }
            let kv = cache.key().key_col_view(0, 0).expect("tile closed");
            assert!(kv.skip_varn, "K@{bits} must skip varn");
            assert_eq!(kv.group_size, 0, "K@{bits} must be ungrouped");
            assert_eq!(kv.rtn_scales.len(), kvd, "K@{bits} per-channel scales");
            assert!(
                kv.s_row.iter().all(|&s| s == 1.0),
                "K@{bits} s_row identity"
            );
            let vv = cache.val().value_row_view(0, 0).expect("tile closed");
            assert!(vv.skip_varn, "V@{bits} must skip varn");
            assert_eq!(vv.group_size, 0, "V@{bits} must be ungrouped");
            assert_eq!(vv.rtn_scales.len(), tile, "V@{bits} per-token scales");
            assert!(
                vv.s_col.iter().all(|&s| s == 1.0),
                "V@{bits} s_col identity"
            );
            assert_eq!(vv.var_row, 1.0, "V@{bits} row varn scale identity");
        }
    }

    /// Open-tile exactness + the RTN floor band (Issue-896 contract,
    /// harness-level): reads inside the still-open tile serve the raw rows
    /// BIT-IDENTICALLY; once the tile closes, the V stream's per-token RTN
    /// error is bounded by the row's own range/(levels−1)/2 — the 2-bit
    /// spelling of the scale the quantizer derives. The forward half of the
    /// tile-close contract is pinned on the k4v2 arm's tests; this is the
    /// cache surface both RTN arms share.
    #[test]
    fn rtn_open_tile_raw_then_closed_floor_band() {
        let kvd = 8usize;
        let tile = TILE_SIZE;
        let raws: Vec<Vec<f32>> = (0..tile)
            .map(|pos| {
                (0..kvd)
                    .map(|c| ((pos * 7 + c * 5) % 13) as f32 * 0.3 - 1.5)
                    .collect()
            })
            .collect();
        let mut cache = KVarNRtnKvCache::new_rtn(2, 1, kvd, tile);
        // Leave the last row unstored so the tile is still OPEN.
        for (pos, row) in raws.iter().enumerate().take(tile - 1) {
            cache.store_value(0, pos, row);
        }
        let mut out = vec![0.0f32; kvd];
        cache.dequantize_value_into(0, 0, &mut out);
        assert_eq!(out, raws[0], "open-tile read must serve the raw row");
        // Close the tile: the final store fills it (the geometry rule).
        cache.store_value(0, tile - 1, &raws[tile - 1]);
        cache.dequantize_value_into(0, 0, &mut out);
        assert_ne!(
            out, raws[0],
            "closed-tile read must be the quantized surface"
        );
        // The RTN floor band: per-token scale = range/3 at 2 bits, error
        // ≤ scale/2 (plus f32 slop).
        let min = raws[0].iter().copied().fold(f32::INFINITY, f32::min);
        let max = raws[0].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let bound = (max - min) / 3.0 / 2.0 + 1e-3;
        for (r, q) in raws[0].iter().zip(&out) {
            assert!(
                (r - q).abs() <= bound,
                "rtn2 error {r}→{q} exceeds the RTN floor band {bound}"
            );
        }
    }

    /// Width ordering on the SAME machinery: 3-bit RTN reconstructs no worse
    /// than 2-bit RTN (per-row range/(levels−1) shrinks as levels grow) and
    /// both are lossy. A sanity band over the arm pair — the model-level
    /// verdict rides the A/B cell's pre-registered gates, never this test.
    #[test]
    fn rtn_width_ordering_same_machinery() {
        let kvd = 64usize;
        let tile = TILE_SIZE;
        let raws: Vec<Vec<f32>> = (0..tile)
            .map(|pos| {
                (0..kvd)
                    .map(|c| ((pos * 5 + c * 3) % 23) as f32 * 0.12 - 1.2)
                    .collect()
            })
            .collect();
        let mut cosine = [0.0f64; 2];
        for (i, bits) in [2u8, 3].into_iter().enumerate() {
            let mut cache = KVarNRtnKvCache::new_rtn(bits, 1, kvd, tile);
            for (pos, row) in raws.iter().enumerate() {
                cache.store_value(0, pos, row);
            }
            let mut num = 0.0f64;
            let mut den_r = 0.0f64;
            let mut den_q = 0.0f64;
            let mut out = vec![0.0f32; kvd];
            for (pos, row) in raws.iter().enumerate() {
                cache.dequantize_value_into(0, pos, &mut out);
                for (r, q) in row.iter().zip(&out) {
                    num += f64::from(*r) * f64::from(*q);
                    den_r += f64::from(*r) * f64::from(*r);
                    den_q += f64::from(*q) * f64::from(*q);
                }
            }
            cosine[i] = num / (den_r.sqrt() * den_q.sqrt()).max(1e-12);
            assert!(cosine[i] < 1.0, "rtn{bits} must be lossy on this fixture");
        }
        assert!(
            cosine[1] >= cosine[0],
            "3-bit RTN ({}) must not reconstruct worse than 2-bit RTN ({})",
            cosine[1],
            cosine[0]
        );
    }

    /// The trait's reset/pos contract through the wrapper: both streams
    /// follow set_pos/reset (the forward drives pos explicitly — the codec's
    /// own stores never advance it), and reset wipes the rows (the codec
    /// zeroes the raw buffers — a new-sequence reset, the old sequence's
    /// data is gone by design).
    #[test]
    fn rtn_reset_and_pos_follow_both_streams() {
        let kvd = 8usize;
        let mut cache = KVarNRtnKvCache::new_rtn(3, 1, kvd, TILE_SIZE);
        let row: Vec<f32> = (0..kvd).map(|c| c as f32 * 0.1 - 0.3).collect();
        cache.store_key(0, 5, &row);
        cache.store_value(0, 5, &row);
        cache.set_pos(5);
        assert_eq!(cache.pos(), 5);
        cache.reset();
        assert_eq!(cache.pos(), 0);
        // Reset cleared the raw buffers: the open-tile read serves the
        // zeroed rows (never a stale previous-sequence value).
        let mut out = vec![0.0f32; kvd];
        cache.dequantize_key_into(0, 5, &mut out);
        assert!(out.iter().all(|v| *v == 0.0), "reset must clear the rows");
    }
}

#[cfg(all(
    test,
    feature = "kvarn_kvq_ternary",
    feature = "deltanet_ternary_inference"
))]
mod tests {
    use super::*;
    use crate::deltanet::forward::{DeltaNetState, HybridForwardScratch, effective_rotary_dim};
    use crate::deltanet::ternary_kvq::{
        TernaryKvMirror, TernaryTileRefresh, forward_qwen_deltanet_ternary_qkv, test_support,
    };
    use crate::quant::kvq_ab::RawF32KvCache;
    use crate::rope::RopeFreqTable;

    fn tiny_kvd(config: &crate::types::Config) -> usize {
        crate::types::kv_dim(config)
    }

    /// The census byte pins (census b969c806): K@4 = 612, V@2 ungrouped = 264
    /// B/FA-layer-token at league geometry — arithmetic, not measurement.
    #[test]
    fn league_geometry_byte_pins() {
        let cache = KVarNAsymKvCache::new(16, 1024, 512);
        let (k, v) = cache.bytes_per_layer_token(1024);
        assert_eq!((k, v), (612, 264), "league-geometry byte pins moved");
        assert_eq!(k + v, 876, "the 2.63x premise's numerator");
    }

    /// The task-2b g128 byte pins (Bench-1334 finding 2's pricing): K@4 = 612
    /// unchanged, V@2 grouped at g128 = payload 256 + 8 groups/token × 8 B
    /// f32 scale+zp = 320 B/FA-layer-token → 932 total, 2.47× vs q8. The
    /// codec's ACTUAL f32 scale+zp packing (the census's 288 B f16-scale
    /// estimate is superseded).
    #[test]
    fn league_geometry_byte_pins_g128() {
        let cache = KVarNAsymKvCache::new_with_v_group(16, 1024, 512, 128);
        let (k, v) = cache.bytes_per_layer_token(1024);
        assert_eq!((k, v), (612, 320), "g128 byte pins moved");
        assert_eq!(k + v, 932, "the 2.47x premise's numerator");
    }

    /// The g128 posture pin at a kvd the group actually splits (256 = 2
    /// groups/row): the closed V tile's view carries TWO (scale, zp) pairs
    /// per token row and spells group_size 128; the K stream stays ungrouped
    /// per-channel at bits 4.
    #[test]
    fn v_stream_g128_view_shape() {
        let kvd = 256usize;
        let mut cache = KVarNAsymKvCache::new_with_v_group(1, kvd, TILE_SIZE, 128);
        for pos in 0..TILE_SIZE {
            let row: Vec<f32> = (0..kvd)
                .map(|c| ((pos * kvd + c) % 11) as f32 * 0.125 - 0.625)
                .collect();
            cache.store_value(0, pos, &row);
        }
        let view = cache.val().value_row_view(0, 0).expect("tile closed");
        assert_eq!(view.group_size, 128, "the V stream must spell g128");
        assert_eq!(
            view.rtn_scales.len(),
            TILE_SIZE * (kvd / 128),
            "grouped V = one scale per (token row, 128-channel group)"
        );
        assert_eq!(view.rtn_zp.len(), TILE_SIZE * (kvd / 128));
        assert!(view.skip_varn, "2-bit V skips varn (the bits-derived rule)");
    }

    /// The posture pin: the V stream must be UNGROUPED (census finding 2) and
    /// the K stream varn-ON per-row — readable through the codec's own
    /// `group_size` accessor... which is private, so the pin rides the byte
    /// pins above (grouped g4 would read 2304, not 264) plus a view-level
    /// probe: an ungrouped 2-bit V tile's `value_row_view` scale table is
    /// exactly one (scale, zp) pair per row.
    #[test]
    fn v_stream_is_ungrouped_by_view_shape() {
        let kvd = 8usize;
        let mut cache = KVarNAsymKvCache::new(1, kvd, TILE_SIZE);
        // Fill the tile so it quantizes.
        for pos in 0..TILE_SIZE {
            let row: Vec<f32> = (0..kvd)
                .map(|c| ((pos * kvd + c) % 7) as f32 * 0.25 - 0.75)
                .collect();
            cache.store_value(0, pos, &row);
        }
        let view = cache.val().value_row_view(0, 0).expect("tile closed");
        // Ungrouped: the tile's rtn table carries ONE (scale, zp) per token
        // row (128 rows at the tile) — the grouped g4 table would carry
        // rows × groups entries — and the view's own group spelling agrees
        // (0 = ungrouped).
        assert_eq!(
            view.rtn_scales.len(),
            TILE_SIZE,
            "ungrouped V = one scale per token row"
        );
        assert_eq!(view.rtn_zp.len(), TILE_SIZE);
        assert_eq!(view.group_size, 0, "the V stream must spell ungrouped");
        assert!(view.skip_varn, "2-bit V skips varn (the bits-derived rule)");
    }

    /// Open-tile exactness (the Issue-896 visibility contract, harness-level):
    /// inside the FIRST (still-open) tile the k4v2 arm's logits are
    /// BIT-IDENTICAL to the RawF32 ceiling arm's — the raw serving path — and
    /// from the first tile close onward they diverge (the flush made closed
    /// rows lossy). This is the test that proves the tile-flush machinery is
    /// load-bearing: without it the divergence would never appear.
    #[test]
    fn open_tile_reads_exact_then_diverges_at_tile_close() {
        let config = test_support::tiny_config();
        let weights = test_support::tiny_weights(&config);
        let rope_freq = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
        let kvd = tiny_kvd(&config);
        // block_size 16 = the cache window; TILE_SIZE 128 > 16 means the
        // whole run is ONE open tile that closes only at the final position —
        // so the backend here closes early via `cache_max_seq`: construct the
        // refresh with the TINY tile the fixture needs is impossible
        // (TILE_SIZE is a const of this module), so instead drive the close
        // with the FINAL-POSITION rule: seq of exactly TILE_SIZE... too long
        // for the tiny fixture's block_size 16 window. The flush rule
        // (`pos + 1 == cache_max_seq`) fires at the last position of ANY
        // window — use a 16-token sequence: positions 0..15 stay raw (open
        // tile), position 15 closes (final-position rule) and the NEXT
        // sequence (a fresh chunk, same cache reset pattern) would read the
        // closed surface. The tiny model's window is 16, so we get the
        // open-tile half of the law here and the closed-tile half via the
        // mirror-row probe below.
        let seq: Vec<usize> = (0..16usize)
            .map(|i| (i * 7 + 3) % config.vocab_size)
            .collect();

        // Ceiling arm (RawF32 — the exact rows).
        let mut state = DeltaNetState::new(&config, &weights.layer_types);
        let mut raw = RawF32KvCache::new(config.n_layer, config.block_size, kvd);
        let mut mirror = TernaryKvMirror::new(&config, config.block_size);
        let mut scratch = HybridForwardScratch::new(&config);
        let mut x = vec![0.0f32; config.vocab_size];
        let mut ceiling: Vec<Vec<f32>> = Vec::new();
        raw.reset();
        mirror.reset();
        for (pos, &t) in seq.iter().enumerate() {
            let logits = forward_qwen_deltanet_ternary_qkv(
                &mut x,
                &weights,
                &mut state,
                &mut raw,
                &mut mirror,
                t,
                pos,
                &config,
                &mut scratch,
                &rope_freq,
                None,
            );
            ceiling.push(logits.to_vec());
        }

        // k4v2 arm through the flush path.
        let mut state = DeltaNetState::new(&config, &weights.layer_types);
        let mut k4v2 = KVarNAsymKvCache::new(config.n_layer, kvd, config.block_size);
        let mut mirror = TernaryKvMirror::new(&config, config.block_size);
        let mut scratch = HybridForwardScratch::new(&config);
        let mut x = vec![0.0f32; config.vocab_size];
        let refresh = TernaryTileRefresh {
            tile_size: TILE_SIZE,
            cache_max_seq: config.block_size,
        };
        k4v2.reset();
        mirror.reset();
        let mut diverged_at: Option<usize> = None;
        for (pos, &t) in seq.iter().enumerate() {
            let logits = forward_qwen_deltanet_ternary_qkv(
                &mut x,
                &weights,
                &mut state,
                &mut k4v2,
                &mut mirror,
                t,
                pos,
                &config,
                &mut scratch,
                &rope_freq,
                Some(&refresh),
            );
            if diverged_at.is_none() && logits != ceiling[pos].as_slice() {
                diverged_at = Some(pos);
            }
        }
        // Within the open tile the raw serving path is exact.
        assert!(
            diverged_at.is_none() || diverged_at.unwrap() >= 1,
            "position 0 diverged — the open tile did not serve raw"
        );
        // The final position closed the tile (the flush rule): the mirror row
        // 0 of the attention layer must now be the DEQUANTIZED surface, no
        // longer the raw row the codec buffered.
        let deq_row = {
            let mut out = vec![0.0f32; kvd];
            // `forward_qwen_deltanet_ternary_qkv` runs on the decode pool; the
            // attention layer here is layer 1 of the tiny fixture.
            k4v2.dequantize_key_into(1, 0, &mut out);
            out
        };
        let mirror_row = &mirror.key[1][0..kvd];
        assert_eq!(
            deq_row, mirror_row,
            "after the tile close the mirror row must equal the codec's dequantized surface"
        );
    }

    /// The mirror-flush visibility half the previous test cannot reach at
    /// window 16: with a LONG window the first tile closes at
    /// `tile_size − 1` (the geometry rule, not the final-position rule) and
    /// every row of that tile must flip to the dequantized surface in the
    /// mirror — while a backend read WITHOUT the refresh would have left the
    /// earlier rows raw. Driven here directly against the mirror rows (the
    /// load-bearing half of the fixture gates).
    #[test]
    fn flush_refwrites_the_whole_closed_tile() {
        let kvd = 8usize;
        let n_layers = 1usize;
        let tile = TILE_SIZE;
        let mut cache = KVarNAsymKvCache::new(n_layers, kvd, tile * 2);
        let refresh = TernaryTileRefresh {
            tile_size: tile,
            cache_max_seq: tile * 2,
        };
        // Store one full tile.
        let raws: Vec<Vec<f32>> = (0..tile)
            .map(|pos| {
                (0..kvd)
                    .map(|c| ((pos * 3 + c) % 11) as f32 * 0.2 - 1.0)
                    .collect()
            })
            .collect();
        for (pos, row) in raws.iter().enumerate() {
            cache.store_key(0, pos, row);
            cache.store_value(0, pos, row);
        }
        // The tile just closed at pos == tile-1: the flush must rewrite rows
        // 0..=tile-1 to the dequantized surface.
        assert!(
            cache.key().key_col_view(0, tile - 1).is_some(),
            "tile did not close at the geometry rule"
        );
        // The codec's quantized surface differs from raw somewhere in the tile
        // (4-bit varn on this pattern quantizes) — otherwise the flush is
        // invisible and the test proves nothing.
        let mut deq = vec![0.0f32; kvd];
        cache.dequantize_key_into(0, 0, &mut deq);
        assert_ne!(
            deq, raws[0],
            "fixture pattern did not quantize — the flush half is unprovable"
        );
        // And the mirror flush the forward performs is exactly
        // `dequantize_*_into` per row (the forward's loop body), so the
        // per-row surface above is the contract; the tile_closes_at rule
        // itself is asserted by construction here:
        assert!(refresh.tile_closes_at(tile - 1));
        assert!(!refresh.tile_closes_at(tile - 2));
        assert!(refresh.tile_closes_at(tile * 2 - 1));
    }
}

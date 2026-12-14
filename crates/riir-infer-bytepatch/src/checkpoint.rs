//! Minimal zero-dependency checkpoint format (replaces upstream's
//! `save_pretrained`/`from_pretrained`).
//!
//! ```text
//! magic  "POMNI1"          6 bytes
//! kind   u32               1 = omni, 2 = pixel LM
//! config u64 x N           omni config fields (kind 1) / pixel fields (kind 2)
//!                          pixel: h heads layers ffn max_pos [model_kind v stem]
//!                          - the bracketed triple rides every NEW pixel
//!                          checkpoint; the loader dual-parses (8-field new
//!                          vs 5-field legacy) by full-length + param-total
//!                          validation, so pre-triple Rgb artifacts stay
//!                          readable and a Token/stem checkpoint reloads as
//!                          its own shape
//! eps    f32 bits
//! u64 dec_len + f32 LE x dec_len
//! u64 om_len  + f32 LE x om_len   (omni only)
//! ```

use crate::layout::{Kind, Layout};
use crate::omni::model::PixelModel;
use crate::omni::{Omni, OmniConfig, OmniLayout, init_omni};
use crate::rng::Rng;

pub const MAGIC: &[u8; 6] = b"POMNI1";
const KIND_OMNI: u32 = 1;
const KIND_PIXEL: u32 = 2;

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
    put_u64(out, v.len() as u64);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn u64(&mut self) -> Result<u64, String> {
        if self.pos + 8 > self.data.len() {
            return Err("truncated checkpoint".into());
        }
        let v = u64::from_le_bytes(self.data[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }
    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u64()? as usize;
        if self.pos + n * 4 > self.data.len() {
            return Err("truncated checkpoint".into());
        }
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let b: [u8; 4] = self.data[self.pos + i * 4..self.pos + i * 4 + 4]
                .try_into()
                .unwrap();
            v.push(f32::from_le_bytes(b));
        }
        self.pos += n * 4;
        Ok(v)
    }
}

/// Serialize an Omni model.
pub fn save_omni(model: &Omni) -> Vec<u8> {
    let c = &model.cfg;
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    put_u64(&mut out, KIND_OMNI as u64);
    for v in [
        c.hidden_size as u64,
        c.num_hidden_layers as u64,
        c.num_attention_heads as u64,
        c.intermediate_size as u64,
        c.max_position_embeddings as u64,
        c.num_encoder_layers as u64,
        c.max_source_patches as u64,
        c.image_size as u64,
        c.patch_size as u64,
        c.max_frames as u64,
        c.sample_rate as u64,
        c.text_patch_pixels as u64,
    ] {
        put_u64(&mut out, v);
    }
    put_u64(&mut out, (c.layer_norm_eps.to_bits()) as u64);
    put_f32s(&mut out, &model.dec_p);
    put_f32s(&mut out, &model.om);
    out
}

/// Restore an Omni model (config + params; no RNG state).
pub fn load_omni(data: &[u8]) -> Result<Omni, String> {
    if data.len() < 6 || &data[..6] != MAGIC {
        return Err("not a pixel-omni checkpoint".into());
    }
    let mut r = Reader { data, pos: 6 };
    let kind = r.u64()? as u32;
    if kind != KIND_OMNI {
        return Err("expected an omni checkpoint".into());
    }
    let mut cfg = [0u64; 12];
    for v in &mut cfg {
        *v = r.u64()?;
    }
    let eps = f32::from_bits(r.u64()? as u32);
    let config = OmniConfig {
        hidden_size: cfg[0] as usize,
        num_hidden_layers: cfg[1] as usize,
        num_attention_heads: cfg[2] as usize,
        intermediate_size: cfg[3] as usize,
        max_position_embeddings: cfg[4] as usize,
        num_encoder_layers: cfg[5] as usize,
        max_source_patches: cfg[6] as usize,
        image_size: cfg[7] as usize,
        patch_size: cfg[8] as usize,
        max_frames: cfg[9] as usize,
        sample_rate: cfg[10] as u32,
        text_patch_pixels: cfg[11] as usize,
        layer_norm_eps: eps,
    };
    config.validate()?;
    let dec_p = r.f32s()?;
    let om = r.f32s()?;
    let layout = OmniLayout::new(config.clone());
    if dec_p.len() != layout.dec.total || om.len() != layout.offs.total {
        return Err("checkpoint parameter sizes do not match the config".into());
    }
    Ok(Omni {
        cfg: config,
        layout,
        dec_p,
        om,
    })
}

/// Serialize a pixel LM (used by `from_pixel` warm starts and the pixel
/// checkpoints of the tests).
pub fn save_pixel(model: &PixelModel) -> Vec<u8> {
    let l = &model.layout;
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    put_u64(&mut out, KIND_PIXEL as u64);
    for v in [
        l.h as u64,
        l.heads as u64,
        l.layers as u64,
        l.ffn as u64,
        l.max_pos() as u64,
        model_kind_u64(l.kind),
        l.v as u64,
        l.stem as u64,
    ] {
        put_u64(&mut out, v);
    }
    put_f32s(&mut out, &model.params);
    out
}

fn model_kind_u64(kind: Kind) -> u64 {
    match kind {
        Kind::Rgb => 0,
        Kind::Token => 1,
    }
}

fn model_kind_from_u64(v: u64) -> Result<Kind, String> {
    match v {
        0 => Ok(Kind::Rgb),
        1 => Ok(Kind::Token),
        other => Err(format!("unknown pixel model kind {other}")),
    }
}

/// Rebuild the layout from parsed fields and check the param count.
#[allow(clippy::too_many_arguments)] // checkpoint header: every field is load-bearing
fn pixel_layout_from_fields(
    h: usize,
    heads: usize,
    layers: usize,
    ffn: usize,
    max_pos: usize,
    kind: Kind,
    v: usize,
    stem: bool,
    n_params: usize,
) -> Result<Layout, String> {
    let layout = Layout::full(kind, v, ffn, max_pos, layers, heads, h, stem);
    if n_params != layout.total {
        return Err(format!(
            "checkpoint parameter sizes do not match the config (params {n_params}, config wants {})",
            layout.total
        ));
    }
    Ok(layout)
}

/// Restore a pixel LM.
///
/// The pixel header comes in two widths - new checkpoints carry
/// (model_kind, v, stem) after the five shape fields; legacy ones stop at
/// max_pos and are Rgb/0/unstemmed by construction. The file itself says
/// which: the param block is length-prefixed, so exactly one width can
/// produce a header whose param count matches the rebuilt layout's total.
/// Both parses are deterministic; a file that validates under neither (or
/// ambiguously under both) refuses loud, never guesses.
pub fn load_pixel(data: &[u8]) -> Result<PixelModel, String> {
    if data.len() < 6 || &data[..6] != MAGIC {
        return Err("not a pixel-omni checkpoint".into());
    }
    let mut r = Reader { data, pos: 6 };
    let kind = r.u64()? as u32;
    if kind != KIND_PIXEL {
        return Err("expected a pixel checkpoint".into());
    }
    let base = r.pos;
    let mut outcomes: Vec<Result<PixelModel, String>> = Vec::with_capacity(2);
    for width in [5usize, 8] {
        let header_end = base + width * 8;
        if data.len() < header_end + 8 {
            continue;
        }
        let n_params = u64::from_le_bytes(data[header_end..header_end + 8].try_into().unwrap()) as usize;
        if data.len() != header_end + 8 + n_params * 4 {
            continue;
        }
        let mut hr = Reader { data, pos: base };
        let h = hr.u64()? as usize;
        let heads = hr.u64()? as usize;
        let layers = hr.u64()? as usize;
        let ffn = hr.u64()? as usize;
        let p = hr.u64()? as usize;
        let layout = if width == 8 {
            let model_kind = model_kind_from_u64(hr.u64()?)?;
            let v = hr.u64()? as usize;
            let stem = hr.u64()? != 0;
            pixel_layout_from_fields(h, heads, layers, ffn, p, model_kind, v, stem, n_params)
        } else {
            pixel_layout_from_fields(h, heads, layers, ffn, p, Kind::Rgb, 0, false, n_params)
        };
        if let Err(e) = layout {
            outcomes.push(Err(e));
            continue;
        }
        let layout = layout.unwrap();
        let mut pr = Reader { data, pos: header_end };
        let params = pr.f32s()?;
        outcomes.push(Ok(PixelModel { layout, params }));
    }
    match outcomes.as_slice() {
        [Ok(model)] => Ok(model.clone()),
        [] => Err("pixel checkpoint does not parse under either header width (params/config mismatch)".into()),
        _ => Err("pixel checkpoint parses ambiguously under both header widths".into()),
    }
}

/// Warm start (upstream `from_pixel`): copy a trained pixel decoder into a
/// fresh Omni; the encoder starts from a fresh init.
pub fn from_pixel(pixel: &PixelModel, cfg: OmniConfig, rng: &mut Rng) -> Result<Omni, String> {
    let layout = OmniLayout::new(cfg.clone());
    if pixel.params.len() != layout.dec.total || pixel.layout.h != layout.h {
        return Err("pixel checkpoint does not match the Omni config".into());
    }
    let om = init_omni(&layout, rng);
    Ok(Omni {
        cfg,
        layout,
        dec_p: pixel.params.clone(),
        om,
    })
}

/// Write to `<output>/model.pomni` and return the path.
pub fn save_to_dir(model: &Omni, dir: &std::path::Path) -> Result<std::path::PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let path = dir.join("model.pomni");
    std::fs::write(&path, save_omni(model)).map_err(|e| e.to_string())?;
    Ok(path)
}

pub fn load_from_dir(dir: &std::path::Path) -> Result<Omni, String> {
    let path = dir.join("model.pomni");
    let data = std::fs::read(&path).map_err(|_| format!("no checkpoint at {}", path.display()))?;
    load_omni(&data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omni_roundtrip() {
        let cfg = OmniConfig {
            hidden_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            intermediate_size: 64,
            num_encoder_layers: 1,
            max_source_patches: 32,
            max_position_embeddings: 8,
            image_size: 16,
            patch_size: 8,
            max_frames: 2,
            text_patch_pixels: 1,
            ..Default::default()
        };
        let mut rng = Rng::new(7);
        let model = Omni::new(cfg, &mut rng);
        let bytes = save_omni(&model);
        let restored = load_omni(&bytes).unwrap();
        assert_eq!(model.dec_p, restored.dec_p);
        assert_eq!(model.om, restored.om);
    }

    #[test]
    fn pixel_roundtrip() {
        let mut rng = Rng::new(9);
        let layout = Layout::with_layers(Kind::Rgb, 0, 96, 12, 2, 48, false);
        let model = PixelModel::new(layout, &mut rng);
        let bytes = save_pixel(&model);
        let restored = load_pixel(&bytes).unwrap();
        assert_eq!(model.params, restored.params);
        assert_eq!(model.layout.total, restored.layout.total);
    }

    /// Token-kind checkpoints reload as Token (riir-ai 1330 T5a: the Byte
    /// surface IS token-kind vocab-256, and the trainer flushes Byte-mode
    /// POMNI1 weights through save_pixel - the intake must accept them).
    #[test]
    fn pixel_roundtrip_token_byte() {
        let mut rng = Rng::new(11);
        let layout = Layout::with_layers(Kind::Token, 256, 96, 12, 2, 48, false);
        let total = layout.total;
        let model = PixelModel::new(layout, &mut rng);
        let bytes = save_pixel(&model);
        let restored = load_pixel(&bytes).unwrap();
        assert_eq!(model.params, restored.params);
        // the shape survives: a Token layout, not the legacy Rgb/0 guess
        assert_eq!(restored.layout.total, total);
        assert_eq!(restored.layout.total, model.layout.total);
    }

    /// An Rgb+stem (dw4) checkpoint reloads with the stem flag intact - the
    /// stem taps change the param total, so a stem-less reload refuses.
    #[test]
    fn pixel_roundtrip_rgb_stem() {
        let mut rng = Rng::new(12);
        let plain = Layout::with_layers(Kind::Rgb, 0, 96, 12, 2, 48, false);
        let stemmed = Layout::with_layers(Kind::Rgb, 0, 96, 12, 2, 48, true);
        assert_ne!(plain.total, stemmed.total, "stem taps must change the total");
        let stemmed_total = stemmed.total;
        let model = PixelModel::new(stemmed, &mut rng);
        let bytes = save_pixel(&model);
        let restored = load_pixel(&bytes).unwrap();
        assert_eq!(model.params, restored.params);
        assert_eq!(restored.layout.total, stemmed_total);
    }

    /// A byte-for-byte LEGACY pixel checkpoint (five config fields, Rgb/0/
    /// unstemmed) still loads - the dual-parse reads the old width.
    #[test]
    fn pixel_legacy_five_field_still_loads() {
        let mut rng = Rng::new(13);
        let layout = Layout::with_layers(Kind::Rgb, 0, 96, 12, 2, 48, false);
        let model = PixelModel::new(layout, &mut rng);
        // assemble the legacy shape by hand: MAGIC | KIND_PIXEL | 5 u64s |
        // len-prefixed params
        let l = &model.layout;
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        put_u64(&mut out, KIND_PIXEL as u64);
        for v in [l.h as u64, l.heads as u64, l.layers as u64, l.ffn as u64, l.max_pos() as u64] {
            put_u64(&mut out, v);
        }
        put_f32s(&mut out, &model.params);
        let restored = load_pixel(&out).unwrap();
        assert_eq!(restored.params, model.params);
        // a TRUNCATED config (4 fields) must refuse, not misparse
        let mut bad = Vec::new();
        bad.extend_from_slice(MAGIC);
        put_u64(&mut bad, KIND_PIXEL as u64);
        for v in [l.h as u64, l.heads as u64, l.layers as u64, l.ffn as u64] {
            put_u64(&mut bad, v);
        }
        put_f32s(&mut bad, &model.params);
        assert!(load_pixel(&bad).is_err(), "a 4-field header must refuse");
    }
}

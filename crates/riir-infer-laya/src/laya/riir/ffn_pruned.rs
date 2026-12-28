//! The FFN-pruned Q8 artifact (`LAYA_WEIGHTS_VARIANT=q8p`, riir-train
//! Issue 782 T3): the layerwise refit's masked GLU units are REMOVED from
//! the tensors rather than stored as zeros, and the narrower model rides
//! the ordinary Q8_0 container.
//!
//! Dropping a unit is exact, not an approximation: a masked unit has zero
//! `Wi` rows (input half AND gate half) and a zero `Wo` column, so it
//! contributes nothing to `act @ Wo`. The mask is unit-structured, so each
//! layer stays dense at its own smaller FFN width: no index storage, no
//! sparse kernels. Widths differ per layer because tolerance does
//! (riir-train Bench 783).
//!
//! The checkpoint's pinned config still names the full width, so the
//! encoder takes the widths from the artifact's own shapes
//! ([`ffn_widths_of`]). That is allowed for this posture only
//! ([`super::encoder::Encoder::from_pruned_map`]); everywhere else a width
//! that disagrees with the config is refused.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::super::{LayaError, Result};
use super::q8_artifact::{Q8ConvertReport, convert_map};
use super::weights::{self, WeightData, Weights};

const ARTIFACT_NAME: &str = "model.q8p.safetensors";

/// A refit belongs to the checkpoint it started from. Survivors move by
/// 0.13-0.27 relative in a real refit; weights of an unrelated checkpoint
/// sit near sqrt(2). The bound separates the two.
const MAX_SURVIVOR_DRIFT: f64 = 0.7;

#[must_use]
pub fn artifact_path(dir: &Path) -> PathBuf {
    dir.join("derived").join(ARTIFACT_NAME)
}

#[must_use]
pub fn sidecar_path(dir: &Path) -> PathBuf {
    dir.join("derived").join(format!("{ARTIFACT_NAME}.blake3"))
}

fn wi_name(layer: usize) -> String {
    format!("encoder.layers.{layer}.mlp.Wi.weight")
}

fn wo_name(layer: usize) -> String {
    format!("encoder.layers.{layer}.mlp.Wo.weight")
}

fn refuse(detail: String) -> LayaError {
    LayaError::Pin {
        checkpoint: "ffn-prune",
        file: ARTIFACT_NAME.to_string(),
        detail,
    }
}

/// Each layer's FFN width, read from the `Wi` `[2I, d]` and `Wo` `[d, I]`
/// shapes.
pub fn ffn_widths_of(
    map: &HashMap<String, Weights>,
    layers: usize,
    hidden: usize,
) -> Result<Vec<usize>> {
    (0..layers)
        .map(|layer| {
            let shape = |name: String| {
                map.get(&name)
                    .map(|w| w.shape.as_slice())
                    .ok_or_else(|| refuse(format!("{name} missing")))
            };
            let (wi, wo) = (shape(wi_name(layer))?, shape(wo_name(layer))?);
            match (wi, wo) {
                (&[rows, wi_d], &[wo_d, units])
                    if wi_d == hidden && wo_d == hidden && units > 0 && rows == 2 * units =>
                {
                    Ok(units)
                }
                _ => Err(refuse(format!(
                    "layer {layer}: Wi {wi:?} / Wo {wo:?} is not a GLU over hidden {hidden}"
                ))),
            }
        })
        .collect()
}

/// Drop the masked units of one refitted layer: `wi` is `[2I, d]`, `wo` is
/// `[d, I]`, both dense with masked units zeroed. Survivors keep ascending
/// order. A unit that is zero in only some of its three slices is a
/// damaged refit and is refused.
pub fn narrow_layer(
    wi: &[f32],
    wo: &[f32],
    hidden: usize,
    units: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<usize>)> {
    if wi.len() != 2 * units * hidden || wo.len() != units * hidden {
        return Err(refuse(format!(
            "refit extents {} / {} do not match {units} units over hidden {hidden}",
            wi.len(),
            wo.len()
        )));
    }
    if wi.iter().chain(wo).any(|v| !v.is_finite()) {
        return Err(refuse("the refit holds a non-finite weight".into()));
    }
    let row_is_zero = |row: usize| {
        wi[row * hidden..(row + 1) * hidden]
            .iter()
            .all(|&v| v == 0.0)
    };
    let mut kept = Vec::with_capacity(units);
    for unit in 0..units {
        let zero = [
            row_is_zero(unit),
            row_is_zero(units + unit),
            wo.iter().skip(unit).step_by(units).all(|&v| v == 0.0),
        ];
        match zero {
            [true, true, true] => {}
            [false, false, false] => kept.push(unit),
            _ => {
                return Err(refuse(format!(
                    "unit {unit} is only partly masked (input, gate, output zero = {zero:?})"
                )));
            }
        }
    }
    let mut narrow_wi = Vec::with_capacity(2 * kept.len() * hidden);
    for half in [0, units] {
        for &unit in &kept {
            narrow_wi.extend_from_slice(&wi[(half + unit) * hidden..(half + unit + 1) * hidden]);
        }
    }
    let mut narrow_wo = Vec::with_capacity(hidden * kept.len());
    for row in wo.chunks_exact(units) {
        narrow_wo.extend(kept.iter().map(|&unit| row[unit]));
    }
    Ok((narrow_wi, narrow_wo, kept))
}

/// `(mask digest, pairs digest)` a refit layer file carries, with its own
/// layer index checked against the file it was read from.
fn refit_identity(bytes: &[u8], layer: usize) -> Result<(String, String)> {
    let (_, header) = weights::container_header(bytes, "ffn-prune", "refit layer")?;
    let meta = &header["__metadata__"];
    let field = |name: &str| {
        meta[name]
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| refuse(format!("refit layer {layer}: no {name} in the metadata")))
    };
    if field("format")? != "i782-laya-refit-layer" || field("layer")? != layer.to_string() {
        return Err(refuse(format!(
            "refit layer {layer}: the file is not a refit of that layer ({meta})"
        )));
    }
    Ok((field("mask_blake3_8")?, field("pairs_blake3_8")?))
}

fn relative_drift(
    refit_wi: &[f32],
    master_wi: &[f32],
    kept: &[usize],
    units: usize,
    hidden: usize,
) -> f64 {
    let (mut moved, mut base) = (0.0f64, 0.0f64);
    for half in [0, units] {
        for &unit in kept {
            let span = (half + unit) * hidden..(half + unit + 1) * hidden;
            for (&new, &old) in refit_wi[span.clone()].iter().zip(&master_wi[span]) {
                moved += f64::from(new - old).powi(2);
                base += f64::from(old).powi(2);
            }
        }
    }
    (moved / base.max(f64::MIN_POSITIVE)).sqrt()
}

/// What a prune + convert did.
#[derive(Debug, serde::Serialize)]
pub struct FfnPruneReport {
    pub full_width: usize,
    pub widths: Vec<usize>,
    pub mask_blake3_8: String,
    pub pairs_blake3_8: String,
    pub max_survivor_drift: f64,
    pub convert: Q8ConvertReport,
}

/// `laya-prune8 <checkpoint-dir> <refit-dir>`: splice the refitted FFN
/// tensors (`layer_<i>.safetensors`, one per encoder layer, all from one
/// mask and one pairs corpus) into the F16 master, drop the masked units,
/// and write the Q8 artifact + BLAKE3 sidecar.
pub fn convert_checkpoint(dir: &Path, refit_dir: &Path) -> Result<FfnPruneReport> {
    let mut map = weights::load(&dir.join("model.safetensors"), "ffn-prune")?;
    let layers = (0..).take_while(|&l| map.contains_key(&wi_name(l))).count();
    let hidden = map
        .get("encoder.final_norm.weight")
        .map(Weights::numel)
        .ok_or_else(|| refuse("the master has no final norm".into()))?;
    let full_width = match ffn_widths_of(&map, layers, hidden)?.as_slice() {
        [first, rest @ ..] if rest.iter().all(|w| w == first) => *first,
        widths => {
            return Err(refuse(format!(
                "the master's FFN widths are not uniform: {widths:?}"
            )));
        }
    };

    let mut identity: Option<(String, String)> = None;
    let mut max_survivor_drift = 0.0f64;
    for layer in 0..layers {
        let path = refit_dir.join(format!("layer_{layer}.safetensors"));
        let bytes = std::fs::read(&path)
            .map_err(|e| LayaError::Runtime(format!("read {}: {e}", path.display())))?;
        let this = refit_identity(&bytes, layer)?;
        if *identity.get_or_insert_with(|| this.clone()) != this {
            return Err(refuse(format!(
                "refit layer {layer} comes from a different mask or corpus"
            )));
        }
        let mut refit = weights::from_bytes(&bytes, "ffn-prune")?;
        let mut take = |name: &str| {
            refit
                .remove(name)
                .map(Weights::into_f32)
                .ok_or_else(|| refuse(format!("refit layer {layer}: {name} missing")))
        };
        let (wi, wo) = (take("mlp.Wi.weight")?, take("mlp.Wo.weight")?);
        let (narrow_wi, narrow_wo, kept) = narrow_layer(&wi, &wo, hidden, full_width)?;
        let drift = relative_drift(
            &wi,
            map[&wi_name(layer)].wide_f32(),
            &kept,
            full_width,
            hidden,
        );
        if drift > MAX_SURVIVOR_DRIFT {
            return Err(refuse(format!(
                "refit layer {layer}: survivors moved {drift:.3} relative to this master \
                 (limit {MAX_SURVIVOR_DRIFT}) - it was refitted from another checkpoint"
            )));
        }
        max_survivor_drift = max_survivor_drift.max(drift);
        for (name, shape, data) in [
            (wi_name(layer), vec![2 * kept.len(), hidden], narrow_wi),
            (wo_name(layer), vec![hidden, kept.len()], narrow_wo),
        ] {
            map.insert(
                name,
                Weights {
                    shape,
                    data: WeightData::F32(data),
                },
            );
        }
    }
    let widths = ffn_widths_of(&map, layers, hidden)?;
    let (mask_blake3_8, pairs_blake3_8) = identity.ok_or_else(|| refuse("no layers".into()))?;
    Ok(FfnPruneReport {
        full_width,
        widths,
        mask_blake3_8,
        pairs_blake3_8,
        max_survivor_drift,
        convert: convert_map(map, dir, ARTIFACT_NAME)?,
    })
}

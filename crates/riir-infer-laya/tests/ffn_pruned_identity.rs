//! The FFN-pruned lane's gates (riir-train Issue 782 T3): removing masked
//! units is exact, and the converter refuses a refit that does not belong
//! to the checkpoint it is given.
#![cfg(feature = "laya-riir")]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use riir_infer_laya::laya::config::EncoderConfig;
use riir_infer_laya::laya::riir::backend::{Backend, Cpu};
use riir_infer_laya::laya::riir::blocked_artifact::{ContainerEntry, serialize_container};
use riir_infer_laya::laya::riir::encoder::Encoder;
use riir_infer_laya::laya::riir::ffn_pruned::{
    artifact_path, convert_checkpoint, ffn_widths_of, narrow_layer, sidecar_path,
};
use riir_infer_laya::laya::riir::weights::{self, WeightData, Weights};

const HIDDEN: usize = 64;
const UNITS: usize = 32;
const LAYERS: usize = 2;

type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;

fn fill(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // Odd multiples of 2^-11: never zero, and exact in F16 (the
            // converter carries 1D tensors as F16).
            ((s % 2048) as f32 * 2.0 - 2047.0) / 2048.0
        })
        .collect()
}

fn config(intermediate: usize) -> EncoderConfig {
    EncoderConfig {
        hidden: HIDDEN,
        layers: LAYERS,
        heads: 1,
        intermediate,
        vocab: 97,
        eps: 1e-5,
        global_every: 3,
        local_attention: 8,
        rope_theta_full: 10_000.0,
        rope_theta_slide: 16_000.0,
        sliding: vec![false, true],
        hidden_activation: "gelu".into(),
    }
}

fn checkpoint(seed: u64) -> Tensors {
    let d = HIDDEN;
    let mut shapes = vec![
        (
            "encoder.embeddings.tok_embeddings.weight".to_string(),
            vec![97, d],
        ),
        ("encoder.embeddings.norm.weight".to_string(), vec![d]),
        ("encoder.final_norm.weight".to_string(), vec![d]),
        ("encoder.layers.1.attn_norm.weight".to_string(), vec![d]),
    ];
    for l in 0..LAYERS {
        for (part, shape) in [
            ("attn.Wqkv", vec![3 * d, d]),
            ("attn.Wo", vec![d, d]),
            ("mlp.Wi", vec![2 * UNITS, d]),
            ("mlp.Wo", vec![d, UNITS]),
            ("mlp_norm", vec![d]),
        ] {
            shapes.push((format!("encoder.layers.{l}.{part}.weight"), shape));
        }
    }
    shapes
        .into_iter()
        .enumerate()
        .map(|(i, (name, shape))| {
            let n = shape.iter().product();
            (name, shape, fill(n, seed + 7 * i as u64))
        })
        .collect()
}

fn to_map(tensors: &Tensors) -> HashMap<String, Weights> {
    tensors
        .iter()
        .map(|(name, shape, data)| {
            let w = Weights {
                shape: shape.clone(),
                data: WeightData::F32(data.clone()),
            };
            (name.clone(), w)
        })
        .collect()
}

/// Layer 0 keeps fewer units than layer 1, so the forward has to grow its
/// activation buffer between layers.
const WIDTHS: [usize; LAYERS] = [UNITS / 4, UNITS / 2];

fn masked(layer: usize, unit: usize) -> bool {
    !(unit + layer).is_multiple_of(UNITS / WIDTHS[layer])
}

/// Zero the masked units and move the survivors a little, like a refit.
fn refit_layer(tensors: &Tensors, layer: usize) -> (Vec<f32>, Vec<f32>) {
    let get = |part: &str| {
        let name = format!("encoder.layers.{layer}.mlp.{part}.weight");
        let (_, _, data) = tensors.iter().find(|(n, _, _)| *n == name).expect("tensor");
        data.iter().map(|v| v * 1.1).collect::<Vec<f32>>()
    };
    let (mut wi, mut wo) = (get("Wi"), get("Wo"));
    for (row, values) in wi.as_chunks_mut::<HIDDEN>().0.iter_mut().enumerate() {
        if masked(layer, row % UNITS) {
            values.fill(0.0);
        }
    }
    for row in wo.as_chunks_mut::<UNITS>().0 {
        for (unit, v) in row.iter_mut().enumerate() {
            if masked(layer, unit) {
                *v = 0.0;
            }
        }
    }
    (wi, wo)
}

fn f32_entry(name: &str, shape: Vec<usize>, data: &[f32]) -> ContainerEntry {
    let bytes = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    (name.to_string(), shape, "F32".to_string(), bytes)
}

fn write_refit(
    dir: &Path,
    file_layer: usize,
    meta_layer: usize,
    mask: &str,
    refit: &(Vec<f32>, Vec<f32>),
) {
    let plain = serialize_container(&[
        f32_entry("mlp.Wi.weight", vec![refit.0.len()], &refit.0),
        f32_entry("mlp.Wo.weight", vec![refit.1.len()], &refit.1),
    ]);
    let len = u64::from_le_bytes(plain[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&plain[8..8 + len]).unwrap();
    header["__metadata__"] = serde_json::json!({
        "format": "i782-laya-refit-layer",
        "layer": meta_layer.to_string(),
        "mask_blake3_8": mask,
        "pairs_blake3_8": "pairs",
    });
    let header = serde_json::to_vec(&header).unwrap();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header);
    out.extend_from_slice(&plain[8 + len..]);
    std::fs::write(dir.join(format!("layer_{file_layer}.safetensors")), out).unwrap();
}

struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new(name: &str, master: &Tensors) -> Self {
        let root = std::env::temp_dir().join(format!("laya-ffn-{name}-{}", std::process::id()));
        std::fs::create_dir_all(root.join("refit")).unwrap();
        let entries: Vec<ContainerEntry> = master
            .iter()
            .map(|(name, shape, data)| f32_entry(name, shape.clone(), data))
            .collect();
        std::fs::write(
            root.join("model.safetensors"),
            serialize_container(&entries),
        )
        .unwrap();
        Self { root }
    }

    fn refit(&self) -> PathBuf {
        self.root.join("refit")
    }

    fn convert_error(&self) -> String {
        let err = convert_checkpoint(&self.root, &self.refit()).expect_err("must refuse");
        assert!(
            !artifact_path(&self.root).exists(),
            "a refusal leaves no artifact"
        );
        err.to_string()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.root).ok();
    }
}

fn forward_on(backend: &dyn Backend, map: &mut HashMap<String, Weights>) -> Vec<f32> {
    let ids: Vec<u32> = (0..23).map(|i| (i * 13 + 5) % 97).collect();
    let encoder = Encoder::from_pruned_map(map, config(UNITS), "test").expect("encoder");
    let hidden = encoder.forward(backend, &ids).expect("forward");
    let mut out = vec![0.0; hidden.len()];
    backend.download_into(&hidden, &mut out);
    out
}

fn forward(map: &mut HashMap<String, Weights>) -> Vec<f32> {
    forward_on(&Cpu, map)
}

fn gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// The same refit twice: masked units zeroed at full width, and removed.
fn dense_and_narrow(master: &Tensors) -> [HashMap<String, Weights>; 2] {
    let (mut dense, mut narrow) = (to_map(master), to_map(master));
    for (layer, &kept_units) in WIDTHS.iter().enumerate() {
        let (wi, wo) = refit_layer(master, layer);
        let (nwi, nwo, kept) = narrow_layer(&wi, &wo, HIDDEN, UNITS).expect("narrow");
        assert_eq!(kept.len(), kept_units);
        for (map, wi, wo, width) in [
            (&mut dense, wi, wo, UNITS),
            (&mut narrow, nwi, nwo, kept.len()),
        ] {
            for (part, shape, data) in [
                ("Wi", vec![2 * width, HIDDEN], wi),
                ("Wo", vec![HIDDEN, width], wo),
            ] {
                map.insert(
                    format!("encoder.layers.{layer}.mlp.{part}.weight"),
                    Weights {
                        shape,
                        data: WeightData::F32(data),
                    },
                );
            }
        }
    }
    [dense, narrow]
}

#[test]
fn dropping_masked_units_leaves_the_forward_unchanged() {
    let master = checkpoint(3);
    let [mut dense, mut narrow] = dense_and_narrow(&master);
    let unpruned = forward(&mut to_map(&master));
    let (dense, narrow) = (forward(&mut dense), forward(&mut narrow));
    assert!(gap(&dense, &narrow) < 1e-4, "gap {}", gap(&dense, &narrow));
    assert!(gap(&dense, &unpruned) > 1e-2, "the mask must matter here");
}

#[cfg(all(target_os = "macos", feature = "laya-riir-metal"))]
#[test]
fn uneven_widths_agree_on_metal_and_cpu() {
    let metal = riir_infer_laya::laya::riir::metal::Metal::new().expect("metal");
    let master = checkpoint(3);
    let [_, mut on_cpu] = dense_and_narrow(&master);
    let [_, mut on_metal] = dense_and_narrow(&master);
    let (cpu, metal) = (forward(&mut on_cpu), forward_on(&metal, &mut on_metal));
    assert!(gap(&cpu, &metal) < 1e-3, "gap {}", gap(&cpu, &metal));
}

#[test]
fn the_converter_writes_a_narrow_artifact_with_a_matching_sidecar() {
    let master = checkpoint(3);
    let fx = Fixture::new("ok", &master);
    for layer in 0..LAYERS {
        write_refit(
            &fx.refit(),
            layer,
            layer,
            "mask",
            &refit_layer(&master, layer),
        );
    }
    let report = convert_checkpoint(&fx.root, &fx.refit()).expect("convert");
    assert_eq!(report.full_width, UNITS);
    assert_eq!(report.widths, WIDTHS);
    assert!((report.max_survivor_drift - 0.1).abs() < 1e-3);
    let bytes = std::fs::read(artifact_path(&fx.root)).unwrap();
    let side = std::fs::read_to_string(sidecar_path(&fx.root)).unwrap();
    assert_eq!(side.trim(), blake3::hash(&bytes).to_hex().as_str());
    let mut map = weights::from_bytes(&bytes, "test").unwrap();
    assert_eq!(ffn_widths_of(&map, LAYERS, HIDDEN).unwrap(), WIDTHS);
    assert!(forward(&mut map).iter().all(|v| v.is_finite()));
}

#[test]
fn a_config_width_that_disagrees_with_the_weights_is_refused() {
    let err = Encoder::from_map(&mut to_map(&checkpoint(3)), config(UNITS / 2), "test")
        .err()
        .expect("must refuse");
    assert!(err.to_string().contains("FFN width"), "{err}");
}

#[test]
fn a_partly_masked_unit_is_refused() {
    let (mut wi, wo) = refit_layer(&checkpoint(3), 0);
    assert!(masked(0, 1));
    wi[HIDDEN] = 0.5;
    let err = narrow_layer(&wi, &wo, HIDDEN, UNITS).expect_err("must refuse");
    assert!(err.to_string().contains("partly masked"), "{err}");
}

#[test]
fn a_refit_of_another_checkpoint_is_refused() {
    let fx = Fixture::new("foreign", &checkpoint(3));
    let other = checkpoint(9_001);
    for layer in 0..LAYERS {
        write_refit(
            &fx.refit(),
            layer,
            layer,
            "mask",
            &refit_layer(&other, layer),
        );
    }
    let err = fx.convert_error();
    assert!(err.contains("another checkpoint"), "{err}");
}

#[test]
fn mixed_masks_swapped_layers_and_missing_layers_are_refused() {
    let master = checkpoint(3);
    let fx = Fixture::new("mixed", &master);
    let refits: Vec<_> = (0..LAYERS).map(|l| refit_layer(&master, l)).collect();
    write_refit(&fx.refit(), 0, 0, "mask", &refits[0]);
    assert!(fx.convert_error().contains("layer_1"));
    write_refit(&fx.refit(), 1, 1, "other", &refits[1]);
    assert!(fx.convert_error().contains("different mask"));
    write_refit(&fx.refit(), 1, 0, "mask", &refits[1]);
    assert!(fx.convert_error().contains("not a refit of that layer"));
}

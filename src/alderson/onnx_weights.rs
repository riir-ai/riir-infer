//! Weight reader for ONNX initializers (Issue 1395).
//!
//! v3 publishes its encoder at full f32 precision only inside `encoder.onnx`;
//! the `.safetensors` sibling is rounded to f16, and a forward over the
//! rounded weights misses the graph by 3.6e-2 (event_emb) / 6.3e-2
//! (base_logit) against a 1e-3 bar. The `.onnx` files are also the ones the
//! manifest pins by sha256, so they are the weight source of record.
//!
//! This reads `ModelProto.graph.initializer` and nothing else: it is not a
//! graph loader. Input is untrusted, so every length is bounds-checked and
//! every malformed shape is an error, never a panic.

use std::collections::HashMap;
use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};

/// A named-tensor source: the safetensors file (v1) or the ONNX (v3).
pub trait WeightSource {
    fn shape(&self, name: &str) -> Option<&[usize]>;
    /// The tensor as f32 (f16 is upcast exactly).
    fn tensor_f32(&self, name: &str) -> Result<Vec<f32>>;
}

impl WeightSource for super::StFile {
    fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensor_info(name).map(|i| i.shape.as_slice())
    }

    fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.dequant_tensor_f32(name)
            .with_context(|| format!("tensor {name}"))
    }
}

/// `TensorProto.DataType`.
const DT_FLOAT: u64 = 1;
const DT_FLOAT16: u64 = 10;

struct Init {
    dtype: u64,
    shape: Vec<usize>,
    data: Range<usize>,
}

/// The initializers of one ONNX model, held as ranges into its bytes.
pub struct OnnxWeights {
    bytes: Vec<u8>,
    inits: HashMap<String, Init>,
}

impl OnnxWeights {
    /// Read `path`, refusing before any parse unless its sha256 is `pin`.
    /// The digest covers the very bytes that are parsed.
    pub fn open_pinned(path: &std::path::Path, pin: &str) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let digest = super::sha256_hex(&bytes);
        ensure!(
            digest == pin,
            "{} sha256 {digest} != pinned {pin} — the bundle drifted",
            path.display()
        );
        Self::parse(bytes).with_context(|| format!("parsing {}", path.display()))
    }

    /// Parse a serialized `ModelProto`.
    pub fn parse(bytes: Vec<u8>) -> Result<Self> {
        let mut inits = HashMap::new();
        for_each_field(&bytes, 0..bytes.len(), |field, val| {
            // ModelProto.graph = 7
            let (7, Val::Bytes(graph)) = (field, val) else {
                return Ok(());
            };
            for_each_field(&bytes, graph, |field, val| {
                // GraphProto.initializer = 5
                let (5, Val::Bytes(tensor)) = (field, val) else {
                    return Ok(());
                };
                let (name, init) = parse_tensor(&bytes, tensor)?;
                ensure!(
                    inits.insert(name.clone(), init).is_none(),
                    "initializer {name} appears twice"
                );
                Ok(())
            })
        })?;
        ensure!(!inits.is_empty(), "no graph initializers");
        Ok(Self { bytes, inits })
    }

    /// Names of the floating-point initializers (the integer ones are graph
    /// plumbing: axes, split sizes, shapes).
    pub fn float_names(&self) -> impl Iterator<Item = &str> {
        self.inits
            .iter()
            .filter(|(_, i)| matches!(i.dtype, DT_FLOAT | DT_FLOAT16))
            .map(|(n, _)| n.as_str())
    }
}

impl WeightSource for OnnxWeights {
    fn shape(&self, name: &str) -> Option<&[usize]> {
        self.inits.get(name).map(|i| i.shape.as_slice())
    }

    fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let init = self
            .inits
            .get(name)
            .with_context(|| format!("initializer {name} missing"))?;
        let raw = &self.bytes[init.data.clone()];
        let count = init
            .shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .with_context(|| format!("initializer {name} shape overflows"))?;
        let width = match init.dtype {
            DT_FLOAT => 4,
            DT_FLOAT16 => 2,
            other => bail!("initializer {name} has data_type {other}, not f32/f16"),
        };
        ensure!(
            count.checked_mul(width) == Some(raw.len()),
            "initializer {name}: {} raw bytes for {count} elements of {width}",
            raw.len()
        );
        Ok(match init.dtype {
            DT_FLOAT => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            _ => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_bits(u16::from_le_bytes(*c)).to_f32())
                .collect(),
        })
    }
}

fn parse_tensor(bytes: &[u8], span: Range<usize>) -> Result<(String, Init)> {
    let mut name = None;
    let mut init = Init {
        dtype: 0,
        shape: Vec::new(),
        data: 0..0,
    };
    let mut external = false;
    for_each_field(bytes, span, |field, val| {
        match (field, val) {
            // dims: int64, packed or one field per dimension
            (1, Val::Varint(d)) => init.shape.push(dim(d)?),
            (1, Val::Bytes(mut r)) => {
                while !r.is_empty() {
                    init.shape.push(dim(varint(bytes, &mut r)?)?);
                }
            }
            (2, Val::Varint(d)) => init.dtype = d,
            (8, Val::Bytes(r)) => {
                name = Some(
                    std::str::from_utf8(&bytes[r])
                        .context("initializer name is not UTF-8")?
                        .to_owned(),
                );
            }
            (9, Val::Bytes(r)) => init.data = r,
            // external_data / data_location=EXTERNAL
            (13, _) => external = true,
            (14, Val::Varint(l)) => external |= l != 0,
            _ => {}
        }
        Ok(())
    })?;
    let name = name.context("initializer without a name")?;
    ensure!(!external, "initializer {name} stores its data externally");
    Ok((name, init))
}

fn dim(v: u64) -> Result<usize> {
    // a negative int64 arrives as a huge varint and is refused here
    ensure!(v <= u32::MAX as u64, "tensor dimension {v} out of range");
    Ok(v as usize)
}

// ---------------------------------------------------------------------------
// protobuf wire format (the subset ONNX uses)
// ---------------------------------------------------------------------------

enum Val {
    Varint(u64),
    Bytes(Range<usize>),
    Fixed,
}

fn varint(bytes: &[u8], span: &mut Range<usize>) -> Result<u64> {
    let mut out = 0u64;
    for shift in (0..64).step_by(7) {
        let i = span.next().context("truncated varint")?;
        let b = bytes[i];
        out |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(out);
        }
    }
    bail!("varint longer than 64 bits")
}

fn take(span: &mut Range<usize>, n: u64) -> Result<Range<usize>> {
    ensure!(
        n <= span.len() as u64,
        "field of {n} bytes overruns its message"
    );
    let r = span.start..span.start + n as usize;
    span.start = r.end;
    Ok(r)
}

/// Visit every field of the message in `span` (always within `bytes`).
fn for_each_field(
    bytes: &[u8],
    mut span: Range<usize>,
    mut visit: impl FnMut(u64, Val) -> Result<()>,
) -> Result<()> {
    while !span.is_empty() {
        let tag = varint(bytes, &mut span)?;
        let val = match tag & 7 {
            0 => Val::Varint(varint(bytes, &mut span)?),
            1 => {
                take(&mut span, 8)?;
                Val::Fixed
            }
            2 => {
                let n = varint(bytes, &mut span)?;
                Val::Bytes(take(&mut span, n)?)
            }
            5 => {
                take(&mut span, 4)?;
                Val::Fixed
            }
            w => bail!("unsupported wire type {w}"),
        };
        visit(tag >> 3, val)?;
    }
    Ok(())
}

//! Offline probes for Plan 627. No serving dispatch or automatic selection.
use super::{LsaBucketError, check_pool_shape};

/// Weight normalization for the offline comparison.
#[derive(Clone, Copy, Debug)]
pub enum PoolWeight {
    /// Normalize sigmoid scores within the window.
    Sigmoid,
    /// Reference only. Normalize exponential scores as in the paper.
    Paper,
}

/// Fixed query mean in original index coordinates.
#[derive(Debug)]
pub struct QueryProbe {
    mean: Vec<f32>,
    rows: u64,
}

impl QueryProbe {
    /// Fold calibration rows in source order, rounding once per coordinate.
    pub fn calibrate(queries: &[f32], dim: usize) -> Result<Self, LsaBucketError> {
        if dim == 0 || queries.is_empty() {
            return Err(LsaBucketError::EmptyInput);
        }
        if !queries.len().is_multiple_of(dim) {
            return Err(LsaBucketError::ShapeMismatch {
                expected: queries.len() / dim * dim,
                actual: queries.len(),
            });
        }
        let rows = (queries.len() / dim) as u64;
        let mut sum = vec![0.0_f64; dim];
        for row in queries.chunks_exact(dim) {
            for (s, &x) in sum.iter_mut().zip(row) {
                *s += f64::from(x);
            }
        }
        if sum.iter().any(|x| !x.is_finite()) {
            return Err(LsaBucketError::NonFiniteInput);
        }
        let mean = sum.into_iter().map(|x| (x / rows as f64) as f32).collect();
        Ok(Self { mean, rows })
    }

    /// Version, number of rows, dimension, little-endian mean, then BLAKE3 of that prefix.
    pub fn sealed_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(52 + 4 * self.mean.len());
        bytes.extend_from_slice(b"LQP1");
        bytes.extend_from_slice(&self.rows.to_le_bytes());
        bytes.extend_from_slice(&(self.mean.len() as u64).to_le_bytes());
        for value in &self.mean {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
        bytes
    }

    /// Weighted means. SUM remains the separate default entry point.
    pub fn pool_into(
        &self,
        keys: &[f32],
        sizes: &[u32],
        weight: PoolWeight,
        out: &mut [f32],
    ) -> Result<(), LsaBucketError> {
        let dim = self.mean.len();
        check_pool_shape(keys, sizes, dim, out)?;
        if sizes.contains(&0) {
            return Err(LsaBucketError::EmptyInput);
        }
        if keys.iter().any(|k| !k.is_finite()) {
            return Err(LsaBucketError::NonFiniteInput);
        }
        let scale = 1.0 / (dim as f64).sqrt();
        let mut sum = vec![0.0_f64; dim];
        let mut keys = keys.chunks_exact(dim);
        for (&size, dst) in sizes.iter().zip(out.chunks_exact_mut(dim)) {
            sum.fill(0.0);
            let mut max = f64::NEG_INFINITY;
            let mut mass = 0.0;
            for key in keys.by_ref().take(size as usize) {
                let score = scale
                    * self
                        .mean
                        .iter()
                        .zip(key)
                        .fold(0.0, |s, (&q, &k)| s + f64::from(q) * f64::from(k));
                // Stable log sigmoid even when all logits are far below zero.
                let log_w = match weight {
                    PoolWeight::Sigmoid => score.min(0.0) - (-score.abs()).exp().ln_1p(),
                    PoolWeight::Paper => score,
                };
                if log_w > max {
                    let adjust = (max - log_w).exp();
                    mass *= adjust;
                    for s in &mut sum {
                        *s *= adjust;
                    }
                    max = log_w;
                }
                let w = (log_w - max).exp();
                mass += w;
                for (s, &x) in sum.iter_mut().zip(key) {
                    *s += w * f64::from(x);
                }
            }
            for (o, &s) in dst.iter_mut().zip(&sum) {
                *o = (s / mass) as f32;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_mean_and_seal() {
        let make = || QueryProbe::calibrate(&[3., -1., -2., 4., 2., 3.], 2).unwrap();
        let probe = make();
        assert_eq!(probe.mean, [1., 2.]);
        let bytes = probe.sealed_bytes();
        assert_eq!(bytes, make().sealed_bytes());
        assert_eq!(&bytes[28..], blake3::hash(&bytes[..28]).as_bytes());
        assert_ne!(
            bytes,
            QueryProbe::calibrate(&[1., 2.], 2).unwrap().sealed_bytes()
        );
    }

    #[test]
    fn weighted_ragged_and_extreme() {
        for mode in [PoolWeight::Sigmoid, PoolWeight::Paper] {
            let mut out = [0.; 2];
            let probe = QueryProbe::calibrate(&[1.], 1).unwrap();
            probe
                .pool_into(&[0., 1., -3.], &[2, 1], mode, &mut out)
                .unwrap();
            let expected = match mode {
                PoolWeight::Sigmoid => 2.0 / (3.0 + (-1.0_f32).exp()),
                PoolWeight::Paper => 1.0 / (1.0 + (-1.0_f32).exp()),
            };
            assert!((out[0] - expected).abs() < 1e-6);
            assert_eq!(out[1], -3.);
            probe
                .pool_into(&[-f32::MAX; 3], &[1, 2], mode, &mut out)
                .unwrap();
            assert_eq!(out, [-f32::MAX; 2]);
        }
    }

    #[test]
    fn reject_before_writing() {
        for (input, dim) in [(&[][..], 1), (&[1.], 0), (&[1.], 2), (&[f32::NAN], 1)] {
            assert!(QueryProbe::calibrate(input, dim).is_err());
        }
        let p = QueryProbe::calibrate(&[0.], 1).unwrap();
        let mut out = [7., 9.];
        for (keys, sizes) in [
            ([0., 1.], [0, 2]),
            ([0., 1.], [1, 2]),
            ([0., f32::INFINITY], [1, 1]),
        ] {
            assert!(
                p.pool_into(&keys, &sizes, PoolWeight::Sigmoid, &mut out)
                    .is_err()
            );
            assert_eq!(out, [7., 9.]);
        }
    }
}

#[cfg(test)]
mod harness;

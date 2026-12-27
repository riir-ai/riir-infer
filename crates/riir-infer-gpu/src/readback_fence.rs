//! Host-side checks on GPU readbacks (Issue 1375).
//!
//! A failed device read must never reach a caller as data. Replacing it with
//! an empty or zeroed buffer turns a device fault into a plausible answer: a
//! first-index argmax over an empty, all-zero or all-NaN row is token 0.

use std::fmt::Debug;
use std::ops::Deref;

/// The bytes of a readback, or an error naming `what`. Refuses a failed read
/// and a buffer shorter than `want_bytes`.
pub fn checked_bytes<B, E>(
    read: Result<B, E>,
    want_bytes: usize,
    what: &str,
) -> Result<Vec<u8>, String>
where
    B: Deref<Target = [u8]>,
    E: Debug,
{
    let bytes = read.map_err(|e| format!("{what}: device read failed: {e:?}"))?;
    let bytes: &[u8] = &bytes;
    if bytes.len() < want_bytes {
        return Err(format!(
            "{what}: device read returned {} bytes, want {want_bytes}",
            bytes.len()
        ));
    }
    Ok(bytes.to_vec())
}

/// [`checked_bytes`] for an f32 buffer of at least `want` elements.
pub fn checked_f32<B, E>(read: Result<B, E>, want: usize, what: &str) -> Result<Vec<f32>, String>
where
    B: Deref<Target = [u8]>,
    E: Debug,
{
    let bytes = checked_bytes(read, want * size_of::<f32>(), what)?;
    if !bytes.len().is_multiple_of(size_of::<f32>()) {
        return Err(format!(
            "{what}: {} bytes is not a whole number of f32",
            bytes.len()
        ));
    }
    Ok(bytemuck::pod_collect_to_vec(&bytes))
}

/// Refuse a logits row that ranks nothing: fewer than two distinct finite
/// values. Stops at the second distinct value, so a healthy row costs a few
/// comparisons.
pub fn check_logits(row: &[f32], what: &str) -> Result<(), String> {
    let mut finite = row.iter().copied().filter(|x| x.is_finite());
    let first = finite.next();
    if first.is_some_and(|f| finite.any(|x| x != f)) {
        return Ok(());
    }
    Err(format!(
        "{what}: degenerate logits row ({} values, first finite {first:?}, no second distinct \
         finite value) — an argmax over it is token 0, not a prediction",
        row.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(row: &[f32]) -> Result<Vec<u8>, String> {
        Ok(bytemuck::cast_slice(row).to_vec())
    }

    #[test]
    fn failed_read_is_an_error_naming_the_site() {
        let e = checked_f32(Err::<Vec<u8>, _>("device lost"), 4, "logits").unwrap_err();
        assert!(e.contains("logits") && e.contains("device lost"), "{e}");
    }

    #[test]
    fn empty_short_and_torn_reads_are_errors() {
        assert!(checked_f32(ok(&[]), 4, "logits").is_err());
        assert!(checked_f32(ok(&[1.0, 2.0, 3.0]), 4, "logits").is_err());
        assert!(checked_f32(Ok::<_, String>(vec![0u8; 5]), 1, "logits").is_err());
        assert!(checked_bytes(Ok::<_, String>(vec![0u8; 3]), 4, "state").is_err());
    }

    #[test]
    fn healthy_read_is_bit_exact_and_keeps_padding() {
        let row = [1.5f32, -0.0, f32::MIN_POSITIVE, 7.0];
        let got = checked_f32(ok(&row), 3, "logits").unwrap();
        assert_eq!(got.len(), 4);
        for (g, w) in got.iter().zip(row) {
            assert_eq!(g.to_bits(), w.to_bits());
        }
    }

    #[test]
    fn rows_whose_argmax_is_a_fabricated_zero_are_refused() {
        for row in [
            vec![],
            vec![0.0f32; 8],
            vec![0.0, -0.0, 0.0],
            vec![f32::NAN; 8],
            vec![f32::NEG_INFINITY; 8],
            vec![f32::NAN, 3.0, f32::NAN],
        ] {
            assert!(check_logits(&row, "logits").is_err(), "{row:?}");
        }
    }

    #[test]
    fn rows_that_rank_something_pass() {
        assert!(check_logits(&[0.0, 0.0, 0.0, 1.0], "logits").is_ok());
        assert!(check_logits(&[f32::NEG_INFINITY, 2.0, 1.0], "logits").is_ok());
    }
}

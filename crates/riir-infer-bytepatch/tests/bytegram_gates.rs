//! The bytegram gate battery (Issue 1349): hermetic fixtures over synthetic
//! tables — decline-identity + determinism ×2 (G1), unarmed/armed-decline
//! byte-identity both postures (G3), the shuffled-suffix control fixture
//! (the value cell's mandatory control, detector-arm proven here), typed
//! refusals, and the allocation-free hot path (G4, counting allocator).
//! The VALUE cell (recovered-abstain share / coverage lift, paired LB95,
//! one frozen read, leakage fence) is the fit driver's cell — this battery
//! proves the runtime machinery only.

use riir_infer_bytepatch::artifact::ArtifactError;
use riir_infer_bytepatch::bytegram::{BytegramBuilder, BytegramTable, RowEntry, Verdict, sigmoid};

fn entry(class: u32, weight: f32) -> RowEntry {
    RowEntry { class, weight }
}

/// A synthetic "informative" table: informative rows keyed on real byte
/// suffixes of the corpus lines (classes = 4-output-class space).
fn informative_table() -> BytegramTable {
    let mut b = BytegramBuilder::new(4);
    // Suffixes of "helo world" (the typo family's canonical miss).
    b.insert(4, b"lo w", vec![entry(1, 2.0), entry(2, 0.5)])
        .unwrap();
    b.insert(3, b"rld", vec![entry(0, 1.0)]).unwrap();
    // Suffixes of a Thai-template line (arbitrary bytes stand in).
    b.insert(3, &[0xE0, 0xB8, 0x81], vec![entry(3, 3.0)])
        .unwrap();
    b.finish(4).unwrap()
}

/// The shuffled control: SAME entries, suffix keys permuted across rows —
/// any measured gain under this table is prior noise, and the value cell's
/// detector must read it as zero-gain. The fixture proves the mechanism
/// carries no free signal: the shuffled table still applies (it is data),
/// but on THESE inputs its rows land on different suffixes.
fn shuffled_control() -> BytegramTable {
    let mut b = BytegramBuilder::new(4);
    b.insert(4, b"xxxx", vec![entry(1, 2.0), entry(2, 0.5)])
        .unwrap();
    b.insert(2, b"yy", vec![entry(0, 1.0)]).unwrap();
    b.insert(3, &[0xF0, 0xF1, 0xF2], vec![entry(3, 3.0)])
        .unwrap();
    b.finish(4).unwrap()
}

#[test]
fn g1_decline_identity_and_determinism_x2() {
    let t = informative_table();
    let input = b"zzzz"; // matches nothing
    let mut a = [0.25f32, -1.0, 2.0, 0.0];
    let mut c = a;
    let before = a;
    let va = t.apply(&mut a, input).unwrap();
    let vc = t.apply(&mut c, input).unwrap();
    assert_eq!(a, before, "decline must be byte-identical");
    assert_eq!(a, c, "determinism x2");
    assert_eq!(va, vc);
    assert_eq!(va, Verdict::Declined);
}

#[test]
fn g3_both_postures_byte_identity() {
    let t = informative_table();
    // Unarmed posture: an empty table behaves exactly like the decline arm.
    let empty = BytegramBuilder::new(4).finish(1).unwrap();
    let mut logits = [0.5f32; 4];
    let before = logits;
    assert_eq!(
        empty.apply(&mut logits, b"helo").unwrap(),
        Verdict::Declined
    );
    assert_eq!(logits, before);
    // Armed-decline posture: the armed table declines the same input the
    // same way, byte-identically.
    assert_eq!(t.apply(&mut logits, b"helo").unwrap(), Verdict::Declined);
    assert_eq!(logits, before);
}

#[test]
fn g1_apply_matches_row_exactly() {
    let t = informative_table();
    let mut logits = [0.0f32; 4];
    let Verdict::Applied { margin, confidence } = t.apply(&mut logits, b"x lo w").unwrap() else {
        panic!("expected applied");
    };
    // "lo w" (order 4) wins over "rld": entries (1, 2.0), (2, 0.5).
    assert_eq!(logits, [0.0, 2.0, 0.5, 0.0]);
    assert!((margin - 1.5).abs() < 1e-6);
    assert!((confidence - sigmoid(1.5)).abs() < 1e-6);
    assert!((0.0..=1.0).contains(&confidence));
}

#[test]
fn confidence_is_sigmoid_not_softmax() {
    // The margin's sigmoid is independent of the row's other weights —
    // a softmax over the row would couple them.
    let mut b = BytegramBuilder::new(4);
    b.insert(1, b"a", vec![entry(0, 2.0), entry(1, 1.0)])
        .unwrap();
    b.insert(1, b"b", vec![entry(0, 2.0), entry(1, 1.0), entry(2, -50.0)])
        .unwrap();
    let t = b.finish(1).unwrap();
    let mut l0 = [0f32; 4];
    let mut l1 = [0f32; 4];
    let Verdict::Applied { confidence: c0, .. } = t.apply(&mut l0, b"a").unwrap() else {
        panic!()
    };
    let Verdict::Applied { confidence: c1, .. } = t.apply(&mut l1, b"b").unwrap() else {
        panic!()
    };
    assert_eq!(
        c0, c1,
        "confidence reads the margin, not a row-wide softmax"
    );
}

#[test]
fn shuffled_control_is_data_not_signal() {
    let t = informative_table();
    let s = shuffled_control();
    let inputs: [&[u8]; 3] = [b"x lo w".as_slice(), &[0x20, 0xE0, 0xB8, 0x81], b"xxrld"];
    let mut agreements = 0usize;
    for input in inputs {
        let mut a = [0f32; 4];
        let mut c = [0f32; 4];
        let va = t.apply(&mut a, input).unwrap();
        let vs = s.apply(&mut c, input).unwrap();
        // The control applies or declines as data — never refuses.
        assert!(matches!(va, Verdict::Applied { .. } | Verdict::Declined));
        assert!(matches!(vs, Verdict::Applied { .. } | Verdict::Declined));
        // And on these informative inputs the two tables DISAGREE — the
        // mechanism alone (lookup + gather-add) carries none of the signal;
        // only the fitted key->entry mapping does. Any value-cell gain under
        // the control is therefore prior noise by construction.
        if va != vs || a != c {
            agreements += 1;
        }
    }
    assert_eq!(
        agreements,
        inputs.len(),
        "the shuffled control must diverge from the informative table on its own informative inputs"
    );
}

#[test]
fn typed_refusals_name_the_mismatch() {
    let t = informative_table();
    let mut wide = [0f32; 256];
    assert!(matches!(
        t.apply(&mut wide, b"helo w"),
        Err(ArtifactError::Format(_))
    ));
    // Builder-side: out-of-range class refuses loudly, never truncates.
    let mut b = BytegramBuilder::new(4);
    assert!(b.insert(1, b"z", vec![entry(9, 1.0)]).is_err());
    assert!(b.insert(1, b"zz", vec![entry(0, 1.0)]).is_err());
    // Duplicate key refuses rather than double-counting.
    let mut b = BytegramBuilder::new(4);
    b.insert(1, b"z", vec![entry(0, 1.0)]).unwrap();
    b.insert(1, b"z", vec![entry(1, 1.0)]).unwrap();
    assert!(b.finish(1).is_err());
}

#[test]
fn round_trip_preserves_verdict_bits() {
    let t = informative_table();
    let bytes = t.encode();
    let hex = riir_infer_bytepatch::blake3::hex(&t.digest());
    let t2 = BytegramTable::from_verified(&bytes, &hex, bytes.len() as u64).unwrap();
    for input in [b"helo world".as_slice(), b"zz".as_slice()] {
        let mut a = [0f32; 4];
        let mut c = [0f32; 4];
        assert_eq!(
            t.apply(&mut a, input).unwrap(),
            t2.apply(&mut c, input).unwrap()
        );
        assert_eq!(a, c);
    }
}

// ───────── G4 lives in its own binary (`bytegram_g4_alloc`) ─────────
//
// The counting global allocator counts EVERY allocation in the process —
// in this binary libtest's parallel test threads would contaminate the
// count window (measured: the same test passes alone, reads +1 under the
// full battery). Own target = one test = a clean window.

//! Compare chromaprint-next's `match_fingerprints` against rusty-chromaprint's.
//!
//! The C library has no public matcher, so rusty-chromaprint is the reference.
//! Both are fed the same raw fingerprints, so these tests isolate the matcher
//! from any difference in fingerprint generation.

use chromaprint::{match_fingerprints, Algorithm, Fingerprinter};
use chromaprint_test_suite::utils::load_raw_audio;
use rusty_chromaprint::{match_fingerprints as rusty_match, Configuration};

/// A few seconds of real audio, repeated so the fingerprint is long enough to
/// have interesting structure.
fn long_fingerprint() -> Vec<u32> {
    let data = load_raw_audio("test_mono_44100.raw").repeat(8);
    let mut fp = Fingerprinter::new(Algorithm::Test2);
    fp.start(44100, 1).unwrap();
    fp.feed(&data).unwrap();
    fp.finish().unwrap();
    fp.fingerprint().to_vec()
}

fn assert_same_segments(label: &str, fp1: &[u32], fp2: &[u32]) {
    let ours = match_fingerprints(fp1, fp2).unwrap();
    let theirs = rusty_match(fp1, fp2, &Configuration::preset_test2()).unwrap();

    assert_eq!(ours.len(), theirs.len(), "{label}: segment count");
    for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
        assert_eq!(a.offset1, b.offset1, "{label}: segment {i} offset1");
        assert_eq!(a.offset2, b.offset2, "{label}: segment {i} offset2");
        assert_eq!(a.items_count, b.items_count, "{label}: segment {i} items_count");
        assert!((a.score - b.score).abs() < 1e-9, "{label}: segment {i} score");
    }
}

/// Deterministic pseudo-random numbers (xorshift32).
fn noise(seed: u32, n: usize) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        })
        .collect()
}

#[test]
fn identical() {
    let fp = long_fingerprint();
    assert!(fp.len() > 100, "test fingerprint too short: {}", fp.len());
    assert_same_segments("identical", &fp, &fp);
}

#[test]
fn shifted_in_either_direction() {
    let fp = long_fingerprint();
    assert_same_segments("fp2 starts later", &fp, &fp[7..]);
    assert_same_segments("fp1 starts later", &fp[7..], &fp);
    assert_same_segments("both trimmed", &fp[3..fp.len() - 9], &fp[11..]);
}

#[test]
fn noisy_low_bits() {
    let fp = long_fingerprint();
    let noisy: Vec<u32> = fp
        .iter()
        .enumerate()
        .map(|(i, &x)| if i % 3 == 0 { x ^ 0x0000_00FF } else { x })
        .collect();
    assert_same_segments("noisy", &fp, &noisy);
}

#[test]
fn damaged_middle_splits_into_several_segments() {
    let fp = long_fingerprint();
    let mut damaged = fp.clone();
    let (start, end) = (fp.len() / 3, fp.len() / 2);
    damaged[start..end].copy_from_slice(&noise(7, end - start));
    assert_same_segments("damaged middle", &fp, &damaged);
}

#[test]
fn unrelated_and_empty() {
    let fp = long_fingerprint();
    assert_same_segments("unrelated", &fp, &noise(99, fp.len()));
    assert_same_segments("empty/empty", &[], &[]);
    assert_same_segments("full/empty", &fp, &[]);
}

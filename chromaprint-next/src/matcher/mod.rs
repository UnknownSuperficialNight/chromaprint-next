//! Fingerprint matching: find the similar segments of two audio streams from
//! their raw fingerprints.
//!
//! The approach follows `rusty-chromaprint`'s `match_fingerprints` (itself
//! based on the matching code in Chromaprint):
//!
//! 1. Hash every sub-fingerprint by its top 12 bits and look for equal hashes
//!    across the two fingerprints. Every hit votes for a relative time offset.
//! 2. Pick the offset with the most votes and line the fingerprints up on it.
//! 3. Compute the bit error (Hamming distance) of each aligned pair, smooth it,
//!    and split the aligned region wherever the error changes abruptly.
//! 4. Keep the pieces whose mean bit error is low enough, merging neighbours of
//!    similar quality.
//!
//! ```no_run
//! use chromaprint::{decode_fingerprint, match_fingerprints, config};
//!
//! # let (a, b) = ("", "");
//! let (fp1, algo) = decode_fingerprint(a).unwrap();
//! let (fp2, _) = decode_fingerprint(b).unwrap();
//! let cfg = config::get_config(algo);
//! for s in match_fingerprints(&fp1, &fp2).unwrap() {
//!     println!("{:.1}s..{:.1}s  ~  {:.1}s..{:.1}s  (score {:.2})",
//!         s.start1(cfg), s.end1(cfg), s.start2(cfg), s.end2(cfg), s.score);
//! }
//! ```

mod gaussian;
mod gradient;

use crate::config::Config;
use crate::error::{Error, Result};

use gaussian::gaussian_filter;
use gradient::gradient;

const ALIGN_BITS: u32 = 12;
const HASH_SHIFT: u32 = 32 - ALIGN_BITS;
const HASH_MASK: u32 = ((1 << ALIGN_BITS) - 1) << HASH_SHIFT;
const OFFSET_MASK: u32 = (1 << (32 - ALIGN_BITS - 1)) - 1;
const SOURCE_MASK: u32 = 1 << (32 - ALIGN_BITS - 1);

/// Sigma and pass count of the smoothing applied to the per-item bit errors.
const SMOOTHING_SIGMA: f64 = 8.0;
const SMOOTHING_PASSES: usize = 3;
/// Minimum gradient magnitude that counts as a boundary between segments.
const GRADIENT_THRESHOLD: f64 = 0.15;
/// A piece is kept when its mean bit error is below this (out of 32).
const MATCH_THRESHOLD: f64 = 10.0;
/// Adjacent pieces are merged when their scores differ by less than this.
const MAX_SCORE_DIFFERENCE: f64 = 0.7;

/// A stretch of audio that is similar in both fingerprints.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// Index of the first item in the first fingerprint.
    pub offset1: usize,

    /// Index of the first item in the second fingerprint.
    pub offset2: usize,

    /// Number of fingerprint items covered by this segment.
    pub items_count: usize,

    /// Similarity of the segment: the mean number of differing bits per item.
    /// Lower is more similar. Ranges from 0 to 32.
    pub score: f64,
}

impl Segment {
    /// Start of the segment in the first stream, in seconds.
    pub fn start1(&self, config: &Config) -> f32 {
        config.item_duration_in_seconds() * self.offset1 as f32
    }

    /// End of the segment in the first stream, in seconds.
    pub fn end1(&self, config: &Config) -> f32 {
        self.start1(config) + self.duration(config)
    }

    /// Start of the segment in the second stream, in seconds.
    pub fn start2(&self, config: &Config) -> f32 {
        config.item_duration_in_seconds() * self.offset2 as f32
    }

    /// End of the segment in the second stream, in seconds.
    pub fn end2(&self, config: &Config) -> f32 {
        self.start2(config) + self.duration(config)
    }

    /// Length of the segment, in seconds.
    pub fn duration(&self, config: &Config) -> f32 {
        config.item_duration_in_seconds() * self.items_count as f32
    }

    /// Merges `other` into one segment if it directly follows `self` in both
    /// fingerprints.
    fn try_merge(&self, other: &Self) -> Option<Self> {
        if self.offset1 + self.items_count != other.offset1
            || self.offset2 + self.items_count != other.offset2
        {
            return None;
        }

        let items_count = self.items_count + other.items_count;
        let score = (self.score * self.items_count as f64
            + other.score * other.items_count as f64)
            / items_count as f64;
        Some(Segment { offset1: self.offset1, offset2: self.offset2, items_count, score })
    }
}

/// Finds the similar segments of two audio streams from their raw fingerprints.
///
/// Both fingerprints must come from the same [`Algorithm`](crate::Algorithm),
/// otherwise the result is meaningless. Use
/// [`Segment::start1`] and friends with that algorithm's
/// [`Config`](crate::config::Config) to convert item indices to seconds.
///
/// Returns an empty `Vec` if the fingerprints share no alignment. Segments are
/// returned in order of position.
///
/// # Errors
///
/// [`Error::FingerprintTooLong`] if either fingerprint has more than ~524,000
/// items (roughly 18 hours of audio), which the internal packing cannot index.
pub fn match_fingerprints(fp1: &[u32], fp2: &[u32]) -> Result<Vec<Segment>> {
    if fp1.len() + 1 >= OFFSET_MASK as usize {
        return Err(Error::FingerprintTooLong { index: 0 });
    }
    if fp2.len() + 1 >= OFFSET_MASK as usize {
        return Err(Error::FingerprintTooLong { index: 1 });
    }

    let Some(offset) = best_alignment(fp1, fp2) else {
        return Ok(Vec::new());
    };

    // `offset` is `offset1 + fp2.len() - offset2`; recover the signed shift.
    let shift = offset as isize - fp2.len() as isize;
    let offset1 = shift.max(0) as usize;
    let offset2 = (-shift).max(0) as usize;
    let size = (fp1.len() - offset1).min(fp2.len() - offset2);

    Ok(split_into_segments(fp1, fp2, offset1, offset2, size))
}

/// Finds the relative offset with the most hash collisions between the two
/// fingerprints. The returned value is `offset1 + fp2.len() - offset2`, so that
/// it is never negative. `None` if no offset has more than one vote.
fn best_alignment(fp1: &[u32], fp2: &[u32]) -> Option<usize> {
    // One packed word per item: [12-bit hash | source bit | 19-bit index].
    // Sorting groups equal hashes together, with fp1's items before fp2's.
    let mut items = Vec::with_capacity(fp1.len() + fp2.len());
    for (i, &x) in fp1.iter().enumerate() {
        items.push(((x >> HASH_SHIFT) << HASH_SHIFT) | i as u32);
    }
    for (i, &x) in fp2.iter().enumerate() {
        items.push(((x >> HASH_SHIFT) << HASH_SHIFT) | i as u32 | SOURCE_MASK);
    }
    items.sort_unstable();

    let mut histogram = vec![0u32; fp1.len() + fp2.len()];
    for (idx, &item1) in items.iter().enumerate() {
        if item1 & SOURCE_MASK != 0 {
            // fp2 items sort after fp1 items with the same hash, so a run that
            // starts with an fp2 item has no fp1 items in it.
            continue;
        }
        let hash1 = item1 & HASH_MASK;
        let offset1 = (item1 & OFFSET_MASK) as usize;

        for &item2 in &items[idx + 1..] {
            if item2 & HASH_MASK != hash1 {
                break;
            }
            if item2 & SOURCE_MASK != 0 {
                let offset2 = (item2 & OFFSET_MASK) as usize;
                histogram[offset1 + fp2.len() - offset2] += 1;
            }
        }
    }

    // Local maxima with at least two votes; ties are broken towards the larger
    // offset, as in the reference implementation.
    let last = histogram.len().saturating_sub(1);
    histogram
        .iter()
        .enumerate()
        .filter(|&(i, &count)| {
            count > 1
                && (i == 0 || histogram[i - 1] <= count)
                && (i == last || histogram[i + 1] <= count)
        })
        .map(|(i, &count)| (count, i))
        .max()
        .map(|(_, i)| i)
}

/// Splits the aligned region into segments wherever the smoothed bit error
/// changes sharply, keeping the low-error pieces.
fn split_into_segments(
    fp1: &[u32],
    fp2: &[u32],
    offset1: usize,
    offset2: usize,
    size: usize,
) -> Vec<Segment> {
    let bit_errors: Vec<f64> = (0..size)
        .map(|i| (fp1[offset1 + i] ^ fp2[offset2 + i]).count_ones() as f64)
        .collect();

    let mut smoothed = bit_errors.clone();
    gaussian_filter(&mut smoothed, SMOOTHING_SIGMA, SMOOTHING_PASSES);

    let grad: Vec<f64> = gradient(&smoothed).into_iter().map(f64::abs).collect();

    // Boundaries are local maxima of the gradient above the threshold, with at
    // least one item between neighbours. The region end is always a boundary.
    let mut boundaries: Vec<usize> = Vec::new();
    for i in 1..size.saturating_sub(1) {
        let g = grad[i];
        if g > GRADIENT_THRESHOLD
            && g >= grad[i - 1]
            && g >= grad[i + 1]
            && boundaries.last().map_or(true, |&last| last + 1 < i)
        {
            boundaries.push(i);
        }
    }
    boundaries.push(size);

    let mut segments: Vec<Segment> = Vec::new();
    let mut begin = 0;
    for end in boundaries {
        let items_count = end - begin;
        let score = bit_errors[begin..end].iter().sum::<f64>() / items_count as f64;
        if score < MATCH_THRESHOLD {
            let segment = Segment {
                offset1: offset1 + begin,
                offset2: offset2 + begin,
                items_count,
                score,
            };

            let merged = segments
                .last()
                .filter(|prev| (prev.score - score).abs() < MAX_SCORE_DIFFERENCE)
                .and_then(|prev| prev.try_merge(&segment));
            match merged {
                Some(merged) => *segments.last_mut().unwrap() = merged,
                None => segments.push(segment),
            }
        }
        begin = end;
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CONFIG_TEST2;

    /// Two real 221-item fingerprints of the same recording, the second one
    /// starting 5 items earlier. Same vectors as rusty-chromaprint's test.
    const FP1: [i32; 221] = [
        1889975932, -257508804, -240734660, -236548548, -1275161041, -1283549650, -1288796626, -1288845782,
        -231944646, -227770598, -227596006, -428984294, 1717901370, 1847860266, 1848063034, 1849045002,
        978722826, 994451466, 1002856472, 969236792, 969204600, 2026173048, 2026215160, 2026348248,
        2022681304, -393368872, -393430280, -393429272, -1462980951, -1471637847, -1475836247, -1475752279,
        -1408508261, -1404080485, -1404098886, -1395845206, -1260649558, -185335378, -194965314, -262004554,
        -262000394, -261962634, -253506554, -235820026, -235689979, -210588412, -212693436, -216889788,
        -216889804, -1288588764, -1288375764, -1285242323, -1309883603, -1309878993, -1578117826, -1276185314,
        -1284510370, -1284669458, -1284683793, -1284683779, -1284548771, -1285074676, -1284157156, -1217105619,
        -1242275539, -1246273217, -1246338786, -1112055010, -1118472386, -1117960918, -1088601046, -1084668806,
        -1101269797, -19311413, -19377013, -27759477, -15127142, -48616006, -65392726, -597817414,
        -589954150, -657063522, -661311010, -661643170, -644866018, -879632354, -610950114, -610948034,
        -606815169, -1688355556, -1184907508, -1176519156, -1109817764, -1386707332, -1390831876, -1491496216,
        -1491500312, -1506163992, -1557658904, -1590950929, -1607728786, -1603534722, -521333698, -525386690,
        -256956306, -257017634, -257017650, 1370385550, 1403976846, 1391445390, 1458405790, 1449972222,
        1584197934, 1585410350, 1581195839, 1602167353, 1568612921, 1551839800, 1558123048, 1490825577,
        1486627321, 1485595851, 1485616331, 416066651, 416132123, 416197643, 467577871, 442403855,
        440304655, 507478045, 507150399, 507166847, 505077871, 505110766, 1046175982, 1046110463,
        1062863055, 1014628813, 1014694876, 477704956, 349775612, 886646376, 886650488, 349707865,
        278404699, 282599130, 299636714, 301741482, 284964010, 276582554, 276578442, 276611210,
        352309434, 352236794, 352236766, 1442751822, 1476306255, 1191163167, 1191031101, 1459467068,
        1585427260, 1581228348, 1579147564, 1579017580, 1579017452, 1582298364, 1607389405, 1574617551,
        1557840350, 1560003070, 1551618558, 1551463550, 1547527286, 1547527414, 1547003350, 1549231830,
        1557394166, -594291978, -578776362, -578767242, -679434394, -1748979865, -1211650084, -1244225828,
        -1319663940, -1319270740, -1287814484, -1287798084, -1287793988, -1287851028, -1287784979, -1284680593,
        -1586531201, -1578114017, -1594890977, -1578186993, -1578187249, -1586510305, -1553074377, -1553144522,
        -1553407978, -1557344201, -1590738889, -1523711658, -444714402, -436329922, -436395474, -402902226,
        -402910946, -419680246, -402820069, -402795479, -436208615, -453055479, -461374199, 1685898841,
        1681703659, 1681654523, 1681855067, -193064325, -184667797,
    ];
    const FP2: [i32; 221] = [
        -1288792466, -1288780246, -1288845782, -231977158, -226662118, -496031718, 1718564890, 1713642554,
        1847931962, 1847996442, 1047928842, 978722826, 1002840075, 969367608, 969204024, 2026173048,
        2026149496, 2026348280, 2022686424, -124802344, -393368872, -393429256, -1467171160, -1471365463,
        -1475836247, -1475836247, -1475752263, -1404080485, -1404080485, -1395841350, -1529080918, -1261174358,
        -193723970, -194826082, -262004490, -261992330, -253574058, -252457978, -235821049, -235755515,
        -210583804, -212693436, -216889788, -216820172, -1288658396, -1284181460, -1310407891, -1309884113,
        -1309813458, -1309682402, -1284506338, -1284510338, -1284677649, -1284683793, -1284552739, -1284549811,
        -1284026100, -1284222659, -1242271443, -1246404289, -1246273250, -1246338786, -1107860706, -1117956290,
        -1117960918, -1084668822, -1101409030, -19303205, -19377013, -27757429, -27775861, -14996070,
        -48615494, -60932182, -597817414, -657063010, -661188130, -661573154, -644865954, -644784098,
        -611196898, -610950122, -606755777, -606815171, -614615780, -1184909812, -1109420532, -1126592932,
        -1403478276, -1390823684, -1491495252, -1506032984, -1506065748, -1574436177, -1591213074, -1607729106,
        -529792978, -521391058, -257087442, -256956290, 1890465998, 1940813966, 1387191438, 1391363470,
        1382908302, 1449955518, 1450045678, 1580068910, 1580146991, 1596858925, 1567564345, 1551839801,
        1560220201, 1560089131, 1486627627, 1486628186, 1485628490, 1485614154, 411872346, 412003406,
        432978958, 467573775, 442401805, 440370205, 507478068, 507166772, 440057957, 437936357,
        442196199, 442196199, 450506951, 536477893, 477823445, 477696756, 486089340, 483993196,
        483993196, 479805048, 345521737, 345517771, 362299386, 299373994, 299636138, 274464954,
        8126602, 8142986, 16568474, 16707770, 12498170, 79602718, 1157539086, 1174381855,
        1207805245, 1191031068, 1191153948, 1182699804, 1444852028, 1579066732, 1579148780, 1579017452,
        1583342780, 1600050589, 534430095, 534496159, 1568391646, 1568232830, 1568502830, 1547527214,
        1547002918, 1551327574, 1551262294, 1553453654, -577387946, -578776490, -545216905, -1752912011,
        -1748652076, -1782071596, -1780511052, -1327659348, -1319271764, -1317240148, -1287863636, -1287851347,
        -1288834067, -1288834577, -1322396185, -1603406729, -1594889129, -1594950377, -1594962681, -1594962169,
        -1586505929, -1553078985, -1574313705, -1574309881, -1574223817, -1557462681, -1486220425, -436329866,
        -436395410, -440651217, -436456674, -402902770, -402836469, -402820037, -402817991, -436208631,
        -436225015, -167993525, 1971094107, 1966916347, 1966953050, 1967002202, -176287382, -184668054,
        -188926869, -188992263, -188777271, -188818231, -33628727,
    ];

    fn to_u32(data: &[i32]) -> Vec<u32> {
        data.iter().map(|&x| x as u32).collect()
    }

    #[test]
    fn finds_the_shared_segment() {
        let segments = match_fingerprints(&to_u32(&FP1), &to_u32(&FP2)).unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].offset1, 5);
        assert_eq!(segments[0].offset2, 0);
        assert_eq!(segments[0].items_count, 216);
        assert!((segments[0].score - 3.17183).abs() < 0.001);
    }

    #[test]
    fn identical_fingerprints_match_completely() {
        let fp = to_u32(&FP1);
        let segments = match_fingerprints(&fp, &fp).unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].offset1, 0);
        assert_eq!(segments[0].offset2, 0);
        assert_eq!(segments[0].items_count, fp.len());
        assert_eq!(segments[0].score, 0.0);
    }

    #[test]
    fn shifted_fingerprint_reports_the_shift_on_the_right_side() {
        let fp = to_u32(&FP1);
        let tail = &fp[10..];

        let segments = match_fingerprints(&fp, tail).unwrap();
        assert_eq!((segments[0].offset1, segments[0].offset2), (10, 0));
        assert_eq!(segments[0].items_count, tail.len());

        let segments = match_fingerprints(tail, &fp).unwrap();
        assert_eq!((segments[0].offset1, segments[0].offset2), (0, 10));
    }

    #[test]
    fn empty_and_unrelated_inputs_give_no_segments() {
        let fp = to_u32(&FP1);
        assert!(match_fingerprints(&[], &[]).unwrap().is_empty());
        assert!(match_fingerprints(&fp, &[]).unwrap().is_empty());
        assert!(match_fingerprints(&[], &fp).unwrap().is_empty());

        // A cheap deterministic pseudo-random sequence.
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let a: Vec<u32> = (0..300).map(|_| next()).collect();
        let b: Vec<u32> = (0..300).map(|_| next()).collect();
        assert!(match_fingerprints(&a, &b).unwrap().is_empty());
    }

    #[test]
    fn rejects_fingerprints_that_are_too_long() {
        let long = vec![0u32; OFFSET_MASK as usize];
        assert!(matches!(
            match_fingerprints(&long, &[]),
            Err(Error::FingerprintTooLong { index: 0 })
        ));
        assert!(matches!(
            match_fingerprints(&[], &long),
            Err(Error::FingerprintTooLong { index: 1 })
        ));
    }

    #[test]
    fn segment_timestamps_use_the_config_item_duration() {
        let segment = Segment { offset1: 10, offset2: 20, items_count: 5, score: 1.0 };
        let item = CONFIG_TEST2.item_duration_in_seconds();
        assert!((item - 1365.0 / 11025.0).abs() < 1e-6);
        assert!((segment.start1(&CONFIG_TEST2) - 10.0 * item).abs() < 1e-4);
        assert!((segment.start2(&CONFIG_TEST2) - 20.0 * item).abs() < 1e-4);
        assert!((segment.duration(&CONFIG_TEST2) - 5.0 * item).abs() < 1e-4);
        assert!((segment.end1(&CONFIG_TEST2) - 15.0 * item).abs() < 1e-4);
    }

    #[test]
    fn adjacent_segments_merge_only_when_contiguous() {
        let a = Segment { offset1: 0, offset2: 0, items_count: 10, score: 2.0 };
        let b = Segment { offset1: 10, offset2: 10, items_count: 30, score: 4.0 };
        let merged = a.try_merge(&b).unwrap();
        assert_eq!(merged.items_count, 40);
        assert!((merged.score - 3.5).abs() < 1e-12);

        let gap = Segment { offset1: 11, offset2: 10, items_count: 30, score: 4.0 };
        assert!(a.try_merge(&gap).is_none());
    }
}

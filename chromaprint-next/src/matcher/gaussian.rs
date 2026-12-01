//! Gaussian smoothing approximated by repeated box filters, as in Chromaprint.
//!
//! A Gaussian blur with standard deviation `sigma` is approximated by `n`
//! successive box blurs (see Ivan Kutskir, "Fastest Gaussian blur"). Edges are
//! handled by reflecting the signal.

/// Smooths `data` in place with an `n`-pass box-filter approximation of a
/// Gaussian with standard deviation `sigma`.
pub(crate) fn gaussian_filter(data: &mut [f64], sigma: f64, n: usize) {
    if data.is_empty() || n == 0 {
        return;
    }

    // Ideal box width for `n` passes, then the nearest odd widths around it.
    let w = (12.0 * sigma * sigma / n as f64 + 1.0).sqrt().floor() as usize;
    let wl = if w % 2 == 0 { w.saturating_sub(1) } else { w };
    let wu = wl + 2;

    // How many of the `n` passes use the lower width; the rest use the upper.
    let fwl = wl as f64;
    let fn_ = n as f64;
    let m = ((12.0 * sigma * sigma - fn_ * fwl * fwl - 4.0 * fn_ * fwl - 3.0 * fn_)
        / (-4.0 * fwl - 4.0))
        .round() as usize; // float -> int casts saturate, so a negative value becomes 0
    let m = m.min(n);

    let mut src = data.to_vec();
    let mut dst = vec![0.0; data.len()];
    for pass in 0..n {
        let width = if pass < m { wl } else { wu };
        box_filter(&src, &mut dst, width);
        std::mem::swap(&mut src, &mut dst);
    }
    data.copy_from_slice(&src);
}

/// Moving average of width `w` with reflected edges. `output` must be the same
/// length as `input`.
fn box_filter(input: &[f64], output: &mut [f64], w: usize) {
    let size = input.len();
    debug_assert_eq!(size, output.len());
    if size == 0 {
        return;
    }
    if w == 0 {
        output.copy_from_slice(input);
        return;
    }

    let wl = w / 2;
    let wr = w - wl;

    let mut it1 = ReflectIterator::new(size);
    let mut it2 = ReflectIterator::new(size);
    for _ in 0..wl {
        it1.move_back();
        it2.move_back();
    }

    let mut sum = 0.0;
    for _ in 0..w {
        sum += input[it2.pos];
        it2.move_forward();
    }

    let inv = w as f64;
    let mut out = 0usize;
    let mut push = |value: f64| {
        output[out] = value;
        out += 1;
    };

    if size > w {
        for _ in 0..wl {
            push(sum / inv);
            sum += input[it2.pos] - input[it1.pos];
            it1.move_forward();
            it2.move_forward();
        }
        // Far enough from both edges that no reflection can happen.
        for _ in 0..size - w - 1 {
            push(sum / inv);
            sum += input[it2.pos] - input[it1.pos];
            it1.pos += 1;
            it2.pos += 1;
        }
        for _ in 0..wr + 1 {
            push(sum / inv);
            sum += input[it2.pos] - input[it1.pos];
            it1.move_forward();
            it2.move_forward();
        }
    } else {
        for _ in 0..size {
            push(sum / inv);
            sum += input[it2.pos] - input[it1.pos];
            it1.move_forward();
            it2.move_forward();
        }
    }
}

/// A cursor over `0..size` that bounces off both ends, repeating the edge
/// element once (`... 2 1 0 0 1 2 ...`).
struct ReflectIterator {
    size: usize,
    pos: usize,
    forward: bool,
}

impl ReflectIterator {
    fn new(size: usize) -> Self {
        Self { size, pos: 0, forward: true }
    }

    fn move_forward(&mut self) {
        if self.forward {
            if self.pos + 1 == self.size {
                self.forward = false;
            } else {
                self.pos += 1;
            }
        } else if self.pos == 0 {
            self.forward = true;
        } else {
            self.pos -= 1;
        }
    }

    fn move_back(&mut self) {
        if self.forward {
            if self.pos == 0 {
                self.forward = false;
            } else {
                self.pos -= 1;
            }
        } else if self.pos + 1 == self.size {
            self.forward = true;
        } else {
            self.pos += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-5, "{actual:?} != {expected:?}");
        }
    }

    fn boxed(input: &[f64], w: usize) -> Vec<f64> {
        let mut out = input.to_vec();
        box_filter(input, &mut out, w);
        out
    }

    #[test]
    fn reflect_iterator() {
        let data = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut it = ReflectIterator::new(data.len());
        for _ in 0..3 {
            it.move_back();
        }
        assert_eq!(data[it.pos], 3);
        it.move_forward();
        assert_eq!(data[it.pos], 2);
        it.move_forward();
        assert_eq!(data[it.pos], 1);
        it.move_forward();
        assert_eq!(data[it.pos], 1);
        it.move_forward();
        assert_eq!(data[it.pos], 2);
    }

    #[test]
    fn box_widths() {
        let input = [1.0, 2.0, 4.0];
        assert_close(&boxed(&input, 1), &[1.0, 2.0, 4.0]);
        assert_close(&boxed(&input, 2), &[1.0, 1.5, 3.0]);
        assert_close(&boxed(&input, 3), &[1.333333333, 2.333333333, 3.333333333]);
        assert_close(&boxed(&input, 4), &[1.5, 2.0, 2.75]);
        assert_close(&boxed(&input, 5), &[2.0, 2.4, 2.6]);
    }

    #[test]
    fn gaussian_small_inputs() {
        let mut a = [1.0, 2.0, 4.0];
        gaussian_filter(&mut a, 1.6, 3);
        assert_close(&a, &[1.88888889, 2.33333333, 2.77777778]);

        let mut b = [1.0, 2.0, 4.0];
        gaussian_filter(&mut b, 3.6, 4);
        assert_close(&b, &[2.3322449, 2.33306122, 2.33469388]);
    }

    #[test]
    fn gaussian_keeps_length_and_handles_empty() {
        let mut empty: [f64; 0] = [];
        gaussian_filter(&mut empty, 8.0, 3);

        let mut data = vec![1.0; 100];
        gaussian_filter(&mut data, 8.0, 3);
        assert_eq!(data.len(), 100);
        // A constant signal stays constant.
        assert!(data.iter().all(|v| (v - 1.0).abs() < 1e-9));
    }
}

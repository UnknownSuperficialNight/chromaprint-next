//! Numerical gradient (central differences), equivalent to `numpy.gradient`
//! for unit spacing.

/// Computes the gradient of `input`.
///
/// Interior points use central differences `(f[i + 1] - f[i - 1]) / 2`, and the
/// two endpoints use one-sided differences. The output has the same length as
/// the input. A single element has a gradient of `0.0`.
pub(crate) fn gradient(input: &[f64]) -> Vec<f64> {
    match input.len() {
        0 => Vec::new(),
        1 => vec![0.0],
        len => {
            let mut out = Vec::with_capacity(len);
            out.push(input[1] - input[0]);
            for w in input.windows(3) {
                out.push((w[2] - w[0]) / 2.0);
            }
            out.push(input[len - 1] - input[len - 2]);
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::gradient;

    fn assert_close(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-9, "{a:?} != {b:?}");
        }
    }

    #[test]
    fn empty() {
        assert!(gradient(&[]).is_empty());
    }

    #[test]
    fn one_element() {
        assert_close(&gradient(&[1.0]), &[0.0]);
    }

    #[test]
    fn two_elements() {
        assert_close(&gradient(&[1.0, 2.0]), &[1.0, 1.0]);
    }

    #[test]
    fn three_elements() {
        assert_close(&gradient(&[1.0, 2.0, 4.0]), &[1.0, 1.5, 2.0]);
    }

    #[test]
    fn four_elements() {
        assert_close(&gradient(&[1.0, 2.0, 4.0, 10.0]), &[1.0, 1.5, 4.0, 6.0]);
    }
}

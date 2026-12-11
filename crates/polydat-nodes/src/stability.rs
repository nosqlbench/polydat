// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Signal-settling / steady-state detection over a window of samples.
//!
//! An objective computed from a live metric is volatile: each read
//! follows the current metric window, and after a phase completes that
//! window is empty. A host that needs the level the phase actually
//! produced, and a signal for when that level has settled, keeps the
//! recent samples itself and asks about them:
//!
//! - `stability` answers both, the level and the verdict;
//! - `is_stable` answers the verdict alone, a `bool`, as a predicate's
//!   name promises (library_catalog.md, "Predicate names").
//!
//! Both read one assessment (the private `assess`), so they agree. Each node is a
//! pure function of the window it is given and keeps no history of its
//! own, so its outputs are memoized like any other pure step, agree on
//! all four engines and in every fiber, and read the same whichever a
//! host pulls first (runtime_model.md §9.1).

/// The settled level and the steady-state signal of a window of samples.
///
/// Signature: `stability(samples: vec_f64, margin: f64, min_samples:
/// u64) -> (level: f64, stable: bool)`
///
/// - `level` is the median of `samples`: a central estimate that one
///   outlier, such as a trailing empty-window sample, barely moves.
/// - `stable` is `true` when the window holds at least `min_samples`
///   samples and their standard deviation is within
///   `margin · max(|median|, 1)`, a relative band with an absolute
///   floor so a level near zero still settles; otherwise `false`. It
///   is `is_stable`'s verdict.
///
/// An empty window has no median, so both outputs are `None` for it
/// (none_semantics.md, "Nodes that answer None"): a check over the level
/// of a window that holds nothing is `None`, not a pass over `0.0`.
///
/// `min_samples` is at least 2, and a program that writes less is
/// refused when it is built: one sample has no spread, so it would
/// report stable on the first value it saw.
///
/// The host owns the window: it appends each new sample and drops the
/// oldest, and writes the window as an input before it reads. The
/// cost is linear in the window's length and is paid only when the
/// window changes, so it scales with how often the host updates the
/// window, not with how often samples arrive. A host whose samples
/// arrive much faster than it needs to decide should aggregate them
/// into the window rather than pass every one.
#[polydat::polydat_node(category = Math, output_names(level, stable))]
fn stability(
    samples: &[f64],
    #[poly_default(0.05f64)] margin: polydat::derive_support::Const<f64>,
    #[poly_default(8u64)]
    #[constraint(MinU64(2))]
    min_samples: polydat::derive_support::Const<u64>,
) -> Option<(f64, bool)> {
    assess(samples, *margin, *min_samples)
}

/// Whether a window of samples has settled: `stability`'s verdict alone.
///
/// Signature: `is_stable(samples: vec_f64, margin: f64, min_samples:
/// u64) -> bool`
///
/// `true` when the window holds at least `min_samples` samples and their
/// standard deviation is within `margin · max(|median|, 1)`; otherwise
/// `false`. A truth value, so it reads as written under `!`, `&&` and
/// `if`, and is assigned wherever a `bool` is. `None` for an empty
/// window, which has no median to set the band. `min_samples` is at
/// least 2. `stability` answers the level beside the verdict.
#[polydat::polydat_node(category = Math)]
fn is_stable(
    samples: &[f64],
    #[poly_default(0.05f64)] margin: polydat::derive_support::Const<f64>,
    #[poly_default(8u64)]
    #[constraint(MinU64(2))]
    min_samples: polydat::derive_support::Const<u64>,
) -> Option<bool> {
    assess(samples, *margin, *min_samples).map(|(_, stable)| stable)
}

/// The median of `samples` and whether they have settled around it: the
/// one assessment `stability` and `is_stable` both answer from. `None`
/// for an empty window.
fn assess(samples: &[f64], margin: f64, min_samples: u64) -> Option<(f64, bool)> {
    let n = samples.len();
    if n == 0 {
        return None;
    }
    let median = median_of(samples);
    if n < min_samples as usize {
        return Some((median, false));
    }
    let mean = samples.iter().sum::<f64>() / n as f64;
    let var = samples
        .iter()
        .map(|x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / n as f64;
    let threshold = margin * median.abs().max(1.0);
    Some((median, var.sqrt() <= threshold))
}

/// The median by selection rather than a full sort: linear in the
/// window's length. The window is copied, since the input is shared.
fn median_of(samples: &[f64]) -> f64 {
    let mut s = samples.to_vec();
    let n = s.len();
    let mid = n / 2;
    let (lower, upper, _) = s.select_nth_unstable_by(mid, f64::total_cmp);
    let upper = *upper;
    if n % 2 == 1 {
        upper
    } else {
        let below = lower.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (below + upper)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polydat::ast::{PolydatNode, SliceArc, Value};

    fn window(v: &[f64]) -> Value {
        Value::VecF64(SliceArc::from_vec(v.to_vec()))
    }

    fn eval(node: &Stability, samples: &[f64]) -> (f64, bool) {
        let mut out = [Value::None, Value::None];
        node.eval(&[window(samples)], &mut out);
        (out[0].as_f64(), out[1].as_bool())
    }

    /// A window that holds a ramp is not steady; once the host's window
    /// holds only the steady tail, the signal settles at its level.
    #[test]
    fn settles_on_a_steady_window_and_reports_the_level() {
        let node = Stability::new(0.05, 4);
        let (_, stable) = eval(&node, &[0.0, 1.0, 3.0, 4.5, 5.0, 5.0, 5.0, 5.0]);
        assert!(!stable, "a window with the ramp in it is not steady");
        let (level, stable) = eval(&node, &[5.0; 8]);
        assert!(stable, "a steady window is stable");
        assert!(
            (level - 5.0).abs() < 1e-9,
            "the level is the steady value, got {level}"
        );
    }

    /// One trailing outlier moves the median barely and breaks the strict
    /// steady-state test.
    #[test]
    fn a_trailing_outlier_does_not_move_the_level() {
        let node = Stability::new(0.05, 4);
        let (level, stable) = eval(&node, &[5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0]);
        assert!(
            (level - 5.0).abs() < 1e-9,
            "the median absorbs one outlier, got {level}"
        );
        assert!(!stable, "one outlier breaks strict steady state");
    }

    /// Below `min_samples` the signal is never stable, however clean.
    #[test]
    fn reports_unstable_until_min_samples() {
        let node = Stability::new(0.05, 4);
        assert!(!eval(&node, &[5.0]).1);
        assert!(!eval(&node, &[5.0; 3]).1);
        assert!(eval(&node, &[5.0; 4]).1);
    }

    /// A level near zero still settles, thanks to the absolute floor.
    #[test]
    fn a_near_zero_level_still_settles() {
        let node = Stability::new(0.05, 4);
        let (level, stable) = eval(&node, &[0.0; 8]);
        assert!(stable);
        assert!(level.abs() < 1e-9);
    }

    /// An empty window has no level: both outputs are `None`, and so is
    /// `is_stable`'s verdict. An even window's median is the mean of its
    /// two middle values.
    #[test]
    fn empty_and_even_windows() {
        let node = Stability::new(0.05, 2);
        let mut out = [Value::F64(1.0), Value::Bool(true)];
        node.eval(&[window(&[])], &mut out);
        assert!(
            matches!(out, [Value::None, Value::None]),
            "an empty window answers None on both outputs, got {out:?}"
        );
        let verdict = IsStable::new(0.05, 2);
        let mut one = [Value::Bool(true)];
        verdict.eval(&[window(&[])], &mut one);
        assert!(matches!(one, [Value::None]), "got {one:?}");
        assert!((eval(&node, &[1.0, 4.0, 2.0, 3.0]).0 - 2.5).abs() < 1e-12);
    }

    /// `is_stable` is `stability`'s verdict, window by window.
    #[test]
    fn is_stable_is_the_verdict_of_stability() {
        let both = Stability::new(0.05, 4);
        let verdict = IsStable::new(0.05, 4);
        for w in [
            &[5.0; 8][..],
            &[0.0, 1.0, 3.0, 4.5, 5.0, 5.0, 5.0, 5.0],
            &[5.0; 3],
            &[0.0; 8],
        ] {
            let mut one = [Value::None];
            verdict.eval(&[window(w)], &mut one);
            assert_eq!(one[0], Value::Bool(eval(&both, w).1), "{w:?}");
        }
    }

    /// Both outputs come from the same window whichever is pulled first,
    /// and pulling them again returns the same values: the node keeps no
    /// history.
    #[test]
    fn both_outputs_read_one_window_in_any_order() {
        let mut k = polydat::dsl::compile::compile(
            "extern samples: vec_f64\n(level, stable) := stability(samples, 0.05, 4)",
            &polydat::dsl::compile::CompileOptions::default(),
        )
        .expect("compile");
        k.set_input("samples", window(&[5.0; 8]))
            .expect("write the window");
        assert_eq!(k.pull("stable"), Value::Bool(true));
        assert!((k.pull("level").as_f64() - 5.0).abs() < 1e-9);
        assert_eq!(k.pull("stable"), Value::Bool(true));
    }
}

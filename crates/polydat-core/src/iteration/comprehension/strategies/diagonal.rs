// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `Diagonal` / `Antidiagonal` strategies — comprehension_forms.md §3.6.
//!
//! Emits multi-indices in index-sum-ascending (or descending)
//! order: `(0,0,…), (0,…,1), (0,1,…,0), (1,0,…,0), …`
//! Discrete `Lattice` with ≥2 axes is the native shape;
//! 1-axis input is degenerate (collapses to Lex). Continuous
//! rejected.
//!
//! ## References
//!
//! - G. Cantor, "Ein Beitrag zur Mannigfaltigkeitslehre," *Crelle's
//!   Journal* 84 (1878), 242–258. The anti-diagonal enumeration of
//!   ℕ×ℕ by ascending coordinate sum (the construction underlying the
//!   Cantor pairing function) is exactly this strategy's order:
//!   tuples are grouped by `Σ index` and emitted Lex within a group.
//!   Cross-checked against the canonical 3×3 enumeration in
//!   `tests::diagonal_matches_cantor_enumeration_3x3`.

use super::{
    MultiIndex, Selection, Strategy, capped, index_fn_size, index_fn_supports_lookup,
    lex::lex_multi_indices,
};
use crate::iteration::comprehension::metadata::IndexFn;
use crate::iteration::comprehension::strategy::StrategyName;

/// Sort by sum of indices ascending, ties in lexicographic order.
pub struct Diagonal;

impl Strategy for Diagonal {
    fn name(&self) -> StrategyName {
        StrategyName::Diagonal
    }

    /// The walk visits positions by their index sum.
    fn selects_from_shape(&self) -> bool {
        true
    }

    fn accepts_input(&self, idx: Option<&IndexFn>) -> bool {
        match idx {
            None => false,
            Some(i) => !i.has_continuous_axis(),
        }
    }

    fn has_closed_form_for(&self, idx: &IndexFn) -> bool {
        matches!(idx, IndexFn::Lattice { .. })
    }

    fn select(
        &self,
        index_fn: &IndexFn,
        cardinality: u64,
        truncation: Option<u64>,
        _seed: Option<u64>,
    ) -> Result<Selection, String> {
        diagonal_selection(index_fn, cardinality, truncation, false)
    }
}

/// Sort by sum of indices descending.
pub struct Antidiagonal;

impl Strategy for Antidiagonal {
    fn name(&self) -> StrategyName {
        StrategyName::Antidiagonal
    }

    /// The walk visits positions by their index sum.
    fn selects_from_shape(&self) -> bool {
        true
    }

    fn accepts_input(&self, idx: Option<&IndexFn>) -> bool {
        match idx {
            None => false,
            Some(i) => !i.has_continuous_axis(),
        }
    }

    fn has_closed_form_for(&self, idx: &IndexFn) -> bool {
        matches!(idx, IndexFn::Lattice { .. })
    }

    fn select(
        &self,
        index_fn: &IndexFn,
        cardinality: u64,
        truncation: Option<u64>,
        _seed: Option<u64>,
    ) -> Result<Selection, String> {
        diagonal_selection(index_fn, cardinality, truncation, true)
    }
}

/// The diagonal walk over a lookup-capable `index_fn`, or the Lex
/// prefix of the positions otherwise. A walk that cannot be held is an
/// error naming the order and the count.
fn diagonal_selection(
    index_fn: &IndexFn,
    cardinality: u64,
    truncation: Option<u64>,
    descending: bool,
) -> Result<Selection, String> {
    if index_fn_supports_lookup(index_fn) {
        let mis = diagonal_multi_indices(index_fn, truncation, descending)?;
        Ok(Selection::from_multi_indices(index_fn, mis, cardinality))
    } else {
        Ok(Selection::Prefix(capped(truncation, cardinality)))
    }
}

/// The name of the order a walk runs for, in a refusal.
fn order_name(descending: bool) -> &'static str {
    if descending {
        "order antidiagonal"
    } else {
        "order diagonal"
    }
}

/// The first `truncation` multi-indices of the diagonal walk over
/// `idx` (ascending index sum, or descending), every one without a
/// truncation; an error when that many cannot be held.
pub(crate) fn diagonal_multi_indices(
    idx: &IndexFn,
    truncation: Option<u64>,
    descending: bool,
) -> Result<Vec<MultiIndex>, String> {
    let total = index_fn_size(idx);
    let n = match truncation {
        Some(t) => t.min(total),
        None => total,
    };

    let axis_sizes = match idx {
        IndexFn::Lattice { axis_sizes } => axis_sizes.clone(),
        // Non-Lattice: fall through to Lex (Diagonal in 1-D
        // is just Lex; multi-axis Modular / Lockstep /
        // Concatenation collapse to 1-D so the same applies).
        _ => return lex_multi_indices(idx, truncation, order_name(descending)),
    };

    diagonal_walk(&axis_sizes, n, descending)
}

/// The sum of the largest index of each axis, saturating: the index
/// sum of the lattice's last corner.
fn largest_sum(axis_sizes: &[u64]) -> u64 {
    axis_sizes
        .iter()
        .fold(0u64, |a, s| a.saturating_add(s.saturating_sub(1)))
}

fn diagonal_walk(axis_sizes: &[u64], n: u64, descending: bool) -> Result<Vec<MultiIndex>, String> {
    if axis_sizes.is_empty() {
        return Ok(Vec::new());
    }
    let max_sum = largest_sum(axis_sizes);

    let mut out: Vec<MultiIndex> =
        crate::derive_support::try_buffer_for(n, order_name(descending))?;
    let sums: Box<dyn Iterator<Item = u64>> = if descending {
        Box::new((0..=max_sum).rev())
    } else {
        Box::new(0..=max_sum)
    };

    for s in sums {
        enumerate_index_sum(
            axis_sizes,
            s,
            &mut Vec::with_capacity(axis_sizes.len()),
            &mut out,
            n as usize,
        );
        if out.len() as u64 >= n {
            break;
        }
    }
    Ok(out)
}

/// Push the multi-indices whose sum is `target_sum` in Lex order,
/// stopping once `out` holds `limit`: a diagonal is emitted in Lex
/// order, so its first `k` are a prefix of it.
fn enumerate_index_sum(
    axis_sizes: &[u64],
    target_sum: u64,
    current: &mut Vec<u64>,
    out: &mut Vec<MultiIndex>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    let dim = axis_sizes.len();
    // Every sum here is of indices whose total the walk reached as a
    // target, at most the saturated largest sum, so the additions
    // saturate rather than overflow on a lattice whose index sums pass
    // `u64`.
    let current_sum: u64 = current.iter().fold(0u64, |a, b| a.saturating_add(*b));
    if current.len() == dim {
        if current_sum == target_sum {
            out.push(current.clone());
        }
        return;
    }
    let max_after_this = largest_sum(&axis_sizes[current.len() + 1..]);

    let size = axis_sizes[current.len()];
    // The first value from which the later axes can still reach the
    // sum: starting there, not at zero, keeps a walk of the high sums
    // from scanning the axis to find it.
    let first = target_sum.saturating_sub(current_sum.saturating_add(max_after_this));
    for v in first..size {
        let new_sum = current_sum.saturating_add(v);
        if new_sum > target_sum {
            break;
        }
        current.push(v);
        enumerate_index_sum(axis_sizes, target_sum, current, out, limit);
        current.pop();
        if out.len() >= limit {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_2x2() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![2, 2],
        };
        let out = diagonal_multi_indices(&idx, None, false).unwrap();
        assert_eq!(out, vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]]);
    }

    #[test]
    fn diagonal_3x3_truncated() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![3, 3],
        };
        let out = diagonal_multi_indices(&idx, Some(4), false).unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(out[0], vec![0, 0]);
        assert_eq!(out[1], vec![0, 1]);
        assert_eq!(out[2], vec![1, 0]);
        assert_eq!(out[3], vec![0, 2]);
    }

    #[test]
    fn diagonal_matches_cantor_enumeration_3x3() {
        // Cantor's anti-diagonal enumeration of a 3×3 grid: group by
        // coordinate sum 0,1,2,3,4; Lex within each diagonal.
        //   Σ=0: (0,0)
        //   Σ=1: (0,1) (1,0)
        //   Σ=2: (0,2) (1,1) (2,0)
        //   Σ=3: (1,2) (2,1)
        //   Σ=4: (2,2)
        let idx = IndexFn::Lattice {
            axis_sizes: vec![3, 3],
        };
        let out = diagonal_multi_indices(&idx, None, false).unwrap();
        assert_eq!(
            out,
            vec![
                vec![0, 0],
                vec![0, 1],
                vec![1, 0],
                vec![0, 2],
                vec![1, 1],
                vec![2, 0],
                vec![1, 2],
                vec![2, 1],
                vec![2, 2],
            ]
        );
        // Defining property: coordinate sums are non-decreasing.
        let sums: Vec<u64> = out.iter().map(|mi| mi.iter().sum()).collect();
        assert!(
            sums.windows(2).all(|w| w[0] <= w[1]),
            "sums not monotone: {sums:?}"
        );
    }

    #[test]
    fn antidiagonal_2x2() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![2, 2],
        };
        let out = diagonal_multi_indices(&idx, None, true).unwrap();
        assert_eq!(out, vec![vec![1, 1], vec![0, 1], vec![1, 0], vec![0, 0]]);
    }

    #[test]
    fn diagonal_3d_first_few() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![3, 3, 3],
        };
        let out = diagonal_multi_indices(&idx, Some(4), false).unwrap();
        assert_eq!(out[0], vec![0, 0, 0]);
        assert_eq!(out[1], vec![0, 0, 1]);
        assert_eq!(out[2], vec![0, 1, 0]);
        assert_eq!(out[3], vec![1, 0, 0]);
    }

    #[test]
    fn rejects_continuous() {
        use crate::iteration::comprehension::cardinality::{Interval, ProductMeasure};
        let cont = IndexFn::Continuous {
            intervals: vec![Interval::closed(0.0, 1.0)],
            measure: ProductMeasure::Uniform,
        };
        assert!(!Diagonal.accepts_input(Some(&cont)));
        assert!(!Antidiagonal.accepts_input(Some(&cont)));
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `Halton` strategy — comprehension_forms.md §3.6.
//!
//! Low-discrepancy sequence. For K-D, uses the first K primes
//! as bases; the i-th Halton point is `(phi_2(i), phi_3(i),
//! phi_5(i), …)` where `phi_b(i)` is the radical-inverse of i
//! in base b — i.e., write i in base b, reverse the digits, and
//! interpret as a fractional value in `[0, 1)`.
//!
//! Native to continuous K-D boxes (the canonical use case per
//! §3.6). Over discrete inputs, the continuous draws are
//! discretized to integer multi-indices.
//!
//! ## Over a discrete input the order never repeats a tuple
//!
//! A point of the sequence falls in one cell of the input's lattice,
//! and the sequence returns to cells before it has been to all of
//! them. The order is the cells in the order the sequence **first
//! visits** them: `halton/n` is `n` distinct tuples, and the
//! untruncated order is every tuple exactly once, a permutation of the
//! input (comprehension_forms.md §3.6, §7.5 N2). The walk of the
//! sequence is bounded by the count asked for, and cells it has not
//! reached by then follow in ascending order
//! (`strategies::first_visits`), so a truncated order
//! costs its count whatever the size of the input.
//!
//! ## References
//!
//! - J. H. Halton, "On the efficiency of certain quasi-random
//!   sequences of points in evaluating multi-dimensional integrals,"
//!   *Numerische Mathematik* 2 (1960), 84–90.
//!   doi:[10.1007/BF01386213](https://doi.org/10.1007/BF01386213).
//!   Defines the K-D sequence as the radical inverses in the first K
//!   prime bases.
//! - J. G. van der Corput, "Verteilungsfunktionen I & II," *Proc.
//!   Akad. Wet. Amsterdam* 38 (1935), 813–821, 1058–1066. The base-`b`
//!   radical-inverse `radical_inverse` is the van der Corput
//!   sequence; Halton is its multi-base generalization.
//! - The canonical base-2 van der Corput prefix is
//!   `1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8, …` (digit-reversal of the
//!   naturals), cross-checked in `tests::van_der_corput_base2_published_prefix`.

use super::{
    MultiIndex, Selection, Strategy, first_visits, index_fn_dim, index_fn_size,
    index_fn_supports_lookup,
};
use crate::iteration::comprehension::metadata::IndexFn;
use crate::iteration::comprehension::strategy::StrategyName;

/// The Halton low-discrepancy sequence.
pub struct Halton;

const PRIMES: &[u64] = &[2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];

/// Radical-inverse of `i` in base `b` — `phi_b(i)` in `[0, 1)`.
/// The standard van der Corput / Halton building block.
fn radical_inverse(mut i: u64, base: u64) -> f64 {
    let mut result = 0.0f64;
    let mut f = 1.0f64 / base as f64;
    while i > 0 {
        let digit = i % base;
        result += digit as f64 * f;
        i /= base;
        f /= base as f64;
    }
    result
}

/// K-D Halton point at index `i`. Returns a vector of K floats
/// in `[0, 1)` using the first K primes as bases.
fn halton_point(i: u64, dim: usize) -> Vec<f64> {
    (0..dim)
        .map(|k| radical_inverse(i, PRIMES[k.min(PRIMES.len() - 1)]))
        .collect()
}

impl Strategy for Halton {
    fn name(&self) -> StrategyName {
        StrategyName::Halton
    }

    /// The sequence samples the index space.
    fn selects_from_shape(&self) -> bool {
        true
    }

    fn accepts_input(&self, idx: Option<&IndexFn>) -> bool {
        idx.is_some()
    }

    fn has_closed_form_for(&self, _idx: &IndexFn) -> bool {
        true
    }

    fn select(
        &self,
        index_fn: &IndexFn,
        cardinality: u64,
        truncation: Option<u64>,
        _seed: Option<u64>,
    ) -> Result<Selection, String> {
        if index_fn_supports_lookup(index_fn) {
            let mis = try_halton_multi_indices(index_fn, truncation)?;
            Ok(Selection::from_multi_indices(index_fn, mis, cardinality))
        } else {
            Ok(Selection::Positions(naive_halton_positions(
                cardinality,
                truncation,
            )?))
        }
    }
}

/// A base-2 Halton order of `0..total` positions, as one axis: the
/// order over a one-axis lattice of that length.
fn naive_halton_positions(total: u64, truncation: Option<u64>) -> Result<Vec<u64>, String> {
    let axis = IndexFn::Lattice {
        axis_sizes: vec![total],
    };
    Ok(try_halton_multi_indices(&axis, truncation)?
        .into_iter()
        .map(|mi| mi[0])
        .collect())
}

/// The multi-indices of a Halton order over `idx`, `truncation` of
/// them.
///
/// Over a discrete input they are distinct cells, in the order the
/// sequence first visits them, and every cell of the input when there
/// is no truncation or it is at least the input's size: a permutation
/// of the input (comprehension_forms.md §3.6, §7.5 N2). The sequence's
/// points land in a cell already visited before every cell has been,
/// and such a point is skipped; cells the sequence has not reached
/// after `max(8·n, 256)` points follow in ascending order
/// ([`first_visits`], which gives the bound and why it terminates in
/// `O(n)` whatever the input's size).
///
/// Over a continuous or hybrid input they are the sequence's first
/// `truncation` points, one per draw, none skipped.
///
/// The tests' form of [`try_halton_multi_indices`], for counts that
/// are held.
#[cfg(test)]
pub(crate) fn halton_multi_indices(idx: &IndexFn, truncation: Option<u64>) -> Vec<MultiIndex> {
    try_halton_multi_indices(idx, truncation).unwrap_or_else(|e| panic!("{e}"))
}

/// [`halton_multi_indices`], refusing a draw count that cannot be
/// held. Over a continuous space the count is the order's own
/// (`order halton/16`), straight from the spec text, and this is the
/// form the runtime's sampler calls.
pub(crate) fn try_halton_multi_indices(
    idx: &IndexFn,
    truncation: Option<u64>,
) -> Result<Vec<MultiIndex>, String> {
    let dim = index_fn_dim(idx);
    if dim == 0 {
        return Ok(Vec::new());
    }
    let total = index_fn_size(idx);
    // A continuous space has no tuple count, so the truncation is the
    // number of draws; an empty discrete input has nothing to draw.
    let n = match (truncation, total) {
        (Some(t), 0) if idx.has_continuous_axis() => t,
        (_, 0) => return Ok(Vec::new()),
        (Some(t), tot) => t.min(tot),
        (None, tot) => tot,
    };
    if n == 0 {
        return Ok(Vec::new());
    }

    let axis_sizes = axis_sizes_for(idx, dim);
    let cell_at = |i: u64| halton_point_to_multi_index(&halton_point(i, dim), &axis_sizes, idx);
    if matches!(idx, IndexFn::Continuous { .. } | IndexFn::Hybrid { .. }) {
        // A sampled point is a draw, not a cell of a lattice: each of
        // the first `n` points is emitted.
        let mut out = crate::derive_support::try_buffer_for(n, "order halton")?;
        out.extend((1..=n).map(cell_at));
        return Ok(out);
    }
    first_visits(&axis_sizes, n, "order halton", cell_at)
}

fn axis_sizes_for(idx: &IndexFn, dim: usize) -> Vec<u64> {
    match idx {
        IndexFn::Lattice { axis_sizes } => axis_sizes.clone(),
        IndexFn::Modular { .. } => vec![index_fn_size(idx)],
        IndexFn::Lockstep { length } => vec![*length],
        IndexFn::Concatenation { .. } => vec![index_fn_size(idx)],
        IndexFn::Continuous { .. } => vec![u64::MAX; dim],
        IndexFn::Hybrid {
            discrete_axes,
            continuous_axes,
            ..
        } => {
            let mut s = discrete_axes.clone();
            s.extend(continuous_axes.iter().map(|_| u64::MAX));
            s
        }
    }
}

fn halton_point_to_multi_index(pt: &[f64], axis_sizes: &[u64], idx: &IndexFn) -> MultiIndex {
    match idx {
        IndexFn::Continuous { .. } => pt
            .iter()
            .map(|f| (f * (1u64 << 53) as f64) as u64)
            .collect(),
        IndexFn::Hybrid { discrete_axes, .. } => {
            let mut mi = Vec::with_capacity(pt.len());
            for (i, f) in pt.iter().enumerate() {
                if i < discrete_axes.len() {
                    let size = discrete_axes[i];
                    let v = (f * size as f64).floor() as u64;
                    mi.push(v.min(size.saturating_sub(1)));
                } else {
                    mi.push((f * (1u64 << 53) as f64) as u64);
                }
            }
            mi
        }
        _ => pt
            .iter()
            .zip(axis_sizes.iter())
            .map(|(f, size)| {
                let v = (f * *size as f64).floor() as u64;
                v.min(size.saturating_sub(1))
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radical_inverse_base_2_known_values() {
        assert!((radical_inverse(1, 2) - 0.5).abs() < 1e-12);
        assert!((radical_inverse(2, 2) - 0.25).abs() < 1e-12);
        assert!((radical_inverse(3, 2) - 0.75).abs() < 1e-12);
        assert!((radical_inverse(4, 2) - 0.125).abs() < 1e-12);
    }

    #[test]
    fn van_der_corput_base2_published_prefix() {
        // The published base-2 van der Corput sequence (Halton 1960
        // §2; the digit-reversal of 1,2,3,…): 1/2, 1/4, 3/4, 1/8,
        // 5/8, 3/8, 7/8, 1/16, …
        let expected = [
            1.0 / 2.0,
            1.0 / 4.0,
            3.0 / 4.0,
            1.0 / 8.0,
            5.0 / 8.0,
            3.0 / 8.0,
            7.0 / 8.0,
            1.0 / 16.0,
        ];
        for (k, want) in expected.iter().enumerate() {
            let got = radical_inverse(k as u64 + 1, 2);
            assert!(
                (got - want).abs() < 1e-12,
                "phi_2({}) = {got}, want {want}",
                k + 1
            );
        }
    }

    #[test]
    fn van_der_corput_base3_published_prefix() {
        // Base-3 van der Corput: 1/3, 2/3, 1/9, 4/9, 7/9, 2/9, …
        let expected = [
            1.0 / 3.0,
            2.0 / 3.0,
            1.0 / 9.0,
            4.0 / 9.0,
            7.0 / 9.0,
            2.0 / 9.0,
        ];
        for (k, want) in expected.iter().enumerate() {
            let got = radical_inverse(k as u64 + 1, 3);
            assert!(
                (got - want).abs() < 1e-12,
                "phi_3({}) = {got}, want {want}",
                k + 1
            );
        }
    }

    #[test]
    fn radical_inverse_base_3_known_values() {
        assert!((radical_inverse(1, 3) - 1.0 / 3.0).abs() < 1e-12);
        assert!((radical_inverse(2, 3) - 2.0 / 3.0).abs() < 1e-12);
        assert!((radical_inverse(3, 3) - 1.0 / 9.0).abs() < 1e-12);
    }

    #[test]
    fn halton_point_2d_first_few() {
        let pt = halton_point(1, 2);
        assert!((pt[0] - 0.5).abs() < 1e-12);
        assert!((pt[1] - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn halton_multi_indices_lattice() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![10, 10],
        };
        let out = halton_multi_indices(&idx, Some(5));
        assert_eq!(out.len(), 5);
        for mi in &out {
            assert!(mi[0] < 10);
            assert!(mi[1] < 10);
        }
        let mut seen = std::collections::HashSet::new();
        for mi in &out {
            assert!(seen.insert(mi.clone()));
        }
    }

    #[test]
    fn halton_multi_indices_continuous() {
        use crate::iteration::comprehension::cardinality::{Interval, ProductMeasure};
        let idx = IndexFn::Continuous {
            intervals: vec![Interval::closed(0.0, 1.0), Interval::closed(0.0, 1.0)],
            measure: ProductMeasure::Uniform,
        };
        let out = halton_multi_indices(&idx, Some(100));
        assert_eq!(out.len(), 100);
        for mi in &out {
            assert_eq!(mi.len(), 2);
        }
    }

    #[test]
    fn deterministic() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![100, 100],
        };
        let a = halton_multi_indices(&idx, Some(20));
        let b = halton_multi_indices(&idx, Some(20));
        assert_eq!(a, b);
    }

    /// The cells the sequence's points `1..=points` fall in over the
    /// lattice `axis_sizes`, each at its first visit.
    fn sequence_first_visits(axis_sizes: &[u64], points: u64) -> Vec<MultiIndex> {
        let idx = IndexFn::Lattice {
            axis_sizes: axis_sizes.to_vec(),
        };
        let mut seen = std::collections::HashSet::new();
        (1..=points)
            .map(|i| {
                halton_point_to_multi_index(&halton_point(i, axis_sizes.len()), axis_sizes, &idx)
            })
            .filter(|mi| seen.insert(mi.clone()))
            .collect()
    }

    /// Over a lattice the sequence covers, the order is the sequence's
    /// own: each cell where a point first lands in it, and a truncated
    /// order is a prefix of the untruncated one.
    #[test]
    fn a_covered_lattice_is_ordered_by_first_visit() {
        for axis_sizes in [
            vec![7],
            vec![4, 9],
            vec![3, 5],
            vec![2, 3, 5],
            vec![4, 6, 9],
        ] {
            let total: u64 = axis_sizes.iter().product();
            let idx = IndexFn::Lattice {
                axis_sizes: axis_sizes.to_vec(),
            };
            let whole = halton_multi_indices(&idx, None);
            assert_eq!(whole.len() as u64, total, "{axis_sizes:?}");
            assert_eq!(
                whole,
                sequence_first_visits(&axis_sizes, total * 8),
                "{axis_sizes:?}"
            );
            for n in 0..=total {
                assert_eq!(
                    halton_multi_indices(&idx, Some(n)),
                    whole[..n as usize],
                    "{axis_sizes:?} halton/{n}"
                );
            }
        }
    }

    /// Over a lattice the sequence does not cover within its walk, the
    /// cells it reaches keep their first-visit order and the cells it
    /// misses follow in ascending order, so every cell is emitted once.
    #[test]
    fn an_uncovered_lattice_is_completed_in_ascending_order() {
        let axis_sizes = [2u64; 11];
        let idx = IndexFn::Lattice {
            axis_sizes: axis_sizes.to_vec(),
        };
        let reached = sequence_first_visits(&axis_sizes, 2048 * 8);
        assert_eq!(reached.len(), 2046, "the walk leaves cells unvisited");
        let whole = halton_multi_indices(&idx, None);
        assert_eq!(whole.len(), 2048);
        assert_eq!(whole[..reached.len()], reached);
        let missed = &whole[reached.len()..];
        assert!(missed.is_sorted(), "{missed:?}");
        let set: std::collections::HashSet<&MultiIndex> = whole.iter().collect();
        assert_eq!(set.len(), 2048);
    }
}

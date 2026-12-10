// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `Shells` strategy — comprehension_forms.md §3.6.
//!
//! Emits multi-indices stratified by concentric shells around
//! the lattice center, outermost first. A "shell" is the set
//! of multi-indices at Chebyshev distance `d` from the center
//! (max-norm). Discrete `Lattice` is the native shape;
//! continuous rejected per §3.6 ("ill-defined without
//! discretization parameter").
//!
//! Emission within a shell uses Lex order as tiebreak so the
//! walk is fully deterministic.
//!
//! ## References
//!
//! - The shell metric is the Chebyshev / L∞ (max-norm) distance,
//!   named for P. L. Chebyshev; see e.g. M. M. Deza & E. Deza,
//!   *Encyclopedia of Distances*, 4th ed., Springer (2016), §1.1.
//!   A "shell" is the set of points at a fixed L∞ distance from the
//!   centre — the square (hyper-cube) ring at radius `d`. This
//!   differs from [`super::extrema`], whose strata are by *interior
//!   count* (k-faces), not a distance. Outermost-first ordering and
//!   the shell metric are cross-checked in
//!   `tests::shells_are_chebyshev_strata_outermost_first`.

use super::{
    MultiIndex, Selection, Strategy, capped, index_fn_size, index_fn_supports_lookup,
    lex::lex_multi_indices,
};
use crate::iteration::comprehension::metadata::IndexFn;
use crate::iteration::comprehension::strategy::StrategyName;

/// Concentric L-infinity shells around the lattice center, outermost
/// first. That is the one origin the strategy has (`outer` in the
/// text form `shells(origin=outer)`); the grammar refuses any other.
pub struct Shells;

impl Strategy for Shells {
    fn name(&self) -> StrategyName {
        StrategyName::Shells
    }

    /// The shells are distances in the index space.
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
        if index_fn_supports_lookup(index_fn) {
            let mis = shells_multi_indices(index_fn, truncation)?;
            Ok(Selection::from_multi_indices(index_fn, mis, cardinality))
        } else {
            Ok(Selection::Prefix(capped(truncation, cardinality)))
        }
    }
}

/// The first `truncation` multi-indices of the shell walk over `idx`,
/// every one without a truncation: the shells around the lattice
/// center from the outermost in, each in Lex order.
///
/// The walk is bounded by the count. A shell is the multi-indices at
/// one Chebyshev (L∞) distance from the center, measured in doubled
/// coordinates, `|2·v − (size − 1)|`, so a half-integer center needs no
/// float. Each shell is walked in Lex order directly, visiting only
/// values that can still complete a multi-index of that shell, and the
/// walk stops at the count, so `shells/4` over a product of 10^10
/// tuples costs its 4 multi-indices. A count that cannot be held, such
/// as the whole of that product, is an error naming the order and the
/// count, before anything is walked.
pub(crate) fn shells_multi_indices(
    idx: &IndexFn,
    truncation: Option<u64>,
) -> Result<Vec<MultiIndex>, String> {
    let total = index_fn_size(idx);
    let n = match truncation {
        Some(t) => t.min(total),
        None => total,
    };

    let axis_sizes = match idx {
        IndexFn::Lattice { axis_sizes } => axis_sizes.clone(),
        _ => return lex_multi_indices(idx, truncation, "order shells"),
    };

    if axis_sizes.is_empty() || n == 0 {
        return Ok(Vec::new());
    }

    let mut out: Vec<MultiIndex> = crate::derive_support::try_buffer_for(n, "order shells")?;
    // The doubled distance of the outermost shell is the largest
    // `size − 1`; every shell key from there down is walked, an empty
    // one emitting nothing.
    let outermost = axis_sizes.iter().map(|s| s - 1).max().unwrap_or(0);
    let mut current = Vec::with_capacity(axis_sizes.len());
    for key in (0..=outermost).rev() {
        if out.len() as u64 >= n {
            break;
        }
        let shell = Shell::new(&axis_sizes, key);
        shell.walk(&mut current, false, n, &mut out);
    }
    Ok(out)
}

/// One shell of a lattice: the multi-indices whose doubled Chebyshev
/// distance from the center, `max |2·v_i − (size_i − 1)|`, is `key`.
struct Shell<'a> {
    axis_sizes: &'a [u64],
    key: u64,
    /// For each axis from position `i` on, whether some later axis (at
    /// or after `i`) has a value at exactly the shell's distance.
    reaches_from: Vec<bool>,
    /// For each axis from position `i` on, whether every axis at or
    /// after `i` has a value within the shell's distance.
    fits_from: Vec<bool>,
}

impl<'a> Shell<'a> {
    fn new(axis_sizes: &'a [u64], key: u64) -> Self {
        let dim = axis_sizes.len();
        let mut reaches_from = vec![false; dim + 1];
        let mut fits_from = vec![true; dim + 1];
        for axis in (0..dim).rev() {
            let size = axis_sizes[axis];
            reaches_from[axis] = reaches_from[axis + 1] || !exact(size, key).is_empty();
            fits_from[axis] = fits_from[axis + 1] && within(size, key).is_some();
        }
        Self {
            axis_sizes,
            key,
            reaches_from,
            fits_from,
        }
    }

    /// Push the shell's multi-indices that extend `current`, in Lex
    /// order, until `out` holds `n`. `reached` says whether an axis of
    /// `current` already lies at the shell's distance.
    fn walk(&self, current: &mut Vec<u64>, reached: bool, n: u64, out: &mut Vec<MultiIndex>) {
        let axis = current.len();
        if axis == self.axis_sizes.len() {
            if reached {
                out.push(current.clone());
            }
            return;
        }
        if !self.fits_from[axis] || !(reached || self.reaches_from[axis]) {
            return;
        }
        let size = self.axis_sizes[axis];
        let Some((lo, hi)) = within(size, self.key) else {
            return;
        };
        let at_key = exact(size, self.key);
        // While no axis so far is at the distance and none after this
        // one can be, only this axis's values at the distance lead to a
        // multi-index of the shell; otherwise every value within it does.
        if reached || self.reaches_from[axis + 1] {
            for v in lo..=hi {
                if out.len() as u64 >= n {
                    return;
                }
                current.push(v);
                self.walk(current, reached || at_key.contains(&v), n, out);
                current.pop();
            }
        } else {
            for v in at_key {
                if out.len() as u64 >= n {
                    return;
                }
                current.push(v);
                self.walk(current, true, n, out);
                current.pop();
            }
        }
    }
}

/// The values of an axis of `size` whose doubled distance from its
/// center, `|2·v − (size − 1)|`, is at most `key`, as an inclusive
/// range; `None` when there are none.
fn within(size: u64, key: u64) -> Option<(u64, u64)> {
    if size == 0 {
        return None;
    }
    let last = size - 1;
    // 2·v ≥ last − key and 2·v ≤ last + key.
    let lo = last.saturating_sub(key).div_ceil(2);
    let hi = ((u128::from(last) + u128::from(key)) / 2).min(u128::from(last)) as u64;
    (lo <= hi).then_some((lo, hi))
}

/// The values of an axis of `size` whose doubled distance from its
/// center is exactly `key`, ascending: none, one (the center itself
/// when `key` is 0), or two.
fn exact(size: u64, key: u64) -> Vec<u64> {
    if size == 0 || key > size - 1 {
        return Vec::new();
    }
    let last = size - 1;
    // The sum is taken in `u128`: both terms may be near `u64::MAX`.
    let sum = u128::from(last) + u128::from(key);
    if sum % 2 != 0 {
        return Vec::new();
    }
    let low = (last - key) / 2;
    let high = (sum / 2) as u64;
    if low == high {
        vec![low]
    } else {
        vec![low, high]
    }
}

/// The Chebyshev distance of `mi` from `center`, for the tests'
/// reference ordering.
#[cfg(test)]
fn chebyshev_distance(mi: &[u64], center: &[f64]) -> f64 {
    mi.iter()
        .zip(center.iter())
        .map(|(c, ctr)| ((*c as f64) - ctr).abs())
        .fold(0.0f64, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shells_3x3() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![3, 3],
        };
        let out = shells_multi_indices(&idx, None).unwrap();
        assert_eq!(out.len(), 9);
        // Center (1,1) is innermost.
        assert_eq!(out[8], vec![1, 1]);
    }

    #[test]
    fn shells_outermost_first_for_5x5() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![5, 5],
        };
        let out = shells_multi_indices(&idx, Some(4)).unwrap();
        for mi in &out {
            let chebyshev = chebyshev_distance(mi, &[2.0, 2.0]);
            assert!(
                (chebyshev - 2.0).abs() < 1e-9,
                "expected distance 2.0, got {chebyshev:?}"
            );
        }
    }

    #[test]
    fn shells_are_chebyshev_strata_outermost_first() {
        // 5×5 about centre (2,2): three L∞ shells — radius 2 (the 16
        // boundary points), radius 1 (the 8-point inner ring), radius
        // 0 (the centre). The full walk visits them outermost-first,
        // so Chebyshev distance is monotonically non-increasing.
        let idx = IndexFn::Lattice {
            axis_sizes: vec![5, 5],
        };
        let out = shells_multi_indices(&idx, None).unwrap();
        assert_eq!(out.len(), 25);
        let dists: Vec<f64> = out
            .iter()
            .map(|mi| chebyshev_distance(mi, &[2.0, 2.0]))
            .collect();
        assert!(
            dists.windows(2).all(|w| w[0] >= w[1] - 1e-9),
            "shell distances not outermost-first: {dists:?}"
        );
        // Exactly three distinct radii {2,1,0} with the documented
        // populations 16 / 8 / 1.
        let r2 = dists.iter().filter(|d| (**d - 2.0).abs() < 1e-9).count();
        let r1 = dists.iter().filter(|d| (**d - 1.0).abs() < 1e-9).count();
        let r0 = dists.iter().filter(|d| **d < 1e-9).count();
        assert_eq!((r2, r1, r0), (16, 8, 1));
    }

    /// The bounded walk is the reference order: every multi-index of
    /// the lattice bucketed by Chebyshev distance, outermost first,
    /// Lex within a shell. Checked on every lattice of up to three
    /// axes of sizes 1 to 5, whole and at every prefix.
    #[test]
    fn the_bounded_walk_is_the_reference_order() {
        fn reference(axis_sizes: &[u64]) -> Vec<MultiIndex> {
            let centers: Vec<f64> = axis_sizes.iter().map(|s| (*s as f64 - 1.0) / 2.0).collect();
            let mut all: Vec<MultiIndex> = vec![vec![]];
            for &size in axis_sizes {
                all = all
                    .into_iter()
                    .flat_map(|p| {
                        (0..size).map(move |v| {
                            let mut q = p.clone();
                            q.push(v);
                            q
                        })
                    })
                    .collect();
            }
            all.sort_by(|a, b| {
                let da = (chebyshev_distance(a, &centers) * 2.0).round() as i64;
                let db = (chebyshev_distance(b, &centers) * 2.0).round() as i64;
                db.cmp(&da).then_with(|| a.cmp(b))
            });
            all
        }
        let mut lattices: Vec<Vec<u64>> = Vec::new();
        for a in 1..=5 {
            lattices.push(vec![a]);
            for b in 1..=5 {
                lattices.push(vec![a, b]);
                for c in 1..=5 {
                    lattices.push(vec![a, b, c]);
                }
            }
        }
        for axis_sizes in lattices {
            let idx = IndexFn::Lattice {
                axis_sizes: axis_sizes.clone(),
            };
            let want = reference(&axis_sizes);
            assert_eq!(
                shells_multi_indices(&idx, None).unwrap(),
                want,
                "{axis_sizes:?}"
            );
            for n in 0..want.len() as u64 {
                assert_eq!(
                    shells_multi_indices(&idx, Some(n)).unwrap(),
                    want[..n as usize],
                    "{axis_sizes:?} /{n}"
                );
            }
        }
    }

    /// `shells/n` over a product of 10^10 tuples walks its `n`
    /// multi-indices, and the whole of such a product, which cannot be
    /// held, is an error naming the order and the count, not an abort.
    #[test]
    fn a_huge_lattice_walks_its_count_or_refuses_the_whole() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![100_000, 100_000],
        };
        let out = shells_multi_indices(&idx, Some(4)).unwrap();
        assert_eq!(out, vec![vec![0, 0], vec![0, 1], vec![0, 2], vec![0, 3]]);
        let huge = IndexFn::Lattice {
            axis_sizes: vec![1 << 32, 1 << 31],
        };
        let err = shells_multi_indices(&huge, None).unwrap_err();
        assert!(
            err.contains("order shells") && err.contains(&(1u64 << 63).to_string()),
            "{err}"
        );
    }

    #[test]
    fn rejects_continuous() {
        use crate::iteration::comprehension::cardinality::{Interval, ProductMeasure};
        let cont = IndexFn::Continuous {
            intervals: vec![Interval::closed(0.0, 1.0)],
            measure: ProductMeasure::Uniform,
        };
        assert!(!Shells.accepts_input(Some(&cont)));
    }
}

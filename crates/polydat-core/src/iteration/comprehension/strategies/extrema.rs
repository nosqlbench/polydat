// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `Extrema` strategy — comprehension_forms.md §3.6.
//!
//! Enumerates the whole index space of a discrete `Lattice`,
//! stratified by *interior count* — the number of axes whose
//! index is not at `0` or `len-1`. Stratum 0 is the 2^N corners,
//! stratum 1 the edges, stratum 2 the faces, …, stratum N the
//! single all-interior point. Strata are emitted corners-first,
//! Lex within a stratum; `/N` keeps the first N complete strata.
//! See `extrema_multi_indices`.
//!
//! - Discrete `Lattice` with N≥2 axes is the native shape; 1-D
//!   collapses to `{first, last}` (degenerate).
//! - A continuous box contributes two ends per axis, and a hybrid its
//!   discrete axes beside them (§10.2 R2): the runtime's sampler
//!   draws the strata through `extrema_multi_indices` and carries each
//!   continuous code onto its interval's end.
//! - Over a filter, the strata keep only the survivors, a stratum no
//!   survivor is in is dropped, and `/N` keeps the first N strata that
//!   remain (§5 V5, [`Strategy::select_surviving`]).
//!
//! **Truncation is by complete strata, never mid-stratum.** Every
//! corner of a hypercube has interior count 0, so all
//! `2^N` corners form a *single* stratum. Consequently `extrema/1` is
//! the whole corner set, and `extrema/N` for any `N ≥ 1` yields all of
//! it — the `/N` selects strata, and partial counts within a
//! stratum are not a meaningful subset (use `lex/N` /
//! `halton/N` / `sobol/N` for count subsampling, `shells/N` for
//! concentric-shell depth). See `take_n_strata`.

use super::{
    MultiIndex, Selection, Strategy, capped, index_fn_dim, index_fn_size, index_fn_supports_lookup,
    multi_index_to_flat,
};
use crate::iteration::comprehension::metadata::{IndexFn, cycle_length};
use crate::iteration::comprehension::strategy::StrategyName;

/// All extrema first, stratified by how many indices are interior.
pub struct Extrema;

impl Strategy for Extrema {
    fn name(&self) -> StrategyName {
        StrategyName::Extrema
    }

    /// The strata are of the index space's faces.
    fn selects_from_shape(&self) -> bool {
        true
    }

    fn accepts_input(&self, idx: Option<&IndexFn>) -> bool {
        // Per §3.6: discrete Lattice (any axis count;
        // 1-axis is degenerate but defined) OR continuous box.
        // Lockstep / Modular / Concatenation also accepted as
        // degenerate forms (per V4's per-strategy table).
        idx.is_some()
    }

    fn has_closed_form_for(&self, idx: &IndexFn) -> bool {
        matches!(
            idx,
            IndexFn::Lattice { .. } | IndexFn::Continuous { .. } | IndexFn::Hybrid { .. }
        )
    }
    fn select(
        &self,
        index_fn: &IndexFn,
        cardinality: u64,
        truncation: Option<u64>,
        _seed: Option<u64>,
    ) -> Result<Selection, String> {
        // Always go through the indexed path when the input
        // supports lookup — Extrema's correctness over a 1-D
        // Lattice (giving {first, last}) and over a multi-axis
        // Lattice (giving the 2^N corners) both come from the
        // indexed form.
        if index_fn_supports_lookup(index_fn) {
            let mis = extrema_multi_indices(index_fn, truncation)?;
            Ok(Selection::from_multi_indices(index_fn, mis, cardinality))
        } else {
            // Continuous / Hybrid: no pre-materialized tuples exist,
            // and the runtime samples them through
            // `extrema_multi_indices` before selection is reached. A
            // caller that still arrives here gets the first and last
            // positions, then the rest in order.
            Ok(Selection::Positions(naive_extrema_positions(
                cardinality,
                truncation,
            )?))
        }
    }

    /// The strata of the whole index space with only the survivors kept
    /// in each; a stratum no survivor is in is dropped, and the
    /// truncation keeps the first `n` strata that remain. `extrema/1`
    /// over a filter is the most extreme stratum any survivor is in,
    /// never empty while anything survives.
    fn select_surviving(
        &self,
        index_fn: &IndexFn,
        cardinality: u64,
        truncation: Option<u64>,
        seed: Option<u64>,
        survivors: &[u64],
    ) -> Result<Selection, String> {
        if !index_fn_supports_lookup(index_fn) || index_fn_dim(index_fn) == 0 {
            return super::surviving_in_rank(
                &|count| self.select(index_fn, cardinality, count, seed),
                cardinality,
                truncation,
                survivors,
            );
        }
        // Every stratum, in order, with only the survivors kept; the
        // filter's input was tested tuple by tuple, so the whole space
        // is what the filter already held.
        let axis_sizes = extrema_axis_sizes(index_fn);
        let mut kept: Vec<(u64, MultiIndex)> =
            crate::derive_support::try_buffer_for(survivors.len() as u64, "order extrema")?;
        for stratum in 0..=axis_sizes.len() as u64 {
            walk_stratum(&axis_sizes, stratum, &mut |mi| {
                if multi_index_to_flat(index_fn, mi)
                    .is_some_and(|p| survivors.binary_search(&(p as u64)).is_ok())
                {
                    kept.push((stratum, mi.to_vec()));
                }
            });
        }
        Ok(Selection::from_multi_indices(
            index_fn,
            take_n_strata(kept, truncation),
            cardinality,
        ))
    }
}

/// The first and last of `0..total`, then the positions between; an
/// error when they cannot be held.
fn naive_extrema_positions(total: u64, truncation: Option<u64>) -> Result<Vec<u64>, String> {
    let n = capped(truncation, total);
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![0]);
    }
    let mut out = crate::derive_support::try_buffer_for(n, "order extrema")?;
    out.push(0);
    out.push(total - 1);
    out.extend((1..total - 1).take((n - 2) as usize));
    Ok(out)
}

/// Extrema multi-indices over `idx`. Public to crate for tests.
///
/// Tuples are grouped into **strata by *interior
/// count*** — the number of axes whose index is NOT at `0` or
/// `len-1` (i.e. not at an extreme value). Stratum 0 = corners
/// (all-extreme), 1 = edges (one interior axis), 2 = faces (two),
/// …, N = the single all-interior point. Strata are emitted
/// corners-first (interior count ascending), Lex within a stratum;
/// `/N` keeps the first N strata (comprehension_forms.md §3.6).
///
/// This is a *combinatorial-shell* (k-face) decomposition of the
/// index hypercube, not a metric one — it depends only on how many
/// axes sit on a boundary, never on a distance. It is the standard
/// k-faces stratification of an N-cube: an N-cube has
/// `C(N,k)·2^(N-k)` k-faces, and here a value list of size `s`
/// contributes `s-2` interior positions to each interior axis. See
/// the n-cube face lattice (Coxeter, *Regular Polytopes*, 3rd ed.,
/// 1973, §7.2; <https://en.wikipedia.org/wiki/Hypercube>); the test
/// `a_3x3x3_lattice_strata_are_corners_edges_faces_then_interior`
/// works the 3×3×3 case.
///
/// The strata kept are counted in closed form before any is walked,
/// and each kept stratum is walked directly, so `extrema/1` over a
/// product of 10^10 tuples costs its `2^N` corners, not the product.
/// When the kept strata hold more multi-indices than can be held, the
/// error names the order and their count, and nothing is enumerated.
pub(crate) fn extrema_multi_indices(
    idx: &IndexFn,
    truncation: Option<u64>,
) -> Result<Vec<MultiIndex>, String> {
    if index_fn_dim(idx) == 0 {
        return Ok(Vec::new());
    }
    extrema_strata(&extrema_axis_sizes(idx), truncation)
}

/// Every supported index shape as a list of per-axis sizes. The 1-D-like
/// forms (Lockstep / Modular / Concatenation) are a single axis of
/// `length`, over which `multi_index_to_flat` maps `[i] -> i`.
/// Continuous / Hybrid give each continuous axis its 2 endpoints, so
/// those axes are always at an extreme (interior count 0 — corners).
fn extrema_axis_sizes(idx: &IndexFn) -> Vec<u64> {
    match idx {
        IndexFn::Lattice { axis_sizes } => axis_sizes.clone(),
        IndexFn::Continuous { intervals, .. } => vec![2u64; intervals.len()],
        IndexFn::Hybrid {
            discrete_axes,
            continuous_axes,
            ..
        } => {
            let mut s = Vec::with_capacity(discrete_axes.len() + continuous_axes.len());
            s.extend(discrete_axes.iter().copied());
            s.extend(continuous_axes.iter().map(|_| 2u64));
            s
        }
        IndexFn::Lockstep { length } => vec![*length],
        IndexFn::Modular { axis_sizes } => vec![cycle_length(axis_sizes)],
        IndexFn::Concatenation { .. } => vec![index_fn_size(idx)],
    }
}

/// Interior count of `mi`: the number of axes whose position is
/// strictly between the two extremes `0` and `size-1`, the key the
/// tests' reference ordering sorts by. A `size-1` axis has only
/// position `0`, which is both extremes at once, so it never counts as
/// interior; for a 2-value axis every position is an extreme.
#[cfg(test)]
fn interior_count(mi: &[u64], axis_sizes: &[u64]) -> u64 {
    mi.iter()
        .zip(axis_sizes)
        .filter(|(c, s)| **c != 0 && **c != s.saturating_sub(1))
        .count() as u64
}

/// The extreme positions of an axis of `size` values: `0` and
/// `size - 1`, one position when they coincide, none for an empty axis.
fn extremes(size: u64) -> u64 {
    size.min(2)
}

/// The interior positions of an axis of `size` values, `1..size-1`.
fn interiors(size: u64) -> u64 {
    size.saturating_sub(2)
}

/// How many multi-indices of `axis_sizes` have each interior count
/// `0..=N`, each saturating at `u64::MAX`: the coefficients of
/// `∏ (extremes_i + interiors_i · x)`.
fn stratum_sizes(axis_sizes: &[u64]) -> Vec<u64> {
    let mut counts: Vec<u128> = vec![1];
    for &size in axis_sizes {
        let (e, i) = (u128::from(extremes(size)), u128::from(interiors(size)));
        let mut next = vec![0u128; counts.len() + 1];
        for (k, c) in counts.iter().enumerate() {
            next[k] = next[k].saturating_add(c.saturating_mul(e));
            next[k + 1] = next[k + 1].saturating_add(c.saturating_mul(i));
        }
        counts = next;
    }
    counts
        .into_iter()
        .map(|c| u64::try_from(c).unwrap_or(u64::MAX))
        .collect()
}

/// Every multi-index of `axis_sizes` whose interior count is
/// `stratum`, in Lex order, passed to `emit`. The walk visits only
/// values that can still complete such a multi-index, so it costs the
/// stratum's size, not the lattice's.
fn walk_stratum(axis_sizes: &[u64], stratum: u64, emit: &mut dyn FnMut(&[u64])) {
    // How many axes from each position on can hold an interior value.
    let mut can_be_interior = vec![0u64; axis_sizes.len() + 1];
    for axis in (0..axis_sizes.len()).rev() {
        can_be_interior[axis] =
            can_be_interior[axis + 1] + u64::from(interiors(axis_sizes[axis]) > 0);
    }
    if axis_sizes.contains(&0) || stratum > can_be_interior[0] {
        return;
    }
    let mut current = Vec::with_capacity(axis_sizes.len());
    walk_axis(axis_sizes, &can_be_interior, stratum, &mut current, emit);
}

/// The Lex walk of [`walk_stratum`] from axis `current.len()`, with
/// `need` interior values still to place.
fn walk_axis(
    axis_sizes: &[u64],
    can_be_interior: &[u64],
    need: u64,
    current: &mut Vec<u64>,
    emit: &mut dyn FnMut(&[u64]),
) {
    let axis = current.len();
    if axis == axis_sizes.len() {
        if need == 0 {
            emit(current);
        }
        return;
    }
    let size = axis_sizes[axis];
    let after = can_be_interior[axis + 1];
    let mut descend = |v: u64, need: u64, current: &mut Vec<u64>| {
        current.push(v);
        walk_axis(axis_sizes, can_be_interior, need, current, emit);
        current.pop();
    };
    // The values in Lex order: the low extreme, the interior, then the
    // high extreme. An extreme value keeps the need, which the later
    // axes must then be able to meet; an interior value takes one.
    if need <= after {
        descend(0, need, current);
    }
    if need >= 1 && need - 1 <= after {
        for v in 1..=interiors(size) {
            descend(v, need - 1, current);
        }
    }
    if size >= 2 && need <= after {
        descend(size - 1, need, current);
    }
}

/// The first `truncation` non-empty strata of `axis_sizes`, every
/// stratum for `None` and none for `Some(0)`: counted first, refused
/// with the order and the count when they cannot be held, then walked.
fn extrema_strata(axis_sizes: &[u64], truncation: Option<u64>) -> Result<Vec<MultiIndex>, String> {
    let sizes = stratum_sizes(axis_sizes);
    let mut kept: Vec<u64> = Vec::new();
    for (stratum, &size) in sizes.iter().enumerate() {
        if truncation.is_some_and(|k| kept.len() as u64 >= k) {
            break;
        }
        if size > 0 {
            kept.push(stratum as u64);
        }
    }
    let total = kept
        .iter()
        .fold(0u64, |a, s| a.saturating_add(sizes[*s as usize]));
    let mut out = crate::derive_support::try_buffer_for(total, "order extrema")?;
    for stratum in kept {
        walk_stratum(axis_sizes, stratum, &mut |mi| out.push(mi.to_vec()));
    }
    Ok(out)
}

/// Keep the first `n` complete strata of `scored` (pairs of
/// `(stratum-key, multi-index)`, already sorted by key ascending
/// with a Lex tiebreak). A *stratum* is a maximal run of equal key;
/// truncation keeps whole strata and never splits one.
///
/// The load-bearing correctness point: for a 2-values-per-axis grid
/// every index is at an extreme, so the interior count is `0` for
/// all of them — they form a *single* corner stratum and any
/// `n >= 1` yields the whole space. A flat `truncate(n)` would
/// instead keep an arbitrary Lex-first slice (`extrema/1` → one of
/// the equally-extreme corners), which is the bug this fixes.
/// `None` keeps every stratum; `Some(0)` keeps none.
fn take_n_strata(scored: Vec<(u64, MultiIndex)>, n: Option<u64>) -> Vec<MultiIndex> {
    let limit = match n {
        None => return scored.into_iter().map(|(_, mi)| mi).collect(),
        Some(0) => return Vec::new(),
        Some(k) => k,
    };
    let mut out = Vec::with_capacity(scored.len());
    let mut strata_seen = 0u64;
    let mut last: Option<u64> = None;
    for (key, mi) in scored {
        if last != Some(key) {
            if strata_seen >= limit {
                break;
            }
            strata_seen += 1;
            last = Some(key);
        }
        out.push(mi);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extrema_2x2_emits_4_corners() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![2, 2],
        };
        let out = extrema_multi_indices(&idx, None).unwrap();
        assert_eq!(out.len(), 4);
        let mut sorted = out.clone();
        sorted.sort();
        assert_eq!(sorted, vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]]);
    }

    /// The strata of a 3×3×3 lattice are the k-faces of a 3-cube
    /// (comprehension_forms.md §3.6; Coxeter, *Regular Polytopes*
    /// §7.2): corners 2^3 = 8, edges C(3,1)·2^2 = 12, faces C(3,2)·2 =
    /// 6, interior 1; 8+12+6+1 = 27. Each truncation keeps whole strata,
    /// corners first in Lex order, and the all-interior point last.
    #[test]
    fn a_3x3x3_lattice_strata_are_corners_edges_faces_then_interior() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![3, 3, 3],
        };
        assert_eq!(extrema_multi_indices(&idx, Some(1)).unwrap().len(), 8); // corners
        assert_eq!(extrema_multi_indices(&idx, Some(2)).unwrap().len(), 20); // + edges
        assert_eq!(extrema_multi_indices(&idx, Some(3)).unwrap().len(), 26); // + faces
        assert_eq!(extrema_multi_indices(&idx, Some(4)).unwrap().len(), 27); // + interior
        assert_eq!(extrema_multi_indices(&idx, None).unwrap().len(), 27); // all strata

        // Stratum 0 is exactly the 8 corners, in Lex order.
        assert_eq!(
            extrema_multi_indices(&idx, Some(1)).unwrap(),
            vec![
                vec![0, 0, 0],
                vec![0, 0, 2],
                vec![0, 2, 0],
                vec![0, 2, 2],
                vec![2, 0, 0],
                vec![2, 0, 2],
                vec![2, 2, 0],
                vec![2, 2, 2],
            ]
        );
        // The all-interior point (1,1,1) is the final tuple emitted.
        assert_eq!(
            extrema_multi_indices(&idx, None).unwrap().last(),
            Some(&vec![1u64, 1, 1])
        );
    }

    #[test]
    fn extrema_3x3_edges_then_center() {
        // 3×3: corners (4) → edges (4) → center (1). `/2` = corners+edges.
        let idx = IndexFn::Lattice {
            axis_sizes: vec![3, 3],
        };
        assert_eq!(extrema_multi_indices(&idx, Some(1)).unwrap().len(), 4);
        assert_eq!(extrema_multi_indices(&idx, Some(2)).unwrap().len(), 8);
        assert_eq!(extrema_multi_indices(&idx, None).unwrap().len(), 9);
        let corners = extrema_multi_indices(&idx, Some(1)).unwrap();
        let mut sorted = corners.clone();
        sorted.sort();
        assert_eq!(sorted, vec![vec![0, 0], vec![0, 2], vec![2, 0], vec![2, 2]]);
    }

    #[test]
    fn extrema_partial_count_keeps_whole_stratum() {
        // The fix: a partial count over an equidistant corner set must
        // not split it. `extrema/1` over a 2×2 (all four corners one
        // stratum) keeps ALL four, not an arbitrary Lex-first one.
        let idx = IndexFn::Lattice {
            axis_sizes: vec![2, 2],
        };
        for n in [1u64, 2, 3, 4] {
            let out = extrema_multi_indices(&idx, Some(n)).unwrap();
            assert_eq!(out.len(), 4, "extrema/{n} should keep the whole stratum");
        }
        // 3-axis hypercube: 8 corners, still one stratum.
        let idx3 = IndexFn::Lattice {
            axis_sizes: vec![2, 2, 2],
        };
        assert_eq!(extrema_multi_indices(&idx3, Some(1)).unwrap().len(), 8);
    }

    #[test]
    fn extrema_zero_strata_is_empty() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![2, 2],
        };
        assert!(extrema_multi_indices(&idx, Some(0)).unwrap().is_empty());
    }

    #[test]
    fn extrema_1d_partial_keeps_both_endpoints() {
        // {first, last} are equidistant → one stratum; `/1` keeps both.
        let idx = IndexFn::Lattice {
            axis_sizes: vec![5],
        };
        let out = extrema_multi_indices(&idx, Some(1)).unwrap();
        let mut sorted = out.clone();
        sorted.sort();
        assert_eq!(sorted, vec![vec![0], vec![4]]);
    }

    #[test]
    fn extrema_1d_two_strata() {
        // 1-D size-5: stratum 0 = endpoints {0,4}, stratum 1 =
        // interior {1,2,3}. `/1` = endpoints; `None` = all 5,
        // endpoints first.
        let idx = IndexFn::Lattice {
            axis_sizes: vec![5],
        };
        let mut endpoints = extrema_multi_indices(&idx, Some(1)).unwrap();
        endpoints.sort();
        assert_eq!(endpoints, vec![vec![0], vec![4]]);
        assert_eq!(extrema_multi_indices(&idx, None).unwrap().len(), 5);
        assert_eq!(
            extrema_multi_indices(&idx, None).unwrap()[0..2],
            [vec![0], vec![4]]
        );
    }

    /// The direct stratum walk is the reference order: every
    /// multi-index of the lattice sorted by interior count, Lex within
    /// a stratum, cut to whole strata. Checked on every lattice of up
    /// to three axes of sizes 1 to 5, at every truncation.
    #[test]
    fn the_stratum_walk_is_the_reference_order() {
        fn reference(axis_sizes: &[u64], truncation: Option<u64>) -> Vec<MultiIndex> {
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
            let mut scored: Vec<(u64, MultiIndex)> = all
                .into_iter()
                .map(|mi| (interior_count(&mi, axis_sizes), mi))
                .collect();
            scored.sort();
            take_n_strata(scored, truncation)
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
            for truncation in [None, Some(0), Some(1), Some(2), Some(3), Some(4)] {
                assert_eq!(
                    extrema_multi_indices(&idx, truncation).unwrap(),
                    reference(&axis_sizes, truncation),
                    "{axis_sizes:?} {truncation:?}"
                );
            }
        }
    }

    /// `extrema/1` over a product of 10^10 tuples is its 4 corners,
    /// walked directly; `extrema/2` adds the edges. Strata that cannot
    /// be held, the whole product or `extrema/3` with its interior,
    /// are an error naming the order and the count, refused before any
    /// is walked.
    #[test]
    fn a_huge_lattice_walks_its_strata_or_refuses_them() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![100_000, 100_000],
        };
        assert_eq!(
            extrema_multi_indices(&idx, Some(1)).unwrap(),
            vec![
                vec![0, 0],
                vec![0, 99_999],
                vec![99_999, 0],
                vec![99_999, 99_999]
            ]
        );
        assert_eq!(
            extrema_multi_indices(&idx, Some(2)).unwrap().len(),
            4 + 4 * 99_998
        );
        let huge = IndexFn::Lattice {
            axis_sizes: vec![1 << 32, 1 << 31],
        };
        assert_eq!(extrema_multi_indices(&huge, Some(1)).unwrap().len(), 4);
        for truncation in [None, Some(3)] {
            let err = extrema_multi_indices(&huge, truncation).unwrap_err();
            assert!(err.contains("order extrema"), "{err}");
        }
    }

    #[test]
    fn extrema_3d_8_corners() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![2, 2, 2],
        };
        let out = extrema_multi_indices(&idx, None).unwrap();
        assert_eq!(out.len(), 8);
    }

    #[test]
    fn continuous_box_corners() {
        use crate::iteration::comprehension::cardinality::{Interval, ProductMeasure};
        let idx = IndexFn::Continuous {
            intervals: vec![Interval::closed(0.0, 1.0), Interval::closed(-1.0, 1.0)],
            measure: ProductMeasure::Uniform,
        };
        let out = extrema_multi_indices(&idx, None).unwrap();
        assert_eq!(out.len(), 4);
        let mut sorted = out.clone();
        sorted.sort();
        assert_eq!(sorted, vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]]);
    }

    #[test]
    fn lockstep_endpoints_then_interior() {
        // Lockstep is one axis of `length`; `/1` = endpoints, `None`
        // = the whole reordered sequence (endpoints first).
        let idx = IndexFn::Lockstep { length: 10 };
        assert_eq!(
            extrema_multi_indices(&idx, Some(1)).unwrap(),
            vec![vec![0], vec![9]]
        );
        let all = extrema_multi_indices(&idx, None).unwrap();
        assert_eq!(all.len(), 10);
        assert_eq!(all[0..2], [vec![0], vec![9]]);
    }
}

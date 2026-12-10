// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `Lhs` (Latin Hypercube Sampling) strategy — comprehension_forms.md
//! §3.6.
//!
//! Per-axis stratified permutation. For K-D + n samples:
//!
//! 1. Stratify each axis's `[0, size)` into n equal bins.
//! 2. For each axis, generate a random permutation of `0..n`.
//! 3. Sample i = zip per-axis `permutations[i]`.
//!
//! The result is n tuples that cover each axis's bins
//! uniformly (Latin square property in K-D). Native to
//! continuous K-D boxes — the stratification is the
//! mathematical definition. Over discrete inputs, the
//! stratified positions are floored to integer indices.
//!
//! ## More samples than an axis has values
//!
//! A discrete axis of `size < n` cannot give each sample a value of
//! its own, so the Latin property there is balance: each value is
//! used `⌊n / size⌋` or `⌈n / size⌉` times. While some axis has at
//! least `n` values (a continuous axis always does), that axis alone
//! keeps the samples distinct, and each shorter axis takes its
//! stratum modulo its size.
//!
//! When every axis is shorter than `n`, independent per-axis draws
//! would repeat tuples, so the samples are the first `n` points of a
//! **balanced enumeration** of the lattice (`balanced_point`): a
//! bijection from `0..∏ sizes` onto the lattice every prefix of which
//! uses each axis's values evenly. Each axis's values are then
//! relabelled by a seeded permutation and the `n` points emitted in a
//! seeded order. No tuple repeats, every axis stays balanced, and the
//! untruncated order, which takes `n = ∏ sizes`, is a permutation of
//! the whole lattice (comprehension_forms.md §3.6, §7.5 N2).
//!
//! 1-axis Lhs is degenerate (equivalent to Shuffle); the validator
//! warns about the composition (§5.8, `validate.rs`).
//!
//! ## References
//!
//! - M. D. McKay, R. J. Beckman, W. J. Conover, "A Comparison of
//!   Three Methods for Selecting Values of Input Variables in the
//!   Analysis of Output from a Computer Code," *Technometrics* 21(2)
//!   (1979), 239–245.
//!   doi:[10.2307/1268522](https://doi.org/10.2307/1268522). The
//!   original Latin Hypercube design.
//! - The defining property: with `N` samples each axis is stratified
//!   into `N` equal bins and **each bin is hit exactly once** — i.e.
//!   the per-axis stratum assignment is a permutation of `0..N`. This
//!   marginal-stratification guarantee is verified in
//!   `tests::lhs_latin_property_each_axis_is_a_permutation`.

use super::{
    MultiIndex, Selection, Strategy, capped, index_fn_dim, index_fn_size, index_fn_supports_lookup,
    prng::Prng,
};
use crate::iteration::comprehension::metadata::IndexFn;
use crate::iteration::comprehension::strategy::StrategyName;

/// Latin hypercube samples.
pub struct Lhs;

/// Seed base when none is authored; the input length is added per
/// call, so every streamer of one comprehension draws the same design.
const SEED: u64 = 0x1A50_4577_3EED_BEEF;

impl Strategy for Lhs {
    fn name(&self) -> StrategyName {
        StrategyName::Lhs
    }

    /// The hypercube stratifies each axis of the index space.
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
        seed: Option<u64>,
    ) -> Result<Selection, String> {
        if index_fn_supports_lookup(index_fn) {
            let mis = try_lhs_multi_indices(index_fn, truncation, seed)?;
            Ok(Selection::from_multi_indices(index_fn, mis, cardinality))
        } else {
            Ok(Selection::Positions(naive_lhs_positions(
                cardinality,
                truncation,
                seed,
            )?))
        }
    }
}

/// A seeded permutation of `0..total` positions, as one axis, cut to
/// the truncation; an error when the positions cannot be held.
fn naive_lhs_positions(
    total: u64,
    truncation: Option<u64>,
    seed: Option<u64>,
) -> Result<Vec<u64>, String> {
    if total == 0 {
        return Ok(Vec::new());
    }
    let n = capped(truncation, total);
    let mut rng = Prng::new(seed.unwrap_or(SEED).wrapping_add(total));
    let mut indices: Vec<u64> = crate::derive_support::try_buffer_for(total, "order lhs")?;
    indices.extend(0..total);
    rng.shuffle(&mut indices);
    indices.truncate(n as usize);
    Ok(indices)
}

/// The multi-indices of a Latin hypercube over `idx`, `truncation`
/// of them, from the authored `seed` or the default: the tests' form
/// of [`try_lhs_multi_indices`], for counts that are held.
#[cfg(test)]
pub(crate) fn lhs_multi_indices(
    idx: &IndexFn,
    truncation: Option<u64>,
    seed: Option<u64>,
) -> Vec<MultiIndex> {
    try_lhs_multi_indices(idx, truncation, seed).unwrap_or_else(|e| panic!("{e}"))
}

/// [`lhs_multi_indices`], refusing a draw count that cannot be held:
/// over a continuous space the count comes from the spec text, and the
/// strata take one permutation of that length per axis besides the
/// draws themselves.
pub(crate) fn try_lhs_multi_indices(
    idx: &IndexFn,
    truncation: Option<u64>,
    seed: Option<u64>,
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

    // The draws are reserved first: a count that cannot be held is
    // refused before any per-axis permutation is built, so the refusal
    // never follows a permutation of an axis it could hold.
    let mut out = crate::derive_support::try_buffer_for(n, "order lhs")?;
    let mut rng = Prng::new(seed.unwrap_or(SEED).wrapping_add(n));
    if axis_sizes.iter().all(|size| *size < n) {
        return balanced_design(&axis_sizes, n, &mut rng, out);
    }
    let mut per_axis_perms: Vec<Vec<u64>> = Vec::with_capacity(dim);
    for _ in 0..dim {
        let mut perm: Vec<u64> = crate::derive_support::try_buffer_for(n, "order lhs")?;
        perm.extend(0..n);
        rng.shuffle(&mut perm);
        per_axis_perms.push(perm);
    }

    for i in 0..n {
        let mut mi: MultiIndex = Vec::with_capacity(dim);
        for axis in 0..dim {
            let stratum = per_axis_perms[axis][i as usize];
            let size = axis_sizes[axis];
            mi.push(if size == u64::MAX {
                // A continuous axis: one draw inside the stratum's bin
                // of the unit interval, as a 53-bit fraction.
                let jitter = (rng.next_u64() >> 11) as f64 / UNIT_SCALE;
                ((stratum as f64 + jitter) / n as f64 * UNIT_SCALE) as u64
            } else if size >= n {
                // The stratum's first value: `⌊stratum · size / n⌋`,
                // below `size` since `stratum < n`. The product is taken
                // in `u128`, where it cannot overflow (both factors are
                // below 2^64), so a large axis never wraps to a wrong or
                // repeated position.
                ((u128::from(stratum) * u128::from(size)) / u128::from(n)) as u64
            } else {
                stratum % size
            });
        }
        out.push(mi);
    }
    Ok(out)
}

/// `n` distinct multi-indices over a lattice every axis of which is
/// shorter than `n` (so `n ≤ ∏ axis_sizes`, the caller's cap): the
/// first `n` points of the balanced enumeration, each axis's values
/// relabelled by a permutation drawn from `rng`, in an order drawn
/// from `rng`. Each value of an axis of size `s` is used `⌊n / s⌋` or
/// `⌈n / s⌉` times. They are pushed to `out`, which the caller has
/// reserved for `n`.
fn balanced_design(
    axis_sizes: &[u64],
    n: u64,
    rng: &mut Prng,
    mut out: Vec<MultiIndex>,
) -> Result<Vec<MultiIndex>, String> {
    let mut labels: Vec<Vec<u64>> = Vec::with_capacity(axis_sizes.len());
    for size in axis_sizes {
        let mut perm: Vec<u64> = crate::derive_support::try_buffer_for(*size, "order lhs")?;
        perm.extend(0..*size);
        rng.shuffle(&mut perm);
        labels.push(perm);
    }
    let mut order: Vec<u64> = crate::derive_support::try_buffer_for(n, "order lhs")?;
    order.extend(0..n);
    rng.shuffle(&mut order);

    for point in order {
        let mut mi = balanced_point(axis_sizes, point);
        for (value, relabel) in mi.iter_mut().zip(&labels) {
            *value = relabel[*value as usize];
        }
        out.push(mi);
    }
    Ok(out)
}

/// Point `i` of the balanced enumeration of the lattice `axis_sizes`,
/// for `i < ∏ axis_sizes`.
///
/// The enumeration is built one axis at a time. Let `S` be the
/// product of the sizes before axis `k`, `s` that axis's size, and
/// `L = lcm(S, s)`. Point `i` is point `i mod S` of the enumeration
/// of the earlier axes, extended by the value `(i + ⌊i / L⌋) mod s`.
///
/// - **It is a bijection.** Two indices with the same point agree
///   modulo `S`, hence modulo `g = gcd(S, s)`, so their block numbers
///   `⌊i / L⌋`, both below `g`, agree modulo `g` and are equal; the
///   indices then agree modulo `s` as well, hence modulo `L`, and lie
///   in the same block, so they are equal.
/// - **Every prefix is balanced on every axis.** On axis `k` each
///   block of `L` indices is a rotation of `0, 1, …, s − 1` repeated,
///   so whole blocks use each value equally and a partial block adds
///   a run of consecutive values: counts differ by at most one. An
///   earlier axis sees whole cycles of a balanced enumeration and
///   then a prefix of one.
fn balanced_point(axis_sizes: &[u64], i: u64) -> MultiIndex {
    let mut mi: MultiIndex = vec![0; axis_sizes.len()];
    let mut index = i;
    for axis in (0..axis_sizes.len()).rev() {
        let size = axis_sizes[axis];
        // A product past `u64` is past every index, which leaves the
        // index unreduced and its block number zero, as the exact
        // product would.
        let before = axis_sizes[..axis]
            .iter()
            .fold(1u64, |a, b| a.saturating_mul(*b));
        let block = (before / gcd(before, size)).saturating_mul(size);
        // Each term is below `size`; their sum is taken in `u128` so
        // it cannot overflow before the reduction.
        mi[axis] = ((u128::from(index % size) + u128::from((index / block) % size))
            % u128::from(size)) as u64;
        index %= before;
    }
    mi
}

/// The greatest common divisor of two positive integers.
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The scale of a continuous code: a point of `[0, 1)` as a 53-bit
/// fraction, the encoding the runtime's sampler reads.
const UNIT_SCALE: f64 = (1u64 << 53) as f64;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lhs_per_axis_stratification_2d_discrete() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![10, 10],
        };
        let out = lhs_multi_indices(&idx, Some(5), None);
        assert_eq!(out.len(), 5);

        let axis_0_values: std::collections::HashSet<u64> = out.iter().map(|mi| mi[0]).collect();
        let axis_1_values: std::collections::HashSet<u64> = out.iter().map(|mi| mi[1]).collect();
        assert_eq!(axis_0_values.len(), 5);
        assert_eq!(axis_1_values.len(), 5);
    }

    #[test]
    fn lhs_continuous_each_stratum_used() {
        use crate::iteration::comprehension::cardinality::{Interval, ProductMeasure};
        let idx = IndexFn::Continuous {
            intervals: vec![Interval::closed(0.0, 1.0), Interval::closed(0.0, 1.0)],
            measure: ProductMeasure::Uniform,
        };
        let out = lhs_multi_indices(&idx, Some(10), None);
        assert_eq!(out.len(), 10);
        let axis_0: std::collections::HashSet<u64> = out.iter().map(|mi| mi[0]).collect();
        let axis_1: std::collections::HashSet<u64> = out.iter().map(|mi| mi[1]).collect();
        assert_eq!(axis_0.len(), 10);
        assert_eq!(axis_1.len(), 10);
    }

    #[test]
    fn lhs_latin_property_each_axis_is_a_permutation() {
        // McKay/Beckman/Conover 1979: the defining marginal property
        // — for N samples over a continuous box, each axis's N strata
        // are exactly {0,1,…,N-1} (each bin used once). On a
        // continuous box each code is a 53-bit fraction drawn inside
        // its stratum's bin, so the bins the codes fall in must be
        // the full 0..N range.

        use crate::iteration::comprehension::cardinality::{Interval, ProductMeasure};
        let n = 16u64;
        let idx = IndexFn::Continuous {
            intervals: vec![
                Interval::closed(0.0, 1.0),
                Interval::closed(0.0, 1.0),
                Interval::closed(0.0, 1.0),
            ],
            measure: ProductMeasure::Uniform,
        };
        let out = lhs_multi_indices(&idx, Some(n), None);
        assert_eq!(out.len(), n as usize);
        let expected: std::collections::BTreeSet<u64> = (0..n).collect();
        for axis in 0..3 {
            let got: std::collections::BTreeSet<u64> =
                out.iter().map(|mi| mi[axis] * n / (1u64 << 53)).collect();
            assert_eq!(
                got, expected,
                "axis {axis}: LHS strata must be a permutation of 0..{n}"
            );
        }
    }

    #[test]
    fn deterministic() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![20, 20],
        };
        let a = lhs_multi_indices(&idx, Some(10), None);
        let b = lhs_multi_indices(&idx, Some(10), None);
        assert_eq!(a, b);
    }

    /// A continuous axis's codes are 53-bit fractions, one in each of
    /// the n equal bins of the unit interval (the Latin hypercube over
    /// a real box, comprehension_forms.md §10.2 R2).
    #[test]
    fn continuous_axis_codes_are_stratified_unit_fractions() {
        use crate::iteration::comprehension::cardinality::{Interval, ProductMeasure};
        let idx = IndexFn::Continuous {
            intervals: vec![Interval::closed(0.0, 1.0), Interval::closed(0.0, 1.0)],
            measure: ProductMeasure::Uniform,
        };
        let out = lhs_multi_indices(&idx, Some(8), None);
        assert_eq!(out.len(), 8);
        for axis in 0..2 {
            let mut bins: Vec<u64> = out
                .iter()
                .map(|mi| {
                    assert!(mi[axis] < (1u64 << 53));
                    mi[axis] * 8 / (1u64 << 53)
                })
                .collect();
            bins.sort_unstable();
            assert_eq!(bins, (0..8).collect::<Vec<_>>(), "axis {axis}: {out:?}");
        }
        // A hybrid: the discrete axis is a position, the continuous one a code.
        let idx = IndexFn::Hybrid {
            discrete_axes: vec![4],
            continuous_axes: vec![Interval::closed(0.0, 1.0)],
            measure: ProductMeasure::Uniform,
        };
        let out = lhs_multi_indices(&idx, Some(8), None);
        assert!(
            out.iter().all(|mi| mi[0] < 4 && mi[1] < (1u64 << 53)),
            "{out:?}"
        );
    }

    /// An authored seed selects a different permutation from the
    /// default and the same one on every call (comprehension_forms.md
    /// §3.6: state from the authored seed and structural identity).
    #[test]
    fn an_authored_seed_is_deterministic_and_distinct() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![6, 6],
        };
        let default = lhs_multi_indices(&idx, Some(12), None);
        let seeded = lhs_multi_indices(&idx, Some(12), Some(42));
        let again = lhs_multi_indices(&idx, Some(12), Some(42));
        assert_eq!(seeded, again);
        assert_ne!(seeded, default);
        assert_ne!(seeded, lhs_multi_indices(&idx, Some(12), Some(43)));
    }

    /// The multi-indices of `out` as a set, asserting none repeats.
    fn distinct(out: &[MultiIndex]) -> std::collections::BTreeSet<MultiIndex> {
        let set: std::collections::BTreeSet<MultiIndex> = out.iter().cloned().collect();
        assert_eq!(set.len(), out.len(), "a tuple repeats: {out:?}");
        set
    }

    /// The lattices the uniqueness tests cover: equal sizes, sizes
    /// with a common factor, coprime sizes, a unit axis, three axes.
    fn lattices() -> Vec<Vec<u64>> {
        vec![
            vec![4, 4],
            vec![2, 4],
            vec![4, 2],
            vec![3, 5],
            vec![6, 4],
            vec![1, 7],
            vec![2, 2, 2],
            vec![4, 6, 9],
            vec![3, 1, 3, 2],
        ]
    }

    /// An untruncated `lhs` is a permutation of the lattice: every
    /// multi-index exactly once (comprehension_forms.md §7.5 N2),
    /// under the default seed and an authored one.
    #[test]
    fn an_untruncated_lhs_visits_every_tuple_exactly_once() {
        for axis_sizes in lattices() {
            let total: u64 = axis_sizes.iter().product();
            let idx = IndexFn::Lattice {
                axis_sizes: axis_sizes.clone(),
            };
            for seed in [None, Some(7), Some(u64::MAX)] {
                let out = lhs_multi_indices(&idx, None, seed);
                assert_eq!(out.len() as u64, total, "{axis_sizes:?}");
                let set = distinct(&out);
                assert!(
                    set.iter()
                        .all(|mi| mi.iter().zip(&axis_sizes).all(|(v, s)| v < s)),
                    "{axis_sizes:?}: {out:?}"
                );
                let positions: Vec<u64> = Lhs
                    .select(&idx, total, None, seed)
                    .unwrap()
                    .iter()
                    .collect();
                let mut sorted = positions.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..total).collect::<Vec<_>>(), "{axis_sizes:?}");
                assert_eq!(out, lhs_multi_indices(&idx, None, seed), "deterministic");
            }
        }
    }

    /// A truncated `lhs/n` never repeats a tuple, whatever `n` is
    /// against the axis sizes, and uses each axis's values evenly:
    /// each value of an axis of size `s ≤ n` appears `⌊n / s⌋` or
    /// `⌈n / s⌉` times, and no value of a longer axis appears twice.
    #[test]
    fn a_truncated_lhs_never_repeats_and_balances_every_axis() {
        for axis_sizes in lattices() {
            let total: u64 = axis_sizes.iter().product();
            let idx = IndexFn::Lattice {
                axis_sizes: axis_sizes.clone(),
            };
            for n in 1..=total {
                for seed in [None, Some(11)] {
                    let out = lhs_multi_indices(&idx, Some(n), seed);
                    assert_eq!(out.len() as u64, n, "{axis_sizes:?} lhs/{n}");
                    distinct(&out);
                    for (axis, size) in axis_sizes.iter().enumerate() {
                        let mut counts = vec![0u64; *size as usize];
                        for mi in &out {
                            counts[mi[axis] as usize] += 1;
                        }
                        let (low, high) = (n / size, n.div_ceil(*size));
                        assert!(
                            counts.iter().all(|c| *c == low || *c == high),
                            "{axis_sizes:?} lhs/{n} axis {axis}: {counts:?}"
                        );
                    }
                }
            }
        }
    }

    /// A truncation past the lattice is the untruncated order.
    #[test]
    fn a_truncation_past_the_lattice_is_the_whole_lattice() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![4, 4],
        };
        assert_eq!(
            lhs_multi_indices(&idx, Some(100), None),
            lhs_multi_indices(&idx, None, None)
        );
    }

    /// The balanced enumeration is a bijection onto the lattice, and
    /// a product of sizes past `u64` leaves its first points defined.
    #[test]
    fn the_balanced_enumeration_is_a_bijection() {
        for axis_sizes in lattices() {
            let total: u64 = axis_sizes.iter().product();
            let points: Vec<MultiIndex> =
                (0..total).map(|i| balanced_point(&axis_sizes, i)).collect();
            distinct(&points);
        }
        let wide = vec![u64::MAX / 2, 3, u64::MAX / 3, 5];
        let points: Vec<MultiIndex> = (0..64).map(|i| balanced_point(&wide, i)).collect();
        distinct(&points);
        assert!(
            points
                .iter()
                .all(|mi| mi.iter().zip(&wide).all(|(v, s)| v < s))
        );
    }

    /// With every axis shorter than the draw count over many axes,
    /// whose product is past `u64`, the design is distinct and
    /// balanced.
    #[test]
    fn many_short_axes_stay_distinct() {
        let axis_sizes = vec![2u64; 70];
        let idx = IndexFn::Lattice {
            axis_sizes: axis_sizes.clone(),
        };
        let out = lhs_multi_indices(&idx, Some(1000), None);
        assert_eq!(out.len(), 1000);
        distinct(&out);
        for axis in 0..axis_sizes.len() {
            let ones = out.iter().filter(|mi| mi[axis] == 1).count();
            assert_eq!(ones, 500, "axis {axis}");
        }
    }

    /// A stratum's first value is `⌊stratum · size / n⌋` exactly, for
    /// an axis whose `stratum · size` passes `u64` (it overflowed, and
    /// in a release build wrapped to a wrong or repeated position): the
    /// samples are distinct, each in its own stratum of the axis.
    #[test]
    fn a_large_axis_places_each_stratum_without_overflow() {
        for size in [4_000_000_000_000u64, u64::MAX / 2, u64::MAX - 1] {
            let idx = IndexFn::Lattice {
                axis_sizes: vec![size],
            };
            let n = 7u64;
            let out = try_lhs_multi_indices(&idx, Some(n), None).unwrap();
            let mut firsts: Vec<u64> = out.iter().map(|mi| mi[0]).collect();
            firsts.sort();
            let expected: Vec<u64> = (0..n)
                .map(|s| ((u128::from(s) * u128::from(size)) / u128::from(n)) as u64)
                .collect();
            assert_eq!(firsts, expected, "size {size}");
        }
    }

    /// An untruncated design over a lattice too large to hold is refused
    /// with the order and the count before any per-axis permutation is
    /// built.
    #[test]
    fn a_design_that_cannot_be_held_is_refused_first() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![1 << 32, 1 << 31],
        };
        let err = try_lhs_multi_indices(&idx, None, None).unwrap_err();
        assert!(
            err.contains("order lhs") && err.contains(&(1u64 << 63).to_string()),
            "{err}"
        );
    }
}

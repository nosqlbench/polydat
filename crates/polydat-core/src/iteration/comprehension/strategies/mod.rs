// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Strategy implementations — comprehension_forms.md §3.6, §10.2 R2,
//! §10.7.8.
//!
//! ## Selection, then lookup
//!
//! A strategy's order is a function of its input's shape alone: the
//! input's `IndexFn`, its tuple count, the truncation, and the seed.
//! [`Strategy::select`] computes that order as a [`Selection`] of
//! positions into the input without seeing a tuple, which is what
//! lets an index-addressed evaluator choose `order halton/100`'s
//! tuples from a large product and compute only those 100 (§10.2
//! R2). [`Strategy::select_surviving`] is the selection over a
//! filter's input of which only some positions pass (§5 V5).
//! [`Strategy::apply`] is the selection looked up against an
//! [`EvaluatedInput`]'s materialized tuples.
//!
//! Per §10.7.8 this is the **strategy invocation contract**: V4
//! fires at invocation time against the input's evaluated
//! `index_fn`, however the input source was authored (literal,
//! range, context-free generator, or workload-param).
//!
//! Each strategy module holds a closed-form path over an `IndexFn`
//! that supports lookup and a fallback over a one-axis position
//! range; both produce positions.
//!
//! Strategies are selected by [`StrategyName`]; [`for_name`]
//! dispatches a strategy name to its boxed [`Strategy`] impl.

use super::ast::Comprehension;
use super::metadata::{IndexFn, cycle_length};
use super::strategy::StrategyName;

pub mod antidiagonal;
pub mod diagonal;
pub mod extrema;
pub mod halton;
pub mod lex;
pub mod lhs;
pub mod prng;
pub mod reverse_lex;
pub mod shells;
pub mod shuffle;
pub mod sobol;

/// A multi-coordinate index. Each component is the per-axis
/// position in the input's index space. Length equals the
/// input's dimensionality (1 for `Lockstep` / `Modular` /
/// `Concatenation`; N for `Lattice` / `Continuous` /
/// `Hybrid`).
///
/// `MultiIndex` is the indexed-form output type. The R2 IR
/// opcode emitted by the IR compiler consumes these and resolves
/// each through the input's `IndexFn` to dispense the actual
/// tuple.
pub type MultiIndex = Vec<u64>;

/// A named-tuple value. Subset of the polydat `Value` set that
/// is the strategy layer's currency; the runtime walker
/// converts `Value`s to it before `apply` and maps results
/// back. For the strategy module in isolation, this
/// lightweight type lets tests run without pulling in the
/// broader runtime.
#[derive(Debug, Clone, PartialEq)]
pub struct Tuple {
    /// The tuple's `(name, value)` pairs, in shape order.
    pub bindings: Vec<(String, TupleValue)>,
}

/// Subset of polydat's `Value` enum. `TupleValue` is the
/// strategy layer's currency; the runtime walker converts
/// `Value`s to it before `apply` and maps results back.
#[derive(Debug, Clone, PartialEq)]
pub enum TupleValue {
    /// An unsigned integer.
    U64(u64),
    /// A signed integer.
    I64(i64),
    /// A float.
    F64(f64),
    /// A string.
    Str(String),
    /// A boolean.
    Bool(bool),
}

impl Tuple {
    /// An empty tuple.
    pub fn new() -> Self {
        Self {
            bindings: Vec::new(),
        }
    }

    /// The tuple with one more binding.
    pub fn with<K: Into<String>>(mut self, key: K, value: TupleValue) -> Self {
        self.bindings.push((key.into(), value));
        self
    }
}

impl Default for Tuple {
    fn default() -> Self {
        Self::new()
    }
}

/// The materialized input to a strategy at invocation time
/// (comprehension_forms.md §10.7.8).
///
/// `tuples` are the input stream's tuples in source order (the
/// natural enumeration of the upstream comprehension subtree).
/// `cardinality` matches `tuples.len() as u64`. `index_fn` is
/// the addressing scheme the input actually satisfies —
/// derived from observed shape for Generator /
/// WorkloadParamList leaves via the [`crate::iteration::comprehension::eval_source`]
/// layer, combined upward by the runtime walker per the
/// propagation rules of comprehension_forms.md §10.7.2.
pub struct EvaluatedInput {
    /// The input's tuples, in source order.
    pub tuples: Vec<Tuple>,
    /// How many tuples: `tuples.len()`.
    pub cardinality: u64,
    /// The addressing scheme the input satisfies.
    pub index_fn: IndexFn,
}

/// The positions a strategy emits, in emission order, as offsets
/// into its input's natural enumeration.
///
/// A prefix and a reversal are held as their bounds; every other
/// order is the list of positions it chose, one per emitted tuple.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selection {
    /// Positions `0..n`.
    Prefix(u64),
    /// Positions `total - 1`, `total - 2`, …, `len` of them.
    Reverse {
        /// The input's tuple count.
        total: u64,
        /// How many positions are emitted.
        len: u64,
    },
    /// The chosen positions, each below the input's tuple count.
    Positions(Vec<u64>),
}

impl Selection {
    /// How many positions the selection emits.
    pub fn len(&self) -> u64 {
        match self {
            Selection::Prefix(n) => *n,
            Selection::Reverse { len, .. } => *len,
            Selection::Positions(p) => p.len() as u64,
        }
    }

    /// Whether the selection emits nothing.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The input position emitted at `i`, or `None` past the end.
    pub fn get(&self, i: u64) -> Option<u64> {
        match self {
            Selection::Prefix(n) => (i < *n).then_some(i),
            Selection::Reverse { total, len } => (i < *len).then(|| total - 1 - i),
            Selection::Positions(p) => usize::try_from(i).ok().and_then(|i| p.get(i).copied()),
        }
    }

    /// The emitted positions, in order.
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        (0..self.len()).filter_map(|i| self.get(i))
    }

    /// The positions of `multi_indices` over `idx`, keeping those
    /// that land below `cardinality`.
    pub(crate) fn from_multi_indices(
        idx: &IndexFn,
        multi_indices: Vec<MultiIndex>,
        cardinality: u64,
    ) -> Self {
        Selection::Positions(
            multi_indices
                .into_iter()
                .filter_map(|mi| multi_index_to_flat(idx, &mi))
                .map(|flat| flat as u64)
                .filter(|p| *p < cardinality)
                .collect(),
        )
    }
}

/// The strategy invocation surface of comprehension_forms.md §10.7.8.
///
/// Implementations are stateless — every call to
/// [`select`](Strategy::select) produces the same positions given the
/// same inputs (deterministic). PRNG-based strategies (`Shuffle`,
/// `Lhs`) derive their state from the authored seed, or a module
/// constant when none is authored, plus the input length; no
/// per-streamer seed is threaded.
pub trait Strategy {
    /// The strategy's name. Mirrors [`StrategyName`].
    fn name(&self) -> StrategyName;

    /// Whether the strategy selects from its input's shape rather than
    /// from the sequence the input's tuples arrive in
    /// (comprehension_forms.md §7.4 O1). A strategy that selects from
    /// the shape places each tuple by its position in the input's index
    /// space: it samples that space or walks its geometry. It chooses
    /// the same tuples, in the same order, whatever permutation an
    /// untruncated order applied to its input first, so that inner
    /// order has no effect, and the evaluation reads through it
    /// ([`shape_input`]). A strategy that selects
    /// from the sequence (a prefix, a reversal, a permutation of the
    /// positions it is given) chooses differently after a permutation,
    /// and both orders run.
    fn selects_from_shape(&self) -> bool;

    /// V4 input-shape check (comprehension_forms.md §3.6). `None` represents an
    /// input with no closed-form index function; only `Lex`
    /// accepts that. Concrete `IndexFn` variants are accepted
    /// per the per-strategy rules in §3.6's table.
    fn accepts_input(&self, idx: Option<&IndexFn>) -> bool;

    /// R2 push-down eligibility (§10.2 R2). `true` if this
    /// strategy has a closed-form multi-index rule over the given
    /// input; otherwise [`select`](Strategy::select) orders the
    /// input's positions as one axis.
    fn has_closed_form_for(&self, idx: &IndexFn) -> bool;

    /// The positions this strategy emits over an input of
    /// `cardinality` tuples addressed by `index_fn`, cut to
    /// `truncation`, under the authored `seed` (comprehension_forms.md
    /// §3.6: a seeded strategy, `Shuffle` or `Lhs`, derives its state
    /// from the seed and the input's structural identity, and from its
    /// fixed default when `seed` is `None`; every other strategy
    /// ignores it).
    ///
    /// The selection reads no tuple, so a caller that can compute the
    /// tuple at a position computes only the selected ones. V4 is the
    /// caller's responsibility: call `accepts_input` first.
    ///
    /// A selection this machine cannot hold, such as an untruncated
    /// `halton` over a product of 10^10 tuples, is an error naming the
    /// order and the count (`order halton: a buffer of 10000000000
    /// elements cannot be allocated on this machine`), never a panic
    /// or an abort. A selection held as its bounds (`Prefix`,
    /// `Reverse`) costs nothing to hold.
    fn select(
        &self,
        index_fn: &IndexFn,
        cardinality: u64,
        truncation: Option<u64>,
        seed: Option<u64>,
    ) -> Result<Selection, String>;

    /// The positions this strategy emits over an input of which only
    /// the positions in `survivors` (ascending) pass a filter
    /// (comprehension_forms.md §5 V5): the strategy selects from the
    /// input's whole index space, keeps the survivors in the order it
    /// emits them, and applies its truncation to them. The positions
    /// are the survivors' original positions in the input, so
    /// `order(filter(c, p), halton, n)` yields `n` survivors whenever
    /// at least `n` exist, and when every tuple survives the selection
    /// is [`select`](Strategy::select)'s.
    ///
    /// Under a truncation `n` the strategy selects `n` positions, then
    /// twice as many, and so on up to the whole input, until `n`
    /// survivors are among them; at the whole input, survivors it does
    /// not reach follow in ascending order. Without a truncation every
    /// survivor is kept. A strategy whose truncation counts something
    /// other than positions (`Extrema`'s strata) overrides this. A
    /// selection that cannot be held is an error, as
    /// [`select`](Strategy::select)'s is.
    fn select_surviving(
        &self,
        index_fn: &IndexFn,
        cardinality: u64,
        truncation: Option<u64>,
        seed: Option<u64>,
        survivors: &[u64],
    ) -> Result<Selection, String> {
        surviving_in_rank(
            &|count| self.select(index_fn, cardinality, count, seed),
            cardinality,
            truncation,
            survivors,
        )
    }

    /// Apply this strategy to the given input: its
    /// [`select`](Strategy::select)ion looked up against
    /// `input.tuples`.
    ///
    /// V4 is the caller's responsibility — call
    /// `accepts_input(Some(&input.index_fn))` before `apply`
    /// to fire V4 at strategy-invocation time per §10.7.8.
    fn apply(&self, input: &EvaluatedInput, truncation: Option<u64>) -> Result<Vec<Tuple>, String> {
        self.apply_seeded(input, truncation, None)
    }

    /// [`apply`](Strategy::apply) under an authored seed.
    fn apply_seeded(
        &self,
        input: &EvaluatedInput,
        truncation: Option<u64>,
        seed: Option<u64>,
    ) -> Result<Vec<Tuple>, String> {
        Ok(self
            .select(&input.index_fn, input.tuples.len() as u64, truncation, seed)?
            .iter()
            .filter_map(|p| input.tuples.get(p as usize).cloned())
            .collect())
    }
}

/// The first `truncation` of `survivors` (ascending positions) in the
/// order `select` emits them, as [`Strategy::select_surviving`]
/// describes: `select(Some(k))` for `k` from the truncation doubling up
/// to `cardinality`, or `select(None)` without a truncation, followed at
/// the whole input by the survivors it does not reach.
pub(crate) fn surviving_in_rank(
    select: &dyn Fn(Option<u64>) -> Result<Selection, String>,
    cardinality: u64,
    truncation: Option<u64>,
    survivors: &[u64],
) -> Result<Selection, String> {
    let want = capped(truncation, survivors.len() as u64) as usize;
    if want == 0 {
        return Ok(Selection::Positions(Vec::new()));
    }
    let mut count = truncation.map(|t| t.min(cardinality));
    loop {
        let whole = count.is_none_or(|k| k >= cardinality);
        let selected = select(count)?;
        let reached = selected
            .iter()
            .filter(|p| survivors.binary_search(p).is_ok());
        let rest = survivors.iter().copied().filter(|_| whole);
        let mut taken = std::collections::HashSet::with_capacity(want);
        let mut out = Vec::with_capacity(want);
        for p in reached.chain(rest) {
            if out.len() == want {
                break;
            }
            if taken.insert(p) {
                out.push(p);
            }
        }
        if out.len() == want || whole {
            return Ok(Selection::Positions(out));
        }
        count = count.map(|k| k.saturating_mul(2).min(cardinality));
    }
}

/// `n` capped at `total`, or `total` when there is no cap.
pub(crate) fn capped(truncation: Option<u64>, total: u64) -> u64 {
    truncation.map_or(total, |t| t.min(total))
}

/// The first `n` cells of the lattice `axis_sizes` in the order a point
/// sequence first visits them, each cell once: the discrete form of a
/// low-discrepancy order (`Halton`, `Sobol`; comprehension_forms.md
/// §3.6). `cell_at(i)` is the cell the sequence's point `i` falls in,
/// for `i` from 1, and must lie inside the lattice. The caller caps `n`
/// at the lattice's size, so `n` distinct cells exist; `what` names the
/// order in a refusal to hold `n` of them.
///
/// The result has exactly `n` cells and no cell twice, so with `n` the
/// lattice's size it is a permutation of the lattice (§7.5 N2). It is
/// built in two steps:
///
/// 1. **The walk.** Points `1, 2, …` are mapped to cells, and a cell
///    is emitted the first time a point lands in it. The walk ends when
///    `n` cells are out or after `max(8·n, 256)` points, whichever
///    comes first. A sequence fills a lattice at an uneven rate (its
///    points keep landing in cells already visited while a few cells
///    wait), and no bound on the points a full cover takes holds for
///    every lattice, dimension count and floating-point rounding of
///    the cell boundaries, so the walk is bounded by the count asked
///    for and not run to completion.
/// 2. **The completion.** Cells the walk did not reach are emitted in
///    ascending lattice order (the last axis varying fastest) until
///    `n` are out.
///
/// It terminates and costs `O(n)` whatever the lattice's size: the walk
/// reads at most `max(8·n, 256)` points, and the completion steps
/// through the lattice from its first cell, where each step either
/// emits a cell or passes one the walk emitted, of which there are
/// fewer than `n`, so it stops within `n` steps. Nothing is allocated
/// or scanned in proportion to the lattice, which is what lets
/// `order halton/100` open over a product of any size.
pub(crate) fn first_visits(
    axis_sizes: &[u64],
    n: u64,
    what: &str,
    mut cell_at: impl FnMut(u64) -> MultiIndex,
) -> Result<Vec<MultiIndex>, String> {
    let mut out = crate::derive_support::try_buffer_for(n, what)?;
    let mut seen = std::collections::HashSet::new();
    let walk = n.saturating_mul(8).max(256);
    let mut point = 1u64;
    while (out.len() as u64) < n && point <= walk {
        let cell = cell_at(point);
        if seen.insert(cell.clone()) {
            out.push(cell);
        }
        point += 1;
    }

    let mut cell: MultiIndex = vec![0; axis_sizes.len()];
    while (out.len() as u64) < n {
        if !seen.contains(&cell) {
            out.push(cell.clone());
        }
        if !next_cell(&mut cell, axis_sizes) {
            break;
        }
    }
    Ok(out)
}

/// Advance `cell` to the next cell of the lattice `axis_sizes` in
/// ascending order, the last axis varying fastest. `false` when `cell`
/// was the last one, which leaves it at the first.
fn next_cell(cell: &mut [u64], axis_sizes: &[u64]) -> bool {
    for (value, size) in cell.iter_mut().zip(axis_sizes).rev() {
        *value += 1;
        if *value < *size {
            return true;
        }
        *value = 0;
    }
    false
}

/// Dispatch a [`StrategyName`] to its concrete [`Strategy`]
/// implementation. The returned trait object is stateless;
/// callers can hold a single instance per strategy name for
/// the life of the process if desired.
pub fn for_name(name: StrategyName) -> Box<dyn Strategy + Send + Sync> {
    match name {
        StrategyName::Lex => Box::new(lex::Lex),
        StrategyName::ReverseLex => Box::new(reverse_lex::ReverseLex),
        StrategyName::Shuffle => Box::new(shuffle::Shuffle),
        StrategyName::Halton => Box::new(halton::Halton),
        StrategyName::Sobol => Box::new(sobol::Sobol),
        StrategyName::Lhs => Box::new(lhs::Lhs),
        StrategyName::Extrema => Box::new(extrema::Extrema),
        StrategyName::Shells => Box::new(shells::Shells),
        StrategyName::Diagonal => Box::new(diagonal::Diagonal),
        StrategyName::Antidiagonal => Box::new(antidiagonal::Antidiagonal),
    }
}

/// The comprehension an order under `strategy` selects from, given its
/// operand `child` (comprehension_forms.md §7.4 O1). A strategy that
/// selects from its input's shape ([`Strategy::selects_from_shape`])
/// reads through every untruncated order directly under it, since such
/// an order only permutes the tuples of the shape beneath it; any other
/// strategy selects from `child` itself.
pub fn shape_input(child: &Comprehension, strategy: StrategyName) -> &Comprehension {
    if !for_name(strategy).selects_from_shape() {
        return child;
    }
    let mut input = child;
    while let Comprehension::Order {
        child,
        truncation: None,
        ..
    } = input
    {
        input = child;
    }
    input
}

/// The filter a non-`Lex` order under `strategy` ranks the survivors of
/// (comprehension_forms.md §5 V5), given its operand `child`: its
/// predicate and the input the survivors' positions are taken in. The
/// order selects from [`shape_input`]; when that is a filter, the
/// survivors are ranked by their positions in the filter's input, which a
/// strategy that selects from the shape reads through the untruncated
/// orders of, as it does above the filter (§7.4 O1): such an order only
/// permutes the tuples the predicate tests. `None` when the order ranks
/// no filter.
pub fn ranked_filter(
    child: &Comprehension,
    strategy: StrategyName,
) -> Option<(&Comprehension, &str)> {
    if strategy == StrategyName::Lex {
        return None;
    }
    match shape_input(child, strategy) {
        Comprehension::Filter { child, predicate } => {
            Some((shape_input(child, strategy), predicate.as_str()))
        }
        _ => None,
    }
}

/// Resolve a [`MultiIndex`] to a flat position in the
/// input's tuple list, given the input's [`IndexFn`].
///
/// The flat position matches the natural enumeration order
/// the runtime walker produces:
///
/// - `Lattice { axis_sizes: [s0, s1, …, sN-1] }` — row-major
///   over the axes: `flat = i0 * s1 * s2 * … + i1 * s2 * … + … + iN-1`.
///   This matches the runtime walker's cartesian enumeration
///   (head axis varies slowest, tail nested).
/// - `Lockstep { length }` — one-axis identity:
///   `flat = mi[0]`.
/// - `Modular { axis_sizes }` — one-axis identity over `max(axis_sizes)`:
///   `flat = mi[0]`.
/// - `Concatenation { segment_sizes }` — one-axis identity
///   over `Σ segment_sizes`: `flat = mi[0]`.
/// - `Continuous` / `Hybrid` — `None`; these inputs have no
///   pre-materialized tuple list (the strategy's multi-indices
///   are quantiles, not lookups).
///
/// Returns `None` for out-of-range positions or dimension
/// mismatches.
pub fn multi_index_to_flat(idx: &IndexFn, mi: &[u64]) -> Option<usize> {
    match idx {
        IndexFn::Lattice { axis_sizes } => {
            if mi.len() != axis_sizes.len() {
                return None;
            }
            let mut flat: u64 = 0;
            let mut stride: u64 = 1;
            for i in (0..axis_sizes.len()).rev() {
                let pos = mi[i];
                let size = axis_sizes[i];
                if pos >= size {
                    return None;
                }
                flat = flat.checked_add(pos.checked_mul(stride)?)?;
                stride = stride.checked_mul(size)?;
            }
            Some(flat as usize)
        }
        IndexFn::Lockstep { length } => {
            if mi.len() != 1 || mi[0] >= *length {
                return None;
            }
            Some(mi[0] as usize)
        }
        IndexFn::Modular { axis_sizes } => {
            if mi.len() != 1 || mi[0] >= cycle_length(axis_sizes) {
                return None;
            }
            Some(mi[0] as usize)
        }
        IndexFn::Concatenation { .. } => {
            let total = index_fn_size(idx);
            if mi.len() != 1 || mi[0] >= total {
                return None;
            }
            Some(mi[0] as usize)
        }
        IndexFn::Continuous { .. } | IndexFn::Hybrid { .. } => None,
    }
}

/// `true` when [`multi_index_to_flat`] returns a usable
/// position for in-range multi-indices over this `IndexFn`.
/// `false` for `Continuous` / `Hybrid` where the indexed
/// strategy emits quantiles, not lookups.
pub fn index_fn_supports_lookup(idx: &IndexFn) -> bool {
    !matches!(idx, IndexFn::Continuous { .. } | IndexFn::Hybrid { .. })
}

/// Cardinality of an `IndexFn`. Used by strategies to size
/// their output when no truncation is specified. Mirrors the
/// helper in `metadata.rs` but lives here to avoid a circular
/// dependency.
pub(crate) fn index_fn_size(idx: &IndexFn) -> u64 {
    match idx {
        IndexFn::Lattice { axis_sizes } => axis_sizes
            .iter()
            .copied()
            .fold(1u64, |a, b| a.saturating_mul(b)),
        IndexFn::Lockstep { length } => *length,
        IndexFn::Modular { axis_sizes } => cycle_length(axis_sizes),
        IndexFn::Concatenation { segment_sizes } => segment_sizes
            .iter()
            .copied()
            .fold(0u64, |a, b| a.saturating_add(b)),
        IndexFn::Continuous { .. } | IndexFn::Hybrid { .. } => 0,
    }
}

/// Lattice dimensionality of an `IndexFn`. Used by strategies
/// that branch on dimensionality (Extrema's corner count,
/// Lhs's per-axis stratification).
pub(crate) fn index_fn_dim(idx: &IndexFn) -> usize {
    match idx {
        IndexFn::Lattice { axis_sizes } => axis_sizes.len(),
        IndexFn::Continuous { intervals, .. } => intervals.len(),
        IndexFn::Hybrid {
            discrete_axes,
            continuous_axes,
            ..
        } => discrete_axes.len() + continuous_axes.len(),
        // A zip and a union are one axis of positions, which is what
        // `multi_index_to_flat` reads from them.
        IndexFn::Lockstep { .. } | IndexFn::Modular { .. } | IndexFn::Concatenation { .. } => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn for_name_dispatches_to_correct_strategy() {
        assert_eq!(for_name(StrategyName::Lex).name(), StrategyName::Lex);
        assert_eq!(for_name(StrategyName::Halton).name(), StrategyName::Halton);
        assert_eq!(
            for_name(StrategyName::Extrema).name(),
            StrategyName::Extrema
        );
    }

    #[test]
    fn index_fn_size_lattice() {
        let idx = IndexFn::Lattice {
            axis_sizes: vec![3, 4, 5],
        };
        assert_eq!(index_fn_size(&idx), 60);
    }

    #[test]
    fn index_fn_size_concatenation() {
        let idx = IndexFn::Concatenation {
            segment_sizes: vec![10, 20, 30],
        };
        assert_eq!(index_fn_size(&idx), 60);
    }

    #[test]
    fn index_fn_dim_classifies_correctly() {
        assert_eq!(
            index_fn_dim(&IndexFn::Lattice {
                axis_sizes: vec![3, 4]
            }),
            2
        );
        assert_eq!(index_fn_dim(&IndexFn::Lockstep { length: 10 }), 1);
        assert_eq!(
            index_fn_dim(&IndexFn::Concatenation {
                segment_sizes: vec![1, 2, 3]
            }),
            1
        );
    }

    /// Every strategy over a zip or a union emits every position of the
    /// input exactly once, one axis as long as the input, and never
    /// fails.
    #[test]
    fn one_axis_inputs_select_within_their_length() {
        let inputs = [
            IndexFn::Modular {
                axis_sizes: vec![2, 7, 3],
            },
            IndexFn::Concatenation {
                segment_sizes: vec![2, 3, 4],
            },
            IndexFn::Lockstep { length: 9 },
        ];
        for idx in &inputs {
            let total = index_fn_size(idx);
            for name in [
                StrategyName::Lex,
                StrategyName::ReverseLex,
                StrategyName::Diagonal,
                StrategyName::Antidiagonal,
                StrategyName::Extrema,
                StrategyName::Shells,
                StrategyName::Halton,
                StrategyName::Sobol,
                StrategyName::Lhs,
                StrategyName::Shuffle,
            ] {
                let full: Vec<u64> = for_name(name)
                    .select(idx, total, None, None)
                    .unwrap()
                    .iter()
                    .collect();
                let mut sorted = full.clone();
                sorted.sort_unstable();
                assert_eq!(
                    sorted,
                    (0..total).collect::<Vec<_>>(),
                    "{name:?} over {idx:?} is a permutation of its positions: {full:?}"
                );
            }
        }
    }

    /// The cells of `out` as a set, asserting none repeats.
    fn distinct(out: &[MultiIndex]) -> std::collections::BTreeSet<MultiIndex> {
        let set: std::collections::BTreeSet<MultiIndex> = out.iter().cloned().collect();
        assert_eq!(set.len(), out.len(), "a cell repeats: {out:?}");
        set
    }

    /// A sequence that reaches every cell is emitted in its own
    /// first-visit order, with the cells it revisits skipped.
    #[test]
    fn first_visits_keep_the_sequence_order() {
        // Points 1, 2, … land in cells 1, 2, 0, 1, 2, 0, … of one axis.
        let out = first_visits(&[3], 3, "test", |i| vec![i % 3]).unwrap();
        assert_eq!(out, vec![vec![1], vec![2], vec![0]]);
        let out = first_visits(&[3], 2, "test", |i| vec![i % 3]).unwrap();
        assert_eq!(out, vec![vec![1], vec![2]]);
        // Every point but each fourth repeats cell [1, 1].
        let cell = |i: u64| {
            if i.is_multiple_of(4) {
                vec![(i / 4) % 2, (i / 8) % 3]
            } else {
                vec![1, 1]
            }
        };
        let out = first_visits(&[2, 3], 6, "test", cell).unwrap();
        assert_eq!(
            out,
            vec![
                vec![1, 1],
                vec![1, 0],
                vec![0, 1],
                vec![0, 2],
                vec![1, 2],
                vec![0, 0]
            ]
        );
    }

    /// A sequence that never leaves one cell is completed in ascending
    /// lattice order, for every count up to the lattice's size, and the
    /// walk is bounded by the count asked for.
    #[test]
    fn first_visits_complete_what_the_sequence_does_not_reach() {
        let sizes = [2u64, 3, 2];
        let mut points = 0u64;
        let out = first_visits(&sizes, 12, "test", |_| {
            points += 1;
            vec![1, 2, 0]
        })
        .unwrap();
        assert_eq!(points, 256, "the walk reads max(8 n, 256) points");
        assert_eq!(out[0], vec![1, 2, 0]);
        assert_eq!(out.len(), 12);
        assert_eq!(distinct(&out).len(), 12);
        let mut rest = out[1..].to_vec();
        rest.sort();
        assert_eq!(rest, out[1..], "the completion ascends");
        assert_eq!(
            &out[1..4],
            [vec![0, 0, 0], vec![0, 0, 1], vec![0, 1, 0]],
            "last axis fastest"
        );
        for n in 0..=12u64 {
            let cut = first_visits(&sizes, n, "test", |_| vec![1, 2, 0]).unwrap();
            assert_eq!(cut, out[..n as usize], "n = {n}");
        }
    }

    /// Over a lattice whose size is past `u64`, with a sequence that
    /// reaches a single cell, a count is filled in steps of that count:
    /// the completion starts at the lattice's first cell and never
    /// scans the lattice.
    #[test]
    fn first_visits_over_a_huge_lattice_cost_the_count() {
        let sizes = vec![u64::MAX; 4];
        let mut points = 0u64;
        let out = first_visits(&sizes, 1000, "test", |_| {
            points += 1;
            vec![0, 0, 0, 5]
        })
        .unwrap();
        assert_eq!(points, 8000);
        assert_eq!(out.len(), 1000);
        distinct(&out);
        assert_eq!(out[0], vec![0, 0, 0, 5]);
        assert_eq!(out[1], vec![0, 0, 0, 0]);
        // 999 completed cells, passing the one the walk emitted.
        assert_eq!(out[999], vec![0, 0, 0, 999]);
    }

    /// The lattices the low-discrepancy permutation tests cover: one
    /// axis, two and three axes of equal and unequal sizes, sizes that
    /// are and are not powers of the Halton bases (2, 3, 5) or of
    /// Sobol's base 2, unit axes, and lattices of five and more axes,
    /// among them those whose sequence leaves cells unvisited within
    /// its walk (`[3; 5]` and `[9; 4]` under `Sobol`, `[2; 11]` under
    /// `Halton`).
    fn lattices() -> Vec<Vec<u64>> {
        vec![
            vec![1],
            vec![2],
            vec![7],
            vec![16],
            vec![100],
            vec![4, 4],
            vec![3, 3],
            vec![2, 3],
            vec![8, 27],
            vec![3, 5],
            vec![6, 4],
            vec![10, 10],
            vec![1, 7],
            vec![7, 1],
            vec![2, 2, 2],
            vec![2, 3, 5],
            vec![4, 6, 9],
            vec![5, 7, 11],
            vec![3, 1, 3, 2],
            vec![3; 5],
            vec![9; 4],
            vec![2; 11],
            vec![3, 4, 5, 6, 7],
        ]
    }

    /// An untruncated `halton` or `sobol` is a permutation of the
    /// lattice (comprehension_forms.md §7.5 N2): every position exactly
    /// once, the same on every call.
    #[test]
    fn an_untruncated_low_discrepancy_order_visits_every_tuple_exactly_once() {
        for name in [StrategyName::Halton, StrategyName::Sobol] {
            for axis_sizes in lattices() {
                let idx = IndexFn::Lattice {
                    axis_sizes: axis_sizes.clone(),
                };
                let total = index_fn_size(&idx);
                let strategy = for_name(name);
                let full: Vec<u64> = strategy
                    .select(&idx, total, None, None)
                    .unwrap()
                    .iter()
                    .collect();
                let mut sorted = full.clone();
                sorted.sort_unstable();
                assert_eq!(
                    sorted,
                    (0..total).collect::<Vec<_>>(),
                    "{name:?} over {axis_sizes:?}"
                );
                let again: Vec<u64> = strategy
                    .select(&idx, total, None, None)
                    .unwrap()
                    .iter()
                    .collect();
                assert_eq!(full, again, "{name:?} over {axis_sizes:?} is deterministic");
                let past: Vec<u64> = strategy
                    .select(&idx, total, Some(total + 5), None)
                    .unwrap()
                    .iter()
                    .collect();
                assert_eq!(
                    full, past,
                    "{name:?} over {axis_sizes:?}: a truncation past the lattice is the whole of it"
                );
            }
        }
    }

    /// A truncated `halton/n` or `sobol/n` emits exactly `min(n, total)`
    /// positions and none twice, for small counts, counts near the
    /// lattice's size, and counts between.
    #[test]
    fn a_truncated_low_discrepancy_order_never_repeats() {
        for name in [StrategyName::Halton, StrategyName::Sobol] {
            for axis_sizes in lattices() {
                let idx = IndexFn::Lattice {
                    axis_sizes: axis_sizes.clone(),
                };
                let total = index_fn_size(&idx);
                let strategy = for_name(name);
                let counts = (0..=total).filter(|n| *n <= 40 || total - n <= 8 || n % 251 == 0);
                for n in counts {
                    let cut: Vec<u64> = strategy
                        .select(&idx, total, Some(n), None)
                        .unwrap()
                        .iter()
                        .collect();
                    assert_eq!(cut.len() as u64, n, "{name:?}/{n} over {axis_sizes:?}");
                    let mut sorted = cut.clone();
                    sorted.sort_unstable();
                    sorted.dedup();
                    assert_eq!(
                        sorted.len() as u64,
                        n,
                        "{name:?}/{n} over {axis_sizes:?} repeats a position"
                    );
                    assert!(cut.iter().all(|p| *p < total));
                }
            }
        }
    }

    /// A truncated order over a lattice of 10^12 and of more than
    /// `u64::MAX` cells emits its count of distinct positions without
    /// reading the lattice.
    #[test]
    fn a_truncated_low_discrepancy_order_over_a_huge_lattice_is_distinct() {
        for name in [StrategyName::Halton, StrategyName::Sobol] {
            let idx = IndexFn::Lattice {
                axis_sizes: vec![1_000_000, 1_000_000],
            };
            let total = index_fn_size(&idx);
            let cut: Vec<u64> = for_name(name)
                .select(&idx, total, Some(1000), None)
                .unwrap()
                .iter()
                .collect();
            let set: std::collections::BTreeSet<u64> = cut.iter().copied().collect();
            assert_eq!((cut.len(), set.len()), (1000, 1000), "{name:?}");
        }
        let wide = IndexFn::Lattice {
            axis_sizes: vec![u64::MAX / 3; 3],
        };
        let cells = halton::halton_multi_indices(&wide, Some(500));
        assert_eq!(distinct(&cells).len(), 500);
        let cells = sobol::sobol_multi_indices(&wide, Some(500));
        assert_eq!(distinct(&cells).len(), 500);
    }
}

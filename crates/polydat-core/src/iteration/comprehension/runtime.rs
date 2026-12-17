// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Runtime evaluator — walks an algebra [`Comprehension`] AST
//! against a [`Lookup`] scope (a `PolydatKernel` or a `Layered`
//! view) to produce typed coordinate tuples.
//!
//! ## Why this is separate from the static IR interpreter
//!
//! The static IR interpreter (`super::ir::interpreter`) walks
//! a compiled stack-machine program over fully-statically-
//! resolvable `Source` variants (`IntRange`, `Literal`). It
//! has no notion of a runtime parent kernel, which is correct
//! for the consumption surfaces it serves
//! (comprehension_forms.md §9.5).
//!
//! Runtime comprehension evaluation is fundamentally different:
//!
//! - **Source-text evaluation requires the parent kernel.**
//!   `Source::Generator { expr: "pre_{outer}" }` and
//!   `Source::WorkloadParamList { name }` resolve against the
//!   parent kernel's chain — `{outer}` substitution via
//!   [`interpolate_via_kernel`](crate::kernel::interp::interpolate_via_kernel), `kernel.lookup(name)` for
//!   workload params.
//! - **Cartesian is dependent-tuple, not independent.** Clause
//!   N's spec text may reference iter-vars from clauses
//!   1..N-1. Prior-axis values are layered in front of the
//!   scope (`Layered`) so each clause evaluates against the
//!   correct context: the dependent product of
//!   comprehension_forms.md §3.2.
//! - **Filter predicates evaluate against per-tuple scopes.**
//!   A [`CompiledPredicate`] parses the predicate once and tests
//!   each tuple: its boolean structure over the tuple's values
//!   directly, and any richer sub-expression evaluated as a Polydat
//!   expression over a `Layered` view of the scope, each whole
//!   operand bound to the value it reads rather than written into
//!   the text, charged to the scope's ledger.
//!
//! All three rest on the kernel's own primitives; this evaluator
//! is the algebra-typed entry point to them.
//!
//! ## What this owns
//!
//! [`evaluate_indexed`] is the public surface:
//! `(validated algebra AST + scope) → IndexedTuples`, the tuples
//! addressed by position and computed when asked for;
//! [`evaluate_for_iteration`] computes them all. Every evaluator here
//! takes a [`Validated`], which only
//! [`validate`](crate::iteration::comprehension::validate()) produces
//! from a tree, so none evaluates a tree no validation judged
//! (comprehension_forms.md §9.6). The tuples carry polydat [`Value`]s, which the
//! caller binds into a kernel over the body's program, one per tuple.
//! [`evaluate_for_iteration_materialized`] is the reference the
//! index-addressed evaluator is held to: every node materializes.
//!
//! Order modifiers route through `Strategy::select`
//! (comprehension_forms.md §10.7.8): each node returns its tuples
//! paired with the [`IndexFn`] they satisfy, and the Order node
//! selects positions from that shape and the tuple count. An order
//! over a filter selects through `Strategy::select_surviving`, ranking
//! the survivors by their positions in the filter's input (§5 V5). V4
//! fires again at this site, against the evaluated shape. An order's
//! own output is addressed through its selection, one axis as long as
//! the selection (§3.6), so an order over an order selects from it.
//!
//! ## What this does NOT own
//!
//! - Per-iteration kernel construction. The evaluator returns
//!   tuples; the caller binds each into a kernel over the body's
//!   program — `TraversalStream` for a `for` statement, the
//!   renderer for a tile's projection.

#[cfg(test)]
use std::sync::Arc;

use crate::ast::Value;
use crate::iteration::comprehension::ast::Comprehension;
use crate::iteration::comprehension::cardinality::{CardinalityClass, Interval, ProductMeasure};
use crate::iteration::comprehension::eval::{ResolvedSource, ResolvedValues, resolve_source};
use crate::iteration::comprehension::eval_source::{EvalContext, NoneRead, evaluate_reading};
use crate::iteration::comprehension::measure::AxisMeasure;
use crate::iteration::comprehension::metadata::{IndexFn, cycle_length};
use crate::iteration::comprehension::predicate::CompiledPredicate;
use crate::iteration::comprehension::source::Source;
use crate::iteration::comprehension::strategies::{Selection, ranked_filter, shape_input};
use crate::iteration::comprehension::strategy::StrategyName;
use crate::iteration::comprehension::validate::Validated;
#[cfg(test)]
use crate::kernel::PolydatKernel;
use crate::kernel::interp::Lookup;

/// Runtime tuple type — polydat-Value-based to preserve Ext
/// typing (Partition / Json / etc.) through the iteration
/// pipeline. The algebra layer's
/// [`Tuple`](crate::iteration::comprehension::strategies::Tuple) uses
/// [`TupleValue`](crate::iteration::comprehension::strategies::TupleValue)
/// which is scalar-only; this `RuntimeTuple`
/// is what the executor actually wants for per-iteration
/// kernel binding via [`PolydatKernel::for_iteration`](crate::kernel::PolydatKernel::for_iteration).
pub type RuntimeTuple = Vec<(String, Value)>;

/// Per-node result of the runtime walker.
///
/// `tuples` is the materialized stream in source order
/// (matches the runtime walker's natural enumeration — head
/// axis varies slowest in cartesian, sequential in union,
/// lockstep in zip). `index_fn` is the addressing scheme the
/// stream satisfies; `None` when the stream is non-addressable
/// (a filter's output, a dependent cartesian whose axes vary, a
/// truncated `Lex` order over either).
struct EvaluatedNode {
    tuples: Vec<RuntimeTuple>,
    index_fn: Option<IndexFn>,
}

/// Errors the runtime evaluator surfaces.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeError {
    /// Source evaluation failed (interpolation error,
    /// eval_const_expr error, unsupported source shape, etc.).
    SourceEval {
        /// The clause's element name.
        var: String,
        /// The source text.
        source: String,
        /// The underlying reason.
        message: String,
    },
    /// Filter predicate evaluation failed.
    FilterEval {
        /// The predicate text.
        predicate: String,
        /// The underlying reason.
        message: String,
    },
    /// Strategy application failed.
    OrderEval {
        /// The strategy applied.
        strategy: StrategyName,
        /// The underlying reason.
        message: String,
    },
    /// V4 (comprehension_forms.md §5) violation — strategy rejects
    /// the input's addressing shape at invocation time (§10.7.8).
    StrategyRejectsInput {
        /// The strategy applied.
        strategy: StrategyName,
        /// The input's addressing scheme, if one was claimed.
        index_fn: Option<IndexFn>,
    },
    /// A shape the runtime evaluator cannot evaluate: a discrete
    /// clause referencing an axis beside a continuous one in a
    /// sampled space, a cartesian or union of more than 2^64 tuples,
    /// or a source asking for a scope the evaluator did not supply.
    UnsupportedShape(String),
    /// A strict zip's operands have different lengths. The traversal
    /// evaluators report it at open; a stream reports it when one
    /// operand ends before the others, after the tuples before it.
    ZipLengthMismatch {
        /// Each operand's tuple count, in operand order.
        lengths: Vec<u64>,
    },
    /// The kernel of one tuple could not be bound under the traversal's
    /// parent ([`KernelScope::scope`](crate::iteration::comprehension::surfaces::KernelScope::scope)):
    /// a tuple element the kernel does not declare
    /// ([`WriteError::UnknownWire`](crate::kernel::WriteError::UnknownWire))
    /// or whose input refuses it, a parent value the kernel's input
    /// refuses ([`WriteError::FromParent`](crate::kernel::WriteError::FromParent),
    /// `OutOfRange`), or a const that fails at initialization.
    ScopeBind {
        /// The tuple the kernel was being bound for.
        coords: crate::iteration::comprehension::strategies::Tuple,
        /// Why binding failed.
        error: std::sync::Arc<crate::KernelError>,
    },
}

impl std::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RuntimeError::SourceEval {
                var,
                source,
                message,
            } => {
                write!(f, "for_each clause '{var} in {source}': {message}")
            }
            RuntimeError::FilterEval { predicate, message } => {
                write!(f, "comprehension filter '{predicate}': {message}")
            }
            RuntimeError::OrderEval { strategy, message } => {
                write!(f, "order strategy {strategy:?}: {message}")
            }
            RuntimeError::StrategyRejectsInput { strategy, index_fn } => write!(
                f,
                "order strategy {strategy:?} rejects input shape {index_fn:?} \
                 (V4: per-strategy IndexFn contract; see comprehension_forms.md §3.6's \
                 strategy table)"
            ),
            RuntimeError::UnsupportedShape(msg) => write!(f, "{msg}"),
            RuntimeError::ZipLengthMismatch { lengths } => {
                write!(f, "zip strict: child lengths differ ({lengths:?})")
            }
            RuntimeError::ScopeBind { coords, error } => {
                write!(f, "binding the scope of tuple (")?;
                for (i, (name, value)) in coords.bindings.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{name}={value:?}")?;
                }
                write!(f, "): {error}")
            }
        }
    }
}

impl std::error::Error for RuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RuntimeError::ScopeBind { error, .. } => Some(error.as_ref()),
            _ => None,
        }
    }
}

/// Evaluate a comprehension against a scope and produce the
/// typed coordinate-tuple list.
///
/// `scope` is where names resolve: the body's kernel with the
/// parent's cascaded wires, or any other [`Lookup`]. A clause with no
/// values yields no tuples, which is what an empty clause means.
///
/// This is [`evaluate_indexed`] with every tuple computed.
pub fn evaluate_for_iteration(
    comp: &Validated,
    scope: &dyn Lookup,
) -> Result<Vec<RuntimeTuple>, RuntimeError> {
    evaluate_indexed(comp, scope).map(|t| t.to_vec())
}

/// [`evaluate_for_iteration`], and what each leaf clause yielded on the
/// way ([`ClauseYield`]).
///
/// The counts come off the evaluation that already happened — the
/// evaluator stands at each clause holding its name, its source and its
/// values — so nothing is evaluated twice to produce them, and the
/// record is one entry per leaf rather than one per tuple.
///
/// This is how a host says something about an empty clause. Emptiness
/// stays a legal value here and the policy stays with the caller: read
/// the clauses whose `evaluations` is non-zero and whose `values` is
/// zero, and warn, fail, or ignore as that host requires. A clause the
/// construction could already count as empty is a validation warning
/// instead ([`super::validate::ValidationWarning::EmptySource`]).
pub fn evaluate_for_iteration_reported(
    comp: &Validated,
    scope: &dyn Lookup,
) -> Result<EvaluatedIteration, RuntimeError> {
    evaluate_for_iteration_with_none_reads(comp, scope).map(|(evaluated, _)| evaluated)
}

/// [`evaluate_for_iteration_reported`], and for each clause the names
/// whose reads of None made an evaluation of its source yield nothing
/// ([`NoneReads`]).
///
/// A source that reads a name `scope` does not have, or a name bound to
/// None, yields nothing (comprehension_forms.md §5 V3): a compile
/// refuses the first kind, and this evaluator, which compiles nothing,
/// reads it as None, as it does a composition nothing binds. A host
/// that holds such a name as an error, naming the clause, reads the
/// clause's entry here instead of checking the scope again.
pub fn evaluate_for_iteration_with_none_reads(
    comp: &Validated,
    scope: &dyn Lookup,
) -> Result<(EvaluatedIteration, NoneReads), RuntimeError> {
    let comp = comp.tree();
    let mut state = EvalState::new(comp, scope, KernelForm::Literal);
    let (node, _) = state.index_node(comp, &[])?;
    let tuples = IndexedTuples { node }.to_vec();
    Ok(state.finish(tuples))
}

/// Evaluate a comprehension against a scope to its tuples addressed by
/// position (comprehension_forms.md §10.2 R2).
///
/// Every source is evaluated here, so every source error surfaces
/// here, but a tuple is computed only when it is asked for. A clause
/// over a range holds its bounds, a clause over any other source holds
/// its values, an independent cartesian, a zip, and a union hold their
/// operands, and an order holds its operand and the positions its
/// strategy selected from the operand's shape. A node with no closed
/// form over its operands holds its tuples: a filter's survivors, a
/// cartesian whose sources reference an earlier axis, and an order
/// that samples a continuous space. `order halton/100` over a large
/// product therefore holds the product's axes and 100 positions, and
/// over a filter of that product it holds the axes and the positions of
/// the survivors it keeps.
///
/// The tuples are exactly those [`evaluate_for_iteration_materialized`]
/// produces, in the same order, and the clause yields it reports are
/// the same.
///
/// Like every evaluator here it takes a [`Validated`], the proof that
/// [`validate`](crate::iteration::comprehension::validate()) accepted
/// the tree (comprehension_forms.md §9.6): an evaluator never sees a
/// tree no validation judged.
pub fn evaluate_indexed(
    comp: &Validated,
    scope: &dyn Lookup,
) -> Result<IndexedTuples, RuntimeError> {
    evaluate_indexed_tree(comp.tree(), scope)
}

/// [`evaluate_indexed`] for a comprehension a program evaluates while it
/// runs, a `for` statement's traversal when it opens and a tile's
/// projection when it renders: each source's expression writes its
/// operands as `extern`s of their types
/// ([`BoundKernels::per_cycle`](crate::dsl::compile::BoundKernels::per_cycle)),
/// so an operand that moves from one evaluation to the next builds the
/// expression's program once per process, not once per value.
///
/// Each filter's predicate is evaluated in `predicates`, which the caller
/// keeps across evaluations of `comp` ([`PredicateKernels`]): an
/// expression of a predicate then writes its operands into a kernel an
/// earlier tuple or evaluation built and pulls.
pub(crate) fn evaluate_indexed_per_cycle(
    comp: &Validated,
    scope: &dyn Lookup,
    predicates: &PredicateKernels,
) -> Result<IndexedTuples, RuntimeError> {
    let comp = comp.tree();
    let mut state = EvalState::new(comp, scope, KernelForm::PerCycle);
    state.predicates = Some(predicates);
    let (node, _) = state.index_node(comp, &[])?;
    Ok(IndexedTuples { node })
}

/// The predicates of a comprehension's filters, each parsed once and
/// evaluated per cycle ([`CompiledPredicate::per_cycle`]), kept by an
/// owner that evaluates the comprehension again and again: a fold's
/// program ([`SourceKernels`]), a `for` statement's traversal, a tile's
/// projection. Each predicate's expressions are built once, over
/// operands of their types, and evaluated in kernels the predicate keeps
/// across tuples and across evaluations, one per expression; an
/// evaluation takes a kernel out while it evaluates, so two threads (two
/// fibers over one program) evaluating through one set each use a kernel
/// of their own, and a kernel is never used by two evaluations at once.
/// A clone holds no kernel of the original's.
///
/// Two filters with the same text share one predicate, which evaluates
/// them alike.
#[derive(Debug, Clone, Default)]
pub(crate) struct PredicateKernels {
    predicates: Vec<CompiledPredicate>,
}

impl PredicateKernels {
    /// A predicate for each filter of `comp`, holding no kernel yet.
    pub(crate) fn of(comp: &Comprehension) -> Self {
        let mut texts: Vec<&str> = Vec::new();
        filter_texts(comp, &mut texts);
        PredicateKernels {
            predicates: texts
                .into_iter()
                .map(CompiledPredicate::per_cycle)
                .collect(),
        }
    }

    /// The predicate of the filter whose text is `text`.
    fn get(&self, text: &str) -> Option<&CompiledPredicate> {
        self.predicates.iter().find(|p| p.text() == text)
    }

    /// Build each predicate's expressions over operands of the types
    /// `type_of` gives the names they read
    /// ([`CompiledPredicate::prepare`]): what the build does when it
    /// builds a comprehension a program evaluates, so a predicate
    /// expression that calls an unknown node, or has a type error over
    /// its operands' types, is refused then, naming the predicate.
    pub(crate) fn prepare(
        &self,
        type_of: &dyn Fn(&str) -> Option<crate::ast::PortType>,
        ledger: &std::sync::Arc<crate::kernel::CompileLedger>,
    ) -> Result<(), String> {
        for predicate in &self.predicates {
            predicate
                .prepare(type_of, ledger)
                .map_err(|e| format!("predicate `{}`: {e}", predicate.text()))?;
        }
        Ok(())
    }
}

/// The text of each filter of `c`, once each, in tree order.
fn filter_texts<'a>(c: &'a Comprehension, out: &mut Vec<&'a str>) {
    match c {
        Comprehension::Clause { .. } => {}
        Comprehension::Cartesian { children }
        | Comprehension::Zip { children, .. }
        | Comprehension::Union { children } => {
            for child in children {
                filter_texts(child, out);
            }
        }
        Comprehension::Filter { child, predicate } => {
            if !out.contains(&predicate.as_str()) {
                out.push(predicate);
            }
            filter_texts(child, out);
        }
        Comprehension::Order { child, .. } => filter_texts(child, out),
    }
}

/// [`evaluate_indexed`], each leaf clause's source expressions evaluated
/// in the kernels `kept` holds for it, which the caller keeps across
/// evaluations of `comp` ([`SourceKernels`]): a source over an
/// expression (`vals[1..4]`, `vec_tail(xs, n)`) then writes its operands
/// into a kernel built by an earlier evaluation and pulls, where
/// [`evaluate_indexed`] builds that kernel again on every evaluation.
/// The tuples are the same as [`evaluate_indexed_per_cycle`]'s. `kept`
/// made for another tree than `comp`'s (another count of leaves) is not
/// used.
pub(crate) fn evaluate_indexed_kept(
    comp: &Validated,
    scope: &dyn Lookup,
    kept: &SourceKernels,
) -> Result<IndexedTuples, RuntimeError> {
    let comp = comp.tree();
    let mut state = EvalState::new_kept(comp, scope, kept);
    state.predicates = Some(&kept.predicates);
    let (node, _) = state.index_node(comp, &[])?;
    Ok(IndexedTuples { node })
}

/// The kernels a comprehension's sources evaluate their expressions in,
/// one [`BoundKernels`](crate::dsl::compile::BoundKernels) per leaf
/// clause in tree order, kept by an owner that evaluates the
/// comprehension again and again, a fold's program
/// ([`evaluate_indexed_kept`]). Each writes its operands as `extern`s of
/// their types
/// ([`BoundKernels::per_cycle`](crate::dsl::compile::BoundKernels::per_cycle)).
/// Each evaluation takes a kernel out while it evaluates, so two threads
/// evaluating through one set each use a kernel of their own. A clone
/// holds no kernel of the original's.
///
/// Beside each leaf's kernels is its source's text read once, when the
/// set is made, into the form the cascade of source forms takes for it
/// ([`ResolvedSource`]), where the text has one: an evaluation of that
/// leaf runs straight from the form and reads no text.
#[derive(Debug, Clone, Default)]
pub(crate) struct SourceKernels {
    leaves: Vec<crate::dsl::compile::BoundKernels>,
    resolved: Vec<Option<ResolvedSource>>,
    /// The comprehension's filters' predicates, kept with their kernels
    /// across evaluations as the sources' are.
    pub(crate) predicates: PredicateKernels,
}

impl SourceKernels {
    /// No kernel yet, one per-cycle set for each leaf clause of `comp`,
    /// and each leaf's source resolved where its text has a form
    /// ([`resolve_source`]).
    pub(crate) fn of(comp: &Validated) -> Self {
        fn walk(node: &Comprehension, out: &mut Vec<Option<ResolvedSource>>) {
            match node {
                Comprehension::Clause { source, .. } => out.push(match source {
                    Source::Generator { expr, .. } => resolve_source(expr),
                    Source::WorkloadParamList { name, .. } => {
                        resolve_source(&format!("{{{name}}}"))
                    }
                    _ => None,
                }),
                Comprehension::Cartesian { children }
                | Comprehension::Zip { children, .. }
                | Comprehension::Union { children } => {
                    for child in children {
                        walk(child, out);
                    }
                }
                Comprehension::Filter { child, .. } | Comprehension::Order { child, .. } => {
                    walk(child, out)
                }
            }
        }
        let mut resolved = Vec::new();
        walk(comp.tree(), &mut resolved);
        SourceKernels {
            leaves: resolved
                .iter()
                .map(|_| crate::dsl::compile::BoundKernels::per_cycle())
                .collect(),
            resolved,
            predicates: PredicateKernels::of(comp.tree()),
        }
    }
}

/// [`evaluate_indexed`] over a tree whose validation the caller
/// answers for: the IR interpreter's `ORDER_MATERIALIZE` evaluates the
/// order its op holds, a subtree of the validated tree its program was
/// compiled from, and validation accepts a tree only when it accepts
/// every subtree.
pub(in crate::iteration::comprehension) fn evaluate_indexed_tree(
    comp: &Comprehension,
    scope: &dyn Lookup,
) -> Result<IndexedTuples, RuntimeError> {
    let mut state = EvalState::new(comp, scope, KernelForm::Literal);
    let (node, _) = state.index_node(comp, &[])?;
    Ok(IndexedTuples { node })
}

/// The reference evaluator: every node materializes its tuples, and a
/// cartesian evaluates each later axis once per tuple of the axes
/// before it.
///
/// [`evaluate_indexed`] must yield exactly these tuples in exactly
/// this order, and report the same clause yields; the equivalence
/// harness compares the two over every comprehension shape.
pub fn evaluate_for_iteration_materialized(
    comp: &Validated,
    scope: &dyn Lookup,
) -> Result<EvaluatedIteration, RuntimeError> {
    evaluate_for_iteration_materialized_with_none_reads(comp, scope).map(|(evaluated, _)| evaluated)
}

/// [`evaluate_for_iteration_materialized`], and the clauses' None reads
/// as [`evaluate_for_iteration_with_none_reads`] reports them; the
/// equivalence harness compares the two.
pub fn evaluate_for_iteration_materialized_with_none_reads(
    comp: &Validated,
    scope: &dyn Lookup,
) -> Result<(EvaluatedIteration, NoneReads), RuntimeError> {
    let comp = comp.tree();
    let mut state = EvalState::new(comp, scope, KernelForm::Literal);
    let tuples = state.evaluate_node(comp, &[])?.tuples;
    Ok(state.finish(tuples))
}

/// A comprehension's tuples addressed by position: each tuple is
/// computed from its position when asked for ([`evaluate_indexed`]).
#[derive(Debug, Clone)]
pub struct IndexedTuples {
    node: Indexed,
}

impl IndexedTuples {
    /// How many tuples there are.
    pub fn len(&self) -> u64 {
        self.node.len()
    }

    /// Whether there are no tuples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The tuple at position `i`, or `None` past the end.
    pub fn get(&self, i: u64) -> Option<RuntimeTuple> {
        if i >= self.len() {
            return None;
        }
        let mut out = RuntimeTuple::new();
        self.node.append_at(i, &mut out);
        Some(out)
    }

    /// The values of the tuple at position `i`, in tuple order, into
    /// `out`, which is cleared first; `false`, with `out` empty, past
    /// the end.
    ///
    /// [`Self::get`] without the names: a consumer that knows the
    /// tuple's names, as a `fold` does from the comprehension it
    /// compiled, reads each position into one buffer it keeps, and a
    /// position whose values are numbers allocates nothing.
    pub fn values_at(&self, i: u64, out: &mut Vec<Value>) -> bool {
        out.clear();
        if i >= self.len() {
            return false;
        }
        self.node.append_values_at(i, out);
        true
    }

    /// The tuple at position `i`, which is below [`Self::len`], as the
    /// slot bits of its values, one per element into `out`, each a
    /// value of the one-slot type `types` gives its element
    /// (`compile::fold::carrier_bits`): what a `fold` run as rounds
    /// writes per tuple, with no `Value` made for a range's element.
    /// `false`, with `out` partly written, when an element is not a
    /// value of its type, for the caller to read the tuple through
    /// [`Self::values_at`].
    pub(crate) fn carrier_bits_at(
        &self,
        i: u64,
        types: &[crate::ast::PortType],
        out: &mut [u64],
    ) -> bool {
        let mut at = 0;
        self.node.carrier_bits_at(i, types, out, &mut at) && at == types.len()
    }

    /// When the tuples are one integer range's values, one element
    /// each: the bits of the first value and the step between one and
    /// the next, so the value at `i` is `first + i * step` in wrapping
    /// 64-bit arithmetic, as [`Self::carrier_bits_at`] gives it. `None`
    /// for any other comprehension.
    pub(crate) fn range_bits(&self) -> Option<(u64, u64)> {
        self.range_values()
            .map(|range| (range.lo as u64, range.step as u64))
    }

    /// When the tuples are one integer range's values, one element
    /// each: the range, whose [`RangeValues::at`] is the value
    /// [`Self::values_at`] gives at a position, with no buffer and no
    /// walk of the comprehension per position. `None` for any other
    /// comprehension.
    pub(crate) fn range_values(&self) -> Option<RangeValues> {
        match &self.node {
            Indexed::Clause {
                values: ClauseValues::Range { lo, step, kind, .. },
                ..
            } => Some(RangeValues {
                lo: *lo,
                step: *step,
                signed: matches!(
                    kind,
                    Some(crate::iteration::comprehension::source::LiteralKind::I64)
                ),
            }),
            _ => None,
        }
    }

    /// The tuples of a zip of `lists`, each a list value of one carrier
    /// or of strings, all of one length: the tuple at `i` holds each
    /// list's element at `i`, in the order the lists are given, as a
    /// comprehension that reads each list by name and zips the reads
    /// yields them (`for (a, b) in (xs, ys)`). The elements are read from
    /// the lists when asked for, so nothing is copied, and for one list
    /// nothing is allocated. The tuples have no names: a consumer reads
    /// them by position ([`Self::values_at`], [`Self::carrier_bits_at`]),
    /// as a carried fold does (`kernel::stream`).
    ///
    /// # Panics
    ///
    /// When `lists` is empty, or a list is of no such type or of another
    /// length than the first.
    pub(crate) fn of_lists(mut lists: Vec<Value>) -> Self {
        if lists.len() == 1 {
            return Self::of_list(lists.pop().expect("one list"));
        }
        assert!(!lists.is_empty(), "a zip of lists reads one at least");
        let len = typed_len(&lists[0]);
        for list in &lists {
            assert!(
                matches!(
                    list,
                    Value::VecU64(_)
                        | Value::VecI64(_)
                        | Value::VecF64(_)
                        | Value::VecBool(_)
                        | Value::VecStr(_)
                ) && typed_len(list) == len,
                "a zip of lists of one length"
            );
        }
        let clause = |list: Value| Indexed::Clause {
            name: String::new(),
            values: ClauseValues::Typed(list),
        };
        IndexedTuples {
            node: Indexed::Lockstep {
                children: lists.into_iter().map(clause).collect(),
                len,
            },
        }
    }

    /// [`Self::of_lists`] of one list: its elements, one per tuple, with
    /// nothing allocated.
    ///
    /// # Panics
    ///
    /// When `list` is no list of one carrier or of strings.
    pub(crate) fn of_list(list: Value) -> Self {
        assert!(
            matches!(
                list,
                Value::VecU64(_)
                    | Value::VecI64(_)
                    | Value::VecF64(_)
                    | Value::VecBool(_)
                    | Value::VecStr(_)
            ),
            "a list of one carrier or of strings"
        );
        IndexedTuples {
            node: Indexed::Clause {
                name: String::new(),
                values: ClauseValues::Typed(list),
            },
        }
    }

    /// Every tuple, in order.
    pub fn iter(&self) -> impl Iterator<Item = RuntimeTuple> + '_ {
        (0..self.len()).filter_map(|i| self.get(i))
    }

    /// Every tuple, computed now.
    pub fn to_vec(&self) -> Vec<RuntimeTuple> {
        self.iter().collect()
    }

    /// How many tuples and selected positions this holds: the working
    /// set of the evaluation (comprehension_forms.md §6.3, §9.3).
    ///
    /// A node with no closed form over its operands holds its tuples (a
    /// filter's survivors, a dependent cartesian, the samples of an
    /// order over a continuous space), and an order holds the positions
    /// its strategy selected, one per tuple it emits; a prefix and a
    /// reversal are held as their bounds and count nothing. A clause's
    /// values are its source's and are not counted, and neither is
    /// what a strategy used while it selected and has since released
    /// (`extrema` and `shells` rank the whole index space, §6.3).
    ///
    /// This is what the IR interpreter reports for an
    /// `ORDER_MATERIALIZE`
    /// ([`TupleStream::holdings`](crate::iteration::comprehension::ir::TupleStream::holdings)),
    /// and what `check_bounds` bounds.
    pub fn held(&self) -> u64 {
        self.node.held()
    }
}

/// One node of an evaluated comprehension, answering the tuple at a
/// position.
#[derive(Debug, Clone)]
enum Indexed {
    /// Materialized tuples: a node with no closed form over its
    /// operands.
    Tuples(Vec<RuntimeTuple>),
    /// One clause's values.
    Clause { name: String, values: ClauseValues },
    /// An independent cartesian: the children's tuples at the
    /// mixed-radix digits of the position, the last child least
    /// significant.
    Product {
        children: Vec<Indexed>,
        lens: Vec<u64>,
        len: u64,
    },
    /// A strict or truncating zip: every child's tuple at the position.
    Lockstep { children: Vec<Indexed>, len: u64 },
    /// A cycle zip: every child's tuple at the position modulo its
    /// length. An empty child empties the zip, so no position reaches
    /// one.
    Cycle { children: Vec<Indexed>, len: u64 },
    /// A union: the child whose segment holds the position.
    Concat { children: Vec<Indexed>, len: u64 },
    /// An order: the child's tuple at the selected position.
    Select {
        child: Box<Indexed>,
        selection: Selection,
    },
}

/// A clause's values, each computed from its position.
#[derive(Debug, Clone)]
enum ClauseValues {
    /// `lo, lo + step, …`, `len` of them: an integer range, its values
    /// of `kind`.
    Range {
        lo: i64,
        step: i64,
        len: u64,
        kind: Option<crate::iteration::comprehension::source::LiteralKind>,
    },
    /// Any other source's evaluated values.
    List(Vec<Value>),
    /// The elements of one list value (`Value::VecU64`, `VecI64`,
    /// `VecF64`, `VecBool` or `VecStr`), each read from the list at its
    /// position: what a list read by name yields, with no value made
    /// per element until one is asked for ([`IndexedTuples::of_lists`]).
    Typed(Value),
}

/// The element at `i` of `list`, a list value [`ClauseValues::Typed`]
/// holds, as the value a list read yields for it.
#[inline]
fn typed_at(list: &Value, i: usize) -> Value {
    match list {
        Value::VecU64(v) => Value::U64(v[i]),
        Value::VecI64(v) => Value::I64(v[i]),
        Value::VecF64(v) => Value::F64(v[i]),
        Value::VecBool(v) => Value::Bool(v[i]),
        Value::VecStr(v) => Value::Str(v[i].clone()),
        _ => unreachable!("a typed clause holds a list of one carrier or of strings"),
    }
}

/// How many elements `list`, a list value [`ClauseValues::Typed`]
/// holds, has.
fn typed_len(list: &Value) -> u64 {
    (match list {
        Value::VecU64(v) => v.len(),
        Value::VecI64(v) => v.len(),
        Value::VecF64(v) => v.len(),
        Value::VecBool(v) => v.len(),
        Value::VecStr(v) => v.len(),
        _ => 0,
    }) as u64
}

/// The values of one integer range, as [`IndexedTuples::range_values`]
/// gives them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RangeValues {
    lo: i64,
    step: i64,
    /// An `i64` range, whose values are `i64`; a `u64` one otherwise.
    signed: bool,
}

impl RangeValues {
    /// The value at position `i`, below the range's length: `lo + i *
    /// step` in wrapping 64-bit arithmetic, which is the exact value
    /// (`eval_source::int_range_value`), of the range's kind.
    #[inline]
    pub(crate) fn at(&self, i: u64) -> Value {
        let v = self.lo.wrapping_add((i as i64).wrapping_mul(self.step));
        if self.signed {
            Value::I64(v)
        } else {
            Value::U64(v as u64)
        }
    }
}

impl ClauseValues {
    fn len(&self) -> u64 {
        match self {
            ClauseValues::Range { len, .. } => *len,
            ClauseValues::List(values) => values.len() as u64,
            ClauseValues::Typed(list) => typed_len(list),
        }
    }

    /// The bits of the value at `i` as a value of the one-slot type
    /// `ty`, or `None` when it is not one: [`Self::at`] without the
    /// `Value`, for a range.
    #[inline]
    fn bits_at(&self, i: u64, ty: crate::ast::PortType) -> Option<u64> {
        use crate::ast::PortType;
        use crate::iteration::comprehension::source::LiteralKind;
        match self {
            // As `int_range_value` computes it: the value is an `i64`
            // for a signed range and a `u64` otherwise, of the same
            // bits.
            ClauseValues::Range { lo, step, kind, .. } => {
                let signed = matches!(kind, Some(LiteralKind::I64));
                let fits = if signed {
                    ty == PortType::I64
                } else {
                    ty == PortType::U64
                };
                fits.then(|| (i128::from(*lo) + i128::from(i) * i128::from(*step)) as i64 as u64)
            }
            ClauseValues::List(values) => {
                crate::compile::fold::carrier_bits(ty, &values[i as usize])
            }
            // A number read from its list as `carrier_bits` reads the
            // value a list read yields for it; a string is no carrier.
            ClauseValues::Typed(list) => {
                let i = i as usize;
                match (list, ty) {
                    (Value::VecF64(v), PortType::F64) => Some(v[i].to_bits()),
                    (Value::VecBool(v), PortType::Bool) => Some(u64::from(v[i])),
                    (
                        Value::VecI64(v),
                        PortType::I64 | PortType::I8 | PortType::I16 | PortType::I32,
                    ) => Some(v[i] as u64),
                    (
                        Value::VecU64(v),
                        PortType::U64
                        | PortType::U32
                        | PortType::U16
                        | PortType::U8
                        | PortType::F32
                        | PortType::F16,
                    ) => Some(v[i]),
                    _ => None,
                }
            }
        }
    }

    fn at(&self, i: u64) -> Value {
        match self {
            // A range's values are of its kind, as its evaluated
            // source gives them.
            ClauseValues::Range { lo, step, kind, .. } => {
                crate::iteration::comprehension::eval_source::int_range_value(*kind, *lo, *step, i)
            }
            ClauseValues::List(values) => values[i as usize].clone(),
            ClauseValues::Typed(list) => typed_at(list, i as usize),
        }
    }
}

impl Indexed {
    /// The tuples and selected positions held here and beneath
    /// ([`IndexedTuples::held`]).
    fn held(&self) -> u64 {
        match self {
            Indexed::Tuples(tuples) => tuples.len() as u64,
            Indexed::Clause { .. } => 0,
            Indexed::Product { children, .. }
            | Indexed::Lockstep { children, .. }
            | Indexed::Cycle { children, .. }
            | Indexed::Concat { children, .. } => children
                .iter()
                .fold(0u64, |acc, c| acc.saturating_add(c.held())),
            Indexed::Select { child, selection } => {
                let positions = match selection {
                    Selection::Positions(p) => p.len() as u64,
                    Selection::Prefix(_) | Selection::Reverse { .. } => 0,
                };
                child.held().saturating_add(positions)
            }
        }
    }

    fn len(&self) -> u64 {
        match self {
            Indexed::Tuples(tuples) => tuples.len() as u64,
            Indexed::Clause { values, .. } => values.len(),
            Indexed::Product { len, .. }
            | Indexed::Lockstep { len, .. }
            | Indexed::Cycle { len, .. }
            | Indexed::Concat { len, .. } => *len,
            Indexed::Select { selection, .. } => selection.len(),
        }
    }

    /// Append the bindings of the tuple at `i`, which is below
    /// [`Self::len`], to `out`.
    /// [`IndexedTuples::carrier_bits_at`] from element `*at` on: the
    /// elements of the tuple at `i` written into `out` from `*at`,
    /// which advances past them, in the order
    /// [`Self::append_values_at`] appends them.
    fn carrier_bits_at(
        &self,
        i: u64,
        types: &[crate::ast::PortType],
        out: &mut [u64],
        at: &mut usize,
    ) -> bool {
        match self {
            Indexed::Tuples(tuples) => tuples[i as usize].iter().all(|(_, v)| {
                let bits = types
                    .get(*at)
                    .and_then(|&ty| crate::compile::fold::carrier_bits(ty, v));
                if let Some(b) = bits {
                    out[*at] = b;
                    *at += 1;
                }
                bits.is_some()
            }),
            Indexed::Clause { values, .. } => {
                match types.get(*at).and_then(|&ty| values.bits_at(i, ty)) {
                    Some(bits) => {
                        out[*at] = bits;
                        *at += 1;
                        true
                    }
                    None => false,
                }
            }
            Indexed::Product { children, lens, .. } => {
                children.iter().enumerate().all(|(k, child)| {
                    let stride: u64 = lens[k + 1..].iter().product();
                    child.carrier_bits_at((i / stride) % lens[k], types, out, at)
                })
            }
            Indexed::Lockstep { children, .. } => children
                .iter()
                .all(|child| child.carrier_bits_at(i, types, out, at)),
            Indexed::Cycle { children, .. } => children
                .iter()
                .all(|child| child.carrier_bits_at(i % child.len(), types, out, at)),
            Indexed::Concat { children, .. } => {
                let mut offset = i;
                for child in children {
                    let len = child.len();
                    if offset < len {
                        return child.carrier_bits_at(offset, types, out, at);
                    }
                    offset -= len;
                }
                true
            }
            Indexed::Select { child, selection } => match selection.get(i) {
                Some(p) => child.carrier_bits_at(p, types, out, at),
                None => true,
            },
        }
    }

    /// The values of [`Self::append_at`]'s tuple, without the names,
    /// computing the product's digits with no buffer of their own.
    fn append_values_at(&self, i: u64, out: &mut Vec<Value>) {
        match self {
            Indexed::Tuples(tuples) => {
                out.extend(tuples[i as usize].iter().map(|(_, v)| v.clone()))
            }
            Indexed::Clause { values, .. } => out.push(values.at(i)),
            Indexed::Product { children, lens, .. } => {
                for (k, child) in children.iter().enumerate() {
                    let stride: u64 = lens[k + 1..].iter().product();
                    child.append_values_at((i / stride) % lens[k], out);
                }
            }
            Indexed::Lockstep { children, .. } => {
                for child in children {
                    child.append_values_at(i, out);
                }
            }
            Indexed::Cycle { children, .. } => {
                for child in children {
                    child.append_values_at(i % child.len(), out);
                }
            }
            Indexed::Concat { children, .. } => {
                let mut offset = i;
                for child in children {
                    let len = child.len();
                    if offset < len {
                        child.append_values_at(offset, out);
                        return;
                    }
                    offset -= len;
                }
            }
            Indexed::Select { child, selection } => {
                if let Some(p) = selection.get(i) {
                    child.append_values_at(p, out);
                }
            }
        }
    }

    fn append_at(&self, i: u64, out: &mut RuntimeTuple) {
        match self {
            Indexed::Tuples(tuples) => out.extend(tuples[i as usize].iter().cloned()),
            Indexed::Clause { name, values } => out.push((name.clone(), values.at(i))),
            Indexed::Product { children, lens, .. } => {
                let mut digits = vec![0u64; lens.len()];
                let mut rest = i;
                for (d, len) in digits.iter_mut().zip(lens).rev() {
                    *d = rest % len;
                    rest /= len;
                }
                for (child, d) in children.iter().zip(digits) {
                    child.append_at(d, out);
                }
            }
            Indexed::Lockstep { children, .. } => {
                for child in children {
                    child.append_at(i, out);
                }
            }
            Indexed::Cycle { children, .. } => {
                for child in children {
                    child.append_at(i % child.len(), out);
                }
            }
            Indexed::Concat { children, .. } => {
                let mut offset = i;
                for child in children {
                    let len = child.len();
                    if offset < len {
                        child.append_at(offset, out);
                        return;
                    }
                    offset -= len;
                }
            }
            Indexed::Select { child, selection } => {
                if let Some(p) = selection.get(i) {
                    child.append_at(p, out);
                }
            }
        }
    }
}

/// Internal walker state — the scope the recursive walker resolves
/// names against, so it does not thread it through every call.
/// What one leaf clause yielded over a whole traversal.
///
/// A clause under a cartesian is evaluated once per outer tuple, so
/// emptiness is a property of the evaluations and not of the clause:
///
/// - `evaluations == 0` — never reached, because something outside it
///   was empty first. Not the cause; the cause is an earlier clause.
/// - `evaluations > 0 && values == 0` — reached and yielded nothing
///   every time. This is the clause a diagnostic should name.
/// - `values > 0` — yielded.
///
/// An empty stream is a legal value of the algebra, so none of these
/// is an error. What a host does about one is the host's policy.
///
/// Why an evaluation yielded nothing, when the reason is a read of
/// None, is reported beside these records by
/// [`evaluate_for_iteration_with_none_reads`] ([`NoneReads`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClauseYield {
    /// The clause's element name.
    pub var: String,
    /// The source's canonical text, when it has one.
    pub source: Option<String>,
    /// How many times this clause was evaluated.
    pub evaluations: usize,
    /// How many values it produced, summed over those evaluations.
    pub values: usize,
}

/// Per leaf clause, the names whose reads of None made an evaluation of
/// its source yield nothing (comprehension_forms.md §5 V3,
/// none_semantics.md Rule 1): the names the source read, after
/// composition, that nothing binds or that are bound to None, each with
/// which of the two it was. A host that holds an unbound name in a
/// source as an error reads it here.
///
/// Indexed like [`EvaluatedIteration::clauses`]: entry `i` belongs to
/// clause `i`. Each list holds a name once over every evaluation, in
/// [`NoneRead`]'s order, and is empty when no evaluation read None.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NoneReads {
    per_clause: Vec<Vec<NoneRead>>,
}

impl NoneReads {
    /// The None reads of clause `index` of [`EvaluatedIteration::clauses`];
    /// empty past the end.
    pub fn clause(&self, index: usize) -> &[NoneRead] {
        self.per_clause.get(index).map_or(&[], Vec::as_slice)
    }

    /// Every clause's None reads, in clause order.
    pub fn iter(&self) -> impl Iterator<Item = &[NoneRead]> {
        self.per_clause.iter().map(Vec::as_slice)
    }

    /// Whether no evaluation of any clause read None.
    pub fn is_empty(&self) -> bool {
        self.per_clause.iter().all(Vec::is_empty)
    }
}

/// A traversal's tuples, and what each leaf clause yielded reaching
/// them ([`ClauseYield`]), in the tree order of the comprehension.
#[derive(Debug, Clone)]
pub struct EvaluatedIteration {
    /// The coordinate tuples, as [`evaluate_for_iteration`] returns.
    pub tuples: Vec<RuntimeTuple>,
    /// Every leaf clause of the comprehension, evaluated or not.
    pub clauses: Vec<ClauseYield>,
}

/// The kernels each leaf clause of an evaluation evaluates its source's
/// expressions in, by the leaf's position in tree order: the
/// evaluation's own, or ones its caller keeps with each leaf's resolved
/// source ([`SourceKernels`]).
enum LeafKernels<'a> {
    Own(Vec<crate::dsl::compile::BoundKernels>),
    Kept(&'a SourceKernels),
}

impl LeafKernels<'_> {
    /// The kernels of the leaf at `index`.
    fn leaf(&self, index: usize) -> &crate::dsl::compile::BoundKernels {
        match self {
            LeafKernels::Own(kernels) => &kernels[index],
            LeafKernels::Kept(kept) => &kept.leaves[index],
        }
    }

    /// The resolved source of the leaf at `index`, where its caller
    /// keeps one.
    fn resolved(&self, index: usize) -> Option<&ResolvedSource> {
        match self {
            LeafKernels::Own(_) => None,
            LeafKernels::Kept(kept) => kept.resolved[index].as_ref(),
        }
    }
}

/// How the kernels an evaluation makes for its sources write their
/// operands ([`BoundKernels`](crate::dsl::compile::BoundKernels)): as the
/// literals of their values, for an evaluation a host asks for
/// ([`evaluate_indexed`]), or as `extern`s of their types, for one a
/// program makes while it runs ([`evaluate_indexed_per_cycle`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KernelForm {
    /// [`BoundKernels::new`](crate::dsl::compile::BoundKernels::new).
    Literal,
    /// [`BoundKernels::per_cycle`](crate::dsl::compile::BoundKernels::per_cycle).
    PerCycle,
}

impl KernelForm {
    /// A set of kernels of this form, holding none yet.
    fn kernels(self) -> crate::dsl::compile::BoundKernels {
        match self {
            KernelForm::Literal => crate::dsl::compile::BoundKernels::new(),
            KernelForm::PerCycle => crate::dsl::compile::BoundKernels::per_cycle(),
        }
    }
}

/// One leaf clause of an evaluation, in tree order: which clause it is,
/// and what it yielded. Its report ([`ClauseYield`]) is made from it
/// when the evaluation is reported ([`EvalState::finish`]), so an
/// evaluation that is not reported writes no text.
struct Leaf<'a> {
    /// The address of the clause's own `Source` inside the borrowed
    /// tree, which is what distinguishes two clauses that share a name
    /// across the branches of a union.
    at: usize,
    /// The clause's element name.
    var: &'a str,
    /// The clause's source.
    source: &'a Source,
    /// How many evaluations it stands for.
    evaluations: usize,
    /// How many values those produced.
    values: usize,
    /// The names whose reads of None made an evaluation yield nothing.
    none_reads: Vec<NoneRead>,
}

struct EvalState<'a> {
    /// Where names resolve: the body's kernel with the parent's cascaded
    /// wires bound; a tuple's own bindings are layered in front per use.
    scope: &'a dyn Lookup,
    /// How the kernels this evaluation makes write their operands.
    form: KernelForm,
    /// Per leaf clause, in tree order, which it is and what it yielded.
    /// Seeded from the tree before evaluation so a clause never reached
    /// is present with zero evaluations rather than absent.
    leaves: Vec<Leaf<'a>>,
    /// Per leaf clause, parallel to `leaves`, the kernels its source's
    /// expressions are evaluated in, kept across its evaluations (once
    /// per tuple of the axes before it), so each evaluation writes its
    /// operands and pulls, and builds nothing; or, where the caller
    /// keeps them across evaluations of the whole comprehension
    /// ([`evaluate_indexed_kept`]), the caller's, with each leaf's
    /// resolved source.
    kernels: LeafKernels<'a>,
    /// How many evaluations the node being evaluated stands for. The
    /// reference evaluator evaluates a cartesian's later axis once per
    /// tuple of the axes before it; the index-addressed evaluator
    /// evaluates an independent axis once, which stands for that many.
    mult: usize,
    /// The filters' predicates its caller keeps across evaluations
    /// ([`PredicateKernels`]); without them each filter parses its
    /// predicate for this evaluation, its expressions' operands written
    /// as `form` says.
    predicates: Option<&'a PredicateKernels>,
}

impl<'a> EvalState<'a> {
    /// Seed one entry per leaf clause, in tree order, each with kernels
    /// of `form`.
    fn new(comp: &'a Comprehension, scope: &'a dyn Lookup, form: KernelForm) -> Self {
        let mut state = EvalState {
            scope,
            form,
            leaves: Vec::new(),
            kernels: LeafKernels::Own(Vec::new()),
            mult: 1,
            predicates: None,
        };
        state.enumerate_leaves(comp);
        state
    }

    /// [`Self::new`] per cycle, each leaf's kernels and resolved source
    /// `kept`'s, in tree order, when `kept` holds one set per leaf, and
    /// the state's own otherwise.
    fn new_kept(comp: &'a Comprehension, scope: &'a dyn Lookup, kept: &'a SourceKernels) -> Self {
        let mut state = EvalState {
            scope,
            form: KernelForm::PerCycle,
            leaves: Vec::new(),
            kernels: LeafKernels::Kept(kept),
            mult: 1,
            predicates: None,
        };
        state.enumerate_leaves(comp);
        if kept.leaves.len() != state.leaves.len() {
            state.kernels = LeafKernels::Own(
                (0..state.leaves.len())
                    .map(|_| KernelForm::PerCycle.kernels())
                    .collect(),
            );
        }
        state
    }

    /// The evaluation's report: the tuples with each clause's yield, and
    /// each clause's None reads beside it.
    fn finish(self, tuples: Vec<RuntimeTuple>) -> (EvaluatedIteration, NoneReads) {
        let (clauses, per_clause) = self
            .leaves
            .into_iter()
            .map(|leaf| {
                (
                    ClauseYield {
                        var: leaf.var.to_string(),
                        source: leaf.source.to_text(),
                        evaluations: leaf.evaluations,
                        values: leaf.values,
                    },
                    leaf.none_reads,
                )
            })
            .unzip();
        (
            EvaluatedIteration { tuples, clauses },
            NoneReads { per_clause },
        )
    }

    fn enumerate_leaves(&mut self, node: &'a Comprehension) {
        match node {
            Comprehension::Clause { name, source } => {
                self.leaves.push(Leaf {
                    at: std::ptr::from_ref(source) as usize,
                    var: name,
                    source,
                    evaluations: 0,
                    values: 0,
                    none_reads: Vec::new(),
                });
                if let LeafKernels::Own(kernels) = &mut self.kernels {
                    kernels.push(self.form.kernels());
                }
            }
            Comprehension::Cartesian { children }
            | Comprehension::Zip { children, .. }
            | Comprehension::Union { children } => {
                for child in children {
                    self.enumerate_leaves(child);
                }
            }
            Comprehension::Filter { child, .. } | Comprehension::Order { child, .. } => {
                self.enumerate_leaves(child);
            }
        }
    }
}

impl<'a> EvalState<'a> {
    /// The predicate of the filter whose text is `text`: the one its
    /// caller keeps, or, where it keeps none, one parsed for this
    /// evaluation, its expressions' operands written as the evaluation's
    /// form says ([`KernelForm`]).
    fn predicate(&self, text: &str) -> std::borrow::Cow<'a, CompiledPredicate> {
        match self.predicates.and_then(|kept| kept.get(text)) {
            Some(predicate) => std::borrow::Cow::Borrowed(predicate),
            None => std::borrow::Cow::Owned(match self.form {
                KernelForm::Literal => CompiledPredicate::new(text),
                KernelForm::PerCycle => CompiledPredicate::per_cycle(text),
            }),
        }
    }
}

impl EvalState<'_> {
    /// The position of the leaf whose source is `source`, in tree order.
    fn leaf_of(&self, source: &Source) -> Option<usize> {
        let at = std::ptr::from_ref(source) as usize;
        self.leaves.iter().position(|leaf| leaf.at == at)
    }

    /// Record the evaluations of a leaf, the values each produced, and
    /// the names whose reads of None made it yield nothing: one
    /// evaluation standing for `mult` identical ones.
    fn record_yield(&mut self, source: &Source, values: usize, reads_none: Vec<NoneRead>) {
        if let Some(i) = self.leaf_of(source) {
            let mult = self.mult;
            let leaf = &mut self.leaves[i];
            leaf.evaluations = leaf.evaluations.saturating_add(mult);
            leaf.values = leaf.values.saturating_add(values.saturating_mul(mult));
            if !reads_none.is_empty() {
                leaf.none_reads.extend(reads_none);
                leaf.none_reads.sort();
                leaf.none_reads.dedup();
            }
        }
    }

    /// What the resolved source of the leaf `source` yields, read with
    /// `prefix` in front of the scope, as an indexed evaluation holds it
    /// when `indexed` ([`ResolvedSource::evaluate`]); `None` where the
    /// leaf has no resolved source or it answers no values, which the
    /// cascade then evaluates and reports. In a build with debug
    /// assertions the cascade evaluates every source the form answers
    /// too, and the two must agree.
    fn resolved_values(
        &self,
        source: &Source,
        prefix: &[(String, Value)],
        indexed: bool,
    ) -> Option<ResolvedValues> {
        let i = self.leaf_of(source)?;
        let resolved = self.kernels.resolved(i)?;
        let scope = crate::kernel::interp::Layered::new(prefix, self.scope);
        let kernels = self.kernels.leaf(i);
        let values = resolved.evaluate(&scope, kernels, indexed)?;
        #[cfg(debug_assertions)]
        self.check_resolved(source, &scope, kernels, &values);
        Some(values)
    }

    /// That the cascade reads `source` in `scope` as its resolved form
    /// read it, `values`: the same values, each of the same type and
    /// bits, and an integer range held by the same bounds.
    #[cfg(debug_assertions)]
    fn check_resolved(
        &self,
        source: &Source,
        scope: &dyn Lookup,
        kernels: &crate::dsl::compile::BoundKernels,
        values: &ResolvedValues,
    ) {
        let text = match source {
            Source::Generator { expr, .. } => expr.clone(),
            Source::WorkloadParamList { name, .. } => format!("{{{name}}}"),
            _ => return,
        };
        if let ResolvedValues::Range(range) = values {
            let cascade = crate::iteration::comprehension::eval::evaluate_spec_int_range(
                &text, scope, kernels,
            );
            assert!(
                matches!(cascade, Ok(Some(r)) if r == *range),
                "the resolved source `{text}` holds {range:?}, and the cascade {cascade:?}"
            );
            return;
        }
        let listed = match values {
            ResolvedValues::Values(values) => values.clone(),
            ResolvedValues::List(list) => {
                crate::iteration::comprehension::source_values::iteration_interior(list)
                    .unwrap_or_default()
            }
            ResolvedValues::Range(_) => unreachable!("checked above"),
        };
        let cascade =
            crate::iteration::comprehension::eval::evaluate_spec_bound(&text, scope, kernels);
        let shown = |values: &[Value]| format!("{values:?}");
        assert!(
            matches!(&cascade, Ok(c) if shown(c) == shown(&listed)),
            "the resolved source `{text}` yields {listed:?}, and the cascade {cascade:?}"
        );
    }
}

impl EvalState<'_> {
    fn evaluate_node(
        &mut self,
        node: &Comprehension,
        prefix: &[(String, Value)],
    ) -> Result<EvaluatedNode, RuntimeError> {
        match node {
            Comprehension::Clause { name, source } => self.evaluate_clause(name, source, prefix),
            Comprehension::Cartesian { children } => self.evaluate_cartesian(children, prefix),
            Comprehension::Zip { children, mode } => self.evaluate_zip(children, *mode, prefix),
            Comprehension::Union { children } => self.evaluate_union(children, prefix),
            Comprehension::Filter { child, predicate } => {
                let inner = self.evaluate_node(child, prefix)?;
                self.apply_filter(inner, predicate)
            }
            Comprehension::Order {
                child,
                strategy,
                truncation,
                seed,
            } => {
                // A strategy that selects from the shape reads through
                // the untruncated orders under it (§7.4 O1).
                let child = shape_input(child, *strategy);
                // A continuous axis has no tuples of its own: an order
                // over one samples the child's space, discrete axes by
                // position and continuous axes through their measures
                // (comprehension_forms.md §10.2 R2).
                if has_continuous_axis(child) {
                    let sampled =
                        self.sample_space(child, prefix, *strategy, *truncation, *seed)?;
                    return Ok(EvaluatedNode {
                        index_fn: Some(selected(sampled.tuples.len() as u64)),
                        tuples: sampled.tuples,
                    });
                }
                // A non-`Lex` order over a filter ranks the survivors by
                // their positions in the filter's input (§5 V5).
                if let Some((child, predicate)) = ranked_filter(child, *strategy) {
                    let inner = self.evaluate_node(child, prefix)?;
                    let predicate = self.predicate(predicate);
                    let mut survivors = Vec::new();
                    for (p, tuple) in inner.tuples.iter().enumerate() {
                        if predicate.keeps(tuple, self.scope)? {
                            survivors.push(p as u64);
                        }
                    }
                    let selection = surviving_selection(
                        *strategy,
                        inner.index_fn.as_ref(),
                        inner.tuples.len() as u64,
                        *truncation,
                        *seed,
                        &survivors,
                    )?;
                    return Ok(EvaluatedNode {
                        tuples: selection
                            .iter()
                            .map(|p| inner.tuples[p as usize].clone())
                            .collect(),
                        index_fn: Some(selected(selection.len())),
                    });
                }
                let inner = self.evaluate_node(child, prefix)?;
                self.apply_order(inner, *strategy, *truncation, *seed)
            }
        }
    }

    /// Evaluate one clause's source against the prefix and record what
    /// it yielded.
    fn evaluate_source(
        &mut self,
        name: &str,
        source: &Source,
        prefix: &[(String, Value)],
    ) -> Result<crate::iteration::comprehension::eval_source::EvaluatedSource, RuntimeError> {
        // A source its owner resolved runs from its form, reading no
        // text; one the form answers no values for is the cascade's.
        if let Some(values) = self.resolved_values(source, prefix, false) {
            let values = values.into_values();
            self.record_yield(source, values.len(), Vec::new());
            let n = values.len() as u64;
            return Ok(
                crate::iteration::comprehension::eval_source::EvaluatedSource {
                    values,
                    cardinality: n,
                    index_fn: IndexFn::Lattice {
                        axis_sizes: vec![n],
                    },
                },
            );
        }
        let ctx = EvalContext {
            var_name: name,
            scope: self.scope,
            prefix,
        };
        let fresh;
        let kernels = match self.leaf_of(source) {
            Some(i) => self.kernels.leaf(i),
            None => {
                fresh = self.form.kernels();
                &fresh
            }
        };
        let (evaluated, reads_none) =
            evaluate_reading(source, Some(&ctx), kernels).map_err(|e| match e {
                crate::iteration::comprehension::eval_source::EvalError::EvalFailed {
                    var,
                    source,
                    message,
                } => RuntimeError::SourceEval {
                    var,
                    source,
                    message,
                },
                crate::iteration::comprehension::eval_source::EvalError::NeedsContext => {
                    RuntimeError::UnsupportedShape(format!(
                        "clause '{name}': source requires kernel context but evaluator \
                             provided none — internal bug in runtime walker"
                    ))
                }
            })?;
        self.record_yield(source, evaluated.values.len(), reads_none);
        Ok(evaluated)
    }

    fn evaluate_clause(
        &mut self,
        name: &str,
        source: &Source,
        prefix: &[(String, Value)],
    ) -> Result<EvaluatedNode, RuntimeError> {
        let evaluated = self.evaluate_source(name, source, prefix)?;

        if evaluated.values.is_empty() {
            // A clause with no values yields no tuples, which is what
            // an empty clause means: a legal value of the algebra, not
            // an error and not a policy decision made here. The
            // evaluation is counted above, so a host that wants to say
            // something about it reads `ClauseYield` off the result.
            return Ok(EvaluatedNode {
                tuples: Vec::new(),
                index_fn: Some(evaluated.index_fn),
            });
        }
        let tuples: Vec<RuntimeTuple> = evaluated
            .values
            .into_iter()
            .map(|v| vec![(name.to_string(), v)])
            .collect();
        Ok(EvaluatedNode {
            tuples,
            index_fn: Some(evaluated.index_fn),
        })
    }

    fn evaluate_cartesian(
        &mut self,
        children: &[Comprehension],
        prefix: &[(String, Value)],
    ) -> Result<EvaluatedNode, RuntimeError> {
        if children.is_empty() {
            return Ok(EvaluatedNode {
                tuples: vec![Vec::new()],
                index_fn: Some(IndexFn::Lattice {
                    axis_sizes: vec![1],
                }),
            });
        }
        let mut child_index_fns: Vec<(Option<IndexFn>, u64)> = Vec::with_capacity(children.len());
        let mut dependent_observed = false;
        let result_tuples = self.evaluate_cartesian_rec(
            children.len(),
            children,
            prefix,
            &mut child_index_fns,
            &mut dependent_observed,
        )?;

        // Combined Lattice from observed per-clause cardinalities.
        // Dependent cartesians produce children whose
        // per-clause cardinality varies with the prefix — we
        // can't claim a clean Lattice in that case, so the
        // combined index_fn is None.
        let combined = if dependent_observed {
            None
        } else {
            let index_fns: Vec<Option<IndexFn>> =
                child_index_fns.into_iter().map(|(idx, _)| idx).collect();
            combine_cartesian_index_fn(&index_fns)
        };
        Ok(EvaluatedNode {
            tuples: result_tuples,
            index_fn: combined,
        })
    }

    fn evaluate_cartesian_rec(
        &mut self,
        child_count: usize,
        children: &[Comprehension],
        prefix: &[(String, Value)],
        child_index_fns: &mut Vec<(Option<IndexFn>, u64)>,
        dependent_observed: &mut bool,
    ) -> Result<Vec<RuntimeTuple>, RuntimeError> {
        if children.is_empty() {
            return Ok(vec![Vec::new()]);
        }
        let (head, tail) = children.split_first().unwrap();
        let head_eval = self.evaluate_node(head, prefix)?;
        let head_axis_len = head_eval.tuples.len() as u64;
        // The head's position among the cartesian's children: the
        // first evaluation at a position records its index_fn and
        // tuple count, and a later evaluation with another count
        // (a dependent cartesian) leaves the product no lattice.
        let depth = child_count - children.len();
        match child_index_fns.get(depth) {
            None => child_index_fns.push((head_eval.index_fn.clone(), head_axis_len)),
            Some((_, first)) if *first != head_axis_len => *dependent_observed = true,
            Some(_) => {}
        }

        if tail.is_empty() {
            return Ok(head_eval.tuples);
        }
        let mut out = Vec::new();
        for head_tuple in head_eval.tuples {
            let mut extended_prefix: Vec<(String, Value)> = prefix.to_vec();
            extended_prefix.extend(head_tuple.iter().cloned());
            let tail_tuples = self.evaluate_cartesian_rec(
                child_count,
                tail,
                &extended_prefix,
                child_index_fns,
                dependent_observed,
            )?;
            for tail_tuple in tail_tuples {
                let mut merged = head_tuple.clone();
                merged.extend(tail_tuple);
                out.push(merged);
            }
        }
        Ok(out)
    }

    fn evaluate_zip(
        &mut self,
        children: &[Comprehension],
        mode: crate::iteration::comprehension::strategy::ZipMode,
        prefix: &[(String, Value)],
    ) -> Result<EvaluatedNode, RuntimeError> {
        use crate::iteration::comprehension::strategy::ZipMode;
        if children.is_empty() {
            return Ok(EvaluatedNode {
                tuples: vec![Vec::new()],
                index_fn: Some(IndexFn::Lockstep { length: 1 }),
            });
        }
        let per_child: Vec<EvaluatedNode> = children
            .iter()
            .map(|c| self.evaluate_node(c, prefix))
            .collect::<Result<_, _>>()?;
        let lengths: Vec<usize> = per_child.iter().map(|n| n.tuples.len()).collect();
        let iter_count = match mode {
            ZipMode::Strict => {
                let first = lengths.first().copied().unwrap_or(0);
                if lengths.iter().any(|&n| n != first) {
                    return Err(RuntimeError::ZipLengthMismatch {
                        lengths: lengths.iter().map(|&n| n as u64).collect(),
                    });
                }
                first
            }
            ZipMode::Truncate => lengths.iter().copied().min().unwrap_or(0),
            ZipMode::Cycle => {
                let counts: Vec<u64> = lengths.iter().map(|&n| n as u64).collect();
                cycle_length(&counts) as usize
            }
        };
        let mut tuples = Vec::with_capacity(iter_count);
        for i in 0..iter_count {
            let mut bindings: RuntimeTuple = Vec::new();
            for (child, &len) in per_child.iter().zip(lengths.iter()) {
                let idx = match mode {
                    ZipMode::Cycle => i % len,
                    _ => i,
                };
                bindings.extend(child.tuples[idx].iter().cloned());
            }
            tuples.push(bindings);
        }
        let index_fn = match mode {
            ZipMode::Strict | ZipMode::Truncate => Some(IndexFn::Lockstep {
                length: iter_count as u64,
            }),
            ZipMode::Cycle => Some(IndexFn::Modular {
                axis_sizes: lengths.iter().map(|n| *n as u64).collect(),
            }),
        };
        Ok(EvaluatedNode { tuples, index_fn })
    }

    fn evaluate_union(
        &mut self,
        children: &[Comprehension],
        prefix: &[(String, Value)],
    ) -> Result<EvaluatedNode, RuntimeError> {
        let mut tuples = Vec::new();
        let mut segment_sizes = Vec::with_capacity(children.len());
        let mut all_segments_addressable = true;
        for child in children {
            let sub = self.evaluate_node(child, prefix)?;
            segment_sizes.push(sub.tuples.len() as u64);
            if sub.index_fn.is_none() {
                all_segments_addressable = false;
            }
            tuples.extend(sub.tuples);
        }
        let index_fn = if all_segments_addressable {
            Some(IndexFn::Concatenation { segment_sizes })
        } else {
            None
        };
        Ok(EvaluatedNode { tuples, index_fn })
    }

    fn apply_filter(
        &mut self,
        input: EvaluatedNode,
        predicate: &str,
    ) -> Result<EvaluatedNode, RuntimeError> {
        let predicate = self.predicate(predicate);
        let mut out = Vec::with_capacity(input.tuples.len());
        for tuple in input.tuples {
            if predicate.keeps(&tuple, self.scope)? {
                out.push(tuple);
            }
        }
        // A filter's output has no index function
        // (comprehension_forms.md §10.7.2).
        Ok(EvaluatedNode {
            tuples: out,
            index_fn: None,
        })
    }

    /// Sample an order over a space with a continuous axis
    /// (comprehension_forms.md §10.2 R2). The child's clauses are the axes: a discrete
    /// clause is evaluated to its values, a continuous clause keeps
    /// its interval and measure. A sampling strategy (Halton, Sobol,
    /// Lhs, Shuffle) draws `truncation` multi-indices over the
    /// `Continuous` or `Hybrid` index function of those axes, and
    /// each continuous coordinate is carried onto its interval by
    /// its measure; `Extrema` takes the strata of the box, a
    /// continuous axis contributing its two ends. Filters between
    /// the order and its clauses apply to the drawn tuples, and a
    /// sequence strategy keeps drawing until `truncation` tuples
    /// pass, up to a bounded number of rounds.
    fn sample_space(
        &mut self,
        child: &Comprehension,
        prefix: &[(String, Value)],
        strategy: StrategyName,
        truncation: Option<u64>,
        seed: Option<u64>,
    ) -> Result<EvaluatedNode, RuntimeError> {
        let mut space = SampleSpace::default();
        self.collect_sample_space(child, prefix, &mut space, &mut Vec::new())?;
        let discrete_axes: Vec<u64> = space
            .axes
            .iter()
            .filter_map(|a| match a {
                SampleAxis::Discrete(tuples) => Some(tuples.len() as u64),
                SampleAxis::Continuous { .. } => None,
            })
            .collect();
        if discrete_axes.contains(&0) {
            return Ok(EvaluatedNode {
                tuples: Vec::new(),
                index_fn: None,
            });
        }
        let (intervals, measures): (Vec<Interval>, Vec<ProductMeasure>) = space
            .axes
            .iter()
            .filter_map(|a| match a {
                SampleAxis::Continuous {
                    interval, measure, ..
                } => Some((
                    interval.clone(),
                    match measure {
                        AxisMeasure::Uniform => ProductMeasure::Uniform,
                        AxisMeasure::Named { name, .. } => ProductMeasure::Named(*name),
                    },
                )),
                SampleAxis::Discrete(_) => None,
            })
            .unzip();
        let sequence = !matches!(strategy, StrategyName::Extrema);
        // A sampling strategy lays a hybrid out discrete axes first
        // (`IndexFn::Hybrid`); Extrema's strata are lex in clause
        // order, so it takes a lattice in that order, a continuous
        // axis being its two ends.
        let index_fn = if !sequence {
            IndexFn::Lattice {
                axis_sizes: space
                    .axes
                    .iter()
                    .map(|a| match a {
                        SampleAxis::Discrete(tuples) => tuples.len() as u64,
                        SampleAxis::Continuous { .. } => 2,
                    })
                    .collect(),
            }
        } else if discrete_axes.is_empty() {
            IndexFn::Continuous {
                intervals,
                measure: ProductMeasure::Product(measures),
            }
        } else {
            IndexFn::Hybrid {
                discrete_axes,
                continuous_axes: intervals,
                measure: ProductMeasure::Product(measures),
            }
        };

        let mut want = truncation;
        let mut rounds = 0;
        loop {
            let multi_indices = draw_sample(&index_fn, strategy, want, seed)?;
            let drawn = multi_indices.len() as u64;
            let tuples = multi_indices
                .iter()
                .map(|mi| space.realize(mi, strategy))
                .collect();
            let mut node = EvaluatedNode {
                tuples,
                index_fn: None,
            };
            for predicate in &space.predicates {
                node = self.apply_filter(node, predicate)?;
            }
            let (Some(n), Some(asked)) = (truncation, want) else {
                return Ok(node);
            };
            let enough = node.tuples.len() as u64 >= n;
            let exhausted = drawn < asked;
            if !sequence {
                return Ok(node);
            }
            if enough || exhausted || rounds >= SAMPLE_ROUNDS {
                node.tuples.truncate(n as usize);
                return Ok(node);
            }

            want = Some(asked.saturating_mul(2));
            rounds += 1;
        }
    }

    /// Walk `c` into `space`: clauses become axes in order, filters
    /// contribute their predicates, and any other node (a zip, union,
    /// or inner order) is evaluated and becomes one discrete axis of
    /// its tuples. `bound` is the names bound so far; a discrete
    /// clause may not reference one (a sampled cartesian is
    /// independent: comprehension_forms.md §5, V4 over a dependent
    /// cartesian).
    fn collect_sample_space(
        &mut self,
        c: &Comprehension,
        prefix: &[(String, Value)],
        space: &mut SampleSpace,
        bound: &mut Vec<String>,
    ) -> Result<(), RuntimeError> {
        let measure_error = |name: &str, message: String| RuntimeError::SourceEval {
            var: name.to_string(),
            source: "<continuous>".to_string(),
            message,
        };
        match c {
            Comprehension::Clause {
                name,
                source: Source::ContinuousInterval { interval, measure },
            } => {
                let measure =
                    AxisMeasure::from_product(measure, 0).map_err(|m| measure_error(name, m))?;
                space.axes.push(SampleAxis::Continuous {
                    name: name.clone(),
                    interval: interval.clone(),
                    measure,
                });
                bound.push(name.clone());
            }
            Comprehension::Clause {
                name,
                source:
                    Source::Distribution {
                        distribution,
                        support,
                        params,
                    },
            } => {
                let measure = AxisMeasure::named(*distribution, params)
                    .map_err(|m| measure_error(name, m))?;
                space.axes.push(SampleAxis::Continuous {
                    name: name.clone(),
                    interval: support.clone(),
                    measure,
                });
                bound.push(name.clone());
            }
            Comprehension::Clause { name, source } => {
                let references = c.source_names_read();
                if let Some(dep) = bound.iter().find(|b| references.contains(*b)) {
                    return Err(RuntimeError::UnsupportedShape(format!(
                        "clause '{name}' references '{dep}' beside a continuous axis; \
                         a sampled cartesian is independent (comprehension_forms.md §5, V4)"
                    )));
                }
                let node = self.evaluate_clause(name, source, prefix)?;
                space.axes.push(SampleAxis::Discrete(node.tuples));
                bound.push(name.clone());
            }
            Comprehension::Cartesian { children } => {
                for child in children {
                    self.collect_sample_space(child, prefix, space, bound)?;
                }
            }
            Comprehension::Filter { child, predicate } => {
                self.collect_sample_space(child, prefix, space, bound)?;
                space.predicates.push(predicate.clone());
            }
            Comprehension::Zip { .. }
            | Comprehension::Union { .. }
            | Comprehension::Order { .. } => {
                let node = self.evaluate_node(c, prefix)?;
                bound.extend(c.coordinate_names());
                space.axes.push(SampleAxis::Discrete(node.tuples));
            }
        }
        Ok(())
    }

    fn apply_order(
        &mut self,
        input: EvaluatedNode,
        strategy: StrategyName,
        truncation: Option<u64>,
        seed: Option<u64>,
    ) -> Result<EvaluatedNode, RuntimeError> {
        // The strategy selects positions from the input's shape
        // alone (its `IndexFn` and tuple count), so the chosen tuples
        // are the input's tuples at those positions.
        let selection = order_selection(
            strategy,
            input.index_fn.as_ref(),
            input.tuples.len() as u64,
            truncation,
            seed,
        )?;
        let out = selection
            .iter()
            .map(|p| input.tuples[p as usize].clone())
            .collect();
        Ok(EvaluatedNode {
            tuples: out,
            index_fn: order_output(strategy, truncation, input.index_fn, selection.len()),
        })
    }
}

/// An order's output addressed through its selection of `len` positions:
/// position `i` is the input's tuple at the `i`-th selected position, one
/// axis as long as the selection (comprehension_forms.md §3.6).
fn selected(len: u64) -> IndexFn {
    IndexFn::Lattice {
        axis_sizes: vec![len],
    }
}

/// The addressing an order's output has, as the metadata algebra says
/// (§10.7.2): an untruncated `Lex` passes its input's through, a
/// truncated `Lex` selects a prefix of an addressable input's positions,
/// and any other order is addressed through its selection.
fn order_output(
    strategy: StrategyName,
    truncation: Option<u64>,
    input: Option<IndexFn>,
    len: u64,
) -> Option<IndexFn> {
    match (strategy, truncation) {
        (StrategyName::Lex, None) => input,
        (StrategyName::Lex, Some(_)) => input.map(|_| selected(len)),
        _ => Some(selected(len)),
    }
}

/// The index-addressed evaluator ([`evaluate_indexed`]). Each node
/// returns its tuples addressed by position together with the
/// `IndexFn` the reference evaluator claims for it, which is what an
/// enclosing order's strategy routes on.
impl EvalState<'_> {
    fn index_node(
        &mut self,
        node: &Comprehension,
        prefix: &[(String, Value)],
    ) -> Result<(Indexed, Option<IndexFn>), RuntimeError> {
        match node {
            Comprehension::Clause { name, source } => self.index_clause(name, source, prefix),
            Comprehension::Cartesian { children } => self.index_cartesian(children, prefix),
            Comprehension::Zip { children, mode } => self.index_zip(children, *mode, prefix),
            Comprehension::Union { children } => self.index_union(children, prefix),
            Comprehension::Filter { child, predicate } => {
                // A filter keeps the tuples that pass; which ones is
                // known only by testing each, so its output holds them.
                let (inner, _) = self.index_node(child, prefix)?;
                let predicate = self.predicate(predicate);
                let mut kept = Vec::new();
                let mut tuple = RuntimeTuple::new();
                for i in 0..inner.len() {
                    tuple.clear();
                    inner.append_at(i, &mut tuple);
                    if predicate.keeps(&tuple, self.scope)? {
                        kept.push(tuple.clone());
                    }
                }
                Ok((Indexed::Tuples(kept), None))
            }
            Comprehension::Order {
                child,
                strategy,
                truncation,
                seed,
            } => {
                let child = shape_input(child, *strategy);
                if has_continuous_axis(child) {
                    let sampled =
                        self.sample_space(child, prefix, *strategy, *truncation, *seed)?;
                    let len = sampled.tuples.len() as u64;
                    return Ok((Indexed::Tuples(sampled.tuples), Some(selected(len))));
                }
                // A non-`Lex` order over a filter holds the filter's
                // input and the survivors' positions in it, which the
                // strategy ranks by those positions (§5 V5): a barrier
                // sized by the survivors.
                if let Some((child, predicate)) = ranked_filter(child, *strategy) {
                    let (inner, index_fn) = self.index_node(child, prefix)?;
                    let predicate = self.predicate(predicate);
                    let mut survivors = Vec::new();
                    let mut tuple = RuntimeTuple::new();
                    for p in 0..inner.len() {
                        tuple.clear();
                        inner.append_at(p, &mut tuple);
                        if predicate.keeps(&tuple, self.scope)? {
                            survivors.push(p);
                        }
                    }
                    let selection = surviving_selection(
                        *strategy,
                        index_fn.as_ref(),
                        inner.len(),
                        *truncation,
                        *seed,
                        &survivors,
                    )?;
                    let len = selection.len();
                    return Ok((
                        Indexed::Select {
                            child: Box::new(inner),
                            selection,
                        },
                        Some(selected(len)),
                    ));
                }
                let (inner, index_fn) = self.index_node(child, prefix)?;
                let selection = order_selection(
                    *strategy,
                    index_fn.as_ref(),
                    inner.len(),
                    *truncation,
                    *seed,
                )?;
                let len = selection.len();
                Ok((
                    Indexed::Select {
                        child: Box::new(inner),
                        selection,
                    },
                    order_output(*strategy, *truncation, index_fn, len),
                ))
            }
        }
    }

    /// The integer range a generator source's text is, read in this
    /// walk's scope with `prefix` in front, held by its bounds; `None`
    /// for any other source, and for one that does not evaluate. The
    /// bounds' expressions are evaluated in the kernels of `source`, the
    /// clause whose text `expr` is, as its own evaluation is.
    fn generator_range(
        &self,
        source: &Source,
        expr: &str,
        prefix: &[(String, Value)],
    ) -> Option<crate::iteration::comprehension::eval::IntRangeBounds> {
        // A byte scan for the `..` a range writes, rather than
        // `str::contains`, whose generic search each codegen unit
        // compiles its own copy of: the copy this unit got once called
        // `memcmp` three times for a four-byte name, on every
        // evaluation of every clause.
        if !expr.as_bytes().windows(2).any(|pair| pair == b"..") {
            return None;
        }
        let scope = crate::kernel::interp::Layered::new(prefix, self.scope);
        let fresh;
        let kernels = match self.leaf_of(source) {
            Some(i) => self.kernels.leaf(i),
            None => {
                fresh = self.form.kernels();
                &fresh
            }
        };
        crate::iteration::comprehension::eval::evaluate_spec_int_range(expr, &scope, kernels)
            .ok()
            .flatten()
    }

    fn index_clause(
        &mut self,
        name: &str,
        source: &Source,
        prefix: &[(String, Value)],
    ) -> Result<(Indexed, Option<IndexFn>), RuntimeError> {
        // A source its owner resolved runs from its form: a list read by
        // name or computed is held whole, a range by its bounds, any other
        // source by its values. One the form answers no values for is
        // read below, by the cascade, which reports it.
        let resolved = match self.resolved_values(source, prefix, true) {
            Some(ResolvedValues::List(list)) => {
                self.record_yield(source, typed_len(&list) as usize, Vec::new());
                Some(ClauseValues::Typed(list))
            }
            Some(ResolvedValues::Range(range)) => {
                self.record_yield(source, range.count as usize, Vec::new());
                Some(ClauseValues::Range {
                    lo: range.start,
                    step: range.step,
                    len: range.count,
                    kind: Some(if range.signed {
                        crate::iteration::comprehension::source::LiteralKind::I64
                    } else {
                        crate::iteration::comprehension::source::LiteralKind::U64
                    }),
                })
            }
            Some(ResolvedValues::Values(values)) => {
                self.record_yield(source, values.len(), Vec::new());
                Some(ClauseValues::List(values))
            }
            None => None,
        };
        let values = match source {
            _ if resolved.is_some() => resolved.expect("matched as some"),
            // A range's values are its bounds; the source's own
            // evaluation would hold every value.
            Source::IntRange { lo, hi, step } => {
                let len = crate::iteration::comprehension::source::int_range_len(*lo, *hi, *step);
                self.record_yield(source, len as usize, Vec::new());
                ClauseValues::Range {
                    lo: *lo,
                    step: *step,
                    len,
                    kind: source.int_range_kind(),
                }
            }
            // A range whose bounds are read from the scope (`0..{n}`)
            // is held by its bounds too, once they are read; any other
            // source, and one that does not evaluate, is listed, which
            // reports what it reports.
            Source::Generator { expr, .. }
                if let Some(range) = self.generator_range(source, expr, prefix) =>
            {
                self.record_yield(source, range.count as usize, Vec::new());
                ClauseValues::Range {
                    lo: range.start,
                    step: range.step,
                    len: range.count,
                    kind: Some(if range.signed {
                        crate::iteration::comprehension::source::LiteralKind::I64
                    } else {
                        crate::iteration::comprehension::source::LiteralKind::U64
                    }),
                }
            }
            _ => {
                let evaluated = self.evaluate_source(name, source, prefix)?;
                let index_fn = evaluated.index_fn;
                return Ok((
                    Indexed::Clause {
                        name: name.to_string(),
                        values: ClauseValues::List(evaluated.values),
                    },
                    Some(index_fn),
                ));
            }
        };
        let len = values.len();
        Ok((
            Indexed::Clause {
                name: name.to_string(),
                values,
            },
            Some(IndexFn::Lattice {
                axis_sizes: vec![len],
            }),
        ))
    }

    /// An independent cartesian evaluates each axis once, the
    /// evaluation standing for one per tuple of the axes before it,
    /// and stops at an empty axis as the reference evaluator does. A
    /// cartesian whose sources reference an earlier axis is evaluated
    /// by the reference evaluator and holds its tuples.
    fn index_cartesian(
        &mut self,
        children: &[Comprehension],
        prefix: &[(String, Value)],
    ) -> Result<(Indexed, Option<IndexFn>), RuntimeError> {
        if children.is_empty() || references_an_earlier_axis(children) {
            let node = self.evaluate_cartesian(children, prefix)?;
            return Ok((Indexed::Tuples(node.tuples), node.index_fn));
        }
        let base = self.mult;
        let mut parts = Vec::with_capacity(children.len());
        let mut index_fns = Vec::with_capacity(children.len());
        let mut lens = Vec::with_capacity(children.len());
        let mut len: u64 = 1;
        for child in children {
            let evaluated = self.index_node(child, prefix);
            let (part, index_fn) = match evaluated {
                Ok(done) => done,
                Err(e) => {
                    self.mult = base;
                    return Err(e);
                }
            };
            let part_len = part.len();
            parts.push(part);
            index_fns.push(index_fn);
            lens.push(part_len);
            len = match len.checked_mul(part_len) {
                Some(n) => n,
                None => {
                    self.mult = base;
                    return Err(RuntimeError::UnsupportedShape(format!(
                        "cartesian of {lens:?} tuples exceeds 2^64"
                    )));
                }
            };
            if part_len == 0 {
                break;
            }
            self.mult = self
                .mult
                .saturating_mul(usize::try_from(part_len).unwrap_or(usize::MAX));
        }
        self.mult = base;
        let index_fn = combine_cartesian_index_fn(&index_fns);
        if len == 0 {
            return Ok((Indexed::Tuples(Vec::new()), index_fn));
        }
        Ok((
            Indexed::Product {
                children: parts,
                lens,
                len,
            },
            index_fn,
        ))
    }

    fn index_zip(
        &mut self,
        children: &[Comprehension],
        mode: crate::iteration::comprehension::strategy::ZipMode,
        prefix: &[(String, Value)],
    ) -> Result<(Indexed, Option<IndexFn>), RuntimeError> {
        use crate::iteration::comprehension::strategy::ZipMode;
        if children.is_empty() {
            let node = self.evaluate_zip(children, mode, prefix)?;
            return Ok((Indexed::Tuples(node.tuples), node.index_fn));
        }
        let mut parts = Vec::with_capacity(children.len());
        for child in children {
            parts.push(self.index_node(child, prefix)?.0);
        }
        let lengths: Vec<u64> = parts.iter().map(Indexed::len).collect();
        let len = match mode {
            ZipMode::Strict => {
                let first = lengths[0];
                if lengths.iter().any(|&n| n != first) {
                    return Err(RuntimeError::ZipLengthMismatch { lengths });
                }
                first
            }
            ZipMode::Truncate => lengths.iter().copied().min().unwrap_or(0),
            ZipMode::Cycle => cycle_length(&lengths),
        };
        Ok(match mode {
            ZipMode::Strict | ZipMode::Truncate => (
                Indexed::Lockstep {
                    children: parts,
                    len,
                },
                Some(IndexFn::Lockstep { length: len }),
            ),
            ZipMode::Cycle => (
                Indexed::Cycle {
                    children: parts,
                    len,
                },
                Some(IndexFn::Modular {
                    axis_sizes: lengths,
                }),
            ),
        })
    }

    fn index_union(
        &mut self,
        children: &[Comprehension],
        prefix: &[(String, Value)],
    ) -> Result<(Indexed, Option<IndexFn>), RuntimeError> {
        let mut parts = Vec::with_capacity(children.len());
        let mut segment_sizes = Vec::with_capacity(children.len());
        let mut all_segments_addressable = true;
        for child in children {
            let (part, index_fn) = self.index_node(child, prefix)?;
            all_segments_addressable &= index_fn.is_some();
            segment_sizes.push(part.len());
            parts.push(part);
        }
        let len = segment_sizes
            .iter()
            .try_fold(0u64, |acc, n| acc.checked_add(*n))
            .ok_or_else(|| {
                RuntimeError::UnsupportedShape(format!(
                    "union of {segment_sizes:?} tuples exceeds 2^64"
                ))
            })?;
        let index_fn = all_segments_addressable.then_some(IndexFn::Concatenation { segment_sizes });
        Ok((
            Indexed::Concat {
                children: parts,
                len,
            },
            index_fn,
        ))
    }
}

/// The most tuples `c` yields as its metadata states it: the count of
/// a `Bounded` class and the bound of a `BoundedAtMost` one, `None`
/// for a class with no finite count.
pub(in crate::iteration::comprehension) fn count_bound(c: &Comprehension) -> Option<u64> {
    match c.metadata().cardinality {
        CardinalityClass::Bounded(n) | CardinalityClass::BoundedAtMost(n) => Some(n),
        _ => None,
    }
}

/// One working set [`evaluate_indexed`] holds for a comprehension, as
/// the tree alone shows it: what holds it, and the most tuples or
/// positions it holds, `None` when nothing bounds it.
pub(in crate::iteration::comprehension) struct IndexedWorkingSet {
    /// What holds the working set, for a diagnostic.
    pub what: String,
    /// The most it holds.
    pub bound: Option<u64>,
}

/// The working sets [`evaluate_indexed`] holds for `c`, appended to
/// `out` with a node's own before those beneath it: the static
/// counterpart of [`IndexedTuples::held`], which their bounds sum to
/// at least. It follows the evaluator node for node (`index_node`):
///
/// - a filter holds its survivors, at most its input's count, and
///   releases what its input held;
/// - a cartesian whose sources read an earlier axis holds its tuples;
/// - an order over a continuous space holds its samples;
/// - a non-`Lex` order holds its selection, at most its own count, and
///   what its input holds, which over a filter it ranks (§5 V5) is the
///   filter's input, not the survivors;
/// - a clause, an independent cartesian, a zip, a union, and a `Lex`
///   order hold nothing of their own.
pub(in crate::iteration::comprehension) fn indexed_working_sets(
    c: &Comprehension,
    out: &mut Vec<IndexedWorkingSet>,
) {
    match c {
        Comprehension::Clause { .. } => {}
        Comprehension::Cartesian { children } => {
            if children.is_empty() || references_an_earlier_axis(children) {
                out.push(IndexedWorkingSet {
                    what: format!("CARTESIAN({}, dependent)", children.len()),
                    bound: count_bound(c),
                });
            } else {
                for child in children {
                    indexed_working_sets(child, out);
                }
            }
        }
        Comprehension::Zip { children, .. } | Comprehension::Union { children } => {
            for child in children {
                indexed_working_sets(child, out);
            }
        }
        Comprehension::Filter { .. } => out.push(IndexedWorkingSet {
            what: "FILTER(survivors)".to_string(),
            bound: count_bound(c),
        }),
        Comprehension::Order {
            child,
            strategy,
            truncation,
            ..
        } => {
            let input = shape_input(child, *strategy);
            let own = |what: &str| IndexedWorkingSet {
                what: format!(
                    "ORDER({}, {what}, truncation={truncation:?})",
                    strategy.as_str()
                ),
                bound: count_bound(c),
            };
            if has_continuous_axis(input) {
                out.push(own("samples"));
            } else if let Some((ranked, _)) = ranked_filter(child, *strategy) {
                out.push(own("selection of survivors"));
                indexed_working_sets(ranked, out);
            } else {
                if *strategy != StrategyName::Lex {
                    out.push(own("selection"));
                }
                indexed_working_sets(input, out);
            }
        }
    }
}

/// `true` when a child of a cartesian reads, in its sources, a name that
/// an earlier child binds, a composed name's leaf included: the child's
/// tuples then depend on the tuple before it (comprehension_forms.md
/// §3.2).
fn references_an_earlier_axis(children: &[Comprehension]) -> bool {
    let mut bound: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for child in children {
        if child.source_names_read().iter().any(|n| bound.contains(n)) {
            return true;
        }
        collect_clause_names(child, &mut bound);
    }
    false
}

/// Every clause name in `c`, in every branch of a union.
fn collect_clause_names(c: &Comprehension, out: &mut std::collections::BTreeSet<String>) {
    match c {
        Comprehension::Clause { name, .. } => {
            out.insert(name.clone());
        }
        Comprehension::Cartesian { children }
        | Comprehension::Zip { children, .. }
        | Comprehension::Union { children } => {
            for child in children {
                collect_clause_names(child, out);
            }
        }
        Comprehension::Filter { child, .. } | Comprehension::Order { child, .. } => {
            collect_clause_names(child, out);
        }
    }
}

/// The positions `strategy` selects over an input of `cardinality`
/// tuples addressed by `index_fn`, after V4 (comprehension_forms.md
/// §10.7.8). An input the walker could not address (a dependent
/// cartesian, a filter) is ordered as a one-axis lattice of its
/// tuples: V4 admits only `Lex` over one, and `Lex` reads nothing but
/// the count. A non-`Lex` order over a filter selects through
/// [`surviving_selection`] instead.
fn order_selection(
    strategy: StrategyName,
    index_fn: Option<&IndexFn>,
    cardinality: u64,
    truncation: Option<u64>,
    seed: Option<u64>,
) -> Result<Selection, RuntimeError> {
    let dispatch = crate::iteration::comprehension::strategies::for_name(strategy);
    if !dispatch.accepts_input(index_fn) {
        return Err(RuntimeError::StrategyRejectsInput {
            strategy,
            index_fn: index_fn.cloned(),
        });
    }
    let fallback;
    let index_fn = match index_fn {
        Some(idx) => idx,
        None => {
            fallback = IndexFn::Lattice {
                axis_sizes: vec![cardinality],
            };
            &fallback
        }
    };
    dispatch
        .select(index_fn, cardinality, truncation, seed)
        .map_err(|message| RuntimeError::OrderEval { strategy, message })
}

/// The positions `strategy` selects among `survivors`, the positions of
/// a filter's input its predicate keeps, ranked by their positions in
/// that input of `cardinality` tuples addressed by `index_fn`, after V4
/// against that input (comprehension_forms.md §5 V5).
fn surviving_selection(
    strategy: StrategyName,
    index_fn: Option<&IndexFn>,
    cardinality: u64,
    truncation: Option<u64>,
    seed: Option<u64>,
    survivors: &[u64],
) -> Result<Selection, RuntimeError> {
    let dispatch = crate::iteration::comprehension::strategies::for_name(strategy);
    let Some(index_fn) = index_fn.filter(|idx| dispatch.accepts_input(Some(idx))) else {
        return Err(RuntimeError::StrategyRejectsInput {
            strategy,
            index_fn: index_fn.cloned(),
        });
    };
    dispatch
        .select_surviving(index_fn, cardinality, truncation, seed, survivors)
        .map_err(|message| RuntimeError::OrderEval { strategy, message })
}

/// How many times a sampled order redraws, doubling the count each
/// time, when its filters leave fewer tuples than asked.
const SAMPLE_ROUNDS: u32 = 6;

/// The scale of a continuous code: the strategies encode a point of
/// `[0, 1)` as a 53-bit fraction.
const UNIT_SCALE: f64 = (1u64 << 53) as f64;

/// One axis of a sampled space (comprehension_forms.md §10.2 R2): a
/// discrete child
/// evaluated to its tuples, or a continuous clause's interval and
/// measure.
enum SampleAxis {
    Discrete(Vec<RuntimeTuple>),
    Continuous {
        name: String,
        interval: Interval,
        measure: AxisMeasure,
    },
}

/// The space an order over a continuous axis samples: its axes in
/// clause order, and the predicates of the filters between the
/// order and its clauses.
#[derive(Default)]
struct SampleSpace {
    axes: Vec<SampleAxis>,
    predicates: Vec<String>,
}

impl SampleSpace {
    /// The tuple at a multi-index, its coordinates in clause order.
    /// Under a sampling strategy the multi-index lays the discrete
    /// positions first and the continuous codes after them
    /// (`IndexFn::Hybrid`), a code being a 53-bit fraction of the
    /// unit interval; under `Extrema` it is in clause order over the
    /// lattice, a continuous code being `0` or `1` for an end of the
    /// interval.
    fn realize(&self, mi: &[u64], strategy: StrategyName) -> RuntimeTuple {
        let extrema = matches!(strategy, StrategyName::Extrema);
        let discrete_count = self
            .axes
            .iter()
            .filter(|a| matches!(a, SampleAxis::Discrete(_)))
            .count();
        let (mut d, mut c) = (0, if extrema { 0 } else { discrete_count });
        let mut out = RuntimeTuple::new();
        for axis in &self.axes {
            match axis {
                SampleAxis::Discrete(tuples) => {
                    let pos = mi.get(d).copied().unwrap_or(0) as usize;
                    d += 1;
                    if extrema {
                        c += 1;
                    }
                    if let Some(t) = tuples.get(pos) {
                        out.extend(t.iter().cloned());
                    }
                }
                SampleAxis::Continuous {
                    name,
                    interval,
                    measure,
                } => {
                    let code = mi.get(c).copied().unwrap_or(0);
                    c += 1;
                    if extrema {
                        d += 1;
                    }
                    let x = if extrema {
                        measure.endpoint(interval, code == 1)
                    } else {
                        measure.map_unit(code as f64 / UNIT_SCALE, interval)
                    };
                    out.push((name.clone(), Value::F64(x)));
                }
            }
        }
        out
    }
}

/// The multi-indices a strategy draws over a `Continuous` or
/// `Hybrid` index function: a sampling strategy needs a count, and
/// `Extrema` takes `count` strata (every stratum for `None`). `seed`
/// is the authored seed of a seeded strategy.
fn draw_sample(
    index_fn: &IndexFn,
    strategy: StrategyName,
    count: Option<u64>,
    seed: Option<u64>,
) -> Result<Vec<Vec<u64>>, RuntimeError> {
    use crate::iteration::comprehension::strategies::{
        extrema::extrema_multi_indices, halton::try_halton_multi_indices,
        lhs::try_lhs_multi_indices, shuffle::try_shuffle_multi_indices,
        sobol::try_sobol_multi_indices,
    };
    if matches!(strategy, StrategyName::Extrema) {
        return extrema_multi_indices(index_fn, count)
            .map_err(|message| RuntimeError::OrderEval { strategy, message });
    }
    let Some(n) = count else {
        return Err(RuntimeError::OrderEval {
            strategy,
            message: "a continuous source has no finite tuple set; give the order a count, \
                      as in `order halton/16`"
                .into(),
        });
    };
    // The count is the order's own (`order halton/16`), from the spec
    // text, so a count no machine can hold is refused here as the
    // order's error rather than aborting in the allocator.
    let drawn = match strategy {
        StrategyName::Halton => try_halton_multi_indices(index_fn, Some(n)),
        StrategyName::Sobol => try_sobol_multi_indices(index_fn, Some(n)),
        StrategyName::Lhs => try_lhs_multi_indices(index_fn, Some(n), seed),
        StrategyName::Shuffle => try_shuffle_multi_indices(index_fn, Some(n), seed),
        other => {
            return Err(RuntimeError::OrderEval {
                strategy: other,
                message: "a continuous source needs a sampling strategy: halton, sobol, lhs, \
                          shuffle, or extrema"
                    .into(),
            });
        }
    };
    drawn.map_err(|message| RuntimeError::OrderEval { strategy, message })
}

/// `true` when an order over `c` samples: a continuous clause is
/// reachable through cartesians and filters alone. Under a zip,
/// union, or inner order the continuous axis is that node's to
/// discharge.
pub(crate) fn has_continuous_axis(c: &Comprehension) -> bool {
    match c {
        Comprehension::Clause { source, .. } => matches!(
            source,
            Source::ContinuousInterval { .. } | Source::Distribution { .. }
        ),
        Comprehension::Cartesian { children } => children.iter().any(has_continuous_axis),
        Comprehension::Filter { child, .. } => has_continuous_axis(child),
        Comprehension::Zip { .. } | Comprehension::Union { .. } | Comprehension::Order { .. } => {
            false
        }
    }
}

fn combine_cartesian_index_fn(children: &[Option<IndexFn>]) -> Option<IndexFn> {
    let mut axis_sizes = Vec::new();
    for opt in children {
        match opt {
            Some(IndexFn::Lattice { axis_sizes: a }) => axis_sizes.extend(a.iter().copied()),
            Some(IndexFn::Lockstep { length }) => axis_sizes.push(*length),
            // Other shapes don't combine as cartesian axes
            // cleanly — fall back to None.
            _ => return None,
        }
    }
    Some(IndexFn::Lattice { axis_sizes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::source::LiteralValue;

    fn empty_kernel() -> Arc<PolydatKernel> {
        Arc::new(
            crate::dsl::compile_interpreter("\n", &crate::dsl::CompileOptions::default()).unwrap(),
        )
    }

    /// Canonical kernel with `extern k: u64` so the runtime
    /// evaluator can install per-clause `k` values via
    /// materialize_subscope — the shape the traversal lowering
    /// produces.
    fn canonical_with_k() -> Arc<PolydatKernel> {
        Arc::new(
            crate::dsl::compile_interpreter(
                "extern k: u64\n",
                &crate::dsl::CompileOptions::default(),
            )
            .unwrap(),
        )
    }

    fn clause(name: &str, source: Source) -> Comprehension {
        Comprehension::Clause {
            name: name.into(),
            source,
        }
    }

    /// `c` validated, as an evaluator takes it.
    fn valid(c: &Comprehension) -> Validated {
        crate::iteration::comprehension::validate(
            c,
            crate::iteration::comprehension::Mode::Permissive,
        )
        .unwrap()
    }

    fn empty_literal() -> Source {
        Source::Literal { values: Vec::new() }
    }

    /// The count is what the clause produced, per leaf, in tree order.
    #[test]
    fn every_leaf_reports_what_it_yielded() {
        let comp = Comprehension::Cartesian {
            children: vec![
                clause(
                    "a",
                    Source::IntRange {
                        lo: 0,
                        hi: 3,
                        step: 1,
                    },
                ),
                clause(
                    "b",
                    Source::Literal {
                        values: vec![LiteralValue::Int(7), LiteralValue::Int(8)],
                    },
                ),
            ],
        };
        let scope = empty_kernel();

        let out = evaluate_for_iteration_reported(&valid(&comp), &*scope).unwrap();
        assert_eq!(out.tuples.len(), 6, "3 x 2");
        assert_eq!(out.clauses.len(), 2, "one entry per leaf, in tree order");
        assert_eq!(out.clauses[0].var, "a");
        assert_eq!(out.clauses[0].values, 3);
        assert_eq!(out.clauses[1].var, "b");
        // `b` is evaluated once per tuple of `a`, so its values sum over
        // those evaluations: emptiness is a property of the evaluations.
        assert_eq!(out.clauses[1].evaluations, 3);
        assert_eq!(out.clauses[1].values, 6);
    }

    /// The clause a diagnostic should name is the one that was reached
    /// and still produced nothing.
    #[test]
    fn an_empty_clause_is_reached_and_yields_nothing() {
        let comp = Comprehension::Cartesian {
            children: vec![
                clause(
                    "a",
                    Source::IntRange {
                        lo: 0,
                        hi: 2,
                        step: 1,
                    },
                ),
                clause("b", empty_literal()),
            ],
        };
        let scope = empty_kernel();

        let out = evaluate_for_iteration_reported(&valid(&comp), &*scope).unwrap();
        assert!(out.tuples.is_empty(), "an empty clause empties the product");
        let culprits: Vec<&str> = out
            .clauses
            .iter()
            .filter(|c| c.evaluations > 0 && c.values == 0)
            .map(|c| c.var.as_str())
            .collect();
        assert_eq!(culprits, ["b"], "only the empty clause is named");
    }

    /// A clause behind an empty one is never reached, so it is not the
    /// cause and must not read as one.
    #[test]
    fn a_clause_behind_an_empty_one_is_never_reached() {
        let comp = Comprehension::Cartesian {
            children: vec![
                clause("outer", empty_literal()),
                clause(
                    "inner",
                    Source::IntRange {
                        lo: 0,
                        hi: 9,
                        step: 1,
                    },
                ),
            ],
        };
        let scope = empty_kernel();

        let out = evaluate_for_iteration_reported(&valid(&comp), &*scope).unwrap();
        assert!(out.tuples.is_empty());
        let by = |v: &str| {
            out.clauses
                .iter()
                .find(|c| c.var == v)
                .expect("every leaf is present whether reached or not")
        };
        assert_eq!(by("outer").evaluations, 1);
        assert_eq!(by("outer").values, 0);
        assert_eq!(
            by("inner").evaluations,
            0,
            "never reached: the cause is `outer`, not this"
        );
        assert_eq!(by("inner").values, 0);
    }

    /// Two clauses can share a name across the branches of a union;
    /// they are still two leaves and are counted apart.
    #[test]
    fn clauses_sharing_a_name_across_a_union_are_counted_apart() {
        let comp = Comprehension::Union {
            children: vec![
                clause(
                    "k",
                    Source::Literal {
                        values: vec![LiteralValue::Int(1)],
                    },
                ),
                clause("k", empty_literal()),
            ],
        };
        let scope = empty_kernel();

        let out = evaluate_for_iteration_reported(&valid(&comp), &*scope).unwrap();
        assert_eq!(out.clauses.len(), 2, "two leaves, one name");
        assert_eq!(out.clauses[0].values, 1);
        assert_eq!(out.clauses[1].values, 0);
        assert_eq!(out.clauses[1].evaluations, 1, "reached, and empty");
    }

    /// The counts ride the evaluation that already happened, so the
    /// plain entry point is the reported one without its record.
    #[test]
    fn the_plain_entry_point_agrees_with_the_reported_one() {
        let comp = Comprehension::Cartesian {
            children: vec![
                clause(
                    "a",
                    Source::IntRange {
                        lo: 1,
                        hi: 4,
                        step: 1,
                    },
                ),
                clause(
                    "b",
                    Source::Literal {
                        values: vec![LiteralValue::Int(5)],
                    },
                ),
            ],
        };
        let scope = empty_kernel();

        let plain = evaluate_for_iteration(&valid(&comp), &*scope).unwrap();
        let reported = evaluate_for_iteration_reported(&valid(&comp), &*scope).unwrap();
        assert_eq!(plain, reported.tuples);
    }

    #[test]
    fn int_range_yields_values() {
        let comp = Comprehension::Clause {
            name: "k".into(),
            source: Source::IntRange {
                lo: 1,
                hi: 5,
                step: 1,
            },
        };
        let canonical = empty_kernel();

        let tuples = evaluate_for_iteration(&valid(&comp), &*canonical).unwrap();
        assert_eq!(tuples.len(), 4);
        assert_eq!(tuples[0][0].1, Value::U64(1));
        assert_eq!(tuples[3][0].1, Value::U64(4));
    }

    #[test]
    fn literal_list_yields_values() {
        let comp = Comprehension::Clause {
            name: "x".into(),
            source: Source::Literal {
                values: vec![LiteralValue::Int(10), LiteralValue::Int(20)],
            },
        };
        let canonical = empty_kernel();

        let tuples = evaluate_for_iteration(&valid(&comp), &*canonical).unwrap();
        assert_eq!(tuples.len(), 2);
    }

    #[test]
    fn cartesian_produces_product() {
        let comp = Comprehension::cartesian(vec![
            Comprehension::Clause {
                name: "x".into(),
                source: Source::IntRange {
                    lo: 1,
                    hi: 3,
                    step: 1,
                },
            },
            Comprehension::Clause {
                name: "y".into(),
                source: Source::IntRange {
                    lo: 10,
                    hi: 30,
                    step: 10,
                },
            },
        ]);
        let canonical = empty_kernel();

        let tuples = evaluate_for_iteration(&valid(&comp), &*canonical).unwrap();
        // 2 × 2 = 4
        assert_eq!(tuples.len(), 4);
    }

    #[test]
    fn union_produces_concatenation() {
        let comp = Comprehension::union(vec![
            Comprehension::Clause {
                name: "k".into(),
                source: Source::Literal {
                    values: vec![LiteralValue::Int(1)],
                },
            },
            Comprehension::Clause {
                name: "k".into(),
                source: Source::Literal {
                    values: vec![LiteralValue::Int(10), LiteralValue::Int(20)],
                },
            },
        ]);
        let canonical = empty_kernel();

        let tuples = evaluate_for_iteration(&valid(&comp), &*canonical).unwrap();
        assert_eq!(tuples.len(), 3);
    }

    #[test]
    fn filter_drops_non_matching() {
        let comp = Comprehension::filter(
            Comprehension::Clause {
                name: "k".into(),
                source: Source::IntRange {
                    lo: 1,
                    hi: 6,
                    step: 1,
                },
            },
            "{k} > 3",
        );
        let canonical = canonical_with_k();

        let tuples = evaluate_for_iteration(&valid(&comp), &*canonical).unwrap();
        // 1..6 = [1,2,3,4,5]; filter > 3 keeps [4, 5]
        assert_eq!(tuples.len(), 2);
    }

    #[test]
    fn order_lex_truncate() {
        let comp = Comprehension::order(
            Comprehension::Clause {
                name: "k".into(),
                source: Source::IntRange {
                    lo: 1,
                    hi: 100,
                    step: 1,
                },
            },
            StrategyName::Lex,
            Some(5),
        );
        let canonical = empty_kernel();

        let tuples = evaluate_for_iteration(&valid(&comp), &*canonical).unwrap();
        assert_eq!(tuples.len(), 5);
    }

    /// A cartesian's lattice has one axis per child, however many
    /// names a child binds: a two-name head is one axis, so `halton/6`
    /// over the 2 x 3 product draws all six tuples. The head is a zip
    /// ordered first, whose output is one lattice axis; a bare zip
    /// there is a one-axis index space of its own that does not
    /// combine as a lattice axis, and validation refuses a non-`Lex`
    /// order over that cartesian before any evaluator sees it
    /// (comprehension_forms.md §10.7.2, V4).
    #[test]
    fn a_multi_name_head_is_one_lattice_axis() {
        use crate::iteration::comprehension::strategy::ZipMode;
        use crate::iteration::comprehension::{Mode, ValidationError, validate};
        let lit = |name: &str, vs: &[i64]| Comprehension::Clause {
            name: name.into(),
            source: Source::Literal {
                values: vs.iter().map(|v| LiteralValue::Int(*v)).collect(),
            },
        };
        let zip =
            || Comprehension::zip(vec![lit("a", &[1, 2]), lit("b", &[3, 4])], ZipMode::Strict);
        let over = |head: Comprehension| {
            Comprehension::order(
                Comprehension::cartesian(vec![head, lit("c", &[5, 6, 7])]),
                StrategyName::Halton,
                Some(6),
            )
        };
        assert!(matches!(
            validate(&over(zip()), Mode::Permissive),
            Err(ValidationError::V4InputShape {
                strategy: StrategyName::Halton,
                ..
            })
        ));
        let comp = over(Comprehension::order(zip(), StrategyName::ReverseLex, None));
        let tuples = evaluate_for_iteration(&valid(&comp), &*empty_kernel()).unwrap();
        assert_eq!(
            tuples.len(),
            6,
            "every tuple of the 2 x 3 product: {tuples:?}"
        );
        assert!(tuples.iter().all(|t| t.len() == 3), "{tuples:?}");
    }

    /// A Generator-evaluated source claims an IndexFn::Lattice
    /// through SourceEval, so Extrema's indexed path fires and the
    /// 2-D Lattice case
    /// (cartesian of two clauses) gives the 2x2 corners, not
    /// just first/last of the cartesian product.
    #[test]
    fn extrema_over_cartesian_uses_indexed_form() {
        let comp = Comprehension::order(
            Comprehension::cartesian(vec![
                Comprehension::Clause {
                    name: "k".into(),
                    source: Source::Literal {
                        values: vec![
                            LiteralValue::Int(1),
                            LiteralValue::Int(2),
                            LiteralValue::Int(3),
                        ],
                    },
                },
                Comprehension::Clause {
                    name: "limit".into(),
                    source: Source::Literal {
                        values: vec![
                            LiteralValue::Int(10),
                            LiteralValue::Int(20),
                            LiteralValue::Int(30),
                        ],
                    },
                },
            ]),
            StrategyName::Extrema,
            // `extrema/1` is the corner stratum (comprehension_forms.md
            // §3.6); bare `extrema` is the whole 9-tuple space ordered
            // corners first.
            Some(1),
        );
        let canonical = empty_kernel();

        let tuples = evaluate_for_iteration(&valid(&comp), &*canonical).unwrap();
        // 3x3 lattice → 4 corners (interior count 0) via the indexed form.
        assert_eq!(tuples.len(), 4);
        // Each corner pairs an extreme k with an extreme limit.
        for t in &tuples {
            assert_eq!(t.len(), 2);
            let k = match &t[0].1 {
                Value::U64(n) => *n,
                other => panic!("expected u64 k, got {other:?}"),
            };
            let lim = match &t[1].1 {
                Value::U64(n) => *n,
                other => panic!("expected u64 limit, got {other:?}"),
            };
            assert!(k == 1 || k == 3, "expected extreme k, got {k}");
            assert!(lim == 10 || lim == 30, "expected extreme limit, got {lim}");
        }
    }

    /// What the tree alone says an evaluation holds
    /// ([`indexed_working_sets`]) bounds what the evaluation holds
    /// ([`IndexedTuples::held`]), node for node: a filter its
    /// survivors, a dependent cartesian its tuples, an order its
    /// selection, and an order over a filter the selection alone.
    #[test]
    fn the_working_sets_a_tree_shows_bound_what_its_evaluation_holds() {
        let ks = |name: &str, n: i64| {
            clause(
                name,
                Source::IntRange {
                    lo: 0,
                    hi: n,
                    step: 1,
                },
            )
        };
        let kept =
            |name: &str, n: i64| Comprehension::filter(ks(name, n), format!("{{{name}}} > 2"));
        let dependent = |hint: Option<u64>| {
            Comprehension::cartesian(vec![
                ks("k", 4),
                clause(
                    "d",
                    Source::Generator {
                        expr: "0..{k}".into(),
                        cardinality_hint: hint,
                    },
                ),
            ])
        };
        // (tree, what it holds, the bounds the tree shows)
        let cases: Vec<(Comprehension, u64, Vec<Option<u64>>)> = vec![
            (ks("a", 9), 0, vec![]),
            (
                Comprehension::cartesian(vec![ks("a", 9), ks("b", 5)]),
                0,
                vec![],
            ),
            (kept("a", 9), 6, vec![Some(9)]),
            (
                Comprehension::order(kept("a", 9), StrategyName::Lex, Some(2)),
                6,
                vec![Some(9)],
            ),
            (
                Comprehension::cartesian(vec![kept("a", 9), ks("b", 5), kept("c", 4)]),
                6 + 1,
                vec![Some(9), Some(4)],
            ),
            (
                Comprehension::union(vec![kept("a", 9), ks("a", 3), kept("a", 5)]),
                6 + 2,
                vec![Some(9), Some(5)],
            ),
            (
                Comprehension::order(ks("a", 9), StrategyName::Shuffle, Some(4)),
                4,
                vec![Some(4)],
            ),
            (
                Comprehension::order(ks("a", 9), StrategyName::ReverseLex, None),
                0,
                vec![Some(9)],
            ),
            // The order ranks the filter's survivors: their positions
            // are held, and the survivors themselves are not.
            (
                Comprehension::order(kept("a", 9), StrategyName::Shuffle, Some(4)),
                4,
                vec![Some(4)],
            ),
            (
                Comprehension::order(kept("a", 9), StrategyName::Shuffle, None),
                6,
                vec![Some(9)],
            ),
            (
                Comprehension::order(
                    Comprehension::order(ks("a", 20), StrategyName::Shuffle, Some(7)),
                    StrategyName::Halton,
                    Some(3),
                ),
                7 + 3,
                vec![Some(3), Some(7)],
            ),
            // 0 + 1 + 2 + 3 tuples; the hint bounds each axis value's
            // count, so the product bounds the sum.
            (dependent(Some(3)), 6, vec![Some(12)]),
            (dependent(None), 6, vec![None]),
        ];
        let scope = canonical_with_k();
        for (tree, held, bounds) in cases {
            let evaluated = evaluate_indexed(&valid(&tree), &*scope).unwrap();
            let mut shown = Vec::new();
            indexed_working_sets(&tree, &mut shown);
            assert_eq!(evaluated.held(), held, "{tree:?}");
            assert_eq!(
                shown.iter().map(|w| w.bound).collect::<Vec<_>>(),
                bounds,
                "{tree:?}"
            );
            if let Some(total) = bounds.iter().copied().sum::<Option<u64>>() {
                assert!(held <= total, "{tree:?} holds {held}, bounded by {total}");
            }
        }
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Stack-machine IR interpreter — comprehension_forms.md §9.2's
//! execution model (a), held to its correctness contract.
//!
//! Walks an IR `Program` linearly, maintaining a stack of
//! tuple-stream operands. Each opcode pushes a new stream
//! ([`Op::PushClause`], and `OrderMaterialize`, which holds its
//! input) or combines / wraps the top-N ([`Op::Cartesian`], `Zip`,
//! `Union`, `Filter`, `OrderStreaming`). `Dispense` marks the top
//! stream as the output.
//!
//! Returns a [`TupleStream`] — a lazy producer the consumer
//! pulls from. The stream graph is built at
//! [`interpret`]-time; tuple production happens on-demand.
//!
//! A stream over an index-addressable subtree (clauses over literal
//! lists and ranges, combined by cartesian, zip, union, and `Lex`
//! order, and any non-`Lex` order, through its selection) also answers
//! the tuple at a position without pulling. A
//! cartesian over such children computes each tuple from its
//! position instead of caching its tail axes, a cycle zip reads such
//! an operand at `i mod |operand|` instead of buffering it, and a
//! non-`Lex` order over such an input selects its positions and
//! computes only the selected tuples (comprehension_forms.md §6.2,
//! §10.2 R2).
//!
//! Predicates and non-`Lex` orders evaluate as a traversal evaluates
//! them, in the empty scope: a filter through [`CompiledPredicate`],
//! and an order through
//! [`evaluate_indexed`](crate::iteration::comprehension::runtime::evaluate_indexed)
//! over its input, so a stream and a traversal of one comprehension
//! yield the same tuples.
//!
//! ## What a stream holds
//!
//! Three streams hold tuples, each declared by its op and bounded by
//! [`check_bounds`](super::bounds::check_bounds)
//! (comprehension_forms.md §6.2, §6.3, §9.3): a non-`Lex` order holds
//! its selection and whatever its input's evaluation holds, a cycle
//! zip holds the operands its plan buffers, and a cartesian whose
//! op says [`CartesianHold::Cached`] holds the operands after its
//! first. [`TupleStream::holdings`] reports what a running stream
//! holds in each, as a [`Holding`] naming the op, so a declared bound
//! can be checked against an execution.

use std::cell::OnceCell;

use crate::ast::Value;
use crate::iteration::comprehension::ast::Comprehension;
use crate::iteration::comprehension::metadata::{CycleOperand, cycle_length};
use crate::iteration::comprehension::predicate::CompiledPredicate;
use crate::iteration::comprehension::runtime::{
    IndexedTuples, RuntimeError, RuntimeTuple, evaluate_indexed_tree,
};
use crate::iteration::comprehension::source::{LiteralValue, Source};
use crate::iteration::comprehension::strategies::{Tuple, TupleValue};
use crate::iteration::comprehension::strategy::ZipMode;
use crate::iteration::comprehension::surfaces::tuple_value_to_polydat_value;
use crate::kernel::interp::NoScope;

use super::op::{CartesianHold, Op, OrderStreamingKind};
use super::program::Program;

/// What one stream of a running program holds: the tuples a barrier
/// or a buffer has taken in and keeps (comprehension_forms.md §6.3,
/// §9.3).
///
/// [`TupleStream::holdings`] reports one for each stream that holds
/// anything. `op_index` is the position of the stream's op in the
/// [`Program`], which is where
/// [`check_bounds`](super::bounds::check_bounds) declares that op's
/// working set ([`Bound::op_index`](super::bounds::Bound::op_index)),
/// so the two are compared op by op
/// ([`ResourceBound::working_set_at`](super::bounds::ResourceBound::working_set_at)).
///
/// A stream fills what it holds once, on its first pull, and keeps it
/// until it is dropped (a rewind replays it), so what a stream reports
/// after it has dispensed is the most it held.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Holding {
    /// The position in the program of the op whose stream holds the
    /// tuples.
    pub op_index: usize,
    /// Which kind of working set it is.
    pub kind: HoldingKind,
    /// How many tuples it holds. For an order this counts the
    /// positions it selected as well, one per tuple it emits
    /// ([`IndexedTuples::held`]).
    pub tuples: u64,
}

/// The kinds of working set a stream holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldingKind {
    /// A non-`Lex` order: its selection, and what the evaluation of
    /// its input holds.
    OrderMaterialize,
    /// A cycle zip: the operands it buffered.
    ZipCycle,
    /// A cartesian: the cached operands after its first.
    CartesianCache,
}

/// A lazy tuple stream — `advance` returns the next tuple, `None`
/// when the stream is exhausted, or the error it found, at the point
/// it finds it: a strict zip whose operands end apart fails after the
/// tuples before the mismatch.
pub trait TupleStream {
    /// The next tuple, `None` once the stream is exhausted, or the
    /// error that ends it.
    fn advance(&mut self) -> Result<Option<Tuple>, RuntimeError>;

    /// Restart at the first tuple: the stream dispenses the same
    /// tuples again, keeping whatever it built the first time.
    fn rewind(&mut self);

    /// How many tuples the stream dispenses, when its tuples are
    /// addressable by position; `None` otherwise.
    fn indexed_len(&self) -> Option<u64> {
        None
    }

    /// The tuple the stream dispenses at position `i`, when its tuples
    /// are addressable, whatever the dispense position; `None` past
    /// the end or when they are not addressable.
    fn tuple_at(&self, i: u64) -> Option<Tuple> {
        let _ = i;
        None
    }

    /// Append what this stream and the streams beneath it hold now,
    /// one [`Holding`] per stream that holds any tuple. A stream that
    /// has not been pulled holds nothing yet; one that has run reports
    /// the most it held, since nothing it holds is released before it
    /// is dropped. This reads the stream and changes nothing.
    fn holdings(&self, out: &mut Vec<Holding>);
}

/// Append `tuple`'s bindings to `out`.
fn extend(out: &mut Tuple, tuple: Tuple) {
    out.bindings.extend(tuple.bindings);
}

/// Boxed stream alias used throughout the interpreter's stack
/// manipulation.
type BoxedStream = Box<dyn TupleStream>;

/// Interpret a compiled `Program` and return the result
/// stream. A program comes only from the compiler
/// ([`compile`](super::compile::compile)), over a validated tree, so
/// its ops balance and end in `Op::Dispense` (comprehension_forms.md
/// §9.1, §9.6).
pub fn interpret(program: &Program) -> BoxedStream {
    let mut stack: Vec<BoxedStream> = Vec::new();
    // The clauses whose element is `i64` (for_traversal.md §3.3): a
    // stream carries their integers as it carries every other, and a
    // filter reads them as the signed values the traversal binds.
    let mut signed: std::collections::HashSet<String> = std::collections::HashSet::new();
    for op in program.ops() {
        match op {
            Op::PushClause { name, source } if clause_is_signed(source) => {
                signed.insert(name.clone());
            }
            Op::OrderMaterialize { input, .. } => signed_clauses(input, &mut signed),
            _ => {}
        }
    }
    for (op_index, op) in program.ops().iter().enumerate() {
        match op {
            Op::PushClause { name, source } => {
                stack.push(Box::new(ClauseStream::new(name.clone(), source.clone())));
            }
            Op::Cartesian { n, hold } => {
                let children = pop_n(&mut stack, *n);
                stack.push(Box::new(CartesianStream::new(children, *hold, op_index)));
            }
            Op::Zip { n, mode, operands } => {
                let children = pop_n(&mut stack, *n);
                stack.push(Box::new(ZipStream::new(
                    children,
                    *mode,
                    operands.clone(),
                    op_index,
                )));
            }
            Op::Union { n } => {
                let children = pop_n(&mut stack, *n);
                stack.push(Box::new(UnionStream::new(children)));
            }
            Op::Filter { predicate } => {
                let inner = stack.pop().expect("Filter on empty stack");
                stack.push(Box::new(FilterStream::new(
                    inner,
                    predicate,
                    signed.clone(),
                )));
            }
            Op::OrderStreaming { kind, truncation } => {
                let inner = stack.pop().expect("OrderStreaming on empty stack");
                stack.push(Box::new(OrderStreamingStream::new(
                    inner,
                    *kind,
                    *truncation,
                )));
            }
            Op::OrderMaterialize {
                strategy,
                truncation,
                seed,
                input,
                ..
            } => {
                stack.push(Box::new(OrderMaterializeStream::new(
                    Comprehension::order_seeded((**input).clone(), *strategy, *truncation, *seed),
                    op_index,
                )));
            }
            Op::Dispense => {
                // No-op at the interpreter level; the top of
                // stack is the result.
            }
        }
    }
    stack.pop().expect("Program produced no result stream")
}

fn pop_n(stack: &mut Vec<BoxedStream>, n: usize) -> Vec<BoxedStream> {
    assert!(
        stack.len() >= n,
        "stack underflow: needed {n}, have {}",
        stack.len()
    );
    let split_at = stack.len() - n;
    stack.split_off(split_at)
}

// ---- ClauseStream ----

/// Streams a Source's values as single-name tuples.
/// Continuous / Distribution sources are not interpretable
/// at this layer (they require a sampling order to be
/// meaningful per V8); attempting to advance one returns
/// `None` so the interpreter doesn't deadlock.
struct ClauseStream {
    name: String,
    values: ClauseValues,
    pos: u64,
}

/// A clause's values, each computed from its position.
enum ClauseValues {
    LiteralList(Vec<LiteralValue>),
    /// `lo, lo + step, …`, `len` of them.
    IntRange {
        lo: i64,
        step: i64,
        len: u64,
    },
    Exhausted,
}

/// How many tuples the stream of a clause over `source` dispenses:
/// a literal's values, a range's steps, and nothing for any other
/// source, which a stream does not evaluate ([`ClauseStream`]).
pub(super) fn clause_stream_len(source: &Source) -> u64 {
    match source {
        Source::Literal { values } => values.len() as u64,
        Source::IntRange { lo, hi, step } => {
            crate::iteration::comprehension::source::int_range_len(*lo, *hi, *step)
        }
        _ => 0,
    }
}

impl ClauseStream {
    fn new(name: String, source: Source) -> Self {
        let len = clause_stream_len(&source);
        let values = match source {
            Source::Literal { values } => ClauseValues::LiteralList(values),
            Source::IntRange { lo, step, .. } => ClauseValues::IntRange { lo, step, len },
            // Generator / WorkloadParamList: a context-free one is a
            // literal by the time the stream surface compiles the IR,
            // and a context-required one is refused by `from_ast`
            // (`ValidationError::ContextRequired`); a program compiled
            // from a validated tree that still carries one dispenses
            // nothing for it.
            // ContinuousInterval / Distribution: must be sampled
            // via an enclosing order; bare clause is not pulled
            // in valid programs.
            _ => ClauseValues::Exhausted,
        };
        Self {
            name,
            values,
            pos: 0,
        }
    }
}

impl TupleStream for ClauseStream {
    fn advance(&mut self) -> Result<Option<Tuple>, RuntimeError> {
        let t = self.tuple_at(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        Ok(t)
    }

    fn rewind(&mut self) {
        self.pos = 0;
    }

    fn indexed_len(&self) -> Option<u64> {
        Some(match &self.values {
            ClauseValues::LiteralList(values) => values.len() as u64,
            ClauseValues::IntRange { len, .. } => *len,
            ClauseValues::Exhausted => 0,
        })
    }

    fn tuple_at(&self, i: u64) -> Option<Tuple> {
        let value = match &self.values {
            ClauseValues::LiteralList(values) => {
                literal_to_tuple_value(values.get(usize::try_from(i).ok()?)?)
            }
            ClauseValues::IntRange { lo, step, len } => {
                if i >= *len {
                    return None;
                }
                TupleValue::I64((i128::from(*lo) + i128::from(i) * i128::from(*step)) as i64)
            }
            ClauseValues::Exhausted => return None,
        };
        Some(Tuple::new().with(self.name.clone(), value))
    }

    fn holdings(&self, _out: &mut Vec<Holding>) {}
}

fn literal_to_tuple_value(lv: &LiteralValue) -> TupleValue {
    match lv {
        LiteralValue::Int(n) => TupleValue::I64(*n),
        LiteralValue::UInt(n) => TupleValue::U64(*n),
        LiteralValue::Float(f) => TupleValue::F64(*f),
        LiteralValue::String(s) => TupleValue::Str(s.clone()),
        LiteralValue::Bool(b) => TupleValue::Bool(*b),
        LiteralValue::Json(j) => TupleValue::Str(j.to_string()),
    }
}

// ---- CartesianStream ----

/// Enumerates the cross product of N child streams in Lex
/// order (rightmost varies fastest).
///
/// When every child is addressable, the tuple at position `i` is
/// its children's tuples at the mixed-radix digits of `i`, and the
/// stream holds nothing but its position. Whether the children are
/// addressable is asked when the stream is first pulled or addressed,
/// since an order child knows only once it has selected.
///
/// Otherwise what happens is what the op declared ([`CartesianHold`]).
/// Under `Cached` the first advance pulls child 0 once and children
/// 1..N to exhaustion, caching them, and later advances iterate over
/// the cached cross product. Under `Positional` a child that is not
/// addressable is an order that failed to evaluate, and the stream
/// finds that error without caching anything
/// ([`unaddressed`](Self::unaddressed)).
struct CartesianStream {
    children: Vec<BoxedStream>,
    /// How the op declared the later children are held.
    hold: CartesianHold,
    /// The op's position in the program.
    op_index: usize,
    /// Every child's tuple count and their product, when every child is
    /// addressable and the product fits; decided on first use.
    shape: OnceCell<Option<(Vec<u64>, u64)>>,
    /// The dispense position, when addressable.
    pos: u64,
    /// Cached values for axes 1..N (axis 0 streams).
    cached: Vec<Vec<Tuple>>,
    /// Current cursor for axis 0 (lazy pull).
    current_a0: Option<Tuple>,
    /// Cursor positions for axes 1..N.
    cursors: Vec<usize>,
    /// True once we've initialized — first advance() needs to
    /// cache children 1..N.
    initialized: bool,
    /// True when axis 0's next value is still to be pulled: at the
    /// start and after a rewind.
    pull_a0: bool,
    done: bool,
}

impl CartesianStream {
    fn new(children: Vec<BoxedStream>, hold: CartesianHold, op_index: usize) -> Self {
        let n = children.len();
        Self {
            children,
            hold,
            op_index,
            shape: OnceCell::new(),
            pos: 0,
            cached: Vec::with_capacity(n.saturating_sub(1)),
            current_a0: None,
            cursors: vec![0; n.saturating_sub(1)],
            initialized: false,
            pull_a0: true,
            done: false,
        }
    }

    /// Every child's tuple count and their product, when every child is
    /// addressable and the product fits.
    fn shape(&self) -> Option<&(Vec<u64>, u64)> {
        self.shape
            .get_or_init(|| {
                if self.children.is_empty() {
                    return None;
                }
                let lens: Vec<u64> = self
                    .children
                    .iter()
                    .map(|c| c.indexed_len())
                    .collect::<Option<_>>()?;
                let total = lens.iter().try_fold(1u64, |acc, n| acc.checked_mul(*n))?;
                Some((lens, total))
            })
            .as_ref()
    }

    /// Cache children 1..N to exhaustion, in order, stopping at the
    /// first empty one: the product is empty, and the axes after it are
    /// never evaluated, as in the traversal.
    fn initialize(&mut self) -> Result<(), RuntimeError> {
        self.cached.clear();
        for i in 1..self.children.len() {
            let mut v = Vec::new();
            while let Some(t) = self.children[i].advance()? {
                v.push(t);
            }
            let empty = v.is_empty();
            self.cached.push(v);
            if empty {
                break;
            }
        }
        Ok(())
    }

    /// The outcome of a stream the op declared positional whose
    /// children are not all addressable: one of them is an order that
    /// failed to evaluate, and this is that error, found by pulling
    /// the unaddressable children in order and holding nothing. As on
    /// the cached path, an empty child before the failing one empties
    /// the product and the children after it are never evaluated.
    fn unaddressed(&mut self) -> Result<Option<Tuple>, RuntimeError> {
        let found = self.find_unaddressed();
        match found {
            // The children start again, so a later pull finds the same
            // error.
            Err(_) => self.children.iter_mut().for_each(|c| c.rewind()),
            Ok(()) => self.done = true,
        }
        found.map(|()| None)
    }

    /// `Err` with the first error a child that is not addressable ends
    /// with; `Ok` when an empty child comes before any error.
    fn find_unaddressed(&mut self) -> Result<(), RuntimeError> {
        for child in &mut self.children {
            match child.indexed_len() {
                Some(0) => return Ok(()),
                Some(_) => continue,
                None => {}
            }
            let mut any = false;
            while child.advance()?.is_some() {
                any = true;
            }
            if !any {
                return Ok(());
            }
        }
        Err(RuntimeError::UnsupportedShape(
            "a cartesian compiled to read its operands by position has an operand \
             that is not addressed by position"
                .to_string(),
        ))
    }
}

impl TupleStream for CartesianStream {
    fn indexed_len(&self) -> Option<u64> {
        self.shape().map(|(_, total)| *total)
    }

    fn tuple_at(&self, i: u64) -> Option<Tuple> {
        let (lens, total) = self.shape()?;
        if i >= *total {
            return None;
        }
        // Mixed-radix digits of `i`, the last axis least significant.
        let mut digits = vec![0u64; lens.len()];
        let mut rest = i;
        for (d, len) in digits.iter_mut().zip(lens).rev() {
            *d = rest % len;
            rest /= len;
        }
        let mut out = Tuple::new();
        for (child, d) in self.children.iter().zip(digits) {
            extend(&mut out, child.tuple_at(d)?);
        }
        Some(out)
    }

    fn rewind(&mut self) {
        self.pos = 0;
        if self.shape().is_some() || self.children.is_empty() {
            return;
        }
        if self.hold == CartesianHold::Positional {
            // The stream found a child's error, or an empty child
            // before it: every child starts again and so does the
            // search.
            self.children.iter_mut().for_each(|c| c.rewind());
            self.done = false;
            return;
        }
        if !self.initialized {
            return;
        }
        self.children[0].rewind();
        self.cursors.iter_mut().for_each(|c| *c = 0);
        self.current_a0 = None;
        self.pull_a0 = true;
        self.done = false;
    }

    fn holdings(&self, out: &mut Vec<Holding>) {
        let tuples: u64 = self.cached.iter().map(|v| v.len() as u64).sum();
        if tuples > 0 {
            out.push(Holding {
                op_index: self.op_index,
                kind: HoldingKind::CartesianCache,
                tuples,
            });
        }
        for child in &self.children {
            child.holdings(out);
        }
    }

    fn advance(&mut self) -> Result<Option<Tuple>, RuntimeError> {
        if self.shape().is_some() {
            let t = self.tuple_at(self.pos);
            if t.is_some() {
                self.pos += 1;
            }
            return Ok(t);
        }
        if self.done {
            return Ok(None);
        }
        if self.hold == CartesianHold::Positional {
            return self.unaddressed();
        }
        if !self.initialized {
            // The first axis is pulled before the later axes are
            // cached: with no first value the product is empty and the
            // later axes are never evaluated, as in the traversal.
            if self.children.is_empty() {
                self.done = true;
            } else {
                self.current_a0 = self.children[0].advance()?;
                self.pull_a0 = false;
                if self.current_a0.is_none() {
                    self.done = true;
                } else {
                    self.initialize()?;
                    self.done = self.cached.iter().any(|v| v.is_empty());
                }
            }
            self.initialized = true;
        }
        if self.done {
            return Ok(None);
        }
        if self.pull_a0 {
            self.current_a0 = self.children[0].advance()?;
            self.pull_a0 = false;
            if self.current_a0.is_none() || self.cached.iter().any(|v| v.is_empty()) {
                // Any empty axis → empty cartesian.
                self.done = true;
                return Ok(None);
            }
        }
        // Compose current cursor + current axis-0 value.
        let mut out = Tuple::new();
        if let Some(a0) = self.current_a0.as_ref() {
            for (k, v) in &a0.bindings {
                out.bindings.push((k.clone(), v.clone()));
            }
        }
        for (i, cursor) in self.cursors.iter().enumerate() {
            let tup = &self.cached[i][*cursor];
            for (k, v) in &tup.bindings {
                out.bindings.push((k.clone(), v.clone()));
            }
        }

        // Advance cursors (rightmost-fastest).
        let n_cached = self.cursors.len();
        let mut overflow = true;
        for i in (0..n_cached).rev() {
            self.cursors[i] += 1;
            if self.cursors[i] < self.cached[i].len() {
                overflow = false;
                break;
            }
            self.cursors[i] = 0;
        }
        if overflow {
            // Axis 0 advances on the next pull, which reports the end
            // or an error at that point.
            self.pull_a0 = true;
        }
        Ok(Some(out))
    }
}

// ---- ZipStream ----

/// Lockstep over N child streams. Strict and Truncate pull one tuple
/// from each child. Truncate stops when any child runs out; Strict
/// stops when every child runs out together, and when one runs out
/// before another it fails with the operands' lengths, the error the
/// traversal evaluators give at open, after the tuples before the
/// mismatch. Cycle runs to its
/// longest operand and holds each operand as its plan says
/// ([`CycleOperand`]): an indexed operand is read at `i mod |operand|`,
/// a buffered one is drained once and replayed, and the streamed one
/// is pulled once per tuple and rewound when it runs out first. An
/// empty operand empties the zip.
struct ZipStream {
    children: Vec<BoxedStream>,
    mode: ZipMode,
    /// Under Cycle, the plan the op carries; empty for a program built
    /// without one.
    plan: Vec<CycleOperand>,
    /// Under Cycle, how each operand is held, once initialized.
    holds: Vec<Hold>,
    /// Under Cycle, the streamed operand's position among the
    /// children.
    streamed: Option<usize>,
    /// The streamed operand's length, known once it first runs out.
    streamed_len: Option<u64>,
    /// The longest indexed or buffered operand's length.
    known_len: u64,
    /// Under Strict and Cycle, the position of the next tuple.
    step: u64,
    /// Under Cycle, an indexed or buffered operand was found empty.
    empty: bool,
    /// Under Strict, the length mismatch found, returned again on
    /// every later pull until a rewind.
    failed: Option<RuntimeError>,
    initialized: bool,
    done: bool,
    /// The op's position in the program.
    op_index: usize,
}

/// How a cycle zip holds one operand.
enum Hold {
    /// Read at `i mod len` through the child's `tuple_at`.
    Indexed(u64),
    /// Drained once and replayed.
    Buffered(Vec<Tuple>),
    /// Pulled once per tuple.
    Streamed,
}

impl ZipStream {
    fn new(
        children: Vec<BoxedStream>,
        mode: ZipMode,
        plan: Vec<CycleOperand>,
        op_index: usize,
    ) -> Self {
        Self {
            children,
            mode,
            plan,
            op_index,
            holds: Vec::new(),
            streamed: None,
            streamed_len: None,
            known_len: 0,
            step: 0,
            empty: false,
            failed: None,
            initialized: false,
            done: false,
        }
    }

    /// Hold each operand as the plan says. An operand the plan indexes
    /// but whose stream is not addressable is buffered; without a
    /// plan, addressable operands are indexed and the first other
    /// operand streams. An empty operand empties the zip, so the
    /// indexed operands' lengths are checked first and the buffered
    /// operands are drained in ascending bound, stopping at the first
    /// empty one before any other is held.
    fn initialize_cycle(&mut self) -> Result<(), RuntimeError> {
        let planned = self.plan.len() == self.children.len();
        let mut holds: Vec<Option<Hold>> = Vec::with_capacity(self.children.len());
        let mut buffered: Vec<(usize, Option<u64>)> = Vec::new();
        for i in 0..self.children.len() {
            let want = if planned {
                self.plan[i].clone()
            } else if self.children[i].indexed_len().is_some() {
                CycleOperand::Indexed
            } else if self.streamed.is_none() {
                CycleOperand::Streamed
            } else {
                CycleOperand::Buffered { bound: None }
            };
            let hold = match (want, self.children[i].indexed_len()) {
                (CycleOperand::Indexed, Some(len)) => Some(Hold::Indexed(len)),
                // The plan addresses this operand (its metadata has an
                // index function), but its stream addresses no tuples.
                // That happens only where its evaluation fails: a strict
                // zip whose operands differ in length, an order whose
                // selection cannot be held, a product past `u64`. Its
                // failure is the zip's, so it is pulled, holding
                // nothing, until it reports it; the zip never buffers an
                // operand the plan did not declare buffered.
                (CycleOperand::Indexed, None) => {
                    while self.children[i].advance()?.is_some() {}
                    return Err(RuntimeError::UnsupportedShape(format!(
                        "zip cycle: operand {i} is addressable by its shape, but its stream \
                         addresses no tuples"
                    )));
                }
                (CycleOperand::Streamed, _) => {
                    assert!(
                        self.streamed.is_none(),
                        "a cycle plan streams at most one operand (metadata::cycle_operands), \
                         and the unplanned choice streams only the first"
                    );
                    self.streamed = Some(i);
                    Some(Hold::Streamed)
                }
                (CycleOperand::Buffered { bound }, _) => {
                    buffered.push((i, bound));
                    None
                }
            };
            holds.push(hold);
        }
        if holds.iter().any(|h| matches!(h, Some(Hold::Indexed(0)))) {
            self.empty = true;
            self.done = true;
            return Ok(());
        }
        buffered.sort_by_key(|&(i, bound)| (bound.is_none(), bound, i));
        for (i, _) in buffered {
            let child = &mut self.children[i];
            let mut buf = Vec::new();
            while let Some(t) = child.advance()? {
                buf.push(t);
            }
            if buf.is_empty() {
                self.empty = true;
                self.done = true;
                return Ok(());
            }
            holds[i] = Some(Hold::Buffered(buf));
        }
        let holds: Vec<Hold> = holds.into_iter().flatten().collect();
        for hold in &holds {
            let len = match hold {
                Hold::Indexed(len) => *len,
                Hold::Buffered(buf) => buf.len() as u64,
                Hold::Streamed => continue,
            };
            self.known_len = self.known_len.max(len);
        }
        self.holds = holds;
        Ok(())
    }

    fn advance_cycle(&mut self) -> Result<Option<Tuple>, RuntimeError> {
        let i = self.step;
        if let Some(len) = self.streamed_len
            && i >= len.max(self.known_len)
        {
            self.done = true;
            return Ok(None);
        }
        let mut pulled = None;
        match self.streamed {
            Some(s) => {
                pulled = self.children[s].advance()?;
                if pulled.is_none() {
                    // The first run-out is the streamed operand's length.
                    let len = *self.streamed_len.get_or_insert(i);
                    if len == 0 || i >= len.max(self.known_len) {
                        self.done = true;
                        return Ok(None);
                    }
                    self.children[s].rewind();
                    pulled = self.children[s].advance()?;
                    if pulled.is_none() {
                        self.done = true;
                        return Ok(None);
                    }
                }
            }
            None => {
                if i >= self.known_len {
                    self.done = true;
                    return Ok(None);
                }
            }
        }
        let mut out = Tuple::new();
        for (child, hold) in self.children.iter().zip(&self.holds) {
            let t = match hold {
                Hold::Indexed(len) => child.tuple_at(i % len),
                Hold::Buffered(buf) => Some(buf[(i % buf.len() as u64) as usize].clone()),
                Hold::Streamed => pulled.take(),
            };
            let Some(t) = t else {
                return Ok(None);
            };
            extend(&mut out, t);
        }
        self.step += 1;
        Ok(Some(out))
    }

    /// One strict lockstep step: every child's next tuple, the end when
    /// every child ends here, or the length mismatch when some end and
    /// others do not. The mismatch counts each operand's length by
    /// draining the ones that continue, so it names the lengths the
    /// traversal evaluators name.
    fn advance_strict(&mut self) -> Result<Option<Tuple>, RuntimeError> {
        let mut pulled = Vec::with_capacity(self.children.len());
        for child in &mut self.children {
            pulled.push(child.advance()?);
        }
        if pulled.iter().all(Option::is_some) {
            let mut out = Tuple::new();
            for t in pulled.into_iter().flatten() {
                extend(&mut out, t);
            }
            self.step += 1;
            return Ok(Some(out));
        }
        self.done = true;
        if pulled.iter().all(Option::is_none) {
            return Ok(None);
        }
        let mut lengths = Vec::with_capacity(self.children.len());
        for (child, t) in self.children.iter_mut().zip(&pulled) {
            let mut len = self.step;
            if t.is_some() {
                len += 1;
                while child.advance()?.is_some() {
                    len += 1;
                }
            }
            lengths.push(len);
        }
        let error = RuntimeError::ZipLengthMismatch { lengths };
        self.failed = Some(error.clone());
        Err(error)
    }
}

impl TupleStream for ZipStream {
    fn holdings(&self, out: &mut Vec<Holding>) {
        let tuples: u64 = self
            .holds
            .iter()
            .map(|hold| match hold {
                Hold::Buffered(buf) => buf.len() as u64,
                Hold::Indexed(_) | Hold::Streamed => 0,
            })
            .sum();
        if tuples > 0 {
            out.push(Holding {
                op_index: self.op_index,
                kind: HoldingKind::ZipCycle,
                tuples,
            });
        }
        for child in &self.children {
            child.holdings(out);
        }
    }

    fn advance(&mut self) -> Result<Option<Tuple>, RuntimeError> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        if self.done {
            return Ok(None);
        }
        match self.mode {
            ZipMode::Strict => self.advance_strict(),
            ZipMode::Truncate => {
                // Pull one tuple from each child; if any returns
                // None, this stream is exhausted.
                let mut out = Tuple::new();
                for child in &mut self.children {
                    match child.advance()? {
                        Some(t) => extend(&mut out, t),
                        None => {
                            self.done = true;
                            return Ok(None);
                        }
                    }
                }
                Ok(Some(out))
            }
            ZipMode::Cycle => {
                if !self.initialized {
                    self.initialize_cycle()?;
                    self.initialized = true;
                    if self.done {
                        return Ok(None);
                    }
                }
                self.advance_cycle()
            }
        }
    }

    fn rewind(&mut self) {
        match self.mode {
            ZipMode::Strict | ZipMode::Truncate => {
                self.children.iter_mut().for_each(|c| c.rewind());
                self.step = 0;
                self.failed = None;
                self.done = false;
            }
            ZipMode::Cycle => {
                if !self.initialized {
                    return;
                }
                self.step = 0;
                if let Some(s) = self.streamed {
                    self.children[s].rewind();
                }
                self.done = self.empty || self.streamed_len == Some(0);
            }
        }
    }

    fn indexed_len(&self) -> Option<u64> {
        if self.children.is_empty() {
            return None;
        }
        let lens: Vec<u64> = self
            .children
            .iter()
            .map(|c| c.indexed_len())
            .collect::<Option<_>>()?;
        match self.mode {
            // Operands of different lengths are a mismatch, which only
            // a pull reports, so the zip is not addressable.
            ZipMode::Strict => lens.iter().all(|&n| n == lens[0]).then_some(lens[0]),
            ZipMode::Truncate => lens.iter().copied().min(),
            ZipMode::Cycle => Some(cycle_length(&lens)),
        }
    }

    fn tuple_at(&self, i: u64) -> Option<Tuple> {
        if i >= self.indexed_len()? {
            return None;
        }
        let mut out = Tuple::new();
        for child in &self.children {
            let at = match self.mode {
                ZipMode::Strict | ZipMode::Truncate => i,
                ZipMode::Cycle => i % child.indexed_len()?,
            };
            extend(&mut out, child.tuple_at(at)?);
        }
        Some(out)
    }
}

// ---- UnionStream ----

/// Drain children in order: child 0 fully, then child 1, etc.
struct UnionStream {
    children: Vec<BoxedStream>,
    active_idx: usize,
}

impl UnionStream {
    fn new(children: Vec<BoxedStream>) -> Self {
        Self {
            children,
            active_idx: 0,
        }
    }
}

impl TupleStream for UnionStream {
    fn advance(&mut self) -> Result<Option<Tuple>, RuntimeError> {
        loop {
            if self.active_idx >= self.children.len() {
                return Ok(None);
            }
            if let Some(t) = self.children[self.active_idx].advance()? {
                return Ok(Some(t));
            }
            // Advance to next child.
            self.active_idx += 1;
        }
    }

    fn rewind(&mut self) {
        self.children.iter_mut().for_each(|c| c.rewind());
        self.active_idx = 0;
    }

    fn indexed_len(&self) -> Option<u64> {
        self.children
            .iter()
            .try_fold(0u64, |acc, c| acc.checked_add(c.indexed_len()?))
    }

    fn tuple_at(&self, i: u64) -> Option<Tuple> {
        let mut offset = i;
        for child in &self.children {
            let len = child.indexed_len()?;
            if offset < len {
                return child.tuple_at(offset);
            }
            offset -= len;
        }
        None
    }

    fn holdings(&self, out: &mut Vec<Holding>) {
        for child in &self.children {
            child.holdings(out);
        }
    }
}

// ---- FilterStream ----

/// Keeps the tuples that pass a predicate, evaluated as a traversal
/// evaluates it ([`CompiledPredicate`]), in the empty scope: the
/// compile refuses a predicate that names anything its tuples do not
/// bind.
struct FilterStream {
    inner: BoxedStream,
    predicate: CompiledPredicate,
    scope: NoScope,
    /// The elements whose integers are `i64`, read as signed.
    signed: std::collections::HashSet<String>,
}

impl FilterStream {
    fn new(inner: BoxedStream, predicate: &str, signed: std::collections::HashSet<String>) -> Self {
        Self {
            inner,
            predicate: CompiledPredicate::new(predicate),
            scope: NoScope::new(),
            signed,
        }
    }
}

/// Whether a clause's element is `i64`: a literal list or an integer
/// range with a negative value (`LiteralValue::list_kind`,
/// `Source::int_range_kind`).
fn clause_is_signed(source: &Source) -> bool {
    use crate::iteration::comprehension::source::LiteralKind;
    match source {
        Source::Literal { values } => {
            matches!(LiteralValue::list_kind(values), Ok(Some(LiteralKind::I64)))
        }
        Source::IntRange { .. } => source.int_range_kind() == Some(LiteralKind::I64),
        _ => false,
    }
}

/// Every clause of `c` whose element is `i64` ([`clause_is_signed`]),
/// by name, into `out`.
fn signed_clauses(c: &Comprehension, out: &mut std::collections::HashSet<String>) {
    match c {
        Comprehension::Clause { name, source } => {
            if clause_is_signed(source) {
                out.insert(name.clone());
            }
        }
        Comprehension::Cartesian { children }
        | Comprehension::Zip { children, .. }
        | Comprehension::Union { children } => {
            for child in children {
                signed_clauses(child, out);
            }
        }
        Comprehension::Filter { child, .. } | Comprehension::Order { child, .. } => {
            signed_clauses(child, out)
        }
    }
}

impl TupleStream for FilterStream {
    fn advance(&mut self) -> Result<Option<Tuple>, RuntimeError> {
        while let Some(candidate) = self.inner.advance()? {
            // An element the traversal binds as an `i64` is read as one,
            // so the predicate answers as it does there.
            let bindings: RuntimeTuple = candidate
                .bindings
                .iter()
                .map(|(name, value)| {
                    let value = match value {
                        TupleValue::I64(n) if self.signed.contains(name) => Value::I64(*n),
                        other => tuple_value_to_polydat_value(other),
                    };
                    (name.clone(), value)
                })
                .collect();
            if self.predicate.keeps(&bindings, &self.scope)? {
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    }

    fn rewind(&mut self) {
        self.inner.rewind();
    }

    fn holdings(&self, out: &mut Vec<Holding>) {
        self.inner.holdings(out);
    }
}

// ---- OrderStreamingStream ----

/// `order(c, Lex, truncation)` — pass-through optionally
/// capped at truncation tuples.
struct OrderStreamingStream {
    inner: BoxedStream,
    truncation: Option<u64>,
    emitted: u64,
}

impl OrderStreamingStream {
    fn new(inner: BoxedStream, _kind: OrderStreamingKind, truncation: Option<u64>) -> Self {
        Self {
            inner,
            truncation,
            emitted: 0,
        }
    }
}

impl TupleStream for OrderStreamingStream {
    fn advance(&mut self) -> Result<Option<Tuple>, RuntimeError> {
        if let Some(cap) = self.truncation
            && self.emitted >= cap
        {
            return Ok(None);
        }
        let t = self.inner.advance()?;
        if t.is_some() {
            self.emitted += 1;
        }
        Ok(t)
    }

    fn rewind(&mut self) {
        self.inner.rewind();
        self.emitted = 0;
    }

    fn indexed_len(&self) -> Option<u64> {
        let len = self.inner.indexed_len()?;
        Some(self.truncation.map_or(len, |t| t.min(len)))
    }

    fn tuple_at(&self, i: u64) -> Option<Tuple> {
        if i >= self.indexed_len()? {
            return None;
        }
        self.inner.tuple_at(i)
    }

    fn holdings(&self, out: &mut Vec<Holding>) {
        self.inner.holdings(out);
    }
}

// ---- OrderMaterializeStream ----

/// MATERIALIZATION BARRIER. On first advance the order is evaluated as
/// a traversal evaluates it
/// ([`evaluate_indexed`](crate::iteration::comprehension::runtime::evaluate_indexed)),
/// in the empty scope: the strategy selects positions from the input's
/// evaluated shape and length, and V4 refuses an input shape the
/// strategy does not accept. The order is a subtree of the validated
/// tree the program was compiled from, which is the validation its
/// evaluation rests on.
///
/// Over an addressable input (R2) the stream holds only the selection
/// and computes each selected tuple as it is emitted; over any other
/// input it holds the input's tuples, and over a continuous axis the
/// samples, as the traversal does. Once evaluated, its tuples are
/// addressed through the selection (comprehension_forms.md §3.6), so an
/// enclosing cartesian or cycle zip reads them by position.
struct OrderMaterializeStream {
    order: Comprehension,
    /// The selected tuples addressed by position, or the error the
    /// evaluation ended with, returned on every pull; evaluated on the
    /// first pull or address.
    selected: OnceCell<Result<IndexedTuples, RuntimeError>>,
    pos: u64,
    /// The op's position in the program.
    op_index: usize,
}

impl OrderMaterializeStream {
    fn new(order: Comprehension, op_index: usize) -> Self {
        Self {
            order,
            selected: OnceCell::new(),
            pos: 0,
            op_index,
        }
    }

    fn selected(&self) -> &Result<IndexedTuples, RuntimeError> {
        self.selected
            .get_or_init(|| evaluate_indexed_tree(&self.order, &NoScope::new()))
    }
}

impl TupleStream for OrderMaterializeStream {
    fn advance(&mut self) -> Result<Option<Tuple>, RuntimeError> {
        if let Err(error) = self.selected() {
            return Err(error.clone());
        }
        let tuple = self.tuple_at(self.pos);
        if tuple.is_some() {
            self.pos += 1;
        }
        Ok(tuple)
    }

    fn rewind(&mut self) {
        self.pos = 0;
    }

    fn indexed_len(&self) -> Option<u64> {
        self.selected().as_ref().ok().map(IndexedTuples::len)
    }

    fn tuple_at(&self, i: u64) -> Option<Tuple> {
        let bindings = self.selected().as_ref().ok()?.get(i)?;
        Some(Tuple {
            bindings: bindings
                .iter()
                .map(|(name, value)| (name.clone(), stream_value(value)))
                .collect(),
        })
    }

    fn holdings(&self, out: &mut Vec<Holding>) {
        // An order that has not been evaluated holds nothing, and
        // asking must not evaluate it.
        let Some(Ok(selected)) = self.selected.get() else {
            return;
        };
        let tuples = selected.held();
        if tuples > 0 {
            out.push(Holding {
                op_index: self.op_index,
                kind: HoldingKind::OrderMaterialize,
                tuples,
            });
        }
    }
}

/// A traversal's value as the streams carry it: an integer as a
/// clause dispenses it, `I64` up to `i64::MAX` and `U64` above, and
/// JSON as its text.
fn stream_value(value: &Value) -> TupleValue {
    match value {
        Value::U64(n) => match i64::try_from(*n) {
            Ok(n) => TupleValue::I64(n),
            Err(_) => TupleValue::U64(*n),
        },
        Value::I64(n) => TupleValue::I64(*n),
        Value::F64(f) => TupleValue::F64(*f),
        Value::Bool(b) => TupleValue::Bool(*b),
        Value::Str(s) => TupleValue::Str(s.to_string()),
        Value::Json(j) => TupleValue::Str(j.to_string()),
        other => TupleValue::Str(other.to_display_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::strategy::StrategyName;
    use crate::iteration::comprehension::validate::{Mode, validate};

    /// The program of `ast`, validated first, as every program is.
    fn compile(ast: &Comprehension) -> Program {
        crate::iteration::comprehension::ir::compile(&validate(ast, Mode::Permissive).unwrap())
    }

    fn clause(name: &str, vs: &[i64]) -> Comprehension {
        Comprehension::clause(
            name,
            Source::Literal {
                values: vs.iter().map(|n| LiteralValue::Int(*n)).collect(),
            },
        )
    }

    fn collect(stream: &mut BoxedStream) -> Vec<Tuple> {
        let mut out = Vec::new();
        while let Some(t) = stream.advance().unwrap() {
            out.push(t);
        }
        out
    }

    #[test]
    fn single_clause_dispense() {
        let ast = clause("k", &[1, 2, 3]);
        let prog = compile(&ast);
        let mut stream = interpret(&prog);
        let tuples = collect(&mut stream);
        assert_eq!(tuples.len(), 3);
        assert_eq!(tuples[0].bindings[0].1, TupleValue::I64(1));
        assert_eq!(tuples[2].bindings[0].1, TupleValue::I64(3));
    }

    #[test]
    fn cartesian_2d_lex_order() {
        let ast = Comprehension::cartesian(vec![clause("a", &[1, 2]), clause("b", &[10, 20])]);
        let prog = compile(&ast);
        let mut stream = interpret(&prog);
        let tuples = collect(&mut stream);
        assert_eq!(tuples.len(), 4);
        // Lex: (a=1, b=10), (a=1, b=20), (a=2, b=10), (a=2, b=20)
        assert_eq!(tuples[0].bindings[0].1, TupleValue::I64(1));
        assert_eq!(tuples[0].bindings[1].1, TupleValue::I64(10));
        assert_eq!(tuples[1].bindings[1].1, TupleValue::I64(20));
        assert_eq!(tuples[2].bindings[0].1, TupleValue::I64(2));
    }

    #[test]
    fn zip_strict_3() {
        let ast = Comprehension::zip(
            vec![clause("x", &[1, 2, 3]), clause("y", &[10, 20, 30])],
            ZipMode::Strict,
        );
        let prog = compile(&ast);
        let mut stream = interpret(&prog);
        let tuples = collect(&mut stream);
        assert_eq!(tuples.len(), 3);
        assert_eq!(tuples[0].bindings[0].1, TupleValue::I64(1));
        assert_eq!(tuples[0].bindings[1].1, TupleValue::I64(10));
        assert_eq!(tuples[2].bindings[1].1, TupleValue::I64(30));
    }

    #[test]
    fn zip_truncate_shortest() {
        let ast = Comprehension::zip(
            vec![clause("x", &[1, 2, 3, 4]), clause("y", &[10, 20])],
            ZipMode::Truncate,
        );
        let prog = compile(&ast);
        let mut stream = interpret(&prog);
        let tuples = collect(&mut stream);
        assert_eq!(tuples.len(), 2);
    }

    #[test]
    fn union_drains_in_order() {
        let ast = Comprehension::union(vec![clause("k", &[1, 2]), clause("k", &[10, 20])]);
        let prog = compile(&ast);
        let mut stream = interpret(&prog);
        let tuples = collect(&mut stream);
        assert_eq!(tuples.len(), 4);
        assert_eq!(tuples[0].bindings[0].1, TupleValue::I64(1));
        assert_eq!(tuples[2].bindings[0].1, TupleValue::I64(10));
    }

    #[test]
    fn filter_keeps_only_matching() {
        let cart = Comprehension::cartesian(vec![clause("k", &[1, 2, 3, 4, 5])]);
        let ast = Comprehension::filter(cart, "{k} > 2");
        let prog = compile(&ast);
        let mut stream = interpret(&prog);
        let tuples = collect(&mut stream);
        assert_eq!(tuples.len(), 3);
        for t in &tuples {
            match t.bindings[0].1 {
                TupleValue::I64(n) => assert!(n > 2),
                _ => panic!(),
            }
        }
    }

    #[test]
    fn order_streaming_lex_truncates() {
        let ast = Comprehension::order(clause("k", &[1, 2, 3, 4, 5]), StrategyName::Lex, Some(2));
        let prog = compile(&ast);
        let mut stream = interpret(&prog);
        let tuples = collect(&mut stream);
        assert_eq!(tuples.len(), 2);
        assert_eq!(tuples[0].bindings[0].1, TupleValue::I64(1));
        assert_eq!(tuples[1].bindings[0].1, TupleValue::I64(2));
    }

    #[test]
    fn order_materialize_shuffle_produces_full_set() {
        let ast = Comprehension::order(clause("k", &[1, 2, 3, 4, 5]), StrategyName::Shuffle, None);
        let prog = compile(&ast);
        let mut stream = interpret(&prog);
        let tuples = collect(&mut stream);
        assert_eq!(tuples.len(), 5);
        // All original values must be present (just permuted).
        let mut sorted: Vec<i64> = tuples
            .iter()
            .map(|t| match t.bindings[0].1 {
                TupleValue::I64(n) => n,
                _ => panic!(),
            })
            .collect();
        sorted.sort();
        assert_eq!(sorted, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn dispense_sequence_for_section_11_1() {
        // comprehension_forms.md §11.1: cartesian over (k in 1..=2) × (b in 10..=20 step 10).
        let ast = Comprehension::cartesian(vec![clause("k", &[1, 2]), clause("b", &[10, 20])]);
        let prog = compile(&ast);
        let mut stream = interpret(&prog);
        let tuples = collect(&mut stream);
        // 2 × 2 = 4 tuples in Lex.
        assert_eq!(tuples.len(), 4);
    }

    fn ints(tuples: &[Tuple]) -> Vec<Vec<i64>> {
        tuples
            .iter()
            .map(|t| {
                t.bindings
                    .iter()
                    .map(|(_, v)| match v {
                        TupleValue::I64(n) => *n,
                        other => panic!("expected an int, got {other:?}"),
                    })
                    .collect()
            })
            .collect()
    }

    /// The cycle zip every plan must produce: operand `c` at
    /// `i mod |c|` for every `i` below the longest operand.
    fn cycled(operands: &[&[i64]]) -> Vec<Vec<i64>> {
        let len = operands.iter().map(|o| o.len()).max().unwrap_or(0);
        if operands.iter().any(|o| o.is_empty()) {
            return Vec::new();
        }
        (0..len)
            .map(|i| operands.iter().map(|o| o[i % o.len()]).collect())
            .collect()
    }

    fn kept(name: &str, vs: &[i64]) -> Comprehension {
        // A filter that keeps everything makes the operand
        // unaddressable without changing its tuples.
        Comprehension::filter(clause(name, vs), format!("{{{name}}} > -1000"))
    }

    /// The streamed operand is shorter than an indexed one, so it is
    /// rewound and replayed rather than buffered.
    #[test]
    fn a_short_streamed_operand_is_rewound() {
        let ast = Comprehension::zip(
            vec![kept("a", &[1, 2]), clause("b", &[10, 20, 30, 40, 50])],
            ZipMode::Cycle,
        );
        let tuples = collect(&mut interpret(&compile(&ast)));
        assert_eq!(ints(&tuples), cycled(&[&[1, 2], &[10, 20, 30, 40, 50]]));
    }

    /// Indexed, buffered, and streamed operands in one zip.
    #[test]
    fn every_hold_cycles_to_the_longest_operand() {
        let shapes: [[&[i64]; 3]; 4] = [
            [&[1, 2, 3], &[1, 2, 3, 4, 5], &[7]],
            [&[1, 2, 3, 4, 5, 6, 7], &[1, 2], &[7, 8, 9]],
            [&[1], &[1, 2], &[7, 8, 9, 10, 11]],
            [&[1, 2], &[], &[7, 8, 9]],
        ];
        for [x, y, z] in shapes {
            let ast = Comprehension::zip(
                vec![kept("x", x), kept("y", y), clause("z", z)],
                ZipMode::Cycle,
            );
            let mut stream = interpret(&compile(&ast));
            let first = collect(&mut stream);
            assert_eq!(ints(&first), cycled(&[x, y, z]), "{x:?} {y:?} {z:?}");
            stream.rewind();
            assert_eq!(collect(&mut stream), first, "a rewound zip replays");
        }
    }

    /// An operand empty at open, known from its metadata or found by
    /// its filter, in any position, empties the zip, before and after
    /// a rewind.
    #[test]
    fn an_empty_operand_empties_the_zip() {
        let empties = [
            clause("e", &[]),
            Comprehension::filter(clause("e", &[1, 2]), "{e} > 5"),
            Comprehension::filter(clause("e", &[1, 2]), "false"),
        ];
        for empty in empties {
            for at in 0..3 {
                let mut children = vec![kept("a", &[1, 2, 3, 4]), clause("b", &[7, 8])];
                children.insert(at, empty.clone());
                let ast = Comprehension::zip(children, ZipMode::Cycle);
                let program = compile(&ast);
                let mut stream = interpret(&program);
                assert!(collect(&mut stream).is_empty(), "{ast:?}");
                stream.rewind();
                assert!(collect(&mut stream).is_empty(), "{ast:?}");
                // The empty literal is known empty from its metadata, so
                // the zip holds nothing.
                if matches!(empty, Comprehension::Clause { .. }) {
                    assert!(program.ops().iter().all(|op| !op.is_barrier()), "{ast:?}");
                }
            }
        }
    }

    /// A predicate in parentheses, as chained filters fold to, and a
    /// disjunction binding looser than a conjunction.
    #[test]
    fn predicates_group_as_written() {
        let ks = clause("k", &[1, 2, 3, 4, 5]);
        let folded = Comprehension::filter(Comprehension::filter(ks.clone(), "{k} > 1"), "false");
        let optimized = crate::iteration::comprehension::optimize::optimize(folded);
        assert!(collect(&mut interpret(&compile(&optimized))).is_empty());
        let mixed = Comprehension::filter(ks, "{k} == 1 || {k} > 2 && {k} < 4");
        let tuples = collect(&mut interpret(&compile(&mixed)));
        assert_eq!(ints(&tuples), vec![vec![1], vec![3]]);
    }

    /// Over an addressable input a strategy computes only the tuples
    /// it selects: `halton/5` over a 10^12-tuple product.
    #[test]
    fn an_order_over_an_addressable_product_computes_only_its_selection() {
        let range = |name: &str| {
            Comprehension::clause(
                name,
                Source::IntRange {
                    lo: 0,
                    hi: 1_000_000,
                    step: 1,
                },
            )
        };
        let ast = Comprehension::order(
            Comprehension::cartesian(vec![range("a"), range("b")]),
            StrategyName::Halton,
            Some(5),
        );
        let tuples = collect(&mut interpret(&compile(&ast)));
        assert_eq!(tuples.len(), 5);
    }

    /// A cartesian over addressable children answers any position,
    /// matching what it dispenses.
    #[test]
    fn an_addressable_cartesian_answers_positions() {
        let ast = Comprehension::cartesian(vec![
            clause("a", &[1, 2]),
            Comprehension::union(vec![clause("b", &[10]), clause("b", &[20, 30])]),
        ]);
        let mut stream = interpret(&compile(&ast));
        assert_eq!(stream.indexed_len(), Some(6));
        let at: Vec<Tuple> = (0..6).map(|i| stream.tuple_at(i).unwrap()).collect();
        assert_eq!(collect(&mut stream), at);
    }

    fn held(stream: &BoxedStream) -> Vec<Holding> {
        let mut out = Vec::new();
        stream.holdings(&mut out);
        out
    }

    /// A stream holds nothing until it is pulled, and afterwards what
    /// its op declared: an order its selection, a cycle zip its
    /// buffered operands, a cartesian its cache.
    #[test]
    fn a_stream_reports_what_each_op_holds() {
        let ast = Comprehension::cartesian(vec![
            clause("a", &[1, 2]),
            kept("b", &[1, 2, 3]),
            Comprehension::order(
                clause("c", &[1, 2, 3, 4, 5]),
                StrategyName::Shuffle,
                Some(2),
            ),
            Comprehension::zip(
                vec![kept("d", &[1, 2, 3, 4]), kept("e", &[7, 8])],
                ZipMode::Cycle,
            ),
        ]);
        let program = compile(&ast);
        let position = |wanted: fn(&Op) -> bool| {
            program
                .ops()
                .iter()
                .position(wanted)
                .expect("the op is compiled")
        };
        let mut stream = interpret(&program);
        assert!(held(&stream).is_empty());
        assert_eq!(collect(&mut stream).len(), 2 * 3 * 2 * 4);
        let mut holdings = held(&stream);
        holdings.sort_by_key(|h| h.op_index);
        assert_eq!(
            holdings,
            vec![
                Holding {
                    op_index: position(|op| matches!(op, Op::OrderMaterialize { .. })),
                    kind: HoldingKind::OrderMaterialize,
                    tuples: 2,
                },
                Holding {
                    op_index: position(|op| matches!(op, Op::Zip { .. })),
                    kind: HoldingKind::ZipCycle,
                    tuples: 2,
                },
                // The cache: `b`'s three survivors, `c`'s two selected
                // tuples, and the zip's four.
                Holding {
                    op_index: position(|op| matches!(op, Op::Cartesian { .. })),
                    kind: HoldingKind::CartesianCache,
                    tuples: 3 + 2 + 4,
                },
            ]
        );
        // A replay dispenses from what is held and holds no more.
        stream.rewind();
        assert_eq!(collect(&mut stream).len(), 2 * 3 * 2 * 4);
        let mut again = held(&stream);
        again.sort_by_key(|h| h.op_index);
        assert_eq!(again, holdings);
    }

    /// A cartesian the compiler declared positional, one of whose
    /// operands is an order that fails to evaluate, ends with that
    /// error on every pull and caches nothing on the way to it. An
    /// empty operand before the failing one empties the product, and
    /// the failing one is never an error.
    #[test]
    fn a_positional_cartesian_finds_a_failing_operand_without_caching() {
        let failing = || {
            Comprehension::order(
                Comprehension::zip(
                    vec![clause("x", &[1, 2, 3, 4]), clause("y", &[1, 2])],
                    ZipMode::Strict,
                ),
                StrategyName::Shuffle,
                Some(3),
            )
        };
        let positional = |program: &Program| {
            program.ops().iter().any(|op| {
                matches!(
                    op,
                    Op::Cartesian {
                        hold: CartesianHold::Positional,
                        ..
                    }
                )
            })
        };
        let ast = Comprehension::cartesian(vec![
            clause("a", &[1, 2]),
            clause("b", &[1, 2, 3]),
            failing(),
        ]);
        let program = compile(&ast);
        assert!(positional(&program), "{:?}", program.ops());
        let mut stream = interpret(&program);
        assert_eq!(stream.indexed_len(), None);
        for _ in 0..2 {
            assert!(matches!(
                stream.advance(),
                Err(RuntimeError::ZipLengthMismatch { .. })
            ));
            assert!(held(&stream).is_empty());
        }
        stream.rewind();
        assert!(matches!(
            stream.advance(),
            Err(RuntimeError::ZipLengthMismatch { .. })
        ));

        let emptied = Comprehension::cartesian(vec![clause("a", &[]), failing()]);
        let program = compile(&emptied);
        assert!(positional(&program), "{:?}", program.ops());
        let mut stream = interpret(&program);
        for _ in 0..2 {
            assert!(matches!(stream.advance(), Ok(None)));
        }
        stream.rewind();
        assert!(matches!(stream.advance(), Ok(None)));
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The activation runtime for `for` traversals (for_traversal.md §3.4,
//! §3.6, §5).
//!
//! A [`TraversalStream`] dispenses one [`Activation`] per tuple of a
//! compiled traversal. An activation is a fresh state over the body's
//! program, compiled once at parent compile time, with the tuple's
//! elements and the parent's cascaded wires bound and every `over`
//! cursor narrowed. Activation never compiles: the cost of the second
//! activation is the cost of the first minus nothing, because the first
//! did not compile either.
//!
//! Cycles follow the rule in §3.4: a body with a cursor iterates its
//! narrowest cursor extent, one cycle per ordinal, with the cursor's
//! ordinal written before each pull; a body without a cursor has one
//! cycle per activation.

use std::sync::Arc;

use crate::ast::Value;
use crate::dsl::traversal::Traversal;
use crate::iteration::comprehension::runtime::{IndexedTuples, evaluate_indexed_per_cycle};
use crate::iteration::cursor_partition::{cursor_over_partitions_on, cursor_range_on};
use crate::kernel::Kernel;
use crate::kernel::interp::Layered;

use super::{PolydatKernel, PolydatProgram};

/// The interval of ordinals an activation's cursor iterates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CursorSlice {
    /// The cursor's name.
    pub cursor: String,
    /// The first ordinal of the slice.
    pub start: u64,
    /// One past the last ordinal.
    pub end: u64,
}

impl CursorSlice {
    /// Ordinals in the slice.
    pub fn len(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// Whether the slice has no ordinal.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Why a traversal dispensed no activation
/// ([`TraversalStream::advance`], [`TraversalStream::activation`],
/// [`TraversalStream::activation_on`]).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum ActivationError {
    /// No tuple is at the index asked for.
    OutOfRange {
        /// The index asked for.
        index: usize,
        /// How many tuples the traversal has.
        len: u64,
    },
    /// The body's program could not be built on the engine asked for,
    /// or a const of the activation failed when it was initialized.
    Kernel(crate::KernelError),
    /// A tuple element or a cascaded wire the body declares refused the
    /// value bound to it, or a cursor's slot refused its partition.
    Write(crate::kernel::WriteError),
    /// A cursor's `over` value did not resolve to one partition: the
    /// count it resolved to, zero or more than one, and the evaluator's
    /// message when it could not be evaluated at all.
    Cursor {
        /// The cursor.
        cursor: String,
        /// Why it was not narrowed.
        reason: String,
    },
}

impl std::fmt::Display for ActivationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ActivationError::OutOfRange { index, len } => write!(
                f,
                "activation index {index} is out of range; traversal has {len} tuples"
            ),
            ActivationError::Kernel(e) => write!(f, "{e}"),
            ActivationError::Write(e) => write!(f, "{e}"),
            ActivationError::Cursor { cursor, reason } => write!(f, "cursor '{cursor}': {reason}"),
        }
    }
}

impl std::error::Error for ActivationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ActivationError::Kernel(e) => Some(e),
            ActivationError::Write(e) => Some(e),
            ActivationError::OutOfRange { .. } | ActivationError::Cursor { .. } => None,
        }
    }
}

impl From<ActivationError> for String {
    fn from(e: ActivationError) -> Self {
        e.to_string()
    }
}

/// One child scope of a traversal: the tuple it was activated for, a
/// fresh kernel over the body's program, and its cursor slice if the
/// body declares a cursor.
///
/// The kernel is on the stream's engine — the engine of the kernel
/// that opened the traversal — and is driven through the [`Kernel`]
/// trait. [`TraversalStream::activation_on`] names another engine for
/// a caller that wants one (for_traversal.md §5.2). The kernel type is
/// `Box<dyn Kernel>`, what every stream dispenses; an activation over
/// the interpreter's concrete kernel is built by a caller that holds
/// one.
#[non_exhaustive]
pub struct Activation<K = Box<dyn Kernel>> {
    /// Position of this activation's tuple in the traversal's dispense
    /// order: what [`TraversalStream::activation`] takes.
    pub index: usize,
    /// The tuple this activation was made for: each iteration
    /// variable's binding, in element order.
    pub bindings: Vec<(String, Value)>,
    /// A fresh kernel over the body's shared program.
    pub kernel: K,
    /// The narrowest cursor slice, when the body declares a cursor.
    pub cursor: Option<CursorSlice>,
}

impl std::fmt::Debug for Activation<PolydatKernel> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Activation")
            .field("index", &self.index)
            .field("bindings", &self.bindings)
            .field("cursor", &self.cursor)
            .field("program_nodes", &self.kernel.program().node_count())
            .finish()
    }
}

impl std::fmt::Debug for Activation<Box<dyn Kernel>> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Activation")
            .field("index", &self.index)
            .field("bindings", &self.bindings)
            .field("cursor", &self.cursor)
            .field("engine", &self.kernel.engine())
            .finish()
    }
}

impl<K> Activation<K> {
    /// Cycles this activation runs under §3.4: the cursor slice length,
    /// or one when the body has no cursor.
    pub fn cycle_count(&self) -> u64 {
        match &self.cursor {
            Some(slice) => slice.len(),
            None => 1,
        }
    }

    /// The value one iteration variable is bound to in this
    /// activation's tuple.
    pub fn binding(&self, name: &str) -> Option<&Value> {
        self.bindings
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v)
    }
}

/// Write the absolute ordinal of cycle `i` of `slice` into the cursor's
/// `<cursor>__ordinal` slot, through the typed write, on any engine. A
/// body without the projection has no slot to write.
///
/// # Panics
///
/// When the program declares the slot with a type a `u64` ordinal is not
/// a stored form of: the compiler declares it `u64`, so only a program
/// that declared an extern of that name itself can refuse it, and a raw
/// write would have stored the ordinal under the wrong type.
fn put_cursor_ordinal(kernel: &mut dyn Kernel, slice: &CursorSlice, i: u64) {
    let ordinal = slice.start.saturating_add(i);
    let slot = format!("{}__ordinal", slice.cursor);
    match kernel.set_input(&slot, Value::U64(ordinal)) {
        Ok(()) | Err(crate::kernel::WriteError::UnknownWire { .. }) => {}
        Err(e) => panic!(
            "cursor '{}': its ordinal slot refuses the ordinal: {e}",
            slice.cursor
        ),
    }
}

impl Activation<Box<dyn Kernel>> {
    /// Position the kernel at cycle `i` and return it ready to pull, as
    /// the interpreter activation's `cycle` does.
    ///
    /// # Panics
    ///
    /// As [`Activation::cycle`].
    pub fn cycle(&mut self, i: u64) -> &mut dyn Kernel {
        self.kernel.put_coordinates(&[i]);
        if let Some(slice) = &self.cursor {
            put_cursor_ordinal(self.kernel.as_mut(), slice, i);
        }
        self.kernel.as_mut()
    }

    /// Run `f` once per cycle, in order.
    pub fn for_each_cycle(&mut self, mut f: impl FnMut(u64, &mut dyn Kernel)) {
        for i in 0..self.cycle_count() {
            let kernel = self.cycle(i);
            f(i, kernel);
        }
    }
}

impl Activation<PolydatKernel> {
    /// Position the kernel at cycle `i` and return it ready to pull.
    /// The body's `cycle` coordinate is the local index; the cursor's
    /// ordinal slot receives the absolute ordinal, through the typed
    /// write, as on every engine.
    ///
    /// # Panics
    ///
    /// When the body declares the cursor's `__ordinal` slot itself with
    /// a type a `u64` is not a stored form of.
    pub fn cycle(&mut self, i: u64) -> &mut PolydatKernel {
        self.kernel.put_coordinates(&[i]);
        if let Some(slice) = &self.cursor {
            put_cursor_ordinal(&mut self.kernel, slice, i);
        }
        &mut self.kernel
    }

    /// Run `f` once per cycle, in order.
    pub fn for_each_cycle(&mut self, mut f: impl FnMut(u64, &mut PolydatKernel)) {
        for i in 0..self.cycle_count() {
            let kernel = self.cycle(i);
            f(i, kernel);
        }
    }
}

/// Dispenses activations for one traversal of a kernel.
///
/// The stream holds the comprehension's tuples addressed by position
/// ([`IndexedTuples`]): opening evaluated every source, and each
/// activation computes its own tuple, so `len`, `seek`, and
/// `activation(index)` cost the same at any index, and an order's
/// selection over a large product holds only the selected positions.
pub struct TraversalStream {
    traversal: Traversal,
    tuples: IndexedTuples,
    cascade: Vec<(String, Value)>,
    next: usize,
    /// The engine of the kernel that opened this traversal. Its
    /// activations run there: a body belongs to the kernel that opened
    /// it, and runs where that kernel runs.
    engine: crate::Engine,
}

impl TraversalStream {
    /// Number of activations the traversal dispenses.
    pub fn len(&self) -> usize {
        usize::try_from(self.tuples.len()).unwrap_or(usize::MAX)
    }

    /// Whether the traversal dispenses no activation.
    pub fn is_empty(&self) -> bool {
        self.tuples.is_empty()
    }

    /// The traversal this stream dispenses.
    pub fn traversal(&self) -> &Traversal {
        &self.traversal
    }

    /// Move the dispense position. Every strategy is a decidable
    /// permutation, so seeking costs nothing beyond the index.
    pub fn seek(&mut self, index: usize) {
        self.next = index.min(self.len());
    }

    /// Current dispense position.
    pub fn position(&self) -> usize {
        self.next
    }

    /// The engine this stream's activations run on: the engine of the
    /// kernel that opened the traversal.
    pub fn engine(&self) -> crate::Engine {
        self.engine
    }

    /// The body's program on this stream's engine — the one every
    /// activation is a kernel over, compiled once and shared, which is
    /// what makes activation cost no compile.
    pub fn body_program(
        &self,
    ) -> Result<std::sync::Arc<dyn crate::kernel::KernelProgram>, crate::KernelError> {
        self.traversal.program_on(self.engine)
    }

    /// The next activation, or `None` when exhausted.
    pub fn advance(&mut self) -> Result<Option<Activation<Box<dyn Kernel>>>, ActivationError> {
        if self.next >= self.len() {
            return Ok(None);
        }
        let i = self.next;
        self.next += 1;
        self.activation(i).map(Some)
    }

    /// Build the activation at `index` without moving the dispense
    /// position. Fibers partition a traversal by calling this over
    /// disjoint index ranges.
    ///
    /// The kernel is on the stream's engine — the one the kernel that
    /// opened the traversal runs on.
    pub fn activation(&self, index: usize) -> Result<Activation<Box<dyn Kernel>>, ActivationError> {
        self.activation_on(index, self.engine)
    }

    /// [`Self::activation`] on `engine` (engines.md §3.6): a fresh
    /// kernel over the body's program for that engine, compiled once
    /// per engine and shared by every activation after, driven through
    /// the [`Kernel`] trait with the same elements, cascade, and cursor
    /// narrowing. An engine that cannot run the body says so by name.
    pub fn activation_on(
        &self,
        index: usize,
        engine: crate::Engine,
    ) -> Result<Activation<Box<dyn Kernel>>, ActivationError> {
        let tuple = self
            .tuples
            .get(index as u64)
            .ok_or_else(|| ActivationError::OutOfRange {
                index,
                len: self.tuples.len(),
            })?;
        let program = self
            .traversal
            .program_on(engine)
            .map_err(ActivationError::Kernel)?;
        let mut kernel = program.create_uninitialized();
        bind_by_name_on(kernel.as_mut(), &tuple)?;
        bind_by_name_on(kernel.as_mut(), &self.cascade)?;
        let cursor = narrow_cursors_on(kernel.as_mut())?;
        // The activation's consts are evaluated once its tuple, cascade,
        // and cursor slice are bound.
        kernel.init().map_err(ActivationError::Kernel)?;
        Ok(Activation {
            index,
            bindings: tuple,
            kernel,
            cursor,
        })
    }
}

/// Bind the inputs the body declares among `values`, through the trait.
fn bind_by_name_on(
    kernel: &mut dyn Kernel,
    values: &[(String, Value)],
) -> Result<(), ActivationError> {
    let declared: std::collections::HashSet<String> = kernel.input_names().into_iter().collect();
    for (name, value) in values {
        if declared.contains(name) {
            kernel
                .set_input(name, value.clone())
                .map_err(ActivationError::Write)?;
        }
    }
    Ok(())
}

/// Resolve every `over` clause in the body and narrow its cursor.
/// Returns the narrowest slice, or the full range of the first cursor
/// when none has an `over` clause. A slice is the cursor's ordinals:
/// a partition's positions in the extent after the range's start
/// ([`cursor_range_on`]), so `range(500, 504)` walks 500 to 503. One
/// routine for every engine, through the trait.
fn narrow_cursors_on(kernel: &mut dyn Kernel) -> Result<Option<CursorSlice>, ActivationError> {
    let schemas: Vec<crate::iteration::source::SourceSchema> = kernel.cursor_schemas().to_vec();
    let mut narrowest: Option<CursorSlice> = None;
    for schema in &schemas {
        let range = cursor_range_on(kernel, schema);
        let slice = if schema.partition_output.is_some() {
            let refused = |reason: String| ActivationError::Cursor {
                cursor: schema.name.clone(),
                reason,
            };
            let parts = cursor_over_partitions_on(kernel, schema).map_err(refused)?;
            let partition = match parts.len() {
                1 => parts[0],
                0 => {
                    return Err(refused(
                        "its `over` value resolved to no partitions".to_string(),
                    ));
                }
                n => {
                    return Err(refused(format!(
                        "its `over` value resolved to {n} partitions; inside a traversal, bind \
                         the list with an enclosing `for p in ...` and declare the cursor `over p`"
                    )));
                }
            };
            kernel
                .set_cursor(&schema.name, &partition)
                .map_err(ActivationError::Write)?;
            CursorSlice {
                cursor: schema.name.clone(),
                start: range.start.saturating_add(partition.start_ord),
                end: range.start.saturating_add(partition.end_ord),
            }
        } else {
            CursorSlice {
                cursor: schema.name.clone(),
                start: range.start,
                end: range.end,
            }
        };
        narrowest = Some(match narrowest {
            Some(prev) if prev.len() <= slice.len() => prev,
            _ => slice,
        });
    }
    Ok(narrowest)
}

impl PolydatKernel {
    /// A fresh kernel over a shared, already compiled program: the host
    /// side of one program, many states.
    pub fn over(program: Arc<PolydatProgram>) -> Self {
        PolydatKernel::from_program(program)
    }

    /// Open the traversal at `index` among this program's top-level
    /// `for` statements, evaluated against this kernel's current values:
    /// the interpreter's [`Kernel::traverse`].
    ///
    /// Comprehension sources that reference this kernel's wires see the
    /// values currently set on it. Cascade externs are snapshotted from
    /// this kernel now and bound into every activation.
    pub(crate) fn open_traversal_at(
        &mut self,
        index: usize,
    ) -> Result<TraversalStream, crate::kernel::TraverseError> {
        let program = self.program().clone();
        let traversal = program.traversals().get(index).cloned().ok_or(
            crate::kernel::TraverseError::NoTraversal {
                index,
                declared: program.traversals().len(),
            },
        )?;
        open_traversal(self, traversal)
    }
}

/// A captured wire's value as a source or a predicate reads it
/// ([`DeclaredValue::into_untyped`]): an `f32` or `f16`, carried as its
/// bit pattern in `Value::U64`, is the `f64` holding the number, so
/// `{w} > 1` compares and `where {w}` reads the truth of the number, not
/// of its bits. Every other value is itself.
fn number_held(value: Value, ty: crate::ast::PortType) -> Value {
    crate::derive_support::DeclaredValue::new(value, ty).into_untyped()
}

/// The composed names a comprehension's sources and predicates read,
/// each as the literal text around its placeholders: `{limit_{k}}` is
/// `["limit_", ""]`, and `{t_{a}_{b}_vals}` is `["t_", "_", "_vals"]`.
fn composed_patterns(c: &crate::iteration::comprehension::Comprehension) -> Vec<Vec<String>> {
    use crate::iteration::comprehension::Comprehension;
    use crate::iteration::comprehension::source::Source;
    fn of_text(text: &str, out: &mut Vec<Vec<String>>) {
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] != b'{' {
                i += 1;
                continue;
            }
            // The placeholder that opens here, and the literal text
            // between the placeholders directly inside it.
            let (mut depth, mut j) = (0usize, i);
            let mut parts = vec![String::new()];
            while j < bytes.len() {
                match bytes[j] {
                    b'{' => {
                        depth += 1;
                        if depth == 2 {
                            parts.push(String::new());
                        }
                    }
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    c if depth == 1 => parts.last_mut().expect("a part").push(c as char),
                    _ => {}
                }
                j += 1;
            }
            if parts.len() > 1 {
                out.push(parts);
            }
            i = j + 1;
        }
    }
    fn walk(c: &Comprehension, out: &mut Vec<Vec<String>>) {
        match c {
            Comprehension::Clause { source, .. } => match source {
                Source::WorkloadParamList { name, .. } => of_text(&format!("{{{name}}}"), out),
                Source::Generator { expr, .. } => of_text(expr, out),
                _ => {}
            },
            Comprehension::Cartesian { children }
            | Comprehension::Zip { children, .. }
            | Comprehension::Union { children } => children.iter().for_each(|c| walk(c, out)),
            Comprehension::Filter { child, predicate } => {
                of_text(predicate, out);
                walk(child, out);
            }
            Comprehension::Order { child, .. } => walk(child, out),
        }
    }
    let mut out = Vec::new();
    walk(c, &mut out);
    out
}

/// Whether the composed name `parts` can spell `name`: the parts in
/// order, with something between each two.
fn spells(parts: &[String], name: &str) -> bool {
    let (Some(first), Some(last)) = (parts.first(), parts.last()) else {
        return false;
    };
    if !name.starts_with(first.as_str()) || name.len() < first.len() + last.len() {
        return false;
    }
    let mut rest = &name[first.len()..];
    for part in &parts[1..parts.len() - 1] {
        match rest.find(part.as_str()) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last.as_str())
}

/// Whether `name` is an input of `parent` that holds no value. Its
/// output, the copy that exposes the input, reads `None` on every
/// engine but pure native, which refuses a pull of an output that
/// depends on an unset extern (engines.md §3.3). Opening a traversal
/// reads such a wire as the `None` it is, without pulling it, so a
/// source that is an unset extern yields no tuple on every engine, by
/// the None rule (none_semantics.md), rather than failing on one.
///
/// A `const` that captures a value at initialization is the exception:
/// its input of the same name is the fallback a binder copies from an
/// enclosing scope (`ConstInit`), unset in a root, and its output is
/// the value the const took, which is what the traversal reads.
fn unset_input(parent: &dyn Kernel, name: &str) -> bool {
    matches!(parent.input_value(name), Some(Value::None))
        && !parent.output_modifier(name).is_some_and(|m| m.is_const())
}

/// Open `traversal` against `parent`'s current values, on any engine
/// (engines.md §3.6): the cascaded wires and the wires the
/// sources reference are snapshotted through
/// the [`Kernel`] trait, and the comprehension is evaluated in the
/// body's scope, the body's program with those wires bound, where a
/// source or predicate resolves every name it can reference and a
/// tuple's own elements are layered in front as it is built. Nothing
/// here needs the opening kernel beyond the snapshot.
pub fn open_traversal(
    parent: &mut dyn Kernel,
    traversal: Traversal,
) -> Result<TraversalStream, crate::kernel::TraverseError> {
    let mut cascade = Vec::with_capacity(traversal.cascade.len());
    for (name, _) in &traversal.cascade {
        let value = if unset_input(parent, name) {
            Value::None
        } else if parent.output_type(name).is_some() {
            parent.pull(name)
        } else {
            parent.input_value(name).unwrap_or(Value::None)
        };
        cascade.push((name.clone(), value));
    }
    // What the comprehension's sources resolve against: the cascaded
    // wires, over the body program's ledger, which is what a source
    // that has to compile is charged to. Opening allocates no state
    // over the body's program, because a source reads the cascade and
    // the enclosing scope's wires and never the body's own constants.
    let base = crate::kernel::interp::NoScope::charged_to(traversal.program.ledger().clone());
    // A layer's values are read as they are, so a cascaded `f32` or
    // `f16` is read through the number it holds; the stream keeps the
    // wire's own form, which the body's input of the same type takes.
    let widened: Vec<(String, Value)>;
    let cascade_read: &[(String, Value)] = if traversal
        .cascade
        .iter()
        .any(|(_, ty)| matches!(ty, crate::ast::PortType::F32 | crate::ast::PortType::F16))
    {
        widened = cascade
            .iter()
            .zip(&traversal.cascade)
            .map(|((name, value), (_, ty))| (name.clone(), number_held(value.clone(), *ty)))
            .collect();
        &widened
    } else {
        &cascade
    };
    let cascaded = Layered::new(cascade_read, &base);
    // The names the sources and predicates read and the comprehension
    // does not bind are captured from the parent here, whatever their
    // provenance (a coordinate input as much as an extern) and even
    // where the body declares the same name, as every body declares
    // `cycle`: a source or predicate belongs to the enclosing scope, and
    // a traversal reads that frame once, when it opens
    // (for_traversal.md §3.1). A name the parent has no wire for is one
    // nothing binds, which the compile refused (comprehension_forms.md
    // §5 V3); a traversal built some other way does not capture it, and
    // it reads None.
    let mut captured: Vec<(String, Value)> = Vec::new();
    let mut outer: Vec<String> =
        crate::iteration::comprehension::validate::outer_reads(&traversal.comprehension)
            .into_iter()
            .filter(|r| !r.bare)
            .map(|r| r.name)
            .collect();
    // A composed name (`{limit_{k}}`) reads a wire whose name is known
    // only once its leaves are bound, so every wire of the parent that
    // the composition can spell is captured with the rest.
    let patterns = composed_patterns(&traversal.comprehension);
    if !patterns.is_empty() {
        outer.extend(
            parent
                .output_names()
                .into_iter()
                .chain(parent.input_names())
                .filter(|name| patterns.iter().any(|p| spells(p, name))),
        );
    }
    outer.sort();
    outer.dedup();
    for name in outer {
        // A record member's wire (`b__lo`) is the parent's output or
        // input of the member's dotted name (`b.lo`), the name a scope
        // reports a record's member by (type_system.md §8.5); it is
        // captured under the name the comprehension reads.
        let has = |n: &str| parent.output_type(n).is_some() || parent.input_value(n).is_some();
        let wire = if !has(&name) && name.contains("__") && !name.starts_with("__") {
            let dotted = name.replace("__", ".");
            if has(&dotted) { dotted } else { name.clone() }
        } else {
            name.clone()
        };
        let value = if unset_input(parent, &wire) {
            Value::None
        } else if let Some(ty) = parent.output_type(&wire) {
            number_held(parent.pull(&wire), ty)
        } else if let Some(value) = parent.input_value(&wire) {
            match parent.input_port_type(&wire) {
                Some(ty) => number_held(value, ty),
                None => value,
            }
        } else {
            continue;
        };
        captured.push((name, value));
    }
    let scope = Layered::new(&captured, &cascaded);
    let tuples =
        evaluate_indexed_per_cycle(&traversal.comprehension, &scope, &traversal.predicates)
            .map_err(|error| crate::kernel::TraverseError::Comprehension {
                source: traversal.source_text.clone(),
                line: traversal.span.line,
                col: traversal.span.col,
                error,
            })?;
    Ok(TraversalStream {
        traversal,
        tuples,
        cascade,
        next: 0,
        engine: parent.engine(),
    })
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The kernel API: one surface for every engine.
//!
//! A host holds a kernel as `Box<dyn Kernel>` whatever engine built
//! it, and drives it through [`Kernel`]: the coordinate and extern
//! writes that invalidate their dependents, `pull` for one output and `eval` for
//! every one, the names and types of its inputs and outputs, the
//! traversals its program declares, its cells, and `into_program`, the
//! program shared across threads that [`KernelProgram::create_kernel`]
//! makes a kernel of per thread. Every engine that accepts a program
//! computes what the interpreter computes, and every call means the
//! same thing on every engine: the one write rule at `set_input`, one
//! `invalidate_all`, outputs in declaration order, and a created kernel
//! starting from the program's defaults.
//!
//! [`PolydatKernel`] is the interpreter's kernel as a concrete type:
//! a program (immutable, shared through `Arc<PolydatProgram>`) and
//! one evaluation state. It implements [`Kernel`] and keeps three
//! traits of its own, for the interpreter alone:
//!
//! - [`Dataflow`], the raw read of an input wire by index or name.
//! - [`Metadata`], structural queries the program answers directly.
//! - [`Construction`], the subcontext protocol: a root from source
//!   matter, a subscope built against this kernel with new matter.
//!
//! The construction-time hooks the compile path and the program
//! sharing use (attaching traversals, resolving cursor extents,
//! nesting) live on a sealed supertrait a host neither sees nor
//! implements.
//!
//! [`PolydatKernel`]: super::PolydatKernel

use crate::ast::{PortType, Value};
use crate::kernel::{SharedCell, SharedCellEntry};

/// Error returned by [`Kernel::set_input`] and [`Kernel::set_input_at`]
/// when the typed-write contract at the composition-substrate boundary
/// cannot be satisfied.
///
/// Per composition_substrate.md axiom S4, "T1 + T2 ensure
/// writes are type-checked at the boundary" — the typed-write
/// API rejects a write whose value is not a stored form of the
/// declared slot port type, or is one and does not fit the type's
/// range. This error names the rejection reason.
#[derive(Debug, Clone, PartialEq)]
pub enum WriteError {
    /// The wire key did not resolve to a known input slot.
    /// Carries the name that was looked up; for indexed writes
    /// the index is reported instead.
    UnknownWire {
        /// The name or index looked up.
        key: String,
        /// The kernel's input slots, as
        /// [`Kernel::input_names`] reports them and in the same order,
        /// coordinates included. Empty only where the writer does not
        /// have the list.
        ///
        /// Coordinates are in it although writing one by name is
        /// [`Self::CoordinateSlot`] rather than a success: a caller who
        /// mistyped a coordinate meant a name this kernel has, and is
        /// not helped by a list that leaves it out. The exact match is
        /// what the other variant is for. Every engine answers alike,
        /// and a host can check the list against `input_names`.
        known: Vec<String>,
    },

    /// The value is not a stored form of the slot's declared port type
    /// ([`Value::satisfies_slot`]). A write is never converted, so the
    /// value is refused; both the expected and the provided port types
    /// are reported.
    TypeMismatch {
        /// The slot written.
        slot: String,
        /// Its declared type.
        expected: PortType,
        /// The value's type.
        got: PortType,
    },

    /// The value is a stored form of the slot's declared type and does
    /// not fit it: a `u64` or `i64` carrier outside the range of a
    /// narrower integer type, or a `u64` that is not a bit pattern of
    /// an `f32` or `f16` (type_system.md §4). A narrow slot never holds
    /// such a value, so every reader of the slot reads the same number
    /// on every engine.
    OutOfRange {
        /// The slot written.
        slot: String,
        /// Its declared type.
        expected: PortType,
        /// The value refused, as the number the slot's type reads in
        /// the carrier: the `i64` for a signed type, with `u64` storage
        /// read by its bits, and the `u64` for an unsigned type and for
        /// a narrow float's bit pattern.
        ///
        /// It is the number and not the `Value`, so that this error,
        /// which every write returns a `Result` of, holds nothing to
        /// drop but its strings.
        value: i128,
    },

    /// The slot is a coordinate, which is put with
    /// [`Kernel::set_inputs`], or alone with [`Kernel::put`] (a `u64`)
    /// or [`Kernel::put_register`] (a register word), not written as
    /// an extern.
    CoordinateSlot {
        /// The coordinate named.
        slot: String,
    },

    /// The slot is a register-word coordinate, which takes a 128-bit
    /// word: it is resolved with [`Kernel::register_coordinate`] and
    /// put with [`Kernel::put_register`], not as a `u64` coordinate.
    RegisterCoordinate {
        /// The coordinate named.
        slot: String,
        /// The register type it was declared with.
        declared: PortType,
    },

    /// The slot is a `u64` coordinate: it is resolved with
    /// [`Kernel::coordinate`] and put with [`Kernel::put`], not as a
    /// register word.
    U64Coordinate {
        /// The coordinate named.
        slot: String,
    },

    /// The slot is an extern, which takes a typed value and is set
    /// with [`Kernel::set_input`] or [`Kernel::set`], not put as a
    /// coordinate.
    ExternSlot {
        /// The extern named.
        slot: String,
    },

    /// The slot holds a `const` binding's value, which only
    /// [`Kernel::init`] writes. A const is fixed for the life of the
    /// kernel; to change it, write the inputs it reads and initialize.
    ConstSlot {
        /// The const's slot.
        slot: String,
    },

    /// A value a binder copied from the parent scope does not satisfy
    /// the type the child declares for the input of the same name. The
    /// parent's output and the child's input share the name.
    FromParent {
        /// The child's input, and the parent's output it was copied from.
        slot: String,
        /// The type the child declares.
        expected: PortType,
        /// The type of the parent's value.
        got: PortType,
    },

    /// The slot is bound to a parent's broadcast cell, or the cell
    /// written is one ([`CellRole::Broadcast`]): it carries the value of
    /// the parent's computed output, and only the parent's pulls write it
    /// (wire_materialization.md §3).
    ///
    /// [`CellRole::Broadcast`]: crate::kernel::CellRole::Broadcast
    ReadOnly {
        /// The slot written, or the binding the cell was published for.
        slot: String,
    },
}

impl WriteError {
    /// The one rule of a typed write, on every engine: `value` is
    /// written to the input `slot`, declared `declared`, only when it
    /// is one of the type's stored forms ([`Value::satisfies_slot`]) and
    /// fits the type ([`Value::out_of_range`]). `None` clears any slot,
    /// and a `dyn` slot takes any value.
    ///
    /// A value of another type is [`Self::TypeMismatch`], and a carrier
    /// outside a narrow type's range is [`Self::OutOfRange`]. Neither is
    /// converted, wrapped, or truncated.
    ///
    /// A value under the declared type's own variant is taken on that
    /// one comparison, as before there was a range to hold: only a
    /// bit-stuffed form is compared with the type's range
    /// (`Value::fits_slot`). The error is built apart.
    #[inline]
    pub(crate) fn check(slot: &str, declared: PortType, value: &Value) -> Result<(), WriteError> {
        if value.fits_slot(declared) {
            Ok(())
        } else {
            Err(Self::refusal(slot, declared, value))
        }
    }

    /// [`Self::check`], and the value as the slot holds it: the one rule
    /// every door that writes an input applies (a host's write, a
    /// cursor's, a binder's copy, a write-through commit, an input's
    /// default at assembly), on every engine.
    ///
    /// A value the slot takes is returned under the declared type's
    /// carrier ([`Value::stored_as`](crate::ast::Value::stored_as)):
    /// `u64` storage written to a signed slot is held as the `i64` with
    /// the same bits, and a register word under the slot's lane view. So
    /// what a slot holds is one shape per type, and a reader that takes
    /// any type reads the value a typed one reads, on every engine. A
    /// value under the type's own variant is taken on one comparison, as
    /// by [`Self::check`].
    #[inline]
    pub(crate) fn admit(slot: &str, declared: PortType, value: Value) -> Result<Value, WriteError> {
        value
            .stored_as(declared)
            .map_err(|value| Self::refusal(slot, declared, &value))
    }

    /// The error of [`Self::check`] for a value it refuses.
    #[cold]
    #[inline(never)]
    fn refusal(slot: &str, declared: PortType, value: &Value) -> WriteError {
        if value.satisfies_slot(declared) {
            WriteError::OutOfRange {
                slot: slot.to_string(),
                expected: declared,
                value: value.carried_number(declared),
            }
        } else {
            WriteError::TypeMismatch {
                slot: slot.to_string(),
                expected: declared,
                got: value.port_type(),
            }
        }
    }

    /// The same rule for a cell a binder attaches to the input `slot`,
    /// declared `declared`, where the cell has the type `holds`
    /// ([`SharedCellInner::port_type`](crate::kernel::SharedCellInner::port_type)):
    /// the parent's `shared` binding's or computed output's.
    ///
    /// A cell's values arrive at each of the parent's writes, long after
    /// the bind and with nothing to refuse them, so the bind decides by
    /// type, for every type: an input takes a cell only when every
    /// value of the cell's type is a stored form of the input's type
    /// that fits it and reads there as the number it is
    /// (type_system.md §4). That is:
    ///
    /// - a cell of the input's own type;
    /// - any cell, for a `dyn` input, whose converter checks each value;
    /// - for an unsigned integer input, a cell of an unsigned integer
    ///   type no wider than it;
    /// - for a signed integer input, a cell of a signed integer type no
    ///   wider than it, or of an unsigned one strictly narrower, whose
    ///   `u64` storage the input reads by its bits;
    /// - for a register-word input under any lane view, a cell of a
    ///   register word under any other, the same sixteen bytes.
    ///
    /// Every other cell is [`Self::FromParent`], naming both types: a
    /// wider integer, a `u64` cell on an `i64` input, a float of another
    /// width, a `dyn` cell on a typed input, or a cell of another kind.
    ///
    /// A slot bound to a cell writes by the cell's type, so a write
    /// through an input wider than its cell is held to the cell.
    pub(crate) fn check_cell(
        slot: &str,
        declared: PortType,
        holds: PortType,
    ) -> Result<(), WriteError> {
        use PortType as P;
        // The bits of an unsigned type and of a signed one.
        let unsigned = |t: P| match t {
            P::U8 => Some(8u32),
            P::U16 => Some(16),
            P::U32 => Some(32),
            P::U64 => Some(64),
            _ => None,
        };
        let signed = |t: P| match t {
            P::I8 => Some(8u32),
            P::I16 => Some(16),
            P::I32 => Some(32),
            P::I64 => Some(64),
            _ => None,
        };
        let register = |t: P| {
            matches!(
                t,
                P::Reg128
                    | P::RegI8x16
                    | P::RegI16x8
                    | P::RegI32x4
                    | P::RegI64x2
                    | P::RegF16x8
                    | P::RegF32x4
                    | P::RegF64x2
            )
        };
        let admitted = holds == declared
            || match declared {
                P::Dyn => true,
                P::U8 | P::U16 | P::U32 | P::U64 => {
                    unsigned(holds).is_some_and(|b| Some(b) <= unsigned(declared))
                }
                // A signed slot reads `u64` storage by its bits, so an
                // unsigned type keeps its numbers where it is strictly
                // narrower.
                P::I8 | P::I16 | P::I32 | P::I64 => {
                    signed(holds).is_some_and(|b| Some(b) <= signed(declared))
                        || unsigned(holds).is_some_and(|b| Some(b) < signed(declared))
                }
                _ => register(declared) && register(holds),
            };
        if admitted {
            Ok(())
        } else {
            Err(WriteError::FromParent {
                slot: slot.to_string(),
                expected: declared,
                got: holds,
            })
        }
    }
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteError::OutOfRange {
                slot,
                expected,
                value,
            } => {
                let reason = Value::range_reason(*expected, *value);
                write!(
                    f,
                    "out of range writing to slot '{slot}', declared {expected}: {reason}"
                )
            }
            WriteError::UnknownWire { key, known } => {
                write!(f, "unknown wire '{key}': no input slot by this name")?;
                if !known.is_empty() {
                    write!(f, "; this kernel's are {known:?}")?;
                }
                Ok(())
            }
            WriteError::CoordinateSlot { slot } => {
                write!(
                    f,
                    "'{slot}' is a coordinate: put it with set_inputs, or alone with put \
                     (put_register for a register word), not as an extern"
                )
            }
            WriteError::RegisterCoordinate { slot, declared } => {
                write!(
                    f,
                    "'{slot}' is a register-word coordinate, declared {}: resolve it with \
                     register_coordinate and put it with put_register, not as a u64 coordinate",
                    declared.to_keyword()
                )
            }
            WriteError::U64Coordinate { slot } => {
                write!(
                    f,
                    "'{slot}' is a u64 coordinate: resolve it with coordinate and put it with \
                     put, not as a register word"
                )
            }
            WriteError::ExternSlot { slot } => {
                write!(
                    f,
                    "'{slot}' is an extern: set it with set_input or set, not as a coordinate"
                )
            }
            WriteError::ConstSlot { slot } => {
                write!(
                    f,
                    "'{slot}' holds a const, which only initialization writes: write the \
                     inputs it reads and call init()"
                )
            }
            WriteError::FromParent {
                slot,
                expected,
                got,
            } => {
                write!(
                    f,
                    "the parent's '{slot}' is {got:?}, but the child declares its input \
                     '{slot}' as {expected:?}: declare the child's input with the parent's \
                     type, or convert the value in the parent"
                )
            }
            WriteError::ReadOnly { slot } => {
                write!(
                    f,
                    "'{slot}' reads the parent's computed output of that name, which only the \
                     parent's pulls write: write it in the parent, or declare a `shared` \
                     binding to share a register"
                )
            }
            WriteError::TypeMismatch {
                slot,
                expected,
                got,
            } => {
                write!(
                    f,
                    "type mismatch writing to slot '{slot}': expected {expected:?}, got {got:?} (no auto-adapter available)"
                )?;
                // A vector of any lane type written to a numeric or
                // `bool` slot is intentionally excluded from the
                // polyfill matrix (type_system.md §3): there is no
                // single natural collection-to-scalar convention.
                // Point the author at the explicit helpers rather
                // than leaving them to guess. A vector written to
                // another vector, or to any other type, gets no hint.
                let vector = matches!(
                    got,
                    PortType::VecF32
                        | PortType::VecI32
                        | PortType::VecF64
                        | PortType::VecI64
                        | PortType::VecF16
                        | PortType::VecI16
                        | PortType::VecI8
                );
                if vector && expected.numeric_domain().is_some() {
                    write!(
                        f,
                        " — collection → scalar requires an explicit \
                         reduction node in the program (the library \
                         provides none; `vec_dot` and `vec_norm` are \
                         the vector reductions that exist)"
                    )?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for WriteError {}

/// Why a traversal did not open ([`Kernel::traverse`]).
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum TraverseError {
    /// The program declares no traversal at the index asked for.
    NoTraversal {
        /// The index asked for.
        index: usize,
        /// How many traversals the program declares.
        declared: usize,
    },
    /// The traversal's comprehension could not be evaluated against the
    /// kernel's current values.
    Comprehension {
        /// The comprehension as written after `for`.
        source: String,
        /// The line of the `for` statement, from 1.
        line: usize,
        /// Its column, from 1.
        col: usize,
        /// What the evaluator reported.
        error: crate::iteration::comprehension::runtime::RuntimeError,
    },
}

impl std::fmt::Display for TraverseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TraverseError::NoTraversal { index, declared } => write!(
                f,
                "no traversal at index {index}; the program declares {declared}"
            ),
            TraverseError::Comprehension {
                source,
                line,
                col,
                error,
            } => write!(f, "`for {source}` at line {line}, col {col}: {error}"),
        }
    }
}

impl std::error::Error for TraverseError {}

impl From<TraverseError> for String {
    fn from(e: TraverseError) -> Self {
        e.to_string()
    }
}

/// Why a cell was not attached ([`Kernel::attach_shared_cell`]).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SharedCellError {
    /// The kernel has no `shared` binding of that name.
    NotShared {
        /// The name asked for.
        name: String,
        /// The kernel's `shared` bindings.
        shared: Vec<String>,
    },
    /// The name is an extern that is not a `shared` binding; only a
    /// `shared` binding takes a cell.
    NotACell {
        /// The name asked for.
        name: String,
    },
    /// The cell's type is not the `shared` binding's. A register has
    /// one type for life (scope_model.md §6.1), every kernel joined to
    /// it writes it, and a `shared` binding writes its own declared
    /// type, so two bindings are joined only where they declare the
    /// same type.
    CellType {
        /// The `shared` binding named.
        name: String,
        /// The type the binding declares.
        declared: PortType,
        /// The type of the cell offered
        /// ([`SharedCellInner::port_type`](crate::kernel::SharedCellInner::port_type)).
        cell: PortType,
    },
    /// The cell is a kernel's broadcast cell
    /// ([`CellRole::Broadcast`](crate::kernel::CellRole::Broadcast)),
    /// which only that kernel's pulls write: it is not a register a
    /// `shared` binding can write.
    Broadcast {
        /// The `shared` binding named.
        name: String,
    },
}

impl std::fmt::Display for SharedCellError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SharedCellError::Broadcast { name } => write!(
                f,
                "the cell offered for the `shared` binding '{name}' is a computed output's \
                 broadcast cell, which only its kernel's pulls write; attach a register"
            ),
            SharedCellError::CellType {
                name,
                declared,
                cell,
            } => write!(
                f,
                "the `shared` binding '{name}' is declared {declared} and the cell is {cell}: \
                 a register has one type, so declare both bindings with the same type"
            ),
            SharedCellError::NotShared { name, shared } => write!(
                f,
                "no `shared` binding named '{name}'; this kernel's shared bindings are {shared:?}"
            ),
            SharedCellError::NotACell { name } => write!(
                f,
                "'{name}' is an extern, not a `shared` binding; only a `shared` binding takes a cell"
            ),
        }
    }
}

impl std::error::Error for SharedCellError {}

impl From<SharedCellError> for String {
    fn from(e: SharedCellError) -> Self {
        e.to_string()
    }
}

/// Why a write-through was not committed
/// ([`Kernel::commit_write_throughs`]).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum WriteThroughError {
    /// A `shared` cell keeps one type for life (scope_model.md §6.1),
    /// and the value its result binding produced is of another type
    /// that no lossless widening reaches.
    CellType {
        /// The cell written to.
        cell: String,
        /// The output the value was pulled from.
        source: String,
        /// The cell's declared type.
        declared: crate::ast::PortType,
        /// The type of the value produced.
        got: crate::ast::PortType,
        /// The value produced, as text.
        value: String,
    },
    /// The write into the cell's input was refused.
    Write {
        /// The cell written to.
        cell: String,
        /// Why the write was refused.
        error: WriteError,
    },
}

impl std::fmt::Display for WriteThroughError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteThroughError::CellType {
                cell,
                source,
                declared,
                got,
                value,
            } => write!(
                f,
                "type-stable cell violation: shared cell `{cell}` is \
                 declared {declared:?}, but the result binding \
                 `{cell} := …` (via `{source}`) produced a \
                 {got:?} value ({value}). A cell keeps ONE type for life — \
                 declare the cell with a matching initializer (e.g. \
                 `shared {cell} := 1.0` for f64), or narrow \
                 explicitly with `trunc_u64(...)` / `round_u64(...)`."
            ),
            WriteThroughError::Write { cell, error } => {
                write!(f, "write-through into `{cell}`: {error}")
            }
        }
    }
}

impl std::error::Error for WriteThroughError {}

impl From<WriteThroughError> for String {
    fn from(e: WriteThroughError) -> Self {
        e.to_string()
    }
}

/// A wire reference — either a pre-resolved index (fast path)
/// or a name (resolved against the context's input map).
///
/// Lets `get_wire` accept either form so callers can hold an index
/// when they have one and a name when they don't, without needing two
/// distinct method names.
///
/// Sealed: only the in-crate impls (`usize`, `&str`, `String`)
/// are valid wire keys. External implementors are not
/// permitted because the resolution semantics are tied to the
/// context's input layout.
pub trait WireKey: sealed::Sealed {
    /// Resolve to a wire index in `metadata`. Returns `None`
    /// when the key doesn't match a wire on this context.
    fn resolve<M: Metadata + ?Sized>(self, metadata: &M) -> Option<usize>;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for usize {}
    impl Sealed for &str {}
    impl Sealed for String {}
    impl Sealed for &String {}
}

impl WireKey for usize {
    #[inline]
    fn resolve<M: Metadata + ?Sized>(self, _: &M) -> Option<usize> {
        Some(self)
    }
}

impl WireKey for &str {
    #[inline]
    fn resolve<M: Metadata + ?Sized>(self, metadata: &M) -> Option<usize> {
        metadata.find_input(self)
    }
}

impl WireKey for String {
    #[inline]
    fn resolve<M: Metadata + ?Sized>(self, metadata: &M) -> Option<usize> {
        metadata.find_input(&self)
    }
}

impl WireKey for &String {
    #[inline]
    fn resolve<M: Metadata + ?Sized>(self, metadata: &M) -> Option<usize> {
        metadata.find_input(self)
    }
}

/// Read-only metadata about the interpreter's kernel: structural
/// shape, types, names, scope layering. Everything that's a property
/// of the compiled program (or fiber-state instance) but isn't itself
/// a runtime value. Interpreter-only: [`Kernel`] carries the names and
/// types every engine reports.
pub trait Metadata {
    /// Resolve an input name to its wire index, if present.
    fn find_input(&self, name: &str) -> Option<usize>;

    /// All declared input wire names, in declaration order.
    fn input_names(&self) -> Vec<String>;

    /// All declared output wire names, in declaration order.
    fn output_names(&self) -> Vec<String>;

    /// Number of coordinate inputs (the leading prefix of the
    /// input slot vector — written via the cycle dispatcher).
    fn coord_count(&self) -> usize;

    /// Declared port type of an input wire, if known: for a converted
    /// input the type its readers see, not the `Dyn` slot it is
    /// written through (input_variance.md §11).
    fn input_port_type(&self, name: &str) -> Option<PortType>;

    /// Declared port type of an input wire by index. The indexed
    /// counterpart of [`input_port_type`](Self::input_port_type): the
    /// same type for the same input, without first reverse-resolving
    /// an index to a name.
    fn input_port_type_by_idx(&self, idx: usize) -> Option<PortType>;

    /// Declared port type of an output wire, if present.
    /// Symmetric counterpart to [`input_port_type`](Self::input_port_type). Used by
    /// the binder verification path
    /// (`crate::binder::verify_against_kernel`) to look up wire
    /// types for type-checking adapter binding shapes.
    fn output_port_type(&self, name: &str) -> Option<PortType>;
}

/// The interpreter kernel's raw read of its input wires, by index or
/// by name. Writes go through [`Kernel::set_input`] and
/// [`Kernel::set_input_at`], which refuse a value of another type.
/// Interpreter-only.
pub trait Dataflow: Metadata {
    /// Read the current value of wire `idx`. Out-of-range
    /// behaviour returns the slot's default `Value::None` (the
    /// read path is non-fallible; type information is structural
    /// and reads cannot fail typewise).
    fn get_wire_idx(&self, idx: usize) -> Value;

    /// Read the current value of a wire identified by `key`
    /// (index or name). Returns `None` when the wire is not
    /// found.
    #[inline]
    fn get_wire<W: WireKey>(&self, key: W) -> Option<Value> {
        key.resolve(self).map(|idx| self.get_wire_idx(idx))
    }
}

/// Construction interface — the two sanctioned construction
/// paths. Per the kernel-construction invariant:
///
/// 1. **Root** — built from Polydat matter, no parent.
/// 2. **Subscope** — built from Polydat matter against an existing
///    context.
///
/// Both paths take the same typed Polydat matter
/// ([`super::subcontext::PolydatMatter`]). The only
/// difference is whether a parent context supervises
/// construction. Nothing else is allowed.
pub trait Construction: Sized {
    /// Construction error type.
    type Error;

    /// Path 1: build a root context from Polydat matter. No parent.
    /// Subscope-only fields on the matter (result-binding
    /// rewrites, inherited-output cascade, finalize-time
    /// contract checks) are not applicable here and are
    /// ignored.
    fn root(matter: super::subcontext::PolydatMatter<'_>) -> Result<Self, Self::Error>;

    /// Path 2: build a subscope context against `self` from
    /// Polydat matter. The parent supervises: cell cascade, Rule 2
    /// rewrites, scope-coordinate threading, init-binding
    /// contract checks all flow from `self` into the child, which
    /// runs on `self`'s engine
    /// ([`super::subcontext::PolydatMatter::build_under`]).
    fn subscope(
        &self,
        matter: super::subcontext::PolydatMatter<'_>,
    ) -> Result<Box<dyn Kernel>, Self::Error>;
}

// ── One kernel API for every engine (engines.md §3.5) ──────

/// A kernel on any engine: the interpreter, the closure tier, the
/// hybrid kernel, or pure native code. Every engine accepts every
/// program the interpreter accepts, or refuses it at construction
/// with a reason, and computes the same values for the same inputs;
/// the choice of engine changes how fast a program runs and nothing
/// else. This trait is the surface a host drives an engine through
/// without knowing which one it has.
///
/// The interpreter kernel and the compiled kernels also keep their
/// inherent methods (raw slot readers, `eval(&[u64])`, `engine_counts`)
/// as engine-specific extras; where a name is shared, the inherent
/// method is the one a call on the concrete type reaches, and the
/// trait's is reached through `dyn Kernel` or `Kernel::pull(&mut k, …)`.
pub trait Kernel: Send + Sync + internals::KernelInternals {
    /// The engine this kernel runs on.
    fn engine(&self) -> crate::compile::select::Engine;

    /// Put the leading coordinates for the next evaluation, in their
    /// flat form: the coordinates in the order [`Self::input_names`]
    /// lists them, a `u64` coordinate as one value and a register
    /// coordinate as two, its low limb then its high
    /// ([`Self::coord_slots`] values in all). In a program with no
    /// register coordinate that is one value per coordinate. `coords`
    /// may be shorter, and the coordinates past it are not written; a
    /// list that ends between a register word's limbs writes its low
    /// limb and leaves its high limb as it was.
    ///
    /// A put is a change of every register it writes, whatever the
    /// value: no engine compares a value with the one it replaces, so
    /// every step that reads a coordinate written here is not current,
    /// and a step that reads none of them is untouched
    /// (runtime_model.md, Terms, "Change"). A host whose coordinates do
    /// not all move together puts the ones that moved with
    /// [`Self::put`] and [`Self::put_register`].
    fn set_inputs(&mut self, coords: &[u64]);

    /// Put one `u64` coordinate and leave the others unwritten. It is
    /// the change [`Self::set_inputs`] makes to that one register: the
    /// steps that read this coordinate are not current, and the steps
    /// that read only the others keep their values and are not
    /// recomputed. Puts made before a read all take effect at that
    /// read, the later of two puts to one coordinate being the value it
    /// holds.
    ///
    /// The reference is one this kernel's program resolved
    /// ([`Self::coordinate`]). It never names a register coordinate,
    /// so a put cannot write one limb of a register word.
    ///
    /// # Panics
    ///
    /// If the reference is past this kernel's coordinates, which one
    /// resolved on another program may be.
    fn put(&mut self, coordinate: crate::kernel::CoordinateRef, value: u64);

    /// Put one register coordinate and leave the others unwritten:
    /// [`Self::put`] for a register word. The coordinate takes both
    /// limbs of `word` under the lane view it was declared with, the
    /// steps that read it are not current whatever the word, and no
    /// other coordinate is touched.
    ///
    /// The reference is one this kernel's program resolved
    /// ([`Self::register_coordinate`]).
    ///
    /// # Panics
    ///
    /// If the reference is past this kernel's coordinates, which one
    /// resolved on another program may be.
    fn put_register(
        &mut self,
        coordinate: crate::kernel::RegisterCoordinateRef,
        word: crate::ast::Bits128,
    );

    /// The `u64` coordinate named, as a reference [`Self::put`] takes:
    /// resolved once, good for every kernel of this program. A name
    /// that is not an input is [`WriteError::UnknownWire`], an
    /// extern's is [`WriteError::ExternSlot`], and a register
    /// coordinate's is [`WriteError::RegisterCoordinate`].
    fn coordinate(&self, name: &str) -> Result<crate::kernel::CoordinateRef, WriteError> {
        match InputPlace::of(self, name) {
            InputPlace::U64 { index, slot } => Ok(crate::kernel::CoordinateRef::at(index, slot)),
            InputPlace::Register { lanes, .. } => Err(WriteError::RegisterCoordinate {
                slot: name.to_string(),
                declared: lanes.port_type(),
            }),
            InputPlace::Extern { .. } => Err(WriteError::ExternSlot {
                slot: name.to_string(),
            }),
            InputPlace::Unknown { known } => Err(WriteError::UnknownWire {
                key: name.to_string(),
                known,
            }),
        }
    }

    /// The register coordinate named, as a reference
    /// [`Self::put_register`] takes: resolved once, good for every
    /// kernel of this program, and carrying the lane view the
    /// coordinate was declared with. A name that is not an input is
    /// [`WriteError::UnknownWire`], an extern's is
    /// [`WriteError::ExternSlot`], and a `u64` coordinate's is
    /// [`WriteError::U64Coordinate`].
    fn register_coordinate(
        &self,
        name: &str,
    ) -> Result<crate::kernel::RegisterCoordinateRef, WriteError> {
        match InputPlace::of(self, name) {
            InputPlace::Register { index, slot, lanes } => {
                Ok(crate::kernel::RegisterCoordinateRef::at(index, slot, lanes))
            }
            InputPlace::U64 { .. } => Err(WriteError::U64Coordinate {
                slot: name.to_string(),
            }),
            InputPlace::Extern { .. } => Err(WriteError::ExternSlot {
                slot: name.to_string(),
            }),
            InputPlace::Unknown { known } => Err(WriteError::UnknownWire {
                key: name.to_string(),
                known,
            }),
        }
    }

    /// How many values the flat form of the coordinates holds, which
    /// is what [`Self::set_inputs`] takes: one for each `u64`
    /// coordinate and two for each register coordinate. Equal to
    /// [`Self::coord_count`] in a program with no register coordinate.
    fn coord_slots(&self) -> usize {
        self.input_names()
            .iter()
            .take(self.coord_count())
            .map(|name| coordinate_width(self.input_port_type(name)))
            .sum()
    }

    /// The extern named, as a reference [`Self::set`] takes: resolved
    /// once, good for every kernel of this program, and carrying the
    /// type the kernel reports for the extern. A name that is not an
    /// input is [`WriteError::UnknownWire`], and a coordinate's is
    /// [`WriteError::CoordinateSlot`].
    fn extern_ref(&self, name: &str) -> Result<crate::kernel::ExternRef, WriteError> {
        match InputPlace::of(self, name) {
            InputPlace::U64 { .. } | InputPlace::Register { .. } => {
                Err(WriteError::CoordinateSlot {
                    slot: name.to_string(),
                })
            }
            InputPlace::Extern { index } => {
                let port_type = self
                    .externs()
                    .into_iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, t)| t)
                    .unwrap_or(PortType::Dyn);
                Ok(crate::kernel::ExternRef::at(index, port_type))
            }
            InputPlace::Unknown { known } => Err(WriteError::UnknownWire {
                key: name.to_string(),
                known,
            }),
        }
    }

    /// Set one extern through its reference: [`Self::set_input`] with
    /// the name already resolved.
    fn set(&mut self, ext: crate::kernel::ExternRef, value: Value) -> Result<(), WriteError> {
        self.set_input_at(ext.index(), value)
    }

    /// Write each assignment, in order: a coordinate of either kind is
    /// put, an extern is set. Every input named is changed and no
    /// other. The first
    /// value an extern refuses is returned as the error, with the
    /// assignments before it written.
    fn assign(&mut self, assignments: &[crate::kernel::Assignment]) -> Result<(), WriteError> {
        for assignment in assignments {
            match assignment {
                crate::kernel::Assignment::Coordinate(coordinate, value) => {
                    self.put(*coordinate, *value)
                }
                crate::kernel::Assignment::Register(coordinate, word) => {
                    self.put_register(*coordinate, *word)
                }
                crate::kernel::Assignment::Extern(ext, value) => self.set(*ext, value.clone())?,
            }
        }
        Ok(())
    }

    /// Set an extern by name. One rule on every engine: the value must
    /// be a stored form of the declared port type (a carrier's
    /// bit-stuffed forms included) and fit it, or be `None`, which
    /// clears the extern. A value of another type is refused at the
    /// write ([`WriteError::TypeMismatch`]), and so is a carrier outside
    /// a narrow type's range ([`WriteError::OutOfRange`]): a write is
    /// never converted, wrapped or truncated. A coordinate of either
    /// kind is put with [`Self::set_inputs`], [`Self::put`] or
    /// [`Self::put_register`], not here. An unknown name
    /// is an error naming the known ones.
    fn set_input(&mut self, name: &str, value: Value) -> Result<(), WriteError>;

    /// Narrow a cursor the program declares to one partition: its `Ext`
    /// slot and those of its six scalar projections the program declares
    /// are set, each through the typed write of [`Self::set_input`], so
    /// a slot that refuses its value returns that write's error. A name
    /// that is not a declared cursor is [`WriteError::UnknownWire`]
    /// listing the cursors, with nothing written: inputs named like a
    /// cursor's slots are not a cursor. The same on every engine.
    fn set_cursor(
        &mut self,
        name: &str,
        partition: &crate::iteration::cursor_partition::Partition,
    ) -> Result<(), crate::kernel::WriteError>;

    /// Evaluate every output for the inputs set so far.
    fn eval(&mut self);

    /// The named output for the inputs set so far, evaluating what it
    /// needs and no more: the output's cone, on all four engines (pure
    /// native code, though one function, runs only the fusion units
    /// of the output's cone; engines.md §1). A side channel in
    /// the cone fires when the output is pulled and the side channel is
    /// not current, the same number of times on every engine and in
    /// every provenance mode (engines.md §3.1); a failing node fails
    /// when pulled, with the same attributed message on every engine:
    /// the node's name, the outputs it feeds, the program's context,
    /// and its inputs. The value is owned; a handle is never returned to
    /// the host, and a slot that holds `None` reads as `None`.
    fn pull(&mut self, name: &str) -> Value;

    /// Every input by name, the coordinates first.
    fn input_names(&self) -> Vec<String>;

    /// Every named output.
    fn output_names(&self) -> Vec<String>;

    /// The declared port type of a named output.
    fn output_type(&self, name: &str) -> Option<PortType>;

    /// The externs by name and type, the type
    /// [`Self::input_port_type`] reports for each: its declared type,
    /// and for a converted input the type its readers read, not the
    /// `Dyn` slot it is written through (input_variance.md §11). The
    /// same list on every engine.
    fn externs(&self) -> Vec<(String, PortType)>;

    /// The dataset forms the output `name` can depend on, through any
    /// path of the program: which forms a `fragment` output's values
    /// can belong to, known before the first cycle. `None` when the
    /// program has no such output. The same answer on every engine
    /// ([`PolydatProgram::dataset_sources`](crate::kernel::PolydatProgram::dataset_sources)
    /// says how it is found and what it lists).
    ///
    /// The answer is about this kernel's own program. An input it
    /// names is read here, with [`Self::input_value`]: a `forms` input
    /// already holds the enclosing scope's forms when this kernel was
    /// bound under it, and a `fragment` input holds nothing before a
    /// cycle. A host never walks scopes to answer this.
    fn dataset_sources(&self, name: &str) -> Option<crate::kernel::DatasetSources>;

    /// The cursors the program declares, with the partitions the
    /// compiler resolved where it could.
    fn cursor_schemas(&self) -> &[crate::iteration::source::SourceSchema];

    /// What this kernel's engine decided for the program: how much of
    /// it runs as native segments, as closure steps, and on the
    /// interpreter. [`Self::regions`] says which node is where.
    fn plan(&self) -> crate::EnginePlan;

    /// How this kernel's engine placed the program: every execution
    /// region with its kind and the nodes in it, why each node outside
    /// a native segment is outside one, and the region that produces a
    /// named output ([`EngineRegions`](crate::EngineRegions)). It
    /// describes the engine this kernel runs, so a slow output can be
    /// traced to the region that produces it here, without reading
    /// another engine's program. Its counts by kind are
    /// [`Self::plan`]'s.
    fn regions(&self) -> crate::EngineRegions;

    /// The value of a named input as the kernel holds it now, an extern
    /// or a coordinate; `None` for a name that is not an input.
    fn input_value(&self, name: &str) -> Option<Value>;

    /// The index of a named input among [`Self::input_names`], the
    /// coordinates first: what [`Self::set_input_at`] takes.
    fn input_index(&self, name: &str) -> Option<usize> {
        self.input_names().iter().position(|n| n == name)
    }

    /// [`Self::set_input`] by index, for a host that binds the same
    /// inputs every cycle: the name is resolved once, with
    /// [`Self::input_index`], and no lookup runs per write.
    fn set_input_at(&mut self, index: usize, value: Value) -> Result<(), WriteError> {
        let name =
            self.input_names()
                .get(index)
                .cloned()
                .ok_or_else(|| WriteError::UnknownWire {
                    key: format!("wire[{index}]"),
                    known: self.input_names(),
                })?;
        self.set_input(&name, value)
    }

    /// The index of a named output among [`Self::output_names`]: what
    /// [`Self::pull_at`] takes.
    fn output_index(&self, name: &str) -> Option<usize> {
        self.output_names().iter().position(|n| n == name)
    }

    /// [`Self::pull`] by index, for a host that reads the same outputs
    /// every cycle: the name is resolved once, with
    /// [`Self::output_index`], and no lookup runs per pull.
    fn pull_at(&mut self, index: usize) -> Value {
        let name = self
            .output_names()
            .get(index)
            .cloned()
            .unwrap_or_else(|| panic!("no output at index {index}"));
        self.pull(&name)
    }

    /// The output named, as a reference [`Self::read`] takes: resolved
    /// once, good for every kernel of this program, and carrying the
    /// type the kernel reports for the output ([`Self::output_type`]).
    /// A name that is not an output is
    /// [`ReadError::UnknownOutput`](crate::kernel::ReadError::UnknownOutput),
    /// which lists the kernel's outputs.
    fn output(&self, name: &str) -> Result<crate::kernel::OutputRef, crate::kernel::ReadError> {
        match self.output_index(name) {
            Some(index) => Ok(crate::kernel::OutputRef::at(
                index,
                self.output_type(name).unwrap_or(PortType::Dyn),
            )),
            None => Err(crate::kernel::ReadError::UnknownOutput {
                name: name.to_string(),
                known: self.output_names(),
            }),
        }
    }

    /// Read one output through its reference: [`Self::pull`] with the
    /// name already resolved, which is [`Self::pull_at`] of the
    /// reference's index. It is one read of that output. A host that
    /// reads several outputs together binds them in an
    /// [`Accessor`](crate::kernel::Accessor), whose read of them all is
    /// one read.
    ///
    /// The reference is one this kernel's program resolved
    /// ([`Self::output`]).
    ///
    /// # Panics
    ///
    /// If the reference is past this kernel's outputs, which one
    /// resolved on another program may be.
    fn read(&mut self, output: crate::kernel::OutputRef) -> Value {
        self.pull_at(output.index())
    }

    /// The `const` bindings this kernel initializes, in the order
    /// [`Self::init`] evaluates them: a const that reads another comes
    /// after it.
    fn const_inits(&self) -> &[crate::kernel::ConstInit];

    /// Write an input as part of initialization. It is
    /// [`Self::set_input_at`] except that a const's slot is accepted,
    /// which is how [`Self::init`] stores each const's value.
    fn init_input_at(&mut self, index: usize, value: Value) -> Result<(), WriteError>;

    /// Initialize the kernel: evaluate every `const` binding once, in
    /// dependency order, and store its value for the rest of the
    /// kernel's life.
    ///
    /// Every way a kernel comes into existence initializes it: a build, a
    /// kernel created from a shared program, a child bound under a
    /// parent (after the parent's values are bound), and a traversal
    /// activation (after its tuple is bound). A host calls it again when
    /// it wants the consts recomputed from the inputs as they are now,
    /// for example after setting externs a const reads. Inputs keep
    /// their values; only the consts change.
    ///
    /// A const whose expression yields `None` takes the value the binder
    /// copied from the enclosing scope, so the outer binding stays
    /// visible. It takes that value as the input's readers read it: an
    /// open input holds the parent's value as written, and the const
    /// takes it through the input's converter (input_variance.md §5),
    /// so it is the value it would be under `InputVariance::Fixed`, and
    /// a value the converter refuses fails initialization naming the
    /// const. A const whose expression fails makes initialization fail,
    /// naming the const; a slow one makes initialization slow.
    ///
    /// A `shared` register with a computed starting value is seeded here
    /// too, in the same order, while its cell is not seeded
    /// ([`SharedCellInner::is_seeded`](crate::kernel::SharedCellInner::is_seeded)):
    /// a kernel attached to a register another scope declared or seeded,
    /// one attached to a cell a host made, and one initialized again,
    /// leave it as it is. The test and the seed are one step under the
    /// cell's lock, so kernels initializing over one register at once
    /// seed it once. A slot a binder bound to a parent's broadcast cell
    /// is never seeded: only the parent's pulls write that cell.
    fn init(&mut self) -> Result<(), crate::KernelError> {
        for i in 0..self.const_inits().len() {
            let (source, slot, fallback, register) = {
                let c = &self.const_inits()[i];
                (c.source_index, c.slot_index, c.fallback_index, c.register)
            };
            let register_cell = if register {
                register_cell(self, slot)
            } else {
                None
            };
            if register_cell.as_ref().is_some_and(|cell| {
                cell.role() == crate::kernel::CellRole::Broadcast || cell.is_seeded()
            }) {
                continue;
            }
            let own =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.pull_at(source)))
                    .map_err(|payload| crate::KernelError::ConstInit {
                        name: self.const_inits()[i].name.clone(),
                        reason: crate::kernel::panic_message(&payload),
                    })?;
            let value = match (own, fallback) {
                (Value::None, Some(f)) => const_fallback(self, i, f)?,
                (v, _) => v,
            };
            // Pure native code carries no `None`: a const with no value
            // is refused there, as an unset extern is (engines.md §8),
            // rather than read as a zero.
            if let (Value::None, engine @ crate::Engine::PureNative(_)) = (&value, self.engine()) {
                return Err(crate::KernelError::Refused {
                    engine,
                    reason: format!(
                        "the const '{}' has no value, and pure native code cannot carry a \
                         `None`; give it a value or run this program on `native`",
                        self.const_inits()[i].name
                    ),
                });
            }
            if let Some(cell) = register_cell {
                // The register's start, seeded under the cell's lock
                // only if nothing seeded it meanwhile; this kernel takes
                // it from the cell at its next read, as it takes any
                // holder's publication.
                let name = &self.const_inits()[i].slot;
                let value = WriteError::admit(name, cell.port_type(), value)
                    .map_err(crate::KernelError::Write)?;
                // Unchecked: checked against the cell's type just above.
                cell.seed_established(value);
                continue;
            }
            self.init_input_at(slot, value)
                .map_err(crate::KernelError::Write)?;
        }
        Ok(())
    }

    /// The traversals the program declares, in document order.
    fn traversals(&self) -> &[crate::dsl::traversal::Traversal];

    /// Open the traversal at `index` against this kernel's current
    /// values (for_traversal.md §3.6): the comprehension's sources see
    /// the wires they reference as this kernel holds them now, and the
    /// cascaded wires are snapshotted into every activation. Every
    /// engine opens traversals (engines.md §3.6).
    fn traverse(&mut self, index: usize) -> Result<crate::kernel::TraversalStream, TraverseError>;

    /// Open every traversal, in document order.
    fn traverse_all(&mut self) -> Result<Vec<crate::kernel::TraversalStream>, TraverseError> {
        (0..self.traversals().len())
            .map(|i| self.traverse(i))
            .collect()
    }

    /// Begin the next cycle with nothing current, so every step, a side
    /// channel included, runs again when pulled. A compile-constant
    /// step is the exception on every engine: it was folded when the
    /// program was built and does not run again, so a compile-constant
    /// side channel is not observed a second time. The runtime model makes
    /// a cycle whose inputs did not move cost nothing; this is how a
    /// host runs such a cycle anyway, as the `polydat` binary does when
    /// every input is fixed.
    fn invalidate_all(&mut self);

    /// The cells this kernel's `shared` bindings are bound to (scope
    /// model §6): one register per binding, which every kernel holding
    /// the cell reads and writes. Each cell has one type for life, the
    /// type its owner made it with ([`SharedCellEntry::port_type`]),
    /// and a host writes one with [`SharedCellEntry::publish`], which
    /// holds the value to that type.
    fn shared_cells(&self) -> Vec<SharedCellEntry>;

    /// The broadcast cell for a *computed* output, created on the first
    /// ask: a descendant that binds its matching input slot to this
    /// cell reads the value each of this kernel's pulls publishes
    /// through it, rather than a copy taken once when the descendant
    /// was built (cross_fiber_invalidation.md §3.1). The cell has the
    /// output's type ([`Self::output_type`]), which decides the inputs
    /// it binds to ([`Self::bind_input_cell`]).
    ///
    /// `None` when the name is not an output of this kernel. All four
    /// engines have broadcast cells: the interpreter seeds one per
    /// output at construction, and the closure tier, native, and pure
    /// native make them on demand, so a compiled program with no
    /// descendant bound to it allocates none (engines.md §3.6).
    fn output_cell(&self, _name: &str) -> Option<SharedCell> {
        None
    }

    /// The binding modifier a named output was declared with — `const`,
    /// `shared`, `final`, or none. A binder reads it to decide how a
    /// descendant takes the output: a `const` is effectively fixed for
    /// the scope's life and is value-copied, where a computed output is
    /// bound to its broadcast cell (scope_model.md §4).
    ///
    /// `NONE` for a name this kernel does not declare.
    fn output_modifier(&self, _name: &str) -> crate::dsl::ast::BindingModifier {
        crate::dsl::ast::BindingModifier::NONE
    }

    /// Every cell a descendant of this kernel could bind to: the ones
    /// its own `shared` slots hold, plus the ones it carries forward
    /// for a descendant without holding a slot for them itself. The
    /// second kind is why an ancestral `shared` reaches a grandchild
    /// whose parent's program never names it.
    ///
    /// [`Self::shared_cells`] is the first kind alone.
    fn cells_in_scope(&self) -> Vec<SharedCellEntry> {
        self.shared_cells()
    }

    /// Carry `cells` forward for this kernel's descendants. The binder
    /// writes what the parent had and this kernel holds no slot for.
    fn set_transit_cells(&mut self, _cells: Vec<SharedCellEntry>) {}

    /// This kernel's place in the comprehension nest its scope was
    /// built under, outermost last: a child's path is its own followed
    /// by its parent's. Empty for a root, which is every kernel a host
    /// compiles rather than binds, so the compiled engines answer
    /// empty until one is bound under a parent.
    fn scope_coordinates(&self) -> &[super::ScopeCoord] {
        &[]
    }

    /// Append `outer` to this kernel's own scope-coordinate path, which
    /// the binder does once the child's inputs are in. A no-op on an
    /// engine that keeps no path.
    fn extend_scope_coordinates(&mut self, _outer: &[super::ScopeCoord]) {}

    /// The declared type of a named input slot, coordinates included.
    /// The binder reads it to adapt a value the parent supplies into
    /// the type the child's slot declares.
    fn input_port_type(&self, _name: &str) -> Option<PortType> {
        None
    }

    /// Bind the named input slot to `cell`, whether or not the slot was
    /// built as a `shared` register, and answer whether it was bound:
    /// `false` for a kernel with no input of that name.
    ///
    /// The slot refuses a cell whose values it cannot read, by the
    /// cell's type (`WriteError::check_cell`), with one rule on every
    /// engine: the cell's values reach the slot at the parent's writes
    /// with no check, so the bind decides. It takes a cell of its own
    /// type; a `dyn` slot takes any cell; an integer slot takes a cell
    /// of a narrower integer type whose every value it reads as the
    /// same number (an unsigned type no wider for an unsigned slot, a
    /// signed type no wider or an unsigned one strictly narrower for a
    /// signed slot); and a register-word slot takes a register word
    /// under any lane view. Any other cell is
    /// [`WriteError::FromParent`], naming the slot's type and the
    /// cell's.
    ///
    /// From then on the cell is the slot's register, and a write to the
    /// slot is held to the cell's type: [`Self::set_input`] on a `u16`
    /// input bound to a `u8` cell refuses 256.
    ///
    /// This is what a parent does to a child, not what a host does to
    /// two kernels. A child declares its imports `extern`; it is the
    /// parent binding it that decides one of them reads a register
    /// rather than a copied value. [`Self::attach_shared_cell`] is the
    /// host's operation and refuses a slot that is not already a
    /// register on both sides, which is the right answer for joining
    /// two kernels and the wrong one for building a child.
    fn bind_input_cell(&mut self, _name: &str, _cell: SharedCell) -> Result<bool, WriteError> {
        Ok(false)
    }

    /// Bind the `shared` binding `name` to `cell`, so this kernel and
    /// every other holder of the cell read and write one register:
    /// a write on any of them is what the others read next, and a
    /// dependent output is recomputed. A name that is not a `shared`
    /// binding is an error naming the ones that are.
    ///
    /// The cell's type must be the binding's
    /// ([`SharedCellError::CellType`] otherwise, on every engine): each
    /// kernel joined to a register writes it with its own binding's
    /// type, so two `shared` bindings of different types are not
    /// joined, a `u8` one and a `u16` one included. A cell comes from
    /// another kernel ([`Self::shared_cells`]) or is made by the host
    /// with its type stated
    /// ([`SharedCellInner::standalone`](crate::kernel::SharedCellInner::standalone)).
    fn attach_shared_cell(&mut self, name: &str, cell: SharedCell) -> Result<(), SharedCellError>;

    /// The program this kernel runs, shareable across threads: each
    /// thread creates its own kernel from it with
    /// [`KernelProgram::create_kernel`].
    ///
    /// **What this kernel was set to does not travel with it.** A
    /// kernel created from the program starts at the program: every
    /// extern at its declared default and every `shared` binding with
    /// a cell of its own, whatever this kernel had been written to
    /// before it became one. That holds on every engine.
    ///
    /// The reason is that an extern is per-kernel state, in the same
    /// family as the coordinates: both are writes into declared slots
    /// of a running kernel, and neither is part of the compiled
    /// program. A host that wants a value fixed *for the program*
    /// fixes it before compiling, with
    /// [`transform::assign_values`](crate::dsl::transform::assign_values)
    /// or an `extern` default in the source; a host that wants every
    /// thread to see one register attaches a cell with
    /// [`Self::attach_shared_cell`].
    fn into_program(self: Box<Self>) -> std::sync::Arc<dyn KernelProgram>;

    /// The compile ledger of the program tree this kernel belongs to:
    /// what compiling it and everything opened from it has built.
    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger>;

    /// The resource scope of the program tree this kernel belongs to:
    /// the slot for the host's [`ResourceAccessor`](crate::ResourceAccessor)
    /// that every node of the tree looks resources up through. A host
    /// that did not hand one to the compile
    /// (`CompileOptions::resources`) installs its accessor here, once;
    /// kernels created from or forked off this one, subscopes built
    /// under it, and its traversal bodies share the scope.
    fn resources(&self) -> &crate::resource::ResourceScope;

    /// The canonical hash of this kernel's program (scope_model.md §8):
    /// equal for one program built on any of the four engines, and for
    /// every kernel created from or forked off it, and a function of
    /// what the program computes rather than of its source text. What a
    /// host keys a checkpoint on.
    fn canonical_hash(&self) -> [u8; 32];

    /// The instance hash of this kernel's program under `ancestors`,
    /// innermost first (scope_model.md §8.2): what
    /// [`PolydatProgram::instance_hash`](crate::kernel::PolydatProgram::instance_hash)
    /// gives for the same programs, whichever engines the kernels are on.
    fn instance_hash(&self, ancestors: &[&dyn Kernel]) -> [u8; 32] {
        let chain: Vec<[u8; 32]> = ancestors.iter().map(|a| a.canonical_hash()).collect();
        crate::kernel::instance_hash_of(self.canonical_hash(), &chain)
    }

    /// Whether `other` runs the same program (scope_model.md §8.3): their
    /// canonical hashes are equal, whichever engines the two are on.
    fn is_equivalent_to(&self, other: &dyn Kernel) -> bool {
        self.canonical_hash() == other.canonical_hash()
    }

    /// Whether this kernel's program adds nothing `parent`'s does not
    /// already supply (scope_model.md §8.3): it is equivalent to
    /// `parent`, or it outputs nothing but its own inputs and every
    /// input it declares `parent` declares too. The answer
    /// [`PolydatProgram::is_subset_of`](crate::kernel::PolydatProgram::is_subset_of)
    /// gives for the same programs, on any engines.
    fn is_subset_of(&self, parent: &dyn Kernel) -> bool {
        if self.is_equivalent_to(parent) {
            return true;
        }
        let inputs = Kernel::input_names(self);
        if Kernel::output_names(self)
            .iter()
            .any(|name| !inputs.contains(name))
        {
            return false;
        }
        let parent_inputs = Kernel::input_names(parent);
        inputs.iter().all(|name| parent_inputs.contains(name))
    }

    // ── The per-cycle scope-tree surface (native_scope_trees.md §3) ──
    //
    // Index arguments are positions in `input_names`, coordinates
    // first, resolved once by the host. None of these allocates or
    // looks a name up.

    /// How many of the inputs are coordinates: they come first in
    /// `input_names`, and `set_inputs` writes them. A register
    /// coordinate is one coordinate, though it is two values of the
    /// flat form ([`Self::coord_slots`]).
    fn coord_count(&self) -> usize;

    /// The value input `index` holds now: a coordinate's pending or
    /// current value, an extern's current value. A `u64` coordinate's
    /// is a `Value::U64`, and a register coordinate's is a
    /// `Value::Reg128` of its two limbs under the lane view it was
    /// declared with. `None` past the end.
    fn input_value_at(&self, index: usize) -> Option<Value>;

    /// The value input `index` starts with: an extern's declared
    /// default, `U64(0)` for a `u64` coordinate, and the zero word
    /// under its declared lane view for a register coordinate. `None`
    /// past the end.
    fn input_default_at(&self, index: usize) -> Option<Value>;

    /// Whether input `index` is bound to a shared cell, so that its
    /// value is the cell's and a reset leaves it alone.
    fn input_is_cell_bound(&self, index: usize) -> bool;

    /// Every extern not bound to a cell back at its default: a put of
    /// the default, whatever the extern holds, so whatever reads it is
    /// not current, as after `set_input(default)`. No value is compared
    /// with the default (runtime_model.md, Terms, "Change"). A const's
    /// slot is left as it is, fixed until [`Self::init`], and so is a
    /// slot bound to a cell, whose register belongs to the scope that
    /// declared it. What a host does at a boundary where values written
    /// for the last stretch must not leak into the next.
    fn reset_inputs(&mut self);

    /// A new kernel over the same program with this kernel's state: its
    /// inputs, its current outputs, and its cells, which stay shared
    /// (a cell is the scope's register, not a value it holds), transit
    /// cells included. Callable concurrently on a kernel shared across
    /// threads (native_scope_trees.md §4).
    fn fork(&self) -> Box<dyn Kernel>;

    /// Pull every output a descendant bound to by cell, so the
    /// descendant reads the current value. Nothing happens on a kernel
    /// nothing is bound under. A failing output is left for the pull
    /// that needs it to report.
    fn publish_broadcasts(&mut self);

    /// Commit the Rule 2 write-throughs: pull each synthetic
    /// `__write_<name>` output and write it through the cell of the
    /// shared binding it exports to. No-op for a kernel without them.
    fn commit_write_throughs(&mut self) -> Result<(), WriteThroughError>;

    /// How input `name`'s type was established: written by the author,
    /// or inferred by the compiler and so open to
    /// `CompileOptions::input_variance` (input_variance.md §3). A host
    /// that compiles many scopes at `Info` reports each open input once
    /// from here rather than from every compile's log.
    fn input_type_origin(&self, name: &str) -> Option<crate::kernel::TypeOrigin>;

    /// The identity of this kernel's program: equal for kernels created
    /// from one program and for forks, different for any two programs,
    /// the same program compiled twice included. What a host seals a
    /// plan of pre-resolved indices against.
    fn program_id(&self) -> ProgramId;

    /// The interpreter's kernel, when this is one: what a caller that
    /// needs the interpreter's own extras ([`Metadata`], [`Dataflow`],
    /// its program and state) reaches them through. `None` on a
    /// compiled engine.
    fn as_interpreter(&self) -> Option<&crate::kernel::PolydatKernel> {
        None
    }

    /// [`Self::as_interpreter`], mutably.
    fn as_interpreter_mut(&mut self) -> Option<&mut crate::kernel::PolydatKernel> {
        None
    }
}

/// The cell input `slot` of `kernel` is bound to, for the `shared`
/// register an init seeds: the binding's own cell, one a host attached,
/// or one a binder bound the slot to. `None` for a slot with a register
/// of its own.
fn register_cell<K: Kernel + ?Sized>(kernel: &K, slot: usize) -> Option<SharedCell> {
    let name = kernel.input_names().into_iter().nth(slot)?;
    kernel
        .cells_in_scope()
        .into_iter()
        .find(|entry| entry.name == name)
        .map(|entry| entry.cell)
}

/// The value the `index`th const falls back to when its expression is
/// `None`: what the readers of its fallback input `input` read, which
/// is the input's value through its converter when the input is open
/// (input_variance.md §5), and the value as it is otherwise. A value
/// the converter refuses fails initialization naming the const, as the
/// converter fails a pull.
fn const_fallback<K: Kernel + ?Sized>(
    kernel: &K,
    index: usize,
    input: usize,
) -> Result<Value, crate::KernelError> {
    let held = kernel.input_value_at(input).unwrap_or(Value::None);
    if matches!(held, Value::None) {
        return Ok(held);
    }
    let names = kernel.input_names();
    let Some(name) = names.get(input) else {
        return Ok(held);
    };
    match kernel.input_port_type(name) {
        Some(read_as) if read_as != PortType::Dyn => crate::convert::to_port(held, read_as)
            .map_err(|e| crate::KernelError::ConstInit {
                name: kernel.const_inits()[index].name.clone(),
                reason: format!("input '{name}': {e}"),
            }),
        _ => Ok(held),
    }
}

/// How many values of the flat coordinate form a coordinate of type
/// `ty` takes: two for a register word, one otherwise.
fn coordinate_width(ty: Option<PortType>) -> usize {
    match ty.and_then(crate::ast::RegLanes::of) {
        Some(_) => 2,
        None => 1,
    }
}

/// What an input name is on a kernel: which kind of input, and where.
enum InputPlace {
    /// A `u64` coordinate, at `index` among the input names and at
    /// `slot` of the flat coordinate form.
    U64 { index: usize, slot: usize },
    /// A register coordinate, whose low limb is at `slot` of the flat
    /// coordinate form, declared with the lane view `lanes`.
    Register {
        index: usize,
        slot: usize,
        lanes: crate::ast::RegLanes,
    },
    /// An extern, at `index` among the input names.
    Extern { index: usize },
    /// Not an input; `known` are the kernel's.
    Unknown { known: Vec<String> },
}

impl InputPlace {
    /// Resolve `name` on `kernel`, from the names and types it
    /// reports. A coordinate's slot is the sum of the widths of the
    /// coordinates declared before it.
    fn of<K: Kernel + ?Sized>(kernel: &K, name: &str) -> Self {
        let names = kernel.input_names();
        let Some(index) = names.iter().position(|n| n == name) else {
            return InputPlace::Unknown { known: names };
        };
        if index >= kernel.coord_count() {
            return InputPlace::Extern { index };
        }
        let slot = names[..index]
            .iter()
            .map(|n| coordinate_width(kernel.input_port_type(n)))
            .sum();
        match kernel
            .input_port_type(name)
            .and_then(crate::ast::RegLanes::of)
        {
            Some(lanes) => InputPlace::Register { index, slot, lanes },
            None => InputPlace::U64 { index, slot },
        }
    }
}

/// The identity of a compiled program; see [`Kernel::program_id`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramId(pub(crate) usize);

/// The engine's own hooks of a kernel, sealed: the plans an
/// [`Assigner`](crate::kernel::Assigner) and an
/// [`Accessor`](crate::kernel::Accessor) work out once and apply every
/// cycle, and the construction-time hooks the compile path and the
/// program sharing call before a kernel is shared. A host neither sees
/// nor implements them, and cannot call them.
pub(crate) mod internals {
    use crate::ast::{PortType, Value};

    /// The proof a call into [`KernelInternals`] comes from this crate.
    ///
    /// A supertrait's methods are callable on `dyn Kernel` from any
    /// crate, whether or not the trait can be named there, so the trait
    /// being out of reach does not keep a host from calling them. Each
    /// method takes a `Seal` instead, which only this crate can make
    /// ([`SEAL`]): its one field is private and nothing outside the
    /// crate returns one. A host therefore cannot apply a plan one
    /// kernel made to another, which on a compiled engine would write a
    /// host's `u64` into any slot of the buffer, a pointer pair's
    /// included.
    #[derive(Clone, Copy)]
    pub struct Seal(());

    /// The one [`Seal`]: what every call into [`KernelInternals`] in
    /// this crate passes.
    pub(crate) const SEAL: Seal = Seal(());

    pub trait KernelInternals {
        /// What this kernel's engine works out once for putting
        /// `coordinates` together: the union of what they invalidate,
        /// in the engine's own unit
        /// ([`PutPlan`](crate::kernel::PutPlan)).
        fn plan_put(
            &self,
            _: Seal,
            coordinates: &[crate::kernel::CoordinateRef],
        ) -> crate::kernel::PutPlan;

        /// Put the plan's coordinates, `values` in the plan's order:
        /// each register is written and the plan's union is marked not
        /// current, once. It is the change the same coordinates put one
        /// by one make. `plan` is one this kernel made, which its holder
        /// (an `Assigner`) guarantees by holding both.
        fn put_planned(&mut self, _: Seal, plan: &crate::kernel::PutPlan, values: &[u64]);

        /// [`Self::plan_put`] for register coordinates
        /// ([`RegisterPutPlan`](crate::kernel::RegisterPutPlan)).
        fn plan_put_registers(
            &self,
            _: Seal,
            registers: &[crate::kernel::RegisterCoordinateRef],
        ) -> crate::kernel::RegisterPutPlan;

        /// Put the plan's register coordinates, `words` in the plan's
        /// order: both limbs of each word are written and the plan's
        /// union is marked not current, once. `plan` is one this
        /// kernel made.
        fn put_registers_planned(
            &mut self,
            _: Seal,
            plan: &crate::kernel::RegisterPutPlan,
            words: &[crate::ast::Bits128],
        );

        /// What this kernel's engine works out once for reading
        /// `outputs` together ([`ReadPlan`](crate::kernel::ReadPlan)).
        /// The references are ones this kernel resolved.
        fn plan_read(
            &self,
            _: Seal,
            outputs: &[crate::kernel::OutputRef],
        ) -> crate::kernel::ReadPlan;

        /// Read the plan's outputs as one read (runtime_model.md,
        /// Terms, "Read"): pending coordinates are applied once, cells
        /// are taken as a pull takes them, the volatile steps are made
        /// not current once, each step the outputs reach runs at most
        /// once, and
        /// `into` is cleared and filled with one value per output, in
        /// the plan's order, each published as a pull publishes it.
        /// `plan` is one this kernel made.
        fn read_planned(&mut self, _: Seal, plan: &crate::kernel::ReadPlan, into: &mut Vec<Value>);

        /// Attach the traversals the program declares and the producer
        /// bindings they may traverse.
        fn set_traversals(
            &mut self,
            _: Seal,
            traversals: Vec<crate::dsl::traversal::Traversal>,
            producers: Vec<crate::dsl::traversal::Producer>,
        );

        /// The value at a buffer slot decoded as `ty`, for the compile
        /// log's record of the constants folded at build; `None` on the
        /// interpreter, whose program logs its own fold.
        fn slot_value(&self, _: Seal, _slot: usize, _ty: PortType) -> Value {
            Value::None
        }

        /// The value the build folded for output `name`, if it folded
        /// one: what the compile path reads to resolve a cursor extent
        /// computed from constants, on every engine.
        fn folded_value(&self, _: Seal, name: &str) -> Option<Value>;

        /// Record the extent of cursor `index` once the compile path
        /// has resolved it from the folded constants.
        fn set_cursor_extent(&mut self, _: Seal, index: usize, extent: u64);

        /// Start over from the program: every input at its declared
        /// default, every `shared` binding with a cell of its own,
        /// nothing current but the compile-constant steps, which the
        /// build folded. What a kernel created from a shared program
        /// starts with; the interpreter's is built that way and needs
        /// nothing.
        fn reset_to_program(&mut self, _: Seal) {}

        /// Mark `names` as the outputs this kernel's program re-exports
        /// for its descendants without owning them, before the program
        /// is shared: part of the program's canonical hash on every
        /// engine (scope_model.md §8).
        fn set_inherited_outputs(&mut self, _: Seal, names: Vec<String>);

        /// Record the Rule 2 write-throughs this kernel commits, as
        /// `(export_name, source_output)` pairs: what a scope module
        /// hands the kernels it instantiates.
        fn set_write_throughs(&mut self, _: Seal, pairs: Vec<(String, String)>);
    }
}

/// A program on some engine, shared across threads through an `Arc`;
/// every kernel created from it computes the same values and owns its
/// own inputs, buffers, and outputs.
pub trait KernelProgram: Send + Sync {
    /// The engine the program was built for.
    fn engine(&self) -> crate::compile::select::Engine;

    /// A kernel of this program for the calling thread, initialized. It
    /// starts from the program on every engine: every input at its
    /// declared default, whatever the kernel that became the program had
    /// been set to; every `shared` binding with a cell of its own;
    /// every `const` evaluated from those inputs ([`Kernel::init`]); and
    /// no step current but the compile-constant ones, whatever that
    /// kernel had run, so a side channel runs at this kernel's first
    /// read of it.
    ///
    /// # Panics
    ///
    /// When a const's expression fails. A const is evaluated when a
    /// kernel is initialized, so a const that fails makes creation fail;
    /// the build of the program evaluated the same consts from the same
    /// defaults, so this happens only for a const that reads something
    /// outside the program, such as a clock or the environment.
    fn create_kernel(self: std::sync::Arc<Self>) -> Box<dyn Kernel> {
        let mut kernel = self.create_uninitialized();
        if let Err(e) = kernel.init() {
            panic!("{e}");
        }
        kernel
    }

    /// A kernel of this program whose consts are not yet evaluated: what
    /// a binder creates, writes the enclosing scope's values into, and
    /// then initializes, so the consts are evaluated once, from the
    /// bound values.
    fn create_uninitialized(self: std::sync::Arc<Self>) -> Box<dyn Kernel>;

    /// The interpreter's program, when this is one: the graph a
    /// diagnostic describes node by node. `None` for a compiled
    /// engine's program.
    fn as_interpreter(
        self: std::sync::Arc<Self>,
    ) -> Option<std::sync::Arc<crate::kernel::PolydatProgram>> {
        None
    }

    /// The compile ledger of the program tree this program belongs to.
    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger>;

    /// The resource scope of the program tree this program belongs to,
    /// the one [`Kernel::resources`] reports for every kernel created
    /// from it.
    fn resources(&self) -> &crate::resource::ResourceScope;

    /// The canonical hash of this program, the one
    /// [`Kernel::canonical_hash`] reports for every kernel created from
    /// it.
    fn canonical_hash(&self) -> [u8; 32];

    /// This program's identity, equal to [`Kernel::program_id`] of every
    /// kernel created from it.
    fn program_id(&self) -> ProgramId;
}

/// A compiled kernel as a shared program: its steps are shared, and a
/// created kernel is a clone that owns its own buffer, table, scratch,
/// and externs.
pub(crate) struct SharedKernel<K>(pub(crate) K);

impl<K: Kernel + Clone + Send + Sync + 'static> KernelProgram for SharedKernel<K> {
    fn engine(&self) -> crate::compile::select::Engine {
        self.0.engine()
    }
    fn create_uninitialized(self: std::sync::Arc<Self>) -> Box<dyn Kernel> {
        let mut kernel = self.0.clone();
        // A created kernel starts from the program, as an interpreter
        // state created from one does: inputs at their defaults, cells
        // of its own; a host sets what it wants and attaches what it
        // shares.
        kernel.reset_to_program(internals::SEAL);
        Box::new(kernel)
    }
    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
        self.0.ledger()
    }
    fn resources(&self) -> &crate::resource::ResourceScope {
        self.0.resources()
    }
    fn canonical_hash(&self) -> [u8; 32] {
        self.0.canonical_hash()
    }
    fn program_id(&self) -> ProgramId {
        self.0.program_id()
    }
}

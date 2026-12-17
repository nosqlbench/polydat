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

/// Error returned by [`Kernel::set_input`] and the other typed writes
/// (an [`Assigner`](crate::kernel::Assigner)'s, a binder's) when the
/// typed-write contract at the composition-substrate boundary
/// cannot be satisfied.
///
/// Per composition_substrate.md axiom S4, "T1 + T2 ensure
/// writes are type-checked at the boundary" — the typed-write
/// API rejects a write whose value is not a stored form of the
/// declared slot port type, or is one and does not fit the type's
/// range. This error names the rejection reason.
///
/// Non-exhaustive, as every public error of polydat is: a write gains a
/// refusal when the language gains a kind of input, and a host matches
/// the variants it handles and reports the rest by their text.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum WriteError {
    /// The name did not resolve to an input of the kernel. The same
    /// mistake as [`ReadError::UnknownOutput`](crate::kernel::ReadError::UnknownOutput)
    /// and [`SharedCellError::NotShared`], with the same fields: the
    /// name asked for, and the names the kernel has.
    UnknownWire {
        /// The name looked up.
        name: String,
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

    /// The value is a number outside the range of the slot's declared
    /// type (type_system.md §4), whichever door it came through: a host
    /// write or a binder's copy of a `u64` or `i64` carrier outside a
    /// narrower integer type, or of a `u64` that is no bit pattern of an
    /// `f32` or `f16`; a cell's publication; a starting value written as
    /// a literal (`extern d: u8 = 256`, `shared d: f32 := 1e300`) or as
    /// text (`polydat run f.pd d=256`); and a binder's conversion into
    /// an inferred input. A slot never holds such a value, so every
    /// reader of the slot reads the same number on every engine.
    ///
    /// A value of another type is [`Self::TypeMismatch`] whatever its
    /// magnitude: an `f64` is no stored form of an `f32` slot, so
    /// `F64(1e300)` written to one is refused for its type, and
    /// [`convert::to_port`](crate::convert::to_port) refuses it for its
    /// range.
    OutOfRange {
        /// The slot written.
        slot: String,
        /// Its declared type.
        expected: PortType,
        /// The value refused, in the form it was given
        /// ([`RefusedValue`]): an integer, a float, a narrow float's bit
        /// pattern, or text.
        value: RefusedValue,
    },

    /// A writer that converts before it writes
    /// ([`ScopedExpr::set_converted`](crate::dsl::stub::ScopedExpr::set_converted))
    /// could not convert the value to the slot's type for a reason
    /// other than its range, which is [`Self::OutOfRange`]: the catalog
    /// has no conversion, or its adapter refused the value. The
    /// converter's error is kept whole, with the adapter's reason.
    Conversion {
        /// The slot written.
        slot: String,
        /// Why the value did not convert. Boxed, so the error, and the
        /// `Result` of every write that can return it, is no larger for
        /// it on the per-cycle path.
        error: Box<crate::convert::ConvertError>,
    },

    /// The slot is a coordinate, which is put with
    /// [`Kernel::put_coordinates`], or alone through an
    /// [`Assigner`](crate::kernel::Assigner)'s
    /// [`put_at`](crate::kernel::Assigner::put_at) (a `u64`) or
    /// [`put_register_at`](crate::kernel::Assigner::put_register_at)
    /// (a register word), not written as an extern.
    CoordinateSlot {
        /// The coordinate named.
        slot: String,
    },

    /// The slot is a register-word coordinate, which takes a 128-bit
    /// word: it is bound as one of an
    /// [`Assigner`](crate::kernel::Assigner)'s register coordinates
    /// and put as a word, not as a `u64` coordinate.
    RegisterCoordinate {
        /// The coordinate named.
        slot: String,
        /// The register type it was declared with.
        declared: PortType,
    },

    /// The slot is a `u64` coordinate: it is bound as one of an
    /// [`Assigner`](crate::kernel::Assigner)'s `u64` coordinates and
    /// put as a `u64`, not as a register word.
    U64Coordinate {
        /// The coordinate named.
        slot: String,
    },

    /// The slot is an extern, which takes a typed value and is set
    /// with [`Kernel::set_input`] or through an
    /// [`Assigner`](crate::kernel::Assigner), not put as a coordinate.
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
    /// parent's output and the child's input share the name. A parent's
    /// *cell* of a type the input does not read is refused when the
    /// cell is offered, with [`SharedCellError::CellType`], the error
    /// of every cell refused for its type.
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
    /// (wire_materialization.md §3). This is a *write* refused; a
    /// broadcast cell offered to a `shared` binding is
    /// [`SharedCellError::Broadcast`], the attach refused.
    ///
    /// [`CellRole::Broadcast`]: crate::kernel::CellRole::Broadcast
    ReadOnly {
        /// The slot written, or the binding the cell was published for.
        slot: String,
    },

    /// A write to a stream was refused, or a host write to a slot a
    /// stream owns (carried_folds.md §2.1): nothing was written.
    Stream {
        /// The stream, or the slot it owns.
        stream: String,
        /// Why.
        reason: crate::kernel::stream::StreamRefusal,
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
                value: RefusedValue::of_carrier(value, declared),
            }
        } else {
            WriteError::TypeMismatch {
                slot: slot.to_string(),
                expected: declared,
                // `None` is taken by every slot, so a refused value has
                // a type.
                got: value
                    .port_type()
                    .expect("None is a stored form of every type"),
            }
        }
    }

    /// The same rule for a cell a binder attaches to the input `slot`,
    /// declared `declared`, where the cell has the type `holds`
    /// ([`SharedCell::port_type`](crate::kernel::SharedCell::port_type)):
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
    /// Every other cell is [`SharedCellError::CellType`], naming both
    /// types: a wider integer, a `u64` cell on an `i64` input, a float of
    /// another width, a `dyn` cell on a typed input, or a cell of another
    /// kind. It is the error [`Kernel::attach_shared_cell`] gives for a
    /// cell of another type than its binding's: one mistake, one error.
    ///
    /// A slot bound to a cell writes by the cell's type, so a write
    /// through an input wider than its cell is held to the cell.
    pub(crate) fn check_cell(
        slot: &str,
        declared: PortType,
        holds: PortType,
    ) -> Result<(), SharedCellError> {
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
            Err(SharedCellError::CellType {
                name: slot.to_string(),
                declared,
                cell: holds,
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
                let reason = value.reason(*expected);
                write!(
                    f,
                    "out of range writing to slot '{slot}', declared {expected}: {reason}"
                )
            }
            WriteError::UnknownWire { name, known } => {
                write!(f, "unknown wire '{name}': no input slot by this name")?;
                if !known.is_empty() {
                    write!(f, "; this kernel's are {known:?}")?;
                }
                Ok(())
            }
            WriteError::Conversion { slot, error } => {
                write!(f, "writing to slot '{slot}': {error}")
            }
            WriteError::CoordinateSlot { slot } => {
                write!(
                    f,
                    "'{slot}' is a coordinate: put it with put_coordinates, or alone with put \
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
            WriteError::Stream { stream, reason } => {
                write!(f, "stream `{stream}`: {reason}")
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
                // A vector of any lane type, or a list of strings,
                // written to a numeric or `bool` slot is intentionally excluded from the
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
                        | PortType::VecU64
                        | PortType::VecBool
                        | PortType::VecStr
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

impl std::error::Error for WriteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            WriteError::Conversion { error, .. } => Some(error.as_ref()),
            _ => None,
        }
    }
}

/// A number refused because it is outside the range of the type it was
/// given for ([`WriteError::OutOfRange`],
/// [`ConvertRefusal::OutOfRange`](crate::convert::ConvertRefusal::OutOfRange)),
/// in the form it was given, so the refusal names what the writer wrote.
///
/// [`Self::reason`] is the one text of a range refusal, which every door
/// a value enters a slot through reports in: a host write, a binder's
/// copy, a cell's publication, a starting value written as a literal or
/// as text, and a converter.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum RefusedValue {
    /// An integer: an integer literal, an integer carrier as the slot's
    /// type reads it (`u64` storage of a signed type read by its bits,
    /// as the `i64` with those bits), or a `u128` up to `i128::MAX`.
    Integer(i128),
    /// A `u128` above `i128::MAX`, which no type but `u128` holds.
    WideInteger(u128),
    /// A float: a float literal, an `f64` carrier, or an integer
    /// literal written for a float type, as the `f64` it is.
    Float(f64),
    /// A `u64` written as the bit pattern of an `f32` or `f16`, above
    /// `u32::MAX` or `u16::MAX`: no bit pattern of the type.
    Bits(u64),
    /// Text that spells a number, as written: a string literal default,
    /// or a `name=value` assignment.
    Text(String),
}

impl std::fmt::Display for RefusedValue {
    /// The number as it was given.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RefusedValue::Integer(n) => write!(f, "{n}"),
            RefusedValue::WideInteger(n) => write!(f, "{n}"),
            RefusedValue::Float(x) => write!(f, "{x:?}"),
            RefusedValue::Bits(n) => write!(f, "{n}"),
            RefusedValue::Text(s) => write!(f, "{s}"),
        }
    }
}

/// A number, as [`RefusedValue::outside`] compares it with a range.
enum Number {
    Integer(i128),
    WideInteger(u128),
    Float(f64),
    /// An integer spelled in text past every 128-bit type's range.
    Beyond,
}

impl RefusedValue {
    /// Why this value does not fit `ty`: the one text of a range
    /// refusal, in the words of the catalog's narrowing adapters.
    ///
    /// - An unsigned integer type: `value 256 exceeds u8::MAX (255)`
    ///   for a value above it, and `value -1 out of u8 range [0, 255]`
    ///   for a negative one.
    /// - A signed integer type: `value -129 out of i8 range [-128, 127]`.
    /// - A float type: `value 1e300 out of f32 range [-3.4028235e38,
    ///   3.4028235e38]`.
    /// - A narrow float's bit pattern: `value 4294967296 is not an f32
    ///   bit pattern: it exceeds u32::MAX (4294967295)`.
    pub fn reason(&self, ty: PortType) -> String {
        let keyword = ty.to_keyword();
        if let (RefusedValue::Bits(_), PortType::F32 | PortType::F16) = (self, ty) {
            let (bits, max) = if ty == PortType::F32 {
                ("u32", u64::from(u32::MAX))
            } else {
                ("u16", u64::from(u16::MAX))
            };
            return format!(
                "value {self} is not an {keyword} bit pattern: it exceeds {bits}::MAX ({max})"
            );
        }
        if let Some((min, max)) = integer_range(ty) {
            return if min == 0 && !self.is_negative() {
                format!("value {self} exceeds {keyword}::MAX ({max})")
            } else {
                format!("value {self} out of {keyword} range [{min}, {max}]")
            };
        }
        let max = match ty {
            PortType::F16 => format!("{:?}", half::f16::MAX.to_f32()),
            PortType::F32 => format!("{:?}", f32::MAX),
            PortType::F64 => format!("{:?}", f64::MAX),
            _ => return format!("value {self} does not fit {keyword}"),
        };
        format!("value {self} out of {keyword} range [-{max}, {max}]")
    }

    /// Whether the number is below zero.
    fn is_negative(&self) -> bool {
        match self {
            RefusedValue::Integer(n) => *n < 0,
            RefusedValue::Float(x) => *x < 0.0,
            RefusedValue::Text(s) => s.trim_start().starts_with('-'),
            RefusedValue::WideInteger(_) | RefusedValue::Bits(_) => false,
        }
    }

    /// The refusal of `value`, a stored form of `ty` that does not fit it
    /// (`Value::fits_range`): the number the slot's type reads in the
    /// carrier, the `i64` for a signed type with `u64` storage read by
    /// its bits, or a narrow float's bit pattern.
    pub(crate) fn of_carrier(value: &Value, ty: PortType) -> RefusedValue {
        match value {
            Value::U64(n) if matches!(ty, PortType::F32 | PortType::F16) => RefusedValue::Bits(*n),
            Value::U64(n)
                if matches!(
                    ty,
                    PortType::I8 | PortType::I16 | PortType::I32 | PortType::I64
                ) =>
            {
                RefusedValue::Integer(i128::from(*n as i64))
            }
            other => RefusedValue::given(other)
                .unwrap_or_else(|| RefusedValue::Text(other.to_display_string())),
        }
    }

    /// `value` as it was given, when it is a number: an integer carrier,
    /// an `f64`, or text. `None` for every other value.
    pub(crate) fn given(value: &Value) -> Option<RefusedValue> {
        Some(match value {
            Value::U64(n) => RefusedValue::Integer(i128::from(*n)),
            Value::I64(n) => RefusedValue::Integer(i128::from(*n)),
            Value::I128(b) => RefusedValue::Integer(b.as_i128()),
            Value::U128(b) => match i128::try_from(b.as_u128()) {
                Ok(n) => RefusedValue::Integer(n),
                Err(_) => RefusedValue::WideInteger(b.as_u128()),
            },
            Value::F64(x) => RefusedValue::Float(*x),
            Value::Str(s) => RefusedValue::Text(s.to_string()),
            _ => return None,
        })
    }

    /// The refusal of `value`, a number given for a slot of type `ty`,
    /// when it lies outside the type's range; `None` when it lies
    /// inside it, when it is no number (text that spells none, `NaN`),
    /// and for a type with no range.
    ///
    /// - An integer type's range is exact.
    /// - A float is outside an integer type's range past its bounds.
    /// - A finite number is outside a float type's range when the type
    ///   rounds it to an infinity; an infinity is a value of every
    ///   float type.
    ///
    /// Text is read as the number it spells: an integer, possibly
    /// signed, or a float.
    pub(crate) fn outside(value: &Value, ty: PortType) -> Option<RefusedValue> {
        let number = match value {
            Value::U64(n) => Number::Integer(i128::from(*n)),
            Value::I64(n) => Number::Integer(i128::from(*n)),
            Value::I128(b) => Number::Integer(b.as_i128()),
            Value::U128(b) => match i128::try_from(b.as_u128()) {
                Ok(n) => Number::Integer(n),
                Err(_) => Number::WideInteger(b.as_u128()),
            },
            Value::F64(x) => Number::Float(*x),
            Value::Str(s) => spelled_number(s)?,
            _ => return None,
        };
        number_outside(&number, ty)
            .then(|| Self::given(value))
            .flatten()
    }
}

/// The bounds of an integer type: its least value and its greatest.
fn integer_range(ty: PortType) -> Option<(i128, u128)> {
    Some(match ty {
        PortType::U8 => (0, u128::from(u8::MAX)),
        PortType::U16 => (0, u128::from(u16::MAX)),
        PortType::U32 => (0, u128::from(u32::MAX)),
        PortType::U64 => (0, u128::from(u64::MAX)),
        PortType::U128 => (0, u128::MAX),
        PortType::I8 => (i128::from(i8::MIN), i8::MAX as u128),
        PortType::I16 => (i128::from(i16::MIN), i16::MAX as u128),
        PortType::I32 => (i128::from(i32::MIN), i32::MAX as u128),
        PortType::I64 => (i128::from(i64::MIN), i64::MAX as u128),
        PortType::I128 => (i128::MIN, i128::MAX as u128),
        _ => return None,
    })
}

/// Whether `number` lies outside the range of `ty`, by
/// [`RefusedValue::outside`]'s rule.
fn number_outside(number: &Number, ty: PortType) -> bool {
    if let Some((min, max)) = integer_range(ty) {
        return match *number {
            Number::Integer(n) => n < min || (n >= 0 && n as u128 > max),
            Number::WideInteger(n) => n > max,
            // Past the greatest value means at or past the next integer:
            // `max as f64` is exact for every bound but `u64::MAX` and
            // `i64::MAX`, which round up to that next integer.
            Number::Float(x) => x < min as f64 || x >= max as f64 + 1.0,
            Number::Beyond => true,
        };
    }
    let x = match *number {
        Number::Integer(n) => n as f64,
        Number::WideInteger(n) => n as f64,
        Number::Float(x) => x,
        Number::Beyond => return false,
    };
    x.is_finite()
        && match ty {
            PortType::F32 => (x as f32).is_infinite(),
            PortType::F16 => half::f16::from_f64(x).is_infinite(),
            _ => false,
        }
}

/// The number text spells: an integer, possibly signed, or a float.
/// `None` for text that spells no number.
fn spelled_number(text: &str) -> Option<Number> {
    let t = text.trim();
    let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(n) = t.parse::<i128>() {
            return Some(Number::Integer(n));
        }
        if let Ok(n) = t.strip_prefix('+').unwrap_or(t).parse::<u128>() {
            return Some(Number::WideInteger(n));
        }
        return Some(Number::Beyond);
    }
    t.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .map(Number::Float)
}

/// Why a traversal did not open ([`Kernel::traverse`]).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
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

impl std::error::Error for TraverseError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            TraverseError::Comprehension { error, .. } => Some(error),
            TraverseError::NoTraversal { .. } => None,
        }
    }
}

impl From<TraverseError> for String {
    fn from(e: TraverseError) -> Self {
        e.to_string()
    }
}

/// Why a cell was not attached to a slot: by a host
/// ([`Kernel::attach_shared_cell`]) or by a binder
/// ([`Kernel::bind_input_cell`]). Each mistake has one variant, whichever
/// of the two made it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SharedCellError {
    /// The kernel has no `shared` binding of that name. The same mistake
    /// as [`WriteError::UnknownWire`], with the same fields.
    NotShared {
        /// The name asked for.
        name: String,
        /// The kernel's `shared` bindings.
        known: Vec<String>,
    },
    /// The name is an extern that is not a `shared` binding; only a
    /// `shared` binding takes a cell.
    NotACell {
        /// The name asked for.
        name: String,
    },
    /// The slot does not take a cell of the cell's type. A register has
    /// one type for life (scope_model.md §6.1), and a cell's values
    /// reach the slot with no check, so the attach decides by type: a
    /// `shared` binding a host joins takes a cell of its own declared
    /// type alone, since every kernel joined to the register writes it;
    /// an input a binder binds takes a cell whose every value it reads
    /// (`WriteError::check_cell`).
    CellType {
        /// The binding or input named.
        name: String,
        /// The type it declares.
        declared: PortType,
        /// The type of the cell offered
        /// ([`SharedCell::port_type`](crate::kernel::SharedCell::port_type)).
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
    /// The slot is one a stream owns (carried_folds.md §5.4): only the
    /// stream's writes put it, and a `shared` stream's slots are bound to
    /// its own cells, which no host attaches.
    StreamOwned {
        /// The slot named.
        name: String,
    },
    /// A segmented fold of the kernel's own program is named as a
    /// `shared` stream of a scope around it, which it would feed
    /// (carried_folds.md §3.11.6), and does not fit that stream: its
    /// products are of another type than the stream's elements, or the
    /// stream is distributed or a product stream.
    StreamFeed {
        /// The stream named.
        name: String,
        /// Why, naming the products' type and the elements'.
        reason: String,
    },
}

impl std::fmt::Display for SharedCellError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SharedCellError::StreamFeed { reason, .. } => write!(f, "{reason}"),
            SharedCellError::StreamOwned { name } => write!(
                f,
                "'{name}' is a slot a stream owns, which only the stream's writes put; no cell \
                 is attached to it (carried_folds.md §5.4)"
            ),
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
                "'{name}' is declared {declared} and the cell offered is {cell}, which it does \
                 not take: a register has one type, so declare both bindings with the same type"
            ),
            SharedCellError::NotShared { name, known } => write!(
                f,
                "no `shared` binding named '{name}'; this kernel's shared bindings are {known:?}"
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
    /// A contribution to a `shared` stream (carried_folds.md §3.11) was
    /// refused at its publish, as one after the stream's end, or failed
    /// when the commit applied it, and was not applied.
    Stream {
        /// The stream.
        stream: String,
        /// Why: a [`WriteError::Stream`] naming the stream.
        error: WriteError,
    },
}

impl WriteThroughError {
    /// A stream write's refusal as the commit that met it reports it.
    pub(crate) fn stream(error: WriteError) -> Self {
        let stream = match &error {
            WriteError::Stream { stream, .. } => stream.clone(),
            _ => String::new(),
        };
        WriteThroughError::Stream { stream, error }
    }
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
            WriteThroughError::Stream { stream, error } => {
                write!(
                    f,
                    "a contribution to the `shared` stream `{stream}`: {error}"
                )
            }
        }
    }
}

impl std::error::Error for WriteThroughError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            WriteThroughError::Write { error, .. } | WriteThroughError::Stream { error, .. } => {
                Some(error)
            }
            WriteThroughError::CellType { .. } => None,
        }
    }
}

impl From<WriteThroughError> for String {
    fn from(e: WriteThroughError) -> Self {
        e.to_string()
    }
}

/// Read-only metadata about the interpreter's kernel that the
/// [`Kernel`] surface does not carry: an input's position and its type
/// by position, and an output's type by name as the program resolves
/// it. Interpreter-only. The names, the coordinate count and an input's
/// type by name are [`Kernel`]'s, which every engine answers, and are
/// not repeated here, so a caller with both traits in scope calls one
/// method by each name.
pub trait Metadata {
    /// Resolve an input name to its wire index, if present.
    fn find_input(&self, name: &str) -> Option<usize>;

    /// Declared port type of an input wire by index. The indexed
    /// counterpart of [`Kernel::input_port_type`]: the same type for the
    /// same input, without first reverse-resolving an index to a name.
    fn input_port_type_by_idx(&self, idx: usize) -> Option<PortType>;

    /// Declared port type of an output wire, if present.
    /// Symmetric counterpart to [`Kernel::input_port_type`]. Used by
    /// the binder verification path
    /// (`crate::binder::verify_against_kernel`) to look up wire
    /// types for type-checking adapter binding shapes.
    fn output_port_type(&self, name: &str) -> Option<PortType>;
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
/// No kernel type has an inherent method of the same name as one of
/// this trait's with another meaning or signature, so a call reads the
/// same on a concrete kernel as on `dyn Kernel`. The interpreter's
/// [`PolydatKernel`](crate::kernel::PolydatKernel) keeps its extras
/// under names of their own (`pull_ref`, `program`); a compiled kernel's
/// slot surface is [`SlotKernel`](crate::compile::SlotKernel).
///
/// # Names a kernel does not have
///
/// Every method that takes a name answers a name the kernel does not
/// have by one rule:
///
/// - a reader that answers [`Option`] answers `None` for it, and for
///   nothing else: [`Self::input_value`], [`Self::input_default`],
///   [`Self::input_port_type`], [`Self::input_type_origin`],
///   [`Self::input_is_cell_bound`], [`Self::output_type`],
///   [`Self::output_modifier`], [`Self::output_cell`] and
///   [`Self::dataset_sources`];
/// - a method that resolves, writes or attaches by name returns an
///   error that names the names the kernel has:
///   [`WriteError::UnknownWire`] for an input,
///   [`ReadError::UnknownOutput`](crate::kernel::ReadError::UnknownOutput)
///   for an output ([`Self::output`], [`Self::try_pull`]), and
///   [`SharedCellError::NotShared`] for a `shared` binding;
/// - [`Self::pull`], which returns the value itself, panics with the
///   text of `ReadError::UnknownOutput`, on every engine.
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
    /// limb and leaves its high limb as it was. It may not be longer:
    /// a value past the coordinates has no register to go to.
    ///
    /// # Panics
    ///
    /// When `coords` holds more than [`Self::coord_slots`] values, on
    /// every engine, before anything is written.
    ///
    /// A put is a change of every register it writes, whatever the
    /// value: no engine compares a value with the one it replaces, so
    /// every step that reads a coordinate written here is not current,
    /// and a step that reads none of them is untouched
    /// (runtime_model.md, Terms, "Change"). A host whose coordinates do
    /// not all move together puts the ones that moved through an
    /// [`Assigner`](crate::kernel::Assigner)
    /// ([`put_at`](crate::kernel::Assigner::put_at),
    /// [`put_register_at`](crate::kernel::Assigner::put_register_at)).
    fn put_coordinates(&mut self, coords: &[u64]);

    /// The `u64` coordinate named, described: its index and its slot
    /// ([`CoordinateRef`](crate::kernel::CoordinateRef)). The reference
    /// writes nothing by itself; a host puts a coordinate through an
    /// [`Assigner`](crate::kernel::Assigner) bound to this kernel,
    /// which resolves its references here and applies them to no other
    /// kernel. A name that is not an input is
    /// [`WriteError::UnknownWire`], an extern's is
    /// [`WriteError::ExternSlot`], and a register coordinate's is
    /// [`WriteError::RegisterCoordinate`].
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
                name: name.to_string(),
                known,
            }),
        }
    }

    /// The register coordinate named, described: its index, its slot
    /// and the lane view it was declared with
    /// ([`RegisterCoordinateRef`](crate::kernel::RegisterCoordinateRef)).
    /// Like [`Self::coordinate`], it writes nothing by itself; an
    /// [`Assigner`](crate::kernel::Assigner) puts the word. A name that
    /// is not an input is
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
                name: name.to_string(),
                known,
            }),
        }
    }

    /// How many values the flat form of the coordinates holds, which
    /// is what [`Self::put_coordinates`] takes: one for each `u64`
    /// coordinate and two for each register coordinate. Equal to
    /// [`Self::coord_count`] in a program with no register coordinate.
    fn coord_slots(&self) -> usize {
        self.input_names()
            .iter()
            .take(self.coord_count())
            .map(|name| coordinate_width(self.input_port_type(name)))
            .sum()
    }

    /// The extern named, described: its index and the type the kernel
    /// reports for it ([`ExternRef`](crate::kernel::ExternRef)). It
    /// writes nothing by itself; an
    /// [`Assigner`](crate::kernel::Assigner) sets the extern, and
    /// [`Self::set_input`] sets one by name. A name that is not an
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
                name: name.to_string(),
                known,
            }),
        }
    }

    /// Set an extern by name. One rule on every engine: the value must
    /// be a stored form of the declared port type (a carrier's
    /// bit-stuffed forms included) and fit it, or be `None`, which
    /// clears the extern. A value of another type is refused at the
    /// write ([`WriteError::TypeMismatch`]), and so is a carrier outside
    /// a narrow type's range ([`WriteError::OutOfRange`]): a write is
    /// never converted, wrapped or truncated. A coordinate of either
    /// kind is put with [`Self::put_coordinates`] or through an
    /// [`Assigner`](crate::kernel::Assigner), not here. An unknown name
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
    ///
    /// # Panics
    ///
    /// When the kernel has no output `name`, with the text of
    /// [`ReadError::UnknownOutput`](crate::kernel::ReadError::UnknownOutput),
    /// which lists the outputs it has, on every engine; and when a node
    /// the output depends on fails, as above. [`Self::try_pull`] returns
    /// the first as an error.
    fn pull(&mut self, name: &str) -> Value;

    /// [`Self::pull`], with a name the kernel has no output for returned
    /// as [`ReadError::UnknownOutput`](crate::kernel::ReadError::UnknownOutput)
    /// rather than raised. A node that fails still fails as it does under
    /// `pull`. The name is resolved as [`Self::output`] resolves it,
    /// among [`Self::output_names`], and the output is read by its
    /// index, so the value is the one `pull` returns.
    fn try_pull(&mut self, name: &str) -> Result<Value, crate::kernel::ReadError> {
        match self.output_index(internals::SEAL, name) {
            Some(index) => Ok(self.pull_at(internals::SEAL, index)),
            None => Err(crate::kernel::ReadError::UnknownOutput {
                name: name.to_string(),
                known: self.output_names(),
            }),
        }
    }

    /// Every input by name, the coordinates first.
    fn input_names(&self) -> Vec<String>;

    /// Every output the program names, in declaration order: each
    /// binding, and each member of a record (`p.level`). An output the
    /// compiler made for a part of an expression (`r__anon_0`), a module
    /// body's binding (`__m_0_y`) or a node of its own (`__fold_arg_0`) is not
    /// listed, though it is still read by name where a host knows it;
    /// a binding the program wrote under such a name (`__r := …`) is.
    /// A binding a tool added to the program it runs
    /// ([`BindingAuthor::Tool`](crate::dsl::ast::BindingAuthor::Tool),
    /// the CLI's `__emit`) is never listed, whatever its name.
    /// The same list on every engine.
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
    /// or a coordinate, read without evaluating anything: an input bound
    /// to a cell reads the cell. `None` for a name that is not an input.
    /// This is the one read of an input by name, on every engine.
    fn input_value(&self, name: &str) -> Option<Value>;

    /// The output named, described: its index and the type the kernel
    /// reports for it ([`Self::output_type`]). The reference reads
    /// nothing by itself; a host reads outputs through an
    /// [`Accessor`](crate::kernel::Accessor) or an
    /// [`Assigner`](crate::kernel::Assigner) bound to this kernel, which
    /// resolve their references here and read no other kernel with
    /// them. A name that is not an output is
    /// [`ReadError::UnknownOutput`](crate::kernel::ReadError::UnknownOutput),
    /// which lists the kernel's outputs.
    fn output(&self, name: &str) -> Result<crate::kernel::OutputRef, crate::kernel::ReadError> {
        match self.output_index(internals::SEAL, name) {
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

    /// The members of the record output `name` (type_system.md §8), in
    /// the record's order: each member that is one value, with its path
    /// within the record and the output holding it, as
    /// [`Self::output`] resolves `name.path`. `None` when `name` is no
    /// record of this kernel's.
    ///
    /// A record is a bundle of outputs, one per member, each reported
    /// among [`Self::output_names`] under its dotted name (`p.level`), so
    /// `output_record("p")` lists the outputs named `p.…`, and
    /// `output_record("p.a")` the members of `p`'s member `a`. The same
    /// answer on every engine. Each member is read through its
    /// [`OutputRef`](crate::kernel::OutputRef), as any output is; the
    /// members of one record are one node's answers, so a read of them
    /// together is of one evaluation.
    fn output_record(&self, name: &str) -> Option<Vec<crate::kernel::MemberRef>> {
        let prefix = format!("{name}.");
        let members: Vec<crate::kernel::MemberRef> = self
            .output_names()
            .iter()
            .filter_map(|output| {
                let path = output.strip_prefix(&prefix)?;
                let index = self.output_index(internals::SEAL, output)?;
                Some(crate::kernel::MemberRef::new(
                    path.to_string(),
                    crate::kernel::OutputRef::at(
                        index,
                        self.output_type(output).unwrap_or(PortType::Dyn),
                    ),
                ))
            })
            .collect();
        (!members.is_empty()).then_some(members)
    }

    /// The `const` bindings this kernel initializes, in the order
    /// [`Self::init`] evaluates them: a const that reads another comes
    /// after it.
    fn const_inits(&self) -> &[crate::kernel::ConstInit];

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
    /// ([`SharedCell::is_seeded`](crate::kernel::SharedCell::is_seeded)):
    /// a kernel attached to a register another scope declared or seeded,
    /// one attached to a cell a host made, and one initialized again,
    /// leave it as it is. The test and the seed are one step under the
    /// cell's lock, so kernels initializing over one register at once
    /// seed it once. A slot a binder bound to a parent's broadcast cell
    /// is never seeded: only the parent's pulls write that cell.
    ///
    /// A state constant fixed only at initialization (a node's constant
    /// parameter fed by a `const` over an `extern`, a `for` body's tuple
    /// value; polydat_grammar.md §8) is set as soon as what it reads is
    /// there, and before any const whose expression holds its node: a
    /// value read from an input a binder wrote before initialization is
    /// taken first, and one read from a `const` once that const is
    /// evaluated, from the const's own slot, so the node takes the value
    /// the const holds (its one evaluation, or the enclosing scope's
    /// where it gave `None`). The node's state for the value is found or
    /// built once per distinct value in the program's memo, and the
    /// kernel's state slots take it. Nothing is compiled. A value the node refuses fails initialization with
    /// [`KernelError::InitConstant`](crate::KernelError::InitConstant),
    /// in the words the build-time refusal of the same literal uses.
    /// Initialized again after those inputs change, the node runs with
    /// the state for the new value.
    fn init(&mut self) -> Result<(), crate::KernelError> {
        let mut late = crate::kernel::late::Pending::of(self);
        late.open(self)?;
        let mut evaluated = vec![false; self.const_inits().len()];
        let done = |evaluated: &[bool]| {
            let evaluated = evaluated.to_vec();
            move |k: &Self, name: &str| {
                k.const_inits()
                    .iter()
                    .zip(&evaluated)
                    .any(|(c, &e)| e && c.name == name)
            }
        };
        for i in 0..self.const_inits().len() {
            // The late nodes whose consts are evaluated, before a const
            // whose expression may hold one.
            late.set_ready(self, done(&evaluated))?;
            evaluated[i] = true;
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
            let own = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.pull_at(internals::SEAL, source)
            }))
            .map_err(|payload| crate::KernelError::ConstInit {
                name: self.const_inits()[i].name.clone(),
                binding: self.const_inits()[i].binding(),
                reason: crate::kernel::panic_message(&payload),
            })?;
            let value = match (own, fallback) {
                (Value::None, Some(f)) => const_fallback(self, i, f)?,
                (v, _) => v,
            };
            // Pure native code carries no `None`: a const with no value
            // is refused there, as an unset extern is (engines.md §8),
            // rather than read as a zero.
            // A `shared` register's computed start is named as what it
            // is, not as a const.
            if let (Value::None, engine @ crate::Engine::PureNative(_)) = (&value, self.engine()) {
                let init = &self.const_inits()[i];
                let what = format!("{} has no value", init.binding().describe(&init.name));
                return Err(crate::KernelError::Refused {
                    engine,
                    reason: format!(
                        "{what}, and pure native code cannot carry a `None`; give it a \
                         value or run this program on `native`"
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
            self.init_input_at(internals::SEAL, slot, value)
                .map_err(crate::KernelError::Write)?;
        }
        late.finish(self)?;
        // Every carry is seeded from its start, and one whose start or
        // filled arguments read a `const` starts again from it
        // (carried_folds.md §5.1).
        crate::kernel::stream::seed(self, true).map_err(crate::KernelError::Write)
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
    /// `None` for a name this kernel has no output for, and
    /// `Some(BindingModifier::NONE)` for an output declared with no
    /// modifier.
    fn output_modifier(&self, name: &str) -> Option<crate::dsl::ast::BindingModifier>;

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
    /// by its parent's.
    ///
    /// Only the interpreter keeps a path: an interpreter kernel's is its
    /// own iteration bindings followed by the path of the parent it was
    /// bound under. A compiled kernel (the closure tier, native and pure
    /// native) keeps none and answers empty, whether or not it was bound
    /// under a parent; a host that labels a compiled scope by its place
    /// in the nest reads the place from the kernel that bound it.
    fn scope_coordinates(&self) -> &[super::ScopeCoord] {
        &[]
    }

    /// Append `outer` to this kernel's own scope-coordinate path, which
    /// the binder does once the child's inputs are in. A no-op on the
    /// compiled engines, which keep no path ([`Self::scope_coordinates`]).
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
    /// [`SharedCellError::CellType`], naming the slot's type and the
    /// cell's: the error [`Self::attach_shared_cell`] gives for a cell
    /// of the wrong type, and the binder returns it as
    /// [`KernelError::Cell`](crate::KernelError::Cell).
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
    fn bind_input_cell(&mut self, name: &str, cell: SharedCell) -> Result<bool, SharedCellError>;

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
    /// with its type stated ([`SharedCell::new`]). A broadcast cell is
    /// no register a binding can write, and is
    /// [`SharedCellError::Broadcast`].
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
    // An input is named here, as everywhere on this trait: no public
    // method of a kernel takes a bare position, which a host could
    // carry from another program's kernel. Positional access is a
    // binding's ([`Assigner`](crate::kernel::Assigner),
    // [`Accessor`](crate::kernel::Accessor)), whose positions are the
    // host's own order of the names it bound.

    /// How many of the inputs are coordinates: they come first in
    /// `input_names`, and `put_coordinates` writes them. A register
    /// coordinate is one coordinate, though it is two values of the
    /// flat form ([`Self::coord_slots`]).
    fn coord_count(&self) -> usize;

    /// The value the named input starts with: an extern's declared
    /// default, `U64(0)` for a `u64` coordinate, and the zero word
    /// under its declared lane view for a register coordinate. `None`
    /// for a name that is not an input. [`Self::input_value`] is the
    /// value it holds now.
    fn input_default(&self, name: &str) -> Option<Value> {
        let index = self.input_index(internals::SEAL, name)?;
        self.input_default_at(internals::SEAL, index)
    }

    /// Whether the named input is bound to a shared cell, so that its
    /// value is the cell's and [`Self::reset_inputs`] leaves it alone.
    /// `None` for a name that is not an input.
    fn input_is_cell_bound(&self, name: &str) -> Option<bool> {
        self.input_index(internals::SEAL, name)
            .map(|index| self.input_is_cell_bound_at(internals::SEAL, index))
    }

    /// Every extern not bound to a cell back at its default: a put of
    /// the default, whatever the extern holds, so whatever reads it is
    /// not current, as after `set_input(default)`. No value is compared
    /// with the default (runtime_model.md, Terms, "Change"). A const's
    /// slot is left as it is, fixed until [`Self::init`], and so is a
    /// slot bound to a cell, whose register belongs to the scope that
    /// declared it. What a host does at a boundary where values written
    /// for the last stretch must not leak into the next.
    fn reset_inputs(&mut self);

    /// Append `elements` to the stream `name`, a stream of one value
    /// (`extern name: stream(T, …)`, carried_folds.md §2.1): a list of
    /// its element type, or one value of it. One write: every fold over
    /// the stream advances over the new elements, in the program's
    /// cascade order, and every slot the write reached is put, whatever
    /// it holds. A failing fold writes nothing
    /// ([`WriteError::Stream`]). The same on every engine.
    fn append(&mut self, name: &str, elements: Value) -> Result<(), WriteError> {
        crate::kernel::stream::append(self, &[(name, &[("", elements)])])
    }

    /// [`Self::append`] for a stream of a record type: one list per
    /// member, by the member's name, all of one length.
    ///
    /// On a `shared` stream (carried_folds.md §3.11) of a kernel that
    /// does not declare it, a fork of its scope or a kernel built under
    /// the scope, an append goes to the kernel's outbox for the stream,
    /// which [`Self::commit_write_throughs`] or the kernel's drop
    /// publishes; the kernel that declares it writes the stream
    /// directly, as [`Self::append`] says.
    fn append_columns(&mut self, name: &str, columns: &[(&str, Value)]) -> Result<(), WriteError> {
        crate::kernel::stream::append(self, &[(name, columns)])
    }

    /// Append to several streams of one value as one write, all or
    /// nothing: how a host feeds the streams a tuple clause zips
    /// (carried_folds.md §3.8).
    fn append_streams(&mut self, batches: &[(&str, Value)]) -> Result<(), WriteError> {
        let columns: Vec<[(&str, Value); 1]> =
            batches.iter().map(|(_, v)| [("", v.clone())]).collect();
        let batches: Vec<(&str, &[(&str, Value)])> = batches
            .iter()
            .zip(&columns)
            .map(|((n, _), c)| (*n, &c[..]))
            .collect();
        crate::kernel::stream::append(self, &batches)
    }

    /// Close the open segment of the product stream `name`, the binding
    /// of a `fold` with `split:` (carried_folds.md §3.5): its
    /// accumulator is the stream's next element, even when the segment
    /// holds no element, and the next segment starts. One write, which
    /// the folds over the product stream advance in. Answers the
    /// product stream's count.
    fn close_segment(&mut self, name: &str) -> Result<u64, WriteError> {
        crate::kernel::stream::close_segment(self, name)
    }

    /// End the input stream `name` (carried_folds.md §3.10.1): every
    /// segmented fold over it closes its open segment, if the segment
    /// holds an element, as its last product, and a product stream
    /// ends when the streams its fold reads have ended, down the
    /// cascade, in one write. An ended stream refuses every write until
    /// [`Self::reset_inputs`].
    fn end_stream(&mut self, name: &str) -> Result<(), WriteError> {
        crate::kernel::stream::end_stream(self, Some(name))
    }

    /// [`Self::end_stream`] of every input stream not yet ended, as one
    /// write. The `shared` streams the kernel declares end in a second
    /// write. A `shared` stream is ended only by the kernel that
    /// declares it: on any other kernel [`Self::end_stream`] is refused
    /// with [`StreamRefusal::NotOwner`](crate::kernel::stream::StreamRefusal::NotOwner),
    /// and this ends only its own streams.
    fn end_streams(&mut self) -> Result<(), WriteError> {
        crate::kernel::stream::end_stream(self, None)
    }

    /// The kernel's streams, input and product, with their counts; then
    /// the `shared` input streams of the scopes around it that it may
    /// append to (carried_folds.md §3.11), each as its scope holds it.
    fn streams(&self) -> Vec<crate::kernel::stream::StreamInfo> {
        crate::kernel::stream::streams(self)
    }

    /// The stream `name`, input or product, resolved once into a
    /// reference the `_at` writes take ([`Self::append_at`],
    /// carried_folds.md §5.5). The reference carries this kernel's
    /// program's identity: it writes on every kernel of the program,
    /// and is refused on a kernel of another.
    fn stream_ref(&self, name: &str) -> Result<crate::kernel::stream::StreamRef, WriteError> {
        crate::kernel::stream::stream_ref(self, name)
    }

    /// [`Self::append`] to the stream `stream` names.
    fn append_at(
        &mut self,
        stream: &crate::kernel::stream::StreamRef,
        elements: Value,
    ) -> Result<(), WriteError> {
        crate::kernel::stream::append_at(self, stream, &[("", elements)])
    }

    /// [`Self::append_columns`] to the stream `stream` names.
    fn append_columns_at(
        &mut self,
        stream: &crate::kernel::stream::StreamRef,
        columns: &[(&str, Value)],
    ) -> Result<(), WriteError> {
        crate::kernel::stream::append_at(self, stream, columns)
    }

    /// [`Self::close_segment`] of the product stream `stream` names.
    fn close_segment_at(
        &mut self,
        stream: &crate::kernel::stream::StreamRef,
    ) -> Result<u64, WriteError> {
        crate::kernel::stream::close_segment_at(self, stream)
    }

    /// [`Self::end_stream`] of the input stream `stream` names.
    fn end_stream_at(
        &mut self,
        stream: &crate::kernel::stream::StreamRef,
    ) -> Result<(), WriteError> {
        crate::kernel::stream::end_stream_at(self, stream)
    }

    /// A new kernel over the same program with this kernel's state: its
    /// inputs, its current outputs, and its cells, which stay shared
    /// (a cell is the scope's register, not a value it holds), transit
    /// cells included. Callable concurrently on a kernel shared across
    /// threads (native_scope_trees.md §4).
    ///
    /// The kernel's own streams are copied with their carries' state; a
    /// `shared` stream is the scope's register, which the fork reads
    /// live and writes as a writer, through an outbox of its own that
    /// starts empty (carried_folds.md §3.11.2).
    fn fork(&self) -> Box<dyn Kernel>;

    /// Pull every output a descendant bound to by cell, so the
    /// descendant reads the current value. Nothing happens on a kernel
    /// nothing is bound under. A failing output is left for the pull
    /// that needs it to report.
    fn publish_broadcasts(&mut self);

    /// Commit the Rule 2 write-throughs: pull each synthetic
    /// `__write_<name>` output and write it through the cell of the
    /// shared binding it exports to. Then publish what the kernel
    /// appended, as a writer, to each `shared` stream (carried_folds.md
    /// §3.11.3) and apply it, each outbox one contribution, applied once
    /// through the stream's cascade: a contribution to a stream that has
    /// ended is refused, and kept for the kernel's drop to discard, and
    /// one whose cascade fails is not applied, each returned as
    /// [`WriteThroughError::Stream`]. No-op for a kernel with neither.
    ///
    /// Dropping a kernel publishes its outboxes too, and runs nothing: a
    /// drop delivers what the kernel appended, and the next read or write
    /// of the stream applies it. A write-through, which a pull computes,
    /// needs a commit.
    fn commit_write_throughs(&mut self) -> Result<(), WriteThroughError>;

    /// How input `name`'s type was established: written by the author,
    /// or inferred by the compiler and so open to
    /// `CompileOptions::input_variance` (input_variance.md §3). A host
    /// that compiles many scopes at `Info` reports each open input once
    /// from here rather than from every compile's log.
    fn input_type_origin(&self, name: &str) -> Option<crate::kernel::TypeOrigin>;

    /// The identity of this kernel's program ([`ProgramId`]): equal for
    /// kernels created from one program and for forks, and different for
    /// any two programs alive at once, the same program compiled twice
    /// included.
    fn program_id(&self) -> ProgramId;

    /// The interpreter's kernel, when this is one: what a caller that
    /// needs the interpreter's own extras ([`Metadata`],
    /// its program) reaches them through. `None` on a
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
    let held = kernel
        .input_value_at(internals::SEAL, input)
        .unwrap_or(Value::None);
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
                binding: kernel.const_inits()[index].binding(),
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

/// The identity of a program, as [`Kernel::program_id`] and
/// [`KernelProgram::program_id`] report it: equal for every kernel
/// created from one program and every fork of one, whatever the engine,
/// and different for two programs alive at the same time, even two
/// compiles of one source. It is the program's own identity, not its
/// content's: [`Kernel::canonical_hash`] is equal for two compiles of one
/// program. A program dropped may have its identity reused by one made
/// after it, so an identity is compared between programs that are both
/// alive, as a host compares the kernels it holds.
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

    /// A compiled kernel run as rounds over its slots: what a `fold` runs
    /// its body as when every element it writes is one 64-bit carrier and
    /// every accumulator member it writes and reads is one or a string
    /// (comprehension_forms.md §9.5.5).
    ///
    /// A round writes the inputs it is given as bits into their slots, runs
    /// every step of the program once, as a new evaluation of a raw kernel
    /// runs them, and copies out the bits of the slots it reads: no
    /// `Value` is built, no input is looked up, and no output's cone is
    /// worked out. The slots are found once ([`Self::round_input`],
    /// [`Self::round_output`]) on the kernel the rounds run on, and the
    /// rounds of one fold run in one call ([`Self::rounds`]), so code
    /// that runs under the catch enters it once for all of them.
    ///
    /// The caller writes every input a round writes through the typed
    /// write before the first rounds on the kernel, and again after any
    /// typed write that may leave one with no value, so each holds a
    /// value of its type, and the rounds write bits of that type over
    /// it: for a string, the pair of a string the caller holds, which
    /// stays where it is until the caller's next write. The typed value
    /// the kernel keeps for the extern is not rewritten by a round, and
    /// nothing reads it while the rounds run: a body whose
    /// initialization reads a tuple's value (which would read it) is not
    /// run as rounds. Sealed: it is reached through
    /// [`KernelInternals::slot_rounds`].
    pub trait SlotRounds {
        /// The slot of the input at `index` (the coordinates first, as
        /// [`Kernel::input_names`](crate::kernel::Kernel::input_names)
        /// lists them) and its type, when a round may write it: an extern
        /// of a 64-bit carrier (`u64`, `i64`, `f64`, `bool`), or of a
        /// string, whose pair is its slot and the next, that no const and
        /// no cell owns.
        fn round_input(&self, index: usize) -> Option<(usize, PortType)>;

        /// The slot of the output at `index` (as
        /// [`Kernel::output_names`](crate::kernel::Kernel::output_names)
        /// lists them) and its type, when it is one slot, or a string,
        /// whose pair is its slot and the next: the pair points into the
        /// step's own storage until the next round.
        fn round_output(&self, index: usize) -> Option<(usize, PortType)>;

        /// Run rounds while `feed` gives one: before each, `feed` writes
        /// the bits of each `(slot, bits)` of `writes` from `out`, which
        /// holds the bits the last round read (the caller's before the
        /// first); the round writes them, runs every step, and copies
        /// the bits of each slot of `reads` into `out`, in order. Rounds
        /// are counted from 0 in the call ([`RoundsEnd`]).
        fn rounds(
            &mut self,
            writes: &mut [(usize, u64)],
            reads: &[usize],
            out: &mut [u64],
            feed: &mut RoundFeed<'_>,
        ) -> RoundsEnd;

        /// Run the rounds of one integer range's values. Before the
        /// first round, each `(member, from, to)` of `carry` writes
        /// `out[member]`, the caller's starting accumulator, into `to`
        /// (each accumulator member the body reads); before each round
        /// after, it copies what the last round left in `from`, the slot
        /// `reads[member]`, into `to`. Before each round the
        /// range's slot takes its next value; every step runs. After the
        /// last, the bits of each slot of `reads` are copied into `out`,
        /// in order. When a round leaves ([`RoundsEnd::Left`]), `out`
        /// holds the members `carry` names as that round read them; the
        /// others are recomputed by the round, which the caller folds
        /// again.
        fn range_rounds(
            &mut self,
            range: &RangeRounds,
            carry: &[(usize, usize, usize)],
            reads: &[usize],
            out: &mut [u64],
        ) -> RoundsEnd;
    }

    /// What feeds [`SlotRounds::rounds`] a round: it writes the bits of
    /// each `(slot, bits)` of the round's writes from the bits the last
    /// round read, and answers whether there is a round.
    pub type RoundFeed<'a> = dyn FnMut(&mut [(usize, u64)], &[u64]) -> bool + 'a;

    /// How a run of rounds ended ([`SlotRounds`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum RoundsEnd {
        /// Every round ran.
        Done,
        /// The round of this number ended with a slot read holding
        /// `None` (the closure tier's mask): its outputs are current,
        /// for the caller to read through the typed surface.
        NoneRead(u64),
        /// The round of this number left native code at a step whose
        /// dedicated operation answered `None`, which pure native code
        /// does not carry: nothing of it is current, and the caller
        /// folds it, and the rounds after it, on a program that carries
        /// the `None` or says which node answered it.
        Left(u64),
    }

    /// The rounds of one integer range's values
    /// ([`SlotRounds::range_rounds`]): round `i` writes
    /// `first + i * step`, in wrapping 64-bit arithmetic, into
    /// `element` when the body reads the value.
    pub struct RangeRounds {
        /// The slot the value is written to, when the body reads it.
        pub element: Option<usize>,
        /// The first value's bits.
        pub first: u64,
        /// What one value adds to the last, as bits.
        pub step: u64,
        /// How many rounds.
        pub count: u64,
    }

    pub trait KernelInternals {
        /// The position of the named input among the kernel's input
        /// names, the coordinates first: what the indexed methods below
        /// take. Positions are this kernel's own; a binding resolves
        /// them on the kernel it holds.
        fn input_index(&self, _: Seal, name: &str) -> Option<usize>;

        /// The position of the named output among the kernel's output
        /// names: what [`Self::pull_at`] takes.
        fn output_index(&self, _: Seal, name: &str) -> Option<usize>;

        /// The typed write of
        /// [`Kernel::set_input`](crate::kernel::Kernel::set_input), by
        /// the input's position: what an
        /// [`Assigner`](crate::kernel::Assigner) sets a bound extern
        /// through, and the binder copies a parent's value through. A
        /// coordinate is refused (`WriteError::CoordinateSlot`), as by
        /// name, and so is a position past the inputs
        /// (`WriteError::UnknownWire`).
        fn set_input_at(
            &mut self,
            _: Seal,
            index: usize,
            value: Value,
        ) -> Result<(), crate::kernel::WriteError>;

        /// [`Self::set_input_at`] as part of initialization: a const's
        /// slot is accepted, which is how
        /// [`Kernel::init`](crate::kernel::Kernel::init) stores each
        /// const's value.
        fn init_input_at(
            &mut self,
            _: Seal,
            index: usize,
            value: Value,
        ) -> Result<(), crate::kernel::WriteError>;

        /// [`Kernel::pull`](crate::kernel::Kernel::pull) of the output
        /// at `index`: what an [`Accessor`](crate::kernel::Accessor)
        /// reads one bound output through, and
        /// [`Kernel::init`](crate::kernel::Kernel::init) evaluates a
        /// const's source by.
        ///
        /// # Panics
        ///
        /// When `index` is past the outputs.
        fn pull_at(&mut self, _: Seal, index: usize) -> Value;

        /// The value input `index` holds now: a coordinate's pending or
        /// current value, an extern's current value. A `u64`
        /// coordinate's is a `Value::U64`, and a register coordinate's
        /// is a `Value::Reg128` of its two limbs under the lane view it
        /// was declared with. `None` past the end.
        fn input_value_at(&self, _: Seal, index: usize) -> Option<Value>;

        /// The value input `index` starts with
        /// ([`Kernel::input_default`](crate::kernel::Kernel::input_default)
        /// by position). `None` past the end.
        fn input_default_at(&self, _: Seal, index: usize) -> Option<Value>;

        /// Whether input `index` is bound to a shared cell
        /// ([`Kernel::input_is_cell_bound`](crate::kernel::Kernel::input_is_cell_bound)
        /// by position).
        fn input_is_cell_bound_at(&self, _: Seal, index: usize) -> bool;

        /// The cell input `index` is bound to, if it is bound to one.
        fn input_cell_at(&self, _: Seal, index: usize) -> Option<crate::kernel::SharedCell>;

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

        /// Put one `u64` coordinate and leave the others unwritten: the
        /// change [`Kernel::put_coordinates`](crate::kernel::Kernel::put_coordinates)
        /// makes to that one register. The steps that read it are not
        /// current, and the steps that read only the others keep their
        /// values. Puts made before a read all take effect at that
        /// read, the later of two puts to one coordinate being the
        /// value it holds. `coordinate` is one this kernel resolved,
        /// which its holder (an `Assigner`) guarantees by holding both.
        fn put_resolved(&mut self, _: Seal, coordinate: crate::kernel::CoordinateRef, value: u64);

        /// [`Self::put_resolved`] for a register coordinate: both limbs
        /// of `word` under the lane view the coordinate was declared
        /// with, whatever the word. `coordinate` is one this kernel
        /// resolved.
        fn put_register_resolved(
            &mut self,
            _: Seal,
            coordinate: crate::kernel::RegisterCoordinateRef,
            word: crate::ast::Bits128,
        );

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

        /// Record the range of cursor `index` once the compile path
        /// has resolved it from the folded constants.
        fn set_cursor_range(&mut self, _: Seal, index: usize, range: std::ops::Range<u64>);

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

        /// The program's state constants fixed only at initialization
        /// ([`LateState`](crate::kernel::late::LateState)), which
        /// [`Kernel::init`](crate::kernel::Kernel::init) sets before
        /// the consts; `None` for a program with none.
        fn late_state(&self, _: Seal) -> Option<&crate::kernel::late::LateState>;

        /// Record the program's late state constants, before the program
        /// is shared.
        fn set_late_state(&mut self, _: Seal, late: crate::kernel::late::LateState);

        /// Bind what reads the slots one late node's initialization
        /// wrote, each `(input, word)` of `slots` with the node's
        /// number first, to `node`, the node of that number: what an
        /// engine that never reads those slots per evaluation (the
        /// interpreter) keeps in a binding entry of the node, or of the
        /// native cone that holds it, so an evaluation reads neither the
        /// number nor the constants as values; the closure tier
        /// relinks the kernel to steps that run `node`'s own op
        /// (engines.md §3.7). An engine that reads them from its slots
        /// binds nothing here.
        fn bind_late(
            &mut self,
            _: Seal,
            slots: &[(usize, u64)],
            node: &std::sync::Arc<dyn crate::ast::PolydatNode>,
        ) {
            let _ = (slots, node);
        }

        /// The kernel as rounds over its slots
        /// ([`SlotRounds`]), which a `fold`
        /// runs its body as, one round per tuple, where every member it
        /// writes and reads is one slot (comprehension_forms.md §9.5.5).
        /// `None` on a kernel that keeps no such form: the interpreter,
        /// the hybrid, a mode with provenance, and a raw kernel whose
        /// rounds could not be run bare (see each implementation).
        fn slot_rounds(&mut self, _: Seal) -> Option<&mut dyn SlotRounds> {
            None
        }

        /// The kernel's streams (carried_folds.md §2.4); `None` for a
        /// program that declares none.
        fn streams_ref(&self, _: Seal) -> Option<&crate::kernel::stream::StreamsState> {
            None
        }

        /// Take the kernel's streams out for a write, which puts them
        /// back ([`Self::put_streams`]) before it puts any slot.
        fn take_streams(&mut self, _: Seal) -> Option<Box<crate::kernel::stream::StreamsState>> {
            None
        }

        /// Put back the streams [`Self::take_streams`] took.
        #[allow(clippy::boxed_local)]
        fn put_streams(&mut self, _: Seal, state: Box<crate::kernel::stream::StreamsState>) {
            let _ = state;
        }

        /// Record the program's streams, before the program is shared:
        /// every kernel of it starts with them empty.
        fn set_stream_defs(
            &mut self,
            _: Seal,
            defs: std::sync::Arc<crate::kernel::stream::StreamDefs>,
        ) {
            let _ = defs;
        }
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
    /// When a const's expression fails, with the error
    /// [`Self::try_create_kernel`] returns. A const is evaluated when a
    /// kernel is initialized, so a const that fails makes creation fail;
    /// the build of the program evaluated the same consts from the same
    /// defaults, so this happens only for a const that reads something
    /// outside the program, such as a clock or the environment.
    fn create_kernel(self: std::sync::Arc<Self>) -> Box<dyn Kernel> {
        match self.try_create_kernel() {
            Ok(kernel) => kernel,
            Err(e) => panic!("{e}"),
        }
    }

    /// [`Self::create_kernel`], with a const that fails returned as the
    /// error [`Kernel::init`] gives
    /// ([`KernelError::ConstInit`](crate::KernelError::ConstInit)).
    fn try_create_kernel(
        self: std::sync::Arc<Self>,
    ) -> Result<Box<dyn Kernel>, crate::KernelError> {
        let mut kernel = self.create_uninitialized();
        kernel.init()?;
        Ok(kernel)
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

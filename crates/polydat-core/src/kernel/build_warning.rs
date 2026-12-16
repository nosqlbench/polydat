// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! What a build finds questionable and builds anyway: the warnings a
//! compile records on the tree's [`CompileLedger`](super::CompileLedger)
//! and in its event log, and a strict compile refuses.
//!
//! - A degenerate composition of a comprehension (comprehension_forms.md
//!   §5.8), such as a clause whose source the build counts and finds
//!   empty ([`BuildWarning::Comprehension`]).
//! - Integer arithmetic the build folds over values it knows whose
//!   result wraps (polydat_grammar.md §6.2, [`WrappingFold`]).

use crate::ast::PortType;
use crate::iteration::comprehension::ValidationWarning;

/// One warning of a build, recorded on the tree's
/// [`CompileLedger`](super::CompileLedger) once for each place it is
/// written, whichever program of the tree and whichever engine's compile
/// found it, and reported in the compile's event log. A strict compile
/// refuses each instead, with the same text after `strict mode: `.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildWarning {
    /// A degenerate composition the comprehension validator warns about
    /// (comprehension_forms.md §5.8), at the statement that names the
    /// comprehension.
    Comprehension {
        /// The comprehension as written, without the `for`.
        source: String,
        /// Line of the statement that names it.
        line: usize,
        /// Column of the statement that names it.
        col: usize,
        /// What the validator found.
        warning: ValidationWarning,
    },
    /// An integer operation folded when the program was built whose
    /// result wraps.
    WrappingFold(WrappingFold),
}

impl BuildWarning {
    /// The event the compile event log records for this warning: a
    /// [`ComprehensionWarning`](crate::dsl::events::CompileEvent::ComprehensionWarning)
    /// or a [`WrappingFold`](crate::dsl::events::CompileEvent::WrappingFold),
    /// both at [`Warning`](crate::dsl::events::EventLevel::Warning) level.
    pub(crate) fn event(&self) -> crate::dsl::events::CompileEvent {
        use crate::dsl::events::CompileEvent;
        match self {
            Self::Comprehension {
                source,
                line,
                col,
                warning,
            } => CompileEvent::ComprehensionWarning {
                source: source.clone(),
                line: *line,
                col: *col,
                warning: warning.to_string(),
            },
            Self::WrappingFold(fold) => CompileEvent::WrappingFold(fold.clone()),
        }
    }
}

impl std::fmt::Display for BuildWarning {
    /// The warning as `polydat check` prints it: a comprehension's
    /// under its statement's head (`` `for k in 5..5` at line 2, col 1:
    /// … ``), a wrapping fold as [`WrappingFold`] writes it.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Comprehension {
                source,
                line,
                col,
                warning,
            } => write!(f, "`for {source}` at line {line}, col {col}: {warning}"),
            Self::WrappingFold(fold) => fold.fmt(f),
        }
    }
}

/// The operation of a [`WrappingFold`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WrapOp {
    /// `a + b`.
    Add,
    /// `a - b`.
    Sub,
    /// `a * b`.
    Mul,
    /// `-a`.
    Neg,
    /// `sum(a, b, …)`.
    Sum,
    /// `product(a, b, …)`.
    Product,
}

impl WrapOp {
    /// What the operation's exact result is called: `the sum`, `the
    /// difference`, `the product`, `the negation`.
    fn result_name(self) -> &'static str {
        match self {
            Self::Add | Self::Sum => "the sum",
            Self::Sub => "the difference",
            Self::Mul | Self::Product => "the product",
            Self::Neg => "the negation",
        }
    }
}

/// Where a [`WrappingFold`] is written.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum WrapSite {
    /// In the expression of a binding, by the binding's name (a
    /// `const` among them).
    Binding(String),
    /// In the expression of a binding of a module body, by the module's
    /// name and the binding's as the body writes it.
    ModuleBinding {
        /// The module.
        module: String,
        /// The binding.
        binding: String,
    },
    /// In a hole of a tile, by the tile's name.
    Tile(String),
    /// In a bound, the step or an element of a comprehension clause's
    /// source, by the clause as written (`k in (0 - 5)..10`).
    Clause(String),
}

impl std::fmt::Display for WrapSite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Binding(name) => write!(f, "binding `{name}`"),
            Self::ModuleBinding { module, binding } => {
                write!(f, "binding `{binding}` of module `{module}`")
            }
            Self::Tile(tile) => write!(f, "tile `{tile}`"),
            Self::Clause(clause) => write!(f, "clause `{clause}`"),
        }
    }
}

/// An integer operation the build folded over values it knows, a
/// literal, a `const`, or an expression of those, whose result wraps
/// (polydat_grammar.md §6.2): a `u64` sum, difference or product past
/// `u64::MAX` or below zero, an `i64` one past either end of `i64`, and
/// the negation of `i64::MIN`. The fold keeps the wrapped value, as the
/// operation does on every engine; the warning says it wrapped, since a
/// constant that wraps is more often a mistake than meant.
///
/// The same operation over a value the build does not know wraps as
/// silently at run time, and the explicit node forms (`u64_sub(a, b)`,
/// `i64_mul(a, b)`, `sum_u64(…)`) are the documented way to ask for the
/// wrapping result and are not reported.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WrappingFold {
    /// The binding or clause the operation is written in.
    pub site: WrapSite,
    /// The operation as written (`0 - 5`, `a * b`, `-m`).
    pub expression: String,
    /// Where it is written: its line and column, and, in a module body,
    /// the call it was inlined for.
    pub at: String,
    /// The operation.
    pub op: WrapOp,
    /// Its operands' values, in order, as the type it computes in.
    pub operands: Vec<i128>,
    /// The type it computes in: `u64` or `i64`.
    pub ty: PortType,
    /// The value the build folded: the exact result, wrapped.
    pub result: i128,
    /// The exact result, when an `i128` holds it.
    pub exact: Option<i128>,
    /// The signed expression to write instead, for a `u64` difference
    /// below zero (`-5`, `to_i64(0) - 5`).
    pub signed: Vec<String>,
}

impl WrappingFold {
    /// The operation `op` over `operands`, in the family `ty` (`u64` or
    /// `i64`), when its result wraps: the exact result, when an `i128`
    /// holds it, and the wrapped one. `None` when it does not wrap, and
    /// for any other type.
    pub(crate) fn wraps(
        op: WrapOp,
        ty: PortType,
        operands: &[i128],
    ) -> Option<(Option<i128>, i128)> {
        let (lo, hi) = match ty {
            PortType::U64 => (0i128, i128::from(u64::MAX)),
            PortType::I64 => (i128::from(i64::MIN), i128::from(i64::MAX)),
            _ => return None,
        };
        let exact = match (op, operands) {
            (WrapOp::Add, [a, b]) => a.checked_add(*b),
            (WrapOp::Sub, [a, b]) => a.checked_sub(*b),
            (WrapOp::Mul, [a, b]) => a.checked_mul(*b),
            (WrapOp::Neg, [a]) => a.checked_neg(),
            (WrapOp::Sum, values) => values.iter().try_fold(0i128, |acc, v| acc.checked_add(*v)),
            (WrapOp::Product, values) => {
                values.iter().try_fold(1i128, |acc, v| acc.checked_mul(*v))
            }
            _ => return None,
        };
        if exact.is_some_and(|e| (lo..=hi).contains(&e)) {
            return None;
        }
        let wrapped = Self::wrapped(op, ty, operands);
        Some((exact, wrapped))
    }

    /// The operation's result as the node computes it, wrapping.
    fn wrapped(op: WrapOp, ty: PortType, operands: &[i128]) -> i128 {
        if ty == PortType::U64 {
            // Each operand is a `u64` here, so the cast keeps its word.
            let words = operands.iter().map(|v| *v as u64);
            let word = match op {
                WrapOp::Add | WrapOp::Sum => words.fold(0u64, u64::wrapping_add),
                WrapOp::Mul | WrapOp::Product => words.fold(1u64, u64::wrapping_mul),
                WrapOp::Sub => {
                    let mut words = words;
                    let first = words.next().unwrap_or(0);
                    words.fold(first, u64::wrapping_sub)
                }
                WrapOp::Neg => words.fold(0u64, |_, w| w.wrapping_neg()),
            };
            return i128::from(word);
        }
        let words = operands.iter().map(|v| *v as i64);
        let word = match op {
            WrapOp::Add | WrapOp::Sum => words.fold(0i64, i64::wrapping_add),
            WrapOp::Mul | WrapOp::Product => words.fold(1i64, i64::wrapping_mul),
            WrapOp::Sub => {
                let mut words = words;
                let first = words.next().unwrap_or(0);
                words.fold(first, i64::wrapping_sub)
            }
            WrapOp::Neg => words.fold(0i64, |_, w| w.wrapping_neg()),
        };
        i128::from(word)
    }

    /// The operands as the operation would write them, `0 - 5`, `-m`,
    /// `sum(1, 2)`.
    fn operands_written(&self) -> String {
        let values: Vec<String> = self.operands.iter().map(i128::to_string).collect();
        match (self.op, values.as_slice()) {
            (WrapOp::Add, [a, b]) => format!("{a} + {b}"),
            (WrapOp::Sub, [a, b]) => format!("{a} - {b}"),
            (WrapOp::Mul, [a, b]) => format!("{a} * {b}"),
            (WrapOp::Neg, [a]) => format!("-({a})"),
            (WrapOp::Sum, values) => format!("sum({})", values.join(", ")),
            (_, values) => format!("product({})", values.join(", ")),
        }
    }
}

impl std::fmt::Display for WrappingFold {
    /// `` binding `x`: `0 - 5` at line 2, col 6 wraps to
    /// 18446744073709551611 as u64; write `-5` or `to_i64(0) - 5` for a
    /// signed value ``: the site, the operation as written and where,
    /// its operands' values where they are not what is written, the
    /// wrapped result and its type, and either the signed form to write
    /// or what the exact result is past.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ty = self.ty.to_keyword();
        write!(f, "{}: `{}` at {}", self.site, self.expression, self.at)?;
        let values = self.operands_written();
        if values != self.expression {
            write!(f, ", which is `{values}`,")?;
        }
        write!(f, " wraps to {} as {ty}", self.result)?;
        if !self.signed.is_empty() {
            let forms: Vec<String> = self.signed.iter().map(|s| format!("`{s}`")).collect();
            return write!(f, "; write {} for a signed value", forms.join(" or "));
        }
        let (lo, hi) = match self.ty {
            PortType::U64 => ("below zero", "past u64::MAX"),
            _ => ("past i64::MIN", "past i64::MAX"),
        };
        match self.exact {
            Some(exact) => write!(
                f,
                "; {}, {exact}, is {}",
                self.op.result_name(),
                if exact < 0 { lo } else { hi }
            ),
            None => write!(f, "; {} is {hi}", self.op.result_name()),
        }
    }
}

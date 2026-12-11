// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The operator families (polydat_grammar.md §6.2): the number an
//! operation over numbers computes in, by its operands' types. One rule,
//! read by a program's lowering of an operator, of `if`, and of a call to
//! a variadic overload such as `min`, and by the registry's resolution of
//! that overload for a host's call by name
//! ([`Overload::variadic`](crate::dsl::registry::Overload::variadic)), so
//! a program and a host build the same form for the same types and
//! refuse the same types with the same words.

use crate::ast::PortType;

/// Whether `ty` is an unsigned integer of at most 64 bits, which the
/// `u64` nodes read through the exact widening.
pub(crate) fn is_unsigned_word(ty: PortType) -> bool {
    matches!(
        ty,
        PortType::U64 | PortType::U32 | PortType::U16 | PortType::U8
    )
}

/// Whether `ty` is a signed integer of at most 64 bits, which the
/// `i64` nodes read through the exact widening.
pub(crate) fn is_signed_word(ty: PortType) -> bool {
    matches!(
        ty,
        PortType::I64 | PortType::I32 | PortType::I16 | PortType::I8
    )
}

/// Whether `ty` is a float of any width.
pub(crate) fn is_float(ty: PortType) -> bool {
    matches!(ty, PortType::F64 | PortType::F32 | PortType::F16)
}

/// Whether `i64` holds every value of `ty`.
pub(crate) fn held_by_i64(ty: PortType) -> bool {
    ty.numeric_domain()
        .zip(PortType::I64.numeric_domain())
        .is_some_and(|(d, i)| d.fits_in(i))
}

/// The number an operator over its operands computes in, by their types
/// (polydat_grammar.md §6.2): the family of the node it lowers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    /// Every operand is an unsigned integer of at most 64 bits or a
    /// `bool`, each of which `u64` holds: the `u64_*` form, each
    /// operand reaching it through the catalog's exact widening, a
    /// copy of its word.
    Unsigned,
    /// Every operand is held by `i64`, a signed integer of at most 64
    /// bits, an unsigned one of at most 32 or a `bool`, and one is
    /// signed: the `i64_*` form, through the same exact widening.
    Signed,
    /// An operand is a float: the `f64_*` form.
    Float,
    /// An operand is a 128-bit integer, which has no operator form.
    Wide(PortType),
    /// A `u64` beside a signed integer: no integer type holds every
    /// value of both. Refused, unless a program's `u64` is a constant
    /// `i64` holds, which its lowering reads as [`Family::Signed`].
    Unmixable {
        /// The `u64` operand's type.
        unsigned: PortType,
        /// The signed operand's type.
        signed: PortType,
    },
    /// An operand has no number (a string, JSON, bytes, a vector, …):
    /// each operator keeps its own path for it, where the assembler
    /// converts the wire through the catalog or refuses it.
    Other,
}

impl Family {
    /// The family of an operation over operands of `types`, by type
    /// alone, over any number of them: an operator's two, or a variadic
    /// call's (`min`, `max`). A 128-bit operand makes it
    /// [`Family::Wide`], a float [`Family::Float`], one with no number
    /// [`Family::Other`]; otherwise it is [`Family::Unsigned`] when
    /// every operand is an unsigned integer or a `bool`,
    /// [`Family::Signed`] when `i64` holds every one, and
    /// [`Family::Unmixable`] over the first `u64` and the first signed
    /// integer.
    pub(crate) fn of(types: &[PortType]) -> Family {
        if let Some(wide) = types
            .iter()
            .find(|t| matches!(t, PortType::U128 | PortType::I128))
        {
            return Family::Wide(*wide);
        }
        if types.iter().any(|t| is_float(*t)) {
            return Family::Float;
        }
        if types.iter().any(|t| t.numeric_domain().is_none()) {
            return Family::Other;
        }
        if types
            .iter()
            .all(|t| is_unsigned_word(*t) || *t == PortType::Bool)
        {
            return Family::Unsigned;
        }
        if types.iter().all(|t| held_by_i64(*t)) {
            return Family::Signed;
        }
        let first = |f: fn(PortType) -> bool, or: PortType| {
            types.iter().copied().find(|t| f(*t)).unwrap_or(or)
        };
        Family::Unmixable {
            unsigned: first(|t| !held_by_i64(t), PortType::U64),
            signed: first(is_signed_word, PortType::I64),
        }
    }

    /// The wire type of the family's form among forms typed `u64`,
    /// `i64` and `f64`: `i64` for [`Family::Signed`], `f64` for
    /// [`Family::Float`], and `u64` for every other family, which is
    /// either refused ([`Self::refusal`]) or reaches the `u64` form,
    /// whose port the assembler converts the wire to or refuses it at.
    pub(crate) fn form_type(self) -> PortType {
        match self {
            Family::Signed => PortType::I64,
            Family::Float => PortType::F64,
            _ => PortType::U64,
        }
    }

    /// Why an operation `shown` over this family has no node, or `None`
    /// when it has one: a 128-bit operand, which no operator takes, and
    /// a `u64` beside a signed integer, which no integer type holds
    /// both of. A program's refusal puts the line and column in front.
    pub(crate) fn refusal(self, shown: &str) -> Option<String> {
        match self {
            Family::Wide(ty) => Some(format!(
                "`{shown}` has no node: {} is a 128-bit integer, which no operator takes. \
                 Convert it where it fits a narrower integer, or compute it with a node \
                 that takes it.",
                ty.to_keyword()
            )),
            Family::Unmixable { unsigned, signed } => Some(format!(
                "`{shown}` is over a {} and an {}, and no integer type holds every value \
                 of both. Convert one: `to_i64(x)` reads a `u64` as an `i64` and fails \
                 above `i64::MAX`; `x as f64` computes in `f64`.",
                unsigned.to_keyword(),
                signed.to_keyword()
            )),
            _ => None,
        }
    }
}

/// The [`Family`] of an operator over operands of types `a` and `b`,
/// by type alone: an `Unmixable` pair may still be [`Family::Signed`]
/// in a program, when its `u64` is a constant.
pub(crate) fn family(a: PortType, b: PortType) -> Family {
    Family::of(&[a, b])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule over a variadic call's types, each family once.
    #[test]
    fn a_family_is_read_from_every_operand() {
        use PortType::*;
        assert_eq!(Family::of(&[U64, U8, Bool]), Family::Unsigned);
        assert_eq!(Family::of(&[I64, U32, Bool]), Family::Signed);
        assert_eq!(Family::of(&[U64, I64, F32]), Family::Float);
        assert_eq!(Family::of(&[U64, U128]), Family::Wide(U128));
        assert_eq!(Family::of(&[U64, Str]), Family::Other);
        assert_eq!(
            Family::of(&[U32, U64, I8]),
            Family::Unmixable {
                unsigned: U64,
                signed: I8
            }
        );
        assert_eq!(Family::Signed.form_type(), I64);
        assert_eq!(Family::Float.form_type(), F64);
        assert_eq!(Family::Unsigned.form_type(), U64);
        assert!(Family::Signed.refusal("x").is_none());
        assert!(
            Family::of(&[U64, I64])
                .refusal("min(u64, i64)")
                .unwrap()
                .starts_with("`min(u64, i64)` is over a u64 and an i64")
        );
    }
}

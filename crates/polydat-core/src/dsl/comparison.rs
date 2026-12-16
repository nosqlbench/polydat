// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Lowering a comparison (`== != < <= > >=`) by the one table of
//! polydat_grammar.md §7 ([`super::family::comparison`]), which a
//! comprehension predicate reads too.

use crate::ast::PortType;
use crate::compile::assembly::PolydatAssembler;
use crate::dsl::ast::{BinOpKind, Expr};

use super::binding::expr_span;
use super::compile::Compiler;
use super::family::{CompareKind, Comparison, comparison};

/// The suffix of a list type's family of nodes: `i32` for `vec_i32`,
/// `str` for `vec_str`.
fn lane_suffix(list: PortType) -> &'static str {
    list.to_keyword()
        .strip_prefix("vec_")
        .unwrap_or_else(|| list.to_keyword())
}

impl Compiler {
    /// Lower the comparison `value`, `lhs op rhs` over operands of types
    /// `lhs_type` and `rhs_type`, bound to `name`, where its operands
    /// are not two numbers: `Ok(false)` for two numbers (and a `dyn`
    /// operand, whose kind is its value's), which the operators' family
    /// lowering builds as `u64_*`, `i64_*` or `f64_*`
    /// (polydat_grammar.md §6.2), and for an ordering of two `bool`s,
    /// which is the `u64` one over `0` and `1`.
    ///
    /// By the table ([`comparison`]):
    ///
    /// - two strings compare by their bytes: `str_eq`, `str_ne`,
    ///   `str_lt`, `str_le`, `str_gt`, `str_ge`;
    /// - two `bool`s are `bool_eq` and `bool_xor` for `==` and `!=`;
    /// - two JSON values, two byte strings and two lists of one type are
    ///   equal by value, `json_eq`, `bytes_eq` and `vec_eq_<t>` (a float
    ///   element as an IEEE number), and `!=` is their negation; they
    ///   have no order;
    /// - operands of two kinds (a string and a number, a `bool` and a
    ///   number, two lists of different types, …) are never equal, and
    ///   a comparison of them, whose answer is known when the program is
    ///   built, is refused then, naming both types: a string is read as
    ///   a number, or a number written as text, only by a conversion the
    ///   program writes (`s as u64`, `x as str`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compile_kind_comparison(
        &mut self,
        asm: &mut PolydatAssembler,
        name: &str,
        value: &Expr,
        lhs: &Expr,
        op: BinOpKind,
        rhs: &Expr,
        lhs_type: PortType,
        rhs_type: PortType,
    ) -> Result<bool, String> {
        let ordered = matches!(
            op,
            BinOpKind::Lt | BinOpKind::Le | BinOpKind::Gt | BinOpKind::Ge
        );
        // A list literal beside a list is of that list's type, as a
        // literal argument is of its port's (polydat_grammar.md §2.5).
        let is_list = |t: PortType| super::literal::element_type(t).is_some();
        let (lhs_type, rhs_type) = match (lhs, rhs) {
            (Expr::ArrayLit(..), _) if is_list(rhs_type) => (rhs_type, rhs_type),
            (_, Expr::ArrayLit(..)) if is_list(lhs_type) => (lhs_type, lhs_type),
            _ => (lhs_type, rhs_type),
        };
        let (a, b) = (
            CompareKind::of_port(lhs_type),
            CompareKind::of_port(rhs_type),
        );
        let at = match expr_span(lhs) {
            crate::dsl::lexer::Span { line: 0, .. } => expr_span(rhs),
            s => s,
        };
        let shown = super::pprint::pp_expr(value);
        let compared = |why: &str| {
            format!(
                "{}: `{shown}` compares a {} with a {}: {why}",
                at,
                lhs_type.to_keyword(),
                rhs_type.to_keyword()
            )
        };
        match comparison(a, b, ordered) {
            Err(why) => return Err(compared(&why)),
            Ok(Comparison::Unequal) => {
                return Err(compared(
                    "values of two kinds are never equal, so its answer is known when the \
                     program is built. Convert one where a conversion is meant: `s as u64` \
                     reads text as a number, `x as str` writes a number as text, `b as u64` \
                     reads a bool as 0 or 1",
                ));
            }
            Ok(Comparison::ByValue) => {}
        }
        let func: String = match (a, op) {
            (CompareKind::Number | CompareKind::Dynamic, _) => return Ok(false),
            (CompareKind::Bool, BinOpKind::Eq) => "bool_eq".into(),
            (CompareKind::Bool, BinOpKind::Ne) => "bool_xor".into(),
            (CompareKind::Bool, _) => return Ok(false),
            (CompareKind::Str, op) => format!("str_{}", op_suffix(op)),
            (CompareKind::Json, _) => "json_eq".into(),
            (CompareKind::Bytes, _) => "bytes_eq".into(),
            (CompareKind::List(t), _) => format!("vec_eq_{}", lane_suffix(t)),
            (CompareKind::Opaque, _) => unreachable!("`comparison` refuses an opaque kind"),
        };
        let wa = self.comparison_operand(asm, lhs, lhs_type)?;
        let wb = self.comparison_operand(asm, rhs, rhs_type)?;
        // `!=` over a kind whose node answers equality is its negation.
        let negate = op == BinOpKind::Ne
            && matches!(
                a,
                CompareKind::Json | CompareKind::Bytes | CompareKind::List(_)
            );
        if negate {
            let equal = self.anon_name();
            self.add_builtin(asm, &equal, &func, vec![wa, wb])?;
            self.add_builtin(
                asm,
                name,
                "bool_not",
                vec![crate::compile::assembly::WireRef::node(equal)],
            )?;
        } else {
            self.add_builtin(asm, name, &func, vec![wa, wb])?;
        }
        Ok(true)
    }
}

impl Compiler {
    /// The wire of `expr`, an operand of a comparison read as type `ty`:
    /// a list literal of literals as a constant list of `ty`, any other
    /// operand, a list literal with an element computed per cycle among
    /// them, as it is.
    fn comparison_operand(
        &mut self,
        asm: &mut PolydatAssembler,
        expr: &Expr,
        ty: PortType,
    ) -> Result<crate::compile::assembly::WireRef, String> {
        match expr {
            Expr::ArrayLit(elements, span)
                if super::literal::element_type(ty).is_some()
                    && super::literal::ListLiteral::of(elements, *span).is_ok() =>
            {
                let list = super::literal::ListLiteral::of(elements, *span)?;
                self.list_wire(asm, &list, ty, *span)
            }
            other => self.compile_binop_operand(asm, other),
        }
    }
}

/// The suffix of a comparison's node: `eq`, `ne`, `lt`, `le`, `gt`,
/// `ge`.
fn op_suffix(op: BinOpKind) -> &'static str {
    match op {
        BinOpKind::Eq => "eq",
        BinOpKind::Ne => "ne",
        BinOpKind::Lt => "lt",
        BinOpKind::Le => "le",
        BinOpKind::Gt => "gt",
        _ => "ge",
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Per-statement compilation for the Polydat DSL compiler.
//!
//! `compile_binding` maps each AST statement to assembler operations:
//! function calls become nodes, literals become constant nodes, and
//! identifiers become identity (alias) nodes.
//!
//! Literal promotion: when a literal (a number, possibly negated, a
//! string, `true` or `false`, a list) appears in a position where the
//! function's signature expects a wire input, the compiler inserts an
//! anonymous constant of the type of the port it reaches, where the
//! literal is a value of it, and of the literal's own type otherwise
//! (`call`, `literal`). This lets you write `pow(x, 3)` or
//! `i64_add(a, 2)` directly without first binding the constant to a
//! name. A comparison reads its operands by one table (`comparison`).

use crate::ast::{PortType, SlotType};
use crate::compile::assembly::{PolydatAssembler, WireRef};
use crate::dsl::ast::*;
use crate::dsl::factory::build_node;
use crate::dsl::registry;
use crate::library::fixed::*;
use crate::library::format::*;
use crate::library::identity::*;

use super::compile::Compiler;
use super::family::{Family, family, held_by_i64, is_float, is_signed_word, is_unsigned_word};
use super::records::ScalarRole;
use crate::dsl::lexer::Span;

/// Does the string literal contain at least one `{...}` placeholder
/// whose body is *not* literal content (a quoted JSON / CQL map
/// fragment)? Used by the binding compiler to decide whether to
/// desugar a string literal as a printf interpolation node or
/// emit it as a plain `ConstStr`.
///
/// Mirrors the host's literal-content rule so the
/// compile-time and parse-time disambiguation rules stay aligned:
/// a `{...}` whose trimmed body starts with `'` or `"` is literal
/// content (e.g. `{'class': 'SimpleStrategy'}`,
/// `{"a": 1, "b": 2}`), never a bind point.
fn string_lit_has_real_placeholder(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '{' {
            let body_start = i + 1;
            let mut body_end = body_start;
            while body_end < chars.len() && chars[body_end] != '}' {
                body_end += 1;
            }
            let body: String = chars[body_start..body_end].iter().collect();
            let trimmed = body.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('\'') && !trimmed.starts_with('"') {
                return true;
            }
            i = body_end + 1;
        } else {
            i += 1;
        }
    }
    false
}

/// Whether `expr` is a literal as a constant parameter reads it: a
/// number, possibly negated, a string, or `true` or `false`. Any other
/// expression there is replaced by the literal of its value
/// ([`Compiler::known_constant`]).
pub(super) fn is_const_literal(expr: &Expr) -> bool {
    match expr {
        Expr::IntLit(..) | Expr::FloatLit(..) | Expr::StringLit(..) | Expr::BoolLit(..) => true,
        Expr::UnaryNeg(inner, _) => matches!(**inner, Expr::IntLit(..) | Expr::FloatLit(..)),
        _ => false,
    }
}

impl Compiler {
    /// The literal a constant parameter of `func` takes for `expr`, an
    /// argument that is not one: the literal of the value `expr` has
    /// when the program is built ([`Self::constant_value`]), a `const`
    /// binding's or that of any expression of literals, library calls
    /// and such consts ([`Self::literal_of_value`]). The factory then
    /// checks it by kind and constraint exactly as it checks that
    /// literal written in the call.
    ///
    /// An argument a state parameter takes fixed only when the kernel
    /// is initialized never reaches here: the call takes it as a late
    /// state constant ([`Self::late_constant`], polydat_grammar.md §8).
    /// Any other expression with no value at build changes while the
    /// kernel lives and is refused, naming what it reads and why that
    /// changes ([`Self::unknown_constant_reason`]).
    pub(super) fn known_constant(
        &self,
        func: &str,
        param: &str,
        slot: SlotType,
        expr: &Expr,
        at: Span,
    ) -> Result<Expr, String> {
        if let Some(inlined) = self.with_consts_inlined(expr, 0)
            && (is_const_literal(&inlined) || matches!(inlined, Expr::ArrayLit(..)))
        {
            return Ok(inlined);
        }
        let shown = super::pprint::pp_expr(expr);
        let Some(value) = self.constant_value(expr) else {
            return Err(format!(
                "line {}, col {}: {func}: {param} takes a value fixed for the kernel's life; \
                 `{shown}` {}",
                at.line,
                at.col,
                self.unknown_constant_reason(expr),
            ));
        };
        self.literal_of_value(func, param, slot, value, &shown, at)
    }

    /// The literal a constant parameter of `func` takes for `value`,
    /// the value of the argument `shown` written at `at`: what
    /// [`Self::known_constant`] makes of a value known at build.
    ///
    /// An `i64` below zero is the negated literal, which a constant
    /// parameter reads as a float as it reads `-4`; a `bool` is `true`
    /// or `false` for a `bool` parameter, and refused for any other, as
    /// is a value no literal writes (a vector, JSON, bytes, `None`).
    pub(super) fn literal_of_value(
        &self,
        func: &str,
        param: &str,
        slot: SlotType,
        value: crate::ast::Value,
        shown: &str,
        at: Span,
    ) -> Result<Expr, String> {
        use crate::ast::Value;
        Ok(match value {
            Value::U64(v) => Expr::IntLit(v, at),
            Value::I64(v) if v >= 0 => Expr::IntLit(v.unsigned_abs(), at),
            Value::I64(v) => Expr::UnaryNeg(Box::new(Expr::IntLit(v.unsigned_abs(), at)), at),
            Value::F64(x) => Expr::FloatLit(x, at),
            Value::Str(text) => Expr::StringLit(text.to_string(), at),
            Value::Bool(b) if slot == SlotType::ConstBool => Expr::BoolLit(b, at),
            // A list a list parameter takes element by element: `const
            // w := [1, 7]` then `assert_one_of(x, w)`.
            ref list
                if list
                    .port_type()
                    .and_then(super::literal::element_type)
                    .is_some() =>
            {
                let serde_json::Value::Array(items) = list.to_json_value() else {
                    unreachable!("a list's JSON is an array");
                };
                let elements = items
                    .iter()
                    .map(|item| match item {
                        serde_json::Value::Number(n) => match (n.as_u64(), n.as_i64()) {
                            (Some(v), _) => Expr::IntLit(v, at),
                            (None, Some(v)) => {
                                Expr::UnaryNeg(Box::new(Expr::IntLit(v.unsigned_abs(), at)), at)
                            }
                            _ => Expr::FloatLit(n.as_f64().unwrap_or(f64::NAN), at),
                        },
                        serde_json::Value::String(s) => Expr::StringLit(s.clone(), at),
                        other => Expr::StringLit(other.to_string(), at),
                    })
                    .collect();
                Expr::ArrayLit(elements, at)
            }
            Value::Bool(b) => {
                return Err(format!(
                    "bad constant {func}: {param} expects {}, got bool {b} (`{shown}`)",
                    slot.type_name()
                ));
            }
            other => {
                return Err(format!(
                    "bad constant {func}: {param} expects {}, got {} (`{shown}`)",
                    slot.type_name(),
                    other.type_name()
                ));
            }
        })
    }

    /// What `expr`, an argument with no value fixed for the kernel's
    /// life, reads that changes while the kernel lives, and how: an
    /// input, which changes every cycle; an extern read directly, which
    /// a host may set at any time; a binding that is not a `const`; or a
    /// module, which is not folded. It names the `const` bindings it
    /// was reached through.
    fn unknown_constant_reason(&self, expr: &Expr) -> String {
        let mut via = Vec::new();
        self.unknown_read(expr, &mut via, 0)
            .unwrap_or_else(|| "does not fold to a value".to_string())
    }

    /// The first read of [`Self::unknown_constant_reason`] in `expr`,
    /// with `via` the `const` names that led to it.
    fn unknown_read(&self, expr: &Expr, via: &mut Vec<String>, depth: usize) -> Option<String> {
        // As deep as `with_consts_inlined` follows a chain of consts.
        const DEPTH: usize = 32;
        if depth > DEPTH {
            return Some("reads a chain of consts too deep to follow".to_string());
        }
        let through = |via: &[String]| match via {
            [] => String::new(),
            [one] => format!(" through the const `{one}`"),
            many => format!(
                " through the consts {}",
                many.iter()
                    .map(|n| format!("`{n}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        match expr {
            Expr::IntLit(..) | Expr::FloatLit(..) | Expr::BoolLit(..) => None,
            Expr::StringLit(text, _) if !text.contains('{') => None,
            Expr::StringLit(..) => Some(format!(
                "interpolates text{}, which is built per cycle",
                through(via)
            )),
            Expr::Ident(name, _) => {
                if let Some(bound) = self.const_exprs.get(name) {
                    via.push(name.clone());
                    let found = self.unknown_read(bound, via, depth + 1);
                    via.pop();
                    found
                } else if self.scope_externs.contains(name) {
                    // Read through a const, an extern is fixed when the
                    // kernel is initialized and never reaches here.
                    Some(format!(
                        "reads the extern `{name}`{}, which a host may set at any time; a \
                         `const` over it is fixed when the kernel is initialized",
                        through(via)
                    ))
                } else if self.input_names.contains(name) {
                    Some(format!(
                        "reads the input `{name}`{}, which changes every cycle",
                        through(via)
                    ))
                } else {
                    Some(format!(
                        "reads `{name}`{}, which is not a const",
                        through(via)
                    ))
                }
            }
            Expr::Call(call) if self.has_known_module(&call.func) => Some(format!(
                "calls the module `{}`{}, which is not folded when the program is built",
                call.func,
                through(via)
            )),
            Expr::Call(call) if registry::lookup(&call.func).is_none() => Some(format!(
                "calls `{}`{}, which is not a library node",
                call.func,
                through(via)
            )),
            Expr::Call(call) => call.args.iter().find_map(|arg| match arg {
                Arg::Positional(e) | Arg::Named(_, e) => self.unknown_read(e, via, depth),
            }),
            Expr::BinOp(l, _, r) => self
                .unknown_read(l, via, depth)
                .or_else(|| self.unknown_read(r, via, depth)),
            Expr::UnaryNeg(e, _) | Expr::UnaryBitNot(e, _) | Expr::Cast(e, _, _) => {
                self.unknown_read(e, via, depth)
            }
            Expr::ArrayLit(items, _) => items.iter().find_map(|e| self.unknown_read(e, via, depth)),
            other => Some(format!(
                "reads `{}`{}, which has no value fixed for the kernel's life",
                super::pprint::pp_expr(other),
                through(via)
            )),
        }
    }

    /// `func` (`u64_div`, `u64_mod`, `i64_div`, `i64_mod`, `f64_div` or
    /// `f64_mod`) of `dividend` by `divisor`, as the call of the node with a constant
    /// divisor when the divisor's value is known at compile time
    /// ([`Self::constant_value`]) and is a nonzero `u64`: `u64_div(x, 7)`
    /// and `x / 7` are `div(x, 7)`, `u64_mod(x, 7)` and `x % 7` are
    /// `mod(x, 7)`, and so is a division by a `const` bound to `7`, or to
    /// any expression that folds to it. Those cannot answer `None`, so a
    /// division by a constant pays no test for a zero it never has
    /// (none_semantics.md, "Nodes that answer None").
    ///
    /// A divisor known to be zero, the literal `0` or `0.0` or a `const`
    /// whose value is, has no quotient or remainder for any dividend, and
    /// is refused for all six. `None` for any other call, which is built
    /// as written.
    fn constant_divisor_call(
        &self,
        func: &str,
        dividend: &Expr,
        divisor: &Expr,
        span: Span,
    ) -> Result<Option<Expr>, String> {
        use crate::ast::Value;
        let (constant, what) = match func {
            "u64_div" => (Some("div"), "quotient"),
            "u64_mod" => (Some("mod"), "remainder"),
            "i64_div" | "f64_div" => (None, "quotient"),
            "i64_mod" | "f64_mod" => (None, "remainder"),
            _ => return Ok(None),
        };
        let Some(value) = self.constant_value(divisor) else {
            return Ok(None);
        };
        let zero = match value {
            Value::U64(v) => v == 0,
            Value::I64(v) => v == 0,
            Value::F64(v) => v == 0.0,
            _ => false,
        };
        if zero {
            let at = match expr_span(divisor) {
                Span { line: 0, .. } => span,
                s => s,
            };
            let named = match divisor {
                Expr::IntLit(..) | Expr::FloatLit(..) => "0".to_string(),
                other => format!("`{}`, which is 0,", super::pprint::pp_expr(other)),
            };
            return Err(format!(
                "line {}, col {}: {func} by the constant {named} has no answer for any \
                 input: a {what} by zero does not exist",
                at.line, at.col,
            ));
        }
        let (Some(constant), Value::U64(v)) = (constant, value) else {
            return Ok(None);
        };
        Ok(Some(Expr::Call(CallExpr {
            func: constant.to_string(),
            args: vec![
                Arg::Positional(dividend.clone()),
                Arg::Positional(Expr::IntLit(v, expr_span(divisor))),
            ],
            span,
        })))
    }
}

/// The source span of an expression, for diagnostics. `BinOp`
/// carries no span of its own (it's a desugaring node), so it
/// reports its first operand's, or `0:0` where neither operand has
/// one.
pub(super) fn expr_span(expr: &Expr) -> Span {
    match expr {
        Expr::IntLit(_, s)
        | Expr::FloatLit(_, s)
        | Expr::StringLit(_, s)
        | Expr::BoolLit(_, s)
        | Expr::Ident(_, s)
        | Expr::UnaryNeg(_, s)
        | Expr::UnaryBitNot(_, s)
        | Expr::ArrayLit(_, s)
        | Expr::Cast(_, _, s) => *s,
        Expr::For(source) => source.span,
        Expr::Call(c) => c.span,
        Expr::FieldAccess { span, .. } | Expr::Member { span, .. } | Expr::Hole { span, .. } => {
            *span
        }
        Expr::BinOp(lhs, _, rhs) => match expr_span(lhs) {
            Span { line: 0, .. } => expr_span(rhs),
            s => s,
        },
    }
}

/// The type of an operator's answer over a [`Family`] whose integer
/// forms answer a number: `u64`, `i64` or `f64`. An `Unmixable` pair is
/// typed `i64`, the type it has when its `u64` is a constant, and is
/// refused when it is built otherwise; a 128-bit operand is typed as
/// itself, and refused.
fn number_type(family: Family) -> PortType {
    match family {
        Family::Unsigned => PortType::U64,
        Family::Signed | Family::Unmixable { .. } => PortType::I64,
        Family::Float | Family::Other => PortType::F64,
        Family::Wide(t) => t,
    }
}

/// The type of `&`, `|`, `^`, `<<` or `>>` over a [`Family`] (other than
/// two `bool`s, which are the logic nodes): `u64` over unsigned
/// integers, `i64` over signed ones, and `u64` over a float or a value
/// with no number, whose wire the assembler then refuses at the `u64`
/// port, never reinterpreting a float's bits.
fn bitwise_type(family: Family) -> PortType {
    match family {
        Family::Signed | Family::Unmixable { .. } => PortType::I64,
        Family::Wide(t) => t,
        Family::Unsigned | Family::Float | Family::Other => PortType::U64,
    }
}

/// The type of `if(c, a, b)` over branches of types `a` and `b`
/// (polydat_grammar.md §7): `str` when either is, `bool` when both are,
/// the branches' type when both are one type with no number (JSON,
/// bytes, a list, …), and otherwise the family's number, `f64` beside a
/// float, `u64` over unsigned integers and `bool`s, `i64` over signed
/// ones; `u64` beside a value with no number, which the lowering
/// refuses.
pub(super) fn if_select_type(a: PortType, b: PortType) -> PortType {
    if a == PortType::Str || b == PortType::Str {
        return PortType::Str;
    }
    if a == PortType::Bool && b == PortType::Bool {
        return PortType::Bool;
    }
    if a == b && a.numeric_domain().is_none() {
        return a;
    }
    match family(a, b) {
        Family::Other => PortType::U64,
        f => number_type(f),
    }
}

/// The type `-x` has for an operand of type `ty` (polydat_grammar.md
/// §6.3): `f64` for a float, and for a value with no number, whose
/// wire the `f64` node's port converts or refuses; the 128-bit type
/// itself, which is refused; and `i64` for every integer and `bool`,
/// a `u64` among them, which is a constant `i64` holds or is refused.
fn neg_type(ty: PortType) -> PortType {
    if matches!(ty, PortType::U128 | PortType::I128) {
        ty
    } else if is_float(ty) || ty.numeric_domain().is_none() {
        PortType::F64
    } else {
        PortType::I64
    }
}

/// The type `!x` has for an operand of type `ty` (polydat_grammar.md
/// §6.3): a `u64` for an unsigned integer, an `i64` for a signed one,
/// both bitwise; a `bool` for every other type, whose `!` is the
/// negation of its truth. A 128-bit integer has no `!`, and is
/// answered here as a `bool` only so that inference goes on; its
/// lowering refuses it.
fn not_type(ty: PortType) -> PortType {
    if is_unsigned_word(ty) {
        PortType::U64
    } else if is_signed_word(ty) {
        PortType::I64
    } else {
        PortType::Bool
    }
}

/// Flatten an `+`-tree of Str operands into a single sequence.
///
/// `"a" + b + "c"` parses as `BinOp(BinOp("a", +, b), +, "c")`; this
/// walks the left/right spines and emits each leaf so the str_concat
/// desugar can produce a single variadic node instead of a chain of
/// 2-arg concats.
fn flatten_str_add(expr: &Expr, out: &mut Vec<Expr>) {
    match expr {
        Expr::BinOp(l, BinOpKind::Add, r) => {
            flatten_str_add(l, out);
            flatten_str_add(r, out);
        }
        _ => out.push(expr.clone()),
    }
}

/// The argument of `call` that fills its parameter `i` of `params`: the
/// `i`th positional argument, or else the argument named for it. A
/// pass-through's output is of this argument's type
/// ([`registry::OutputType::SameAsInput`]).
fn same_as_input_arg<'e>(
    call: &'e CallExpr,
    params: &[crate::dsl::registry::ParamSpec],
    i: usize,
) -> Option<&'e Expr> {
    let name = params.get(i)?.name;
    let positional = call
        .args
        .iter()
        .filter_map(|arg| match arg {
            Arg::Positional(e) => Some(e),
            Arg::Named(..) => None,
        })
        .nth(i);
    positional.or_else(|| {
        call.args.iter().find_map(|arg| match arg {
            Arg::Named(n, e) if n == name => Some(e),
            _ => None,
        })
    })
}

/// Infer the output `PortType` of an expression without compiling it.
///
/// Uses heuristics to infer the output port type (u64, f64, str, a
/// cast's target, `Ext` for a `for` producer, a registered function's
/// `output_port`). This drives type-aware operator dispatch: an
/// operator takes the form of its operands' [`Family`], `u64_mul` over
/// unsigned integers and `bool`s, `i64_mul` over signed integers,
/// `f64_mul` beside a float (polydat_grammar.md §6.2), and the type
/// inferred for it is that form's answer.
///
/// A name a binding reads is typed by its declaration, which the
/// compiler lowers before any reader (`compile::forward_reads`); a call
/// whose function the registry does not type, and a name no statement
/// declares, which the assembler refuses later, answer `PortType::U64`.
///
/// A call is typed as the lowering builds it: `if(…)` as the library's
/// select, whatever the program names a module; any other name the
/// program's own module takes ([`Compiler::has_known_module`]) as the
/// module's declared output (an untyped output, a compatibility
/// module's, as `u64`), so a module `min` or `sin` is typed as itself
/// and not as the library node of its name; and otherwise by the
/// registry, a variadic overload such as `min` by its arguments'
/// family ([`registry::Overload::variadic`]), and a pass-through whose
/// output is of its argument's type (`default_or`, `log_info`,
/// [`registry::OutputType::SameAsInput`]) by that argument's type.
pub(super) fn infer_expr_type(
    expr: &Expr,
    asm: &PolydatAssembler,
    compiler: &Compiler,
) -> PortType {
    let input_names = &compiler.input_names;
    match expr {
        Expr::IntLit(_, _) => PortType::U64,
        Expr::FloatLit(_, _) => PortType::F64,
        Expr::StringLit(_, _) => PortType::Str,
        Expr::BoolLit(_, _) => PortType::Bool,
        // A cast's type is its target (polydat_grammar.md §10).
        Expr::Cast(_, ty, _) => *ty,
        Expr::For(_) => PortType::Ext,
        Expr::Ident(name, _) => {
            // An input's declared type. Coordinate inputs are u64, but
            // an `f64` / `str` extern carries its declared type — must
            // NOT be U64-defaulted, or an `f64` extern in a comparison
            // (e.g. `error_rate > 0.1`) gets spuriously ToF64-widened
            // (polydat_grammar.md §7). Fall back to u64 for inputs with no
            // recorded type (e.g. coordinate inputs).
            if input_names.contains(name) {
                return asm.input_type(name).unwrap_or(PortType::U64);
            }
            // Check if it's a known binding — look up output type from assembler.
            asm.output_type(name).unwrap_or(PortType::U64)
        }
        // `if(c, a, b)` has the type of the select it lowers to
        // ([`if_select_type`]).
        Expr::Call(call) if call.func == "if" && call.args.len() == 3 => {
            let branch = |i: usize| match &call.args[i] {
                Arg::Positional(e) | Arg::Named(_, e) => infer_expr_type(e, asm, compiler),
            };
            if_select_type(branch(1), branch(2))
        }
        // A fold answers its accumulator (comprehension_forms.md
        // §9.5.5).
        Expr::Call(call) if compiler.is_fold(call) => compiler.fold_value_type(call, asm),
        // A call of a function parameter answers its declared result
        // (module_system.md §8).
        Expr::Call(call) if compiler.is_function(&call.func) => {
            match compiler.function_result(&call.func) {
                Some(super::records::Shape::Value(t)) => *t,
                _ => PortType::U64,
            }
        }
        // A module the program names takes the call before the
        // registry does, as the lowering gives it the call.
        Expr::Call(call) if compiler.has_known_module(&call.func) => compiler
            .module_output_type(&call.func)
            .unwrap_or(PortType::U64),
        // A variadic overload (`min`, `max`) has the type of its
        // arguments' family's form, the form the lowering builds; a
        // `u64` beside a signed integer is the `i64` form, which it is
        // when the `u64` is a constant `i64` holds, and is refused when
        // it is built otherwise.
        Expr::Call(call)
            if !call.args.is_empty()
                && crate::dsl::registry::overload(&call.func).is_some_and(|o| o.variadic) =>
        {
            let types: Vec<PortType> = call
                .args
                .iter()
                .map(|arg| match arg {
                    Arg::Positional(e) | Arg::Named(_, e) => infer_expr_type(e, asm, compiler),
                })
                .collect();
            let family = match Family::of(&types) {
                Family::Unmixable { .. } => Family::Signed,
                f => f,
            };
            let overload = crate::dsl::registry::overload(&call.func).expect("matched above");
            crate::dsl::registry::lookup(overload.family_form(family))
                .and_then(|sig| sig.output_port)
                .unwrap_or_else(|| number_type(family))
        }
        Expr::Call(call) => {
            // The registry is the source of truth: macro-registered
            // functions carry their return port statically
            // (FuncSig::output_port). The name heuristic below is
            // only the fallback for hand registrations without one
            // — it rotted silently as f64-returning functions were
            // added (vec_dot et al. inferred as U64, lowering
            // `vec_dot(..) * x` to u64_mul and failing resolve). An
            // overloaded name answers for the form its arguments'
            // wire arguments' types resolve it to.
            let f = match crate::dsl::registry::overload(&call.func) {
                Some(overload) => {
                    let params =
                        crate::dsl::registry::lookup(&call.func).map_or(&[][..], |sig| sig.params);
                    let wire_types: Vec<PortType> = call
                        .args
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| params.get(*i).is_none_or(|p| p.slot_type.is_wire()))
                        .map(|(_, arg)| match arg {
                            Arg::Positional(e) | Arg::Named(_, e) => {
                                infer_expr_type(e, asm, compiler)
                            }
                        })
                        .collect();
                    overload
                        .resolve(&wire_types)
                        .unwrap_or(overload.forms[0].func)
                }
                None => call.func.as_str(),
            };
            let sig = crate::dsl::registry::lookup(f);
            if let Some(port) = sig.and_then(|sig| sig.output_port) {
                return port;
            }
            // A pass-through (`default_or`, `log_info`) answers the
            // type of the argument it hands on, so
            // `default_or(vec_mean(s), 0.0) * k` is an `f64` product.
            if let Some(sig) = sig
                && let crate::dsl::registry::OutputType::SameAsInput(i) = sig.output_type
                && let Some(arg) = same_as_input_arg(call, sig.params, i)
            {
                return infer_expr_type(arg, asm, compiler);
            }
            // Heuristic based on function name prefix/membership.
            if f.starts_with("f64_")
                || f.starts_with("to_f64")
                || [
                    "sin",
                    "cos",
                    "tan",
                    "asin",
                    "acos",
                    "atan",
                    "atan2",
                    "sqrt",
                    "abs_f64",
                    "ln",
                    "exp",
                    "pow",
                    "lerp",
                    "scale_range",
                    "unit_interval",
                    "clamp_f64",
                    "quantize",
                    "discretize",
                    "f64_mod",
                    "icd_normal",
                    "icd_uniform",
                ]
                .contains(&f)
            {
                PortType::F64
            } else {
                PortType::U64
            }
        }
        Expr::BinOp(lhs, op, rhs) => {
            match op {
                // `&`, `|` and `^` between two `bool`s are the logic
                // nodes, a `bool`; over other integers the `u64` or
                // the `i64` nodes by their family, and the `u64` nodes
                // over anything else, which the assembler refuses.
                BinOpKind::BitAnd | BinOpKind::BitOr | BinOpKind::BitXor => {
                    let lt = infer_expr_type(lhs, asm, compiler);
                    let rt = infer_expr_type(rhs, asm, compiler);
                    if lt == PortType::Bool && rt == PortType::Bool {
                        PortType::Bool
                    } else {
                        bitwise_type(family(lt, rt))
                    }
                }
                // A shift has the family of the value it shifts.
                BinOpKind::Shl | BinOpKind::Shr => {
                    let lt = infer_expr_type(lhs, asm, compiler);
                    bitwise_type(family(lt, PortType::U64))
                }
                BinOpKind::Pow => PortType::F64,
                // A comparison is a `bool` whatever its operands' types
                // (polydat_grammar.md §7); the desugar in
                // compile_binding picks the node by those types.
                BinOpKind::Eq
                | BinOpKind::Ne
                | BinOpKind::Lt
                | BinOpKind::Gt
                | BinOpKind::Le
                | BinOpKind::Ge => PortType::Bool,
                // Logical `&&` / `||` are a `bool`, like comparisons.
                BinOpKind::And | BinOpKind::Or => PortType::Bool,
                _ => {
                    let lt = infer_expr_type(lhs, asm, compiler);
                    let rt = infer_expr_type(rhs, asm, compiler);
                    if matches!(op, BinOpKind::Add) && (lt == PortType::Str || rt == PortType::Str)
                    {
                        PortType::Str
                    } else {
                        number_type(family(lt, rt))
                    }
                }
            }
        }
        Expr::UnaryNeg(inner, _) => neg_type(infer_expr_type(inner, asm, compiler)),
        Expr::UnaryBitNot(inner, _) => not_type(infer_expr_type(inner, asm, compiler)),
        // A list literal is the list of its elements' type
        // (polydat_grammar.md §2.5); one with none is refused when it
        // is lowered.
        Expr::ArrayLit(elements, span) => super::literal::ListLiteral::of(elements, *span)
            .ok()
            .and_then(|l| l.natural_type())
            .unwrap_or(PortType::U64),
        Expr::FieldAccess { source, field, .. } => {
            // A member of a record is the type of the wire it is on;
            // any other dotted name the wire it flattens to.
            if let Some(t) = compiler.record_member_type(source, field, asm) {
                return t;
            }
            let wire_name = format!("{source}__{field}");
            asm.output_type(&wire_name)
                .or_else(|| asm.input_type(&wire_name))
                .unwrap_or(PortType::U64)
        }
        // A member of a record expression has its member's type
        // (type_system.md §8).
        Expr::Member { base, member, .. } => match compiler
            .record_type_of(base)
            .and_then(|r| r.member(member).cloned())
        {
            Some(super::records::Shape::Value(t)) => t,
            _ => PortType::U64,
        },
        // A hole is no value (polydat_grammar.md §8.4); it is refused
        // before anything reads its type.
        Expr::Hole { .. } => PortType::Dyn,
    }
}

/// An operator as source writes it, for a refusal.
fn op_text(op: BinOpKind) -> &'static str {
    match op {
        BinOpKind::Add => "+",
        BinOpKind::Sub => "-",
        BinOpKind::Mul => "*",
        BinOpKind::Div => "/",
        BinOpKind::Mod => "%",
        BinOpKind::Pow => "**",
        BinOpKind::BitAnd => "&",
        BinOpKind::BitOr => "|",
        BinOpKind::BitXor => "^",
        BinOpKind::Shl => "<<",
        BinOpKind::Shr => ">>",
        BinOpKind::Eq => "==",
        BinOpKind::Ne => "!=",
        BinOpKind::Lt => "<",
        BinOpKind::Gt => ">",
        BinOpKind::Le => "<=",
        BinOpKind::Ge => ">=",
        BinOpKind::And => "&&",
        BinOpKind::Or => "||",
    }
}

/// The role an operand of `op` has, for the refusal of a record there
/// (type_system.md §8).
fn operand_role(op: BinOpKind) -> ScalarRole<'static> {
    match op {
        BinOpKind::And | BinOpKind::Or => ScalarRole::Logic(op_text(op)),
        BinOpKind::Eq
        | BinOpKind::Ne
        | BinOpKind::Lt
        | BinOpKind::Gt
        | BinOpKind::Le
        | BinOpKind::Ge => ScalarRole::Compared(op_text(op)),
        _ => ScalarRole::Operand(op_text(op)),
    }
}

impl Compiler {
    /// Compile one binding statement into the assembler.
    ///
    /// `targets` are the LHS names, `value` is the RHS expression.
    /// Single-target bindings produce a single node.  Multi-target
    /// bindings (destructuring) produce an internal node plus one
    /// `Identity` node per target that fans out each output port.
    pub(super) fn compile_binding(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        value: &Expr,
    ) -> Result<(), String> {
        // Track the LHS as the "current binding" so anon_name() prefixes
        // intermediate node names with it. Saved/restored so nested
        // recursive calls (e.g. the `if` desugar that re-enters
        // compile_binding) keep the outer binding visible.
        let prior_binding = self.current_binding.take();
        self.current_binding = targets.first().cloned().or(prior_binding.clone());
        // The binding joins the chain every factory's build context
        // carries; a desugar that re-enters with the same target does
        // not add it twice.
        let pushed = match targets.first() {
            Some(t) if self.binding_chain.last() != Some(t) => {
                self.binding_chain.push(t.clone());
                true
            }
            _ => false,
        };
        // A node the compiler names for a part of an expression is
        // labelled with what the program wrote there, so a refusal of
        // one of its inputs never names the made-up node; a call's own
        // lowering labels it the same way ([`super::call::expr_label`]).
        if let [target] = targets
            && !super::call::is_written(target)
        {
            let label = super::call::expr_label(&super::pprint::pp_expr(value), expr_span(value));
            asm.label_call(target, label);
        }
        let result = self.compile_binding_inner(asm, targets, value);
        if pushed {
            self.binding_chain.pop();
        }
        self.current_binding = prior_binding;
        result
    }

    fn compile_binding_inner(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        value: &Expr,
    ) -> Result<(), String> {
        // A record expression that is a name or a member (type_system.md
        // §8) binds the record it is, or destructures it by position. A
        // call answering a record binds through its node or module, and
        // an `if` over records member by member, below.
        if !matches!(value, Expr::Call(_)) && self.record_type_of(value).is_some() {
            let record = self.compile_record(asm, value)?;
            if let [target] = targets {
                return self.bind_record(asm, target, &record);
            }
            let shown = super::pprint::pp_expr(value);
            return self.destructure_record(asm, targets, &record, &shown, expr_span(value));
        }
        match value {
            Expr::Call(call) => {
                // A call with a hole is a function, which no binding
                // holds (module_system.md §8).
                self.refuse_hole_call(call)?;
                // A quotient or remainder by a divisor known at compile
                // time is the node with a constant divisor, which cannot
                // answer `None`.
                if !self.has_known_module(&call.func)
                    && let [Arg::Positional(dividend), Arg::Positional(divisor)] =
                        call.args.as_slice()
                    && let Some(specialized) =
                        self.constant_divisor_call(&call.func, dividend, divisor, call.span)?
                {
                    return self.compile_binding_inner(asm, targets, &specialized);
                }
                // `if(cond, a, b)` is a compiler intrinsic — desugar
                // to `select_u64`, `select_f64`, `select_str` or
                // `select_bool` by the inferred types of the two
                // branches. Mismatched branch types are widened: a u64
                // branch goes through `to_f64` when the other branch is
                // f64, and a `bool` branch reaches a number's select
                // through the catalog's exact widening when the other
                // branch is a number. Both branches always
                // evaluate (no short-circuit); see polydat_grammar.md
                // §7.1 for the rationale. The select is the library's
                // node whatever the program names a module, so an
                // author's module cannot take an `if`'s place.
                if call.func == "if" {
                    let params = ["cond", "then", "else"].map(|name| super::call_args::Param {
                        name,
                        required: true,
                        default: None,
                    });
                    let matched = super::call_args::match_args(
                        "if", call.span, &params, false, false, &call.args,
                    )?;
                    let arg = |i: usize| matched[i].expect("`match_args` fills every required one");
                    self.one_value(arg(0), ScalarRole::Condition)?;
                    // Over two records of one type, the select is one per
                    // member (type_system.md §8).
                    let records = (self.record_type_of(arg(1)), self.record_type_of(arg(2)));
                    if records.0.is_some() || records.1.is_some() {
                        return self.compile_record_select(
                            asm,
                            targets,
                            value,
                            [arg(0), arg(1), arg(2)],
                            records,
                        );
                    }
                    // The condition reads by the one truth rule
                    // (polydat_grammar.md §7.2): an unsigned integer
                    // or a `bool` goes to the select as written, and
                    // the select's overload takes the form for it.
                    let cond_type = infer_expr_type(arg(0), asm, self);
                    let a_type = infer_expr_type(arg(1), asm, self);
                    let b_type = infer_expr_type(arg(2), asm, self);
                    // The select is the one of the branches' type
                    // ([`if_select_type`]): `str` when either branch is
                    // (the other converts to text at wire resolution),
                    // `bool` when both are, so `if(c, x > 1, y > 2)` is a
                    // truth value, and otherwise the number of the
                    // branches' family, as an arithmetic operator's:
                    // `f64` beside a float, `u64` over unsigned integers
                    // and `bool`s, `i64` over signed integers.
                    let select_type = if_select_type(a_type, b_type);
                    // Two branches of one type with no number (JSON,
                    // bytes, a list, …) are the select that carries the
                    // value as it is, over the condition's truth.
                    if select_type.numeric_domain().is_none() && select_type != PortType::Str {
                        let cond = self.compile_truth(asm, arg(0), cond_type, true)?;
                        let a = self.compile_binop_operand(asm, arg(1))?;
                        let b = self.compile_binop_operand(asm, arg(2))?;
                        return self.add_builtin(
                            asm,
                            &targets[0],
                            "select_value",
                            vec![cond, a, b],
                        );
                    }
                    let family = if matches!(select_type, PortType::Str | PortType::Bool) {
                        Family::Other
                    } else {
                        self.family_of(arg(1), arg(2), a_type, b_type)
                    };
                    if family == Family::Other && select_type == PortType::U64 {
                        return Err(format!(
                            "line {}, col {}: `{}`: its branches are a {} and a {}, which have \
                             no type in common; convert one to the other's type",
                            call.span.line,
                            call.span.col,
                            super::pprint::pp_expr(value),
                            a_type.to_keyword(),
                            b_type.to_keyword()
                        ));
                    }
                    let shown = || super::pprint::pp_expr(value);
                    self.refuse_family(family, &shown, call.span)?;
                    let cond = self.compile_truth(asm, arg(0), cond_type, false)?;
                    let a = self.family_operand(asm, arg(1), a_type, family)?;
                    let b = self.family_operand(asm, arg(2), b_type, family)?;
                    let func_name = match (select_type, family) {
                        (PortType::Str, _) => "select_str",
                        (PortType::Bool, _) => "select_bool",
                        (_, Family::Float) => "select_f64",
                        (_, Family::Signed) => "select_i64",
                        _ => "select_u64",
                    };
                    self.add_builtin(asm, &targets[0], func_name, vec![cond, a, b])?;
                    return Ok(());
                }

                // `min` and `max` build the form of their arguments'
                // family, as an operator does (polydat_grammar.md §6.2):
                // `min_u64` over unsigned integers and `bool`s, `min_i64`
                // over integers `i64` holds with one signed, `min_f64`
                // beside a float; a `u64` beside a signed integer that
                // is not a constant `i64` holds, and a 128-bit integer,
                // are refused. A module the program names `min` is its.
                if let Some(overload) = registry::overload(&call.func).filter(|o| o.variadic)
                    && !self.has_known_module(&call.func)
                {
                    if call.args.is_empty() {
                        return Err(format!(
                            "line {}, col {}: `{}` takes at least 1 argument, and got 0",
                            call.span.line, call.span.col, call.func
                        ));
                    }
                    let params: Vec<super::call_args::Param<'_>> = registry::lookup(&call.func)
                        .map(|sig| sig.params)
                        .unwrap_or_default()
                        .iter()
                        .map(|p| super::call_args::Param {
                            name: p.name,
                            required: false,
                            default: None,
                        })
                        .collect();
                    let matched = super::call_args::match_args(
                        &call.func, call.span, &params, true, false, &call.args,
                    )?;
                    let operands: Vec<(&Expr, PortType)> = matched
                        .into_iter()
                        .flatten()
                        .map(|e| (e, infer_expr_type(e, asm, self)))
                        .collect();
                    let family = self.family_of_all(&operands);
                    let shown = || super::pprint::pp_expr(value);
                    self.refuse_family(family, &shown, call.span)?;
                    let form = overload.family_form(family);
                    let mut wires = Vec::with_capacity(operands.len());
                    for (e, ty) in operands {
                        wires.push(self.family_operand(asm, e, ty, family)?);
                    }
                    return self.add_builtin(asm, &targets[0], form, wires);
                }

                return self.compile_call(asm, targets, call);
            }
            Expr::StringLit(s, _) => {
                // String interpolation: "{code}-{seq}" desugars to a
                // string template node. Same disambiguation rule as
                // `nbrs_workload::bindpoints::is_literal_content` —
                // a `{...}` whose body starts with a quote (`'` or
                // `"`) is literal content (e.g. CQL map literal
                // `{'class': 'SimpleStrategy'}`, JSON object
                // `{"a": 1}`), not a bind point. When ALL `{...}`
                // placeholders in the string are literal-content,
                // emit the whole string as a `ConstStr` — no
                // interpolation, no wire wiring.
                let has_braces = s.contains('{') && s.contains('}');
                let any_real_placeholder = has_braces && string_lit_has_real_placeholder(s);
                if any_real_placeholder {
                    // Parse bind points
                    let mut bind_names = Vec::new();
                    let mut i = 0;
                    let chars: Vec<char> = s.chars().collect();
                    while i < chars.len() {
                        if chars[i] == '{' {
                            i += 1;
                            let start = i;
                            while i < chars.len() && chars[i] != '}' {
                                i += 1;
                            }
                            let body: String = chars[start..i].iter().collect();
                            // Skip literal-content `{...}` (matches
                            // `is_literal_content`); they stay as
                            // text in the format string.
                            let trimmed = body.trim();
                            if !trimmed.starts_with('\'')
                                && !trimmed.starts_with('"')
                                && !bind_names.contains(&body)
                            {
                                bind_names.push(body);
                            }
                            i += 1;
                        } else {
                            i += 1;
                        }
                    }

                    // For now, use a Printf node with U64ToString adapters
                    // This is a simplified desugar — a full implementation
                    // would handle mixed types.
                    let wire_refs: Vec<WireRef> = bind_names
                        .iter()
                        .map(|n| {
                            if self.input_names.contains(n) {
                                WireRef::input(n)
                            } else {
                                WireRef::node(n)
                            }
                        })
                        .collect();

                    // Build format string. Real placeholders
                    // collapse to `{}`; literal-content `{...}`
                    // (CQL map / JSON object) reproduces verbatim
                    // so the printf output preserves the braces.
                    let mut fmt_str = String::new();
                    let mut ci = 0;
                    while ci < chars.len() {
                        if chars[ci] == '{' {
                            let body_start = ci + 1;
                            let mut body_end = body_start;
                            while body_end < chars.len() && chars[body_end] != '}' {
                                body_end += 1;
                            }
                            let body: String = chars[body_start..body_end].iter().collect();
                            let trimmed = body.trim();
                            if trimmed.starts_with('\'') || trimmed.starts_with('"') {
                                // Literal content — keep as-is.
                                fmt_str.push('{');
                                fmt_str.push_str(&body);
                                if body_end < chars.len() {
                                    fmt_str.push('}');
                                }
                            } else {
                                fmt_str.push_str("{}");
                            }
                            ci = body_end + 1;
                        } else {
                            fmt_str.push(chars[ci]);
                            ci += 1;
                        }
                    }

                    // Each input is read by the type of the wire that
                    // feeds it (`printf`'s `&[DeclaredValue]` list), so
                    // the node is built with those types, as the
                    // registry's build closure builds it.
                    let parts_types: Vec<PortType> = wire_refs
                        .iter()
                        .map(|w| asm.wire_type(w).unwrap_or(PortType::Dyn))
                        .collect();
                    let node =
                        Box::new(Printf::new(fmt_str.clone(), parts_types, bind_names.len()));
                    let name = &targets[0];
                    asm.add_node(name, node, wire_refs);
                    self.all_names.push(name.clone());
                } else {
                    // Plain string constant
                    let name = &targets[0];
                    asm.add_node(name, Box::new(ConstStr::new(s.clone())), vec![]);
                    self.all_names.push(name.clone());
                }
            }
            Expr::Member { .. } => {
                // A member of a record expression that is one value: the
                // target reads its wire (type_system.md §8).
                let wire = self.member_value_wire(asm, value)?;
                let name = &targets[0];
                let port_type = asm.wire_type(&wire).unwrap_or(PortType::U64);
                asm.add_node(
                    name,
                    Box::new(PortPassthrough::new(name, port_type)),
                    vec![wire],
                );
                self.all_names.push(name.clone());
            }
            Expr::Ident(id, _) => {
                // Simple alias: target := source. The passthrough's
                // port type is inferred from the source wire so an
                // f64 / bool / json alias doesn't clash with
                // Identity's hardcoded u64 ports. Falls back to u64
                // when the type can't be resolved at this point, as
                // Identity does for an unknown source.
                let name = &targets[0];
                let wire = if self.input_names.contains(id) {
                    WireRef::input(id)
                } else {
                    WireRef::node(id)
                };
                let src_type = asm.wire_type(&wire).unwrap_or(PortType::U64);
                if src_type == PortType::U64 {
                    asm.add_node(
                        name,
                        Box::new(Identity::new(crate::ast::PortType::U64)),
                        vec![wire],
                    );
                } else {
                    asm.add_node(
                        name,
                        Box::new(PortPassthrough::new(name, src_type)),
                        vec![wire],
                    );
                }
                self.all_names.push(name.clone());
            }
            Expr::IntLit(v, _) => {
                let name = &targets[0];
                asm.add_node(name, Box::new(ConstU64::new(*v)), vec![]);
                self.all_names.push(name.clone());
            }
            Expr::BoolLit(b, _) => {
                let name = &targets[0];
                asm.add_node(name, Box::new(ConstBool::new(*b)), vec![]);
                self.all_names.push(name.clone());
            }
            Expr::FloatLit(v, _) => {
                let name = &targets[0];
                asm.add_node(name, Box::new(ConstF64::new(*v)), vec![]);
                self.all_names.push(name.clone());
            }
            Expr::BinOp(lhs, op, rhs) => {
                // A record is no operand (type_system.md §8).
                self.one_value(lhs, operand_role(*op))?;
                self.one_value(rhs, operand_role(*op))?;
                // Desugar an infix operator to the library node of its
                // operands' types (polydat_grammar.md §6.2, §7).
                let lhs_type = infer_expr_type(lhs, asm, self);
                let rhs_type = infer_expr_type(rhs, asm, self);

                // Str + anything → str_concat. Either side being Str
                // routes the `+` operator to the variadic concat node.
                // Adjacent Str+ operations are flattened so
                // `"a" + b + "c"` lowers to a single
                // `str_concat("a", b, "c")` call.
                if matches!(op, BinOpKind::Add)
                    && (lhs_type == PortType::Str || rhs_type == PortType::Str)
                {
                    let mut operands: Vec<Expr> = Vec::new();
                    flatten_str_add(lhs, &mut operands);
                    flatten_str_add(rhs, &mut operands);
                    let mut wire_refs = Vec::with_capacity(operands.len());
                    for operand in &operands {
                        wire_refs.push(self.compile_binop_operand(asm, operand)?);
                    }
                    let wire_types: Vec<PortType> = wire_refs
                        .iter()
                        .map(|w| asm.wire_type(w).unwrap_or(PortType::U64))
                        .collect();
                    let node = build_node(
                        &self.build_context(),
                        "str_concat",
                        &wire_refs,
                        &wire_types,
                        &[],
                    )?;
                    let name = &targets[0];
                    asm.add_node(name, node, wire_refs);
                    self.all_names.push(name.clone());
                    return Ok(());
                }

                // Eager logical `&&` / `||` (polydat_grammar.md §7). Each
                // operand is read for its truth, a `bool`, by the one
                // truth rule (§7.2, [`Self::compile_truth`]), and the two
                // are combined by `bool_and` / `bool_or`. Both operands
                // evaluate (eager; short-circuit is a deferred
                // optimisation).
                if matches!(op, BinOpKind::And | BinOpKind::Or) {
                    let wa = self.compile_truth(asm, lhs, lhs_type, true)?;
                    let wb = self.compile_truth(asm, rhs, rhs_type, true)?;
                    let func = if matches!(op, BinOpKind::And) {
                        "bool_and"
                    } else {
                        "bool_or"
                    };
                    return self.add_builtin(asm, &targets[0], func, vec![wa, wb]);
                }

                // A comparison reads its operands by the one table of
                // polydat_grammar.md §7: two numbers go on to the
                // family's node below, every other pair is lowered or
                // refused here.
                if matches!(
                    op,
                    BinOpKind::Eq
                        | BinOpKind::Ne
                        | BinOpKind::Lt
                        | BinOpKind::Gt
                        | BinOpKind::Le
                        | BinOpKind::Ge
                ) && self.compile_kind_comparison(
                    asm,
                    &targets[0],
                    value,
                    lhs,
                    *op,
                    rhs,
                    lhs_type,
                    rhs_type,
                )? {
                    return Ok(());
                }

                // Between two `bool`s, `&`, `|` and `^` are the logic
                // nodes, which answer a `bool` and run as the same
                // integer instruction the `u64` node would.
                if lhs_type == PortType::Bool && rhs_type == PortType::Bool {
                    let func = match op {
                        BinOpKind::BitAnd => Some("bool_and"),
                        BinOpKind::BitOr => Some("bool_or"),
                        BinOpKind::BitXor => Some("bool_xor"),
                        _ => None,
                    };
                    if let Some(func) = func {
                        let wa = self.compile_binop_operand(asm, lhs)?;
                        let wb = self.compile_binop_operand(asm, rhs)?;
                        return self.add_builtin(asm, &targets[0], func, vec![wa, wb]);
                    }
                }

                // Every other operator takes the form of its operands'
                // family (polydat_grammar.md §6.2, [`Family`]): the
                // `u64_*` node over unsigned integers and `bool`s, the
                // `i64_*` node over signed integers, the `f64_*` node
                // beside a float. A `bool` is the number `0` or `1`
                // (type_system.md §1.4), and every integer operand
                // reaches its node's port through the catalog's exact
                // widening, a copy of its word; a `u64` beside a float
                // is widened by the operator's own `to_f64`, and a `u64`
                // constant beside a signed integer by `to_i64`. A shift
                // is of the family of the value it shifts, by an
                // unsigned count.
                let shown = || super::pprint::pp_expr(value);
                let at = match expr_span(lhs) {
                    Span { line: 0, .. } => expr_span(rhs),
                    s => s,
                };
                let family = match op {
                    BinOpKind::Shl | BinOpKind::Shr => match family(lhs_type, PortType::U64) {
                        Family::Unmixable { .. } => Family::Signed,
                        Family::Float | Family::Other => Family::Unsigned,
                        f => f,
                    },
                    BinOpKind::Pow => Family::Float,
                    _ => self.family_of(lhs, rhs, lhs_type, rhs_type),
                };
                self.refuse_family(family, &shown, at)?;
                let form = |unsigned: &'static str, signed: &'static str, float: &'static str| {
                    match family {
                        Family::Signed => signed,
                        Family::Float => float,
                        _ => unsigned,
                    }
                };
                // Arithmetic over a value with no number is the `f64`
                // form, whose port converts the wire through the catalog
                // or refuses it.
                let arith = |unsigned: &'static str, signed: &'static str, float: &'static str| {
                    match family {
                        Family::Other => float,
                        _ => form(unsigned, signed, float),
                    }
                };
                let func_name = match op {
                    BinOpKind::Add => arith("u64_add", "i64_add", "f64_add"),
                    BinOpKind::Sub => arith("u64_sub", "i64_sub", "f64_sub"),
                    BinOpKind::Mul => arith("u64_mul", "i64_mul", "f64_mul"),
                    BinOpKind::Div => arith("u64_div", "i64_div", "f64_div"),
                    BinOpKind::Mod => arith("u64_mod", "i64_mod", "f64_mod"),
                    BinOpKind::Pow => "pow",
                    // A float or a value with no number goes to the
                    // `u64` node, whose port refuses its wire by both
                    // types: never a reinterpretation of a float's bits.
                    BinOpKind::BitAnd => form("u64_and", "i64_and", "u64_and"),
                    BinOpKind::BitOr => form("u64_or", "i64_or", "u64_or"),
                    BinOpKind::BitXor => form("u64_xor", "i64_xor", "u64_xor"),
                    BinOpKind::Shl => form("u64_shl", "i64_shl", "u64_shl"),
                    BinOpKind::Shr => form("u64_shr", "i64_shr", "u64_shr"),
                    BinOpKind::Eq
                    | BinOpKind::Ne
                    | BinOpKind::Lt
                    | BinOpKind::Gt
                    | BinOpKind::Le
                    | BinOpKind::Ge => {
                        // Two numbers, or a `bool` ordered beside one,
                        // the only comparisons that reach here
                        // ([`Self::compile_kind_comparison`]).
                        let (u, i, f) = match op {
                            BinOpKind::Eq => ("u64_eq", "i64_eq", "f64_eq"),
                            BinOpKind::Ne => ("u64_ne", "i64_ne", "f64_ne"),
                            BinOpKind::Lt => ("u64_lt", "i64_lt", "f64_lt"),
                            BinOpKind::Gt => ("u64_gt", "i64_gt", "f64_gt"),
                            BinOpKind::Le => ("u64_le", "i64_le", "f64_le"),
                            _ => ("u64_ge", "i64_ge", "f64_ge"),
                        };
                        form(u, i, f)
                    }
                    BinOpKind::And | BinOpKind::Or => unreachable!(
                        "logical And/Or are desugared by the early-return \
                         truthiness path above and never reach the func-name \
                         dispatch"
                    ),
                };

                // A quotient or remainder by a divisor known at compile
                // time: a `u64` one by a nonzero constant is the node
                // with a constant divisor, which cannot answer `None`,
                // and one by zero is refused in every family.
                if let Some(specialized) = self.constant_divisor_call(func_name, lhs, rhs, at)? {
                    return self.compile_binding_inner(asm, targets, &specialized);
                }

                // Each operand reaches the node in the node's own family:
                // a `u64` is widened by `to_f64` for an `f64` node and by
                // `to_i64` for an `i64` one. A string comparison converts
                // its operands at wire resolution, and a `u64` node takes
                // its operands as they are, the assembler refusing a
                // float's wire.
                let operand_family = match func_name.split('_').next() {
                    Some("i64") => Family::Signed,
                    Some("f64" | "pow") => Family::Float,
                    Some("u64") => Family::Unsigned,
                    _ => Family::Other,
                };
                let lhs_final = self.family_operand(asm, lhs, lhs_type, operand_family)?;
                let rhs_final = match op {
                    // The count of a shift is a `u64` in either family.
                    BinOpKind::Shl | BinOpKind::Shr => self.compile_binop_operand(asm, rhs)?,
                    _ => self.family_operand(asm, rhs, rhs_type, operand_family)?,
                };
                self.add_builtin(asm, &targets[0], func_name, vec![lhs_final, rhs_final])?;
            }
            Expr::UnaryNeg(inner, span) => {
                self.one_value(inner, ScalarRole::Unary("-"))?;
                // `-x` by the operand's family (polydat_grammar.md
                // §6.3): `i64_neg` over an integer `i64` holds (a signed
                // one, an unsigned one of at most 32 bits, a `bool`, or
                // a `u64` constant `i64` holds, through `to_i64`);
                // refused over any other `u64` and over a 128-bit
                // integer; `f64_neg` over a float and a value with no
                // number.
                let ty = infer_expr_type(inner, asm, self);
                if neg_type(ty) == PortType::I64 {
                    let family = if held_by_i64(ty) || self.constant_fits_i64(inner) {
                        Family::Signed
                    } else {
                        return Err(format!(
                            "line {}, col {}: `{}` negates `{}`, a u64, and no integer type \
                             holds the negation of every u64. Convert it: `to_i64(x)` reads \
                             a `u64` as an `i64` and fails above `i64::MAX`; `x as f64` \
                             computes in `f64`.",
                            span.line,
                            span.col,
                            super::pprint::pp_expr(value),
                            super::pprint::pp_expr(inner),
                        ));
                    };
                    let wire = self.family_operand(asm, inner, ty, family)?;
                    return self.add_builtin(asm, &targets[0], "i64_neg", vec![wire]);
                }
                if neg_type(ty) != PortType::F64 {
                    let shown = || super::pprint::pp_expr(value);
                    return self.refuse_family(Family::Wide(ty), &shown, *span);
                }
                // A float, or a value with no number, whose wire the
                // `f64` port converts or refuses: `f64_neg`, which flips
                // the sign bit, so `-0.0` is `-0.0` and a NaN's sign
                // flips; a narrow float reaches it through its widening.
                let wire = self.compile_binop_operand(asm, inner)?;
                self.add_builtin(asm, &targets[0], "f64_neg", vec![wire])?;
            }
            Expr::UnaryBitNot(inner, span) => {
                self.one_value(inner, ScalarRole::Unary("!"))?;
                // `!x` by the operand's type (polydat_grammar.md §6.3):
                // bitwise NOT over an integer, `u64_not` over an
                // unsigned one and `i64_not` over a signed one; logical
                // negation, `bool_not`, over a `bool`; and over any
                // other type the negation of its truth: `x == 0.0` over
                // a float, `bool_not(truth(x))` over the rest.
                let ty = infer_expr_type(inner, asm, self);
                let name = &targets[0];
                if is_unsigned_word(ty) || is_signed_word(ty) || ty == PortType::Bool {
                    let func = if ty == PortType::Bool {
                        "bool_not"
                    } else if is_unsigned_word(ty) {
                        "u64_not"
                    } else {
                        "i64_not"
                    };
                    let wire = self.compile_binop_operand(asm, inner)?;
                    return self.add_builtin(asm, name, func, vec![wire]);
                }
                if matches!(ty, PortType::U128 | PortType::I128) {
                    return Err(format!(
                        "line {}, col {}: `!` over a {} has no node: a 128-bit integer \
                         has no bitwise NOT. Compare it, `x == 0`, for the negation \
                         of its truth.",
                        span.line,
                        span.col,
                        ty.to_keyword()
                    ));
                }
                if matches!(ty, PortType::F64 | PortType::F32 | PortType::F16) {
                    let operand = if ty == PortType::F64 {
                        (**inner).clone()
                    } else {
                        Expr::Cast(inner.clone(), PortType::F64, *span)
                    };
                    let is_zero = Expr::BinOp(
                        Box::new(operand),
                        BinOpKind::Eq,
                        Box::new(Expr::FloatLit(0.0, *span)),
                    );
                    return self.compile_binding_inner(asm, targets, &is_zero);
                }
                let truth = self.compile_truth(asm, inner, ty, true)?;
                return self.add_builtin(asm, name, "bool_not", vec![truth]);
            }
            Expr::FieldAccess {
                source,
                field,
                span,
            } => {
                // A dotted name: a member of a record, or a cursor's
                // projection, the target reading its wire.
                let wire = self.member_wire(asm, source, field, *span)?;
                let name = &targets[0];
                // Infer the passthrough's port type from the source
                // wire (e.g. `q.cursor` → Ext when q is partition-bound).
                // Without this inference, Ext-typed projections like
                // a partition-bound `q.cursor` (cursor_partitions.md §7.2)
                // would be forced to u64 and fail
                // downstream type-checking.
                let port_type = asm.wire_type(&wire).unwrap_or(crate::ast::PortType::U64);
                let identity = Box::new(crate::library::identity::PortPassthrough::new(
                    name, port_type,
                ));
                asm.add_node(name, identity, vec![wire]);
                self.all_names.push(name.clone());
            }
            Expr::ArrayLit(elements, span) => {
                // A list literal is a constant typed list
                // (polydat_grammar.md §2.5): a `vec_f64` when an element
                // is a float, a `vec_i64` of integers, a `vec_str` of
                // strings, built from its JSON text and folded.
                let list = super::literal::ListLiteral::of(elements, *span)?;
                let ty = list.natural_type().ok_or_else(|| list.untyped(*span))?;
                let wire = self.list_wire(asm, &list, ty, *span)?;
                let name = &targets[0];
                asm.add_node(name, Box::new(PortPassthrough::new(name, ty)), vec![wire]);
                self.all_names.push(name.clone());
            }
            Expr::For(source) => {
                return Err(format!(
                    "`for {}` at line {}, col {}: {}",
                    source.to_text(),
                    source.span.line,
                    source.span.col,
                    "a `for` producer compiles only as the whole value of a binding (for_traversal.md §4)"
                ));
            }
            // A hole is the argument of a partial application, and never
            // a value (module_system.md §8).
            Expr::Hole { span, .. } => {
                return Err(format!(
                    "line {}, col {}: `{}` is a hole, the argument of a partial application, \
                     and no value; only a function-typed module parameter takes a call with a \
                     hole (module_system.md §8)",
                    span.line,
                    span.col,
                    super::pprint::pp_expr(value)
                ));
            }
            Expr::Cast(inner, target, span) => {
                // `<expr> as <type>` (polydat_grammar.md §10): an alignment-only
                // type-fusion infill. Compile the inner expression; if
                // its type already matches the target, pass it through
                // unchanged (the cast is a no-op); otherwise insert the
                // fusion adapter (type_system.md §3), or error if no valid fusion
                // exists.
                use crate::ast::PortType as PT;
                self.one_value(inner, ScalarRole::Cast(target.to_keyword()))?;
                let from = infer_expr_type(inner, asm, self);
                let name = &targets[0];
                // `as bool` is the value's truth (polydat_grammar.md
                // §7.2, §10), the one conversion to `bool` there is, for
                // a value of any type.
                if *target == PT::Bool && from != PT::Bool {
                    // Built as the truth's own node, under the binding's
                    // name: a float's or a number's catalog truth, `!= 0`
                    // over an unsigned integer, `truth(x)` otherwise.
                    let span = expr_span(inner);
                    let has_catalog_truth = from.numeric_domain().is_some()
                        && !is_unsigned_word(from)
                        && from != PT::F16;
                    if has_catalog_truth
                        && let Some(adapter) =
                            crate::compile::assembly::boundary_adapter(from, PT::Bool)
                    {
                        let wire = self.compile_binop_operand(asm, inner)?;
                        asm.add_node(name, adapter, vec![wire]);
                        self.all_names.push(name.clone());
                        return Ok(());
                    }
                    if is_unsigned_word(from) {
                        let not_zero = Expr::BinOp(
                            inner.clone(),
                            BinOpKind::Ne,
                            Box::new(Expr::IntLit(0, span)),
                        );
                        return self.compile_binding_inner(asm, targets, &not_zero);
                    }
                    let truth = self.compile_truth(asm, inner, from, true)?;
                    asm.add_node(
                        name,
                        Box::new(PortPassthrough::new(name, PT::Bool)),
                        vec![truth],
                    );
                    self.all_names.push(name.clone());
                    return Ok(());
                }
                let inner_wire = self.compile_binop_operand(asm, inner)?;
                let node: Box<dyn crate::ast::PolydatNode> = if from == *target {
                    Box::new(crate::library::identity::PortPassthrough::new(
                        name, *target,
                    ))
                } else {
                    match (from, *target) {
                        // `as` does NOT perform lossy
                        // numeric narrowing: the rounding is a semantic
                        // choice the author must make explicitly.
                        (PT::F64, PT::U64) => {
                            return Err(format!(
                                "line {}, col {}: `{}`: `as u64` does not narrow an f64, \
                                 whose rounding is the program's to choose: write \
                                 `trunc_u64(x)` (toward zero), `round_u64(x)`, \
                                 `floor_u64(x)` or `ceil_u64(x)`. `as` only \
                                 widens and aligns (polydat_grammar.md §10).",
                                span.line,
                                span.col,
                                super::pprint::pp_expr(value)
                            ));
                        }
                        // Every other fusion is the catalog's for `as`
                        // (type_system.md §3): the lossless adapter the
                        // assembler inserts between mismatched wires,
                        // every parse of text (`"5" as u8`), and a
                        // float's JSON.
                        (f, t) => match crate::compile::assembly::cast_adapter(f, t) {
                            Some(adapter) => adapter,
                            None => {
                                return Err(format!(
                                    "line {}, col {}: `{}`: `as {}` converts no {} \
                                     (polydat_grammar.md §10)",
                                    span.line,
                                    span.col,
                                    super::pprint::pp_expr(value),
                                    t.to_keyword(),
                                    f.to_keyword()
                                ));
                            }
                        },
                    }
                };
                asm.add_node(name, node, vec![inner_wire]);
                self.all_names.push(name.clone());
            }
        }
        Ok(())
    }

    /// Add the library node `func` as `name`, over `wires`, as an
    /// operator's or an intrinsic's lowering builds it: through the
    /// registry by its name (an overloaded name builds the form the
    /// wires' types resolve it to), never through a module the program
    /// defines under the name. So a program or module that defines its
    /// own `truth`, `bool_and` or `select_u64` does not change what
    /// `if`, `&&`, `||` or `!` mean.
    pub(super) fn add_builtin(
        &mut self,
        asm: &mut PolydatAssembler,
        name: &str,
        func: &str,
        wires: Vec<WireRef>,
    ) -> Result<(), String> {
        let wire_types: Vec<PortType> = wires
            .iter()
            .map(|w| asm.wire_type(w).unwrap_or(PortType::U64))
            .collect();
        let node = build_node(&self.build_context(), func, &wires, &wire_types, &[])?;
        asm.add_node(name, node, wires);
        self.all_names.push(name.to_string());
        Ok(())
    }

    /// The wire `wire`, a `u64`, widened to `f64` by `to_f64`: the
    /// widening an operator or `if` inserts for its own `u64` operand
    /// beside an `f64` one.
    fn widen_to_f64(&mut self, asm: &mut PolydatAssembler, wire: WireRef) -> WireRef {
        let adapted = self.anon_name();
        asm.add_node(
            &adapted,
            Box::new(crate::library::convert::ToF64::new()),
            vec![wire],
        );
        WireRef::node(&adapted)
    }

    /// The [`Family`] of an operator over `lhs` and `rhs`, of types
    /// `lhs_type` and `rhs_type`: [`family`] of the two types, except
    /// that a `u64` beside a signed integer is [`Family::Signed`] when
    /// its value is known when the program is built
    /// ([`Self::constant_value`]) and `i64` holds it, so `a - 1` and
    /// `a * k`, with `const k := 3`, are `i64` arithmetic over an `i64`
    /// `a`.
    fn family_of(&self, lhs: &Expr, rhs: &Expr, lhs_type: PortType, rhs_type: PortType) -> Family {
        self.family_of_all(&[(lhs, lhs_type), (rhs, rhs_type)])
    }

    /// [`Self::family_of`] over any number of operands, each with its
    /// type: [`family_all`] of the types, [`Family::Signed`] where every
    /// `u64` beside a signed integer is a constant `i64` holds.
    fn family_of_all(&self, operands: &[(&Expr, PortType)]) -> Family {
        let types: Vec<PortType> = operands.iter().map(|(_, t)| *t).collect();
        let found = Family::of(&types);
        if !matches!(found, Family::Unmixable { .. }) {
            return found;
        }
        let constants = operands
            .iter()
            .filter(|(_, t)| !held_by_i64(*t))
            .all(|(e, _)| self.constant_fits_i64(e));
        if constants { Family::Signed } else { found }
    }

    /// Whether `expr` has a `u64` value when the program is built
    /// ([`Self::constant_value`]) that `i64` holds: a literal, or a
    /// `const`, that a signed operation reads as that `i64`.
    fn constant_fits_i64(&self, expr: &Expr) -> bool {
        matches!(
            self.constant_value(expr),
            Some(crate::ast::Value::U64(v)) if i64::try_from(v).is_ok()
        )
    }

    /// Refuse an operator over a [`Family`] that has no node, naming the
    /// expression (`shown`) and both types: a 128-bit operand, which no
    /// operator takes, and a `u64` beside a signed integer, which no
    /// integer type holds both of. `Ok` for every other family.
    fn refuse_family(
        &self,
        family: Family,
        shown: &dyn Fn() -> String,
        at: Span,
    ) -> Result<(), String> {
        match family.refusal(&shown()) {
            Some(why) => Err(format!("line {}, col {}: {why}", at.line, at.col)),
            None => Ok(()),
        }
    }

    /// The wire of `expr`, an operand of type `ty`, as it reaches a node
    /// of `family`: a `u64` widened by `to_f64` for a [`Family::Float`]
    /// node and by `to_i64` for a [`Family::Signed`] one (a constant that
    /// `i64` holds, [`Self::family_of`], which the build folds), and any
    /// other operand as it is, the assembler inserting the catalog's
    /// exact widening where its type is not the port's.
    fn family_operand(
        &mut self,
        asm: &mut PolydatAssembler,
        expr: &Expr,
        ty: PortType,
        family: Family,
    ) -> Result<WireRef, String> {
        let wire = self.compile_binop_operand(asm, expr)?;
        Ok(match (family, ty) {
            (Family::Float, PortType::U64) => self.widen_to_f64(asm, wire),
            (Family::Signed, PortType::U64) => {
                let anon = self.anon_name();
                self.add_builtin(asm, &anon, "to_i64", vec![wire])?;
                WireRef::node(anon)
            }
            _ => wire,
        })
    }

    /// The wire of `expr`, an operand of type `ty`, read for its truth by
    /// `if(…)`, `&&`, `||` and `!`: the language's one truth rule
    /// (polydat_grammar.md §7.2, [`crate::ast::ValueRef::is_truthy`]).
    ///
    /// - A `bool` is read as written.
    /// - An unsigned integer is read as written when `normalise` is
    ///   false (`if`'s condition, which the select's `_on_u64` form tests
    ///   against zero), else as `x != 0`, a `bool`.
    /// - An `f64` is `x != 0.0`, the catalog's `__f64_to_bool` (one
    ///   native compare), so `-0.0` is false and `NaN` true; an `f32` or
    ///   `f16` is widened to `f64` and compared with `0.0`.
    /// - Every other type (a signed or 128-bit integer, a string, bytes,
    ///   JSON, a vector, and the rest) is the library's `truth(x)`, the
    ///   node that reads any value by the rule and answers a `bool`,
    ///   built by [`Self::add_builtin`] so that no module the program
    ///   names `truth` takes its place.
    ///
    /// A `None` operand makes each form `None` (Rule 1). Every form but
    /// an unsigned integer read as written is a `bool`.
    pub(super) fn compile_truth(
        &mut self,
        asm: &mut PolydatAssembler,
        expr: &Expr,
        ty: PortType,
        normalise: bool,
    ) -> Result<WireRef, String> {
        let span = expr_span(expr);
        let not_zero =
            |e: Expr, zero: Expr| Expr::BinOp(Box::new(e), BinOpKind::Ne, Box::new(zero));
        match ty {
            PortType::Bool => self.compile_binop_operand(asm, expr),
            t if is_unsigned_word(t) => {
                if normalise {
                    self.compile_binop_operand(asm, &not_zero(expr.clone(), Expr::IntLit(0, span)))
                } else {
                    self.compile_binop_operand(asm, expr)
                }
            }
            // A float's truth is the catalog's conversion to `bool`, the
            // truth rule itself: one node, one native compare.
            PortType::F64 => {
                let operand = self.compile_binop_operand(asm, expr)?;
                let anon = self.anon_name();
                let truth =
                    crate::compile::assembly::boundary_adapter(PortType::F64, PortType::Bool)
                        .ok_or_else(|| "the catalog has no f64 truth".to_string())?;
                asm.add_node(&anon, truth, vec![operand]);
                Ok(WireRef::node(anon))
            }
            PortType::F32 | PortType::F16 => self.compile_binop_operand(
                asm,
                &not_zero(
                    Expr::Cast(Box::new(expr.clone()), PortType::F64, span),
                    Expr::FloatLit(0.0, span),
                ),
            ),
            _ => {
                let operand = self.compile_binop_operand(asm, expr)?;
                let anon = self.anon_name();
                self.add_builtin(asm, &anon, "truth", vec![operand])?;
                Ok(WireRef::node(anon))
            }
        }
    }

    /// Compile a BinOp operand, returning a `WireRef` without creating
    /// unnecessary Identity intermediates.
    ///
    /// Simple identifiers resolve directly to wire refs. Literals become
    /// anonymous const nodes. Complex expressions (calls, nested BinOps)
    /// are compiled into anonymous intermediate nodes.
    pub(super) fn compile_binop_operand(
        &mut self,
        asm: &mut PolydatAssembler,
        expr: &Expr,
    ) -> Result<WireRef, String> {
        // A record is no single value (type_system.md §8).
        self.one_value(expr, ScalarRole::Value)?;
        match expr {
            Expr::Ident(id, _) => {
                if self.input_names.contains(id) {
                    Ok(WireRef::input(id))
                } else {
                    Ok(WireRef::node(id))
                }
            }
            Expr::FieldAccess {
                source,
                field,
                span,
            } => self.member_wire(asm, source, field, *span),
            // A member of a record expression is the wire it is on.
            Expr::Member { .. } => self.member_value_wire(asm, expr),
            Expr::IntLit(v, _) => {
                let anon = self.anon_name();
                asm.add_node(&anon, Box::new(ConstU64::new(*v)), vec![]);
                Ok(WireRef::node(anon))
            }
            Expr::FloatLit(v, _) => {
                let anon = self.anon_name();
                asm.add_node(&anon, Box::new(ConstF64::new(*v)), vec![]);
                Ok(WireRef::node(anon))
            }
            _ => {
                let anon = self.anon_name();
                self.compile_binding(asm, std::slice::from_ref(&anon), expr)?;
                Ok(WireRef::node(anon))
            }
        }
    }
}

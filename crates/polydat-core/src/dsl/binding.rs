// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Per-statement compilation for the Polydat DSL compiler.
//!
//! `compile_binding` maps each AST statement to assembler operations:
//! function calls become nodes, literals become constant nodes, and
//! identifiers become identity (alias) nodes.
//!
//! Literal promotion: when a literal constant (integer, float, string)
//! appears in a position where the function's signature expects a wire
//! input, the compiler automatically inserts an anonymous `ConstU64`,
//! `ConstF64`, or `ConstStr` node and wires from it.  This lets you
//! write `pow(x, 3.0)` or `f64_mul(x, 0.1)` directly without first
//! binding the constant to a name.

use crate::ast::{PortType, SlotType};
use crate::compile::assembly::{PolydatAssembler, WireRef};
use crate::dsl::ast::*;
use crate::dsl::factory::{ConstArg, build_node};
use crate::dsl::registry;
use crate::library::fixed::*;
use crate::library::format::*;
use crate::library::identity::*;

use super::compile::Compiler;
use super::family::{Family, family, held_by_i64, is_float, is_signed_word, is_unsigned_word};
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
/// number, possibly negated, or a string. Any other expression there
/// is replaced by the literal of its value ([`Compiler::known_constant`]).
fn is_const_literal(expr: &Expr) -> bool {
    match expr {
        Expr::IntLit(..) | Expr::FloatLit(..) | Expr::StringLit(..) => true,
        Expr::UnaryNeg(inner, _) => matches!(**inner, Expr::IntLit(..) | Expr::FloatLit(..)),
        _ => false,
    }
}

impl Compiler {
    /// The literal a constant parameter of `func` takes for `expr`, an
    /// argument that is not one: the literal of the value `expr` has
    /// when the program is built ([`Self::constant_value`]), a `const`
    /// binding's or that of any expression of literals, library calls
    /// and such consts. The factory then checks it by kind and
    /// constraint exactly as it checks that literal written in the call.
    ///
    /// An `i64` below zero is the negated literal, which a constant
    /// parameter reads as a float as it reads `-4`; a `bool` is `1` or
    /// `0` for a `bool` parameter, and refused for any other, as is a
    /// value no literal writes (a vector, JSON, bytes, `None`). An
    /// expression with no value at build is refused, saying what it
    /// reads that has none ([`Self::unknown_constant_reason`]).
    fn known_constant(
        &self,
        func: &str,
        param: &str,
        slot: SlotType,
        expr: &Expr,
        at: Span,
    ) -> Result<Expr, String> {
        use crate::ast::Value;
        if let Some(inlined) = self.with_consts_inlined(expr, 0)
            && is_const_literal(&inlined)
        {
            return Ok(inlined);
        }
        let shown = super::pprint::pp_expr(expr);
        let Some(value) = self.constant_value(expr) else {
            return Err(format!(
                "line {}, col {}: {func}: {param} expects {}, got `{shown}`, which is not known \
                 when the program is built: {}; a constant parameter takes a literal, or a \
                 const whose value is known when the program is built",
                at.line,
                at.col,
                slot.type_name(),
                self.unknown_constant_reason(expr),
            ));
        };
        Ok(match value {
            Value::U64(v) => Expr::IntLit(v, at),
            Value::I64(v) if v >= 0 => Expr::IntLit(v.unsigned_abs(), at),
            Value::I64(v) => Expr::UnaryNeg(Box::new(Expr::IntLit(v.unsigned_abs(), at)), at),
            Value::F64(x) => Expr::FloatLit(x, at),
            Value::Str(text) => Expr::StringLit(text.to_string(), at),
            Value::Bool(b) if slot == SlotType::ConstBool => Expr::IntLit(u64::from(b), at),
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

    /// What `expr`, an argument with no value when the program is
    /// built, reads that has none: an input, an extern, a binding that
    /// is not a `const`, or a module, naming it and the `const`
    /// bindings it was reached through.
    fn unknown_constant_reason(&self, expr: &Expr) -> String {
        let mut via = Vec::new();
        self.unknown_read(expr, &mut via, 0)
            .unwrap_or_else(|| "it does not fold to a value".to_string())
    }

    /// The first read of [`Self::unknown_constant_reason`] in `expr`,
    /// with `via` the `const` names that led to it.
    fn unknown_read(&self, expr: &Expr, via: &mut Vec<String>, depth: usize) -> Option<String> {
        // As deep as `with_consts_inlined` follows a chain of consts.
        const DEPTH: usize = 32;
        if depth > DEPTH {
            return Some("it reads a chain of consts too deep to follow".to_string());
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
            Expr::IntLit(..) | Expr::FloatLit(..) => None,
            Expr::StringLit(text, _) if !text.contains('{') => None,
            Expr::StringLit(..) => Some(format!(
                "it interpolates text{}, which is built per cycle",
                through(via)
            )),
            Expr::Ident(name, _) if name == "true" || name == "false" => None,
            Expr::Ident(name, _) => {
                if let Some(bound) = self.const_exprs.get(name) {
                    via.push(name.clone());
                    let found = self.unknown_read(bound, via, depth + 1);
                    via.pop();
                    found
                } else if self.scope_externs.contains(name) {
                    Some(format!(
                        "it reads the extern `{name}`{}, whose value is set when the kernel \
                         is initialized",
                        through(via)
                    ))
                } else if self.input_names.contains(name) {
                    Some(format!(
                        "it reads the input `{name}`{}, whose value is set per cycle",
                        through(via)
                    ))
                } else {
                    Some(format!(
                        "it reads `{name}`{}, which is not a const",
                        through(via)
                    ))
                }
            }
            Expr::Call(call) if self.has_known_module(&call.func) => Some(format!(
                "it calls the module `{}`{}, which is not folded when the program is built",
                call.func,
                through(via)
            )),
            Expr::Call(call) if registry::lookup(&call.func).is_none() => Some(format!(
                "it calls `{}`{}, which is not a library node",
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
            other => Some(format!(
                "it reads `{}`{}, which has no value of its own when the program is built",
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
/// reports `0:0` — callers that need a real location should
/// reach into an operand.
fn expr_span(expr: &Expr) -> Span {
    match expr {
        Expr::IntLit(_, s)
        | Expr::FloatLit(_, s)
        | Expr::StringLit(_, s)
        | Expr::Ident(_, s)
        | Expr::UnaryNeg(_, s)
        | Expr::UnaryBitNot(_, s)
        | Expr::ArrayLit(_, s)
        | Expr::Cast(_, _, s) => *s,
        Expr::For(source) => source.span,
        Expr::Call(c) => c.span,
        Expr::FieldAccess { span, .. } => *span,
        Expr::BinOp(..) => Span { line: 0, col: 0 },
    }
}

/// Render a list-literal binding value to the comma-joined string a
/// sweep-axis param carries (e.g. `[25, 50]` → `25, 50`). polydat has
/// no const-vector node, and a list-valued param is a sweep axis
/// consumed by a comprehension `WorkloadParamList` source, which
/// **splits the param's string value on `, ; ws`** and parses each
/// token to its natural type. So the binding must produce the SAME
/// bracket-free, unquoted form a string-valued sweep param uses
/// (`limit_values: "25, 50"`) — wrapping it in `[...]` or quoting
/// elements would leave un-splittable tokens and mistype the iter var.
/// Elements are literals in every real case; a non-literal element
/// (rare) renders as a `?` placeholder rather than failing the bind.
fn render_list_literal(elems: &[Expr]) -> String {
    fn elem(e: &Expr) -> String {
        match e {
            Expr::IntLit(v, _) => v.to_string(),
            Expr::FloatLit(v, _) => {
                if v.fract() == 0.0 {
                    format!("{v:.1}")
                } else {
                    format!("{v}")
                }
            }
            // Unquoted — matches the `"OTHER, ADA002"` string-list
            // convention so the comprehension source splits cleanly.
            Expr::StringLit(s, _) => s.clone(),
            Expr::Ident(s, _) => s.clone(),
            Expr::UnaryNeg(inner, _) => format!("-{}", elem(inner)),
            _ => "?".to_string(),
        }
    }
    elems.iter().map(elem).collect::<Vec<_>>().join(", ")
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
/// and otherwise the family's number, `f64` beside a float, `u64` over
/// unsigned integers and `bool`s, `i64` over signed ones; `u64` beside
/// a value with no number, which the assembler converts or refuses.
fn if_select_type(a: PortType, b: PortType) -> PortType {
    if a == PortType::Str || b == PortType::Str {
        return PortType::Str;
    }
    if a == PortType::Bool && b == PortType::Bool {
        return PortType::Bool;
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
/// family ([`registry::Overload::variadic`]).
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
            if let Some(port) = crate::dsl::registry::lookup(f).and_then(|sig| sig.output_port) {
                return port;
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
        Expr::ArrayLit(_, _) => PortType::U64,
        Expr::FieldAccess { source, field, .. } => {
            // Treat as an identifier reference — check assembler for output type.
            let wire_name = format!("{source}__{field}");
            asm.output_type(&wire_name)
                .or_else(|| asm.input_type(&wire_name))
                .unwrap_or(PortType::U64)
        }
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
        match value {
            Expr::Call(call) => {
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
                    if call.args.len() != 3 {
                        return Err(format!(
                            "if({}): expected 3 arguments (cond, a, b), got {}",
                            targets[0],
                            call.args.len()
                        ));
                    }
                    let arg = |i: usize| match &call.args[i] {
                        Arg::Positional(e) | Arg::Named(_, e) => e,
                    };
                    // The condition reads by the one truth rule
                    // (polydat_grammar.md §7.2): an unsigned integer
                    // or a `bool` goes to the select as written, and
                    // the select's overload takes the form for it.
                    let cond_type = infer_expr_type(arg(0), asm, self);
                    let cond = self.compile_truth(asm, arg(0), cond_type, false)?;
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
                    let family = if matches!(select_type, PortType::Str | PortType::Bool) {
                        Family::Other
                    } else {
                        self.family_of(arg(1), arg(2), a_type, b_type)
                    };
                    let shown = || super::pprint::pp_expr(value);
                    self.refuse_family(family, &shown, call.span)?;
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
                            "'{}' takes at least 1 argument, and got 0",
                            call.func
                        ));
                    }
                    let operands: Vec<(&Expr, PortType)> = call
                        .args
                        .iter()
                        .map(|arg| {
                            let e = match arg {
                                Arg::Positional(e) | Arg::Named(_, e) => e,
                            };
                            (e, infer_expr_type(e, asm, self))
                        })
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

                let node_name = if targets.len() == 1 {
                    targets[0].clone()
                } else {
                    // For destructuring, the node gets the first target's name
                    // as a base, and we wire the output ports separately.
                    targets[0].clone()
                };

                // Resolve arguments to wire refs
                let mut wire_refs = Vec::new();
                let mut const_args = Vec::new();

                // Look up the function signature so we can determine which
                // arg positions are wire slots vs const slots.  When a
                // literal appears in a wire slot we promote it to an
                // anonymous const node and wire from it instead of
                // treating it as a build-time constant. An overloaded
                // name's forms share their parameters, so its first
                // form answers before the wire types are known.
                let sig = registry::lookup(&call.func);

                // Build an iterator over the param slot-types.  We step
                // through it once per argument, wire-position by wire-position
                // or const-position by const-position, depending on what each
                // arg is.  For functions without a registry entry (or variadic
                // ones) we fall back to the original literal-as-const behaviour.
                let param_slot_types: Vec<SlotType> = sig
                    .map(|s| s.params.iter().map(|p| p.slot_type).collect())
                    .unwrap_or_default();

                // For functions whose arity declares variadic wires
                // (e.g. `pick(b0, b1, …, bN-1, v0, v1, …, vN-1)`),
                // the params spec typically lists only one entry —
                // signature is "all positions are wires." Honour
                // that so trailing literal arguments are promoted
                // to anonymous const-wire nodes instead of being
                // collected as build-time const_args (which the
                // variadic ctor would silently drop, producing a
                // truncated node with the wrong shape).
                let variadic_wires = sig
                    .map(|s| matches!(s.arity, super::registry::Arity::VariadicWires { .. }))
                    .unwrap_or(false);

                // `param_cursor` indexes the param list in lockstep
                // with the call args.
                for (param_cursor, arg) in call.args.iter().enumerate() {
                    let (expr, _name) = match arg {
                        Arg::Positional(e) => (e, None),
                        Arg::Named(n, e) => (e, Some(n.as_str())),
                    };

                    // Determine the expected slot type for this argument
                    // position, if known from the signature. For
                    // variadic-wires functions, positions past the
                    // explicit params list are still wires.
                    let expected_slot = param_slot_types.get(param_cursor).copied();

                    // Helper: is this arg position expected to be a wire input?
                    let wants_wire = expected_slot.map(|s| s.is_wire()).unwrap_or(variadic_wires);

                    // A constant parameter takes a literal, which the
                    // factory checks against the parameter's type, or
                    // an expression whose value is known when the
                    // program is built, a `const` above all, which
                    // takes the place of its literal. Any other
                    // expression would become a wire the node has no
                    // port for, so it is refused here, naming the
                    // parameter and what it reads. A module the program
                    // defines under the name is not the library node,
                    // and its parameters are its own.
                    let known;
                    let expr = if let (Some(slot), Some(s)) = (expected_slot, sig)
                        && slot.is_const()
                        && !is_const_literal(expr)
                        && !matches!(expr, Expr::ArrayLit(..) | Expr::For(_))
                        && !self.has_known_module(&call.func)
                    {
                        let at = match expr_span(expr) {
                            Span { line: 0, .. } => call.span,
                            s => s,
                        };
                        known = self.known_constant(
                            &call.func,
                            s.params[param_cursor].name,
                            slot,
                            expr,
                            at,
                        )?;
                        &known
                    } else {
                        expr
                    };

                    match expr {
                        Expr::Ident(id, _) => {
                            // Is it a coordinate?
                            if self.input_names.contains(id) {
                                wire_refs.push(WireRef::input(id));
                            } else {
                                wire_refs.push(WireRef::node(id));
                            }
                        }
                        Expr::IntLit(v, _) => {
                            if wants_wire {
                                // Promote to an anonymous ConstU64 wire node.
                                let anon = self.anon_name();
                                asm.add_node(&anon, Box::new(ConstU64::new(*v)), vec![]);
                                wire_refs.push(WireRef::node(anon));
                            } else {
                                const_args.push(ConstArg::Int(*v));
                            }
                        }
                        Expr::FloatLit(v, _) => {
                            if wants_wire {
                                // Promote to an anonymous ConstF64 wire node.
                                let anon = self.anon_name();
                                asm.add_node(&anon, Box::new(ConstF64::new(*v)), vec![]);
                                wire_refs.push(WireRef::node(anon));
                            } else {
                                const_args.push(ConstArg::Float(*v));
                            }
                        }
                        Expr::StringLit(s, _) => {
                            if wants_wire {
                                // Promote to an anonymous ConstStr wire node.
                                let anon = self.anon_name();
                                asm.add_node(&anon, Box::new(ConstStr::new(s.clone())), vec![]);
                                wire_refs.push(WireRef::node(anon));
                            } else {
                                const_args.push(ConstArg::Str(s.clone()));
                            }
                        }
                        Expr::Call(inner) => {
                            // Inline nesting: desugar to an anonymous node
                            let anon = self.anon_name();
                            self.compile_binding(
                                asm,
                                std::slice::from_ref(&anon),
                                &Expr::Call(inner.clone()),
                            )?;
                            wire_refs.push(WireRef::node(anon));
                        }
                        Expr::ArrayLit(_, span) => {
                            // A list literal is a binding-position form
                            // and has no meaning as a call argument
                            // (polydat_grammar.md §18.1 T-ArrayLit): it
                            // binds to a constant string holding its
                            // rendered elements, because there is no
                            // const-vector node to bind it to. Refusing
                            // it here is what keeps the surprise at
                            // compile time. Lowering it silently as a
                            // const argument supplied no wire input and
                            // no node read the constant, so a call that
                            // wanted the list as an input reached the
                            // runtime one argument short.
                            return Err(format!(
                                "line {}, col {}: a list literal is a binding-position form \
                                 and has no meaning as an argument to `{}`. Bind it first \
                                 (`w := [...]`, which yields the rendered text) and pass `w`, \
                                 parsing it with `str_to_vec_i32` or `str_to_vec_f32` where \
                                 the elements are wanted as numbers.",
                                span.line, span.col, call.func,
                            ));
                        }
                        Expr::UnaryNeg(inner, _) => {
                            // Special case: `-literal` as a constant or wire argument.
                            // e.g. lerp(u, -10.0, 10.0) treats -10.0 as const.
                            // e.g. pow(x, -2.0) promotes to a ConstF64 wire node.
                            match inner.as_ref() {
                                Expr::FloatLit(v, _) => {
                                    if wants_wire {
                                        let anon = self.anon_name();
                                        asm.add_node(&anon, Box::new(ConstF64::new(-v)), vec![]);
                                        wire_refs.push(WireRef::node(anon));
                                    } else {
                                        const_args.push(ConstArg::Float(-v));
                                    }
                                }
                                Expr::IntLit(v, _) => {
                                    if wants_wire {
                                        // Negative integer: promote as ConstF64
                                        let anon = self.anon_name();
                                        asm.add_node(
                                            &anon,
                                            Box::new(ConstF64::new(-(*v as f64))),
                                            vec![],
                                        );
                                        wire_refs.push(WireRef::node(anon));
                                    } else {
                                        // Wrapping negate for u64 (effectively i64 reinterpret)
                                        const_args.push(ConstArg::Float(-(*v as f64)));
                                    }
                                }
                                _ => {
                                    // General case: wire input via anonymous node
                                    let anon = self.anon_name();
                                    self.compile_binding(asm, std::slice::from_ref(&anon), expr)?;
                                    wire_refs.push(WireRef::node(anon));
                                }
                            }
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
                        Expr::BinOp(..) | Expr::UnaryBitNot(..) | Expr::Cast(..) => {
                            // Inline arithmetic / cast: desugar to an anonymous node
                            let anon = self.anon_name();
                            self.compile_binding(asm, std::slice::from_ref(&anon), expr)?;
                            wire_refs.push(WireRef::node(anon));
                        }
                        Expr::FieldAccess {
                            source,
                            field,
                            span,
                        } => {
                            wire_refs.push(self.projection_wire(asm, source, field, *span));
                        }
                    }
                }

                let wire_types: Vec<PortType> = wire_refs
                    .iter()
                    .map(|w| asm.wire_type(w).unwrap_or(PortType::U64))
                    .collect();
                // A module the program defines (or one already resolved)
                // takes the call before the function registry does, so an
                // author's definition shadows a library node of that name.
                if self.has_known_module(&call.func)
                    && self.try_inline_module(asm, &call.func, &call.args, targets)?
                {
                    return Ok(());
                }
                // The build context names the binding under construction
                // (and its enclosing ones) for any node that records it,
                // such as a host's `control_set`.
                let ctx = self.build_context();
                let node = match build_node(&ctx, &call.func, &wire_refs, &wire_types, &const_args)
                {
                    Ok(n) => n,
                    Err(e) if e.contains("unknown function") => {
                        // Try module resolution before giving up
                        if self.try_inline_module(asm, &call.func, &call.args, targets)? {
                            return Ok(());
                        }
                        return Err(e);
                    }
                    Err(e) => return Err(e),
                };

                // Source-string call-site sugar: for each Handle-typed input port whose wire produces a Str
                // value, splice in the resolver named by the
                // function's `default_resolver` hint. Performs the
                // auto-promotion defined as "string-conversion node
                // insertion" — works the same as the assembler's
                // type-adapter pass, but is parameterized by the
                // consumer's resolver hint (which the type-adapter
                // pass can't see at the wire-type-only granularity).
                self.auto_promote_handle_inputs(asm, &call.func, &*node, &mut wire_refs)?;

                if targets.len() == 1 {
                    asm.add_node(&node_name, node, wire_refs);
                    self.all_names.push(node_name);
                } else {
                    // Multi-output: add the node under an internal name,
                    // then add identity nodes for each destructured target
                    // that reference specific output ports.
                    //
                    // Each target's alias must carry that output port's own
                    // type — a heterogeneous tuple (e.g. `is_stable`'s
                    // `(f64, u64)`) otherwise fails wire-type resolution.
                    // Capture the port types before the node is moved.
                    let out_types: Vec<PortType> = node.meta().outs.iter().map(|p| p.typ).collect();
                    let internal_name = format!("__destruct_{}", self.anon_counter);
                    self.anon_counter += 1;
                    asm.add_node(&internal_name, node, wire_refs);

                    for (i, target) in targets.iter().enumerate() {
                        let ty = out_types.get(i).copied().unwrap_or(PortType::U64);
                        asm.add_node(
                            target,
                            Box::new(Identity::new(ty)),
                            vec![WireRef::node_port(&internal_name, i)],
                        );
                        self.all_names.push(target.clone());
                    }
                }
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

                    // All inputs treated as Str via auto-adapters.
                    // `Printf::new(fmt, n_wires)`: the macro-emitted
                    // constructor declares each variadic slot as
                    // `PortType::Str`, so the call takes no input-type
                    // vector.
                    let node = Box::new(Printf::new(fmt_str.clone(), bind_names.len()));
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
            Expr::FloatLit(v, _) => {
                let name = &targets[0];
                asm.add_node(name, Box::new(ConstF64::new(*v)), vec![]);
                self.all_names.push(name.clone());
            }
            Expr::BinOp(lhs, op, rhs) => {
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

                // Between two `bool`s, `&`, `|`, `^`, `==` and `!=` are
                // the logic nodes, which answer a `bool` and run as the
                // same integer instruction the `u64` node would.
                if lhs_type == PortType::Bool && rhs_type == PortType::Bool {
                    let func = match op {
                        BinOpKind::BitAnd => Some("bool_and"),
                        BinOpKind::BitOr => Some("bool_or"),
                        BinOpKind::BitXor | BinOpKind::Ne => Some("bool_xor"),
                        BinOpKind::Eq => Some("bool_eq"),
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
                        // A string beside any operand compares as text;
                        // only `==` and `!=` are defined on strings.
                        let str_path = lhs_type == PortType::Str || rhs_type == PortType::Str;
                        let (u, i, f, s, symbol) = match op {
                            BinOpKind::Eq => ("u64_eq", "i64_eq", "f64_eq", Some("str_eq"), "=="),
                            BinOpKind::Ne => ("u64_ne", "i64_ne", "f64_ne", Some("str_ne"), "!="),
                            BinOpKind::Lt => ("u64_lt", "i64_lt", "f64_lt", None, "<"),
                            BinOpKind::Gt => ("u64_gt", "i64_gt", "f64_gt", None, ">"),
                            BinOpKind::Le => ("u64_le", "i64_le", "f64_le", None, "<="),
                            BinOpKind::Ge => ("u64_ge", "i64_ge", "f64_ge", None, ">="),
                            other => unreachable!(
                                "comparison dispatch reached with non-comparison \
                                 BinOpKind {other:?}; the enclosing match only \
                                 admits Eq/Ne/Lt/Gt/Le/Ge"
                            ),
                        };
                        if str_path {
                            let Some(s) = s else {
                                return Err(format!(
                                    "comparison operator `{symbol}` is not supported for \
                                     `str` operands; only `==` and `!=` are defined on \
                                     strings. Compare string values for equality, or \
                                     convert to a numeric type for ordering comparisons.",
                                ));
                            };
                            s
                        } else {
                            form(u, i, f)
                        }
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
                // Source projection: wire target to the source__field node.
                let wire_name = format!("{source}__{field}");
                let wire = self.projection_wire(asm, source, field, *span);
                let name = &targets[0];
                // Infer the passthrough's port type from the source
                // wire (e.g. `q.cursor` → Ext when q is partition-bound).
                // Without this inference, Ext-typed projections like
                // a partition-bound `q.cursor` (cursor_partitions.md §7.2)
                // would be forced to u64 and fail
                // downstream type-checking.
                let port_type = asm
                    .output_type(&wire_name)
                    .or_else(|| asm.input_type(&wire_name))
                    .unwrap_or(crate::ast::PortType::U64);
                let identity = Box::new(crate::library::identity::PortPassthrough::new(
                    name, port_type,
                ));
                asm.add_node(name, identity, vec![wire]);
                self.all_names.push(name.clone());
            }
            Expr::ArrayLit(elems, _) => {
                // A list literal bound to a wire — e.g. a list-valued
                // workload param like `limit_values: [25]`. polydat has
                // no const-vector node and these list params are sweep
                // axes consumed as `{name}` interpolation /
                // comprehension-source text, so bind the list to a
                // `ConstStr` holding its literal text. (A wire that
                // genuinely needs the elements as numbers can parse it
                // with `str_to_vec_i32` / `str_to_vec_f32`.)
                let name = &targets[0];
                let rendered = render_list_literal(elems);
                asm.add_node(name, Box::new(ConstStr::new(rendered)), vec![]);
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
            Expr::Cast(inner, target, _) => {
                // `<expr> as <type>` (polydat_grammar.md §10): an alignment-only
                // type-fusion infill. Compile the inner expression; if
                // its type already matches the target, pass it through
                // unchanged (the cast is a no-op); otherwise insert the
                // fusion adapter (type_system.md §3), or error if no valid fusion
                // exists.
                use crate::ast::PortType as PT;
                let from = infer_expr_type(inner, asm, self);
                let inner_wire = self.compile_binop_operand(asm, inner)?;
                let name = &targets[0];
                let node: Box<dyn crate::ast::PolydatNode> = if from == *target {
                    Box::new(crate::library::identity::PortPassthrough::new(
                        name, *target,
                    ))
                } else {
                    match (from, *target) {
                        // The parse fusion: text to a number is a
                        // declared reading, not a lossy narrowing.
                        (PT::Str, PT::U64) => Box::new(crate::library::convert::StrToU64::new()),
                        // `as` does NOT perform lossy
                        // numeric narrowing: the rounding is a semantic
                        // choice the author must make explicitly.
                        (PT::F64, PT::U64) => {
                            return Err("`as u64`: narrowing f64 → u64 is not allowed under \
                             `as` — it loses precision and the rounding is \
                             ambiguous. Choose explicitly: `f64_to_u64(x)` \
                             (truncate), `round_to_u64(x)`, `floor_to_u64(x)`, \
                             or `ceil_to_u64(x)`. `as` performs only widening / \
                             alignment fusion (polydat_grammar.md §10)."
                                .to_string());
                        }
                        // Every other alignment-only fusion is the same
                        // lossless adapter the assembler inserts between
                        // mismatched wires (type_system.md §3, class A).
                        (f, t) => match crate::compile::assembly::auto_adapter(f, t) {
                            Some(adapter) => adapter,
                            None => {
                                return Err(format!(
                                    "`as {t:?}`: no type-fusion from {f:?} to {t:?} is \
                                 defined (polydat_grammar.md §10)"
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
    fn add_builtin(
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
    /// - An `f64` is `x != 0.0` (`f64_ne`, native), so `-0.0` is false
    ///   and `NaN` true; an `f32` or `f16` is widened to `f64` first.
    /// - Every other type (a signed or 128-bit integer, a string, bytes,
    ///   JSON, a vector, and the rest) is the library's `truth(x)`, the
    ///   node that reads any value by the rule and answers a `bool`,
    ///   built by [`Self::add_builtin`] so that no module the program
    ///   names `truth` takes its place.
    ///
    /// A `None` operand makes each form `None` (Rule 1). Every form but
    /// an unsigned integer read as written is a `bool`.
    fn compile_truth(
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
            PortType::F64 => {
                self.compile_binop_operand(asm, &not_zero(expr.clone(), Expr::FloatLit(0.0, span)))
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
    fn compile_binop_operand(
        &mut self,
        asm: &mut PolydatAssembler,
        expr: &Expr,
    ) -> Result<WireRef, String> {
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
            } => Ok(self.projection_wire(asm, source, field, *span)),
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

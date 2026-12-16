// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Integer folds that wrap (polydat_grammar.md §6.2, §6.3).
//!
//! The `u64` and `i64` arithmetic operators wrap, on every engine and
//! at every evaluation. When the build folds one over values it knows,
//! a literal, a `const`, or an expression of those, and the result
//! wraps, the build says so ([`WrappingFold`]): the operator `+`, `-`,
//! `*`, unary `-`, and the calls `sum` and `product`, which take the
//! form of their operands' family as an operator does. A strict compile
//! refuses the fold instead. The same operation over a value known only
//! at run time wraps silently, as documented, and the explicit node
//! forms (`u64_sub(a, b)`, `i64_mul(a, b)`, `sum_u64(…)`) are the way
//! to ask for the wrapping result and are not reported.
//!
//! Two places fold such an operation when the program is built: the
//! lowering of an operator whose operands the compiler knows
//! ([`Compiler::note_wrap`]), and the evaluation of a comprehension
//! source the build evaluates, a range's bound among them
//! ([`source_wraps`]).

use std::collections::BTreeSet;

use crate::ast::{PortType, Value};
use crate::dsl::ast::{BinOpKind, Expr};
use crate::iteration::comprehension::ast::Comprehension;
use crate::iteration::comprehension::source::Source;
use crate::kernel::interp::Lookup;
use crate::kernel::{WrapOp, WrapSite, WrappingFold};

use super::compile::Compiler;

/// `value` as an integer of the family `ty` computes in: a `u64`, a
/// `bool` as `0` or `1`, and, for `i64`, a `u64` `i64` holds or an
/// `i64`. `None` for any other value, which no such operation reads.
fn in_family(value: &Value, ty: PortType) -> Option<i128> {
    match (value, ty) {
        (Value::Bool(b), _) => Some(i128::from(*b)),
        (Value::U64(n), PortType::U64) => Some(i128::from(*n)),
        (Value::U64(n), PortType::I64) if i64::try_from(*n).is_ok() => Some(i128::from(*n)),
        (Value::I64(n), PortType::I64) => Some(i128::from(*n)),
        _ => None,
    }
}

/// The family integer operands of these values compute in, by
/// polydat_grammar.md §6.2: `u64` over unsigned integers and `bool`s,
/// `i64` when one is signed and `i64` holds the rest, and `None` for a
/// float, any other value, and a `u64` `i64` does not hold beside an
/// `i64`, which the compiler refuses.
fn family_of_values(values: &[Value]) -> Option<PortType> {
    let mut ty = PortType::U64;
    for v in values {
        match v {
            Value::U64(_) | Value::Bool(_) => {}
            Value::I64(_) => ty = PortType::I64,
            _ => return None,
        }
    }
    values
        .iter()
        .all(|v| in_family(v, ty).is_some())
        .then_some(ty)
}

/// The value an integer of the family `ty` is.
fn value_of(n: i128, ty: PortType) -> Value {
    match ty {
        PortType::I64 => Value::I64(n as i64),
        _ => Value::U64(n as u64),
    }
}

/// `text` without the outer parentheses the pretty printer puts around
/// an operation (`(a + b)` is `a + b`).
fn unparenthesized(text: &str) -> &str {
    match text.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
        Some(inner) if balanced(inner) => inner,
        _ => text,
    }
}

/// Whether `text`'s parentheses close in order, so stripping a pair
/// around it keeps it one expression.
fn balanced(text: &str) -> bool {
    let mut depth = 0i32;
    for c in text.chars() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}

/// The operation as written: `lhs - rhs` for a binary operator, `-x`
/// for a negation, `sum(a, b)` for a call, each operand as the pretty
/// printer writes it.
fn written(op: WrapOp, operands: &[&Expr]) -> String {
    let shown: Vec<String> = operands.iter().map(|e| super::pprint::pp_expr(e)).collect();
    match (op, shown.as_slice()) {
        (WrapOp::Add, [a, b]) => format!("{a} + {b}"),
        (WrapOp::Sub, [a, b]) => format!("{a} - {b}"),
        (WrapOp::Mul, [a, b]) => format!("{a} * {b}"),
        (WrapOp::Neg, [a]) => format!("-{a}"),
        (WrapOp::Sum, all) => format!("sum({})", all.join(", ")),
        (_, all) => format!("product({})", all.join(", ")),
    }
}

/// The [`WrappingFold`] of `op` over `exprs`, whose values in the family
/// `ty` are `values`, written at `at` in `site`, when it wraps. A `u64`
/// difference below zero names the signed forms to write: the exact
/// value, when `i64` holds it, and `to_i64(a) - b`.
fn fold_of(
    site: &WrapSite,
    at: &str,
    op: WrapOp,
    ty: PortType,
    exprs: &[&Expr],
    values: &[i128],
) -> Option<WrappingFold> {
    let (exact, result) = WrappingFold::wraps(op, ty, values)?;
    let mut signed = Vec::new();
    if op == WrapOp::Sub
        && ty == PortType::U64
        && let (Some(exact), [lhs, rhs]) = (exact, exprs)
        && exact < 0
    {
        if i64::try_from(exact).is_ok() {
            signed.push(exact.to_string());
        }
        let lhs = super::pprint::pp_expr(lhs);
        let rhs = super::pprint::pp_expr(rhs);
        signed.push(format!("to_i64({}) - {rhs}", unparenthesized(&lhs)));
    }
    Some(WrappingFold {
        site: site.clone(),
        expression: written(op, exprs),
        at: at.to_string(),
        op,
        operands: values.to_vec(),
        ty,
        result,
        exact,
        signed,
    })
}

impl Compiler {
    /// Report the operation `op` over `operands` the compiler is lowering
    /// to the `u64` or `i64` node `func`, when the build knows every
    /// operand and the result wraps: a warning on the ledger and in the
    /// event log, or, under a strict compile, the build's error. An
    /// operand the build knows is an integer literal, a `const` whose
    /// value is one, or arithmetic over those ([`operand_value`]); a call
    /// is not evaluated here, so an operation over one is not judged. Nothing for an operation over a value known
    /// only at run time, for a float, and in a compile that only
    /// evaluates an expression for another one
    /// ([`CompileOptions::evaluation`](super::compile::CompileOptions)),
    /// which reports its own folds.
    pub(super) fn note_wrap(
        &mut self,
        op: WrapOp,
        func: &str,
        operands: &[&Expr],
        span: crate::dsl::lexer::Span,
    ) -> Result<(), String> {
        if self.evaluation {
            return Ok(());
        }
        // `u64_sub`, `i64_neg`, `sum_u64`, `product_i64`.
        let ty = if func.starts_with("u64_") || func.ends_with("_u64") {
            PortType::U64
        } else if func.starts_with("i64_") || func.ends_with("_i64") {
            PortType::I64
        } else {
            return Ok(());
        };
        let mut values = Vec::with_capacity(operands.len());
        for e in operands {
            let Some(v) = self
                .with_consts_inlined(e, 0)
                .and_then(|inlined| operand_value(&inlined))
                .and_then(|v| in_family(&v, ty))
            else {
                return Ok(());
            };
            values.push(v);
        }
        let mut site = self.wrap_site();
        let mut at = match (span.origin, &self.inlined_call) {
            (Some(_), Some(call)) => format!("{span}, in {call}"),
            _ => span.to_string(),
        };
        // In a body the compiler wrote as text, a `const` the body
        // declares is the enclosing program's, which reported its folds
        // where it is written; any other operation is placed at the
        // body's site, since the text's lines are not the program's.
        if let Some(body) = &self.warning_site {
            if matches!(&site, WrapSite::Binding(name) if self.const_exprs.contains_key(name)) {
                return Ok(());
            }
            site = body.site.clone();
            at = body.at.clone();
        }
        let Some(fold) = fold_of(&site, &at, op, ty, operands, &values) else {
            return Ok(());
        };
        if self.strict {
            return Err(format!("strict mode: {fold}"));
        }
        self.pending_warnings
            .push(crate::kernel::BuildWarning::WrappingFold(fold));
        Ok(())
    }

    /// Where an operation being lowered is written: the innermost
    /// binding of the binding chain, a made-up name of a part of an
    /// expression read as the binding it is part of, a module body's
    /// binding (`__m_3_r`) as the module's, and a tile's hole
    /// (`__tile_t_h0`) as the tile's.
    pub(super) fn wrap_site(&self) -> WrapSite {
        let name = self
            .binding_chain
            .last()
            .or(self.current_binding.as_ref())
            .cloned()
            .unwrap_or_default();
        let name = match name.find("__anon_") {
            Some(at) if at > 0 => name[..at].to_string(),
            _ => name,
        };
        if let Some(tile) = tile_of(&name) {
            return WrapSite::Tile(tile.to_string());
        }
        match module_binding(&name) {
            Some((module, binding)) => WrapSite::ModuleBinding {
                module: module.to_string(),
                binding: binding.to_string(),
            },
            None => WrapSite::Binding(name),
        }
    }
}

/// The tile a hole's binding `__tile_<tile>_<kind><n>` belongs to.
fn tile_of(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("__tile_")?;
    let digits = rest.trim_end_matches(|c: char| c.is_ascii_digit());
    let kind = digits.trim_end_matches(|c: char| c.is_ascii_lowercase());
    (digits.len() < rest.len()).then_some(kind.strip_suffix('_')?)
}

/// The module and the binding a module body's binding
/// `__<module>_<n>_<binding>` is, innermost first for a body inlined in
/// another's (`__a_1___b_2_r` is `b`'s `r`).
fn module_binding(name: &str) -> Option<(&str, &str)> {
    let body = name.strip_prefix("__")?;
    let bytes = body.as_bytes();
    // The first `_<digits>_` after the module's name ends it.
    for (i, &b) in bytes.iter().enumerate().skip(1) {
        if b != b'_' {
            continue;
        }
        let digits = bytes[i + 1..]
            .iter()
            .take_while(|c| c.is_ascii_digit())
            .count();
        if digits > 0 && bytes.get(i + 1 + digits) == Some(&b'_') {
            let module = &body[..i];
            let binding = &body[i + 2 + digits..];
            if binding.is_empty() {
                return None;
            }
            return module_binding(binding).or(Some((module, binding)));
        }
    }
    None
}

/// The integer folds that wrap in the sources of `comprehension` the
/// build evaluates (comprehension_forms.md §10.7.7): the clauses whose
/// every name `scope` resolves and none of which is a coordinate the
/// comprehension binds. Each is placed at `at`, the statement that
/// names the comprehension, in its clause; a range's are listed by the
/// segment they are in, so a caller can say which bound wrapped.
pub(crate) fn source_wraps(
    comprehension: &Comprehension,
    scope: &dyn Lookup,
    at: &str,
) -> Vec<ClauseWraps> {
    let bound: BTreeSet<String> = comprehension.coordinate_names().into_iter().collect();
    let mut out = Vec::new();
    collect_clauses(comprehension, &mut |name, source| {
        let Source::Generator { expr, .. } = source else {
            return;
        };
        if source
            .names_read()
            .iter()
            .any(|n| bound.contains(n) || scope.lookup(n).is_none())
        {
            return;
        }
        let clause = format!(
            "{name} in {}",
            source.to_text().unwrap_or_else(|| expr.clone())
        );
        let site = WrapSite::Clause(clause);
        let names = |n: &str| scope.lookup(n);
        let mut finder = Finder {
            names: &names,
            record: Some((&site, at)),
            found: Vec::new(),
        };
        let segments = match crate::iteration::comprehension::eval::range_segments_of(expr) {
            Some(texts) => {
                let mut segments = vec![("start", texts.start), ("end", texts.end)];
                if let Some(step) = texts.step {
                    segments.push(("step", step));
                }
                segments
            }
            None => vec![("source", expr.clone())],
        };
        let mut wraps = ClauseWraps {
            var: name.to_string(),
            segments: Vec::new(),
        };
        for (what, text) in segments {
            let Some(parsed) = parse_source_expr(&text) else {
                continue;
            };
            finder.found.clear();
            finder.value(&parsed);
            if !finder.found.is_empty() {
                wraps
                    .segments
                    .push((what, text, std::mem::take(&mut finder.found)));
            }
        }
        if !wraps.segments.is_empty() {
            out.push(wraps);
        }
    });
    out
}

/// The wrapping folds of one clause's source ([`source_wraps`]).
pub(crate) struct ClauseWraps {
    /// The clause's element name.
    pub(crate) var: String,
    /// Each segment of the source with a fold that wraps: what it is
    /// (`start`, `end`, `step`, or `source` for a source that is no
    /// range), its text, and its folds.
    pub(crate) segments: Vec<(&'static str, String, Vec<WrappingFold>)>,
}

impl ClauseWraps {
    /// Why a range these folds are in is empty, beside its bounds: `its
    /// start `(0 - 5)` wrapped: `0 - 5` is 18446744073709551611 as u64`,
    /// for each segment with a fold that wraps.
    pub(crate) fn because(&self) -> Option<String> {
        let parts: Vec<String> = self
            .segments
            .iter()
            .filter(|(what, _, _)| *what != "source")
            .map(|(what, text, folds)| {
                let folds: Vec<String> = folds
                    .iter()
                    .map(|f| {
                        format!(
                            "`{}` is {} as {}",
                            f.expression,
                            f.result,
                            f.ty.to_keyword()
                        )
                    })
                    .collect();
                format!("its {what} `{text}` wrapped: {}", folds.join(", "))
            })
            .collect();
        (!parts.is_empty()).then(|| parts.join(", and "))
    }

    /// Every fold of the clause, in source order.
    pub(crate) fn folds(&self) -> impl Iterator<Item = &WrappingFold> {
        self.segments.iter().flat_map(|(_, _, folds)| folds.iter())
    }
}

fn collect_clauses(c: &Comprehension, f: &mut dyn FnMut(&str, &Source)) {
    match c {
        Comprehension::Clause { name, source } => f(name, source),
        Comprehension::Cartesian { children }
        | Comprehension::Zip { children, .. }
        | Comprehension::Union { children } => {
            for child in children {
                collect_clauses(child, f);
            }
        }
        Comprehension::Filter { child, .. } | Comprehension::Order { child, .. } => {
            collect_clauses(child, f)
        }
    }
}

/// A source's text read as an expression of the language, a
/// placeholder `{n}` as the name `n` it reads: `None` for text that is
/// no one expression, such as a bare list `1, 2`.
fn parse_source_expr(text: &str) -> Option<Expr> {
    let mut plain = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open..].find('}') else {
            break;
        };
        let inner = &rest[open + 1..open + close];
        plain.push_str(&rest[..open]);
        if !inner.is_empty()
            && inner
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        {
            plain.push_str(inner);
        } else {
            plain.push_str(&rest[open..=open + close]);
        }
        rest = &rest[open + close + 1..];
    }
    plain.push_str(rest);
    let tokens = super::lexer::lex(&plain).ok()?;
    super::parser::parse_expression(tokens).ok()
}

/// The value an operand of an operator has when the program is built,
/// when it is a literal or arithmetic over literals: the operand with
/// its `const`s inlined. Its own operations are not recorded here; the
/// compiler reports each as it lowers it.
fn operand_value(e: &Expr) -> Option<Value> {
    Finder {
        names: &|_| None,
        record: None,
        found: Vec::new(),
    }
    .value(e)
}

/// A walk of an expression that folds its integer operations as the
/// build does, each in its operands' family, and, when it records,
/// records each that wraps, at its site and position. A name is read
/// through `names`; a call, a cast, and any other form has no value
/// here, and its operands are walked.
struct Finder<'a> {
    names: &'a dyn Fn(&str) -> Option<Value>,
    record: Option<(&'a WrapSite, &'a str)>,
    found: Vec<WrappingFold>,
}

impl Finder<'_> {
    /// The value `e` has at build, when the walk can say, each integer
    /// operation in it folded and recorded when it wraps.
    fn value(&mut self, e: &Expr) -> Option<Value> {
        match e {
            Expr::IntLit(n, _) => Some(Value::U64(*n)),
            Expr::FloatLit(x, _) => Some(Value::F64(*x)),
            Expr::BoolLit(b, _) => Some(Value::Bool(*b)),
            Expr::Ident(name, _) => (self.names)(name),
            Expr::BinOp(l, kind @ (BinOpKind::Div | BinOpKind::Mod), r) => {
                let (lv, rv) = (self.value(l), self.value(r));
                let (lv, rv) = (lv?, rv?);
                let ty = family_of_values(&[lv.clone(), rv.clone()])?;
                let (a, b) = (in_family(&lv, ty)?, in_family(&rv, ty)?);
                // A zero divisor and `i64::MIN / -1` answer None.
                if b == 0 || (ty == PortType::I64 && a == i128::from(i64::MIN) && b == -1) {
                    return None;
                }
                // Both round toward zero, as `i64_div` and `i64_mod` do.
                let n = if matches!(kind, BinOpKind::Div) {
                    a / b
                } else {
                    a % b
                };
                Some(value_of(n, ty))
            }
            Expr::BinOp(l, kind @ (BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul), r) => {
                let lv = self.value(l);
                let rv = self.value(r);
                let (lv, rv) = (lv?, rv?);
                let op = match kind {
                    BinOpKind::Add => WrapOp::Add,
                    BinOpKind::Sub => WrapOp::Sub,
                    _ => WrapOp::Mul,
                };
                let ty = family_of_values(&[lv.clone(), rv.clone()])?;
                let values = [in_family(&lv, ty)?, in_family(&rv, ty)?];
                match WrappingFold::wraps(op, ty, &values) {
                    Some((_, wrapped)) => {
                        if let Some((site, at)) = self.record
                            && let Some(fold) = fold_of(site, at, op, ty, &[l, r], &values)
                        {
                            self.found.push(fold);
                        }
                        Some(value_of(wrapped, ty))
                    }
                    None => {
                        let exact = match op {
                            WrapOp::Add => values[0] + values[1],
                            WrapOp::Sub => values[0] - values[1],
                            _ => values[0] * values[1],
                        };
                        Some(value_of(exact, ty))
                    }
                }
            }
            Expr::UnaryNeg(inner, _) => match self.value(inner)? {
                Value::F64(x) => Some(Value::F64(-x)),
                Value::U64(n) => i64::try_from(n).ok().map(|n| Value::I64(-n)),
                Value::I64(n) => {
                    if let Some((site, at)) = self.record
                        && let Some(fold) = fold_of(
                            site,
                            at,
                            WrapOp::Neg,
                            PortType::I64,
                            &[inner],
                            &[i128::from(n)],
                        )
                    {
                        self.found.push(fold);
                    }
                    Some(Value::I64(n.wrapping_neg()))
                }
                _ => None,
            },
            other => {
                // Any other form, a call or a cast among them, is walked
                // for the operations in it; its own value is not one the
                // walk computes, so an operation over it is not judged.
                for child in children(other) {
                    self.value(child);
                }
                None
            }
        }
    }
}

/// The operand expressions of `e`.
fn children(e: &Expr) -> Vec<&Expr> {
    use crate::dsl::ast::Arg;
    match e {
        Expr::ArrayLit(items, _) => items.iter().collect(),
        Expr::Call(call) => call
            .args
            .iter()
            .map(|a| match a {
                Arg::Positional(e) | Arg::Named(_, e) => e,
            })
            .collect(),
        Expr::BinOp(l, _, r) => vec![l, r],
        Expr::UnaryNeg(e, _)
        | Expr::UnaryBitNot(e, _)
        | Expr::Cast(e, _, _)
        | Expr::Member { base: e, .. } => vec![e],
        _ => Vec::new(),
    }
}

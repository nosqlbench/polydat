// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Evaluating a comprehension's `where` predicate against a tuple.
//!
//! A [`CompiledPredicate`] parses the predicate once
//! ([`parse_predicate`]) and tests each tuple against the tree. `||`,
//! `&&`, `!`, the comparisons, and membership evaluate directly over
//! the tuple's values. `&&` and `||` evaluate their operands left to
//! right and stop at the first that decides the result, so filters
//! folded into one conjunction (R6) evaluate exactly what the chain
//! did; `!` negates its operand's truth. A
//! `{name}` the tuple does not bind resolves in the scope the tuple was
//! drawn in. Any other expression (arithmetic, a function call, a cast)
//! is evaluated as a Polydat expression over the tuple and that scope,
//! charged to the scope's ledger. In it a placeholder that is a whole
//! operand, such as a call argument, is bound to the value it reads,
//! with its type, and never written into the expression's text
//! ([`bind_operands`], [`eval_bound_expr_for`]): `regex_match({size},
//! "^1m$")` tests the string `size` is bound to, and
//! `f64_add({x}, 0.5)` adds to an infinity, a NaN or `-0.0` as it is.
//! A placeholder that is part of a larger token or inside a quoted
//! string substitutes text (comprehension_forms.md §3.1.5).
//!
//! An expression whose placeholders are all whole operands naming one
//! name is bound once, when the predicate is parsed, so a tuple only
//! looks up its operands' names. A predicate a host evaluates
//! ([`CompiledPredicate::new`]) writes each `u64`, `f64` and string
//! operand as its literal; one a program evaluates
//! (`CompiledPredicate::per_cycle`) writes every operand as an
//! `extern` of its type, so each expression is built once, and the build
//! builds it when it builds the comprehension
//! (`CompiledPredicate::prepare`, comprehension_forms.md §10.7.0). A
//! value a node answers None for at run time makes the expression None.
//!
//! Values compare as scalars: integers and floats compare numerically
//! with each other, strings and booleans with their own kind, and a
//! value of one kind is never equal to a value of another, so
//! `"s0" != 2` holds. Ordering values of different kinds is an error.
//! A string is quoted; a bare word is a name, and a predicate has no
//! names beside its elements. A predicate that does not parse is
//! evaluated whole as a Polydat expression.
//!
//! A value's truth, where `&&`, `||`, `!` or the predicate as a whole
//! reads one, is the language's one truth rule
//! ([`crate::ast::ValueRef::is_truthy`], polydat_grammar.md §7.2): an
//! element or an expression is read as the whole value it is, so
//! `where {s}` keeps a tuple whose `s` is a non-empty string other than
//! `"0"` and `"false"`, and `where {v}` one whose `v` is a non-empty
//! vector.
//!
//! None propagates (none_semantics.md Rule 1, comprehension_forms.md
//! §10.9.1). An element the tuple binds to None, and a name that
//! neither the tuple nor the scope binds, reads None, and so does a
//! bare word. A comparison, a membership test, a negation, and an
//! expression that reads None are None; `&&` and `||` stop at an
//! operand that is None, and are None. A predicate whose value is None
//! keeps no tuple.

use crate::ast::{Value, ValueRef};
use crate::dsl::compile::{BoundKernels, eval_bound_expr_for, eval_operands_for};
use crate::iteration::comprehension::ast::Comprehension;
use crate::iteration::comprehension::runtime::{RuntimeError, RuntimeTuple};
use crate::iteration::comprehension::source::{LiteralValue, Source};
use crate::kernel::interp::{Layered, Lookup, bind_operands};
use polydat_grammar::comprehension::predicate::{
    Comparison, Predicate, PredicateKind, PredicateLiteral, parse_predicate, predicate_reads,
};

/// A predicate parsed once, testing tuples.
#[derive(Debug, Clone)]
pub struct CompiledPredicate {
    text: String,
    tree: Predicate,
    /// The spans of the expressions evaluated through the language that
    /// read a bare word, which reads None, so each of them is None.
    bare: Vec<std::ops::Range<usize>>,
    /// Each expression evaluated through the language whose binding
    /// substitutes no text, bound once
    /// ([`operand_template`](crate::kernel::interp::operand_template)):
    /// a tuple then only looks up the names its operands read.
    bound: Vec<BoundNode>,
    /// The kernels its expressions are evaluated in, kept between
    /// tuples so a tuple only writes its operands and pulls.
    kernels: BoundKernels,
}

/// An expression of a predicate bound once: the text
/// [`bind_operands`] makes of it, and the name each operand reads.
#[derive(Debug, Clone)]
struct BoundNode {
    /// The expression's span in the predicate.
    span: std::ops::Range<usize>,
    /// The expression, each operand the name it is bound to.
    text: String,
    /// Each operand's name in [`Self::text`], in order.
    operands: Vec<String>,
    /// The name each operand reads, in the same order: a record
    /// member's path the wire it flattens to (`rec__n` for `{rec.n}`).
    names: Vec<String>,
    /// Each operand's placeholder body as written (`rec.n`), in the
    /// same order, which a refusal names.
    written: Vec<String>,
}

/// A value a predicate compares.
#[derive(Debug, Clone, PartialEq)]
enum Scalar {
    Int(i128),
    Float(f64),
    Str(String),
    Bool(bool),
}

impl std::fmt::Display for Scalar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Scalar::Int(n) => write!(f, "{n}"),
            Scalar::Float(x) => write!(f, "{x}"),
            Scalar::Str(s) => write!(f, "{s:?}"),
            Scalar::Bool(b) => write!(f, "{b}"),
        }
    }
}

impl CompiledPredicate {
    /// Parse `text`, for an evaluation a host asks for: each `u64`, `f64`
    /// and string operand of an expression the language evaluates is the
    /// literal of its value ([`BoundKernels::new`]).
    pub fn new(text: &str) -> Self {
        Self::with_kernels(text, BoundKernels::new())
    }

    /// Parse `text`, for a comprehension a program evaluates while it
    /// runs: each operand of an expression the language evaluates is an
    /// `extern` of its type ([`BoundKernels::per_cycle`]), so the
    /// expression is built once, whatever values its operands take.
    pub(crate) fn per_cycle(text: &str) -> Self {
        Self::with_kernels(text, BoundKernels::per_cycle())
    }

    /// Parse `text`, its expressions evaluated in `kernels`.
    fn with_kernels(text: &str, kernels: BoundKernels) -> Self {
        let tree = parse_predicate(text).unwrap_or(Predicate {
            kind: PredicateKind::Expr,
            span: 0..text.len(),
        });
        let mut bare = Vec::new();
        collect_bare(&tree, text, &mut bare);
        let mut bound = Vec::new();
        collect_bound(&tree, text, &bare, &mut bound);
        Self {
            text: text.to_string(),
            tree,
            bare,
            bound,
            kernels,
        }
    }

    /// Build each expression of the predicate that the language
    /// evaluates over operands of the types `type_of` gives the names
    /// they read, as the predicate's evaluation in a program will run it
    /// ([`Self::per_cycle`]), without evaluating it: what the build does
    /// when it builds the comprehension, so an expression that calls an
    /// unknown node, or has a type error over its operands' types, is
    /// refused then. An expression that reads a name `type_of` does not
    /// type, or whose type is known only when it is read (`dyn`), is
    /// built by the first tuple that reaches it, as is one whose text
    /// depends on its names' values. The refusal names the expression as
    /// written.
    pub(crate) fn prepare(
        &self,
        type_of: &dyn Fn(&str) -> Option<crate::ast::PortType>,
        ledger: &std::sync::Arc<crate::kernel::CompileLedger>,
    ) -> Result<(), String> {
        for node in &self.bound {
            let Some(types) = node
                .names
                .iter()
                .map(|name| type_of(name).and_then(operand_type))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let operands: Vec<(String, crate::ast::PortType)> =
                node.operands.iter().cloned().zip(types).collect();
            crate::dsl::compile::prepare_bound_expr(&node.text, &operands, ledger).map_err(
                |e| {
                    let written = |text: String| {
                        node.operands
                            .iter()
                            .zip(&node.written)
                            .rev()
                            .fold(text, |t, (operand, name)| {
                                t.replace(operand, &format!("{{{name}}}"))
                            })
                    };
                    e.map_text(written).to_string()
                },
            )?;
        }
        Ok(())
    }

    /// The predicate as written.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Whether `tuple`, drawn in `scope`, passes: the predicate's value
    /// is true. A predicate whose value is None keeps no tuple.
    pub fn keeps(&self, tuple: &RuntimeTuple, scope: &dyn Lookup) -> Result<bool, RuntimeError> {
        self.truth(&self.tree, tuple, scope)
            .map(|t| t.unwrap_or(false))
            .map_err(|message| RuntimeError::FilterEval {
                predicate: self.text.clone(),
                message,
            })
    }

    /// The truth of `node` over `tuple` by the one truth rule, `None`
    /// when its value is None. An element and an expression the
    /// language evaluates are read as the whole value they are, which
    /// need not be a scalar; any other node by the scalar it yields.
    fn truth(
        &self,
        node: &Predicate,
        tuple: &RuntimeTuple,
        scope: &dyn Lookup,
    ) -> Result<Option<bool>, String> {
        Ok(match &node.kind {
            PredicateKind::Element(name) => element(name, tuple, scope).map(|v| v.is_truthy()),
            PredicateKind::Arith(..) | PredicateKind::Expr => {
                self.expression(node, tuple, scope)?.map(|v| v.is_truthy())
            }
            _ => self.eval(node, tuple, scope)?.map(|v| truth(&v)),
        })
    }

    /// The value of the expression `node`, which the language
    /// evaluates, over `tuple`; `None` when it is None.
    fn expression(
        &self,
        node: &Predicate,
        tuple: &RuntimeTuple,
        scope: &dyn Lookup,
    ) -> Result<Option<Value>, String> {
        if self.bare.contains(&node.span) {
            return Ok(None);
        }
        let layered = Layered::new(tuple, scope);
        let layered: &dyn Lookup = &layered;
        // An expression bound once looks up its operands' names, and an
        // operand that reads None makes it None (Rule 1).
        if let Some(bound) = self.bound.iter().find(|b| b.span == node.span) {
            let mut operands: Vec<(String, Value)> = Vec::with_capacity(bound.names.len());
            for (operand, name) in bound.operands.iter().zip(&bound.names) {
                match lookup_wire(layered, name) {
                    None | Some(Value::None) => return Ok(None),
                    Some(value) => operands.push((operand.clone(), value)),
                }
            }
            let value = eval_operands_for(&bound.text, &operands, scope.ledger(), &self.kernels)
                .map_err(|e| e.map_text(|t| with_values(t, &operands)).to_string())?;
            return Ok((!matches!(value, Value::None)).then_some(value));
        }
        let text = node.text(&self.text);
        // Interpolating None yields None (Rule 1).
        let none = std::cell::Cell::new(false);
        // A placeholder that is a whole operand, such as a call
        // argument, is bound to the value it reads, which reaches the
        // call as it is and never as text (comprehension_forms.md
        // §3.1.5).
        // A record member's path reads the wire it flattens to.
        let read = |name: &str| {
            if name.contains('.') {
                lookup_wire(layered, &wire_of(name))
            } else {
                lookup_wire(layered, name)
            }
        };
        let bound = bind_operands(text, |name| match read(name) {
            None | Some(Value::None) => {
                none.set(true);
                None
            }
            Some(value) => Some(value),
        });
        if none.get() {
            return Ok(None);
        }
        let bound = bound?;
        let value = eval_bound_expr_for(&bound, scope.ledger(), &self.kernels)
            .map_err(|e| e.map_text(|t| with_values(t, &bound.operands)).to_string())?;
        Ok((!matches!(value, Value::None)).then_some(value))
    }

    /// The value of `node` over `tuple`, `None` when it is None.
    fn eval(
        &self,
        node: &Predicate,
        tuple: &RuntimeTuple,
        scope: &dyn Lookup,
    ) -> Result<Option<Scalar>, String> {
        Ok(Some(match &node.kind {
            PredicateKind::Or(parts) => {
                for part in parts {
                    let Some(value) = self.truth(part, tuple, scope)? else {
                        return Ok(None);
                    };
                    if value {
                        return Ok(Some(Scalar::Bool(true)));
                    }
                }
                Scalar::Bool(false)
            }
            PredicateKind::And(parts) => {
                for part in parts {
                    let Some(value) = self.truth(part, tuple, scope)? else {
                        return Ok(None);
                    };
                    if !value {
                        return Ok(Some(Scalar::Bool(false)));
                    }
                }
                Scalar::Bool(true)
            }
            PredicateKind::Not(inner) => {
                let Some(value) = self.truth(inner, tuple, scope)? else {
                    return Ok(None);
                };
                Scalar::Bool(!value)
            }
            PredicateKind::Compare(op, a, b) => {
                let Some(a) = self.eval(a, tuple, scope)? else {
                    return Ok(None);
                };
                let Some(b) = self.eval(b, tuple, scope)? else {
                    return Ok(None);
                };
                Scalar::Bool(compare(*op, &a, &b)?)
            }
            PredicateKind::In(needle, items) => {
                let Some(needle) = self.eval(needle, tuple, scope)? else {
                    return Ok(None);
                };
                let mut hit = false;
                for item in items {
                    let Some(item) = self.eval(item, tuple, scope)? else {
                        return Ok(None);
                    };
                    hit |= scalar_eq(&needle, &item);
                }
                Scalar::Bool(hit)
            }
            PredicateKind::Element(name) => {
                let Some(value) = element(name, tuple, scope) else {
                    return Ok(None);
                };
                scalar(&value).ok_or_else(|| {
                    // The element as written: a member's path as its path.
                    let written = node.text(&self.text).trim_matches(['(', ')', ' ']);
                    not_scalar(written, &value)
                })?
            }
            PredicateKind::Literal(literal) => match literal {
                PredicateLiteral::Int(n) => Scalar::Int(*n),
                PredicateLiteral::Float(f) => Scalar::Float(*f),
                PredicateLiteral::Str(s) => Scalar::Str(s.clone()),
                PredicateLiteral::Bool(b) => Scalar::Bool(*b),
            },
            PredicateKind::Arith(..) | PredicateKind::Expr => {
                let Some(value) = self.expression(node, tuple, scope)? else {
                    return Ok(None);
                };
                let text = node.text(&self.text);
                scalar(&value).ok_or_else(|| not_scalar(text, &value))?
            }
        }))
    }
}

/// The type of the value a predicate's operand reads from a wire or an
/// element declared `ty`, where every value of it is of one type: the
/// type itself for a value's own type, and `f64` for an `f32` or `f16`,
/// which a predicate reads through the number it holds. `None` where the
/// value's type is known only when it is read (`dyn`), or a value is
/// carried in a wider one (`u32` in a `u64`).
fn operand_type(ty: crate::ast::PortType) -> Option<crate::ast::PortType> {
    use crate::ast::PortType as P;
    match ty {
        P::U64
        | P::I64
        | P::U128
        | P::I128
        | P::F64
        | P::Bool
        | P::Str
        | P::Bytes
        | P::Json
        | P::VecF32
        | P::VecI32
        | P::VecF64
        | P::VecI64
        | P::VecF16
        | P::VecI16
        | P::VecI8
        | P::VecU64
        | P::VecBool
        | P::VecStr => Some(ty),
        P::F32 | P::F16 => Some(P::F64),
        _ => None,
    }
}

/// Each expression under `node` that the evaluator hands to the language,
/// reads no bare word, and binds to a text that substitutes no text
/// ([`operand_template`](crate::kernel::interp::operand_template)),
/// bound once.
fn collect_bound(
    node: &Predicate,
    text: &str,
    bare: &[std::ops::Range<usize>],
    out: &mut Vec<BoundNode>,
) {
    match &node.kind {
        PredicateKind::Or(parts) | PredicateKind::And(parts) => {
            for part in parts {
                collect_bound(part, text, bare, out);
            }
        }
        PredicateKind::Not(inner) => collect_bound(inner, text, bare, out),
        PredicateKind::Compare(_, a, b) => {
            collect_bound(a, text, bare, out);
            collect_bound(b, text, bare, out);
        }
        PredicateKind::In(needle, items) => {
            collect_bound(needle, text, bare, out);
            for item in items {
                collect_bound(item, text, bare, out);
            }
        }
        PredicateKind::Element(_) | PredicateKind::Literal(_) => {}
        PredicateKind::Arith(..) | PredicateKind::Expr => {
            if bare.contains(&node.span) {
                return;
            }
            if let Some((bound, written)) = crate::kernel::interp::operand_template(node.text(text))
            {
                out.push(BoundNode {
                    span: node.span.clone(),
                    text: bound,
                    operands: (0..written.len())
                        .map(|i| format!("{}{i}", crate::kernel::interp::OPERAND_PREFIX))
                        .collect(),
                    names: written.iter().map(|w| wire_of(w)).collect(),
                    written,
                });
            }
        }
    }
}

/// `message` with each of `operands`' names written as the value it is
/// bound to, the last first so `__operand_1` is not read inside
/// `__operand_10`: an error names what the expression read.
fn with_values(message: String, operands: &[(String, Value)]) -> String {
    operands.iter().rev().fold(message, |m, (name, value)| {
        m.replace(name, &value.to_display_string())
    })
}

/// The value the tuple binds to `name`, or the scope does when the tuple
/// binds it not; `None` when it is None or bound nowhere.
fn element(name: &str, tuple: &RuntimeTuple, scope: &dyn Lookup) -> Option<Value> {
    let value = match tuple.iter().find(|(n, _)| n == name) {
        Some((_, v)) => Some(v.clone()),
        None => lookup_wire(scope, name),
    };
    value.filter(|v| !matches!(v, Value::None))
}

/// What `scope` binds the wire `name` to: the wire, or where the scope
/// has no such wire and `name` is a record member's (`rec__n`), the
/// member's dotted name, which is how a member of a record of a scope
/// around this one reaches it (type_system.md §8.5). The dotted name is
/// asked for only when the wire is not bound.
// Inlined into each tuple's lookup: out of line, a lookup through the
// layered scope an expression builds is no longer one its caller can
// resolve, which costs every predicate expression's operand.
#[inline(always)]
fn lookup_wire<L: Lookup + ?Sized>(scope: &L, name: &str) -> Option<Value> {
    match scope.lookup(name) {
        Some(value) => Some(value),
        None => lookup_dotted(scope, name),
    }
}

/// [`lookup_wire`]'s read of a record member's dotted name, where the
/// wire is not bound.
#[cold]
fn lookup_dotted<L: Lookup + ?Sized>(scope: &L, name: &str) -> Option<Value> {
    (name.contains("__") && !name.starts_with("__"))
        .then(|| scope.lookup(&name.replace("__", ".")))
        .flatten()
}

/// The wire a placeholder's body reads: the body, or for a record
/// member's path (`rec.n`) the wire its levels flatten to (`rec__n`).
fn wire_of(body: &str) -> String {
    if body.contains('.') {
        body.replace('.', "__")
    } else {
        body.to_string()
    }
}

/// The spans of the expressions under `node` that the evaluator hands to
/// the language and that read a bare word.
fn collect_bare(node: &Predicate, text: &str, out: &mut Vec<std::ops::Range<usize>>) {
    match &node.kind {
        PredicateKind::Or(parts) | PredicateKind::And(parts) => {
            for part in parts {
                collect_bare(part, text, out);
            }
        }
        PredicateKind::Not(inner) => collect_bare(inner, text, out),
        PredicateKind::Compare(_, a, b) => {
            collect_bare(a, text, out);
            collect_bare(b, text, out);
        }
        PredicateKind::In(needle, items) => {
            collect_bare(needle, text, out);
            for item in items {
                collect_bare(item, text, out);
            }
        }
        PredicateKind::Element(_) | PredicateKind::Literal(_) => {}
        PredicateKind::Arith(..) | PredicateKind::Expr => {
            if !predicate_reads(node.text(text)).bare.is_empty() {
                out.push(node.span.clone());
            }
        }
    }
}

/// The kind every value of an element has, as its source declares it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueKind {
    /// Unsigned integers: a range, or a list of integers.
    Int,
    /// Floats: a list of floats, or a continuous interval.
    Float,
    /// Strings.
    Str,
    /// Booleans.
    Bool,
}

impl CompiledPredicate {
    /// Whether no evaluation of the predicate can fail over tuples whose
    /// elements have the kinds `kind_of` gives, `None` for an element of
    /// unknown or mixed kind (comprehension_forms.md §10.2 R5).
    ///
    /// The answer is read off the predicate's tree. `||`, `&&`, and `!`
    /// are total over operands that are total, since every value has a
    /// truth (polydat_grammar.md §7.2). `==`, `!=`, and membership
    /// are total over total operands, since values of different kinds
    /// are unequal; an ordering comparison is total only when both sides
    /// are numbers, both strings, or both booleans. Arithmetic is total
    /// over numeric operands, dividing only by a non-zero constant. An
    /// element is total when its kind is known, a literal always is, and
    /// any other expression (a function call, a cast, a bitwise
    /// operator) can fail.
    pub fn is_total(&self, kind_of: &dyn Fn(&str) -> Option<ValueKind>) -> bool {
        total_kind(&self.tree, kind_of).is_some()
    }
}

/// The kind of value `node` yields when no evaluation of it can fail,
/// or `None` when one can.
fn total_kind(node: &Predicate, kind_of: &dyn Fn(&str) -> Option<ValueKind>) -> Option<ValueKind> {
    use polydat_grammar::ast::BinOpKind;
    let truthful = |p: &Predicate| total_kind(p, kind_of).is_some();
    match &node.kind {
        PredicateKind::Or(parts) | PredicateKind::And(parts) => {
            parts.iter().all(truthful).then_some(ValueKind::Bool)
        }
        PredicateKind::Not(inner) => truthful(inner).then_some(ValueKind::Bool),
        PredicateKind::Compare(op, a, b) => {
            let (a, b) = (total_kind(a, kind_of)?, total_kind(b, kind_of)?);
            let ordered = matches!(
                (a, b),
                (
                    ValueKind::Int | ValueKind::Float,
                    ValueKind::Int | ValueKind::Float
                ) | (ValueKind::Str, ValueKind::Str)
                    | (ValueKind::Bool, ValueKind::Bool)
            );
            (matches!(op, Comparison::Eq | Comparison::Ne) || ordered).then_some(ValueKind::Bool)
        }
        PredicateKind::In(needle, items) => {
            total_kind(needle, kind_of)?;
            for item in items {
                total_kind(item, kind_of)?;
            }
            Some(ValueKind::Bool)
        }
        PredicateKind::Element(name) => kind_of(name),
        PredicateKind::Literal(literal) => Some(match literal {
            PredicateLiteral::Int(_) => ValueKind::Int,
            PredicateLiteral::Float(_) => ValueKind::Float,
            PredicateLiteral::Str(_) => ValueKind::Str,
            PredicateLiteral::Bool(_) => ValueKind::Bool,
        }),
        PredicateKind::Arith(op, a, b) => {
            // A literal operand is part of the expression's text, which
            // the language reads, so it is total only when the language
            // reads it back as itself: a non-negative integer within
            // `u64`, or a non-negative float. An element is bound to its
            // value and is read as it is.
            let operand = |p: &Predicate| {
                let fits = match &p.kind {
                    PredicateKind::Literal(PredicateLiteral::Int(n)) => u64::try_from(*n).is_ok(),
                    PredicateKind::Literal(PredicateLiteral::Float(f)) => *f >= 0.0,
                    _ => true,
                };
                total_kind(p, kind_of)
                    .filter(|k| fits && matches!(k, ValueKind::Int | ValueKind::Float))
            };
            let (ka, kb) = (operand(a)?, operand(b)?);
            if matches!(op, BinOpKind::Div | BinOpKind::Mod) {
                let non_zero_constant = match &b.kind {
                    PredicateKind::Literal(PredicateLiteral::Int(n)) => *n != 0,
                    PredicateKind::Literal(PredicateLiteral::Float(f)) => *f != 0.0,
                    _ => false,
                };
                if !non_zero_constant {
                    return None;
                }
            }
            Some(
                if ka == ValueKind::Int && kb == ValueKind::Int && *op != BinOpKind::Pow {
                    ValueKind::Int
                } else {
                    ValueKind::Float
                },
            )
        }
        PredicateKind::Expr => None,
    }
}

/// The kind of every value `name` takes in `c`: the kind its clause's
/// source declares, the same in every branch of a union, or `None` when
/// a source's values are of unknown or mixed kind or `c` does not bind
/// `name`.
pub fn element_kind(c: &Comprehension, name: &str) -> Option<ValueKind> {
    let mut kinds = Vec::new();
    collect_kinds(c, name, &mut kinds);
    let first = (*kinds.first()?)?;
    kinds.iter().all(|k| *k == Some(first)).then_some(first)
}

fn collect_kinds(c: &Comprehension, name: &str, out: &mut Vec<Option<ValueKind>>) {
    match c {
        Comprehension::Clause { name: n, source } if n == name => out.push(source_kind(source)),
        Comprehension::Clause { .. } => {}
        Comprehension::Cartesian { children }
        | Comprehension::Zip { children, .. }
        | Comprehension::Union { children } => {
            for child in children {
                collect_kinds(child, name, out);
            }
        }
        Comprehension::Filter { child, .. } | Comprehension::Order { child, .. } => {
            collect_kinds(child, name, out);
        }
    }
}

/// The kind of every value `source` yields, when it declares one.
fn source_kind(source: &Source) -> Option<ValueKind> {
    match source {
        Source::IntRange { .. } => Some(ValueKind::Int),
        Source::ContinuousInterval { .. } | Source::Distribution { .. } => Some(ValueKind::Float),
        Source::Literal { values } => {
            let kind = |v: &LiteralValue| match v {
                LiteralValue::Int(_) | LiteralValue::UInt(_) => Some(ValueKind::Int),
                LiteralValue::Float(_) => Some(ValueKind::Float),
                LiteralValue::String(_) => Some(ValueKind::Str),
                LiteralValue::Bool(_) => Some(ValueKind::Bool),
                LiteralValue::Json(_) => None,
            };
            let first = kind(values.first()?)?;
            values
                .iter()
                .all(|v| kind(v) == Some(first))
                .then_some(first)
        }
        Source::Generator { .. } | Source::WorkloadParamList { .. } => None,
    }
}

/// Why `shown`, of value `value`, is no operand a predicate compares:
/// its type, and its text, never a Rust form of the value.
fn not_scalar(shown: &str, value: &Value) -> String {
    format!(
        "`{shown}` is a {}, `{}`, and a predicate compares numbers, strings and bools",
        value.type_name(),
        value.to_display_string()
    )
}

/// The scalar a value carries; a JSON list's item compares as its own
/// scalar.
fn scalar(value: &Value) -> Option<Scalar> {
    Some(match value {
        Value::U64(n) => Scalar::Int(i128::from(*n)),
        Value::I64(n) => Scalar::Int(i128::from(*n)),
        Value::F64(f) => Scalar::Float(*f),
        Value::Str(s) => Scalar::Str(s.to_string()),
        Value::Bool(b) => Scalar::Bool(*b),
        Value::Json(j) => match j.as_ref() {
            serde_json::Value::Number(n) if n.is_i64() => Scalar::Int(i128::from(n.as_i64()?)),
            serde_json::Value::Number(n) if n.is_u64() => Scalar::Int(i128::from(n.as_u64()?)),
            serde_json::Value::Number(n) => Scalar::Float(n.as_f64()?),
            serde_json::Value::String(s) => Scalar::Str(s.clone()),
            serde_json::Value::Bool(b) => Scalar::Bool(*b),
            _ => return None,
        },
        _ => return None,
    })
}

/// A scalar's truth, by the one truth rule
/// ([`crate::ast::ValueRef::is_truthy`]): an integer of any width is
/// false at zero, and a float, a string and a boolean as their values
/// are.
fn truth(value: &Scalar) -> bool {
    match value {
        Scalar::Int(n) => *n != 0,
        Scalar::Float(f) => ValueRef::F64(*f).is_truthy(),
        Scalar::Str(s) => ValueRef::Str(s).is_truthy(),
        Scalar::Bool(b) => ValueRef::Bool(*b).is_truthy(),
    }
}

fn scalar_eq(a: &Scalar, b: &Scalar) -> bool {
    match (a, b) {
        (Scalar::Int(x), Scalar::Float(y)) | (Scalar::Float(y), Scalar::Int(x)) => {
            (*x as f64) == *y
        }
        _ => a == b,
    }
}

/// The kind a comparison reads a scalar as, in the one table of
/// statements and predicates ([`crate::dsl::family::comparison`]).
fn kind(value: &Scalar) -> crate::dsl::family::CompareKind {
    use crate::dsl::family::CompareKind;
    match value {
        Scalar::Int(_) | Scalar::Float(_) => CompareKind::Number,
        Scalar::Str(_) => CompareKind::Str,
        Scalar::Bool(_) => CompareKind::Bool,
    }
}

/// `a op b` by the one table of comparisons (polydat_grammar.md §7),
/// the statement language's: values of one kind compare by value, a
/// string by its bytes; values of two kinds are never equal, which a
/// tuple's comparison answers (a statement's, whose kinds are known when
/// the program is built, is refused then); and an ordering of two kinds
/// is an error.
fn compare(op: Comparison, a: &Scalar, b: &Scalar) -> Result<bool, String> {
    use crate::dsl::family::{Comparison as Read, comparison};
    use std::cmp::Ordering;
    let ordered = !matches!(op, Comparison::Eq | Comparison::Ne);
    match comparison(kind(a), kind(b), ordered) {
        Err(why) => return Err(format!("cannot order {a} and {b}: {why}")),
        Ok(Read::Unequal) => return Ok(op == Comparison::Ne),
        Ok(Read::ByValue) => {}
    }
    let ordering = match op {
        Comparison::Eq => return Ok(scalar_eq(a, b)),
        Comparison::Ne => return Ok(!scalar_eq(a, b)),
        _ => match (a, b) {
            (Scalar::Int(x), Scalar::Int(y)) => Some(x.cmp(y)),
            (Scalar::Float(x), Scalar::Float(y)) => x.partial_cmp(y),
            (Scalar::Int(x), Scalar::Float(y)) => (*x as f64).partial_cmp(y),
            (Scalar::Float(x), Scalar::Int(y)) => x.partial_cmp(&(*y as f64)),
            (Scalar::Str(x), Scalar::Str(y)) => Some(x.cmp(y)),
            (Scalar::Bool(x), Scalar::Bool(y)) => Some(x.cmp(y)),
            _ => return Err(format!("cannot order {a} and {b}")),
        },
    };
    // A NaN is unordered: no ordering comparison holds.
    Ok(ordering.is_some_and(|o| match op {
        Comparison::Lt => o == Ordering::Less,
        Comparison::Le => o != Ordering::Greater,
        Comparison::Gt => o == Ordering::Greater,
        _ => o != Ordering::Less,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::PortType;
    use crate::derive_support::DeclaredValue;
    use crate::kernel::interp::NoScope;
    use std::sync::Arc;

    fn tuple(bindings: &[(&str, Value)]) -> RuntimeTuple {
        bindings
            .iter()
            .map(|(n, v)| ((*n).to_string(), v.clone()))
            .collect()
    }

    fn keeps(predicate: &str, t: &RuntimeTuple) -> bool {
        CompiledPredicate::new(predicate)
            .keeps(t, &NoScope::new())
            .unwrap()
    }

    /// `!` binds tighter than `&&` and `||`: `!{done} || {retry}` keeps
    /// a tuple that is not done, and one that is done and retried.
    #[test]
    fn not_binds_tighter_than_or() {
        for (done, retry, kept) in [
            (false, false, true),
            (false, true, true),
            (true, false, false),
            (true, true, true),
        ] {
            let t = tuple(&[("done", Value::Bool(done)), ("retry", Value::Bool(retry))]);
            assert_eq!(keeps("!{done} || {retry}", &t), kept, "{done} {retry}");
            assert_eq!(keeps("!({done} || {retry})", &t), !done && !retry);
            assert_eq!(keeps("!{done} && {retry}", &t), !done && retry);
        }
    }

    /// Each operator pair evaluates as the one precedence table groups
    /// it, checked against the grouping written out, over every
    /// assignment of three booleans and small integers.
    #[test]
    fn every_operator_pair_evaluates_as_grouped() {
        let pairs = [
            ("{a} || {b} && {c}", "{a} || ({b} && {c})"),
            ("{a} && {b} || {c}", "({a} && {b}) || {c}"),
            ("!{a} || {b}", "(!{a}) || {b}"),
            ("!{a} && {b}", "(!{a}) && {b}"),
            ("{a} == {b} || {c}", "({a} == {b}) || {c}"),
            ("{a} || {b} == {c}", "{a} || ({b} == {c})"),
            ("{a} != {b} && {c}", "({a} != {b}) && {c}"),
            (
                "{x} < 2 || {y} >= 1 && {a}",
                "({x} < 2) || (({y} >= 1) && {a})",
            ),
            ("{x} + 1 > {y} + {y}", "({x} + 1) > ({y} + {y})"),
            (
                "{x} + {x} == {y} + 1 || {c}",
                "(({x} + {x}) == ({y} + 1)) || {c}",
            ),
            ("{x} < {y} == {a}", "({x} < {y}) == {a}"),
            ("{x} in [0, 2] || {a}", "({x} in [0, 2]) || {a}"),
            ("!{a} == {b}", "(!{a}) == {b}"),
        ];
        for bits in 0..8u8 {
            for x in 0..3u64 {
                for y in 0..3u64 {
                    let t = tuple(&[
                        ("a", Value::Bool(bits & 1 != 0)),
                        ("b", Value::Bool(bits & 2 != 0)),
                        ("c", Value::Bool(bits & 4 != 0)),
                        ("x", Value::U64(x)),
                        ("y", Value::U64(y)),
                    ]);
                    for (bare, grouped) in pairs {
                        assert_eq!(keeps(bare, &t), keeps(grouped, &t), "{bare} at {t:?}");
                    }
                }
            }
        }
    }

    /// Totality is read off the tree against the elements' kinds: what
    /// can fail is an ordering of unlike kinds, arithmetic over a string or a negative literal, division by
    /// anything but a non-zero constant, an element of unknown kind, and
    /// any call or cast. (The integration suite evaluates each total
    /// predicate here over values of its kinds, with the node library
    /// that arithmetic calls into.)
    #[test]
    fn totality_is_read_off_the_tree() {
        let kind_of = |name: &str| match name {
            "k" | "m" => Some(ValueKind::Int),
            "x" => Some(ValueKind::Float),
            "w" => Some(ValueKind::Str),
            "b" => Some(ValueKind::Bool),
            _ => None,
        };
        let total = [
            "{k} > 1",
            "{k} < {x}",
            "{w} == 2",
            "{w} != {k} && {b}",
            "{w} >= \"m\" || !{b}",
            "{k} in [1, \"a\", true]",
            "{k} * 2 + 1 > {m}",
            "{k} - {m} >= 0",
            "{k} / 2 == 1",
            "{x} % 1.5 < 1",
            "{k} ** 2 > {x}",
            "{k} + 1",
            "{x}",
            // Every value has a truth, a string's included.
            "{w}",
            "{w} && {b}",
            "!{w} || {k}",
        ];
        let partial = [
            "{w} > 2",
            "{b} < 1",
            "{k} / {m} == 1",
            "{k} % 0 == 1",
            "{w} + 1 > 2",
            "{k} + -1 > 2",
            "{z} > 1",
            "u64_add({k}, 1) > 2",
            "{x} as u64 > 2",
            "{k} & 1 == 1",
        ];
        for p in total {
            assert!(CompiledPredicate::new(p).is_total(&kind_of), "{p}");
        }
        for p in partial {
            assert!(!CompiledPredicate::new(p).is_total(&kind_of), "{p}");
        }
    }

    /// A string is quoted. A bare word is a name, which nothing binds, so
    /// it reads None and the predicate keeps no tuple, a hyphenated one
    /// (a subtraction of names) included. An unknown function is still
    /// an error.
    #[test]
    fn a_bare_word_is_a_name_that_reads_none() {
        let t = tuple(&[("region", Value::Str(Arc::from("us-east")))]);
        assert!(keeps("{region} == \"us-east\"", &t));
        for predicate in [
            "{region} == us-east",
            "{region} in [us-west, \"us-east\"]",
            "{region} != eu",
            "!({region} != eu)",
            "u64_add(1, width) > 0",
        ] {
            assert!(!keeps(predicate, &t), "{predicate}");
        }
        let error = CompiledPredicate::new("nosuch({region}) > 1")
            .keeps(&t, &NoScope::new())
            .unwrap_err()
            .to_string();
        assert!(error.contains("nosuch"), "{error}");
    }

    /// Values of different kinds are unequal, and ordering them is an
    /// error naming both.
    #[test]
    fn mixed_kinds_are_unequal_and_unordered() {
        let t = tuple(&[("c", Value::Str(Arc::from("s0")))]);
        assert!(keeps("{c} != 2", &t));
        assert!(!keeps("{c} == 2", &t));
        assert!(keeps("{c} == \"s0\"", &t));
        assert!(keeps("{c} == 's0'", &t));
        // An operand after the one that decides is not evaluated.
        assert!(!keeps("{c} == 2 && {c} > 2", &t));
        assert!(keeps("{c} != 2 || {c} > 2", &t));
        let error = CompiledPredicate::new("{c} > 2")
            .keeps(&t, &NoScope::new())
            .unwrap_err();
        assert!(
            error.to_string().contains("cannot order \"s0\" and 2"),
            "{error}"
        );
    }

    /// A bare operand reads by the one truth rule, whatever its kind:
    /// alone, under `!`, and as an operand of `&&` and `||`, whether the
    /// tuple binds it or the scope does. A comparison stays a comparison.
    #[test]
    fn a_bare_operand_reads_by_the_one_truth_rule() {
        use crate::ast::SliceArc;
        let json = |s: &str| Value::Json(Arc::new(serde_json::from_str(s).unwrap()));
        let cases = [
            (Value::U64(0), false),
            (Value::U64(3), true),
            (Value::I64(0), false),
            (Value::I64(-1), true),
            (Value::F64(0.0), false),
            (Value::F64(-0.0), false),
            (Value::F64(f64::NAN), true),
            (Value::Bool(false), false),
            (Value::Bool(true), true),
            (Value::Str(Arc::from("")), false),
            (Value::Str(Arc::from("0")), false),
            (Value::Str(Arc::from("false")), false),
            (Value::Str(Arc::from("no")), true),
            (Value::Bytes(Arc::from(&[][..])), false),
            (Value::Bytes(Arc::from(&[0u8][..])), true),
            (json("null"), false),
            (json("0"), false),
            (json("\"0\""), false),
            (json("[]"), false),
            (json("[0]"), true),
            (json("{}"), false),
            (json("{\"k\": null}"), true),
            (Value::VecF32(SliceArc::from_vec(vec![])), false),
            (Value::VecF32(SliceArc::from_vec(vec![0.0])), true),
            (Value::VecStr(SliceArc::from_vec(vec![])), false),
            (Value::VecStr(SliceArc::from_vec(vec![Arc::from("")])), true),
        ];
        for (value, truth) in cases {
            assert_eq!(value.is_truthy(), truth, "{value:?}");
            let t = tuple(&[("c", value.clone()), ("one", Value::U64(1))]);
            assert_eq!(keeps("{c}", &t), truth, "{{c}} over {value:?}");
            assert_eq!(keeps("!{c}", &t), !truth, "!{{c}} over {value:?}");
            assert_eq!(keeps("{c} && {one}", &t), truth, "&& over {value:?}");
            assert_eq!(keeps("{c} || !{one}", &t), truth, "|| over {value:?}");
            // A name of the scope, not of the tuple, reads the same.
            let scoped = Scoped(value.clone(), NoScope::new());
            let only_one = tuple(&[("one", Value::U64(1))]);
            assert_eq!(
                CompiledPredicate::new("{c}")
                    .keeps(&only_one, &scoped)
                    .unwrap(),
                truth,
                "scope's {{c}} over {value:?}"
            );
        }
        let t = tuple(&[("c", Value::Str(Arc::from("0")))]);
        assert!(keeps("{c} == \"0\"", &t));
    }

    /// A scope that binds `c` to one value.
    struct Scoped(Value, NoScope);

    /// Its value is known by its variant, so it is declared `Dyn`.
    impl Lookup for Scoped {
        fn lookup_declared(&self, name: &str) -> Option<DeclaredValue> {
            (name == "c").then(|| DeclaredValue::new(self.0.clone(), PortType::Dyn))
        }
        fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
            self.1.ledger()
        }
    }

    /// A function call evaluates as a Polydat expression over the tuple.
    #[test]
    fn a_call_evaluates_through_the_kernel() {
        let t = tuple(&[("a", Value::U64(3)), ("b", Value::U64(5))]);
        assert!(keeps("u64_add({a}, {b}) > 7", &t));
        assert!(!keeps("u64_add({a}, {b}) > 8", &t));
        assert!(keeps("!(u64_add({a}, {b}) > 8)", &t));
    }

    /// An element nothing binds and an element bound to None read None
    /// (none_semantics.md Rule 1): every operator over None is None, and
    /// a predicate whose value is None keeps no tuple. `&&` and `||`
    /// stop at the first operand that decides them, so an operand after
    /// it is not read, and at an operand that is None.
    #[test]
    fn none_propagates_and_keeps_no_tuple() {
        let unbound = tuple(&[("k", Value::U64(1))]);
        let bound_none = tuple(&[("k", Value::U64(1)), ("z", Value::None)]);
        for t in [&unbound, &bound_none] {
            for predicate in [
                "{z} > 1",
                "{z} != 1",
                "!({z} == 1)",
                "{z} in [1, 2]",
                "{k} in [{z}, 1]",
                "{z} + 1 > 0",
                "u64_add({z}, 1) > 0",
                "{z} > 1 || {k} == 1",
                "{k} == 1 && {z} != 1",
                "{k} == 1 && !({z} > 1)",
            ] {
                assert!(!keeps(predicate, t), "{predicate} over {t:?}");
            }
            assert!(keeps("{k} == 1 || {z} > 1", t));
            assert!(!keeps("{k} == 2 && {z} > 1", t));
        }
    }
}

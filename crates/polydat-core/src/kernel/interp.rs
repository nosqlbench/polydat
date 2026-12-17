// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `{name}`-style template interpolation against a Polydat Kernel.
//!
//! Polydat's one name-resolution surface (expression_engine.md §3.2).
//! It lives in the kernel module because the operation is a general
//! kernel facility, not a comprehension concern: the comprehension
//! runtime uses it, synthesisers use it, and the executor uses it,
//! and none of them depends on the comprehension AST's shape.
//!
//! ## Functions
//!
//! - [`interpolate_via_kernel`] — looks up `{name}` placeholders
//!   against the kernel's chain-aware bindings via
//!   [`PolydatKernel::lookup`].
//! - [`interpolate_with_lookup`] — the generic engine; the
//!   `lookup` closure decides where each leaf's value comes
//!   from. Used by callers that compose their own lookup over
//!   the kernel plus workload params plus synthesis-time
//!   probes.
//! - [`bind_operands`] — for an expression: a placeholder that is
//!   a whole operand is bound to its value, with its type, and
//!   every other placeholder substitutes text.
//! - [`whole_placeholder`] — whether a text is one placeholder
//!   and nothing else.
//! - [`collect_string_interp_refs`] — extracts the placeholder
//!   names from a text without doing substitution.
//!
//! ## Semantics
//!
//! Iterative leaf-placeholder substitution with escape handling
//! and a round cap:
//!
//! - **Leaf**: `{name}` whose body contains no further `{`. The
//!   dynamic form `{a_{b}_c}` is resolved by first substituting
//!   `{b}`, then re-scanning for the resulting `{a_<b-value>_c}`
//!   as a leaf.
//! - **Escape**: `\{` and `\}` pass through as literal `{` /
//!   `}` and are removed from the final string.
//! - **Round cap**: if substitution doesn't stabilize in
//!   `ROUND_HARD` iterations, returns Err (the input had
//!   cyclic placeholders).
//! - **Unresolved name**: any `{name}` that survives the
//!   substitution rounds errors with a diagnostic naming the
//!   missing binding.

use std::collections::HashSet;

use crate::ast::{PortType, Value};
use crate::derive_support::DeclaredValue;
use crate::kernel::PolydatKernel;

/// Name resolution for comprehension sources and predicates: what a
/// `{name}` placeholder or a bare identifier reads. The interpreter
/// kernel is one; a [`Layered`] view puts a tuple's bindings in front of
/// another, so opening a traversal needs no kernel of the engine that
/// opens it (engines.md §3.6).
///
/// A scope answers a name with its value as the wire carries it and the
/// type the wire declares ([`DeclaredValue`]), because a value's variant
/// does not always say its type: an `f32` or `f16` rides as its bit
/// pattern in `Value::U64`. A source or a predicate reads the name
/// through `<dyn Lookup>::lookup`, the one read of a scope's names,
/// which decodes the value by that type as an untyped
/// reader does (type_system.md §2.3): an `f32` or `f16` is the `f64`
/// holding its number, so `{w} > 1` compares the number and not its
/// bits, whichever scope answers. A scope whose values are known by
/// their variant (a host's own parameters, a tuple's elements) declares
/// them [`PortType::Dyn`].
///
/// [`Self::lookup`] is the one read, on every scope: the interpreter's
/// kernel, a kernel of any engine through [`KernelLookup`], a
/// [`Layered`] view, [`NoScope`], and a host's own.
pub trait Lookup {
    /// The value `name` denotes here, as its wire carries it, with the
    /// type the wire declares; `None` when the name resolves to nothing.
    fn lookup_declared(&self, name: &str) -> Option<DeclaredValue>;

    /// The compile ledger of the program tree this scope belongs to:
    /// what a source or predicate that has to compile is charged to.
    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger>;

    /// The value `name` denotes here, read as its declared type reads it
    /// ([`DeclaredValue::into_untyped`]): an `f32` or `f16` is the `f64`
    /// holding its number, and every other value is itself. This is the
    /// read every source and predicate makes of a scope.
    fn lookup(&self, name: &str) -> Option<Value> {
        self.lookup_declared(name).map(DeclaredValue::into_untyped)
    }
}

impl Lookup for PolydatKernel {
    /// The canonical scope-aware read (scope_model.md §5): own-scope
    /// folded outputs shadow inherited extern values, with
    /// auto-passthrough outputs falling through to the input slot
    /// transparently.
    ///
    /// Resolution order:
    /// 1. Folded output buffer (compile-time constants).
    /// 2. Cell-aware input read (covers extern values bound by the
    ///    binder, auto-passthrough outputs from `input ...: u64` /
    ///    `extern`, and `shared`-cell-backed slots — the cell is queried
    ///    on every read so reads pick up writes from sibling kernels
    ///    intrinsically).
    ///
    /// `None` when the name doesn't resolve in either tier or when the
    /// resolved value is `Value::None` (unset). A dotted name follows the
    /// field-access wire convention: `a.b` is the wire `a__b`.
    ///
    /// The value is declared with a constant's output type, or an
    /// input's type as its readers see it.
    fn lookup_declared(&self, name: &str) -> Option<DeclaredValue> {
        self.scope_lookup_declared(name)
    }
    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
        self.program().ledger()
    }
}

/// A kernel of any engine, as a scope names resolve in.
///
/// A host holding a `Box<dyn Kernel>` interpolates `{k} > 5` against
/// the kernel it has through this wrapper, without compiling the
/// program a second time on the interpreter. It is a wrapper rather
/// than an `impl Lookup for dyn Kernel` because one trait object
/// cannot become another.
///
/// Distinct from
/// [`comprehension::surfaces::KernelScope`](crate::iteration::comprehension::surfaces::KernelScope),
/// the algebra layer's trait for the parent a comprehension scopes
/// under; this is a `Lookup` over a kernel that already exists.
pub struct KernelLookup<'a>(&'a dyn crate::kernel::Kernel);

impl<'a> KernelLookup<'a> {
    /// The kernel as a scope.
    pub fn new(kernel: &'a dyn crate::kernel::Kernel) -> Self {
        KernelLookup(kernel)
    }
}

impl Lookup for KernelLookup<'_> {
    /// A name resolves to what the kernel holds for it now — an input
    /// the host wrote, a coordinate it was positioned at — and
    /// otherwise to what the build folded for it. The live answer
    /// comes first because it is the later one: a coordinate has a
    /// folded value on some engines, and it is the value the program
    /// was built with, not the value the kernel is at.
    ///
    /// A `const` binding is the exception. Its value is the scope's for
    /// the name, and an input slot of the same name, which a const that
    /// reads a parameter it shadows is given (none_semantics.md,
    /// "Conditional-shadow semantics for `const`"), holds only the
    /// value from the scope above. So the const's own value comes
    /// first, and the slot answers only while that value is `None`: the
    /// two-tier read of a conditional shadow.
    ///
    /// The value is declared with the type of the output or input that
    /// answered: an output's for a folded value, an input's (the type
    /// its readers see) for the value the kernel holds.
    fn lookup_declared(&self, name: &str) -> Option<DeclaredValue> {
        let as_output =
            |v: Value| DeclaredValue::new(v, self.0.output_type(name).unwrap_or(PortType::Dyn));
        if self.0.output_modifier(name) == Some(crate::dsl::ast::BindingModifier::CONST)
            && let Some(v) = self.0.folded_value(crate::kernel::SEAL, name)
            && !matches!(v, Value::None)
        {
            return Some(as_output(v));
        }
        if let Some(v) = self.0.input_value(name)
            && !matches!(v, Value::None)
        {
            let declared = self.0.input_port_type(name).unwrap_or(PortType::Dyn);
            return Some(DeclaredValue::new(v, declared));
        }
        if let Some(v) = self.0.folded_value(crate::kernel::SEAL, name)
            && !matches!(v, Value::None)
        {
            return Some(as_output(v));
        }
        // `a.b` lowers to the wire `a__b`, so a text reference like
        // `{q.cursor.idx}` resolves through the same flattening the
        // compiler applies.
        if name.contains('.') {
            return self.lookup_declared(&name.replace('.', "__"));
        }
        None
    }
    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
        crate::kernel::Kernel::ledger(self.0)
    }
}

/// The empty scope: no name resolves in it, and what has to compile
/// under it is charged to the ledger it holds. A context-free source,
/// one whose expression references no name, evaluates in this scope
/// (comprehension_forms.md §10.7.0), at compile time or wherever no
/// kernel is at hand.
pub struct NoScope {
    ledger: std::sync::Arc<crate::kernel::CompileLedger>,
}

impl NoScope {
    /// An empty scope charging to a fresh ledger of its own.
    pub fn new() -> Self {
        Self::charged_to(crate::kernel::CompileLedger::new())
    }

    /// An empty scope charging to `ledger`: the program tree's, when
    /// the evaluation is part of that tree's compile.
    pub fn charged_to(ledger: std::sync::Arc<crate::kernel::CompileLedger>) -> Self {
        Self { ledger }
    }
}

impl Default for NoScope {
    fn default() -> Self {
        Self::new()
    }
}

impl Lookup for NoScope {
    fn lookup_declared(&self, _name: &str) -> Option<DeclaredValue> {
        None
    }
    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
        &self.ledger
    }
}

/// Bindings in front of another lookup: a tuple's elements over the
/// scope they were drawn in.
///
/// A binding's value is known by its variant: a tuple's element is a
/// value of its own type, and a wire of an enclosing scope bound here
/// is the value as it reads (an `f32` already the `f64` holding its
/// number). So each is declared [`PortType::Dyn`]. Every binding
/// polydat puts here is decoded first: a traversal's cascade and the
/// wires it captures are read by their declared types when it opens, a
/// tile's generator values arrive widened by the graph's adapter
/// (type_system.md §2.3), and a tuple's elements are values a source
/// yielded, read through [`Lookup`]. A host that holds a value as a
/// wire carries it, with its type, answers through its own [`Lookup`]
/// instead, declaring the type.
pub struct Layered<'a> {
    /// The bindings consulted first, in order, each a value known by
    /// its variant.
    prefix: &'a [(String, Value)],
    /// Where every other name resolves.
    inner: &'a dyn Lookup,
}

impl<'a> Layered<'a> {
    /// `prefix`, consulted first and in order, in front of `inner`,
    /// where every other name resolves.
    pub fn new(prefix: &'a [(String, Value)], inner: &'a dyn Lookup) -> Self {
        Layered { prefix, inner }
    }
}

impl Lookup for Layered<'_> {
    fn lookup_declared(&self, name: &str) -> Option<DeclaredValue> {
        if let Some((_, v)) = self.prefix.iter().find(|(n, _)| n == name) {
            return Some(DeclaredValue::new(v.clone(), PortType::Dyn));
        }
        self.inner.lookup_declared(name)
    }
    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
        self.inner.ledger()
    }
}

/// Round count at which we warn about possible cycles in the
/// substitution stream.
const ROUND_WARN: usize = 100;

/// Hard round-count limit. Errors out if substitution doesn't
/// stabilize in this many iterations.
const ROUND_HARD: usize = 1000;

/// Interpolate `{name}` placeholders against `kernel`.
///
/// `{name}` resolves to `kernel.lookup(name).map(|v| v.to_display_string())`.
/// `Value::None` (an unset extern slot) doesn't match — falls
/// through to the unresolved-name error path at the fixed
/// point.
///
/// Returns a typed [`crate::dsl::compile::EmbeddingError`] per
/// E7 of the spec; the underlying string-form
/// [`interpolate_with_lookup`] is kept for callers that
/// compose their own lookup and don't want the
/// typed-error overhead.
pub fn interpolate_via_kernel(
    text: &str,
    kernel: &dyn Lookup,
) -> Result<String, crate::dsl::compile::EmbeddingError> {
    interpolate_with_lookup(text, |name| {
        kernel.lookup(name).map(|v| v.to_display_string())
    })
    .map_err(|e| match e {
        InterpolationError::Unresolved { name, .. } => {
            crate::dsl::compile::EmbeddingError::UnresolvedPlaceholder {
                name,
                source: text.to_string(),
            }
        }
        // A text that does not stabilise or does not scan is text that
        // could not be read as a template.
        other => crate::dsl::compile::EmbeddingError::Parse {
            source: text.to_string(),
            message: other.to_string(),
            position: other.position(),
        },
    })
}

/// Why [`interpolate_with_lookup`] substituted nothing.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterpolationError {
    /// A placeholder survived every round: no binding names it.
    Unresolved {
        /// The placeholder's name.
        name: String,
        /// The text interpolated.
        text: String,
    },
    /// Substitution did not stabilise in the round cap: the
    /// placeholders are cyclic.
    Cyclic {
        /// The text interpolated.
        text: String,
        /// The rounds run.
        rounds: usize,
    },
    /// A `{` has no `}` after it.
    Unmatched {
        /// The text as it stood when the brace was found.
        text: String,
        /// The byte offset of the brace in it.
        at: usize,
    },
    /// A placeholder has an empty body, `{}`.
    Empty {
        /// The text as it stood when the placeholder was found.
        text: String,
    },
}

impl InterpolationError {
    /// The byte offset of the error in the text, where the error has one.
    pub fn position(&self) -> Option<usize> {
        match self {
            InterpolationError::Unmatched { at, .. } => Some(*at),
            _ => None,
        }
    }
}

impl std::fmt::Display for InterpolationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InterpolationError::Unresolved { name, text } => write!(
                f,
                "interpolation: unresolved placeholder '{{{name}}}' in '{text}' — \
                 not bound by any outer for_each var or workload param. \
                 Use \\{{ \\}} to write literal braces."
            ),
            InterpolationError::Cyclic { text, rounds } => write!(
                f,
                "interpolation: '{text}' did not stabilize in {rounds} rounds — \
                 cyclic placeholders?"
            ),
            InterpolationError::Unmatched { text, at } => write!(
                f,
                "interpolation: unmatched '{{' in '{text}' starting at byte {at} — \
                 write \\{{ for a literal opening brace"
            ),
            InterpolationError::Empty { text } => write!(
                f,
                "interpolation: empty placeholder '{{}}' in '{text}' — \
                 write \\{{\\}} for literal braces"
            ),
        }
    }
}

impl std::error::Error for InterpolationError {}

impl From<InterpolationError> for String {
    fn from(e: InterpolationError) -> Self {
        e.to_string()
    }
}

/// Iterative leaf-placeholder substitution with escape handling,
/// round cap, and final unresolved-name check. The `lookup`
/// closure decides where each leaf's value comes from.
///
/// Public so callers like the synthesis-time clause probe can
/// compose their own lookup (parent kernel + workload params +
/// clause probes) without reimplementing the iterative loop.
pub fn interpolate_with_lookup<F>(text: &str, lookup: F) -> Result<String, InterpolationError>
where
    F: Fn(&str) -> Option<String>,
{
    let mut s = text.to_string();
    let mut warned = false;
    for round in 1..=ROUND_HARD {
        if round == ROUND_WARN && !warned {
            crate::library::support::audit::warn(&format!(
                "interpolation: '{text}' has run {ROUND_WARN} substitution rounds — likely cyclic"
            ));
            warned = true;
        }
        let progress = one_pass(&mut s, &lookup)?;
        if !progress {
            break;
        }
        if round == ROUND_HARD {
            return Err(InterpolationError::Cyclic {
                text: text.to_string(),
                rounds: ROUND_HARD,
            });
        }
    }
    if let Some(unresolved) = first_unresolved(&s) {
        return Err(InterpolationError::Unresolved {
            name: unresolved.to_string(),
            text: text.to_string(),
        });
    }
    Ok(unescape(&s))
}

/// The body of `text` when it is one placeholder and nothing else:
/// `{name}` gives `name`, and `{a_{b}}` gives `a_{b}`. `None` for text
/// with anything beside the placeholder (`x_{name}`, `{a}{b}`), for an
/// escaped brace, and for an empty body.
///
/// A placeholder that is a whole operand reads the value its name is
/// bound to, with its type, as the bare name does
/// (comprehension_forms.md §3.1.5); any other placeholder substitutes
/// text.
pub fn whole_placeholder(text: &str) -> Option<&str> {
    let t = text.trim();
    let bytes = t.as_bytes();
    let n = bytes.len();
    if n < 3 || bytes[0] != b'{' || bytes[n - 1] != b'}' {
        return None;
    }
    let mut depth = 0usize;
    let mut i = 0;
    while i < n {
        if bytes[i] == b'\\' && i + 1 < n && (bytes[i + 1] == b'{' || bytes[i + 1] == b'}') {
            i += 2;
            continue;
        }
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 && i != n - 1 {
                    return None;
                }
            }
            _ => {}
        }
        i += 1;
    }
    let body = &t[1..n - 1];
    (depth == 0 && !body.trim().is_empty()).then_some(body)
}

/// Whether a placeholder body is a name: an identifier, or a dotted
/// path (`q.cursor.idx`, or `t_0.5_vals` composed from a float), and
/// not an expression or a format specifier.
pub(crate) fn is_name_path(body: &str) -> bool {
    let mut chars = body.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
}

/// An expression whose whole operands are bound to values rather than
/// written into its text ([`bind_operands`]).
#[derive(Debug, Clone, PartialEq)]
pub struct BoundOperands {
    /// The expression, with each whole operand that reads a value
    /// replaced by the name it is bound to, and every other placeholder
    /// substituted as text.
    pub text: String,
    /// Each bound operand's name in [`Self::text`], in order, with the
    /// value it reads. Every name begins with [`OPERAND_PREFIX`].
    pub operands: Vec<(String, Value)>,
}

/// The prefix of the names [`bind_operands`] binds operands to:
/// `__operand_0`, `__operand_1`, and so on.
pub const OPERAND_PREFIX: &str = "__operand_";

/// Bind an expression's placeholders, reading each placeholder that is
/// a whole operand as the value its name is bound to
/// (comprehension_forms.md §3.1.5).
///
/// A placeholder is a whole operand when it stands outside a quoted
/// string and no character of a larger token touches it: in
/// `f({size}, 1)`, `{n} + 1` and a range's `0..{n}` it is one, and in `x_{size}`,
/// `{a}.{b}` and `"{size}"` it is not. A whole operand whose name
/// (composed from its leaves first, for `{a_{b}}`) is bound is replaced
/// by a name of its own, `__operand_<i>`, bound to the value, so the
/// value reaches the expression as it is and never as text: an
/// infinity, a NaN, `-0.0`, a string holding quotes or braces, JSON, a
/// vector and bytes alike
/// ([`eval_bound_expr_for`](crate::dsl::compile::eval_bound_expr_for)
/// evaluates the result). Every other placeholder substitutes text, as
/// [`interpolate_with_lookup`] does, and a whole operand whose name is
/// not bound is left to that rule, so an unresolved name is reported
/// the same way.
pub fn bind_operands<F>(text: &str, lookup: F) -> Result<BoundOperands, InterpolationError>
where
    F: Fn(&str) -> Option<Value>,
{
    let as_text = |name: &str| lookup(name).map(|v| v.to_display_string());
    let spans = operand_spans(text);
    if spans.is_empty() {
        return Ok(BoundOperands {
            text: interpolate_with_lookup(text, as_text)?,
            operands: Vec::new(),
        });
    }
    let mut out = String::with_capacity(text.len());
    let mut operands = Vec::new();
    let mut at = 0;
    // A piece that fails is reported as the whole text's failure, which
    // names the text the author wrote.
    let whole_text_error = || match interpolate_with_lookup(text, as_text) {
        Err(error) => error,
        // A piece of the text failed where the whole did not: the piece's
        // brace, which the whole closes, is the one unmatched.
        Ok(_) => InterpolationError::Unmatched {
            text: text.to_string(),
            at: 0,
        },
    };
    // A piece with no brace and no backslash has nothing to substitute
    // or unescape, and is itself.
    let plain = |piece: &str| !piece.contains(['{', '}', '\\']);
    let push_piece = |out: &mut String, piece: &str| -> Result<(), InterpolationError> {
        if plain(piece) {
            out.push_str(piece);
        } else {
            out.push_str(&interpolate_with_lookup(piece, as_text).map_err(|_| whole_text_error())?);
        }
        Ok(())
    };
    for span in spans {
        push_piece(&mut out, &text[at..span.start])?;
        let placeholder = &text[span.clone()];
        let body = &placeholder[1..placeholder.len() - 1];
        let value = if plain(body) {
            is_name_path(body.trim())
                .then(|| lookup(body.trim()))
                .flatten()
        } else {
            interpolate_with_lookup(body, as_text)
                .ok()
                .filter(|name| is_name_path(name.trim()))
                .and_then(|name| lookup(name.trim()))
        };
        match value {
            Some(value) => {
                let name = format!("{OPERAND_PREFIX}{}", operands.len());
                out.push_str(&name);
                operands.push((name, value));
            }
            None => out.push_str(
                &interpolate_with_lookup(placeholder, as_text).map_err(|_| whole_text_error())?,
            ),
        }
        at = span.end;
    }
    push_piece(&mut out, &text[at..])?;
    Ok(BoundOperands {
        text: out,
        operands,
    })
}

/// The text [`bind_operands`] makes of `text` whatever its names are
/// bound to, and the name each of its operands reads, in order: `Some`
/// when every placeholder of `text` is a whole operand that names one
/// name (`{x} * 2.0`, `f({a}, {b.c})`) and the rest of it holds no brace
/// and no backslash, so binding it substitutes no text. An evaluator
/// that reads such a text again and again binds it once and then only
/// looks up each name, where a name every lookup finds is the operand
/// [`bind_operands`] makes of it. `None` for a text with a composed
/// placeholder (`{a_{b}}`), one inside a string or beside a larger token,
/// or an escape, whose text depends on what its names read.
pub(crate) fn operand_template(text: &str) -> Option<(String, Vec<String>)> {
    let plain = |piece: &str| !piece.contains(['{', '}', '\\']);
    let mut out = String::with_capacity(text.len());
    let mut names = Vec::new();
    let mut at = 0;
    for span in operand_spans(text) {
        let piece = &text[at..span.start];
        let body = text[span.start + 1..span.end - 1].trim();
        if !plain(piece) || !plain(body) || !is_name_path(body) {
            return None;
        }
        out.push_str(piece);
        out.push_str(&format!("{OPERAND_PREFIX}{}", names.len()));
        names.push(body.to_string());
        at = span.end;
    }
    let rest = &text[at..];
    if !plain(rest) {
        return None;
    }
    out.push_str(rest);
    Some((out, names))
}

/// The byte ranges of the placeholders of `text` that are whole
/// operands ([`bind_operands`]), in order.
fn operand_spans(text: &str) -> Vec<std::ops::Range<usize>> {
    // A character that makes a placeholder beside it part of a larger
    // token: a name or number, a path, another placeholder, a quote.
    let joins =
        |c: char| c.is_alphanumeric() || matches!(c, '_' | '.' | '{' | '}' | '\'' | '"' | '\\');
    let bytes = text.as_bytes();
    let n = bytes.len();
    let escaped_brace =
        |i: usize| bytes[i] == b'\\' && i + 1 < n && (bytes[i + 1] == b'{' || bytes[i + 1] == b'}');
    let mut spans = Vec::new();
    let mut quote: Option<u8> = None;
    let mut i = 0;
    while i < n {
        let c = bytes[i];
        if let Some(q) = quote {
            if c == b'\\' && i + 1 < n {
                i += 2;
                continue;
            }
            if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if escaped_brace(i) {
            i += 2;
            continue;
        }
        if c == b'"' || c == b'\'' {
            quote = Some(c);
            i += 1;
            continue;
        }
        if c != b'{' {
            i += 1;
            continue;
        }
        // The brace that closes this one.
        let mut depth = 0usize;
        let mut j = i;
        let mut close = None;
        while j < n {
            if escaped_brace(j) {
                j += 2;
                continue;
            }
            match bytes[j] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(j);
                        break;
                    }
                }
                _ => {}
            }
            j += 1;
        }
        let Some(close) = close else {
            break;
        };
        // A range's `..` (and `..=`) is an operator, not a path's dot,
        // so `0..{n}` and `{a}..{b}` take whole operands.
        let before = match text[..i].strip_suffix("..") {
            Some(_) => None,
            None => text[..i].chars().next_back(),
        };
        let after = match text[close + 1..].strip_prefix("..") {
            Some(_) => None,
            None => text[close + 1..].chars().next(),
        };
        if !before.is_some_and(joins) && !after.is_some_and(joins) && close > i + 1 {
            spans.push(i..close + 1);
        }
        i = close + 1;
    }
    spans
}

/// `text` with each placeholder that is a whole operand
/// ([`bind_operands`]) and names one name, `{n}` in `fib({n})` or
/// `{n} + 1`, written as that bare name, `fib(n)` and `n + 1`: the
/// expression the operand reads, as the language writes it, for a
/// reader that types an expression rather than evaluating it. A
/// composed placeholder (`{a_{b}}`) and one inside a string or beside
/// a larger token are left as written.
pub fn unbrace_operands(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for span in operand_spans(text) {
        let body = text[span.start + 1..span.end - 1].trim();
        if is_name_path(body) {
            out.push_str(&text[at..span.start]);
            out.push_str(body);
            at = span.end;
        }
    }
    out.push_str(&text[at..]);
    out
}

/// Extract every leaf `{name}` placeholder mentioned inside
/// string-literal contexts in `src` into `refs`.
///
/// Used by the synthesiser to discover names the body
/// references via `{name}` interpolation that don't appear as
/// bare identifiers in the Polydat source. Only a placeholder whose
/// body is a plain name is collected, which is one the parser reads
/// as an expression (polydat_grammar.md §9): a body that does not
/// parse (`{phase="healthy"}`, `{:05}`) is text, and reads nothing.
pub fn collect_string_interp_refs(src: &str, refs: &mut HashSet<String>) {
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut in_str: Option<char> = None;
    while i < chars.len() {
        let c = chars[i];
        match in_str {
            Some(quote) if c == quote => {
                in_str = None;
                i += 1;
            }
            Some(_) if c == '\\' && i + 1 < chars.len() => {
                i += 2;
            }
            Some(_) if c == '{' => {
                let body_start = i + 1;
                let mut body_end = body_start;
                while body_end < chars.len() && chars[body_end] != '}' {
                    body_end += 1;
                }
                let body: String = chars[body_start..body_end].iter().collect();
                let trimmed = body.trim();
                if !trimmed.is_empty()
                    && !trimmed.starts_with('\'')
                    && !trimmed.starts_with('"')
                    && trimmed
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && !trimmed.bytes().next().unwrap().is_ascii_digit()
                {
                    refs.insert(trimmed.to_string());
                }
                i = body_end + 1;
            }
            Some(_) => {
                i += 1;
            }
            None if c == '"' || c == '\'' => {
                in_str = Some(c);
                i += 1;
            }
            None => {
                i += 1;
            }
        }
    }
}

/// One sweep over `s`: replaces every **leaf** placeholder
/// (`{NAME}` whose body contains no `{` or `}`) with its
/// resolved value via the supplied `lookup` closure. Returns
/// `Ok(true)` if any replacement happened, `Ok(false)` if the
/// pass was a no-op (fixed point reached).
fn one_pass<F>(s: &mut String, lookup: &F) -> Result<bool, InterpolationError>
where
    F: Fn(&str) -> Option<String>,
{
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;
    let mut replaced_any = false;

    while i < n {
        let c = bytes[i];
        if c == b'\\' && i + 1 < n && (bytes[i + 1] == b'{' || bytes[i + 1] == b'}') {
            out.push('\\');
            out.push(bytes[i + 1] as char);
            i += 2;
            continue;
        }
        if c == b'{' {
            let mut j = i + 1;
            let mut has_inner_open = false;
            let mut end: Option<usize> = None;
            while j < n {
                let cj = bytes[j];
                if cj == b'\\' && j + 1 < n && (bytes[j + 1] == b'{' || bytes[j + 1] == b'}') {
                    j += 2;
                    continue;
                }
                if cj == b'{' {
                    has_inner_open = true;
                    break;
                }
                if cj == b'}' {
                    end = Some(j);
                    break;
                }
                j += 1;
            }
            if has_inner_open {
                out.push('{');
                i += 1;
                continue;
            }
            let Some(end_idx) = end else {
                return Err(InterpolationError::Unmatched {
                    text: s.clone(),
                    at: i,
                });
            };
            // Between two ASCII braces of a `String`: always UTF-8.
            let name = s[i + 1..end_idx].to_string();
            if name.is_empty() {
                return Err(InterpolationError::Empty { text: s.clone() });
            }
            let value = lookup(&name);
            let Some(value) = value else {
                out.push_str(&s[i..=end_idx]);
                i = end_idx + 1;
                continue;
            };
            out.push_str(&value);
            i = end_idx + 1;
            replaced_any = true;
            continue;
        }
        // Passthrough. ASCII bytes copy directly; a non-ASCII
        // lead byte starts a multi-byte UTF-8 char that must be
        // copied whole (`c as char` would split it into mojibake).
        // `i` is always at a char boundary here — the scanner only
        // advances past ASCII specials (`{` `}` `\`) or whole
        // placeholders.
        if c < 0x80 {
            out.push(c as char);
            i += 1;
        } else {
            let ch = s[i..].chars().next().expect("byte index at char boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    *s = out;
    Ok(replaced_any)
}

/// Locate the first unresolved leaf placeholder name (after
/// fixed-point iteration) for the diagnostic message. Returns
/// `None` if every `{...}` is escaped or already resolved.
fn first_unresolved(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if bytes[i] == b'\\' && i + 1 < n && (bytes[i + 1] == b'{' || bytes[i + 1] == b'}') {
            i += 2;
            continue;
        }
        if bytes[i] == b'{' {
            let mut j = i + 1;
            while j < n {
                if bytes[j] == b'\\' && j + 1 < n && (bytes[j + 1] == b'{' || bytes[j + 1] == b'}')
                {
                    j += 2;
                    continue;
                }
                if bytes[j] == b'}' {
                    return Some(s[i + 1..j].to_string());
                }
                if bytes[j] == b'{' {
                    break;
                }
                j += 1;
            }
        }
        i += 1;
    }
    None
}

/// Strip `\{` → `{` and `\}` → `}`. Other escapes pass through
/// untouched so the substituted text doesn't gain newlines or
/// other surprises the user didn't ask for.
fn unescape(s: &str) -> String {
    // Char-based, not byte-based: `bytes[i] as char` would split
    // any multi-byte UTF-8 sequence (e.g. `…` U+2026) into
    // mojibake. Only `\{` and `\}` are unescaped; every other
    // character — ASCII or not — passes through intact.
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\'
            && let Some(&next) = chars.peek()
            && (next == '{' || next == '}')
        {
            out.push(next);
            chars.next();
            continue;
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_whole_placeholder_is_one_placeholder_and_nothing_else() {
        use super::whole_placeholder;
        assert_eq!(whole_placeholder("{name}"), Some("name"));
        assert_eq!(whole_placeholder("  {name} "), Some("name"));
        assert_eq!(whole_placeholder("{a_{b}}"), Some("a_{b}"));
        assert_eq!(whole_placeholder("{a_{b}_{c}}"), Some("a_{b}_{c}"));
        for not_whole in [
            "name", "x_{name}", "{name}_x", "{a}{b}", "{a}, {b}", "{}", "{ }", "{", "}", "{a",
            "\\{a\\}", "{a\\}", "[{a}]", "'{a}'",
        ] {
            assert_eq!(whole_placeholder(not_whole), None, "{not_whole}");
        }
    }

    #[test]
    fn operands_are_bound_and_everything_else_substitutes_text() {
        use super::{Value, bind_operands};
        let size = Value::Str("1m".into());
        let quoted = Value::Str("a\"b\\c{d}".into());
        let lookup = |name: &str| match name {
            "size" => Some(Value::Str("1m".into())),
            "n" => Some(Value::U64(2)),
            "f" => Some(Value::F64(f64::NEG_INFINITY)),
            "quoted" => Some(Value::Str("a\"b\\c{d}".into())),
            "lt_1m" => Some(Value::Str("30m".into())),
            _ => None,
        };
        let op = |i: usize, v: &Value| (format!("__operand_{i}"), v.clone());
        for (text, expected, operands) in [
            // A whole operand is a name bound to the value it reads.
            ("f({size}, 1)", "f(__operand_0, 1)", vec![op(0, &size)]),
            ("f( {size} )", "f( __operand_0 )", vec![op(0, &size)]),
            ("{size}", "__operand_0", vec![op(0, &size)]),
            (
                "{n} + {f}",
                "__operand_0 + __operand_1",
                vec![op(0, &Value::U64(2)), op(1, &Value::F64(f64::NEG_INFINITY))],
            ),
            ("-{n}", "-__operand_0", vec![op(0, &Value::U64(2))]),
            (
                "f({lt_{size}})",
                "f(__operand_0)",
                vec![op(0, &Value::Str("30m".into()))],
            ),
            ("f({quoted})", "f(__operand_0)", vec![op(0, &quoted)]),
            // Part of a larger token, or inside quotes: text.
            ("x_{size}", "x_1m", vec![]),
            ("{size}_x", "1m_x", vec![]),
            ("{n}.{n}", "2.2", vec![]),
            ("{n}k", "2k", vec![]),
            ("{size}{n}", "1m2", vec![]),
            ("f(\"{size}\", '{size}')", "f(\"1m\", '1m')", vec![]),
            (
                "f(\"a {size} b\", {size})",
                "f(\"a 1m b\", __operand_0)",
                vec![op(0, &size)],
            ),
            // No placeholder, and an escaped brace.
            ("f(1)", "f(1)", vec![]),
            ("f(\\{size\\})", "f({size})", vec![]),
        ] {
            let bound = bind_operands(text, lookup).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(bound.text, expected, "{text}");
            assert_eq!(bound.operands.len(), operands.len(), "{text}");
            for ((name, value), (want_name, want)) in bound.operands.iter().zip(&operands) {
                assert_eq!(name, want_name, "{text}");
                assert_eq!(format!("{value:?}"), format!("{want:?}"), "{text}: {name}");
            }
        }
        // An unbound whole operand is reported as the text rule does.
        let err = bind_operands("f({nope}, {size})", lookup).unwrap_err();
        assert!(
            err.to_string().starts_with(
                "interpolation: unresolved placeholder '{nope}' in 'f({nope}, {size})'"
            ),
            "{err}"
        );
    }

    use super::*;
    use std::collections::HashMap;

    fn h(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn interpolate_with_lookup_resolves_leaves() {
        let m = h(&[("name", "Alice"), ("count", "42")]);
        let s = interpolate_with_lookup("hello {name}, you have {count} items", |n| {
            m.get(n).cloned()
        })
        .unwrap();
        assert_eq!(s, "hello Alice, you have 42 items");
    }

    #[test]
    fn interpolate_with_lookup_handles_escapes() {
        let m = h(&[("x", "1")]);
        let s = interpolate_with_lookup("\\{literal\\} and {x}", |n| m.get(n).cloned()).unwrap();
        assert_eq!(s, "{literal} and 1");
    }

    #[test]
    fn interpolate_with_lookup_resolves_dynamic_via_iteration() {
        // `{a_{b}_c}` resolves by first substituting {b} = "X",
        // then re-scanning to find `{a_X_c}` as a leaf.
        let m = h(&[("b", "X"), ("a_X_c", "RESULT")]);
        let s = interpolate_with_lookup("got {a_{b}_c}", |n| m.get(n).cloned()).unwrap();
        assert_eq!(s, "got RESULT");
    }

    #[test]
    fn interpolate_with_lookup_errors_on_unresolved() {
        let m = h(&[]);
        let err = interpolate_with_lookup("missing: {nope}", |n| m.get(n).cloned()).unwrap_err();
        assert!(err.to_string().contains("unresolved placeholder"));
    }

    #[test]
    fn collect_string_interp_refs_picks_quoted_placeholders() {
        let mut refs = HashSet::new();
        collect_string_interp_refs(r#"do "x = {var}" and "{another}""#, &mut refs);
        assert!(refs.contains("var"));
        assert!(refs.contains("another"));
    }

    #[test]
    fn collect_string_interp_refs_skips_outside_strings() {
        let mut refs = HashSet::new();
        collect_string_interp_refs("bare {not_picked} and \"yes {picked}\"", &mut refs);
        assert!(refs.contains("picked"));
        assert!(!refs.contains("not_picked"));
    }
}

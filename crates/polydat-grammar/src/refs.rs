// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Grammar-based free-name extraction for Polydat expression text.
//!
//! Consumers that need to know "which wire / param / coordinate
//! names does this expression reference?" — workload validators,
//! comprehension-source analysis, the YAML→Polydat fusion layer —
//! MUST go through this module rather than byte-scanning the
//! source text for `{...}` or identifier-shaped runs. Byte
//! scanning misclassifies bare wire references (`concat(foo)`),
//! function names, and string-literal contents; the grammar
//! resolves all three correctly because it parses the same
//! tokens the kernel compiler does.
//!
//! The extractor is built on the canonical lexer + expression
//! parser ([`crate::lexer::lex`] +
//! [`crate::parser::parse_expression`]) so a reference is
//! recognised exactly when the compiler would treat it as one.
//! `FieldAccess` (`base.vector`) contributes its `source` name;
//! an interpolated string contributes the names its placeholders
//! read, as the `printf` call the parser desugars it to, and a
//! plain `StringLit` none; function callee names are NOT references
//! (they resolve in the function registry, not the wire scope).

use std::collections::BTreeSet;

use crate::ast::{Arg, Expr};

/// Parse `text` as a single Polydat expression and return the
/// set of free names it references — wire/param/coordinate
/// identifiers, `FieldAccess` source names, and the names an
/// interpolated string's placeholders read. Function
/// callee names are excluded (they resolve in the function
/// registry).
///
/// Returns an empty set when `text` does not lex/parse as a
/// single expression. Callers that need to distinguish "no
/// references" from "not an expression" should use
/// [`try_referenced_names`].
pub fn referenced_names(text: &str) -> BTreeSet<String> {
    try_referenced_names(text).unwrap_or_default()
}

/// Like [`referenced_names`] but returns `Err` with the
/// lexer/parser diagnostic when `text` is not a single valid
/// Polydat expression. Use when a parse failure should surface
/// to the operator rather than silently yield no references.
pub fn try_referenced_names(text: &str) -> Result<BTreeSet<String>, String> {
    let tokens = crate::lexer::lex(text)?;
    let expr = crate::parser::parse_expression(tokens)?;
    let mut out = BTreeSet::new();
    collect_expr_refs(&expr, &mut out);
    Ok(out)
}

/// Walk a parsed [`Expr`], inserting every free name reference
/// into `out`. The traversal mirrors the runtime's
/// `dsl::validate::validate_expr` (in `polydat-core`)
/// reference-collection arm minus the diagnostics, so the two stay
/// in lockstep about what counts as a reference.
pub fn collect_expr_refs(expr: &Expr, out: &mut BTreeSet<String>) {
    collect_refs(expr, out, Projections::Base);
}

/// The free names a comprehension source's expression `text` reads from
/// the scope it is evaluated in: [`referenced_names`], but a projection
/// (`p.xs`, `rows.cursor`) reads the wire its levels flatten to
/// (`p__xs`, [`projection_wire_name`]) rather than the name it is taken
/// of, since a scope holds a record's member and a cursor's projection
/// as that wire and the record or the cursor as no value
/// (for_traversal.md §3.3). Empty when `text` is not one expression.
pub fn source_reads(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if let Ok(expr) = crate::lexer::lex(text).and_then(crate::parser::parse_expression) {
        collect_refs(&expr, &mut out, Projections::Wire);
    }
    out
}

/// What a projection contributes to the names an expression reads: the
/// name it is taken of ([`collect_expr_refs`]) or the wire it reads
/// ([`source_reads`]).
#[derive(Clone, Copy)]
enum Projections {
    Base,
    Wire,
}

fn collect_refs(expr: &Expr, out: &mut BTreeSet<String>, projections: Projections) {
    match expr {
        Expr::Ident(name, _) => {
            out.insert(name.clone());
        }
        Expr::Call(call) => {
            // The callee name is a function-registry lookup, not
            // a wire reference — skip it. Arguments are walked.
            for arg in &call.args {
                let inner = match arg {
                    Arg::Positional(e) => e,
                    Arg::Named(_, e) => e,
                };
                collect_refs(inner, out, projections);
            }
        }
        Expr::BinOp(lhs, _, rhs) => {
            collect_refs(lhs, out, projections);
            collect_refs(rhs, out, projections);
        }
        // A producer's element names are bound inside its own scope;
        // outer references in its sources resolve at compile time
        // (for_traversal.md §4).
        Expr::For(_) => {}
        Expr::UnaryNeg(inner, _) | Expr::UnaryBitNot(inner, _) | Expr::Cast(inner, _, _) => {
            collect_refs(inner, out, projections);
        }
        Expr::ArrayLit(elems, _) => {
            for e in elems {
                collect_refs(e, out, projections);
            }
        }
        Expr::FieldAccess { source, field, .. } => match projections {
            // `base.vector` references the source wire `base`, and
            // `p.a.b` (source `p__a`) the binding `p`.
            Projections::Base => {
                let base = source.split_once("__").map_or(source.as_str(), |(b, _)| b);
                out.insert(base.to_string());
            }
            // `p.a.b` (source `p__a`) reads the wire `p__a__b`.
            Projections::Wire => {
                out.insert(projection_wire_name(source, field));
            }
        },
        // A member of a record expression reads what the expression
        // reads.
        Expr::Member { base, .. } => collect_refs(base, out, projections),
        // A string literal reads nothing: the parser desugared every
        // placeholder that parses into a `printf` call, whose arguments
        // are walked above (polydat_grammar.md §9). A hole is no value,
        // and reads nothing.
        Expr::StringLit(..)
        | Expr::IntLit(..)
        | Expr::FloatLit(..)
        | Expr::BoolLit(..)
        | Expr::Hole { .. } => {}
    }
}

/// One projection an expression reads: a dotted name (`rows.partitions`,
/// `q.cursor.idx`), which names the wire its levels flatten to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectionRef {
    /// The name the projection is taken of, the first level: `rows`.
    pub base: String,
    /// The levels after it, joined as written: `partitions`,
    /// `cursor.idx`.
    pub path: String,
    /// Where the projection appears.
    pub span: crate::lexer::Span,
}

impl ProjectionRef {
    /// The projection a parsed field access is. The parser flattens the
    /// levels before the last into the access's `source` (`q.cursor.idx`
    /// is `q__cursor` and `idx`), and this reads them back.
    pub fn of_field_access(source: &str, field: &str, span: crate::lexer::Span) -> Self {
        let (base, mid) = match source.split_once("__") {
            Some((base, mid)) => (base, Some(mid.replace("__", "."))),
            None => (source, None),
        };
        ProjectionRef {
            base: base.to_string(),
            path: match mid {
                Some(mid) => format!("{mid}.{field}"),
                None => field.to_string(),
            },
            span,
        }
    }

    /// The wire the projection reads: its levels joined by `__`, the
    /// field-access rule (`rows__partitions`, `q__cursor__idx`).
    pub fn wire(&self) -> String {
        projection_wire_name(&self.base, &self.path)
    }

    /// The projection as written: `rows.partitions`.
    pub fn dotted(&self) -> String {
        format!("{}.{}", self.base, self.path)
    }
}

/// The wire a projection of `base` by the dotted `path` reads.
pub fn projection_wire_name(base: &str, path: &str) -> String {
    format!("{base}__{}", path.replace('.', "__"))
}

/// Walk a parsed [`Expr`], appending every projection it reads to
/// `out`, in the order they appear. An interpolated string's
/// placeholders are not expressions of this walk and contribute none.
pub fn collect_projection_refs(expr: &Expr, out: &mut Vec<ProjectionRef>) {
    match expr {
        Expr::FieldAccess {
            source,
            field,
            span,
        } => {
            out.push(ProjectionRef::of_field_access(source, field, *span));
        }
        Expr::Call(call) => {
            for arg in &call.args {
                let inner = match arg {
                    Arg::Positional(e) => e,
                    Arg::Named(_, e) => e,
                };
                collect_projection_refs(inner, out);
            }
        }
        Expr::BinOp(lhs, _, rhs) => {
            collect_projection_refs(lhs, out);
            collect_projection_refs(rhs, out);
        }
        Expr::UnaryNeg(inner, _)
        | Expr::UnaryBitNot(inner, _)
        | Expr::Cast(inner, _, _)
        | Expr::Member { base: inner, .. } => {
            collect_projection_refs(inner, out);
        }
        Expr::ArrayLit(elems, _) => {
            for e in elems {
                collect_projection_refs(e, out);
            }
        }
        Expr::Ident(..)
        | Expr::For(_)
        | Expr::StringLit(..)
        | Expr::IntLit(..)
        | Expr::BoolLit(..)
        | Expr::FloatLit(..)
        | Expr::Hole { .. } => {}
    }
}

/// Extract `{name}` interpolation references from a string
/// literal's contents. Skips format specifiers (`{:05}`,
/// `{:.2}`) and non-identifier bodies. This is the
/// string-interpolation grammar — the only place `{name}` is a
/// reference inside a parsed Polydat expression. (Raw YAML
/// template fields like an op's `prepared:` use the same
/// interpolation grammar but never reach the Polydat parser; the
/// YAML-fusion layer applies [`collect_string_interpolation_refs`]
/// to those directly.)
pub fn collect_string_interpolation_refs(s: &str, out: &mut BTreeSet<String>) {
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '{' {
            i += 1;
            continue;
        }
        // Balance nested braces so composite templates
        // (`{a_{b}_c}`) are spanned as a unit, then recurse into
        // the body to pick up the inner leaf names.
        let body_start = i + 1;
        let mut depth = 1;
        let mut j = body_start;
        while j < chars.len() && depth > 0 {
            match chars[j] {
                '{' => depth += 1,
                '}' => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                break;
            }
            j += 1;
        }
        if depth != 0 {
            break; // unmatched `{` — treat the rest as literal
        }
        let body: String = chars[body_start..j].iter().collect();
        if body.contains('{') {
            // Composite — recurse to collect the inner leaves.
            collect_string_interpolation_refs(&body, out);
        } else if is_plain_ident(&body) {
            out.insert(body);
        } else {
            // Expression-bodied placeholder (`{assert_one_of(x, "y")}`,
            // `{mod(hash(cycle), 100)}`) — parse it with the
            // expression grammar and collect its free names.
            if let Ok(inner) = try_referenced_names(&body) {
                out.extend(inner);
            }
        }
        i = j + 1;
    }
}

/// True when `s` is a single plain identifier: starts with a
/// letter or `_`, followed by alphanumerics / `_`.
fn is_plain_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(text: &str) -> Vec<String> {
        referenced_names(text).into_iter().collect()
    }

    #[test]
    fn bare_identifier_is_a_reference() {
        assert_eq!(names("eh_values"), vec!["eh_values"]);
    }

    #[test]
    fn function_call_args_are_references_callee_is_not() {
        // `concat` is a function name (registry), not a wire ref;
        // `nbo_v_values` is the argument and IS a reference.
        assert_eq!(names("concat(nbo_v_values)"), vec!["nbo_v_values"]);
    }

    #[test]
    fn nested_calls_collect_all_arg_idents() {
        let got = names("mod(hash(cycle), p)");
        assert_eq!(got, vec!["cycle", "p"]);
    }

    #[test]
    fn string_literal_interpolation_refs() {
        let got = names(r#""fknn_oat_{sm_lc}_m{mnc}""#);
        assert_eq!(got, vec!["mnc", "sm_lc"]);
    }

    #[test]
    fn a_malformed_placeholder_reads_nothing() {
        // A body that is no expression is text: alone it reads nothing,
        // and beside a valid placeholder only that one is read.
        assert!(names(r#""attempt_failure{phase=\"healthy\"}[1s]""#).is_empty());
        assert!(names(r#""{x:05}""#).is_empty());
        assert_eq!(names(r#""{:05} {x} {phase=\"h\"}""#), vec!["x"]);
    }

    #[test]
    fn string_literal_plain_text_has_no_refs() {
        assert!(names(r#""just text""#).is_empty());
    }

    #[test]
    fn field_access_references_source_wire() {
        assert_eq!(names("base.vector"), vec!["base"]);
    }

    #[test]
    fn arithmetic_operands_are_references() {
        let got = names("a + b * c");
        assert_eq!(got, vec!["a", "b", "c"]);
    }

    #[test]
    fn numeric_and_bool_literals_are_not_references() {
        assert!(names("1000").is_empty());
        assert!(names("3.14").is_empty());
        // `true` / `false` lex as identifiers and are excluded by name.
        assert!(names("true").is_empty());
    }

    #[test]
    fn unparseable_text_yields_no_refs_via_lenient_api() {
        // The lenient API swallows parse errors.
        assert!(names("((((").is_empty());
        // The strict API surfaces them.
        assert!(try_referenced_names("((((").is_err());
    }
}

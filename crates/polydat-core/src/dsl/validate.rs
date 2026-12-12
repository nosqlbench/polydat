// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! AST validation and diagnostics for Polydat source files.
//!
//! Provides `validate_ast` and supporting helpers that check function names,
//! wire references, forward references, and coordinate inference before the
//! compiler attempts to build an assembler graph.

use std::collections::HashSet;

use crate::dsl::ast::*;
use crate::dsl::error::DiagnosticReport;
use crate::dsl::registry;

/// Validate the AST: check function names, argument counts, wire
/// references, unused bindings, forward references.
///
/// Input inference: any referenced name that nothing declares is a
/// kernel input the host writes (polydat_grammar.md §4). Beside
/// declared inputs, each is reported as a warning that names it.
pub(crate) fn validate_ast(file: &PolydatFile, report: &mut DiagnosticReport) {
    let mut defined: HashSet<String> = HashSet::new();
    let mut referenced: HashSet<String> = HashSet::new();
    let mut input_names: HashSet<String> = HashSet::new();
    let mut has_explicit_coords = false;
    let mut definition_order: Vec<(String, crate::dsl::lexer::Span)> = Vec::new();

    // First pass: collect explicit coordinates and all defined names
    // The modules this program defines. A call to one is not a call to
    // a library node, and the compiler gives a program's own module the
    // call before the registry sees it, so the diagnostic pass has to
    // know them or it reports an unknown function for a module that is
    // right there in the file.
    let modules: std::collections::HashSet<String> = file
        .statements
        .iter()
        .filter_map(|s| match s {
            Statement::ModuleDef(m) => Some(m.name.clone()),
            _ => None,
        })
        .collect();
    let functions = function_params(file);
    for stmt in &file.statements {
        match stmt {
            Statement::InputDecl(d) => {
                has_explicit_coords = true;
                input_names.insert(d.name.clone());
                defined.insert(d.name.clone());
            }
            Statement::Binding(b) => {
                for t in &b.targets {
                    defined.insert(t.clone());
                    definition_order.push((t.clone(), b.span));
                }
            }
            Statement::ModuleDef(m) => {
                defined.insert(m.name.clone());
            }
            Statement::ExternPort(p) => {
                defined.insert(p.name.clone());
            }
            Statement::Cursor(_) => {}
            Statement::Pragma { .. } => {}
            Statement::For(_) => {}
            Statement::Tile(_) => {}
            Statement::TypeDef(_) => {}
        }
    }

    // Second pass: validate function calls and collect references
    for stmt in &file.statements {
        let expr = match stmt {
            Statement::InputDecl(_)
            | Statement::ModuleDef(_)
            | Statement::ExternPort(_)
            | Statement::Cursor(_)
            | Statement::Pragma { .. }
            | Statement::For(_)
            | Statement::Tile(_)
            | Statement::TypeDef(_) => continue,
            Statement::Binding(b) => &b.value,
        };
        validate_expr(expr, &modules, &functions, &mut referenced, report);
    }

    // A name read and declared nowhere is an input the host writes,
    // whether or not the program declares others (polydat_grammar.md
    // §4). Beside declared inputs it may be a misspelling, so the
    // report says so, as a warning; `strict` refuses it at compile.
    let mut inferred: Vec<String> = referenced
        .iter()
        .filter(|name| !defined.contains(*name))
        .cloned()
        .collect();
    inferred.sort(); // deterministic order
    if has_explicit_coords {
        for name in &inferred {
            report.warning_with_hint(
                crate::dsl::lexer::Span { line: 1, col: 1 },
                format!("`{name}` is read and not declared, so it is an input the host writes"),
                if let Some(suggestion) = find_close_name(name, &defined) {
                    format!("did you mean '{suggestion}'?")
                } else {
                    format!("declare it, `input {name}: u64`, or bind it")
                },
            );
        }
    } else if inferred.is_empty() && !file.statements.is_empty() {
        report.error_with_hint(
            crate::dsl::lexer::Span { line: 1, col: 1 },
            "no kernel inputs found",
            "reference at least one unbound name (e.g., 'cycle') or declare one with `input <name>: <type>`",
        );
    }
    for name in &inferred {
        input_names.insert(name.clone());
        defined.insert(name.clone());
    }

    // Check for unused bindings (warning, not error)
    for (name, _span) in &definition_order {
        if !referenced.contains(name) && !input_names.contains(name) {
            // It's an output variate — not consumed internally.
            // This is fine, don't warn. Outputs are consumed externally.
        }
    }

    // Check for forward references (warning)
    let mut seen_defs: HashSet<String> = input_names.clone();
    for stmt in &file.statements {
        match stmt {
            Statement::InputDecl(_) => {}
            Statement::Binding(b) => {
                check_forward_refs(&b.value, &seen_defs, &functions, report);
                for t in &b.targets {
                    seen_defs.insert(t.clone());
                }
            }
            Statement::ModuleDef(m) => {
                seen_defs.insert(m.name.clone());
            }
            Statement::ExternPort(p) => {
                seen_defs.insert(p.name.clone());
            }
            Statement::Cursor(_) => {}
            Statement::Pragma { .. } => {}
            Statement::For(_) => {}
            Statement::Tile(_) => {}
            Statement::TypeDef(_) => {}
        }
    }
}

/// The program's modules that take a function (module_system.md §8),
/// each with its parameters, in order, and whether each is of a function
/// type: written `fn(…) -> …`, or a `type` alias of the file that is one.
fn function_params(file: &PolydatFile) -> std::collections::HashMap<String, Vec<(String, bool)>> {
    let function_aliases: HashSet<&str> = file
        .statements
        .iter()
        .filter_map(|s| match s {
            Statement::TypeDef(t) if matches!(t.ty, TypeExpr::Function { .. }) => {
                Some(t.name.as_str())
            }
            _ => None,
        })
        .collect();
    let is_function = |t: &TypeExpr| match t {
        TypeExpr::Function { .. } => true,
        TypeExpr::Named(name) => function_aliases.contains(name.as_str()),
        TypeExpr::Record(_) => false,
    };
    file.statements
        .iter()
        .filter_map(|s| match s {
            Statement::ModuleDef(m) if m.params.iter().any(|p| is_function(&p.typ)) => Some((
                m.name.clone(),
                m.params
                    .iter()
                    .map(|p| (p.name.clone(), is_function(&p.typ)))
                    .collect(),
            )),
            _ => None,
        })
        .collect()
}

/// Whether the argument `index` of `call` is taken by a function-typed
/// parameter of a module of `functions`: one named so, or the positional
/// argument that fills it.
fn in_function_position(
    call: &CallExpr,
    index: usize,
    functions: &std::collections::HashMap<String, Vec<(String, bool)>>,
) -> bool {
    let Some(params) = functions.get(&call.func) else {
        return false;
    };
    match &call.args[index] {
        Arg::Named(name, _) => params.iter().any(|(p, f)| p == name && *f),
        Arg::Positional(_) => {
            let named: HashSet<&str> = call
                .args
                .iter()
                .filter_map(|a| match a {
                    Arg::Named(n, _) => Some(n.as_str()),
                    Arg::Positional(_) => None,
                })
                .collect();
            let position = call.args[..index]
                .iter()
                .filter(|a| matches!(a, Arg::Positional(_)))
                .count();
            params
                .iter()
                .filter(|(p, _)| !named.contains(p.as_str()))
                .nth(position)
                .is_some_and(|(_, f)| *f)
        }
    }
}

/// Validate an expression: check function names against the registry and
/// collect all wire references into `referenced`. A name passed where a
/// module of `functions` takes a function is a function, not a wire
/// (module_system.md §8), and is not collected.
pub(crate) fn validate_expr(
    expr: &Expr,
    modules: &HashSet<String>,
    functions: &std::collections::HashMap<String, Vec<(String, bool)>>,
    referenced: &mut HashSet<String>,
    report: &mut DiagnosticReport,
) {
    match expr {
        Expr::Ident(name, _) => {
            referenced.insert(name.clone());
        }
        Expr::Call(call) => {
            // A module the program defines takes the call before the
            // registry does, as it does in the compiler, so a call to
            // one is not an unknown function.
            if !modules.contains(&call.func) && registry::lookup(&call.func).is_none() {
                let msg = format!("unknown function: '{}'", call.func);
                let hint = if let Some(suggestion) = registry::suggest_function(&call.func) {
                    format!("did you mean '{suggestion}'?")
                } else {
                    "check the function name or see the function reference".into()
                };
                report.error_with_hint(call.span, msg, hint);
            }

            // Validate arguments recursively
            for (i, arg) in call.args.iter().enumerate() {
                let inner = match arg {
                    Arg::Positional(e) => e,
                    Arg::Named(_, e) => e,
                };
                if matches!(inner, Expr::Ident(..)) && in_function_position(call, i, functions) {
                    continue;
                }
                validate_expr(inner, modules, functions, referenced, report);
            }
        }
        Expr::BinOp(lhs, _, rhs) => {
            validate_expr(lhs, modules, functions, referenced, report);
            validate_expr(rhs, modules, functions, referenced, report);
        }
        Expr::UnaryNeg(inner, _)
        | Expr::UnaryBitNot(inner, _)
        | Expr::Cast(inner, _, _)
        | Expr::Member { base: inner, .. } => {
            validate_expr(inner, modules, functions, referenced, report);
        }
        Expr::ArrayLit(elems, _) => {
            for e in elems {
                validate_expr(e, modules, functions, referenced, report);
            }
        }
        Expr::StringLit(s, _) => {
            // Extract {name} references from string interpolation.
            // Only valid identifiers (alpha/underscore start) — skip
            // format specifiers like {:05} or {:.2}.
            let chars: Vec<char> = s.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                if chars[i] == '{' {
                    i += 1;
                    let start = i;
                    while i < chars.len() && chars[i] != '}' {
                        i += 1;
                    }
                    let name: String = chars[start..i].iter().collect();
                    let is_ident = name
                        .chars()
                        .next()
                        .map(|c| c.is_alphabetic() || c == '_')
                        .unwrap_or(false);
                    if is_ident {
                        referenced.insert(name);
                    }
                    i += 1;
                } else {
                    i += 1;
                }
            }
        }
        _ => {}
    }
}

/// Collect all identifier references from an expression tree (no validation).
pub(crate) fn collect_references(expr: &Expr, referenced: &mut HashSet<String>) {
    match expr {
        Expr::Ident(name, _) => {
            referenced.insert(name.clone());
        }
        Expr::Call(call) => {
            for arg in &call.args {
                let inner = match arg {
                    Arg::Positional(e) => e,
                    Arg::Named(_, e) => e,
                };
                collect_references(inner, referenced);
            }
        }
        Expr::BinOp(lhs, _, rhs) => {
            collect_references(lhs, referenced);
            collect_references(rhs, referenced);
        }
        Expr::UnaryNeg(inner, _)
        | Expr::UnaryBitNot(inner, _)
        | Expr::Cast(inner, _, _)
        | Expr::Member { base: inner, .. } => {
            collect_references(inner, referenced);
        }
        Expr::ArrayLit(elems, _) => {
            for e in elems {
                collect_references(e, referenced);
            }
        }
        Expr::StringLit(s, _) => {
            // Extract {name} references, but only valid identifiers
            // (starts with alpha/underscore). Skips format specifiers
            // like {:05} or {:.2} which start with ':' or '.'.
            let chars: Vec<char> = s.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                if chars[i] == '{' {
                    i += 1;
                    let start = i;
                    while i < chars.len() && chars[i] != '}' {
                        i += 1;
                    }
                    let name: String = chars[start..i].iter().collect();
                    let is_ident = name
                        .chars()
                        .next()
                        .map(|c| c.is_alphabetic() || c == '_')
                        .unwrap_or(false);
                    if is_ident {
                        referenced.insert(name);
                    }
                    i += 1;
                } else {
                    i += 1;
                }
            }
        }
        _ => {}
    }
}

/// Check for forward references within an expression relative to the set of
/// already-defined names at the statement's position. A name passed where
/// a module of `functions` takes a function is a function, not a wire
/// (module_system.md §8), and is not checked.
pub(crate) fn check_forward_refs(
    expr: &Expr,
    seen: &HashSet<String>,
    functions: &std::collections::HashMap<String, Vec<(String, bool)>>,
    report: &mut DiagnosticReport,
) {
    match expr {
        Expr::Ident(name, span) => {
            if !seen.contains(name) {
                report.warning_with_hint(
                    *span,
                    format!("forward reference: '{name}' is used before it is defined"),
                    "consider reordering bindings so definitions come before uses",
                );
            }
        }
        Expr::Call(call) => {
            for (i, arg) in call.args.iter().enumerate() {
                let inner = match arg {
                    Arg::Positional(e) => e,
                    Arg::Named(_, e) => e,
                };
                if matches!(inner, Expr::Ident(..)) && in_function_position(call, i, functions) {
                    continue;
                }
                check_forward_refs(inner, seen, functions, report);
            }
        }
        Expr::BinOp(lhs, _, rhs) => {
            check_forward_refs(lhs, seen, functions, report);
            check_forward_refs(rhs, seen, functions, report);
        }
        Expr::UnaryNeg(inner, _) | Expr::UnaryBitNot(inner, _) | Expr::Cast(inner, _, _) => {
            check_forward_refs(inner, seen, functions, report);
        }
        Expr::ArrayLit(elems, _) => {
            for e in elems {
                check_forward_refs(e, seen, functions, report);
            }
        }
        _ => {}
    }
}

/// Find the closest name in `defined` to `name` using edit distance.
///
/// Returns `Some(name)` if a name within edit distance 3 is found,
/// or `None` if there is no close match.
pub(crate) fn find_close_name(name: &str, defined: &HashSet<String>) -> Option<String> {
    let mut best: Option<(String, usize)> = None;
    for d in defined {
        let dist = simple_edit_distance(name, d);
        if dist <= 3 && (best.is_none() || dist < best.as_ref().unwrap().1) {
            best = Some((d.clone(), dist));
        }
    }
    best.map(|(n, _)| n)
}

/// Compute the Levenshtein edit distance between two strings.
pub(crate) fn simple_edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut m = vec![vec![0; b.len() + 1]; a.len() + 1];
    for (i, row) in m.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in m[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let c = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            m[i][j] = (m[i - 1][j] + 1)
                .min(m[i][j - 1] + 1)
                .min(m[i - 1][j - 1] + c);
        }
    }
    m[a.len()][b.len()]
}

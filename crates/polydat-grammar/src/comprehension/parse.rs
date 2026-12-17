// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Comprehension spec parser — text → AST.
//!
//! The textual form is `var in expr` per clause, comma-separated
//! at clause boundaries, with paren-respecting splitting so
//! function-call argument commas and multi-value list commas
//! aren't mistaken for clause separators. Every split here reads
//! brackets and string literals by the one rule of
//! [`crate::comprehension::scan`], so a keyword, a comma or a
//! bracket inside a quoted string splits nothing.
//!
//! ## Two entry points
//!
//! - [`parse_clause_list`] turns one comma-separated string into
//!   `Vec<Clause>`. Each entry from the YAML's array form, or the
//!   top-level entries of the YAML's string form, calls this.
//! - [`comprehension_from_subspaces`] takes the parsed sub-spaces
//!   (each sub-space is a `Vec<Clause>` — a Cartesian list) and
//!   decides between `ComprehensionMode::Cartesian` and
//!   `ComprehensionMode::Union`. This is the structural
//!   detection rule: any variable name repeating across the
//!   sub-spaces' flat clause set ⇒ Union; otherwise Cartesian
//!   over the flattened list.
//!
//! YAML-shape detection (string vs list vs object) stays in
//! the host — it's YAML-shaped, not GK-shaped. The
//! workload parser builds `Vec<Vec<Clause>>` from the YAML
//! using these primitives, then calls
//! [`comprehension_from_subspaces`].

use std::collections::HashMap;

use super::clause_ast::{Clause, Comprehension, ShellOrigin, TraversalOrder, ZipMode};
use super::scan::{scan, unescape, whole_string};

/// Parse a single clause.
///
/// Two shapes are recognised:
///
/// - **Single-var**: `var in expr`. The lone variable on the
///   LHS binds successive values from the single source on the
///   RHS. This is the common case.
/// - **Parallel-iter** (comprehension_forms.md §3.3, §8.1): `(a, b, …) in
///   (e1, e2, …)`. Each variable on the LHS binds the
///   corresponding source on the RHS; the sources advance in
///   lockstep ("zip"). Length-mismatch across the group is a
///   strict-mode error at scope-init.
///
/// Returns `Err` for malformed input — the caller decides
/// whether to keep going with whatever did parse cleanly. The
/// error message names the clause text so it's surfaceable as
/// a diagnostic.
pub fn parse_clause(s: &str) -> Result<Clause, String> {
    // The first ` in ` outside every bracket and string literal
    // (crate::comprehension::scan). The LHS may be a parenthesised
    // group `(a, b)` whose internal commas are inside a bracket; the
    // RHS likewise, and a string source may hold ` in ` itself.
    if let Some(i) = scan(s).find_top_level(" in ") {
        let lhs = s[..i].trim();
        let rhs = s[i + 4..].trim();
        return parse_clause_from_sides(lhs, rhs, s);
    }
    Err(format!(
        "invalid for_each clause: '{s}' (expected 'var in expr')"
    ))
}

/// Build a `Clause` from already-split `lhs` and `rhs` text.
///
/// LHS shape decides single-var vs parallel-iter:
/// - `var` (bare identifier) → single-var clause.
/// - `(a, b, ...)` → parallel-iter clause.
///
/// For parallel-iter, RHS is one of three forms (see
/// [`ZipMode`]):
/// - `(e1, e2, ...)` — strict zip (default).
/// - `zip_truncate(e1, e2, ...)` — truncate to shortest.
/// - `zip_cycle(e1, e2, ...)` — cycle to longest.
///
/// `whole` is only used to enrich error messages.
fn parse_clause_from_sides(lhs: &str, rhs: &str, whole: &str) -> Result<Clause, String> {
    let lhs_paren = is_paren_wrapped(lhs);
    let (rhs_inner, mode) = match strip_zip_mode_prefix(rhs) {
        Some((inner, m)) => (inner, m),
        None => (rhs.to_string(), ZipMode::Strict),
    };
    let rhs_paren = is_paren_wrapped(&rhs_inner);
    let rhs_explicit_paren = mode != ZipMode::Strict || rhs_paren;
    if lhs_paren || rhs_explicit_paren {
        if !(lhs_paren && rhs_explicit_paren) {
            return Err(format!(
                "parallel-iter clause '{whole}' requires parentheses on both sides \
                 (e.g. '(a, b) in (e1, e2)' or '(a, b) in zip_truncate(e1, e2)')"
            ));
        }
        let vars = split_paren_group(lhs, whole)?;
        // For zip_truncate(...) / zip_cycle(...), `rhs_inner`
        // is the parenthesised arg list and parses identically
        // to the bare `(e1, e2)` form.
        let exprs = split_paren_group(&rhs_inner, whole)?;
        for v in &vars {
            if !is_simple_ident(v) {
                return Err(format!(
                    "parallel-iter clause '{whole}': '{v}' is not a valid variable name"
                ));
            }
        }
        if vars.len() < 2 {
            return Err(format!(
                "parallel-iter clause '{whole}' requires ≥ 2 variables \
                 (use 'var in expr' for the single-var form)"
            ));
        }
        if vars.len() != exprs.len() {
            return Err(format!(
                "parallel-iter clause '{whole}': {} variables but {} expressions",
                vars.len(),
                exprs.len()
            ));
        }
        Ok(Clause::parallel_with_mode(mode, vars, exprs))
    } else {
        Ok(Clause::new(lhs, rhs))
    }
}

/// Strip a leading `zip_truncate(...)` / `zip_cycle(...)`
/// wrapper from `rhs` and return `(inner, mode)` where `inner`
/// is the parenthesised argument list (still wrapped in
/// parens) and `mode` is the corresponding [`ZipMode`].
/// Returns `None` if `rhs` isn't a recognised zip-mode form.
fn strip_zip_mode_prefix(rhs: &str) -> Option<(String, ZipMode)> {
    for (prefix, mode) in [
        ("zip_truncate", ZipMode::Truncate),
        ("zip_cycle", ZipMode::Cycle),
    ] {
        if let Some(rest) = rhs.strip_prefix(prefix) {
            let trimmed = rest.trim_start();
            if trimmed.starts_with('(') && is_paren_wrapped(trimmed) {
                return Some((trimmed.to_string(), mode));
            }
        }
    }
    None
}

/// True if `s` starts with `(` and the bracket that closes it is
/// the final character (no trailing text), reading brackets and
/// strings by the one rule of [`crate::comprehension::scan`], so a
/// `)` inside a string literal closes nothing. Whitespace inside is
/// fine; whitespace outside is the caller's job to trim.
fn is_paren_wrapped(s: &str) -> bool {
    s.ends_with(')') && scan(s).is_one_group('(')
}

/// Split a `(a, b, c)` group on its commas outside every inner
/// bracket and string literal. Caller must ensure the input passes
/// [`is_paren_wrapped`]. A group with an empty part, a comma first,
/// last or after another (`(a, , b)`, `(a, b,)`), is refused, as a
/// list with one is (polydat_grammar.md §2.5); `whole` is the clause,
/// for the message.
fn split_paren_group(s: &str, whole: &str) -> Result<Vec<String>, String> {
    let inner = &s[1..s.len() - 1];
    let parts: Vec<String> = scan(inner)
        .split_top_level(',')
        .into_iter()
        .map(|p| p.trim().to_string())
        .collect();
    if parts.iter().any(String::is_empty) {
        return Err(format!(
            "parallel-iter clause '{whole}': `{s}` has an empty element; {}",
            crate::parser::LIST_RULE
        ));
    }
    Ok(parts)
}

fn is_simple_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Parse the full Polydat comprehension text grammar:
/// `<clause_list> [where <predicate>]`.
///
/// The clause list is a comma-separated sequence of `var in expr`
/// clauses (paren-respecting; see [`parse_clause_list`]). The
/// optional `where` keyword at top-paren-depth-0 ends the
/// clause list and starts a single Polydat predicate expression that
/// runs to end-of-string. The predicate is **not** parsed here —
/// it's stored as text and evaluated at iteration time against
/// the per-tuple kernel.
///
/// Mode (Cartesian vs Union) is decided by
/// [`comprehension_from_subspaces`] from the clause list. The
/// filter, if present, attaches uniformly to both modes — one
/// predicate per emitted tuple.
///
/// Examples:
/// ```text
/// k in 10,100, limit in 10,20,30
/// k in 10,100 where {k} > 5
/// k in 10,100, limit in 10,20,30,50,100,200,300 where {k} * {limit} < 1000
/// ```
pub fn parse_comprehension_text(text: &str) -> Result<Comprehension, String> {
    // Split off the optional `order <spec>` first (it's the
    // outermost clause), then split off the optional
    // `where <pred>` from what remains.
    let (head, order_text) = split_at_order(text);
    let (clause_text, filter) = split_at_where(&head);
    let clauses = parse_clause_list(&clause_text)?;
    let mut comp = comprehension_from_subspaces(subspaces_by_repeat(clauses));
    if let Some(predicate) = filter {
        comp = comp.with_filter(predicate);
    }
    if let Some(spec) = order_text {
        comp = comp.with_order(parse_order_spec(&spec)?);
    }
    // Single-source invariant check: structural shape +
    // index-space-ordering vs. Union compatibility.
    comp.validate().map_err(|errs| errs.join("; "))?;
    Ok(comp)
}

/// Parse an order spec string into a [`TraversalOrder`].
///
/// Three syntactic shapes (comprehension_forms.md §8; polydat_grammar.md §16.2):
///
/// - **Bare name**: `lex`, `extrema`, `shells`, `sobol`, …
///   No truncation; uses the strategy's defaults.
/// - **Terse `name/N`**: `extrema/1`, `shells/2`, `halton/64`,
///   `lex/100`. The `/N` suffix is the strategy's natural
///   truncation parameter (count, strata, or depth).
/// - **Keyword form `name(arg=val, …)`**: full parameter
///   surface for strategies with multiple knobs.
///   `shells(origin=outer, depth=3)`,
///   `lhs(count=20, seed=42)`,
///   `space_filling(sobol, count=64)`.
pub fn parse_order_spec(text: &str) -> Result<TraversalOrder, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("order spec is empty".to_string());
    }

    // Check for keyword form: `name(arg=val, ...)`
    if let Some(open) = trimmed.find('(') {
        if !trimmed.ends_with(')') {
            return Err(format!(
                "order spec '{trimmed}': unbalanced parens — expected `name(...)`"
            ));
        }
        let name = trimmed[..open].trim();
        let body = &trimmed[open + 1..trimmed.len() - 1];
        return build_order_from_keyword(name, body);
    }

    // Terse form `name/N` or bare `name`.
    let (name, n_opt) = match trimmed.find('/') {
        Some(slash) => {
            let n_text = trimmed[slash + 1..].trim();
            let n = n_text.parse::<usize>().map_err(|_| format!(
                "order spec '{trimmed}': '/N' suffix must be a non-negative integer, got '{n_text}'"
            ))?;
            (trimmed[..slash].trim(), Some(n))
        }
        None => (trimmed, None),
    };

    build_order_from_terse(name, n_opt)
}

fn build_order_from_terse(name: &str, n: Option<usize>) -> Result<TraversalOrder, String> {
    match name {
        "lex" => Ok(TraversalOrder::Lex { count: n }),
        "reverse_lex" => Ok(TraversalOrder::ReverseLex { count: n }),
        "diagonal" => Ok(TraversalOrder::Diagonal { count: n }),
        "antidiagonal" => Ok(TraversalOrder::Antidiagonal { count: n }),
        "extrema" => Ok(TraversalOrder::Extrema { strata: n }),
        "shells" => Ok(TraversalOrder::Shells {
            origin: ShellOrigin::Outer,
            depth: n,
        }),
        "halton" => Ok(TraversalOrder::Halton { count: n }),
        "sobol" => Ok(TraversalOrder::Sobol { count: n }),
        "shuffle" => Ok(TraversalOrder::Shuffle {
            count: n,
            seed: None,
        }),
        "lhs" => Ok(TraversalOrder::Lhs {
            count: n,
            seed: None,
        }),
        other => Err(unknown_strategy(other)),
    }
}

/// The one message for a strategy name outside the closed set. The
/// bare form and the keyword form both report through it, so a reader
/// is told the same thing whichever they wrote, including that the
/// set is closed.
fn unknown_strategy(name: &str) -> String {
    format!(
        "order spec: unknown strategy '{name}' — expected one of \
         lex/reverse_lex/diagonal/antidiagonal/extrema/shells/halton/sobol/lhs/shuffle, \
         or space_filling(halton|sobol|lhs, …). The set is closed: no form names \
         a function of your own."
    )
}

/// The order a keyword-form spec `name(args)` names. Every argument is
/// read or refused, never dropped, because dropping one would run an
/// order other than the one written (polydat_grammar.md §16.2):
///
/// - a strategy takes exactly the positional arguments it reads, which
///   is none, except `space_filling`, which takes one, the strategy it
///   names;
/// - a keyword is one the strategy reads, and is given at most once;
/// - a `seed` is accepted only when the strategy that runs is a seeded
///   one (`shuffle`, `lhs`), decided from the parsed strategy name, so
///   `space_filling(halton, seed=3)` is refused whatever else the
///   arguments hold.
fn build_order_from_keyword(name: &str, body: &str) -> Result<TraversalOrder, String> {
    let args = parse_keyword_args(name, body)?;
    // The keywords each strategy reads, and how many positional
    // arguments it takes.
    let (known, positionals): (&[&str], usize) = match name {
        "lex" | "reverse_lex" | "diagonal" | "antidiagonal" | "halton" | "sobol" => (&["count"], 0),
        "extrema" => (&["strata"], 0),
        "shells" => (&["origin", "depth"], 0),
        "shuffle" | "lhs" => (&["count", "seed"], 0),
        "space_filling" => (&["count", "seed"], 1),
        other => return Err(unknown_strategy(other)),
    };
    let positional: Vec<&str> = args
        .iter()
        .filter(|(k, _)| k.is_none())
        .map(|(_, v)| v.as_str())
        .collect();
    if let Some(extra) = positional.get(positionals) {
        return Err(match positionals {
            0 => format!("order {name}: takes no positional argument '{extra}'"),
            _ => format!(
                "order {name}: takes one positional argument, the strategy \
                 (halton/sobol/lhs); found another, '{extra}'"
            ),
        });
    }
    let mut seen: Vec<&str> = Vec::new();
    for key in args.iter().filter_map(|(k, _)| k.as_deref()) {
        if seen.contains(&key) {
            return Err(format!(
                "order {name}: '{key}' is given more than once; give each argument once"
            ));
        }
        seen.push(key);
        // A seed on a strategy that reads none has its own message below.
        if key != "seed" && !known.contains(&key) {
            return Err(format!(
                "order {name}: takes no '{key}' argument; it takes {}",
                known.join(", ")
            ));
        }
    }
    // The strategy that runs: the one named, or the one
    // `space_filling` names as its positional argument.
    let strategy = if name == "space_filling" {
        *positional
            .first()
            .ok_or_else(|| "space_filling: missing strategy name (halton/sobol/lhs)".to_string())?
    } else {
        name
    };
    let number = |key: &str| -> Result<Option<u64>, String> {
        match args.iter().find(|(k, _)| k.as_deref() == Some(key)) {
            None => Ok(None),
            Some((_, v)) => v
                .parse::<u64>()
                .map(Some)
                .map_err(|_| format!("order {name}: {key} takes a whole number, got '{v}'")),
        }
    };
    let count = number("count")?.map(|n| n as usize);
    let depth = number("depth")?.map(|n| n as usize);
    let strata = number("strata")?.map(|n| n as usize);
    let seed = number("seed")?;
    // A seed is read by the seeded strategies (comprehension_forms.md
    // §3.6): naming one elsewhere is a mistake to report, not ignore.
    let seeded = matches!(strategy, "shuffle" | "lhs");
    if seed.is_some() && !seeded {
        return Err(format!(
            "order {name}: takes no seed; a seed applies to shuffle and lhs"
        ));
    }

    match name {
        "lex" => Ok(TraversalOrder::Lex { count }),
        "reverse_lex" => Ok(TraversalOrder::ReverseLex { count }),
        "diagonal" => Ok(TraversalOrder::Diagonal { count }),
        "antidiagonal" => Ok(TraversalOrder::Antidiagonal { count }),
        "extrema" => Ok(TraversalOrder::Extrema { strata }),
        "shells" => {
            let origin = match args
                .iter()
                .find_map(|(k, v)| (k.as_deref() == Some("origin")).then_some(v.as_str()))
            {
                Some("outer") | None => ShellOrigin::Outer,
                // The shells have one origin (comprehension_forms.md
                // §3.6). Any other is refused: accepting a name and
                // running the `outer` order under it would run an
                // order other than the one written.
                Some(other) => {
                    return Err(format!(
                        "order shells: unknown origin '{other}' — the only origin is outer, \
                         the shells around the lattice center from the outermost inward"
                    ));
                }
            };
            Ok(TraversalOrder::Shells { origin, depth })
        }
        "halton" => Ok(TraversalOrder::Halton { count }),
        "sobol" => Ok(TraversalOrder::Sobol { count }),
        "shuffle" => Ok(TraversalOrder::Shuffle { count, seed }),
        "lhs" => Ok(TraversalOrder::Lhs { count, seed }),
        // `space_filling(strategy, count=N, seed=N)`: the strategy is
        // its one positional argument, read above.
        "space_filling" => match strategy {
            "halton" => Ok(TraversalOrder::Halton { count }),
            "sobol" => Ok(TraversalOrder::Sobol { count }),
            "lhs" => Ok(TraversalOrder::Lhs { count, seed }),
            other => Err(format!(
                "space_filling: unknown strategy '{other}' — expected halton/sobol/lhs"
            )),
        },
        other => Err(unknown_strategy(other)),
    }
}

/// Parse a keyword/positional argument body — `arg, key=val, key2=val2`.
/// A positional argument has no key. Splits on the commas outside
/// every bracket and string literal (crate::comprehension::scan), and
/// a key ends at the first `=` outside a string. A value that is one
/// string literal is read as the string it denotes. An argument with
/// an `=` and nothing before it is refused, since it names nothing.
fn parse_keyword_args(name: &str, body: &str) -> Result<Vec<(Option<String>, String)>, String> {
    let mut out = Vec::new();
    for part in scan(body).split_top_level(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (k, v) = match scan(trimmed).find_top_level("=") {
            Some(eq) => {
                let key = trimmed[..eq].trim();
                if key.is_empty() {
                    return Err(format!(
                        "order {name}: argument '{trimmed}' has no name before its '='"
                    ));
                }
                (Some(key.to_string()), trimmed[eq + 1..].trim())
            }
            None => (None, trimmed),
        };
        out.push((k, string_value(v)));
    }
    Ok(out)
}

/// The value an argument's text denotes: the string a string literal
/// spells, and any other text as written.
fn string_value(s: &str) -> String {
    let s = s.trim();
    match whole_string(s) {
        Some((quote, body)) => unescape(body, quote),
        None => s.to_string(),
    }
}

/// Split `text` at the first occurrence of `keyword` that stands
/// outside every bracket and string literal (crate::comprehension::scan).
/// `None` when there is none, or when nothing but whitespace follows it.
fn split_at_keyword(text: &str, keyword: &str) -> (String, Option<String>) {
    match scan(text).find_top_level(keyword) {
        Some(i) => {
            let tail = text[i + keyword.len()..].trim().to_string();
            if tail.is_empty() {
                return (text.to_string(), None);
            }
            (text[..i].to_string(), Some(tail))
        }
        None => (text.to_string(), None),
    }
}

/// Split a comprehension text on the top-level ` order `
/// keyword. Returns `(head, Some(order_spec))` if an order
/// clause is present outside every bracket and string literal, or
/// `(text, None)` otherwise. The `order` keyword is consumed; the
/// spec is trimmed.
pub fn split_at_order(text: &str) -> (String, Option<String>) {
    split_at_keyword(text, " order ")
}

/// Split a comprehension text on the top-level ` where `
/// keyword. Returns `(clause_text, Some(predicate))` if a
/// `where` clause is present outside every bracket and string
/// literal, or `(text, None)` otherwise. The predicate is trimmed;
/// the `where` keyword itself is consumed.
///
/// "Top-level" means outside `(...)`, `[...]`, `{...}` and every
/// string literal, so a clause expression like
/// `f(where_clause('foo'))` and a source like `"a where b"` survive
/// intact.
pub fn split_at_where(text: &str) -> (String, Option<String>) {
    split_at_keyword(text, " where ")
}

/// Parse a comma-separated clause list — the textual content
/// of one comprehension sub-space.
///
/// Splits on commas at paren-depth 0 that are followed (after
/// whitespace) by an `<ident> in ` token. This splits real
/// clause boundaries while leaving:
///
/// - Function-call inner commas:
///   `matching_profiles('a', 'b')` stays one expression.
/// - Multi-value inner commas:
///   `limit in 10,20,30` stays one clause whose expression is
///   `10,20,30`.
///
/// Each entry that doesn't parse as `var in expr` produces an
/// error in the result; the function returns the first error
/// encountered.
pub fn parse_clause_list(text: &str) -> Result<Vec<Clause>, String> {
    let mut out = Vec::new();
    for part in split_respecting_parens(text) {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(parse_clause(trimmed)?);
    }
    Ok(out)
}

/// Group a flat clause list into sub-spaces for the inferred union
/// (comprehension_forms.md §8.4): a clause that binds a name the
/// current sub-space already binds starts the next one. So
/// `k in 10, limit in 1..3, k in 100, limit in 5..7` is two sub-spaces
/// of `k` and `limit`, a union of two cartesians, and `k in 10, k in
/// 100` is two of `k` alone. A list with no repeated name is one
/// sub-space.
fn subspaces_by_repeat(clauses: Vec<Clause>) -> Vec<Vec<Clause>> {
    let mut subspaces: Vec<Vec<Clause>> = Vec::new();
    for clause in clauses {
        let repeats = subspaces.last().is_none_or(|current| {
            current
                .iter()
                .any(|bound| bound.vars.iter().any(|v| clause.vars.contains(v)))
        });
        if repeats {
            subspaces.push(Vec::new());
        }
        subspaces
            .last_mut()
            .expect("a sub-space was just opened")
            .push(clause);
    }
    subspaces
}

/// Build a [`Comprehension`] from a list of pre-parsed
/// sub-spaces. Each `subspaces[i]` is one Cartesian clause
/// list (the output of [`parse_clause_list`] for one of the
/// YAML's array-form entries, or one entry for the YAML's
/// map / string forms).
///
/// **Detection rule**: if any variable name appears more than
/// once across the flat list of all sub-spaces' clauses,
/// emit `ComprehensionMode::Union` (preserving sub-space
/// boundaries). Otherwise — every var name distinct — flatten
/// into a single `ComprehensionMode::Cartesian` list.
///
/// This collapses the YAML's string form (which produces one
/// sub-space per top-level clause) into the natural
/// Cartesian shape when names are distinct, while still
/// detecting repeats as a Union signal. Same rule the
/// pre-refactor workload parser applied — see
/// the host's scenario-node parser.
pub fn comprehension_from_subspaces(subspaces: Vec<Vec<Clause>>) -> Comprehension {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for set in &subspaces {
        for clause in set {
            for v in &clause.vars {
                *counts.entry(v.as_str()).or_insert(0) += 1;
            }
        }
    }
    let any_repeat = counts.values().any(|c| *c > 1);

    if any_repeat {
        Comprehension::union(subspaces)
    } else {
        let flat: Vec<Clause> = subspaces.into_iter().flatten().collect();
        Comprehension::cartesian(flat)
    }
}

/// Split a comma-separated clause list on clause boundaries.
///
/// A clause boundary is a comma outside every bracket and string
/// literal followed (after whitespace) by an `<ident> in ` token, where
/// `<ident>` is a Rust-style identifier. The lookahead is the
/// only reliable signal — the YAML grammar above doesn't
/// supply any other syntactic boundary, so a comma might be a
/// new clause OR a comma inside a value list / function call.
///
/// Returns the parts as owned `String`s so callers don't
/// thread the input lifetime through every step. Empty parts
/// (consecutive commas, leading/trailing whitespace) are
/// preserved here and dropped in [`parse_clause_list`].
pub fn split_respecting_parens(s: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut start: usize = 0;
    // A comma outside every bracket and string literal that is
    // followed by a clause head ends a clause; any other is inside a
    // value list and the walk goes on.
    for c in scan(s).code() {
        if c.depth == 0 && c.ch == ',' && is_clause_boundary(&s[c.at + 1..]) {
            parts.push(s[start..c.at].to_string());
            start = c.at + 1;
        }
    }
    let tail = &s[start..];
    if !tail.trim().is_empty() {
        parts.push(tail.to_string());
    }
    parts
}

/// True if `tail` begins (after optional whitespace) with
/// either:
/// - an identifier followed by ` in ` (single-var clause), or
/// - a `(<ident>, <ident>, ...)` group followed by ` in `
///   (parallel-iter clause, comprehension_forms.md §3.3).
///
/// Used by [`split_respecting_parens`] to recognise a clause
/// boundary.
fn is_clause_boundary(tail: &str) -> bool {
    let trimmed = tail.trim_start();
    if trimmed.starts_with('(') {
        // Parallel-iter LHS: the bracket that closes the group.
        return scan(trimmed)
            .close_of_leading_bracket()
            .is_some_and(|close| trimmed[close + 1..].starts_with(" in "));
    }
    let mut ident_end = 0;
    for (i, c) in trimmed.char_indices() {
        if i == 0 {
            if !(c.is_ascii_alphabetic() || c == '_') {
                return false;
            }
        } else if !(c.is_ascii_alphanumeric() || c == '_') {
            ident_end = i;
            break;
        }
        ident_end = i + c.len_utf8();
    }
    if ident_end == 0 {
        return false;
    }
    let after = &trimmed[ident_end..];
    after.starts_with(" in ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_single_clause() {
        let c = parse_clause("k in {k_values}").unwrap();
        assert_eq!(c.var(), "k");
        assert_eq!(c.expr(), "{k_values}");
    }

    #[test]
    fn parse_clause_rejects_malformed() {
        let err = parse_clause("not a clause").unwrap_err();
        assert!(err.contains("invalid for_each clause"));
    }

    #[test]
    fn split_respects_parens_in_function_call() {
        // The inner `'{dataset}', '{prefix}'` commas live inside
        // the matching_profiles() call — must not split.
        let s = "profile in matching_profiles('{dataset}', '{prefix}')";
        let parts = split_respecting_parens(s);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0], s);
    }

    #[test]
    fn split_respects_inner_value_list_commas() {
        // The `10,20,30` commas form a value list, not new
        // clauses — there's no `<ident> in ` after them.
        let s = "k in 10, limit in 10,20,30";
        let parts = split_respecting_parens(s);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0], "k in 10");
        assert_eq!(parts[1].trim(), "limit in 10,20,30");
    }

    #[test]
    fn split_handles_multiple_real_boundaries() {
        let s = "a in 1, b in 2, c in 3";
        let parts = split_respecting_parens(s);
        assert_eq!(parts.len(), 3);
    }

    #[test]
    fn parse_clause_list_distinct_names() {
        let clauses = parse_clause_list("k in {k_values}, limit in {k_{k}_limits}").unwrap();
        assert_eq!(clauses.len(), 2);
        assert_eq!(clauses[0].var(), "k");
        assert_eq!(clauses[1].var(), "limit");
    }

    #[test]
    fn parse_clause_list_paren_safe() {
        // The function-call inner comma is preserved; only one clause.
        let clauses =
            parse_clause_list("profile in matching_profiles('{dataset}', '{prefix}')").unwrap();
        assert_eq!(clauses.len(), 1);
        assert_eq!(clauses[0].var(), "profile");
        assert_eq!(
            clauses[0].expr(),
            "matching_profiles('{dataset}', '{prefix}')"
        );
    }

    #[test]
    fn comprehension_from_subspaces_distinct_names_flattens_to_cartesian() {
        // Each clause in its own sub-space, distinct names
        // ⇒ flatten into one Cartesian list. This is the
        // string-form path: `"k in 10, limit in 20"` yields
        // `[[(k, 10)], [(limit, 20)]]` from the parser, and
        // here we collapse to `Cartesian([(k,10),(limit,20)])`.
        let subspaces = vec![
            vec![Clause::new("k", "10")],
            vec![Clause::new("limit", "20")],
        ];
        let c = comprehension_from_subspaces(subspaces);
        assert!(c.is_cartesian());
        assert_eq!(c.coordinate_names(), vec!["k", "limit"]);
        assert_eq!(c.flat_clauses().len(), 2);
    }

    #[test]
    fn comprehension_from_subspaces_repeated_names_yields_union() {
        // `k` appears in both sub-spaces ⇒ Union (preserves
        // sub-space boundaries).
        let subspaces = vec![
            vec![Clause::new("k", "10"), Clause::new("limit", "10,20,30")],
            vec![Clause::new("k", "100"), Clause::new("limit", "100,200,300")],
        ];
        let c = comprehension_from_subspaces(subspaces);
        assert!(c.is_union());
        // Union dedups names for the operator-visible set.
        assert_eq!(c.coordinate_names(), vec!["k", "limit"]);
        // Flat clause count preserves repetition.
        assert_eq!(c.flat_clauses().len(), 4);
    }

    #[test]
    fn split_at_where_simple() {
        let (clauses, filter) = split_at_where("k in 10,100 where {k} > 5");
        assert_eq!(clauses, "k in 10,100");
        assert_eq!(filter, Some("{k} > 5".to_string()));
    }

    #[test]
    fn split_at_where_no_predicate() {
        let (clauses, filter) = split_at_where("k in 10,100, limit in 10,20,30");
        assert_eq!(clauses, "k in 10,100, limit in 10,20,30");
        assert_eq!(filter, None);
    }

    #[test]
    fn split_at_where_inside_parens_is_ignored() {
        // `where` inside a function call shouldn't split.
        let (clauses, filter) = split_at_where("p in pick(profiles, where='ann') where {p} == 'x'");
        assert_eq!(clauses, "p in pick(profiles, where='ann')");
        assert_eq!(filter, Some("{p} == 'x'".to_string()));
    }

    #[test]
    fn parse_comprehension_text_no_filter() {
        let comp = parse_comprehension_text("k in 10,100, limit in 10,20,30").unwrap();
        assert!(comp.is_cartesian());
        assert_eq!(comp.coordinate_names(), vec!["k", "limit"]);
        assert_eq!(comp.filter, None);
    }

    #[test]
    fn parse_comprehension_text_with_filter() {
        let comp =
            parse_comprehension_text("k in 10,100, limit in 10,20,30 where {k} * {limit} < 1000")
                .unwrap();
        assert!(comp.is_cartesian());
        assert_eq!(comp.coordinate_names(), vec!["k", "limit"]);
        assert_eq!(comp.filter, Some("{k} * {limit} < 1000".to_string()));
    }

    #[test]
    fn parse_comprehension_text_repeated_var_yields_union_with_filter() {
        let comp = parse_comprehension_text("k in 1, k in 2 where {k} > 0").unwrap();
        assert!(comp.is_union());
        assert_eq!(comp.filter, Some("{k} > 0".to_string()));
    }

    #[test]
    fn split_at_order_simple() {
        let (head, order) = split_at_order("k in 1..10 order extrema/1");
        assert_eq!(head, "k in 1..10");
        assert_eq!(order, Some("extrema/1".to_string()));
    }

    #[test]
    fn split_at_order_no_order() {
        let (head, order) = split_at_order("k in 1..10 where {k} > 5");
        assert_eq!(head, "k in 1..10 where {k} > 5");
        assert_eq!(order, None);
    }

    #[test]
    fn split_at_order_inside_parens_is_ignored() {
        let (head, order) = split_at_order("p in pick(profiles, order='ann') order lex");
        assert_eq!(head, "p in pick(profiles, order='ann')");
        assert_eq!(order, Some("lex".to_string()));
    }

    #[test]
    fn parse_order_spec_bare() {
        match parse_order_spec("lex").unwrap() {
            TraversalOrder::Lex { count: None } => {}
            other => panic!("expected Lex, got {other:?}"),
        }
        match parse_order_spec("extrema").unwrap() {
            TraversalOrder::Extrema { strata: None } => {}
            other => panic!("expected Extrema, got {other:?}"),
        }
        match parse_order_spec("shells").unwrap() {
            TraversalOrder::Shells {
                origin: ShellOrigin::Outer,
                depth: None,
            } => {}
            other => panic!("expected Shells outer/None, got {other:?}"),
        }
    }

    #[test]
    fn parse_order_spec_terse() {
        match parse_order_spec("extrema/1").unwrap() {
            TraversalOrder::Extrema { strata: Some(1) } => {}
            other => panic!("expected Extrema strata=1, got {other:?}"),
        }
        match parse_order_spec("shells/2").unwrap() {
            TraversalOrder::Shells {
                origin: ShellOrigin::Outer,
                depth: Some(2),
            } => {}
            other => panic!("expected Shells outer/2, got {other:?}"),
        }
        match parse_order_spec("halton/64").unwrap() {
            TraversalOrder::Halton { count: Some(64) } => {}
            other => panic!("expected Halton count=64, got {other:?}"),
        }
        match parse_order_spec("lex/100").unwrap() {
            TraversalOrder::Lex { count: Some(100) } => {}
            other => panic!("expected Lex count=100, got {other:?}"),
        }
    }

    #[test]
    fn parse_order_spec_keyword() {
        match parse_order_spec("shells(origin=outer, depth=3)").unwrap() {
            TraversalOrder::Shells {
                origin: ShellOrigin::Outer,
                depth: Some(3),
            } => {}
            other => panic!("expected Shells outer/3, got {other:?}"),
        }
        match parse_order_spec("lhs(count=20, seed=42)").unwrap() {
            TraversalOrder::Lhs {
                count: Some(20),
                seed: Some(42),
            } => {}
            other => panic!("expected Lhs count=20 seed=42, got {other:?}"),
        }
        match parse_order_spec("space_filling(sobol, count=64)").unwrap() {
            TraversalOrder::Sobol { count: Some(64) } => {}
            other => panic!("expected Sobol count=64, got {other:?}"),
        }
    }

    /// `shells` has one origin, `outer`, the order the strategy walks.
    /// A name for any other order is refused where it is written: the
    /// conversion to the algebra carries no origin, so an accepted
    /// `center` or `corner` would run the `outer` order under another
    /// name.
    #[test]
    fn parse_order_spec_refuses_a_shell_origin_other_than_outer() {
        for origin in ["center", "corner", "middle", ""] {
            let err = parse_order_spec(&format!("shells(origin={origin}, depth=3)")).unwrap_err();
            assert!(
                err.contains(&format!("order shells: unknown origin '{origin}'"))
                    && err.contains("the only origin is outer"),
                "origin={origin}: {err}"
            );
        }
        // The serialized form names the origin, and refuses the same
        // names.
        let outer = serde_json::to_string(&parse_order_spec("shells/3").unwrap()).unwrap();
        assert!(outer.contains(r#""origin":"outer""#), "{outer}");
        assert_eq!(
            serde_json::from_str::<TraversalOrder>(&outer).unwrap(),
            parse_order_spec("shells/3").unwrap()
        );
        let center = outer.replace(r#""origin":"outer""#, r#""origin":"center""#);
        let err = serde_json::from_str::<TraversalOrder>(&center)
            .map(|order| format!("{order:?}"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("unknown variant `center`"),
            "the serialized form: {err}"
        );
    }

    /// The origin that exists is the default, so naming it changes
    /// nothing: the keyword form, the terse form and the printed form
    /// are one order.
    #[test]
    fn parse_order_spec_shell_origin_outer_is_the_bare_order() {
        let keyword =
            parse_comprehension_text("a in 5, b in 5 order shells(origin=outer, depth=3)").unwrap();
        let terse = parse_comprehension_text("a in 5, b in 5 order shells/3").unwrap();
        assert_eq!(keyword, terse);
        assert_eq!(keyword.to_string(), terse.to_string());
        assert!(keyword.to_string().ends_with("order shells/3"), "{keyword}");
        assert_eq!(
            parse_comprehension_text(&keyword.to_string()).unwrap(),
            terse
        );
        assert_eq!(
            parse_order_spec("shells(origin=outer)").unwrap(),
            parse_order_spec("shells").unwrap()
        );
    }

    #[test]
    fn parse_order_spec_unknown_strategy_errors() {
        let err = parse_order_spec("zigzag").unwrap_err();
        assert!(err.contains("unknown strategy"), "got: {err}");
    }

    #[test]
    fn parse_comprehension_text_with_order() {
        let comp = parse_comprehension_text("k in 1..10 where {k} > 3 order extrema/1").unwrap();
        assert_eq!(comp.filter, Some("{k} > 3".to_string()));
        match comp.order {
            Some(TraversalOrder::Extrema { strata: Some(1) }) => {}
            other => panic!("expected Extrema strata=1, got {other:?}"),
        }
    }

    #[test]
    fn parse_comprehension_text_order_only() {
        let comp = parse_comprehension_text("k in 1..10, l in 1..10 order halton/50").unwrap();
        assert_eq!(comp.filter, None);
        assert!(matches!(
            comp.order,
            Some(TraversalOrder::Halton { count: Some(50) })
        ));
    }

    #[test]
    fn comprehension_from_subspaces_string_form_repeated_var_yields_union() {
        // The string form `"k in 1, k in 2"` is one
        // top-level clause list with a repeated var name —
        // each clause becomes its own sub-space, then the
        // detection rule sees the repetition.
        let subspaces = vec![vec![Clause::new("k", "1")], vec![Clause::new("k", "2")]];
        let c = comprehension_from_subspaces(subspaces);
        assert!(c.is_union());
        assert_eq!(c.coordinate_names(), vec!["k"]);
    }

    // ── An order over a union is the algebra's to accept (V4 at compile), ──
    // ── not the text front end's to refuse.                                ──

    #[test]
    fn an_ordered_union_parses_and_lowers() {
        for text in [
            "k in 10, k in 100 order extrema/1",
            "k in 10, l in 100, k in 200, l in 400 order halton/64",
            "k in 10, k in 100 order shells/2",
        ] {
            let c = parse_comprehension_text(text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert!(c.is_union(), "{text}");
            assert!(c.order.is_some(), "{text}");
            crate::comprehension::spec::from_clauses::clauses_to_algebra(&c)
                .unwrap_or_else(|e| panic!("{text}: {e}"));
        }
    }
    #[test]
    fn union_plus_lex_is_accepted() {
        // lex is a stable enumeration order with no
        // geometric reasoning — works fine on Union.
        let comp = parse_comprehension_text("k in 10, k in 100 order lex").unwrap();
        assert!(comp.is_union());
        assert!(matches!(
            comp.order,
            Some(TraversalOrder::Lex { count: None })
        ));
    }

    /// The strategy set is closed, so a name outside it is a parse
    /// error that lists the set, raised by the parser rather than by
    /// the lowering to the algebra.
    #[test]
    fn an_out_of_tree_ordering_is_a_parse_error() {
        let err = parse_comprehension_text("k in 10, k in 100 order custom(my_fn)").unwrap_err();
        assert!(err.contains("unknown strategy 'custom'"), "{err}");
        assert!(err.contains("lex"), "{err}");
    }

    #[test]
    fn cartesian_plus_extrema_remains_valid() {
        // The rejection is Union-specific; Cartesian +
        // index-space orderings have always been valid.
        let comp = parse_comprehension_text("k in 1..10, l in 1..10 order extrema/1").unwrap();
        assert!(comp.is_cartesian());
        assert!(matches!(
            comp.order,
            Some(TraversalOrder::Extrema { strata: Some(1) })
        ));
    }

    #[test]
    fn validate_accepts_each_index_space_strategy_on_union() {
        // Routes through Comprehension::validate: the text front end
        // accepts an index-space strategy over a union, and the
        // algebra's V4 decides at compile.
        for (_label, ord) in [
            ("reverse_lex", TraversalOrder::ReverseLex { count: None }),
            ("diagonal", TraversalOrder::Diagonal { count: None }),
            ("antidiagonal", TraversalOrder::Antidiagonal { count: None }),
            ("extrema", TraversalOrder::Extrema { strata: None }),
            (
                "shells",
                TraversalOrder::Shells {
                    origin: ShellOrigin::Outer,
                    depth: None,
                },
            ),
            ("halton", TraversalOrder::Halton { count: None }),
            ("sobol", TraversalOrder::Sobol { count: None }),
            (
                "lhs",
                TraversalOrder::Lhs {
                    count: None,
                    seed: None,
                },
            ),
        ] {
            let comp = Comprehension::union(vec![
                vec![Clause::new("k", "10")],
                vec![Clause::new("k", "20")],
            ])
            .with_order(ord);
            assert!(comp.validate().is_ok());
        }
    }

    // ---- parallel-iter clauses ---------------------------------

    #[test]
    fn parse_clause_parallel_two_vars() {
        let c = parse_clause("(x, y) in (1..10, 100..1000..100)").unwrap();
        assert!(c.is_parallel());
        assert_eq!(c.vars, vec!["x".to_string(), "y".to_string()]);
        match &c.source {
            super::super::clause_ast::ClauseSource::Parallel { exprs, .. } => {
                assert_eq!(
                    exprs,
                    &vec!["1..10".to_string(), "100..1000..100".to_string()]
                );
            }
            _ => panic!("expected Parallel source"),
        }
    }

    #[test]
    fn parse_clause_parallel_three_vars() {
        let c = parse_clause("(a, b, c) in (1..3, 10..30..10, 100..300..100)").unwrap();
        assert!(c.is_parallel());
        assert_eq!(
            c.vars,
            vec!["a".to_string(), "b".to_string(), "c".to_string()]
        );
    }

    #[test]
    fn parse_clause_parallel_with_function_call_rhs() {
        // Nested parens inside the parallel-RHS group must not
        // confuse the splitter — the comma between fib(8) and
        // pow2(8) is at depth 1.
        let c = parse_clause("(x, y) in (fib(8), pow2(8))").unwrap();
        assert!(c.is_parallel());
        match &c.source {
            super::super::clause_ast::ClauseSource::Parallel { exprs, .. } => {
                assert_eq!(exprs, &vec!["fib(8)".to_string(), "pow2(8)".to_string()]);
            }
            _ => panic!("expected Parallel source"),
        }
    }

    #[test]
    fn parse_clause_paren_only_one_side_is_rejected() {
        let err = parse_clause("(x, y) in 1..10").unwrap_err();
        assert!(err.contains("parentheses on both sides"), "got: {err}");
    }

    #[test]
    fn parse_clause_parallel_count_mismatch_is_rejected() {
        let err = parse_clause("(x, y, z) in (1..10, 1..20)").unwrap_err();
        assert!(err.contains("3 variables but 2 expressions"), "got: {err}");
    }

    #[test]
    fn parse_clause_parallel_single_var_is_rejected() {
        // `(x) in (1..10)` is malformed parallel-iter (≥ 2 vars
        // required); use the single-var form instead.
        let err = parse_clause("(x) in (1..10)").unwrap_err();
        assert!(err.contains("≥ 2 variables"), "got: {err}");
    }

    #[test]
    fn split_respects_parallel_clause_boundaries() {
        // A parallel-iter clause followed by a single-var clause
        // — the boundary detector must accept `(<ident>, ...) in `
        // as the start of a new clause.
        let s = "(x, y) in (1..2, 10..20..10), z in 100..200..100";
        let parts = split_respecting_parens(s);
        assert_eq!(parts.len(), 2);
    }

    #[test]
    fn parse_clause_list_mixed_parallel_and_single() {
        let clauses =
            parse_clause_list("(x, y) in (1..2, 10..20..10), z in 100..200..100").unwrap();
        assert_eq!(clauses.len(), 2);
        assert!(clauses[0].is_parallel());
        assert!(!clauses[1].is_parallel());
        assert_eq!(clauses[1].var(), "z");
    }

    #[test]
    fn parse_clause_parallel_invalid_var_name_is_rejected() {
        let err = parse_clause("(x, 9b) in (1..10, 1..10)").unwrap_err();
        assert!(err.contains("not a valid variable name"), "got: {err}");
    }

    // ---- Round-trip: Display → parse → equal AST ------------

    fn roundtrip_clause(c: Clause) {
        let text = c.to_string();
        let reparsed =
            parse_clause(&text).unwrap_or_else(|e| panic!("re-parse failed for '{text}': {e}"));
        assert_eq!(
            c, reparsed,
            "round-trip diverged: original={c:?}\n  text='{text}'\n  reparsed={reparsed:?}"
        );
    }

    #[test]
    fn round_trip_single_var_clause() {
        roundtrip_clause(Clause::new("k", "1..10"));
        roundtrip_clause(Clause::new("limit", "fib(8)"));
    }

    #[test]
    fn round_trip_parallel_strict() {
        use super::super::clause_ast::ZipMode;
        roundtrip_clause(Clause::parallel(["x", "y"], ["fib(8)", "pow2(8)"]));
        roundtrip_clause(Clause::parallel_with_mode(
            ZipMode::Strict,
            ["a", "b", "c"],
            ["1..3", "10..30..10", "100..300..100"],
        ));
    }

    #[test]
    fn round_trip_parallel_truncate_and_cycle() {
        use super::super::clause_ast::ZipMode;
        roundtrip_clause(Clause::parallel_with_mode(
            ZipMode::Truncate,
            ["x", "y"],
            ["fib(8)", "pow2(4)"],
        ));
        roundtrip_clause(Clause::parallel_with_mode(
            ZipMode::Cycle,
            ["x", "y"],
            ["fib(4)", "pow2(8)"],
        ));
    }

    fn roundtrip_comprehension_text(text: &str) {
        let parsed = parse_comprehension_text(text)
            .unwrap_or_else(|e| panic!("parse failed for '{text}': {e}"));
        let rendered = parsed.to_string();
        let reparsed = parse_comprehension_text(&rendered)
            .unwrap_or_else(|e| panic!("re-parse failed for '{rendered}' (from '{text}'): {e}"));
        assert_eq!(
            parsed, reparsed,
            "round-trip diverged for '{text}':\n  rendered='{rendered}'"
        );
    }

    #[test]
    fn round_trip_cartesian_comprehension() {
        roundtrip_comprehension_text("k in 1..10");
        roundtrip_comprehension_text("k in 1..10, limit in fib(8)");
        roundtrip_comprehension_text("k in 1..10 where {k} > 3");
        roundtrip_comprehension_text("k in 1..10 order extrema/2");
        roundtrip_comprehension_text("k in 1..10, l in 1..10 where {k} != {l} order extrema/1");
    }

    #[test]
    fn round_trip_parallel_iter_through_full_comprehension_text() {
        roundtrip_comprehension_text("(x, y) in (fib(5), pow2(5))");
        roundtrip_comprehension_text("(x, y) in zip_truncate(fib(8), pow2(4))");
        roundtrip_comprehension_text("(x, y) in (fib(4), pow2(4)), z in 1..3 order extrema/1");
    }

    #[test]
    fn parse_clause_parallel_zip_truncate_mode() {
        use super::super::clause_ast::{ClauseSource, ZipMode};
        let c = parse_clause("(x, y) in zip_truncate(1..10, fib(8))").unwrap();
        match &c.source {
            ClauseSource::Parallel { mode, exprs } => {
                assert_eq!(*mode, ZipMode::Truncate);
                assert_eq!(exprs, &vec!["1..10".to_string(), "fib(8)".to_string()]);
            }
            _ => panic!("expected Parallel source, got {:?}", c.source),
        }
    }

    #[test]
    fn parse_clause_parallel_zip_cycle_mode() {
        use super::super::clause_ast::{ClauseSource, ZipMode};
        let c = parse_clause("(x, y) in zip_cycle(1..10, 100..1000..100)").unwrap();
        match &c.source {
            ClauseSource::Parallel { mode, .. } => {
                assert_eq!(*mode, ZipMode::Cycle);
            }
            _ => panic!("expected Parallel source"),
        }
    }

    #[test]
    fn parse_clause_parallel_default_mode_is_strict() {
        use super::super::clause_ast::{ClauseSource, ZipMode};
        let c = parse_clause("(x, y) in (1..10, 100..1000..100)").unwrap();
        match &c.source {
            ClauseSource::Parallel { mode, .. } => {
                assert_eq!(*mode, ZipMode::Strict);
            }
            _ => panic!("expected Parallel source"),
        }
    }

    /// A seed is a knob of the seeded strategies alone
    /// (comprehension_forms.md §3.6): `shuffle` and `lhs` carry it,
    /// and naming one on any other strategy is an error, not silence.
    #[test]
    fn a_seed_belongs_to_shuffle_and_lhs() {
        match parse_order_spec("shuffle(count=3, seed=42)").unwrap() {
            TraversalOrder::Shuffle {
                count: Some(3),
                seed: Some(42),
            } => {}
            other => panic!("expected Shuffle count=3 seed=42, got {other:?}"),
        }
        match parse_order_spec("lhs(seed=7)").unwrap() {
            TraversalOrder::Lhs {
                count: None,
                seed: Some(7),
            } => {}
            other => panic!("expected Lhs seed=7, got {other:?}"),
        }
        let err = parse_order_spec("halton(count=4, seed=1)").unwrap_err();
        assert!(err.contains("takes no seed"), "{err}");
        let err = parse_order_spec("space_filling(sobol, count=4, seed=1)").unwrap_err();
        assert!(err.contains("takes no seed"), "{err}");
        match parse_order_spec("space_filling(lhs, count=2, seed=3)").unwrap() {
            TraversalOrder::Lhs {
                count: Some(2),
                seed: Some(3),
            } => {}
            other => panic!("expected Lhs count=2 seed=3, got {other:?}"),
        }
    }

    /// Every argument of a keyword-form order is read or refused: an
    /// extra positional argument, a duplicate keyword, and a seed beside
    /// a strategy that reads none are each an error, whatever else the
    /// arguments hold (polydat_grammar.md §16.2).
    #[test]
    fn every_order_argument_is_read_or_refused() {
        for (spec, says) in [
            ("space_filling(halton, 2)", "found another, '2'"),
            (
                "space_filling(halton, lhs, seed=3, count=2)",
                "found another, 'lhs'",
            ),
            ("space_filling(halton, seed=3)", "takes no seed"),
            ("space_filling(count=2)", "missing strategy name"),
            (
                "halton(count=2, count=9)",
                "'count' is given more than once",
            ),
            ("lhs(seed=1, seed=1)", "'seed' is given more than once"),
            (
                "shells(depth=1, depth=2)",
                "'depth' is given more than once",
            ),
            ("halton(2)", "takes no positional argument '2'"),
            ("halton(=2)", "has no name"),
            (
                "halton(\"lhs\", count=2)",
                "takes no positional argument 'lhs'",
            ),
        ] {
            let err = parse_order_spec(spec).expect_err(spec);
            assert!(err.contains(says), "`{spec}`: {err}");
        }
    }

    /// Every splitter of comprehension text reads a string literal by
    /// one rule, the expression grammar's: a keyword, a comma, a
    /// bracket or an escaped quote inside a string splits nothing.
    #[test]
    fn a_string_hides_keywords_commas_and_brackets_from_every_split() {
        let (head, filter) = split_at_where(r#"w in "a where b""#);
        assert_eq!((head.as_str(), filter), (r#"w in "a where b""#, None));
        let (head, order) = split_at_order(r#"w in "x", "a order lex/1""#);
        assert_eq!(
            (head.as_str(), order),
            (r#"w in "x", "a order lex/1""#, None)
        );
        assert_eq!(
            split_respecting_parens(r#"w in "a, b in c", k in 1..3"#),
            vec![r#"w in "a, b in c""#.to_string(), " k in 1..3".to_string()]
        );
        let (head, filter) = split_at_where(r#"w in a where {w} != "x\" where \"y""#);
        assert_eq!(head, "w in a");
        assert_eq!(filter.as_deref(), Some(r#"{w} != "x\" where \"y""#));
        let clause = parse_clause(r#"w in " in ""#).unwrap();
        assert_eq!(clause.vars, vec!["w".to_string()]);
        let clause = parse_clause(r#"(a, b) in ("x, )", [1, 2])"#).unwrap();
        assert_eq!(clause.vars, vec!["a".to_string(), "b".to_string()]);
    }

    /// Non-ASCII text in any position splits at character boundaries:
    /// nothing in the parser slices inside a multi-byte character.
    #[test]
    fn non_ascii_text_parses_without_a_panic() {
        for text in [
            r#"w in ["é", "b"]"#,
            r#"w in "é where ü""#,
            "w in é, ü where {w} != \"ß\" order lex/1",
            r#"w in ["é"] order lhs(seed=1)"#,
            r#"(a, b) in (["é"], ["ü"])"#,
        ] {
            let _ = parse_comprehension_text(text);
            let _ = crate::comprehension::spec::parse_comprehension_algebra(text);
        }
    }
}

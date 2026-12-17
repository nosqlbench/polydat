// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! AST → `.polydat` source pretty-printer.
//!
//! The printer gives a compiled `for` body its source text for
//! diagnostics (`pp_file`), re-emits rewritten expressions in
//! module inlining and tile lowering (`pp_expr`), and prints
//! expressions in `polydat explain`. The runtime compiles from the
//! AST; the printer is a faithful AST → source round-trip beside it.
//!
//! ## Round-trip contract
//!
//! For every `Statement`/`Expr` produced by the parser,
//! `pp_statement` / `pp_expr` produces source text that re-parses
//! into a semantically equivalent AST. "Semantically equivalent"
//! means same node types and identical inner data (modulo
//! `Span`s, which capture parser position and are not preserved
//! across re-parse).
//!
//! ## Precedence and parens
//!
//! `BinOp` expressions are emitted with parens around the whole
//! expression. This is uniformly safe — re-parsing produces the
//! same tree structure — at the cost of extra parens. The output
//! is the canonical spelling; the parens are uniform for round-trip
//! safety.

use crate::ast::{
    Arg, BinOpKind, Binding, BindingModifier, CallExpr, CursorDecl, Expr, ExternPort, ForStmt,
    ModuleDef, PolydatFile, Statement, TileBodyKind, TileDef, TileOptions, WireModifier,
};

/// Pretty-print a full file: every statement, separated by
/// newlines.
pub fn pp_file(file: &PolydatFile) -> String {
    let mut out = String::new();
    for stmt in &file.statements {
        out.push_str(&pp_statement(stmt));
        out.push('\n');
    }
    out
}

/// Pretty-print a top-level statement.
pub fn pp_statement(stmt: &Statement) -> String {
    match stmt {
        Statement::InputDecl(d) => match &d.ty {
            Some(ty) => format!("input {}: {}", d.name, ty),
            None => format!("input {}", d.name),
        },
        Statement::Binding(b) => pp_binding(b),
        Statement::ModuleDef(m) => pp_module_def(m),
        Statement::ExternPort(p) => pp_extern_port(p),
        Statement::Cursor(c) => pp_cursor(c),
        Statement::Pragma { name, .. } => format!("pragma {name}"),
        Statement::For(f) => pp_for_stmt(f, 0),
        Statement::Tile(t) => pp_tile(t),
        Statement::TypeDef(t) => {
            format!("type {} := {}", t.name, t.ty.to_text())
        }
    }
}

fn pp_tile(t: &TileDef) -> String {
    let mut out = format!("tile {}", t.name);
    if let Some(enc) = &t.encoding {
        out.push_str(&format!(" : {enc}"));
    }
    let defaults = TileOptions::default();
    let mut opts = Vec::new();
    if t.options.open != defaults.open || t.options.close != defaults.close {
        opts.push(format!(
            "delims \"{}\" \"{}\"",
            escape_string(&t.options.open),
            escape_string(&t.options.close)
        ));
    }
    if t.options.sigil != defaults.sigil {
        opts.push(format!("sigil \"{}\"", escape_string(&t.options.sigil)));
    }
    if t.options.strict {
        opts.push("strict".to_string());
    }
    if t.options.in_string {
        opts.push("instring".to_string());
    }
    if !opts.is_empty() {
        out.push_str(&format!(" ({})", opts.join(", ")));
    }
    // A tile binds a wire: `:=` precedes every body form.
    match t.body_kind {
        TileBodyKind::Block => {
            out.push_str(" := ");
            out.push_str(&t.body_text());
        }
        TileBodyKind::Heredoc => {
            out.push_str(" := <<<\n");
            out.push_str(&t.body_text());
            out.push_str("\n>>>");
        }
        TileBodyKind::Literal => {
            out.push_str(&format!(" := \"{}\"", escape_string(&t.body_text())))
        }
    }
    out
}

fn pp_for_stmt(f: &ForStmt, indent: usize) -> String {
    let pad = "    ".repeat(indent + 1);
    let mut body = String::new();
    for s in &f.body {
        body.push_str(&pad);
        body.push_str(&match s {
            Statement::For(inner) => pp_for_stmt(inner, indent + 1),
            other => pp_statement(other),
        });
        body.push('\n');
    }
    format!(
        "for {} {{\n{}{}}}",
        f.source.to_text(),
        body,
        "    ".repeat(indent)
    )
}

/// Pretty-print an expression. Always emits parens around
/// `BinOp` for round-trip safety.
pub fn pp_expr(expr: &Expr) -> String {
    match expr {
        Expr::Ident(name, _) => name.clone(),
        Expr::IntLit(v, _) => v.to_string(),
        Expr::FloatLit(v, _) => format_float(*v),
        // Text the parser would read a placeholder or an escaped brace
        // in is written with its braces doubled, which reads back as
        // the same text (polydat_grammar.md §9).
        Expr::StringLit(s, _) if !crate::parser::string_text_round_trips(s) => {
            format!("\"{}\"", escape_string(&crate::parser::escape_braces(s)))
        }
        Expr::StringLit(s, _) => format!("\"{}\"", escape_string(s)),
        Expr::BoolLit(b, _) => b.to_string(),
        Expr::ArrayLit(elts, _) => {
            let parts: Vec<String> = elts.iter().map(pp_list_item).collect();
            format!("[{}]", parts.join(", "))
        }
        Expr::Call(c) => pp_call(c),
        Expr::BinOp(lhs, op, rhs) => {
            format!(
                "({} {} {})",
                pp_operand(lhs),
                pp_binop(*op),
                pp_operand(rhs)
            )
        }
        Expr::UnaryNeg(e, _) => format!("(-{})", pp_operand(e)),
        Expr::UnaryBitNot(e, _) => format!("(!{})", pp_operand(e)),
        Expr::FieldAccess { source, field, .. } => format!("{source}.{field}"),
        Expr::Cast(e, ty, _) => format!("({} as {})", pp_operand(e), ty.to_keyword()),
        Expr::For(source) => format!("for {}", source.to_text()),
        Expr::Member { base, member, .. } => format!("{}.{member}", pp_operand(base)),
        Expr::Hole { alias: None, .. } => "_".to_string(),
        Expr::Hole {
            alias: Some(alias), ..
        } => format!("_ as {alias}"),
    }
}

/// An operand of an operator, a cast or a member access: a `for`
/// expression in parentheses, since its comprehension text runs to the
/// end of the line and would take in the rest of the expression
/// (`(for k in 0..5) / 6` printed bare reads `/ 6` as part of its
/// order), and any other expression as [`pp_expr`] writes it.
fn pp_operand(expr: &Expr) -> String {
    match expr {
        Expr::For(_) => format!("({})", pp_expr(expr)),
        _ => pp_expr(expr),
    }
}

fn pp_binding(b: &Binding) -> String {
    let mut target = if b.targets.len() == 1 {
        b.targets[0].clone()
    } else {
        format!("({})", b.targets.join(", "))
    };
    // `shared name: type := …` — cell type annotation
    // (scope_model.md §"Type stability").
    if let Some(ty) = &b.type_annotation {
        target = format!("{target}: {ty}");
    }
    let prefix = pp_modifier_prefix(b.modifier);
    if prefix.is_empty() {
        format!("{} := {}", target, pp_expr(&b.value))
    } else {
        format!("{} {} := {}", prefix, target, pp_expr(&b.value))
    }
}

fn pp_extern_port(p: &ExternPort) -> String {
    if let Some(default) = &p.default {
        format!("extern {}: {} = {}", p.name, p.typ, pp_expr(default))
    } else {
        format!("extern {}: {}", p.name, p.typ)
    }
}

fn pp_cursor(c: &CursorDecl) -> String {
    let mut out = format!("cursor {} = {}", c.name, pp_expr(&c.constructor));
    if let Some(over) = &c.over {
        out.push_str(" over ");
        out.push_str(&pp_expr(over));
    }
    out
}

fn pp_module_def(m: &ModuleDef) -> String {
    let params: Vec<String> = m
        .params
        .iter()
        .map(|p| format!("{}: {}", p.name, p.typ))
        .collect();
    let outputs: Vec<String> = m
        .outputs
        .iter()
        .map(|p| format!("{}: {}", p.name, p.typ))
        .collect();
    let mut body = String::new();
    for s in &m.body {
        body.push_str("    ");
        body.push_str(&pp_statement(s));
        body.push('\n');
    }
    format!(
        "{}({}) -> ({}) := {{\n{}}}",
        m.name,
        params.join(", "),
        outputs.join(", "),
        body
    )
}

fn pp_call(c: &CallExpr) -> String {
    let args: Vec<String> = c.args.iter().map(pp_arg).collect();
    format!("{}({})", c.func, args.join(", "))
}

fn pp_arg(arg: &Arg) -> String {
    match arg {
        Arg::Positional(e) => pp_list_item(e),
        Arg::Named(name, e) => format!("{}: {}", name, pp_list_item(e)),
    }
}

/// An item of a list, a call's argument or a list literal's element: a
/// `for` expression whose text the lexer would end early as an item,
/// at a comma that begins no further clause (a bare list source,
/// `k in 1, 2`, polydat_grammar.md §16.1), in parentheses, which group
/// and open no list; every other expression as [`pp_expr`] writes it.
fn pp_list_item(expr: &Expr) -> String {
    let Expr::For(source) = expr else {
        return pp_expr(expr);
    };
    let text = source.to_text();
    let as_item = crate::lexer::lex(&format!("f(for {text}, 0)")).is_ok_and(|tokens| {
        tokens
            .iter()
            .any(|t| matches!(&t.kind, crate::lexer::TokenKind::For(t) if *t == text))
    });
    if as_item {
        pp_expr(expr)
    } else {
        format!("({})", pp_expr(expr))
    }
}

fn pp_modifier_prefix(m: BindingModifier) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if m.has(WireModifier::Const) {
        parts.push("const");
    }
    if m.has(WireModifier::Shared) {
        parts.push("shared");
    }
    if m.has(WireModifier::Volatile) {
        parts.push("volatile");
    }
    parts.join(" ")
}

fn pp_binop(op: BinOpKind) -> &'static str {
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

fn escape_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

fn format_float(v: f64) -> String {
    if v.is_finite() && v == v.trunc() && v.abs() < 1e18 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{lexer, parser};

    fn parse(src: &str) -> PolydatFile {
        let tokens = lexer::lex(src).expect("lex");
        parser::parse(tokens).expect("parse")
    }

    fn round_trip(src: &str) {
        let ast1 = parse(src);
        let printed = pp_file(&ast1);
        let ast2 = parse(&printed);
        let printed2 = pp_file(&ast2);
        assert_eq!(
            printed, printed2,
            "second-pass print should be idempotent.\n\
             original source:\n{src}\n\n\
             first print:\n{printed}\n\n\
             second print:\n{printed2}"
        );
    }

    /// A string list item that the comprehension text would read
    /// differently written bare (`#` begins a comment in a program) is
    /// printed quoted, so the program reads back to the same tree.
    #[test]
    fn round_trip_a_list_of_strings_a_program_reads_specially() {
        for item in [
            "a#", "x-y", "1a", "a;b", "a$b", "a.b", "a:b", "naïve", "k_1",
        ] {
            let src = format!("input cycle: u64\nfor k in [\"{item}\", \"b\"] {{\n  z := k\n}}\n");
            let ast1 = parse(&src);
            let printed = pp_file(&ast1);
            let ast2 = parse(&printed);
            assert_eq!(pp_file(&ast2), printed, "{item}: {printed}");
            assert!(printed.contains(item), "{item} was lost: {printed}");
        }
    }

    /// The tile superfuzzer's mutants whose printed form did not parse,
    /// each the tile as the mutant wrote it: a header that is a union of
    /// repeated names, whose bracketed form `[ for …` holds the tile's
    /// open delimiter `[ `; static text `@if` before a block's `}`, which
    /// a blank before the brace made a directive; and bare lists whose
    /// elements are no words (`#for k in b`, `j in`), which are no lists
    /// (comprehension_forms.md §3.1.4) and were printed as lists of
    /// quoted strings. Each prints to a text that parses to the same
    /// tile and prints to itself, or is refused as it was written.
    #[test]
    fn tile_mutants_print_back_to_what_was_parsed() {
        let printed_back = [
            "tile t : text (delims \"[ \" \"]]\", sigil \"%%\", strict) := <<<\n%%for k in a, j in 1..3, k in b, j in 5..7 {a,b,c a,b,c \"key\":  [[[[lit [[shuffle(cycle, size: late_n) | x!]]%%for k in a, j in 1..3, k in b, j in 5..7 {[[shuffle(cycle, size: late_n) | x!]]a,b,c tail  [[[[lit }}a,b,c \"b,c \"key\":  [[[[lit [[shuffle(cycle, size: late_n) | x!]]\n>>>\n",
            "tile t : csv (delims \"<<\" \">>\", instring) := \"INSERT INTO t plain a,b,c <<shuffle(cycle, size: late_n)!>>@if cond_nan {INSERT INTO t <<shuffle(cycle, size: late_n)!>>@if unset {INSERT INTO t plain café ü 日本 <<shuffle(cycle, size: late_n)!>>} @else {<<shuffle(cycle, size: late_n)!>>INSERT INTO t }} @else {<<shuffle(cycle, size: late_n)!>>@if} cond_bf {INSERT INTO t <<shuffle(cycle, size: late_n)!>>} @else {<<shuffle(cycle, size: late_n)!>>INSERT INTO t }INSERT INTO t x=1; 50% off }\"\n",
            "tile t : json (delims \"$(\" \")\", strict, instring) := { \"s0\": \"a,b,c \", \"h1\": $(if x > 1 { 1 } else { 2 }: f64 | .3!), \"d2\": [ @for [ for k in a, #for k in b ] { { \"d0\": [ @for [ for k in a, for k in b ] { { \"s0\": \"a,b,c a,b,c INSERT INTO t \", \"h1\": $(if x > 1 { 1 } else { 2 }: f64 | .3!) } } ], \"s1\": \"a,b,c 50% off \", \"h2\": $(if x > 1 { 1 } else { 2 }: f64 | .3!) } } ] }\n",
            "tile t : json (delims \"{{\" \"}}\", sigil \"::\", strict, instring) := { ::for k in a, j in, j in b {plain café ü 日本 {{limit: bool | .2!}}}plain plain {{limit: bool | .2!}} }\n",
        ];
        for src in printed_back {
            let Ok(first) = lexer::lex(src).and_then(parser::parse) else {
                continue;
            };
            let printed = pp_file(&first);
            let again = lexer::lex(&printed)
                .and_then(parser::parse)
                .unwrap_or_else(|e| panic!("{e}\n  source:\n{src}\n  printed:\n{printed}"));
            assert_eq!(pp_file(&again), printed, "{src}");
            assert_eq!(again.statements.len(), first.statements.len(), "{printed}");
        }
        // The union's header is written with its brackets tight, so the
        // delimiter `[ ` is in no header.
        let printed = pp_file(&parse(printed_back[0]));
        assert!(
            printed.contains("%%for [for k in a, j in 1..3, for k in b, j in 5..7] {"),
            "{printed}"
        );
    }

    /// A `for` expression that is an operand is printed in parentheses,
    /// so the rest of the expression does not read as its order's count.
    #[test]
    fn round_trip_a_for_expression_as_an_operand() {
        for src in [
            "s := for k in 0..5 order lex/6\n/6\n",
            "s := (for k in 0..5 order lex/6) + 1\n",
            "s := (for k in 0..5) as u64\n",
        ] {
            let ast1 = parse(src);
            let printed = pp_file(&ast1);
            let ast2 = parse(&printed);
            assert_eq!(ast2.statements.len(), ast1.statements.len(), "{printed}");
            assert_eq!(pp_file(&ast2), printed, "{src}");
            assert!(printed.contains("(for k in 0..5"), "{printed}");
        }
    }

    #[test]
    fn round_trip_simple_const() {
        round_trip("const x := 42\n");
    }

    #[test]
    fn round_trip_string_const() {
        round_trip("const dataset := \"sift1m\"\n");
    }

    #[test]
    fn round_trip_init_binding() {
        round_trip("const prebuffer := dataset_prebuffer(\"example\")\n");
    }

    #[test]
    fn round_trip_function_call() {
        round_trip("ratio := mod(cycle, 100)\n");
    }

    #[test]
    fn round_trip_named_args() {
        round_trip("v := dist_normal(mean: 72.0, stddev: 5.0)\n");
    }

    #[test]
    fn round_trip_binop() {
        round_trip("y := (x + 1)\n");
    }

    #[test]
    fn round_trip_inputs() {
        round_trip("input (cycle: u64, thread: u64)\n");
    }

    #[test]
    fn round_trip_extern() {
        round_trip("extern dataset: str\n");
    }

    #[test]
    fn round_trip_tuple_destructure() {
        round_trip("(a, b) := unpack(cycle)\n");
    }

    #[test]
    fn round_trip_workload_typical() {
        // Mirrors the shape of full_cql_vector workload bindings.
        let src = "\
const dataset := \"sift1m\"
const prefix := \"vec_default\"
profiles := matching_profiles(dataset, prefix)
table := first(profiles)
";
        round_trip(src);
    }

    #[test]
    fn round_trip_string_escapes() {
        round_trip("const s := \"hello \\\"world\\\"\"\n");
    }

    #[test]
    fn round_trip_array_literal() {
        round_trip("const weights := [60.0, 20.0, 15.0, 5.0]\n");
    }

    #[test]
    fn round_trip_cursor() {
        round_trip("cursor users = range(0, 1000000)\n");
    }

    #[test]
    fn round_trip_cursor_with_over() {
        // The `over <expr>` partition clause (cursor_partitions.md §7.2) must survive
        // projection — pp_cursor emits it so over-bearing cursors
        // round-trip faithfully.
        round_trip("cursor q = range(0, 100) over p\n");
    }

    #[test]
    fn pp_cursor_emits_over_clause() {
        let ast = parse("cursor q = range(0, 100) over p\n");
        let printed = pp_file(&ast);
        assert!(
            printed.contains(" over p"),
            "projected cursor must retain its `over` clause, got:\n{printed}"
        );
    }
}

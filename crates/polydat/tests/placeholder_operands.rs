// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A placeholder that is a whole operand reads the value its name is
//! bound to, with its type, as the bare name does
//! (comprehension_forms.md §3.1.5).
//!
//! The operand is a whole source (`x in {name}`, `x in {a_{b}}`), a
//! whole list element (`[{name}]`), or a whole operand of a predicate's
//! expression (`f({name}, 1)`). A placeholder that is part of a larger
//! token, or inside a quoted string, substitutes text. Every case is
//! held on each engine and by every traversal evaluator.

use polydat::ast::Value;
use polydat::iteration::comprehension::Comprehension;
use polydat::iteration::comprehension::runtime::{
    evaluate_for_iteration_materialized_with_none_reads, evaluate_for_iteration_reported,
    evaluate_for_iteration_with_none_reads, evaluate_indexed,
};
use polydat::iteration::comprehension::spec::parse_comprehension_algebra;
use polydat::kernel::interp::KernelLookup;
use polydat::{Engine, JitMode, Provenance};

/// Values whose text reads as another type when it is written into
/// source: `30m` is 0.03 with the milli suffix, `7` is an integer, and
/// `1, 2` is two tokens.
const SCOPE: &str = "extern load_timeout_1m: str = \"30m\"\n\
                     extern load_timeout_10m: str = \"2.5h\"\n\
                     extern digits: str = \"7\"\n\
                     extern pair: str = \"1, 2\"\n\
                     extern select_sizes: str = \"^(1m)$\"\n\
                     extern braces: str = \"a{{b}}\\\"c\"\n\
                     extern whole: f64 = 3.0\n\
                     extern count: u64 = 4\n";

fn engines() -> Vec<Engine> {
    let mut engines = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Closures(Provenance::Auto),
    ];
    if cfg!(feature = "jit") {
        engines.push(Engine::Native(Provenance::Auto));
        engines.push(Engine::PureNative(Provenance::PushPull));
    }
    engines
}

fn parse(text: &str) -> Comprehension {
    parse_comprehension_algebra(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// What `text` yields in [`SCOPE`]: the same tuples on every engine and
/// from every traversal evaluator, with no name read as None.
fn tuples(text: &str) -> Vec<Vec<(String, Value)>> {
    let ast = parse(text);
    let mut all = Vec::new();
    for engine in engines() {
        let options = polydat::dsl::compile::CompileOptions::default();
        let kernel =
            polydat::dsl::compile::compile_polydat_with_engine(SCOPE, engine, &options, None)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let scope = KernelLookup::new(kernel.as_ref());
        let what = format!("{engine}: {text}");
        let (reported, none_reads) = evaluate_for_iteration_with_none_reads(&ast, &scope)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        for (i, _) in reported.clauses.iter().enumerate() {
            assert!(none_reads.clause(i).is_empty(), "{what}: {none_reads:?}");
        }
        let (materialized, _) = evaluate_for_iteration_materialized_with_none_reads(&ast, &scope)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(reported.tuples, materialized.tuples, "{what}");
        let plain =
            evaluate_for_iteration_reported(&ast, &scope).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(plain.tuples, reported.tuples, "{what}");
        let indexed = evaluate_indexed(&ast, &scope).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(indexed.to_vec(), reported.tuples, "{what}");
        all.push(reported.tuples);
    }
    let first = all.remove(0);
    for other in all {
        assert_eq!(other, first, "{text}: the engines agree");
    }
    first
}

/// The values one element takes, in order.
fn column(text: &str, name: &str) -> Vec<Value> {
    tuples(text)
        .into_iter()
        .map(|t| {
            t.into_iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!("{text}: no element {name}"))
                .1
        })
        .collect()
}

fn text(s: &str) -> Value {
    Value::Str(s.into())
}

/// A placeholder that is the whole source yields what the bare name
/// yields, for every type of value: a string whose text reads as a
/// number stays the string.
#[test]
fn a_whole_source_placeholder_reads_what_the_bare_name_reads() {
    for name in [
        "load_timeout_1m",
        "load_timeout_10m",
        "digits",
        "pair",
        "whole",
        "count",
    ] {
        assert_eq!(
            column(&format!("x in {{{name}}}"), "x"),
            column(&format!("x in {name}"), "x"),
            "{name}"
        );
    }
    assert_eq!(column("x in {load_timeout_1m}", "x"), [text("30m")]);
    assert_eq!(column("x in {whole}", "x"), [Value::F64(3.0)]);
    assert_eq!(column("x in {count}", "x"), [Value::U64(4)]);
    // A string source still strips into its tokens, as the bare name's
    // does: that is the string's iteration interior, not a re-reading.
    assert_eq!(column("x in {pair}", "x"), [Value::U64(1), Value::U64(2)]);
}

/// A composed name, which has no bare form, composes its text from its
/// leaves and is then read as a reference: both strings stay strings.
#[test]
fn a_composed_name_is_read_as_a_reference() {
    let src = "size in [\"1m\", \"10m\"], lt in {load_timeout_{size}}";
    assert_eq!(column(src, "lt"), [text("30m"), text("2.5h")]);
    let src = "size in [\"1m\", \"10m\"], lt in [{load_timeout_{size}}]";
    assert_eq!(column(src, "lt"), [text("30m"), text("2.5h")]);
}

/// A list element that is a whole placeholder is the value, whole, as a
/// bare element is; with a spread it peels as the bare element does.
#[test]
fn a_whole_list_element_placeholder_reads_the_value() {
    for name in ["load_timeout_1m", "digits", "pair", "whole", "count"] {
        assert_eq!(
            column(&format!("x in [{{{name}}}]"), "x"),
            column(&format!("x in [{name}]"), "x"),
            "{name}"
        );
        assert_eq!(
            column(&format!("x in [{{{name}}}, 9]"), "x"),
            column(&format!("x in [{name}, 9]"), "x"),
            "{name}"
        );
    }
    assert_eq!(column("x in [{pair}]", "x"), [text("1, 2")]);
    assert_eq!(column("x in [{digits}]", "x"), [text("7")]);
    assert_eq!(
        column("x in [{pair}..., {digits}]", "x"),
        [Value::U64(1), Value::U64(2), text("7")]
    );
}

/// A placeholder that is part of a larger token substitutes text, in a
/// source and in a list element, and so does one inside a quoted
/// source, whichever the quote kind.
#[test]
fn a_placeholder_inside_a_token_or_a_quoted_string_substitutes_text() {
    assert_eq!(
        column("size in [\"1m\"], t in 'x_{size}'", "t"),
        [text("x_1m")]
    );
    assert_eq!(
        column("size in [\"1m\"], t in 'a_{size}, b_{size}'", "t"),
        [text("a_1m, b_1m")]
    );
    assert_eq!(
        column("size in [\"1m\"], t in \"a_{size}, b_{size}\"", "t"),
        [text("a_1m"), text("b_1m")]
    );
    assert_eq!(
        column("size in [\"1m\"], t in '{load_timeout_{size}}'", "t"),
        [text("30m")]
    );
    assert_eq!(
        column("size in [\"1m\"], t in pre_{size}", "t"),
        [text("pre_1m")]
    );
    assert_eq!(
        column("size in [\"1m\"], t in [\"x_{size}\", {digits}]", "t"),
        [text("x_1m"), text("7")]
    );
}

/// In a predicate's expression a whole operand is the value it reads:
/// a string argument is a string, so the call tests it, where its text
/// written bare read as a number and kept no tuple.
#[test]
fn a_whole_predicate_operand_reads_the_value() {
    let sizes = "size in [\"1m\", \"10m\"]";
    let kept = |predicate: &str| column(&format!("{sizes} where {predicate}"), "size");
    assert_eq!(kept("{size} == \"1m\""), [text("1m")]);
    assert_eq!(kept("regex_match({size}, \"^(1m)$\")"), [text("1m")]);
    assert_eq!(kept("regex_match({size}, {select_sizes})"), [text("1m")]);
    assert_eq!(
        kept("regex_match(\"{size}\", \"{select_sizes}\")"),
        [text("1m")]
    );
    assert_eq!(
        kept("str_eq({load_timeout_{size}}, \"2.5h\")"),
        [text("10m")]
    );
    assert_eq!(kept("!str_eq({size}, \"1m\")"), [text("10m")]);
    // A string holding quotes and braces is read back as itself.
    assert_eq!(kept("str_eq({braces}, {braces})").len(), 2);
    assert_eq!(kept("str_eq({braces}, \"a\")").len(), 0);
    // Numbers are read as before.
    assert_eq!(
        column("n in [1, 2] where u64_add({n}, 1) == 3", "n"),
        [Value::U64(2)]
    );
    assert_eq!(
        column("n in [1, 2] where {n} + {count} == 6", "n"),
        [Value::U64(2)]
    );
}

/// The parser hands a quoted source that holds a placeholder to the
/// run time, and one that holds none is a literal as before.
#[test]
fn a_quoted_source_with_a_placeholder_is_evaluated_at_run_time() {
    use polydat::iteration::comprehension::source::Source;
    let source = |text: &str| match parse(&format!("t in {text}")) {
        Comprehension::Clause { source, .. } => source,
        other => panic!("{text}: {other:?}"),
    };
    assert!(matches!(source("'x_{size}'"), Source::Generator { .. }));
    assert!(matches!(
        source("\"a_{x}, b_{x}\""),
        Source::Generator { .. }
    ));
    assert!(matches!(source("'plain'"), Source::Literal { .. }));
    assert!(matches!(source("\"a, b\""), Source::Literal { .. }));
    assert!(matches!(source("'a}b'"), Source::Literal { .. }));
    // An escaped brace is written as the brace, with or without a
    // placeholder beside it.
    assert!(matches!(
        source("'\\{literal\\}'"),
        Source::Generator { .. }
    ));
    assert_eq!(column("x in '\\{literal\\}'", "x"), [text("{literal}")]);
    assert_eq!(column("x in 'a_\\{b\\}_{count}'", "x"), [text("a_{b}_4")]);
    assert_eq!(column("x in 'a}b'", "x"), [text("a}b")]);
}

/// A source computed from a value is written with the placeholder as
/// part of the source: a generator's argument substitutes text.
#[test]
fn a_placeholder_that_is_a_source_call_argument_substitutes_text() {
    assert_eq!(
        column("x in fib({count})", "x"),
        [Value::U64(1), Value::U64(1), Value::U64(2), Value::U64(3)]
    );
}

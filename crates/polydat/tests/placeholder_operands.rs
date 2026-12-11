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
use polydat::iteration::comprehension::runtime::{
    evaluate_for_iteration_materialized_with_none_reads, evaluate_for_iteration_reported,
    evaluate_for_iteration_with_none_reads, evaluate_indexed,
};
use polydat::iteration::comprehension::spec::parse_comprehension_algebra;
use polydat::iteration::comprehension::surfaces::CompiledComprehension;
use polydat::iteration::comprehension::{
    Comprehension, Mode, NoneRead, Surface, ValidationError, check_names, unresolved_names,
};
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
                     extern lines: str = \"a\\nb\\tc\"\n\
                     extern unset: str\n\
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

/// `ast` validated, as an evaluator takes it.
fn valid(
    ast: &polydat::iteration::comprehension::Comprehension,
) -> polydat::iteration::comprehension::Validated {
    polydat::iteration::comprehension::validate(
        ast,
        polydat::iteration::comprehension::Mode::Permissive,
    )
    .unwrap_or_else(|e| panic!("{ast:?}: {e}"))
}

/// What `text` yields in [`SCOPE`]: the same tuples on every engine and
/// from every traversal evaluator, with no name read as None.
fn tuples(text: &str) -> Vec<Vec<(String, Value)>> {
    let ast = valid(&parse(text));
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

/// What each clause of `text` read as None in [`SCOPE`], with the
/// number of tuples it yielded, on the interpreter.
fn none_reads(text: &str) -> (usize, Vec<Vec<NoneRead>>) {
    let ast = parse(text);
    let options = polydat::dsl::compile::CompileOptions::default();
    let kernel = polydat::dsl::compile::compile_polydat_with_engine(
        SCOPE,
        Engine::Interpreter(JitMode::Off),
        &options,
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let scope = KernelLookup::new(kernel.as_ref());
    let (evaluated, reads) = evaluate_for_iteration_with_none_reads(&valid(&ast), &scope)
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    let per_clause = (0..evaluated.clauses.len())
        .map(|i| reads.clause(i).to_vec())
        .collect();
    (evaluated.tuples.len(), per_clause)
}

/// A whole operand whose name nothing binds, or that holds None, reads
/// None as the bare name does: the source yields nothing, and the read
/// names the name, composed or dotted.
#[test]
fn a_whole_placeholder_that_reads_none_yields_nothing() {
    let unbound = |name: &str| vec![vec![NoneRead::Unbound(name.to_string())]];
    assert_eq!(none_reads("x in {nope}"), (0, unbound("nope")));
    assert_eq!(none_reads("x in [{nope}]"), (0, unbound("nope")));
    assert_eq!(
        none_reads("x in {no.such.path}"),
        (0, unbound("no.such.path"))
    );
    // An extern nothing has set reads None the same way written bare
    // or as a placeholder, as a source and as a list element.
    for name in ["unset", "nope"] {
        let bare = none_reads(&format!("x in {name}"));
        assert_eq!(bare.0, 0, "{name}");
        assert_eq!(none_reads(&format!("x in {{{name}}}")), bare, "{name}");
        assert_eq!(
            none_reads(&format!("x in [{{{name}}}]")),
            none_reads(&format!("x in [{name}]")),
            "{name}"
        );
    }
    let (tuples, reads) = none_reads("size in [\"1m\", \"9m\"], lt in {load_timeout_{size}}");
    assert_eq!(tuples, 1);
    assert_eq!(reads[1], [NoneRead::Unbound("load_timeout_9m".into())]);
    // A predicate operand that reads None keeps no tuple.
    assert_eq!(
        none_reads("size in [\"1m\"] where str_eq({unset}, \"x\")").0,
        0
    );
    assert_eq!(
        none_reads("size in [\"1m\"] where str_eq({nope}, \"x\")").0,
        0
    );
}

/// The spread suffix is `…` or `...`, and either peels a whole
/// placeholder element as it peels a bare one.
#[test]
fn a_spread_placeholder_element_peels_with_either_suffix() {
    let expected = [Value::U64(1), Value::U64(2), text("7")];
    assert_eq!(column("x in [{pair}…, {digits}]", "x"), expected);
    assert_eq!(column("x in [{pair}..., {digits}]", "x"), expected);
    assert_eq!(column("x in [pair…, digits]", "x"), expected);
}

/// A string operand holding a newline and a tab is read back as
/// itself.
#[test]
fn a_string_operand_with_control_characters_is_read_back_whole() {
    let kept = |predicate: &str| column(&format!("n in [1] where {predicate}"), "n").len();
    assert_eq!(kept("str_eq({lines}, {lines})"), 1);
    assert_eq!(kept("str_eq({lines}, \"a\\nb\\tc\")"), 1);
    assert_eq!(kept("str_eq({lines}, \"a\")"), 0);
}

/// A quoted source that holds a placeholder reads a name, so the name
/// check sees it and a stream treats it as any source that reads one:
/// a name nothing binds is refused under strictness and reads None
/// otherwise, and an earlier element needs a traversal. A quoted
/// source with no name to read, and a predicate with a whole operand,
/// run on a stream.
#[test]
fn a_quoted_source_with_a_placeholder_is_a_source_that_reads_a_name() {
    let unbound = parse("t in 'x_{nope}'");
    let reads = unresolved_names(&unbound, Surface::Stream);
    assert_eq!(reads.len(), 1, "{reads:?}");
    assert_eq!(reads[0].name, "nope");
    assert!(check_names(&unbound, Surface::Traversal(&|n| n == "nope")).is_ok());
    assert!(matches!(
        CompiledComprehension::from_ast_with(&unbound, Mode::Strict),
        Err(ValidationError::V3UnresolvedNames { .. })
    ));
    let (compiled, report) = CompiledComprehension::from_ast_with(&unbound, Mode::Permissive)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(report.warnings.len(), 1);
    assert_eq!(compiled.coordinate_stream().count(), 0);

    // An earlier element is bound by a traversal alone.
    let dependent = parse("size in [\"1m\"], t in 'x_{size}'");
    assert!(unresolved_names(&dependent, Surface::Stream).is_empty());
    for mode in [Mode::Strict, Mode::Permissive] {
        assert!(matches!(
            CompiledComprehension::from_ast_with(&dependent, mode),
            Err(ValidationError::ContextRequired { .. })
        ));
    }

    // Nothing to read: a stream runs these.
    for (source, tuples) in [
        ("t in '\\{a\\}_b'", 1),
        ("t in \"a, b\"", 2),
        (
            "size in [\"1m\", \"10m\"] where regex_match({size}, \"^1m$\")",
            1,
        ),
    ] {
        let compiled = CompiledComprehension::from_ast_with(&parse(source), Mode::Strict)
            .unwrap_or_else(|e| panic!("{source}: {e}"))
            .0;
        assert_eq!(compiled.coordinate_stream().count(), tuples, "{source}");
    }
}

/// A source that holds a placeholder renders back as it was written,
/// and the rendering parses to the same comprehension.
#[test]
fn a_placeholder_source_renders_as_written() {
    for source in [
        "size in [\"1m\"], t in 'x_{size}'",
        "size in [\"1m\"], t in \"a_{size}, b_{size}\"",
        "t in '\\{a\\}_b'",
        "x in {load_timeout_1m}",
        "size in [\"1m\"], lt in {load_timeout_{size}}",
        "x in [{pair}…, {digits}]",
        "size in [\"1m\"] where regex_match({size}, \"^1m$\")",
    ] {
        let rendered = parse(source).to_text().expect("a rendering");
        assert_eq!(rendered, source);
        assert_eq!(parse(&rendered).to_text().as_deref(), Some(source));
    }
}

/// Every engine in every provenance mode, for the predicate operand
/// tests: a mode an engine does not have is refused at the build, and
/// [`build_on`] skips it.
fn every_engine() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for mode in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
        Provenance::Auto,
    ] {
        all.push(Engine::Closures(mode));
        if cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
            all.push(Engine::PureNative(mode));
        }
    }
    all
}

/// `src` on `engine`, or `None` for a mode the engine does not have.
fn build_on(src: &str, engine: Engine) -> Option<Box<dyn polydat::Kernel>> {
    let options = polydat::dsl::compile::CompileOptions {
        engine,
        ..polydat::dsl::compile::CompileOptions::default()
    };
    match polydat::dsl::compile::compile_polydat_kernel_with_options(src, &options, None) {
        Ok(k) => Some(k),
        Err(polydat::KernelError::Refused { .. })
            if !matches!(
                engine,
                Engine::Interpreter(_)
                    | Engine::Closures(Provenance::Raw)
                    | Engine::Native(Provenance::Raw)
                    | Engine::PureNative(Provenance::Raw)
            ) =>
        {
            None
        }
        Err(e) => panic!("{engine}: {e}\n{src}"),
    }
}

/// How many tuples of `k in 1, 2` pass `predicate` over the scope `v` of
/// type `ty` holding `value` (written by the host as its type carries
/// it) and the string `want`, on `engine`: through the kernel's own
/// traversal of `for k in 1, 2 where <predicate>`, and through a host's
/// evaluation of the same comprehension over the kernel
/// (`KernelLookup`), which must agree. `None` for a mode the engine does
/// not have.
fn kept_on(engine: Engine, ty: &str, value: &Value, want: &str, predicate: &str) -> Option<usize> {
    let src = format!(
        "input cycle: u64\nextern v: {ty}\nextern want: str\n\
         for k in 1, 2 where {predicate} {{\n    o := k\n}}\n"
    );
    let mut k = build_on(&src, engine)?;
    k.set_input("v", value.clone())
        .unwrap_or_else(|e| panic!("{engine}: {ty} {value:?}: {e}"));
    k.set_input("want", text(want))
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
    let tag = format!("{engine}: {ty} {value:?}: where {predicate}");
    let mut stream = k.traverse(0).unwrap_or_else(|e| panic!("{tag}: {e}"));
    let mut traversed = 0;
    while stream
        .advance()
        .unwrap_or_else(|e| panic!("{tag}: {e}"))
        .is_some()
    {
        traversed += 1;
    }
    let ast = valid(&parse(&format!("k in 1, 2 where {predicate}")));
    let scope = KernelLookup::new(k.as_ref());
    let evaluated = evaluate_indexed(&ast, &scope)
        .unwrap_or_else(|e| panic!("{tag}: {e}"))
        .to_vec()
        .len();
    assert_eq!(traversed, evaluated, "{tag}: traversal and host evaluation");
    Some(traversed)
}

/// A whole operand of a predicate's call reaches the call as the value
/// it reads, of every kind, on every engine in every provenance mode:
/// an infinity, a negative infinity, a NaN and `-0.0` of an `f64` and of
/// an `f32` (read as the `f64` holding its number), a string holding
/// quotes, backslashes or braces, an `i64`, JSON, vectors, a `vec_str`,
/// and bytes. `debug_repr` writes the value it receives, which is
/// compared with the value's own `Debug` form. Most of these have no
/// literal an expression's text could hold.
#[test]
fn every_value_kind_reaches_a_predicate_call_as_itself() {
    use polydat::ast::SliceArc;
    use std::sync::Arc;
    let f32_bits = |x: f32| Value::U64(u64::from(x.to_bits()));
    let json = || {
        Value::Json(Arc::new(
            serde_json::json!({"a": [1, "x\"y", null], "b": {"c": -0.5}}),
        ))
    };
    let vec_str = || {
        Value::VecStr(SliceArc::from_vec(vec![
            Arc::from("a"),
            Arc::from("b\"{c}"),
        ]))
    };
    let bytes = || Value::Bytes(Arc::from(&[0u8, 34, 123, 255][..]));
    // The type, the value the host writes, and the value a reader of
    // the scope reads.
    let cases: Vec<(&str, Value, Value)> = vec![
        ("f64", Value::F64(f64::INFINITY), Value::F64(f64::INFINITY)),
        (
            "f64",
            Value::F64(f64::NEG_INFINITY),
            Value::F64(f64::NEG_INFINITY),
        ),
        ("f64", Value::F64(f64::NAN), Value::F64(f64::NAN)),
        ("f64", Value::F64(-0.0), Value::F64(-0.0)),
        ("f64", Value::F64(1.0e300), Value::F64(1.0e300)),
        ("f32", f32_bits(f32::INFINITY), Value::F64(f64::INFINITY)),
        (
            "f32",
            f32_bits(f32::NEG_INFINITY),
            Value::F64(f64::NEG_INFINITY),
        ),
        ("f32", f32_bits(f32::NAN), Value::F64(f64::NAN)),
        ("f32", f32_bits(-0.0), Value::F64(-0.0)),
        ("str", text("a\"b'c\\d"), text("a\"b'c\\d")),
        ("str", text("x{y}\"z"), text("x{y}\"z")),
        ("str", text("{k}"), text("{k}")),
        ("i64", Value::I64(-5), Value::I64(-5)),
        ("u64", Value::U64(u64::MAX), Value::U64(u64::MAX)),
        ("bool", Value::Bool(false), Value::Bool(false)),
        ("json", json(), json()),
        (
            "vec_f32",
            Value::VecF32(SliceArc::from_vec(vec![1.5, -0.0, f32::INFINITY])),
            Value::VecF32(SliceArc::from_vec(vec![1.5, -0.0, f32::INFINITY])),
        ),
        (
            "vec_f64",
            Value::VecF64(SliceArc::from_vec(vec![f64::NAN, -2.25])),
            Value::VecF64(SliceArc::from_vec(vec![f64::NAN, -2.25])),
        ),
        ("vec_str", vec_str(), vec_str()),
        ("bytes", bytes(), bytes()),
    ];
    for (ty, value, read) in &cases {
        let want = format!("{read:?}");
        for predicate in [
            "debug_repr({v}) == {want}",
            "str_eq(debug_repr({v}), {want})",
        ] {
            for engine in every_engine() {
                if let Some(kept) = kept_on(engine, ty, value, &want, predicate) {
                    assert_eq!(kept, 2, "{engine}: {ty} {value:?} where {predicate}");
                }
            }
        }
    }
}

/// One predicate evaluated over tuples whose operands change, and back,
/// reads each tuple's own values: an operand bound as an input of the
/// expression is written for every evaluation, whatever it held, so a
/// value the expression was evaluated over before is read again, and
/// one it was never evaluated over is read for the first time.
#[test]
fn a_predicate_reads_each_tuple_s_operands_in_turn() {
    use polydat::iteration::comprehension::predicate::CompiledPredicate;
    use polydat::kernel::interp::NoScope;
    let predicate = CompiledPredicate::new("debug_repr({v}) == {want}");
    let scope = NoScope::new();
    let values = [
        Value::I64(-5),
        Value::I64(-6),
        Value::I64(-5),
        Value::Bool(true),
        Value::Bool(false),
        Value::Bool(true),
        Value::I64(i64::MIN),
        Value::U64(3),
        Value::U64(4),
        Value::U64(3),
    ];
    for (i, value) in values.iter().enumerate() {
        let want = format!("{value:?}");
        let other = format!("{:?}", values[(i + 1) % values.len()]);
        for (want, kept) in [(want.clone(), true), (other.clone(), want == other)] {
            let tuple = vec![
                ("v".to_string(), value.clone()),
                ("want".to_string(), text(&want)),
            ];
            assert_eq!(
                predicate.keeps(&tuple, &scope).unwrap(),
                kept,
                "{value:?} against {want}"
            );
        }
    }
}

/// The call of the report, `f64_add({v}, 0.5) > 2` over an infinity,
/// builds and keeps every tuple on every engine, of an `f64` and of an
/// `f32`; over a negative infinity it keeps none, and over a NaN no
/// ordering holds.
#[test]
fn a_call_over_a_non_finite_scope_value_builds_and_evaluates() {
    let f32_bits = |x: f32| Value::U64(u64::from(x.to_bits()));
    for (ty, inf, neg_inf, nan) in [
        (
            "f64",
            Value::F64(f64::INFINITY),
            Value::F64(f64::NEG_INFINITY),
            Value::F64(f64::NAN),
        ),
        (
            "f32",
            f32_bits(f32::INFINITY),
            f32_bits(f32::NEG_INFINITY),
            f32_bits(f32::NAN),
        ),
    ] {
        for engine in every_engine() {
            let kept = |value: &Value, predicate: &str| kept_on(engine, ty, value, "", predicate);
            let Some(n) = kept(&inf, "f64_add({v}, 0.5) > 2") else {
                continue;
            };
            assert_eq!(n, 2, "{engine}: {ty} inf");
            for (value, predicate, expected) in [
                (&neg_inf, "f64_add({v}, 0.5) > 2", 0),
                (&neg_inf, "f64_add({v}, 0.5) < 0", 2),
                (&nan, "f64_add({v}, 0.5) > 2", 0),
                (&nan, "f64_add({v}, 0.5) <= 2", 0),
            ] {
                assert_eq!(
                    kept(value, predicate),
                    Some(expected),
                    "{engine}: {ty} {value:?} where {predicate}"
                );
            }
        }
    }
}

/// A string operand is known when the program is built, so it stands in
/// a constant parameter as the literal it is: the pattern of
/// `regex_match`, holding a quote, a backslash or a brace, is the
/// pattern the scope holds, and the input, a string the scope holds
/// too, is read whole as the wire argument it is. A string the pattern
/// does not match keeps nothing.
#[test]
fn a_string_operand_is_a_constant_argument_as_it_is() {
    for (pattern, input, kept) in [
        ("^a\"b$", "a\"b", 2),
        ("^a\\{b\\}$", "a{b}", 2),
        ("^a\\d{2}$", "a12", 2),
        ("^a\\d{2}$", "a1", 0),
        ("^\\{k\\}$", "{k}", 2),
        ("^\\{k\\}$", "k", 0),
    ] {
        for engine in every_engine() {
            let predicate = "regex_match({want}, {v})";
            let Some(n) = kept_on(engine, "str", &text(pattern), input, predicate) else {
                continue;
            };
            assert_eq!(n, kept, "{engine}: {pattern} over {input}");
        }
    }
}

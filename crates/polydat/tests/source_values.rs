// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! What a comprehension source binds, on every engine
//! (comprehension_forms.md §3.1.3, §3.1.5; for_traversal.md §3.3): its
//! literals read by the expression lexer's rules and typed by the
//! operator families, its ranges stepped by a nonzero step in either
//! direction, and its placeholders that are whole operands bound to the
//! values they read, never spliced in as text. Each case opens the
//! traversal on every engine and reads the element of each activation.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile_polydat_with_engine};
use polydat::{Engine, JitMode, Kernel, Provenance};

fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::PushPull),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::Raw));
        all.push(Engine::Native(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

/// The program over `source`, whose body binds its element `x` to `o`.
fn program(decls: &str, source: &str) -> String {
    format!("input cycle: u64\n{decls}for x in {source} {{\n  o := x\n}}\n")
}

/// The element of each activation of the program's traversal, opened on
/// `engine` with each extern of `set` given its value first; or the
/// build's or the open's error.
fn opened(src: &str, engine: Engine, set: &[(&str, Value)]) -> Result<Vec<Value>, String> {
    let mut k: Box<dyn Kernel> =
        compile_polydat_with_engine(src, engine, &CompileOptions::default(), None)
            .map_err(|e| e.to_string())?;
    for (name, value) in set {
        k.set_input(name, value.clone())
            .map_err(|e| e.to_string())?;
    }
    k.set_inputs(&[0]);
    let stream = k.traverse(0).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for i in 0..stream.len() {
        let mut act = stream.activation_on(i, engine)?;
        out.push(act.cycle(0).pull("o"));
    }
    Ok(out)
}

/// The elements `source` binds, the same on every engine.
fn elements(decls: &str, source: &str, set: &[(&str, Value)]) -> Vec<Value> {
    let src = program(decls, source);
    let mut first: Option<Vec<Value>> = None;
    for engine in engines() {
        let got = opened(&src, engine, set).unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        match &first {
            None => first = Some(got),
            Some(want) => assert_eq!(
                format!("{got:?}"),
                format!("{want:?}"),
                "{engine}: the engines agree\n{src}"
            ),
        }
    }
    first.unwrap_or_default()
}

/// The error `source` gets on every engine, which holds `want`.
fn refused(decls: &str, source: &str, set: &[(&str, Value)], want: &str) {
    let src = program(decls, source);
    for engine in engines() {
        match opened(&src, engine, set) {
            Ok(v) => panic!("{engine}: `{source}` bound {v:?}"),
            Err(e) => assert!(e.contains(want), "{engine}: want `{want}` in: {e}"),
        }
    }
}

fn u(n: u64) -> Value {
    Value::U64(n)
}

fn i(n: i64) -> Value {
    Value::I64(n)
}

fn f(x: f64) -> Value {
    Value::F64(x)
}

fn s(t: &str) -> Value {
    Value::Str(t.into())
}

/// A list's numbers are read as an expression reads them, and the list
/// binds the one type the operator families give its values: a negative
/// literal is the `i64` an expression's `-1` is, and every integer
/// beside it that `i64`; hex and SI literals are numbers; a float makes
/// the list `f64`; a `bool` among integers is `0` or `1`.
#[test]
fn a_list_reads_its_literals_as_an_expression_does() {
    assert_eq!(elements("", "-1, 2", &[]), [i(-1), i(2)]);
    assert_eq!(elements("", "[-1, 2]", &[]), [i(-1), i(2)]);
    assert_eq!(elements("", "-3", &[]), [i(-3)]);
    assert_eq!(
        elements("", "0x10, 1K, 2Mi", &[]),
        [u(16), u(1000), u(2097152)]
    );
    assert_eq!(elements("", "[0x10, 1K]", &[]), [u(16), u(1000)]);
    assert_eq!(elements("", "5m, 1", &[]), [f(0.005), f(1.0)]);
    assert_eq!(elements("", "1.5, -2", &[]), [f(1.5), f(-2.0)]);
    assert_eq!(elements("", "true, 2", &[]), [u(1), u(2)]);
    assert_eq!(
        elements("", "true, false", &[]),
        [Value::Bool(true), Value::Bool(false)]
    );
    assert_eq!(elements("", "a, b", &[]), [s("a"), s("b")]);
    assert_eq!(
        elements("", "18446744073709551615, 1", &[]),
        [u(u64::MAX), u(1)]
    );
    refused(
        "",
        "-1, 18446744073709551615",
        &[],
        "the list holds -1 and 18446744073709551615, and no integer type holds every value of both",
    );
    refused("", "\"a\", 1", &[], "the list mixes str and u64 values");
    refused("", "0x1FFFFFFFFFFFFFFFF, 1", &[], "invalid number literal");
}

/// A range of integer literals is the integers an expression reads: an
/// `i64` range where a value is negative, read from hex and SI bounds,
/// walking down for a negative step, and nothing for a step that runs
/// away from its end. A step of 0 is refused when the program is built,
/// for literal and computed bounds alike.
#[test]
fn a_range_steps_by_a_nonzero_step_in_either_direction() {
    assert_eq!(elements("", "-2..1", &[]), [i(-2), i(-1), i(0)]);
    assert_eq!(elements("", "0xA..0xC", &[]), [u(10), u(11)]);
    assert_eq!(elements("", "1K..=1001", &[]), [u(1000), u(1001)]);
    assert_eq!(
        elements("", "10..0 step -3", &[]),
        [u(10), u(7), u(4), u(1)]
    );
    assert_eq!(elements("", "3..=0 step -1", &[]), [u(3), u(2), u(1), u(0)]);
    assert_eq!(elements("", "1..2..-1", &[]), Vec::<Value>::new());
    assert_eq!(elements("", "1..4 step 2", &[]), [u(1), u(3)]);
    for zero in ["1..4 step 0", "1..4..0", "0.0..1.0 step 0.0"] {
        refused(
            "",
            zero,
            &[],
            "has a step of 0, which never reaches its end",
        );
    }
    refused(
        "extern n: u64 = 3\n",
        "0..{n} step 0",
        &[],
        "has a step of 0, which never reaches its end",
    );
    refused("extern z: u64 = 0\n", "0..3..{z}", &[], "step is zero");
}

/// A predicate's membership list reads its numbers as an expression
/// does, so a hex or SI literal in it is a number.
#[test]
fn a_membership_list_reads_hex_and_si_literals() {
    assert_eq!(
        elements("", "0..4 where {x} in [0x1, 2]", &[]),
        [u(1), u(2)]
    );
    assert_eq!(
        elements("", "0..1002 where {x} in [1K, 3]", &[]),
        [u(3), u(1000)]
    );
    assert_eq!(
        elements("", "-2..2 where {x} in [-1, 1]", &[]),
        [i(-1), i(1)]
    );
}

/// A tile's projection reads its source by the same rules as a `for`.
#[test]
fn a_tile_projection_reads_its_literals_as_a_for_does() {
    let src = "input cycle: u64\ntile t : text := \"@for k in -1, 0x2, 1K sep \\\",\\\" {${k}}\"\n";
    for engine in engines() {
        let mut k = compile_polydat_with_engine(src, engine, &CompileOptions::default(), None)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.set_inputs(&[0]);
        assert_eq!(k.pull("t"), s("-1,2,1000"), "{engine}");
    }
}

const DECLS: &str = "extern n: u64 = 3\n\
                     extern i: i64 = -3\n\
                     extern b: bool = true\n\
                     extern f: f64 = 2.5\n\
                     extern s: str = \"a, b\"\n\
                     extern t: str = \"t\"\n\
                     extern j: json = \"[1,2]\"\n";

/// Every kind of value reaches a source through a placeholder that is a
/// whole operand as itself, on every engine: a `u64` and an `i64` as the
/// generator's count, a range's bound or a list element; a `bool`, a
/// float, a string holding a comma or braces and JSON as list elements,
/// whole; and an argument of the wrong kind is refused naming the value
/// and its type, where its text was read again as source.
#[test]
fn every_value_kind_reaches_a_source_through_a_placeholder() {
    assert_eq!(elements(DECLS, "fib({n})", &[]), [u(1), u(1), u(2)]);
    assert_eq!(elements(DECLS, "0..{n}", &[]), [u(0), u(1), u(2)]);
    assert_eq!(
        elements(DECLS, "{i}..2", &[]),
        [i(-3), i(-2), i(-1), i(0), i(1)]
    );
    assert_eq!(elements(DECLS, "{i} + 1", &[]), [i(-2)]);
    assert_eq!(
        elements(DECLS, "0..({n} * 2) step 2", &[]),
        [u(0), u(2), u(4)]
    );
    assert_eq!(
        elements(DECLS, "[{b}, false]", &[]),
        [Value::Bool(true), Value::Bool(false)]
    );
    assert_eq!(elements(DECLS, "[{f}, 1.0]", &[]), [f(2.5), f(1.0)]);
    assert_eq!(
        elements(DECLS, "0.0..{f} step 1.0", &[]),
        [f(0.0), f(1.0), f(2.0)]
    );
    assert_eq!(elements(DECLS, "[{s}, \"z\"]", &[]), [s("a, b"), s("z")]);
    assert_eq!(
        elements(DECLS, "concat({s}, [\"z\"])", &[]),
        [s("a"), s("b"), s("z")]
    );
    // A string holding a placeholder's syntax is that string, never
    // read again as one.
    assert_eq!(elements(DECLS, "[{t}]", &[("t", s("{n}"))]), [s("{n}")]);
    assert_eq!(
        elements(DECLS, "[{t}, \"z\"]", &[("t", s("x\", \"y"))]),
        [s("x\", \"y"), s("z")]
    );
    assert_eq!(
        elements(DECLS, "take(fib(6), {n})", &[]),
        [u(1), u(1), u(2)]
    );
    assert_eq!(
        format!("{:?}", elements(DECLS, "[{j}]", &[])),
        format!(
            "{:?}",
            [Value::Json(std::sync::Arc::new(serde_json::json!([1, 2])))]
        )
    );
    refused(
        DECLS,
        "fib({b})",
        &[],
        "fib.n: expected non-negative integer, got 'true' (bool)",
    );
    refused(
        DECLS,
        "fib({i})",
        &[],
        "fib.n: expected non-negative integer, got '-3' (i64)",
    );
    refused(
        DECLS,
        "pow2({f})",
        &[],
        "pow2.n: expected non-negative integer, got '2.5' (f64)",
    );
}

/// A float that no literal spells reaches a source as itself: an
/// infinity and a NaN are list elements whole, an expression's operand
/// as they are, and a range's bound that is not finite is refused naming
/// it, where its text was read as a name or looped.
#[test]
fn an_infinity_and_a_nan_reach_a_source_as_themselves() {
    let inf = [("f", f(f64::INFINITY))];
    assert_eq!(
        elements(DECLS, "[{f}, 1.0]", &inf),
        [f(f64::INFINITY), f(1.0)]
    );
    assert_eq!(elements(DECLS, "{f} + 1.0", &inf), [f(f64::INFINITY)]);
    refused(
        DECLS,
        "{f}..2.0",
        &inf,
        "the start inf is not a finite number",
    );
    refused(DECLS, "fib({f})", &inf, "got 'inf' (f64)");
    let nan = [("f", f(f64::NAN))];
    let got = elements(DECLS, "[{f}]", &nan);
    assert!(matches!(got[..], [Value::F64(x)] if x.is_nan()), "{got:?}");
    let got = elements(DECLS, "{f} + 1.0", &nan);
    assert!(matches!(got[..], [Value::F64(x)] if x.is_nan()), "{got:?}");
    refused(DECLS, "0..{f}", &nan, "the end NaN is not a finite number");
}

/// A placeholder that reads an earlier element binds its value per
/// tuple: `y in 0..{x}` over a signed `x` walks the `i64` range of each.
#[test]
fn a_dependent_source_binds_each_tuples_value() {
    let src = "input cycle: u64\nfor x in -1, 2, y in {x}..2 {\n  o := y\n}\n";
    for engine in engines() {
        let got = opened(src, engine, &[]).unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(got, [i(-1), i(0), i(1)], "{engine}");
    }
}

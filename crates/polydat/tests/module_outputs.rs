// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A module's declared output type is its contract, on every engine
//! (module_system.md §4): the body's answer reaches the caller as the
//! declared type, through the catalog's exact widening where the body
//! answers a type the declared one holds every value of; any other
//! answer is refused when the program is built, naming the module, its
//! line, the output and both types; and an output declared with no type
//! keeps the body's type.

use polydat::ast::{PortType, Value};
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Provenance};

/// The interpreter with and without cones, the closure tier, native
/// and pure native where the build has them.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Force),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::PushPull),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::Raw));
        all.push(Engine::Native(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Raw));
    }
    all
}

/// Each scalar type a module output is declared with in these tests,
/// with the literal of a value of it that its next narrower kind does
/// not hold.
const TYPES: [(&str, &str); 13] = [
    ("bool", "true"),
    ("u8", "200"),
    ("u16", "60000"),
    ("u32", "4000000000"),
    ("u64", "18000000000000000000"),
    ("i8", "-100"),
    ("i16", "-30000"),
    ("i32", "-2000000000"),
    ("i64", "-5000000000"),
    ("f16", "0.5"),
    ("f32", "1.5"),
    ("f64", "2.25"),
    ("str", "\"hi\""),
];

/// The body types that reach each declared type by the language's one
/// widening relation, besides itself (type_system.md §3, "The widening
/// relation"): the catalog's class-A conversions between numbers, every
/// integer to `f64` among them, which rounds above 2^53. Every other
/// pair is refused.
fn widens_to(declared: &str) -> &'static [&'static str] {
    match declared {
        "u8" => &["bool"],
        "u16" => &["bool", "u8"],
        "u32" => &["bool", "u8", "u16"],
        "u64" => &["bool", "u8", "u16", "u32"],
        "i8" => &["bool"],
        "i16" => &["bool", "u8", "i8"],
        "i32" => &["bool", "u8", "u16", "i8", "i16"],
        "i64" => &["bool", "u8", "u16", "u32", "i8", "i16", "i32"],
        "f16" => &["bool", "u8", "i8"],
        "f32" => &["bool", "u8", "u16", "i8", "i16", "i32", "f16"],
        "f64" => &[
            "bool", "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "f16", "f32",
        ],
        _ => &[],
    }
}

/// A program calling the module `m`, defined on line 2, whose body
/// answers its parameter, a `body` read from an extern holding
/// `literal`, for an output declared `declared`.
fn through_module(body: &str, literal: &str, declared: &str) -> String {
    format!(
        "input cycle: u64\n\
         m(x: {body}) -> (c: {declared}) := {{\n\
         \x20   c := x\n\
         }}\n\
         extern e: {body} = {literal}\n\
         o := m(e)\n"
    )
}

/// The number a literal of [`TYPES`] is, written as a literal of a
/// numeric type: `true` is `1`.
fn as_number(literal: &str) -> &str {
    if literal == "true" { "1" } else { literal }
}

/// Every pair of a declared type and a body type the declared one holds
/// reaches the caller as the declared type, holding the body's value:
/// the same value an extern of the declared type holds when it is
/// written the body's literal.
#[test]
fn a_body_answer_the_declared_type_holds_reaches_the_caller_as_that_type() {
    for (declared, _) in TYPES {
        let declared_type = PortType::from_keyword(declared).expect("a type");
        for (body, literal) in TYPES {
            if body != declared && !widens_to(declared).contains(&body) {
                continue;
            }
            let src = through_module(body, literal, declared);
            let reference_literal = if declared == "bool" || declared == "str" {
                literal
            } else {
                as_number(literal)
            };
            let reference =
                format!("input cycle: u64\nextern r: {declared} = {reference_literal}\n");
            for engine in engines() {
                let mut k = compile(&src, &CompileOptions::default().engine(engine))
                    .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
                let mut r = compile(&reference, &CompileOptions::default().engine(engine))
                    .unwrap_or_else(|e| panic!("{engine}: {e}\n{reference}"));
                assert_eq!(
                    k.output_type("o"),
                    Some(declared_type),
                    "{engine}: {body} for {declared}"
                );
                k.put_coordinates(&[0]);
                r.put_coordinates(&[0]);
                assert_eq!(
                    k.pull("o"),
                    r.pull("r"),
                    "{engine}: {body} for {declared}\n{src}"
                );
            }
        }
    }
}

/// A comparison's `bool` for an output declared `u64` is the `u64` `0`
/// or `1`, as it was written to be, on every engine.
#[test]
fn a_comparison_for_a_u64_output_is_a_u64() {
    let src = "input cycle: u64\n\
               is_big(x: u64) -> (c: u64) := {\n\
               \x20   c := x > 3\n\
               }\n\
               o := is_big(cycle)\n\
               n := is_big(cycle) + 10\n";
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(k.output_type("o"), Some(PortType::U64), "{engine}");
        for cycle in 0..6u64 {
            k.put_coordinates(&[cycle]);
            assert_eq!(k.pull("o"), Value::U64(u64::from(cycle > 3)), "{engine}");
            assert_eq!(
                k.pull("n"),
                Value::U64(10 + u64::from(cycle > 3)),
                "{engine}"
            );
        }
    }
}

/// Every pair of a declared type and a body type the declared one does
/// not hold every value of is refused when the program is built, on
/// every engine, naming the module, its line, the output and both types.
#[test]
fn a_body_answer_the_declared_type_does_not_hold_is_refused() {
    for (declared, _) in TYPES {
        for (body, literal) in TYPES {
            if body == declared || widens_to(declared).contains(&body) {
                continue;
            }
            let src = through_module(body, literal, declared);
            let want = format!(
                "module 'm' (line 2): output 'c' is declared {declared} but its body answers \
                 {body}, which does not widen to {declared}"
            );
            for engine in engines() {
                let error = match compile(&src, &CompileOptions::default().engine(engine)) {
                    Ok(_) => panic!("{engine}: {body} for {declared} built\n{src}"),
                    Err(e) => e.to_string(),
                };
                assert!(error.contains(&want), "{engine}: {error}\n{src}");
            }
        }
    }
}

/// An output with no declared type, a compatibility module's, keeps the
/// type its body answers: a comparison is a `bool`, a float an `f64`.
#[test]
fn an_untyped_output_keeps_the_body_type() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("module_outputs_untyped");
    std::fs::create_dir_all(&dir).expect("the module directory");
    std::fs::write(dir.join("big.polydat"), "big := x > 3\n").expect("big.polydat");
    std::fs::write(dir.join("half.polydat"), "half := to_f64(x) * 0.5\n").expect("half.polydat");
    let src = "input cycle: u64\no := big(cycle)\nh := half(cycle)\n";
    for engine in engines() {
        let options = CompileOptions::default().source_dir(dir.clone());
        let mut k = compile(src, &options.clone().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(k.output_type("o"), Some(PortType::Bool), "{engine}");
        assert_eq!(k.output_type("h"), Some(PortType::F64), "{engine}");
        k.put_coordinates(&[5]);
        assert_eq!(k.pull("o"), Value::Bool(true), "{engine}");
        assert_eq!(k.pull("h"), Value::F64(2.5), "{engine}");
    }
}

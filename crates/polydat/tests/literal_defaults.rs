// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A typed slot's starting value written as a literal, for every scalar
//! type a program declares (polydat_grammar.md §2, §5.2, §12;
//! type_system.md §1, §4).
//!
//! An `extern name: T = <literal>` default, a `shared name: T :=
//! <literal>` initializer and a `name=value` assignment (the CLI's
//! program transform) each give the slot a value of `T` in its carrier:
//!
//! - an integer literal, possibly negated, for every integer type
//!   (`u8`..`u64`, `i8`..`i64`, `u128`, `i128`) and every float type;
//! - a float literal, possibly negated, for every float type;
//! - a string literal, for a default and an initializer alike, and the
//!   text of an assignment, converted by the catalog's `str` adapter.
//!
//! A number outside the type's range is refused at the build the same
//! way whichever form it was written in: the input's default refused
//! with `WriteError::OutOfRange`, naming the slot, the type and the
//! value as written. A literal of another kind, and text that spells no
//! value of the type, is refused at compile. The same on every engine,
//! in every provenance mode.

use polydat::ast::{Bits128, PortType, Value};
use polydat::dsl::compile::{
    CompileOptions, compile_ast_with_engine, compile_polydat_kernel_with_options,
};
use polydat::dsl::transform::assign_values;
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

/// Every engine in every provenance mode. A mode an engine does not
/// have, and a type an engine does not carry (a 128-bit extern on the
/// pure native engine), is refused at the build, and the tests skip it.
fn engines() -> Vec<Engine> {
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

/// What a slot starts with: the carrier it holds, or a text the build's
/// error contains.
#[derive(Debug, Clone)]
enum Expect {
    Holds(Value),
    Refused(String),
}

/// A literal for a slot of type `ty`, and what the slot starts with.
struct Case {
    ty: PortType,
    literal: &'static str,
    expect: Expect,
}

fn holds(ty: PortType, literal: &'static str, value: Value) -> Case {
    Case {
        ty,
        literal,
        expect: Expect::Holds(value),
    }
}

fn refused(ty: PortType, literal: &'static str, why: String) -> Case {
    Case {
        ty,
        literal,
        expect: Expect::Refused(why),
    }
}

/// The build's refusal of a carrier outside a narrow type's range: the
/// write rule's words for the slot `d`.
fn out_of_range(ty: PortType, reason: &str) -> String {
    format!("out of range writing to slot 'd', declared {ty}: {reason}")
}

fn f32_bits(x: f32) -> Value {
    Value::U64(u64::from(x.to_bits()))
}

fn f16_bits(x: f32) -> Value {
    Value::U64(u64::from(half::f16::from_f32(x).to_bits()))
}

/// Every declared scalar type at the edges of its range, a literal
/// past each edge, and the literals of another kind it refuses.
fn literal_cases() -> Vec<Case> {
    use PortType as P;
    let unsigned = |ty: P, max: &'static str, past: &'static str, max_n: u64| {
        vec![
            holds(ty, "0", Value::U64(0)),
            holds(ty, max, Value::U64(max_n)),
            refused(
                ty,
                past,
                out_of_range(ty, &format!("value {past} exceeds {ty}::MAX ({max_n})")),
            ),
            refused(
                ty,
                "-1",
                out_of_range(ty, &format!("value -1 out of {ty} range [0, {max_n}]")),
            ),
            refused(
                ty,
                "1.5",
                format!("a float literal is not a value of type {ty}"),
            ),
        ]
    };
    let signed = |ty: P, min: &'static str, max: &'static str, below: &'static str| {
        let (lo, hi): (i64, i64) = (min.parse().unwrap(), max.parse().unwrap());
        vec![
            holds(ty, min, Value::I64(lo)),
            holds(ty, "-1", Value::I64(-1)),
            holds(ty, "0", Value::I64(0)),
            holds(ty, max, Value::I64(hi)),
            refused(
                ty,
                below,
                out_of_range(ty, &format!("value {below} out of {ty} range [{lo}, {hi}]")),
            ),
            refused(
                ty,
                "-1.5",
                format!("a float literal is not a value of type {ty}"),
            ),
        ]
    };
    let mut cases = Vec::new();
    cases.extend(unsigned(P::U8, "255", "256", 255));
    cases.extend(unsigned(P::U16, "65535", "65536", 65535));
    cases.extend(unsigned(P::U32, "4294967295", "4294967296", 4294967295));
    cases.extend([
        holds(P::U64, "0", Value::U64(0)),
        holds(P::U64, "18446744073709551615", Value::U64(u64::MAX)),
        refused(
            P::U64,
            "-1",
            out_of_range(
                P::U64,
                "value -1 out of u64 range [0, 18446744073709551615]",
            ),
        ),
        refused(
            P::U64,
            "1.5",
            "a float literal is not a value of type u64".into(),
        ),
    ]);
    cases.extend(signed(P::I8, "-128", "127", "-129"));
    cases.extend(signed(P::I16, "-32768", "32767", "-32769"));
    cases.extend(signed(P::I32, "-2147483648", "2147483647", "-2147483649"));
    cases.extend([
        refused(
            P::I8,
            "128",
            out_of_range(P::I8, "value 128 out of i8 range [-128, 127]"),
        ),
        holds(P::I64, "-9223372036854775808", Value::I64(i64::MIN)),
        holds(P::I64, "9223372036854775807", Value::I64(i64::MAX)),
        refused(
            P::I64,
            "9223372036854775808",
            out_of_range(
                P::I64,
                "value 9223372036854775808 out of i64 range \
                 [-9223372036854775808, 9223372036854775807]",
            ),
        ),
        refused(
            P::I64,
            "-9223372036854775809",
            out_of_range(
                P::I64,
                "value -9223372036854775809 out of i64 range \
                 [-9223372036854775808, 9223372036854775807]",
            ),
        ),
        holds(
            P::U128,
            "18446744073709551615",
            Value::U128(Bits128::from_u128(u128::from(u64::MAX))),
        ),
        refused(
            P::U128,
            "-1",
            out_of_range(
                P::U128,
                "value -1 out of u128 range [0, 340282366920938463463374607431768211455]",
            ),
        ),
        holds(
            P::I128,
            "-18446744073709551615",
            Value::I128(Bits128::from_i128(-i128::from(u64::MAX))),
        ),
        holds(P::I128, "7", Value::I128(Bits128::from_i128(7))),
        holds(P::F64, "1.5", Value::F64(1.5)),
        holds(P::F64, "-0.25", Value::F64(-0.25)),
        // An integer literal is a value of every float type.
        holds(P::F64, "1", Value::F64(1.0)),
        holds(P::F64, "-3", Value::F64(-3.0)),
        holds(P::F32, "1.5", f32_bits(1.5)),
        holds(P::F32, "-2", f32_bits(-2.0)),
        holds(P::F16, "0.5", f16_bits(0.5)),
        holds(P::F16, "-4", f16_bits(-4.0)),
        refused(
            P::F32,
            "1e300",
            out_of_range(
                P::F32,
                "value 1e300 out of f32 range [-3.4028235e38, 3.4028235e38]",
            ),
        ),
        refused(
            P::F32,
            "-1e39",
            out_of_range(
                P::F32,
                "value -1e39 out of f32 range [-3.4028235e38, 3.4028235e38]",
            ),
        ),
        refused(
            P::F16,
            "70000",
            out_of_range(P::F16, "value 70000 out of f16 range [-65504.0, 65504.0]"),
        ),
        // A string literal is converted by the catalog's `str` adapter,
        // for a default and an initializer alike, and a number it spells
        // past the type's range is refused as the literal is.
        holds(P::U8, "\"7\"", Value::U64(7)),
        refused(
            P::U8,
            "\"256\"",
            out_of_range(P::U8, "value 256 exceeds u8::MAX (255)"),
        ),
        refused(
            P::U8,
            "\"-1\"",
            out_of_range(P::U8, "value -1 out of u8 range [0, 255]"),
        ),
        refused(P::U8, "\"soon\"", "cannot convert str to u8".into()),
        refused(P::U8, "\"1.5\"", "cannot convert str to u8".into()),
        holds(P::U64, "\"5\"", Value::U64(5)),
        holds(P::I16, "\"-300\"", Value::I64(-300)),
        refused(
            P::I8,
            "\"128\"",
            out_of_range(P::I8, "value 128 out of i8 range [-128, 127]"),
        ),
        holds(
            P::U128,
            "\"340282366920938463463374607431768211455\"",
            Value::U128(Bits128::from_u128(u128::MAX)),
        ),
        holds(P::F64, "\"2.5\"", Value::F64(2.5)),
        holds(P::F32, "\"1.25\"", f32_bits(1.25)),
        refused(
            P::F32,
            "\"1e300\"",
            out_of_range(
                P::F32,
                "value 1e300 out of f32 range [-3.4028235e38, 3.4028235e38]",
            ),
        ),
        holds(P::Bool, "\"true\"", Value::Bool(true)),
        holds(P::Bool, "true", Value::Bool(true)),
        holds(P::Str, "\"x\"", Value::Str("x".into())),
        refused(
            P::Bool,
            "1",
            "an integer literal is not a value of type bool".into(),
        ),
        refused(
            P::Str,
            "1",
            "an integer literal is not a value of type str".into(),
        ),
    ]);
    cases
}

/// `src` built on `engine`; `None` where the engine refuses the program
/// as one it does not run, never on the reference interpreter.
fn build(src: &str, engine: Engine) -> Option<Result<Box<dyn Kernel>, String>> {
    let options = CompileOptions {
        engine,
        ..CompileOptions::default()
    };
    match compile_polydat_kernel_with_options(src, &options, None) {
        Ok(k) => Some(Ok(k)),
        Err(KernelError::Refused { .. }) if engine != Engine::Interpreter(JitMode::Off) => None,
        Err(e) => Some(Err(e.to_string())),
    }
}

/// The program declaring the slot `d` of `case.ty` with `decl`, built on
/// every engine, holds what `case` expects, or is refused with it.
fn check(case: &Case, decl: &str, src: &str, build: &dyn Fn(Engine) -> BuiltOn) {
    for engine in engines() {
        let about = format!("{engine}: `{decl}`");
        let Some(built) = build(engine) else {
            continue;
        };
        match (&case.expect, built) {
            (Expect::Holds(value), Ok(k)) => {
                assert_eq!(k.input_value("d").as_ref(), Some(value), "{about}\n{src}");
            }
            (Expect::Holds(_), Err(e)) => panic!("{about}: refused: {e}\n{src}"),
            (Expect::Refused(why), Err(e)) => {
                assert!(
                    e.contains(why.as_str()),
                    "{about}: refused with `{e}`, not `{why}`"
                );
            }
            (Expect::Refused(why), Ok(k)) => panic!(
                "{about}: built, holding {:?}; expected the refusal `{why}`",
                k.input_value("d")
            ),
        }
    }
}

/// What a build on one engine gave, or `None` for an engine that does
/// not run the program.
type BuiltOn = Option<Result<Box<dyn Kernel>, String>>;

/// `extern d: T = <literal>` starts `d` with the literal as a value of
/// `T`, for every scalar type, on every engine; a literal past a narrow
/// type's range, or of a kind `T` does not take, is refused at the build.
#[test]
fn an_extern_default_is_a_literal_of_every_scalar_type() {
    for case in literal_cases() {
        let decl = format!("extern d: {} = {}", case.ty, case.literal);
        let src = format!("input cycle: u64\n{decl}\nout := d\n");
        check(&case, &decl, &src, &|engine| build(&src, engine));
    }
}

/// `shared d: T := <literal>` starts the cell with the literal as a value
/// of `T`, by the rule an extern's default follows, on every engine.
#[test]
fn a_typed_shared_initializer_is_a_literal_of_every_scalar_type() {
    for case in literal_cases() {
        // A cell's type is the annotation, so a `str` literal is no `u8`
        // here as it is no `u8` default.
        let decl = format!("shared d: {} := {}", case.ty, case.literal);
        let src = format!("input cycle: u64\n{decl}\nout := d\n");
        let case = Case {
            ty: case.ty,
            literal: case.literal,
            expect: match case.expect {
                // A cell's refusal names the binding and the annotation.
                Expect::Refused(why) if !why.starts_with("out of range") => {
                    Expect::Refused(format!(
                        "shared binding 'd: {}': the initializer is not a value of the annotated type: {why}",
                        case.ty
                    ))
                }
                other => other,
            },
        };
        check(&case, &decl, &src, &|engine| build(&src, engine));
    }
}

/// A non-literal default is refused, naming the declared type; a computed
/// starting value belongs in a binding.
#[test]
fn a_computed_default_is_refused() {
    for engine in engines() {
        let src = "input cycle: u64\nextern d: u8 = 1 + 1\nout := d\n";
        if let Some(built) = build(src, engine) {
            let e = built.err().expect("a computed default was taken");
            assert!(
                e.contains("a default is a literal of type u8, and `(1 + 1)` is not a literal"),
                "{engine}: {e}"
            );
        }
    }
}

/// `src` with `assignments` made as the CLI makes them, built on `engine`.
fn build_assigned(src: &str, assignments: &[(&str, &str)], engine: Engine) -> BuiltOn {
    let tokens = polydat::dsl::lexer::lex(src).expect("lexes");
    let mut ast = polydat::dsl::parser::parse(tokens).expect("parses");
    let pairs: Vec<(String, String)> = assignments
        .iter()
        .map(|(n, v)| (n.to_string(), v.to_string()))
        .collect();
    assign_values(&mut ast, &pairs).expect("the names are declared");
    let options = CompileOptions {
        engine,
        ..CompileOptions::default()
    };
    match compile_ast_with_engine(&ast, src, &options, None, engine) {
        Ok(k) => Some(Ok(k)),
        Err(KernelError::Refused { .. }) if engine != Engine::Interpreter(JitMode::Off) => None,
        Err(e) => Some(Err(e.to_string())),
    }
}

/// A `name=value` assignment to an extern or an input of every scalar
/// type converts the text to the declared type by the catalog's `str`
/// adapter, on every engine. Text that spells a number past the type's
/// range is refused as the same number written as a literal is, and
/// text the type does not take is refused at compile in the adapter's
/// words.
#[test]
fn an_assignment_gives_a_slot_of_every_scalar_type_its_value() {
    use PortType as P;
    let cases = [
        holds(P::U8, "255", Value::U64(255)),
        refused(
            P::U8,
            "256",
            out_of_range(P::U8, "value 256 exceeds u8::MAX (255)"),
        ),
        refused(
            P::U8,
            "-1",
            out_of_range(P::U8, "value -1 out of u8 range [0, 255]"),
        ),
        refused(
            P::U8,
            "300.5",
            out_of_range(P::U8, "value 300.5 exceeds u8::MAX (255)"),
        ),
        refused(P::U8, "1.5", "cannot convert str to u8".into()),
        holds(P::U16, "65535", Value::U64(65535)),
        holds(P::U32, "4294967295", Value::U64(u64::from(u32::MAX))),
        holds(P::U64, "18446744073709551615", Value::U64(u64::MAX)),
        refused(
            P::U64,
            "18446744073709551616",
            out_of_range(
                P::U64,
                "value 18446744073709551616 exceeds u64::MAX (18446744073709551615)",
            ),
        ),
        holds(P::I8, "-128", Value::I64(-128)),
        refused(
            P::I8,
            "-129",
            out_of_range(P::I8, "value -129 out of i8 range [-128, 127]"),
        ),
        holds(P::I16, "-300", Value::I64(-300)),
        holds(P::I32, "-2147483648", Value::I64(i64::from(i32::MIN))),
        holds(P::I64, "-1", Value::I64(-1)),
        holds(
            P::U128,
            "340282366920938463463374607431768211455",
            Value::U128(Bits128::from_u128(u128::MAX)),
        ),
        holds(
            P::I128,
            "-170141183460469231731687303715884105728",
            Value::I128(Bits128::from_i128(i128::MIN)),
        ),
        holds(P::F64, "2.5", Value::F64(2.5)),
        holds(P::F32, "1.25", f32_bits(1.25)),
        refused(
            P::F32,
            "1e300",
            out_of_range(
                P::F32,
                "value 1e300 out of f32 range [-3.4028235e38, 3.4028235e38]",
            ),
        ),
        holds(P::F16, "0.5", f16_bits(0.5)),
        refused(
            P::U128,
            "340282366920938463463374607431768211456",
            out_of_range(
                P::U128,
                "value 340282366920938463463374607431768211456 exceeds u128::MAX \
                 (340282366920938463463374607431768211455)",
            ),
        ),
        refused(
            P::I128,
            "-170141183460469231731687303715884105729",
            out_of_range(
                P::I128,
                "value -170141183460469231731687303715884105729 out of i128 range \
                 [-170141183460469231731687303715884105728, \
                 170141183460469231731687303715884105727]",
            ),
        ),
        holds(P::Bool, "true", Value::Bool(true)),
        holds(P::Str, "run-1", Value::Str("run-1".into())),
        refused(P::U8, "soon", "cannot convert str to u8".into()),
    ];
    for case in &cases {
        for declared in ["extern d", "input d"] {
            let decl = format!("{declared}: {} with d={}", case.ty, case.literal);
            let src = format!("input cycle: u64\n{declared}: {}\nout := d\n", case.ty);
            check(case, &decl, &src, &|engine| {
                build_assigned(&src, &[("d", case.literal)], engine)
            });
        }
    }
}

/// The binary takes `name=value` for a narrow extern, on every engine,
/// and refuses a value past the type's range as it refuses the same
/// number written as the default.
#[cfg(feature = "cli")]
#[test]
fn the_binary_assigns_a_narrow_extern() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("literal_defaults");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("narrow.pd");
    std::fs::write(&path, "input cycle: u64\nextern d: u8\nout := \"{d}\"\n").unwrap();
    let float_path = dir.join("narrow_float.pd");
    std::fs::write(
        &float_path,
        "input cycle: u64\nextern d: f32\nout := d as f64\n",
    )
    .unwrap();
    let run_file = |file: &std::path::Path, engine: &str, assignment: &str| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_polydat"))
            .args([
                "run",
                file.to_str().unwrap(),
                "--cycles",
                "1",
                "--emit",
                "jsonl",
                "--engine",
                engine,
                assignment,
            ])
            .output()
            .expect("polydat binary runs");
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let run = |engine: &str, assignment: &str| run_file(&path, engine, assignment);
    let mut engines = vec!["interpreter", "closures"];
    if cfg!(feature = "jit") {
        engines.extend(["native", "pure-native"]);
    }
    for engine in engines {
        let (ok, stdout, stderr) = run(engine, "d=255");
        assert!(ok, "{engine}: {stderr}");
        assert!(stdout.contains("\"out\":\"255\""), "{engine}: {stdout}");
        let (ok, _, stderr) = run(engine, "d=256");
        assert!(!ok, "{engine}: 256 was assigned to a u8");
        assert!(
            stderr.contains(&out_of_range(
                PortType::U8,
                "value 256 exceeds u8::MAX (255)"
            )),
            "{engine}: {stderr}"
        );
        let (ok, stdout, stderr) = run_file(&float_path, engine, "d=1.5");
        assert!(ok, "{engine}: {stderr}");
        assert!(stdout.contains("\"out\":1.5"), "{engine}: {stdout}");
        let (ok, _, stderr) = run_file(&float_path, engine, "d=1e300");
        assert!(!ok, "{engine}: 1e300 was assigned to an f32");
        assert!(
            stderr.contains(&out_of_range(
                PortType::F32,
                "value 1e300 out of f32 range [-3.4028235e38, 3.4028235e38]"
            )),
            "{engine}: {stderr}"
        );
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A value that is missing or of the wrong kind is never stood in for
//! (none_semantics.md; porting_to_0_15_0.md):
//!
//! - A constant argument whose literal kind does not fit its
//!   parameter's type is refused when the program is built, naming the
//!   function, the parameter, the type and the literal, on every engine
//!   and by every route a constant reaches a node: a literal argument,
//!   a module parameter, a host's own factory, and a direct
//!   `build_node`. A `const` whose value is known when the program is
//!   built takes its literal's place in a constant parameter, and is
//!   checked as that literal is; one that reads an extern, an input or
//!   a module is refused, naming what it reads. The one widening kept
//!   is an integer literal an `f64` holds exactly.
//! - A refusal for a value outside a constraint keeps its own message,
//!   and a constant of the wrong kind never reaches the constraint.
//! - `json_text(None)` is `None`; `body_column_<t>` of a missing or
//!   non-JSON body, or of rows lacking the column or holding a value
//!   not of its type, is `None`, for every column type;
//!   `vec_at_*` past the end and `vec_min_*`/`vec_max_*` of an empty
//!   list are `None`, on every engine that keeps a `None` and in every
//!   provenance mode, and pure native refuses the read.
//! - `stability`'s and `is_stable`'s `min_samples` is at least 2.
//! - The nodes the 0.15.0 audit changed answer `None` for a value that
//!   does not exist (a number a text does not name, a match that is
//!   not there, a decoding of text that encodes nothing, a pick from no
//!   values, the level of an empty window, a field a data file does
//!   not hold), natively and on every engine that keeps a `None`; and a
//!   constant that names nothing to draw from is refused.
//! - A narrow float literal, assignment or host value outside the
//!   type's finite range is refused, not rounded to an infinity.
//! - A node lowered to a dedicated native operation answers `None` where
//!   its operation has no answer (a division by zero, a checked
//!   operation out of range, NaN to an integer, a multiple of zero, a
//!   round number of a value that is not positive), in native code on
//!   every engine that keeps a `None`, and pure native fails by name; a
//!   call with no answer for any input (`min()`, a shuffle of an empty
//!   range, a division by a constant zero) is refused.

use polydat::Engine;
use polydat::ast::{PortType, SlotType, Value};
use polydat::compile::assembly::WireRef;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::dsl::factory::{BuildContext, ConstArg, build_node};

/// Every engine in every provenance mode it builds, the interpreter
/// with cones off and on first.
fn every_engine() -> Vec<Engine> {
    use polydat::{JitMode, Provenance};
    let modes = [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ];
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    all.extend(modes.iter().map(|&p| Engine::Closures(p)));
    if cfg!(feature = "jit") {
        // Native has no push-only kernel (engines.md §4).
        all.extend(
            [Provenance::Raw, Provenance::Pull, Provenance::PushPull]
                .iter()
                .map(|&p| Engine::Native(p)),
        );
    }
    all
}

/// The engines that keep a `None`: all but pure native.
fn engines_with_none() -> Vec<Engine> {
    every_engine()
}

/// Pure native, where the build has it.
fn pure_native() -> Option<Engine> {
    cfg!(feature = "jit").then_some(Engine::PureNative(polydat::Provenance::Auto))
}

/// The refusal `source` gets on `engine`, as text.
fn refusal(source: &str, engine: Engine) -> String {
    match compile(source, &CompileOptions::default().engine(engine)) {
        Ok(_) => panic!("{engine}: built\n{source}"),
        Err(e) => e.to_string(),
    }
}

/// `source` is refused on every engine with a message containing `want`.
fn refused_everywhere(source: &str, want: &str) {
    let mut engines = every_engine();
    engines.extend(pure_native());
    for engine in engines {
        let got = refusal(source, engine);
        assert!(got.contains(want), "{engine}: want `{want}` in: {got}");
    }
}

/// The value of `output` after one cycle at `cycle`, on `engine`.
fn pull_at(source: &str, engine: Engine, cycle: u64, output: &str) -> Value {
    let mut k = compile(source, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
    k.put_coordinates(&[cycle][..k.coord_slots().min(1)]);
    k.pull(output)
}

// ─── A1: constants of the wrong kind ──────────────────────────────

/// The reported case and its control: a string where `p` is an `f64`
/// is refused, naming the node, the parameter, the type and the
/// literal; the float runs.
#[test]
fn a_string_where_an_f64_is_declared_is_refused() {
    refused_everywhere(
        "c := unfair_coin(cycle, \"0.9\")\n",
        "unfair_coin: p expects f64, got string \"0.9\"",
    );
    for engine in every_engine() {
        let ones = (0..64)
            .filter(|&c| {
                pull_at("c := unfair_coin(cycle, 0.9)\n", engine, c, "c") == Value::Bool(true)
            })
            .count();
        assert!(ones > 32, "{engine}: p = 0.9 gave {ones} trues in 64");
    }
}

/// The other reported cases: a float where a `u64` is declared, a
/// string where a bound is an `f64`, and a number where a pattern is a
/// string.
#[test]
fn the_reported_wrong_kinds_are_refused() {
    refused_everywhere(
        "n := n_of(cycle, 2.5, 3)\n",
        "n_of: n expects u64, got float 2.5",
    );
    refused_everywhere(
        "f := to_f64(cycle)\nc := clamp_f64(f, \"a\", 5.0)\n",
        "clamp_f64: min expects f64, got string \"a\"",
    );
    refused_everywhere(
        "s := printf(\"{}\", cycle)\nm := assert_matches(s, 5)\n",
        "assert_matches: pattern expects str, got integer 5",
    );
}

/// Every constant type against every literal kind: what fits is built
/// and reads what was written, what does not is refused naming the type.
/// A `const` bound to the literal, directly or through another `const`,
/// is the literal: it builds and reads the same, or is refused with the
/// same message.
#[test]
fn every_constant_type_against_every_literal_kind() {
    // (program with `X` for the literal, literal, what the build does)
    // where `Ok(v)` is the output `o` at cycle 0.
    let cases: &[(&str, &str, Result<Value, &str>)] = &[
        // u64: `n_of(cycle, n, 4)` with every n of 4 is always true.
        ("o := n_of(cycle, X, 4)\n", "4", Ok(Value::Bool(true))),
        (
            "o := n_of(cycle, X, 4)\n",
            "4.0",
            Err("n_of: n expects u64, got float 4.0"),
        ),
        (
            "o := n_of(cycle, X, 4)\n",
            "-4",
            Err("n_of: n expects u64, got float -4.0"),
        ),
        (
            "o := n_of(cycle, X, 4)\n",
            "\"4\"",
            Err("n_of: n expects u64, got string \"4\""),
        ),
        // f64: `unfair_coin(cycle, p)` with p = 1 is always true, and
        // the integer `1` widens exactly; 0.0 is always false.
        ("o := unfair_coin(cycle, X)\n", "1.0", Ok(Value::Bool(true))),
        ("o := unfair_coin(cycle, X)\n", "1", Ok(Value::Bool(true))),
        ("o := unfair_coin(cycle, X)\n", "0", Ok(Value::Bool(false))),
        (
            "o := unfair_coin(cycle, X)\n",
            "\"1\"",
            Err("unfair_coin: p expects f64, got string \"1\""),
        ),
        // An integer an `f64` rounds is not widened.
        (
            "f := to_f64(cycle)\no := clamp_f64(f, 0.0, X)\n",
            "9007199254740993",
            Err(
                "clamp_f64: max expects f64, got integer 9007199254740993, which an f64 \
                 does not hold exactly",
            ),
        ),
        // str
        (
            "s := printf(\"{}\", cycle)\no := assert_matches(s, X)\n",
            "\"[0-9]+\"",
            Ok(Value::Str("0".into())),
        ),
        (
            "s := printf(\"{}\", cycle)\no := assert_matches(s, X)\n",
            "5",
            Err("assert_matches: pattern expects str, got integer 5"),
        ),
        (
            "s := printf(\"{}\", cycle)\no := assert_matches(s, X)\n",
            "5.5",
            Err("assert_matches: pattern expects str, got float 5.5"),
        ),
        // bool, written `true` or `false`; no number is a `bool`
        // (polydat_grammar.md §2.6).
        ("o := const_bool(X)\n", "true", Ok(Value::Bool(true))),
        ("o := const_bool(X)\n", "false", Ok(Value::Bool(false))),
        (
            "o := const_bool(X)\n",
            "1",
            Err("const_bool: value expects bool, got integer 1"),
        ),
        (
            "o := const_bool(X)\n",
            "2",
            Err("const_bool: value expects bool, got integer 2"),
        ),
        (
            "o := const_bool(X)\n",
            "1.0",
            Err("const_bool: value expects bool, got float 1.0"),
        ),
        (
            "o := const_bool(X)\n",
            "\"1\"",
            Err("const_bool: value expects bool, got string \"1\""),
        ),
        // A `bool` fills no other kind.
        (
            "o := n_of(cycle, X, 4)\n",
            "true",
            Err("n_of: n expects u64, got bool true"),
        ),
    ];
    for (template, literal, want) in cases {
        for source in [
            template.replace('X', literal),
            format!("const k := {literal}\n{}", template.replace('X', "k")),
            format!(
                "const j := {literal}\nconst k := j\n{}",
                template.replace('X', "k")
            ),
        ] {
            match want {
                Ok(v) => {
                    let mut engines = every_engine();
                    engines.extend(pure_native());
                    for engine in engines {
                        assert_eq!(&pull_at(&source, engine, 0, "o"), v, "{engine}: {source}");
                    }
                }
                Err(msg) => refused_everywhere(&source, msg),
            }
        }
    }
}

/// Each element of a constant list is of the list's element type.
#[test]
fn a_constant_list_refuses_an_element_of_another_kind() {
    refused_everywhere(
        "o := one_of(cycle, \"a\", 5)\n",
        "one_of: values expects str, got integer 5",
    );
}

/// A constraint's own refusal keeps its message, and a constant of the
/// wrong kind is refused as that before any constraint reads it: it
/// once read as 0 and was refused as "must be non-zero".
#[test]
fn a_constraint_never_judges_a_constant_of_the_wrong_kind() {
    let f = "f := to_f64(cycle)\n";
    refused_everywhere(
        &format!("{f}o := discretize(f, 100.0, 0)\n"),
        "buckets must be non-zero",
    );
    let wrong = format!("{f}o := discretize(f, 100.0, \"5\")\n");
    refused_everywhere(&wrong, "discretize: buckets expects u64, got string \"5\"");
    assert!(!refusal(&wrong, Engine::Interpreter(polydat::JitMode::Off)).contains("non-zero"));
    refused_everywhere("o := n_of(cycle, 1, 0)\n", "m must be in [1, 65536], got 0");
    let wrong = "o := n_of(cycle, 1, \"3\")\n";
    refused_everywhere(wrong, "n_of: m expects u64, got string \"3\"");
    assert!(!refusal(wrong, Engine::Interpreter(polydat::JitMode::Off)).contains("must be in"));
}

/// A constant reaches a node through a module's parameter as it does
/// through a literal argument, and is checked the same way.
#[test]
fn a_module_parameter_of_the_wrong_kind_is_refused() {
    // The module's parameter checks the literal against its own type;
    // past that, the node's parameter checks it against the node's, so
    // a module that declares `p` a `str` cannot hand a string to an
    // `f64` parameter either.
    // The output is declared `u64`, so the coin's `bool` reaches the
    // caller as the number `1` (module_system.md §4).
    let typed = "coin(input: u64, p: f64) -> (c: u64) := {\n    c := unfair_coin(input, p)\n}\n";
    refused_everywhere(
        &format!("{typed}o := coin(cycle, \"0.9\")\n"),
        "module `coin`: its parameter `p` is f64, and a string literal is not a value of type f64",
    );
    let as_str = "coin(input: u64, p: str) -> (c: u64) := {\n    c := unfair_coin(input, p)\n}\n";
    refused_everywhere(
        &format!("{as_str}o := coin(cycle, \"0.9\")\n"),
        "unfair_coin: p expects f64, got string \"0.9\"",
    );
    for engine in every_engine() {
        assert_eq!(
            pull_at(&format!("{typed}o := coin(cycle, 1.0)\n"), engine, 3, "o"),
            Value::U64(1),
            "{engine}"
        );
    }
}

/// `source` and `literal` give the same `o` on every engine, pure
/// native included, at every cycle in `0..64`.
fn same_as_literal(source: &str, literal: &str) {
    let mut engines = every_engine();
    engines.extend(pure_native());
    for engine in engines {
        let mut a = compile(source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"));
        let mut b = compile(literal, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{literal}"));
        for cycle in 0..64 {
            a.put_coordinates(&[cycle]);
            b.put_coordinates(&[cycle]);
            assert_eq!(
                a.pull("o"),
                b.pull("o"),
                "{engine} at {cycle}: {source} against {literal}"
            );
        }
    }
}

/// A constant parameter takes a `const` whose value is known when the
/// program is built, or any expression of literals, library calls and
/// such consts, as the literal of that value: the node is built and
/// answers as it does for the literal, on every engine.
#[test]
fn a_known_const_in_a_constant_parameter_is_its_literal() {
    for (source, literal) in [
        (
            "const p := 0.9\no := unfair_coin(cycle, p)\n",
            "o := unfair_coin(cycle, 0.9)\n",
        ),
        (
            "const p := 0.45 * 2.0\no := unfair_coin(cycle, p)\n",
            "o := unfair_coin(cycle, 0.9)\n",
        ),
        (
            "o := unfair_coin(cycle, 0.45 * 2.0)\n",
            "o := unfair_coin(cycle, 0.9)\n",
        ),
        ("const k := 7\no := div(cycle, k)\n", "o := div(cycle, 7)\n"),
        (
            "const k := 3 + 4\no := mod(cycle, k)\n",
            "o := mod(cycle, 7)\n",
        ),
        (
            "const base := 5\nconst k := base * 2\no := hash_range(cycle, k)\n",
            "o := hash_range(cycle, 10)\n",
        ),
        (
            "const k := 5\no := shuffle(cycle, 7, k)\n",
            "o := shuffle(cycle, 7, 5)\n",
        ),
        (
            "const n := 2\nconst m := 3\no := n_of(cycle, n, m)\n",
            "o := n_of(cycle, 2, 3)\n",
        ),
        (
            "const pat := \"[0-9]+\"\ns := printf(\"{}\", cycle)\no := assert_matches(s, pat)\n",
            "s := printf(\"{}\", cycle)\no := assert_matches(s, \"[0-9]+\")\n",
        ),
        (
            "const lo := -5.0\nf := to_f64(cycle)\no := clamp_f64(f, lo, 9.0)\n",
            "f := to_f64(cycle)\no := clamp_f64(f, -5.0, 9.0)\n",
        ),
    ] {
        same_as_literal(source, literal);
    }
}

/// A known const of zero is refused where the literal zero is, with the
/// literal's message; so is a const of the wrong kind, and `true` where
/// a number is declared.
#[test]
fn a_known_const_is_judged_as_its_literal() {
    for (source, want) in [
        (
            "const z := 0\no := hash_range(cycle, z)\n",
            "bad constant hash_range: max must be non-zero",
        ),
        (
            "const z := 2 - 2\no := div(cycle, z)\n",
            "bad constant div: divisor must be non-zero",
        ),
        (
            "const z := 0\no := mod(cycle, z)\n",
            "bad constant mod: modulus must be non-zero",
        ),
        (
            "const z := 0\no := shuffle(cycle, 7, z)\n",
            "bad constant shuffle: size must be at least 1",
        ),
        (
            "const p := \"0.9\"\no := unfair_coin(cycle, p)\n",
            "unfair_coin: p expects f64, got string \"0.9\"",
        ),
        (
            "const n := 2.5\no := n_of(cycle, n, 3)\n",
            "n_of: n expects u64, got float 2.5",
        ),
        (
            "o := n_of(cycle, true, 3)\n",
            "n_of: n expects u64, got bool true",
        ),
    ] {
        refused_everywhere(source, want);
    }
    // `true` and `false` are a `bool` constant's values.
    let mut engines = every_engine();
    engines.extend(pure_native());
    for engine in engines {
        assert_eq!(
            pull_at("o := const_bool(true)\n", engine, 0, "o"),
            Value::Bool(true),
            "{engine}"
        );
    }
}

/// A constant parameter refuses an expression whose value may change
/// while the kernel lives, naming what it reads and why it changes: an
/// input, which changes every cycle, an extern read directly, which a
/// host may set at any time, a binding that is not a `const`, and a
/// module, which is not folded, directly or through the consts that
/// read them (polydat_grammar.md §8).
#[test]
fn a_const_with_no_value_fixed_for_the_kernel_is_refused_naming_what_it_reads() {
    let prefix = "unfair_coin: p takes a value fixed for the kernel's life; `p` ";
    for (source, why) in [
        (
            "const p := to_f64(cycle)\no := unfair_coin(cycle, p)\n",
            "reads the input `cycle` through the const `p`, which changes every cycle",
        ),
        (
            "half(x: f64) -> (y: f64) := {\n    y := f64_mul(x, 0.5)\n}\n\
             const p := half(1.0)\no := unfair_coin(cycle, p)\n",
            "calls the module `half` through the const `p`, which is not folded when the \
             program is built",
        ),
        (
            "p := 0.9\no := unfair_coin(cycle, p)\n",
            "reads `p`, which is not a const",
        ),
    ] {
        refused_everywhere(source, &format!("{prefix}{why}"));
    }
    refused_everywhere(
        "extern e: f64 = 0.5\no := unfair_coin(cycle, e)\n",
        "unfair_coin: p takes a value fixed for the kernel's life; `e` reads the extern `e`, \
         which a host may set at any time; a `const` over it is fixed when the kernel is \
         initialized",
    );
}

/// A const over an extern is fixed when the kernel is initialized, and
/// a constant parameter takes it then: the node is built from the value
/// the kernel holds, and answers as it does for that literal, on every
/// engine (polydat_grammar.md §8). Through one const or a chain of them
/// and a library call, it is the same.
#[test]
fn a_const_over_an_extern_in_a_constant_parameter_is_its_value_at_initialization() {
    same_as_literal(
        "extern e: f64 = 0.9\nconst p := e\no := unfair_coin(cycle, p)\n",
        "o := unfair_coin(cycle, 0.9)\n",
    );
    same_as_literal(
        "extern e: f64 = 0.45\nconst q := f64_mul(e, 2.0)\nconst p := q\n\
         o := unfair_coin(cycle, p)\n",
        "o := unfair_coin(cycle, 0.9)\n",
    );
}

/// A module passes a constant through its parameter: a literal, a
/// `const` of the caller, and a `const` of the module's own body each
/// reach the node as the literal of its value; a caller's const that
/// reads an extern reaches it as its value when the kernel is
/// initialized, as it does outside a module.
#[test]
fn a_module_passes_a_known_const_to_a_constant_parameter() {
    let coin = "coin(input: u64, p: f64) -> (c: bool) := {\n    c := unfair_coin(input, p)\n}\n";
    let literal = "o := unfair_coin(cycle, 0.9)\n";
    same_as_literal(&format!("{coin}o := coin(cycle, 0.9)\n"), literal);
    same_as_literal(
        &format!("{coin}const k := 0.9\no := coin(cycle, k)\n"),
        literal,
    );
    same_as_literal(
        &format!("{coin}const j := 0.45\nconst k := j * 2.0\no := coin(cycle, k)\n"),
        literal,
    );
    let own = "coin(input: u64) -> (c: bool) := {\n    const p := 0.9\n    \
               c := unfair_coin(input, p)\n}\n";
    same_as_literal(&format!("{own}o := coin(cycle)\n"), literal);
    // A module's parameter is a typed slot: a `str` const does not
    // reach an `f64` parameter (module_system.md §4).
    refused_everywhere(
        &format!("{coin}const k := \"0.9\"\no := coin(cycle, k)\n"),
        "module `coin`: its f64 parameter `p` takes `k`, a str, which does not widen to f64",
    );
    same_as_literal(
        &format!("{coin}extern e: f64 = 0.9\nconst k := e\no := coin(cycle, k)\n"),
        literal,
    );
}

/// A host building a node through the factory meets the same check, and
/// the node is never built from a made-up value.
#[test]
fn build_node_refuses_a_constant_of_the_wrong_kind() {
    let wires = [WireRef::input("cycle")];
    let err = build_node(
        &BuildContext::default(),
        "unfair_coin",
        &wires,
        &[PortType::U64],
        &[ConstArg::Str("0.9".into())],
    )
    .err()
    .expect("a string p is refused");
    assert!(
        err.contains("unfair_coin: p expects f64, got string \"0.9\""),
        "{err}"
    );
    // A list where a scalar is declared, and a compiler-built value
    // where a number is.
    let err = build_node(
        &BuildContext::default(),
        "unfair_coin",
        &wires,
        &[PortType::U64],
        &[ConstArg::List(vec![ConstArg::Float(0.9)])],
    )
    .err()
    .expect("a list p is refused");
    assert!(err.contains("p expects f64, got list [float 0.9]"), "{err}");
}

/// The accessors answer for the kind they read and nothing else: no
/// constant is read as 0, 0.0 or "".
#[test]
fn const_arg_accessors_never_make_up_a_value() {
    assert_eq!(ConstArg::Str("0.9".into()).as_f64(), None);
    assert_eq!(ConstArg::Str("7".into()).as_u64(), None);
    assert_eq!(ConstArg::Int(5).as_str(), None);
    assert_eq!(ConstArg::Float(2.0).as_u64(), None);
    // A `bool` is written `true` or `false`; no number is one.
    assert_eq!(ConstArg::Int(2).as_bool(), None);
    assert_eq!(ConstArg::Int(1).as_bool(), None);
    assert_eq!(ConstArg::Bool(true).as_bool(), Some(true));
    assert_eq!(ConstArg::Bool(false).as_u64(), None);
    assert_eq!(ConstArg::Int(3).as_f64(), Some(3.0));
    assert_eq!(
        ConstArg::Int(1 << 53).as_f64(),
        Some(9_007_199_254_740_992.0)
    );
    assert_eq!(ConstArg::Int((1 << 53) + 1).as_f64(), None);
    assert_eq!(ConstArg::Int(u64::MAX).as_f64(), None);
    for slot in [
        SlotType::ConstU64,
        SlotType::ConstF64,
        SlotType::ConstStr,
        SlotType::ConstBool,
    ] {
        assert!(!ConstArg::List(vec![]).fits(slot), "{slot:?}");
    }
    assert!(ConstArg::List(vec![ConstArg::Int(1)]).fits(SlotType::ConstVecU64));
    assert!(!ConstArg::List(vec![ConstArg::Str("x".into())]).fits(SlotType::ConstVecF64));
}

// ─── A2: json_text(None) ──────────────────────────────────────────

const JSON_TEXT: &str = "extern doc: json\nt := json_text(doc)\ne := str_eq(t, \"\")\n";

/// The text of a document that is not there is `None`, and so is every
/// comparison of it, on every engine; with a document it is its text.
#[test]
fn json_text_of_none_is_none() {
    for engine in engines_with_none() {
        let mut k = compile(JSON_TEXT, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(k.pull("t"), Value::None, "{engine}");
        assert_eq!(k.pull("e"), Value::None, "{engine}");
        k.set_input("doc", Value::Json(serde_json::json!([]).into()))
            .unwrap();
        assert_eq!(k.pull("t"), Value::Str("".into()), "{engine}");
        assert_eq!(k.pull("e"), Value::Bool(true), "{engine}");
        k.set_input("doc", Value::Json(serde_json::json!({"a": 3}).into()))
            .unwrap();
        assert_eq!(k.pull("t"), Value::Str("3".into()), "{engine}");
        assert_eq!(k.pull("e"), Value::Bool(false), "{engine}");
        k.set_input("doc", Value::None).unwrap();
        assert_eq!(k.pull("e"), Value::None, "{engine}: cleared again");
    }
}

// ─── A3: missing data reads as None ───────────────────────────────

const COLUMN: &str = "extern body: json\n\
    ids := body_column_i32(body, \"id\")\n\
    n := vec_len_i32(ids)\n\
    same := vec_set_eq_i32(ids, ids)\n";

/// A body that never arrived, one that is not a row set, and one with a
/// row that lacks the column have no column: `None`, and everything
/// computed from it is `None`, never an empty list that compares equal.
#[test]
fn a_missing_column_is_none_on_every_engine() {
    let json = |j: serde_json::Value| Value::Json(j.into());
    for engine in engines_with_none() {
        let mut k = compile(COLUMN, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(k.pull("ids"), Value::None, "{engine}: unset body");
        assert_eq!(k.pull("same"), Value::None, "{engine}: unset body");
        for missing in [
            serde_json::json!(5),
            serde_json::json!([{"id": 1}, {"other": 2}]),
            serde_json::json!([{"id": 1}, {"id": null}]),
            serde_json::json!({"rows": [{"id": "x"}]}),
        ] {
            k.set_input("body", json(missing.clone())).unwrap();
            assert_eq!(k.pull("ids"), Value::None, "{engine}: {missing}");
            assert_eq!(k.pull("n"), Value::None, "{engine}: {missing}");
            assert_eq!(k.pull("same"), Value::None, "{engine}: {missing}");
        }
        k.set_input("body", json(serde_json::json!([{"id": 4}, {"id": "9"}])))
            .unwrap();
        assert_eq!(k.pull("n"), Value::U64(2), "{engine}");
        assert_eq!(k.pull("same"), Value::Bool(true), "{engine}");
        // An empty row set is a real empty column.
        k.set_input("body", json(serde_json::json!([]))).unwrap();
        assert_eq!(k.pull("n"), Value::U64(0), "{engine}");
        assert_eq!(k.pull("same"), Value::Bool(true), "{engine}");
    }
}

/// The column types of the `body_column_<t>` family: every vector
/// carrier, and `str`.
const COLUMN_TYPES: [&str; 8] = ["i8", "i16", "i32", "i64", "f16", "f32", "f64", "str"];

/// The column `body_column_<t>` answers for `want`, the numbers or
/// strings it holds, as the list of its carrier (`vec_str` for `str`),
/// or `None`.
fn column_value(t: &str, want: Option<&[serde_json::Value]>) -> Value {
    use polydat::ast::SliceArc;
    use polydat::half::f16;
    let Some(items) = want else {
        return Value::None;
    };
    let nums = || items.iter().map(|j| j.as_f64().expect("a number"));
    match t {
        "i8" => Value::VecI8(SliceArc::from_vec(nums().map(|x| x as i8).collect())),
        "i16" => Value::VecI16(SliceArc::from_vec(nums().map(|x| x as i16).collect())),
        "i32" => Value::VecI32(SliceArc::from_vec(nums().map(|x| x as i32).collect())),
        "i64" => Value::VecI64(SliceArc::from_vec(nums().map(|x| x as i64).collect())),
        "f16" => Value::VecF16(SliceArc::from_vec(nums().map(f16::from_f64).collect())),
        "f32" => Value::VecF32(SliceArc::from_vec(nums().map(|x| x as f32).collect())),
        "f64" => Value::VecF64(SliceArc::from_vec(nums().collect())),
        "str" => Value::VecStr(SliceArc::from_vec(
            items
                .iter()
                .map(|j| j.as_str().expect("a string").into())
                .collect(),
        )),
        other => panic!("no column type {other}"),
    }
}

/// A body, and the column `v` each of [`COLUMN_TYPES`] reads from it:
/// `Some` of the values, or `None` where the column does not exist or
/// holds a value that is not of the type.
#[allow(clippy::type_complexity)]
fn column_cases() -> Vec<(serde_json::Value, [Option<Vec<serde_json::Value>>; 8])> {
    use serde_json::json;
    let all = |v: serde_json::Value| -> Option<Vec<serde_json::Value>> {
        Some(v.as_array().expect("an array").clone())
    };
    let numbers = |v: serde_json::Value, str_col: Option<Vec<serde_json::Value>>| {
        let col = all(v);
        [
            col.clone(),
            col.clone(),
            col.clone(),
            col.clone(),
            col.clone(),
            col.clone(),
            col,
            str_col,
        ]
    };
    let only = |types: &[&str], v: serde_json::Value| {
        COLUMN_TYPES.map(|t| types.contains(&t).then(|| all(v.clone())).flatten())
    };
    vec![
        // Integers, one as an adapter's text, read by every number type.
        (
            json!([{"v": 1}, {"v": "-2"}]),
            numbers(json!([1, -2]), None),
        ),
        // No rows: every type's column is empty.
        (json!({"rows": []}), numbers(json!([]), all(json!([])))),
        // Out of the narrow integer ranges.
        (
            json!([{"v": 200}]),
            only(&["i16", "i32", "i64", "f16", "f32", "f64"], json!([200])),
        ),
        (
            json!([{"v": 40000}]),
            only(&["i32", "i64", "f16", "f32", "f64"], json!([40000])),
        ),
        (
            json!([{"v": 3_000_000_000u64}]),
            only(&["i64", "f32", "f64"], json!([3_000_000_000u64])),
        ),
        // A fraction is no integer; beyond f32 is no f16 or f32.
        (
            json!([{"v": 1.5}, {"v": "-0.25"}]),
            only(&["f16", "f32", "f64"], json!([1.5, -0.25])),
        ),
        (json!([{"v": 1e300}]), only(&["f64"], json!([1e300]))),
        // Text that names no finite number is a number of no type.
        (json!([{"v": "NaN"}]), only(&["str"], json!(["NaN"]))),
        (json!([{"v": "inf"}]), only(&["str"], json!(["inf"]))),
        (
            json!([{"v": "a"}, {"v": "b"}]),
            only(&["str"], json!(["a", "b"])),
        ),
        // A single row at the top level.
        (json!({"v": "x"}), only(&["str"], json!(["x"]))),
        // A missing, `null` or boolean value, a mixed column, and a
        // body of no row shape: no column of any type.
        (json!([{"v": 1}, {"w": 2}]), only(&[], json!([]))),
        (json!([{"v": null}]), only(&[], json!([]))),
        (json!([{"v": true}]), only(&[], json!([]))),
        (json!([{"v": "a"}, {"v": 1}]), only(&[], json!([]))),
        (json!(5), only(&[], json!([]))),
    ]
}

/// Every `body_column_<t>` reads its column as `body_column_i32` does:
/// `None` for a body that never arrived, is of no row shape, or has a
/// row whose value is missing or not of the type; a number out of the
/// type's range, a fraction for an integer, and text naming no finite
/// number are not of it. On every engine that keeps a `None`, in every
/// provenance mode and with cones forced.
#[test]
fn every_body_column_is_none_for_a_value_not_of_its_type() {
    let mut engines = engines_with_none();
    if cfg!(feature = "jit") {
        engines.push(Engine::Interpreter(polydat::JitMode::Force));
    }
    let cases = column_cases();
    for (i, t) in COLUMN_TYPES.iter().enumerate() {
        let source = format!("extern body: json\nc := body_column_{t}(body, \"v\")\n");
        for &engine in &engines {
            let mut k = compile(&source, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            assert_eq!(k.pull("c"), Value::None, "{engine} {t}: unset body");
            for (body, want) in &cases {
                k.set_input("body", Value::Json(body.clone().into()))
                    .unwrap();
                assert_eq!(
                    k.pull("c"),
                    column_value(t, want[i].as_deref()),
                    "{engine} body_column_{t} of {body}"
                );
            }
        }
    }
}

/// A program reading every column type from a body built from text,
/// which has a value when the program is built.
fn every_column_source() -> String {
    let mut source = String::from("extern s: str = \"[{\\\"v\\\": 1}]\"\nj := str_to_json(s)\n");
    for t in COLUMN_TYPES {
        source.push_str(&format!("c_{t} := body_column_{t}(j, \"v\")\n"));
    }
    source
}

/// Every `body_column_<t>` runs in native code, as `body_column_i32`
/// does: its kit says when it answers `None`.
#[test]
fn every_body_column_runs_in_native_code() {
    if !cfg!(feature = "jit") {
        return;
    }
    let source = every_column_source();
    for engine in [
        Engine::Native(polydat::Provenance::Auto),
        Engine::Native(polydat::Provenance::Raw),
        Engine::Interpreter(polydat::JitMode::Force),
    ] {
        let k = compile(&source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let regions = k.regions();
        for t in COLUMN_TYPES {
            let name = format!("c_{t}");
            let (_, region) = regions
                .region_of_output(&name)
                .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
            assert_eq!(
                region.kind,
                polydat::RegionKind::NativeSegment,
                "{engine}: `{name}` is not in native code: {region:?}"
            );
            let node = region
                .nodes
                .iter()
                .find(|node| node.names.contains(&name))
                .unwrap_or_else(|| panic!("{engine}: the node of `{name}`"));
            assert_eq!(node.not_native, None, "{engine}: `{name}`");
        }
    }
}

/// Pure native keeps no `None`: a column a body does not hold fails
/// there by name, for every column type, and is read as on every
/// engine when the body holds it.
#[test]
fn pure_native_refuses_a_missing_column_by_name() {
    let Some(engine) = pure_native() else {
        return;
    };
    for t in COLUMN_TYPES {
        let source = format!(
            "extern s: str = \"[]\"\nj := str_to_json(s)\nc := body_column_{t}(j, \"v\")\n"
        );
        let mut k = compile(&source, &CompileOptions::default().engine(engine)).unwrap();
        assert_eq!(k.pull("c"), column_value(t, Some(&[])), "{t}: no rows");
        k.set_input("s", Value::Str("[{\"w\": 1}]".into())).unwrap();
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("c")))
            .expect_err("pure native cannot answer None");
        let text = failure
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default();
        assert!(
            text.contains(&format!("body_column_{t} answered None")),
            "{text}"
        );
    }
}

const LIST: &str = "v := str_to_vec_i32(\"[5, -6, 7]\")\n\
    a := vec_at_i32(v, cycle)\n\
    d := default_or(a, 99 as i64)\n\
    w := str_to_vec_i64(\"[5, -6, 7]\")\n\
    b := vec_at_i64(w, cycle)\n\
    f := str_to_vec_f64(\"[1.5]\")\n\
    g := vec_at_f64(f, cycle)\n\
    h := str_to_vec_f32(\"[2.5]\")\n\
    i := vec_at_f32(h, cycle)\n";

/// An element past the end does not exist: `None`, which propagates,
/// and which `default_or` replaces. Within the list it is the element.
#[test]
fn an_element_past_the_end_is_none_on_every_engine() {
    // `99 as i64` is not a fusion the grammar has; the fallback is an
    // extern of the value's type.
    let source = String::from("extern fb: i64 = 99\n") + &LIST.replace("99 as i64", "fb");
    for engine in engines_with_none() {
        let mut k = compile(&source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{e}"));
        for (cycle, a, g) in [
            (0u64, Some(5i64), Some(1.5)),
            (1, Some(-6), None),
            (3, None, None),
        ] {
            k.put_coordinates(&[cycle]);
            let want_a = a.map_or(Value::None, Value::I64);
            assert_eq!(k.pull("a"), want_a, "{engine} at {cycle}");
            assert_eq!(k.pull("b"), want_a, "{engine} at {cycle}");
            assert_eq!(
                k.pull("d"),
                Value::I64(a.unwrap_or(99)),
                "{engine} at {cycle}"
            );
            assert_eq!(
                k.pull("g"),
                g.map_or(Value::None, Value::F64),
                "{engine} at {cycle}"
            );
            assert_eq!(
                k.pull("i"),
                g.map(|_| Value::F64(2.5)).unwrap_or(Value::None),
                "{engine} at {cycle}"
            );
        }
    }
}

const EMPTY: &str = "e := str_to_vec_i32(\"[]\")\n\
    lo := vec_min_i32(e)\n\
    hi := vec_max_i32(e)\n\
    v := str_to_vec_i64(\"[3, -1]\")\n\
    lo64 := vec_min_i64(v)\n\
    hi64 := vec_max_i64(v)\n\
    n := vec_len_i32(e)\n";

/// The smallest and largest of nothing do not exist; a count of nothing
/// is a real 0. Constant here, so the build folds them: a kernel the
/// program creates keeps the folded `None`.
#[test]
fn the_extremes_of_an_empty_list_are_none_on_every_engine() {
    for engine in engines_with_none() {
        let k = compile(EMPTY, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{e}"));
        let program = k.into_program();
        for mut k in [program.clone().create_kernel(), program.create_kernel()] {
            assert_eq!(k.pull("lo"), Value::None, "{engine}");
            assert_eq!(k.pull("hi"), Value::None, "{engine}");
            assert_eq!(k.pull("lo64"), Value::I64(-1), "{engine}");
            assert_eq!(k.pull("hi64"), Value::I64(3), "{engine}");
            assert_eq!(k.pull("n"), Value::U64(0), "{engine}");
        }
    }
}

/// Pure native keeps no `None`: a node that answers one fails there by
/// name, and answers as on every engine when it has a value.
#[test]
fn pure_native_refuses_a_none_a_node_answers() {
    let Some(engine) = pure_native() else {
        return;
    };
    let source = "v := str_to_vec_i32(\"[5]\")\na := vec_at_i32(v, cycle)\n";
    let mut k = compile(source, &CompileOptions::default().engine(engine)).unwrap();
    k.put_coordinates(&[0]);
    assert_eq!(k.pull("a"), Value::I64(5));
    k.put_coordinates(&[1]);
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("a")))
        .expect_err("pure native cannot answer None");
    let text = failure
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
    assert!(text.contains("vec_at_i32 answered None"), "{text}");
}

/// A constant whose value is `None` is refused on pure native when the
/// kernel is built, naming it as the program wrote it: the binding that
/// names it, or the call at its position where it is part of an
/// expression, never a catalog port (`vec_max_i32 (output 'output')`).
/// Every other engine keeps the `None`.
#[test]
fn pure_native_names_a_none_constant_by_what_the_program_wrote() {
    let cases = [
        (
            "input cycle: u64\nconst m := vec_max_i32(str_to_vec_i32(\"[]\"))\nq := to_json(m)\n",
            "the constant 'm' (vec_max_i32) is None",
        ),
        (
            "input cycle: u64\nq := to_json(vec_max_i32(str_to_vec_i32(\"[]\")))\n",
            "the constant `vec_max_i32(…)` at line 2, col 14 is None",
        ),
    ];
    for (source, want) in cases {
        for engine in engines_with_none() {
            let mut k = compile(source, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            k.put_coordinates(&[0]);
            // `to_json` of a `None` is JSON `null`.
            assert!(
                matches!(k.pull("q"), Value::Json(ref j) if j.is_null()),
                "{engine}"
            );
        }
        if !cfg!(feature = "jit") {
            continue;
        }
        for provenance in [
            polydat::Provenance::Auto,
            polydat::Provenance::Raw,
            polydat::Provenance::PushPull,
        ] {
            let engine = Engine::PureNative(provenance);
            let text = refusal(source, engine);
            assert!(text.contains(want), "{engine}: {text}");
            assert!(!text.contains("(output '"), "{engine}: {text}");
        }
    }
}

/// Every node that may answer `None` for present inputs, each per
/// cycle: `s` is `[1, <cycle>]`, so `a` and `b` are past the end from
/// cycle 2 on, `r` reads rows that are not rows, and `c` and `d` are
/// downstream of `a`, one fused with it and one reading it across a
/// boundary through a node that takes a `None` itself. `y` depends on
/// none of them.
const ANSWERS: &str = "extern fb: i64 = 99\n\
    s := str_concat(\"[1, \", cycle, \"]\")\n\
    v := str_to_vec_i32(s)\n\
    w := str_to_vec_i64(s)\n\
    a := vec_at_i32(v, cycle)\n\
    c := a as f64\n\
    d := default_or(a, fb)\n\
    b := vec_at_i64(w, cycle)\n\
    lo := vec_min_i32(v)\n\
    hi := vec_max_i64(w)\n\
    j := str_to_json(s)\n\
    r := body_column_i32(j, \"id\")\n\
    n := array_len(j)\n\
    e := array_at(j, cycle)\n\
    o := str_to_json(str_concat(\"{\\\"k\\\": \", cycle, \"}\"))\n\
    f := json_field(o, \"k\")\n\
    m := json_field(o, \"missing\")\n\
    y := u64_add(cycle, 1)\n";

/// The outputs of [`ANSWERS`] a node that may answer `None` produces.
const ANSWERING: [&str; 11] = ["a", "b", "lo", "hi", "j", "r", "n", "e", "o", "f", "m"];

/// [`ANSWERS`] without `r` and `m`, whose answer is `None` at every
/// cycle: every `None` in it comes and goes.
fn transient_answers() -> String {
    ANSWERS
        .lines()
        .filter(|line| !line.starts_with("r :=") && !line.starts_with("m :="))
        .map(|line| format!("{line}\n"))
        .collect()
}

/// Every output of [`transient_answers`].
const ANSWER_OUTPUTS: [&str; 13] = [
    "a", "c", "d", "b", "lo", "hi", "j", "n", "e", "o", "f", "y", "s",
];

/// A node that may answer `None` runs in native code: its kit says
/// when it does, and the native run leaves there. On native it is in a
/// native segment, and on the interpreter in a cone.
#[test]
fn a_node_that_answers_none_runs_in_native_code() {
    if !cfg!(feature = "jit") {
        return;
    }
    for engine in [
        Engine::Native(polydat::Provenance::Auto),
        Engine::Native(polydat::Provenance::Raw),
        Engine::Interpreter(polydat::JitMode::Force),
    ] {
        let k = compile(ANSWERS, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let regions = k.regions();
        for name in ANSWERING {
            let (_, region) = regions
                .region_of_output(name)
                .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
            assert_eq!(
                region.kind,
                polydat::RegionKind::NativeSegment,
                "{engine}: `{name}` is not in native code: {region:?}"
            );
            let node = region
                .nodes
                .iter()
                .find(|node| node.names.iter().any(|n| n == name))
                .unwrap_or_else(|| panic!("{engine}: the node of `{name}`"));
            assert_eq!(node.not_native, None, "{engine}: `{name}`");
        }
    }
}

/// What every output of [`transient_answers`] is at `cycle`, as the
/// interpreter with no cone answers it.
fn answers_at(cycle: u64) -> Vec<Value> {
    let mut k = compile(
        &transient_answers(),
        &CompileOptions::default().engine(Engine::Interpreter(polydat::JitMode::Off)),
    )
    .unwrap();
    k.put_coordinates(&[cycle]);
    ANSWER_OUTPUTS.iter().map(|name| k.pull(name)).collect()
}

/// Every engine answers what the interpreter does, through a sequence
/// that puts a `None` in and takes it out again, reading the outputs in
/// different subsets: a step whose answer was `None` and is a value
/// again leaves no `None` behind it, in a step it did not rerun or one
/// that reads it, and the outputs independent of it never see one.
#[test]
fn answers_agree_on_every_engine_as_none_comes_and_goes() {
    let source = transient_answers();
    let cycles = [0u64, 1, 3, 0, 5, 1, 2, 2, 0, 7, 1, 4, 4, 0];
    let want: Vec<Vec<Value>> = cycles.iter().map(|&c| answers_at(c)).collect();
    // A value and a `None` both happen, so the run goes both ways.
    assert_eq!(want[0][0], Value::I64(1));
    assert_eq!(want[2][0], Value::None);
    assert_eq!(want[2][1], Value::None);
    assert_eq!(want[2][2], Value::I64(99));
    let mut engines = engines_with_none();
    if cfg!(feature = "jit") {
        engines.push(Engine::Interpreter(polydat::JitMode::Force));
    }
    for engine in engines {
        let mut k = compile(&source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for (step, (&cycle, want)) in cycles.iter().zip(&want).enumerate() {
            k.put_coordinates(&[cycle]);
            // Every third step reads only the independent output, or
            // only the one downstream of a `None`, first; every other
            // one reads the downstream outputs before the node they
            // read.
            match step % 3 {
                0 => assert_eq!(k.pull("y"), want[11], "{engine} at {cycle}: y"),
                1 => assert_eq!(k.pull("c"), want[1], "{engine} at {cycle}: c"),
                _ => {}
            }
            let order: Vec<usize> = if step % 2 == 0 {
                (0..ANSWER_OUTPUTS.len()).collect()
            } else {
                (0..ANSWER_OUTPUTS.len()).rev().collect()
            };
            for i in order {
                assert_eq!(
                    k.pull(ANSWER_OUTPUTS[i]),
                    want[i],
                    "{engine} at {cycle}: {}",
                    ANSWER_OUTPUTS[i]
                );
            }
        }
    }
}

/// An extern cleared and set again while a node answers `None`: the
/// `None` the extern puts in leaves with it, and the one the node
/// answers stays until the node answers a value.
#[test]
fn an_answered_none_and_an_extern_none_come_and_go_apart() {
    let source = "extern k: u64 = 4\n\
        v := str_to_vec_i64(\"[3, 1]\")\n\
        x := vec_at_i64(v, cycle)\n\
        z := u64_add(k, cycle)\n\
        y := u64_add(cycle, 1)\n";
    for engine in engines_with_none() {
        let mut k = compile(source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.put_coordinates(&[5]);
        assert_eq!(k.pull("x"), Value::None, "{engine}");
        assert_eq!(k.pull("z"), Value::U64(9), "{engine}");
        k.set_input("k", Value::None).unwrap();
        assert_eq!(k.pull("z"), Value::None, "{engine}");
        assert_eq!(k.pull("x"), Value::None, "{engine}");
        assert_eq!(k.pull("y"), Value::U64(6), "{engine}");
        k.set_input("k", Value::U64(1)).unwrap();
        assert_eq!(k.pull("z"), Value::U64(6), "{engine}");
        assert_eq!(k.pull("x"), Value::None, "{engine}");
        k.put_coordinates(&[1]);
        assert_eq!(k.pull("x"), Value::I64(1), "{engine}");
        assert_eq!(k.pull("z"), Value::U64(2), "{engine}");
        k.set_input("k", Value::None).unwrap();
        k.put_coordinates(&[0]);
        assert_eq!(k.pull("x"), Value::I64(3), "{engine}");
        assert_eq!(k.pull("z"), Value::None, "{engine}");
        k.set_input("k", Value::U64(2)).unwrap();
        assert_eq!(k.pull("z"), Value::U64(2), "{engine}");
        assert_eq!(k.pull("y"), Value::U64(1), "{engine}");
    }
}

// ─── A4: stability's and is_stable's min_samples ──────────────────

/// One sample has no spread, so `min_samples` is at least 2, for
/// `stability` and for `is_stable` alike.
#[test]
fn is_stable_refuses_fewer_than_two_samples() {
    for base in [
        "extern s: vec_f64\n(level, stable) := stability(s, 0.05, X)\n",
        "extern s: vec_f64\nstable := is_stable(s, 0.05, X)\n",
    ] {
        for n in ["0", "1"] {
            refused_everywhere(
                &base.replace('X', n),
                &format!("min_samples must be >= 2, got {n}"),
            );
        }
        for engine in every_engine() {
            compile(
                &base.replace('X', "2"),
                &CompileOptions::default().engine(engine),
            )
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        }
    }
}

// ─── A5: the audit's nodes answer None for a value that does not exist ─

/// A program over every node the audit changed that reads no file: a
/// text `s`, a weight spec `spec` and a window `w` parsed from `ws`,
/// each set per step. Each extern has a value when the program is
/// built, so the nodes are placed as they are for a value.
const AUDITED: &str = "input cycle: u64\n\
    extern s: str = \"42\"\n\
    extern spec: str = \"a:1.0\"\n\
    extern ws: str = \"[5.0, 5.0]\"\n\
    w := str_to_vec_f64(ws)\n\
    n := str_to_u64(s)\n\
    d := str_digit_suffix(s)\n\
    v := normalize_vector(s)\n\
    r := regex_extract(s, \"([0-9]+)\")\n\
    b := from_base64(s)\n\
    b32 := from_base32(s)\n\
    p := dynamic_weighted_select(cycle, spec)\n\
    (level, stable) := stability(w, 0.05, 2)\n\
    y := u64_add(cycle, 1)\n";

/// The outputs of [`AUDITED`], in the order [`audited_answers`] gives
/// them.
const AUDITED_OUTPUTS: [&str; 10] = ["n", "d", "v", "r", "b", "b32", "p", "level", "stable", "y"];

/// The steps the audited program is driven through: `(s, spec, w)`.
fn audited_steps() -> Vec<(&'static str, &'static str, Vec<f64>)> {
    vec![
        ("42", "a:1.0", vec![5.0, 5.0]),
        ("label", "", vec![]),
        ("[3, 4]", "a:1.0", vec![1.0, 9.0]),
        ("AAEC", "", vec![]),
        ("label-17", "a:1.0", vec![2.0, 2.0, 2.0]),
        ("[3, x]", "", vec![5.0, 5.0]),
        ("AE======", "a:1.0", vec![]),
    ]
}

/// What each output of [`AUDITED`] is for a step: a value where one
/// exists and `None` where none does.
fn audited_answers(s: &str, spec: &str, w: &[f64], cycle: u64) -> Vec<Value> {
    let str_or_none = |v: Option<&str>| v.map_or(Value::None, |t| Value::Str(t.into()));
    let bytes_or_none = |v: Option<&[u8]>| v.map_or(Value::None, |b| Value::Bytes(b.into()));
    let number = s.parse::<u64>().ok();
    let suffix = match s {
        "42" => Some(42),
        "label-17" => Some(17),
        _ => None,
    };
    let normal = match s {
        "[3, 4]" => Some("[0.6,0.8]"),
        _ => None,
    };
    let digits = match s {
        "42" => Some("42"),
        "label-17" => Some("17"),
        "[3, 4]" | "[3, x]" => Some("3"),
        _ => None,
    };
    let base64: Option<&[u8]> = match s {
        "AAEC" => Some(&[0, 1, 2]),
        _ => None,
    };
    let base32: Option<&[u8]> = match s {
        "AE======" => Some(&[1]),
        _ => None,
    };
    let (level, stable) = match w {
        [] => (Value::None, Value::None),
        [a, b] if a == b => (Value::F64(*a), Value::Bool(true)),
        [1.0, 9.0] => (Value::F64(5.0), Value::Bool(false)),
        [2.0, 2.0, 2.0] => (Value::F64(2.0), Value::Bool(true)),
        other => panic!("no answer for the window {other:?}"),
    };
    vec![
        number.map_or(Value::None, Value::U64),
        suffix.map_or(Value::None, Value::U64),
        str_or_none(normal),
        str_or_none(digits),
        bytes_or_none(base64),
        bytes_or_none(base32),
        str_or_none((!spec.is_empty()).then_some("a")),
        level,
        stable,
        Value::U64(cycle + 1),
    ]
}

/// Every node the audit changed answers `None` where the value it reads
/// does not exist, and its value where it does, on every engine that
/// keeps a `None`, in every provenance mode and with cones forced, as
/// the `None` comes and goes. The output that reads none of them never
/// sees one.
#[test]
fn the_audited_nodes_answer_none_for_a_missing_value_on_every_engine() {
    let mut engines = engines_with_none();
    if cfg!(feature = "jit") {
        engines.push(Engine::Interpreter(polydat::JitMode::Force));
    }
    for engine in engines {
        let mut k = compile(AUDITED, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for (step, (s, spec, w)) in audited_steps().into_iter().enumerate() {
            let cycle = step as u64;
            k.set_input("s", Value::Str(s.into())).unwrap();
            k.set_input("spec", Value::Str(spec.into())).unwrap();
            let ws: Vec<String> = w.iter().map(|x| format!("{x:?}")).collect();
            k.set_input("ws", Value::Str(format!("[{}]", ws.join(", ")).into()))
                .unwrap();
            k.put_coordinates(&[cycle]);
            let want = audited_answers(s, spec, &w, cycle);
            let order: Vec<usize> = if step % 2 == 0 {
                (0..AUDITED_OUTPUTS.len()).collect()
            } else {
                (0..AUDITED_OUTPUTS.len()).rev().collect()
            };
            for i in order {
                assert_eq!(
                    k.pull(AUDITED_OUTPUTS[i]),
                    want[i],
                    "{engine} at {s:?} {spec:?} {w:?}: {}",
                    AUDITED_OUTPUTS[i]
                );
            }
        }
    }
}

/// The audited nodes keep their place in native code: their kits say
/// when they answer `None`.
#[test]
fn the_audited_nodes_run_in_native_code() {
    if !cfg!(feature = "jit") {
        return;
    }
    for engine in [
        Engine::Native(polydat::Provenance::Auto),
        Engine::Interpreter(polydat::JitMode::Force),
    ] {
        let k = compile(AUDITED, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let regions = k.regions();
        for name in ["n", "d", "v", "r", "b", "b32", "p", "level"] {
            let (_, region) = regions
                .region_of_output(name)
                .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
            assert_eq!(
                region.kind,
                polydat::RegionKind::NativeSegment,
                "{engine}: `{name}` is not in native code: {region:?}"
            );
        }
    }
}

/// Pure native keeps no `None`: an audited node that answers one fails
/// there by name.
#[test]
fn pure_native_refuses_a_none_an_audited_node_answers() {
    let Some(engine) = pure_native() else {
        return;
    };
    let source = "extern s: str = \"x\"\nn := str_to_u64(s)\n";
    let mut k = compile(source, &CompileOptions::default().engine(engine)).unwrap();
    k.set_input("s", Value::Str("7".into())).unwrap();
    assert_eq!(k.pull("n"), Value::U64(7));
    k.set_input("s", Value::Str("seven".into())).unwrap();
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("n")))
        .expect_err("pure native cannot answer None");
    let text = failure
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
    assert!(text.contains("str_to_u64 answered None"), "{text}");
}

/// A file a test writes for a data node to read, under the target's
/// scratch space, overwritten on each run.
///
/// Answers the path as the body of a program's string literal: a `\`
/// and a `"` escaped, so a Windows path (`…\target\tmp\…`) reads as
/// itself and not as `\t` escapes.
fn data_file(name: &str, content: &str) -> String {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("absent_values");
    std::fs::create_dir_all(&dir).expect("create the data directory");
    let path = dir.join(name);
    std::fs::write(&path, content).expect("write the data file");
    path.to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

/// A CSV row too short to hold the column, and a JSONL line whose path
/// reaches nothing or `null`, have no value there: `None`, on every
/// engine. A field that is present, empty or not, is its text.
#[test]
fn a_data_file_field_that_is_not_there_is_none_on_every_engine() {
    let csv = data_file("short_rows.csv", "a,b\n1,2\n3\n4,\n");
    let jsonl = data_file(
        "missing_fields.jsonl",
        "{\"k\": 1}\n{\"k\": null}\n{}\n{\"k\": \"t\"}\n",
    );
    let source = format!(
        "input cycle: u64\n\
         c := csv_field(cycle, \"{csv}\", \"b\")\n\
         j := jsonl_field(cycle, \"{jsonl}\", \"k\")\n"
    );
    let str_or_none = |v: Option<&str>| v.map_or(Value::None, |t| Value::Str(t.into()));
    for engine in engines_with_none() {
        let mut k = compile(&source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{e}"));
        for (cycle, c, j) in [
            (0u64, Some("2"), Some("1")),
            (1, None, None),
            (2, Some(""), None),
            (3, Some("2"), Some("t")),
            (4, None, Some("1")),
        ] {
            k.put_coordinates(&[cycle]);
            assert_eq!(k.pull("c"), str_or_none(c), "{engine} at {cycle}: c");
            assert_eq!(k.pull("j"), str_or_none(j), "{engine} at {cycle}: j");
        }
    }
}

/// A constant that names nothing to draw from is refused when the
/// program is built, where the node made up what it answered: a string
/// drawn from a charset with no characters, and a row in a format no
/// emitter writes.
#[test]
fn a_constant_that_names_nothing_is_refused() {
    refused_everywhere(
        "o := char_buf(cycle, \"\", 4)\n",
        "char_buf: the charset \"\" names no characters",
    );
    refused_everywhere(
        "o := emit_row(\"xml\", \"c\", cycle)\n",
        "format must be one of map, csv, jsonl, json or text, got \"xml\"",
    );
}

// ─── A6: a narrow float literal that overflows ───────────────────

/// A float literal, an integer literal, a `shared` initializer and a
/// `name=value` assignment outside an `f32`'s or `f16`'s finite range
/// are refused when the program is built, on every engine, as every
/// starting value out of its type's range is: the input's default
/// refused with `WriteError::OutOfRange`, naming the slot, the type and
/// the value as written. The narrowing would round them to an infinity,
/// which is not the number written. A finite literal that rounds to a
/// finite value is that value.
#[test]
fn a_narrow_float_literal_out_of_range_is_refused() {
    let f32_range = "[-3.4028235e38, 3.4028235e38]";
    let f16_range = "[-65504.0, 65504.0]";
    let refused = |slot: &str, ty: &str, value: &str, range: &str| {
        format!(
            "an input's default: out of range writing to slot '{slot}', declared {ty}: \
             value {value} out of {ty} range {range}"
        )
    };
    for (source, want) in [
        (
            "extern d: f32 = 1e300\no := d as f64\n",
            refused("d", "f32", "1e300", f32_range),
        ),
        (
            "extern d: f32 = -1e300\no := d as f64\n",
            refused("d", "f32", "-1e300", f32_range),
        ),
        (
            "extern h: f16 = 70000\no := h as f64\n",
            refused("h", "f16", "70000", f16_range),
        ),
        (
            "extern h: f16 = 1e5\no := h as f64\n",
            refused("h", "f16", "100000.0", f16_range),
        ),
        (
            "shared d: f32 := 1e300\no := d as f64\n",
            refused("d", "f32", "1e300", f32_range),
        ),
    ] {
        refused_everywhere(source, &want);
    }
    // In range, `0.1` is the nearest `f32`, and the largest finite
    // values are themselves.
    for (source, want) in [
        ("extern d: f32 = 0.1\no := d as f64\n", f64::from(0.1f32)),
        (
            "extern d: f32 = 3.4028234663852886e38\no := d as f64\n",
            f64::from(f32::MAX),
        ),
        ("extern h: f16 = 65504\no := h as f64\n", 65504.0),
    ] {
        let mut engines = every_engine();
        engines.extend(pure_native());
        for engine in engines {
            let mut k = compile(source, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"));
            assert_eq!(k.pull("o"), Value::F64(want), "{engine}: {source}");
        }
    }
}

/// `name=value` text for a narrow float is held to the type's range as
/// a literal is, and the spelled infinity converts to one.
#[test]
fn a_narrow_float_assignment_out_of_range_is_refused() {
    use polydat::dsl::transform::assign_values;
    let assigned = |value: &str, engine: Engine| {
        let src = "extern d: f32 = 1.0\no := d as f64\n";
        let tokens = polydat::dsl::lexer::lex(src).unwrap();
        let mut ast = polydat::dsl::parser::parse(tokens).unwrap();
        assign_values(&mut ast, &[("d".to_string(), value.to_string())]).unwrap();
        polydat::dsl::compile::compile(
            &polydat::dsl::pprint::pp_file(&ast),
            &polydat::dsl::compile::CompileOptions::default().engine(engine),
        )
    };
    let mut engines = every_engine();
    engines.extend(pure_native());
    for engine in engines {
        match assigned("1e300", engine) {
            Ok(_) => panic!("{engine}: d=1e300 built"),
            Err(e) => assert!(
                e.to_string().contains(
                    "an input's default: out of range writing to slot 'd', declared f32: \
                               value 1e300 out of f32 range [-3.4028235e38, 3.4028235e38]"
                ),
                "{engine}: {e}"
            ),
        }
        let mut k = assigned("inf", engine).unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(k.pull("o"), Value::F64(f64::INFINITY), "{engine}");
        let mut k = assigned("0.1", engine).unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(k.pull("o"), Value::F64(f64::from(0.1f32)), "{engine}");
    }
}

/// A host converts with `convert::to_port` before it writes: an `f64`
/// outside a narrow float's range is refused there, naming the value,
/// where it became an infinity, and the write of what does convert is
/// read on every engine. A write is never converted, so the `f64`
/// itself is refused by the slot.
#[test]
fn a_host_value_out_of_a_narrow_float_range_is_refused_by_to_port() {
    use polydat::convert::{ConvertRefusal, to_port};
    use polydat::kernel::RefusedValue;
    for (value, to, given) in [
        (Value::F64(1e300), PortType::F32, RefusedValue::Float(1e300)),
        (Value::F64(-1e39), PortType::F32, RefusedValue::Float(-1e39)),
        (Value::F64(1e5), PortType::F16, RefusedValue::Float(1e5)),
        (
            Value::Str("1e300".into()),
            PortType::F32,
            RefusedValue::Text("1e300".into()),
        ),
    ] {
        let err = to_port(value.clone(), to).expect_err("out of range");
        assert_eq!(
            err.refusal,
            ConvertRefusal::OutOfRange(given.clone()),
            "{value:?} to {to}: {err}"
        );
        assert_eq!(
            err.to_string(),
            format!(
                "out of range converting {} to {to}: {}",
                value.type_name(),
                given.reason(to)
            )
        );
    }
    for (value, to) in [
        (Value::F64(f64::INFINITY), PortType::F32),
        (Value::F64(f64::NEG_INFINITY), PortType::F16),
        (Value::Str("-inf".into()), PortType::F32),
    ] {
        to_port(value.clone(), to).unwrap_or_else(|e| panic!("{value:?} to {to}: {e}"));
    }
    let mut engines = every_engine();
    engines.extend(pure_native());
    for engine in engines {
        let mut k = compile(
            "extern d: f32 = 1.0\no := d as f64\n",
            &CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert!(
            k.set_input("d", Value::F64(1e300)).is_err(),
            "{engine}: an f64 written to an f32 slot"
        );
        k.set_input("d", to_port(Value::F64(0.5), PortType::F32).unwrap())
            .unwrap();
        assert_eq!(k.pull("o"), Value::F64(0.5), "{engine}");
    }
}

// ─── A7: arithmetic with no answer ────────────────────────────────

/// Every node lowered to a dedicated native operation that may have no
/// answer, each per cycle: `m` is `cycle % 3`, so the division, the
/// remainder and the multiples by it have none at every third cycle;
/// the checked operations leave `u64` past a cycle; `n` is NaN below
/// cycle 2, and `h` is not positive up to cycle 2. `d` takes the
/// quotient's `None` itself, `w` reads it fused, and `y` depends on
/// none of them.
const ARITH: &str = "m := u64_mod(cycle, 3)\n\
    q := u64_div(100, m)\n\
    r := u64_mod(100, m)\n\
    d := default_or(q, 7)\n\
    w := u64_add(q, 1)\n\
    ca := checked_add(cycle, 18446744073709551613)\n\
    cs := checked_sub(cycle, 2)\n\
    cm := checked_mul(cycle, 4611686018427387904)\n\
    ct := ceil_to_multiple(10, m)\n\
    ma := multiples_at_least(10, m)\n\
    h := f64_sub(to_f64(cycle), 2.0)\n\
    n := sqrt(h)\n\
    t1 := trunc_u64(n)\n\
    t2 := round_u64(n)\n\
    t3 := trunc_u64(n)\n\
    t4 := round_u64(n)\n\
    t5 := floor_u64(n)\n\
    t6 := ceil_u64(n)\n\
    b1 := floor_base10(h)\n\
    b2 := ceiling_decade(h)\n\
    b3 := closest_binomial(h)\n\
    b4 := floor_fibonacci(h)\n\
    b5 := closest_fibonacci(h)\n\
    fd := f64_div(100.0, to_f64(m))\n\
    fm := f64_mod(100.0, to_f64(m))\n\
    y := u64_add(cycle, 1)\n";

/// The outputs of [`ARITH`] a node that may answer `None` produces.
const ARITH_ANSWERING: [&str; 20] = [
    "q", "r", "ca", "cs", "cm", "ct", "ma", "t1", "t2", "t3", "t4", "t5", "t6", "b1", "b2", "b3",
    "b4", "b5", "fd", "fm",
];

/// Every output of [`ARITH`] [`arith_answers`] answers, in its order.
const ARITH_OUTPUTS: [&str; 24] = [
    "q", "r", "d", "w", "ca", "cs", "cm", "ct", "ma", "t1", "t2", "t3", "t4", "t5", "t6", "b1",
    "b2", "b3", "b4", "b5", "y", "m", "fd", "fm",
];

/// What every output of [`ARITH_OUTPUTS`] is at `cycle`, from the rule:
/// a quotient by zero, a checked result outside `u64`, an integer of
/// NaN and a round number of a value that is not positive are `None`.
fn arith_answers(cycle: u64) -> Vec<Value> {
    use polydat::numeric::round_numbers as rn;
    let int = |v: Option<u64>| v.map_or(Value::None, Value::U64);
    let float = |v: Option<f64>| v.map_or(Value::None, Value::F64);
    let m = cycle % 3;
    let q = 100u64.checked_div(m);
    let h = cycle as f64 - 2.0;
    let n = h.sqrt();
    let of_nan = |f: fn(f64) -> f64| int((!n.is_nan()).then(|| f(n) as u64));
    vec![
        int(q),
        int(100u64.checked_rem(m)),
        Value::U64(q.unwrap_or(7)),
        int(q.map(|q| q + 1)),
        int(cycle.checked_add(u64::MAX - 2)),
        int(cycle.checked_sub(2)),
        int(cycle.checked_mul(1 << 62)),
        int((m != 0).then(|| 10u64.div_ceil(m) * m)),
        int((m != 0).then(|| 10u64.div_ceil(m))),
        of_nan(f64::trunc),
        of_nan(f64::round),
        of_nan(f64::trunc),
        of_nan(f64::round),
        of_nan(f64::floor),
        of_nan(f64::ceil),
        float(rn::floor_base10(h)),
        float(rn::ceiling_decade(h)),
        float(rn::closest_binomial(h)),
        float(rn::floor_fibonacci(h)),
        float(rn::closest_fibonacci(h)),
        Value::U64(cycle + 1),
        Value::U64(m),
        float((m != 0).then(|| 100.0 / m as f64)),
        float((m != 0).then(|| 100.0 % m as f64)),
    ]
}

/// The cycles [`ARITH`] runs through: every `None` comes and goes, in
/// both directions, and a cycle repeats.
const ARITH_CYCLES: [u64; 16] = [0, 1, 2, 3, 4, 5, 0, 3, 1, 6, 2, 2, 0, 7, 4, 3];

/// Each node of [`ARITH`] answers `None` where its operation has no
/// answer, and its value where it has one, on every engine that keeps a
/// `None`, in every provenance mode and with cones forced, as the
/// `None` comes and goes and the outputs are read in different orders.
/// The `None` reaches the fused reader of it and the fallback, and the
/// output that reads none of them never sees one.
#[test]
fn arithmetic_with_no_answer_is_none_on_every_engine() {
    let want: Vec<Vec<Value>> = ARITH_CYCLES.iter().map(|&c| arith_answers(c)).collect();
    // Both a value and a `None` happen for every answering output.
    for name in ARITH_ANSWERING {
        let i = ARITH_OUTPUTS.iter().position(|o| *o == name).unwrap();
        assert!(
            want.iter().any(|w| w[i] == Value::None),
            "{name} is never None"
        );
        assert!(
            want.iter().any(|w| w[i] != Value::None),
            "{name} is always None"
        );
    }
    let mut engines = engines_with_none();
    if cfg!(feature = "jit") {
        engines.push(Engine::Interpreter(polydat::JitMode::Force));
    }
    for engine in engines {
        let mut k = compile(ARITH, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for (step, (&cycle, want)) in ARITH_CYCLES.iter().zip(&want).enumerate() {
            k.put_coordinates(&[cycle]);
            // Every third step reads the independent output, or the
            // fused reader of the quotient, first.
            match step % 3 {
                0 => assert_eq!(k.pull("y"), want[20], "{engine} at {cycle}: y"),
                1 => assert_eq!(k.pull("w"), want[3], "{engine} at {cycle}: w"),
                _ => {}
            }
            let order: Vec<usize> = if step % 2 == 0 {
                (0..ARITH_OUTPUTS.len()).collect()
            } else {
                (0..ARITH_OUTPUTS.len()).rev().collect()
            };
            for i in order {
                assert_eq!(
                    k.pull(ARITH_OUTPUTS[i]),
                    want[i],
                    "{engine} at {cycle}: {}",
                    ARITH_OUTPUTS[i]
                );
            }
        }
    }
}

/// The nodes of [`ARITH`] keep their place in native code: a dedicated
/// operation tests for its `None` and leaves there. On native each is
/// in a native segment, and on the interpreter in a cone.
#[test]
fn arithmetic_with_no_answer_runs_in_native_code() {
    if !cfg!(feature = "jit") {
        return;
    }
    for engine in [
        Engine::Native(polydat::Provenance::Auto),
        Engine::Native(polydat::Provenance::Raw),
        Engine::Interpreter(polydat::JitMode::Force),
    ] {
        let k = compile(ARITH, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let regions = k.regions();
        for name in ARITH_ANSWERING {
            let (_, region) = regions
                .region_of_output(name)
                .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
            assert_eq!(
                region.kind,
                polydat::RegionKind::NativeSegment,
                "{engine}: `{name}` is not in native code: {region:?}"
            );
            let node = region
                .nodes
                .iter()
                .find(|node| node.names.iter().any(|n| n == name))
                .unwrap_or_else(|| panic!("{engine}: the node of `{name}`"));
            assert_eq!(node.not_native, None, "{engine}: `{name}`");
        }
    }
}

/// Pure native keeps no `None`: each node of [`ARITH`] answers its value
/// there, and fails by name, with the inputs it read, where its answer
/// is `None`. After the failure the kernel answers a value again.
#[test]
fn pure_native_refuses_arithmetic_with_no_answer() {
    let Some(engine) = pure_native() else {
        return;
    };
    // (node, its call, a cycle with an answer, one with none)
    let cases = [
        ("u64_div", "u64_div(100, u64_mod(cycle, 3))", 1u64, 0u64),
        ("u64_mod", "u64_mod(100, u64_mod(cycle, 3))", 2, 3),
        (
            "checked_add",
            "checked_add(cycle, 18446744073709551613)",
            1,
            5,
        ),
        ("checked_sub", "checked_sub(cycle, 2)", 4, 1),
        (
            "checked_mul",
            "checked_mul(cycle, 4611686018427387904)",
            3,
            4,
        ),
        (
            "ceil_to_multiple",
            "ceil_to_multiple(10, u64_mod(cycle, 3))",
            1,
            0,
        ),
        (
            "multiples_at_least",
            "multiples_at_least(10, u64_mod(cycle, 3))",
            2,
            0,
        ),
        (
            "trunc_u64",
            "trunc_u64(sqrt(f64_sub(to_f64(cycle), 2.0)))",
            6,
            0,
        ),
        (
            "round_u64",
            "round_u64(sqrt(f64_sub(to_f64(cycle), 2.0)))",
            6,
            0,
        ),
        (
            "trunc_u64",
            "trunc_u64(sqrt(f64_sub(to_f64(cycle), 2.0)))",
            6,
            0,
        ),
        (
            "round_u64",
            "round_u64(sqrt(f64_sub(to_f64(cycle), 2.0)))",
            6,
            1,
        ),
        (
            "floor_u64",
            "floor_u64(sqrt(f64_sub(to_f64(cycle), 2.0)))",
            6,
            1,
        ),
        (
            "ceil_u64",
            "ceil_u64(sqrt(f64_sub(to_f64(cycle), 2.0)))",
            6,
            0,
        ),
        (
            "floor_base10",
            "floor_base10(f64_sub(to_f64(cycle), 2.0))",
            30,
            2,
        ),
        (
            "closest_fibonacci",
            "closest_fibonacci(f64_sub(to_f64(cycle), 2.0))",
            9,
            1,
        ),
        ("f64_div", "f64_div(100.0, to_f64(u64_mod(cycle, 3)))", 1, 0),
        ("f64_mod", "f64_mod(100.0, to_f64(u64_mod(cycle, 3)))", 2, 3),
    ];
    for (node, call, value_at, none_at) in cases {
        let source = format!("o := {call}\n");
        let mut k = compile(&source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{node}: {e}"));
        k.put_coordinates(&[value_at]);
        assert_ne!(k.pull("o"), Value::None, "{node} at {value_at}");
        k.put_coordinates(&[none_at]);
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("o")))
            .expect_err("pure native cannot answer None");
        let text = failure
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default();
        assert!(
            text.contains(&format!("{node} answered None on the pure native tier")),
            "{node}: {text}"
        );
        assert!(
            text.contains(&format!("in 'o' ({node}) while")),
            "{node}: {text}"
        );
        k.put_coordinates(&[value_at]);
        assert_ne!(
            k.pull("o"),
            Value::None,
            "{node} at {value_at} after the failure"
        );
    }
}

/// A call that has no answer for any input is refused when the program
/// is built, on every engine: the least or greatest of no values, a
/// shuffle or a hash into an empty range, and a division or remainder by a constant
/// zero, written as a call or an operator. A call with an answer
/// builds, and a division of two `u64`s by a literal is the node with a
/// constant divisor, which answers what `u64_div` does.
#[test]
fn a_call_with_no_answer_for_any_input_is_refused() {
    refused_everywhere("o := min()\n", "`min` takes at least 1 argument, and got 0");
    refused_everywhere("o := max()\n", "`max` takes at least 1 argument, and got 0");
    // `size` has no default: a call that leaves it out is refused as
    // one that leaves out any required parameter (polydat_grammar.md §8).
    refused_everywhere(
        "o := shuffle(cycle)\n",
        "`shuffle` takes 4 arguments (`input`, `feedback`, `size`, `min`), and `size` is not \
         given",
    );
    refused_everywhere(
        "o := shuffle(cycle, 7, 0, 5)\n",
        "bad constant shuffle: size must be at least 1",
    );
    refused_everywhere(
        "o := hash_range(cycle, 0)\n",
        "bad constant hash_range: max must be non-zero",
    );
    refused_everywhere(
        "o := div(cycle, 0)\n",
        "bad constant div: divisor must be non-zero",
    );
    refused_everywhere(
        "o := mod(cycle, 0)\n",
        "bad constant mod: modulus must be non-zero",
    );
    for (source, func) in [
        ("o := u64_div(cycle, 0)\n", "u64_div"),
        ("o := cycle / 0\n", "u64_div"),
        ("o := cycle % 0\n", "u64_mod"),
        ("o := to_f64(cycle) / 0.0\n", "f64_div"),
        ("o := f64_mod(to_f64(cycle), 0.0)\n", "f64_mod"),
    ] {
        refused_everywhere(
            source,
            &format!("{func} by the constant 0 has no answer for any input"),
        );
    }
    let mut engines = every_engine();
    engines.extend(pure_native());
    for engine in engines {
        assert_eq!(
            pull_at("o := min(cycle, 4)\n", engine, 9, "o"),
            Value::U64(4),
            "{engine}"
        );
        assert_eq!(
            pull_at("o := max(cycle)\n", engine, 9, "o"),
            Value::U64(9),
            "{engine}"
        );
        assert_eq!(
            pull_at("o := div(cycle, 4)\n", engine, 9, "o"),
            Value::U64(2),
            "{engine}"
        );
        for source in ["o := cycle / 4\n", "o := u64_div(cycle, 4)\n"] {
            assert_eq!(pull_at(source, engine, 9, "o"), Value::U64(2), "{engine}");
        }
        assert_eq!(
            pull_at("o := cycle % 4\n", engine, 9, "o"),
            Value::U64(1),
            "{engine}"
        );
    }
}

/// `div_wire` and `mod_wire` by a divisor, and `ceil_to_multiple` by a
/// multiple, known at compile time to be zero (a literal, a `const`, or
/// an expression of them) have no answer for any input and are refused
/// on every engine, in every scope, naming the port, the node and the
/// value (graph_compiler.md §2.3). A zero that arrives at cycle time is
/// their `None` on every engine that keeps one, never a panic, and pure
/// native refuses the read of it by name; a nonzero one is the quotient.
#[test]
fn a_wire_divisor_known_to_be_zero_is_refused_and_one_at_cycle_time_is_none() {
    for (call, port) in [
        ("div_wire", "divisor"),
        ("mod_wire", "divisor"),
        ("ceil_to_multiple", "multiple"),
    ] {
        for source in [
            format!("o := {call}(cycle, 0)\n"),
            format!("const z := 0\no := {call}(cycle, z)\n"),
            format!("const a := 3\nconst z := a - 3\no := {call}(cycle, z)\n"),
            format!("o := {call}(cycle, 2 - 2)\n"),
        ] {
            refused_everywhere(
                &source,
                &format!(
                    "port '{port}' of 'o' ({call}) must be non-zero, but its source is the \
                     constant 0: the call has no answer for any input"
                ),
            );
        }
        // A divisor read per cycle: `None` at zero, the answer elsewhere.
        let source = format!("d := mod(cycle, 3)\no := {call}(10, d)\n");
        let want = |d: u64| match call {
            "div_wire" => Value::U64(10 / d),
            "mod_wire" => Value::U64(10 % d),
            _ => Value::U64(10u64.div_ceil(d) * d),
        };
        for engine in every_engine() {
            assert_eq!(
                pull_at(&source, engine, 0, "o"),
                Value::None,
                "{call} {engine}"
            );
            assert_eq!(pull_at(&source, engine, 1, "o"), want(1), "{call} {engine}");
            assert_eq!(pull_at(&source, engine, 2, "o"), want(2), "{call} {engine}");
        }
        if let Some(engine) = pure_native() {
            assert_eq!(pull_at(&source, engine, 2, "o"), want(2), "{call} {engine}");
            let failure = std::panic::catch_unwind(|| pull_at(&source, engine, 0, "o"))
                .expect_err("pure native cannot answer None");
            let text = failure
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(text.contains(&format!("{call} answered None")), "{text}");
        }
        // An extern with a default is not known when the program is
        // built: a host may set it, so it is read at cycle time.
        let source = format!("extern e: u64 = 0\no := {call}(cycle, e)\n");
        for engine in every_engine() {
            assert_eq!(
                pull_at(&source, engine, 5, "o"),
                Value::None,
                "{call} {engine}"
            );
        }
    }
}

/// A divisor whose value is known at compile time is what its literal
/// is, on every engine: a `const` bound to it, or any expression of
/// literals, library calls and such consts, which the build folds. One
/// that is zero is refused for `u64_div`, `u64_mod`, `f64_div` and
/// `f64_mod` and the `/` and `%` operators, naming it; a nonzero `u64`
/// one builds the node with a constant divisor, `div` or `mod`, which
/// answers what the literal's does. A const whose value is not known at
/// compile time, one that reads an extern, keeps the call as written.
#[test]
fn a_division_by_a_known_constant_is_a_division_by_its_literal() {
    for (source, func, named) in [
        ("const z := 0\no := cycle / z\n", "u64_div", "`z`"),
        ("const z := 0\no := cycle % z\n", "u64_mod", "`z`"),
        ("const z := 0\no := u64_div(cycle, z)\n", "u64_div", "`z`"),
        ("const z := 0\no := u64_mod(cycle, z)\n", "u64_mod", "`z`"),
        ("const z := 0.0\no := to_f64(cycle) / z\n", "f64_div", "`z`"),
        (
            "const z := 0.0\no := f64_mod(to_f64(cycle), z)\n",
            "f64_mod",
            "`z`",
        ),
        (
            "const a := 3\nconst z := a - 3\no := cycle / z\n",
            "u64_div",
            "`z`",
        ),
        ("o := cycle / (2 - 2)\n", "u64_div", "`(2 - 2)`"),
    ] {
        refused_everywhere(
            source,
            &format!("{func} by the constant {named}, which is 0, has no answer for any input"),
        );
    }
    let built_as = |k: &dyn polydat::Kernel, node: &str| -> String {
        let regions = k.regions();
        let (_, region) = regions
            .region_of_output("o")
            .unwrap_or_else(|| panic!("no region for `o`: {regions:?}"));
        region
            .nodes
            .iter()
            .find(|n| n.names.iter().any(|name| name == "o"))
            .unwrap_or_else(|| panic!("the node of `o` ({node})"))
            .function
            .clone()
    };
    let mut engines = every_engine();
    engines.extend(pure_native());
    for engine in engines {
        for (source, literal, node) in [
            ("const k := 7\no := cycle / k\n", "o := cycle / 7\n", "div"),
            ("const k := 7\no := cycle % k\n", "o := cycle % 7\n", "mod"),
            (
                "const k := 7\no := u64_div(cycle, k)\n",
                "o := u64_div(cycle, 7)\n",
                "div",
            ),
            (
                "const k := 7\no := u64_mod(cycle, k)\n",
                "o := u64_mod(cycle, 7)\n",
                "mod",
            ),
            (
                "const a := 3\nconst k := a + 4\no := cycle / k\n",
                "o := cycle / 7\n",
                "div",
            ),
            ("o := cycle / (3 + 4)\n", "o := cycle / 7\n", "div"),
        ] {
            let mut k = compile(source, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            let mut lit = compile(literal, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            assert_eq!(built_as(k.as_ref(), node), node, "{engine}: {source}");
            assert_eq!(built_as(lit.as_ref(), node), node, "{engine}: {literal}");
            for cycle in [0, 6, 7, 50, u64::MAX] {
                k.put_coordinates(&[cycle]);
                lit.put_coordinates(&[cycle]);
                assert_eq!(k.pull("o"), lit.pull("o"), "{engine}: {source} at {cycle}");
            }
        }
    }
    // An extern can be written before initialization, so a const that
    // reads one is not known when the program is built.
    for engine in every_engine() {
        let source = "extern n: u64 = 7\nconst k := n\no := cycle / k\n";
        let mut k = compile(source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(built_as(k.as_ref(), "u64_div"), "u64_div", "{engine}");
        k.put_coordinates(&[50]);
        assert_eq!(k.pull("o"), Value::U64(7), "{engine}");
    }
}

/// A case of [`arithmetic_with_no_answer_has_a_u64_form_that_says_none`]:
/// the node, the wire types it is built over, inputs with an answer,
/// that answer, and inputs with none.
type U64FormCase = (&'static str, [PortType; 2], [u64; 2], u64, [u64; 2]);

/// A node of [`ARITH`] whose ports are all one-slot carriers has the
/// u64 form that can say `None` (`compiled_u64_maybe`), which the
/// closure tier runs with no scratch: it writes the answer and returns
/// `true`, or writes nothing and returns `false` where the answer is
/// `None`.
#[test]
fn arithmetic_with_no_answer_has_a_u64_form_that_says_none() {
    let untouched = f64::NAN.to_bits();
    let cases: [U64FormCase; 6] = [
        ("u64_div", [PortType::U64, PortType::U64], [7, 2], 3, [7, 0]),
        ("u64_mod", [PortType::U64, PortType::U64], [7, 2], 1, [7, 0]),
        (
            "checked_add",
            [PortType::U64, PortType::U64],
            [7, 2],
            9,
            [u64::MAX, 1],
        ),
        (
            "checked_sub",
            [PortType::U64, PortType::U64],
            [7, 2],
            5,
            [1, 2],
        ),
        (
            "checked_mul",
            [PortType::U64, PortType::U64],
            [7, 2],
            14,
            [u64::MAX, 2],
        ),
        (
            "f64_div",
            [PortType::F64, PortType::F64],
            [7.0f64.to_bits(), 2.0f64.to_bits()],
            3.5f64.to_bits(),
            [7.0f64.to_bits(), 0.0f64.to_bits()],
        ),
    ];
    let wires = [WireRef::input("a"), WireRef::input("b")];
    for (name, types, some, want, nothing) in cases {
        let node = build_node(&BuildContext::default(), name, &wires, &types, &[])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(node.compiled_u64().is_none(), "{name}");
        let op = node
            .compiled_u64_maybe()
            .unwrap_or_else(|| panic!("{name} has no u64 form"));
        let mut out = [untouched];
        assert!(op(&some, &mut out), "{name}");
        assert_eq!(out[0], want, "{name}");
        let mut out = [untouched];
        assert!(!op(&nothing, &mut out), "{name}");
        assert_eq!(out[0], untouched, "{name} wrote for a None");
    }
    let node = build_node(
        &BuildContext::default(),
        "trunc_u64",
        &wires[..1],
        &[PortType::F64],
        &[],
    )
    .unwrap();
    let op = node.compiled_u64_maybe().expect("trunc_u64 has a u64 form");
    let mut out = [0];
    assert!(!op(&[f64::NAN.to_bits()], &mut out));
    assert!(op(&[3.7f64.to_bits()], &mut out));
    assert_eq!(out[0], 3);
}

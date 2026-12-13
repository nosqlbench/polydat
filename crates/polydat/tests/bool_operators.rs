// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Comparisons and the logical operators produce `bool`, on every
//! engine (polydat_grammar.md §6.3, §7, type_system.md §1.4).
//!
//! A comparison of every operand type, `&&`, `||` and `truth(x)` are a
//! `bool`; `!` is logical over a `bool`, bitwise over an integer, and
//! the negation of the truth rule over every other type; a `bool` is
//! the number `0` or `1` wherever a number is wanted; and the lowering
//! of `if`, `&&`, `||` and `!` builds the library's nodes whatever a
//! program names its modules. A binding read before its declaration
//! reads it with the type it is declared with.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The interpreter under each cone mode, the closure tier and native in
/// every provenance mode each has, and pure native where the build has
/// it.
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
        // Native has no push-only kernel.
        if mode != Provenance::Push && cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
        }
    }
    if cfg!(feature = "jit") {
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Auto));
    }
    all
}

/// Run `src` on every engine for cycles `0..4`, and hold each named
/// output to what `want` says it is at the cycle.
fn check(src: &str, names: &[&str], want: impl Fn(&str, u64) -> Value) {
    for engine in engines() {
        let mut k: Box<dyn Kernel> = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        for cycle in 0..4u64 {
            k.put_coordinates(&[cycle]);
            for name in names {
                assert_eq!(
                    k.pull(name),
                    want(name, cycle),
                    "{engine}: `{name}` at cycle {cycle}\n{src}"
                );
            }
        }
    }
}

/// Every comparison is a `bool`, whatever its operands' types: `u64`,
/// `f64`, a `u64` beside an `f64`, `str`, and two `bool`s.
#[test]
fn every_comparison_is_a_bool_on_every_engine() {
    let src = "input cycle: u64\n\
               x := mod(cycle, 4)\n\
               f := to_f64(x) / 2.0\n\
               s := if(x > 1, \"hi\", \"lo\")\n\
               u_gt := x > 1\n\
               u_le := x <= 1\n\
               u_eq := x == 2\n\
               u_ne := x != 2\n\
               f_lt := f < 1.0\n\
               f_ge := f >= 1.0\n\
               mixed := x > f\n\
               s_eq := s == \"hi\"\n\
               s_ne := s != \"hi\"\n\
               b_eq := (x > 1) == (x > 2)\n\
               b_ne := (x > 1) != (x > 2)\n\
               ty := type_of(x > 1)\n";
    let names = [
        "u_gt", "u_le", "u_eq", "u_ne", "f_lt", "f_ge", "mixed", "s_eq", "s_ne", "b_eq", "b_ne",
        "ty",
    ];
    check(src, &names, |name, cycle| {
        let x = cycle % 4;
        let f = x as f64 / 2.0;
        let b = match name {
            "u_gt" | "s_eq" => x > 1,
            "u_le" | "s_ne" => x <= 1,
            "u_eq" => x == 2,
            "u_ne" => x != 2,
            "f_lt" => f < 1.0,
            "f_ge" => f >= 1.0,
            "mixed" => x as f64 > f,
            "b_eq" => (x > 1) == (x > 2),
            "b_ne" => (x > 1) != (x > 2),
            "ty" => return Value::Str("bool".into()),
            other => unreachable!("{other}"),
        };
        Value::Bool(b)
    });
}

/// `&&`, `||` and `truth(x)` are `bool`s, and so are `&`, `|` and `^`
/// between two `bool`s.
#[test]
fn logic_is_a_bool_on_every_engine() {
    let src = "input cycle: u64\n\
               x := mod(cycle, 4)\n\
               y := mod(cycle, 3)\n\
               s := if(x > 1, \"on\", \"\")\n\
               and := x > 1 && y > 1\n\
               or := x > 1 || y > 1\n\
               mixed := s && y\n\
               t := truth(s)\n\
               band := (x > 1) & (y > 1)\n\
               bor := (x > 1) | (y > 1)\n\
               bxor := (x > 1) ^ (y > 1)\n";
    let names = ["and", "or", "mixed", "t", "band", "bor", "bxor"];
    check(src, &names, |name, cycle| {
        let (a, b) = (cycle % 4 > 1, cycle % 3 > 1);
        Value::Bool(match name {
            "and" | "band" => a && b,
            "or" | "bor" => a || b,
            "mixed" => a && cycle % 3 != 0,
            "t" => a,
            "bxor" => a ^ b,
            other => unreachable!("{other}"),
        })
    });
}

/// `!` by its operand's type: logical over a `bool` (a comparison, a
/// name bound to one, `&&`), bitwise over an unsigned and a signed
/// integer, and the negation of the truth rule over a float (`-0.0`
/// false, `NaN` true), a string, JSON and bytes.
#[test]
fn not_follows_its_operands_type_on_every_engine() {
    let src = "input cycle: u64\n\
               x := mod(cycle, 4)\n\
               flag := x > 1\n\
               n_cmp := !(x > 1)\n\
               n_flag := !flag\n\
               n_and := !(x > 1 && x < 3)\n\
               n_u := !x\n\
               n_i := !to_i64(x)\n\
               n_f := !(to_f64(x) - 1.0)\n\
               n_nz := !(to_f64(x) * -1.0 * 0.0)\n\
               n_nan := !sqrt(0.0 - to_f64(x) - 1.0)\n\
               n_s := !if(x > 1, \"on\", if(x == 1, \"false\", \"\"))\n\
               n_j := !str_to_json(if(x > 1, \"[1]\", \"[]\"))\n\
               n_b0 := !bytes_from_hash(cycle, 0)\n\
               n_b2 := !bytes_from_hash(cycle, 2)\n";
    let names = [
        "n_cmp", "n_flag", "n_and", "n_u", "n_i", "n_f", "n_nz", "n_nan", "n_s", "n_j", "n_b0",
        "n_b2",
    ];
    check(src, &names, |name, cycle| {
        let x = cycle % 4;
        match name {
            "n_cmp" | "n_flag" | "n_s" | "n_j" => Value::Bool(x <= 1),
            "n_and" => Value::Bool(x != 2),
            "n_u" => Value::U64(!x),
            "n_i" => Value::I64(!(x as i64)),
            "n_f" => Value::Bool(x == 1),
            "n_nz" => Value::Bool(true),
            "n_nan" => Value::Bool(false),
            "n_b0" => Value::Bool(true),
            "n_b2" => Value::Bool(false),
            other => unreachable!("{other}"),
        }
    });
}

/// `!` over `None` is `None` (none_semantics.md Rule 1), for every
/// operand type, on every engine that carries a `None`.
#[test]
fn not_of_none_is_none() {
    let src = "input cycle: u64\n\
               extern u: u64\n\
               extern s: str\n\
               n_u := !u\n\
               n_cmp := !(u > 1)\n\
               n_s := !s\n\
               n_f := !to_f64(u)\n";
    for engine in engines() {
        if matches!(engine, Engine::PureNative(_)) {
            // Pure native carries no `None`.
            continue;
        }
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.put_coordinates(&[0]);
        for name in ["n_u", "n_cmp", "n_s", "n_f"] {
            assert_eq!(k.pull(name), Value::None, "{engine}: `{name}`");
        }
    }
}

/// A `bool` is the number `0` or `1` wherever a number is wanted:
/// arithmetic, a `u64` parameter, a comparison used as a number, and
/// an `if` over a comparison.
#[test]
fn a_bool_is_a_number_wherever_one_is_wanted() {
    let src = "input cycle: u64\n\
               x := mod(cycle, 4)\n\
               y := mod(cycle, 3)\n\
               count := (x > 1) + (y > 1)\n\
               added := u64_add(x > 1, 1)\n\
               even := mod(cycle, 2) == 0\n\
               tens := even * 10\n\
               scaled := (x > 1) * 2.5\n\
               total := sum(x > 1, y > 1, 1)\n\
               picked := if(x > 1, 10, 20)\n\
               picked_f := if(x > 1, 1.5, 2)\n\
               picked_s := if(even, \"even\", \"odd\")\n\
               nested := select_u64(x > 1, 7, 9)\n";
    let names = [
        "count", "added", "tens", "scaled", "total", "picked", "picked_f", "picked_s", "nested",
    ];
    check(src, &names, |name, cycle| {
        let (a, b) = (u64::from(cycle % 4 > 1), u64::from(cycle % 3 > 1));
        let even = cycle % 2 == 0;
        match name {
            "count" => Value::U64(a + b),
            "added" => Value::U64(a + 1),
            "tens" => Value::U64(u64::from(even) * 10),
            "scaled" => Value::F64(a as f64 * 2.5),
            "total" => Value::U64(a + b + 1),
            "picked" => Value::U64(if a == 1 { 10 } else { 20 }),
            "picked_f" => Value::F64(if a == 1 { 1.5 } else { 2.0 }),
            "picked_s" => Value::Str(if even { "even" } else { "odd" }.into()),
            "nested" => Value::U64(if a == 1 { 7 } else { 9 }),
            other => unreachable!("{other}"),
        }
    });
}

/// A comparison written out is `true` or `false`: in a string
/// interpolation, `printf`, concatenation, a JSON tile and a text tile.
#[test]
fn a_comparison_shows_as_true_or_false() {
    let src = "input cycle: u64\n\
               gt := mod(cycle, 2) == 0\n\
               interp := \"v={gt}\"\n\
               pf := printf(\"[{}]\", gt)\n\
               cat := \"c:\" + gt\n\
               tile j : json := {\"gt\": ${gt}}\n\
               tile t := \"gt=${gt}\"\n";
    check(
        src,
        &["gt", "interp", "pf", "cat", "j", "t"],
        |name, cycle| {
            let b = cycle % 2 == 0;
            match name {
                "gt" => Value::Bool(b),
                "interp" => Value::Str(format!("v={b}").into()),
                "pf" => Value::Str(format!("[{b}]").into()),
                "cat" => Value::Str(format!("c:{b}").into()),
                "j" => Value::Str(format!("{{\"gt\": {b}}}").into()),
                "t" => Value::Str(format!("gt={b}").into()),
                other => unreachable!("{other}"),
            }
        },
    );
}

/// A program that defines modules named `truth`, `bool_not` and
/// `select_u64` does not change what `if`, `&&`, `||` and `!` mean:
/// their lowering builds the library's nodes. A call by the name is
/// the module's.
#[test]
fn a_module_cannot_take_the_place_of_a_lowering() {
    let src = "truth(value: str) -> (t: u64) := {\n    t := 7\n}\n\
               bool_not(a: u64) -> (r: u64) := {\n    r := 9\n}\n\
               bool_and(a: u64, b: u64) -> (r: u64) := {\n    r := 9\n}\n\
               select_u64(c: u64, a: u64, b: u64) -> (r: u64) := {\n    r := 11\n}\n\
               input cycle: u64\n\
               s := if(mod(cycle, 2) == 0, \"on\", \"\")\n\
               pick := if(s, 1, 2)\n\
               both := s && s\n\
               neg := !s\n\
               own := truth(s)\n";
    check(src, &["pick", "both", "neg", "own"], |name, cycle| {
        let on = cycle % 2 == 0;
        match name {
            "pick" => Value::U64(if on { 1 } else { 2 }),
            "both" => Value::Bool(on),
            "neg" => Value::Bool(!on),
            "own" => Value::U64(7),
            other => unreachable!("{other}"),
        }
    });
}

/// A binding read before its declaration reads the type it is declared
/// with: a `bool`, a string, JSON and an `f64`, through `!`, `&&` and
/// `if`; and the outputs keep the order they are written in.
#[test]
fn a_binding_read_before_its_declaration_has_its_type() {
    let src = "input cycle: u64\n\
               y := !x\n\
               n_s := !s\n\
               n_j := !j\n\
               n_f := !f\n\
               both := s && f\n\
               pick := if(s, 1, 2)\n\
               x := a > 1\n\
               a := mod(cycle, 4)\n\
               f := to_f64(a) / 2.0\n\
               s := if(a > 1, \"on\", \"\")\n\
               j := str_to_json(if(a > 2, \"[1]\", \"[]\"))\n";
    let names = ["y", "n_s", "n_j", "n_f", "both", "pick", "x"];
    check(src, &names, |name, cycle| {
        let a = cycle % 4;
        match name {
            "y" | "n_s" => Value::Bool(a <= 1),
            "x" => Value::Bool(a > 1),
            "n_j" => Value::Bool(a <= 2),
            "n_f" => Value::Bool(a == 0),
            "both" => Value::Bool(a > 1),
            "pick" => Value::U64(if a > 1 { 1 } else { 2 }),
            other => unreachable!("{other}"),
        }
    });
    let k = compile(
        src,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
    )
    .unwrap();
    let names: Vec<String> = k.output_names();
    let declared: Vec<&str> = [
        "y", "n_s", "n_j", "n_f", "both", "pick", "x", "a", "f", "s", "j",
    ]
    .to_vec();
    let order: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|n| declared.contains(n))
        .collect();
    assert_eq!(order, declared, "outputs in the order they are written");
}

/// Bindings that read each other in a cycle are refused, naming each.
#[test]
fn bindings_that_read_each_other_are_refused_by_name() {
    let src = "input cycle: u64\nc := 1\na := b + cycle\nb := a + 1\n";
    for engine in engines() {
        let err = compile(src, &CompileOptions::default().engine(engine))
            .err()
            .unwrap_or_else(|| panic!("{engine}: a cycle compiled"))
            .to_string();
        assert!(err.contains("`a` reads `b` reads `a`"), "{engine}: {err}");
    }
}

/// Tiles that splice each other in a cycle, and a tile and a binding
/// that read each other, are refused as a cycle of bindings is, naming
/// each (polytile.md §5.5), not as the type mismatch the lowering in
/// statement order would meet.
#[test]
fn tiles_that_read_each_other_are_refused_by_name() {
    let cases = [
        (
            "input cycle: u64\ntile a := \"x${b}\"\ntile b := \"y${a}\"\n",
            "`a` reads `b` reads `a`",
        ),
        (
            "input cycle: u64\ntile a := \"x${n}\"\nn := str_len(a)\n",
            "`a` reads `n` reads `a`",
        ),
        (
            "input cycle: u64\nn := str_len(a)\ntile a := \"x @if n > 1 { y } @else { z }\"\n",
            "`n` reads `a` reads `n`",
        ),
    ];
    for (src, cycle) in cases {
        for engine in engines() {
            let err = compile(src, &CompileOptions::default().engine(engine))
                .err()
                .unwrap_or_else(|| panic!("{engine}: a cycle compiled\n{src}"))
                .to_string();
            assert!(
                err.contains("reads itself through others") && err.contains(cycle),
                "{engine}: {err}\n{src}"
            );
        }
    }
}

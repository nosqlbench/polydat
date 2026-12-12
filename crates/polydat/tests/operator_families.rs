// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! An operator computes in the family of its operands' types, on every
//! engine (polydat_grammar.md §6.2, §7, §18.1).
//!
//! Any mix of unsigned integers and `bool`s is `u64` arithmetic, any mix
//! of integers `i64` holds with one of them signed is `i64` arithmetic,
//! a float makes it `f64`; a `u64` beside a signed integer, unless the
//! `u64` is a constant `i64` holds, and a 128-bit integer are refused by
//! name. The same families choose a comparison's node and an `if`'s
//! select, and a shift is of the family of the value it shifts. Unary
//! `-` and the variadic `min` and `max` follow the same families. Each
//! integer form keeps its place in native code.

use polydat::ast::Value;
use polydat::dsl::CompileOptions;
use polydat::dsl::compile::compile;
use polydat::{Engine, JitMode, Kernel, Provenance, RegionKind};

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

/// An operand kind of the tests: its type keyword, the literal of its
/// extern's value, and that value.
#[derive(Clone, Copy, Debug)]
struct Kind {
    ty: &'static str,
    literal: &'static str,
    value: i128,
}

const fn kind(ty: &'static str, literal: &'static str, value: i128) -> Kind {
    Kind { ty, literal, value }
}

/// The unsigned kinds and `bool`, each holding a value its next
/// narrower kind does not.
const UNSIGNED: [Kind; 5] = [
    kind("u8", "200", 200),
    kind("u16", "60000", 60_000),
    kind("u32", "4000000000", 4_000_000_000),
    kind("u64", "18000000000000000000", 18_000_000_000_000_000_000),
    kind("bool", "true", 1),
];

/// The signed kinds, each holding a value below zero its next narrower
/// kind does not.
const SIGNED: [Kind; 4] = [
    kind("i8", "-100", -100),
    kind("i16", "-30000", -30_000),
    kind("i32", "-2000000000", -2_000_000_000),
    kind("i64", "-5000000000", -5_000_000_000),
];

/// The float kinds, each holding a value it and `f64` hold exactly.
const FLOATS: [Kind; 3] = [
    kind("f16", "0.5", 0),
    kind("f32", "1.5", 0),
    kind("f64", "2.25", 0),
];

/// The value of a float kind of [`FLOATS`].
fn float_value(k: Kind) -> f64 {
    k.literal.parse().expect("a float literal")
}

/// A program over the externs `a` and `b` of kinds `x` and `y`, with
/// `body`.
fn program(x: Kind, y: Kind, body: &str) -> String {
    format!(
        "input cycle: u64\nextern a: {} = {}\nextern b: {} = {}\n{body}",
        x.ty, x.literal, y.ty, y.literal
    )
}

/// The operators over two integers whose family answers a number, and
/// the comparisons and the `if` over them.
const INTEGER_BODY: &str = "o_add := a + b\n\
                            o_sub := a - b\n\
                            o_mul := a * b\n\
                            o_div := a / b\n\
                            o_rem := a % b\n\
                            o_and := a & b\n\
                            o_or := a | b\n\
                            o_xor := a ^ b\n\
                            o_lt := a < b\n\
                            o_ge := a >= b\n\
                            o_eq := a == b\n\
                            o_if := if(cycle > 1, a, b)\n";

/// The outputs of [`INTEGER_BODY`] and the node each lowers to, by its
/// family's prefix.
const INTEGER_OUTPUTS: [(&str, &str); 12] = [
    ("o_add", "add"),
    ("o_sub", "sub"),
    ("o_mul", "mul"),
    ("o_div", "div"),
    ("o_rem", "mod"),
    ("o_and", "and"),
    ("o_or", "or"),
    ("o_xor", "xor"),
    ("o_lt", "lt"),
    ("o_ge", "ge"),
    ("o_eq", "eq"),
    ("o_if", "if"),
];

/// Whether one of `x` and `y` is a `bool` and the other a number: a
/// comparison of the two is of two kinds, which polydat_grammar.md §7
/// refuses, so the comparisons are left out of their program and
/// checked refused ([`comparisons_refused`]).
fn mixes_bool(x: Kind, y: Kind) -> bool {
    (x.ty == "bool") != (y.ty == "bool")
}

/// Whether `line`, a binding of a body, is one of its comparisons.
fn is_comparison(line: &str) -> bool {
    ["o_lt", "o_ge", "o_eq"]
        .iter()
        .any(|c| line.starts_with(&format!("{c} :=")))
}

/// `body` over `x` and `y`: without its comparisons where they mix a
/// `bool` and a number.
fn body_over(x: Kind, y: Kind, body: &str) -> String {
    body.lines()
        .filter(|l| !(mixes_bool(x, y) && is_comparison(l)))
        .map(|l| format!("{l}\n"))
        .collect()
}

/// A comparison of a `bool` with a number is refused when the program
/// is built, naming both types, on every engine: values of two kinds are
/// never equal, and have no order (polydat_grammar.md §7).
fn comparisons_refused(x: Kind, y: Kind) {
    for op in ["<", ">=", "=="] {
        let text = refusal(&program(x, y, &format!("o := a {op} b\n")));
        assert!(
            text.contains(&format!("compares a {} with a {}", x.ty, y.ty)),
            "{op}: {text}"
        );
    }
}

/// Run `src` on every engine at cycles `0..4`, holding each output of
/// [`INTEGER_OUTPUTS`] that `src` binds to `want`.
fn check(src: &str, want: impl Fn(&str, u64) -> Value) {
    for engine in engines() {
        let mut k: Box<dyn Kernel> = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        for cycle in 0..4u64 {
            k.put_coordinates(&[cycle]);
            for (name, _) in INTEGER_OUTPUTS {
                if !src.contains(&format!("\n{name} :=")) {
                    continue;
                }
                assert_eq!(
                    k.pull(name),
                    want(name, cycle),
                    "{engine}: `{name}` at cycle {cycle}\n{src}"
                );
            }
        }
    }
}

/// On native, each output of [`INTEGER_OUTPUTS`] is in a native segment,
/// as the node of its family: `{prefix}_add` and the rest, and
/// `select_{prefix}` for the `if`.
fn check_native(src: &str, prefix: &str) {
    if !cfg!(feature = "jit") {
        return;
    }
    for engine in [
        Engine::Native(Provenance::Raw),
        Engine::Native(Provenance::PushPull),
        Engine::PureNative(Provenance::Raw),
    ] {
        let k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let regions = k.regions();
        for (name, op) in INTEGER_OUTPUTS {
            if !src.contains(&format!("\n{name} :=")) {
                continue;
            }
            let (_, region) = regions
                .region_of_output(name)
                .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
            assert_eq!(
                region.kind,
                RegionKind::NativeSegment,
                "{engine}: `{name}` is not in native code: {region:?}\n{src}"
            );
            let node = region
                .nodes
                .iter()
                .find(|node| node.names.iter().any(|n| n == name))
                .unwrap_or_else(|| panic!("{engine}: the node of `{name}`"));
            let function = if op == "if" {
                format!("select_{prefix}_on_bool")
            } else {
                format!("{prefix}_{op}")
            };
            assert!(
                node.to_string().ends_with(&format!("= {function}")),
                "{engine}: `{name}` is `{node}`, not {function}\n{src}"
            );
        }
    }
}

/// Every mix of unsigned integers and `bool`s is `u64` arithmetic, on
/// every engine: `d + cycle` over a `u8` is the `u64` `5`, not the
/// `f64` `5.0`, and each operator wraps or divides as `u64` does.
#[test]
fn unsigned_integers_and_bools_compute_in_u64_on_every_engine() {
    for x in UNSIGNED {
        for y in UNSIGNED {
            if x.ty == "bool" && y.ty == "bool" {
                // Two `bool`s are the logic nodes (bool_operators.rs).
                continue;
            }
            let (a, b) = (x.value as u64, y.value as u64);
            let src = program(x, y, &body_over(x, y, INTEGER_BODY));
            if mixes_bool(x, y) {
                comparisons_refused(x, y);
            }
            check(&src, |name, cycle| match name {
                "o_add" => Value::U64(a.wrapping_add(b)),
                "o_sub" => Value::U64(a.wrapping_sub(b)),
                "o_mul" => Value::U64(a.wrapping_mul(b)),
                "o_div" => Value::U64(a / b),
                "o_rem" => Value::U64(a % b),
                "o_and" => Value::U64(a & b),
                "o_or" => Value::U64(a | b),
                "o_xor" => Value::U64(a ^ b),
                "o_lt" => Value::Bool(a < b),
                "o_ge" => Value::Bool(a >= b),
                "o_eq" => Value::Bool(a == b),
                "o_if" => Value::U64(if cycle > 1 { a } else { b }),
                other => unreachable!("{other}"),
            });
            check_native(&src, "u64");
        }
    }
    // The case the rule was written for, against the cycle.
    let src = "input cycle: u64\nextern d: u8 = 5\nout := d + cycle\n";
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.put_coordinates(&[3]);
        assert_eq!(k.pull("out"), Value::U64(8), "{engine}");
        assert_eq!(k.output_type("out"), Some(polydat::ast::PortType::U64));
    }
}

/// Every mix of integers `i64` holds, one of them signed, is `i64`
/// arithmetic, on every engine: a signed integer beside another, beside
/// an unsigned one of at most 32 bits and beside a `bool`, either way
/// round. A comparison is the signed one, so `-100 < 200` is true.
#[test]
fn signed_integers_compute_in_i64_on_every_engine() {
    let small_unsigned = [UNSIGNED[0], UNSIGNED[1], UNSIGNED[2], UNSIGNED[4]];
    let mut pairs = Vec::new();
    for x in SIGNED {
        for y in SIGNED.iter().chain(small_unsigned.iter()) {
            pairs.push((x, *y));
            if !y.ty.starts_with('i') {
                pairs.push((*y, x));
            }
        }
    }
    for (x, y) in pairs {
        let (a, b) = (x.value as i64, y.value as i64);
        let src = program(x, y, &body_over(x, y, INTEGER_BODY));
        if mixes_bool(x, y) {
            comparisons_refused(x, y);
        }
        check(&src, |name, cycle| match name {
            "o_add" => Value::I64(a.wrapping_add(b)),
            "o_sub" => Value::I64(a.wrapping_sub(b)),
            "o_mul" => Value::I64(a.wrapping_mul(b)),
            "o_div" => Value::I64(a / b),
            "o_rem" => Value::I64(a % b),
            "o_and" => Value::I64(a & b),
            "o_or" => Value::I64(a | b),
            "o_xor" => Value::I64(a ^ b),
            "o_lt" => Value::Bool(a < b),
            "o_ge" => Value::Bool(a >= b),
            "o_eq" => Value::Bool(a == b),
            "o_if" => Value::I64(if cycle > 1 { a } else { b }),
            other => unreachable!("{other}"),
        });
        check_native(&src, "i64");
    }
}

/// A shift is of the family of the value it shifts, by an unsigned
/// count: logical over an unsigned integer, arithmetic over a signed
/// one, so `-5000000000 >> 2` keeps its sign.
#[test]
fn a_shift_is_of_the_family_of_what_it_shifts() {
    let count = UNSIGNED[0];
    for x in UNSIGNED.iter().chain(SIGNED.iter()) {
        let src = program(
            *x,
            count,
            "o_shl := a << 3\no_shr := a >> 2\no_by := a >> ((b & 7) + 1)\n",
        );
        for engine in engines() {
            let mut k = compile(&src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            k.put_coordinates(&[0]);
            let (shl, shr, by) = if x.ty.starts_with('i') {
                let a = x.value as i64;
                (Value::I64(a << 3), Value::I64(a >> 2), Value::I64(a >> 1))
            } else {
                let a = x.value as u64;
                (Value::U64(a << 3), Value::U64(a >> 2), Value::U64(a >> 1))
            };
            assert_eq!(k.pull("o_shl"), shl, "{engine}: {}", x.ty);
            assert_eq!(k.pull("o_shr"), shr, "{engine}: {}", x.ty);
            assert_eq!(k.pull("o_by"), by, "{engine}: {}", x.ty);
        }
    }
}

/// A float beside any number is `f64` arithmetic, its comparison the
/// `f64` one and its `if` the `f64` select, on every engine.
#[test]
fn a_float_makes_it_f64_on_every_engine() {
    let mut pairs = Vec::new();
    for x in FLOATS {
        for y in FLOATS.iter().chain(UNSIGNED.iter()).chain(SIGNED.iter()) {
            pairs.push((x, *y));
            if !FLOATS.iter().any(|f| f.ty == y.ty) {
                pairs.push((*y, x));
            }
        }
    }
    let number = |k: Kind| {
        if FLOATS.iter().any(|f| f.ty == k.ty) {
            float_value(k)
        } else {
            k.value as f64
        }
    };
    for (x, y) in pairs {
        let (a, b) = (number(x), number(y));
        let src = program(
            x,
            y,
            &body_over(
                x,
                y,
                "o_add := a + b\no_mul := a * b\no_lt := a < b\no_if := if(cycle > 1, a, b)\n",
            ),
        );
        if mixes_bool(x, y) {
            comparisons_refused(x, y);
        }
        for engine in engines() {
            let mut k = compile(&src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
            for cycle in [0, 2] {
                k.put_coordinates(&[cycle]);
                assert_eq!(k.pull("o_add"), Value::F64(a + b), "{engine}\n{src}");
                assert_eq!(k.pull("o_mul"), Value::F64(a * b), "{engine}\n{src}");
                if !mixes_bool(x, y) {
                    assert_eq!(k.pull("o_lt"), Value::Bool(a < b), "{engine}\n{src}");
                }
                let chosen = if cycle > 1 { a } else { b };
                assert_eq!(k.pull("o_if"), Value::F64(chosen), "{engine}\n{src}");
            }
        }
    }
}

/// The text a refused program's build fails with, the same on every
/// engine.
fn refusal(src: &str) -> String {
    let mut texts = engines().into_iter().map(|engine| {
        match compile(src, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: built\n{src}"),
            Err(e) => e.to_string(),
        }
    });
    let first = texts.next().expect("an engine");
    for text in texts {
        assert_eq!(text, first, "{src}");
    }
    first
}

/// No integer type holds every value of a `u64` and a signed integer,
/// so an operator, a comparison or an `if` over the two is refused,
/// naming the expression and both types, either way round.
#[test]
fn a_u64_beside_a_signed_integer_is_refused_by_name() {
    let unsigned = UNSIGNED[3];
    for s in SIGNED {
        for (x, y) in [(unsigned, s), (s, unsigned)] {
            for (op, shown) in [
                ("a + b", "(a + b)"),
                ("a * b", "(a * b)"),
                ("a < b", "(a < b)"),
                ("a & b", "(a & b)"),
                ("if(cycle > 1, a, b)", "if((cycle > 1), a, b)"),
            ] {
                let src = program(x, y, &format!("o := {op}\n"));
                let text = refusal(&src);
                let want = format!(
                    "`{shown}` is over a u64 and an {}, and no integer type holds every value \
                     of both",
                    s.ty
                );
                assert!(text.contains(&want), "{text}\n{src}");
            }
        }
    }
}

/// A `u64` whose value is known when the program is built, a literal or
/// a `const`, and that `i64` holds, is that `i64` beside a signed
/// integer; one `i64` does not hold is refused.
#[test]
fn a_u64_constant_i64_holds_is_an_i64() {
    let src = "input cycle: u64\n\
               extern a: i64 = -5000000000\n\
               const k := 3\n\
               o_lit := a - 1\n\
               o_const := a * k\n\
               o_left := k - a\n\
               o_cmp := a < 3\n\
               o_if := if(cycle > 1, a, 7)\n";
    let a = -5_000_000_000i64;
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for cycle in [0, 2] {
            k.put_coordinates(&[cycle]);
            assert_eq!(k.pull("o_lit"), Value::I64(a - 1), "{engine}");
            assert_eq!(k.pull("o_const"), Value::I64(a * 3), "{engine}");
            assert_eq!(k.pull("o_left"), Value::I64(3 - a), "{engine}");
            assert_eq!(k.pull("o_cmp"), Value::Bool(true), "{engine}");
            let chosen = if cycle > 1 { a } else { 7 };
            assert_eq!(k.pull("o_if"), Value::I64(chosen), "{engine}");
        }
    }
    let text = refusal("input cycle: u64\nextern a: i64 = -5\no := a + 9223372036854775808\n");
    assert!(
        text.contains("`(a + 9223372036854775808)` is over a u64 and an i64"),
        "{text}"
    );
}

/// A 128-bit integer has no operator node: an operator, a comparison, a
/// shift or an `if` over one is refused by name.
#[test]
fn a_128_bit_integer_is_refused_by_name() {
    for ty in ["u128", "i128"] {
        for (op, shown) in [
            ("a + 1", "(a + 1)"),
            ("a < 1", "(a < 1)"),
            ("a & 1", "(a & 1)"),
            ("a << 1", "(a << 1)"),
            ("if(cycle > 1, a, 1)", "if((cycle > 1), a, 1)"),
        ] {
            let src = format!("input cycle: u64\nextern a: {ty} = 3\no := {op}\n");
            let text = refusal(&src);
            assert!(
                text.contains(&format!("`{shown}` has no node: {ty} is a 128-bit integer")),
                "{text}\n{src}"
            );
        }
    }
}

/// A signed quotient or remainder by zero, and of `i64::MIN` by `-1`,
/// has no answer: `None` on every engine that carries one, and a failure
/// by name on pure native, which carries none. A divisor known to be
/// zero when the program is built is refused, as in the `u64` family.
#[test]
fn a_signed_quotient_with_no_answer_is_none() {
    // A dividend `i64::MIN` and divisors `0` and `-1` computed per cycle,
    // so no build folds them.
    let operands = "input cycle: u64\n\
                    extern m: i64 = -9223372036854775808\n\
                    zero := to_i64(mod(cycle, 1))\n\
                    num := m + zero\n\
                    den := zero - 1\n";
    let cases = [
        ("i64_div", "num / zero"),
        ("i64_mod", "num % zero"),
        ("i64_div", "num / den"),
        ("i64_mod", "num % den"),
    ];
    for engine in engines() {
        let src = format!("{operands}ok := num / 2\n");
        let mut k = compile(&src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.put_coordinates(&[0]);
        assert_eq!(k.pull("ok"), Value::I64(i64::MIN / 2), "{engine}");
        for (node, expr) in cases {
            let src = format!("{operands}o := {expr}\n");
            let mut k = compile(&src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            k.put_coordinates(&[0]);
            if matches!(engine, Engine::PureNative(_)) {
                let failure =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("o")))
                        .expect_err("pure native cannot answer None");
                let text = failure
                    .downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_default();
                assert!(
                    text.contains(&format!("{node} answered None on the pure native tier")),
                    "{engine}: {expr}: {text}"
                );
            } else {
                assert_eq!(k.pull("o"), Value::None, "{engine}: {expr}");
            }
        }
    }
    let text = refusal("input cycle: u64\nextern a: i64 = -5\no := a / 0\n");
    assert!(
        text.contains("i64_div by the constant 0 has no answer for any input"),
        "{text}"
    );
}

/// The function of the node that produces `name` on `engine`, which
/// must be in a native segment.
fn native_function(k: &dyn Kernel, engine: Engine, name: &str) -> String {
    let regions = k.regions();
    let (_, region) = regions
        .region_of_output(name)
        .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
    assert_eq!(
        region.kind,
        RegionKind::NativeSegment,
        "{engine}: `{name}` is not in native code: {region:?}"
    );
    let node = region
        .nodes
        .iter()
        .find(|node| node.names.iter().any(|n| n == name))
        .unwrap_or_else(|| panic!("{engine}: the node of `{name}`"));
    node.to_string()
}

/// Unary `-` follows the families, on every engine: an `i64` negation
/// over a signed integer, an unsigned one of at most 32 bits, a `bool`
/// and an integer literal or `const`, wrapping at `i64::MIN` as
/// `i64_sub` does; an `f64` negation over a float. So `a + -1` over an
/// `i64` is `i64` arithmetic.
#[test]
fn negation_follows_the_families_on_every_engine() {
    let src = "input cycle: u64\n\
               extern s: i16 = -300\n\
               extern d: u32 = 4000000000\n\
               extern t: bool = true\n\
               extern f: f32 = 1.5\n\
               extern m: i64 = -9223372036854775808\n\
               const k := 7\n\
               a := to_i64(mod(cycle, 5))\n\
               n_a := -a\n\
               n_s := -s\n\
               n_d := -d\n\
               n_t := -t\n\
               n_k := -k\n\
               n_lit := -5\n\
               n_f := -f\n\
               n_min := -m\n\
               plus := a + -1\n\
               times := a * -k\n";
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for cycle in 0..4u64 {
            k.put_coordinates(&[cycle]);
            let a = (cycle % 5) as i64;
            for (name, want) in [
                ("n_a", Value::I64(-a)),
                ("n_s", Value::I64(300)),
                ("n_d", Value::I64(-4_000_000_000)),
                ("n_t", Value::I64(-1)),
                ("n_k", Value::I64(-7)),
                ("n_lit", Value::I64(-5)),
                ("n_f", Value::F64(-1.5)),
                ("n_min", Value::I64(i64::MIN)),
                ("plus", Value::I64(a - 1)),
                ("times", Value::I64(a * -7)),
            ] {
                assert_eq!(k.pull(name), want, "{engine}: `{name}` at {cycle}");
            }
        }
    }
    if cfg!(feature = "jit") {
        for engine in [
            Engine::Native(Provenance::Raw),
            Engine::PureNative(Provenance::Raw),
        ] {
            let k = compile(src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            assert!(native_function(&*k, engine, "n_a").ends_with("= i64_neg"));
            assert!(native_function(&*k, engine, "plus").ends_with("= i64_add"));
        }
    }
}

/// `-x` over a float flips its sign bit, on every engine (`f64_neg`,
/// polydat_grammar.md §6.3): `-0.0` is `-0.0`, the negation of a `0.0`
/// wire is `-0.0`, a NaN's sign flips, `-inf` is the negative infinity,
/// and `-4.0` is `-4.0`. A negated float literal is folded at build to
/// the literal; the negation of a value computed per cycle is the
/// native `fneg`.
#[test]
fn negation_of_a_float_flips_its_sign_on_every_engine() {
    let src = "input cycle: u64\n\
               extern zero: f64 = 0.0\n\
               extern big: f64 = 1.0\n\
               extern neg: f64 = -1.0\n\
               extern w: f32 = 0.0\n\
               z := -0.0\n\
               four := -4.0\n\
               n_zero := -zero\n\
               n_w := -w\n\
               nan := sqrt(neg)\n\
               n_nan := -nan\n\
               n_inf := -big\n\
               c := to_f64(mod(cycle, 3))\n\
               n_c := -c\n";
    let bits = |v: Value| v.as_f64().to_bits();
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.set_input("big", Value::F64(f64::INFINITY))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for cycle in 0..4u64 {
            k.put_coordinates(&[cycle]);
            for (name, want) in [
                ("z", -0.0f64),
                ("four", -4.0),
                ("n_zero", -0.0),
                ("n_w", -0.0),
                ("n_inf", f64::NEG_INFINITY),
                ("n_c", -((cycle % 3) as f64)),
            ] {
                assert_eq!(
                    bits(k.pull(name)),
                    want.to_bits(),
                    "{engine}: `{name}` at {cycle} is {:?}",
                    k.pull(name)
                );
            }
            let nan = k.pull("nan").as_f64();
            let n_nan = k.pull("n_nan").as_f64();
            assert!(n_nan.is_nan(), "{engine}: -NaN");
            assert_ne!(
                nan.is_sign_negative(),
                n_nan.is_sign_negative(),
                "{engine}: the sign of -NaN"
            );
        }
    }
    for engine in engines() {
        let mut log = polydat::dsl::events::CompileEventLog::default();
        polydat::dsl::compile::compile_logged(
            src,
            &polydat::dsl::compile::CompileOptions::default().engine(engine),
            &mut log,
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for literal in ["-0", "-4"] {
            assert!(
                log.events().iter().any(|e| matches!(
                    e,
                    polydat::dsl::events::CompileEvent::ConstantFolded { node, value }
                        if node == "f64_neg" && value.starts_with(literal)
                )),
                "{engine}: {literal} is not folded: {:?}",
                log.events()
            );
        }
    }
    if cfg!(feature = "jit") {
        for engine in [
            Engine::Native(Provenance::Raw),
            Engine::PureNative(Provenance::Raw),
        ] {
            let k = compile(src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            assert!(native_function(&*k, engine, "n_c").ends_with("= f64_neg"));
        }
    }
}

/// `-x` over a `u64` that is not a constant `i64` holds is refused,
/// naming the operand and its type, as is `-x` over a 128-bit integer;
/// and a `u64` beside a negated literal is a `u64` beside a signed
/// integer.
#[test]
fn negation_of_a_u64_is_refused_by_name() {
    let text = refusal("input cycle: u64\no := -cycle\n");
    assert!(
        text.contains(
            "`(-cycle)` negates `cycle`, a u64, and no integer type holds the negation of \
             every u64"
        ),
        "{text}"
    );
    let text = refusal("input cycle: u64\no := -9223372036854775808\n");
    assert!(text.contains("a u64, and no integer type holds"), "{text}");
    let text = refusal("input cycle: u64\no := cycle + -1\n");
    assert!(
        text.contains("`(cycle + (-1))` is over a u64 and an i64"),
        "{text}"
    );
    for ty in ["u128", "i128"] {
        let text = refusal(&format!("input cycle: u64\nextern a: {ty} = 3\no := -a\n"));
        assert!(
            text.contains(&format!("`(-a)` has no node: {ty} is a 128-bit integer")),
            "{text}"
        );
    }
}

/// `min` and `max` build the form of their arguments' family, on every
/// engine: `min_u64` over unsigned integers and `bool`s, `min_i64` over
/// integers `i64` holds with one signed (a `u64` constant among them),
/// `min_f64` beside a float, which answers NaN for a NaN argument and
/// puts `-0.0` below `0.0`. Each is native.
#[test]
fn min_and_max_follow_the_families_on_every_engine() {
    let src = "input cycle: u64\n\
               extern d: u8 = 200\n\
               extern s: i32 = -2000000000\n\
               extern f: f32 = 1.5\n\
               extern z: f64 = -0.0\n\
               extern neg: f64 = -1.0\n\
               a := to_i64(mod(cycle, 5)) - 2\n\
               u_min := min(cycle, d, 7)\n\
               u_max := max(cycle, d, cycle > 1)\n\
               i_min := min(a, s, d)\n\
               i_max := max(a, 1, -3)\n\
               f_min := min(f, a, 0.25)\n\
               f_max := max(f, d)\n\
               zero_min := min(0.0, z)\n\
               zero_max := max(z, 0.0)\n\
               nan_min := min(1.0, sqrt(neg))\n\
               one := min(a)\n";
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for cycle in 0..4u64 {
            k.put_coordinates(&[cycle]);
            let a = (cycle % 5) as i64 - 2;
            for (name, want) in [
                ("u_min", Value::U64(cycle.min(7))),
                ("u_max", Value::U64(200)),
                ("i_min", Value::I64(-2_000_000_000)),
                ("i_max", Value::I64(a.max(1))),
                ("f_min", Value::F64((a as f64).min(0.25))),
                ("f_max", Value::F64(200.0)),
                ("one", Value::I64(a)),
            ] {
                assert_eq!(k.pull(name), want, "{engine}: `{name}` at {cycle}");
            }
            assert!(
                k.pull("zero_min").as_f64().is_sign_negative(),
                "{engine}: min(0.0, -0.0)"
            );
            assert!(
                k.pull("zero_max").as_f64().is_sign_positive(),
                "{engine}: max(-0.0, 0.0)"
            );
            assert!(
                k.pull("nan_min").as_f64().is_nan(),
                "{engine}: min(1.0, NaN)"
            );
        }
    }
    if cfg!(feature = "jit") {
        for engine in [
            Engine::Native(Provenance::Raw),
            Engine::Native(Provenance::PushPull),
            Engine::PureNative(Provenance::Raw),
        ] {
            let k = compile(src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            for (name, form) in [
                ("u_min", "min_u64"),
                ("u_max", "max_u64"),
                ("i_min", "min_i64"),
                ("i_max", "max_i64"),
                ("f_min", "min_f64"),
                ("f_max", "max_f64"),
            ] {
                let node = native_function(&*k, engine, name);
                assert!(node.ends_with(&format!("= {form}")), "{engine}: {node}");
            }
        }
    }
}

/// `min` and `max` over a `u64` and a signed integer, or over a 128-bit
/// integer, are refused by name, as an operator over them is; with no
/// argument they are refused as before.
#[test]
fn min_and_max_refuse_what_the_operators_refuse() {
    let text = refusal("input cycle: u64\na := to_i64(cycle)\no := min(a, cycle)\n");
    assert!(
        text.contains("`min(a, cycle)` is over a u64 and an i64"),
        "{text}"
    );
    let text = refusal("input cycle: u64\nextern w: u128 = 3\no := max(w, cycle)\n");
    assert!(
        text.contains("`max(w, cycle)` has no node: u128 is a 128-bit integer"),
        "{text}"
    );
    for name in ["min", "max"] {
        let text = refusal(&format!("input cycle: u64\no := {name}()\n"));
        assert!(
            text.contains(&format!("`{name}` takes at least 1 argument, and got 0")),
            "{text}"
        );
    }
}

/// The form a host's call of `name` by name builds over wires of
/// `types` (`build_node`, `Overload::resolve`), or its refusal.
fn hosts_form(name: &str, types: &[polydat::ast::PortType]) -> Result<String, String> {
    use polydat::compile::assembly::WireRef;
    use polydat::dsl::factory::{BuildContext, build_node};
    let wires: Vec<WireRef> = (0..types.len())
        .map(|i| WireRef::input(format!("w{i}")))
        .collect();
    build_node(&BuildContext::default(), name, &wires, types, &[]).map(|n| n.meta().name.clone())
}

/// A host's call of `min` or `max` by name builds the form a program's
/// call over the same types builds, by the one family rule, and is
/// refused where a program's is, in the same words: `min(u64, i64)` is
/// refused, where the registry once built the `f64` form for it.
#[test]
fn a_hosts_min_and_max_by_name_follow_the_families() {
    use polydat::ast::PortType::*;
    for name in ["min", "max"] {
        for (types, form) in [
            (vec![U64, U8, Bool], "u64"),
            (vec![U32], "u64"),
            (vec![I64, U32, Bool], "i64"),
            (vec![I8, I64], "i64"),
            (vec![U64, I64, F32], "f64"),
            (vec![F64], "f64"),
        ] {
            assert_eq!(
                hosts_form(name, &types).as_deref(),
                Ok(format!("{name}_{form}").as_str()),
                "{name}{types:?}"
            );
        }
        for (types, shown, why) in [
            (
                vec![U64, I64],
                format!("{name}(u64, i64)"),
                "is over a u64 and an i64, and no integer type holds every value of both",
            ),
            (
                vec![I32, U64, U8],
                format!("{name}(i32, u64, u8)"),
                "is over a u64 and an i32, and no integer type holds every value of both",
            ),
            (
                vec![U128, U64],
                format!("{name}(u128, u64)"),
                "has no node: u128 is a 128-bit integer",
            ),
        ] {
            let text = hosts_form(name, &types).expect_err(&shown);
            assert!(text.starts_with(&format!("`{shown}` {why}")), "{text}");
        }
    }
    // The program's refusal of the same types is the same words, after
    // where it is.
    let program = refusal("input cycle: u64\na := to_i64(cycle)\no := min(cycle, a)\n");
    let host = hosts_form("min", &[U64, I64]).expect_err("refused");
    let tail = |text: &str| text[text.find("` is over").expect("the reason")..].to_string();
    assert!(program.contains(&tail(&host)), "{program}\n{host}");
}

/// A graph a host assembles from `min` and `max` by name computes on
/// every engine what the program spelling the same calls does.
#[test]
fn a_hosts_min_and_max_compute_as_a_programs_on_every_engine() {
    use polydat::ast::PortType;
    use polydat::compile::assembly::{PolydatAssembler, WireRef};
    use polydat::dsl::factory::{BuildContext, build_node};
    let ctx = BuildContext::default();
    let node = |name: &str, wires: &[WireRef], types: &[PortType]| {
        build_node(&ctx, name, wires, types, &[]).unwrap_or_else(|e| panic!("{name}: {e}"))
    };
    let build = || {
        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        let cycle = WireRef::input("cycle");
        let (i, f) = (WireRef::node("i"), WireRef::node("f"));
        asm.add_node(
            "i",
            node("to_i64", std::slice::from_ref(&cycle), &[PortType::U64]),
            vec![cycle.clone()],
        );
        asm.add_node(
            "f",
            node("to_f64", std::slice::from_ref(&cycle), &[PortType::U64]),
            vec![cycle.clone()],
        );
        let u_wires = vec![cycle.clone(), cycle.clone()];
        asm.add_node(
            "u_min",
            node("min", &u_wires, &[PortType::U64, PortType::U64]),
            u_wires,
        );
        let i_wires = vec![i.clone(), i.clone()];
        asm.add_node(
            "i_max",
            node("max", &i_wires, &[PortType::I64, PortType::I64]),
            i_wires,
        );
        let f_wires = vec![f.clone(), i.clone()];
        asm.add_node(
            "f_min",
            node("min", &f_wires, &[PortType::F64, PortType::I64]),
            f_wires,
        );
        for name in ["u_min", "i_max", "f_min"] {
            asm.add_output(name, WireRef::node(name));
        }
        asm
    };
    for engine in engines() {
        let mut k = build()
            .compile(engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for cycle in 0..4u64 {
            k.put_coordinates(&[cycle]);
            assert_eq!(k.pull("u_min"), Value::U64(cycle), "{engine}");
            assert_eq!(k.pull("i_max"), Value::I64(cycle as i64), "{engine}");
            assert_eq!(k.pull("f_min"), Value::F64(cycle as f64), "{engine}");
        }
    }
}

/// A module the program names after a library node is typed as the
/// module declares its output, on every engine, as the lowering builds
/// it: an operator over a call of a module `min` that answers an `f64`
/// is the `f64` operator, where the family rule typed the call as its
/// arguments' `u64`; and one over a module `sin` that answers a `u64`
/// is the `u64` operator, where the registry typed it as the library's
/// `f64` sine.
#[test]
fn a_module_named_after_a_library_node_is_typed_as_the_module() {
    let src = "input cycle: u64\n\
               min(a: u64, b: u64) -> (m: f64) := {\n\
               \x20   m := to_f64(a) + 0.5\n\
               }\n\
               sin(x: u64) -> (y: u64) := {\n\
               \x20   y := x\n\
               }\n\
               max(a: i64, b: u64) -> (m: i64) := {\n\
               \x20   m := a\n\
               }\n\
               s := to_i64(cycle) - 1\n\
               r := min(cycle, 7) * 2\n\
               q := sin(cycle) + 1\n\
               p := max(s, cycle) - 1\n";
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for cycle in 0..4u64 {
            k.put_coordinates(&[cycle]);
            assert_eq!(
                k.pull("r"),
                Value::F64((cycle as f64 + 0.5) * 2.0),
                "{engine}"
            );
            assert_eq!(k.pull("q"), Value::U64(cycle + 1), "{engine}");
            assert_eq!(k.pull("p"), Value::I64(cycle as i64 - 2), "{engine}");
        }
    }
}

/// A pass-through answers the type of the argument it hands on, so an
/// operator over `default_or` or `log_info` is of that argument's
/// family: `default_or(vec_mean(s), 0.0) * k` is an `f64` product, and
/// a named argument types the call as a positional one does, on every
/// engine. Where the argument answers `None`, an empty list's mean or a
/// one-element list's variance, the fallback stands for it before the
/// operator, on every engine that keeps a `None`.
#[test]
fn an_operator_over_a_pass_through_is_of_its_arguments_family() {
    let src = "input cycle: u64\n\
               extern s: vec_f64 = [1.0, 2.0, 4.0]\n\
               extern si: vec_i64 = [3, -5]\n\
               extern k: f64 = 2.0\n\
               a := default_or(vec_mean(s), 0.0) * k\n\
               b := default_or(vec_min(s), 0.0) + k\n\
               c := default_or(vec_variance(s), 0.0) - k\n\
               d := default_or(vec_sum(si), 0) * 2\n\
               e := default_or(vec_mean(s), 0.0) < k\n\
               f := log_info(vec_mean(si)) / 2.0\n\
               g := default_or(value: vec_max(s), fallback: 0.0) * k\n\
               h := default_or(to_f64(cycle), 0.0) * 0.5\n";
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for cycle in 0..3u64 {
            k.put_coordinates(&[cycle]);
            assert_eq!(k.pull("a"), Value::F64(7.0 / 3.0 * 2.0), "{engine}");
            assert_eq!(k.pull("b"), Value::F64(3.0), "{engine}");
            // Welford's variance of `[1, 2, 4]`, `7/3` to the last
            // bit it rounds to, less `2.0`.
            assert_eq!(
                k.pull("c"),
                Value::F64(0.333_333_333_333_333_04),
                "{engine}"
            );
            assert_eq!(k.pull("d"), Value::I64(-4), "{engine}");
            assert_eq!(k.pull("e"), Value::Bool(false), "{engine}");
            assert_eq!(k.pull("f"), Value::F64(-0.5), "{engine}");
            assert_eq!(k.pull("g"), Value::F64(8.0), "{engine}");
            assert_eq!(k.pull("h"), Value::F64(cycle as f64 * 0.5), "{engine}");
        }
    }
    let src = "input cycle: u64\n\
               extern empty: vec_f64 = []\n\
               extern one: vec_f64 = [1.0]\n\
               extern k: f64 = 2.0\n\
               a := default_or(vec_mean(empty), 0.5) * k\n\
               c := default_or(vec_variance(one), 0.25) - k\n";
    for engine in engines()
        .into_iter()
        .filter(|e| !matches!(e, Engine::PureNative(_)))
    {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.put_coordinates(&[0]);
        assert_eq!(k.pull("a"), Value::F64(1.0), "{engine}");
        assert_eq!(k.pull("c"), Value::F64(0.25 - 2.0), "{engine}");
    }
}

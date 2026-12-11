// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A node whose answer is a truth value answers a `bool`
//! (library_catalog.md, "Truth-valued nodes answer `bool`").
//!
//! `vec_contains_<t>` and `vec_set_eq_<t>` for every carrier and `str`,
//! `is_stable`, `stability`'s `stable`, `fair_coin`, `unfair_coin` and `n_of` answer
//! `true` or `false`, as a comparison does, so each reads as written
//! under `!`, `&&`, `||`, `if` and `select`, and as `1` or `0` through
//! the catalog's exact widening where a number is wanted. Counts and
//! positions stay integers. `if` over two `bool` branches is a `bool`
//! (`select_bool`), and `select` over a `bool` condition builds its
//! `bool` form, with no conversion of the condition. Every engine, in
//! every provenance mode, agrees, and each of these runs in native code
//! where it did.

use polydat::ast::Value;
use polydat::dsl::{CompileOptions, compile};
use polydat::{Engine, JitMode, Provenance};

/// Every engine in every provenance mode it has, pure native among
/// them: no output here is `None`.
fn every_engine() -> Vec<Engine> {
    let modes = [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ];
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    all.extend(modes.iter().map(|&p| Engine::Closures(p)));
    if cfg!(feature = "jit") {
        all.extend(
            [Provenance::Raw, Provenance::Pull, Provenance::PushPull]
                .iter()
                .map(|&p| Engine::Native(p)),
        );
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

const PROGRAM: &str = "\
input cycle: u64
v := str_to_vec_i32(\"[1, 5, 9, 13]\")
f := str_to_vec_f64(\"[1.0, 5.0]\")
s := str_to_vec_str(\"[\\\"1\\\", \\\"5\\\"]\")
x := mod(cycle, 16)
c := vec_contains_i32(v, to_i64(x))
cf := vec_contains_f64(f, to_f64(x))
cs := vec_contains_str(s, x)
pos := vec_position_i32(v, to_i64(x))
same := vec_set_eq_i32(v, v)
eq := vec_set_eq_i32(v, str_to_vec_i32(if(x > 7, \"[13, 9, 5, 1, 1]\", \"[1, 5]\")))
differ := vec_set_eq_str(s, str_to_vec_str(\"[\\\"1\\\"]\"))
both := c && x > 3
either := cs || cf
neg := !c
pick := if(c, 10, 20)
pb := if(c, x > 3, x > 100)
coin := unfair_coin(cycle, 0.5)
fair := fair_coin(cycle)
nof := n_of(cycle, 3, 10)
chosen := select(coin, 1, 2)
by_count := select(x, 1, 2)
count := c + cs
tb := type_of(pb)
";

/// The outputs and what each answers at `cycle`, given the coins the
/// interpreter drew there.
fn want(cycle: u64, coin: bool) -> Vec<(&'static str, Value)> {
    let x = cycle % 16;
    let c = [1, 5, 9, 13].contains(&x);
    let cf = [1, 5].contains(&x);
    let cs = cf;
    vec![
        ("c", Value::Bool(c)),
        ("cf", Value::Bool(cf)),
        ("cs", Value::Bool(cs)),
        (
            "pos",
            Value::U64([1, 5, 9, 13].iter().position(|&e| e == x).unwrap_or(4) as u64),
        ),
        ("same", Value::Bool(true)),
        ("eq", Value::Bool(x > 7)),
        ("differ", Value::Bool(false)),
        ("both", Value::Bool(c && x > 3)),
        ("either", Value::Bool(cs || cf)),
        ("neg", Value::Bool(!c)),
        ("pick", Value::U64(if c { 10 } else { 20 })),
        ("pb", Value::Bool(if c { x > 3 } else { x > 100 })),
        ("chosen", Value::U64(if coin { 1 } else { 2 })),
        ("by_count", Value::U64(if x != 0 { 1 } else { 2 })),
        ("count", Value::U64(u64::from(c) + u64::from(cs))),
        ("tb", Value::Str("bool".into())),
    ]
}

/// Every truth-valued node answers a `bool`, and `!`, `&&`, `||`, `if`,
/// `select` and arithmetic read it, on every engine.
#[test]
fn truth_valued_nodes_answer_bool_on_every_engine() {
    // The coins and `n_of` are pure functions of the cycle; the
    // interpreter's draws are the reference.
    let mut oracle = compile(
        PROGRAM,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let mut draws = Vec::new();
    for cycle in 0..32u64 {
        oracle.put_coordinates(&[cycle]);
        let draw: Vec<Value> = ["coin", "fair", "nof"]
            .iter()
            .map(|n| oracle.pull(n))
            .collect();
        for (n, v) in ["coin", "fair", "nof"].iter().zip(&draw) {
            assert!(matches!(v, Value::Bool(_)), "{n} at {cycle}: {v:?}");
        }
        draws.push(draw);
    }
    // `n_of(cycle, 3, 10)` is true for exactly 3 of every 10 cycles.
    for window in draws[..30].chunks(10) {
        assert_eq!(
            window.iter().filter(|d| d[2] == Value::Bool(true)).count(),
            3
        );
    }
    for engine in every_engine() {
        let mut k = compile(PROGRAM, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for (cycle, draw) in draws.iter().enumerate() {
            k.put_coordinates(&[cycle as u64]);
            for (n, v) in ["coin", "fair", "nof"].iter().zip(draw) {
                assert_eq!(&k.pull(n), v, "{engine} at {cycle}: {n}");
            }
            for (name, value) in want(cycle as u64, draw[0].as_bool()) {
                assert_eq!(k.pull(name), value, "{engine} at {cycle}: {name}");
            }
        }
    }
}

/// `if` over two `bool` branches builds `select_bool`, and `select` over
/// a `bool` condition its `bool` form, so no adapter converts a
/// condition or a branch; each, and every truth-valued node, runs in
/// native code on native and in a cone on the interpreter.
#[test]
fn a_bool_select_takes_its_operands_as_written_in_native_code() {
    if !cfg!(feature = "jit") {
        return;
    }
    for engine in [
        Engine::Native(Provenance::Raw),
        Engine::Native(Provenance::PushPull),
        Engine::Interpreter(JitMode::Force),
    ] {
        let k = compile(PROGRAM, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let regions = k.regions();
        let node = |name: &str| {
            let (_, region) = regions
                .region_of_output(name)
                .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
            assert_eq!(
                region.kind,
                polydat::RegionKind::NativeSegment,
                "{engine}: `{name}` is not in native code: {region:?}"
            );
            region
                .nodes
                .iter()
                .find(|n| n.names.iter().any(|n| n == name))
                .unwrap_or_else(|| panic!("{engine}: the node of `{name}`"))
                .function
                .clone()
        };
        assert_eq!(node("pb"), "select_bool_on_bool", "{engine}");
        assert_eq!(node("pick"), "select_u64_on_bool", "{engine}");
        assert_eq!(node("chosen"), "select_on_bool", "{engine}");
        assert_eq!(node("by_count"), "select_on_u64", "{engine}");
        // `same` and `differ` read only constants, and are folded once.
        for name in ["c", "cf", "cs", "eq", "coin", "fair", "nof"] {
            node(name);
        }
        // The arithmetic over truth values widens a `bool` to a number,
        // and a widening whose word is the same in both types is no
        // node at all (type_system.md §6.1): nothing converts at run
        // time.
        let widened: Vec<&str> = regions
            .regions
            .iter()
            .flat_map(|r| &r.nodes)
            .filter(|n| n.function.starts_with("__bool_to"))
            .map(|n| n.function.as_str())
            .collect();
        assert!(widened.is_empty(), "{engine}: {widened:?}");
    }
}

/// `is_stable` and `stability`'s `stable` are a `bool` on every engine,
/// read as one under `!` and `if`, and agree; `is_stable` is assigned as
/// a `bool` wherever one is written.
#[test]
fn is_stable_answers_a_bool_on_every_engine() {
    let src = "extern w: vec_f64\n\
               (level, stable) := stability(w, 0.05, 2)\n\
               verdict := is_stable(w, 0.05, 2)\n\
               unsettled := !is_stable(w, 0.05, 2)\n\
               label := if(is_stable(w, 0.05, 2), \"settled\", \"moving\")\n";
    let window = |v: &[f64]| Value::VecF64(polydat::ast::SliceArc::from_vec(v.to_vec()));
    for engine in every_engine() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for (samples, stable) in [(&[5.0, 5.0][..], true), (&[1.0, 9.0][..], false)] {
            k.set_input("w", window(samples)).unwrap();
            k.put_coordinates(&[0][..k.coord_slots().min(1)]);
            for name in ["stable", "verdict"] {
                assert_eq!(
                    k.pull(name),
                    Value::Bool(stable),
                    "{engine} {samples:?} {name}"
                );
            }
            assert_eq!(
                k.pull("unsettled"),
                Value::Bool(!stable),
                "{engine} {samples:?}"
            );
            assert_eq!(
                k.pull("label"),
                Value::Str(if stable { "settled" } else { "moving" }.into()),
                "{engine} {samples:?}"
            );
        }
    }
}

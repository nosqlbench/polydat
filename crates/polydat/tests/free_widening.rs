// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A widening whose carrier word is the same in both types is free on
//! every engine (type_system.md §6.1, engines.md §3.5).
//!
//! `bool` to any integer, and an unsigned integer to a wider integer of
//! either sign, is no node: the consumer reads the producer's output as
//! its own port's type. These hold that every engine reads the same
//! value through it, `None` included, that a write upstream of it
//! re-runs its reader in every provenance mode, that `explain` still
//! reports it, and that no engine runs a node for it, while a widening
//! that changes the word (`bool` to `f64`) keeps its node.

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

/// Every free widening into a `u64` and an `i64` port: from a
/// comparison's `bool`, a `bool` extern, and `u8`, `u16` and `u32`
/// externs.
const WIDENED: &str = "input cycle: u64\n\
                       extern a8: u8 = 3\n\
                       extern a16: u16 = 300\n\
                       extern a32: u32 = 70000\n\
                       extern fb: bool = true\n\
                       x := mod(cycle, 4)\n\
                       b := x > 1\n\
                       u_b := u64_add(b, cycle)\n\
                       u_fb := u64_add(fb, cycle)\n\
                       u_8 := u64_add(a8, cycle)\n\
                       u_16 := u64_add(a16, cycle)\n\
                       u_32 := u64_add(a32, cycle)\n\
                       i_b := i64_not(b)\n\
                       i_fb := i64_not(fb)\n\
                       i_8 := i64_not(a8)\n\
                       i_16 := i64_not(a16)\n\
                       i_32 := i64_not(a32)\n";

/// The outputs of [`WIDENED`] at `cycle`, with the externs holding
/// `fb`, `a8`, `a16` and `a32`.
fn widened_want(name: &str, cycle: u64, fb: bool, a: [u64; 3]) -> Value {
    let b = u64::from(cycle % 4 > 1);
    let fb = u64::from(fb);
    let not = |v: u64| Value::I64(!(v as i64));
    match name {
        "u_b" => Value::U64(b + cycle),
        "u_fb" => Value::U64(fb + cycle),
        "u_8" => Value::U64(a[0] + cycle),
        "u_16" => Value::U64(a[1] + cycle),
        "u_32" => Value::U64(a[2] + cycle),
        "i_b" => not(b),
        "i_fb" => not(fb),
        "i_8" => not(a[0]),
        "i_16" => not(a[1]),
        "i_32" => not(a[2]),
        other => panic!("no expectation for `{other}`"),
    }
}

const WIDENED_OUTPUTS: [&str; 10] = [
    "u_b", "u_fb", "u_8", "u_16", "u_32", "i_b", "i_fb", "i_8", "i_16", "i_32",
];

/// Every engine reads the same value through each free widening, and a
/// write to the producer's input, a coordinate or an extern, re-runs
/// the reader: the reader's provenance is the producer's.
#[test]
fn every_engine_reads_a_free_widening_and_follows_its_producer() {
    for engine in engines() {
        let mut k: Box<dyn Kernel> = compile(WIDENED, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{WIDENED}"));
        let mut fb = true;
        let mut a = [3u64, 300, 70000];
        for cycle in 0..6u64 {
            k.put_coordinates(&[cycle]);
            if cycle >= 3 {
                // From the fourth cycle on, the externs move too.
                fb = cycle % 2 == 0;
                a = [cycle + 200, cycle + 60000, cycle + 4_000_000_000];
                k.set_input("fb", Value::Bool(fb)).expect("fb");
                k.set_input("a8", Value::U64(a[0])).expect("a8");
                k.set_input("a16", Value::U64(a[1])).expect("a16");
                k.set_input("a32", Value::U64(a[2])).expect("a32");
            }
            for name in WIDENED_OUTPUTS {
                assert_eq!(
                    k.pull(name),
                    widened_want(name, cycle, fb, a),
                    "{engine}: `{name}` at cycle {cycle}"
                );
            }
        }
    }
}

/// A `None` producer reads as `None` through a free widening, and the
/// reader follows the producer once it has a value. Pure native code
/// carries no `None` and is left out.
#[test]
fn a_none_producer_reads_as_none_through_a_free_widening() {
    let src = "input cycle: u64\n\
               extern n8: u8\n\
               extern nb: bool\n\
               nc := n8 > 1\n\
               u_8 := u64_add(n8, cycle)\n\
               u_c := u64_add(nc, cycle)\n\
               u_b := u64_add(nb, cycle)\n\
               i_8 := i64_not(n8)\n\
               i_c := i64_not(nc)\n";
    for engine in engines() {
        if matches!(engine, Engine::PureNative(_)) {
            continue;
        }
        let mut k: Box<dyn Kernel> = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        k.put_coordinates(&[5]);
        for name in ["u_8", "u_c", "u_b", "i_8", "i_c"] {
            assert_eq!(k.pull(name), Value::None, "{engine}: `{name}`");
        }
        k.set_input("n8", Value::U64(7)).expect("n8");
        k.set_input("nb", Value::Bool(true)).expect("nb");
        for (name, want) in [
            ("u_8", Value::U64(12)),
            ("u_c", Value::U64(6)),
            ("u_b", Value::U64(6)),
            ("i_8", Value::I64(!7)),
            ("i_c", Value::I64(!1)),
        ] {
            assert_eq!(
                k.pull(name),
                want,
                "{engine}: `{name}` once the externs hold values"
            );
        }
    }
}

/// The catalog's node names for the free widenings [`WIDENED`] uses.
const FREE_ADAPTERS: [&str; 8] = [
    "__bool_to_u64",
    "__bool_to_i64",
    "__u8_to_u64",
    "__u8_to_i64",
    "__u16_to_u64",
    "__u16_to_i64",
    "__u32_to_u64",
    "__u32_to_i64",
];

/// No engine runs a node for a free widening: `Kernel::regions` lists
/// none, on any engine, while each reader is where it would be beside
/// a producer of its own type.
#[test]
fn no_engine_runs_a_node_for_a_free_widening() {
    for engine in engines() {
        let k: Box<dyn Kernel> = compile(WIDENED, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let regions = k.regions();
        let functions: Vec<&str> = regions
            .regions
            .iter()
            .flat_map(|r| r.nodes.iter().map(|n| n.function.as_str()))
            .collect();
        for adapter in FREE_ADAPTERS {
            assert!(
                !functions.contains(&adapter),
                "{engine}: a `{adapter}` node runs: {functions:?}"
            );
        }
        // Each reader is named by its own function, on the interpreter
        // too, where it reads its widened input through a wrapper.
        for name in WIDENED_OUTPUTS {
            let (_, region) = regions
                .region_of_output(name)
                .unwrap_or_else(|| panic!("{engine}: no region produces `{name}`"));
            let function = if name.starts_with("u_") {
                "u64_add"
            } else {
                "i64_not"
            };
            assert!(
                region
                    .nodes
                    .iter()
                    .any(|n| n.function == function && n.names.iter().any(|o| o == name)),
                "{engine}: `{name}` is not `{function}`: {region:?}"
            );
        }
    }
}

/// A `bool` read as an `f64` is not the same word, so its widening
/// keeps its node, which every engine runs.
#[test]
fn a_bool_read_as_f64_keeps_its_node() {
    let src = "input cycle: u64\n\
               x := mod(cycle, 4)\n\
               f := f64_add(x > 1, 0.5)\n";
    for engine in engines() {
        let mut k: Box<dyn Kernel> = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let functions: Vec<String> = k
            .regions()
            .regions
            .iter()
            .flat_map(|r| r.nodes.iter().map(|n| n.function.clone()))
            .collect();
        assert!(
            functions.iter().any(|f| f == "__bool_to_f64"),
            "{engine}: no `__bool_to_f64` node: {functions:?}"
        );
        for cycle in 0..4u64 {
            k.put_coordinates(&[cycle]);
            let want = if cycle % 4 > 1 { 1.5 } else { 0.5 };
            assert_eq!(k.pull("f"), Value::F64(want), "{engine}: cycle {cycle}");
        }
    }
}

/// `explain` still says the widening happened: the compile log records
/// a `TypeWidening` for each free widening, with no node behind it.
#[test]
fn the_compile_log_reports_each_free_widening() {
    use polydat::dsl::compile::compile_interpreter_logged;
    use polydat::dsl::events::{CompileEvent, CompileEventLog};
    let mut log = CompileEventLog::new();
    compile_interpreter_logged(WIDENED, &CompileOptions::default(), &mut log).expect("compiles");
    let mut widenings: Vec<(String, String, String)> = log
        .events()
        .iter()
        .filter_map(|e| match e {
            CompileEvent::TypeWidening { from, to, context } => {
                Some((from.to_string(), to.to_string(), context.clone()))
            }
            _ => None,
        })
        .collect();
    widenings.sort();
    let want = [
        ("bool", "i64", "b → i_b"),
        ("bool", "i64", "fb → i_fb"),
        ("bool", "u64", "b → u_b"),
        ("bool", "u64", "fb → u_fb"),
        ("u16", "i64", "a16 → i_16"),
        ("u16", "u64", "a16 → u_16"),
        ("u32", "i64", "a32 → i_32"),
        ("u32", "u64", "a32 → u_32"),
        ("u8", "i64", "a8 → i_8"),
        ("u8", "u64", "a8 → u_8"),
    ];
    let want: Vec<(String, String, String)> = want
        .iter()
        .map(|(f, t, c)| (f.to_string(), t.to_string(), c.to_string()))
        .collect();
    assert_eq!(widenings, want);
    assert!(
        !log.events()
            .iter()
            .any(|e| matches!(e, CompileEvent::TypeAdapterInserted { .. })),
        "a free widening is reported as an inserted adapter: {:?}",
        log.events()
    );
}

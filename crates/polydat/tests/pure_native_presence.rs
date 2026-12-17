// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A node's `None` on pure native (engines.md §3.3, "Pure native and a
//! node's `None`"): where `has_value`, or `default_or` as its value,
//! reads it, through copies, a record's member and a module's among
//! them, it answers what every other engine answers, from the presence
//! the node's step writes; where no one reads it, it fails nothing;
//! where a host reads it by name, the read of that output alone fails,
//! naming it; and where any other step reads it, the run fails naming
//! the node. On every engine and in every provenance mode.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// Every engine, in every provenance mode it has.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for p in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(p));
    }
    if cfg!(feature = "jit") {
        for p in [Provenance::Raw, Provenance::Pull, Provenance::PushPull] {
            all.push(Engine::Native(p));
        }
        for p in [Provenance::Raw, Provenance::PushPull] {
            all.push(Engine::PureNative(p));
        }
    }
    all
}

/// Pure native in both its modes, where the build has it.
fn pure_native() -> Vec<Engine> {
    engines()
        .into_iter()
        .filter(|e| matches!(e, Engine::PureNative(_)))
        .collect()
}

fn kernel(source: &str, engine: Engine) -> Box<dyn Kernel> {
    compile(source, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{source}"))
}

/// The text of a read's failure, or the value it answered.
fn read(k: &mut dyn Kernel, output: &str) -> Result<Value, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull(output))).map_err(|p| {
        p.downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    })
}

/// Programs whose `None`s only `has_value` and `default_or` read, each
/// over the cycles it is read at: an element past a list's end (a kit
/// that answers `None` on its one output), a division by zero (a
/// dedicated operation, run as its node's form that says `None` here),
/// a float division, a profile that settles nowhere or has too few
/// samples (a members kit, `None` on its settled members alone or on
/// every member), a record's member, a module's output, and a value a
/// host reads by name that `default_or` reads too.
const ANSWERED: &[(&str, &str)] = &[
    (
        "an element past the end",
        "input cycle: u64\nx := default_or(vec_at_i32([1, 2, 3], cycle), -1)\n\
         h := has_value(vec_at_i32([1, 2, 3], cycle))\n",
    ),
    (
        "a division by zero",
        "input cycle: u64\nd := cycle % 3\nq := default_or(10 / d, 99)\nh := has_value(10 / d)\n",
    ),
    (
        "a float division by zero",
        "input cycle: u64\nd := to_f64(cycle % 3)\nq := default_or(1.5 / d, 0.25)\n\
         h := has_value(1.5 / d)\n",
    ),
    (
        "a profile that settles nowhere or has too few samples",
        "input cycle: u64\nextern xs: vec_f64 = [1.0, 2.0, 4.0, 8.0, 16.0, 5.0, 5.0, 5.0, 5.0]\n\
         w := vec_tail(xs, cycle % 9)\n\
         r(w: vec_f64) -> (ok: bool, at: u64) := {\n\
         \x20 p := stability_profile(w, [4], buckets: 4)\n\
         \x20 ok := has_value(p.settled_scale)\n\
         \x20 at := default_or(p.settled_scale, 0)\n}\n\
         out := r(w)\nok := out.ok\nat := out.at\n",
    ),
    (
        "a record's member read by name and by has_value",
        "input cycle: u64\nextern xs: vec_f64 = [5.0, 5.0, 5.0, 5.0, 1.0, 9.0, 1.0, 9.0]\n\
         w := xs[cycle % 5..cycle % 5 + 4]\n\
         p := stability_profile(w, [4], buckets: 4)\n\
         ok := has_value(p.settled_scale)\nn := p.n\n",
    ),
    (
        "a named value default_or reads",
        "input cycle: u64\na := vec_at_i32([5, 6], cycle)\nd := default_or(a, -1)\n",
    ),
];

/// Every program of [`ANSWERED`] answers alike on every engine, pure
/// native among them, for every output it reads with no `None`.
#[test]
fn has_value_and_default_or_answer_a_none_alike_on_every_engine() {
    for (what, source) in ANSWERED {
        let outputs: Vec<&str> = ["x", "h", "q", "ok", "at", "n", "d"]
            .into_iter()
            .filter(|o| source.contains(&format!("\n{o} :=")))
            .collect();
        let answers = |engine: Engine| -> Vec<Value> {
            let mut k = kernel(source, engine);
            (0..10u64)
                .flat_map(|cycle| {
                    k.put_coordinates(&[cycle]);
                    outputs.iter().map(|o| k.pull(o)).collect::<Vec<_>>()
                })
                .collect()
        };
        let want = answers(Engine::Interpreter(JitMode::Off));
        assert!(!want.contains(&Value::None), "{what}: {want:?}");
        for engine in engines() {
            assert_eq!(answers(engine), want, "{engine}: {what}");
        }
    }
}

/// The cases reach both answers: some cycle of each program reads a
/// `None` and some a value.
#[test]
fn the_cases_read_a_none_and_a_value() {
    let none_at = |source: &str, output: &str| -> Vec<bool> {
        let mut k = kernel(source, Engine::Interpreter(JitMode::Off));
        (0..10u64)
            .map(|cycle| {
                k.put_coordinates(&[cycle]);
                k.pull(output) == Value::Bool(false)
            })
            .collect()
    };
    for (what, source) in ANSWERED {
        let o = if source.contains("\nh :=") {
            "h"
        } else if source.contains("\nok :=") {
            "ok"
        } else {
            continue;
        };
        let seen = none_at(source, o);
        assert!(
            seen.contains(&true) && seen.contains(&false),
            "{what}: {seen:?}"
        );
    }
}

/// On pure native the host's read of a named output that holds a
/// `None` fails naming it, and that read alone: a read of an output
/// that reads the `None` through `default_or`, before it and after it,
/// is served. Every other engine answers `None` for it.
#[test]
fn a_host_read_of_a_none_fails_that_read_alone_on_pure_native() {
    let source = "input cycle: u64\na := vec_at_i32([5, 6], cycle)\nd := default_or(a, -1)\n";
    for engine in engines() {
        let mut k = kernel(source, engine);
        k.put_coordinates(&[3]);
        assert_eq!(k.pull("d"), Value::I64(-1), "{engine}");
        match engine {
            Engine::PureNative(_) => {
                let text = read(k.as_mut(), "a").expect_err("pure native carries no None");
                assert!(
                    text.starts_with(
                        "`a` is None: vec_at_i32's `output` answered None, and the pure \
                         native tier cannot carry a `None` to a host: every step is native \
                         code and there is no closure to keep one. Read it through \
                         `has_value` or `default_or`, which this tier answers, or run this \
                         program on `native`, which answers None here as the interpreter \
                         does (docs/design/engines.md §3.3)"
                    ),
                    "{engine}: {text}"
                );
            }
            _ => assert_eq!(k.pull("a"), Value::None, "{engine}"),
        }
        assert_eq!(k.pull("d"), Value::I64(-1), "{engine}");
        k.put_coordinates(&[1]);
        assert_eq!(k.pull("a"), Value::I64(6), "{engine}");
        assert_eq!(k.pull("d"), Value::I64(6), "{engine}");
    }
}

/// On pure native a `None` that a step reads which would propagate it
/// fails the run naming the node, every output at once, and naming the
/// node and the member where it is `None` alone, as it did before
/// presence slots: the tier has no `None` to hand on.
#[test]
fn a_none_a_step_would_propagate_fails_by_name_on_pure_native() {
    let cases: [(&str, &str, &str); 2] = [
        (
            "input cycle: u64\nb := vec_at_i32([5, 6], cycle) + 1\nd := default_or(vec_at_i32([5, 6], cycle), 0)\n",
            "b",
            "vec_at_i32 answered None on the pure native tier, which cannot carry a `None`: \
             every step is native code and there is no closure to keep one. Run this program \
             on `native`, which answers None here as the interpreter does \
             (docs/design/engines.md §3.3)",
        ),
        (
            "input cycle: u64\nextern xs: vec_f64 = [1.0, 2.0, 4.0, 8.0]\n\
             m(w: vec_f64) -> (s: u64) := {\n\
             \x20 p := stability_profile(w, [4])\n\
             \x20 s := p.settled_scale + 1\n}\n\
             s := m(xs)\n",
            "s",
            "stability_profile's member `settled_scale` answered None on the pure native \
             tier, which cannot carry a `None` to a step that does not take one, or to a host: \
             every step is native code and there is no closure to keep one. Read it through \
             `has_value` or `default_or`, which this tier answers, or run this program on \
             `native`, which answers None here as the interpreter does \
             (docs/design/engines.md §3.3)",
        ),
    ];
    for (source, output, want) in cases {
        for engine in pure_native() {
            let mut k = kernel(source, engine);
            k.put_coordinates(&[2]);
            let text = read(k.as_mut(), output).expect_err("pure native carries no None");
            assert!(text.starts_with(want), "{engine}: {text}");
        }
    }
}

/// A profile bound in a module whose settled members no one reads
/// answers its other members on pure native for a window that settles
/// nowhere, as on every engine: its `None` is observed by nothing.
#[test]
fn an_unread_none_member_fails_nothing() {
    let source = "input cycle: u64\nextern xs: vec_f64 = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]\n\
                  m(w: vec_f64) -> (n: u64, stable: bool) := {\n\
                  \x20 p := stability_profile(w, [6])\n\
                  \x20 n := p.n[0]\n\
                  \x20 stable := p.stable[0]\n}\n\
                  r := m(xs)\n";
    for engine in engines() {
        let mut k = kernel(source, engine);
        k.put_coordinates(&[0]);
        assert_eq!(k.pull("r.n"), Value::U64(6), "{engine}");
        assert_eq!(k.pull("r.stable"), Value::Bool(false), "{engine}");
    }
}

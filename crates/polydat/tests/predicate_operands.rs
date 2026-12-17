// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A `where` predicate a program evaluates (comprehension_forms.md
//! §10.7.0, "What is refused when, for a predicate", §10.9.1): each
//! expression of it the language evaluates is built once, when the
//! comprehension is built, its operands (the tuple's elements and the
//! scope's names it reads) inputs of their types, and each tuple writes
//! the operands into the kernel its owner keeps and pulls. On every
//! engine and in every provenance mode, in every position a predicate
//! appears: a `fold`, a `for` statement, a producer and a derivation
//! with chained `where`s, a tile's `@for` at the top and nested, a
//! module body and a `for` body. An expression that cannot be built
//! over its operands' types is refused when the program is built; a
//! node that answers None for a value at run time makes the predicate
//! None, which keeps no tuple; a value a constant parameter refuses
//! fails the evaluation that reads it; and a host's evaluation keeps
//! writing each operand as its literal.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The interpreter with each cone mode, and each engine in every
/// provenance mode it has, where the build has it.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for provenance in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(provenance));
    }
    if cfg!(feature = "jit") {
        for provenance in [
            Provenance::Raw,
            Provenance::Push,
            Provenance::Pull,
            Provenance::PushPull,
        ] {
            all.push(Engine::Native(provenance));
            all.push(Engine::PureNative(provenance));
        }
    }
    all
}

/// `src` built on `engine`, or `None` where the build refuses the mode.
fn build(src: &str, engine: Engine) -> Option<Box<dyn Kernel>> {
    match compile(src, &CompileOptions::default().engine(engine)) {
        Ok(kernel) => Some(kernel),
        Err(e) if e.to_string().contains(") engine refuses this program: ") => None,
        Err(e) => panic!("{engine}: {e}\n{src}"),
    }
}

/// The build's refusal of `src` on `engine`.
fn refusal(src: &str, engine: Engine) -> String {
    match compile(src, &CompileOptions::default().engine(engine)) {
        Ok(_) => panic!("{engine}: built\n{src}"),
        Err(e) => e.to_string(),
    }
}

/// The message of a panic `f` raises.
fn panic_message(f: impl FnOnce()) -> String {
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .expect_err("the evaluation fails");
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

const VALS: [f64; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];
const XS: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
const YS: [f64; 4] = [4.0, 1.0, 3.0, 2.0];

/// Folds whose predicates read the element alone, the element and a
/// wire that moves every cycle, each tuple's value of a range, two
/// elements of a zip, a record's member, an expression that answers
/// None for some tuples, and a derivation's chained `where`s over a
/// producer's, fold each cycle's survivors (every fold keeps a tuple on
/// every cycle, so the first cycle builds each fold's body); and after
/// the first cycle no evaluation builds a program, whatever values the
/// operands take.
#[test]
fn a_folds_predicates_select_each_cycles_tuples_and_build_once() {
    let src = "input cycle: u64\n\
               extern vals: vec_f64 = [1.0, 2.0, 3.0, 4.0, 5.0]\n\
               extern xs: vec_f64 = [1.0, 2.0, 3.0, 4.0]\n\
               extern ys: vec_f64 = [4.0, 1.0, 3.0, 2.0]\n\
               bounds(t: f64) -> (lo: f64, hi: f64) := {\n    lo := t\n    hi := t + 2.0\n}\n\
               c := to_f64(cycle)\n\
               t := to_f64(cycle % 4)\n\
               b := bounds(t)\n\
               lit := fold(for x in vals where {x} * 2.0 > 5.0, f64_add(_, _), c)\n\
               moving := fold(for x in vals where {x} - {t} > 0.5, f64_add(_, _), c)\n\
               ranged := fold(for i in 0..100 where {i} % 3 == 0, u64_add(_, _), cycle)\n\
               zipped := fold(for (x, y) in (xs, ys) where {x} + 0.5 > {y}, f64_add(_, _), c, map: x)\n\
               member := fold(for x in vals where {x} > {b__lo} + 0.5, f64_add(_, _), c)\n\
               partial := fold(for i in 0..6 where 10 / ({i} % 3) > 3, u64_add(_, _), cycle)\n\
               base := for x in vals where {x} * 2.0 > 3.0\n\
               narrow := for base where {x} - {t} < 2.5 where {x} % 2.0 == 0.0\n\
               chained := fold(narrow, f64_add(_, _), c)\n\
               fresh := fold(for x in vals where {x} * 0.5 - {c} > -2.0, f64_add(_, _), c)\n";
    let outputs = [
        "lit", "moving", "ranged", "zipped", "member", "partial", "chained", "fresh",
    ];
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        let mut built = None;
        for cycle in 0..40u64 {
            k.put_coordinates(&[cycle]);
            let c = cycle as f64;
            let t = (cycle % 4) as f64;
            let sum = |keep: &dyn Fn(f64) -> bool| VALS.iter().filter(|x| keep(**x)).sum::<f64>();
            let want = [
                Value::F64(sum(&|x| x * 2.0 > 5.0) + c),
                Value::F64(sum(&|x| x - t > 0.5) + c),
                Value::U64((0..100u64).filter(|i| i % 3 == 0).sum::<u64>() + cycle),
                Value::F64(
                    XS.iter()
                        .zip(YS)
                        .filter(|(x, y)| **x + 0.5 > *y)
                        .map(|(x, _)| x)
                        .sum::<f64>()
                        + c,
                ),
                Value::F64(sum(&|x| x > t + 0.5) + c),
                Value::U64(
                    (0..6u64)
                        .filter(|i| 10u64.checked_div(i % 3).is_some_and(|q| q > 3))
                        .sum::<u64>()
                        + cycle,
                ),
                Value::F64(sum(&|x| x * 2.0 > 3.0 && x - t < 2.5 && x % 2.0 == 0.0) + c),
                Value::F64(sum(&|x| x * 0.5 - c > -2.0) + c),
            ];
            for (output, want) in outputs.iter().zip(want) {
                assert_eq!(k.pull(output), want, "{engine} cycle {cycle} {output}");
            }
            let programs = k.ledger().programs();
            match built {
                None => built = Some(programs),
                Some(before) => assert_eq!(
                    programs, before,
                    "{engine} cycle {cycle}: an evaluation built a program"
                ),
            }
        }
    }
}

/// The predicate a fold keeps is evaluated over a thousand distinct
/// values every cycle without building a program for any of them, and
/// selects what the same filter in Rust selects.
#[test]
fn a_predicate_over_many_distinct_values_builds_nothing_per_value() {
    let vals: Vec<f64> = (0..1000).map(|i| f64::from(i) * 1.001 + 0.25).collect();
    let list = vals
        .iter()
        .map(|v| format!("{v:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    let src = format!(
        "input cycle: u64\n\
         extern vals: vec_f64 = [{list}]\n\
         o := fold(for x in vals where {{x}} * 3.0 > 1500.5, f64_add(_, _), to_f64(cycle))\n"
    );
    for engine in engines() {
        let Some(mut k) = build(&src, engine) else {
            continue;
        };
        k.put_coordinates(&[0]);
        let want: f64 = vals.iter().filter(|x| **x * 3.0 > 1500.5).sum();
        assert_eq!(k.pull("o"), Value::F64(want), "{engine}");
        let programs = k.ledger().programs();
        for cycle in 1..4u64 {
            k.put_coordinates(&[cycle]);
            assert_eq!(k.pull("o"), Value::F64(want + cycle as f64), "{engine}");
        }
        assert_eq!(k.ledger().programs(), programs, "{engine}");
    }
}

/// The tuples of `k`'s traversal `t`, each as the value its body's
/// `output` takes in the activation's first cycle.
fn traversed(k: &mut dyn Kernel, engine: Engine, t: usize, output: &str) -> Vec<Value> {
    let stream = k
        .traverse(t)
        .unwrap_or_else(|e| panic!("{engine}: traversal {t}: {e}"));
    (0..stream.len())
        .map(|i| {
            let mut a = stream
                .activation_on(i, engine)
                .unwrap_or_else(|e| panic!("{engine}: activation {i}: {e}"));
            a.cycle(0).pull(output)
        })
        .collect()
}

/// A `for` statement's predicate, over a tuple's element and a scope's
/// extern that the host moves, selects each opening's tuples; so does a
/// `for` over a producer's derivation; and a `fold` with a predicate in
/// the `for` body, reading the body's element, folds each activation's.
#[test]
fn a_for_statements_and_a_for_bodys_predicates_select_each_openings_tuples() {
    let src = "input cycle: u64\n\
               extern n: u64 = 9\n\
               extern m: u64 = 2\n\
               extern vals: vec_f64 = [1.0, 2.0, 3.0, 4.0, 5.0]\n\
               for k in 0..{n} where {k} % 3 == 0 && {k} * 2 > {m} {\n    y := k + 1\n}\n\
               base := for j in 0..{n}\n\
               odd := for base where {j} % 2 == 1\n\
               for odd {\n    z := j\n}\n\
               for j in 0..3 {\n    w := fold(for x in vals where {x} - {j} > 1.5, f64_add(_, _), 0.0)\n}\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for (n, m) in [(9u64, 2u64), (13, 7), (4, 0), (20, 30)] {
            k.set_input("n", Value::U64(n))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            k.set_input("m", Value::U64(m))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            let want: Vec<Value> = (0..n)
                .filter(|k| k % 3 == 0 && k * 2 > m)
                .map(|k| Value::U64(k + 1))
                .collect();
            assert_eq!(
                traversed(k.as_mut(), engine, 0, "y"),
                want,
                "{engine} n {n} m {m}"
            );
            let odd: Vec<Value> = (0..n).filter(|j| j % 2 == 1).map(Value::U64).collect();
            assert_eq!(traversed(k.as_mut(), engine, 1, "z"), odd, "{engine} n {n}");
            let folded: Vec<Value> = (0..3u64)
                .map(|j| Value::F64(VALS.iter().filter(|x| **x - j as f64 > 1.5).sum()))
                .collect();
            assert_eq!(traversed(k.as_mut(), engine, 2, "w"), folded, "{engine}");
        }
    }
}

/// A tile's `@for` with a predicate, at the top and nested in another
/// projection's body, renders each cycle's survivors.
#[test]
fn a_tiles_predicates_render_each_cycles_survivors() {
    let src = "input cycle: u64\n\
               n := 6 + cycle % 5\n\
               tile t := \"[@for k in 0..{n} where {k} % 3 == 0 sep ',' {${k}}]\"\n\
               tile u := \"[@for j in 1..3 sep ';' {@for k in 0..{j} where {k} * 2 + 1 > 2 sep ',' {${k}}}]\"\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for cycle in 0..12u64 {
            k.put_coordinates(&[cycle]);
            let n = 6 + cycle % 5;
            let want = (0..n)
                .filter(|k| k % 3 == 0)
                .map(|k| k.to_string())
                .collect::<Vec<_>>()
                .join(",");
            assert_eq!(
                k.pull("t").to_display_string(),
                format!("[{want}]"),
                "{engine} cycle {cycle}"
            );
            assert_eq!(
                k.pull("u").to_display_string(),
                "[;1]",
                "{engine} cycle {cycle}"
            );
        }
    }
}

/// A module body's fold with a predicate over the module's inputs folds
/// what each call's values select.
#[test]
fn a_module_bodys_predicate_reads_the_modules_inputs() {
    let src = "input cycle: u64\n\
               extern vals: vec_f64 = [1.0, 2.0, 3.0, 4.0, 5.0]\n\
               above(xs: vec_f64, t: f64) -> (o: f64) := {\n    \
                   o := fold(for x in xs where {x} - {t} > 0.5, f64_add(_, _), 0.0)\n}\n\
               o := above(vals, to_f64(cycle % 5))\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for cycle in 0..10u64 {
            k.put_coordinates(&[cycle]);
            let t = (cycle % 5) as f64;
            let want: f64 = VALS.iter().filter(|x| **x - t > 0.5).sum();
            assert_eq!(k.pull("o"), Value::F64(want), "{engine} cycle {cycle}");
        }
    }
}

/// A predicate expression that cannot be built over its operands' types,
/// or that calls an unknown node, or divides by a `0` it writes, is
/// refused when the program is built, naming the statement, the
/// predicate and the expression as written, in every position, where it
/// failed the first tuple that reached it.
#[test]
fn a_predicate_expression_that_cannot_be_built_is_refused_at_build() {
    let wrapped = "is over a u64 and an i64, and no integer type holds every value of both. \
                   Convert one: `to_i64(x)` reads a `u64` as an `i64` and fails above \
                   `i64::MAX`; `x as f64` computes in `f64`.";
    let unknown = "unknown function: 'nosuch' in 'nosuch({k})'";
    let cases: Vec<(String, String)> = vec![
        (
            "input cycle: u64\no := fold(for i in 0..3 where {i} + -1 > 0, u64_add(_, _), cycle)\n"
                .into(),
            format!(
                "`fold(for i in 0..3 where {{i}} + -1 > 0, …)` at line 2, col 6: predicate \
                 `{{i}} + -1 > 0`: '{{i}} + -1' is refused: line 2, col 8: `({{i}} + (-1))` \
                 {wrapped}"
            ),
        ),
        (
            "input cycle: u64\nextern vals: vec_f64 = [1.0, 2.0]\n\
             o := fold(for x in vals where {x} / 0 > 1.0, f64_add(_, _), 0.0)\n"
                .into(),
            "`fold(for x in vals where {x} / 0 > 1.0, …)` at line 3, col 6: predicate `{x} / 0 \
             > 1.0`: '{x} / 0' is refused: line 2, col 22: f64_div by the constant 0 has no \
             answer for any input: a quotient by zero does not exist"
                .into(),
        ),
        (
            "input cycle: u64\nfor k in 0..3 where nosuch({k}) > 1 {\n    y := k\n}\n".into(),
            format!(
                "`for k in 0..3 where nosuch({{k}}) > 1` at line 2, col 1: predicate \
                 `nosuch({{k}}) > 1`: {unknown}"
            ),
        ),
        (
            "input cycle: u64\nbase := for k in 0..3 where nosuch({k}) > 1\nfor base {\n    y := k\n}\n"
                .into(),
            format!("`for base` at line 3, col 1: predicate `nosuch({{k}}) > 1`: {unknown}"),
        ),
        (
            "input cycle: u64\ntile t := \"[@for k in 0..3 where nosuch({k}) > 1 {${k}}]\"\n"
                .into(),
            format!(
                "tile 't': projection `for k in 0..3 where nosuch({{k}}) > 1` at line 2, col 1: \
                 predicate `nosuch({{k}}) > 1`: {unknown}"
            ),
        ),
        (
            "input cycle: u64\ntile t := \"[@for j in 0..2 {@for k in 0..3 where {k} + -1 > 0 {${k}}}]\"\n"
                .into(),
            format!(
                "tile 't': projection `for k in 0..3 where {{k}} + -1 > 0` at line 2, col 1: \
                 predicate `{{k}} + -1 > 0`: '{{k}} + -1' is refused: line 2, col 8: `({{k}} + \
                 (-1))` {wrapped}"
            ),
        ),
    ];
    for engine in engines() {
        for (src, want) in &cases {
            let got = refusal(src, engine);
            if got.contains(") engine refuses this program: ") {
                continue;
            }
            assert!(
                got.contains(want.as_str()),
                "{engine}: {got}\nwant: {want}\n{src}"
            );
        }
    }
}

/// A node that answers None for a value at run time makes the predicate
/// None, which keeps no tuple, where the expression was built for each
/// value and the build refused the 0; the tuples of the other values
/// are kept.
#[test]
fn a_none_a_node_answers_at_run_time_keeps_no_tuple() {
    let src = "input cycle: u64\n\
               d := cycle % 3\n\
               o := fold(for i in 1..5 where 12 / ({i} * {d}) > 1, u64_add(_, _), cycle)\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for cycle in 0..9u64 {
            k.put_coordinates(&[cycle]);
            let d = cycle % 3;
            let kept: u64 = (1..5u64)
                .filter(|i| 12u64.checked_div(i * d).is_some_and(|q| q > 1))
                .sum();
            assert_eq!(
                k.pull("o"),
                Value::U64(kept + cycle),
                "{engine} cycle {cycle}"
            );
        }
    }
}

/// A value a constant parameter of a node refuses, read there from a
/// wire that moves, fails the evaluation that reads it, naming the
/// predicate and the expression with the value it read; the next
/// cycle's evaluation is whole. A node that fails on a value at run
/// time fails that evaluation with the expression shown with its
/// values.
#[test]
fn a_refused_value_fails_the_evaluation_that_reads_it() {
    let src = "input cycle: u64\n\
               extern vals: vec_f64 = [1.0, 6.0, 9.0]\n\
               extern big: u64 = 18446744073709551615\n\
               t := to_f64(cycle)\n\
               o := fold(for x in vals where clamp(5.0, {t}, 10.0) > {x}, f64_add(_, _), 0.0)\n\
               w := fold(for i in 0..2 where to_i64({big}) > {i}, u64_add(_, _), 0)\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.put_coordinates(&[11]);
        let message = panic_message(|| {
            k.pull("o");
        });
        assert!(
            message.starts_with(
                "fold at line 5, col 6: the source failed: comprehension filter \
                 'clamp(5.0, {t}, 10.0) > {x}': 'clamp(5.0, 11.0, 10.0)' is refused: "
            ),
            "{engine}: {message}"
        );
        k.put_coordinates(&[7]);
        assert_eq!(k.pull("o"), Value::F64(1.0 + 6.0), "{engine}");
        let mut fresh = build(src, engine).expect("built once");
        let message = panic_message(|| {
            fresh.put_coordinates(&[0]);
            fresh.pull("w");
        });
        assert!(
            message.starts_with(
                "fold at line 6, col 6: the source failed: comprehension filter \
                 'to_i64({big}) > {i}': 'to_i64(18446744073709551615)' could not be computed: "
            ),
            "{engine}: {message}"
        );
    }
}

/// A host's evaluation of a comprehension writes a predicate's `u64`
/// operand as its literal, as it did: `{i} + -1` over `0..3` computes
/// in `i64`, which a program's predicate refuses at build.
#[test]
fn a_hosts_evaluation_keeps_literal_operands() {
    use polydat::iteration::comprehension::ast::Comprehension;
    use polydat::iteration::comprehension::runtime::evaluate_for_iteration;
    use polydat::iteration::comprehension::source::{LiteralValue, Source};
    use polydat::iteration::comprehension::validate::{Mode, validate};
    use polydat::kernel::interp::NoScope;
    let c = Comprehension::filter(
        Comprehension::clause(
            "i",
            Source::Literal {
                values: (0..3).map(LiteralValue::Int).collect(),
            },
        ),
        "{i} + -1 > 0",
    );
    let valid = validate(&c, Mode::Permissive).expect("valid");
    let tuples = evaluate_for_iteration(&valid, &NoScope::new()).expect("evaluates");
    let kept: Vec<Value> = tuples
        .iter()
        .map(|t| t.iter().find(|(n, _)| n == "i").expect("i").1.clone())
        .collect();
    assert_eq!(kept, vec![Value::U64(2)]);
}

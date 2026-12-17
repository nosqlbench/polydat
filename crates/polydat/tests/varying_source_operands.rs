// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A comprehension source whose expression reads a value that moves
//! from one evaluation to the next (comprehension_forms.md §3.1.5,
//! §10.7.0): the expression's program is built once, each operand a
//! wire of its type, and each evaluation writes the operands and pulls,
//! on every engine and in every provenance mode, in every form that
//! evaluates a source while the program runs: a `fold`, a producer, a
//! `for` statement when its traversal opens, and a tile's `@for` when
//! it renders. An operand a constant parameter of a node reads, and a
//! `u64` negated where it stands, are the literals of their values, as
//! they were, so the values are the same; a value a node fails on at
//! run time fails that evaluation, naming the expression with the
//! operand's value; and a division by a 0 that reaches its node at run
//! time answers None, as the same expression in a binding does.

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

/// The `n`-th Fibonacci numbers from the first, as `fib(n)` lists them.
fn fib(n: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let (mut a, mut b) = (1u64, 1u64);
    for _ in 0..n {
        out.push(a);
        (a, b) = (b, a + b);
    }
    out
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

/// A fold over a tail and a slice whose length the cycle decides, over a
/// generator whose argument reads the cycle, and over a producer of one,
/// each starting from a value that moves every cycle, fold each cycle's
/// values.
#[test]
fn a_fold_over_a_source_that_reads_the_cycle_folds_each_cycles_values() {
    let src = "input cycle: u64\n\
               extern vals: vec_f64 = [1.0, 2.0, 3.0, 4.0, 5.0]\n\
               c := to_f64(cycle)\n\
               tail := fold(for x in vec_tail(vals, 3 + cycle % 2), f64_add(_, _), c)\n\
               slice := fold(for x in vals[(cycle % 2)..4], f64_add(_, _), c)\n\
               fibs := fold(for p in fib(cycle % 5 + 3), u64_add(_, _), cycle)\n\
               ps := for p in fib(cycle % 5 + 3)\n\
               produced := fold(ps, u64_add(_, _), cycle)\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for cycle in 0..12u64 {
            k.put_coordinates(&[cycle]);
            let c = cycle as f64;
            let tail = VALS[5 - (3 + cycle as usize % 2)..].iter().sum::<f64>() + c;
            let slice = VALS[cycle as usize % 2..4].iter().sum::<f64>() + c;
            let fibs = fib(cycle % 5 + 3).iter().sum::<u64>() + cycle;
            assert_eq!(k.pull("tail"), Value::F64(tail), "{engine} cycle {cycle}");
            assert_eq!(k.pull("slice"), Value::F64(slice), "{engine} cycle {cycle}");
            assert_eq!(k.pull("fibs"), Value::U64(fibs), "{engine} cycle {cycle}");
            assert_eq!(
                k.pull("produced"),
                Value::U64(fibs),
                "{engine} cycle {cycle}"
            );
        }
    }
}

/// A tile's `@for` over expressions of a value that moves every cycle
/// renders each cycle's values: a list element over a placeholder, one
/// that negates a `u64` placeholder, which is the `i64` it was as a
/// literal, and one that reads it in a constant parameter, `clamp`'s
/// `min`, which is the literal of each value.
#[test]
fn a_tiles_for_over_a_value_that_moves_renders_each_cycles_values() {
    let src = "input cycle: u64\n\
               n := cycle % 4\n\
               x := to_f64(cycle % 10)\n\
               tile t := \"[@for e in [{n} + 1, -{n}] sep ',' {${e}}]\"\n\
               tile m := \"[@for e in [clamp(5.0, {x}, 10.0)] sep ',' {${e}}]\"\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for cycle in 0..12u64 {
            k.put_coordinates(&[cycle]);
            let n = cycle % 4;
            let x = (cycle % 10) as f64;
            assert_eq!(
                k.pull("t").to_display_string(),
                format!("[{},{}]", n + 1, -(n as i64)),
                "{engine} cycle {cycle}"
            );
            assert_eq!(
                k.pull("m").to_display_string(),
                format!("[{:?}]", x.max(5.0)),
                "{engine} cycle {cycle}"
            );
        }
    }
}

/// A `for` statement's source over an extern is evaluated each time its
/// traversal opens, with the extern's value then: a generator whose
/// argument is an expression of it, and a tail whose length is.
#[test]
fn a_for_statement_over_an_expression_of_an_extern_opens_with_its_value() {
    let src = "input cycle: u64\n\
               extern n: u64 = 3\n\
               extern vals: vec_f64 = [1.0, 2.0, 3.0, 4.0, 5.0]\n\
               for p in fib({n} + 1) {\n    y := p + cycle\n}\n\
               for x in vec_tail(vals, 3 + n % 2) {\n    z := x + 1.0\n}\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for n in [3u64, 4, 6, 1] {
            k.set_input("n", Value::U64(n))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            let read = |k: &mut dyn Kernel, t: usize, output: &str| -> Vec<Value> {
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
            };
            let fibs: Vec<Value> = fib(n + 1).into_iter().map(Value::U64).collect();
            assert_eq!(read(k.as_mut(), 0, "y"), fibs, "{engine} n {n}");
            let tail: Vec<Value> = VALS[5 - (3 + n as usize % 2)..]
                .iter()
                .map(|v| Value::F64(v + 1.0))
                .collect();
            assert_eq!(read(k.as_mut(), 1, "z"), tail, "{engine} n {n}");
        }
    }
}

/// A division by a 0 that reaches its node at run time answers None, as
/// the same expression in a binding does, where the expression was built
/// for each value and the build refused the constant 0: a list element
/// of None folds to None, which pure native refuses as it refuses any
/// fold that answers None, and a range whose bound is None yields
/// nothing.
#[test]
fn a_division_by_a_zero_at_run_time_answers_none() {
    let src = "input cycle: u64\n\
               n := cycle % 3\n\
               element := fold(for e in [10 / {n}], u64_add(_, _), cycle)\n\
               bound := fold(for e in 0..(10 / n), u64_add(_, _), cycle)\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for cycle in 0..6u64 {
            let n = cycle % 3;
            if n == 0 && matches!(engine, Engine::PureNative(_)) {
                let mut fresh = build(src, engine).expect("built once");
                let message = panic_message(|| {
                    fresh.put_coordinates(&[cycle]);
                    fresh.pull("element");
                });
                assert!(
                    message.starts_with("fold answered None on the pure native tier"),
                    "{engine}: {message}"
                );
                continue;
            }
            k.put_coordinates(&[cycle]);
            match 10u64.checked_div(n) {
                None => {
                    assert_eq!(k.pull("bound"), Value::U64(cycle), "{engine} cycle {cycle}");
                    assert_eq!(k.pull("element"), Value::None, "{engine} cycle {cycle}");
                }
                Some(q) => {
                    assert_eq!(
                        k.pull("element"),
                        Value::U64(q + cycle),
                        "{engine} cycle {cycle}"
                    );
                    assert_eq!(
                        k.pull("bound"),
                        Value::U64((0..q).sum::<u64>() + cycle),
                        "{engine} cycle {cycle}"
                    );
                }
            }
        }
    }
}

/// A value a constant parameter refuses, read there from a value that
/// moves, is refused by the evaluation that reads it, naming the
/// expression with the value, as it was; one cycle's refusal leaves the
/// next cycle's evaluation whole.
#[test]
fn a_refused_constant_of_a_moving_value_fails_that_evaluation_alone() {
    let src = "input cycle: u64\n\
               x := to_f64(cycle)\n\
               tile m := \"[@for e in [clamp(5.0, {x}, 10.0)] sep ',' {${e}}]\"\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.put_coordinates(&[11]);
        let message = panic_message(|| {
            k.pull("m");
        });
        assert!(
            message.starts_with(
                "tile 'm': projection `for e in [clamp(5.0, {x}, 10.0)]` failed at render: \
                 for_each clause 'e in [clamp(5.0, {x}, 10.0)]': 'clamp(5.0, 11.0, 10.0)' is \
                 refused: "
            ),
            "{engine}: {message}"
        );
        assert!(message.contains("clamp"), "{engine}: {message}");
        k.put_coordinates(&[7]);
        assert_eq!(k.pull("m").to_display_string(), "[7.0]", "{engine}");
    }
}

/// An operand is a wire of its type: an expression a `u64` wire does not
/// type is refused as it is in a binding, when the evaluation that
/// builds it runs, naming the expression with the operand's value. A
/// generator's argument `{n} + -1` adds an `i64` to a `u64`.
#[test]
fn an_operand_is_typed_as_its_wire() {
    let src = "input cycle: u64\n\
               n := cycle % 3 + 2\n\
               s := fold(for p in fib({n} + -1), u64_add(_, _), cycle)\n";
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        k.put_coordinates(&[1]);
        let message = panic_message(|| {
            k.pull("s");
        });
        assert!(
            message.starts_with(
                "fold at line 3, col 6: the source failed: for_each clause 'p in fib({n} + \
                 -1)': '3 + -1' is refused: line 2, col 8: `(3 + (-1))` is over a u64 and an \
                 i64, and no integer type holds every value of both."
            ),
            "{engine}: {message}"
        );
    }
}

/// A fold reads each source's text once, into the form its evaluation
/// takes, and runs each evaluation from it: a name, a whole placeholder
/// of one, a record's member, an expression, a range with computed
/// bounds and a named generator each fold what the same source read
/// from its text yields, on every engine; a list wire that is None
/// yields nothing. In a build with debug assertions each evaluation of
/// a resolved source is checked against the reading of its text.
#[test]
fn a_folds_resolved_sources_fold_what_their_text_yields() {
    let src = "input cycle: u64\n\
               extern vals: vec_u64 = [5, 6, 7, 8]\n\
               pair(xs: vec_u64, n: u64) -> (xs: vec_u64, n: u64) := {\n    xs := xs\n    n := n\n}\n\
               rec := pair(vals, cycle)\n\
               gone := value_if(cycle % 2 == 0, vals)\n\
               named := fold(for x in vals, u64_add(_, _), cycle)\n\
               placed := fold(for x in {vals}, u64_add(_, _), cycle)\n\
               member := fold(for x in rec.xs, u64_add(_, _), cycle)\n\
               sliced := fold(for x in vals[1..(cycle % 3 + 1)], u64_add(_, _), cycle)\n\
               ranged := fold(for x in 0..(cycle % 4), u64_add(_, _), cycle)\n\
               fibs := fold(for x in fib(cycle % 4), u64_add(_, _), cycle)\n\
               maybe := fold(for x in gone, u64_add(_, _), cycle)\n";
    let vals = [5u64, 6, 7, 8];
    for engine in engines() {
        let Some(mut k) = build(src, engine) else {
            continue;
        };
        for cycle in 0..8u64 {
            k.put_coordinates(&[cycle]);
            let whole = vals.iter().sum::<u64>() + cycle;
            assert_eq!(k.pull("named"), Value::U64(whole), "{engine} cycle {cycle}");
            assert_eq!(
                k.pull("placed"),
                Value::U64(whole),
                "{engine} cycle {cycle}"
            );
            assert_eq!(
                k.pull("member"),
                Value::U64(whole),
                "{engine} cycle {cycle}"
            );
            let hi = (cycle % 3 + 1) as usize;
            assert_eq!(
                k.pull("sliced"),
                Value::U64(vals[1..hi].iter().sum::<u64>() + cycle),
                "{engine} cycle {cycle}"
            );
            assert_eq!(
                k.pull("ranged"),
                Value::U64((0..cycle % 4).sum::<u64>() + cycle),
                "{engine} cycle {cycle}"
            );
            assert_eq!(
                k.pull("fibs"),
                Value::U64(fib(cycle % 4).iter().sum::<u64>() + cycle),
                "{engine} cycle {cycle}"
            );
            if cycle % 2 == 0 {
                assert_eq!(k.pull("maybe"), Value::U64(whole), "{engine} cycle {cycle}");
            }
        }
    }
}

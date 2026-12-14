// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `fold` over a comprehension (comprehension_forms.md §9.5.5), on every
//! engine and provenance mode: values against a hand computation, record
//! accumulators, `None` passed to the step and skipped by the standard
//! reducers, an empty source answering the starting accumulator, tuple
//! elements filling the open parameters by name or by position, a fold
//! and a tile's projection body inside a module calling a function
//! parameter, the list reductions, every refusal by its text, and a fold
//! over ten million positions holding nothing per position.
//!
//! A binary of its own: the memory test counts the allocations of its
//! thread through the global allocator, which the suite's tests share.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The system allocator, counting each thread's allocations and the
/// bytes it holds, so a test reads what its own thread did.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static PEAK: Cell<i64> = const { Cell::new(0) };
}

fn note(bytes: i64, allocation: bool) {
    let _ = ALLOCATIONS.try_with(|a| {
        if allocation {
            a.set(a.get() + 1);
        }
    });
    let _ = LIVE.try_with(|l| {
        let now = l.get() + bytes;
        l.set(now);
        let _ = PEAK.try_with(|p| p.set(p.get().max(now)));
    });
}

// SAFETY: every call forwards to the system allocator unchanged; the
// counters are thread-local cells with constant initializers, which
// allocate nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size() as i64, true);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        note(-(layout.size() as i64), false);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size as i64 - layout.size() as i64, true);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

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
        for provenance in [Provenance::Raw, Provenance::Pull, Provenance::PushPull] {
            all.push(Engine::Native(provenance));
        }
        for provenance in [Provenance::Raw, Provenance::PushPull] {
            all.push(Engine::PureNative(provenance));
        }
    }
    all
}

fn kernel(src: &str, engine: Engine) -> Box<dyn Kernel> {
    compile(src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"))
}

/// The refusal of `src`, on the default engine.
fn refusal(src: &str) -> String {
    match compile(src, &CompileOptions::default()) {
        Ok(_) => panic!("expected a refusal of:\n{src}"),
        Err(e) => e.to_string(),
    }
}

/// `names` read after the coordinates are put to `cycle`.
fn read(k: &mut dyn Kernel, cycle: u64, names: &[&str]) -> Vec<Value> {
    k.put_coordinates(&[cycle]);
    names.iter().map(|n| k.pull(n)).collect()
}

/// The sample the programs below map position `i` to.
fn sample(i: u64) -> f64 {
    ((i * 37 + 11) % 101) as f64 / 7.0
}

const SAMPLE: &str =
    "sample(i: u64) -> (x: f64) := {\n    x := to_f64((i * 37 + 11) % 101) / 7.0\n}\n";

/// Welford's mean and sum of squared deviations, as `welford_step` adds.
fn welford(xs: &[f64]) -> (u64, f64, f64) {
    let (mut n, mut mean, mut m2) = (0u64, 0.0f64, 0.0f64);
    for &x in xs {
        n += 1;
        let d = x - mean;
        mean += d / n as f64;
        m2 += d * (x - mean);
    }
    (n, mean, m2)
}

/// Kahan's compensated sum, as `kahan_step` adds.
fn kahan(xs: &[f64]) -> f64 {
    let (mut sum, mut c) = (0.0f64, 0.0f64);
    for &x in xs {
        let y = x - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// A fold and each standard reducer answer, on every engine, what the
/// same arithmetic in the same order answers by hand, for every length
/// of the source, and a filled argument read from the scope.
#[test]
fn folds_and_reducers_answer_the_hand_computation() {
    let src = format!(
        "input cycle: u64\nextern n: u64 = 7\nextern k: f64 = 0.5\n{SAMPLE}\
         weight(i: u64, k: f64, c: u64) -> (w: f64) := {{\n    w := to_f64(i) * k + to_f64(c)\n}}\n\
         s := fold(for i in 0..{{n}}, f64_add(_, _), 0.0, map: weight(i: _, k: k, c: cycle))\n\
         sum := sum_of(for i in 0..{{n}}, map: sample)\n\
         mean := mean_of(for i in 0..{{n}}, map: sample)\n\
         var := variance_of(for i in 0..{{n}}, map: sample)\n\
         lo := min_of(for i in 0..{{n}}, map: sample)\n\
         hi := max_of(for i in 0..{{n}}, map: sample)\n\
         e := ewma_of(0.25, for i in 0..{{n}}, map: sample)\n\
         c := count_of(for i in 0..{{n}}, map: sample)\n"
    );
    for engine in engines() {
        let mut kern = kernel(&src, engine);
        for n in [2u64, 7, 100] {
            kern.set_input("n", Value::U64(n)).expect("n");
            let cycle = n + 3;
            let got = read(
                kern.as_mut(),
                cycle,
                &["s", "sum", "mean", "var", "lo", "hi", "e", "c"],
            );
            let xs: Vec<f64> = (0..n).map(sample).collect();
            let s: f64 = (0..n).fold(0.0, |acc, i| acc + (i as f64 * 0.5 + cycle as f64));
            let (count, mean, m2) = welford(&xs);
            let lo = xs.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e = xs[1..].iter().fold(xs[0], |v, x| v + 0.25 * (x - v));
            assert_eq!(
                got,
                vec![
                    Value::F64(s),
                    Value::F64(kahan(&xs)),
                    Value::F64(mean),
                    Value::F64(m2 / (count - 1) as f64),
                    Value::F64(lo),
                    Value::F64(hi),
                    Value::F64(e),
                    Value::U64(n),
                ],
                "{engine}, n = {n}"
            );
        }
    }
}

/// An accumulator may be a record, nested records included: the fold
/// answers a record whose members a name binds, `.member` reads, and
/// destructuring takes apart.
#[test]
fn an_accumulator_is_a_record() {
    let src = format!(
        "input cycle: u64\nextern n: u64 = 6\n{SAMPLE}\
         type Span := {{lo: f64, hi: f64}}\n\
         type Stats := {{span: Span, n: u64}}\n\
         span(lo: f64, hi: f64) -> (lo: f64, hi: f64) := {{\n    lo := lo\n    hi := hi\n}}\n\
         stats(span: Span, n: u64) -> (span: Span, n: u64) := {{\n    span := span\n    n := n\n}}\n\
         observe(s: Stats, x: f64) -> (s: Stats) := {{\n    \
         s := stats(span(min(s.span.lo, x), max(s.span.hi, x)), s.n + 1)\n}}\n\
         r := fold(for i in 0..{{n}}, observe, stats(span(1000.0, -1000.0), 0), map: sample)\n\
         width := r.span.hi - r.span.lo\n\
         (sp, count) := fold(for i in 0..{{n}}, observe, stats(span(1000.0, -1000.0), 0), map: sample)\n\
         low := fold(for i in 0..{{n}}, observe, stats(span(1000.0, -1000.0), 0), map: sample).span.lo\n"
    );
    for engine in engines() {
        let mut k = kernel(&src, engine);
        let xs: Vec<f64> = (0..6).map(sample).collect();
        let lo = xs.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(
            read(
                k.as_mut(),
                0,
                &[
                    "r.span.lo",
                    "r.span.hi",
                    "r.n",
                    "width",
                    "sp.lo",
                    "count",
                    "low"
                ]
            ),
            vec![
                Value::F64(lo),
                Value::F64(hi),
                Value::U64(6),
                Value::F64(hi - lo),
                Value::F64(lo),
                Value::U64(6),
                Value::F64(lo),
            ],
            "{engine}"
        );
    }
}

/// The step receives what the map answers, `None` included, and decides
/// for itself; the standard reducers skip a `None` sample, which is not
/// counted and does not move the accumulator.
#[test]
fn the_step_receives_none_and_the_reducers_skip_it() {
    let src = "input cycle: u64\nextern n: u64 = 10\n\
               even(i: u64) -> (x: f64) := {\n    x := value_if(i % 2 == 0, to_f64(i))\n}\n\
               missing(m: u64, x: f64) -> (m: u64) := {\n    m := if(has_value(x), m, m + 1)\n}\n\
               nones := fold(for i in 0..{n}, missing, 0, map: even)\n\
               count := count_of(for i in 0..{n}, map: even)\n\
               mean := mean_of(for i in 0..{n}, map: even)\n\
               var := variance_of(for i in 0..{n}, map: even)\n\
               sum := sum_of(for i in 0..{n}, map: even)\n\
               lo := min_of(for i in 0..{n}, map: even)\n\
               hi := max_of(for i in 0..{n}, map: even)\n\
               e := ewma_of(0.5, for i in 0..{n}, map: even)\n";
    let evens = [0.0, 2.0, 4.0, 6.0, 8.0];
    let (_, mean, m2) = welford(&evens);
    let e = evens[1..].iter().fold(evens[0], |v, x| v + 0.5 * (x - v));
    for engine in engines() {
        let mut k = kernel(src, engine);
        assert_eq!(
            read(
                k.as_mut(),
                0,
                &["nones", "count", "mean", "var", "sum", "lo", "hi", "e"]
            ),
            vec![
                Value::U64(5),
                Value::U64(5),
                Value::F64(mean),
                Value::F64(m2 / 4.0),
                Value::F64(20.0),
                Value::F64(0.0),
                Value::F64(8.0),
                Value::F64(e),
            ],
            "{engine}"
        );
    }
}

/// An empty source answers the starting accumulator, a value's or a
/// record's; a count and a sum of no sample are `0`, and a reduction with
/// no answer for no sample is `None`, which pure native, keeping no
/// `None`, refuses by name.
#[test]
fn an_empty_source_answers_init() {
    let src = format!(
        "input cycle: u64\nextern n: u64 = 0\n{SAMPLE}\
         s := fold(for i in 0..{{n}}, f64_add(_, _), 2.5, map: sample)\n\
         w := fold(for i in 0..{{n}}, welford_step, welford(3, 1.5, 0.25), map: sample)\n\
         count := count_of(for i in 0..{{n}}, map: sample)\n\
         sum := sum_of(for i in 0..{{n}}, map: sample)\n\
         mean := mean_of(for i in 0..{{n}}, map: sample)\n\
         lo := min_of(for i in 0..{{n}}, map: sample)\n"
    );
    for engine in engines() {
        let mut k = kernel(&src, engine);
        assert_eq!(
            read(
                k.as_mut(),
                0,
                &["s", "w.n", "w.mean", "w.m2", "count", "sum"]
            ),
            vec![
                Value::F64(2.5),
                Value::U64(3),
                Value::F64(1.5),
                Value::F64(0.25),
                Value::U64(0),
                Value::F64(0.0),
            ],
            "{engine}"
        );
        for name in ["mean", "lo"] {
            if matches!(engine, Engine::PureNative(_)) {
                let pulled =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull(name)));
                assert!(pulled.is_err(), "{engine}: `{name}` has no value to serve");
            } else {
                assert_eq!(k.pull(name), Value::None, "{engine}: `{name}`");
            }
        }
    }
}

/// The tuple's elements fill the open parameters by name when every
/// element's name is an open parameter's, an alias counting, and by
/// position otherwise; the step's open parameters after the accumulator
/// take them when there is no map.
#[test]
fn elements_fill_open_parameters_by_name_or_by_position() {
    let src = "input cycle: u64\nextern top: u64 = 3\n\
               mix(a: u64, b: u64) -> (y: f64) := {\n    y := to_f64(a * 100 + b)\n}\n\
               add_mix(acc: f64, b: u64, a: u64) -> (acc: f64) := {\n    acc := acc + to_f64(a * 100 + b)\n}\n\
               named := fold(for a in 0..{top}, b in 10..12, f64_add(_, _), 0.0, map: mix(b: _, a: _))\n\
               aliased := fold(for a in 0..{top}, b in 10..12, f64_add(_, _), 0.0, map: mix(a: _ as b, b: _ as a))\n\
               positional := fold(for a in 0..{top}, b in 10..12, f64_add(_, _), 0.0, map: mix(b: _ as x, a: _ as y))\n\
               stepped := fold(for a in 0..{top}, b in 10..12, add_mix, 0.0)\n";
    // By name: `a` and `b` are themselves; aliased: `a` is the parameter
    // `b` and `b` the parameter `a`; by position, the holes in written
    // order: the first, `b`, takes `a`, and the second, `a`, takes `b`.
    let by = |f: &dyn Fn(u64, u64) -> u64| -> f64 {
        let mut s = 0.0;
        for a in 0..3u64 {
            for b in 10..12u64 {
                s += f(a, b) as f64;
            }
        }
        s
    };
    let named = by(&|a, b| a * 100 + b);
    let swapped = by(&|a, b| b * 100 + a);
    for engine in engines() {
        let mut k = kernel(src, engine);
        assert_eq!(
            read(
                k.as_mut(),
                0,
                &["named", "aliased", "positional", "stepped"]
            ),
            vec![
                Value::F64(named),
                Value::F64(swapped),
                Value::F64(swapped),
                Value::F64(named),
            ],
            "{engine}"
        );
    }
}

/// A fold inside a module calls the module's function parameter as its
/// map, and a reducer passes its own on, as the standard library's do;
/// a tile's projection body inside a module calls one too, where it was
/// refused as an unknown function.
#[test]
fn a_fold_inside_a_module_calls_a_function_parameter() {
    let src = "input cycle: u64\n\
               total(f: fn(u64) -> f64, n: u64) -> (t: f64) := {\n    \
               t := fold(for i in 0..{n}, f64_add(_, _), 0.0, map: f)\n}\n\
               average(f: fn(...) -> f64, n: u64) -> (m: f64) := {\n    \
               m := mean_of(for i in 0..{n}, map: f)\n}\n\
               sq(i: u64) -> (y: f64) := {\n    y := to_f64(i * i)\n}\n\
               scaled(i: u64, k: f64) -> (y: f64) := {\n    y := to_f64(i) * k\n}\n\
               render(f: fn(u64) -> u64, x: u64) -> (t: str) := {\n    \
               tile t := \"@for k in 0..3 sep \\\",\\\" {${f(k + x)}}\"\n}\n\
               twice(x: u64) -> (y: u64) := {\n    y := x * 2\n}\n\
               t := total(sq, cycle)\n\
               m := average(scaled(i: _, k: 0.5), cycle + 1)\n\
               out := render(twice, cycle)\n";
    for engine in engines() {
        let mut k = kernel(src, engine);
        for cycle in [0u64, 1, 4] {
            let squares: f64 = (0..cycle).map(|i| (i * i) as f64).sum();
            let (_, mean, _) = welford(&(0..=cycle).map(|i| i as f64 * 0.5).collect::<Vec<_>>());
            let tile: Vec<String> = (0..3).map(|k| ((k + cycle) * 2).to_string()).collect();
            assert_eq!(
                read(k.as_mut(), cycle, &["t", "m", "out"]),
                vec![
                    Value::F64(squares),
                    Value::F64(mean),
                    Value::Str(tile.join(",").into()),
                ],
                "{engine}, cycle {cycle}"
            );
        }
    }
}

/// A state constant in a fold's body that the tuple fixes takes each
/// tuple's value, and one fixed by the enclosing scope takes its one
/// value for every tuple: `size: i + 1` reads the element, so the body
/// is initialized per tuple, and `size: m` reads a value the scope
/// fixes, so it is initialized once per evaluation. Each answers what
/// the calls with the values as literals answer.
#[test]
fn a_body_constant_the_tuple_fixes_takes_each_tuples_value() {
    let src = "input cycle: u64\nextern n: u64 = 6\nconst m := n\n\
               perm(i: u64) -> (p: u64) := {\n    p := shuffle(i, size: i + 1)\n}\n\
               s := fold(for i in 0..{m}, u64_add(_, _), 0, map: perm)\n\
               t := fold(for i in 0..{m}, u64_add(_, _), 0, map: shuffle(_, size: m))\n";
    let literal = |i: u64, size: u64, engine: Engine| -> u64 {
        let src = format!("input cycle: u64\nv := shuffle({i}, size: {size})\n");
        match read(kernel(&src, engine).as_mut(), 0, &["v"])[0] {
            Value::U64(v) => v,
            ref other => panic!("{engine}: shuffle answered {other:?}"),
        }
    };
    for engine in engines() {
        let per_tuple: u64 = (0..6).map(|i| literal(i, i + 1, engine)).sum();
        let mut k = kernel(src, engine);
        for cycle in [0u64, 1] {
            assert_eq!(
                read(k.as_mut(), cycle, &["s", "t"]),
                // `t` sums a permutation of [0, 6).
                vec![Value::U64(per_tuple), Value::U64(15)],
                "{engine}, cycle {cycle}"
            );
        }
    }
}

/// A fold over a producer's name folds its tuples, a comprehension of
/// several clauses folds their product in its order, and a map that
/// answers a record hands the step a record.
#[test]
fn a_fold_over_a_producer_and_a_product() {
    let src = "input cycle: u64\n\
               grid := for x in 1..4, y in [2, 3]\n\
               pair(x: u64, y: u64) -> (x: u64, y: u64) := {\n    x := x\n    y := y\n}\n\
               area(acc: u64, p: {x: u64, y: u64}) -> (acc: u64) := {\n    acc := acc + p.x * p.y\n}\n\
               order(acc: u64, x: u64, y: u64) -> (acc: u64) := {\n    acc := acc * 10 + x * y\n}\n\
               total := fold(grid, area, 0, map: pair)\n\
               digits := fold(grid, order, cycle)\n";
    for engine in engines() {
        let mut k = kernel(src, engine);
        for cycle in [0u64, 2] {
            let mut digits = cycle;
            for x in 1..4u64 {
                for y in [2u64, 3] {
                    digits = digits * 10 + x * y;
                }
            }
            assert_eq!(
                read(k.as_mut(), cycle, &["total", "digits"]),
                vec![Value::U64(30), Value::U64(digits)],
                "{engine}, cycle {cycle}"
            );
        }
    }
}

/// The list reductions over every carrier, on every engine: a sum, a
/// mean and a sample variance, the mean and the variance by the
/// arithmetic `mean_of` and `variance_of` fold with.
#[test]
fn list_reductions_over_every_carrier() {
    let lists = [
        ("vec_i8", "[1, 2, 3, 4]"),
        ("vec_i16", "[1, 2, 3, 4]"),
        ("vec_i32", "[1, 2, 3, 4]"),
        ("vec_i64", "[1, 2, 3, 4]"),
        ("vec_f16", "[1.0, 2.0, 3.0, 4.0]"),
        ("vec_f32", "[1.0, 2.0, 3.0, 4.0]"),
        ("vec_f64", "[1.0, 2.0, 3.0, 4.0]"),
    ];
    let (_, mean, m2) = welford(&[1.0, 2.0, 3.0, 4.0]);
    for (ty, list) in lists {
        let int = !ty.contains('f');
        let src = format!(
            "input cycle: u64\nextern v: {ty} = \"{list}\"\nextern e: {ty} = \"[]\"\n\
             s := vec_sum(v)\nm := vec_mean(v)\nvar := vec_variance(v)\nzero := vec_sum(e)\n\
             none := vec_mean(e)\nfew := vec_variance(e)\n"
        );
        for engine in engines() {
            let mut k = kernel(&src, engine);
            let sum = if int {
                Value::I64(10)
            } else {
                Value::F64(10.0)
            };
            let zero = if int { Value::I64(0) } else { Value::F64(0.0) };
            assert_eq!(
                read(k.as_mut(), 0, &["s", "m", "var", "zero"]),
                vec![sum, Value::F64(mean), Value::F64(m2 / 3.0), zero],
                "{ty} on {engine}"
            );
            if !matches!(engine, Engine::PureNative(_)) {
                assert_eq!(k.pull("none"), Value::None, "{ty} on {engine}");
                assert_eq!(k.pull("few"), Value::None, "{ty} on {engine}");
            }
        }
    }
    // An integer sum outside `i64` has no `i64`.
    let src =
        "input cycle: u64\nextern v: vec_i64 = \"[9223372036854775807, 1]\"\ns := vec_sum(v)\n";
    let mut k = kernel(src, Engine::Interpreter(JitMode::Off));
    assert_eq!(k.pull("s"), Value::None);
}

/// Every refusal of a fold, with its exact text.
#[test]
fn every_refusal_by_its_text() {
    let cases: &[(&str, &str)] = &[
        (
            "s := fold(3, f64_add(_, _), 0.0)",
            "line 2, col 6: `fold`: its source `3` is no comprehension; write a `for` expression (`for i in 0..{n}`) or the name of a producer (comprehension_forms.md §9.5.5)",
        ),
        (
            "s := fold(for x in 0.0..1.0, f64_add(_, _), 0.0)",
            "line 2, col 6: `fold`: its source `for x in 0.0..1.0` ranges over a continuous source, which has no finite tuple set; add `order <strategy>/<count>` (halton, sobol, lhs, or shuffle) to sample that many points (comprehension_forms.md §9.5.5)",
        ),
        (
            "s := fold(for i in 0..3, 1.0, 0.0)",
            "line 2, col 6: `fold`: its step `1.0` is a value, not a function; pass a module or a library node by name, or a partial application with a hole `_` for each open parameter (comprehension_forms.md §9.5.5)",
        ),
        (
            "s := fold(for i in 0..3, nope, 0.0)",
            "line 2, col 6: `fold`: its step `nope` is neither a module nor a library node; the step is a function: a module or a library node by name, or a partial application with a hole `_` for each open parameter (comprehension_forms.md §9.5.5)",
        ),
        (
            "s := fold(for i in 0..3, f64_add(_, _), 0.0, map: f64_add(_, _))",
            "line 2, col 6: `fold`: its map `f64_add(_, _)` has 2 open parameters, and the source's tuples have 1 element (`i`); the map takes the tuple's elements, one per open parameter (comprehension_forms.md §9.5.5)",
        ),
        (
            "s := fold(for a in 0..2, b in 0..2, u64_add(_, _), 0)",
            "line 2, col 6: `fold`: its step `u64_add(_, _)` has 2 open parameters, and it takes the accumulator and the tuple's 2 elements (`a`, `b`), one per open parameter in the order the holes are written (comprehension_forms.md §9.5.5)",
        ),
        (
            "s := fold(for i in 0..3, u64_add(_, _), 1.5)",
            "line 2, col 6: `fold`: its starting accumulator `1.5` is a f64, and its step `u64_add(_, _)` answers a u64; the start is a value of the type the step answers (comprehension_forms.md §9.5.5)",
        ),
        (
            "p := stability(xs, 0.1, 2)\nkeep(acc: f64, x: u64, w: {level: f64, stable: bool}) -> (acc: f64) := {\n    acc := acc + w.level\n}\ns := fold(for i in 0..3, keep(acc: _, x: _, w: p), 0.0)",
            "line 7, col 6: `fold`: the argument `p` of `keep` is a record {level: f64, stable: bool}, and a fold's functions take a record of this scope member by member; pass each member it reads (comprehension_forms.md §9.5.5)",
        ),
        (
            "m := mean_of(3, map: to_f64(_))",
            "line 2, col 14: module `mean_of`: its parameter `source` is the comprehension type `for`, and `3` is no comprehension; pass a `for` expression or the name of a producer (module_system.md §8)",
        ),
        (
            "bad(source: for) -> (s: for) := {\n    s := source\n}\nx := bad(for i in 0..3)",
            "module 'bad' (line 2): output `s` is the comprehension type `for`; a module answers values, and a comprehension is never returned (module_system.md §8)",
        ),
    ];
    for (body, want) in cases {
        let src = format!("input cycle: u64\n{body}\n");
        let src = src.replace("stability(xs", "stability(xs_wire");
        let src = if src.contains("xs_wire") {
            format!("extern xs_wire: vec_f64 = \"[1.0, 1.1]\"\n{src}")
        } else {
            src
        };
        assert_eq!(refusal(&src), *want, "{src}");
    }
}

/// The refusal of `src` on every engine, which all refuse it alike.
fn refused_on_every_engine(src: &str) -> String {
    let want = refusal(src);
    for engine in engines() {
        match compile(src, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: built\n{src}"),
            Err(e) => assert_eq!(e.to_string(), want, "{engine}"),
        }
    }
    want
}

/// A refusal raised in the body of a reducer of the embedded library
/// names the program's call of it, and says that the position after it
/// is a line of the library's file (module_system.md §5): it read
/// `line 170, col 10: …`, a line of `reducers.polydat` read as one of the
/// program's.
#[test]
fn a_refusal_in_a_library_reducer_names_the_programs_call() {
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64\nm := mean_of(for i in 0..4, map: f)\n\
             f(i: u64, j: u64) -> (o: f64) := { o := to_f64(i) }\n"
        ),
        "in `mean_of` called at line 2, col 6: reducers.polydat line 170, col 10: `fold`: its \
         map `f` has 2 open parameters, and the source's tuples have 1 element (`i`); the map \
         takes the tuple's elements, one per open parameter (comprehension_forms.md §9.5.5)"
    );
    // The map the program passes takes a string, which the tuple's
    // `u64` does not reach: refused naming `mean_of`'s parameter and the
    // function passed, not in the words of the body's compile.
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64\nm := mean_of(for i in 0..4, map: f)\n\
             f(i: str) -> (o: f64) := { o := 1.0 }\n"
        ),
        "in `mean_of` called at line 2, col 6: reducers.polydat line 170, col 10: `fold`: its \
         map: `map` is the function parameter fn(...) -> f64 of `mean_of`, passed `f`, and its \
         parameter `i` takes the element `i`, a u64, which does not reach str \
         (comprehension_forms.md §9.5.5)"
    );
}

/// What a fold passes its map and its step is checked against the
/// parameter types the program declares, where it substitutes them
/// (module_system.md §8): a module's, and a function parameter's
/// declared type, which the refusal names. It was refused as the body's
/// compile, in the callee's words.
#[test]
fn a_fold_checks_what_it_passes_against_the_declared_types() {
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64\ng(x: str) -> (y: f64) := { y := 1.0 }\n\
             s := fold(for i in 0..3, f64_add(_, _), 0.0, map: g)\n"
        ),
        "line 3, col 6: `fold`: its map `g`: its parameter `x` takes the element `i`, a u64, \
         which does not reach str (comprehension_forms.md §9.5.5)"
    );
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64\n\
             total(f: fn(str) -> f64, n: u64) -> (s: f64) := {\n    \
             s := fold(for i in 0..{n}, f64_add(_, _), 0.0, map: f)\n}\n\
             g(x: str) -> (y: f64) := { y := 1.0 }\no := total(g, 4)\n"
        ),
        "line 3, col 10: `fold`: its map: `f` is the function parameter fn(str) -> f64 of \
         `total`, passed `g`, and its parameter `x` takes the element `i`, a u64, which does not \
         reach str (comprehension_forms.md §9.5.5)"
    );
    assert_eq!(
        refused_on_every_engine(
            "input cycle: u64\n\
             total(f: fn(u64, str) -> u64, n: u64) -> (s: u64) := {\n    \
             s := fold(for i in 0..{n}, f, 0)\n}\n\
             h(acc: u64, x: str) -> (acc: u64) := { acc := acc + 1 }\no := total(h, 4)\n"
        ),
        "line 3, col 10: `fold`: its step: `f` is the function parameter fn(u64, str) -> u64 of \
         `total`, passed `h`, and its parameter `x` takes the element `i`, a u64, which does not \
         reach str (comprehension_forms.md §9.5.5)"
    );
    // A function parameter whose declared type the tuple reaches folds
    // as it did, on every engine.
    let src = "input cycle: u64\n\
               total(f: fn(f64) -> f64, n: u64) -> (s: f64) := {\n    \
               s := fold(for i in 0..{n}, f64_add(_, _), 0.0, map: f)\n}\n\
               o := total(f64_neg, 4)\n";
    for engine in engines() {
        let mut k = kernel(src, engine);
        assert_eq!(read(k.as_mut(), 0, &["o"]), [Value::F64(-6.0)], "{engine}");
    }
}

/// A fold holds the accumulator and the body's kernel, never the source:
/// over ten million positions, on the most native engine the build has,
/// its thread holds at most a few hundred kilobytes more at its peak
/// than before it (the positions alone would be 400 MB as a list), and
/// it allocates as often as a fold over ten positions does. Every engine
/// shows the same over two hundred thousand positions, a list of which
/// would be 8 MB.
#[test]
fn a_fold_over_ten_million_positions_holds_nothing_per_position() {
    let src =
        "input cycle: u64\nextern n: u64 = 10\ns := fold(for i in 0..{n}, u64_add(_, _), 0)\n";
    let runs = std::iter::once((Engine::default(), 10_000_000u64))
        .chain(engines().into_iter().map(|e| (e, 200_000)));
    for (engine, n) in runs {
        let mut k = kernel(src, engine);
        // Warm: the body's program and kernel are built on the first
        // fold.
        k.set_input("n", Value::U64(10)).expect("n");
        assert_eq!(read(k.as_mut(), 0, &["s"]), vec![Value::U64(45)]);
        let measure = |k: &mut dyn Kernel, n: u64, cycle: u64| -> (u64, i64, Value) {
            k.set_input("n", Value::U64(n)).expect("n");
            let allocations = ALLOCATIONS.with(Cell::get);
            let live = LIVE.with(Cell::get);
            PEAK.with(|p| p.set(live));
            let v = read(k, cycle, &["s"]).remove(0);
            (
                ALLOCATIONS.with(Cell::get) - allocations,
                PEAK.with(Cell::get) - live,
                v,
            )
        };
        let (small, _, v) = measure(k.as_mut(), 10, 1);
        assert_eq!(v, Value::U64(45), "{engine}");
        let (large, peak, v) = measure(k.as_mut(), n, 2);
        assert_eq!(v, Value::U64(n * (n - 1) / 2), "{engine}");
        assert!(
            peak < 256 * 1024,
            "{engine}: the fold over {n} positions held {peak} bytes more at its peak"
        );
        assert!(
            large <= small + 16,
            "{engine}: {n} positions allocated {large} times, ten {small}"
        );
    }
}

/// A fold whose elements and accumulator members are each one 64-bit
/// carrier runs its body as rounds over the body's slots on the compiled
/// engines, one round per tuple (comprehension_forms.md §9.5.5): an
/// integer range is written as each value plus the step, any other
/// source tuple by tuple. Every engine answers what the hand
/// computation does, in the same operations and order, bit for bit: a
/// range up, a signed range down, a list, a product of two clauses, a
/// record accumulator, and a filled argument read once per evaluation,
/// for several lengths and cycles.
#[test]
fn a_fold_run_as_rounds_answers_the_hand_computation_on_every_engine() {
    let src = format!(
        "input cycle: u64\nextern n: u64 = 4\nextern k: f64 = 0.5\n{SAMPLE}\
         blend(acc: u64, a: u64, b: u64) -> (acc: u64) := {{\n    acc := acc * 7 + a * b\n}}\n\
         squares(acc: i64, i: i64) -> (acc: i64) := {{\n    acc := acc + i * i\n}}\n\
         up := fold(for i in 0..{{n}}, f64_add(_, _), to_f64(cycle), map: to_f64(_))\n\
         down := fold(for i in 9..-6 step -2, squares, to_i64(cycle))\n\
         listed := fold(for x in [0.5, 1.25, -3.0, 7.75], f64_mul(_, _), to_f64(cycle) + 1.0)\n\
         grid := fold(for a in 0..3, b in 0..{{n}}, blend, cycle)\n\
         w := fold(for i in 0..{{n}}, welford_step, welford_init(), map: sample)\n\
         scale(i: u64, k: f64) -> (y: f64) := {{\n    y := to_f64(i) * k\n}}\n\
         scaled := fold(for i in 0..{{n}}, f64_add(_, _), 0.0, map: scale(i: _, k: k))\n"
    );
    for engine in engines() {
        let mut kern = kernel(&src, engine);
        for (n, cycle) in [(1u64, 3u64), (4, 0), (37, 5), (1000, 2)] {
            kern.set_input("n", Value::U64(n)).expect("n");
            let got = read(
                kern.as_mut(),
                cycle,
                &[
                    "up", "down", "listed", "grid", "w.n", "w.mean", "w.m2", "scaled",
                ],
            );
            let up = (0..n).fold(cycle as f64, |acc, i| acc + i as f64);
            let down = (-5..=9)
                .rev()
                .step_by(2)
                .fold(cycle as i64, |acc, i: i64| acc + i * i);
            let listed = [0.5, 1.25, -3.0, 7.75]
                .iter()
                .fold(cycle as f64 + 1.0, |acc, x| acc * x);
            let mut grid = cycle;
            for a in 0..3u64 {
                for b in 0..n {
                    grid = grid.wrapping_mul(7).wrapping_add(a * b);
                }
            }
            let xs: Vec<f64> = (0..n).map(sample).collect();
            let (count, mean, m2) = welford(&xs);
            let scaled = (0..n).fold(0.0, |acc, i| acc + i as f64 * 0.5);
            assert_eq!(
                got,
                vec![
                    Value::F64(up),
                    Value::I64(down),
                    Value::F64(listed),
                    Value::U64(grid),
                    Value::U64(count),
                    Value::F64(mean),
                    Value::F64(m2),
                    Value::F64(scaled),
                ],
                "{engine}, n = {n}, cycle = {cycle}"
            );
        }
    }
}

/// A round whose map answers `None` partway through a fold leaves the
/// rest of the fold to the typed evaluation, which every fold runs, so
/// the step receives the `None` as it does there: a division by zero at
/// the fourth tuple of five, which `count_of` and `sum_of` skip, and
/// which `f64_add` as the step takes into the accumulator, so that fold
/// answers `None`. Native code carries no `None` in a round, so on the
/// native engines the round that met it is folded again on the body's
/// native program, which does; on the closure tier the round keeps it
/// in the kernel's mask, and the accumulator is read through the typed
/// surface. Every engine answers alike, but pure native, which keeps no
/// `None` and refuses the fold's, naming it.
#[test]
fn a_none_partway_through_rounds_reaches_the_step() {
    let src = "input cycle: u64\nextern n: u64 = 5\n\
               inv(i: u64) -> (x: f64) := {\n    x := 1.0 / to_f64(3 - i)\n}\n\
               c := count_of(for i in 0..{n}, map: inv)\n\
               s := sum_of(for i in 0..{n}, map: inv)\n\
               z := fold(for i in 0..{n}, f64_add(_, _), 0.0, map: inv)\n";
    let xs: Vec<f64> = [0u64, 1, 2, 4]
        .iter()
        .map(|&i| 1.0 / (3u64.wrapping_sub(i)) as f64)
        .collect();
    for engine in engines() {
        let mut k = kernel(src, engine);
        assert_eq!(
            read(k.as_mut(), 0, &["c", "s"]),
            vec![Value::U64(4), Value::F64(kahan(&xs))],
            "{engine}"
        );
        if matches!(engine, Engine::PureNative(_)) {
            let pulled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("z")));
            let message = pulled
                .expect_err("pure native keeps no `None`")
                .downcast::<String>()
                .map(|s| *s)
                .unwrap_or_default();
            assert!(message.contains("fold"), "{engine}: {message}");
        } else {
            assert_eq!(k.pull("z"), Value::None, "{engine}");
        }
    }
}

/// A body node that fails partway through a fold's rounds is reported
/// as every evaluation reports one (engines.md §3.4), naming the node
/// and the inputs it failed on, on every engine.
#[test]
fn a_failure_in_a_round_names_its_node() {
    let src = "input cycle: u64\nextern n: u64 = 6\n\
               checked(i: u64) -> (x: f64) := {\n    x := to_f64(assert_in_range(i, 0, 3))\n}\n\
               s := fold(for i in 0..{n}, f64_add(_, _), 0.0, map: checked)\n";
    for engine in engines() {
        let mut k = kernel(src, engine);
        k.set_input("n", Value::U64(4)).expect("n");
        assert_eq!(
            read(k.as_mut(), 0, &["s"]),
            vec![Value::F64(6.0)],
            "{engine}"
        );
        k.set_input("n", Value::U64(6)).expect("n");
        k.put_coordinates(&[1]);
        let pulled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("s")));
        let message = pulled
            .expect_err("the fifth tuple fails")
            .downcast::<String>()
            .map(|s| *s)
            .unwrap_or_default();
        assert!(
            message.contains("assert_in_range: value 4 outside [0, 3]")
                && message.contains("in `assert_in_range(…)` at line 4, col 17")
                && message.contains("[0]=u64 4"),
            "{engine}: {message}"
        );
    }
}

/// An accumulator of a string, a list, a record with a string member, or
/// a record with a 128-bit member has a compiled form
/// (comprehension_forms.md §9.5.5, "Accumulators of any type"), so its
/// fold runs on every engine, pure native included, which refused it.
#[test]
fn an_accumulator_of_a_string_or_a_list_runs_on_every_engine() {
    let src = "input cycle: u64\nextern n: u64 = 4\nextern zero: vec_f64 = \"[0.0, 0.0]\"\n\
               type Tally := {text: str, n: u64}\n\
               tally(text: str, n: u64) -> (text: str, n: u64) := {\n    text := text\n    n := n\n}\n\
               join(acc: str, i: u64) -> (acc: str) := {\n    acc := \"{acc}{i}\"\n}\n\
               grow(t: Tally, i: u64) -> (t: Tally) := {\n    t := tally(\"{t.text}-{i}\", t.n + i)\n}\n\
               pair(i: u64) -> (v: vec_f64) := {\n    v := str_to_vec_f64(\"[{i}.0, 0.5]\")\n}\n\
               type Wide := {w: u128, n: u64}\n\
               wide(w: u128, n: u64) -> (w: u128, n: u64) := {\n    w := w\n    n := n\n}\n\
               count(a: Wide, i: u64) -> (a: Wide) := {\n    a := wide(a.w, a.n + i)\n}\n\
               start := cycle as u128\n\
               r := fold(for i in 0..{n}, count, wide(start, 1))\n\
               s := fold(for i in 0..{n}, join, \"x{cycle}\")\n\
               v := fold(for i in 0..{n}, vec_add_f64(_, _), zero, map: pair)\n\
               t := fold(for i in 0..{n}, grow, tally(\"t\", cycle))\n\
               out := \"{s} {t.text} {t.n}\"\n";
    for engine in engines() {
        let mut k = kernel(src, engine);
        for (n, cycle) in [(4u64, 0u64), (2, 7), (0, 1)] {
            k.set_input("n", Value::U64(n)).expect("n");
            let digits: String = (0..n).map(|i| i.to_string()).collect();
            let dashed: String = (0..n).map(|i| format!("-{i}")).collect();
            let sum: u64 = (0..n).sum();
            let got = read(k.as_mut(), cycle, &["s", "out", "t.n"]);
            assert_eq!(
                got,
                vec![
                    Value::Str(format!("x{cycle}{digits}").into()),
                    Value::Str(format!("x{cycle}{digits} t{dashed} {}", cycle + sum).into()),
                    Value::U64(cycle + sum),
                ],
                "{engine}, n = {n}"
            );
            assert_eq!(
                k.pull("v"),
                Value::VecF64(polydat::ast::SliceArc::from_vec(vec![
                    sum as f64,
                    0.5 * n as f64
                ])),
                "{engine}, n = {n}"
            );
            assert_eq!(
                vec![k.pull("r.w"), k.pull("r.n")],
                vec![
                    Value::U128(polydat::ast::Bits128([cycle, 0])),
                    Value::U64(1 + sum)
                ],
                "{engine}, n = {n}"
            );
        }
    }
}

/// A fold whose body does not compile is refused for the body's reason,
/// in the program's names: before the fix the refusal ended with the
/// body program the compiler writes for the fold, its `__fold_…` wires
/// and all.
#[test]
fn a_body_that_does_not_compile_is_refused_in_the_programs_names() {
    let src = "input cycle: u64\n\
               sample(i: u64) -> (x: f64) := {\n    x := to_sf64(i) / 7.0\n}\n\
               s := fold(for i in 0..3, f64_add(_, _), 0.0, map: sample)\n";
    let got = refusal(src);
    assert!(
        got.starts_with(
            "line 5, col 6: `fold`: its body does not compile: unknown function: 'to_sf64'"
        ),
        "{got}"
    );
    assert!(!got.contains("__"), "{got}");
}

/// The rounds function carries the values a round computes between its
/// steps in registers, and keeps in the buffer only what the round's
/// caller reads and what a helper may read (comprehension_forms.md
/// §9.5.5, "Rounds"). A body that calls helpers between its steps (a
/// hash and a sine), reads a value computed before a call after it,
/// and passes an accumulator member through unchanged answers on every
/// engine, bit for bit, what the interpreter's typed fold answers; so
/// does a body that does not read its element.
#[test]
fn a_round_that_calls_helpers_between_its_steps_answers_the_typed_fold() {
    let src = "input cycle: u64\nextern n: u64 = 4\n\
               type Mix := {h: u64, s: f64, n: u64}\n\
               mix(h: u64, s: f64, n: u64) -> (h: u64, s: f64, n: u64) := {\n    \
               h := h\n    s := s\n    n := n\n}\n\
               stir(m: Mix, i: u64) -> (m: Mix) := {\n    \
               a := m.h + i\n    b := hash(a)\n    c := a * 3 + b % 7\n    \
               t := sin(to_f64(i))\n    m := mix(c, m.s + t * to_f64(a % 5), m.n)\n}\n\
               tick(acc: u64, i: u64) -> (acc: u64) := {\n    acc := acc + 2\n}\n\
               w := fold(for i in 0..{n}, stir, mix(cycle, 0.5, cycle * 2))\n\
               ticks := fold(for i in 0..{n}, tick, cycle)\n";
    let names = ["w.h", "w.s", "w.n", "ticks"];
    let cases = [(1u64, 3u64), (4, 0), (37, 5), (1000, 2)];
    let mut typed = kernel(src, Engine::Interpreter(JitMode::Off));
    let want: Vec<Vec<Value>> = cases
        .iter()
        .map(|&(n, cycle)| {
            typed.set_input("n", Value::U64(n)).expect("n");
            read(typed.as_mut(), cycle, &names)
        })
        .collect();
    for engine in engines() {
        let mut k = kernel(src, engine);
        for (&(n, cycle), want) in cases.iter().zip(&want) {
            k.set_input("n", Value::U64(n)).expect("n");
            assert_eq!(
                &read(k.as_mut(), cycle, &names),
                want,
                "{engine}, n = {n}, cycle = {cycle}"
            );
        }
    }
}

/// `printf`'s compiled form reads a string, a number and a `bool`
/// from its slots and renders into its own string entry, and any other
/// argument as the node's body reads it, so a string accumulator built
/// by `printf` is the same text on every engine as the hand
/// computation: each specifier (a zero fill, hex, a precision, a width
/// on a string) and each bare form (a `bool`, an `i64`, an `f64`).
#[test]
fn a_string_accumulator_built_by_printf_is_the_same_text_on_every_engine() {
    let src = "input cycle: u64\nextern n: u64 = 4\n\
               line(acc: str, i: u64) -> (acc: str) := {\n    \
               acc := printf(\"{}|{:03}{:x}.{}~{:.2}{:5}\", acc, i, i * 7, i % 2 == 0, \
               to_f64(i) / 3.0, \"ab\")\n}\n\
               wide(acc: str, i: u64) -> (acc: str) := {\n    \
               acc := printf(\"{}:{}:{}\", acc, to_i64(i) - 3, to_f64(i) * 0.5)\n}\n\
               s := fold(for i in 0..{n}, line, \"x{cycle}\")\n\
               t := fold(for i in 0..{n}, wide, \"y\")\n";
    for engine in engines() {
        let mut k = kernel(src, engine);
        for (n, cycle) in [(0u64, 1u64), (1, 3), (5, 0), (40, 2)] {
            k.set_input("n", Value::U64(n)).expect("n");
            let s = (0..n).fold(format!("x{cycle}"), |acc, i| {
                format!(
                    "{acc}|{i:03}{:x}.{}~{:.2}{:>5}",
                    i * 7,
                    i % 2 == 0,
                    i as f64 / 3.0,
                    "ab"
                )
            });
            let t = (0..n).fold("y".to_string(), |acc, i| {
                format!("{acc}:{}:{:?}", i as i64 - 3, i as f64 * 0.5)
            });
            assert_eq!(
                read(k.as_mut(), cycle, &["s", "t"]),
                vec![Value::Str(s.into()), Value::Str(t.into())],
                "{engine}, n = {n}, cycle = {cycle}"
            );
        }
    }
}

/// A range's rounds run in one loop of native code on native and pure
/// native, carrying each accumulator member the body reads from the
/// step that answers it to the step that reads it in the next round
/// (comprehension_forms.md §9.5.5, "Rounds"). The loop answers on every
/// engine, bit for bit, what the interpreter's typed fold answers: a
/// record accumulator with a member the body does not read and one it
/// passes on unchanged, a range down by a step, a body that does not
/// read its element, and a map that answers `None` partway, where the
/// round that met it left the loop with the accumulator as that round
/// read it, which the step's `default_or` then takes.
#[test]
fn a_range_folded_in_one_loop_answers_the_typed_fold() {
    let src = "input cycle: u64\nextern n: u64 = 4\n\
               type T := {a: u64, b: f64, c: u64, d: i64}\n\
               t4(a: u64, b: f64, c: u64, d: i64) -> (a: u64, b: f64, c: u64, d: i64) := {\n    \
               a := a\n    b := b\n    c := c\n    d := d\n}\n\
               inv(i: u64) -> (x: f64) := {\n    x := 1.0 / to_f64(9 - i % 10)\n}\n\
               step(t: T, x: f64) -> (t: T) := {\n    \
               v := default_or(x, -1.0)\n    t := t4(t.a + 1, t.b * 0.5 + v, 7, t.d)\n}\n\
               down(acc: i64, i: i64) -> (acc: i64) := {\n    acc := acc * 3 - i\n}\n\
               tick(acc: f64, i: u64) -> (acc: f64) := {\n    acc := acc * 1.5 + 1.0\n}\n\
               w := fold(for i in 0..{n}, step, t4(cycle, 0.25, 3, -2), map: inv)\n\
               falling := fold(for i in 40..-40 step -3, down, to_i64(cycle))\n\
               ticks := fold(for i in 0..{n}, tick, to_f64(cycle))\n";
    let names = ["w.a", "w.b", "w.c", "w.d", "falling", "ticks"];
    let cases = [(1u64, 3u64), (9, 0), (10, 4), (37, 5), (1000, 2)];
    let mut typed = kernel(src, Engine::Interpreter(JitMode::Off));
    let want: Vec<Vec<Value>> = cases
        .iter()
        .map(|&(n, cycle)| {
            typed.set_input("n", Value::U64(n)).expect("n");
            read(typed.as_mut(), cycle, &names)
        })
        .collect();
    assert_eq!(want[0][2], Value::U64(7));
    assert_eq!(want[2][0], Value::U64(14));
    for engine in engines() {
        let mut k = kernel(src, engine);
        for (&(n, cycle), want) in cases.iter().zip(&want) {
            k.set_input("n", Value::U64(n)).expect("n");
            assert_eq!(
                &read(k.as_mut(), cycle, &names),
                want,
                "{engine}, n = {n}, cycle = {cycle}"
            );
        }
    }
}

/// A string accumulator rides between a fold's rounds in the body's
/// slots, as the pair of a string the fold holds and copies each
/// round's string into (comprehension_forms.md §9.5.5, "Accumulators of
/// any type"), so a compiled engine makes no `Value` and allocates
/// nothing per tuple: a fold over twice the tuples allocates as often
/// as one over half, the strings having grown in place. The text is
/// the hand computation's, for a string alone, a string in a record,
/// a list's tuples, and a step that answers the string it read on some
/// tuples (whose
/// `if` over two strings copies each into a string of its own, an
/// allocation of the node's, so it is not counted).
#[test]
fn a_string_accumulator_allocates_nothing_per_tuple() {
    let src = "input cycle: u64\nextern n: u64 = 4\n\
               type Tally := {text: str, n: u64}\n\
               tally(text: str, n: u64) -> (text: str, n: u64) := {\n    text := text\n    n := n\n}\n\
               join(acc: str, i: u64) -> (acc: str) := {\n    acc := \"{acc}{i % 10}\"\n}\n\
               grow(t: Tally, i: u64) -> (t: Tally) := {\n    t := tally(\"{t.text}-\", t.n + i)\n}\n\
               s := fold(for i in 0..{n}, join, \"x{cycle}\")\n\
               t := fold(for i in 0..{n}, grow, tally(\"t\", cycle))\n";
    let names = ["s", "t.text", "t.n"];
    let want = |n: u64, cycle: u64| -> Vec<Value> {
        let digits: String = (0..n).map(|i| (i % 10).to_string()).collect();
        vec![
            Value::Str(format!("x{cycle}{digits}").into()),
            Value::Str(format!("t{}", "-".repeat(n as usize)).into()),
            Value::U64(cycle + (0..n).sum::<u64>()),
        ]
    };
    let kept = "input cycle: u64\nextern n: u64 = 4\n\
                keep(acc: str, i: u64) -> (acc: str) := {\n    acc := if(i % 3 == 0, acc, \"{acc}.\")\n}\n\
                join(acc: str, i: u64) -> (acc: str) := {\n    acc := \"{acc}{i}\"\n}\n\
                k := fold(for i in 0..{n}, keep, \"k{cycle}\")\n\
                listed := fold(for w in [3, 1, 4, 1, 5], join, \"L{cycle}\")\n";
    for engine in engines() {
        let mut k = kernel(src, engine);
        // Warm: the body's programs and kernels are built on the first
        // fold, and the strings grow to the longer length once.
        k.set_input("n", Value::U64(2000)).expect("n");
        assert_eq!(read(k.as_mut(), 9, &names), want(2000, 9), "{engine}");
        let mut measure = |n: u64, cycle: u64| -> u64 {
            k.set_input("n", Value::U64(n)).expect("n");
            let before = ALLOCATIONS.with(Cell::get);
            let got = read(k.as_mut(), cycle, &names);
            let made = ALLOCATIONS.with(Cell::get) - before;
            assert_eq!(got, want(n, cycle), "{engine}, n = {n}");
            made
        };
        let small = measure(1000, 1);
        let large = measure(2000, 2);
        if !matches!(engine, Engine::Interpreter(_)) {
            assert!(
                large <= small + 16,
                "{engine}: 2000 tuples allocated {large} times, 1000 {small}"
            );
        }
        let mut k = kernel(kept, engine);
        for (n, cycle) in [(0u64, 1u64), (1, 2), (7, 3), (500, 4)] {
            k.set_input("n", Value::U64(n)).expect("n");
            let dots = (0..n).filter(|i| i % 3 != 0).count();
            assert_eq!(
                read(k.as_mut(), cycle, &["k", "listed"]),
                vec![
                    Value::Str(format!("k{cycle}{}", ".".repeat(dots)).into()),
                    Value::Str(format!("L{cycle}31415").into())
                ],
                "{engine}, n = {n}"
            );
        }
    }
}

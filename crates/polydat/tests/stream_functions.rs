// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A carry's functions written once and passed by name
//! (carried_folds.md §3.4.1, §3.6.1, §3.8, §8.2): a split, a map and a
//! step passed as a module, a partial application, a function parameter
//! of a module or through a stdlib `*_segments` module answer what the
//! short form of the same function answers, on a record stream, a
//! scalar stream and parallel streams, on every engine and provenance
//! mode.

use crate::streams::{build, engines, f64s, i64s, u64s};
use polydat::Kernel;
use polydat::ast::Value;

/// Each pair `(a, b)` of outputs answers the same value after every
/// write of `writes`, on every engine and mode, and the first answers
/// `expected` at the end.
fn pairs_agree(
    src: &str,
    pairs: &[(&str, &str)],
    writes: &dyn Fn(&mut dyn Kernel, usize),
    rounds: usize,
    expected: &[(&str, Value)],
) {
    for engine in engines() {
        let mut k = build(src, engine);
        for round in 0..rounds {
            writes(k.as_mut(), round);
            for (a, b) in pairs {
                let (va, vb) = (k.pull(a), k.pull(b));
                assert_ne!(va, Value::None, "{engine}: round {round}: {a}");
                assert_eq!(va, vb, "{engine}: round {round}: {a} against {b}");
            }
        }
        for (name, value) in expected {
            assert_eq!(&k.pull(name), value, "{engine}: {name}");
        }
    }
}

const RECORD: &str = "input cycle: u64\n\
    type Sample := {ts: i64, rate: f64, phase: u64}\n\
    extern samples: stream(Sample, keep: 16)\n\
    changed(cur: Sample, prev: Sample) -> (b: bool) := {\n    b := cur.phase != prev.phase\n}\n\
    spanned(s: Sample, first: Sample, span: i64) -> (b: bool) := {\n    b := s.ts - first.ts >= span\n}\n\
    full(acc: Welford) -> (b: bool) := {\n    b := acc.n >= 3\n}\n\
    counted(n: u64, pos: u64) -> (b: bool) := {\n    b := n == 2 || pos % 5 == 0\n}\n\
    rate_of(s: Sample) -> (r: f64) := {\n    r := s.rate\n}\n\
    rate_cur(cur: Sample) -> (r: f64) := {\n    r := cur.rate\n}\n\
    add_rate(a: f64, s: Sample) -> (a: f64) := {\n    a := a + s.rate\n}\n\
    by_phase(source: for, split: fn(...) -> bool) -> (w: stream(Welford)) := {\n    \
        w := fold(source, welford_step, welford_init(), map: rate_of, split: split, keep: 8)\n}\n\
    a1 := fold(for s in samples, welford_step, welford_init(), map: s.rate, \
          split: s.phase != prev.phase, keep: 8)\n\
    a2 := fold(for s in samples, welford_step, welford_init(), map: rate_of, split: changed, keep: 8)\n\
    a3 := by_phase(for s in samples, split: changed)\n\
    a4 := welford_segments(for s in samples, map: s.rate, split: s.phase != prev.phase, keep: 8)\n\
    b1 := fold(for s in samples, welford_step, welford_init(), map: s.rate, \
          split: s.ts - first.ts >= 3000, keep: 8)\n\
    b2 := fold(for s in samples, welford_step, welford_init(), map: rate_cur, \
          split: spanned(s: _, first: _, span: 3000), keep: 8)\n\
    c1 := fold(for s in samples, welford_step, welford_init(), map: s.rate, \
          split: acc.n >= 3, keep: 8)\n\
    c2 := fold(for s in samples, welford_step, welford_init(), map: rate_of, split: full, keep: 8)\n\
    d1 := fold(for s in samples, welford_step, welford_init(), map: s.rate, \
          split: n == 2 || pos % 5 == 0, keep: 8)\n\
    d2 := fold(for s in samples, welford_step, welford_init(), map: rate_of, split: counted, keep: 8)\n\
    g1 := fold(for s in samples, welford_step, welford_init(), map: s.rate)\n\
    g2 := fold(for s in samples, welford_step, welford_init(), map: rate_of)\n\
    h1 := fold(for s in samples, acc + s.rate, 0.0)\n\
    h2 := fold(for s in samples, add_rate, 0.0)\n";

/// A record stream: the short form against a module by name, a partial
/// application, a module's function parameter and `welford_segments`,
/// for `prev`, `first`, `acc`, `n` and `pos`, and a map and a step that
/// take the record.
#[test]
fn a_named_function_over_a_record_answers_its_short_form() {
    let writes = |k: &mut dyn Kernel, round: usize| {
        let base = round as i64 * 4;
        k.append_columns(
            "samples",
            &[
                (
                    "ts",
                    i64s(&[base * 1000, (base + 1) * 1000, (base + 3) * 1000]),
                ),
                (
                    "rate",
                    f64s(&[1.0 + round as f64, 2.5, 0.25 * round as f64]),
                ),
                (
                    "phase",
                    u64s(&[round as u64 / 2, round as u64 / 2, round as u64]),
                ),
            ],
        )
        .unwrap();
        if round == 3 {
            k.end_stream("samples").unwrap();
        }
    };
    let mut pairs = Vec::new();
    for name in ["a", "b", "c", "d"] {
        for member in ["n", "mean", "m2"] {
            pairs.push((format!("{name}1.{member}"), format!("{name}2.{member}")));
        }
        pairs.push((
            format!("__stream_count_{name}1"),
            format!("__stream_count_{name}2"),
        ));
    }
    for other in ["a3", "a4"] {
        for member in ["n", "mean", "m2"] {
            pairs.push((format!("a1.{member}"), format!("{other}.{member}")));
        }
    }
    for member in ["n", "mean", "m2"] {
        pairs.push((format!("g1.{member}"), format!("g2.{member}")));
    }
    pairs.push(("h1".into(), "h2".into()));
    let pairs: Vec<(&str, &str)> = pairs
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    pairs_agree(
        RECORD,
        &pairs,
        &writes,
        4,
        &[
            // Phases 0 0 0 | 0 0 1 | 1 1 2 | 1 1 3, the last segment
            // closed by the end of the stream.
            ("a1.n", u64s(&[5, 3, 1, 2, 1])),
            ("h1", Value::F64(21.5)),
        ],
    );
}

const SCALAR: &str = "input cycle: u64\n\
    extern xs: stream(f64, keep: 16)\n\
    rising(cur: f64, prev: f64) -> (b: bool) := {\n    b := cur > prev\n}\n\
    far(x: f64, first: f64, by: f64) -> (b: bool) := {\n    b := x - first > by\n}\n\
    summed(acc: f64) -> (b: bool) := {\n    b := acc >= 4.0\n}\n\
    counted(n: u64, pos: u64) -> (b: bool) := {\n    b := n == 2 || pos % 5 == 0\n}\n\
    a1 := fold(for x in xs, f64_add(_, _), 0.0, split: x > prev, keep: 8)\n\
    a2 := fold(for x in xs, f64_add(_, _), 0.0, split: rising, keep: 8)\n\
    a3 := kahan_segments(for x in xs, map: x, split: rising, keep: 8)\n\
    b1 := fold(for x in xs, f64_add(_, _), 0.0, split: x - first > 2.0, keep: 8)\n\
    b2 := fold(for x in xs, f64_add(_, _), 0.0, split: far(x: _, first: _, by: 2.0), keep: 8)\n\
    c1 := fold(for x in xs, f64_add(_, _), 0.0, split: acc >= 4.0, keep: 8)\n\
    c2 := fold(for x in xs, f64_add(_, _), 0.0, split: summed, keep: 8)\n\
    d1 := fold(for x in xs, f64_add(_, _), 0.0, split: n == 2 || pos % 5 == 0, keep: 8)\n\
    d2 := fold(for x in xs, f64_add(_, _), 0.0, split: counted, keep: 8)\n\
    e1 := count_segments(for x in xs, map: x, split: n == 2 || pos % 5 == 0, keep: 8)\n\
    e2 := fold(for x in xs, count_step, 0, map: x, split: counted, keep: 8)\n\
    m1 := max_segments(for x in xs, map: x, split: x > prev, keep: 8)\n\
    m2 := fold(for x in xs, max_step, extremum(0, 0.0), map: x, split: rising, keep: 8)\n\
    w1 := ewma_segments(0.5, for x in xs, map: x, split: n == 3, keep: 8)\n\
    w2 := fold(for x in xs, ewma_step(alpha: 0.5, e: _, x: _), ewma(0, 0.0), map: x, \
          split: counted3, keep: 8)\n\
    counted3(n: u64) -> (b: bool) := {\n    b := n == 3\n}\n";

/// A scalar stream: the short form against a module by name and a
/// partial application, for `prev`, `first`, `acc`, `n` and `pos`, and
/// the stdlib's segmenting reducers against the fold they hold.
#[test]
fn a_named_function_over_a_scalar_answers_its_short_form() {
    let batches: [&[f64]; 4] = [&[1.0, 0.5, 2.0], &[3.5, 0.25], &[], &[4.0, 1.0, 1.5, 6.0]];
    let writes = |k: &mut dyn Kernel, round: usize| {
        k.append("xs", f64s(batches[round])).unwrap();
        if round == 3 {
            k.close_segment("a2").unwrap();
            k.close_segment("a1").unwrap();
            k.close_segment("a3").unwrap();
        }
    };
    let pairs = [
        ("a1", "a2"),
        ("a1", "a3.sum"),
        ("b1", "b2"),
        ("c1", "c2"),
        ("d1", "d2"),
        ("e1", "e2"),
        ("__stream_count_e1", "__stream_count_e2"),
        ("m1.m", "m2.m"),
        ("m1.n", "m2.n"),
        ("w1.v", "w2.v"),
        ("w1.n", "w2.n"),
    ];
    pairs_agree(
        SCALAR,
        &pairs,
        &writes,
        4,
        &[
            ("a1", f64s(&[1.5, 2.0, 3.75, 5.0, 1.5, 6.0])),
            ("m1.m", f64s(&[1.0, 2.0, 3.5, 4.0, 1.5])),
            ("e1", u64s(&[2, 2, 1, 2])),
        ],
    );
}

const PARALLEL: &str = "input cycle: u64\n\
    extern rates: stream(f64, keep: 16)\n\
    extern times: stream(i64, keep: 16)\n\
    type RT := {r: f64, t: i64}\n\
    crossed(cur: RT, prev: RT, span: i64) -> (b: bool) := {\n    b := cur.t / span != prev.t / span\n}\n\
    late(t: i64, first: RT) -> (b: bool) := {\n    b := t - first.t >= 15\n}\n\
    rate_cur(cur: RT) -> (r: f64) := {\n    r := cur.r\n}\n\
    full(acc: f64, n: u64, pos: u64) -> (b: bool) := {\n    b := acc >= 6.0 || n == 3 || pos == 7\n}\n\
    a1 := fold(for (r, t) in (rates, times), f64_add(_, _), 0.0, map: r, \
          split: t / 10 != prev.t / 10, keep: 8)\n\
    a2 := fold(for (r, t) in (rates, times), f64_add(_, _), 0.0, map: rate_cur, \
          split: crossed(cur: _, prev: _, span: 10), keep: 8)\n\
    b1 := fold(for (r, t) in (rates, times), f64_add(_, _), 0.0, map: r, \
          split: t - first.t >= 15, keep: 8)\n\
    b2 := fold(for (r, t) in (rates, times), f64_add(_, _), 0.0, map: cur.r, split: late, keep: 8)\n\
    c1 := fold(for (r, t) in (rates, times), f64_add(_, _), 0.0, map: r, \
          split: acc >= 6.0 || n == 3 || pos == 7, keep: 8)\n\
    c2 := fold(for (r, t) in (rates, times), f64_add(_, _), 0.0, map: rate_cur, split: full, keep: 8)\n\
    c3 := kahan_segments(for (r, t) in (rates, times), map: rate_cur, split: full_sum, keep: 8)\n\
    full_sum(acc: KahanSum, n: u64, pos: u64) -> (b: bool) := {\n    b := acc.sum >= 6.0 || n == 3 || pos == 7\n}\n";

/// Parallel streams: `cur`, `prev` and `first` are the record of the
/// clause's elements, by their names, for a split and a map by name.
#[test]
fn a_named_function_over_a_tuple_clause_answers_its_short_form() {
    let writes = |k: &mut dyn Kernel, round: usize| {
        let base = round as i64 * 9;
        k.append_streams(&[
            ("rates", f64s(&[1.0, 2.0 + round as f64, 3.0])),
            ("times", i64s(&[base, base + 5, base + 12])),
        ])
        .unwrap();
        if round == 2 {
            k.close_segment("b1").unwrap();
            k.close_segment("b2").unwrap();
        }
    };
    pairs_agree(
        PARALLEL,
        &[("a1", "a2"), ("b1", "b2"), ("c1", "c2"), ("c1", "c3.sum")],
        &writes,
        4,
        // Buckets of ten: 0 0 1 | 0 1 2 | 1 2 3 | 2 3 3, nine segments closed,
        // the newest eight kept.
        &[("a1", f64s(&[3.0, 1.0, 3.0, 3.0, 1.0, 4.0, 3.0, 1.0]))],
    );
}

/// A module that answers a stream binds the caller's name to the
/// product stream its fold makes: the host closes it by that name, and
/// `stream_count`, `stream_open` and `stream_ended` read it; its `keep:`
/// is a module parameter given a constant.
#[test]
fn a_module_that_answers_a_stream_binds_the_product_stream() {
    let src = "input cycle: u64\n\
               extern xs: stream(f64, keep: 16)\n\
               const k := 4\n\
               rounds := welford_segments(for x in xs, map: x, split: false, keep: k)\n\
               closed := stream_count(rounds)\n\
               open_n := stream_open(rounds).n\n\
               ended := stream_ended(rounds)\n\
               means := rounds.mean\n";
    for engine in engines() {
        let mut k = build(src, engine);
        k.append("xs", f64s(&[1.0, 3.0])).unwrap();
        assert_eq!(k.pull("open_n"), Value::U64(2), "{engine}");
        assert_eq!(k.close_segment("rounds").unwrap(), 1, "{engine}");
        k.append("xs", f64s(&[5.0])).unwrap();
        k.end_stream("xs").unwrap();
        assert_eq!(k.pull("closed"), Value::U64(2), "{engine}");
        assert_eq!(k.pull("means"), f64s(&[2.0, 5.0]), "{engine}");
        assert_eq!(k.pull("ended"), Value::Bool(true), "{engine}");
    }
}

/// What a module output of a stream type refuses, each by its text.
#[test]
fn a_stream_output_refuses_what_is_no_product_stream() {
    let cases = [
        (
            "sums(source: for) -> (s: stream(f64)) := {\n    s := fold(source, f64_add(_, _), 0.0)\n}\n\
             t := sums(for x in xs)\n",
            "output 's' is declared stream(f64), and its body binds it to no fold with `split:`",
        ),
        (
            "sums(source: for) -> (s: stream(Welford)) := {\n    \
             s := fold(source, f64_add(_, _), 0.0, split: n == 2, keep: 2)\n}\n\
             t := sums(for x in xs)\n",
            "output 's' is declared stream(Welford), and its body's fold answers products of",
        ),
        (
            "sums(source: for) -> (s: stream(f64, keep: 4)) := {\n    \
             s := fold(source, f64_add(_, _), 0.0, split: n == 2, keep: 4)\n}\n",
            "a module output of a stream type is `stream(f64)`",
        ),
        (
            "sums(source: for) -> (s: stream(f64), c: u64) := {\n    \
             s := fold(source, f64_add(_, _), 0.0, split: n == 2, keep: 4)\n    c := 1\n}\n\
             t := sums(for x in xs)\n",
            "a stream is a module's one output, which one target binds",
        ),
    ];
    for (body, expected) in cases {
        let src = format!("input cycle: u64\nextern xs: stream(f64, keep: 4)\n{body}");
        let err = match polydat::dsl::compile::compile(
            &src,
            &polydat::dsl::compile::CompileOptions::default(),
        ) {
            Ok(_) => panic!("built: {src}"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains(expected), "{src}\n{err}");
    }
}

/// A fold over a stream of records whose element is no name (`_ as xr`)
/// is refused as written, never naming the member columns the clause
/// would have become (`xr__a`): what the statement superfuzzer's deep
/// tier found in a mutant.
#[test]
fn a_record_stream_clause_whose_element_is_no_name_is_refused_as_written() {
    let src = "input cycle: u64\ntype S := {a: f64, b: u64}\nextern rs: stream(S, keep: 4)\n\
               q := fold(for _ as xr in rs, f64_add(_, _), 0.0, map: xr.a)\n";
    let err = match polydat::dsl::compile::compile(
        src,
        &polydat::dsl::compile::CompileOptions::default(),
    ) {
        Ok(_) => panic!("built: {src}"),
        Err(e) => e.to_string(),
    };
    assert!(!err.contains("__"), "{err}");
}

/// A fold over a stream of records whose map, written as an expression,
/// reads a member of a record element's member that has none is refused
/// naming the expression as the program wrote it, `r.a.m`, on every
/// engine, never the element's member column the clause read it as
/// (`r__a.m`): what the statement superfuzzer's covering tier found in
/// a mutant.
#[test]
fn a_short_form_over_a_record_element_is_refused_as_written() {
    let src = "input cycle: u64\ntype StSample := {a: f64, b: u64}\n\
               extern st_rec: stream(StSample, keep: 16)\n\
               st_rs := fold(for r in st_rec, welford_step, welford_init(), map: r.a.m, \
               split: r.b != prev.b, keep: 4)\n";
    let want = "line 4, col 10: `fold`: its function `r.a.m`: `r.a.m` at line 4, col 67: `r.a` \
                is a f64, not a record, so it has no member `m` (comprehension_forms.md §9.5.5)";
    for engine in engines() {
        match polydat::dsl::compile::compile(
            src,
            &polydat::dsl::compile::CompileOptions::default().engine(engine),
        ) {
            Ok(_) => panic!("{engine}: built: {src}"),
            Err(e) => assert_eq!(e.to_string(), want, "{engine}"),
        }
    }
}

/// A fold whose map, written as an expression, answers a type its step
/// does not take is refused naming the expression the program wrote,
/// `i * 3`, never the function the compiler defined for it
/// (`__fold_fn_0(i: i)`): what the statement superfuzzer's covering
/// tier found in a mutant whose range had become the float `0.5`.
#[test]
fn a_short_form_in_a_refused_fold_body_is_shown_as_written() {
    let src = "input cycle: u64\nq := fold(for i in 0.5, u64_add(_, _), cycle, map: i * 3)\n";
    let err = match polydat::dsl::compile::compile(
        src,
        &polydat::dsl::compile::CompileOptions::default(),
    ) {
        Ok(_) => panic!("built: {src}"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("its body does not compile"), "{err}");
    assert!(
        err.contains("`(i * 3)`") || err.contains("`i * 3`"),
        "{err}"
    );
    assert!(!err.contains("__fold_fn"), "{err}");
}

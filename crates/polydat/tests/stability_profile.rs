// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `stability_profile` on every engine and provenance mode (issue #2,
//! library_catalog.md "Stability over several scales"): element and time
//! windows, with and without buckets, every built-in reducer, the issue's
//! acceptance series (steady, a step change, a slow ramp, empty time
//! buckets), agreement with `stability`, `None` where there is no answer,
//! and every refusal by its text.

use polydat::ast::{SliceArc, Value};
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Provenance};

/// Every engine that keeps a `None`, in every provenance mode it has:
/// the interpreter with each cone mode, the closure tier in all four
/// modes, native in all but push alone.
fn engines_with_none() -> Vec<Engine> {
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
    }
    all
}

/// Pure native, in both its modes, where the build has it.
fn pure_native() -> Vec<Engine> {
    if cfg!(feature = "jit") {
        vec![
            Engine::PureNative(Provenance::Raw),
            Engine::PureNative(Provenance::PushPull),
        ]
    } else {
        Vec::new()
    }
}

/// Every engine, pure native among them.
fn every_engine() -> Vec<Engine> {
    let mut all = engines_with_none();
    all.extend(pure_native());
    all
}

const MEMBERS: [&str; 15] = [
    "n",
    "covered",
    "center",
    "mean",
    "stddev",
    "cv",
    "mad_rel",
    "min",
    "max",
    "range_rel",
    "slope_rel",
    "drift_rel",
    "stable",
    "settled_scale",
    "settled_value",
];

fn f64s(v: &[f64]) -> Value {
    Value::VecF64(SliceArc::from_vec(v.to_vec()))
}

fn i64s(v: &[i64]) -> Value {
    Value::VecI64(SliceArc::from_vec(v.to_vec()))
}

fn u64s(v: &[u64]) -> Value {
    Value::VecU64(SliceArc::from_vec(v.to_vec()))
}

/// The program reading `p := stability_profile(<args>)` over the host's
/// window `xs`, timestamps `ts` and scales `sc`.
fn program(args: &str) -> String {
    format!(
        "extern xs: vec_f64\nextern ts: vec_i64\nextern sc: vec_u64\np := stability_profile({args})\n"
    )
}

/// Every member of `p` on `engine`, for the window `xs` with timestamps
/// `ts` and scales `sc`, in [`MEMBERS`] order.
fn members(engine: Engine, args: &str, xs: &[f64], ts: &[i64], sc: &[u64]) -> Vec<Value> {
    let src = program(args);
    let mut k = compile(&src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
    k.set_input("xs", f64s(xs)).unwrap();
    k.set_input("ts", i64s(ts)).unwrap();
    k.set_input("sc", u64s(sc)).unwrap();
    MEMBERS.iter().map(|m| k.pull(&format!("p.{m}"))).collect()
}

/// Each member of `p` on pure native, read one by one: its value, or
/// `None` where its read fails, as pure native fails the read of a
/// member that is `None` (engines.md §3.3).
fn pure_members(engine: Engine, args: &str, xs: &[f64], ts: &[i64], sc: &[u64]) -> Vec<Value> {
    let src = program(args);
    let mut k = compile(&src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
    k.set_input("xs", f64s(xs)).unwrap();
    k.set_input("ts", i64s(ts)).unwrap();
    k.set_input("sc", u64s(sc)).unwrap();
    MEMBERS
        .iter()
        .map(|m| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull(&format!("p.{m}"))))
                .unwrap_or(Value::None)
        })
        .collect()
}

/// The members on every engine that keeps a `None`, which all agree;
/// pure native agrees on every member that has a value, and fails the
/// read of each that is `None`.
fn profile(args: &str, xs: &[f64], ts: &[i64], sc: &[u64]) -> Vec<Value> {
    let mut engines = engines_with_none().into_iter();
    let first = engines.next().expect("an engine");
    let want = members(first, args, xs, ts, sc);
    for engine in engines {
        assert_eq!(
            members(engine, args, xs, ts, sc),
            want,
            "{engine} against {first}: {args}"
        );
    }
    for engine in pure_native() {
        assert_eq!(
            pure_members(engine, args, xs, ts, sc),
            want,
            "{engine}: {args}"
        );
    }
    want
}

fn member<'a>(p: &'a [Value], name: &str) -> &'a Value {
    &p[MEMBERS.iter().position(|m| *m == name).expect("a member")]
}

fn f64_list(p: &[Value], name: &str) -> Vec<f64> {
    match member(p, name) {
        Value::VecF64(v) => v.as_slice().to_vec(),
        other => panic!("{name}: {other:?}"),
    }
}

fn u64_list(p: &[Value], name: &str) -> Vec<u64> {
    match member(p, name) {
        Value::VecU64(v) => v.as_slice().to_vec(),
        other => panic!("{name}: {other:?}"),
    }
}

fn stable(p: &[Value]) -> Vec<bool> {
    match member(p, "stable") {
        Value::VecBool(v) => v.as_slice().to_vec(),
        other => panic!("stable: {other:?}"),
    }
}

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-9 * want.abs().max(1.0)
}

/// A steady series is stable at every scale, so it settles at the
/// smallest, at its level; every list is aligned with the scales.
#[test]
fn a_steady_series_settles_at_the_smallest_scale() {
    let xs: Vec<f64> = (0..60)
        .map(|i| 50.0 + if i % 2 == 0 { 0.1 } else { -0.1 })
        .collect();
    let p = profile("xs, sc", &xs, &[], &[10, 20, 60]);
    assert_eq!(stable(&p), vec![true, true, true]);
    assert_eq!(u64_list(&p, "n"), vec![10, 20, 60]);
    assert_eq!(u64_list(&p, "covered"), vec![10, 20, 60]);
    assert_eq!(*member(&p, "settled_scale"), Value::U64(10));
    assert_eq!(*member(&p, "settled_value"), Value::F64(50.0));
    for name in ["center", "mean"] {
        assert!(f64_list(&p, name).iter().all(|&v| close(v, 50.0)), "{name}");
    }
    assert!(f64_list(&p, "stddev").iter().all(|&v| close(v, 0.1)));
    assert!(f64_list(&p, "cv").iter().all(|&v| close(v, 0.1 / 50.0)));
    assert!(
        f64_list(&p, "range_rel")
            .iter()
            .all(|&v| close(v, 0.2 / 50.0))
    );
    assert!(f64_list(&p, "min").iter().all(|&v| close(v, 49.9)));
    assert!(f64_list(&p, "max").iter().all(|&v| close(v, 50.1)));
}

/// A step change: the scales after the step are stable, the one that
/// spans it is not, and the profile settles at the smallest.
#[test]
fn a_step_change_is_unstable_only_where_a_scale_spans_it() {
    let xs: Vec<f64> = (0..40).map(|i| if i < 20 { 10.0 } else { 20.0 }).collect();
    let p = profile("xs, sc", &xs, &[], &[10, 20, 40]);
    assert_eq!(stable(&p), vec![true, true, false]);
    assert_eq!(*member(&p, "settled_scale"), Value::U64(10));
    assert_eq!(*member(&p, "settled_value"), Value::F64(20.0));
    let drift = f64_list(&p, "drift_rel");
    assert_eq!(drift[0], 0.0);
    // Over all 40: the last half's mean less the first's, 10, over the
    // center, 15.
    assert!(close(drift[2], 10.0 / 15.0), "{drift:?}");
    assert!(close(f64_list(&p, "range_rel")[2], 10.0 / 15.0));
}

/// A slow ramp has a low `cv` but drifts beyond the margin, so it is not
/// stable; with the drift in the band it would be.
#[test]
fn a_slow_ramp_drifts_out_of_the_band() {
    // 100 → 115 over 100 samples: stddev / center about 0.040, drift
    // 7.5 / 107.5 about 0.070.
    let xs: Vec<f64> = (0..100).map(|i| 100.0 + 15.0 * i as f64 / 99.0).collect();
    let p = profile("xs, sc", &xs, &[], &[100]);
    let cv = f64_list(&p, "cv")[0];
    let drift = f64_list(&p, "drift_rel")[0];
    assert!(cv <= 0.05, "cv {cv}");
    assert!(drift > 0.05, "drift {drift}");
    assert_eq!(stable(&p), vec![false]);
    // The least-squares slope is the ramp's, per sample, over the center.
    let slope = f64_list(&p, "slope_rel")[0];
    assert!(close(slope, (15.0 / 99.0) / 107.5), "slope {slope}");
    // Not settled: `None` on every engine that keeps one.
    assert_eq!(*member(&p, "settled_scale"), Value::None);
    assert_eq!(*member(&p, "settled_value"), Value::None);
}

/// Pure native keeps no `None`: reading the settled scale of a profile
/// that has not settled fails there, naming the member, and every other
/// member answers as elsewhere, before that read and after it.
#[test]
fn pure_native_refuses_an_unsettled_profile_by_name() {
    let xs: Vec<f64> = (0..8).map(|i| i as f64 * 10.0).collect();
    for engine in pure_native() {
        let mut k = compile(
            &program("xs, sc"),
            &CompileOptions::default().engine(engine),
        )
        .unwrap();
        k.set_input("xs", f64s(&xs)).unwrap();
        k.set_input("ts", i64s(&[])).unwrap();
        k.set_input("sc", u64s(&[8])).unwrap();
        assert_eq!(
            k.pull("p.stable"),
            Value::VecBool(SliceArc::from_vec(vec![false]))
        );
        for member in ["settled_scale", "settled_value"] {
            let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                k.pull(&format!("p.{member}"))
            }))
            .expect_err("pure native cannot answer None");
            let text = failure
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(
                text.starts_with(&format!(
                    "`p.{member}` is None: stability_profile's `{member}` answered None, and \
                     the pure native tier cannot carry a `None` to a host"
                )),
                "{engine}: {text}"
            );
        }
        assert_eq!(k.pull("p.n"), u64s(&[8]), "{engine}");
    }
}

/// Fewer samples than a scale: the window is all of them, and `covered`
/// shows the shortfall.
#[test]
fn a_short_window_shows_its_shortfall() {
    let p = profile("xs, sc", &[3.0; 5], &[], &[4, 10]);
    assert_eq!(u64_list(&p, "covered"), vec![4, 5]);
    assert_eq!(u64_list(&p, "n"), vec![4, 5]);
    assert_eq!(stable(&p), vec![true, true]);
}

/// Time windows: the samples whose timestamp is in `(t_last - S,
/// t_last]`.
#[test]
fn a_time_window_takes_the_samples_of_its_span() {
    let ts: Vec<i64> = (1..=10).map(|i| i * 100).collect();
    let xs: Vec<f64> = (1..=10).map(|i| i as f64).collect();
    let p = profile("xs, sc, \"ms\", ts, min_samples: 2", &xs, &ts, &[250, 1000]);
    // (750, 1000] holds 800, 900 and 1000.
    assert_eq!(u64_list(&p, "covered"), vec![3, 10]);
    assert_eq!(f64_list(&p, "center"), vec![9.0, 5.5]);
    // Per millisecond: one per 100 ms.
    assert!(close(f64_list(&p, "slope_rel")[0], 0.01 / 9.0));
}

/// A time window split into buckets skips the empty ones: `n` counts the
/// buckets that carried data, `covered` the samples.
#[test]
fn empty_time_buckets_are_skipped() {
    // Samples at 100..=1000 and 2100..=3000 every 100 ms: of the six
    // 500 ms buckets of (0, 3000], the third and the fourth are empty.
    let ts: Vec<i64> = (1..=10).chain(21..=30).map(|i| i * 100).collect();
    let xs = vec![7.0; ts.len()];
    let p = profile("xs, sc, \"ms\", ts, 6, \"mean\", 0.1, 4", &xs, &ts, &[3000]);
    assert_eq!(u64_list(&p, "covered"), vec![20]);
    assert_eq!(u64_list(&p, "n"), vec![4]);
    assert_eq!(stable(&p), vec![true]);
    assert_eq!(*member(&p, "settled_value"), Value::F64(7.0));
    // Count reduces each bucket to its size: 5 samples in each.
    let p = profile(
        "xs, sc, \"ms\", ts, 6, \"count\", 0.1, 4",
        &xs,
        &ts,
        &[3000],
    );
    assert_eq!(f64_list(&p, "mean"), vec![5.0]);
}

/// Every built-in reducer, over two element buckets of known values;
/// the members are then the statistics of the two reduced values.
#[test]
fn every_reducer_reduces_each_bucket() {
    let xs = [1.0, 2.0, 3.0, 10.0, 10.0, 20.0, 30.0, 100.0];
    let ts: Vec<i64> = (1..=8).collect();
    let cases: [(&str, f64, f64); 10] = [
        ("mean", 4.0, 40.0),
        ("median", 2.5, 25.0),
        ("sum", 16.0, 160.0),
        ("count", 4.0, 4.0),
        ("min", 1.0, 10.0),
        ("max", 10.0, 100.0),
        ("p50", 2.5, 25.0),
        ("p0", 1.0, 10.0),
        ("p100", 10.0, 100.0),
        ("p99.9", 3.0 + 0.997 * 7.0, 30.0 + 0.997 * 70.0),
    ];
    for (reducer, a, b) in cases {
        let args = format!("xs, sc, buckets: 2, reducer: \"{reducer}\", min_samples: 2");
        let p = profile(&args, &xs, &ts, &[8]);
        assert_eq!(u64_list(&p, "n"), vec![2], "{reducer}");
        let (lo, hi) = (f64_list(&p, "min")[0], f64_list(&p, "max")[0]);
        assert!(
            close(lo, a.min(b)) && close(hi, a.max(b)),
            "{reducer}: {lo} {hi}"
        );
        assert!(close(f64_list(&p, "mean")[0], (a + b) / 2.0), "{reducer}");
    }
    // `rate` is a bucket's sum over its duration: (0, 4] and (4, 8] ms.
    let p = profile(
        "xs, sc, \"ms\", ts, 2, \"rate\", min_samples: 2",
        &xs,
        &ts,
        &[8],
    );
    assert_eq!(f64_list(&p, "min"), vec![4.0]);
    assert_eq!(f64_list(&p, "max"), vec![40.0]);
}

/// Element buckets are equal runs of the window, and the statistics are
/// over their reduced values: noisy samples with steady local means are
/// stable bucketed and not raw.
#[test]
fn buckets_measure_the_spread_of_local_means() {
    let xs: Vec<f64> = (0..60)
        .map(|i| if i % 2 == 0 { 8.0 } else { 12.0 })
        .collect();
    let raw = profile("xs, sc", &xs, &[], &[60]);
    assert_eq!(stable(&raw), vec![false]);
    let bucketed = profile("xs, sc, buckets: 6", &xs, &[], &[60]);
    assert_eq!(stable(&bucketed), vec![true]);
    assert_eq!(u64_list(&bucketed, "n"), vec![6]);
    assert_eq!(f64_list(&bucketed, "stddev"), vec![0.0]);
}

/// With one scale equal to the sample count, no buckets and the drift
/// ignored, `center` is `stability`'s `level` and the spread test is its
/// `stable`, on every engine, pure native among them: a window that
/// settles nowhere leaves `settled_scale` and `settled_value` `None`,
/// which no read here reads.
#[test]
fn one_full_scale_agrees_with_stability() {
    for engine in every_engine() {
        agrees_with_stability(engine, &AGREEMENT_WINDOWS);
    }
}

const AGREEMENT_WINDOWS: [&[f64]; 6] = [
    &[5.0; 8],
    &[0.0, 1.0, 3.0, 4.5, 5.0, 5.0, 5.0, 5.0],
    &[100.0, 101.0, 99.5, 100.2, 100.4, 99.9, 100.1],
    &[0.0; 8],
    &[0.01, -0.02, 0.03, 0.0, 0.01],
    &[5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0],
];

/// `stability_profile`'s center and spread test against `stability` on
/// `engine`, window by window.
fn agrees_with_stability(engine: Engine, windows: &[&[f64]]) {
    let src = "extern xs: vec_f64\nextern sc: vec_u64\n\
               p := stability_profile(xs, sc, margin: 0.05, min_samples: 4)\n\
               q := stability(xs, 0.05, 4)\n";
    {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for &w in windows {
            k.set_input("xs", f64s(w)).unwrap();
            k.set_input("sc", u64s(&[w.len() as u64])).unwrap();
            let Value::VecF64(center) = k.pull("p.center") else {
                panic!("{engine}: center");
            };
            assert_eq!(
                Value::F64(center.as_slice()[0]),
                k.pull("q.level"),
                "{engine} {w:?}"
            );
            let Value::VecF64(sd) = k.pull("p.stddev") else {
                panic!("{engine}: stddev");
            };
            let level = center.as_slice()[0];
            let spread_ok = w.len() >= 4 && sd.as_slice()[0] <= 0.05 * level.abs().max(1.0);
            assert_eq!(Value::Bool(spread_ok), k.pull("q.stable"), "{engine} {w:?}");
        }
    }
}

/// The arguments of a call, then the window, timestamps and scales the
/// host writes.
type Case<'a> = (&'a str, &'a [f64], &'a [i64], &'a [u64]);

/// A computed argument with no answer makes every member `None`, as an
/// empty window does: no samples, scales that are empty, not ascending
/// or not above 0, an element scale below the bucket count, and with
/// `ms` timestamps that are not one per sample in order.
#[test]
fn a_computed_argument_with_no_answer_is_none_on_every_member() {
    let xs = [1.0, 2.0, 3.0, 4.0];
    let cases: [Case; 7] = [
        ("xs, sc", &[], &[], &[4]),
        ("xs, sc", &xs, &[], &[]),
        ("xs, sc", &xs, &[], &[4, 2]),
        ("xs, sc", &xs, &[], &[0, 4]),
        ("xs, sc, buckets: 3", &xs, &[], &[2, 4]),
        ("xs, sc, \"ms\", ts", &xs, &[1, 2, 3], &[4]),
        ("xs, sc, \"ms\", ts", &xs, &[1, 3, 2, 4], &[4]),
    ];
    for (args, xs, ts, sc) in cases {
        let p = profile(args, xs, ts, sc);
        assert!(
            p.iter().all(|v| *v == Value::None),
            "{args} {xs:?} {ts:?} {sc:?}: {p:?}"
        );
    }
}

/// Constant `ms` timestamps over samples the program computes
/// (library_catalog.md "Stability over several scales"): the build knows
/// the timestamps' length but not the samples', so the program builds on
/// every engine, and a run whose samples are not one per timestamp has
/// no answer, every member `None`, while one whose samples are has one.
#[test]
fn constant_timestamps_over_computed_samples_build_and_answer_none_on_a_mismatch() {
    let args = "xs, [10], \"ms\", [1, 2]";
    let mismatched = profile(args, &[1.0, 2.0, 3.0], &[], &[]);
    assert!(
        mismatched.iter().all(|v| *v == Value::None),
        "{mismatched:?}"
    );
    let matched = profile(args, &[1.0, 2.0], &[], &[]);
    assert_eq!(u64_list(&matched, "n"), [2]);
    assert_eq!(f64_list(&matched, "mean"), [1.5]);
}

/// A call of `stability_profile` writing `call`, as the refusal names it.
fn refused(call: &str, want: &str) {
    let src = format!("extern s: vec_f64\np := {call}\n");
    for engine in every_engine() {
        match compile(&src, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: built {call}"),
            Err(e) => assert_eq!(e.to_string(), want, "{engine}: {call}"),
        }
    }
}

/// Every constant that has no answer is refused when the program is
/// built, on every engine, in its own words.
#[test]
fn every_refusal_by_its_text() {
    let bad = "bad constant stability_profile";
    refused(
        "stability_profile(s, [4], \"bogus\")",
        &format!("{bad}: unit: unknown unit \"bogus\"; the units are \"elements\" and \"ms\""),
    );
    refused(
        "stability_profile(s, [4], reducer: \"avg\")",
        &format!(
            "{bad}: reducer: unknown reducer \"avg\"; the reducers are \"mean\", \"median\", \
             \"sum\", \"count\", \"min\", \"max\", \"rate\" and a quantile \"pNN\" or \"pNN.N\" \
             from \"p0\" to \"p100\""
        ),
    );
    refused(
        "stability_profile(s, [4], buckets: 2, reducer: \"rate\")",
        &format!(
            "{bad}: reducer \"rate\" divides by a bucket's duration, so it needs unit \"ms\", \
             got unit \"elements\""
        ),
    );
    refused(
        "stability_profile(s, [4], margin: -0.1)",
        &format!("{bad}: margin must be a finite f64 >= 0, got -0.1"),
    );
    refused(
        "stability_profile(s, [4], min_samples: 1)",
        &format!("{bad}: min_samples must be >= 2, got 1"),
    );
    refused(
        "stability_profile(s, [4], floor: 0.0)",
        &format!("{bad}: floor must be a positive finite f64, got 0"),
    );
    let port = |port: &str, node: &str, must: &str, value: &str| {
        format!(
            "port '{port}' of {node} (stability_profile) must be {must}, but its source is \
             the constant {value}: the call has no answer for any input"
        )
    };
    refused(
        "stability_profile(s, [])",
        &port("scales", "'p'", "a non-empty list", "[]"),
    );
    refused(
        "stability_profile(s, [0, 4])",
        &port("scales", "'p'", "a list of scales above 0", "[0,4]"),
    );
    refused(
        "stability_profile(s, [8, 4])",
        &port("scales", "'p'", "ascending", "[8,4]"),
    );
    refused(
        "stability_profile(s, [2, 8], buckets: 4)",
        &port(
            "scales",
            "'p'",
            "at least buckets (4) at every scale when unit is \"elements\"",
            "[2,8]",
        ),
    );
    refused(
        "stability_profile(s, [10], \"ms\")",
        &port(
            "timestamps",
            "'p'",
            "one timestamp per sample when unit is \"ms\"",
            "[]",
        ),
    );
    refused(
        "stability_profile(s, [10], \"ms\", [3, 1])",
        &port("timestamps", "'p'", "in non-decreasing order", "[3,1]"),
    );
    refused(
        "stability_profile([1.0, 2.0], [10], \"ms\", [1, 2, 3])",
        &port(
            "timestamps",
            "'p'",
            "one timestamp per sample (2) when unit is \"ms\"",
            "[1,2,3]",
        ),
    );
}

/// A `const` scale list is refused as its literal is, and a module that
/// passes one on is refused the same way.
#[test]
fn a_known_const_is_judged_as_its_literal() {
    let src = "extern s: vec_f64\nconst sc := [8, 4]\np := stability_profile(s, sc)\n";
    let e = compile(src, &CompileOptions::default())
        .err()
        .expect("refused");
    assert!(
        e.to_string()
            .contains("must be ascending, but its source is the constant [8,4]"),
        "{e}"
    );
}

/// The issue's example: per-second samples over 15 s to 300 s, each
/// window in 6 buckets reduced by their mean, read as one verdict.
#[test]
fn the_issues_example_reads_one_verdict() {
    let src = "extern xs: vec_f64\nextern ts: vec_i64\n\
               profile := stability_profile(xs, [15000, 30000, 60000, 120000, 300000], \
               \"ms\", ts, 6, \"mean\", 0.10, 6)\n\
               settled := profile.settled_scale > 0\n";
    let ts: Vec<i64> = (1..=300).map(|i| i * 1000).collect();
    let xs: Vec<f64> = (0..300).map(|i| 40.0 + (i % 3) as f64).collect();
    for engine in every_engine() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.set_input("xs", f64s(&xs)).unwrap();
        k.set_input("ts", i64s(&ts)).unwrap();
        assert_eq!(k.pull("settled"), Value::Bool(true), "{engine}");
        assert_eq!(
            k.pull("profile.settled_scale"),
            Value::U64(15000),
            "{engine}"
        );
    }
}

/// `reducer` takes a function `fn(vec_f64) -> f64` (module_system.md
/// §8): a module by name, a library node by name, a partial application
/// whose filled argument is a constant, and a module's function
/// parameter passed on, each reducing the buckets as the built-in it
/// matches does, on every engine.
#[test]
fn a_function_reduces_each_bucket() {
    let xs = [1.0, 2.0, 3.0, 10.0, 10.0, 20.0, 30.0, 100.0];
    let modules = "my_mean(v: vec_f64) -> (m: f64) := {\n  m := vec_sum_f64(v) / to_f64(vec_len(v))\n}\n\
                   scaled_sum(v: vec_f64, k: f64) -> (s: f64) := {\n  s := vec_sum_f64(v) * k\n}\n\
                   via(x: vec_f64, sc: vec_u64, f: fn(vec_f64) -> f64) -> (lo: vec_f64) := {\n  \
                   p := stability_profile(x, sc, buckets: 2, reducer: f, min_samples: 2)\n  lo := p.min\n}\n";
    let cases: [(&str, &str); 5] = [
        ("reducer: my_mean", "reducer: \"mean\""),
        ("reducer: vec_sum_f64", "reducer: \"sum\""),
        ("reducer: scaled_sum(_, 1.0)", "reducer: \"sum\""),
        ("reducer: scaled_sum(k: 1.0, v: _)", "reducer: \"sum\""),
        ("reducer: vec_mean_f64", "reducer: \"mean\""),
    ];
    for (given, built_in) in cases {
        let src = format!(
            "extern xs: vec_f64\nextern sc: vec_u64\n{modules}\
             p := stability_profile(xs, sc, buckets: 2, {given}, min_samples: 2)\n\
             q := stability_profile(xs, sc, buckets: 2, {built_in}, min_samples: 2)\n\
             r := via(xs, sc, vec_sum_f64)\n"
        );
        for engine in engines_with_none() {
            let mut k = compile(&src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
            k.set_input("xs", f64s(&xs)).unwrap();
            k.set_input("sc", u64s(&[8])).unwrap();
            for m in ["n", "covered", "center", "mean", "min", "max", "stable"] {
                assert_eq!(
                    k.pull(&format!("p.{m}")),
                    k.pull(&format!("q.{m}")),
                    "{engine}: {given} against {built_in}: {m}"
                );
            }
            assert_eq!(k.pull("r"), f64s(&[16.0]), "{engine}: {given}");
        }
    }
}

/// A bucket the function answers `None` for is skipped, as an empty one
/// is; when it answers `None` for every bucket, the profile has no
/// answer and every member is `None`.
#[test]
fn a_function_that_answers_none_skips_its_bucket() {
    let src = "extern xs: vec_f64\nextern sc: vec_u64\n\
               long_sum(v: vec_f64) -> (s: f64) := {\n  s := value_if(vec_len(v) > 2, vec_sum_f64(v))\n}\n\
               p := stability_profile(xs, sc, buckets: 2, reducer: long_sum, min_samples: 2)\n";
    for engine in engines_with_none() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        // Buckets of 2 and 3 samples: the first is skipped.
        k.set_input("xs", f64s(&[1.0, 2.0, 3.0, 4.0, 5.0])).unwrap();
        k.set_input("sc", u64s(&[5])).unwrap();
        assert_eq!(k.pull("p.n"), u64s(&[1]), "{engine}");
        assert_eq!(k.pull("p.max"), f64s(&[12.0]), "{engine}");
        // Buckets of 2 and 2: both skipped, so no profile.
        k.set_input("xs", f64s(&[1.0, 2.0, 3.0, 4.0])).unwrap();
        for m in MEMBERS {
            assert_eq!(k.pull(&format!("p.{m}")), Value::None, "{engine}: {m}");
        }
    }
}

/// A function argument is refused, naming the node, the parameter and
/// its type, when its shape does not fit the type and when a filled
/// argument is computed per cycle, on every engine.
#[test]
fn a_function_argument_is_refused_by_its_shape() {
    let head = "input cycle: u64\nextern s: vec_f64\n\
                scaled_sum(v: vec_f64, k: f64) -> (s: f64) := {\n  s := vec_sum_f64(v) * k\n}\n";
    let fn_type = "`stability_profile`: its parameter `reducer` takes the function type \
                   fn(vec_f64) -> f64, and";
    let cases = [
        (
            "p := stability_profile(s, [8], buckets: 2, reducer: f64_add)\n",
            format!(
                "line 6, col 53: {fn_type} `f64_add` is fn(f64, f64) -> f64; a function \
                 argument takes the parameter's arguments in order, each widening to its open \
                 parameter's type, and answers a result that widens to the parameter's \
                 (module_system.md §8)"
            ),
        ),
        (
            "p := stability_profile(s, [8], buckets: 2, reducer: vec_len_str)\n",
            format!(
                "line 6, col 53: {fn_type} `vec_len_str` is fn(vec_str) -> u64; a function \
                 argument takes the parameter's arguments in order, each widening to its open \
                 parameter's type, and answers a result that widens to the parameter's \
                 (module_system.md §8)"
            ),
        ),
        (
            "p := stability_profile(s, [8], buckets: 2, reducer: scaled_sum(_, to_f64(cycle)))\n",
            format!(
                "line 6, col 53: {fn_type} `scaled_sum(_, to_f64(cycle))` fills a parameter \
                 with a value computed per cycle; the function is compiled with the program, so \
                 its filled arguments are constants (module_system.md §8)"
            ),
        ),
    ];
    for (line, want) in cases {
        let src = format!("{head}{line}");
        for engine in every_engine() {
            match compile(&src, &CompileOptions::default().engine(engine)) {
                Ok(_) => panic!("{engine}: built {line}"),
                Err(e) => assert_eq!(e.to_string(), want, "{engine}: {line}"),
            }
        }
    }
}

/// A refusal of a call's input names what the program wrote: the
/// binding's target, or, for a record read within an expression, a call
/// nested in another or one written in a module's body, the call at its
/// position. No refusal names a node the compiler made up.
#[test]
fn a_refusal_names_the_call_not_an_internal_node() {
    let cases = [
        (
            "extern s: vec_f64\ncv := stability_profile(s, [8, 4]).cv\n",
            "port 'scales' of `stability_profile(…)` at line 2, col 7 must be ascending, but \
             its source is the constant [8,4]: the call has no answer for any input",
        ),
        (
            "extern s: vec_f64\np := stability_profile(s, [8, 4])\n",
            "port 'scales' of 'p' (stability_profile) must be ascending, but its source is the \
             constant [8,4]: the call has no answer for any input",
        ),
        (
            "extern s: vec_f64\nm(x: vec_f64) -> (c: vec_f64) := {\n  p := stability_profile(x, \
             [8, 4])\n  c := p.cv\n}\nr := m(s)\n",
            "port 'scales' of `stability_profile(…)` at line 3, col 8 must be ascending, but \
             its source is the constant [8,4]: the call has no answer for any input",
        ),
        (
            "input cycle: u64\nconst z := 0\nr := add(mod_wire(cycle, z), 1)\n",
            "port 'divisor' of `mod_wire(…)` at line 3, col 10 must be non-zero, but its source \
             is the constant 0: the call has no answer for any input",
        ),
        (
            "input cycle: u64\nconst z := 0\nr := mod_wire(cycle, z)\n",
            "port 'divisor' of 'r' (mod_wire) must be non-zero, but its source is the constant \
             0: the call has no answer for any input",
        ),
    ];
    for (src, want) in cases {
        for engine in every_engine() {
            match compile(src, &CompileOptions::default().engine(engine)) {
                Ok(_) => panic!("{engine}: built\n{src}"),
                Err(e) => assert_eq!(e.to_string(), want, "{engine}\n{src}"),
            }
        }
    }
}

/// A profile whose window never changes answers `None` on
/// `settled_scale` and `settled_value` and values on its other members,
/// and keeps them on every cycle while another wire's `None` comes and
/// goes. Before the fix the push modes (the closure tier's push and
/// push-pull, native push-pull) took a step's answer to be `None` only
/// when its first output was, so the last other `None` leaving cleared
/// the profile's bits while its step stayed current, and its `None`
/// members read `0` and `0.0` from then on.
#[test]
fn a_partial_none_answer_stays_while_another_none_comes_and_goes() {
    let src = "input cycle: u64\nextern xs: vec_f64 = \"[1.0, 1.1, 0.9, 1.0]\"\n\
               a := vec_at([1, 2, 3], cycle % 5)\np := stability_profile(xs, [2, 4])\n";
    for engine in engines_with_none() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        for cycle in 0..8u64 {
            k.put_coordinates(&[cycle]);
            let a = k.pull("a");
            let want_a = if cycle % 5 < 3 {
                Value::U64(cycle % 5 + 1)
            } else {
                Value::None
            };
            assert_eq!(a, want_a, "{engine}, cycle {cycle}");
            assert_eq!(
                k.pull("p.settled_scale"),
                Value::None,
                "{engine}, cycle {cycle}"
            );
            assert_eq!(
                k.pull("p.settled_value"),
                Value::None,
                "{engine}, cycle {cycle}"
            );
            assert_eq!(k.pull("p.n"), u64s(&[2, 4]), "{engine}, cycle {cycle}");
        }
    }
}

/// One kernel evaluates window after window in the storage its state
/// keeps (its working buffers, and on a compiled engine the lists its
/// step publishes), and every evaluation answers what a fresh kernel
/// answers for that window: a settled window, one with no answer, one
/// where no scale settles, one with more scales than before and one with
/// fewer, on every engine and provenance mode, and on pure native for
/// each window that has no `None`. With a function reducer, a window
/// whose buckets it answers `None` for has no answer, and the next one
/// answers in full.
#[test]
fn a_kernel_reusing_its_storage_answers_what_a_fresh_one_does() {
    let steady: Vec<f64> = (0..32).map(|i| 10.0 + (i % 3) as f64 * 0.01).collect();
    let ramp: Vec<f64> = (0..32).map(|i| i as f64).collect();
    let windows: [(&[f64], &[u64]); 6] = [
        (&steady, &[4, 8, 16, 32]),
        (&[], &[4, 8]),
        (&ramp, &[4, 8, 16, 32]),
        (&steady[..20], &[2, 4, 8, 16, 18, 20]),
        (&steady, &[8]),
        (&ramp[..9], &[4, 8]),
    ];
    for args in [
        "xs, sc",
        "xs, sc, buckets: 2, reducer: \"p90\", min_samples: 2",
    ] {
        let src = program(args);
        for engine in every_engine() {
            let pure = matches!(engine, Engine::PureNative(_));
            let mut k = compile(&src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
            k.set_input("ts", i64s(&[])).unwrap();
            for (round, (xs, sc)) in windows.iter().enumerate() {
                let want = members(Engine::Interpreter(JitMode::Off), args, xs, &[], sc);
                if pure && want.contains(&Value::None) {
                    continue;
                }
                k.set_input("xs", f64s(xs)).unwrap();
                k.set_input("sc", u64s(sc)).unwrap();
                let got: Vec<Value> = MEMBERS.iter().map(|m| k.pull(&format!("p.{m}"))).collect();
                assert_eq!(got, want, "{engine}, window {round}: {args}");
            }
        }
    }

    let src = "extern xs: vec_f64\nextern sc: vec_u64\n\
               long_sum(v: vec_f64) -> (s: f64) := {\n  s := value_if(vec_len(v) > 2, vec_sum_f64(v))\n}\n\
               p := stability_profile(xs, sc, buckets: 2, reducer: long_sum, min_samples: 2)\n";
    for engine in engines_with_none() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.set_input("sc", u64s(&[6])).unwrap();
        // Buckets of 3 and 3, then of 2 and 2 (both skipped: no
        // answer), then of 3 and 3 again.
        for (xs, answer) in [
            (&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..], Some(15.0)),
            (&[1.0, 2.0, 3.0, 4.0][..], None),
            (&[2.0, 2.0, 2.0, 3.0, 3.0, 3.0][..], Some(9.0)),
        ] {
            k.set_input("xs", f64s(xs)).unwrap();
            let (n, max) = match answer {
                Some(max) => (u64s(&[2]), f64s(&[max])),
                None => (Value::None, Value::None),
            };
            assert_eq!(k.pull("p.n"), n, "{engine}: {xs:?}");
            assert_eq!(k.pull("p.max"), max, "{engine}: {xs:?}");
        }
    }
}

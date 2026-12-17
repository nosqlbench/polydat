// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A windowed stability rule written as the natural expression a host
//! asks for (issue #3), on every engine and provenance mode, against
//! the rule computed in Rust.
//!
//! The host samples a rate, cuts the trailing window it means, and asks
//! whether the window has settled. The rule takes a window whose length
//! is computed per cycle (`vec_tail`, `vec_last`), a scale list made of
//! a value computed per cycle (`[n]`, polydat_grammar.md §2.5), and the
//! profile's members zipped with a list literal in a fold source
//! (`for (s, c, k) in (p.stable, p.center, [6, 12, …])`,
//! comprehension_forms.md §3.3), folded by `any_of`. No node of the
//! rule's own is involved: each piece is a general facility.
//!
//! The list a literal makes per cycle and the slice a window is cut by
//! allocate nothing per cycle on a compiled engine once warm, and the
//! interpreter's slice borrows its list; the allocator counts here, so
//! this file is a test binary of its own.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use polydat::ast::{SliceArc, Value};
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The system allocator, counting the allocations of the thread that
/// asks for them.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: every call is forwarded to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations() -> u64 {
    ALLOCATIONS.with(Cell::get)
}

/// Every engine, in every provenance mode it has: the interpreter with
/// each cone mode, the closure tier in all four modes, native in all but
/// push alone, and pure native in raw and push-pull.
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

/// The rule as the issue writes it, in the syntax polydat has: the
/// window's length is the samples a round of `round` events takes at
/// the newest rate, at least 6 and at most every sample; the window is
/// the last `n` samples, profiled at the one scale `n` in 6 buckets;
/// it has settled when that scale has. The variant keeps fixed scales
/// and qualifies each by its own condition, a scale's centre times its
/// span holding at least a round. `rates` is the host's cut, oldest
/// first; `margin` is a constant of the profile, so the rule takes it
/// as one.
const PROGRAM: &str = r#"input cycle: u64
extern rates: vec_f64 = [1.0]
extern step_s: f64 = 2.0
extern round: f64 = 150.0

settled(rates: vec_f64, step_s: f64, round: f64, margin: f64) -> (ok: bool) := {
    n  := min(max(ceil_u64(round / (step_s * vec_last(rates))), 6), vec_len(rates))
    p  := stability_profile(vec_tail(rates, n), [n], buckets: 6, margin: margin)
    ok := has_value(p.settled_scale)
}

qualifies(s: bool, c: f64, k: u64, step_s: f64, round: f64) -> (ok: bool) := {
    ok := s && c * step_s * k >= round
}

ok := settled(rates, step_s, round, 0.05)
n := min(max(ceil_u64(round / (step_s * vec_last(rates))), 6), vec_len(rates))
window := rates[vec_len(rates) - n..]
p := stability_profile(rates, [6, 12, 24, 48, 120], buckets: 6, margin: 0.05)
any := any_of(for (s, c, k) in (p.stable, p.center, [6, 12, 24, 48, 120]),
              map: qualifies(_, _, _, step_s: step_s, round: round))
first := p.stable[0]
"#;

/// The fixed scales of the variant.
const SCALES: [u64; 5] = [6, 12, 24, 48, 120];

/// One scale's statistics, as `stability_profile` takes them over a
/// window of `elements` in `buckets` equal runs reduced by their mean
/// (library_catalog.md, "Stability over several scales"): the bucket
/// means' median, and whether the scale is stable under `margin`, its
/// spread and drift within `margin` of the median (or 1.0, the floor).
fn scale_profile(samples: &[f64], scale: u64, buckets: usize, margin: f64) -> (f64, bool) {
    let covered = (scale as usize).min(samples.len());
    let window = &samples[samples.len() - covered..];
    let mut values = Vec::new();
    for k in 0..buckets {
        let lo = k * covered / buckets;
        let hi = (k + 1) * covered / buckets;
        if lo < hi {
            let run = &window[lo..hi];
            values.push(run.iter().sum::<f64>() / run.len() as f64);
        }
    }
    let n = values.len();
    let mut sorted = values.clone();
    sorted.sort_by(f64::total_cmp);
    let center = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    };
    let mean = values.iter().sum::<f64>() / n as f64;
    let stddev = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    let d = center.abs().max(1.0);
    let half = n / 2;
    let drift = if half == 0 {
        0.0
    } else {
        let head = values[..half].iter().sum::<f64>() / half as f64;
        let tail = values[n - half..].iter().sum::<f64>() / half as f64;
        tail - head
    };
    let band = margin * d;
    (center, n >= 4 && stddev <= band && drift.abs() <= band)
}

/// What the program answers for `rates`, computed in Rust: the window's
/// length, whether the window has settled, and whether some fixed scale
/// qualifies. A window shorter than the six buckets has no profile at
/// its one scale (a scale below the bucket count), so it has not
/// settled.
fn expected(rates: &[f64], step_s: f64, round: f64) -> (u64, bool, bool) {
    let last = rates[rates.len() - 1];
    let need = (round / (step_s * last)).ceil() as u64;
    let n = need.max(6).min(rates.len() as u64);
    let window = &rates[rates.len() - n as usize..];
    let settled = n >= 6 && scale_profile(window, n, 6, 0.05).1;
    let any = SCALES.iter().any(|&k| {
        let (center, stable) = scale_profile(rates, k, 6, 0.05);
        stable && center * step_s * k as f64 >= round
    });
    (n, settled, any)
}

/// The windows the host cuts: steady at 10 with a small jitter, a slow
/// ramp, a level that steps up late, a short steady window, one shorter
/// than the six buckets, and a steady window at a rate so low that the
/// round needs every sample.
fn cases() -> Vec<(&'static str, Vec<f64>, f64)> {
    let jitter = |i: usize| [0.0, 0.02, -0.01, 0.01, -0.02, 0.0][i % 6];
    vec![
        (
            "steady",
            (0..150).map(|i| 10.0 + jitter(i)).collect(),
            150.0,
        ),
        ("ramp", (0..150).map(|i| 1.0 + i as f64).collect(), 150.0),
        (
            "late step",
            (0..150)
                .map(|i| if i < 140 { 10.0 } else { 20.0 } + jitter(i))
                .collect(),
            150.0,
        ),
        (
            "late step, long round",
            (0..150)
                .map(|i| if i < 140 { 10.0 } else { 20.0 } + jitter(i))
                .collect(),
            1500.0,
        ),
        ("short", (0..8).map(|i| 4.0 + jitter(i)).collect(), 150.0),
        (
            "fewer than the buckets",
            (0..5).map(|i| 4.0 + jitter(i)).collect(),
            150.0,
        ),
        (
            "slow rate",
            (0..40).map(|i| 0.5 + jitter(i) / 10.0).collect(),
            150.0,
        ),
    ]
}

fn f64s(xs: &[f64]) -> Value {
    Value::VecF64(SliceArc::from_vec(xs.to_vec()))
}

/// The program's answers for `rates` on `engine`: `n`, `ok`, `any`,
/// `first` and the window it cut.
fn answers(engine: Engine, rates: &[f64], round: f64) -> (Value, Value, Value, Value, Value) {
    let mut k = compile(PROGRAM, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
    k.set_input("rates", f64s(rates)).unwrap();
    k.set_input("round", Value::F64(round)).unwrap();
    k.put_coordinates(&[0]);
    (
        k.pull("n"),
        k.pull("ok"),
        k.pull("any"),
        k.pull("first"),
        k.pull("window"),
    )
}

/// The rule and its variant answer what Rust computes, on every engine
/// and in every provenance mode, pure native among them, for every
/// window: the window's length per cycle, the settled verdict at the
/// one computed scale, and the variant's fold over the zipped members
/// and scales. A window that settles nowhere, or is too short for a
/// profile at all, is a `None` the rule asks `has_value` about, which
/// pure native answers from the step's presence slot
/// (engines.md §3.3).
#[test]
fn the_rule_and_its_variant_answer_as_computed_on_every_engine() {
    let mut settled_seen = [false, false];
    let mut any_seen = [false, false];
    for (what, rates, round) in cases() {
        let (n, ok, any) = expected(&rates, 2.0, round);
        settled_seen[usize::from(ok)] = true;
        any_seen[usize::from(any)] = true;
        let first = scale_profile(&rates, 6, 6, 0.05).1;
        let window = f64s(&rates[rates.len() - n as usize..]);
        for engine in engines() {
            assert_eq!(
                answers(engine, &rates, round),
                (
                    Value::U64(n),
                    Value::Bool(ok),
                    Value::Bool(any),
                    Value::Bool(first),
                    window.clone()
                ),
                "{engine}: {what}"
            );
        }
    }
    // The cases reach both verdicts of each rule.
    assert_eq!(settled_seen, [true, true]);
    assert_eq!(any_seen, [true, true]);
}

/// The variant's profile is a named output, so a host can read its
/// members: where it settles at none of its scales, `p.settled_scale`
/// is `None` on every engine that keeps one, and on pure native the
/// read of it fails naming it, the one read that sees the `None`; every
/// other read is served, before it and after it.
#[test]
fn a_named_member_that_is_none_fails_only_its_own_read_on_pure_native() {
    // A rate that grows by a tenth each step: steady at no scale.
    let rates: Vec<f64> = (0..40).map(|i| 10.0 * 1.1f64.powi(i)).collect();
    let (_, ok, any) = expected(&rates, 2.0, 150.0);
    let first = scale_profile(&rates, 6, 6, 0.05).1;
    // No fixed scale of the ramp is stable.
    assert!(SCALES.iter().all(|&k| !scale_profile(&rates, k, 6, 0.05).1));
    for engine in engines() {
        let mut k = compile(PROGRAM, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.set_input("rates", f64s(&rates)).unwrap();
        k.put_coordinates(&[0]);
        assert_eq!(k.pull("ok"), Value::Bool(ok), "{engine}");
        assert_eq!(k.pull("any"), Value::Bool(any), "{engine}");
        if matches!(engine, Engine::PureNative(_)) {
            let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                k.pull("p.settled_scale")
            }))
            .expect_err("pure native cannot carry a None to a host");
            let text = failure
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(
                text.starts_with(
                    "`p.settled_scale` is None: stability_profile's `settled_scale` answered \
                     None, and the pure native tier cannot carry a `None` to a host: every \
                     step is native code and there is no closure to keep one. Read it \
                     through `has_value` or `default_or`, which this tier answers, or run \
                     this program on `native`, which answers None here as the interpreter \
                     does (docs/design/engines.md §3.3)"
                ),
                "{engine}: {text}"
            );
        } else {
            assert_eq!(k.pull("p.settled_scale"), Value::None, "{engine}");
        }
        assert_eq!(k.pull("first"), Value::Bool(first), "{engine}");
        assert_eq!(k.pull("any"), Value::Bool(any), "{engine}");
    }
}

/// The allocations of `reads` reads of `out` on `k`, each after a put
/// of a new cycle, once the kernel has run every cycle shape.
fn allocations_per_reads(k: &mut dyn Kernel, reads: u64) -> u64 {
    for cycle in 0..8u64 {
        k.put_coordinates(&[cycle]);
        k.pull("out");
    }
    let before = allocations();
    for cycle in 8..8 + reads {
        k.put_coordinates(&[cycle]);
        k.pull("out");
    }
    allocations() - before
}

/// A list a literal makes per cycle and a window cut per cycle,
/// each read through a `u64`, so a read allocates nothing itself.
const PER_CYCLE: &[(&str, &str)] = &[
    (
        "a computed list literal",
        "input cycle: u64\nm := cycle % 5\nw := [m, m + 1, 3, m * 2]\nout := vec_at(w, m % 4)\n",
    ),
    (
        "a computed float list literal",
        "input cycle: u64\nx := to_f64(cycle % 7)\nw := [x, 1, x * 0.5]\nout := vec_len(w) + floor_u64(vec_at(w, 2))\n",
    ),
    (
        "a slice",
        "input cycle: u64\nextern rates: vec_f64 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n\
         m := cycle % 4\nw := rates[m..m + 3]\nout := vec_len(w) + floor_u64(vec_at(w, 0))\n",
    ),
    (
        "a tail",
        "input cycle: u64\nextern rates: vec_f64 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]\n\
         w := vec_tail(rates, cycle % 7)\nout := vec_len(w)\n",
    ),
];

/// No list literal made per cycle and no slice allocates per read on
/// the closure tier, native or pure native, in any provenance mode,
/// once its step's storage has held its longest list; the
/// interpreter's slice is a view of its list and allocates nothing
/// either. The interpreter, and the interpreter around a native cone,
/// hand on a list a literal makes as a new shared list, and allocate
/// for it a bounded number of times per read.
#[test]
fn a_list_made_or_cut_per_cycle_allocates_nothing_on_a_compiled_engine() {
    const READS: u64 = 64;
    let engines = engines();
    for (what, src) in PER_CYCLE {
        for &engine in &engines {
            let mut k = compile(src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
            let count = allocations_per_reads(k.as_mut(), READS);
            let cut = what.starts_with("a slice") || what.starts_with("a tail");
            match engine {
                // The interpreter's slice is a view of its list.
                Engine::Interpreter(JitMode::Off) if cut => {
                    assert_eq!(count, 0, "{engine}: {what} allocates per read\n{src}");
                }
                // The interpreter hands on a list a literal makes as a
                // new shared list, and a native cone decodes a list it
                // makes or cuts into one where it hands it to the
                // interpreter (`marshal::decode_output`): its elements,
                // their shared buffer and its owner; the interpreter's list
                // is its elements collected, then shared, four in all.
                Engine::Interpreter(_) => assert!(
                    count <= 4 * READS,
                    "{engine}: {what} allocates {count} times in {READS} reads"
                ),
                _ => assert_eq!(count, 0, "{engine}: {what} allocates per read\n{src}"),
            }
        }
    }
}

/// Every engine answers the per-cycle lists alike, read whole.
#[test]
fn a_list_made_or_cut_per_cycle_answers_alike_on_every_engine() {
    let engines = engines();
    for (what, src) in PER_CYCLE {
        let read = |engine: Engine| -> Vec<(Value, Value)> {
            let mut k = compile(src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
            (0..12u64)
                .map(|cycle| {
                    k.put_coordinates(&[cycle]);
                    (k.pull("w"), k.pull("out"))
                })
                .collect()
        };
        let want = read(Engine::Interpreter(JitMode::Off));
        for &engine in &engines {
            assert_eq!(read(engine), want, "{engine}: {what}");
        }
    }
}

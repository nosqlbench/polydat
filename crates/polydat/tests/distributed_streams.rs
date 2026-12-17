// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Distributed streams (carried_folds.md §3.12, §3.13): a
//! `shared x: stream(T, distributed: true) := []` that every kernel built
//! under the scope folds with an instance of its own, sending what it
//! accumulated, combined, to the kernel it was built under or to the
//! scope, at its commit and its drop. Every test runs on every engine
//! and provenance mode, against the model (`common::stream_model`).

use polydat::ast::{SliceArc, Value};
use polydat::dsl::CompileOptions;
use polydat::kernel::bind_under;
use polydat::kernel::subcontext::{BodyFragment, SourceContext, SubcontextBuilder};
use polydat::{Engine, JitMode, Kernel, Provenance};

use crate::common::stream_model::{DistAcc, Welford};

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

fn engine_kinds() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::PushPull),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Raw));
    }
    all
}

fn compile(src: &str, engine: Engine) -> Box<dyn Kernel> {
    polydat::dsl::compile(src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
}

fn refusal(src: &str) -> String {
    match polydat::dsl::compile(src, &CompileOptions::default()) {
        Ok(_) => panic!("built: {src}"),
        Err(e) => e.to_string(),
    }
}

fn f64s(v: &[f64]) -> Value {
    Value::VecF64(SliceArc::from_vec(v.to_vec()))
}

fn f64_of(v: Value) -> f64 {
    match v {
        Value::F64(x) => x,
        other => panic!("not an f64: {other:?}"),
    }
}

fn u64_of(v: Value) -> u64 {
    match v {
        Value::U64(x) => x,
        other => panic!("not a u64: {other:?}"),
    }
}

const SCOPE: &str = "input cycle: u64\n\
                     shared xs: stream(f64, distributed: true) := []\n\
                     total := fold(for x in xs, f64_add(_, _), 0.0)\n\
                     w := fold(for x in xs, welford_merge, welford_init(), map: welford_of(x))\n\
                     n := stream_count(xs)\n\
                     dropped := stream_dropped(xs)\n";

/// A kernel built under the scope that reads its own instance's total.
const VIEWER: &str = "input cycle: u64\nextern total: f64\nseen := total\n";

fn child_of(parent: &dyn Kernel, src: &str) -> Box<dyn Kernel> {
    let program = compile(src, parent.engine()).into_program();
    bind_under(parent, program, &[]).unwrap_or_else(|e| panic!("{e}"))
}

fn module_of(parent: &dyn Kernel, src: &str) -> Box<dyn Kernel> {
    let mut b = SubcontextBuilder::under(parent);
    b.context(SourceContext::new("op"));
    b.body(BodyFragment::PolydatSource(src.to_string()));
    let module = b.finalize().unwrap_or_else(|e| panic!("{e:?}"));
    module
        .instantiate_under(parent, parent.engine(), &[])
        .unwrap_or_else(|e| panic!("{e:?}"))
}

/// The scope's totals, against the model's accumulation, bit for bit.
fn check(k: &mut dyn Kernel, want: DistAcc, what: &str) {
    assert_eq!(
        f64_of(k.pull("total")).to_bits(),
        want.sum.to_bits(),
        "{what}: total"
    );
    assert_eq!(u64_of(k.pull("w.n")), want.w.n, "{what}: w.n");
    assert_eq!(
        f64_of(k.pull("w.mean")).to_bits(),
        want.w.mean.to_bits(),
        "{what}: w.mean"
    );
    assert_eq!(
        f64_of(k.pull("w.m2")).to_bits(),
        want.w.m2.to_bits(),
        "{what}: w.m2"
    );
    assert_eq!(u64_of(k.pull("n")), want.n, "{what}: n");
}

/// The sum and the Welford at three levels: the scope, two kernels built
/// under it (a bound child and a scope module), and one built under the
/// first. Each folds its own elements; a commit sends the accumulation up
/// one level, combined with what the level below sent; a drop sends it
/// unopened. The scope, a fork of it and each kernel's own view answer
/// the model.
#[test]
fn the_sum_and_the_welford_at_three_levels() {
    for engine in engines() {
        let what = format!("{engine}");
        let mut scope = compile(SCOPE, engine);
        let mut fork = scope.fork();
        let mut c1 = child_of(scope.as_ref(), VIEWER);
        let c2 = module_of(scope.as_ref(), VIEWER);
        let mut g = child_of(c1.as_ref(), VIEWER);
        let mut root = DistAcc::EMPTY;
        // The scope's own appends combine at once.
        scope.append("xs", f64s(&[0.5])).unwrap();
        root = root.combine(DistAcc::EMPTY.lift(&[0.5]));
        check(fork.as_mut(), root, &format!("{what}: the scope's own"));
        // The grandchild accumulates and commits to its parent's instance.
        g.append("xs", f64s(&[4.0, 0.1])).unwrap();
        let g_acc = DistAcc::EMPTY.lift(&[4.0, 0.1]);
        assert_eq!(
            f64_of(g.pull("seen")),
            g_acc.sum,
            "{what}: the grandchild's view"
        );
        g.commit_write_throughs().unwrap();
        check(scope.as_mut(), root, &format!("{what}: not past the child"));
        c1.append("xs", f64s(&[2.0, 3.0])).unwrap();
        let mut c1_acc = DistAcc::EMPTY.lift(&[2.0, 3.0]);
        assert_eq!(
            f64_of(c1.pull("seen")),
            c1_acc.sum,
            "{what}: the child's view"
        );
        c1.commit_write_throughs().unwrap();
        c1_acc = c1_acc.combine(g_acc);
        root = root.combine(c1_acc);
        check(fork.as_mut(), root, &format!("{what}: the child's commit"));
        assert_eq!(
            f64_of(c1.pull("seen")),
            c1_acc.sum,
            "{what}: the child's view holds its subtree"
        );
        // The module appends and is dropped: the next read applies it.
        let mut c2 = c2;
        c2.append("xs", f64s(&[1e16, 7.0])).unwrap();
        drop(c2);
        root = root.combine(DistAcc::EMPTY.lift(&[1e16, 7.0]));
        check(scope.as_mut(), root, &format!("{what}: the module's drop"));
        // The grandchild's next contribution, then the child's drop,
        // which sends what waited in it unopened.
        g.append("xs", f64s(&[9.0])).unwrap();
        g.commit_write_throughs().unwrap();
        c1.append("xs", f64s(&[0.25])).unwrap();
        drop(c1);
        root = root.combine(DistAcc::EMPTY.lift(&[9.0]));
        root = root.combine(DistAcc::EMPTY.lift(&[0.25]));
        check(fork.as_mut(), root, &format!("{what}: the child's drop"));
        // The grandchild outlives its parent: its publish goes on to the
        // scope.
        g.append("xs", f64s(&[3.0])).unwrap();
        g.commit_write_throughs().unwrap();
        root = root.combine(DistAcc::EMPTY.lift(&[3.0]));
        check(
            scope.as_mut(),
            root,
            &format!("{what}: past a dropped parent"),
        );
        // The scope ends the stream; a later drop is counted.
        scope.end_stream("xs").unwrap();
        g.append("xs", f64s(&[1.0])).unwrap();
        assert!(g.commit_write_throughs().is_err(), "{what}");
        drop(g);
        check(scope.as_mut(), root, &format!("{what}: after the end"));
        assert_eq!(scope.pull("dropped"), Value::U64(1), "{what}");
    }
}

/// A sub-kernel that declares its own `xs` opts out: it and the kernels
/// under it write that one, and the scope's is not reached.
#[test]
fn a_kernel_that_declares_the_name_opts_out() {
    let own = "input cycle: u64\nshared xs: stream(f64, distributed: true) := []\n\
               mine := fold(for x in xs, f64_add(_, _), 0.0)\n";
    for engine in engines() {
        let mut scope = compile(SCOPE, engine);
        let mut child = child_of(scope.as_ref(), own);
        let mut g = child_of(child.as_ref(), "input cycle: u64\n");
        g.append("xs", f64s(&[2.0])).unwrap();
        g.commit_write_throughs().unwrap();
        child.append("xs", f64s(&[1.0])).unwrap();
        assert_eq!(child.pull("mine"), Value::F64(3.0), "{engine}");
        assert_eq!(scope.pull("total"), Value::F64(0.0), "{engine}");
    }
}

/// What a distributed stream refuses at build: a step that does not
/// combine two accumulators, a window, a segment, a zip, a non-`shared`
/// distributed stream, and `keep:`.
#[test]
fn what_a_distributed_stream_refuses() {
    let head = "input cycle: u64\nshared xs: stream(f64, distributed: true) := []\n";
    let msg = refusal(&format!(
        "{head}w := fold(for x in xs, welford_step, welford_init())\n"
    ));
    assert!(msg.contains("combine"), "{msg}");
    let msg = refusal(&format!(
        "{head}e := fold(for x in xs, ewma_step(0.5, _, _), ewma(0, 0.0))\n"
    ));
    assert!(msg.contains("combine"), "{msg}");
    let msg = refusal(&format!(
        "{head}w := fold(for x in xs, f64_add(_, _), 0.0, last: 1)\n"
    ));
    assert!(msg.contains("`last:`"), "{msg}");
    let msg = refusal(&format!(
        "{head}w := fold(for x in xs, f64_add(_, _), 0.0, split: n == 2, keep: 2)\n"
    ));
    assert!(msg.contains("`split:`"), "{msg}");
    let msg = refusal("input cycle: u64\nextern xs: stream(f64, distributed: true)\n");
    assert!(msg.contains("`shared` stream's"), "{msg}");
    let msg =
        refusal("input cycle: u64\nshared xs: stream(f64, keep: 4, distributed: true) := []\n");
    assert!(msg.contains("keeps no element"), "{msg}");
    let msg = refusal(&format!(
        "{head}shared ys: stream(f64) := []\n\
         z := fold(for (x, y) in (xs, ys), f64_add(_, _), 0.0, map: x)\n"
    ));
    assert!(msg.contains("alone"), "{msg}");
}

/// The standard library's lifts and combines, over one stream: the sum
/// by Kahan, the minimum and the maximum, each against the plain fold of
/// the same elements in one kernel.
#[test]
fn the_merges_of_the_standard_library() {
    let src = "input cycle: u64\n\
               shared xs: stream(f64, distributed: true) := []\n\
               k := fold(for x in xs, kahan_merge, kahan(0.0, 0.0), map: kahan_of(_))\n\
               lo := fold(for x in xs, min_merge, extremum(0, 0.0), map: extremum_of(_))\n\
               hi := fold(for x in xs, max_merge, extremum(0, 0.0), map: extremum_of(_))\n\
               w := fold(for x in xs, welford_merge, welford_init(), map: welford_of(_))\n";
    for engine in engines() {
        let mut scope = compile(src, engine);
        let mut a = scope.fork();
        let mut b = child_of(scope.as_ref(), "input cycle: u64\n");
        a.append("xs", f64s(&[3.0, -1.5])).unwrap();
        b.append("xs", f64s(&[2.0, 8.0, 0.5])).unwrap();
        a.commit_write_throughs().unwrap();
        b.commit_write_throughs().unwrap();
        assert_eq!(scope.pull("lo.m"), Value::F64(-1.5), "{engine}");
        assert_eq!(scope.pull("hi.m"), Value::F64(8.0), "{engine}");
        assert_eq!(scope.pull("lo.n"), Value::U64(5), "{engine}");
        assert_eq!(scope.pull("k.sum"), Value::F64(12.0), "{engine}");
        let w = Welford::EMPTY
            .lifted(&[3.0, -1.5])
            .merge(Welford::EMPTY.lifted(&[2.0, 8.0, 0.5]));
        assert_eq!(
            f64_of(scope.pull("w.mean")).to_bits(),
            w.mean.to_bits(),
            "{engine}"
        );
        // The accumulator of no sample leaves the other as it is.
        let one = Welford {
            n: 3,
            mean: 0.1,
            m2: 0.7,
        };
        assert_eq!(Welford::EMPTY.merge(one), one);
        assert_eq!(one.merge(Welford::EMPTY), one);
    }
}

/// The fiber shape (carried_folds.md §3.13) over a distributed stream:
/// N fibers, forks of the scope, each building per-op children under it
/// with `instantiate_under`, each child accumulating locally and
/// publishing at its commit or drop, on real threads; a long-lived
/// activation-scope fork reading the live total as a stop predicate
/// would; the scope ending the stream at its exit. The integer-valued
/// sum is exact, the Welford within reordering error.
#[test]
fn the_fiber_shape_over_a_distributed_stream() {
    let src = "input cycle: u64\n\
               shared xs: stream(f64, distributed: true) := []\n\
               total := fold(for x in xs, f64_add(_, _), 0.0)\n\
               w := fold(for x in xs, welford_merge, welford_init(), map: welford_of(x))\n\
               n := stream_count(xs)\n\
               stop := total >= 2000.0\n";
    const FIBERS: usize = 4;
    for engine in engine_kinds() {
        for run in 0..3u64 {
            let mut scope = compile(src, engine);
            let module = {
                let mut b = SubcontextBuilder::under(scope.as_ref());
                b.context(SourceContext::new("op"));
                b.body(BodyFragment::PolydatSource(
                    "input cycle: u64\n".to_string(),
                ));
                std::sync::Arc::new(b.finalize().unwrap_or_else(|e| panic!("{e:?}")))
            };
            let mut activation = scope.fork();
            let fibers: Vec<Box<dyn Kernel>> = (0..FIBERS).map(|_| scope.fork()).collect();
            let stopped = std::sync::atomic::AtomicBool::new(false);
            let appended = std::sync::atomic::AtomicU64::new(0);
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (f, fiber) in fibers.into_iter().enumerate() {
                    let module = module.clone();
                    let stopped = &stopped;
                    let appended = &appended;
                    handles.push(s.spawn(move || {
                        let mut cycles = 0u64;
                        while !stopped.load(std::sync::atomic::Ordering::Acquire) {
                            let mut op = module
                                .instantiate_under(fiber.as_ref(), fiber.engine(), &[])
                                .unwrap();
                            let x = ((f as u64 + cycles + run) % 5 + 1) as f64;
                            op.append("xs", f64s(&[x, x])).unwrap();
                            appended.fetch_add(2 * x as u64, std::sync::atomic::Ordering::Relaxed);
                            if cycles.is_multiple_of(2) {
                                op.commit_write_throughs().unwrap();
                            }
                            cycles += 1;
                            assert!(cycles < 200_000, "{engine}: the stop never held");
                        }
                    }));
                }
                while activation.pull("stop") != Value::Bool(true) {
                    std::thread::yield_now();
                }
                stopped.store(true, std::sync::atomic::Ordering::Release);
                for h in handles {
                    h.join().unwrap();
                }
            });
            let total = f64_of(scope.pull("total"));
            let want = appended.load(std::sync::atomic::Ordering::Relaxed) as f64;
            assert_eq!(total, want, "{engine}: run {run}: every element once");
            let n = u64_of(scope.pull("n"));
            let mean = f64_of(scope.pull("w.mean"));
            assert!(
                ((mean - want / n as f64) / (want / n as f64)).abs() < 1e-12,
                "{engine}: run {run}: {mean}"
            );
            scope.end_stream("xs").unwrap();
            assert_eq!(activation.pull("stop"), Value::Bool(true), "{engine}");
        }
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A child's segmented fold feeding its parent's `shared` stream
//! (carried_folds.md §3.11.6): a kernel built under a scope that declares
//! `shared samples: stream(T, …) := []` and binds `samples := fold(for x
//! in local, …, split: …)` contributes its closed segments' products as
//! elements of the scope's `samples`, each to its outbox as it closes,
//! published at its commit and at its drop; the end of its scope (its
//! drop, `release_child`) contributes its open segment, if it holds an
//! element, as an append of the accumulator already computed. Every
//! script is replayed against the model (`common::stream_model`), on
//! every engine and provenance mode, and on real threads.

use crate::common::stream_model::{Feeder, SharedModel};
use polydat::ast::{SliceArc, Value};
use polydat::dsl::compile::{CompileOptions, compile as compile_dsl};
use polydat::kernel::bind_under;
use polydat::kernel::subcontext::{
    BodyFragment, ChildName, SourceContext, SubcontextBuilder, wrap_root_kernel,
};
use polydat::{Engine, JitMode, Kernel, Provenance};

fn engines() -> Vec<Engine> {
    crate::streams::engines()
}

/// One engine of each kind, for the threaded tests.
fn engine_kinds() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::PushPull),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

fn compile(src: &str, engine: Engine) -> Box<dyn Kernel> {
    compile_dsl(src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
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

/// The scope: a `shared` stream of sums, its total and count, its
/// pairs (a cascade over what the children sent), the contributions
/// discarded after its end, and the kept list.
const SCOPE: &str = "input cycle: u64\n\
                     shared samples: stream(f64, keep: 64) := []\n\
                     total := fold(for x in samples, f64_add(_, _), 0.0)\n\
                     n := stream_count(samples)\n\
                     pairs := fold(for x in samples, f64_add(_, _), 0.0, split: n == 2, keep: 64)\n\
                     closed := stream_count(pairs)\n\
                     dropped := stream_dropped(samples)\n\
                     kept := samples\n";

/// A child whose host appends to a stream of its own: its sums of three
/// are the elements it contributes to the scope's `samples`.
const FEEDER: &str = "input cycle: u64\n\
                      extern local: stream(f64, keep: 4)\n\
                      samples := fold(for x in local, f64_add(_, _), 0.0, split: n == 3)\n";

/// A child of `src` bound under `parent` on `parent`'s engine.
fn child_of(parent: &dyn Kernel, src: &str) -> Box<dyn Kernel> {
    let program = compile(src, parent.engine()).into_program();
    bind_under(parent, program, &[]).unwrap_or_else(|e| panic!("{e}"))
}

/// A scope module of `src` instantiated under `parent`.
fn module_of(parent: &dyn Kernel, src: &str) -> Box<dyn Kernel> {
    let mut b = SubcontextBuilder::under(parent);
    b.context(SourceContext::new("op"));
    b.body(BodyFragment::PolydatSource(src.to_string()));
    let module = b.finalize().unwrap_or_else(|e| panic!("{e:?}"));
    module
        .instantiate_under(parent, parent.engine(), &[])
        .unwrap_or_else(|e| panic!("{e:?}"))
}

/// The scope's outputs against `model`, read on `k`.
fn check(k: &mut dyn Kernel, model: &mut SharedModel, what: &str) {
    model.read();
    assert_eq!(f64_of(k.pull("total")), model.total(), "{what}: total");
    assert_eq!(u64_of(k.pull("n")), model.count(), "{what}: count");
    assert_eq!(
        u64_of(k.pull("closed")),
        model.segments(2).len() as u64,
        "{what}: pairs"
    );
    assert_eq!(k.pull("kept"), f64s(&model.kept(64)), "{what}: kept");
    assert_eq!(u64_of(k.pull("dropped")), model.dropped, "{what}: dropped");
}

/// Every order of `0..n`.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for rest in permutations(n - 1) {
        for at in 0..=rest.len() {
            let mut p = rest.clone();
            p.insert(at, n - 1);
            out.push(p);
        }
    }
    out
}

/// One, two and three children feed the scope, each appending in
/// batches that close segments and leave one open; their commits come
/// in every order, and their drops close what is open. The scope's
/// total, count, kept list and pairs (a cascade over what the children
/// sent) answer the model after every step.
#[test]
fn children_in_every_commit_order_answer_the_model() {
    for engine in engines() {
        for children in 1..=3usize {
            for order in permutations(children) {
                let what = format!("{engine}: {children} children, order {order:?}");
                let mut scope = compile(SCOPE, engine);
                let mut model = SharedModel::default();
                let names: Vec<String> = (0..children).map(|c| format!("c{c}")).collect();
                let mut kernels: Vec<Option<Box<dyn Kernel>>> = Vec::new();
                let mut feeders: Vec<Feeder> = Vec::new();
                for c in 0..children {
                    kernels.push(Some(child_of(scope.as_ref(), FEEDER)));
                    feeders.push(Feeder::new(3));
                    let base = (c as f64 + 1.0) * 100.0;
                    let batch: Vec<f64> = (0..(4 + c)).map(|i| base + i as f64).collect();
                    kernels[c]
                        .as_mut()
                        .unwrap()
                        .append("local", f64s(&batch))
                        .unwrap();
                    model.feed(&names[c], &mut feeders[c], &batch);
                }
                check(
                    scope.as_mut(),
                    &mut model,
                    &format!("{what}: before a commit"),
                );
                for &c in &order {
                    kernels[c]
                        .as_mut()
                        .unwrap()
                        .commit_write_throughs()
                        .unwrap();
                    model.commit(&names[c]).unwrap();
                    check(scope.as_mut(), &mut model, &format!("{what}: commit c{c}"));
                }
                // More appends, then the drops in the order given: each
                // open segment holding an element arrives as a final
                // product, and nothing is delivered twice.
                for &c in &order {
                    let batch = [1.0 + c as f64, 2.0];
                    kernels[c]
                        .as_mut()
                        .unwrap()
                        .append("local", f64s(&batch))
                        .unwrap();
                    model.feed(&names[c], &mut feeders[c], &batch);
                }
                for &c in order.iter().rev() {
                    drop(kernels[c].take());
                    model.end_feeder(&names[c], &mut feeders[c]);
                    model.drop_writer(&names[c]);
                    check(scope.as_mut(), &mut model, &format!("{what}: drop c{c}"));
                }
            }
        }
    }
}

/// A child dropped mid-segment contributes its open segment as a final
/// product; one dropped with an empty open segment (its last element
/// closed a segment the drop already holds) contributes nothing more;
/// and one whose open segment holds nothing at all contributes nothing.
#[test]
fn a_drop_contributes_the_open_segment_when_it_holds_an_element() {
    for engine in engines() {
        let mut scope = compile(SCOPE, engine);
        // Mid-segment: [1, 2, 3] closes, [4] is open.
        let mut a = child_of(scope.as_ref(), FEEDER);
        a.append("local", f64s(&[1.0, 2.0, 3.0, 4.0])).unwrap();
        drop(a);
        assert_eq!(scope.pull("kept"), f64s(&[6.0, 4.0]), "{engine}");
        // An open segment that holds nothing: nothing was appended.
        let b = child_of(scope.as_ref(), FEEDER);
        drop(b);
        assert_eq!(u64_of(scope.pull("n")), 2, "{engine}");
        // Its end closed the last segment at the commit; the drop has
        // nothing left open.
        let mut c = child_of(scope.as_ref(), FEEDER);
        c.append("local", f64s(&[5.0, 6.0])).unwrap();
        c.end_stream("local").unwrap();
        c.commit_write_throughs().unwrap();
        assert_eq!(scope.pull("kept"), f64s(&[6.0, 4.0, 11.0]), "{engine}");
        drop(c);
        assert_eq!(u64_of(scope.pull("n")), 3, "{engine}");
        assert_eq!(f64_of(scope.pull("total")), 21.0, "{engine}");
    }
}

/// After the owner ends the stream, a feeding child's commit is refused,
/// naming the stream, and its drop is discarded and counted.
#[test]
fn after_the_owners_end_a_commit_is_refused_and_a_drop_counted() {
    for engine in engines() {
        let mut scope = compile(SCOPE, engine);
        let mut model = SharedModel::default();
        let mut feeder = Feeder::new(3);
        let mut a = child_of(scope.as_ref(), FEEDER);
        a.append("local", f64s(&[1.0, 2.0, 3.0, 4.0])).unwrap();
        model.feed("a", &mut feeder, &[1.0, 2.0, 3.0, 4.0]);
        a.commit_write_throughs().unwrap();
        model.commit("a").unwrap();
        scope.end_stream("samples").unwrap();
        model.end();
        // [4, 5, 6] closes at 7, which stays open.
        a.append("local", f64s(&[5.0, 6.0, 7.0])).unwrap();
        model.feed("a", &mut feeder, &[5.0, 6.0, 7.0]);
        let refused = a.commit_write_throughs().unwrap_err();
        assert!(
            refused.to_string().contains("samples"),
            "{engine}: {refused}"
        );
        assert!(model.commit("a").is_err());
        drop(a);
        model.end_feeder("a", &mut feeder);
        model.drop_writer("a");
        check(
            scope.as_mut(),
            &mut model,
            &format!("{engine}: after the end"),
        );
        assert_eq!(model.dropped, 1, "{engine}");
    }
}

/// Every construction path feeds: `bind_under`, `instantiate_under`,
/// `spawn`, and a grandchild through a middle kernel that declares
/// nothing; and `release_child` contributes the released child's open
/// segment as its drop would, once.
#[test]
fn every_construction_path_feeds_the_scope() {
    for engine in engines() {
        let mut scope = compile(SCOPE, engine);
        let mut bound = child_of(scope.as_ref(), FEEDER);
        let mut module = module_of(scope.as_ref(), FEEDER);
        let middle = child_of(scope.as_ref(), "input cycle: u64\n");
        let mut grandchild = child_of(middle.as_ref(), FEEDER);
        for (k, base) in [
            (&mut bound, 10.0),
            (&mut module, 20.0),
            (&mut grandchild, 30.0),
        ] {
            k.append("local", f64s(&[base, base, base, 1.0])).unwrap();
            k.commit_write_throughs().unwrap();
        }
        assert_eq!(scope.pull("kept"), f64s(&[30.0, 60.0, 90.0]), "{engine}");
        drop(bound);
        drop(module);
        drop(grandchild);
        assert_eq!(
            scope.pull("kept"),
            f64s(&[30.0, 60.0, 90.0, 1.0, 1.0, 1.0]),
            "{engine}"
        );

        let root = wrap_root_kernel(compile(SCOPE, engine), "root");
        let module = {
            let parent = root.lock_inner();
            let mut b = SubcontextBuilder::under(parent.as_ref());
            b.context(SourceContext::new("feed"));
            b.body(BodyFragment::PolydatSource(FEEDER.to_string()));
            b.finalize().unwrap_or_else(|e| panic!("{e:?}"))
        };
        let name = ChildName::from_segments(["feed".to_string()]);
        let spawned = root.spawn(name.clone(), module).unwrap();
        spawned
            .lock_inner()
            .append("local", f64s(&[1.0, 2.0, 3.0, 4.0, 5.0]))
            .unwrap();
        spawned.commit_write_throughs().unwrap();
        root.release_child(&name);
        let kept = root.lock_inner().pull("kept");
        assert_eq!(kept, f64s(&[6.0, 9.0]), "{engine}: spawn and release");
        spawned.commit_write_throughs().unwrap();
        drop(spawned);
        let kept = root.lock_inner().pull("kept");
        assert_eq!(kept, f64s(&[6.0, 9.0]), "{engine}: once");
    }
}

/// A fork of a feeding child copies its own stream and its closed
/// products, and starts with an empty outbox; the open segment at the
/// fork is the original's to contribute, so the fork's own segment
/// starts again at its first write, and a fork dropped before one
/// contributes nothing: every element arrives once.
#[test]
fn a_fork_of_a_feeding_child_delivers_nothing_twice() {
    for engine in engines() {
        let mut scope = compile(SCOPE, engine);
        let mut a = child_of(scope.as_ref(), FEEDER);
        a.append("local", f64s(&[1.0, 2.0, 3.0, 4.0])).unwrap();
        let idle = a.fork();
        let mut f = a.fork();
        drop(idle);
        f.append("local", f64s(&[10.0, 20.0])).unwrap();
        a.append("local", f64s(&[5.0])).unwrap();
        drop(f);
        drop(a);
        // `a`: [1, 2, 3] closed, [4, 5] open at its drop; the fork: [10, 20]
        // open at its drop.
        let total = f64_of(scope.pull("total"));
        assert_eq!(total, 6.0 + 9.0 + 30.0, "{engine}");
        assert_eq!(u64_of(scope.pull("n")), 3, "{engine}");
    }
}

/// The child's stream may be a product stream of its own (a wire): its
/// segmented fold over its phases feeds the scope. At a drop, the open
/// segment of the fold that feeds is contributed as it stands; the open
/// segment of the phases below it is not folded into it, since that
/// would run the step.
#[test]
fn a_cascade_in_the_child_feeds_its_last_level() {
    let child = "input cycle: u64\n\
                 extern raw: stream(f64, keep: 4)\n\
                 phases := fold(for x in raw, f64_add(_, _), 0.0, split: n == 2, keep: 4)\n\
                 samples := fold(for p in phases, f64_add(_, _), 0.0, split: n == 2)\n";
    for engine in engines() {
        let mut scope = compile(SCOPE, engine);
        let mut c = child_of(scope.as_ref(), child);
        // Phases: [1, 2], [3, 4], [5, 6] closed, [7] open; samples: [3, 7]
        // closed, [11] open.
        c.append("raw", f64s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))
            .unwrap();
        c.commit_write_throughs().unwrap();
        assert_eq!(scope.pull("kept"), f64s(&[10.0]), "{engine}");
        drop(c);
        assert_eq!(scope.pull("kept"), f64s(&[10.0, 11.0]), "{engine}");
    }
}

/// A product that is not of the stream's element type is refused at the
/// binding, and at a module's build, naming both types; so is a fold
/// that feeds a distributed stream, whose folds would run at a drop.
#[test]
fn what_a_feeding_child_refuses() {
    let records = "input cycle: u64\n\
                   extern local: stream(f64, keep: 4)\n\
                   samples := fold(for x in local, welford_step, welford_init(), split: n == 3)\n";
    for engine in engines() {
        let scope = compile(SCOPE, engine);
        let program = compile(records, engine).into_program();
        let e = bind_under(scope.as_ref(), program, &[])
            .err()
            .expect("a Welford product is no f64")
            .to_string();
        assert!(
            e.contains("samples") && e.contains("f64") && e.contains("mean"),
            "{e}"
        );
        let mut b = SubcontextBuilder::under(scope.as_ref());
        b.context(SourceContext::new("op"));
        b.body(BodyFragment::PolydatSource(records.to_string()));
        let Err(e) = b.finalize() else {
            panic!("{engine}: refused at build")
        };
        let e = format!("{e:?}");
        assert!(e.contains("samples") && e.contains("mean"), "{e}");

        let dist = compile(
            "input cycle: u64\nshared samples: stream(f64, distributed: true) := []\n\
             total := fold(for x in samples, f64_add(_, _), 0.0)\n",
            engine,
        );
        let program = compile(FEEDER, engine).into_program();
        let e = bind_under(dist.as_ref(), program, &[])
            .err()
            .expect("a distributed stream is not fed")
            .to_string();
        assert!(e.contains("distributed"), "{e}");
    }
}

/// On real threads, children built under forks of the scope feed it and
/// commit or drop in an order the threads decide: the sum of integers
/// is exact, every element arrives once, and a reader on another thread
/// sees a total that only grows.
#[test]
fn threads_feed_exactly_once() {
    const FIBERS: u64 = 4;
    const ROUNDS: u64 = 30;
    for engine in engine_kinds() {
        for run in 0..3u64 {
            let scope = compile(SCOPE, engine);
            let fibers: Vec<Box<dyn Kernel>> = (0..FIBERS).map(|_| scope.fork()).collect();
            let mut reader = scope.fork();
            let done = std::sync::atomic::AtomicBool::new(false);
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (f, fiber) in fibers.into_iter().enumerate() {
                    handles.push(s.spawn(move || {
                        let f = f as u64;
                        for r in 0..ROUNDS {
                            let mut op = if (f + r).is_multiple_of(2) {
                                child_of(fiber.as_ref(), FEEDER)
                            } else {
                                module_of(fiber.as_ref(), FEEDER)
                            };
                            let x = (1 + f * 100 + r) as f64;
                            op.append("local", f64s(&[x, x, x, x, x])).unwrap();
                            match (f + r + run) % 3 {
                                0 => op.commit_write_throughs().unwrap(),
                                1 => drop(op),
                                _ => {
                                    op.commit_write_throughs().unwrap();
                                    op.append("local", f64s(&[x])).unwrap();
                                    op.commit_write_throughs().unwrap();
                                }
                            }
                        }
                    }));
                }
                let done = &done;
                let reader = &mut reader;
                s.spawn(move || {
                    let mut last = 0.0;
                    while !done.load(std::sync::atomic::Ordering::Acquire) {
                        let t = f64_of(reader.pull("total"));
                        assert!(t >= last, "{engine}: the total fell from {last} to {t}");
                        last = t;
                        std::thread::yield_now();
                    }
                });
                for h in handles {
                    h.join().unwrap();
                }
                done.store(true, std::sync::atomic::Ordering::Release);
            });
            let mut want = 0.0;
            for f in 0..FIBERS {
                for r in 0..ROUNDS {
                    let x = (1 + f * 100 + r) as f64;
                    want += if (f + r + run) % 3 == 2 {
                        6.0 * x
                    } else {
                        5.0 * x
                    };
                }
            }
            let what = format!("{engine}: run {run}");
            assert_eq!(f64_of(reader.pull("total")), want, "{what}");
        }
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Shared streams across kernels (carried_folds.md §3.10.2 to §3.13):
//! a `shared x: stream(T, …) := []` is a register its scope owns, read
//! live by every fork and every kernel built under the scope, and
//! written by each of them through an outbox that a commit or a drop
//! publishes. Every test runs on every engine and provenance mode, and
//! the scripts are checked against the model (`common::stream_model`).

use std::sync::Arc;

use polydat::ast::{SliceArc, Value};
use polydat::dsl::CompileOptions;
use polydat::kernel::subcontext::{
    BodyFragment, ChildName, SourceContext, SubcontextBuilder, wrap_root_kernel,
};
use polydat::kernel::{SharedCell, SharedCellError, WriteError, bind_under};
use polydat::{Engine, JitMode, Kernel, Provenance};

use crate::common::stream_model::{SharedModel, Welford};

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

/// One engine of each kind, for the threaded tests.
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

fn u64s(v: &[u64]) -> Value {
    Value::VecU64(SliceArc::from_vec(v.to_vec()))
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

/// The scope's program: a `shared` stream, a sum, a count, segments of
/// two, a Welford, and the count of contributions discarded after the
/// end.
const SCOPE: &str = "input cycle: u64\n\
                     shared xs: stream(f64, keep: 4) := []\n\
                     total := fold(for x in xs, f64_add(_, _), 0.0)\n\
                     n := stream_count(xs)\n\
                     blocks := fold(for x in xs, f64_add(_, _), 0.0, split: n == 2, keep: 16)\n\
                     closed := stream_count(blocks)\n\
                     w := fold(for x in xs, welford_step, welford_init())\n\
                     dropped := stream_dropped(xs)\n\
                     ended := stream_ended(xs)\n\
                     kept := xs\n";

/// A child's program: a coordinate.
const CHILD: &str = "input cycle: u64\n";

/// A child's program that reads the scope's kept list.
const READER: &str = "input cycle: u64\nextern xs: vec_f64\nseen := xs\n";

/// A kernel of `src` bound under `parent` on `parent`'s engine.
fn child_of(parent: &dyn Kernel, src: &str) -> Box<dyn Kernel> {
    let program = compile(src, parent.engine()).into_program();
    bind_under(parent, program, &[]).unwrap_or_else(|e| panic!("{e}"))
}

/// A scope module of a coordinate instantiated under `parent`.
fn module_of(parent: &dyn Kernel) -> Box<dyn Kernel> {
    let mut b = SubcontextBuilder::under(parent);
    b.context(SourceContext::new("op"));
    b.body(BodyFragment::PolydatSource(CHILD.to_string()));
    let module = b.finalize().unwrap_or_else(|e| panic!("{e:?}"));
    module
        .instantiate_under(parent, parent.engine(), &[])
        .unwrap_or_else(|e| panic!("{e:?}"))
}

/// What the scope's outputs hold, checked against `model`, read on `k`.
fn check(k: &mut dyn Kernel, model: &mut SharedModel, what: &str) {
    model.read();
    assert_eq!(
        f64_of(k.pull("total")).to_bits(),
        model.total().to_bits(),
        "{what}: total"
    );
    assert_eq!(u64_of(k.pull("n")), model.count(), "{what}: n");
    assert_eq!(k.pull("blocks"), f64s(&model.segments(2)), "{what}: blocks");
    assert_eq!(k.pull("kept"), f64s(&model.kept(4)), "{what}: kept");
    let w = Welford::of(&model.applied);
    assert_eq!(u64_of(k.pull("w.n")), w.n, "{what}: w.n");
    assert_eq!(
        f64_of(k.pull("w.mean")).to_bits(),
        w.mean.to_bits(),
        "{what}: w.mean"
    );
    assert_eq!(
        f64_of(k.pull("w.m2")).to_bits(),
        w.m2.to_bits(),
        "{what}: w.m2"
    );
    assert_eq!(u64_of(k.pull("dropped")), model.dropped, "{what}: dropped");
    assert_eq!(k.pull("ended"), Value::Bool(model.ended), "{what}: ended");
}

/// A fork, and a kernel bound under the scope, read the stream's one
/// state live: what the declaring kernel appends after the fork was
/// made, as soon as it is appended.
#[test]
fn a_shared_stream_is_read_live_by_a_fork_and_a_child() {
    for engine in engines() {
        let mut scope = compile(SCOPE, engine);
        let mut model = SharedModel::default();
        let mut fork = scope.fork();
        let mut reader = child_of(scope.as_ref(), READER);
        for batch in [&[1.5, 2.25][..], &[0.1], &[], &[7.0, 1e16, -1e16]] {
            scope.append("xs", f64s(batch)).unwrap();
            model.owner_append(batch).unwrap();
            check(fork.as_mut(), &mut model, &format!("{engine}: the fork"));
            check(scope.as_mut(), &mut model, &format!("{engine}: the scope"));
            assert_eq!(
                reader.pull("seen"),
                f64s(&model.kept(4)),
                "{engine}: the child reads the kept list live"
            );
        }
        // A fork made later, and a fork of a fork, read the same state.
        let mut late = fork.fork();
        check(
            late.as_mut(),
            &mut model,
            &format!("{engine}: a fork of a fork"),
        );
        let info = scope
            .streams()
            .into_iter()
            .find(|s| s.name == "xs")
            .expect("listed");
        assert!(info.shared && !info.product, "{engine}: {info:?}");
        assert_eq!(info.count, model.count(), "{engine}");
    }
}

/// The writers of one script, each made under the kernel named, of the
/// kind named.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Fork,
    Child,
    Module,
}

fn make(kind: Kind, parent: &dyn Kernel) -> Box<dyn Kernel> {
    match kind {
        Kind::Fork => parent.fork(),
        Kind::Child => child_of(parent, CHILD),
        Kind::Module => module_of(parent),
    }
}

/// Every permutation of `0..n`.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for p in permutations(n - 1) {
        for at in 0..=p.len() {
            let mut q = p.clone();
            q.insert(at, n - 1);
            out.push(q);
        }
    }
    out
}

/// Two and three writers, a fork, a kernel bound under the scope and a
/// scope module, append and commit in every order: each commit applies
/// its contribution at once, as one write, and the scope, a fork and
/// the writers read what the model holds after it, bit for bit.
#[test]
fn writers_in_every_commit_order_answer_the_model() {
    let batches: [&[f64]; 3] = [&[0.1, 0.2, 0.3], &[1e16, 1.0], &[-1e16, 3.5, 0.7]];
    let kinds = [Kind::Fork, Kind::Child, Kind::Module];
    for engine in engines() {
        for writers in [2usize, 3] {
            for order in permutations(writers) {
                let what = format!("{engine}: {writers} writers, commits in order {order:?}");
                let mut scope = compile(SCOPE, engine);
                let mut model = SharedModel::default();
                scope.append("xs", f64s(&[0.5])).unwrap();
                model.owner_append(&[0.5]).unwrap();
                let mut reader = scope.fork();
                let mut ws: Vec<Box<dyn Kernel>> = (0..writers)
                    .map(|i| make(kinds[i], scope.as_ref()))
                    .collect();
                for (i, w) in ws.iter_mut().enumerate() {
                    w.append("xs", f64s(batches[i])).unwrap();
                    model.append(&format!("w{i}"), batches[i]);
                }
                // Nothing is applied before a commit.
                check(reader.as_mut(), &mut model, &format!("{what}: before"));
                for &i in &order {
                    ws[i].commit_write_throughs().unwrap();
                    model.commit(&format!("w{i}")).unwrap();
                    check(reader.as_mut(), &mut model, &format!("{what}: after w{i}"));
                    if matches!(kinds[i], Kind::Fork) {
                        check(ws[i].as_mut(), &mut model, &format!("{what}: w{i} reads"));
                    }
                }
                // A commit with nothing appended since is no contribution.
                for w in &mut ws {
                    w.commit_write_throughs().unwrap();
                }
                let info = scope
                    .streams()
                    .into_iter()
                    .find(|s| s.name == "xs")
                    .unwrap();
                assert_eq!(info.contributions, writers as u64, "{what}");
                check(scope.as_mut(), &mut model, &what);
            }
        }
    }
}

/// A writer dropped without a commit publishes what it appended, and
/// computes nothing: the next read of the stream, by any kernel,
/// applies it, once.
#[test]
fn a_writer_dropped_without_a_commit_is_applied_at_the_next_read() {
    for engine in engines() {
        for kind in [Kind::Fork, Kind::Child, Kind::Module] {
            let what = format!("{engine}: {kind:?}");
            let mut scope = compile(SCOPE, engine);
            let mut model = SharedModel::default();
            let mut reader = scope.fork();
            let mut w = make(kind, scope.as_ref());
            w.append("xs", f64s(&[1.0, 2.0, 3.0])).unwrap();
            model.append("w", &[1.0, 2.0, 3.0]);
            drop(w);
            model.drop_writer("w");
            check(
                reader.as_mut(),
                &mut model,
                &format!("{what}: a fork's read"),
            );
            check(
                scope.as_mut(),
                &mut model,
                &format!("{what}: the scope's read"),
            );
            // A second writer, dropped while another kernel holds a
            // coordinate put: the read that applies it is one that put.
            let mut w = make(kind, scope.as_ref());
            w.append("xs", f64s(&[4.0])).unwrap();
            model.append("w", &[4.0]);
            drop(w);
            model.drop_writer("w");
            scope.put_coordinates(&[9]);
            check(scope.as_mut(), &mut model, &format!("{what}: after a put"));
            let info = scope
                .streams()
                .into_iter()
                .find(|s| s.name == "xs")
                .unwrap();
            assert_eq!(info.contributions, 2, "{what}");
        }
    }
}

/// What a dropped writer published is applied by the first read of a
/// slot cell of the stream, whichever reads it, before it takes the
/// value: a host's read of the cell (`SharedCell::snapshot`) or a fork's
/// read of the stream. Each drop after an apply is marked again and
/// applied by the next read, and a commit's contribution is applied by
/// the commit (cross_fiber_invalidation.md §5a).
#[test]
fn the_first_read_of_a_stream_s_cell_applies_a_dropped_writer() {
    for engine in engines() {
        let scope = compile(SCOPE, engine);
        let count = scope
            .cells_in_scope()
            .into_iter()
            .find(|e| e.name == "__stream_count_xs")
            .unwrap_or_else(|| panic!("{engine}: the count's cell"))
            .cell;
        let mut reader = scope.fork();
        let mut n = 0u64;
        for round in 0..4u64 {
            let mut w = scope.fork();
            let more = vec![1.0; round as usize + 1];
            w.append("xs", f64s(&more)).unwrap();
            n += more.len() as u64;
            if round == 2 {
                w.commit_write_throughs().unwrap();
            }
            drop(w);
            reader.put_coordinates(&[round]);
            if round % 2 == 0 {
                assert_eq!(count.snapshot().value, Value::U64(n), "{engine}: {round}");
                assert_eq!(reader.pull("n"), Value::U64(n), "{engine}: {round}");
            } else {
                assert_eq!(reader.pull("n"), Value::U64(n), "{engine}: {round}");
                assert_eq!(count.snapshot().value, Value::U64(n), "{engine}: {round}");
            }
            assert_eq!(
                reader.pull("total"),
                Value::F64(n as f64),
                "{engine}: {round}"
            );
        }
    }
}

/// The declaring kernel ends the stream. A writer's commit after the end
/// is refused, naming the stream, and its drop after the end discards
/// what it held and counts it, for the declaring kernel to read
/// (`stream_dropped`). A drop before the end is applied by the end.
#[test]
fn after_the_end_a_commit_is_refused_and_a_drop_is_counted() {
    for engine in engines() {
        let mut scope = compile(SCOPE, engine);
        let mut model = SharedModel::default();
        let mut early = scope.fork();
        let mut late = child_of(scope.as_ref(), CHILD);
        let mut refused = module_of(scope.as_ref());
        early.append("xs", f64s(&[1.0, 2.0, 4.0])).unwrap();
        model.append("early", &[1.0, 2.0, 4.0]);
        drop(early);
        model.drop_writer("early");
        late.append("xs", f64s(&[8.0])).unwrap();
        model.append("late", &[8.0]);
        refused.append("xs", f64s(&[16.0])).unwrap();
        model.append("refused", &[16.0]);
        scope.end_stream("xs").unwrap();
        model.end();
        check(scope.as_mut(), &mut model, &format!("{engine}: the end"));
        let error = refused.commit_write_throughs().unwrap_err();
        assert!(model.commit("refused").is_err());
        assert!(
            error.to_string().contains("`xs`") && error.to_string().contains("ended"),
            "{engine}: {error}"
        );
        drop(refused);
        model.drop_writer("refused");
        drop(late);
        model.drop_writer("late");
        check(
            scope.as_mut(),
            &mut model,
            &format!("{engine}: two drops after the end"),
        );
        assert_eq!(model.dropped, 2);
        // A fork may not end it, nor close its segments: the declaring
        // kernel does.
        let mut fork = scope.fork();
        for refusal in [
            fork.end_stream("xs"),
            fork.close_segment("blocks").map(|_| ()),
        ] {
            assert!(
                refusal
                    .as_ref()
                    .is_err_and(|e| e.to_string().contains("only the kernel that declares it")),
                "{engine}: {refusal:?}"
            );
        }
        // An append after the end, by the declaring kernel, is refused.
        assert!(scope.append("xs", f64s(&[1.0])).is_err(), "{engine}");
    }
}

/// The scope's cascade over a `shared` stream is the scope's too: the
/// declaring kernel closes a segment, a writer's contribution advances
/// every carry over the stream in one write, and the end flushes the
/// open segment.
#[test]
fn a_cascade_in_the_scope() {
    let src = "input cycle: u64\n\
               shared xs: stream(f64, keep: 8) := []\n\
               blocks := fold(for x in xs, f64_add(_, _), 0.0, split: n == 2, keep: 8)\n\
               pairs := fold(for b in blocks, f64_add(_, _), 0.0, split: n == 2, keep: 8)\n\
               rounds := fold(for x in xs, f64_add(_, _), 0.0, split: false, keep: 8)\n\
               open := stream_open(rounds)\n";
    for engine in engines() {
        let mut scope = compile(src, engine);
        let mut reader = scope.fork();
        let mut w = child_of(scope.as_ref(), CHILD);
        w.append("xs", f64s(&[1.0, 2.0, 3.0, 4.0, 5.0])).unwrap();
        w.commit_write_throughs().unwrap();
        assert_eq!(reader.pull("blocks"), f64s(&[3.0, 7.0]), "{engine}");
        assert_eq!(reader.pull("pairs"), f64s(&[]), "{engine}");
        assert_eq!(reader.pull("open"), Value::F64(15.0), "{engine}");
        assert_eq!(scope.close_segment("rounds").unwrap(), 1, "{engine}");
        assert_eq!(reader.pull("rounds"), f64s(&[15.0]), "{engine}");
        w.append("xs", f64s(&[6.0])).unwrap();
        drop(w);
        scope.end_stream("xs").unwrap();
        assert_eq!(reader.pull("blocks"), f64s(&[3.0, 7.0, 11.0]), "{engine}");
        assert_eq!(reader.pull("pairs"), f64s(&[10.0, 11.0]), "{engine}");
        assert_eq!(reader.pull("rounds"), f64s(&[15.0, 6.0]), "{engine}");
    }
}

/// A contribution whose cascade fails is not applied, and the state is
/// as it was before it: the commit that applied it says so, naming the
/// stream, and the contributions after it are applied.
#[test]
fn a_failing_contribution_is_not_applied() {
    let src = "input cycle: u64\n\
               shared xs: stream(u64, keep: 4) := []\n\
               s := fold(for x in xs, u64_add(_, _), 0, \
               map: __str_to_u64(printf(\"{}{}\", x, if(x == 0, \"z\", \"\"))))\n\
               n := stream_count(xs)\n";
    for engine in engines() {
        let mut scope = compile(src, engine);
        let mut w = scope.fork();
        w.append("xs", u64s(&[2, 5])).unwrap();
        w.commit_write_throughs().unwrap();
        w.append("xs", u64s(&[1, 0, 2])).unwrap();
        let error = w.commit_write_throughs().unwrap_err();
        assert!(error.to_string().contains("`xs`"), "{engine}: {error}");
        assert_eq!(scope.pull("s"), Value::U64(7), "{engine}");
        assert_eq!(scope.pull("n"), Value::U64(2), "{engine}");
        assert_eq!(scope.pull("xs"), u64s(&[2, 5]), "{engine}");
        // A failing contribution a drop published, applied by a read.
        let mut d = child_of(scope.as_ref(), CHILD);
        d.append("xs", u64s(&[0])).unwrap();
        drop(d);
        assert_eq!(scope.pull("s"), Value::U64(7), "{engine}");
        w.append("xs", u64s(&[3])).unwrap();
        w.commit_write_throughs().unwrap();
        assert_eq!(scope.pull("s"), Value::U64(10), "{engine}");
        let info = scope
            .streams()
            .into_iter()
            .find(|s| s.name == "xs")
            .unwrap();
        assert_eq!((info.contributions, info.failed), (2, 2), "{engine}");
    }
}

/// `ScopeKernel::release_child` publishes what the child it releases
/// appended and did not commit, as the child's drop would.
#[test]
fn release_child_publishes_what_the_child_appended() {
    for engine in engine_kinds() {
        let root = wrap_root_kernel(compile(SCOPE, engine), "root");
        let module = {
            let parent = root.lock_inner();
            let mut b = SubcontextBuilder::under(parent.as_ref());
            b.context(SourceContext::new("op"));
            b.body(BodyFragment::PolydatSource(CHILD.to_string()));
            b.finalize().unwrap_or_else(|e| panic!("{e:?}"))
        };
        let name = ChildName::from_segments(["op".to_string()]);
        let child = root.spawn(name.clone(), module).unwrap();
        child.lock_inner().append("xs", f64s(&[2.5])).unwrap();
        root.release_child(&name);
        assert_eq!(root.lock_inner().pull("total"), Value::F64(2.5), "{engine}");
        // The child holds nothing more; a commit of it is no contribution.
        child.commit_write_throughs().unwrap();
        assert_eq!(root.lock_inner().pull("n"), Value::U64(1), "{engine}");
    }
}

/// What the build and the host are refused.
#[test]
fn what_a_shared_stream_refuses() {
    let msg = refusal("input cycle: u64\nshared xs: stream(f64) := [1.0]\n");
    assert!(msg.contains("starts as `[]`"), "{msg}");
    let msg = refusal(
        "input cycle: u64\nshared xs: stream(f64) := []\nextern ys: stream(f64)\n\
         z := fold(for (x, y) in (xs, ys), f64_add(_, _), 0.0, map: x)\n",
    );
    assert!(msg.contains("is no `shared` stream"), "{msg}");
    let msg = refusal("input cycle: u64\nextern ys: stream(f64)\nd := stream_dropped(ys)\n");
    assert!(msg.contains("no `shared` stream"), "{msg}");
    for engine in engines() {
        let mut scope = compile(SCOPE, engine);
        for slot in ["xs", "__stream_count_xs", "__stream_dropped_xs"] {
            assert!(
                matches!(
                    scope.set_input(slot, Value::U64(1)),
                    Err(WriteError::Stream { .. })
                ),
                "{engine}: {slot}"
            );
            let cell = SharedCell::new(slot, polydat::ast::PortType::U64, Value::U64(0)).unwrap();
            assert!(
                matches!(
                    scope.attach_shared_cell(slot, cell),
                    Err(SharedCellError::StreamOwned { .. })
                ),
                "{engine}: {slot}"
            );
        }
        let mut child = child_of(scope.as_ref(), CHILD);
        assert!(child.end_stream("xs").is_err(), "{engine}");
        assert!(child.append("nope", f64s(&[1.0])).is_err(), "{engine}");
    }
}

/// A kernel bound under the scope whose program declares its own `xs`
/// writes its own: the scope's is not bound into it, nor carried past
/// it.
#[test]
fn a_child_that_declares_the_name_writes_its_own() {
    let own = "input cycle: u64\nshared xs: stream(f64, keep: 4) := []\n\
               mine := fold(for x in xs, f64_add(_, _), 0.0)\n";
    for engine in engines() {
        let mut scope = compile(SCOPE, engine);
        let mut child = child_of(scope.as_ref(), own);
        child.append("xs", f64s(&[3.0])).unwrap();
        assert_eq!(child.pull("mine"), Value::F64(3.0), "{engine}");
        let mut grandchild = child_of(child.as_ref(), CHILD);
        grandchild.append("xs", f64s(&[4.0])).unwrap();
        grandchild.commit_write_throughs().unwrap();
        assert_eq!(child.pull("mine"), Value::F64(7.0), "{engine}");
        assert_eq!(scope.pull("total"), Value::F64(0.0), "{engine}");
    }
}

// ── On real threads ─────────────────────────────────────────────────

const INTS: &str = "input cycle: u64\n\
                    shared xs: stream(u64, keep: 4) := []\n\
                    total := fold(for x in xs, u64_add(_, _), 0)\n\
                    n := stream_count(xs)\n\
                    w := fold(for x in xs, welford_step, welford_init(), map: to_f64(_))\n";

/// Fibers on real threads, each a fork of the scope with a writer of
/// its own built under it per round, append integers and commit or drop
/// in an order the threads decide: the integer sum is exact under any
/// interleaving, every non-empty publish is applied exactly once, and a
/// reader on another thread sees a total that only grows.
#[test]
fn threads_sum_exactly_and_deliver_once() {
    const FIBERS: u64 = 4;
    const ROUNDS: u64 = 40;
    for engine in engine_kinds() {
        for run in 0..3u64 {
            let mut scope = compile(INTS, engine);
            let fibers: Vec<Box<dyn Kernel>> = (0..FIBERS).map(|_| scope.fork()).collect();
            let mut reader = scope.fork();
            let done = std::sync::atomic::AtomicBool::new(false);
            let publishes = std::sync::atomic::AtomicU64::new(0);
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (f, mut fiber) in fibers.into_iter().enumerate() {
                    let publishes = &publishes;
                    handles.push(s.spawn(move || {
                        let f = f as u64;
                        for r in 0..ROUNDS {
                            let mut op = if (f + r).is_multiple_of(2) {
                                child_of(fiber.as_ref(), CHILD)
                            } else {
                                module_of(fiber.as_ref())
                            };
                            let x = 1 + f * 1000 + r;
                            op.append("xs", u64s(&[x, x])).unwrap();
                            publishes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            match (f + r + run) % 3 {
                                0 => op.commit_write_throughs().unwrap(),
                                1 => drop(op),
                                _ => {
                                    op.commit_write_throughs().unwrap();
                                    op.commit_write_throughs().unwrap();
                                }
                            }
                            if r % 7 == 0 {
                                fiber.append("xs", u64s(&[1])).unwrap();
                                publishes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                fiber.commit_write_throughs().unwrap();
                            }
                        }
                    }));
                }
                let done = &done;
                let reader = &mut reader;
                s.spawn(move || {
                    let mut last = 0;
                    while !done.load(std::sync::atomic::Ordering::Acquire) {
                        let t = u64_of(reader.pull("total"));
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
            let mut want = 0;
            for f in 0..FIBERS {
                for r in 0..ROUNDS {
                    want += 2 * (1 + f * 1000 + r);
                    if r % 7 == 0 {
                        want += 1;
                    }
                }
            }
            let what = format!("{engine}: run {run}");
            assert_eq!(u64_of(reader.pull("total")), want, "{what}");
            assert_eq!(u64_of(scope.pull("total")), want, "{what}");
            let info = scope
                .streams()
                .into_iter()
                .find(|s| s.name == "xs")
                .unwrap();
            assert_eq!(
                info.contributions,
                publishes.load(std::sync::atomic::Ordering::Relaxed),
                "{what}: every publish applied once"
            );
            // The Welford of integers in another order differs from the
            // sequential one only by the rounding of the reordering.
            let w_mean = f64_of(scope.pull("w.mean"));
            let n = u64_of(scope.pull("n"));
            let exact = want as f64 / n as f64;
            assert!(
                ((w_mean - exact) / exact).abs() < 1e-12,
                "{what}: {w_mean} against {exact}"
            );
        }
    }
}

/// On real threads, a contribution that fails is not applied at all,
/// whichever thread applies it, and every other contribution is.
#[test]
fn threads_apply_a_failing_contribution_atomically() {
    let src = "input cycle: u64\n\
               shared xs: stream(u64, keep: 4) := []\n\
               s := fold(for x in xs, u64_add(_, _), 0, \
               map: __str_to_u64(printf(\"{}{}\", x, if(x == 0, \"z\", \"\"))))\n";
    for engine in engine_kinds() {
        let mut scope = compile(src, engine);
        let forks: Vec<Box<dyn Kernel>> = (0..4).map(|_| scope.fork()).collect();
        std::thread::scope(|s| {
            for mut fork in forks {
                s.spawn(move || {
                    for r in 0..20u64 {
                        // Every fifth contribution of a fiber holds a 0,
                        // which fails its fold: none of it is applied.
                        let bad = r % 5 == 0;
                        let batch = if bad { [r + 1, 0, 7] } else { [r + 1, 2, 7] };
                        fork.append("xs", u64s(&batch)).unwrap();
                        // Another thread's commit may apply this one
                        // first: a commit reports only what it applied.
                        let _ = fork.commit_write_throughs();
                    }
                });
            }
        });
        let want: u64 = (0..4u64)
            .map(|_| {
                (0..20u64)
                    .filter(|r| r % 5 != 0)
                    .map(|r| r + 1 + 2 + 7)
                    .sum::<u64>()
            })
            .sum();
        assert_eq!(scope.pull("s"), Value::U64(want), "{engine}");
        let info = scope
            .streams()
            .into_iter()
            .find(|s| s.name == "xs")
            .unwrap();
        assert_eq!((info.contributions, info.failed), (64, 16), "{engine}");
    }
}

/// A writer whose thread panics after appending delivers what it
/// appended: its drop, during the unwinding, publishes it, and runs no
/// step.
#[test]
fn a_writer_unwound_by_a_panic_publishes_what_it_appended() {
    for engine in engine_kinds() {
        let mut scope = compile(INTS, engine);
        let fork = scope.fork();
        let joined = std::thread::spawn(move || {
            let mut fork = fork;
            fork.append("xs", u64s(&[5, 6])).unwrap();
            panic!("the fiber failed");
        })
        .join();
        assert!(joined.is_err(), "{engine}");
        assert_eq!(scope.pull("total"), Value::U64(11), "{engine}");
    }
}

/// The host this is for (carried_folds.md §3.13): a scope kernel with a
/// `shared` stream; N fiber kernels forked from it, each with per-op
/// children built under it with `instantiate_under`, each appending and
/// publishing at its commit or its drop; a long-lived activation-scope
/// fork pulling a stop predicate over the live total; and the scope
/// ending the stream at its exit, after which a late fiber's drop is
/// counted.
#[test]
fn the_fiber_shape() {
    let src = "input cycle: u64\n\
               shared xs: stream(u64, keep: 4) := []\n\
               total := fold(for x in xs, u64_add(_, _), 0)\n\
               stop := total >= 1000\n\
               dropped := stream_dropped(xs)\n";
    const FIBERS: usize = 4;
    for engine in engine_kinds() {
        let mut scope = compile(src, engine);
        let module = {
            let mut b = SubcontextBuilder::under(scope.as_ref());
            b.context(SourceContext::new("op"));
            b.body(BodyFragment::PolydatSource(CHILD.to_string()));
            Arc::new(b.finalize().unwrap_or_else(|e| panic!("{e:?}")))
        };
        let mut activation = scope.fork();
        let fibers: Vec<Box<dyn Kernel>> = (0..FIBERS).map(|_| scope.fork()).collect();
        let stopped = std::sync::atomic::AtomicBool::new(false);
        let late = std::thread::scope(|s| {
            let stopped = &stopped;
            let mut handles = Vec::new();
            for fiber in fibers {
                let module = module.clone();
                handles.push(s.spawn(move || {
                    let mut cycles = 0u64;
                    while !stopped.load(std::sync::atomic::Ordering::Acquire) {
                        let mut op = module
                            .instantiate_under(fiber.as_ref(), fiber.engine(), &[])
                            .unwrap();
                        op.append("xs", u64s(&[1])).unwrap();
                        if cycles.is_multiple_of(2) {
                            op.commit_write_throughs().unwrap();
                        }
                        cycles += 1;
                        if cycles > 100_000 {
                            panic!("{engine}: the stop predicate never held");
                        }
                    }
                    fiber
                }));
            }
            // The activation scope's stop predicate reads the live total.
            while activation.pull("stop") != Value::Bool(true) {
                std::thread::yield_now();
            }
            stopped.store(true, std::sync::atomic::Ordering::Release);
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        let at_stop = u64_of(scope.pull("total"));
        assert!(at_stop >= 1000, "{engine}: {at_stop}");
        // The scope's exit ends the stream; a fiber that appended and
        // is dropped after it has its contribution counted.
        let mut late = late;
        late[0].append("xs", u64s(&[1])).unwrap();
        scope.end_stream("xs").unwrap();
        drop(late);
        assert_eq!(u64_of(scope.pull("total")), at_stop, "{engine}");
        assert_eq!(scope.pull("dropped"), Value::U64(1), "{engine}");
        assert_eq!(activation.pull("stop"), Value::Bool(true), "{engine}");
    }
}

/// A map written as an expression that answers a record is the function
/// that answers it (carried_folds.md §3.4.1), as the same map with holes
/// is.
#[test]
fn a_map_written_as_an_expression_may_answer_a_record() {
    let src = "input cycle: u64\n\
               extern xs: vec_f64 = [1.0, 2.0, 4.0]\n\
               one(x: f64) -> (w: Welford) := {\n    w := welford(1, x, 0.0)\n}\n\
               both(a: Welford, b: Welford) -> (w: Welford) := {\n\
               \x20   n := a.n + b.n\n\
               \x20   d := b.mean - a.mean\n\
               \x20   w := welford(n, a.mean + d * (b.n as f64) / (n as f64), 0.0)\n}\n\
               short := fold(for x in xs, both, welford_init(), map: one(x)).mean\n\
               holed := fold(for x in xs, both, welford_init(), map: one(_)).mean\n";
    for engine in engines() {
        let mut k = compile(src, engine);
        assert_eq!(k.pull("short"), k.pull("holed"), "{engine}");
        assert_eq!(k.pull("short"), Value::F64(7.0 / 3.0), "{engine}");
    }
}

/// MANUAL — the cost of a shared stream, for `perf stat -e
/// instructions:u` over two runs that differ in `SHARED_PERF_N`: the
/// difference over the difference in `N` is the cost of one operation.
/// `SHARED_PERF_MODE` is `read` (a clean read of a carry over a shared
/// stream), `cell` (a clean read of a plain `shared` register, the
/// baseline), `moved` (the declaring kernel's append of one element and
/// a fork's read of it), `apply` (the declaring kernel's append of one
/// element: the lock, the cascade, the member cells' publication), or
/// `commit` (a writer's append of one element and its commit: the
/// publish and the apply). `SHARED_PERF_ENGINE` is `interpreter`,
/// `closures`, `native` or `pure-native`.
#[test]
#[ignore = "manual measurement; run with `--run-ignored only`"]
fn measure_shared() {
    let env = |n: &str, d: &str| std::env::var(n).unwrap_or_else(|_| d.to_string());
    let n: u64 = env("SHARED_PERF_N", "0").parse().unwrap();
    let engine = match env("SHARED_PERF_ENGINE", "native").as_str() {
        "interpreter" => Engine::Interpreter(JitMode::Auto),
        "closures" => Engine::Closures(Provenance::PushPull),
        "pure-native" => Engine::PureNative(Provenance::PushPull),
        _ => Engine::Native(Provenance::PushPull),
    };
    let src = "input cycle: u64\n\
               shared xs: stream(f64, keep: 4) := []\n\
               total := fold(for x in xs, f64_add(_, _), 0.0)\n\
               shared t: f64 := 0.0\n\
               plain := t + 1.0\n";
    let mut scope = compile(src, engine);
    scope.append("xs", f64s(&[1.0])).unwrap();
    let mut fork = scope.fork();
    let _ = fork.pull("total");
    let _ = fork.pull("plain");
    let mode = env("SHARED_PERF_MODE", "read");
    let mut sink = 0.0;
    for i in 0..n {
        match mode.as_str() {
            "cell" => sink += f64_of(fork.pull("plain")),
            "moved" => {
                scope.append("xs", f64s(&[i as f64])).unwrap();
                sink += f64_of(fork.pull("total"));
            }
            "apply" => scope.append("xs", f64s(&[i as f64])).unwrap(),
            "commit" => {
                fork.append("xs", f64s(&[i as f64])).unwrap();
                fork.commit_write_throughs().unwrap();
            }
            _ => sink += f64_of(fork.pull("total")),
        }
    }
    std::hint::black_box(sink);
}

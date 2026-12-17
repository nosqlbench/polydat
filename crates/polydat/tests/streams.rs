// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Streams and carried folds inside one kernel (carried_folds.md §2 to
//! §3.10), on every engine and provenance mode, each script of host
//! writes replayed against a model in Rust that computes what the
//! design says the kernel holds.

use polydat::ast::{SliceArc, Value};
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// Every engine and provenance mode, the interpreter with its cones off,
/// automatic and forced.
pub(crate) fn engines() -> Vec<Engine> {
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

pub(crate) fn build(src: &str, engine: Engine) -> Box<dyn Kernel> {
    compile(src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
}

pub(crate) fn f64s(v: &[f64]) -> Value {
    Value::VecF64(SliceArc::from_vec(v.to_vec()))
}

#[test]
fn a_stream_keeps_its_newest_elements_and_counts_every_append() {
    let src = "input cycle: u64\nextern rates: stream(f64, keep: 3)\nn := stream_count(rates)\n";
    for engine in engines() {
        let mut k = build(src, engine);
        assert_eq!(k.pull("n"), Value::U64(0), "{engine}");
        assert_eq!(k.pull("rates"), f64s(&[]), "{engine}");
        k.append("rates", f64s(&[1.0, 2.0])).unwrap();
        k.append("rates", f64s(&[3.0, 4.0])).unwrap();
        assert_eq!(k.pull("n"), Value::U64(4), "{engine}");
        assert_eq!(k.pull("rates"), f64s(&[2.0, 3.0, 4.0]), "{engine}");
    }
}

#[test]
fn a_carried_sum_folds_every_element_once_whatever_the_pulls() {
    let src = "input cycle: u64\nextern rates: stream(f64, keep: 2)\n\
               total := fold(for x in rates, f64_add(_, _), 0.0)\n\
               m := mean_of(for x in rates, map: x)\n";
    for engine in engines() {
        let mut k = build(src, engine);
        assert_eq!(k.pull("total"), Value::F64(0.0), "{engine}");
        k.append("rates", f64s(&[1.0, 2.0])).unwrap();
        k.append("rates", f64s(&[3.0])).unwrap();
        assert_eq!(k.pull("total"), Value::F64(6.0), "{engine}");
        assert_eq!(k.pull("total"), Value::F64(6.0), "{engine}");
        k.append("rates", Value::F64(4.0)).unwrap();
        assert_eq!(k.pull("total"), Value::F64(10.0), "{engine}");
        assert_eq!(k.pull("m"), Value::F64(2.5), "{engine}");
    }
}

pub(crate) fn u64s(v: &[u64]) -> Value {
    Value::VecU64(SliceArc::from_vec(v.to_vec()))
}

pub(crate) fn i64s(v: &[i64]) -> Value {
    Value::VecI64(SliceArc::from_vec(v.to_vec()))
}

#[test]
fn segments_close_on_the_data_and_on_the_host() {
    let src = "input cycle: u64\n\
               type Sample := {ts: i64, rate: f64, phase: u64}\n\
               extern samples: stream(Sample, keep: 8)\n\
               phases := fold(for s in samples, welford_step, welford_init(), map: s.rate, \
               split: s.phase != prev.phase, keep: 4)\n\
               rounds := fold(for s in samples, welford_step, welford_init(), map: s.rate, \
               split: false, keep: 4)\n\
               closed := stream_count(phases)\n\
               open_n := stream_open(phases).n\n\
               means := phases.mean\n\
               round_means := rounds.mean\n\
               round_ns := rounds.n\n";
    for engine in engines() {
        let mut k = build(src, engine);
        assert_eq!(k.pull("closed"), Value::U64(0), "{engine}");
        k.append_columns(
            "samples",
            &[
                ("ts", i64s(&[0, 2000, 4000])),
                ("rate", f64s(&[1.0, 2.0, 3.0])),
                ("phase", u64s(&[1, 1, 2])),
            ],
        )
        .unwrap();
        assert_eq!(k.pull("closed"), Value::U64(1), "{engine}");
        assert_eq!(k.pull("means"), f64s(&[1.5]), "{engine}");
        assert_eq!(k.pull("open_n"), Value::U64(1), "{engine}");
        assert_eq!(k.close_segment("rounds").unwrap(), 1, "{engine}");
        assert_eq!(k.pull("round_means"), f64s(&[2.0]), "{engine}");
        assert_eq!(k.close_segment("rounds").unwrap(), 2, "{engine}");
        assert_eq!(k.pull("round_ns"), u64s(&[3, 0]), "{engine}");
        k.end_stream("samples").unwrap();
        assert_eq!(k.pull("closed"), Value::U64(2), "{engine}");
        assert_eq!(k.pull("means"), f64s(&[1.5, 3.0]), "{engine}");
    }
}

/// The model of the stdlib's Welford step and its inverse, operation
/// for operation as `reducers.polydat` writes them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Welford {
    pub(crate) n: u64,
    pub(crate) mean: f64,
    pub(crate) m2: f64,
}

impl Welford {
    pub(crate) const EMPTY: Welford = Welford {
        n: 0,
        mean: 0.0,
        m2: 0.0,
    };

    pub(crate) fn step(self, v: f64) -> Welford {
        let n = self.n + 1;
        let d = v - self.mean;
        let mean = self.mean + d / (n as f64);
        Welford {
            n,
            mean,
            m2: self.m2 + d * (v - mean),
        }
    }

    pub(crate) fn unstep(self, v: f64) -> Welford {
        let n = self.n.saturating_sub(1);
        let mean = if n > 0 {
            self.mean - (v - self.mean) / (n as f64)
        } else {
            0.0
        };
        let m2 = if n > 0 {
            self.m2 - (v - self.mean) * (v - mean)
        } else {
            0.0
        };
        Welford { n, mean, m2 }
    }

    pub(crate) fn of(values: &[f64]) -> Welford {
        values.iter().fold(Welford::EMPTY, |w, &v| w.step(v))
    }
}

/// What the kernel holds after a stream of `history`, by the design:
/// the growing Welford, the sliding Welford of the last `n` carried by
/// its inverse and re-anchored every `n`, and the sums of segments of
/// three.
pub(crate) struct Model {
    pub(crate) history: Vec<f64>,
    pub(crate) n: usize,
}

impl Model {
    pub(crate) fn growing(&self) -> Welford {
        Welford::of(&self.history)
    }

    pub(crate) fn sliding(&self) -> Welford {
        let mut w = Welford::EMPTY;
        for (i, &x) in self.history.iter().enumerate() {
            w = w.step(x);
            if i >= self.n {
                w = w.unstep(self.history[i - self.n]);
            }
            if (i + 1) % self.n == 0 {
                w = Welford::of(&self.history[i + 1 - self.n..=i]);
            }
        }
        w
    }

    pub(crate) fn refolded(&self) -> Welford {
        let lo = self.history.len().saturating_sub(self.n);
        Welford::of(&self.history[lo..])
    }

    /// The sums of the closed segments of three elements, and the open
    /// segment's.
    pub(crate) fn segments(&self) -> (Vec<f64>, f64) {
        let mut closed = Vec::new();
        let mut open = 0.0;
        for (i, &x) in self.history.iter().enumerate() {
            if i > 0 && i % 3 == 0 {
                closed.push(open);
                open = 0.0;
            }
            open += x;
        }
        (closed, open)
    }
}

const CARRIED: &str = "input cycle: u64\n\
    extern xs: stream(f64, keep: 8)\n\
    w := fold(for x in xs, welford_step, welford_init())\n\
    s := fold(for x in xs, welford_step, welford_init(), last: 4, unstep: welford_unstep)\n\
    r := fold(for x in xs, welford_step, welford_init(), last: 4)\n\
    seg := fold(for x in xs, f64_add(_, _), 0.0, split: n == 3, keep: 8)\n\
    open := stream_open(seg)\n\
    other := cycle + 1\n";

fn welford_of(k: &mut dyn Kernel, name: &str) -> Welford {
    let f = |v: Value| match v {
        Value::F64(x) => x,
        other => panic!("{name}: {other:?}"),
    };
    Welford {
        n: match k.pull(&format!("{name}.n")) {
            Value::U64(n) => n,
            other => panic!("{name}.n: {other:?}"),
        },
        mean: f(k.pull(&format!("{name}.mean"))),
        m2: f(k.pull(&format!("{name}.m2"))),
    }
}

/// One script of appends, read under four schedules of pulls, answers
/// the model's values bit for bit on every engine and mode: a read
/// advances nothing, and two appends with no read between lose nothing.
#[test]
fn every_pull_schedule_answers_the_model() {
    let batches: Vec<Vec<f64>> = vec![
        vec![0.5, 1.25],
        vec![3.0],
        vec![],
        vec![2.0, 7.5, 0.125, 9.0],
        vec![4.0],
        vec![1.0, 1.0, 6.5, 2.25, 8.0],
    ];
    for engine in engines() {
        for schedule in 0..4 {
            let mut k = build(CARRIED, engine);
            let mut model = Model {
                history: Vec::new(),
                n: 4,
            };
            for batch in &batches {
                k.append("xs", f64s(batch)).unwrap();
                model.history.extend(batch);
                match schedule {
                    0 => {
                        let _ = k.pull("w.mean");
                    }
                    1 => {
                        let _ = k.pull("s.mean");
                        let _ = k.pull("s.mean");
                        k.eval();
                    }
                    2 => {}
                    _ => {
                        k.put_coordinates(&[model.history.len() as u64]);
                        let _ = k.pull("other");
                    }
                }
            }
            let what = format!("{engine}, schedule {schedule}");
            assert_eq!(welford_of(k.as_mut(), "w"), model.growing(), "{what}");
            assert_eq!(welford_of(k.as_mut(), "s"), model.sliding(), "{what}");
            assert_eq!(welford_of(k.as_mut(), "r"), model.refolded(), "{what}");
            let (closed, open) = model.segments();
            assert_eq!(k.pull("seg"), f64s(&closed), "{what}");
            assert_eq!(k.pull("open"), Value::F64(open), "{what}");
        }
    }
}

/// A carry answers what `fold` answers over the whole history held in a
/// list, bit for bit, on the same engine.
#[test]
fn a_carry_answers_the_fold_of_its_whole_history() {
    let history = [0.1, 0.7, 2.5, 1e-3, 3.25, 9.0, 0.3];
    for engine in engines() {
        let mut k = build(CARRIED, engine);
        for x in history {
            k.append("xs", Value::F64(x)).unwrap();
        }
        let mut plain = build(
            "input cycle: u64\nextern ys: vec_f64 = [0.0]\n\
             w := fold(for x in ys, welford_step, welford_init())\n",
            engine,
        );
        plain.set_input("ys", f64s(&history)).unwrap();
        assert_eq!(
            welford_of(k.as_mut(), "w"),
            welford_of(plain.as_mut(), "w"),
            "{engine}"
        );
    }
}

/// A fork continues from the stream state it copies, independently; a
/// reset empties every stream and reopens an ended one; and a host
/// write to a slot a stream owns is refused.
#[test]
fn fork_reset_and_owned_slots() {
    for engine in engines() {
        let mut k = build(CARRIED, engine);
        k.append("xs", f64s(&[1.0, 2.0, 3.0, 4.0])).unwrap();
        let mut fork = k.fork();
        fork.append("xs", Value::F64(10.0)).unwrap();
        assert_eq!(
            welford_of(k.as_mut(), "w"),
            Welford::of(&[1.0, 2.0, 3.0, 4.0]),
            "{engine}"
        );
        assert_eq!(
            welford_of(fork.as_mut(), "w"),
            Welford::of(&[1.0, 2.0, 3.0, 4.0, 10.0]),
            "{engine}"
        );
        assert!(k.set_input("xs", f64s(&[1.0])).is_err(), "{engine}");
        k.end_stream("xs").unwrap();
        assert!(k.append("xs", Value::F64(1.0)).is_err(), "{engine}");
        assert_eq!(k.pull("__stream_ended_xs"), Value::Bool(true), "{engine}");
        k.reset_inputs();
        assert_eq!(welford_of(k.as_mut(), "w"), Welford::EMPTY, "{engine}");
        k.append("xs", Value::F64(5.0)).unwrap();
        assert_eq!(welford_of(k.as_mut(), "w"), Welford::of(&[5.0]), "{engine}");
    }
}

/// Parallel streams zip as their counts grow, a split may read the
/// accumulator and a member of a tuple clause, and a cascade folds a
/// product stream within the write that made the products.
#[test]
fn zips_accumulator_splits_and_cascades() {
    let src = "input cycle: u64\n\
               extern rates: stream(f64, keep: 8)\n\
               extern times: stream(i64, keep: 8)\n\
               tens := fold(for (r, t) in (rates, times), f64_add(_, _), 0.0, map: r, \
               split: t / 10 != prev.t / 10, keep: 8)\n\
               runs := fold(for x in rates, f64_add(_, _), 0.0, split: acc >= 5.0, keep: 8)\n\
               pairs := fold(for p in tens, f64_add(_, _), 0.0, split: n == 2, keep: 8)\n";
    for engine in engines() {
        let mut k = build(src, engine);
        k.append_streams(&[
            ("rates", f64s(&[1.0, 2.0, 3.0])),
            ("times", i64s(&[1, 5, 12])),
        ])
        .unwrap();
        assert_eq!(k.pull("tens"), f64s(&[3.0]), "{engine}");
        k.append("rates", f64s(&[4.0])).unwrap();
        assert_eq!(k.pull("tens"), f64s(&[3.0]), "{engine}");
        k.append("times", i64s(&[25])).unwrap();
        assert_eq!(k.pull("tens"), f64s(&[3.0, 3.0]), "{engine}");
        // 1 + 2 + 3 = 6 reaches 5 before 4 arrives: 4 opens the next.
        assert_eq!(k.pull("runs"), f64s(&[6.0]), "{engine}");
        k.append_streams(&[("rates", f64s(&[1.0])), ("times", i64s(&[31]))])
            .unwrap();
        assert_eq!(k.pull("tens"), f64s(&[3.0, 3.0, 4.0]), "{engine}");
        // The products 3 and 3 made a pair; 4 opened the next.
        assert_eq!(k.pull("pairs"), f64s(&[6.0]), "{engine}");
        k.end_stream("rates").unwrap();
        k.end_stream("times").unwrap();
        assert_eq!(k.pull("tens"), f64s(&[3.0, 3.0, 4.0, 1.0]), "{engine}");
        assert_eq!(k.pull("pairs"), f64s(&[6.0, 5.0]), "{engine}");
    }
}

/// A fold over a stream reads constants alone, takes `unstep:` only with
/// `last:` and `keep:` only with `split:`, and its `last:` is at most
/// what the stream keeps.
#[test]
fn what_a_carry_refuses() {
    let cases = [
        (
            "extern a: f64 = 0.5\nextern xs: stream(f64)\n\
             e := ewma_of(a, for x in xs, map: x)\n",
            "reads `a`",
        ),
        (
            "extern xs: stream(f64)\n\
             s := fold(for x in xs, welford_step, welford_init(), unstep: welford_unstep)\n",
            "has no `last:`",
        ),
        (
            "extern xs: stream(f64)\ns := fold(for x in xs, f64_add(_, _), 0.0, keep: 3)\n",
            "has no `split:`",
        ),
        (
            "extern xs: stream(f64, keep: 2)\n\
             s := fold(for x in xs, f64_add(_, _), 0.0, last: 3)\n",
            "more than the stream `xs` keeps",
        ),
        (
            "extern ys: vec_f64 = [1.0]\ns := fold(for x in ys, f64_add(_, _), 0.0, last: 3)\n",
            "reads no stream",
        ),
        ("extern xs: stream(f64) = 3\n", "takes no default"),
        (
            "extern xs: stream(f64, keep: 4)\n\
             for i in 0..2 {\n    s := fold(for x in xs, f64_add(_, _), 0.0)\n}\n",
            "a stream of the scope around this one",
        ),
    ];
    for (body, expected) in cases {
        let src = format!("input cycle: u64\n{body}");
        let err = match compile(&src, &CompileOptions::default()) {
            Ok(_) => panic!("built: {src}"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains(expected), "{src}\n{err}");
    }
}

/// A stream's reference (carried_folds.md §5.5) is resolved once on a
/// kernel and writes as its name does, on that kernel, a fork of it and
/// another kernel of its program; on a kernel of another program, a
/// compile of the same source among them, every `_at` write is refused
/// by the program's identity and writes nothing.
#[test]
fn a_stream_reference_writes_on_its_program_alone() {
    let src = "input cycle: u64\n\
               type Sample := {ts: i64, rate: f64}\n\
               extern xs: stream(f64, keep: 4)\n\
               extern samples: stream(Sample, keep: 4)\n\
               seg := fold(for x in xs, f64_add(_, _), 0.0, split: false, keep: 4)\n\
               total := fold(for s in samples, acc + s.rate, 0.0)\n";
    for engine in engines() {
        let mut k = build(src, engine);
        let xs = k.stream_ref("xs").unwrap();
        let samples = k.stream_ref("samples").unwrap();
        let seg = k.stream_ref("seg").unwrap();
        assert_eq!(xs.name(), "xs", "{engine}");
        assert!(seg.is_product() && !xs.is_product(), "{engine}");
        assert_eq!(xs.program_id(), k.program_id(), "{engine}");
        assert!(k.stream_ref("nope").is_err(), "{engine}");

        k.append_at(&xs, f64s(&[1.0, 2.0])).unwrap();
        k.append_columns_at(
            &samples,
            &[("ts", i64s(&[1, 2])), ("rate", f64s(&[0.5, 0.25]))],
        )
        .unwrap();
        assert_eq!(k.close_segment_at(&seg).unwrap(), 1, "{engine}");
        assert_eq!(k.pull("seg"), f64s(&[3.0]), "{engine}");
        assert_eq!(k.pull("total"), Value::F64(0.75), "{engine}");
        // An append to a product stream, and a close of an input stream,
        // are refused as by name.
        assert!(k.append_at(&seg, Value::F64(1.0)).is_err(), "{engine}");
        assert!(k.close_segment_at(&xs).is_err(), "{engine}");

        let mut fork = k.fork();
        fork.append_at(&xs, Value::F64(4.0)).unwrap();
        fork.end_stream_at(&xs).unwrap();
        assert_eq!(fork.pull("seg"), f64s(&[3.0, 4.0]), "{engine}: fork");
        let mut sibling = k.fork().into_program().create_kernel();
        sibling.append_at(&xs, Value::F64(5.0)).unwrap();
        assert_eq!(sibling.pull("__stream_count_xs"), Value::U64(1), "{engine}");

        let mut other = build(src, engine);
        assert_ne!(other.program_id(), k.program_id(), "{engine}");
        for refusal in [
            other.append_at(&xs, Value::F64(1.0)).map(|_| 0),
            other
                .append_columns_at(&samples, &[("ts", i64s(&[1])), ("rate", f64s(&[1.0]))])
                .map(|_| 0),
            other.close_segment_at(&seg),
            other.end_stream_at(&xs).map(|_| 0),
        ] {
            let text = refusal.unwrap_err().to_string();
            assert!(
                text.contains("the reference was resolved on a kernel of another program"),
                "{engine}: {text}"
            );
        }
        assert_eq!(other.pull("__stream_count_xs"), Value::U64(0), "{engine}");
        assert_eq!(
            other.pull("__stream_ended_xs"),
            Value::Bool(false),
            "{engine}"
        );
    }
}

/// A scope module built under a kernel with streams refuses a fold over
/// one of them (carried_folds.md §5.4): it would fold the elements the
/// stream keeps, not its history. Every path that builds a module under
/// a parent refuses it alike, on every engine: the source builder and
/// statements through `SubcontextBuilder::under`, the module it would
/// instantiate (`instantiate_under`), `PolydatMatter::build_under` from
/// source and from statements, and a typed root's builder; a member of
/// a record stream is refused as the stream is, and a fold over a kept
/// list the module names is not.
#[test]
fn a_scope_module_refuses_a_fold_over_its_parents_stream() {
    use polydat::kernel::subcontext::{
        BodyFragment, PolydatMatter, SourceContext, SubcontextBuilder, wrap_root_kernel,
    };
    let parent_src = "input cycle: u64\n\
                      type Sample := {ts: i64, rate: f64}\n\
                      extern xs: stream(f64, keep: 4)\n\
                      extern samples: stream(Sample, keep: 4)\n";
    let refused = |text: &str, name: &str| {
        text.contains(&format!(
            "its source reads `{name}`, a stream of the scope around this one; a fold over a \
             stream carries across its appends only in the scope that declares it"
        ))
    };
    let cases = [
        ("s := fold(for x in xs, f64_add(_, _), 0.0)\n", "xs"),
        ("s := sum_of(for x in xs, map: x)\n", "xs"),
        (
            "s := fold(for r in samples.rate, f64_add(_, _), 0.0)\n",
            "samples.rate",
        ),
    ];
    for engine in engines() {
        let parent = build(parent_src, engine);
        for (body, name) in cases {
            let what = format!("{engine}: {body}");
            let mut b = SubcontextBuilder::under(parent.as_ref());
            b.context(SourceContext::new("child"));
            b.body(BodyFragment::PolydatSource(body.to_string()));
            let built = b.finalize();
            let text = built.as_ref().map(|_| ()).unwrap_err().to_string();
            assert!(refused(&text, name), "{what}: source: {text}");
            // Nothing to instantiate: the module is refused before any
            // instance of it exists.
            assert!(built.is_err(), "{what}: instantiate_under");

            let statements = polydat::dsl::parse_polydat(body)
                .expect("parses")
                .statements;
            let mut b = SubcontextBuilder::under(parent.as_ref());
            b.body(BodyFragment::Statements(statements.clone()));
            let text = b.finalize().map(|_| ()).unwrap_err().to_string();
            assert!(refused(&text, name), "{what}: statements: {text}");

            for matter in [
                PolydatMatter::builder().label("child").source(body),
                PolydatMatter::builder()
                    .label("child")
                    .statements(statements.clone()),
            ] {
                let text = matter
                    .build()
                    .expect("matter")
                    .build_under(parent.as_ref())
                    .map(|_| ())
                    .unwrap_err()
                    .to_string();
                assert!(refused(&text, name), "{what}: build_under: {text}");
            }

            let root = wrap_root_kernel(build(parent_src, engine), "root");
            let mut b = root.subcontext_builder();
            b.body(BodyFragment::PolydatSource(body.to_string()));
            let text = b.finalize().map(|_| ()).unwrap_err().to_string();
            assert!(refused(&text, name), "{what}: typed root: {text}");
        }
        // The kept list, named in the module, is a list like any other:
        // a fold over it folds what it holds when the module is built.
        let mut b = SubcontextBuilder::under(parent.as_ref());
        b.body(BodyFragment::PolydatSource(
            "kept := xs\ns := fold(for x in kept, f64_add(_, _), 0.0)\n".into(),
        ));
        let module = b.finalize().unwrap_or_else(|e| panic!("{engine}: {e}"));
        let mut child = module
            .instantiate_under(parent.as_ref(), engine, &[])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(child.pull("s"), Value::F64(0.0), "{engine}: kept list");
    }
}

/// A step that fails partway through an append writes nothing: the
/// stream and every carry are as they were before it.
#[test]
fn a_failing_append_writes_nothing() {
    let src = "input cycle: u64\nextern xs: stream(u64, keep: 4)\n\
               s := fold(for x in xs, u64_add(_, _), 0, \
               map: __str_to_u64(printf(\"{}{}\", x, if(x == 0, \"z\", \"\"))))\n";
    for engine in engines() {
        let mut k = build(src, engine);
        k.append("xs", u64s(&[2, 5])).unwrap();
        assert_eq!(k.pull("s"), Value::U64(7), "{engine}");
        let before = k.pull("xs");
        let refused = k.append("xs", u64s(&[1, 0, 2]));
        assert!(refused.is_err(), "{engine}");
        assert_eq!(k.pull("xs"), before, "{engine}");
        assert_eq!(k.pull("__stream_count_xs"), Value::U64(2), "{engine}");
    }
}

/// No output of a program of streams and carries is `None` once its
/// streams hold elements, the compiler's own outputs included: a
/// segmented fold's split program and its owned slots hold values.
#[test]
fn no_output_of_a_carry_is_none() {
    let src = "input cycle: u64\n\
               extern st_xs: stream(f64, keep: 16)\n\
               extern st_ts: stream(u64, keep: 16)\n\
               st_seg := fold(for x in st_xs, f64_add(_, _), 0.0, split: n == 3, keep: 4)\n\
               st_open := stream_open(st_seg)\n\
               st_z := fold(for (x, t) in (st_xs, st_ts), f64_add(_, _), 0.0, map: x, \
               split: t / 4 != prev.t / 4, keep: 4)\n\
               st_c1 := fold(for x in st_xs, f64_add(_, _), 0.0, split: n == 2, keep: 8)\n\
               st_c2 := fold(for p in st_c1, f64_add(_, _), 0.0, split: n == 2, keep: 4)\n";
    for engine in engines() {
        let mut k = build(src, engine);
        for cycle in 0..3u64 {
            k.append_streams(&[
                ("st_xs", f64s(&[cycle as f64 * 1.5 + 0.25, 1.0])),
                ("st_ts", u64s(&[cycle * 3, cycle * 3 + 1])),
            ])
            .unwrap();
            for name in k.output_names() {
                assert_ne!(
                    k.pull(&name),
                    Value::None,
                    "{engine}: cycle {cycle}: {name}"
                );
            }
        }
    }
}

/// A kept list a reader holds stays as it was read, whatever appends
/// follow, and a fork and its original append apart from the window
/// they shared: the kept list is a view of the buffer the stream appends
/// to in place, whose written elements are never written again
/// (carried_folds.md §4.1, §14).
#[test]
fn a_kept_list_read_stays_as_it_was_read() {
    let src = "input cycle: u64\nextern xs: stream(f64, keep: 4)\nlast := xs\n\
               total := fold(for x in xs, f64_add(_, _), 0.0)\n";
    for engine in engines() {
        let mut k = build(src, engine);
        k.append("xs", f64s(&[1.0, 2.0, 3.0])).unwrap();
        let held = k.pull("last");
        let mut fork = k.fork();
        for i in 0..100 {
            k.append("xs", Value::F64(f64::from(i))).unwrap();
        }
        fork.append("xs", f64s(&[-1.0])).unwrap();
        assert_eq!(held, f64s(&[1.0, 2.0, 3.0]), "{engine}");
        assert_eq!(k.pull("last"), f64s(&[96.0, 97.0, 98.0, 99.0]), "{engine}");
        assert_eq!(k.pull("total"), Value::F64(6.0 + 4950.0), "{engine}");
        assert_eq!(fork.pull("last"), f64s(&[1.0, 2.0, 3.0, -1.0]), "{engine}");
        assert_eq!(fork.pull("total"), Value::F64(5.0), "{engine}");
        assert_eq!(held, f64s(&[1.0, 2.0, 3.0]), "{engine}");
    }
}

/// MANUAL — the cost of appends, for `perf stat -e instructions:u`
/// over two runs that differ in `STREAM_PERF_ELEMENTS`: the difference
/// over the difference in elements is the cost per element (or per
/// append, with `STREAM_PERF_BATCH=1`). `STREAM_PERF_ENGINE` is
/// `interpreter`, `closures`, `native` or `pure-native`, and
/// `STREAM_PERF_FORM` is `welford` (a growing carry), `sliding` (`last:`
/// with `unstep:`), `segments`, `cascade` (segments of 64 and a growing
/// carry over their products), `bare` (a stream no fold reads),
/// `shared` (the declaring kernel's append
/// to a `shared` stream) or `writer` (a fork's append to it and its
/// commit, each batch one commit).
///
/// ```text
/// STREAM_PERF_ELEMENTS=1000 STREAM_PERF_BATCH=1000 STREAM_PERF_ENGINE=native \
///   perf stat -e instructions:u cargo nextest run --release -p polydat --all-features \
///   --test suite --run-ignored only streams::measure_appends
/// ```
#[test]
#[ignore = "manual measurement; run with `--run-ignored only`"]
fn measure_appends() {
    let env = |n: &str, d: &str| std::env::var(n).unwrap_or_else(|_| d.to_string());
    let elements: usize = env("STREAM_PERF_ELEMENTS", "0").parse().unwrap();
    let batch: usize = env("STREAM_PERF_BATCH", "1000").parse().unwrap();
    let engine = match env("STREAM_PERF_ENGINE", "native").as_str() {
        "interpreter" => Engine::Interpreter(JitMode::Off),
        "closures" => Engine::Closures(Provenance::Raw),
        "pure-native" => Engine::PureNative(Provenance::Raw),
        _ => Engine::Native(Provenance::Raw),
    };
    let form = env("STREAM_PERF_FORM", "welford");
    let welford = "fold(for x in xs, welford_step, welford_init())";
    let src = match form.as_str() {
        "sliding" => "extern xs: stream(f64, keep: 16)\n\
                      w := fold(for x in xs, welford_step, welford_init(), last: 16, \
                      unstep: welford_unstep)\n"
            .to_string(),
        "segments" => "extern xs: stream(f64, keep: 16)\n\
                       w := fold(for x in xs, welford_step, welford_init(), split: n == 64, \
                       keep: 4)\n"
            .to_string(),
        "cascade" => "extern xs: stream(f64, keep: 16)\n\
                      w := fold(for x in xs, welford_step, welford_init(), split: n == 64, \
                      keep: 4)\n\
                      t := fold(for m in w.mean, f64_add(_, _), 0.0)\n"
            .to_string(),
        "shared" | "writer" => {
            format!("shared xs: stream(f64, keep: 16) := []\nw := {welford}\n")
        }
        "bare" => "extern xs: stream(f64, keep: 16)\nw := xs\n".to_string(),
        _ => format!("extern xs: stream(f64, keep: 16)\nw := {welford}\n"),
    };
    let src = format!("input cycle: u64\n{src}");
    let mut owner = build(&src, engine);
    let mut fork = (form == "writer").then(|| owner.fork());
    let mut done = 0;
    while done < elements {
        let n = batch.min(elements - done);
        let values: Vec<f64> = (done..done + n).map(|i| (i % 97) as f64 * 0.5).collect();
        match fork.as_mut() {
            Some(f) => {
                f.append("xs", f64s(&values)).unwrap();
                f.commit_write_throughs().unwrap();
            }
            None => {
                owner.append("xs", f64s(&values)).unwrap();
            }
        }
        done += n;
    }
    let _ = owner.output_names();
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A host's own node, on every engine.
//!
//! `engine_parity` pins the node *library* per engine, and
//! `volatile_is_never_current` pins the `volatile` modifier on the
//! interpreter. Between them sits the shape a host actually registers:
//! a node of its own, declaring `Purity::Nondeterministic` because it
//! reads something polydat cannot see, taking its configuration as
//! `Const<&str>` and handing back a value.
//!
//! Two things have to hold for such a node, and the second is the one
//! that can break quietly:
//!
//! 1. Every engine computes what the interpreter computes.
//! 2. Every engine re-reads it on every read. A volatile step is
//!    re-evaluated by every pull whose cone reaches it
//!    (runtime_model.md, R1.v), so a compiled kernel must neither fold
//!    it at build nor cache it between reads — if it did, a host would
//!    read one value forever and nothing would say so. The steps
//!    upstream of it keep their cache.

use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// What the node reads and polydat cannot: values that move under it
/// between cycles, the way a metrics reader or a clock does.
///
/// Keyed, so the tests in this binary — which libtest runs as threads
/// of one process — do not move each other's world. Each test owns a
/// prefix.
fn outside() -> &'static Mutex<HashMap<String, f64>> {
    static OUTSIDE: OnceLock<Mutex<HashMap<String, f64>>> = OnceLock::new();
    OUTSIDE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn set(key: &str, v: f64) {
    outside()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key.to_string(), v);
}

/// Reads the outside world, choosing *what* to read from a constant —
/// the shape of a host node that is configured at build and reads at
/// every pull (`metric(label_pattern, stat)` is this).
#[polydat::polydat_node(
    category = Context,
    purity = Nondeterministic("reads state outside the graph; changes between cycles"),
)]
fn host_reading(which: Const<&str>) -> f64 {
    outside()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(which.0)
        .copied()
        .unwrap_or(0.0)
}

/// A pure host node that counts its own evaluations under a key, so a
/// test can see whether a step upstream of a volatile one re-ran.
#[polydat::polydat_node(category = Math)]
fn host_counted(x: u64, which: Const<&str>) -> f64 {
    let mut world = outside().lock().unwrap_or_else(|e| e.into_inner());
    *world.entry(which.0.to_string()).or_insert(0.0) += 1.0;
    x as f64
}

fn get(key: &str) -> f64 {
    outside()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(key)
        .copied()
        .unwrap_or(0.0)
}

/// Every engine a build can name.
fn tiers() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Auto),
        Engine::Closures(Provenance::Raw),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::Auto));
        all.push(Engine::Native(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::Auto));
        all.push(Engine::PureNative(Provenance::Raw));
    }
    all
}

fn src(prefix: &str) -> String {
    format!("a := host_reading(\"{prefix}.a\")\nb := host_reading(\"{prefix}.b\")\n")
}

fn read(k: &mut dyn Kernel, cycle: u64) -> Vec<polydat::ast::Value> {
    k.put_coordinates(&[cycle][..k.coord_slots().min(1)]);
    ["a", "b"].iter().map(|n| k.pull(n)).collect()
}

/// One kernel per engine, built once and driven together, so every
/// assertion below is the same program at the same moment on each.
fn kernels(prefix: &str) -> Vec<(String, Box<dyn Kernel>)> {
    kernels_of(&src(prefix))
}

/// [`kernels`] over any source.
fn kernels_of(source: &str) -> Vec<(String, Box<dyn Kernel>)> {
    let mut out: Vec<(String, Box<dyn Kernel>)> = Vec::new();
    for tier in tiers() {
        match compile(source, &CompileOptions::default().engine(tier)) {
            Ok(k) => out.push((format!("{tier}"), k)),
            // A tier that refuses says so; it is not a silent skip.
            Err(KernelError::Refused { .. }) => {
                eprintln!("{tier} refuses a host node of this shape");
            }
            Err(e) => panic!("{tier}: {e}"),
        }
    }
    assert!(
        out.len() >= 3,
        "expected the interpreter and both closure modes at least, got {}",
        out.len()
    );
    out
}

/// Every engine computes what the interpreter computes, and the
/// constant argument reaches the body on each.
#[test]
fn a_host_node_agrees_on_every_engine() {
    set("agree.a", 21.0);
    set("agree.b", 42.0);
    let mut ks = kernels("agree");

    let want = read(ks[0].1.as_mut(), 1);
    assert_eq!(
        want,
        vec![
            polydat::ast::Value::F64(21.0),
            polydat::ast::Value::F64(42.0)
        ],
        "the interpreter itself is wrong; the rest of this test means nothing"
    );

    for (name, k) in ks.iter_mut() {
        assert_eq!(read(k.as_mut(), 1), want, "{name}");
    }
}

/// The node is never current: when what it reads moves, every engine
/// sees the new value on the next cycle.
///
/// This is the half a compiled tier can lose on its own — by folding
/// the step at build, or by treating it as clean because its inputs did
/// not change. Its inputs never change; that is the point of the
/// declaration.
#[test]
fn a_host_node_stays_live_on_every_engine() {
    set("live.a", 1.0);
    set("live.b", 2.0);
    let mut ks = kernels("live");

    let first: Vec<_> = ks
        .iter_mut()
        .map(|(n, k)| (n.clone(), read(k.as_mut(), 1)))
        .collect();

    set("live.a", 7.0);
    set("live.b", 9.0);

    let second: Vec<_> = ks
        .iter_mut()
        .map(|(n, k)| (n.clone(), read(k.as_mut(), 2)))
        .collect();

    let before = &first[0].1;
    let after = &second[0].1;
    assert_ne!(
        before, after,
        "the interpreter did not see the change either; the test proves nothing"
    );
    for (name, v) in &first {
        assert_eq!(v, before, "{name} disagreed before the change");
    }
    for (name, v) in &second {
        assert_eq!(
            v, after,
            "{name} did not see the change — the step was folded or cached"
        );
    }
}

/// Every read re-reads a volatile step, on all four engines
/// (runtime_model.md, R1.v): a change made between two pulls is visible
/// to the second, with or without a write between them.
#[test]
fn every_read_re_reads_a_volatile_step() {
    for (name, k) in kernels("midcycle").iter_mut() {
        set("midcycle.a", 3.0);
        set("midcycle.b", 3.0);
        k.put_coordinates(&[]);
        let a = k.pull("a");
        set("midcycle.b", 9.0);
        let b = k.pull("b");

        assert_eq!(a, polydat::ast::Value::F64(3.0), "{name}: first read");
        assert_eq!(
            b,
            polydat::ast::Value::F64(9.0),
            "{name}: the second read sees the change"
        );
        set("midcycle.a", 5.0);
        assert_eq!(
            k.pull("a"),
            polydat::ast::Value::F64(5.0),
            "{name}: a read with no write between re-reads"
        );
    }
}

/// Two volatile reads that a wire connects read alike on all four
/// engines: each pull re-reads every volatile step in its cone, whether
/// or not native code fused them into one unit.
#[test]
fn connected_volatile_reads_agree_on_every_engine() {
    let source = "a := host_reading(\"joined.a\")\n\
                  b := host_reading(\"joined.b\") + a\n";
    for (name, k) in kernels_of(source).iter_mut() {
        set("joined.a", 3.0);
        set("joined.b", 3.0);
        k.put_coordinates(&[]);
        let a = k.pull("a");
        set("joined.b", 9.0);
        let b = k.pull("b");

        assert_eq!(a, polydat::ast::Value::F64(3.0), "{name}: first read");
        assert_eq!(
            b,
            polydat::ast::Value::F64(12.0),
            "{name}: the pull of `b` re-read both volatile steps in its cone"
        );
    }
}

/// The steps upstream of a volatile step keep their cache: repeated
/// reads re-evaluate the volatile step and what depends on it, and the
/// pure step feeding it runs again only when its own input is written.
#[test]
fn a_volatile_read_leaves_its_upstream_cached() {
    let source = "input cycle: u64\n\
                  up := host_counted(cycle, \"memo.count\")\n\
                  v := host_reading(\"memo.v\") + up\n";
    for (name, k) in kernels_of(source).iter_mut() {
        set("memo.count", 0.0);
        set("memo.v", 1.0);
        k.put_coordinates(&[10]);
        assert_eq!(k.pull("v"), polydat::ast::Value::F64(11.0), "{name}");
        set("memo.v", 2.0);
        assert_eq!(
            k.pull("v"),
            polydat::ast::Value::F64(12.0),
            "{name}: the volatile step re-read"
        );
        assert_eq!(
            get("memo.count"),
            1.0,
            "{name}: the pure step upstream of the volatile one did not re-run"
        );
        k.put_coordinates(&[20]);
        assert_eq!(k.pull("v"), polydat::ast::Value::F64(22.0), "{name}");
        assert_eq!(
            get("memo.count"),
            2.0,
            "{name}: a write to its input re-ran the pure step once"
        );
    }
}

/// A pure host node with a string output, counting its evaluations
/// under its key.
#[polydat::polydat_node(category = Math)]
fn host_counted_text(which: Const<&str>) -> String {
    let mut world = outside().lock().unwrap_or_else(|e| e.into_inner());
    *world.entry(which.0.to_string()).or_insert(0.0) += 1.0;
    String::from("counted text")
}

/// A pure host node with a vector output, counting its evaluations
/// under its key.
#[polydat::polydat_node(category = Math)]
fn host_counted_vec(which: Const<&str>) -> Vec<f64> {
    let mut world = outside().lock().unwrap_or_else(|e| e.into_inner());
    *world.entry(which.0.to_string()).or_insert(0.0) += 1.0;
    vec![1.5, 2.5, 8.0]
}

/// Every engine in every provenance mode it builds.
fn every_mode() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for mode in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
        Provenance::Auto,
    ] {
        all.push(Engine::Closures(mode));
    }
    for mode in [
        Provenance::Raw,
        Provenance::Pull,
        Provenance::PushPull,
        Provenance::Auto,
    ] {
        all.push(Engine::Native(mode));
    }
    if cfg!(feature = "jit") {
        for mode in [Provenance::Raw, Provenance::PushPull, Provenance::Auto] {
            all.push(Engine::PureNative(mode));
        }
    }
    all
}

/// A `for` body's pure compile constants are folded once, by the
/// body's first build, whatever their storage: a scalar, a string, and
/// a vector (engines.md §3.1). The root's build folds the body on the
/// interpreter; the program built for a compiled engine at the first
/// activation is seeded from the body's fold record and evaluates none
/// of them, so no node's count moves across that build, on any engine
/// in any mode. The seeded values are the ones the interpreter
/// computed, on an activation, a fork of it, and a kernel the body's
/// program creates.
///
/// On the interpreter, and on a compiled engine in a mode that keeps
/// per-step currency, no later read evaluates a constant either: every
/// kernel starts with the program's constants current, whatever their
/// storage, so the counts stay where the root's build left them to the
/// end. A compiled mode without per-step currency may run a current
/// pure step again, which nothing but this counter observes
/// (engines.md §3.1), so there the counts are checked only across the
/// build.
#[test]
fn a_body_s_pure_constants_are_folded_once() {
    let mut reference: Option<Vec<polydat::ast::Value>> = None;
    for (n, engine) in every_mode().into_iter().enumerate() {
        let key = |node: &str| format!("fold.{n}.{node}");
        let source = format!(
            "input cycle: u64\nfor i in [1, 2] {{\n    \
             a := host_counted(3, \"{}\")\n    t := host_counted_text(\"{}\")\n    \
             v := host_counted_vec(\"{}\")\n    r := printf(\"{{}}/{{}}/{{}}\", t, a, i)\n    \
             d := vec_dot_f64(v, v) + a\n}}\n",
            key("a"),
            key("t"),
            key("v"),
        );
        let counts = || [get(&key("a")), get(&key("t")), get(&key("v"))];
        let read = |k: &mut dyn Kernel| -> Vec<polydat::ast::Value> {
            ["a", "t", "v", "r", "d"]
                .iter()
                .map(|o| k.pull(o))
                .collect()
        };

        let mut k = compile(&source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let folded = counts();
        assert_eq!(
            folded[..2],
            [1.0; 2],
            "{engine}: the root's build folds the body, once"
        );
        k.put_coordinates(&[0]);
        let stream = k.traverse(0).unwrap_or_else(|e| panic!("{engine}: {e}"));
        let program = stream
            .traversal()
            .program_on(engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(
            counts(),
            folded,
            "{engine}: the body's program for this engine evaluates no constant"
        );

        let mut act = stream
            .activation_on(0, engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        act.kernel.put_coordinates(&[0]);
        let on_activation = read(act.kernel.as_mut());
        let want = reference.get_or_insert_with(|| on_activation.clone());
        assert_eq!(&on_activation, want, "{engine}: an activation");
        act.kernel.put_coordinates(&[1]);
        assert_eq!(&read(act.kernel.as_mut()), want, "{engine}: the next cycle");
        let mut fork = act.kernel.fork();
        drop(act);
        assert_eq!(&read(fork.as_mut()), want, "{engine}: a fork");
        let mut created = program.create_kernel();
        created
            .set_input("i", polydat::ast::Value::U64(1))
            .expect("`i` takes a u64");
        created.put_coordinates(&[0]);
        assert_eq!(&read(created.as_mut()), want, "{engine}: a created kernel");

        let per_step_currency = matches!(
            engine,
            Engine::Interpreter(_)
                | Engine::Closures(Provenance::Push | Provenance::PushPull)
                | Engine::Native(Provenance::PushPull)
        );
        if per_step_currency {
            assert_eq!(
                counts(),
                folded,
                "{engine}: no kernel of the body's program evaluates a constant"
            );
        }
    }
    let want = reference.expect("at least one engine");
    assert_eq!(want[0], polydat::ast::Value::F64(3.0));
    assert_eq!(want[1].as_str(), "counted text");
    assert_eq!(want[3].as_str(), "counted text/3.0/1");
    assert_eq!(want[4], polydat::ast::Value::F64(75.5));
}

/// Count one run under `key`, and return the count with it.
fn bump(key: &str) -> f64 {
    let mut world = outside().lock().unwrap_or_else(|e| e.into_inner());
    let n = world.entry(key.to_string()).or_insert(0.0);
    *n += 1.0;
    *n
}

/// A host side channel with two outputs, counting its runs under its
/// key. No stock side channel has more than one output. The first is a
/// vector, which no literal node holds, so the interpreter's fold
/// cannot replace the node's readers with literals and leave the node
/// unreached.
#[polydat::polydat_node(
    category = Diagnostic,
    purity = SideChannel(Other),
    output_names(low, high)
)]
fn host_tap_pair(x: u64, which: Const<&str>) -> (Vec<f64>, u64) {
    bump(which.0);
    (vec![x as f64; 2], x + 1)
}

/// A host side channel that fails the first time it runs under its key
/// and passes its input through after that.
#[polydat::polydat_node(category = Diagnostic, purity = SideChannel(Other))]
fn host_fails_once(x: u64, which: Const<&str>) -> u64 {
    if bump(which.0) == 1.0 {
        panic!("the first run of '{}' fails", which.0);
    }
    x
}

/// A compile-constant side channel with two outputs runs once, when the
/// program is built, on every engine in every mode: the interpreter
/// evaluates a node with several outputs at build as it does one with
/// one (engines.md §3.1), and no pull, `eval`, `invalidate_all`, fork,
/// or kernel the program creates runs it again. Both outputs read their
/// values throughout.
#[test]
fn a_constant_side_channel_with_two_outputs_runs_once() {
    for (n, engine) in every_mode().into_iter().enumerate() {
        let key = format!("pair.{n}");
        let source = format!("input cycle: u64\n(lo, hi) := host_tap_pair(5, \"{key}\")\n");
        let mut k = compile(&source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(get(&key), 1.0, "{engine}: the build runs it");
        let read = |k: &mut dyn Kernel| (k.pull("lo"), k.pull("hi"));
        let want = (
            polydat::ast::Value::VecF64(polydat::ast::SliceArc::from_vec(vec![5.0, 5.0])),
            polydat::ast::Value::U64(6),
        );
        assert_eq!(read(k.as_mut()), want, "{engine}: the first pull");
        k.put_coordinates(&[3]);
        assert_eq!(read(k.as_mut()), want, "{engine}: a new cycle");
        k.eval();
        k.invalidate_all();
        assert_eq!(read(k.as_mut()), want, "{engine}: after invalidate_all");
        k.invalidate_all();
        k.eval();
        let mut fork = k.fork();
        assert_eq!(read(fork.as_mut()), want, "{engine}: a fork");
        let program = k.into_program();
        let mut created = program.clone().create_kernel();
        assert_eq!(read(created.as_mut()), want, "{engine}: a created kernel");
        created.invalidate_all();
        created.eval();
        assert_eq!(
            get(&key),
            1.0,
            "{engine}: nothing after the build runs it again"
        );
    }
}

/// The same side channel in a `for` body runs once in all: the root's
/// build folds the body on the interpreter and records both outputs,
/// and the body's program for every other engine is seeded from that
/// record, so neither its build nor an activation runs the node again.
#[test]
fn a_constant_side_channel_with_two_outputs_in_a_body_runs_once() {
    for (n, engine) in every_mode().into_iter().enumerate() {
        let key = format!("body_pair.{n}");
        let source = format!(
            "input cycle: u64\nfor i in [1, 2] {{\n    (lo, hi) := host_tap_pair(5, \"{key}\")\n    \
             s := vec_len_f64(lo) + hi + i\n}}\n"
        );
        let mut k = compile(&source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(get(&key), 1.0, "{engine}: the root's build folds the body");
        k.put_coordinates(&[0]);
        let stream = k.traverse(0).unwrap_or_else(|e| panic!("{engine}: {e}"));
        for index in 0..stream.len() {
            let mut act = stream
                .activation_on(index, engine)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            act.kernel.put_coordinates(&[0]);
            assert_eq!(
                act.kernel.pull("s"),
                polydat::ast::Value::U64(9 + index as u64),
                "{engine}: activation {index}"
            );
        }
        assert_eq!(
            get(&key),
            1.0,
            "{engine}: no program or activation runs it again"
        );
    }
}

/// A side channel that fails stays not current, and the next read runs
/// it again (engines.md §3.5), on every engine in every mode, whether
/// the read is an `eval`, which a mode without per-step currency runs
/// as one pass over every step, or a `pull`.
#[test]
fn a_side_channel_that_fails_runs_again_at_the_next_read() {
    /// A read a host makes of the kernel.
    type Read = fn(&mut dyn Kernel);
    let reads: [(&str, Read); 2] = [
        ("eval", |k| k.eval()),
        ("pull", |k| {
            k.pull("s");
        }),
    ];
    for (n, engine) in every_mode().into_iter().enumerate() {
        for (what, read) in reads {
            let key = format!("fails.{what}.{n}");
            let source = format!(
                "input cycle: u64\nextern e: u64 = 4\ns := host_fails_once(e + cycle, \"{key}\")\n"
            );
            let mut k = compile(&source, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            k.put_coordinates(&[1]);
            let failed =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read(k.as_mut())));
            assert!(failed.is_err(), "{engine}, {what}: the first run fails");
            assert_eq!(get(&key), 1.0, "{engine}, {what}: it ran once");
            read(k.as_mut());
            assert_eq!(
                get(&key),
                2.0,
                "{engine}, {what}: the next read runs it again, with no write between"
            );
            assert_eq!(k.pull("s"), polydat::ast::Value::U64(5), "{engine}, {what}");
            read(k.as_mut());
            assert_eq!(get(&key), 2.0, "{engine}, {what}: current once it has run");
        }
    }
}

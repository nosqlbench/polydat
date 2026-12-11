// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A side channel runs the same number of times on every engine and in
//! every provenance mode, for the same changes and the same reads
//! (engines.md §3.1, runtime_model.md R1 and D2):
//!
//! - one no input reaches is compile-constant: it runs once, when its
//!   source is first built, and no kernel of any program of the source
//!   runs it again. A root is one program; a `for` body, a scope
//!   module and a tile's projection body are each one source with a
//!   program per engine, folded by the first of them;
//! - any other runs once at the first read whose cone contains it
//!   while it is not current: in a new kernel, after an input in its
//!   provenance changed, and after `invalidate_all`;
//! - a volatile one runs once in every read whose cone contains it.
//!
//! The side channel here is `emit_row`, which pushes one row per run
//! onto a thread-local buffer, so the rows drained after a call are the
//! runs that call caused, or `log_info`, whose value is the value it is
//! given, of whatever type, and whose lines this binary counts on the
//! thread that logs them. Each test drives every engine through one
//! script of writes and reads and compares the counts, call by call,
//! with the counts the rule gives.

use polydat::ast::Value;
use polydat::dsl::CompileOptions;
use polydat::dsl::compile::{compile, compile_interpreter};
use polydat::dsl::traversal::BodySource;
use polydat::kernel::subcontext::{BodyFragment, SubcontextBuilder};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// Every engine in every provenance mode it builds. Native has no
/// push-only kernel, and pure native has only raw and push-pull ones
/// (engines.md §4); `Auto` is whichever the selector picks. A build
/// without the `jit` feature has no pure native, and its native runs
/// every step as a closure (engines.md §8).
fn engines() -> Vec<Engine> {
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

thread_local! {
    /// The `log_info` lines logged on this thread since the last
    /// [`runs`].
    static LOGGED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Route the audit log through a sink that counts each `log_info` line
/// on the thread that logs it, and writes every line to stderr as the
/// default sink does. Installed once for the process.
fn count_log_info() {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        polydat::library::support::audit::set_log_fn(|_, msg| {
            if msg.starts_with("log_info:") {
                LOGGED.with(|n| n.set(n.get() + 1));
            }
            eprintln!("{msg}");
        });
    });
}

/// The rows emitted and the `log_info` lines logged on this thread
/// since the last call: the runs of the side channel in between.
fn runs() -> usize {
    count_log_info();
    polydat::library::emit::take_rows().len() + LOGGED.with(|n| n.replace(0))
}

/// One call a host makes, and the runs of the side channel it causes.
type Step = (&'static str, usize);

/// A program with one side channel, bound to `s`, and what the rule
/// says each call of [`drive`] runs.
struct Shape {
    name: &'static str,
    source: &'static str,
    /// The program declares `extern e: u64 = 7`, which the script
    /// writes.
    has_extern: bool,
    want: &'static [Step],
}

/// Make one call of the script on `k` and record the runs it caused.
fn call(
    seen: &mut Vec<Step>,
    label: &'static str,
    k: &mut dyn Kernel,
    f: impl FnOnce(&mut dyn Kernel),
) {
    f(k);
    seen.push((label, runs()));
}

fn pull(k: &mut dyn Kernel) {
    k.pull("s");
}

/// Write the extern `e`, then pull.
fn write_e_and_pull(v: u64) -> impl FnOnce(&mut dyn Kernel) {
    move |k| {
        k.set_input("e", Value::U64(v)).expect("`e` takes a u64");
        k.pull("s");
    }
}

/// Build `source` on `engine` and drive it through the script,
/// recording after each call how many times the side channel ran. The
/// script writes a coordinate only with a value it does not hold
/// (`a_coordinate_rewritten_with_its_own_value` covers the other
/// case).
fn drive(source: &str, has_extern: bool, engine: Engine) -> Vec<Step> {
    let _ = runs();
    let mut built = compile(source, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine} builds the program: {e}\n{source}"));
    let mut seen: Vec<Step> = vec![("build", runs())];
    let k = built.as_mut();
    call(&mut seen, "first pull", k, pull);
    call(&mut seen, "pull again", k, pull);
    call(&mut seen, "cycle=1, pull", k, |k| {
        k.put_coordinates(&[1]);
        k.pull("s");
    });
    call(&mut seen, "pull again", k, pull);
    call(&mut seen, "cycle=2, pull twice", k, |k| {
        k.put_coordinates(&[2]);
        k.pull("s");
        k.pull("s");
    });
    if has_extern {
        call(&mut seen, "e=7 as it is, pull", k, write_e_and_pull(7));
        call(&mut seen, "e=9, pull", k, write_e_and_pull(9));
        call(&mut seen, "e=9 again, pull", k, write_e_and_pull(9));
        call(&mut seen, "e=7, pull", k, write_e_and_pull(7));
    }
    call(&mut seen, "eval", k, |k| k.eval());
    call(&mut seen, "eval again", k, |k| k.eval());
    call(&mut seen, "cycle=3, eval", k, |k| {
        k.put_coordinates(&[3]);
        k.eval();
    });
    call(&mut seen, "pull after eval", k, pull);
    call(&mut seen, "invalidate_all, pull", k, |k| {
        k.invalidate_all();
        k.pull("s");
    });
    call(&mut seen, "invalidate_all, eval", k, |k| {
        k.invalidate_all();
        k.eval();
    });
    call(&mut seen, "fork, pull the fork", k, |k| {
        k.fork().pull("s");
    });

    // Kernels of the same program: each starts with nothing current
    // but what the build folded.
    let program = built.into_program();
    let mut created = program.clone().create_kernel();
    seen.push(("create_kernel", runs()));
    let k = created.as_mut();
    call(&mut seen, "first pull of the created kernel", k, pull);
    call(&mut seen, "pull again", k, pull);
    call(&mut seen, "cycle=1, pull", k, |k| {
        k.put_coordinates(&[1]);
        k.pull("s");
    });
    let mut other = program.create_kernel();
    seen.push(("create_kernel", runs()));
    let k = other.as_mut();
    call(&mut seen, "eval of the created kernel", k, |k| k.eval());
    call(&mut seen, "eval again", k, |k| k.eval());
    seen
}

/// Compare `got` with `want` call by call, naming the first call that
/// differs.
fn assert_steps(got: &[Step], want: &[Step], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g, w,
            "{what}: call {i} (`{}`) ran the side channel {} time(s), the rule gives {} \
             for `{}`\n got: {got:?}\nwant: {want:?}",
            g.0, g.1, w.1, w.0
        );
    }
    assert_eq!(got.len(), want.len(), "{what}: the script's length");
}

/// The side channel reads a compile constant: it runs at build and
/// never again.
const OVER_A_CONSTANT: Shape = Shape {
    name: "over a compile constant",
    source: "input cycle: u64\nz := 5\ns := emit_row(\"map\", \"z\", z)\n",
    has_extern: false,
    want: &[
        ("build", 1),
        ("first pull", 0),
        ("pull again", 0),
        ("cycle=1, pull", 0),
        ("pull again", 0),
        ("cycle=2, pull twice", 0),
        ("eval", 0),
        ("eval again", 0),
        ("cycle=3, eval", 0),
        ("pull after eval", 0),
        ("invalidate_all, pull", 0),
        ("invalidate_all, eval", 0),
        ("fork, pull the fork", 0),
        ("create_kernel", 0),
        ("first pull of the created kernel", 0),
        ("pull again", 0),
        ("cycle=1, pull", 0),
        ("create_kernel", 0),
        ("eval of the created kernel", 0),
        ("eval again", 0),
    ],
};

/// The side channel reads an extern with a default and no coordinate:
/// a coordinate write leaves it current, and a write of the extern does
/// not, whether or not the value written differs.
const OVER_AN_EXTERN: Shape = Shape {
    name: "over an extern with a default",
    source: "input cycle: u64\nextern e: u64 = 7\nz := e + 1\ns := emit_row(\"map\", \"z\", z)\n",
    has_extern: true,
    want: &[
        ("build", 0),
        ("first pull", 1),
        ("pull again", 0),
        ("cycle=1, pull", 0),
        ("pull again", 0),
        ("cycle=2, pull twice", 0),
        ("e=7 as it is, pull", 1),
        ("e=9, pull", 1),
        ("e=9 again, pull", 1),
        ("e=7, pull", 1),
        ("eval", 0),
        ("eval again", 0),
        ("cycle=3, eval", 0),
        ("pull after eval", 0),
        ("invalidate_all, pull", 1),
        ("invalidate_all, eval", 1),
        ("fork, pull the fork", 0),
        ("create_kernel", 0),
        ("first pull of the created kernel", 1),
        ("pull again", 0),
        ("cycle=1, pull", 0),
        ("create_kernel", 0),
        ("eval of the created kernel", 1),
        ("eval again", 0),
    ],
};

/// The side channel reads a per-cycle value: it runs once per
/// coordinate change that a read follows.
const OVER_A_COORDINATE: Shape = Shape {
    name: "over a per-cycle value",
    source: "input cycle: u64\nz := hash(cycle)\ns := emit_row(\"map\", \"z\", z)\n",
    has_extern: false,
    want: &[
        ("build", 0),
        ("first pull", 1),
        ("pull again", 0),
        ("cycle=1, pull", 1),
        ("pull again", 0),
        ("cycle=2, pull twice", 1),
        ("eval", 0),
        ("eval again", 0),
        ("cycle=3, eval", 1),
        ("pull after eval", 0),
        ("invalidate_all, pull", 1),
        ("invalidate_all, eval", 1),
        ("fork, pull the fork", 0),
        ("create_kernel", 0),
        ("first pull of the created kernel", 1),
        ("pull again", 0),
        ("cycle=1, pull", 1),
        ("create_kernel", 0),
        ("eval of the created kernel", 1),
        ("eval again", 0),
    ],
};

/// The side channel reads a constant, an extern, and a per-cycle
/// value: a change of either input runs it, and the constant does not
/// make it a constant.
const OVER_A_MIX: Shape = Shape {
    name: "over a constant, an extern, and a per-cycle value",
    source: "input cycle: u64\nextern e: u64 = 7\nz := hash(cycle)\nw := 5\n\
             s := emit_row(\"map\", \"z,w,e\", z, w, e)\n",
    has_extern: true,
    want: &[
        ("build", 0),
        ("first pull", 1),
        ("pull again", 0),
        ("cycle=1, pull", 1),
        ("pull again", 0),
        ("cycle=2, pull twice", 1),
        ("e=7 as it is, pull", 1),
        ("e=9, pull", 1),
        ("e=9 again, pull", 1),
        ("e=7, pull", 1),
        ("eval", 0),
        ("eval again", 0),
        ("cycle=3, eval", 1),
        ("pull after eval", 0),
        ("invalidate_all, pull", 1),
        ("invalidate_all, eval", 1),
        ("fork, pull the fork", 0),
        ("create_kernel", 0),
        ("first pull of the created kernel", 1),
        ("pull again", 0),
        ("cycle=1, pull", 1),
        ("create_kernel", 0),
        ("eval of the created kernel", 1),
        ("eval again", 0),
    ],
};

/// The side channel reads a `const` captured at initialization from an
/// extern: a later write of the extern does not change the const, so it
/// does not run the side channel.
const OVER_A_CAPTURED_CONST: Shape = Shape {
    name: "over a const captured at initialization",
    source: "input cycle: u64\nextern e: u64 = 7\nconst q := e + 1\n\
             s := emit_row(\"map\", \"q\", q)\n",
    has_extern: true,
    want: &[
        ("build", 0),
        ("first pull", 1),
        ("pull again", 0),
        ("cycle=1, pull", 0),
        ("pull again", 0),
        ("cycle=2, pull twice", 0),
        ("e=7 as it is, pull", 0),
        ("e=9, pull", 0),
        ("e=9 again, pull", 0),
        ("e=7, pull", 0),
        ("eval", 0),
        ("eval again", 0),
        ("cycle=3, eval", 0),
        ("pull after eval", 0),
        ("invalidate_all, pull", 1),
        ("invalidate_all, eval", 1),
        ("fork, pull the fork", 0),
        ("create_kernel", 0),
        ("first pull of the created kernel", 1),
        ("pull again", 0),
        ("cycle=1, pull", 0),
        ("create_kernel", 0),
        ("eval of the created kernel", 1),
        ("eval again", 0),
    ],
};

/// The side channel is under a `volatile` binding: every read whose
/// cone contains it runs it once, which is what the binary's `--emit`
/// relies on for one row per cycle.
const VOLATILE: Shape = Shape {
    name: "under a volatile binding",
    source: "input cycle: u64\nextern e: u64 = 7\n\
             volatile s := emit_row(\"map\", \"e\", e)\n",
    has_extern: true,
    want: &[
        ("build", 0),
        ("first pull", 1),
        ("pull again", 1),
        ("cycle=1, pull", 1),
        ("pull again", 1),
        ("cycle=2, pull twice", 2),
        ("e=7 as it is, pull", 1),
        ("e=9, pull", 1),
        ("e=9 again, pull", 1),
        ("e=7, pull", 1),
        ("eval", 1),
        ("eval again", 1),
        ("cycle=3, eval", 1),
        ("pull after eval", 1),
        ("invalidate_all, pull", 1),
        ("invalidate_all, eval", 1),
        ("fork, pull the fork", 1),
        ("create_kernel", 0),
        ("first pull of the created kernel", 1),
        ("pull again", 1),
        ("cycle=1, pull", 1),
        ("create_kernel", 0),
        ("eval of the created kernel", 1),
        ("eval again", 1),
    ],
};

/// A compile-constant side channel whose value is JSON, which no
/// literal node holds: it runs at build and never again, as one whose
/// value is a word does, on the interpreter as on the compiled engines.
const A_CONSTANT_JSON: Shape = Shape {
    name: "a constant side channel whose value is JSON",
    source: "input cycle: u64\ns := log_info(to_json(5))\n",
    ..OVER_A_CONSTANT
};

/// A compile-constant side channel whose value is a vector.
const A_CONSTANT_VECTOR: Shape = Shape {
    name: "a constant side channel whose value is a vector",
    source: "input cycle: u64\ns := log_info(hash_vec(7, 4))\n",
    ..OVER_A_CONSTANT
};

/// A compile-constant side channel whose value is an `i64`.
const A_CONSTANT_I64: Shape = Shape {
    name: "a constant side channel whose value is an i64",
    source: "input cycle: u64\ns := log_info(to_i64(5))\n",
    ..OVER_A_CONSTANT
};

#[test]
fn a_side_channel_runs_by_one_rule_on_every_engine_in_every_mode() {
    for shape in [
        OVER_A_CONSTANT,
        A_CONSTANT_JSON,
        A_CONSTANT_VECTOR,
        A_CONSTANT_I64,
        OVER_AN_EXTERN,
        OVER_A_COORDINATE,
        OVER_A_MIX,
        OVER_A_CAPTURED_CONST,
        VOLATILE,
    ] {
        for engine in engines() {
            let got = drive(shape.source, shape.has_extern, engine);
            assert_steps(&got, shape.want, &format!("{} on {engine}", shape.name));
        }
    }
}

/// A `for` body with one side channel bound to `s`, and what the rule
/// says of it.
struct Body {
    name: &'static str,
    source: &'static str,
    /// The side channel is compile-constant, so building the body's
    /// program runs it once.
    constant: bool,
    /// Per activation: its creation, cycles 0, 1 and 2 pulled in turn,
    /// and a second pull of cycle 2.
    want: [usize; 5],
}

const BODIES: [Body; 5] = [
    Body {
        name: "a body's side channel over a compile constant",
        source: "input cycle: u64\nfor i in [1, 2] {\n    z := 5\n    \
                 s := emit_row(\"map\", \"z\", z)\n}\n",
        constant: true,
        want: [0, 0, 0, 0, 0],
    },
    Body {
        name: "a body's constant side channel whose value is JSON",
        source: "input cycle: u64\nfor i in [1, 2] {\n    s := log_info(to_json(5))\n}\n",
        constant: true,
        want: [0, 0, 0, 0, 0],
    },
    Body {
        name: "a body's side channel over its traversal element",
        source: "input cycle: u64\nfor i in [1, 2] {\n    z := i + 1\n    \
                 s := emit_row(\"map\", \"z\", z)\n}\n",
        constant: false,
        want: [0, 1, 0, 0, 0],
    },
    Body {
        name: "a body's side channel over a per-cycle value",
        source: "input cycle: u64\nfor i in [1, 2] {\n    z := hash(cycle) + i\n    \
                 s := emit_row(\"map\", \"z\", z)\n}\n",
        constant: false,
        want: [0, 1, 1, 1, 0],
    },
    Body {
        name: "a body's side channel under a volatile binding",
        source: "input cycle: u64\nfor i in [1, 2] {\n    \
                 volatile s := emit_row(\"map\", \"i\", i)\n}\n",
        constant: false,
        want: [0, 1, 1, 1, 1],
    },
];

/// A traversal body follows the same rule. A body is one source with
/// one program per engine (for_traversal.md §5.1), and a source is
/// folded once: its compile-constant side channel runs when the root is
/// built, which builds the interpreter's program of the body as the
/// traversal's record on every engine, and the program built for a
/// compiled engine takes the folded values from the body's record and
/// runs nothing. So the total is the same on every engine and in every
/// mode: one firing per body, none per activation. Every other side
/// channel runs per activation as it does in a root kernel.
#[test]
fn a_side_channel_in_a_traversal_body_runs_by_the_same_rule() {
    for body in &BODIES {
        for engine in engines() {
            let what = format!("{} on {engine}", body.name);
            let _ = runs();
            let mut k = compile(body.source, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(
                runs(),
                usize::from(body.constant),
                "{what}: building the root builds the body once, on the interpreter"
            );
            k.put_coordinates(&[0]);
            let stream = k.traverse(0).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(runs(), 0, "{what}: opening the traversal runs nothing");
            stream
                .traversal()
                .program_on(engine)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(
                runs(),
                0,
                "{what}: the body's program for this engine is a second program of a \
                 source already folded"
            );
            assert_eq!(stream.len(), 2, "{what}: two tuples");
            for index in 0..stream.len() {
                let mut act = stream
                    .activation_on(index, engine)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let mut got = vec![runs()];
                for cycle in 0..3u64 {
                    act.kernel.put_coordinates(&[cycle]);
                    act.kernel.pull("s");
                    got.push(runs());
                }
                act.kernel.pull("s");
                got.push(runs());
                assert_eq!(
                    got, body.want,
                    "{what}: activation {index}, as [created, cycle 0, cycle 1, cycle 2, \
                     pulled again]"
                );
            }
        }
    }
}

/// The rows emitted since the last call, which `what` says should be
/// `want`.
#[track_caller]
fn expect_runs(want: usize, what: &str) {
    assert_eq!(runs(), want, "{what}");
}

/// A body nested in a body is one source too. Its interpreter program
/// is built with the root, and again each time the body around it is
/// built for another engine, and its own program for a compiled engine
/// is built at its first activation there: every one of those after
/// the first takes the folded values from the nested body's record, so
/// its compile-constant side channel fires once in all, at the root's
/// build.
#[test]
fn a_constant_side_channel_in_a_nested_body_fires_once() {
    let source = "input cycle: u64\nfor i in [1, 2] {\n    for j in [1, 2] {\n        \
                  z := 5\n        s := emit_row(\"map\", \"z\", z)\n    }\n}\n";
    for engine in engines() {
        let _ = runs();
        let mut k = compile(source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        expect_runs(
            1,
            &format!("{engine}: the root's build folds the nested body"),
        );
        k.put_coordinates(&[0]);
        let outer = k.traverse(0).unwrap_or_else(|e| panic!("{engine}: {e}"));
        for i in 0..outer.len() {
            let mut act = outer
                .activation_on(i, engine)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            act.kernel.put_coordinates(&[0]);
            expect_runs(
                0,
                &format!(
                    "{engine}: outer activation {i} builds the outer body, and with it the nested one's interpreter program"
                ),
            );
            let inner = act
                .kernel
                .traverse(0)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            for j in 0..inner.len() {
                let mut nested = inner
                    .activation_on(j, engine)
                    .unwrap_or_else(|e| panic!("{engine}: {e}"));
                for cycle in 0..2u64 {
                    nested.kernel.put_coordinates(&[cycle]);
                    nested.kernel.pull("s");
                }
                expect_runs(0, &format!("{engine}: nested activation {i}.{j}"));
            }
        }
    }
}

/// A scope module is one source: the builder's `finalize` compiles the
/// interpreter's program, which folds it, and `program_on` compiles the
/// program of any other engine, an interpreter in another cone mode
/// included, from the module's record. Its compile-constant side
/// channel fires once, at `finalize`, and no instance on any engine
/// fires it.
#[test]
fn a_constant_side_channel_in_a_scope_module_fires_once() {
    let parent =
        compile_interpreter("input cycle: u64\nbase := 3\n", &CompileOptions::default()).unwrap();
    for engine in engines() {
        let _ = runs();
        let mut b = SubcontextBuilder::under(&parent);
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\nz := 5\ns := emit_row(\"map\", \"z\", z)\n".into(),
        ));
        let module = b.finalize().unwrap_or_else(|e| panic!("{engine}: {e}"));
        expect_runs(1, &format!("{engine}: `finalize` folds the module"));
        for instance in 0..2 {
            let mut child = module
                .instantiate_under(&parent, engine, &[])
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            for cycle in 0..2u64 {
                child.put_coordinates(&[cycle]);
                child.pull("s");
            }
            child.invalidate_all();
            child.pull("s");
            child.fork().pull("s");
            expect_runs(0, &format!("{engine}: instance {instance}"));
        }
        let mut created = module
            .program_on(engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}"))
            .create_kernel();
        created.pull("s");
        expect_runs(
            0,
            &format!("{engine}: a kernel the module's program creates"),
        );
    }
}

/// A module body that holds a `for`: the module and the body in it are
/// each one source, and the body's record is the module's record of
/// the body at its position, so the body is folded at `finalize` and
/// not again when the module is built for another engine, nor when the
/// body is.
#[test]
fn a_constant_side_channel_in_a_module_s_for_body_fires_once() {
    let parent =
        compile_interpreter("input cycle: u64\nbase := 3\n", &CompileOptions::default()).unwrap();
    for engine in engines() {
        let _ = runs();
        let mut b = SubcontextBuilder::under(&parent);
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\nfor i in [1, 2] {\n    z := 5\n    \
             s := emit_row(\"map\", \"z\", z)\n}\n"
                .into(),
        ));
        let module = b.finalize().unwrap_or_else(|e| panic!("{engine}: {e}"));
        expect_runs(1, &format!("{engine}: `finalize` folds the module's body"));
        for instance in 0..2 {
            let mut child = module
                .instantiate_under(&parent, engine, &[])
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            child.put_coordinates(&[0]);
            expect_runs(0, &format!("{engine}: instance {instance}"));
            let stream = child
                .traverse(0)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            for i in 0..stream.len() {
                let mut act = stream
                    .activation_on(i, engine)
                    .unwrap_or_else(|e| panic!("{engine}: {e}"));
                act.kernel.put_coordinates(&[0]);
                act.kernel.pull("s");
            }
            expect_runs(0, &format!("{engine}: instance {instance}'s activations"));
        }
    }
}

/// A tile's projection body is one source: its interpreter program is
/// built when the program holding the tile is, and the program of a
/// compiled engine at the first render there, from the body's record.
/// The tile here reads no input, so the build renders it; its body's
/// compile-constant side channel fires once, at that build, and no
/// render, fork or created kernel fires it. Every engine renders the
/// same text.
#[test]
fn a_constant_side_channel_in_a_tile_projection_body_fires_once() {
    let source = "input cycle: u64\ntile rows : csv := \
                  <<<@for k in 1..4 sep \",\" {${k}:${emit_row(\"map\", \"z\", 5)}}>>>\n";
    let mut texts: Vec<(Engine, String)> = Vec::new();
    for engine in engines() {
        let _ = runs();
        let mut k = compile(source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        expect_runs(1, &format!("{engine}: the build folds the projection body"));
        let mut text = String::new();
        for cycle in 0..3u64 {
            k.put_coordinates(&[cycle]);
            text = k.pull("rows").as_str().to_string();
        }
        let mut fork = k.fork();
        fork.put_coordinates(&[9]);
        assert_eq!(fork.pull("rows").as_str(), text, "{engine}: a fork's text");
        let mut created = k.into_program().create_kernel();
        created.put_coordinates(&[1]);
        assert_eq!(
            created.pull("rows").as_str(),
            text,
            "{engine}: a created kernel's text"
        );
        expect_runs(
            0,
            &format!("{engine}: renders, a fork, and a created kernel"),
        );
        texts.push((engine, text));
    }
    let (_, first) = &texts[0];
    assert_eq!(first, "1:1,2:1,3:1", "the tile's text");
    for (engine, text) in &texts[1..] {
        assert_eq!(text, first, "{engine} renders the projection differently");
    }
}

/// A tile in a `for` body: the tile's projection body is lowered each
/// time the `for` body around it is, once for the interpreter with the
/// root and once more for a compiled engine, and its record is the
/// `for` body's record of it, so it is folded once. Per-activation
/// renders of a tile that reads the traversal's element fire nothing.
#[test]
fn a_constant_side_channel_in_a_tile_in_a_for_body_fires_once() {
    for (name, hole, want) in [
        ("a tile that reads no input", "5", ["5:1,5:1", "5:1,5:1"]),
        ("a tile that reads the element", "i", ["1:1,1:1", "2:1,2:1"]),
    ] {
        let source = format!(
            "input cycle: u64\nfor i in [1, 2] {{\n    tile rows : csv := \
             <<<@for k in 1..3 sep \",\" {{${{{hole}}}:${{emit_row(\"map\", \"z\", 5)}}}}>>>\n}}\n"
        );
        for engine in engines() {
            let what = format!("{name} on {engine}");
            let _ = runs();
            let mut k = compile(&source, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            expect_runs(
                1,
                &format!("{what}: the root's build folds the projection body"),
            );
            k.put_coordinates(&[0]);
            let stream = k.traverse(0).unwrap_or_else(|e| panic!("{what}: {e}"));
            for (i, text) in want.iter().enumerate() {
                let mut act = stream
                    .activation_on(i, engine)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                for cycle in 0..2u64 {
                    act.kernel.put_coordinates(&[cycle]);
                    assert_eq!(
                        act.kernel.pull("rows").as_str(),
                        *text,
                        "{what}: activation {i}'s text"
                    );
                }
                expect_runs(0, &format!("{what}: activation {i}"));
            }
        }
    }
}

/// A body with compile constants of every storage kind (a scalar of
/// each carrier, a string literal, a computed string, vectors, a JSON
/// value, bytes), a constant side channel, and steps that read the
/// constants together with `reader`, an input of the body.
fn constants_body(reader: &str) -> String {
    format!(
        "    n := 5 + 2\n    f := 1.5 * 2.0\n    lit := \"plain\"\n    \
         s := printf(\"row-{{}}\", n)\n    v := hash_vec(7, 4)\n    \
         w := str_to_vec_f64(\"[1.5, 2.5]\")\n    x := str_to_vec_i64(\"[1, 2, 3]\")\n    \
         j := to_json(n)\n    by := u64_to_bytes(n)\n    d := vec_dot_f32(v, v)\n    \
         e := emit_row(\"map\", \"n\", n)\n    mix := n + {reader}\n    \
         sl := printf(\"{{}}-{{}}-{{}}\", s, lit, {reader})\n    \
         vd := vec_dot_f32(v, hash_vec({reader}, 4))\n"
    )
}

/// The outputs of [`constants_body`]: the constants, then the steps
/// that read them with an input.
const CONSTANT_NAMES: [&str; 14] = [
    "n", "f", "lit", "s", "v", "w", "x", "j", "by", "d", "e", "mix", "sl", "vd",
];

/// Every output of [`constants_body`] as `k` holds it, by name.
fn constants_of(k: &mut dyn Kernel) -> Vec<(&'static str, String)> {
    CONSTANT_NAMES
        .iter()
        .map(|name| (*name, format!("{:?}", k.pull(name))))
        .collect()
}

/// A compiled body's constants are the interpreter's. A program built
/// for a compiled engine after the interpreter's is seeded from the
/// body's fold record, so each constant, whatever its storage (slot
/// bits, an interned literal, a string, vector, JSON value or bytes in
/// the program's own scratch), reads the same on an activation, on a
/// fork of it, and on a kernel the body's program creates, and the
/// steps downstream of the constants compute the same from them. The
/// body's constant side channel fires once in all.
#[test]
fn the_constants_of_a_compiled_body_are_the_interpreter_s() {
    let source = format!(
        "input cycle: u64\nfor i in [1, 2] {{\n{}}}\n",
        constants_body("i")
    );
    let mut reference: Option<Vec<(&'static str, String)>> = None;
    for engine in engines() {
        let _ = runs();
        let mut k = compile(&source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.put_coordinates(&[0]);
        let stream = k.traverse(0).unwrap_or_else(|e| panic!("{engine}: {e}"));
        let mut act = stream
            .activation_on(0, engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        act.kernel.put_coordinates(&[0]);
        let on_activation = constants_of(act.kernel.as_mut());
        let want = reference.get_or_insert_with(|| on_activation.clone());
        assert_eq!(&on_activation, want, "{engine}: an activation");
        let mut fork = act.kernel.fork();
        assert_eq!(&constants_of(fork.as_mut()), want, "{engine}: a fork");
        // Again after the original is gone: a fork's by-reference
        // constants live in storage of its own.
        drop(act);
        assert_eq!(
            &constants_of(fork.as_mut()),
            want,
            "{engine}: a fork that outlives the kernel it copied"
        );
        let mut created = stream
            .traversal()
            .program_on(engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}"))
            .create_kernel();
        created
            .set_input("i", Value::U64(1))
            .expect("`i` takes a u64");
        created.put_coordinates(&[0]);
        assert_eq!(
            &constants_of(created.as_mut()),
            want,
            "{engine}: a kernel the body's program creates"
        );
        created.invalidate_all();
        assert_eq!(
            &constants_of(created.as_mut()),
            want,
            "{engine}: after `invalidate_all`"
        );
        expect_runs(
            1,
            &format!("{engine}: the body's constant side channel, in all"),
        );
    }
    let want = reference.expect("at least one engine");
    let value = |name: &str| {
        want.iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v.as_str())
            .unwrap_or_default()
    };
    assert_eq!(value("n"), "U64(7)");
    assert_eq!(value("f"), "F64(3.0)");
    assert_eq!(value("lit"), "Str(\"plain\")");
    assert_eq!(value("s"), "Str(\"row-7\")");
    assert_eq!(value("mix"), "U64(8)");
    assert_eq!(value("sl"), "Str(\"row-7-plain-1\")");
}

/// The same constants in a scope module: an instance, a fork of it, and
/// a kernel the module's program creates read what the interpreter's
/// instance reads, on every engine.
#[test]
fn the_constants_of_a_compiled_module_are_the_interpreter_s() {
    let parent =
        compile_interpreter("input cycle: u64\nbase := 3\n", &CompileOptions::default()).unwrap();
    let body = format!(
        "input cycle: u64\nextern r: u64 = 1\n{}",
        constants_body("r")
    );
    let mut reference: Option<Vec<(&'static str, String)>> = None;
    for engine in engines() {
        let _ = runs();
        let mut b = SubcontextBuilder::under(&parent);
        b.body(BodyFragment::PolydatSource(body.clone()));
        let module = b.finalize().unwrap_or_else(|e| panic!("{engine}: {e}"));
        let mut child = module
            .instantiate_under(&parent, engine, &[])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        child.put_coordinates(&[0]);
        let on_instance = constants_of(child.as_mut());
        let want = reference.get_or_insert_with(|| on_instance.clone());
        assert_eq!(&on_instance, want, "{engine}: an instance");
        let mut fork = child.fork();
        drop(child);
        assert_eq!(&constants_of(fork.as_mut()), want, "{engine}: a fork");
        let mut created = module
            .program_on(engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}"))
            .create_kernel();
        created.put_coordinates(&[0]);
        assert_eq!(
            &constants_of(created.as_mut()),
            want,
            "{engine}: a kernel the module's program creates"
        );
        expect_runs(
            1,
            &format!("{engine}: the module's constant side channel, in all"),
        );
    }
}

/// Whichever engine builds a source first is its one fold. A
/// `BodySource` a host holds has no interpreter program until one is
/// asked for, so its first program may be a compiled engine's: that
/// build runs the constant side channel and records what it folded,
/// and the interpreter's program, built after, is seeded from the
/// record. In either order, and between two compiled engines, the side
/// channel fires once and both programs' kernels read the same
/// constants.
#[test]
fn a_source_is_folded_by_whichever_engine_builds_it_first() {
    let source = format!(
        "input __tuple: u64\nextern r: u64 = 1\n{}",
        constants_body("r")
    );
    let read = |body: &BodySource, engine: Engine| {
        let mut k = body
            .program_on(engine)
            .unwrap_or_else(|e| panic!("{engine}: {e}"))
            .create_kernel();
        k.put_coordinates(&[0]);
        constants_of(k.as_mut())
    };
    let _ = runs();
    let alone = BodySource::from_source(&source, "a body built once").expect("it parses");
    let want = read(&alone, Engine::Interpreter(JitMode::Auto));
    expect_runs(1, "the interpreter alone");
    let interpreter = Engine::Interpreter(JitMode::Auto);
    let compiled: Vec<Engine> = engines()
        .into_iter()
        .filter(|e| !matches!(e, Engine::Interpreter(_)))
        .collect();
    for &engine in &compiled {
        for (first, second) in [(engine, interpreter), (interpreter, engine)] {
            let what = format!("{first} first, then {second}");
            let body = BodySource::from_source(&source, "a body built twice").expect("it parses");
            assert_eq!(
                read(&body, first),
                want,
                "{what}: the first program's constants"
            );
            expect_runs(1, &format!("{what}: the first build is the fold"));
            assert_eq!(
                read(&body, second),
                want,
                "{what}: the second program's constants"
            );
            expect_runs(0, &format!("{what}: the second build runs nothing"));
            // Kernels of both programs again, now that both exist.
            assert_eq!(read(&body, first), want, "{what}: the first program again");
            assert_eq!(
                read(&body, second),
                want,
                "{what}: the second program again"
            );
            expect_runs(0, &format!("{what}: no kernel of either program"));
        }
    }
    for pair in compiled.windows(2) {
        let (first, second) = (pair[0], pair[1]);
        let what = format!("{first} first, then {second}");
        let body = BodySource::from_source(&source, "a body built twice").expect("it parses");
        assert_eq!(
            read(&body, first),
            want,
            "{what}: the first program's constants"
        );
        expect_runs(1, &format!("{what}: the first build is the fold"));
        assert_eq!(
            read(&body, second),
            want,
            "{what}: the second program's constants"
        );
        expect_runs(0, &format!("{what}: the second build runs nothing"));
    }
}

/// Putting a coordinate is a change of its register whatever the
/// value, on every engine (runtime_model.md, Terms, "Change"): no
/// engine compares the value written with the one it replaces. A side
/// channel that reads the coordinate therefore runs again after the
/// coordinate is written with the value it holds, and after it is
/// written away and back before one pull.
#[test]
fn a_coordinate_rewritten_with_its_own_value() {
    let source = OVER_A_COORDINATE.source;
    for engine in engines() {
        let _ = runs();
        let mut k = compile(source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine} builds the program: {e}"));
        k.put_coordinates(&[4]);
        k.pull("s");
        assert_eq!(runs(), 1, "{engine}: the first pull of cycle 4");
        k.put_coordinates(&[4]);
        k.pull("s");
        let rewritten = runs();
        k.put_coordinates(&[5]);
        k.put_coordinates(&[4]);
        k.pull("s");
        let restored = runs();
        assert_eq!(
            (rewritten, restored),
            (1, 1),
            "{engine}: cycle 4 written again, and cycle 5 then cycle 4 written before one pull"
        );
    }
}

/// A compile-constant side channel whose value is a byte string.
const A_CONSTANT_BYTES: Shape = Shape {
    name: "a constant side channel whose value is a byte string",
    source: "input cycle: u64\ns := log_info(u64_to_bytes(5))\n",
    ..OVER_A_CONSTANT
};

/// A compile-constant side channel whose value is a vector parsed from
/// text.
const A_CONSTANT_PARSED_VECTOR: Shape = Shape {
    name: "a constant side channel whose value is a parsed vector",
    source: "input cycle: u64\ns := log_info(str_to_vec_i32(\"[1, 2]\"))\n",
    ..OVER_A_CONSTANT
};

/// A compile-constant side channel whose value is `None`: `log_info`
/// takes the `None` its input is, logs it, and answers it.
const A_CONSTANT_NONE: Shape = Shape {
    name: "a constant side channel whose value is None",
    source: "input cycle: u64\ns := log_info(vec_max_i32(str_to_vec_i32(\"[]\")))\n",
    ..OVER_A_CONSTANT
};

/// Every engine that carries a `None`: all but pure native.
fn engines_with_none() -> Vec<Engine> {
    engines()
        .into_iter()
        .filter(|e| !matches!(e, Engine::PureNative(_)))
        .collect()
}

/// A compile-constant side channel runs once, at build, whatever its
/// value: a byte string, a parsed vector, and `None`, which the build
/// folds and every kernel of the program keeps, on every engine that
/// carries a `None`. Pure native, which carries none, refuses the
/// program at build, after the fold ran the side channel once.
#[test]
fn a_constant_side_channel_runs_once_whatever_its_value() {
    for shape in [A_CONSTANT_BYTES, A_CONSTANT_PARSED_VECTOR] {
        for engine in engines() {
            let got = drive(shape.source, shape.has_extern, engine);
            assert_steps(&got, shape.want, &format!("{} on {engine}", shape.name));
        }
    }
    for engine in engines_with_none() {
        let got = drive(A_CONSTANT_NONE.source, false, engine);
        assert_steps(
            &got,
            A_CONSTANT_NONE.want,
            &format!("{} on {engine}", A_CONSTANT_NONE.name),
        );
        let mut k = compile(
            A_CONSTANT_NONE.source,
            &CompileOptions::default().engine(engine),
        )
        .unwrap();
        assert_eq!(
            k.pull("s"),
            Value::None,
            "{engine}: the side channel's value"
        );
        let _ = runs();
    }
    for engine in engines()
        .into_iter()
        .filter(|e| matches!(e, Engine::PureNative(_)))
    {
        let _ = runs();
        let refused = compile(
            A_CONSTANT_NONE.source,
            &CompileOptions::default().engine(engine),
        )
        .err()
        .unwrap_or_else(|| panic!("{engine}: a None output builds on pure native"));
        assert!(
            refused.to_string().contains("is None"),
            "{engine}: {refused}"
        );
        expect_runs(1, &format!("{engine}: the fold ran before the refusal"));
    }
}

/// The value expressions of a compile-constant side channel that a
/// second build of its source once ran again: `None`, and by-reference
/// values other than a string (engines.md §3.1).
const SECOND_BUILD_VALUES: [(&str, &str); 5] = [
    ("None", "vec_max_i32(str_to_vec_i32(\"[]\"))"),
    ("JSON", "to_json(5)"),
    ("a vector", "hash_vec(7, 4)"),
    ("a parsed vector", "str_to_vec_i32(\"[1, 2]\")"),
    ("a byte string", "u64_to_bytes(5)"),
];

/// Whether `engine` builds a program whose side channel's value is
/// `what`: pure native refuses a `None` it would have to read.
fn builds(engine: Engine, what: &str) -> bool {
    !(what == "None" && matches!(engine, Engine::PureNative(_)))
}

/// Pull `s` on `k` over two cycles, after `invalidate_all`, on a fork,
/// and on kernels its program creates: none of it runs a folded side
/// channel. Only `s` is read, so a body's kernel whose element is not
/// bound is read as one whose element is.
fn exercise(mut k: Box<dyn Kernel>) {
    for cycle in 0..2u64 {
        k.put_coordinates(&[cycle]);
        k.pull("s");
    }
    k.invalidate_all();
    k.pull("s");
    k.fork().pull("s");
    let program = k.into_program();
    let mut created = program.clone().create_kernel();
    created.pull("s");
    created.invalidate_all();
    created.pull("s");
    program.create_kernel().fork().pull("s");
}

/// A `for` body is one source: its compile-constant side channel runs
/// once, when the root is built, whatever its value, and not when the
/// body is built again for another engine, nor in any activation,
/// kernel the body's program creates, fork, or after `invalidate_all`.
/// A pure-native build of a body whose value is `None` is refused, and
/// runs nothing either.
#[test]
fn a_body_s_constant_side_channel_fires_once_whatever_its_value() {
    for (what, value) in SECOND_BUILD_VALUES {
        let source =
            format!("input cycle: u64\nfor i in [1, 2] {{\n    s := log_info({value})\n}}\n");
        for engine in engines() {
            let label = format!("{what} on {engine}");
            let _ = runs();
            let built = compile(
                &source,
                &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
            );
            let mut k = built.unwrap_or_else(|e| panic!("{label}: {e}"));
            expect_runs(1, &format!("{label}: the root's build folds the body"));
            k.put_coordinates(&[0]);
            let stream = k.traverse(0).unwrap_or_else(|e| panic!("{label}: {e}"));
            match stream.traversal().program_on(engine) {
                Ok(program) => {
                    assert!(builds(engine, what), "{label}: builds");
                    exercise(program.create_kernel());
                    for index in 0..stream.len() {
                        let act = stream
                            .activation_on(index, engine)
                            .unwrap_or_else(|e| panic!("{label}: {e}"));
                        exercise(act.kernel);
                    }
                }
                Err(e) => assert!(!builds(engine, what), "{label}: {e}"),
            }
            expect_runs(
                0,
                &format!("{label}: a second build of the body and its kernels"),
            );
        }
    }
}

/// A scope module is one source: its compile-constant side channel
/// runs once, at `finalize`, whatever its value, and no program of the
/// module built for another engine, instance, created kernel, fork, or
/// `invalidate_all` runs it again.
#[test]
fn a_module_s_constant_side_channel_fires_once_whatever_its_value() {
    let parent =
        compile_interpreter("input cycle: u64\nbase := 3\n", &CompileOptions::default()).unwrap();
    for (what, value) in SECOND_BUILD_VALUES {
        for engine in engines() {
            let label = format!("{what} on {engine}");
            let _ = runs();
            let mut b = SubcontextBuilder::under(&parent);
            b.body(BodyFragment::PolydatSource(format!(
                "input cycle: u64\ns := log_info({value})\n"
            )));
            let module = b.finalize().unwrap_or_else(|e| panic!("{label}: {e}"));
            expect_runs(1, &format!("{label}: `finalize` folds the module"));
            match module.program_on(engine) {
                Ok(program) => {
                    assert!(builds(engine, what), "{label}: builds");
                    exercise(program.create_kernel());
                    let child = module
                        .instantiate_under(&parent, engine, &[])
                        .unwrap_or_else(|e| panic!("{label}: {e}"));
                    exercise(child);
                }
                Err(e) => assert!(!builds(engine, what), "{label}: {e}"),
            }
            expect_runs(
                0,
                &format!("{label}: a second build of the module and its kernels"),
            );
        }
    }
}

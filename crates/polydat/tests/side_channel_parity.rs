// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A side channel runs the same number of times on every engine and in
//! every provenance mode, for the same changes and the same reads
//! (engines.md §3.1, runtime_model.md R1 and D2):
//!
//! - one no input reaches is compile-constant: it runs once, when its
//!   program is built, and no kernel of the program runs it again;
//! - any other runs once at the first read whose cone contains it
//!   while it is not current: in a new kernel, after an input in its
//!   provenance changed, and after `invalidate_all`;
//! - a volatile one runs once in every read whose cone contains it.
//!
//! The side channel here is `emit_row`, which pushes one row per run
//! onto a thread-local buffer, so the rows drained after a call are the
//! runs that call caused. Each test drives every engine through one
//! script of writes and reads and compares the counts, call by call,
//! with the counts the rule gives.

use polydat::ast::Value;
use polydat::dsl::compile::compile_polydat_with;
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

/// The rows emitted on this thread since the last call: the runs of
/// the side channel in between.
fn runs() -> usize {
    polydat::library::emit::take_rows().len()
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
    let mut built = compile_polydat_with(source, engine)
        .unwrap_or_else(|e| panic!("{engine} builds the program: {e}\n{source}"));
    let mut seen: Vec<Step> = vec![("build", runs())];
    let k = built.as_mut();
    call(&mut seen, "first pull", k, pull);
    call(&mut seen, "pull again", k, pull);
    call(&mut seen, "cycle=1, pull", k, |k| {
        k.set_inputs(&[1]);
        k.pull("s");
    });
    call(&mut seen, "pull again", k, pull);
    call(&mut seen, "cycle=2, pull twice", k, |k| {
        k.set_inputs(&[2]);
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
        k.set_inputs(&[3]);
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
        k.set_inputs(&[1]);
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

#[test]
fn a_side_channel_runs_by_one_rule_on_every_engine_in_every_mode() {
    for shape in [
        OVER_A_CONSTANT,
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

const BODIES: [Body; 4] = [
    Body {
        name: "a body's side channel over a compile constant",
        source: "input cycle: u64\nfor i in [1, 2] {\n    z := 5\n    \
                 s := emit_row(\"map\", \"z\", z)\n}\n",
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

/// A traversal body follows the same rule. A body is one program per
/// engine (for_traversal.md §5.1), so its compile-constant side channel
/// runs once per program built: once with the root, which builds the
/// interpreter's program as the traversal's record on every engine, and
/// once more when the body is first built for a compiled engine. No
/// activation runs it, and every other side channel runs per
/// activation as it does in a root kernel.
#[test]
fn a_side_channel_in_a_traversal_body_runs_by_the_same_rule() {
    for body in &BODIES {
        for engine in engines() {
            let what = format!("{} on {engine}", body.name);
            let _ = runs();
            let mut k =
                compile_polydat_with(body.source, engine).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(
                runs(),
                usize::from(body.constant),
                "{what}: building the root builds the body once, on the interpreter"
            );
            k.set_inputs(&[0]);
            let stream = k.traverse(0).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(runs(), 0, "{what}: opening the traversal runs nothing");
            stream
                .traversal()
                .program_on(engine)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let compiled = !matches!(engine, Engine::Interpreter(_));
            assert_eq!(
                runs(),
                usize::from(body.constant && compiled),
                "{what}: the body's program for a compiled engine is a second program, \
                 built once"
            );
            assert_eq!(stream.len(), 2, "{what}: two tuples");
            for index in 0..stream.len() {
                let mut act = stream
                    .activation_on(index, engine)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let mut got = vec![runs()];
                for cycle in 0..3u64 {
                    act.kernel.set_inputs(&[cycle]);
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
        let mut k = compile_polydat_with(source, engine)
            .unwrap_or_else(|e| panic!("{engine} builds the program: {e}"));
        k.set_inputs(&[4]);
        k.pull("s");
        assert_eq!(runs(), 1, "{engine}: the first pull of cycle 4");
        k.set_inputs(&[4]);
        k.pull("s");
        let rewritten = runs();
        k.set_inputs(&[5]);
        k.set_inputs(&[4]);
        k.pull("s");
        let restored = runs();
        assert_eq!(
            (rewritten, restored),
            (1, 1),
            "{engine}: cycle 4 written again, and cycle 5 then cycle 4 written before one pull"
        );
    }
}

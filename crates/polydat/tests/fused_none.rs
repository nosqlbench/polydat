// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A fused run's answer to a `None` on its boundary is the un-fused
//! one (engines.md §3.3, none_semantics.md Rule 1 and Rule 2).
//!
//! A node that takes a `None` input itself (`default_or`, `to_json`, a
//! tile's render) joins an interpreter cone or a native segment when
//! no `None` can reach it at build. A host can still clear an extern
//! after the build, and the `None` then arrives on the run's boundary.
//! Native code cannot carry it, so the run evaluates its members one
//! by one over typed values: a member that does not take a `None`
//! answers `None` for one, and a member that does is run. Every engine
//! then answers as the interpreter with cones off does, and the native
//! code runs again once the extern has a value.

use polydat::ast::Value;
use polydat::dsl::compile::compile_polydat_with;
use polydat::{Engine, JitMode, Kernel, Provenance, RegionKind};

/// `s`, `j`, `t` and the tile `row` each take a `None` themselves, and
/// each is fed from inside its run.
const CONSUMERS: &str = "input cycle: u64\n\
                         extern e: u64 = 3\n\
                         extern label: str = \"a\"\n\
                         h := hash(e + cycle)\n\
                         s := default_or(h, 9)\n\
                         j := to_json(h)\n\
                         u := str_concat(label, \"-x\")\n\
                         t := default_or(u, \"dflt\")\n\
                         tile row : json := { \"h\": ${h} }\n";

/// No member of the run takes a `None`.
const PROPAGATORS: &str = "input cycle: u64\n\
                           extern e: u64 = 3\n\
                           a := hash(e + cycle)\n\
                           b := add(a, 1)\n";

/// `p` parses the text `q` hands it. With `e` set that text is a
/// number; with `e` cleared `q` gives its fallback, which is not one.
const FAILING: &str = "input cycle: u64\n\
                       extern e: u64 = 3\n\
                       h := hash(e + cycle)\n\
                       q := default_or(format_u64(h, 10), \"nope\")\n\
                       p := __str_to_u64(q)\n";

/// `d` has no value until a host writes one, so the first evaluation of
/// every node is of a `None`; `text` and `tagged` are by-reference
/// outputs.
const UNSET_AT_BUILD: &str = "input cycle: u64\n\
                              extern d: u64\n\
                              n := add(d, 1)\n\
                              text := format_u64(n, 10)\n\
                              tagged := str_concat(text, \"-x\")\n";

/// The interpreter with cones off: no run is fused, so its answers are
/// the un-fused ones.
const REFERENCE: Engine = Engine::Interpreter(JitMode::Off);

/// Every engine that carries a `None`, in every provenance mode it
/// has. Pure native carries none and refuses the read.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        REFERENCE,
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
        // Native has no push-only kernel.
        if mode != Provenance::Push {
            all.push(Engine::Native(mode));
        }
    }
    all
}

/// Whether `engine` builds native code in this build.
fn fuses(engine: Engine) -> bool {
    cfg!(feature = "jit")
        && matches!(
            engine,
            Engine::Interpreter(JitMode::Auto | JitMode::Force) | Engine::Native(_)
        )
}

fn kernel(src: &str, engine: Engine) -> Box<dyn Kernel> {
    compile_polydat_with(src, engine).unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"))
}

/// On an engine that builds native code, every output of `fused` is
/// produced inside a native segment (a cone, on the interpreter), so
/// the test that follows exercises the fused run.
fn assert_fused(k: &dyn Kernel, engine: Engine, fused: &[&str]) {
    if !fuses(engine) {
        return;
    }
    let regions = k.regions();
    for name in fused {
        let (_, region) = regions
            .region_of_output(name)
            .unwrap_or_else(|| panic!("{engine}: no region for `{name}`"));
        assert_eq!(
            region.kind,
            RegionKind::NativeSegment,
            "{engine}: `{name}` is not in native code: {region:?}"
        );
        assert!(
            region.nodes.len() > 1,
            "{engine}: `{name}` is alone in its segment: {region:?}"
        );
    }
}

/// Pull `outputs` from both kernels, by name and by index, and require
/// the same values.
fn same(
    want: &mut dyn Kernel,
    got: &mut dyn Kernel,
    outputs: &[&str],
    engine: Engine,
    when: &str,
) -> Vec<Value> {
    let mut values = Vec::new();
    for name in outputs {
        let expected = want.pull(name);
        assert_eq!(got.pull(name), expected, "{engine}: `{name}` {when}");
        let index = got
            .output_index(name)
            .unwrap_or_else(|| panic!("{engine}: no output `{name}`"));
        assert_eq!(
            got.pull_at(index),
            expected,
            "{engine}: `{name}` by index {when}"
        );
        values.push(expected);
    }
    values
}

fn payload_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "<non-string payload>".into())
}

/// The message without its `panicked at` line, which names the code
/// that raised the panic.
fn without_location(msg: &str) -> String {
    msg.lines()
        .filter(|l| !l.trim_start().starts_with("↳ panicked at"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Clearing an extern after the build gives the un-fused answers from
/// a fused run: `default_or` its fallback, `to_json` a `null`, the
/// tile a `null` for its hole. Setting the extern again gives the
/// values, from the native code.
#[test]
fn a_fused_run_answers_a_cleared_extern_as_the_interpreter_does() {
    let outputs = ["h", "s", "j", "u", "t", "row"];
    for engine in engines() {
        let mut want = kernel(CONSUMERS, REFERENCE);
        let mut got = kernel(CONSUMERS, engine);
        assert_fused(got.as_ref(), engine, &["s", "j", "t", "row"]);

        for cycle in 0..3 {
            want.set_inputs(&[cycle]);
            got.set_inputs(&[cycle]);
            same(want.as_mut(), got.as_mut(), &outputs, engine, "at build");
        }

        for k in [&mut want, &mut got] {
            k.set_input("e", Value::None).unwrap();
        }
        for cycle in 3..6 {
            want.set_inputs(&[cycle]);
            got.set_inputs(&[cycle]);
            let values = same(
                want.as_mut(),
                got.as_mut(),
                &outputs,
                engine,
                "with e cleared",
            );
            assert_eq!(values[0], Value::None, "{engine}: h");
            assert_eq!(values[1], Value::U64(9), "{engine}: s");
            assert_eq!(values[2].to_display_string(), "null", "{engine}: j");
            assert_eq!(values[4], Value::Str("a-x".into()), "{engine}: t");
            assert_eq!(
                values[5].to_display_string(),
                "{ \"h\": null }",
                "{engine}: row"
            );
        }

        for k in [&mut want, &mut got] {
            k.set_input("label", Value::None).unwrap();
        }
        let values = same(
            want.as_mut(),
            got.as_mut(),
            &outputs,
            engine,
            "with e and label cleared",
        );
        assert_eq!(values[3], Value::None, "{engine}: u");
        assert_eq!(values[4], Value::Str("dflt".into()), "{engine}: t");

        for k in [&mut want, &mut got] {
            k.set_input("e", Value::U64(5)).unwrap();
            k.set_input("label", Value::Str("b".into())).unwrap();
        }
        for cycle in 6..9 {
            want.set_inputs(&[cycle]);
            got.set_inputs(&[cycle]);
            let values = same(
                want.as_mut(),
                got.as_mut(),
                &outputs,
                engine,
                "with e set again",
            );
            assert!(
                values.iter().all(|v| *v != Value::None),
                "{engine}: {values:?}"
            );
            assert_eq!(values[4], Value::Str("b-x".into()), "{engine}: t");
        }

        // A second clearing, after the native code has run again.
        for k in [&mut want, &mut got] {
            k.set_input("e", Value::None).unwrap();
        }
        let values = same(
            want.as_mut(),
            got.as_mut(),
            &outputs,
            engine,
            "with e cleared again",
        );
        assert_eq!(values[1], Value::U64(9), "{engine}: s");
    }
}

/// A run with no member that takes a `None` answers `None` on every
/// output, and its values once the extern is set.
#[test]
fn a_run_with_no_consumer_answers_none_on_every_output() {
    let outputs = ["a", "b"];
    for engine in engines() {
        let mut want = kernel(PROPAGATORS, REFERENCE);
        let mut got = kernel(PROPAGATORS, engine);
        assert_fused(got.as_ref(), engine, &outputs);
        for k in [&mut want, &mut got] {
            k.set_input("e", Value::None).unwrap();
            k.set_inputs(&[4]);
        }
        let values = same(
            want.as_mut(),
            got.as_mut(),
            &outputs,
            engine,
            "with e cleared",
        );
        assert_eq!(values, vec![Value::None, Value::None], "{engine}");
        for k in [&mut want, &mut got] {
            k.set_input("e", Value::U64(7)).unwrap();
        }
        let values = same(want.as_mut(), got.as_mut(), &outputs, engine, "with e set");
        assert!(values.iter().all(|v| *v != Value::None), "{engine}");
    }
}

/// A member that fails while the run is evaluated over typed values is
/// named in the error as the interpreter names it (engines.md §3.4),
/// whether the output is pulled by name or by index.
#[test]
fn a_member_that_fails_in_the_typed_evaluation_is_named() {
    let failure = |engine: Engine, by_index: bool| -> String {
        let mut k = kernel(FAILING, engine);
        assert_fused(k.as_ref(), engine, &["q", "p"]);
        k.set_inputs(&[1]);
        assert_ne!(k.pull("p"), Value::None, "{engine}: p with e set");
        k.set_input("e", Value::None).unwrap();
        let index = k.output_index("p").unwrap();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if by_index {
                k.pull_at(index)
            } else {
                k.pull("p")
            }
        }));
        let message = payload_text(outcome.expect_err("parsing `nope` fails"));
        // The kernel is usable after the failure.
        k.set_input("e", Value::U64(4)).unwrap();
        assert_ne!(k.pull("p"), Value::None, "{engine}: p with e set again");
        message
    };
    let want = without_location(&failure(REFERENCE, false));
    assert!(want.contains("in node `__str_to_u64` (output p)"), "{want}");
    assert!(want.contains("Str(\"nope\")"), "{want}");
    for engine in engines() {
        for by_index in [false, true] {
            assert_eq!(
                without_location(&failure(engine, by_index)),
                want,
                "{engine}, by index: {by_index}"
            );
        }
    }
}

/// A by-reference output, a string and a tile's document, is right
/// after the typed evaluation, after the native run that follows it,
/// and on a fork taken in either condition.
#[test]
fn a_by_reference_output_survives_the_typed_evaluation_and_a_fork() {
    let outputs = ["t", "row", "u"];
    for engine in engines() {
        let mut want = kernel(CONSUMERS, REFERENCE);
        let mut got = kernel(CONSUMERS, engine);
        for k in [&mut want, &mut got] {
            k.set_input("e", Value::None).unwrap();
            k.set_input("label", Value::None).unwrap();
            k.set_inputs(&[2]);
        }
        let cleared = same(want.as_mut(), got.as_mut(), &outputs, engine, "cleared");
        assert_eq!(cleared[0], Value::Str("dflt".into()), "{engine}");

        // A fork of the cleared kernel holds the same values, in its
        // own storage: changing the original leaves them standing.
        let mut want_fork = want.fork();
        let mut got_fork = got.fork();
        for k in [&mut want, &mut got] {
            k.set_input("e", Value::U64(8)).unwrap();
            k.set_input("label", Value::Str("long enough to move".into()))
                .unwrap();
        }
        let set = same(want.as_mut(), got.as_mut(), &outputs, engine, "set");
        assert_eq!(
            set[0],
            Value::Str("long enough to move-x".into()),
            "{engine}"
        );
        let forked = same(
            want_fork.as_mut(),
            got_fork.as_mut(),
            &outputs,
            engine,
            "on the fork of the cleared kernel",
        );
        assert_eq!(forked, cleared, "{engine}");

        // A fork of the kernel with values, cleared on its own.
        let mut want_fork = want.fork();
        let mut got_fork = got.fork();
        for k in [&mut want_fork, &mut got_fork] {
            k.set_input("label", Value::None).unwrap();
        }
        let forked = same(
            want_fork.as_mut(),
            got_fork.as_mut(),
            &outputs,
            engine,
            "on the fork, cleared",
        );
        assert_eq!(forked[0], Value::Str("dflt".into()), "{engine}");
        assert_eq!(forked[2], Value::None, "{engine}");
        let again = same(want.as_mut(), got.as_mut(), &outputs, engine, "set, again");
        assert_eq!(again, set, "{engine}");
        // And the fork takes values again, through its native code.
        for k in [&mut want_fork, &mut got_fork] {
            k.set_input("label", Value::Str("c".into())).unwrap();
        }
        let forked = same(
            want_fork.as_mut(),
            got_fork.as_mut(),
            &outputs,
            engine,
            "on the fork, set",
        );
        assert_eq!(forked[0], Value::Str("c-x".into()), "{engine}");
    }
}

/// A by-reference output whose first evaluation answered `None` reads
/// its value once the extern has one. The scalar is pulled first: its
/// cone leaves the by-reference steps unrun, with the `None` gone from
/// the kernel, and their slots must still name storage of their own
/// (compiled_handles.md S9(a)). The same holds on a fork taken while
/// the outputs were `None`, and after the extern is cleared and set
/// again.
#[test]
fn a_by_reference_output_first_read_as_none_reads_its_value_after() {
    let outputs = ["n", "text", "tagged"];
    for engine in engines() {
        let mut want = kernel(UNSET_AT_BUILD, REFERENCE);
        let mut got = kernel(UNSET_AT_BUILD, engine);
        let unset = same(want.as_mut(), got.as_mut(), &outputs, engine, "unset");
        assert_eq!(unset, vec![Value::None; 3], "{engine}");
        let mut want_fork = want.fork();
        let mut got_fork = got.fork();

        for k in [&mut want, &mut got] {
            k.set_input("d", Value::U64(5)).unwrap();
        }
        let set = same(want.as_mut(), got.as_mut(), &outputs, engine, "set");
        assert_eq!(
            set,
            vec![
                Value::U64(6),
                Value::Str("6".into()),
                Value::Str("6-x".into())
            ],
            "{engine}"
        );

        for k in [&mut want, &mut got] {
            k.set_input("d", Value::None).unwrap();
        }
        let cleared = same(want.as_mut(), got.as_mut(), &outputs, engine, "cleared");
        assert_eq!(cleared, unset, "{engine}");
        for k in [&mut want, &mut got] {
            k.set_input("d", Value::U64(41)).unwrap();
        }
        let again = same(want.as_mut(), got.as_mut(), &outputs, engine, "set again");
        assert_eq!(again[2], Value::Str("42-x".into()), "{engine}");

        // The fork was taken with every output `None`. Its by-reference
        // output alone is pulled first here.
        for k in [&mut want_fork, &mut got_fork] {
            k.set_input("d", Value::U64(9)).unwrap();
        }
        let forked = same(
            want_fork.as_mut(),
            got_fork.as_mut(),
            &["tagged", "n", "text"],
            engine,
            "on the fork, set",
        );
        assert_eq!(forked[0], Value::Str("10-x".into()), "{engine}");
    }
}

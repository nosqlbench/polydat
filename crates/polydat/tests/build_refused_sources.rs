// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! What the build can know, it refuses at build (comprehension_forms.md
//! §10.7.0, §10.7.7; for_traversal.md §4). A comprehension source that
//! reads no name, or only constants known when the program is built, is
//! evaluated when the program is built, and one that fails fails the
//! compile, on every engine and in every provenance mode, in the words
//! the traversal would have used, under the head of the form that holds
//! it: a `for` statement, a producer, a derivation, a `fold`, a tile's
//! `@for` at the top and nested, a module body, and a `for` body. A
//! source that reads a run-time value still fails when its traversal
//! opens, and a range of any length is evaluated by its bounds alone.

use polydat::dsl::compile::CompileOptions;
use polydat::{Engine, JitMode, Provenance};

/// The reason `to_i64` gives for a value past `i64::MAX`, with the node
/// and its input, as the build reports it.
const TO_I64_REASON: &str = "to_i64: value 18446744073709551615 exceeds i64::MAX \
     (9223372036854775807)\n  ↳ in 'out' (to_i64) while evaluating (polydat)\n  ↳ inputs: \
     [[0]=u64 18446744073709551615]";

/// The failing sources over `to_i64`, each as written (the call whole, a
/// range's bound, and a list's element), as a module body writes it
/// when it inlines it, and the expression that fails, as a module body
/// writes it.
const SOURCES: &[(&str, &str, &str)] = &[
    (
        "to_i64(18446744073709551615)",
        "to_i64(18446744073709551615)",
        "to_i64(18446744073709551615)",
    ),
    (
        "0..to_i64(18446744073709551615)",
        "0..(to_i64(18446744073709551615))",
        "(to_i64(18446744073709551615))",
    ),
    (
        "[1, to_i64(18446744073709551615)]",
        "[1, to_i64(18446744073709551615)]",
        "to_i64(18446744073709551615)",
    ),
];

/// Every engine in every provenance mode. A mode an engine does not
/// have is refused at the build, and is skipped.
fn every_mode() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    for mode in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
        Provenance::Auto,
    ] {
        all.push(Engine::Closures(mode));
        if cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
            all.push(Engine::PureNative(mode));
        }
    }
    all
}

/// Each form that builds a comprehension, with the source `{S}` in it,
/// the head its refusal has, ahead of the clause's error, and whether
/// the source is written as a module body writes it.
fn forms() -> Vec<(&'static str, String, String, bool)> {
    let at = |line: u32, col: u32| format!("`for p in {{S}}` at line {line}, col {col}: ");
    vec![
        (
            "a `for` statement",
            "input cycle: u64\nfor p in {S} {\n    x := u64_add(cycle, 1)\n}\n".into(),
            at(2, 1),
            false
        ),
        (
            "a producer",
            "input cycle: u64\nps := for p in {S}\nfor q in ps {\n    x := u64_add(cycle, 1)\n}\n"
                .into(),
            at(2, 7),
            false
        ),
        (
            "a derivation of a producer",
            "input cycle: u64\nps := for p in {S}\nfor q in ps order shuffle/1 {\n    \
             x := u64_add(cycle, 1)\n}\n"
                .into(),
            at(2, 7),
            false
        ),
        (
            "a fold",
            "input cycle: u64\ns := fold(for p in {S}, u64_add, cycle)\n".into(),
            at(2, 11),
            false
        ),
        (
            "a tile's `@for`",
            "input cycle: u64\ntile t := { @for p in {S} { ${p} } }\n".into(),
            format!("tile 't': projection: {}", at(2, 1)),
            false
        ),
        (
            "a nested tile `@for`",
            "input cycle: u64\ntile t := { @for k in 1..3 { @for p in {S} { ${p} } } }\n".into(),
            format!("tile 't': nested projection: {}", at(2, 1)),
            false
        ),
        (
            "a module body",
            "input cycle: u64\nm(x: u64) -> (y: u64) := {\n    s := fold(for p in {S}, u64_add, x)\n    \
             y := s\n}\nz := m(cycle)\n"
                .into(),
            at(3, 15),
            true
        ),
        (
            "a `for` body",
            "input cycle: u64\nfor q in 1..3 {\n    for p in {S} {\n        x := u64_add(cycle, 1)\n    \
             }\n}\n"
                .into(),
            format!(
                "`for q in 1..3` at line 2, col 1: body failed to compile: {}",
                at(3, 5)
            ),
            false
        ),
    ]
}

/// Whether `message` is an engine's refusal of a provenance mode it does
/// not have, such as native code's of `push` alone.
fn mode_refused(message: &str) -> bool {
    message.contains(") engine refuses this program: ")
}

/// The refusal of building `src` on `engine`, or `None` for a mode the
/// engine does not have.
fn build_failure(src: &str, engine: Engine) -> Option<String> {
    match polydat::dsl::compile(src, &CompileOptions::default().engine(engine)) {
        Ok(_) => panic!("{engine}: the build accepts a source that cannot be evaluated:\n{src}"),
        Err(e) => {
            let message = e.to_string();
            (!mode_refused(&message)).then_some(message)
        }
    }
}

/// A failing source that reads no name fails the build of every form,
/// on every engine in every mode, with the traversal's message under the
/// form's head.
#[test]
fn a_failing_constant_source_is_refused_at_build_in_every_form() {
    for (form, program, head, in_module) in forms() {
        for &(written, inlined, failing) in SOURCES {
            let src = program.replace("{S}", written);
            let (shown, failing) = if in_module {
                (inlined, failing)
            } else {
                (written, "to_i64(18446744073709551615)")
            };
            let expected = format!(
                "{}for_each clause 'p in {shown}': '{failing}' could not be computed at build: \
                 {TO_I64_REASON}",
                head.replace("{S}", shown)
            );
            for engine in every_mode() {
                if let Some(message) = build_failure(&src, engine) {
                    assert_eq!(message, expected, "{form} on {engine}:\n{src}");
                }
            }
        }
    }
}

/// A source that reads only a constant known when the program is built
/// is evaluated at build too, and refused there, with the constant's
/// value written in place of its placeholder.
#[test]
fn a_failing_source_over_a_known_constant_is_refused_at_build() {
    let src = "input cycle: u64\nconst n := 18446744073709551615\nfor p in to_i64({n}) {\n    \
               x := u64_add(cycle, 1)\n}\n";
    let expected = format!(
        "`for p in to_i64({{n}})` at line 3, col 1: for_each clause 'p in to_i64({{n}})': \
         'to_i64(18446744073709551615)' could not be computed at build: {TO_I64_REASON}"
    );
    for engine in every_mode() {
        if let Some(message) = build_failure(src, engine) {
            assert_eq!(message, expected, "{engine}");
        }
    }
}

/// A call the compiler refuses and a computed range with a step of zero
/// are the build's error too, under the clause, in the evaluator's
/// class.
#[test]
fn a_refused_call_and_a_zero_step_are_refused_at_build() {
    let cases = [
        (
            "hash(1, 2, 3)",
            "'hash(1, 2, 3)' is refused: line 2, col 8: `hash` takes 1 argument (`input`), and \
             got 3",
        ),
        (
            "0..10..(0 + 0)",
            "parse error in '0..10..(0 + 0)': range expression '0..10..(0 + 0)': step is zero",
        ),
    ];
    for (source, message) in cases {
        let src =
            format!("input cycle: u64\nfor p in {source} {{\n    x := u64_add(cycle, 1)\n}}\n");
        let expected = format!(
            "`for p in {source}` at line 2, col 1: for_each clause 'p in {source}': {message}"
        );
        for engine in every_mode() {
            if let Some(got) = build_failure(&src, engine) {
                assert_eq!(got, expected, "{engine}");
            }
        }
    }
}

/// A source that reads an extern, a run-time value, builds, and fails
/// when its traversal opens, as it did: its expression is built once,
/// over the extern as a wire of its type, and the value it computes for
/// the extern's value could not be computed, which the error says with
/// the value written in place of the placeholder.
#[test]
fn a_failing_run_time_source_still_fails_at_traverse() {
    let src = "input cycle: u64\nextern n: u64 = 18446744073709551615\nfor p in to_i64({n}) {\n    \
               x := u64_add(cycle, 1)\n}\n";
    let expected = format!(
        "`for p in to_i64({{n}})` at line 3, col 1: for_each clause 'p in to_i64({{n}})': \
         'to_i64(18446744073709551615)' could not be computed: {TO_I64_REASON}"
    );
    for engine in every_mode() {
        let mut kernel = match polydat::dsl::compile(src, &CompileOptions::default().engine(engine))
        {
            Ok(kernel) => kernel,
            Err(e) => {
                let message = e.to_string();
                assert!(mode_refused(&message), "{engine}: {message}");
                continue;
            }
        };
        let err = kernel.traverse_all().err().expect("the source fails");
        assert_eq!(err.to_string(), expected, "{engine}");
    }
}

/// A range whose bounds are computed is evaluated by its bounds at
/// build, never listed: a range of 10^14 values builds at once, and its
/// traversal holds that many tuples.
#[test]
fn a_huge_computed_range_is_held_by_its_bounds() {
    let src = "input cycle: u64\nfor p in 0..(100000000000000 + 0) {\n    x := u64_add(p, 1)\n}\n";
    for engine in every_mode() {
        let Ok(mut kernel) = polydat::dsl::compile(src, &CompileOptions::default().engine(engine))
        else {
            continue;
        };
        let stream = kernel.traverse(0).expect("the range opens");
        assert_eq!(stream.len(), 100_000_000_000_000, "{engine}");
    }
}

/// A source over a dataset that is not there fails the build, with the
/// dataset's resolve failure under the clause.
#[cfg(feature = "vectordata")]
#[test]
fn a_source_over_a_missing_dataset_is_refused_at_build_in_every_form() {
    for (form, program, head, in_module) in forms() {
        let written = "matching_profiles('nope', '')";
        let src = program.replace("{S}", written);
        let source = if in_module {
            "matching_profiles(\"nope\", \"\")"
        } else {
            written
        };
        let expected = format!(
            "{}for_each clause 'p in {source}': '{source}' could not be computed at build: \
             dataset_group_open: failed to resolve 'nope': ",
            head.replace("{S}", source)
        );
        for engine in every_mode() {
            if let Some(message) = build_failure(&src, engine) {
                assert!(
                    message.starts_with(&expected),
                    "{form} on {engine}:\n{message}"
                );
                assert!(message.contains("dataset 'nope' not found"), "{message}");
            }
        }
    }
}

/// Each engine's refusal of `src`, which must build on none.
fn refusals(src: &str) -> Vec<(Engine, String)> {
    [
        Engine::Interpreter(JitMode::Off),
        Engine::Closures(Provenance::Auto),
    ]
    .into_iter()
    .map(
        |engine| match polydat::dsl::compile(src, &CompileOptions::default().engine(engine)) {
            Ok(_) => panic!("{engine}: built\n{src}"),
            Err(e) => (engine, e.to_string()),
        },
    )
    .collect()
}

/// A `where` predicate that is no expression however its placeholders
/// are bound is refused when the program is built, though its source
/// reads a value the build does not know, rather than each time the
/// fold opens it.
#[test]
fn a_predicate_that_is_no_expression_is_refused_at_build() {
    let src = "input cycle: u64\nextern fo_n: u64 = 3\n\
               s := sum_of(for i in 0..{fo_n} where ({i} <) && ({i} < 3), map: to_f64(_))\n";
    for (engine, got) in refusals(src) {
        assert!(
            got.ends_with(
                "`for i in 0..{fo_n} where ({i} <) && ({i} < 3)` at line 3, col 13: the predicate \
                 `({i} <) && ({i} < 3)` is no expression: expected expression, got `)` at line 1, \
                 col 15"
            ),
            "{engine}: {got}"
        );
    }
}

/// A module body that binds a name twice is refused naming the binding
/// as the body writes it, not the node its inlined body lowers it to.
#[test]
fn a_module_body_that_binds_a_name_twice_is_refused_by_the_name() {
    let src = "input cycle: u64\nr_c() -> (a: u64, b: u64) := {\n    a := 1\n    b := 1\n    \
               b := 3\n}\nv := r_c().a\n";
    for (engine, got) in refusals(src) {
        assert_eq!(
            got,
            "module 'r_c' (line 2): its body binds `b` twice, at line 4, col 5 and at line 5, \
             col 5; a name is bound once in a scope",
            "{engine}"
        );
    }
}

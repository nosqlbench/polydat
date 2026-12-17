// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A strict zip pairs its children by position, so children of different
//! lengths have no pairing (comprehension_forms.md §3.3, §5 V7). What
//! the build can know, it refuses at build: a strict zip whose
//! children's lengths are all known when the program is built (literal
//! lists, ranges over constants, sources the build evaluates) and differ
//! is refused then, naming each child's length, in every form that
//! writes a comprehension, on every engine. `zip_truncate` and
//! `zip_cycle` of the same children build. A child whose length only the
//! run knows, a wire, leaves the check to the run: a fold over it fails
//! when it is read, with the same attributed message on every engine.

use polydat::dsl::compile::CompileOptions;
use polydat::{Engine, JitMode, Provenance};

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

/// Whether `message` is an engine's refusal of a provenance mode it does
/// not have, such as native code's of `push` alone.
fn mode_refused(message: &str) -> bool {
    message.contains(") engine refuses this program: ")
}

/// Each form that builds a comprehension, with the zip source `{S}` in
/// it over the elements `a` and `b`, and the head its refusal has ahead
/// of the clause's.
fn forms() -> Vec<(&'static str, &'static str, String)> {
    let at = |line: u32, col: u32| format!("`for (a, b) in {{S}}` at line {line}, col {col}: ");
    vec![
        (
            "a `for` statement",
            "input cycle: u64\nconst n := 2\nfor (a, b) in {S} {\n    x := u64_add(a, b)\n}\n",
            at(3, 1),
        ),
        (
            "a producer",
            "input cycle: u64\nconst n := 2\nps := for (a, b) in {S}\n",
            at(3, 7),
        ),
        (
            "a fold",
            "input cycle: u64\nconst n := 2\nadd2(acc: u64, a: u64, b: u64) -> (s: u64) := {\n    \
             s := acc + a * b\n}\ns := fold(for (a, b) in {S}, add2, cycle)\n",
            at(6, 11),
        ),
        (
            "a tile's `@for`",
            "input cycle: u64\nconst n := 2\ntile t := { @for (a, b) in {S} { ${a}${b}, } }\n",
            format!("tile 't': projection: {}", at(3, 1)),
        ),
        (
            "a nested tile `@for`",
            "input cycle: u64\nconst n := 2\ntile t := { @for k in 1..3 { @for (a, b) in {S} { \
             ${a}${b}, } } }\n",
            format!("tile 't': nested projection: {}", at(3, 1)),
        ),
    ]
}

/// The zips of different known lengths, each with the length of `a`'s
/// child and of `b`'s: literal lists, a range over a constant, and a
/// range whose bound the build computes.
const MISMATCHED: &[(&str, u64, u64)] = &[
    ("([1, 2, 3], [4, 5])", 3, 2),
    ("(0..{n}, [4, 5, 6])", 2, 3),
    ("(1..(2 + 3), 1..3)", 4, 2),
];

#[test]
fn a_strict_zip_of_known_different_lengths_is_refused_at_build_in_every_form() {
    for (form, program, head) in forms() {
        for &(zip, a, b) in MISMATCHED {
            let src = program.replace("{S}", zip);
            let expected = format!(
                "{}V7: zip in Strict mode: its children differ in length (`a`: {a}, `b`: {b}), \
                 and a strict zip pairs them by position to the end of each; `zip_truncate` \
                 pairs them to the shortest, and `zip_cycle` repeats the shorter",
                head.replace("{S}", zip)
            );
            for engine in every_mode() {
                match polydat::dsl::compile(&src, &CompileOptions::default().engine(engine)) {
                    Ok(_) => panic!("{form} on {engine}: the mismatched zip builds:\n{src}"),
                    Err(e) => {
                        let message = e.to_string();
                        if !mode_refused(&message) {
                            assert_eq!(message, expected, "{form} on {engine}:\n{src}");
                        }
                    }
                }
            }
        }
    }
}

/// A strict zip of children of one known length builds, and so do
/// `zip_truncate` and `zip_cycle` of children of different lengths, in
/// every form; the tile renders what each mode pairs.
#[test]
fn equal_lengths_and_the_truncate_and_cycle_modes_build_in_every_form() {
    for (form, program, _) in forms() {
        for zip in [
            "([1, 2, 3], 4..{n}+5)",
            "zip_truncate([1, 2, 3], [4, 5])",
            "zip_cycle([1, 2, 3], 0..{n})",
        ] {
            let src = program.replace("{S}", zip);
            for engine in every_mode() {
                if let Err(e) =
                    polydat::dsl::compile(&src, &CompileOptions::default().engine(engine))
                {
                    let message = e.to_string();
                    assert!(
                        mode_refused(&message),
                        "{form} on {engine}: {message}\n{src}"
                    );
                }
            }
        }
    }
    let src = "input cycle: u64\n\
               tile t := { @for (a, b) in zip_cycle([1, 2, 3], [4, 5]) { ${a}${b}, } }\n\
               tile u := { @for (a, b) in zip_truncate([1, 2, 3], [4, 5]) { ${a}${b}, } }\n";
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
        kernel.put_coordinates(&[0]);
        assert_eq!(
            kernel.pull("t").to_display_string(),
            "{ 14,25,34, }",
            "{engine}"
        );
        assert_eq!(
            kernel.pull("u").to_display_string(),
            "{ 14,25, }",
            "{engine}"
        );
    }
}

/// The failure of a strict zip one of whose children is a wire, read in
/// a fold, as every engine reports it.
const RUN_TIME_MISMATCH: &str = "fold at reducers.polydat line 161, col 10: the source failed: \
     zip strict: child lengths differ ([3, 5])\n  ↳ in a `fold` with no declared output while \
     evaluating (polydat)\n  ↳ inputs: [[0]=f64 0.0, [1]=f64 0.0, [2]=a vec_u64]";

/// A child whose length only the run knows, a list a binding computes
/// per cycle, builds, and the fold fails when it is read, with the same
/// message on every engine: the failure of the fold's evaluation,
/// never a panic of polydat's own.
#[test]
fn a_strict_zip_over_a_wire_fails_when_the_fold_is_read_on_every_engine() {
    polydat::set_panic_reporting_downstream(true);
    let src = "input cycle: u64\nfo_l := [cycle, 2, 3]\n\
               fo_zm(a: u64, b: u64) -> (y: f64) := {\n    y := to_f64(a * b)\n}\n\
               fo_z := sum_of(for (a, b) in (fo_l, [4, 5, 4, 5, 6]), map: fo_zm)\n";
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
        kernel.put_coordinates(&[0]);
        let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            kernel.pull("fo_z");
        }))
        .expect_err("the fold fails when it is read");
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        assert_eq!(message, RUN_TIME_MISMATCH, "{engine}");
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A node that fails at evaluation fails (engines.md §3.4)
//! with the same attributed message on every engine. The interpreter
//! enriches a node's panic with the node's name, the outputs it
//! feeds, the program's context, and the input values; a compiled
//! kernel catches the step's panic at the step boundary and enriches
//! it the same way. Only the `panicked at` line differs, since it
//! names the code that raised the panic, which is the engine's own.

use polydat::dsl::compile::compile_polydat_to_assembler;
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

fn engines() -> Vec<Engine> {
    let mut all = vec![Engine::Interpreter(JitMode::Off)];
    for m in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(m));
        // Native has no push-only kernel, so the factory refuses that
        // pair rather than building push-pull under its name.
        #[cfg(feature = "jit")]
        if m != Provenance::Push {
            all.push(Engine::Native(m));
        }
    }
    all
}

fn payload_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "<non-string payload>".into())
}

/// The message without its `panicked at` line.
fn without_location(msg: &str) -> String {
    msg.lines()
        .filter(|l| !l.trim_start().starts_with("↳ panicked at"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Compile on `engine`, drive with `drive`, pull every output; the
/// panic's message, or `None` where the engine refused the program.
/// Cones are off, so the failing node is the program's own on every
/// engine; `a_cone_names_the_member_that_failed` covers them.
fn failure(src: &str, engine: Engine, drive: &dyn Fn(&mut dyn Kernel)) -> Option<String> {
    failure_with(src, engine, JitMode::Off, drive)
}

fn failure_with(
    src: &str,
    engine: Engine,
    mode: JitMode,
    drive: &dyn Fn(&mut dyn Kernel),
) -> Option<String> {
    let mut asm = compile_polydat_to_assembler(src).expect("the program compiles");
    asm.set_jit_mode(mode);
    let mut k = match asm.compile_with(engine) {
        Ok(k) => k,
        Err(KernelError::Refused { .. }) => return None,
        Err(e) => panic!("{engine}: {e}"),
    };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drive(&mut *k);
        let outs: Vec<String> = k.output_names().iter().map(|s| s.to_string()).collect();
        for o in &outs {
            let _ = k.pull(o);
        }
    }));
    match r {
        Ok(()) => panic!("{engine}: the program did not fail"),
        Err(p) => Some(payload_text(p)),
    }
}

/// Every engine that accepts the program fails with the interpreter's
/// message, location aside, and the message carries the attribution.
fn assert_same_failure(src: &str, drive: &dyn Fn(&mut dyn Kernel), expect: &[&str]) {
    let want = failure(src, Engine::Interpreter(JitMode::Off), drive)
        .expect("the interpreter runs everything");
    for e in expect {
        assert!(want.contains(e), "interpreter message lacks {e:?}:\n{want}");
    }
    assert!(
        want.contains("↳ panicked at"),
        "interpreter message lacks the location:\n{want}"
    );
    for engine in engines() {
        let Some(got) = failure(src, engine, drive) else {
            continue;
        };
        assert_eq!(
            without_location(&got),
            without_location(&want),
            "{engine} reports the failure differently from the interpreter"
        );
    }
}

#[test]
fn a_predicate_violation_reads_the_same_on_every_engine() {
    let src = "input cycle: u64\ndoubled := mul(cycle, 2)\nchecked := in_range(doubled, 0, 5)\n";
    assert_same_failure(
        src,
        &|k| k.set_inputs(&[10]),
        &[
            "in_range",
            "↳ in node `in_range` (output checked)",
            "↳ inputs: [[0]=U64(20)]",
        ],
    );
}

#[test]
fn a_string_coercion_failure_reads_the_same_on_every_engine() {
    let src = "input cycle: u64\nextern s: str = \"12\"\nn := __str_to_u64(s)\n";
    assert_same_failure(
        src,
        &|k| {
            k.set_inputs(&[3]);
            k.set_input("s", polydat::ast::Value::Str("twelve".into()))
                .expect("s is an extern");
        },
        &[
            "value \"twelve\" is not a whole number.",
            "↳ in node `__str_to_u64` (output n)",
            "↳ inputs: [[0]=Str(\"twelve\")]",
        ],
    );
}

#[test]
fn the_attribution_names_the_context_and_the_original_message() {
    let src = "input cycle: u64\nchecked := in_range(cycle, 0, 5)\n";
    for engine in engines() {
        let Some(got) = failure(src, engine, &|k| k.set_inputs(&[7])) else {
            continue;
        };
        let first = got.lines().next().unwrap_or("");
        assert!(
            first.starts_with("in_range: value 7 outside [0, 5]"),
            "{engine}: the original message is not first:\n{got}"
        );
        assert!(
            got.contains("while evaluating"),
            "{engine}: no context line:\n{got}"
        );
    }
}

/// With cones on, the interpreter's program holds the fused node; its
/// failure names the member that failed, that member's outputs as the
/// program names them, and the program, exactly as the same failure
/// reads on the native engine (A7). The cone is not a frame of its own.
#[cfg(feature = "jit")]
#[test]
fn a_cone_names_the_member_that_failed() {
    let src = "input cycle: u64\ndoubled := mul(cycle, 2)\nchecked := in_range(doubled, 0, 5)\n";
    let got = failure_with(
        src,
        Engine::Interpreter(JitMode::Force),
        JitMode::Force,
        &|k| k.set_inputs(&[10]),
    )
    .expect("the interpreter runs everything");
    for e in [
        "in_range: value 20 outside [0, 5]",
        "↳ in node `in_range` (output checked) while evaluating (polydat)",
        "↳ inputs: [[0]=U64(20)]",
    ] {
        assert!(got.contains(e), "cone failure lacks {e:?}:\n{got}");
    }
    assert!(!got.contains("jit_cone"), "the cone is not a frame:\n{got}");
    let native = failure_with(
        src,
        Engine::Native(Provenance::Auto),
        JitMode::Force,
        &|k| k.set_inputs(&[10]),
    )
    .expect("native code runs everything");
    assert_eq!(
        got, native,
        "the fused interpreter and the native engine read alike"
    );
}

/// A compile-constant step that cannot be computed fails at *build*
/// with the same sentence on every engine — and that sentence is a
/// diagnosis, not a crash report.
///
/// Evaluation failures keep the `panicked at` line, and the module doc
/// above says why: it names the code that raised, which is the engine's
/// own. A build failure is a different thing. The reason is a property
/// of the program (`bad spec 's97'`), the user has none of polydat's
/// source, and a file and line there reads as an internal defect. No
/// engine carries one, so the same program fails one way on every
/// engine: `ConstantFold`, an error and never a panic.
#[test]
fn a_fold_failure_reads_the_same_on_every_engine() {
    let src = "p := partitions(\"s97\")\n";
    let mut seen: Vec<(String, String)> = Vec::new();

    for engine in engines() {
        let outcome = compile_polydat_to_assembler(src)
            .expect("it assembles")
            .compile_with(engine);
        let msg = match outcome {
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => e.to_string(),
            Ok(_) => panic!("{engine}: an unparseable partition spec must fail at build"),
        };
        assert!(
            msg.contains("bad spec"),
            "{engine}: the node's own reason must survive: {msg}"
        );
        assert!(
            !msg.to_lowercase().contains("panic"),
            "{engine}: a build error must not read as a crash: {msg}"
        );
        seen.push((format!("{engine}"), msg));
    }

    assert!(seen.len() > 1, "expected more than one engine to build");
    let (first_name, first) = &seen[0];
    for (name, msg) in &seen[1..] {
        assert_eq!(msg, first, "{name} differs from {first_name}");
    }
}

/// Every engine a clamp test runs: the interpreter with cones off,
/// automatic and forced, the closure tier, native code, and pure
/// native code.
fn clamp_engines() -> Vec<(Engine, JitMode)> {
    let mut all = vec![
        (Engine::Interpreter(JitMode::Off), JitMode::Off),
        (Engine::Closures(Provenance::Raw), JitMode::Off),
        (Engine::Closures(Provenance::PushPull), JitMode::Off),
    ];
    if cfg!(feature = "jit") {
        all.extend([
            (Engine::Interpreter(JitMode::Auto), JitMode::Auto),
            (Engine::Interpreter(JitMode::Force), JitMode::Force),
            (Engine::Native(Provenance::Raw), JitMode::Off),
            (Engine::Native(Provenance::PushPull), JitMode::Off),
            (Engine::PureNative(Provenance::Raw), JitMode::Off),
            (Engine::PureNative(Provenance::PushPull), JitMode::Off),
        ]);
    }
    all
}

/// A clamp whose literal bounds are inverted is refused when the
/// program is built, with the same sentence on every engine. The rule
/// is the node's validator, which the factory runs before any engine
/// sees the node: as a body assertion it fired on the interpreter and
/// the closure tier, and native code, which does not run the body,
/// answered `min` instead.
#[test]
fn inverted_literal_clamp_bounds_are_refused_on_every_engine() {
    for (src, reason) in [
        (
            "input cycle: u64\nb := clamp_f64(cycle, 53.50, 20.60)\n",
            "bad constant clamp_f64: min (53.5) must be <= max (20.6)",
        ),
        (
            "input cycle: u64\nb := clamp_f64(unit_interval(cycle), 2.0)\nc := clamp_f64(b, 3.0, 1.0)\n",
            "bad constant clamp_f64: min (3) must be <= max (1)",
        ),
        (
            "input cycle: u64\nb := clamp(cycle, 53, 20)\n",
            "bad constant clamp: min (53) must be <= max (20)",
        ),
    ] {
        for (engine, mode) in clamp_engines() {
            let msg = match polydat::dsl::compile::compile_polydat_with(src, engine) {
                Ok(_) => panic!("{engine} ({mode:?}) built inverted bounds:\n{src}"),
                Err(e) => e.to_string(),
            };
            assert!(
                msg.contains(reason),
                "{engine} ({mode:?}) refuses differently: {msg}"
            );
        }
    }
}

/// Bounds in order build and clamp alike on every engine, the equal
/// pair and the one-sided default included.
#[test]
fn ordered_clamp_bounds_answer_alike_on_every_engine() {
    let src = "input cycle: u64\n\
               f := to_f64(cycle)\n\
               a := clamp_f64(f, 20.60, 53.50)\n\
               b := clamp_f64(f, 5.0, 5.0)\n\
               c := clamp_f64(f, 60.0)\n\
               d := clamp(cycle, 20, 53)\n\
               e := clamp(cycle, 7, 7)\n";
    for cycle in [0u64, 30, 100] {
        let mut want: Option<Vec<String>> = None;
        for (engine, mode) in clamp_engines() {
            let mut asm = compile_polydat_to_assembler(src).expect("the program compiles");
            asm.set_jit_mode(mode);
            let mut k = asm
                .compile_with(engine)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            k.set_inputs(&[cycle]);
            let got: Vec<String> = ["a", "b", "c", "d", "e"]
                .iter()
                .map(|o| format!("{:?}", k.pull(o)))
                .collect();
            match &want {
                None => want = Some(got),
                Some(w) => assert_eq!(&got, w, "{engine} ({mode:?}) at cycle {cycle}"),
            }
        }
    }
}

/// A clamp node constructed directly, past the factory and its
/// validator, with bounds `clamp` cannot honour fails at evaluation
/// with the same attributed message on every engine: native code does
/// not lower such a pair, so the body that raises is the one that
/// runs everywhere.
#[test]
fn a_directly_built_clamp_with_inverted_bounds_fails_alike_on_every_engine() {
    use polydat::compile::assembly::{PolydatAssembler, WireRef};
    use polydat::library::arithmetic::Clamp;
    use polydat::library::sampling::icd::{ClampF64, UnitInterval};

    type Build = fn() -> PolydatAssembler;
    fn float_inverted() -> PolydatAssembler {
        float_clamp(53.5, 20.6)
    }
    fn float_nan() -> PolydatAssembler {
        float_clamp(0.0, f64::NAN)
    }
    fn float_clamp(min: f64, max: f64) -> PolydatAssembler {
        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_node(
            "u",
            Box::new(UnitInterval::new()),
            vec![WireRef::input("cycle")],
        );
        asm.add_node(
            "c",
            Box::new(ClampF64::new(min, max)),
            vec![WireRef::node("u")],
        );
        asm.add_output("out", WireRef::node("c"));
        asm
    }
    fn integer_inverted() -> PolydatAssembler {
        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_node(
            "c",
            Box::new(Clamp::new(53, 20)),
            vec![WireRef::input("cycle")],
        );
        asm.add_output("out", WireRef::node("c"));
        asm
    }

    let cases: [(&str, Build, &str); 3] = [
        ("clamp_f64 inverted", float_inverted, "min > max"),
        ("clamp_f64 NaN bound", float_nan, "NaN"),
        ("clamp inverted", integer_inverted, "min > max"),
    ];
    for (label, build, expect) in cases {
        let mut want: Option<String> = None;
        for (engine, mode) in clamp_engines() {
            let mut asm = build();
            asm.set_jit_mode(mode);
            let mut k = asm
                .compile_with(engine)
                .unwrap_or_else(|e| panic!("{label} on {engine}: {e}"));
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                k.set_inputs(&[3]);
                k.pull("out")
            }));
            let got = match r {
                Ok(v) => panic!("{label} on {engine} ({mode:?}) answered {v:?}"),
                Err(p) => without_location(&payload_text(p)),
            };
            assert!(
                got.contains(expect),
                "{label} on {engine} ({mode:?}) lacks {expect:?}:\n{got}"
            );
            match &want {
                None => want = Some(got),
                Some(w) => assert_eq!(
                    &got, w,
                    "{label}: {engine} ({mode:?}) reports the failure differently"
                ),
            }
        }
    }
}

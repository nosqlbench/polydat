// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A node that fails at evaluation fails (engines.md §3.4)
//! with the same attributed message on every engine. The interpreter
//! enriches a node's panic with the node's name, the outputs it
//! feeds, the program's context, and the input values; a compiled
//! kernel catches the step's panic at the step boundary and enriches
//! it the same way, to the byte: no engine names a source location of
//! its own, since native code that fails in an inline check has none.

use polydat::dsl::CompileOptions;
use polydat::dsl::compile::compile_to_assembler;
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
    failure_under(src, &CompileOptions::default(), engine, mode, drive)
}

/// [`failure_with`], compiled under `options`.
fn failure_under(
    src: &str,
    options: &CompileOptions,
    engine: Engine,
    mode: JitMode,
    drive: &dyn Fn(&mut dyn Kernel),
) -> Option<String> {
    let mut asm = compile_to_assembler(src, options).expect("the program compiles");
    asm.set_jit_mode(mode);
    let mut k = match asm.compile(engine) {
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
/// message, byte for byte, and the message carries the attribution and
/// no source location.
fn assert_same_failure(src: &str, drive: &dyn Fn(&mut dyn Kernel), expect: &[&str]) {
    assert_same_failure_under(src, &CompileOptions::default(), drive, expect);
}

/// [`assert_same_failure`], compiled under `options`, and with cones
/// automatic and forced on the interpreter and native as well.
fn assert_same_failure_under(
    src: &str,
    options: &CompileOptions,
    drive: &dyn Fn(&mut dyn Kernel),
    expect: &[&str],
) {
    let want = failure_under(
        src,
        options,
        Engine::Interpreter(JitMode::Off),
        JitMode::Off,
        drive,
    )
    .expect("the interpreter runs everything");
    for e in expect {
        assert!(want.contains(e), "interpreter message lacks {e:?}:\n{want}");
    }
    assert!(
        !want.contains("panicked at"),
        "the interpreter's message names a source location:\n{want}"
    );
    for engine in engines() {
        let Some(got) = failure_under(src, options, engine, JitMode::Off, drive) else {
            continue;
        };
        assert_eq!(
            got, want,
            "{engine} reports the failure differently from the interpreter"
        );
    }
    #[cfg(feature = "jit")]
    for mode in [JitMode::Auto, JitMode::Force] {
        for engine in [
            Engine::Interpreter(mode),
            Engine::Native(Provenance::Auto),
            Engine::PureNative(Provenance::Raw),
        ] {
            let Some(got) = failure_under(src, options, engine, mode, drive) else {
                continue;
            };
            assert_eq!(got, want, "{engine} with cones {mode:?}");
        }
    }
}

#[test]
fn a_predicate_violation_reads_the_same_on_every_engine() {
    let src =
        "input cycle: u64\ndoubled := mul(cycle, 2)\nchecked := assert_in_range(doubled, 0, 5)\n";
    assert_same_failure(
        src,
        &|k| k.put_coordinates(&[10]),
        &[
            "assert_in_range",
            "↳ in 'checked' (assert_in_range) while evaluating",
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
            k.put_coordinates(&[3]);
            k.set_input("s", polydat::ast::Value::Str("twelve".into()))
                .expect("s is an extern");
        },
        &[
            "value \"twelve\" is not a whole number.",
            "↳ in 'n' (__str_to_u64) while evaluating",
            "↳ inputs: [[0]=Str(\"twelve\")]",
        ],
    );
}

/// A failing call nested in an expression is named by the call at its
/// position, as a build refusal names it, and never by the node the
/// compiler made for it (`m__anon_0`) nor as "a part of an expression".
#[test]
fn a_nested_call_is_named_at_its_position_on_every_engine() {
    let src = "input cycle: u64\nm := add(assert_in_range(cycle, 0, 5), 1)\n";
    assert_same_failure(
        src,
        &|k| k.put_coordinates(&[6]),
        &[
            "assert_in_range: value 6 outside [0, 5]\n  ↳ in `assert_in_range(…)` at line 2, col \
             10 while evaluating (polydat)\n  ↳ inputs: [[0]=U64(6)]",
        ],
    );
}

/// A failing call in a module's body is named at its position in the
/// program's file, where the program defines the module, and at its
/// position in the module's own file with the program's call, where a
/// library file defines it (module_system.md §5).
#[test]
fn a_call_in_a_modules_body_is_named_where_it_is_written() {
    let own = "input cycle: u64\n\
               chk(x: u64) -> (y: u64) := {\n    y := add(assert_in_range(x, 0, 5), 1)\n}\n\
               o := chk(cycle)\n";
    assert_same_failure(
        own,
        &|k| k.put_coordinates(&[6]),
        &["↳ in `assert_in_range(…)` at line 3, col 14 while evaluating (polydat)"],
    );
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("failure_parity_lib");
    std::fs::create_dir_all(&dir).expect("the library directory");
    std::fs::write(
        dir.join("chk_lib.polydat"),
        "// A checker a program calls.\n\
         chk_lib(x: u64) -> (y: u64) := {\n    y := add(assert_in_range(x, 0, 5), 1)\n}\n",
    )
    .expect("the library file");
    let options = CompileOptions::default().lib_paths([dir]);
    assert_same_failure_under(
        "input cycle: u64\no := chk_lib(cycle)\n",
        &options,
        &|k| k.put_coordinates(&[6]),
        &[
            "↳ in `assert_in_range(…)` at chk_lib.polydat line 3, col 14, in `chk_lib` called \
             at line 2, col 6 while evaluating (polydat)",
        ],
    );
}

#[test]
fn the_attribution_names_the_context_and_the_original_message() {
    let src = "input cycle: u64\nchecked := assert_in_range(cycle, 0, 5)\n";
    for engine in engines() {
        let Some(got) = failure(src, engine, &|k| k.put_coordinates(&[7])) else {
            continue;
        };
        let first = got.lines().next().unwrap_or("");
        assert!(
            first.starts_with("assert_in_range: value 7 outside [0, 5]"),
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
    let src =
        "input cycle: u64\ndoubled := mul(cycle, 2)\nchecked := assert_in_range(doubled, 0, 5)\n";
    let got = failure_with(
        src,
        Engine::Interpreter(JitMode::Force),
        JitMode::Force,
        &|k| k.put_coordinates(&[10]),
    )
    .expect("the interpreter runs everything");
    for e in [
        "assert_in_range: value 20 outside [0, 5]",
        "↳ in 'checked' (assert_in_range) while evaluating (polydat)",
        "↳ inputs: [[0]=U64(20)]",
    ] {
        assert!(got.contains(e), "cone failure lacks {e:?}:\n{got}");
    }
    assert!(!got.contains("jit_cone"), "the cone is not a frame:\n{got}");
    let native = failure_with(
        src,
        Engine::Native(Provenance::Auto),
        JitMode::Force,
        &|k| k.put_coordinates(&[10]),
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
/// The reason is a property of the program (`bad spec 's97'`), the user
/// has none of polydat's source, and a file and line there would read
/// as an internal defect. No engine carries one, at build or at
/// evaluation, so the same program fails one way on every engine:
/// `ConstantFold`, an error and never a panic.
#[test]
fn a_fold_failure_reads_the_same_on_every_engine() {
    let src = "p := partitions(\"s97\")\n";
    let mut seen: Vec<(String, String)> = Vec::new();

    for engine in engines() {
        let outcome = compile_to_assembler(src, &CompileOptions::default())
            .expect("it assembles")
            .compile(engine);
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
            "bad constant clamp_u64: min (53) must be <= max (20)",
        ),
    ] {
        for (engine, mode) in clamp_engines() {
            let msg = match polydat::dsl::compile::compile(
                src,
                &polydat::dsl::compile::CompileOptions::default().engine(engine),
            ) {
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
            let mut asm = compile_to_assembler(src, &CompileOptions::default())
                .expect("the program compiles");
            asm.set_jit_mode(mode);
            let mut k = asm
                .compile(engine)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            k.put_coordinates(&[cycle]);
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
    use polydat::library::arithmetic::ClampU64;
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
            Box::new(ClampU64::new(53, 20)),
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
                .compile(engine)
                .unwrap_or_else(|e| panic!("{label} on {engine}: {e}"));
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                k.put_coordinates(&[3]);
                k.pull("out")
            }));
            let got = match r {
                Ok(v) => panic!("{label} on {engine} ({mode:?}) answered {v:?}"),
                Err(p) => payload_text(p),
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

/// Every engine and mode a build offers, the interpreter under each
/// cone mode among them.
fn every_engine_and_mode() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for m in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(m));
        if m != Provenance::Push {
            all.push(Engine::Native(m));
        }
    }
    if cfg!(feature = "jit") {
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

/// A read a test makes, by its label.
type Read<'a> = (&'a str, &'a dyn Fn(&mut dyn Kernel));

/// The message of the first read of `read` on `engine` after `drive`,
/// which must fail.
fn first_failure(
    src: &str,
    engine: Engine,
    drive: &dyn Fn(&mut dyn Kernel),
    read: &dyn Fn(&mut dyn Kernel),
) -> String {
    let mut k = polydat::dsl::compile::compile(
        src,
        &polydat::dsl::compile::CompileOptions::default().engine(engine),
    )
    .unwrap_or_else(|e| panic!("{engine}: {e}"));
    drive(&mut *k);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read(&mut *k)));
    match r {
        Ok(()) => panic!("{engine}: the read did not fail"),
        Err(p) => payload_text(p),
    }
}

/// When two nodes fail in one read, every engine reports the same one:
/// the failing node first in the program's canonical order, which is
/// declaration order where the wiring allows (engines.md §3.4). The
/// interpreter's pull reaches nodes by recursion, operands in port
/// order, and a compiled engine runs its steps and fused units in an
/// order of its own; neither decides which failure is reported. Here
/// `p` is `x`'s first operand and `q` is declared first, so the
/// recursion meets `p` first and the report is still `q`'s, whether
/// the read is a pull of `x`, a pull of every output, `eval`, or a read
/// of a set.
#[test]
fn of_two_failures_every_engine_reports_the_first_in_canonical_order() {
    use polydat::ast::Value;
    let src = "input cycle: u64\n\
        extern v: vec_f64\n\
        extern w: vec_f64\n\
        q := vec_add_f64(v, w)\n\
        p := vec_dot_f64(v, w)\n\
        x := p + vec_len_f64(q)\n";
    let drive = |k: &mut dyn Kernel| {
        k.set_input(
            "v",
            Value::VecF64(polydat::ast::SliceArc::from_vec(vec![1.0])),
        )
        .unwrap();
        k.set_input(
            "w",
            Value::VecF64(polydat::ast::SliceArc::from_vec(vec![1.0, 2.0])),
        )
        .unwrap();
        k.put_coordinates(&[3]);
    };
    let reads: [Read; 4] = [
        ("a pull of x", &|k| {
            let _ = k.pull("x");
        }),
        ("a pull of every output", &|k| {
            for o in k.output_names() {
                let _ = k.pull(&o);
            }
        }),
        ("eval", &|k| k.eval()),
        ("a read of a set", &|k| {
            let mut accessor =
                polydat::kernel::Accessor::bind(k, &["x", "p"]).expect("its outputs");
            let mut row = Vec::new();
            accessor.pull_into(&mut row);
        }),
    ];
    for (label, read) in reads {
        let want = first_failure(src, Engine::Interpreter(JitMode::Off), &drive, read);
        assert!(
            want.contains("in 'q' (vec_add_f64) while"),
            "{label}: the interpreter reports another node:\n{want}"
        );
        for engine in every_engine_and_mode() {
            let got = first_failure(src, engine, &drive, read);
            assert_eq!(got, want, "{label} on {engine}");
        }
    }
}

/// The same over two chains a compiled engine or a cone fuses: `a`'s
/// is declared first and fails at its last node, `b`'s fails too, and
/// `c` reads `b` first; every engine reports `a`'s, the first in the
/// canonical order, whichever chain it reached or ran first.
#[test]
fn of_two_failing_chains_every_engine_reports_the_first_declared() {
    let src = "input cycle: u64\n\
        extern s: u64 = 9223372036854775807\n\
        a := to_i64(hash(cycle) % 2 + s + 1)\n\
        b := to_i64(cycle + s)\n\
        c := b + a\n";
    let drive = |k: &mut dyn Kernel| k.put_coordinates(&[5]);
    let reads: [Read; 2] = [
        ("a pull of c", &|k| {
            let _ = k.pull("c");
        }),
        ("eval", &|k| k.eval()),
    ];
    for (label, read) in reads {
        let want = first_failure(src, Engine::Interpreter(JitMode::Off), &drive, read);
        assert!(
            want.contains("in 'a' (to_i64) while"),
            "{label}: the interpreter reports another node:\n{want}"
        );
        for engine in every_engine_and_mode() {
            let got = first_failure(src, engine, &drive, read);
            assert_eq!(got, want, "{label} on {engine}");
        }
    }
}

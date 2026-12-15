// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! One compile path behind every entry point. A source string, a parsed
//! file, or an assembler a host built by hand reaches the same graph and
//! the same kernel on every engine; the options mean the same thing
//! whichever entry point carries them; and what the interpreter refuses
//! under strict, every engine refuses.

use polydat::ast::Value;
use polydat::compile::assembly::{PolydatAssembler, WireRef};
use polydat::dsl::compile::{
    CompileOptions, compile, compile_interpreter, compile_interpreter_logged, compile_logged,
    compile_to_assembler,
};
use polydat::dsl::events::CompileEventLog;
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

const SRC: &str = "input cycle: u64\nh := hash(cycle)\nk := mod_wire(h, 7)\ns := \"k={k}\"\n";

/// Every engine a build can name; a refusal is skipped, as elsewhere.
fn engines() -> Vec<Engine> {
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

fn values(k: &mut dyn Kernel, cycle: u64) -> Vec<Value> {
    k.put_coordinates(&[cycle]);
    k.output_names().iter().map(|o| k.pull(o)).collect()
}

#[test]
fn every_entry_point_reaches_the_same_kernel() {
    let mut oracle = compile_interpreter(SRC, &CompileOptions::default()).unwrap();
    let want: Vec<Value> = values(&mut oracle, 5);
    let options = CompileOptions::default();
    let mut log = CompileEventLog::new();
    let mut kernels: Vec<(&str, Box<dyn Kernel>)> = vec![
        ("compile", compile(SRC, &CompileOptions::default()).unwrap()),
        ("compile", compile_logged(SRC, &options, &mut log).unwrap()),
        (
            "compile_interpreter",
            Box::new(compile_interpreter(SRC, &options).unwrap()),
        ),
        (
            "compile_interpreter_logged",
            Box::new(
                compile_interpreter_logged(
                    SRC,
                    &CompileOptions::default(),
                    &mut CompileEventLog::new(),
                )
                .unwrap(),
            ),
        ),
        (
            "compile_to_assembler",
            compile_to_assembler(SRC, &CompileOptions::default())
                .unwrap()
                .compile(polydat::Engine::default())
                .unwrap(),
        ),
        (
            "compile_to_assembler",
            Box::new(
                compile_to_assembler(SRC, &options)
                    .unwrap()
                    .compile_interpreter()
                    .unwrap(),
            ),
        ),
    ];
    for engine in engines() {
        if let Ok(k) = compile(SRC, &CompileOptions::default().engine(engine)) {
            kernels.push(("compile", k));
        }
        if let Ok(k) = compile(SRC, &options.clone().engine(engine)) {
            kernels.push(("compile", k));
        }
        if let Ok(k) = compile_to_assembler(SRC, &CompileOptions::default())
            .unwrap()
            .compile(engine)
        {
            kernels.push(("PolydatAssembler::compile_with", k));
        }
    }
    for (name, k) in kernels.iter_mut() {
        assert_eq!(
            k.output_names(),
            oracle.output_names(),
            "{name} on {}",
            k.engine()
        );
        assert_eq!(values(k.as_mut(), 5), want, "{name} on {}", k.engine());
    }
}

/// The assembler a host builds by hand is the same first-class road to a
/// kernel: nodes and wires added one by one compile on every engine to
/// what the same graph from source computes.
#[test]
fn a_hand_built_assembler_compiles_on_every_engine() {
    fn build() -> PolydatAssembler {
        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        use polydat::ast::PortType;
        let ctx = polydat::dsl::factory::BuildContext::default();
        let hash = polydat::dsl::factory::build_node(
            &ctx,
            "hash",
            &[WireRef::input("cycle")],
            &[PortType::U64],
            &[],
        )
        .unwrap();
        asm.add_node("h", hash, vec![WireRef::input("cycle")]);
        let m = polydat::dsl::factory::build_node(
            &ctx,
            "mod",
            &[WireRef::node("h")],
            &[PortType::U64],
            &[polydat::dsl::ConstArg::Int(7)],
        )
        .unwrap();
        asm.add_node("k", m, vec![WireRef::node("h")]);
        asm.add_output("h", WireRef::node("h"));
        asm.add_output("k", WireRef::node("k"));
        asm
    }
    fn hk(k: &mut dyn Kernel) -> (Value, Value) {
        k.put_coordinates(&[9]);
        (k.pull("h"), k.pull("k"))
    }
    let mut from_source = compile_interpreter(
        "input cycle: u64\nh := hash(cycle)\nk := mod(h, 7)\n",
        &CompileOptions::default(),
    )
    .unwrap();
    let want = hk(&mut from_source);
    let mut p1 = build().compile_interpreter().unwrap();
    assert_eq!(hk(&mut p1), want);
    for engine in engines() {
        let mut k = match build().compile(engine) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => panic!("{engine}: {e}"),
        };
        assert_eq!(hk(k.as_mut()), want, "{engine}");
    }
    let mut default = build().compile(polydat::Engine::default()).unwrap();
    // The default engine, in the provenance mode the selector chose.
    assert!(matches!(
        (default.engine(), Engine::default()),
        (Engine::Native(_), Engine::Native(_)) | (Engine::Closures(_), Engine::Closures(_))
    ));
    assert_eq!(hk(default.as_mut()), want);
}

/// What strict refuses, it refuses on every engine: an implicit adapter
/// between a float wire and an integer port is an error under
/// `strict: true` whichever engine the options reach.
#[test]
fn strict_refuses_implicit_coercions_on_every_engine() {
    let src = "input cycle: u64\nh := hash(cycle)\nf := sqrt(h)\n";
    let strict = CompileOptions::default().strict(true);
    assert!(compile_interpreter(src, &strict).is_err());
    for engine in engines() {
        let outcome = compile(src, &strict.clone().engine(engine));
        assert!(
            matches!(
                outcome,
                Err(KernelError::Assembly(_)) | Err(KernelError::Source(_))
            ),
            "{engine}: strict must refuse the implicit coercion, got {:?}",
            outcome.map(|k| k.engine())
        );
        let lax = compile(src, &CompileOptions::default().engine(engine));
        assert!(
            lax.is_ok() || matches!(lax, Err(KernelError::Refused { .. })),
            "{engine}: {:?}",
            lax.err()
        );
    }
}

/// The extended API is a subtrait, not a hidden corner of the core one.
///
/// `compile_slots` hands back a `Box<dyn SlotKernel>`, so a caller
/// reaches the slot surface — an output bound by its buffer slot, a raw
/// `u64`, an evaluation that returns one — without naming a kernel type, and the same box
/// upcasts to `Box<dyn Kernel>` wherever the ordinary surface will do.
/// The interpreter is refused rather than half-answered: it holds typed
/// `Value` buffers and has no slot to name.
#[test]
fn the_slot_surface_is_a_subtrait_reachable_without_a_kernel_type() {
    use polydat::SlotKernel;

    let mut oracle = compile_interpreter(SRC, &CompileOptions::default()).unwrap();
    let want = values(&mut oracle, 5);

    for engine in engines() {
        if matches!(engine, Engine::Interpreter(_)) {
            // Honestly refused, with a reason that says why and what to
            // ask for instead.
            match compile_to_assembler(SRC, &CompileOptions::default())
                .unwrap()
                .compile_slots(engine)
            {
                Err(KernelError::Refused { reason, .. }) => {
                    assert!(reason.contains("slot"), "{reason}")
                }
                Err(e) => panic!("expected a refusal naming the slot buffer, got {e}"),
                Ok(_) => panic!("the interpreter has no slot buffer to hand back"),
            }
            continue;
        }
        let mut k = match compile_to_assembler(SRC, &CompileOptions::default())
            .unwrap()
            .compile_slots(engine)
        {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => panic!("{engine}: {e}"),
        };
        // The extended surface: an output bound by its slot, then an
        // evaluation that returns the raw word rather than a `Value`.
        let raw = polydat::SlotReader::bind(k.as_mut(), &["k"])
            .expect("a named output")
            .eval_for(&[5], 0);
        assert_eq!(raw, SlotKernel::output_word(k.as_ref(), "k"));

        // And the core surface, on the same box, because the extended
        // trait extends it. No second build, no downcast.
        assert_eq!(k.engine(), engine_of(engine, k.engine()));
        assert_eq!(values(k.as_mut(), 5), want, "{engine}");
        assert_eq!(k.pull("k").as_u64(), raw, "{engine}");
    }
}

/// `Auto` delegates the provenance choice, so the reported engine is
/// the tier that was asked for with whatever mode the selector took.
fn engine_of(asked: Engine, reported: Engine) -> Engine {
    match (asked, reported) {
        (Engine::Closures(Provenance::Auto), r @ Engine::Closures(_)) => r,
        (Engine::Native(Provenance::Auto), r @ Engine::Native(_)) => r,
        (Engine::PureNative(Provenance::Auto), r @ Engine::PureNative(_)) => r,
        _ => asked,
    }
}

/// The pure native tier is an engine a host names like any other: it
/// arrives through the same options, it reports itself rather than the
/// hybrid it is the differential for, and a provenance mode it has no
/// kernel for is refused instead of answered with another.
#[test]
#[cfg(feature = "jit")]
fn the_pure_tier_names_itself_and_refuses_the_modes_it_lacks() {
    let mut oracle = compile_interpreter(SRC, &CompileOptions::default()).unwrap();
    let want = values(&mut oracle, 5);

    for prov in [Provenance::Auto, Provenance::Raw, Provenance::PushPull] {
        let engine = Engine::PureNative(prov);
        let mut k = compile(SRC, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        // The tier it ran, not the `Native` tier it stands behind.
        let ran = k.engine();
        assert!(
            matches!(ran, Engine::PureNative(_)),
            "{engine}: reported {ran}",
        );
        // A named mode is the mode; `Auto` delegated the choice.
        if prov != Provenance::Auto {
            assert_eq!(ran, engine, "a named mode is honoured or refused");
        }
        assert_eq!(values(k.as_mut(), 5), want, "{engine}");
    }

    // Push and pull have no pure kernel, so they are refusals naming
    // the engine, not silent substitutions of push+pull.
    for prov in [Provenance::Push, Provenance::Pull] {
        let engine = Engine::PureNative(prov);
        match compile(SRC, &CompileOptions::default().engine(engine)) {
            Err(KernelError::Refused {
                engine: named,
                reason,
            }) => {
                assert!(matches!(named, Engine::PureNative(_)), "{named}");
                assert!(reason.contains("pure native"), "{reason}");
            }
            other => panic!(
                "{engine}: expected a refusal, got {:?}",
                other.map(|k| k.engine())
            ),
        }
    }
}

/// What is knowable at build is known at build, and fails at build. A
/// step no input reaches runs once while the kernel is being built, so
/// a constant that cannot be computed reports it then rather than on
/// the first pull.
///
/// Every engine does this and reports it the same way: the same
/// `KernelError` variant, and a message carrying the node's own
/// failure. It is `ConstantFold` and not `Refused` because no engine is
/// declining a program the others accept — the value cannot be
/// computed anywhere. The pure tier keeps no step list, so its
/// constants are compiled a second time into an entry of their own and
/// run over the same buffer to reach the same rule.
#[test]
fn every_engine_folds_its_constants_at_build() {
    let src = "input cycle: u64\nn := to_i64(18446744073709551615)\nv := n + 1\n";
    for engine in engines() {
        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            compile(src, &CompileOptions::default().engine(engine)).map(|k| k.engine())
        }))
        .unwrap_or_else(|_| panic!("{engine}: a build failure is an error, never a panic"));
        match built {
            Err(KernelError::ConstantFold { reason }) => assert!(
                reason.contains("i64::MAX") && reason.contains("to_i64"),
                "{engine}: the message carries the node's own failure: {reason}",
            ),
            other => panic!(
                "{engine}: a constant that cannot be computed is a ConstantFold error at \
                 build, got {other:?}",
            ),
        }
    }
    // The same node with the divisor on a wire is not a constant, so
    // nothing runs it at build and every engine accepts the program.
    // The rule is about what is knowable at build, not about the node.
    let dynamic = "input cycle: u64\nn := to_i64(cycle)\n";
    for engine in engines() {
        assert!(
            compile(dynamic, &CompileOptions::default().engine(engine)).is_ok(),
            "{engine}: a dynamic divisor is not a compile-time constant",
        );
    }
}

/// `Native` and `PureNative` differ in one thing: what becomes of a node
/// with no native form. `Native` runs that node's closure and always
/// succeeds, so it can never tell a host whether its program went fully
/// native; the pure tier refuses and names the node, which is the whole
/// reason to ask for it. Every node in this library lowers today, so the
/// two agree here — what this pins is that they agree in value and that
/// each reports its own tier.
#[test]
#[cfg(feature = "jit")]
fn the_two_native_tiers_agree_in_value_and_differ_in_name() {
    let mut hybrid = compile(
        SRC,
        &CompileOptions::default().engine(Engine::Native(Provenance::Auto)),
    )
    .unwrap();
    let mut pure = compile(
        SRC,
        &CompileOptions::default().engine(Engine::PureNative(Provenance::Auto)),
    )
    .unwrap();
    assert!(matches!(hybrid.engine(), Engine::Native(_)));
    assert!(matches!(pure.engine(), Engine::PureNative(_)));
    assert_eq!(values(hybrid.as_mut(), 9), values(pure.as_mut(), 9));
}

/// The diagnostic entry point diagnoses the program it would compile.
///
/// `compile_checked` builds the same program the kernel entry
/// points build, pragmas and source text included, so a host is never
/// told a program is fine and then has it refused, or the reverse.
/// It goes through `compile_ast` on the default
/// engine, so it accepts exactly what `compile` accepts,
/// across the shapes that depend on the pragmas and the source text.
///
/// `compile_to_assembler` is the one entry point that may
/// disagree, and only about `for`: an assembler holds no traversal, so
/// it refuses a program with one and says so. That is a property of
/// what an assembler is, not a second opinion about the program.
#[test]
fn the_diagnostic_entry_point_agrees_with_the_compile_it_diagnoses() {
    use polydat::dsl::compile::compile_checked;

    for (label, src) in [
        ("plain", "input cycle: u64\nh := hash(cycle)\n"),
        (
            "traversal",
            "input cycle: u64\nfor k in 1..3 {\n  y := k * 10\n}\n",
        ),
        (
            "pragma",
            "pragma strict_types\ninput cycle: u64\nh := hash(cycle)\n",
        ),
        ("tile", "input cycle: u64\ntile t := \"c=${cycle}\"\n"),
        (
            "module",
            "input cycle: u64\nd(a: u64) -> (o: u64) := {\n  o := a + 1\n}\nx := d(cycle)\n",
        ),
        ("broken", "input cycle: u64\nh := no_such_function(cycle)\n"),
    ] {
        let compiles = compile(src, &CompileOptions::default()).is_ok();
        let (checked, report) = compile_checked(src, &CompileOptions::default());
        assert_eq!(
            checked.is_ok(),
            compiles,
            "{label}: the diagnostic entry disagrees with the compile it diagnoses"
        );
        assert_eq!(
            report.errors().is_empty(),
            compiles,
            "{label}: the report should carry an error exactly when the compile fails"
        );
    }

    // The assembler's one documented disagreement, and only that one.
    assert!(
        compile_to_assembler(
            "input cycle: u64\nh := hash(cycle)\n",
            &CompileOptions::default()
        )
        .is_ok()
    );
    assert!(
        compile_to_assembler(
            "input cycle: u64\nfor k in 1..3 {\n  y := k * 10\n}\n",
            &CompileOptions::default()
        )
        .is_err(),
        "an assembler holds no traversal, so it refuses a program with one"
    );
}

/// The logged interpreter compile is the plain one with a log: a program
/// with a traversal compiles through it, as it does everywhere else.
#[test]
fn the_logged_compile_accepts_a_traversal() {
    let src = "input cycle: u64\nfor k in 1..3 {\n  y := k * 10\n}\n";
    let mut log = CompileEventLog::new();
    let k = compile_interpreter_logged(src, &CompileOptions::default(), &mut log)
        .expect("a for statement compiles with a log");
    assert_eq!(k.traversals().len(), 1);
}

/// A cursor extent computed from a constant expression is resolved on
/// every engine, not only on the interpreter: `cursor_schemas` reports
/// the same extent whichever engine built the kernel.
#[test]
fn deferred_cursor_extents_resolve_on_every_engine() {
    let src = "input cycle: u64\nn := 10 + 5\ncursor q = range(0, n)\nv := hash(q.ordinal)\n";
    let want = compile_interpreter(src, &CompileOptions::default())
        .unwrap()
        .cursor_schemas()[0]
        .extent();
    assert_eq!(want, Some(15));
    for engine in engines() {
        let k = match compile(src, &CompileOptions::default().engine(engine)) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => panic!("{engine}: {e}"),
        };
        assert_eq!(k.cursor_schemas()[0].extent(), want, "{engine}");
    }
}

/// A module the program defines is visible inside its `for` bodies
/// whichever way the program was compiled: from a string with no source
/// directory, the body resolves the module from the program, not from a
/// file on disk.
#[test]
fn a_program_module_is_visible_inside_a_traversal_body() {
    let src = "\
input cycle: u64
twice(x: u64) -> (y: u64) := {
  y := x * 2
}
for k in 1..4 {
  d := twice(k)
}
";
    for engine in engines() {
        let mut k = match compile(src, &CompileOptions::default().engine(engine)) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => panic!("{engine}: {e}"),
        };
        k.put_coordinates(&[0]);
        let streams = k.traverse_all().unwrap();
        let mut seen = Vec::new();
        for s in &streams {
            for i in 0..s.len() {
                let mut act = s.activation(i).unwrap();
                act.kernel.put_coordinates(&[0]);
                seen.push(act.kernel.pull("d").as_u64());
            }
        }
        assert_eq!(seen, vec![2, 4, 6], "{engine}");
    }
}

/// Asking for no engine gets the build's default, which is compiled
/// code — not the interpreter.
///
/// This is the rule the plainest entry point is most able to break
/// quietly: it hands back `dyn Kernel` either way, so a body that built
/// the interpreter would look right at every call site and cost every
/// caller the ladder. The engine is a value the options carry, and the default
/// value is the most native form the build has.
#[test]
fn the_engine_less_entry_points_build_the_default_engine() {
    let src = "out := hash(cycle)\n";
    let expected = Engine::default();

    for (name, kernel) in [
        (
            "compile",
            compile(src, &CompileOptions::default()).expect("it compiles"),
        ),
        (
            "compile",
            compile(src, &CompileOptions::default()).expect("it compiles"),
        ),
        (
            "compile",
            compile(src, &CompileOptions::default()).expect("it compiles"),
        ),
    ] {
        let got = kernel.engine();
        assert_ne!(
            got,
            Engine::Interpreter(JitMode::Off),
            "{name} built the interpreter; an engine-less entry point builds {expected}"
        );
        assert!(
            matches!(got, Engine::Native(_) | Engine::Closures(_)),
            "{name} built {got}, which is neither tier of {expected}"
        );
    }
}

/// The interpreter is reachable, and reached by name. It is the
/// oracle a differential test compares against, so it has to be, and
/// a caller that wants it says so.
#[test]
fn the_interpreter_is_reached_by_naming_it() {
    let src = "out := hash(cycle)\n";

    let named = compile_interpreter(src, &CompileOptions::default()).expect("it compiles");
    assert!(
        matches!(Kernel::engine(&named), Engine::Interpreter(_)),
        "compile_interpreter must build the interpreter"
    );

    let mut configured = {
        let options = CompileOptions::default().engine(Engine::Interpreter(JitMode::Off));
        compile(src, &options).expect("it compiles")
    };
    assert!(
        matches!(configured.engine(), Engine::Interpreter(_)),
        "an engine asked for in the options is the engine that is built"
    );

    // And it computes what the default engine computes: the oracle is
    // an oracle, not a different program.
    let mut default_engine = compile(src, &CompileOptions::default()).expect("it compiles");
    for cycle in [0u64, 1, 7, 99] {
        assert_eq!(
            values(configured.as_mut(), cycle),
            values(default_engine.as_mut(), cycle),
            "cycle {cycle}"
        );
    }
}

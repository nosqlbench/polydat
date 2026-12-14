// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! One kernel API for every engine (engines.md §3.5). A host
//! names an engine, gets a `Box<dyn Kernel>` or one error type, and
//! drives every engine through the same calls: coordinates, externs,
//! cursors, evaluation, typed reads, and sharing across threads. Every
//! engine that accepts a program computes what the interpreter does.

use polydat::ast::Value;
use polydat::dsl::CompileOptions;
use polydat::dsl::compile::{compile, compile_to_assembler};
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

/// The output `name` read by its position in an `Accessor` bound to it:
/// the positional road a host reads a fixed output through, beside
/// `pull` by name.
fn read_bound(k: &mut dyn Kernel, name: &str) -> Value {
    polydat::kernel::Accessor::bind(k, &[name])
        .expect("an output")
        .pull_at(0)
}

/// Every engine and provenance mode a host can name **and get**.
/// `Native(Push)` is absent because native code has no push-only
/// kernel and the factory refuses the pair rather than substituting
/// push-pull; `a_config_that_cannot_be_realized_is_refused` covers it.
fn engines() -> Vec<Engine> {
    let modes = [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
        Provenance::Auto,
    ];
    let mut all = vec![Engine::Interpreter(JitMode::Auto)];
    for m in modes {
        all.push(Engine::Closures(m));
        if m != Provenance::Push {
            all.push(Engine::Native(m));
        }
    }
    all
}

/// A program over every input kind: a coordinate, externs with and
/// without a default, a seeded cursor, and outputs of scalar, string,
/// and JSON types.
const SRC: &str = r#"
input cycle: u64
extern scale: u64 = 10
extern region: str = "us-east"
cursor q = range(0, 1000) over "*/4"
h := hash(cycle)
id := mod_wire(h, scale)
key := "{region}/{id}"
n := cardinality(q.cursor)
s := start_of(q.cursor)
doc := json_object(json_with("id", id), json_with("key", key))
"#;

const OUTPUTS: [&str; 6] = ["h", "id", "key", "n", "s", "doc"];

fn partition(idx: usize) -> polydat::iteration::cursor_partition::Partition {
    compile_to_assembler(SRC, &CompileOptions::default())
        .unwrap()
        .cursor_schemas()[0]
        .partitions
        .as_ref()
        .unwrap()[idx]
}

/// Drive one kernel through the trait and return every output per
/// cycle, after the same extern and cursor writes on each.
fn drive(k: &mut dyn Kernel, cycles: &[u64]) -> Vec<Vec<Value>> {
    k.set_input("scale", Value::U64(1000)).unwrap();
    k.set_input("region", Value::Str("eu-west".into())).unwrap();
    k.set_cursor("q", &partition(2)).unwrap();
    cycles
        .iter()
        .map(|&c| {
            k.put_coordinates(&[c]);
            OUTPUTS.iter().map(|o| k.pull(o)).collect()
        })
        .collect()
}

fn same(want: &[Vec<Value>], got: &[Vec<Value>], engine: Engine) {
    for (c, (w, g)) in want.iter().zip(got).enumerate() {
        for (i, o) in OUTPUTS.iter().enumerate() {
            assert_eq!(
                w[i].port_type(),
                g[i].port_type(),
                "{engine}: `{o}` at row {c}: type"
            );
            assert_eq!(
                w[i].to_display_string(),
                g[i].to_display_string(),
                "{engine}: `{o}` at row {c}"
            );
        }
    }
}

#[test]
fn every_engine_is_driven_alike_and_agrees_with_the_interpreter() {
    let cycles = [0u64, 1, 7, 250, 999];
    let mut p1 = compile(
        SRC,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Auto)),
    )
    .unwrap();
    assert_eq!(p1.engine(), Engine::Interpreter(JitMode::Auto));
    let want = drive(p1.as_mut(), &cycles);
    // The extern writes took: the key names the region the host set.
    assert!(want[0][2].to_display_string().starts_with("eu-west/"));
    for engine in engines() {
        // Every engine runs it: the partition family has no native
        // lowering, and the native tier runs those nodes as closures.
        let kernel = compile(SRC, &CompileOptions::default().engine(engine));
        // `Engine::Native` builds in every configuration: without the
        // `jit` feature its kernel simply has no native segment in it.
        // An architecture with no code generator keeps every engine it
        // can actually build.
        let mut k = kernel.unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert!(matches!(
            (k.engine(), engine),
            (Engine::Interpreter(_), Engine::Interpreter(_))
                | (Engine::Closures(_), Engine::Closures(_))
                | (Engine::Native(_), Engine::Native(_))
        ));
        assert_eq!(
            {
                let mut names = k.input_names();
                names.sort();
                names
            },
            {
                let mut names = p1.input_names();
                names.sort();
                names
            },
            "{engine}: inputs"
        );
        assert_eq!(
            k.output_type("key"),
            p1.output_type("key"),
            "{engine}: output type"
        );
        assert_eq!(
            k.externs()
                .iter()
                .map(|(n, _)| n.clone())
                .collect::<std::collections::BTreeSet<_>>(),
            p1.externs()
                .iter()
                .map(|(n, _)| n.clone())
                .collect::<std::collections::BTreeSet<_>>(),
            "{engine}: externs"
        );
        assert_eq!(k.cursor_schemas().len(), 1, "{engine}: cursors");
        let got = drive(k.as_mut(), &cycles);
        same(&want, &got, engine);
    }
}

#[test]
fn a_program_is_shared_across_threads_on_every_engine() {
    let cycles = [3u64, 4, 5];
    let mut p1 = compile(
        SRC,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Auto)),
    )
    .unwrap();
    let want = drive(p1.as_mut(), &cycles);
    for engine in engines() {
        let Ok(kernel) = compile(SRC, &CompileOptions::default().engine(engine)) else {
            continue;
        };
        let program = kernel.into_program();
        assert!(matches!(
            (program.engine(), engine),
            (Engine::Interpreter(_), Engine::Interpreter(_))
                | (Engine::Closures(_), Engine::Closures(_))
                | (Engine::Native(_), Engine::Native(_))
        ));
        let results: Vec<Vec<Vec<Value>>> = (0..3)
            .map(|_| {
                let program = std::sync::Arc::clone(&program);
                std::thread::spawn(move || {
                    let mut k = program.create_kernel();
                    drive(k.as_mut(), &cycles)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect();
        for got in &results {
            same(&want, got, engine);
        }
    }
}

/// An extern cleared after the build reads `None`, not a panic.
///
/// The `None` rule has one predicate, shared by the interpreter's
/// cone planner and the hybrid's segment batcher: fused code answers a
/// `None` on a boundary input with `None` on all of its outputs, and a
/// node that would have consumed the `None` and kept going may join
/// only when every input comes from inside, where none can arrive. The
/// batcher does not decide from a build-time snapshot of which externs
/// are unset, because a host can clear one after the build.
///
/// The pure tier is the exception and says so: it is native code with
/// no closure to propagate a `None` through, so it refuses at the pull
/// with a message naming both ways an extern ends up without a value.
#[test]
fn an_extern_cleared_after_the_build_reads_none() {
    const SRC: &str =
        "input cycle: u64\nextern tag: str = \"t\"\nlabel := str_concat(tag, \"-x\")\n";
    for engine in engines() {
        let Ok(mut k) = compile(SRC, &CompileOptions::default().engine(engine)) else {
            continue;
        };
        // Clearing is an ordinary write, accepted on every engine.
        k.set_input("tag", Value::None)
            .unwrap_or_else(|e| panic!("{engine}: clearing an extern is a write: {e:?}"));
        k.put_coordinates(&[1]);

        let pulled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("label")));
        if matches!(engine, Engine::PureNative(_)) {
            let payload = pulled.expect_err("the pure tier cannot carry a None and refuses");
            let text = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_default();
            assert!(
                text.contains("cannot carry") && text.contains("cleared"),
                "{engine}: the refusal should name why and what to run instead: {text}"
            );
            continue;
        }
        assert_eq!(
            pulled.unwrap_or_else(|_| panic!("{engine}: a cleared extern is a None, not a panic")),
            Value::None,
            "{engine}"
        );
    }
}

/// An unset extern answers for the outputs that read it and no others,
/// on all four engines and in both of pure native's provenance modes.
/// An output that does not read it is served, by name and by index; one
/// that reads it answers `None`, and pure native, which cannot carry a
/// `None`, refuses that pull alone, naming the extern.
#[test]
fn only_a_pull_that_reads_an_unset_extern_is_refused() {
    const SRC: &str = "input cycle: u64\nextern mode: str\nextern retries: u64 = 2\n\
                       label := str_concat(mode, \"-x\")\ntries := u64_add(retries, cycle)\n";
    let mut all = vec![
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::PushPull),
        Engine::Closures(Provenance::Raw),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::PushPull));
        all.push(Engine::Native(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Raw));
    }
    for engine in all {
        let mut k = compile(SRC, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.put_coordinates(&[1]);
        for round in ["declared without a default", "cleared by a host"] {
            assert_eq!(k.pull("tries"), Value::U64(3), "{engine}: {round}");
            assert_eq!(
                read_bound(k.as_mut(), "tries"),
                Value::U64(3),
                "{engine}: {round}"
            );
            for by_index in [false, true] {
                let pulled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if by_index {
                        read_bound(k.as_mut(), "label")
                    } else {
                        k.pull("label")
                    }
                }));
                if matches!(engine, Engine::PureNative(_)) {
                    let payload = pulled.expect_err("pure native refuses a pull reading `mode`");
                    let text = payload
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                        .unwrap_or_default();
                    assert!(
                        text.contains("extern 'mode'") && text.contains("pure native"),
                        "{engine}: {round}: {text}"
                    );
                } else {
                    assert_eq!(
                        pulled.unwrap_or_else(|_| panic!("{engine}: {round}: a None, not a panic")),
                        Value::None,
                        "{engine}: {round}"
                    );
                }
            }
            k.set_input("mode", Value::Str("m".into()))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            assert_eq!(
                k.pull("label"),
                Value::Str("m-x".into()),
                "{engine}: {round}"
            );
            k.set_input("mode", Value::None)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
        }
    }
}

/// A `const` that reads an unset extern is evaluated when the kernel is
/// built. The interpreter, the closure tier and native code give the
/// const `None` and build; pure native, which cannot carry a `None`,
/// refuses the build with `KernelError::ConstInit`, and the message
/// names the const, names the extern, and says what to do about it: a
/// default in the extern's declaration, or the `native` engine. With
/// the default the same program builds on pure native.
#[test]
fn a_const_reading_an_unset_extern_is_refused_by_pure_native_naming_both() {
    const SRC: &str = "input cycle: u64\nextern o: u64\nconst c := o + 1\nz := c\n";
    for engine in [
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Auto),
        Engine::Native(Provenance::Auto),
    ] {
        let mut k = compile(SRC, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.put_coordinates(&[0]);
        assert_eq!(k.pull("z"), Value::None, "{engine}");
    }
    if !cfg!(feature = "jit") {
        return;
    }
    for provenance in [Provenance::Auto, Provenance::Raw, Provenance::PushPull] {
        let engine = Engine::PureNative(provenance);
        match compile(SRC, &CompileOptions::default().engine(engine)) {
            Err(KernelError::ConstInit {
                name,
                binding,
                reason,
            }) => {
                assert_eq!(binding, polydat::kernel::InitBinding::Const, "{engine}");
                assert_eq!(name, "c", "{engine}");
                assert!(reason.contains("extern 'o' (u64)"), "{engine}: {reason}");
                assert!(reason.contains("pure native"), "{engine}: {reason}");
                assert!(
                    reason.contains("give it a default in its declaration")
                        && reason.contains("run this program on `native`"),
                    "{engine}: {reason}"
                );
                let shown = KernelError::ConstInit {
                    name,
                    binding,
                    reason,
                }
                .to_string();
                assert!(
                    shown.starts_with(
                        "the const 'c' could not be computed when the kernel was \
                         initialized: extern 'o' (u64) has no value"
                    ),
                    "{engine}: {shown}"
                );
            }
            other => panic!(
                "{engine}: expected the const refused, got {:?}",
                other.map(|k| k.engine())
            ),
        }
        let with_default = SRC.replace("extern o: u64", "extern o: u64 = 4");
        let mut k = compile(&with_default, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: with a default: {e}"));
        k.put_coordinates(&[0]);
        assert_eq!(k.pull("z"), Value::U64(5), "{engine}");
    }
}

/// A fusion unit's extern reads are the extern dependencies of every
/// output it produces, so an unset extern answers for its dependents
/// alone even where their producers are shared. `a` shares `t` with `b`
/// but does not depend on `mode`, and every engine serves it by name and
/// by index; `b` reads `mode` and `c` reads `b`, so both answer `None`,
/// and pure native refuses each naming `mode`. Each program runs with
/// `mode` declared without a default and with one a host clears.
#[test]
fn an_unset_extern_answers_for_its_dependents_and_not_their_unit_mates() {
    const SHAPES: [&str; 4] = [
        "input x: u64\nextern mode: u64\na := x + 1\nb := mode * 2\nc := b + 1\n",
        "input x: u64\nextern mode: u64 = 3\na := x + 1\nb := mode * 2\nc := b + 1\n",
        "input x: u64\nextern mode: u64\nt := hash(x)\na := hash(t)\n\
         b := u64_mul(t, mode)\nc := u64_add(b, 1)\n",
        "input x: u64\nextern mode: u64 = 3\nt := hash(x)\na := hash(t)\n\
         b := u64_mul(t, mode)\nc := u64_add(b, 1)\n",
    ];
    let mut all = vec![
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::PushPull),
        Engine::Closures(Provenance::Raw),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::PushPull));
        all.push(Engine::Native(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Raw));
    }
    for src in SHAPES {
        let mut want = compile(
            src,
            &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
        )
        .unwrap();
        want.set_input("mode", Value::U64(5)).unwrap();
        for engine in all.iter().copied() {
            let mut k = compile(src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            k.set_input("mode", Value::None)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            for x in [1u64, 2] {
                k.put_coordinates(&[x]);
                want.put_coordinates(&[x]);
                for name in ["b", "c"] {
                    for by_index in [false, true] {
                        let pulled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            if by_index {
                                read_bound(k.as_mut(), name)
                            } else {
                                k.pull(name)
                            }
                        }));
                        if matches!(engine, Engine::PureNative(_)) {
                            let payload = pulled.expect_err("pure native refuses a reader");
                            let text = payload
                                .downcast_ref::<String>()
                                .cloned()
                                .or_else(|| {
                                    payload.downcast_ref::<&str>().map(|s| (*s).to_string())
                                })
                                .unwrap_or_default();
                            assert!(
                                text.contains("extern 'mode'"),
                                "{engine}: {name}: {src}: {text}"
                            );
                        } else {
                            assert_eq!(
                                pulled.unwrap_or_else(|_| panic!("{engine}: {name}: a None")),
                                Value::None,
                                "{engine}: {name}: {src}"
                            );
                        }
                    }
                }
                let served = want.pull("a");
                assert_eq!(k.pull("a"), served, "{engine}: a by name: {src}");
                assert_eq!(
                    read_bound(k.as_mut(), "a"),
                    served,
                    "{engine}: a by index: {src}"
                );
            }
            k.set_input("mode", Value::U64(5))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            for name in ["a", "b", "c"] {
                assert_eq!(
                    k.pull(name),
                    want.pull(name),
                    "{engine}: {name} once set: {src}"
                );
            }
        }
    }
}

/// A `TypeMismatch` appends the reduction hint exactly when a vector of
/// any lane type, or a list of strings, is written to a numeric or
/// `bool` slot (type_system.md §3): every list type earns it there, and
/// none earns it written to another list or to any other type.
#[test]
fn a_vector_written_to_a_scalar_slot_and_only_there_names_the_reduction() {
    use polydat::ast::PortType;
    use polydat::kernel::WriteError;
    const HINT: &str = "collection → scalar requires an explicit reduction";
    let vectors = [
        PortType::VecF32,
        PortType::VecI32,
        PortType::VecF64,
        PortType::VecI64,
        PortType::VecF16,
        PortType::VecI16,
        PortType::VecI8,
        PortType::VecU64,
        PortType::VecBool,
        PortType::VecStr,
    ];
    let hinted = |got: PortType, expected: PortType| {
        let text = WriteError::TypeMismatch {
            slot: "s".to_string(),
            expected,
            got,
        }
        .to_string();
        (text.contains(HINT), text)
    };
    for &got in PortType::ALL {
        for &expected in PortType::ALL {
            let wants = vectors.contains(&got) && expected.numeric_domain().is_some();
            let (has, text) = hinted(got, expected);
            assert_eq!(has, wants, "{got:?} written to {expected:?}: {text}");
        }
    }
    // The cases the hint was missing from or wrongly given to.
    for (got, expected, wants) in [
        (PortType::VecF64, PortType::F64, true),
        (PortType::VecI8, PortType::Bool, true),
        (PortType::VecI64, PortType::U128, true),
        (PortType::VecF16, PortType::U8, true),
        (PortType::VecF32, PortType::VecF64, false),
        (PortType::VecF32, PortType::VecI64, false),
        (PortType::VecI16, PortType::Str, false),
    ] {
        let (has, text) = hinted(got, expected);
        assert_eq!(has, wants, "{got:?} written to {expected:?}: {text}");
    }
}

/// One write rule, on every engine and by either road.
///
/// A write into a declared slot either matches the slot's type or is
/// refused; nothing is healed, widened, or narrowed on the way in. The
/// three ways it can be refused are the three `WriteError` variants,
/// and every engine answers the same variant with the same facts for
/// the same write — which is what makes "every engine refuses alike"
/// checkable as equality rather than as message text.
#[test]
fn every_engine_writes_by_one_rule() {
    use polydat::ast::PortType;
    use polydat::kernel::WriteError;

    const SRC: &str = "input cycle: u64\nextern n: u64 = 7\nextern f: f64 = 1.5\n\
                       extern s: str = \"x\"\nout := n + cycle\n";

    for engine in engines() {
        let Ok(mut k) = compile(SRC, &CompileOptions::default().engine(engine)) else {
            continue;
        };
        let inputs = k.input_names();

        // A name the kernel does not have: the key back, and the slots
        // it does have, which is exactly what `input_names` reports.
        match k.set_input("nope", Value::U64(1)) {
            Err(WriteError::UnknownWire { name: key, known }) => {
                assert_eq!(key, "nope", "{engine}");
                assert_eq!(known, inputs, "{engine}: `known` is the kernel's inputs");
            }
            other => panic!("{engine}: expected UnknownWire, got {other:?}"),
        }
        // The bound road answers the same, including the same list.
        match polydat::kernel::Assigner::bind(k.as_mut(), &[], &[], &["nope"]).err() {
            Some(WriteError::UnknownWire { known, .. }) => {
                assert_eq!(known, inputs, "{engine}: both roads list alike")
            }
            other => panic!("{engine}: expected UnknownWire, got {other:?}"),
        }

        // A type the slot does not take. No adapter runs here: a `u64`
        // does not widen into an `f64` slot and an `f64` does not
        // narrow into a `u64` one, though both are healed between
        // wires inside the graph. The boundary is stricter than the
        // graph on purpose — a host's write is not a wire.
        for (name, value, expected, got) in [
            ("n", Value::Str("bad".into()), PortType::U64, PortType::Str),
            ("f", Value::U64(3), PortType::F64, PortType::U64),
            ("n", Value::F64(3.5), PortType::U64, PortType::F64),
            ("s", Value::U64(9), PortType::Str, PortType::U64),
        ] {
            match k.set_input(name, value.clone()) {
                Err(WriteError::TypeMismatch {
                    slot,
                    expected: e,
                    got: g,
                }) => {
                    assert_eq!((slot.as_str(), e, g), (name, expected, got), "{engine}");
                }
                other => panic!("{engine}: {name} <- {value:?} expected TypeMismatch, {other:?}"),
            }
        }

        // A coordinate is a slot, so it is not unknown; it advances
        // through `put_coordinates` and says so.
        match k.set_input("cycle", Value::U64(2)) {
            Err(WriteError::CoordinateSlot { slot }) => assert_eq!(slot, "cycle", "{engine}"),
            other => panic!("{engine}: expected CoordinateSlot, got {other:?}"),
        }

        // And the write that does match is simply made.
        k.set_input("n", Value::U64(99))
            .unwrap_or_else(|e| panic!("{engine}: {e:?}"));
        k.put_coordinates(&[1]);
        assert_eq!(k.pull("out").as_u64(), 100, "{engine}");
    }
}

/// What a kernel was set to does not travel into its program.
///
/// `into_program` yields the compiled program, not the kernel's state.
/// An extern is per-kernel state, in the same family as the
/// coordinates — both are writes into declared slots of a running
/// kernel — so a kernel created from the program starts at the
/// program's own defaults whatever the kernel that became it had been
/// written to. Every engine, the same answer; a host that wants a
/// value fixed for the program fixes it before compiling.
#[test]
fn a_kernel_s_own_writes_do_not_travel_into_its_program() {
    const SRC: &str =
        "input cycle: u64\nextern region: str = \"us-east\"\nkey := \"{region}/{cycle}\"\n";
    for engine in engines() {
        let Ok(mut kernel) = compile(SRC, &CompileOptions::default().engine(engine)) else {
            continue;
        };
        // The write takes on the kernel the host holds.
        kernel
            .set_input("region", Value::Str("eu-west".into()))
            .unwrap_or_else(|e| panic!("{engine}: {e:?}"));
        kernel.put_coordinates(&[1]);
        assert_eq!(
            kernel.pull("key").as_str(),
            "eu-west/1",
            "{engine}: the host's write must take on its own kernel"
        );

        // It does not take on a kernel made from the program.
        let program = kernel.into_program();
        let mut fresh = program.create_kernel();
        fresh.put_coordinates(&[1]);
        assert_eq!(
            fresh.pull("key").as_str(),
            "us-east/1",
            "{engine}: a created kernel starts at the program's default"
        );

        // And the fresh kernel is writable in its turn: resetting to
        // the program is a starting point, not a lock.
        fresh
            .set_input("region", Value::Str("ap-south".into()))
            .unwrap_or_else(|e| panic!("{engine}: {e:?}"));
        fresh.put_coordinates(&[1]);
        assert_eq!(fresh.pull("key").as_str(), "ap-south/1", "{engine}");
    }
}

/// A node with no compiled form: its output count is decided at
/// construction (`DynamicOutputs`), a shape outside every kit, so
/// every compiled engine refuses a program that uses it.
#[polydat::polydat_node(category = Diagnostic)]
fn interpreter_only_double(
    n: u64,
    widths: polydat::derive_support::Const<Vec<u64>>,
) -> polydat::derive_support::DynamicOutputs<u64> {
    polydat::derive_support::DynamicOutputs(widths.iter().map(|w| n * 2 + w).collect())
}

/// A projection body its engine refuses is refused once (polytile.md
/// §7.2): the first render on that engine asks for the body's program,
/// is refused, and settles on the interpreter's, and every render after
/// it uses what was settled without compiling the body again. The
/// tree's compile ledger is the witness: it does not move after the
/// first render.
#[test]
fn a_refused_projection_body_is_compiled_for_its_engine_once() {
    let src = "input cycle: u64\n\
               base := mod(cycle, 5)\n\
               tile rows : csv := <<<@for k in 1..4 sep \",\" {${interpreter_only_double(k, 1)}:${base}}>>>\n";
    let mut reference = compile(
        src,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
    )
    .expect("the interpreter takes the body");
    for engine in [
        Engine::Closures(Provenance::Raw),
        Engine::Native(Provenance::PushPull),
    ] {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: the program around the body builds: {e}"));
        let ledger = k.ledger().clone();
        let before = ledger.programs();
        let mut after_first = before;
        for c in 0..4u64 {
            k.put_coordinates(&[c]);
            reference.put_coordinates(&[c]);
            assert_eq!(
                k.pull("rows").as_str(),
                reference.pull("rows").as_str(),
                "{engine}: a refused body renders what the interpreter renders"
            );
            if c == 0 {
                after_first = ledger.programs();
            } else {
                assert_eq!(
                    ledger.programs(),
                    after_first,
                    "{engine}: render {c} compiled the refused body again"
                );
            }
        }
        // The count has to be able to see a refused compile for the
        // comparison above to mean anything. On native code with the
        // `jit` feature it can: the refusal arrives after a program has
        // been charged to the ledger, so the first render moves the
        // count. The closure tier refuses before anything is charged,
        // so there the comparison holds either way and the native
        // engine carries the check.
        if cfg!(feature = "jit") && matches!(engine, Engine::Native(_)) {
            assert!(
                after_first > before,
                "{engine}: the refused compile is charged to the ledger"
            );
        }
    }
}

/// The closure tier's builders report why they could not build, rather
/// than handing back an empty `PolydatKernel` that a caller would treat
/// as a fallback that merely declined to compile. A kernel that
/// computes nothing is worse than an error, so both failures are a
/// `KernelError` that says which one happened.
#[test]
fn the_closure_builders_report_failure_instead_of_an_empty_kernel() {
    // Assembles, but a node has no closure form: refused, naming it.
    let no_closure = "input cycle: u64\n(a, b) := interpreter_only_double(cycle, 1, 2)\n";
    match compile_to_assembler(no_closure, &CompileOptions::default())
        .unwrap()
        .compile_slots(polydat::Engine::Closures(polydat::Provenance::Raw))
    {
        Err(KernelError::Refused { engine, reason }) => {
            assert!(matches!(engine, Engine::Closures(_)), "{engine}");
            assert!(reason.contains("interpreter_only_double"), "{reason}");
            assert!(reason.contains("no compiled form"), "{reason}");
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }

    // The same refusal reaches every member of the family.
    let asm = || compile_to_assembler(no_closure, &CompileOptions::default()).unwrap();
    assert!(
        asm()
            .compile_slots(polydat::Engine::Closures(polydat::Provenance::PushPull))
            .is_err()
    );
    assert!(
        asm()
            .compile_slots(polydat::Engine::Closures(polydat::Provenance::Push))
            .is_err()
    );
    assert!(
        asm()
            .compile_slots(polydat::Engine::Closures(polydat::Provenance::Pull))
            .is_err()
    );

    // A program every node can compile still builds.
    let fine = compile_to_assembler(
        "input cycle: u64\ny := hash(cycle)\n",
        &CompileOptions::default(),
    )
    .unwrap()
    .compile_slots(polydat::Engine::Closures(polydat::Provenance::Raw));
    assert!(fine.is_ok(), "{:?}", fine.map(|_| ()));
}

/// The engine is a preference on the compile options, and leaving it
/// alone is the normative path: a caller that never mentions an engine
/// gets the most compiled form the build has, and can still read back
/// what it got. Naming one is for testing and demonstration.
#[test]
fn a_caller_that_names_no_engine_gets_the_most_compiled_form() {
    use polydat::dsl::compile::{CompileOptions, compile};

    let src = "input cycle: u64\ny := hash(cycle)\n";

    // The default options name no engine.
    let options = CompileOptions::default();
    assert_eq!(options.engine, None);

    let k = compile(src, &options).expect("the default options compile");

    // What it runs is observable, and it is compiled, never the
    // interpreter: native where the build has the `jit` feature, the
    // closure tier where it does not.
    let reported = k.engine();
    if cfg!(feature = "jit") {
        assert!(matches!(reported, Engine::Native(_)), "{reported}");
    } else {
        assert!(matches!(reported, Engine::Closures(_)), "{reported}");
    }

    // The same program with the preference set is the testing path, and
    // it reports the engine that was asked for.
    let named = compile(
        src,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
    )
    .expect("the interpreter is nameable");
    assert_eq!(named.engine(), Engine::Interpreter(JitMode::Off));
}

/// A kernel reports the configuration it runs, so a configuration the
/// factory cannot realize is refused rather than quietly replaced by a
/// neighbouring one. Native code has no push-only kernel: push-side
/// invalidation without the cone guard has no native form, so asking
/// for `Native(Push)` is refused rather than answered with a push-pull
/// kernel that reports `Native(PushPull)`.
#[test]
fn a_config_that_cannot_be_realized_is_refused() {
    let src = "input cycle: u64\ny := hash(cycle)\n";

    match compile(
        src,
        &CompileOptions::default().engine(Engine::Native(Provenance::Push)),
    ) {
        Err(KernelError::Refused { engine, reason }) => {
            assert_eq!(engine, Engine::Native(Provenance::Push));
            // The same reason in every configuration: what cannot be
            // realized is the mode, not the build. The native tier
            // builds everywhere; push without the cone guard has no
            // form on it either way.
            assert!(reason.contains("push-only"), "{reason}");
            // The refusal names what the caller can ask for instead, in
            // the spelling `--provenance` takes.
            assert!(
                reason.contains("`push-pull`") && reason.contains("auto"),
                "{reason}"
            );
            assert!(!reason.contains("pushpull"), "{reason}");
        }
        other => panic!("expected a refusal, got {:?}", other.map(|k| k.engine())),
    }

    // Pure native keeps two kernels and refuses the other two named
    // modes, each with the engines that do have it: native code has the
    // guard alone but no push-only kernel, so a refused `push` is not
    // sent to `native`, which would refuse it again.
    if cfg!(feature = "jit") {
        for (mode, word, elsewhere, not_elsewhere) in [
            (
                Provenance::Pull,
                "pull",
                "on `native` and on `closures`",
                None,
            ),
            (
                Provenance::Push,
                "push",
                "on `closures` only",
                Some("`native`"),
            ),
        ] {
            let asked = Engine::PureNative(mode);
            match compile(src, &CompileOptions::default().engine(asked)) {
                Err(KernelError::Refused { engine, reason }) => {
                    assert_eq!(engine, asked);
                    assert!(reason.contains(&format!("no {word} kernel")), "{reason}");
                    assert!(
                        reason.contains("`raw` or `push-pull`") && reason.contains("`auto`"),
                        "{reason}"
                    );
                    assert!(
                        reason.contains(&format!("`{word}` alone is available {elsewhere}")),
                        "{reason}"
                    );
                    if let Some(engine_name) = not_elsewhere {
                        assert!(!reason.contains(engine_name), "{reason}");
                    }
                    assert!(!reason.contains("pushpull"), "{reason}");
                }
                other => panic!(
                    "expected {asked} refused, got {:?}",
                    other.map(|k| k.engine())
                ),
            }
        }
    }

    // Push alone is realizable on the closure tier, so it is not refused
    // there: the refusal is about this engine's forms, not the mode.
    let k = compile(
        src,
        &CompileOptions::default().engine(Engine::Closures(Provenance::Push)),
    )
    .expect("closures has a push kernel");
    assert_eq!(k.engine(), Engine::Closures(Provenance::Push));

    // Every pair the factory accepts reports back what was asked for,
    // except `Auto`, which is a request for the factory to choose and
    // reports the choice.
    for engine in engines() {
        // A build without the `jit` feature has no native engine to
        // report anything about; the refusal is checked above.
        let k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine} should build: {e}"));
        let reported = k.engine();
        match engine {
            Engine::Closures(Provenance::Auto) => {
                assert!(matches!(reported, Engine::Closures(_)), "{reported}")
            }
            Engine::Native(Provenance::Auto) => {
                assert!(matches!(reported, Engine::Native(_)), "{reported}")
            }
            named => assert_eq!(reported, named, "asked {named}, got {reported}"),
        }
    }
}

#[test]
fn a_refusal_names_the_engine_and_the_reason() {
    // A node with no compiled form is refused by every compiled engine,
    // by name.
    let src = "input cycle: u64\n(a, b) := interpreter_only_double(cycle, 1, 2)\n";
    assert!(
        compile(
            src,
            &CompileOptions::default().engine(Engine::Interpreter(JitMode::Auto))
        )
        .is_ok()
    );
    for engine in engines().into_iter().skip(1) {
        match compile(src, &CompileOptions::default().engine(engine)) {
            Err(KernelError::Refused { engine: e, reason }) => {
                assert_eq!(e, engine);
                assert!(
                    reason.contains("no compiled form")
                        || reason.contains("spans")
                        || reason.contains("jit"),
                    "{engine}: {reason}"
                );
                let text = format!("{}", KernelError::Refused { engine: e, reason });
                assert!(
                    text.starts_with("the ") && text.contains("refuses"),
                    "{text}"
                );
            }
            other => panic!("{engine}: expected a refusal, got {:?}", other.map(|_| ())),
        }
    }
    // A source error is the front end's message on every engine.
    for engine in engines() {
        match compile(
            "input cycle: u64\nout := no_such_node(cycle)\n",
            &CompileOptions::default().engine(engine),
        ) {
            Err(KernelError::Source(msg)) => {
                assert!(msg.contains("no_such_node"), "{engine}: {msg}")
            }
            other => panic!(
                "{engine}: expected a source error, got {:?}",
                other.map(|_| ())
            ),
        }
    }
}

#[test]
fn the_older_constructors_build_the_same_kernels() {
    let asm = || compile_to_assembler(SRC, &CompileOptions::default()).unwrap();
    let mut via_trait = asm()
        .compile(Engine::Closures(Provenance::PushPull))
        .unwrap();
    let mut direct = asm()
        .compile_slots(polydat::Engine::Closures(polydat::Provenance::PushPull))
        .unwrap_or_else(|_| panic!("closures"));
    direct.set_input("scale", Value::U64(1000)).unwrap();
    direct
        .set_input("region", Value::Str("eu-west".into()))
        .unwrap();
    direct.set_cursor("q", &partition(2)).unwrap();
    let want = drive(via_trait.as_mut(), &[7]);
    direct.eval_coords(&[7]);
    for (i, o) in OUTPUTS.iter().enumerate() {
        assert_eq!(
            want[0][i].to_display_string(),
            direct.output_value(o).to_display_string(),
            "{o}"
        );
    }
}

#[test]
fn the_compile_log_is_the_same_on_every_engine() {
    use polydat::dsl::compile::{CompileOptions, compile_logged};
    // Tile typings, an extern without a default, and two constants to
    // fold: a literal and a node no input reaches.
    let src = "input cycle: u64\nextern doc: json\nh := hash(cycle)\nf := to_f64(h) / 3.0\ns := \"n-{h}\"\nc := u64_add(2, 3)\ntile t : json := {\"h\": ${h}, \"f\": ${f | .2}, \"s\": ${s}, \"c\": ${c}}\n";
    let events = |engine: Engine| {
        let mut log = polydat::dsl::events::CompileEventLog::default();
        compile_logged(src, &CompileOptions::default().engine(engine), &mut log)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        log.events()
            .iter()
            .map(|e| format!("{e:?}"))
            .collect::<Vec<_>>()
    };
    let want = events(Engine::Interpreter(JitMode::Auto));
    assert!(
        want.iter().any(|e| e.starts_with("ConstantFolded")),
        "{want:?}"
    );
    assert!(
        want.iter().any(|e| e.starts_with("ExternWithoutDefault")),
        "{want:?}"
    );
    for engine in [
        Engine::Closures(Provenance::Auto),
        Engine::Native(Provenance::Auto),
    ] {
        assert_eq!(events(engine), want, "{engine}");
    }
}

#[test]
fn invalidate_all_reruns_a_cycle_whose_inputs_did_not_move() {
    // A side channel fires once per pull of a fresh cycle; with nothing
    // moved it is current and silent, and `invalidate_all` runs it again.
    let src = "input cycle: u64\nextern tag: str = \"t\"\n__emit := emit_row(\"map\", \"cycle,tag\", cycle, tag)\n";
    for engine in [
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Auto),
        Engine::Native(Provenance::Auto),
    ] {
        let Ok(mut k) = compile(src, &CompileOptions::default().engine(engine)) else {
            continue;
        };
        polydat::library::emit::take_rows();
        k.put_coordinates(&[3]);
        k.pull("__emit");
        k.put_coordinates(&[3]);
        k.pull("__emit");
        let quiet = polydat::library::emit::take_rows().len();
        k.invalidate_all();
        k.pull("__emit");
        k.invalidate_all();
        k.pull("__emit");
        let rows = polydat::library::emit::take_rows();
        assert_eq!(rows.len(), 2, "{engine}: {rows:?} after {quiet} quiet");
        assert!(
            rows.iter().all(|r| r == "cycle=3 tag=t"),
            "{engine}: {rows:?}"
        );
    }
}

#[test]
fn the_default_engine_is_compiled_code() {
    let want = if cfg!(feature = "jit") {
        Engine::Native(Provenance::Auto)
    } else {
        Engine::Closures(Provenance::Auto)
    };
    assert_eq!(Engine::default(), want);
    let mut k =
        polydat::dsl::compile::compile(SRC, &polydat::dsl::compile::CompileOptions::default())
            .unwrap();
    assert!(matches!(
        (k.engine(), want),
        (Engine::Native(_), Engine::Native(_)) | (Engine::Closures(_), Engine::Closures(_))
    ));
    let mut p1 = compile(
        SRC,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Auto)),
    )
    .unwrap();
    k.put_coordinates(&[7]);
    p1.put_coordinates(&[7]);
    for name in p1.output_names() {
        assert_eq!(k.pull(&name), p1.pull(&name), "{name}");
    }
    let asm = compile_to_assembler(SRC, &CompileOptions::default()).unwrap();
    assert_eq!(
        asm.compile(polydat::Engine::default()).unwrap().engine(),
        k.engine()
    );
}

#[test]
fn outputs_are_listed_in_declaration_order_on_every_engine() {
    let p1 = compile(
        SRC,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Auto)),
    )
    .unwrap();
    for engine in [
        Engine::Closures(Provenance::Auto),
        Engine::Native(Provenance::Auto),
        Engine::default(),
    ] {
        let Ok(k) = compile(SRC, &CompileOptions::default().engine(engine)) else {
            continue;
        };
        assert_eq!(k.output_names(), p1.output_names(), "{engine}");
    }
}

#[test]
fn the_default_engine_forms_take_options_tiles_and_activations() {
    use polydat::dsl::compile::{
        CompileOptions, compile, compile_ast, compile_logged, parse_polydat,
    };
    use polydat::dsl::events::CompileEventLog;
    use polydat::tile::{Span, TileOptions, add_tiles, tile_from_text};

    // Options: the outputs to keep and the compile log.
    let mut log = CompileEventLog::new();
    let options = CompileOptions::default()
        .keep_outputs(["key"])
        .context("kernel api");
    let mut k = compile_logged(SRC, &options, &mut log).unwrap();
    // The same pruning the interpreter path applies: `h`, `id`, and `n`
    // are gone, `key` and the declared surface remain.
    let mut p1 = polydat::dsl::compile_interpreter(SRC, &options).unwrap();
    assert_eq!(k.output_names(), p1.output_names());
    assert!(
        !k.output_names()
            .iter()
            .any(|n| n == "h" || n == "id" || n == "n")
    );
    assert!(!log.events().is_empty());
    k.put_coordinates(&[3]);
    p1.put_coordinates(&[3]);
    assert_eq!(k.pull("key"), *p1.pull_ref("key"));
    assert_eq!(
        k.engine(),
        compile(SRC, &CompileOptions::default()).unwrap().engine()
    );

    // Tiles from host data.
    let tile = tile_from_text(
        "doc",
        "json",
        r#"{"n": ${cycle}, "twice": ${cycle * 2}}"#,
        &TileOptions::default(),
        Span::new(0, 0),
    )
    .unwrap();
    // Parse, transform, compile: a host tile is a rewrite of the
    // program, so it composes with any other rewrite instead of taking
    // an entry point of its own.
    let tile_src = "input cycle: u64\n";
    let mut program = parse_polydat(tile_src).unwrap();
    add_tiles(&mut program, vec![tile]).unwrap();
    let mut k = compile_ast(
        &program,
        tile_src,
        &CompileOptions::default().engine(polydat::Engine::default()),
    )
    .unwrap();
    k.put_coordinates(&[4]);
    assert_eq!(k.pull("doc").as_str(), r#"{"n": 4, "twice": 8}"#);

    // Activations on the default engine.
    let mut k = compile(
        "input cycle: u64\nfor a in 1..4 {\n    x := u64_add(a, cycle)\n}\n",
        &CompileOptions::default(),
    )
    .unwrap();
    k.put_coordinates(&[10]);
    let stream = k.traverse(0).unwrap();
    for index in 0..stream.len() {
        let mut act = stream.activation(index).unwrap();
        // The same tier as the root; the selector picks each body's provenance.
        assert!(
            matches!(
                (act.kernel.engine(), k.engine()),
                (Engine::Native(_), Engine::Native(_)) | (Engine::Closures(_), Engine::Closures(_))
            ),
            "activation {index}: {} vs {}",
            act.kernel.engine(),
            k.engine()
        );
        let mut want = stream.activation(index).unwrap();
        assert_eq!(act.cycle(0).pull("x"), want.cycle(0).pull("x"));
    }
}

#[test]
fn every_engine_reports_its_plan() {
    let p1 = compile(
        SRC,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Auto)),
    )
    .unwrap();
    let nodes = polydat::dsl::compile_interpreter(SRC, &polydat::dsl::CompileOptions::default())
        .unwrap()
        .program()
        .node_count();
    let plan = p1.plan();
    assert_eq!(plan.closure_steps, 0);
    assert_eq!(plan.native_segments + plan.interpreted_nodes, nodes);
    let p2 = compile(
        SRC,
        &CompileOptions::default().engine(Engine::Closures(Provenance::Auto)),
    )
    .unwrap();
    let plan = p2.plan();
    assert!(plan.closure_steps > 0, "{plan}");
    assert_eq!((plan.native_segments, plan.interpreted_nodes), (0, 0));
    assert_eq!(
        plan.to_string(),
        format!("{} closure step(s)", plan.closure_steps)
    );
    if let Ok(p3) = compile(
        SRC,
        &CompileOptions::default().engine(Engine::Native(Provenance::Auto)),
    ) {
        let plan = p3.plan();
        // The plan reports what this build could lower, which is the
        // one thing that differs between the two configurations: the
        // engine is the same kernel either way, and without the `jit`
        // feature every step in it is a closure.
        if cfg!(feature = "jit") {
            assert!(plan.native_segments > 0, "{plan}");
        } else {
            assert_eq!(plan.native_segments, 0, "{plan}");
            assert!(plan.closure_steps > 0, "{plan}");
        }
        assert_eq!(plan.interpreted_nodes, 0);
        // `Display` lists the non-zero counts, native first, so a plan
        // with no native segment leads with its closure steps.
        let leads_with = if plan.native_segments > 0 {
            format!("{} native segment(s)", plan.native_segments)
        } else {
            format!("{} closure step(s)", plan.closure_steps)
        };
        assert!(plan.to_string().starts_with(&leads_with), "{plan}");
    }
    assert_eq!(polydat::EnginePlan::default().to_string(), "nothing");
}

#[test]
fn the_bound_calls_agree_with_the_named_ones_on_every_engine() {
    // runtime_model.md §6: a host that binds the same inputs and reads the
    // same outputs every cycle resolves the names once, in a binding.
    use polydat::kernel::{Assigner, WriteError};
    for engine in [
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Auto),
        Engine::Native(Provenance::Auto),
    ] {
        let Ok(mut by_name) = compile(SRC, &CompileOptions::default().engine(engine)) else {
            continue;
        };
        let mut by_index = compile(SRC, &CompileOptions::default().engine(engine)).unwrap();
        let names = by_index.output_names();
        let key = by_index.output("key").expect("an output");
        let mut drive = Assigner::bind(by_index.as_mut(), &["cycle"], &[], &["scale", "region"])
            .unwrap()
            .reading(&["key", "n"])
            .unwrap();
        assert!(names.iter().any(|n| n == "key"), "{engine}: {names:?}");
        assert_eq!(
            drive.outputs()[0],
            key,
            "{engine}: the bound output is the one named"
        );
        for cycle in 0..4u64 {
            by_name.put_coordinates(&[cycle]);
            by_name.set_input("scale", Value::U64(100 + cycle)).unwrap();
            by_name
                .set_input("region", Value::Str(format!("r{cycle}").into()))
                .unwrap();
            drive.put(&[cycle]);
            drive.set_at(0, Value::U64(100 + cycle)).unwrap();
            drive
                .set_at(1, Value::Str(format!("r{cycle}").into()))
                .unwrap();
            assert_eq!(drive.pull_at(0), by_name.pull("key"), "{engine} {cycle}");
            assert_eq!(drive.pull_at(1), by_name.pull("n"), "{engine} {cycle}");
        }
        // The wrong type is refused through the binding as by name.
        let err = drive.set_at(0, Value::Str("x".into()));
        assert!(err.is_err(), "{engine}: {err:?}");
        drop(drive);
        // A coordinate is not bound as an extern, and a name the
        // kernel does not declare is not bound at all.
        assert!(
            matches!(
                Assigner::bind(by_index.as_mut(), &[], &[], &["cycle"]).err(),
                Some(WriteError::CoordinateSlot { .. })
            ),
            "{engine}"
        );
        assert!(
            matches!(
                Assigner::bind(by_index.as_mut(), &[], &[], &["nope"]).err(),
                Some(WriteError::UnknownWire { .. })
            ),
            "{engine}"
        );
        assert!(by_index.output("nope").is_err(), "{engine}");
    }
}

/// A kernel created from a program starts from the program on every
/// engine: the externs at their declared defaults, whatever the kernel
/// that became the program had been set to. The interpreter always
/// built its created kernels that way; the compiled engines cloned the
/// set values along.
#[test]
fn a_created_kernel_starts_from_the_programs_defaults_on_every_engine() {
    for engine in engines() {
        let Ok(mut kernel) = compile(SRC, &CompileOptions::default().engine(engine)) else {
            continue;
        };
        kernel.set_input("scale", Value::U64(1000)).unwrap();
        kernel
            .set_input("region", Value::Str("eu-west".into()))
            .unwrap();
        kernel.put_coordinates(&[3]);
        let set_key = kernel.pull("key");
        let program = kernel.into_program();
        let mut fresh = program.create_kernel();
        assert_eq!(fresh.input_value("scale"), Some(Value::U64(10)), "{engine}");
        assert_eq!(
            fresh.input_value("region"),
            Some(Value::Str("us-east".into())),
            "{engine}"
        );
        fresh.put_coordinates(&[3]);
        let fresh_key = fresh.pull("key");
        assert_ne!(set_key, fresh_key, "{engine}");
        assert!(
            fresh_key.as_str().starts_with("us-east/"),
            "{engine}: {fresh_key:?}"
        );
    }
}

/// A program whose inputs span more than sixty-four slots builds and
/// runs on every engine, and an extern past the sixty-fourth slot still
/// invalidates what it reaches. The P3 kernel's provenance mask was one
/// word, and shifted out of range at build for such a program.
#[test]
fn a_program_with_many_inputs_runs_on_every_engine() {
    let count = 70;
    let mut src = String::from("input cycle: u64\n");
    for i in 0..count {
        src.push_str(&format!("extern e{i}: u64 = {i}\n"));
    }
    src.push_str(&format!("s := e0 + e{} + cycle\n", count - 1));
    for engine in engines() {
        let mut k = match compile(&src, &CompileOptions::default().engine(engine)) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => panic!("{engine}: {e}"),
        };
        k.put_coordinates(&[1]);
        assert_eq!(k.pull("s"), Value::U64(70), "{engine}");
        k.set_input(&format!("e{}", count - 1), Value::U64(1000))
            .unwrap();
        k.put_coordinates(&[1]);
        assert_eq!(k.pull("s"), Value::U64(1001), "{engine}");
        // The same coordinates again: the guard finds the cone clean.
        k.put_coordinates(&[1]);
        assert_eq!(k.pull("s"), Value::U64(1001), "{engine}");
        k.put_coordinates(&[2]);
        assert_eq!(k.pull("s"), Value::U64(1002), "{engine}");
    }
}

/// One write rule on every engine: an extern takes a value of its
/// declared type, a bit-stuffed carrier form of it, or `None`, and
/// refuses anything else with the same message; a coordinate is set
/// with `put_coordinates`, never as an extern.
#[test]
fn the_write_rule_is_the_same_on_every_engine() {
    let src = "input cycle: u64\nextern n: u64 = 1\nextern f: f64 = 1.0\nextern s: str = \"a\"\nout := to_f64(n) + f\n";
    let mut messages: Vec<(
        Engine,
        polydat::kernel::WriteError,
        polydat::kernel::WriteError,
    )> = Vec::new();
    for engine in engines() {
        let mut k = match compile(src, &CompileOptions::default().engine(engine)) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => panic!("{engine}: {e}"),
        };
        assert!(k.set_input("n", Value::U64(5)).is_ok(), "{engine}");
        assert!(k.set_input("f", Value::F64(2.5)).is_ok(), "{engine}");
        assert!(k.set_input("s", Value::Str("b".into())).is_ok(), "{engine}");
        let wrong = k.set_input("f", Value::Str("x".into())).unwrap_err();
        let coordinate = k.set_input("cycle", Value::U64(1)).unwrap_err();
        messages.push((engine, wrong, coordinate));
        k.put_coordinates(&[3]);
        assert_eq!(k.pull("out"), Value::F64(7.5), "{engine}");
    }
    let (_, wrong, coordinate) = &messages[0];
    for (engine, w, c) in &messages {
        assert_eq!(w, wrong, "{engine}");
        assert_eq!(c, coordinate, "{engine}");
    }
}

/// A binding a tool adds to the program it runs, as the CLI adds
/// `__emit`, is read by name and never listed among the program's
/// outputs, whatever its name reads as; the program's own bindings are,
/// a `__`-named one included. The same on every engine.
#[test]
fn a_binding_a_tool_adds_is_not_listed() {
    use polydat::dsl::ast::{BindingAuthor, Statement};
    let source = "input cycle: u64\na := cycle + 1\n__r := a * 2\n";
    let tool = "volatile __emit := emit_row(\"map\", \"a\", a)\nprobe := a + 3\n";
    let parse = |text: &str| polydat::dsl::parser::parse(polydat::dsl::lexer::lex(text).unwrap());
    let mut ast = parse(source).unwrap();
    for mut statement in parse(tool).unwrap().statements {
        if let Statement::Binding(b) = &mut statement {
            b.author = BindingAuthor::Tool;
        }
        ast.statements.push(statement);
    }
    let mut all = engines();
    if cfg!(feature = "jit") {
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    for engine in all {
        let mut k = polydat::dsl::compile::compile_ast(
            &ast,
            source,
            &CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(k.output_names(), ["cycle", "a", "__r"], "{engine}");
        k.put_coordinates(&[4]);
        polydat::library::emit::take_rows();
        k.pull("__emit");
        assert_eq!(polydat::library::emit::take_rows(), ["a=5"], "{engine}");
        assert_eq!(k.pull("probe"), Value::U64(8), "{engine}");
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Input variance on every engine (input_variance.md §10).
//!
//! A write into a kernel is never converted. A declared input refuses a
//! value of another type under every setting; an input whose type the
//! compiler inferred is open, and `CompileOptions::input_variance`
//! decides whether it keeps its inferred type, stops the build, or takes
//! any value through a converter node reported in the compile log.

use polydat::ast::{PortType, Value};
use polydat::dsl::compile::{CompileOptions, InputVariance};
use polydat::dsl::events::{CompileEvent, CompileEventLog, EventLevel};
use polydat::kernel::TypeOrigin;
use polydat::kernel::subcontext::{BodyFragment, SourceContext, SubcontextBuilder};
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

fn engines() -> Vec<Engine> {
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
    all
}

/// `n` is an extern the caller says it typed by inference, the way a
/// program synthesizer's externs are; `out` reads it as a `u64`.
const OPEN: &str = "extern n: u64 = 1\nout := u64_add(n, 1)\n";

fn compile(
    src: &str,
    engine: Engine,
    variance: InputVariance,
    log: Option<&mut CompileEventLog>,
) -> Result<Box<dyn Kernel>, KernelError> {
    let options = CompileOptions::default()
        .engine(engine)
        .input_variance(variance)
        .inferred_externs(["n"]);
    match log {
        Some(log) => polydat::dsl::compile_logged(src, &options, log),
        None => polydat::dsl::compile(src, &options),
    }
}

/// A declared input refuses a value of another type under every
/// setting, on every engine.
#[test]
fn a_declared_input_refuses_a_mismatch_under_every_setting() {
    let declared = "extern n: u64 = 1\nout := u64_add(n, 1)\n";
    for engine in engines() {
        for variance in [
            InputVariance::Fixed,
            InputVariance::Error,
            InputVariance::Warn,
            InputVariance::Info,
        ] {
            let options = CompileOptions::default()
                .engine(engine)
                .input_variance(variance);
            let mut k = polydat::dsl::compile(declared, &options)
                .unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"));
            assert!(
                k.set_input("n", Value::Str("5".into())).is_err(),
                "{engine} {variance:?}: a declared u64 took a string"
            );
            assert_eq!(k.input_type_origin("n"), Some(TypeOrigin::Declared));
        }
    }
}

/// `Fixed`, the default, keeps an open input at its inferred type and
/// refuses a mismatch, as before this setting existed.
#[test]
fn fixed_keeps_an_open_input_at_its_inferred_type() {
    for engine in engines() {
        let mut k = compile(OPEN, engine, InputVariance::Fixed, None).expect("builds");
        assert_eq!(
            k.input_type_origin("n"),
            Some(TypeOrigin::Inferred),
            "{engine}"
        );
        assert!(
            k.set_input("n", Value::Str("5".into())).is_err(),
            "{engine}"
        );
    }
}

/// `Error` stops construction and names every open input.
#[test]
fn error_names_every_open_input() {
    for engine in engines() {
        let err = compile(OPEN, engine, InputVariance::Error, None)
            .err()
            .unwrap_or_else(|| panic!("{engine}: an open input built under Error"));
        let text = err.to_string();
        assert!(text.contains("n (inferred u64)"), "{engine}: {text}");
    }
}

/// `Warn` and `Info` open the input: any value is written as it is, a
/// converter turns it into what the reader reads, the input still
/// reports the reader's type, and the log reports the converter at the
/// configured level.
#[test]
fn warn_and_info_convert_an_open_input_and_report_it() {
    for (variance, level) in [
        (InputVariance::Warn, EventLevel::Warning),
        (InputVariance::Info, EventLevel::Info),
    ] {
        for engine in engines() {
            let mut log = CompileEventLog::new();
            let mut k = compile(OPEN, engine, variance, Some(&mut log))
                .unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"));
            assert_eq!(k.input_port_type("n"), Some(PortType::U64), "{engine}");
            assert!(
                log.events().iter().any(|e| matches!(
                    e,
                    CompileEvent::InputConverterInserted { input, to, level: l, .. }
                        if input == "n" && to == "u64" && *l == level
                )),
                "{engine} {variance:?}: no converter event at {level:?}:\n{}",
                log.format()
            );

            k.put_coordinates(&[0][..k.coord_slots().min(1)]);
            k.set_input("n", Value::Str("41".into()))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            assert_eq!(k.pull("out"), Value::U64(42), "{engine}: text converted");
            k.set_input("n", Value::U64(9)).expect("a u64 as is");
            assert_eq!(k.pull("out"), Value::U64(10), "{engine}: a u64 as is");
        }
    }
}

/// A value the converter cannot convert fails the converter, naming the
/// input, on every engine.
#[test]
fn an_unconvertible_value_fails_the_converter_naming_the_input() {
    for engine in engines() {
        let mut k = compile(OPEN, engine, InputVariance::Warn, None).expect("builds");
        k.put_coordinates(&[0][..k.coord_slots().min(1)]);
        k.set_input("n", Value::Str("not a number".into()))
            .expect("an open input takes any value");
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("out")))
            .expect_err("the converter fails");
        let text = failure
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| failure.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default();
        assert!(text.contains("'n'"), "{engine}: {text}");
    }
}

/// The host-side conversion is the converter's: what one does, the other
/// does.
#[test]
fn convert_to_port_agrees_with_the_converter() {
    use polydat::convert::to_port;
    assert_eq!(
        to_port(Value::Str("41".into()), PortType::U64),
        Ok(Value::U64(41))
    );
    assert_eq!(to_port(Value::U64(7), PortType::U64), Ok(Value::U64(7)));
    assert_eq!(to_port(Value::U64(7), PortType::F64), Ok(Value::F64(7.0)));
    assert_eq!(to_port(Value::None, PortType::U64), Ok(Value::None));
    let err = to_port(Value::Str("not a number".into()), PortType::U64).expect_err("unparseable");
    assert_eq!((err.from, err.to), (PortType::Str, PortType::U64));

    for engine in engines() {
        let mut k = compile(OPEN, engine, InputVariance::Info, None).expect("builds");
        k.put_coordinates(&[0][..k.coord_slots().min(1)]);
        for text in ["0", "41", "18446744073709551614"] {
            k.set_input("n", Value::Str(text.into())).expect("takes it");
            let want = to_port(Value::Str(text.into()), PortType::U64).expect("converts");
            let Value::U64(n) = want else { unreachable!() };
            assert_eq!(
                k.pull("out"),
                Value::U64(n.wrapping_add(1)),
                "{engine}: {text}"
            );
        }
    }
}

/// `transform::convert_input` opens one declared extern, whatever the
/// setting, and the log reports its converter as info.
#[test]
fn convert_input_opens_one_extern() {
    let mut file = polydat::dsl::compile::parse_polydat(
        "extern n: u64 = 1\nextern m: u64 = 2\nout := u64_add(n, m)\n",
    )
    .expect("parses");
    polydat::dsl::transform::convert_input(&mut file, "n").expect("n is an extern");
    assert!(polydat::dsl::transform::convert_input(&mut file, "nope").is_err());
    for engine in engines() {
        let options = CompileOptions::default().engine(engine);
        let mut log = CompileEventLog::new();
        let mut k = polydat::dsl::compile::compile_ast_logged(
            &file,
            "",
            &options.clone().engine(engine),
            &mut log,
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert!(
            log.events().iter().any(|e| matches!(
                e,
                CompileEvent::InputConverterInserted { input, level: EventLevel::Info, .. }
                    if input == "n"
            )),
            "{engine}:\n{}",
            log.format()
        );
        k.put_coordinates(&[0][..k.coord_slots().min(1)]);
        k.set_input("n", Value::Str("40".into()))
            .expect("n takes text");
        assert_eq!(k.pull("out"), Value::U64(42), "{engine}");
        assert!(
            k.set_input("m", Value::Str("3".into())).is_err(),
            "{engine}: m stays declared"
        );
    }
}

/// nmbrs's case: a scope's result binding reads the builder's `count`
/// extern, and the host writes the count as text. Compiled at `Warn`,
/// the scope converts it on every engine.
#[test]
fn a_scope_s_synthesized_result_extern_converts_under_warn() {
    for engine in engines() {
        let root = polydat::dsl::compile::compile(
            "input cycle: u64\n",
            &polydat::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let mut b = SubcontextBuilder::under(root.as_ref());
        b.context(SourceContext::new("op"));
        b.with_compile_options(CompileOptions::default().input_variance(InputVariance::Warn));
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\n".to_string(),
        ));
        b.add_result_bindings("total := u64_add(count, 1)\n")
            .unwrap_or_else(|e| panic!("{engine}: {e:?}"));
        let op = b.finalize().unwrap_or_else(|e| panic!("{engine}: {e:?}"));
        let mut k = op
            .instantiate_under(root.as_ref(), engine, &[])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(
            k.input_type_origin("count"),
            Some(TypeOrigin::Inferred),
            "{engine}"
        );
        k.put_coordinates(&[0]);
        k.set_input("count", Value::Str("41".into()))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(k.pull("total"), Value::U64(42), "{engine}");
    }
}

/// A binder's copy from the parent into a child input the child
/// declared with another type is refused, on every engine: building the
/// child fails naming the input, the parent's type, and the child's
/// (input_variance.md §7).
#[test]
fn a_binder_copy_into_a_declared_input_of_another_type_is_refused() {
    for engine in engines() {
        let parent = polydat::dsl::compile::compile(
            "input cycle: u64\nextern region: str = \"eu\"\n",
            &polydat::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let child = polydat::dsl::compile::compile(
            "input cycle: u64\nextern region: u64 = 1\nout := u64_add(region, 1)\n",
            &polydat::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let err = match polydat::kernel::bind_under(parent.as_ref(), child.into_program(), &[]) {
            Ok(_) => panic!("{engine}: a str copied into a declared u64 input must be refused"),
            Err(e) => e,
        };
        match &err {
            KernelError::Write(polydat::kernel::WriteError::FromParent {
                slot,
                expected,
                got,
            }) => {
                assert_eq!(slot, "region", "{engine}");
                assert_eq!(*expected, PortType::U64, "{engine}");
                assert_eq!(*got, PortType::Str, "{engine}");
            }
            other => panic!("{engine}: expected FromParent, got {other:?}"),
        }
        let text = err.to_string();
        assert!(text.contains("parent") && text.contains("region"), "{text}");
    }
}

/// What a panic carried, as text.
fn panic_text(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

/// A child program whose `limit` the caller says it typed by inference
/// as a `u64`, compiled under `variance`.
fn inferred_limit_child(engine: Engine, variance: InputVariance) -> Box<dyn Kernel> {
    let options = CompileOptions::default()
        .engine(engine)
        .input_variance(variance)
        .inferred_externs(vec!["limit".to_string()]);
    polydat::dsl::compile(
        "input cycle: u64\nextern limit: u64 = 1\nout := u64_add(limit, 1)\n",
        &options,
    )
    .unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"))
}

/// A parent whose const `limit` is the text `text`.
fn parent_with_limit(engine: Engine, text: &str) -> Box<dyn Kernel> {
    polydat::dsl::compile::compile(
        &format!("input cycle: u64\nconst limit := \"{text}\"\n"),
        &polydat::dsl::compile::CompileOptions::default().engine(engine),
    )
    .unwrap_or_else(|e| panic!("{engine}: {e}"))
}

/// A scope under `root` whose result binding is `result`, built with
/// `options`.
fn result_scope(
    root: &dyn Kernel,
    options: CompileOptions,
    result: &str,
) -> polydat::kernel::subcontext::ScopeModule<
    polydat::kernel::subcontext::Child<polydat::kernel::subcontext::RootMarker>,
> {
    let mut b = SubcontextBuilder::under(root);
    b.context(SourceContext::new("op"));
    b.with_compile_options(options);
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\n".to_string(),
    ));
    b.add_result_bindings(result)
        .unwrap_or_else(|e| panic!("{e:?}"));
    b.finalize().unwrap_or_else(|e| panic!("{e:?}"))
}

/// A builder left at its default options names its result externs as
/// inferred on every engine its module compiles on, the interpreter's
/// program it builds at `finalize` included (input_variance.md §3, §7).
#[test]
fn a_default_builder_names_its_result_externs_inferred_on_every_engine() {
    for engine in engines() {
        let root = polydat::dsl::compile::compile(
            "input cycle: u64\n",
            &polydat::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let op = result_scope(
            root.as_ref(),
            CompileOptions::default(),
            "total := u64_add(count, 1)\n",
        );
        assert_eq!(
            op.program().input_type_origin("count"),
            Some(TypeOrigin::Inferred),
            "the program finalize built"
        );
        let k = op
            .instantiate_under(root.as_ref(), engine, &[])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(
            k.input_type_origin("count"),
            Some(TypeOrigin::Inferred),
            "{engine}"
        );
    }
}

/// A binder's copy into a child input that is open and converted is
/// written as the parent holds it, and the child's converter converts
/// it: the binder converts nothing, so a value the catalog cannot
/// convert binds and is the converter's failure at the pull
/// (input_variance.md §7).
#[test]
fn a_binder_copy_into_a_converted_input_is_written_as_it_is() {
    for engine in engines() {
        for variance in [InputVariance::Warn, InputVariance::Info] {
            let parent = parent_with_limit(engine, "10");
            let child = inferred_limit_child(engine, variance);
            let mut child = polydat::kernel::bind_under(parent.as_ref(), child.into_program(), &[])
                .unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"));
            assert_eq!(
                child.input_value("limit"),
                Some(Value::Str("10".into())),
                "{engine} {variance:?}: the slot holds the parent's value as written"
            );
            child.put_coordinates(&[0]);
            assert_eq!(child.pull("out"), Value::U64(11), "{engine} {variance:?}");

            let parent = parent_with_limit(engine, "ten");
            let child = inferred_limit_child(engine, variance);
            let bound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                polydat::kernel::bind_under(parent.as_ref(), child.into_program(), &[])
            }))
            .unwrap_or_else(|p| {
                panic!("{engine} {variance:?}: binding panicked: {}", panic_text(p))
            });
            let mut child = bound.unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"));
            child.put_coordinates(&[0]);
            let failure =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| child.pull("out")))
                    .expect_err("the converter fails");
            let text = panic_text(failure);
            assert!(text.contains("'limit'"), "{engine} {variance:?}: {text}");
        }
    }
}

/// A binder's copy into a child input whose type was inferred, and
/// which is not converted, is converted through the catalog; a value
/// the catalog cannot convert is refused as any refused copy is, not a
/// panic (input_variance.md §7).
#[test]
fn a_binder_copy_the_catalog_cannot_convert_is_refused() {
    for engine in engines() {
        let parent = parent_with_limit(engine, "10");
        let child = inferred_limit_child(engine, InputVariance::Fixed);
        let mut child = polydat::kernel::bind_under(parent.as_ref(), child.into_program(), &[])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(child.input_value("limit"), Some(Value::U64(10)), "{engine}");
        child.put_coordinates(&[0]);
        assert_eq!(child.pull("out"), Value::U64(11), "{engine}");

        let parent = parent_with_limit(engine, "ten");
        let child = inferred_limit_child(engine, InputVariance::Fixed);
        let bound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            polydat::kernel::bind_under(parent.as_ref(), child.into_program(), &[])
        }))
        .unwrap_or_else(|p| panic!("{engine}: binding panicked: {}", panic_text(p)));
        match bound {
            Err(KernelError::Write(polydat::kernel::WriteError::FromParent {
                slot,
                expected,
                got,
            })) => {
                assert_eq!(slot, "limit", "{engine}");
                assert_eq!(expected, PortType::U64, "{engine}");
                assert_eq!(got, PortType::Str, "{engine}");
            }
            Err(other) => panic!("{engine}: expected FromParent, got {other:?}"),
            Ok(_) => panic!("{engine}: text that is not a number bound into a u64 input"),
        }
    }
}

/// A scope compiled at `Warn` or `Info` whose result binding writes
/// through a parent's shared cell commits into the cell on every engine
/// pair: the write-through extern is the cell's slot and keeps the
/// cell's type, so the commit's type check sees that type and a write
/// of another type is refused (input_variance.md §7).
#[test]
fn a_write_through_commits_under_warn_and_info() {
    for variance in [InputVariance::Warn, InputVariance::Info] {
        for parent_engine in engines() {
            for child_engine in engines() {
                let pair = format!("{parent_engine} → {child_engine} {variance:?}");
                let mut root = polydat::dsl::compile::compile(
                    "input cycle: u64\nshared total := 0\n",
                    &polydat::dsl::compile::CompileOptions::default().engine(parent_engine),
                )
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
                let op = result_scope(
                    root.as_ref(),
                    CompileOptions::default().input_variance(variance),
                    "total := u64_add(total, 5)\n",
                );
                let mut child = op
                    .instantiate_under(root.as_ref(), child_engine, &[])
                    .unwrap_or_else(|e| panic!("{pair}: {e}"));
                assert_eq!(
                    child.input_port_type("total"),
                    Some(PortType::U64),
                    "{pair}"
                );
                assert_eq!(
                    child.input_type_origin("total"),
                    Some(TypeOrigin::Inferred),
                    "{pair}"
                );
                child.put_coordinates(&[0]);
                child
                    .commit_write_throughs()
                    .unwrap_or_else(|e| panic!("{pair}: {e}"));
                root.put_coordinates(&[0]);
                assert_eq!(root.pull("total"), Value::U64(5), "{pair}");

                // The slot is the parent's cell: text never reaches it.
                assert!(
                    child.set_input("total", Value::Str("x".into())).is_err(),
                    "{pair}: a write-through extern took a value of another type"
                );
                assert_eq!(root.pull("total"), Value::U64(5), "{pair}");
            }
        }
    }
}

/// A converted input reports one type, its readers', however it is
/// asked: by name on every engine, in `Kernel::externs`, and by index
/// on the interpreter, whose `Metadata` and program are the only
/// accessors that take an index. The slot stays `Dyn`: a write by name
/// or by index of a value of another type is taken as written, not
/// refused against the reported type, and the converter turns it into
/// what the reader reads (input_variance.md §5, §11).
#[test]
fn a_converted_input_reports_one_type_by_name_and_by_index() {
    use polydat::kernel::Metadata;
    for engine in engines() {
        for variance in [
            InputVariance::Fixed,
            InputVariance::Warn,
            InputVariance::Info,
        ] {
            let mut k = compile(OPEN, engine, variance, None)
                .unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"));
            let by_name = k.input_port_type("n");
            assert_eq!(by_name, Some(PortType::U64), "{engine} {variance:?}");
            assert!(
                k.externs().contains(&("n".to_string(), PortType::U64)),
                "{engine} {variance:?}"
            );
            if let Some(interpreter) = k.as_interpreter() {
                let idx = Metadata::find_input(interpreter, "n").expect("n is an input");
                assert_eq!(
                    Metadata::input_port_type_by_idx(interpreter, idx),
                    by_name,
                    "{engine} {variance:?}: Metadata by index"
                );
                assert_eq!(
                    polydat::Kernel::input_port_type(interpreter, "n"),
                    by_name,
                    "{engine} {variance:?}: Metadata by name"
                );
                let program = interpreter.program();
                assert_eq!(
                    program.input_port_type_by_idx(idx),
                    program.input_port_type("n"),
                    "{engine} {variance:?}: program by index"
                );
                // Every input, coordinates included, agrees.
                for (i, name) in program.input_names().iter().enumerate() {
                    assert_eq!(
                        program.input_port_type_by_idx(i),
                        program.input_port_type(name),
                        "{engine} {variance:?}: '{name}'"
                    );
                }
            }
            // The reported type is not what a write is checked against.
            let converted = variance != InputVariance::Fixed;
            let by_name_write = k.set_input("n", Value::Str("5".into()));
            assert_eq!(by_name_write.is_ok(), converted, "{engine} {variance:?}");
            if converted {
                assert_eq!(k.pull("out"), Value::U64(6), "{engine} {variance:?}");
            }
            let by_index_write = polydat::kernel::Assigner::bind(k.as_mut(), &[], &[], &["n"])
                .and_then(|mut bound| bound.set_at(0, Value::Str("7".into())));
            assert_eq!(by_index_write.is_ok(), converted, "{engine} {variance:?}");
            if converted {
                assert_eq!(k.pull("out"), Value::U64(8), "{engine} {variance:?}");
            }
        }
    }
}

/// `Kernel::externs` reports a converted input with the type its
/// readers read, as `input_port_type` does, on every engine
/// (input_variance.md §11).
#[test]
fn externs_reports_a_converted_input_with_its_readers_type() {
    for engine in engines() {
        for variance in [
            InputVariance::Fixed,
            InputVariance::Warn,
            InputVariance::Info,
        ] {
            let k = compile(OPEN, engine, variance, None)
                .unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"));
            let externs = k.externs();
            for (name, ty) in &externs {
                assert_eq!(
                    k.input_port_type(name),
                    Some(*ty),
                    "{engine} {variance:?}: '{name}'"
                );
            }
            assert!(
                externs.contains(&("n".to_string(), PortType::U64)),
                "{engine} {variance:?}: {externs:?}"
            );
        }
    }
}

/// The converter placements for input `input` that `log` lists at
/// `level`.
fn converters_for(log: &CompileEventLog, input: &str, level: EventLevel) -> usize {
    log.events()
        .iter()
        .filter(|e| {
            matches!(
                e,
                CompileEvent::InputConverterInserted { input: i, level: l, .. }
                    if i == input && *l == level
            )
        })
        .count()
}

/// A scope's module carries the compile log of its body: under `Warn`
/// and `Info` it lists each converter the compiler placed, at the
/// configured level, from `finalize` on, and lists it once however many
/// engines the module is then compiled on (input_variance.md §4, §9).
#[test]
fn a_scope_module_lists_each_converter_once_across_engines() {
    for (variance, level) in [
        (InputVariance::Warn, EventLevel::Warning),
        (InputVariance::Info, EventLevel::Info),
    ] {
        for parent_engine in engines() {
            let root = polydat::dsl::compile::compile(
                "input cycle: u64\n",
                &polydat::dsl::compile::CompileOptions::default().engine(parent_engine),
            )
            .unwrap_or_else(|e| panic!("{parent_engine}: {e}"));
            let op = result_scope(
                root.as_ref(),
                CompileOptions::default().input_variance(variance),
                "total := u64_add(count, 1)\n",
            );
            let at_finalize = op.compile_log();
            assert_eq!(
                converters_for(&at_finalize, "count", level),
                1,
                "{parent_engine} {variance:?}: at finalize\n{}",
                at_finalize.format()
            );
            for engine in engines() {
                op.instantiate_under(root.as_ref(), engine, &[])
                    .unwrap_or_else(|e| panic!("{parent_engine} → {engine}: {e}"));
                let log = op.compile_log();
                assert_eq!(
                    converters_for(&log, "count", level),
                    1,
                    "{parent_engine} → {engine} {variance:?}\n{}",
                    log.format()
                );
            }
        }
    }
}

/// Under `Fixed` a scope's module lists no converter, and a builder's
/// own warning, an import its body never reads, is in the same log.
#[test]
fn a_scope_module_s_log_holds_the_builder_s_warnings() {
    use polydat::kernel::subcontext::ImportSpec;
    let root = polydat::dsl::compile::compile(
        "input cycle: u64\nextern region: str = \"eu\"\n",
        &polydat::dsl::compile::CompileOptions::default()
            .engine(Engine::Interpreter(JitMode::Auto)),
    )
    .expect("builds");
    let mut b = SubcontextBuilder::under(root.as_ref());
    b.context(SourceContext::new("op"));
    b.import(ImportSpec::extern_("region", PortType::Str));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nout := u64_add(cycle, 1)\n".to_string(),
    ));
    let op = b.finalize().expect("finalizes");
    let log = op.compile_log();
    assert!(
        !log.events()
            .iter()
            .any(|e| matches!(e, CompileEvent::InputConverterInserted { .. })),
        "{}",
        log.format()
    );
    assert!(
        log.warnings().iter().any(|e| matches!(
            e,
            CompileEvent::Warning { message } if message.contains("`region`")
        )),
        "{}",
        log.format()
    );
}

/// A scope tree built from matter reports into the log each matter was
/// given: a root's compile, and a child's module on the interpreter and
/// on its parent's engine, each converter once (input_variance.md §9).
#[test]
fn matter_reports_its_converters_into_the_log_it_was_given() {
    use polydat::kernel::Construction;
    use polydat::kernel::subcontext::PolydatMatter;
    let options = || CompileOptions::default().input_variance(InputVariance::Warn);

    // A root whose const `y` has an auto-extern, which `Warn` opens.
    let mut root_log = CompileEventLog::new();
    let matter = PolydatMatter::builder()
        .label("root")
        .source("extern other: u64 = 1\nconst y := other + 1\nout := u64_add(y, 1)\n")
        .options(options())
        .compile_log(&mut root_log)
        .build()
        .expect("matter");
    polydat::kernel::PolydatKernel::root(matter).expect("root builds");
    assert_eq!(
        converters_for(&root_log, "y", EventLevel::Warning),
        1,
        "{}",
        root_log.format()
    );

    for engine in engines() {
        let parent = polydat::dsl::compile::compile(
            "input cycle: u64\n",
            &polydat::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let mut log = CompileEventLog::new();
        let matter = PolydatMatter::builder()
            .label("op")
            .source("input cycle: u64\n")
            .result_bindings("total := u64_add(count, 1)\n")
            .options(options())
            .compile_log(&mut log)
            .build()
            .expect("matter");
        let mut child = matter
            .build_under(parent.as_ref())
            .unwrap_or_else(|e| panic!("{engine}: {e:?}"));
        assert_eq!(
            converters_for(&log, "count", EventLevel::Warning),
            1,
            "{engine}\n{}",
            log.format()
        );
        child.put_coordinates(&[0]);
        child
            .set_input("count", Value::Str("41".into()))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(child.pull("total"), Value::U64(42), "{engine}");
    }
}

/// A write-through extern is never open: under `Error` a scope whose
/// only synthesized extern is one builds, and under `Warn` it gets no
/// converter and no event (input_variance.md §7).
#[test]
fn a_write_through_extern_is_never_open() {
    for engine in engines() {
        for variance in [InputVariance::Error, InputVariance::Warn] {
            let root = polydat::dsl::compile::compile(
                "input cycle: u64\nshared total := 0\n",
                &polydat::dsl::compile::CompileOptions::default().engine(engine),
            )
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
            let op = result_scope(
                root.as_ref(),
                CompileOptions::default().input_variance(variance),
                "total := u64_add(total, 5)\n",
            );
            op.instantiate_under(root.as_ref(), engine, &[])
                .unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"));
            let log = op.compile_log();
            assert!(
                !log.events()
                    .iter()
                    .any(|e| matches!(e, CompileEvent::InputConverterInserted { .. })),
                "{engine} {variance:?}\n{}",
                log.format()
            );
        }
    }
}

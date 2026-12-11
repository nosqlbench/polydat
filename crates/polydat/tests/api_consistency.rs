// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The host surface answers alike wherever a host meets it
//! (engines.md §3.5): a name a kernel does not have, the count of the
//! values a write takes, the scalar accessors of a value, the bindings'
//! shape, and the one cell type.

use polydat::ast::{PortType, Value, ValueRef};
use polydat::dsl::CompileOptions;
use polydat::dsl::compile::compile;
use polydat::kernel::{Accessor, Assigner, CellSnapshot, ReadError, SharedCell};
use polydat::{Engine, JitMode, Provenance};

fn every_engine() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Auto),
        Engine::Closures(Provenance::Auto),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::Auto));
        all.push(Engine::PureNative(Provenance::Auto));
    }
    all
}

const SRC: &str = "input cycle: u64\nextern r: str = \"a\"\nextern n: u64 = 1\nconst k := 3\n\
                   out := \"{r}-{cycle}\"\n";

/// The text of a panic's payload.
fn panic_text(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

/// A name the kernel does not have: `pull` panics with the text of
/// `ReadError::UnknownOutput`, `try_pull` returns it, and every reader
/// that answers `Option` answers `None`, on every engine.
#[test]
fn an_unknown_name_has_one_answer_on_every_engine() {
    for engine in every_engine() {
        let mut k = compile(SRC, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let want = ReadError::UnknownOutput {
            name: "nope".into(),
            known: k.output_names(),
        };
        let raised = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("nope")))
            .expect_err("an unknown output");
        assert_eq!(panic_text(raised), want.to_string(), "{engine}");
        assert_eq!(k.try_pull("nope"), Err(want), "{engine}");
        k.put_coordinates(&[4]);
        assert_eq!(k.try_pull("out"), Ok(Value::Str("a-4".into())), "{engine}");

        assert_eq!(k.input_value("nope"), None, "{engine}");
        assert_eq!(k.input_default("nope"), None, "{engine}");
        assert_eq!(k.input_port_type("nope"), None, "{engine}");
        assert_eq!(k.input_is_cell_bound("nope"), None, "{engine}");
        assert_eq!(k.input_is_cell_bound("n"), Some(false), "{engine}");
        assert_eq!(k.output_type("nope"), None, "{engine}");
        assert_eq!(k.output_modifier("nope"), None, "{engine}");
        assert_eq!(
            k.output_modifier("out"),
            Some(polydat::dsl::ast::BindingModifier::NONE),
            "{engine}"
        );
        assert!(
            k.output_modifier("k").is_some_and(|m| m.is_const()),
            "{engine}"
        );
        assert!(k.output_cell("nope").is_none(), "{engine}");
        assert!(k.dataset_sources("nope").is_none(), "{engine}");
        match k.set_input("nope", Value::U64(1)) {
            Err(polydat::WriteError::UnknownWire { name, known }) => {
                assert_eq!(name, "nope", "{engine}");
                assert_eq!(known, k.input_names(), "{engine}");
            }
            other => panic!("{engine}: {other:?}"),
        }
    }
}

/// A write of several values checks their count before it writes any:
/// `put_coordinates` refuses more values than coordinate slots, and an
/// `Assigner`'s `set` any other count than its externs', on every
/// engine.
#[test]
fn a_multi_value_write_checks_its_count_first() {
    for engine in every_engine() {
        let mut k = compile(SRC, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        k.put_coordinates(&[2]);
        let long = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            k.put_coordinates(&[7, 8]);
        }))
        .expect_err("two values for one coordinate");
        assert!(
            panic_text(long).contains("2 values for 1 coordinate slot(s)"),
            "{engine}"
        );
        assert_eq!(k.input_value("cycle"), Some(Value::U64(2)), "{engine}");
        // A shorter list writes the leading coordinates, which is none.
        k.put_coordinates(&[]);
        assert_eq!(k.input_value("cycle"), Some(Value::U64(2)), "{engine}");

        let mut drive = Assigner::bind(k.as_mut(), &[], &[], &["r", "n"]).unwrap();
        for values in [
            vec![Value::Str("b".into())],
            vec![Value::Str("b".into()), Value::U64(2), Value::U64(3)],
        ] {
            let count = values.len();
            let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = drive.set(values);
            }))
            .expect_err("a count other than the externs'");
            assert!(
                panic_text(refused).contains(&format!("{count} given for 2 bound")),
                "{engine}"
            );
            assert_eq!(
                drive.kernel().input_value("r"),
                Some(Value::Str("a".into())),
                "{engine}: nothing written"
            );
        }
        drive
            .set([Value::Str("c".into()), Value::U64(5)])
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(drive.kernel().input_value("n"), Some(Value::U64(5)));
    }
}

/// The scalar accessors read by one rule: the type's carrier, a stored
/// form as a slot of the type reads it, and the catalog's exact
/// widenings; a `try_as_*` answers `None` where its accessor panics, and
/// `None` has no port type.
#[test]
fn the_scalar_accessors_read_by_one_rule() {
    let t = Value::Bool(true);
    assert_eq!(t.as_u64(), 1);
    assert_eq!(t.as_i64(), 1);
    assert_eq!(t.as_u128(), 1);
    assert_eq!(t.as_i128(), 1);
    assert_eq!(t.as_f64(), 1.0);
    assert_eq!(Value::U64(u64::MAX).as_u128(), u128::from(u64::MAX));
    assert_eq!(Value::U64(u64::MAX).as_i128(), i128::from(u64::MAX));
    assert_eq!(Value::I64(-1).as_i128(), -1);
    // `u64` storage of an `i64` is read by its bits, as an `i64` slot
    // holds it.
    assert_eq!(Value::U64(u64::MAX).as_i64(), -1);
    assert_eq!(Value::U64(1).try_as_f64(), None, "an integer may round");
    assert_eq!(Value::U64(1).try_as_bool(), None);
    assert_eq!(Value::I64(-1).try_as_u64(), None);
    assert_eq!(Value::Str("1".into()).try_as_u64(), None);
    assert_eq!(Value::None.try_as_u64(), None);
    assert_eq!(Value::None.port_type(), None);
    assert_eq!(ValueRef::None.port_type(), None);
    assert_eq!(Value::U64(1).port_type(), Some(PortType::U64));
    // `ValueRef` reads a narrow float's bit pattern as `Value` does.
    let bits = Value::U64(u64::from((-0.0f32).to_bits()));
    let view = ValueRef::from(&bits);
    assert_eq!(
        view.is_truthy_as(PortType::F32),
        bits.is_truthy_as(PortType::F32)
    );
    assert!(!view.is_truthy_as(PortType::F32));
    let one_and_a_half = Value::U64(u64::from(1.5f32.to_bits()));
    assert_eq!(
        ValueRef::from(&one_and_a_half).to_display_string_as(PortType::F32),
        one_and_a_half.to_display_string_as(PortType::F32)
    );
}

/// The three bindings have one shape: each is bound by `bind`, gives the
/// kernel back, carries to a fork whole, reports its outputs, and reads
/// as `Debug`; an `Accessor` is a closure of its reads.
#[test]
fn the_bindings_have_one_shape() {
    for engine in every_engine() {
        let mut k = compile(SRC, &CompileOptions::default().engine(engine)).unwrap();
        let accessor = Accessor::bind(k.as_mut(), &["out"]).unwrap();
        assert!(format!("{accessor:?}").contains("Accessor"), "{engine}");
        let mut read = accessor.into_pull();
        let mut row = Vec::new();
        read(&mut row);
        assert_eq!(row, vec![Value::Str("a-0".into())], "{engine}");
        drop(read);

        let drive = Assigner::bind(k.as_mut(), &["cycle"], &[], &[])
            .unwrap()
            .reading(&["out", "cycle"])
            .unwrap();
        assert_eq!((drive.len(), drive.is_empty()), (2, false), "{engine}");
        assert!(format!("{drive:?}").contains("Assigner"), "{engine}");
    }
    let mut slots = polydat::dsl::compile::compile_to_assembler(
        "input cycle: u64\ninput shard: u64\nlabel := \"{shard}/{cycle}\"\n",
        &polydat::dsl::compile::CompileOptions::default(),
    )
    .unwrap()
    .compile_slots(Engine::Closures(Provenance::Raw))
    .unwrap();
    let mut reads = polydat::SlotReader::bind(slots.as_mut(), &["cycle", "shard"]).unwrap();
    reads.eval_coords(&[3, 7]);
    assert_eq!(reads.outputs().len(), 2);
    assert_eq!(reads.outputs()[1].port_type(), PortType::U64);
    let mut fork = reads.fork();
    fork.eval_coords(&[4, 7]);
    assert_eq!((fork.word_at(0), reads.word_at(0)), (4, 3));
    assert!(format!("{fork:?}").contains("SlotReader"));
    let owned = fork.into_kernel();
    assert_eq!(owned.output_names(), slots.output_names());
}

/// A host makes a cell with `SharedCell::new`, the one constructor, and
/// reads it as a named snapshot; a cell of a type a slot does not take
/// is one error whoever offers it.
#[test]
fn one_cell_type_and_one_refusal() {
    let cell = SharedCell::new("total", PortType::U64, Value::U64(5)).unwrap();
    assert_eq!(
        cell.snapshot(),
        CellSnapshot {
            value: Value::U64(5),
            revision: 0
        }
    );
    assert!(SharedCell::ptr_eq(&cell, &cell.clone()));
    for engine in every_engine() {
        let mut k = compile(
            "input cycle: u64\nshared s: u8 := 1\n",
            &CompileOptions::default().engine(engine),
        )
        .unwrap();
        let refused = k.attach_shared_cell("s", cell.clone());
        assert_eq!(
            refused,
            Err(polydat::kernel::SharedCellError::CellType {
                name: "s".into(),
                declared: PortType::U8,
                cell: PortType::U64,
            }),
            "{engine}"
        );
        assert_eq!(
            k.bind_input_cell("s", cell.clone()),
            Err(polydat::kernel::SharedCellError::CellType {
                name: "s".into(),
                declared: PortType::U8,
                cell: PortType::U64,
            }),
            "{engine}"
        );
    }
}

/// A program's kernel is created by a fallible form as well, which
/// returns what `create_kernel` panics with.
#[test]
fn a_kernel_is_created_by_a_fallible_form() {
    for engine in every_engine() {
        let k = compile(SRC, &CompileOptions::default().engine(engine)).unwrap();
        let mut created = k
            .into_program()
            .try_create_kernel()
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        created.put_coordinates(&[1]);
        assert_eq!(created.pull("out"), Value::Str("a-1".into()), "{engine}");
    }
}

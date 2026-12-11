// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Expression stubs and scoped expressions on every engine
//! (polydat_grammar_programmatic.md §11): a stub parsed once and bound
//! under a parent runs on the parent's engine, `set` refuses what
//! `set_input` refuses, `set_converted` converts first and keeps the
//! converter's reason, `bind` resolves its output, and a typed extern
//! starts at its own type's zero.

use polydat::ast::{PortType, Value};
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::dsl::stub::{ExprStub, GraphMatter, ScopedExpr};
use polydat::kernel::WriteError;
use polydat::{Engine, JitMode, Kernel, Provenance};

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

fn parent(engine: Engine) -> Box<dyn Kernel> {
    compile(
        "input cycle: u64\nbase := 40\n",
        &CompileOptions::default().engine(engine),
    )
    .unwrap_or_else(|e| panic!("{engine}: {e}"))
}

fn predicate(parent: &dyn Kernel) -> ScopedExpr {
    let mut matter = GraphMatter::new();
    matter.extern_wire::<u64>("threshold").bind(
        ExprStub::parse("__pred", "threshold > 50")
            .expect("parse")
            .returning::<u64>()
            .volatile(),
    );
    ScopedExpr::bind(parent, "__pred", matter).expect("bind")
}

#[test]
fn a_scoped_expression_runs_on_its_parents_engine() {
    for engine in every_engine() {
        let parent = parent(engine);
        let mut pred = predicate(parent.as_ref());
        assert_eq!(pred.kernel().engine(), parent.engine(), "{engine}");
        assert!(
            pred.set("threshold", Value::U64(100))
                .unwrap()
                .is_true()
                .unwrap(),
            "{engine}"
        );
        assert!(
            !pred
                .set("threshold", Value::U64(10))
                .unwrap()
                .is_true()
                .unwrap(),
            "{engine}"
        );
        // A value of another type is refused by `set`, as `set_input`
        // refuses it, and converted by `set_converted`, by the one
        // conversion rule.
        assert!(
            matches!(
                pred.set("threshold", Value::Str("70".into())),
                Err(WriteError::TypeMismatch { .. })
            ),
            "{engine}"
        );
        assert!(
            pred.set_converted("threshold", Value::Str("70".into()))
                .unwrap()
                .is_true()
                .unwrap(),
            "{engine}"
        );
    }
}

#[test]
fn set_refuses_what_set_input_refuses() {
    for engine in every_engine() {
        let parent = parent(engine);
        let mut pred = predicate(parent.as_ref());
        assert!(
            matches!(
                pred.set("nope", Value::U64(1)),
                Err(WriteError::UnknownWire { .. })
            ),
            "{engine}: an unknown name"
        );
        // An expression that reads the parent's coordinate has it as a
        // coordinate of its own.
        let mut matter = GraphMatter::new();
        matter.bind(ExprStub::parse("__c", "u64_add(cycle, 1)").expect("parse"));
        let mut reads_cycle = ScopedExpr::bind(parent.as_ref(), "__c", matter).expect("bind");
        let coordinate = reads_cycle.set("cycle", Value::U64(1)).err();
        assert!(
            matches!(coordinate, Some(WriteError::CoordinateSlot { .. })),
            "{engine}: a coordinate: {coordinate:?}"
        );
        assert!(
            matches!(
                pred.set("threshold", Value::Str("not a number".into())),
                Err(WriteError::TypeMismatch {
                    expected: PortType::U64,
                    got: PortType::Str,
                    ..
                })
            ),
            "{engine}: a value that does not convert"
        );
    }
}

/// `set_converted` keeps the converter's reason for a value the catalog
/// cannot convert, where `set` refuses the value for its type; and a
/// scoped expression is bound to an output its matter defines, or not
/// at all: the name is resolved when it is bound, on every engine.
#[test]
fn set_converted_keeps_the_reason_and_bind_resolves_the_output() {
    use polydat::dsl::stub::ScopedExprError;
    use polydat::kernel::ReadError;
    for engine in every_engine() {
        let parent = parent(engine);
        let mut pred = predicate(parent.as_ref());
        match pred.set_converted("threshold", Value::Str("not a number".into())) {
            Err(WriteError::Conversion { slot, error }) => {
                assert_eq!(slot, "threshold", "{engine}");
                assert_eq!(error.from, PortType::Str, "{engine}");
                assert_eq!(error.to, PortType::U64, "{engine}");
                assert!(!error.reason().is_empty(), "{engine}: the adapter's reason");
            }
            other => panic!("{engine}: expected Conversion, got {other:?}"),
        }
        let mut matter = GraphMatter::new();
        matter
            .extern_wire::<u64>("x")
            .bind(ExprStub::parse("o", "u64_add(x, 1)").expect("parse"));
        match ScopedExpr::bind(parent.as_ref(), "nope", matter) {
            Err(ScopedExprError::Output(ReadError::UnknownOutput { name, known })) => {
                assert_eq!(name, "nope", "{engine}");
                assert!(known.iter().any(|n| n == "o"), "{engine}: {known:?}");
            }
            other => panic!("{engine}: expected an unknown output, got {other:?}"),
        }
    }
}

/// `set` on a narrow wire takes a carrier that fits the wire's type and
/// refuses a number that does not with the write's own error, which
/// holds the value in the form it was given, as `set_input` does
/// (input_variance.md §6): a carrier, and text that converts to a
/// number past the range.
#[test]
fn set_refuses_a_carrier_outside_a_narrow_wire_s_range() {
    use polydat::kernel::RefusedValue;
    for engine in every_engine() {
        let parent = parent(engine);
        let mut matter = GraphMatter::new();
        matter.extern_wire_typed("small", PortType::U8).bind(
            ExprStub::parse("__wide", "__u8_to_u64(small)")
                .expect("parse")
                .returning::<u64>(),
        );
        let mut scoped = ScopedExpr::bind(parent.as_ref(), "__wide", matter)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        scoped.set("small", Value::U64(255)).unwrap();
        assert_eq!(scoped.pull().unwrap(), Value::U64(255), "{engine}");
        // Text converts by the one conversion rule, into the range.
        scoped
            .set_converted("small", Value::Str("7".into()))
            .unwrap();
        assert_eq!(scoped.pull().unwrap(), Value::U64(7), "{engine}");
        assert_eq!(
            scoped.set("small", Value::U64(256)).err(),
            Some(WriteError::OutOfRange {
                slot: "small".into(),
                expected: PortType::U8,
                value: RefusedValue::Integer(256),
            }),
            "{engine}"
        );
        assert_eq!(
            scoped
                .set_converted("small", Value::Str("256".into()))
                .err(),
            Some(WriteError::OutOfRange {
                slot: "small".into(),
                expected: PortType::U8,
                value: RefusedValue::Text("256".into()),
            }),
            "{engine}: text past the range"
        );
        assert_eq!(
            scoped.set_converted("small", Value::F64(300.0)).err(),
            Some(WriteError::OutOfRange {
                slot: "small".into(),
                expected: PortType::U8,
                value: RefusedValue::Float(300.0),
            }),
            "{engine}: a float past the range"
        );
        assert_eq!(
            scoped.pull().unwrap(),
            Value::U64(7),
            "{engine}: after the refusals"
        );
    }
}

/// `set` on an `f32` wire converts an `f64`, and refuses one the type
/// rounds to an infinity as a number outside its range, as the `f64`
/// was given, and so text that spells one.
#[test]
fn set_refuses_a_float_outside_a_narrow_float_wire_s_range() {
    use polydat::kernel::RefusedValue;
    for engine in every_engine() {
        let parent = parent(engine);
        let mut matter = GraphMatter::new();
        matter.extern_wire_typed("small", PortType::F32).bind(
            ExprStub::parse("__wide", "__f32_to_f64(small)")
                .expect("parse")
                .returning::<f64>(),
        );
        let mut scoped = ScopedExpr::bind(parent.as_ref(), "__wide", matter)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        scoped.set_converted("small", Value::F64(1.5)).unwrap();
        assert_eq!(scoped.pull().unwrap(), Value::F64(1.5), "{engine}");
        for (given, refused) in [
            (Value::F64(1e300), RefusedValue::Float(1e300)),
            (
                Value::Str("-1e39".into()),
                RefusedValue::Text("-1e39".into()),
            ),
        ] {
            let err = scoped.set_converted("small", given.clone()).err();
            assert_eq!(
                err,
                Some(WriteError::OutOfRange {
                    slot: "small".into(),
                    expected: PortType::F32,
                    value: refused,
                }),
                "{engine}: {given:?}"
            );
        }
        assert_eq!(
            scoped.pull().unwrap(),
            Value::F64(1.5),
            "{engine}: after the refusals"
        );
    }
}

#[test]
fn a_typed_extern_starts_at_its_own_types_zero() {
    for engine in every_engine() {
        let parent = parent(engine);
        let mut matter = GraphMatter::new();
        matter
            .extern_wire::<u64>("n")
            .extern_wire::<f64>("x")
            .extern_wire_typed("s", PortType::Str)
            .extern_wire_typed("b", PortType::Bool)
            .bind(ExprStub::parse("__n", "n").unwrap().returning::<u64>())
            .bind(ExprStub::parse("__x", "x").unwrap().returning::<f64>())
            .bind(ExprStub::parse("__s", "s").unwrap())
            .bind(ExprStub::parse("__b", "b").unwrap());
        let mut scoped = ScopedExpr::bind(parent.as_ref(), "__s", matter)
            .unwrap_or_else(|e| panic!("{engine}: {e}"));
        let k = scoped.kernel();
        assert_eq!(k.pull("__n"), Value::U64(0), "{engine}");
        assert_eq!(k.pull("__x"), Value::F64(0.0), "{engine}");
        assert_eq!(k.pull("__s"), Value::Str("".into()), "{engine}");
        assert_eq!(k.pull("__b"), Value::Bool(false), "{engine}");
        scoped.set("s", Value::Str("set".into())).unwrap();
        assert_eq!(scoped.pull().unwrap(), Value::Str("set".into()), "{engine}");
    }
}

#[test]
fn returning_casts_and_is_true_reads_each_truth_form() {
    for engine in every_engine() {
        let parent = parent(engine);
        let mut matter = GraphMatter::new();
        matter
            .extern_wire::<u64>("n")
            .bind(ExprStub::parse("__half", "n").unwrap().returning::<f64>());
        let mut half = ScopedExpr::bind(parent.as_ref(), "__half", matter).unwrap();
        assert!(!half.is_true().unwrap(), "{engine}: F64 zero is false");
        assert_eq!(
            half.set("n", Value::U64(3)).unwrap().pull().unwrap(),
            Value::F64(3.0),
            "{engine}"
        );
        assert!(half.is_true().unwrap(), "{engine}: F64 nonzero is true");
    }
}

/// `is_true` reads any value by the one truth rule a tile's branch is
/// decided by (polytile.md §5.8), on every engine: an empty string,
/// JSON array or vector is false, and a value with no `u64` reading is
/// read, not a panic.
#[test]
fn is_true_reads_every_value_by_the_one_truth_rule() {
    for engine in every_engine() {
        let parent = parent(engine);
        for (expr, truth) in [
            ("40 > 0", true),
            ("40 > 50", false),
            ("\"\"", false),
            ("\"x\"", true),
            ("json_array()", false),
            ("json_array(1)", true),
            ("json_object()", false),
            ("str_to_vec_i64(\"[]\")", false),
            ("str_to_vec_i64(\"[0]\")", true),
        ] {
            let mut matter = GraphMatter::new();
            matter.bind(ExprStub::parse("__t", expr).expect(expr).volatile());
            let mut scoped = ScopedExpr::bind(parent.as_ref(), "__t", matter)
                .unwrap_or_else(|e| panic!("{engine}: {expr}: {e}"));
            assert_eq!(scoped.is_true().unwrap(), truth, "{engine}: {expr}");
        }
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A narrow slot holds a value of its type, whichever way the value
//! came in (type_system.md §4, input_variance.md §5 to §7).
//!
//! The narrow integer types and the narrow floats share a carrier with
//! the widest type of their kind: a `u8` is a `Value::U64`, an `i16` a
//! `Value::I64`, an `f32` its bit pattern in a `Value::U64`. Every
//! reader of a narrow wire relies on the carrier holding a value of the
//! narrow type, and the readers differ on one that does not: a node
//! body truncates it and native code reads the whole word. So a value
//! that does not fit is refused at each door a value comes through into
//! a narrow slot, alike on every engine and in every provenance mode:
//!
//! - a host write to a declared input, by name and by index;
//! - a converter node, and `convert::to_port`, which it applies;
//! - a binder's copy from a parent, and the cell a binder attaches;
//! - an input's default, at the build;
//! - a coordinate, which is a `u64` and is declared nothing else.

use polydat::ast::{PortType, Value};
use polydat::compile::assembly::boundary_adapter;
use polydat::convert::{ConvertRefusal, to_port};
use polydat::dsl::compile::{CompileOptions, InputVariance, compile_polydat_kernel_with_options};
use polydat::kernel::{RefusedValue, WriteError, bind_under, propagate_inputs};
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

/// The interpreter with cones off: every node runs its own body.
const REFERENCE: Engine = Engine::Interpreter(JitMode::Off);

/// Every engine in every provenance mode. A mode an engine does not
/// have is refused at the build, and the tests skip it.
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
        if cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
            all.push(Engine::PureNative(mode));
        }
    }
    all
}

/// `src` on `engine`. With a `variance`, `d` is named to the compiler
/// as an extern whose type was inferred, which the setting then opens
/// or leaves. `None` is an engine that does not have the mode.
fn build(src: &str, engine: Engine, variance: Option<InputVariance>) -> Option<Box<dyn Kernel>> {
    let options = CompileOptions {
        engine,
        input_variance: variance.unwrap_or(InputVariance::Fixed),
        inferred_externs: variance.iter().map(|_| "d".to_string()).collect(),
        ..CompileOptions::default()
    };
    match compile_polydat_kernel_with_options(src, &options, None) {
        Ok(k) => Some(k),
        // The interpreter has no provenance mode to lack, and every
        // compiled engine has `Raw`.
        Err(KernelError::Refused { .. })
            if !matches!(
                engine,
                Engine::Interpreter(_)
                    | Engine::Closures(Provenance::Raw)
                    | Engine::Native(Provenance::Raw)
                    | Engine::PureNative(Provenance::Raw)
            ) =>
        {
            None
        }
        Err(e) => panic!("{engine}: {e}\n{src}"),
    }
}

fn payload_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

/// `out` pulled, or what the pull failed with.
fn pull(k: &mut dyn Kernel) -> Result<Value, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("out"))).map_err(payload_text)
}

/// The name of the catalog's adapter from `from` to `to`.
fn adapter(from: PortType, to: PortType) -> String {
    boundary_adapter(from, to)
        .unwrap_or_else(|| panic!("the catalog converts {from} to {to}"))
        .meta()
        .name
        .clone()
}

/// What the catalog's adapter from `value`'s type to `to` fails with on
/// `value`, less the adapter's name.
fn adapter_refusal(value: Value, to: PortType) -> String {
    let node = boundary_adapter(value.port_type().expect("a value"), to).expect("a catalog entry");
    let text = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut out = vec![Value::None];
        node.eval(&[value], &mut out);
    }))
    .map(|()| panic!("the adapter took the value"))
    .unwrap_or_else(payload_text);
    let name = format!("{}: ", node.meta().name);
    text.strip_prefix(&name)
        .unwrap_or_else(|| panic!("`{text}` starts with the adapter's name"))
        .to_string()
}

/// One narrow type: the values at its edges that fit, with what a
/// widening reader makes of each, and the values past them, with why
/// each is refused.
struct Narrow {
    ty: PortType,
    /// The widest type of its kind, which a reader widens it to.
    wide: PortType,
    fits: Vec<(Value, Value)>,
    refused: Vec<(Value, String)>,
}

fn narrow_types() -> Vec<Narrow> {
    let unsigned = |ty: PortType, max: u64| Narrow {
        ty,
        wide: PortType::U64,
        fits: vec![
            (Value::U64(0), Value::U64(0)),
            (Value::U64(1), Value::U64(1)),
            (Value::U64(max), Value::U64(max)),
        ],
        refused: vec![
            (
                Value::U64(max + 1),
                format!("value {} exceeds {ty}::MAX ({max})", max + 1),
            ),
            (
                Value::U64(u64::MAX),
                format!("value {} exceeds {ty}::MAX ({max})", u64::MAX),
            ),
        ],
    };
    let signed = |ty: PortType, min: i64, max: i64| {
        let outside = |n: i64| format!("value {n} out of {ty} range [{min}, {max}]");
        Narrow {
            ty,
            wide: PortType::I64,
            fits: vec![
                (Value::I64(min), Value::I64(min)),
                (Value::I64(-1), Value::I64(-1)),
                (Value::I64(0), Value::I64(0)),
                (Value::I64(max), Value::I64(max)),
                // `u64` storage of a signed type is read by its bits.
                (Value::U64(max as u64), Value::I64(max)),
                (Value::U64(u64::MAX), Value::I64(-1)),
                (Value::U64(min as u64), Value::I64(min)),
            ],
            refused: vec![
                (Value::I64(min - 1), outside(min - 1)),
                (Value::I64(max + 1), outside(max + 1)),
                (Value::I64(i64::MIN), outside(i64::MIN)),
                (Value::I64(i64::MAX), outside(i64::MAX)),
                (Value::U64(max as u64 + 1), outside(max + 1)),
            ],
        }
    };
    let f32_bits = |x: f32| Value::U64(u64::from(x.to_bits()));
    let f16_bits = |x: f32| Value::U64(u64::from(half::f16::from_f32(x).to_bits()));
    vec![
        unsigned(PortType::U8, u64::from(u8::MAX)),
        unsigned(PortType::U16, u64::from(u16::MAX)),
        unsigned(PortType::U32, u64::from(u32::MAX)),
        signed(PortType::I8, i64::from(i8::MIN), i64::from(i8::MAX)),
        signed(PortType::I16, i64::from(i16::MIN), i64::from(i16::MAX)),
        signed(PortType::I32, i64::from(i32::MIN), i64::from(i32::MAX)),
        Narrow {
            ty: PortType::F32,
            wide: PortType::F64,
            fits: vec![
                (f32_bits(0.0), Value::F64(0.0)),
                (f32_bits(1.5), Value::F64(1.5)),
                (f32_bits(f32::MAX), Value::F64(f64::from(f32::MAX))),
                // The widest bit pattern: `-0.0`.
                (Value::U64(1 << 31), Value::F64(-0.0)),
            ],
            refused: vec![(
                Value::U64(1 << 32),
                format!(
                    "value {} is not an f32 bit pattern: it exceeds u32::MAX ({})",
                    1u64 << 32,
                    u32::MAX
                ),
            )],
        },
        Narrow {
            ty: PortType::F16,
            wide: PortType::F64,
            fits: vec![
                (f16_bits(0.0), Value::F64(0.0)),
                (f16_bits(1.5), Value::F64(1.5)),
                (Value::U64(1 << 15), Value::F64(-0.0)),
            ],
            refused: vec![(
                Value::U64(1 << 16),
                format!(
                    "value {} is not an f16 bit pattern: it exceeds u16::MAX ({})",
                    1u64 << 16,
                    u16::MAX
                ),
            )],
        },
    ]
}

/// A program whose extern `d` has type `declared` and whose `out` reads
/// it as `narrow.ty`, widened.
fn reader(narrow: &Narrow, declared: &str) -> String {
    format!(
        "input cycle: u64\nextern d: {declared}\nout := {}(d)\n",
        adapter(narrow.ty, narrow.wide)
    )
}

/// `NaN != NaN`, and `-0.0 == 0.0`: values agree as they print.
fn same(a: &Value, b: &Value) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

/// `value` as a slot whose widest type is `wide` holds it: under the
/// carrier, so `u64` storage of a signed type is the `i64` with its bits,
/// and every other carrier is held as written (input_variance.md §6).
fn carried(value: &Value, wide: PortType) -> Value {
    match (value, wide) {
        (Value::U64(bits), PortType::I64) => Value::I64(*bits as i64),
        (other, _) => other.clone(),
    }
}

/// The value a refusal holds for `value`: the number a slot whose widest
/// type is `wide` reads in the carrier, `u64` storage of a signed type
/// by its bits, and a narrow float's bit pattern as that.
fn number(value: &Value, wide: PortType) -> RefusedValue {
    match (value, wide) {
        (Value::U64(bits), PortType::I64) => RefusedValue::Integer(i128::from(*bits as i64)),
        (Value::U64(bits), PortType::F64) => RefusedValue::Bits(*bits),
        (Value::U64(n), _) => RefusedValue::Integer(i128::from(*n)),
        (Value::I64(n), _) => RefusedValue::Integer(i128::from(*n)),
        other => panic!("not an integer carrier: {other:?}"),
    }
}

/// A host write to a declared narrow input, by name and by index: a
/// carrier inside the type's range is written and read, and one past it
/// is refused with `WriteError::OutOfRange`, naming the slot, the type
/// and the value, and leaves the slot as it was. The same on every
/// engine.
#[test]
fn a_write_to_a_narrow_input_takes_its_range_and_refuses_the_rest() {
    for narrow in narrow_types() {
        let src = reader(&narrow, narrow.ty.to_keyword());
        for engine in engines() {
            let Some(mut k) = build(&src, engine, None) else {
                continue;
            };
            for by_index in [false, true] {
                let write = |k: &mut dyn Kernel, v: Value| {
                    if by_index {
                        polydat::kernel::Assigner::bind(k, &[], &[], &["d"])
                            .and_then(|mut bound| bound.set_at(0, v))
                    } else {
                        k.set_input("d", v)
                    }
                };
                for (written, expected) in &narrow.fits {
                    let about = format!("{engine}: `d: {}` written {written:?}", narrow.ty);
                    write(k.as_mut(), written.clone()).unwrap_or_else(|e| panic!("{about}: {e}"));
                    // The slot holds the value under the type's carrier.
                    assert_eq!(
                        k.input_value("d"),
                        Some(carried(written, narrow.wide)),
                        "{about}"
                    );
                    let got = pull(k.as_mut()).unwrap_or_else(|e| panic!("{about}: {e}"));
                    assert!(same(&got, expected), "{about}: read {got:?}");
                }
                let (written, read) = narrow.fits.last().expect("a value that fits");
                let held = &carried(written, narrow.wide);
                for (written, reason) in &narrow.refused {
                    let about = format!("{engine}: `d: {}` written {written:?}", narrow.ty);
                    let err = write(k.as_mut(), written.clone())
                        .expect_err(&format!("{about}: a value out of range was written"));
                    assert_eq!(
                        err,
                        WriteError::OutOfRange {
                            slot: "d".into(),
                            expected: narrow.ty,
                            value: number(written, narrow.wide),
                        },
                        "{about}"
                    );
                    assert_eq!(
                        err.to_string(),
                        format!(
                            "out of range writing to slot 'd', declared {}: {reason}",
                            narrow.ty.to_keyword()
                        ),
                        "{about}"
                    );
                    // The refused write changed nothing.
                    assert_eq!(k.input_value("d").as_ref(), Some(held), "{about}");
                    let got = pull(k.as_mut()).unwrap_or_else(|e| panic!("{about}: {e}"));
                    assert!(same(&got, read), "{about}: read {got:?} after the refusal");
                }
            }
        }
    }
}

/// An `f64` is not a stored form of an `f32` or `f16` input, whose slot
/// holds the narrow bit pattern: a declared input refuses it as a value
/// of another type, on every engine, and `convert::to_port` converts it
/// for a host that holds one.
#[test]
fn a_narrow_float_input_refuses_an_f64() {
    for narrow in narrow_types() {
        if !matches!(narrow.ty, PortType::F32 | PortType::F16) {
            continue;
        }
        let src = reader(&narrow, narrow.ty.to_keyword());
        for engine in engines() {
            let Some(mut k) = build(&src, engine, None) else {
                continue;
            };
            assert_eq!(
                k.set_input("d", Value::F64(1.5)),
                Err(WriteError::TypeMismatch {
                    slot: "d".into(),
                    expected: narrow.ty,
                    got: PortType::F64,
                }),
                "{engine}: `d: {}`",
                narrow.ty
            );
            let converted = to_port(Value::F64(1.5), narrow.ty).expect("the catalog converts it");
            k.set_input("d", converted)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            assert_eq!(pull(k.as_mut()), Ok(Value::F64(1.5)), "{engine}");
        }
    }
}

/// A converter refuses a carrier that does not fit its readers' type:
/// the write into the `dyn` slot is taken, and the pull fails naming
/// the input, the value and the type, on every engine. The input is
/// declared `dyn`, or inferred and opened by `input_variance`. A value
/// that fits is read as a declared input reads it, and the kernel reads
/// on after a refusal.
#[test]
fn a_converter_refuses_a_carrier_that_does_not_fit_its_readers() {
    let openings: [(&str, Option<InputVariance>); 3] = [
        ("dyn", None),
        ("", Some(InputVariance::Warn)),
        ("", Some(InputVariance::Info)),
    ];
    for narrow in narrow_types() {
        for (declared, variance) in openings {
            let declared = if declared.is_empty() {
                narrow.ty.to_keyword()
            } else {
                declared
            };
            let src = reader(&narrow, declared);
            for engine in engines() {
                let Some(mut k) = build(&src, engine, variance) else {
                    continue;
                };
                let (fits, read) = &narrow.fits[0];
                for (written, reason) in &narrow.refused {
                    let about = format!(
                        "{engine}: `d: {declared}` ({variance:?}) read as {}, written {written:?}",
                        narrow.ty
                    );
                    k.set_input("d", written.clone())
                        .unwrap_or_else(|e| panic!("{about}: {e}"));
                    let failure = pull(k.as_mut())
                        .expect_err(&format!("{about}: a value out of range was read"));
                    let expected = format!(
                        "input 'd': out of range converting {} to {}: {reason}",
                        written.type_name(),
                        narrow.ty
                    );
                    assert!(failure.contains(&expected), "{about}: {failure}");
                    // A failed pull leaves the kernel usable.
                    k.set_input("d", fits.clone())
                        .unwrap_or_else(|e| panic!("{about}: {e}"));
                    let got = pull(k.as_mut()).unwrap_or_else(|e| panic!("{about}: {e}"));
                    assert!(same(&got, read), "{about}: read {got:?} after the refusal");
                }
                for (written, expected) in &narrow.fits {
                    let about = format!("{engine}: `d: {declared}` written {written:?}");
                    k.set_input("d", written.clone())
                        .unwrap_or_else(|e| panic!("{about}: {e}"));
                    let got = pull(k.as_mut()).unwrap_or_else(|e| panic!("{about}: {e}"));
                    assert!(same(&got, expected), "{about}: read {got:?}");
                }
            }
        }
    }
}

/// `convert::to_port` refuses a carrier outside its target's range, in
/// the words of the catalog's narrowing adapter from the carrier's
/// type, and returns one inside it under the target's carrier.
#[test]
fn to_port_refuses_a_carrier_out_of_range_in_the_adapter_s_words() {
    for narrow in narrow_types() {
        for (value, _) in &narrow.fits {
            let got = to_port(value.clone(), narrow.ty)
                .unwrap_or_else(|e| panic!("{value:?} to {}: {e}", narrow.ty));
            // The carrier: the same bits, signed for a signed type.
            let carrier = match (value, narrow.wide) {
                (Value::U64(bits), PortType::I64) => Value::I64(*bits as i64),
                _ => value.clone(),
            };
            assert_eq!(got, carrier, "{value:?} to {}", narrow.ty);
        }
        for (value, reason) in &narrow.refused {
            let err = to_port(value.clone(), narrow.ty)
                .expect_err(&format!("{value:?} fits {}", narrow.ty));
            assert_eq!(&err.reason(), reason, "{value:?} to {}", narrow.ty);
            assert_eq!(
                err.refusal,
                ConvertRefusal::OutOfRange(number(value, narrow.wide)),
                "{value:?} to {}",
                narrow.ty
            );
            assert_eq!(
                (err.from, err.to),
                (value.port_type().expect("a value"), narrow.ty),
                "{value:?}"
            );
            // The catalog's adapter from the carrier's own type says the
            // same of an integer; a narrow float's bit pattern has no
            // adapter, the catalog's `u64` to `f32` being a cast.
            let carrier_is_the_value_s = value.port_type() == Some(narrow.wide);
            if carrier_is_the_value_s && narrow.wide != PortType::F64 {
                assert_eq!(
                    &adapter_refusal(value.clone(), narrow.ty),
                    reason,
                    "{value:?} to {}: the adapter's words",
                    narrow.ty
                );
            }
        }
    }
    // The wide types have no narrower range, and a value under another
    // variant goes through the catalog, which checks its own.
    assert_eq!(
        to_port(Value::U64(u64::MAX), PortType::U64),
        Ok(Value::U64(u64::MAX))
    );
    assert_eq!(
        to_port(Value::I64(i64::MIN), PortType::I64),
        Ok(Value::I64(i64::MIN))
    );
    assert!(to_port(Value::I64(-1), PortType::U8).is_err());
    assert!(to_port(Value::I64(256), PortType::U8).is_err());
    assert_eq!(to_port(Value::I64(255), PortType::U8), Ok(Value::U64(255)));
}

/// A binder's copy is a write: a parent's value that fits the child's
/// narrow input is copied, and one that does not is refused with the
/// write's own error, whether the child declared the type or the
/// compiler inferred it, by `bind_under` and by `propagate_inputs`, on
/// every engine pair of one provenance mode.
#[test]
fn a_binder_copy_into_a_narrow_input_is_held_to_its_range() {
    let child_src = "extern limit: u8\nout := __u8_to_u64(limit)\n";
    let child = |engine: Engine, inferred: bool| {
        let options = CompileOptions {
            engine,
            inferred_externs: if inferred {
                vec!["limit".to_string()]
            } else {
                Vec::new()
            },
            ..CompileOptions::default()
        };
        compile_polydat_kernel_with_options(child_src, &options, None)
            .unwrap_or_else(|e| panic!("{engine}: {e}"))
    };
    let parent = |engine: Engine, limit: u64| {
        build(&format!("extern limit: u64 = {limit}\n"), engine, None)
            .unwrap_or_else(|| panic!("{engine} builds"))
    };
    let out_of_range = WriteError::OutOfRange {
        slot: "limit".into(),
        expected: PortType::U8,
        value: RefusedValue::Integer(256),
    };
    for parent_engine in pairing_engines() {
        for child_engine in pairing_engines() {
            for inferred in [false, true] {
                let pair = format!("{parent_engine} → {child_engine}, inferred: {inferred}");
                let fits = parent(parent_engine, 255);
                let mut bound = bind_under(
                    fits.as_ref(),
                    child(child_engine, inferred).into_program(),
                    &[],
                )
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
                assert_eq!(bound.pull("out"), Value::U64(255), "{pair}");

                let past = parent(parent_engine, 256);
                match bind_under(
                    past.as_ref(),
                    child(child_engine, inferred).into_program(),
                    &[],
                ) {
                    Err(KernelError::Write(e)) => assert_eq!(e, out_of_range, "{pair}"),
                    Err(e) => panic!("{pair}: {e}"),
                    Ok(_) => panic!("{pair}: 256 was copied into a u8 input"),
                }

                let mut own = child(child_engine, inferred);
                propagate_inputs(fits.as_ref(), own.as_mut())
                    .unwrap_or_else(|e| panic!("{pair}: {e}"));
                assert_eq!(own.pull("out"), Value::U64(255), "{pair}");
                assert_eq!(
                    propagate_inputs(past.as_ref(), own.as_mut()),
                    Err(out_of_range.clone()),
                    "{pair}"
                );
                assert_eq!(
                    own.pull("out"),
                    Value::U64(255),
                    "{pair}: after the refusal"
                );
            }
        }
    }
}

/// A binder's copy into an inferred input converts a parent's value of
/// another type by the catalog, as `convert::to_port` does, and a number
/// the conversion refuses for its range is `WriteError::OutOfRange`,
/// holding the value as the parent holds it: an `i64` past a `u8`, and
/// an `f64` an `f32` rounds to an infinity. One that fits is copied. By
/// `bind_under` and by `propagate_inputs`, on every engine pair.
#[test]
fn a_binder_conversion_into_an_inferred_input_is_held_to_its_range() {
    let cases = [
        (
            "u8",
            "__u8_to_u64(d)",
            "extern d: i64 = ",
            ("255", Value::U64(255)),
            ("300", RefusedValue::Integer(300)),
        ),
        (
            "f32",
            "__f32_to_f64(d)",
            "extern d: f64 = ",
            ("1.5", Value::F64(1.5)),
            ("1e300", RefusedValue::Float(1e300)),
        ),
    ];
    for (ty, read, parent_decl, (fits, read_back), (past, refused)) in cases {
        let declared = PortType::from_keyword(ty).expect("a type");
        let child_src = format!("extern d: {ty}\nout := {read}\n");
        let child = |engine: Engine| {
            let options = CompileOptions {
                engine,
                inferred_externs: vec!["d".to_string()],
                ..CompileOptions::default()
            };
            compile_polydat_kernel_with_options(&child_src, &options, None)
                .unwrap_or_else(|e| panic!("{engine}: {e}"))
        };
        let parent = |engine: Engine, value: &str| {
            build(&format!("{parent_decl}{value}\n"), engine, None)
                .unwrap_or_else(|| panic!("{engine} builds"))
        };
        let out_of_range = WriteError::OutOfRange {
            slot: "d".into(),
            expected: declared,
            value: refused.clone(),
        };
        for parent_engine in pairing_engines() {
            for child_engine in pairing_engines() {
                let pair = format!("{parent_engine} → {child_engine}, `d: {ty}`");
                let in_range = parent(parent_engine, fits);
                let mut bound =
                    bind_under(in_range.as_ref(), child(child_engine).into_program(), &[])
                        .unwrap_or_else(|e| panic!("{pair}: {e}"));
                assert_eq!(bound.pull("out"), read_back, "{pair}");

                let past_range = parent(parent_engine, past);
                match bind_under(past_range.as_ref(), child(child_engine).into_program(), &[]) {
                    Err(KernelError::Write(e)) => assert_eq!(e, out_of_range, "{pair}"),
                    Err(e) => panic!("{pair}: {e}"),
                    Ok(_) => panic!("{pair}: {past} was copied into a {ty} input"),
                }
                let mut own = child(child_engine);
                propagate_inputs(in_range.as_ref(), own.as_mut())
                    .unwrap_or_else(|e| panic!("{pair}: {e}"));
                assert_eq!(
                    propagate_inputs(past_range.as_ref(), own.as_mut()),
                    Err(out_of_range.clone()),
                    "{pair}"
                );
                assert_eq!(own.pull("out"), read_back, "{pair}: after the refusal");
            }
        }
    }
}

/// A converter refuses a number its readers' type cannot hold in the
/// form it was written, as `convert::to_port` does: an `f64` an `f32`
/// rounds to an infinity, an `i64` past a `u8`, and text spelling
/// either, each in the range refusal's words, on every engine.
#[test]
fn a_converter_refuses_a_number_out_of_range_in_the_form_written() {
    let cases = [
        (
            PortType::F32,
            "__f32_to_f64(d)",
            vec![
                (Value::F64(1e300), RefusedValue::Float(1e300)),
                (
                    Value::Str("-1e39".into()),
                    RefusedValue::Text("-1e39".into()),
                ),
            ],
        ),
        (
            PortType::U8,
            "__u8_to_u64(d)",
            vec![
                (Value::I64(300), RefusedValue::Integer(300)),
                (Value::I64(-1), RefusedValue::Integer(-1)),
                (Value::Str("256".into()), RefusedValue::Text("256".into())),
            ],
        ),
    ];
    for (ty, read, written) in cases {
        let src = format!("input cycle: u64\nextern d: dyn\nout := {read}\n");
        for engine in engines() {
            let Some(mut k) = build(&src, engine, None) else {
                continue;
            };
            for (value, given) in &written {
                let about = format!("{engine}: `d` read as {ty}, written {value:?}");
                let want = to_port(value.clone(), ty).expect_err("out of range");
                assert_eq!(
                    want.refusal,
                    ConvertRefusal::OutOfRange(given.clone()),
                    "{about}"
                );
                k.set_input("d", value.clone())
                    .unwrap_or_else(|e| panic!("{about}: {e}"));
                let failure = pull(k.as_mut()).expect_err(&about);
                let expected = format!(
                    "input 'd': out of range converting {} to {ty}: {}",
                    value.type_name(),
                    given.reason(ty)
                );
                assert!(failure.contains(&expected), "{about}: {failure}");
                assert_eq!(want.to_string(), expected["input 'd': ".len()..], "{about}");
            }
        }
    }
}

/// The engines of a parent and child pair: each engine once, and the
/// interpreter with cones forced.
fn pairing_engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::PushPull),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::Raw));
        all.push(Engine::Native(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

/// A cell a binder attaches carries the parent's values to the child at
/// each of the parent's writes, with nothing to refuse one then, so the
/// bind decides by type: a narrow input takes the cell of a parent's
/// output or `shared` binding only when every value of that type fits
/// it, and a wider one is refused naming both types, on every engine
/// pair.
#[test]
fn a_cell_of_a_wider_type_is_not_bound_to_a_narrow_input() {
    let bind = |parent: &dyn Kernel, child_src: &str, engine: Engine| {
        let child = build(child_src, engine, None).unwrap_or_else(|| panic!("{engine} builds"));
        bind_under(parent, child.into_program(), &[])
    };
    for parent_engine in pairing_engines() {
        for child_engine in pairing_engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            let narrow_child = "input cycle: u64\nextern total: u8\nout := __u8_to_u64(total)\n";
            let refused = |outcome: Result<Box<dyn Kernel>, KernelError>, what: &str| match outcome
            {
                Err(KernelError::Cell(e)) => assert_eq!(
                    e,
                    polydat::kernel::SharedCellError::CellType {
                        name: "total".into(),
                        declared: PortType::U8,
                        cell: PortType::U64,
                    },
                    "{pair}: {what}"
                ),
                Err(e) => panic!("{pair}: {what}: {e}"),
                Ok(_) => panic!("{pair}: {what}: a u64 cell was bound to a u8 input"),
            };

            // A computed output of a wider type.
            let mut wide = build(
                "input cycle: u64\ntotal := u64_add(cycle, 250)\n",
                parent_engine,
                None,
            )
            .expect("builds");
            refused(
                bind(wide.as_ref(), narrow_child, child_engine),
                "a computed output",
            );
            // The same output read as what it is binds, and is live.
            let mut reads_wide = bind(
                wide.as_ref(),
                "input cycle: u64\nextern total: u64\nout := total\n",
                child_engine,
            )
            .unwrap_or_else(|e| panic!("{pair}: {e}"));
            wide.set_inputs(&[6]);
            assert_eq!(wide.pull("total"), Value::U64(256), "{pair}");
            reads_wide.set_inputs(&[0]);
            assert_eq!(reads_wide.pull("out"), Value::U64(256), "{pair}");

            // A `shared` binding of a wider type.
            let shared = build("input cycle: u64\nshared total := 0\n", parent_engine, None)
                .expect("builds");
            refused(
                bind(shared.as_ref(), narrow_child, child_engine),
                "a shared binding",
            );

            // An output of the narrow type itself binds, to an input of
            // that type and to a wider one, and each reads what the
            // parent computes.
            let mut narrow = build(
                "input cycle: u64\ntotal := __u64_to_u8(cycle)\n",
                parent_engine,
                None,
            )
            .expect("builds");
            let mut same_type = bind(narrow.as_ref(), narrow_child, child_engine)
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            let mut wider = bind(
                narrow.as_ref(),
                "input cycle: u64\nextern total: u16\nout := __u16_to_u64(total)\n",
                child_engine,
            )
            .unwrap_or_else(|e| panic!("{pair}: {e}"));
            narrow.set_inputs(&[255]);
            assert_eq!(narrow.pull("total"), Value::U64(255), "{pair}");
            for child in [&mut same_type, &mut wider] {
                child.set_inputs(&[0]);
                assert_eq!(child.pull("out"), Value::U64(255), "{pair}");
            }
        }
    }
}

/// An input's default enters its slot as a write does: one outside the
/// declared narrow type's range, or of another type, stops the build on
/// every engine, and one that fits builds and is read.
#[test]
fn an_input_default_is_held_to_the_declared_type_at_the_build() {
    use polydat::compile::assembly::{PolydatAssembler, WireRef};
    use polydat::kernel::InputKind;
    let program = |default: Value| {
        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_input("d", default, PortType::U8, InputKind::ExternalWrite);
        asm.add_node(
            "widen",
            boundary_adapter(PortType::U8, PortType::U64).expect("a widening"),
            vec![WireRef::input("d")],
        );
        asm.add_output("out", WireRef::node("widen"));
        asm
    };
    for engine in engines() {
        let mut k = match program(Value::U64(255)).compile_with(engine) {
            Ok(k) => k,
            Err(KernelError::Refused { .. }) => continue,
            Err(e) => panic!("{engine}: {e}"),
        };
        assert_eq!(k.pull("out"), Value::U64(255), "{engine}");
        for (default, expected) in [
            (
                Value::U64(256),
                "out of range writing to slot 'd', declared u8: value 256 exceeds u8::MAX (255)",
            ),
            (Value::F64(1.0), "type mismatch writing to slot 'd'"),
        ] {
            match program(default.clone()).compile_with(engine) {
                Err(e) => assert!(
                    e.to_string().contains(expected),
                    "{engine}: default {default:?}: {e}"
                ),
                Ok(_) => panic!("{engine}: a `u8` input built with the default {default:?}"),
            }
        }
    }
}

/// A coordinate is a `u64`: `set_inputs` positions it with one, and it
/// holds no value of another type. Declared `u64` or left untyped it
/// builds; declared anything else it is refused at the build, on every
/// engine and under every `input_variance` setting, naming it and the
/// type. The same name as an extern of that type builds.
#[test]
fn a_coordinate_is_declared_u64_or_not_at_all() {
    // Each type with a reader of it, so the declaration is what the
    // program would have used.
    let typed: [(&str, &str); 14] = [
        ("u8", "__u8_to_u64(d)"),
        ("u16", "__u16_to_u64(d)"),
        ("u32", "__u32_to_u64(d)"),
        ("i8", "__i8_to_i64(d)"),
        ("i16", "__i16_to_i64(d)"),
        ("i32", "__i32_to_i64(d)"),
        ("i64", "__i64_to_string(d)"),
        ("f16", "__f16_to_f64(d)"),
        ("f32", "__f32_to_f64(d)"),
        ("f64", "__f64_to_string(d)"),
        ("bool", "__bool_to_u64(d)"),
        ("str", "str_concat(d, d)"),
        ("u128", "__u128_to_string(d)"),
        ("dyn", "__f64_to_string(d)"),
    ];
    for engine in engines() {
        for variance in [
            InputVariance::Fixed,
            InputVariance::Error,
            InputVariance::Warn,
            InputVariance::Info,
        ] {
            let options = CompileOptions {
                engine,
                input_variance: variance,
                ..CompileOptions::default()
            };
            let compile = |src: &str| compile_polydat_kernel_with_options(src, &options, None);
            let about = format!("{engine} {variance:?}");
            // An engine without this provenance mode refuses everything.
            let mut k = match compile("input cycle: u64\ninput d: u64\nout := u64_add(d, 1)\n") {
                Ok(k) => k,
                Err(KernelError::Refused { .. }) => continue,
                Err(e) => panic!("{about}: {e}"),
            };
            k.set_inputs(&[1, 256]);
            assert_eq!(k.pull("out"), Value::U64(257), "{about}");
            let mut k = compile("input cycle: u64\ninput d\nout := u64_add(d, 1)\n")
                .unwrap_or_else(|e| panic!("{about}: {e}"));
            k.set_inputs(&[1, u64::MAX - 1]);
            assert_eq!(k.pull("out"), Value::U64(u64::MAX), "{about}");

            for (ty, read) in typed {
                let src = format!("input cycle: u64\ninput d: {ty}\nout := {read}\n");
                match compile(&src) {
                    Err(e) => {
                        let text = e.to_string();
                        assert!(
                            text.contains("a coordinate is a u64 or a register word")
                                && text.contains(&format!("\n  d (declared `{ty}`)\n")),
                            "{about}: `input d: {ty}`: {text}"
                        );
                    }
                    Ok(_) => panic!("{about}: `input d: {ty}` built"),
                }
            }
            // Two of them are named together, with the others left out.
            let text = compile("input cycle: u64\ninput a: u8\ninput b: f64\nout := cycle\n")
                .err()
                .unwrap_or_else(|| panic!("{about}: two typed coordinates built"))
                .to_string();
            assert!(
                text.contains("\n  a (declared `u8`)\n  b (declared `f64`)\n")
                    && !text.contains("cycle (declared"),
                "{about}: {text}"
            );
        }
    }
}

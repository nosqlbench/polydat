// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! What an input's converter hands its readers, on every engine
//! (input_variance.md §5 and §6).
//!
//! A converter's output is typed as its readers' port, and a port of a
//! type holds one `Value` variant, the type's carrier (type_system.md
//! §2). A host may write a `dyn` input a value that is one of the
//! reader type's stored forms without being its carrier: `u64` storage
//! for a signed type, a register word under another lane view, an
//! `f64` for an `f32`. The converter returns the carrier for each, so
//! the interpreter, which carries any `Value` on a wire, and the
//! compiled engines, which write an output by its type, read the same
//! value. `convert::to_port` is the function the converter applies and
//! returns the same carrier to a host.
//!
//! A coordinate is a `u64` or a register word and cannot be declared `dyn`,
//! or any other type (`tests/narrow_inputs.rs`, `tests/register_coordinates.rs`).
//!
//! Every value written here is in range of the reader's type. A carrier
//! outside a narrower reader's range is refused by the converter, as by
//! every other way into a narrow slot; `tests/narrow_inputs.rs` checks
//! each of them.

use polydat::ast::{Bits128, PortType, RegLanes, Value};
use polydat::convert::to_port;
use polydat::dsl::compile::{CompileOptions, InputVariance, compile_polydat_kernel_with_options};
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

/// `src` on `engine`, with `d` named to the compiler as an extern whose
/// type was inferred, which `variance` then opens or leaves.
fn build(
    src: &str,
    engine: Engine,
    variance: InputVariance,
) -> Result<Box<dyn Kernel>, KernelError> {
    let options = CompileOptions {
        engine,
        input_variance: variance,
        inferred_externs: vec!["d".to_string()],
        ..CompileOptions::default()
    };
    compile_polydat_kernel_with_options(src, &options, None)
}

/// One program, how `d` is opened, and what `out` reads for each value
/// written to `d`.
struct Case {
    src: &'static str,
    variance: InputVariance,
    writes: Vec<(Value, Value)>,
}

fn cases() -> Vec<Case> {
    let word = Bits128([0x0807_0605_0403_0201, 0x100f_0e0d_0c0b_0a09]);
    let signed = |variance| Case {
        src: "input cycle: u64\nextern d: i32\nout := __i32_to_i64(d)\n",
        variance,
        writes: vec![
            (Value::U64(0), Value::I64(0)),
            (Value::U64(2_147_483_647), Value::I64(2_147_483_647)),
            (Value::I64(-2_147_483_648), Value::I64(-2_147_483_648)),
            // The `u64` storage of a negative number: the same bits.
            (Value::U64(u64::MAX), Value::I64(-1)),
        ],
    };
    vec![
        // A declared `dyn` extern read as a signed integer.
        Case {
            src: "input cycle: u64\nextern d: dyn\nout := __i16_to_i64(d)\n",
            variance: InputVariance::Fixed,
            writes: vec![
                (Value::U64(0), Value::I64(0)),
                (Value::U64(32_767), Value::I64(32_767)),
                (Value::I64(-32_768), Value::I64(-32_768)),
                (Value::U64(u64::MAX - 1), Value::I64(-2)),
                (Value::Str("-7".into()), Value::I64(-7)),
            ],
        },
        Case {
            src: "input cycle: u64\nextern d: dyn\nout := __i16_to_u64(d)\n",
            variance: InputVariance::Fixed,
            writes: vec![
                (Value::U64(0), Value::U64(0)),
                (Value::U64(9), Value::U64(9)),
            ],
        },
        // An extern whose inferred type is signed, opened by the host.
        signed(InputVariance::Warn),
        signed(InputVariance::Info),
        // A register word under another view than the reader's.
        Case {
            src: "input cycle: u64\nextern d: dyn\nout := __reg_view_i32x4(d)\n",
            variance: InputVariance::Fixed,
            writes: vec![
                (
                    Value::Reg128(word, RegLanes::I8x16),
                    Value::Reg128(word, RegLanes::I32x4),
                ),
                (
                    Value::Reg128(word, RegLanes::Raw),
                    Value::Reg128(word, RegLanes::I32x4),
                ),
            ],
        },
        // An `f64` for an `f32` reader is converted by the catalog, as
        // it is over a wire; the `f32` bit pattern passes as it is.
        Case {
            src: "input cycle: u64\nextern d: dyn\nout := __f32_to_f64(d)\n",
            variance: InputVariance::Fixed,
            writes: vec![
                (Value::F64(1.5), Value::F64(1.5)),
                (Value::F64(0.1), Value::F64(f64::from(0.1f32))),
                (Value::U64(u64::from(2.5f32.to_bits())), Value::F64(2.5)),
            ],
        },
    ]
}

/// Each engine reads through a converter what the interpreter's node
/// bodies read, by name and by index, and reads `None` again once the
/// input is cleared, except pure native, which refuses that read.
#[test]
fn a_converter_hands_its_readers_their_carrier_on_every_engine() {
    for case in cases() {
        let mut want = build(case.src, REFERENCE, case.variance).expect("the reference builds");
        for engine in engines() {
            let mut got = match build(case.src, engine, case.variance) {
                Ok(k) => k,
                Err(KernelError::Refused { .. }) => continue,
                Err(e) => panic!("{engine}: {e}\n{}", case.src),
            };
            for (written, expected) in &case.writes {
                let about = format!("{engine}: `d` written {written:?}\n{}", case.src);
                for k in [&mut want, &mut got] {
                    k.set_input("d", written.clone())
                        .unwrap_or_else(|e| panic!("{about}: {e}"));
                }
                assert_eq!(&want.pull("out"), expected, "the reference, {about}");
                assert_eq!(&got.pull("out"), expected, "{about}");
                let by_position = polydat::kernel::Accessor::bind(got.as_mut(), &["out"])
                    .expect("`out` is an output")
                    .read_at(0);
                assert_eq!(&by_position, expected, "by index, {about}");
            }
            if !matches!(engine, Engine::PureNative(_)) {
                got.set_input("d", Value::None).unwrap();
                assert_eq!(
                    got.pull("out"),
                    Value::None,
                    "{engine}: cleared\n{}",
                    case.src
                );
            }
        }
    }
}

/// `convert::to_port` returns the target's carrier: the value as it is
/// where it is the carrier already, the same bits under the carrier's
/// tag where it is stored under another, and the catalog's conversion
/// otherwise.
#[test]
fn to_port_returns_the_target_s_carrier() {
    let word = Bits128([3, 4]);
    let cases = [
        // The carrier already.
        (Value::U64(200), PortType::U8, Value::U64(200)),
        (Value::I64(-3), PortType::I16, Value::I64(-3)),
        (Value::F64(0.25), PortType::F64, Value::F64(0.25)),
        (
            Value::U64(u64::from(1.5f32.to_bits())),
            PortType::F32,
            Value::U64(u64::from(1.5f32.to_bits())),
        ),
        // The same bits under the carrier's tag.
        (Value::U64(5), PortType::I16, Value::I64(5)),
        (Value::U64(u64::MAX), PortType::I64, Value::I64(-1)),
        (
            Value::Reg128(word, RegLanes::F32x4),
            PortType::Reg128,
            Value::Reg128(word, RegLanes::Raw),
        ),
        (
            Value::Reg128(word, RegLanes::Raw),
            PortType::RegI64x2,
            Value::Reg128(word, RegLanes::I64x2),
        ),
        // The catalog.
        (
            Value::F64(1.5),
            PortType::F32,
            Value::U64(u64::from(1.5f32.to_bits())),
        ),
        (Value::Str("12".into()), PortType::U8, Value::U64(12)),
        (Value::I64(7), PortType::U64, Value::U64(7)),
        // No value, and a `dyn` target.
        (Value::None, PortType::I32, Value::None),
        (
            Value::Str("x".into()),
            PortType::Dyn,
            Value::Str("x".into()),
        ),
    ];
    for (value, to, expected) in cases {
        let got = to_port(value.clone(), to).unwrap_or_else(|e| panic!("{value:?} to {to}: {e}"));
        assert_eq!(got, expected, "{value:?} to {to}");
    }
    assert!(to_port(Value::I64(-1), PortType::U8).is_err());
    assert!(to_port(Value::Str("x".into()), PortType::I16).is_err());
}

/// A coordinate declared `dyn` is refused when the program is built,
/// on every engine, naming it; the same name as an extern builds.
#[test]
fn a_dyn_coordinate_is_refused_at_the_build() {
    let coordinate = "input cycle: u64\ninput d: dyn\nout := __f64_to_string(d)\n";
    let an_extern = "input cycle: u64\nextern d: dyn\nout := __f64_to_string(d)\n";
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
            // An engine without this provenance mode refuses both.
            let mut k = match compile_polydat_kernel_with_options(an_extern, &options, None) {
                Ok(k) => k,
                Err(KernelError::Refused { .. }) => continue,
                Err(e) => panic!("{engine} {variance:?}: {e}"),
            };
            k.set_input("d", Value::U64(3)).unwrap();
            // A float's text has `.0` on a whole number (type_system.md
            // §3.5).
            assert_eq!(
                k.pull("out"),
                Value::Str("3.0".into()),
                "{engine} {variance:?}"
            );
            match compile_polydat_kernel_with_options(coordinate, &options, None) {
                Err(e) => {
                    let text = e.to_string();
                    assert!(
                        text.contains("a coordinate is a u64 or a register word")
                            && text.contains("\n  d (declared `dyn`)\n"),
                        "{engine} {variance:?}: {text}"
                    );
                }
                Ok(_) => panic!("{engine} {variance:?}: a `dyn` coordinate built"),
            }
        }
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A coordinate declared with a register type (`input packet:
//! reg_i32x4`) is a coordinate of its own kind: one 128-bit word, two
//! limbs with the low limb first, under the lane view it was declared
//! with (input_variance.md §3, engines.md §3.5). It is one coordinate
//! among `input_names` and two values of the flat form `set_inputs`
//! takes, and it is put through a reference of its own type
//! (`Kernel::register_coordinate`, `Kernel::put_register`).
//!
//! Every engine, in every provenance mode, holds the same values after
//! each form of write, and a put of one kind of coordinate leaves the
//! readers of the other untouched. The side channels (`emit_row`,
//! which pushes one row per run onto a thread-local buffer) name the
//! steps that ran.

use polydat::ast::{Bits128, PortType, RegLanes, Value};
use polydat::dsl::compile::compile_polydat_with;
use polydat::kernel::{Assigner, WriteError};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// Every engine in every provenance mode it builds (engines.md §4).
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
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
    }
    for mode in [
        Provenance::Raw,
        Provenance::Pull,
        Provenance::PushPull,
        Provenance::Auto,
    ] {
        all.push(Engine::Native(mode));
    }
    if cfg!(feature = "jit") {
        for mode in [Provenance::Raw, Provenance::PushPull, Provenance::Auto] {
            all.push(Engine::PureNative(mode));
        }
    }
    all
}

/// The three declarations in one order, and what reads them. `lo` and
/// `hi` read the word through the `i64x2` view the assembler places
/// in front of `reg_lane_i64`, `l16` reads a computed word through the
/// `i16x8` view, and `mixed` reads the register coordinate and a `u64`
/// coordinate together.
fn source(order: [&str; 3]) -> String {
    let declarations: String = order
        .iter()
        .map(|name| match *name {
            "packet" => "input packet: reg_i32x4\n".to_string(),
            other => format!("input {other}: u64\n"),
        })
        .collect();
    format!(
        "{declarations}extern e: u64 = 7\n\
         za := hash(a)\n\
         zb := b + e\n\
         doubled := reg_add_i32(packet, packet)\n\
         lo := reg_lane_i64(packet, 0)\n\
         hi := reg_lane_i64(packet, 1)\n\
         l16 := reg_lane_i16(doubled, 3)\n\
         mixed := reg_mul_i32(packet, reg_splat_i32(b))\n\
         mlo := reg_lane_i64(mixed, 0)\n\
         sa := emit_row(\"map\", \"za\", za)\n\
         sb := emit_row(\"map\", \"zb\", zb)\n\
         sp := emit_row(\"map\", \"lo\", lo)\n\
         sm := emit_row(\"map\", \"mlo\", mlo)\n"
    )
}

/// Every order of one register coordinate among two `u64` ones.
const ORDERS: [[&str; 3]; 3] = [
    ["packet", "a", "b"],
    ["a", "packet", "b"],
    ["a", "b", "packet"],
];

const OUTPUTS: [&str; 8] = ["za", "zb", "doubled", "lo", "hi", "l16", "mixed", "mlo"];

fn build(source: &str, engine: Engine) -> Box<dyn Kernel> {
    let _ = polydat::library::emit::take_rows();
    compile_polydat_with(source, engine).unwrap_or_else(|e| panic!("{engine} builds: {e}"))
}

/// The coordinates' flat form for `order`: one value for a `u64`
/// coordinate, the word's low limb then its high for the register.
fn flat(order: [&str; 3], a: u64, b: u64, packet: Bits128) -> Vec<u64> {
    let mut coords = Vec::new();
    for name in order {
        match name {
            "a" => coords.push(a),
            "b" => coords.push(b),
            _ => coords.extend(packet.0),
        }
    }
    coords
}

/// What the program's register outputs must hold, computed here from
/// the lanes, with the extern at its default.
fn expected_registers(b: u64, packet: Bits128) -> [(&'static str, Value); 5] {
    let lanes = packet.lanes_i32();
    let doubled = Bits128::from_lanes_i32(lanes.map(|l| l.wrapping_add(l)));
    let mixed = Bits128::from_lanes_i32(lanes.map(|l| l.wrapping_mul(b as i32)));
    [
        ("doubled", Value::Reg128(doubled, RegLanes::I32x4)),
        ("mixed", Value::Reg128(mixed, RegLanes::I32x4)),
        ("lo", Value::I64(packet.lanes_i64()[0])),
        ("hi", Value::I64(packet.lanes_i64()[1])),
        ("mlo", Value::I64(mixed.lanes_i64()[0])),
    ]
}

/// Every output, pulled.
fn outputs(k: &mut dyn Kernel) -> Vec<Value> {
    let values = OUTPUTS.map(|name| k.pull(name)).to_vec();
    let _ = polydat::library::emit::take_rows();
    values
}

/// What the interpreter with no cones holds for every output after
/// `set_inputs` of the flat form: the values every engine must hold
/// after any form of the same writes.
fn reference(order: [&str; 3], a: u64, b: u64, packet: Bits128) -> Vec<Value> {
    let mut k = build(&source(order), Engine::Interpreter(JitMode::Off));
    k.set_inputs(&flat(order, a, b, packet));
    let values = outputs(k.as_mut());
    for (name, want) in expected_registers(b, packet) {
        let at = OUTPUTS.iter().position(|n| *n == name).unwrap();
        assert_eq!(values[at], want, "the reference's {name}");
    }
    values
}

/// Pull the four side channels and name the ones that ran, by the
/// column each emitted.
fn ran(k: &mut dyn Kernel) -> Vec<String> {
    for name in ["sa", "sb", "sp", "sm"] {
        k.pull(name);
    }
    let mut columns: Vec<String> = polydat::library::emit::take_rows()
        .iter()
        .map(|row| {
            let text = format!("{row:?}");
            ["za", "zb", "mlo", "lo"]
                .into_iter()
                .find(|c| text.contains(&format!("{c}=")))
                .unwrap_or_else(|| panic!("a row of one of the four columns: {text}"))
                .to_string()
        })
        .collect();
    columns.sort();
    columns
}

const WORD_1: Bits128 = Bits128([0x0000_0002_0000_0001, 0xffff_fffc_0000_0003]);
const WORD_2: Bits128 = Bits128([0x8000_0000_7fff_ffff, 0x0123_4567_89ab_cdef]);

/// A register coordinate is one coordinate and two values of the flat
/// form, and it reports its declared type, its word and its zero
/// default as a `Reg128` under its lane view, on every engine.
#[test]
fn a_register_coordinate_is_one_coordinate_of_two_slots() {
    for order in ORDERS {
        let index = order.iter().position(|n| *n == "packet").unwrap();
        for engine in engines() {
            let about = format!("{engine} {order:?}");
            let mut k = build(&source(order), engine);
            assert_eq!(k.coord_count(), 3, "{about}");
            assert_eq!(k.coord_slots(), 4, "{about}");
            assert_eq!(k.input_names()[..3], order.map(String::from), "{about}");
            assert_eq!(
                k.input_port_type("packet"),
                Some(PortType::RegI32x4),
                "{about}"
            );
            assert_eq!(k.input_port_type("a"), Some(PortType::U64), "{about}");
            let zero = Value::Reg128(Bits128([0, 0]), RegLanes::I32x4);
            assert_eq!(
                k.input_default_at(index),
                Some(zero.clone()),
                "{about}: the default"
            );
            assert_eq!(
                k.input_value_at(index),
                Some(zero.clone()),
                "{about}: before any write"
            );
            // Unwritten, the word reads as zero and no reader fails.
            assert_eq!(k.pull("doubled"), zero, "{about}: unwritten");
            assert_eq!(k.pull("lo"), Value::I64(0), "{about}: unwritten");

            let r = k.register_coordinate("packet").expect("a register");
            assert_eq!(
                (r.index(), r.lanes(), r.port_type()),
                (index, RegLanes::I32x4, PortType::RegI32x4),
                "{about}"
            );
            // Its slot is its index plus nothing: it is the first
            // register. A `u64` coordinate after it is one slot later
            // than its index.
            assert_eq!(r.slot(), index, "{about}");
            for name in ["a", "b"] {
                let c = k.coordinate(name).expect("a u64 coordinate");
                let at = order.iter().position(|n| *n == name).unwrap();
                assert_eq!(c.index(), at, "{about}: {name}");
                assert_eq!(c.slot(), at + usize::from(at > index), "{about}: {name}");
            }

            k.set_inputs(&flat(order, 5, 6, WORD_1));
            let word = Value::Reg128(WORD_1, RegLanes::I32x4);
            assert_eq!(k.input_value_at(index), Some(word.clone()), "{about}");
            assert_eq!(k.input_value("packet"), Some(word.clone()), "{about}");
            k.pull("lo");
            assert_eq!(k.input_value_at(index), Some(word), "{about}: after a read");
            assert_eq!(k.input_value("a"), Some(Value::U64(5)), "{about}");
            assert_eq!(k.input_value("b"), Some(Value::U64(6)), "{about}");
            let _ = polydat::library::emit::take_rows();
        }
    }
}

/// The same writes made as the flat form, as typed puts, through an
/// `Assigner` and as a list of assignments give the same values, which
/// are the interpreter's and the ones computed from the lanes.
#[test]
fn every_form_of_write_gives_the_same_values_on_every_engine() {
    for order in ORDERS {
        let first = reference(order, 5, 6, WORD_1);
        let second = reference(order, 9, 3, WORD_2);
        let third = reference(order, 9, 6, WORD_1);
        for engine in engines() {
            let about = format!("{engine} {order:?}");
            let text = source(order);

            // The flat form.
            let mut k = build(&text, engine);
            k.set_inputs(&flat(order, 5, 6, WORD_1));
            assert_eq!(outputs(k.as_mut()), first, "{about}: set_inputs");
            k.set_inputs(&flat(order, 9, 3, WORD_2));
            assert_eq!(outputs(k.as_mut()), second, "{about}: set_inputs again");
            // Through `eval`, which runs every step.
            k.set_inputs(&flat(order, 5, 6, WORD_1));
            k.eval();
            assert_eq!(outputs(k.as_mut()), first, "{about}: set_inputs and eval");

            // The puts one at a time, on a kernel nothing else has written.
            let mut k = build(&text, engine);
            let mut d =
                Assigner::bind(k.as_mut(), &["a", "b"], &["packet"], &[]).expect("its inputs");
            d.put_at(0, 5);
            d.put_register_at(0, WORD_1);
            d.put_at(1, 6);
            assert_eq!(
                outputs(d.kernel()),
                first,
                "{about}: put_at and put_register_at"
            );
            d.put_register_at(0, WORD_2);
            d.put_at(1, 3);
            d.put_at(0, 9);
            assert_eq!(outputs(d.kernel()), second, "{about}: puts again");
            // The later of two puts to the register is the word it holds.
            d.put_register_at(0, WORD_2);
            d.put_register_at(0, WORD_1);
            d.put_at(1, 6);
            assert_eq!(outputs(d.kernel()), third, "{about}: put twice");
            assert_eq!(
                d.kernel().input_value("packet"),
                Some(Value::Reg128(WORD_1, RegLanes::I32x4)),
                "{about}"
            );
            // A typed put joining a pending flat put, and the reverse.
            d.kernel().set_inputs(&flat(order, 5, 6, WORD_2));
            d.put_register_at(0, WORD_1);
            assert_eq!(outputs(d.kernel()), first, "{about}: flat, then the word");
            d.put_register_at(0, WORD_1);
            d.kernel().set_inputs(&flat(order, 9, 3, WORD_2));
            assert_eq!(outputs(d.kernel()), second, "{about}: the word, then flat");

            // Through an assigner.
            let mut k = build(&text, engine);
            let mut drive =
                Assigner::bind(k.as_mut(), &["b", "a"], &["packet"], &["e"]).expect("its inputs");
            assert_eq!(drive.registers().len(), 1, "{about}");
            drive.put(&[6, 5]);
            drive.put_registers(&[WORD_1]);
            assert_eq!(outputs(drive.kernel()), first, "{about}: an assigner");
            drive.put_registers(&[WORD_2]);
            drive.put(&[3, 9]);
            assert_eq!(
                outputs(drive.kernel()),
                second,
                "{about}: an assigner again"
            );
            drive.put_register_at(0, WORD_1);
            drive.put_at(0, 6);
            assert_eq!(outputs(drive.kernel()), third, "{about}: one at a time");
        }
    }
}

/// A put of the register coordinate alone runs the steps that read it
/// and no step that reads only a `u64` coordinate, and the reverse. A
/// put is a change whatever the word.
#[test]
fn a_put_of_one_kind_leaves_the_other_kind_s_readers_untouched() {
    for order in ORDERS {
        for engine in engines() {
            let about = format!("{engine} {order:?}");
            let mut k = build(&source(order), engine);
            let mut d =
                Assigner::bind(k.as_mut(), &["a", "b"], &["packet"], &[]).expect("its inputs");
            d.kernel().set_inputs(&flat(order, 5, 6, WORD_1));
            assert_eq!(
                ran(d.kernel()),
                ["lo", "mlo", "za", "zb"],
                "{about}: all put"
            );
            assert_eq!(ran(d.kernel()), [] as [&str; 0], "{about}: nothing put");

            d.put_register_at(0, WORD_2);
            assert_eq!(
                ran(d.kernel()),
                ["lo", "mlo"],
                "{about}: the register alone"
            );
            // With the word it holds: a put is a change.
            d.put_register_at(0, WORD_2);
            assert_eq!(
                ran(d.kernel()),
                ["lo", "mlo"],
                "{about}: the same word again"
            );

            d.put_at(0, 9);
            assert_eq!(ran(d.kernel()), ["za"], "{about}: a alone");
            d.put_at(1, 3);
            assert_eq!(ran(d.kernel()), ["mlo", "zb"], "{about}: b alone");
            d.put_at(1, 3);
            assert_eq!(ran(d.kernel()), ["mlo", "zb"], "{about}: b again");
            assert_eq!(
                outputs(d.kernel()),
                reference(order, 9, 3, WORD_2),
                "{about}"
            );

            // An extern write puts no coordinate.
            d.kernel()
                .set_input("e", Value::U64(8))
                .expect("e takes a u64");
            assert_eq!(ran(d.kernel()), ["zb"], "{about}: the extern written");
            d.kernel()
                .set_input("e", Value::U64(7))
                .expect("e takes a u64");
            assert_eq!(ran(d.kernel()), ["zb"], "{about}: the extern back");
            let _ = polydat::library::emit::take_rows();
        }
    }
}

/// An assigner's two plans are apart: its put of the `u64`
/// coordinates marks none of the register's own readers, and its put
/// of the register coordinates marks none of theirs.
#[test]
fn an_assigner_puts_each_kind_under_its_own_plan() {
    for order in ORDERS {
        for engine in engines() {
            let about = format!("{engine} {order:?}");
            let mut k = build(&source(order), engine);
            k.set_inputs(&flat(order, 5, 6, WORD_1));
            assert_eq!(ran(k.as_mut()), ["lo", "mlo", "za", "zb"], "{about}");

            let mut drive =
                Assigner::bind(k.as_mut(), &["a"], &["packet"], &[]).expect("its inputs");
            drive.put_registers(&[WORD_2]);
            assert_eq!(
                ran(drive.kernel()),
                ["lo", "mlo"],
                "{about}: the register put"
            );
            drive.put_registers(&[WORD_2]);
            assert_eq!(ran(drive.kernel()), ["lo", "mlo"], "{about}: put again");
            drive.put(&[9]);
            assert_eq!(ran(drive.kernel()), ["za"], "{about}: a put");
            drive.put_register_at(0, WORD_1);
            assert_eq!(
                ran(drive.kernel()),
                ["lo", "mlo"],
                "{about}: the register alone"
            );
            assert_eq!(
                outputs(drive.kernel()),
                reference(order, 9, 6, WORD_1),
                "{about}"
            );
            let _ = polydat::library::emit::take_rows();
        }
    }
}

/// A reference is of its coordinate's kind: a register coordinate's
/// name resolves to no `u64` reference and a `u64` coordinate's to no
/// register reference, an extern's to neither, and neither kind of
/// coordinate is written as an extern. Alike on every engine.
#[test]
fn a_reference_of_the_wrong_kind_is_an_error() {
    let order = ORDERS[1];
    for engine in engines() {
        let mut k = build(&source(order), engine);
        assert_eq!(
            k.coordinate("packet"),
            Err(WriteError::RegisterCoordinate {
                slot: "packet".into(),
                declared: PortType::RegI32x4,
            }),
            "{engine}"
        );
        assert_eq!(
            k.register_coordinate("a"),
            Err(WriteError::U64Coordinate { slot: "a".into() }),
            "{engine}"
        );
        assert_eq!(
            k.register_coordinate("e"),
            Err(WriteError::ExternSlot { slot: "e".into() }),
            "{engine}"
        );
        assert_eq!(
            k.extern_ref("packet"),
            Err(WriteError::CoordinateSlot {
                slot: "packet".into()
            }),
            "{engine}"
        );
        assert!(
            matches!(
                k.register_coordinate("nope"),
                Err(WriteError::UnknownWire { ref key, .. }) if key == "nope"
            ),
            "{engine}"
        );
        // Never an extern, whatever the value offered.
        for value in [Value::Reg128(WORD_1, RegLanes::I32x4), Value::U64(1)] {
            assert_eq!(
                k.set_input("packet", value.clone()),
                Err(WriteError::CoordinateSlot {
                    slot: "packet".into()
                }),
                "{engine}: {value:?}"
            );
            assert_eq!(
                k.set_input_at(1, value),
                Err(WriteError::CoordinateSlot {
                    slot: "packet".into()
                }),
                "{engine}"
            );
        }
        // An assigner binds each name as the kind it was listed under.
        for (coordinates, registers, externs) in [
            (&["packet"][..], &[][..], &[][..]),
            (&[], &["a"], &[]),
            (&[], &["e"], &[]),
            (&[], &[], &["packet"]),
        ] {
            let refused = Assigner::bind(k.as_mut(), coordinates, registers, externs).err();
            let expected = match (coordinates, registers) {
                (["packet"], _) => matches!(refused, Some(WriteError::RegisterCoordinate { .. })),
                (_, ["a"]) => matches!(refused, Some(WriteError::U64Coordinate { .. })),
                (_, ["e"]) => matches!(refused, Some(WriteError::ExternSlot { .. })),
                _ => matches!(refused, Some(WriteError::CoordinateSlot { .. })),
            };
            assert!(expected, "{engine}: {refused:?}");
        }
        let message = k.coordinate("packet").unwrap_err().to_string();
        assert!(
            message.contains("register_coordinate") && message.contains("reg_i32x4"),
            "{engine}: {message}"
        );
        let _ = polydat::library::emit::take_rows();
    }
}

/// `set_inputs` writes the leading values of the flat form. A list
/// shorter than the form leaves the coordinates past it as they were,
/// and one that ends between a word's limbs writes the low limb and
/// keeps the high, alike on every engine.
#[test]
fn a_short_flat_list_writes_the_leading_slots() {
    for order in ORDERS {
        let index = order.iter().position(|n| *n == "packet").unwrap();
        for engine in engines() {
            let about = format!("{engine} {order:?}");
            let mut k = build(&source(order), engine);
            let full = flat(order, 5, 6, WORD_1);
            k.set_inputs(&full);
            assert_eq!(
                outputs(k.as_mut()),
                reference(order, 5, 6, WORD_1),
                "{about}"
            );
            // Every prefix of the next full list, each on top of the last.
            let next = flat(order, 9, 3, WORD_2);
            let mut held = full.clone();
            for len in 0..=next.len() {
                held[..len].copy_from_slice(&next[..len]);
                k.set_inputs(&next[..len]);
                let (a, b, word) = unflat(order, &held);
                assert_eq!(
                    k.input_value_at(index),
                    Some(Value::Reg128(word, RegLanes::I32x4)),
                    "{about}: the word after {len} values"
                );
                assert_eq!(
                    outputs(k.as_mut()),
                    reference(order, a, b, word),
                    "{about}: after {len} values"
                );
            }
            // A list longer than the form writes no extern.
            let mut long = full.clone();
            long.push(99);
            k.set_inputs(&long);
            assert_eq!(k.input_value("e"), Some(Value::U64(7)), "{about}");
            assert_eq!(
                outputs(k.as_mut()),
                reference(order, 5, 6, WORD_1),
                "{about}"
            );
        }
    }
}

/// The inverse of [`flat`].
fn unflat(order: [&str; 3], coords: &[u64]) -> (u64, u64, Bits128) {
    let (mut a, mut b, mut word) = (0, 0, Bits128([0, 0]));
    let mut at = 0;
    for name in order {
        match name {
            "a" => {
                a = coords[at];
                at += 1;
            }
            "b" => {
                b = coords[at];
                at += 1;
            }
            _ => {
                word = Bits128([coords[at], coords[at + 1]]);
                at += 2;
            }
        }
    }
    (a, b, word)
}

/// Two register coordinates beside a `u64` one: each word is its own
/// coordinate, with its own slots, lane view and readers.
#[test]
fn two_register_coordinates_are_put_apart() {
    const TWO: &str = "input p: reg_i64x2\ninput n: u64\ninput q: reg128\n\
                       p0 := reg_lane_i64(p, 0)\np1 := reg_lane_i64(p, 1)\n\
                       q0 := reg_lane_i64(q, 0)\nq1 := reg_lane_i64(q, 1)\n\
                       sum := reg_add_i64(p, reg_splat_i64(n))\n\
                       sp := emit_row(\"map\", \"p0\", p0)\n\
                       sq := emit_row(\"map\", \"q1\", q1)\n\
                       sn := emit_row(\"map\", \"s0\", reg_lane_i64(sum, 0))\n";
    let fired = |k: &mut dyn Kernel| -> Vec<String> {
        for name in ["sp", "sq", "sn"] {
            k.pull(name);
        }
        let mut columns: Vec<String> = polydat::library::emit::take_rows()
            .iter()
            .map(|row| {
                let text = format!("{row:?}");
                ["p0", "q1", "s0"]
                    .into_iter()
                    .find(|c| text.contains(&format!("{c}=")))
                    .unwrap_or_else(|| panic!("a row of one of the three columns: {text}"))
                    .to_string()
            })
            .collect();
        columns.sort();
        columns
    };
    for engine in engines() {
        let mut k = build(TWO, engine);
        assert_eq!((k.coord_count(), k.coord_slots()), (3, 5), "{engine}");
        let p = k.register_coordinate("p").unwrap();
        let q = k.register_coordinate("q").unwrap();
        let n = k.coordinate("n").unwrap();
        assert_eq!((p.slot(), n.slot(), q.slot()), (0, 2, 3), "{engine}");
        assert_eq!((p.index(), n.index(), q.index()), (0, 1, 2), "{engine}");
        assert_eq!(
            (p.lanes(), q.lanes()),
            (RegLanes::I64x2, RegLanes::Raw),
            "{engine}"
        );

        k.set_inputs(&[11, 12, 100, 21, 22]);
        assert_eq!(fired(k.as_mut()), ["p0", "q1", "s0"], "{engine}");
        let read = |k: &mut dyn Kernel| ["p0", "p1", "q0", "q1"].map(|name| k.pull(name));
        assert_eq!(
            read(k.as_mut()),
            [11, 12, 21, 22].map(Value::I64),
            "{engine}"
        );
        assert_eq!(
            k.pull("sum"),
            Value::Reg128(Bits128([111, 112]), RegLanes::I64x2),
            "{engine}"
        );
        assert_eq!(
            k.input_value("q"),
            Some(Value::Reg128(Bits128([21, 22]), RegLanes::Raw)),
            "{engine}"
        );
        let _ = polydat::library::emit::take_rows();

        let mut one = Assigner::bind(k.as_mut(), &["n"], &["q", "p"], &[]).expect("its inputs");
        one.put_register_at(0, Bits128([31, 32]));
        assert_eq!(fired(one.kernel()), ["q1"], "{engine}: q alone");
        one.put_register_at(1, Bits128([41, 42]));
        assert_eq!(fired(one.kernel()), ["p0", "s0"], "{engine}: p alone");
        one.put_at(0, 200);
        assert_eq!(fired(one.kernel()), ["s0"], "{engine}: n alone");
        drop(one);
        assert_eq!(
            read(k.as_mut()),
            [41, 42, 31, 32].map(Value::I64),
            "{engine}"
        );
        assert_eq!(
            k.pull("sum"),
            Value::Reg128(Bits128([241, 242]), RegLanes::I64x2),
            "{engine}"
        );

        let mut drive = Assigner::bind(k.as_mut(), &[], &["q", "p"], &[]).expect("its inputs");
        drive.put_registers(&[Bits128([51, 52]), Bits128([61, 62])]);
        assert_eq!(
            fired(drive.kernel()),
            ["p0", "q1", "s0"],
            "{engine}: both words through an assigner"
        );
        assert_eq!(
            read(drive.kernel()),
            [61, 62, 51, 52].map(Value::I64),
            "{engine}"
        );
        let _ = polydat::library::emit::take_rows();
    }
}

/// Every register type declares a coordinate, whose word reads back
/// under the lane view of its type on every engine.
#[test]
fn every_register_type_is_a_coordinate_under_its_own_view() {
    let views = [
        ("reg128", RegLanes::Raw),
        ("reg_i8x16", RegLanes::I8x16),
        ("reg_i16x8", RegLanes::I16x8),
        ("reg_i32x4", RegLanes::I32x4),
        ("reg_i64x2", RegLanes::I64x2),
        ("reg_f16x8", RegLanes::F16x8),
        ("reg_f32x4", RegLanes::F32x4),
        ("reg_f64x2", RegLanes::F64x2),
    ];
    for (keyword, lanes) in views {
        let text = format!(
            "input cycle: u64\ninput word: {keyword}\n\
             lo := reg_lane_i64(word, 0)\nhi := reg_lane_i64(word, 1)\n\
             next := cycle + 1\n"
        );
        for engine in engines() {
            let about = format!("{engine} {keyword}");
            let mut k = build(&text, engine);
            let word = k.register_coordinate("word").expect("a register");
            assert_eq!(word.lanes(), lanes, "{about}");
            assert_eq!(word.port_type(), lanes.port_type(), "{about}");
            assert_eq!(
                k.input_default_at(1),
                Some(Value::Reg128(Bits128([0, 0]), lanes)),
                "{about}"
            );
            k.set_inputs(&[4, WORD_1.0[0], WORD_1.0[1]]);
            assert_eq!(k.pull("next"), Value::U64(5), "{about}");
            assert_eq!(
                (k.pull("lo"), k.pull("hi")),
                (
                    Value::I64(WORD_1.lanes_i64()[0]),
                    Value::I64(WORD_1.lanes_i64()[1])
                ),
                "{about}: the flat form"
            );
            Assigner::bind(k.as_mut(), &[], &["word"], &[])
                .expect("its inputs")
                .put_register_at(0, WORD_2);
            assert_eq!(
                (k.pull("lo"), k.pull("hi")),
                (
                    Value::I64(WORD_2.lanes_i64()[0]),
                    Value::I64(WORD_2.lanes_i64()[1])
                ),
                "{about}: the typed put"
            );
            assert_eq!(
                k.input_value_at(1),
                Some(Value::Reg128(WORD_2, lanes)),
                "{about}"
            );
            assert_eq!(k.pull("next"), Value::U64(5), "{about}");
        }
    }
}

/// A fork and a kernel created from the program are kernels of the
/// same program: an assigner carries to a fork of its kernel whole,
/// with the references it resolved, a fork carries the word its
/// original held, and a new kernel, bound by name, starts at the zero
/// word.
#[test]
fn a_binding_carries_to_a_fork_and_a_created_kernel_is_bound_by_name() {
    let order = ORDERS[2];
    for engine in engines() {
        let about = format!("{engine}");
        let k = build(&source(order), engine);
        let mut drive = Assigner::bind(k, &["b"], &["packet"], &[]).expect("its inputs");
        drive.kernel().set_inputs(&flat(order, 5, 6, WORD_1));
        assert_eq!(
            outputs(drive.kernel()),
            reference(order, 5, 6, WORD_1),
            "{about}"
        );

        let mut fork = drive.fork();
        assert_eq!(
            fork.kernel().input_value("packet"),
            Some(Value::Reg128(WORD_1, RegLanes::I32x4)),
            "{about}: a fork holds the word"
        );
        fork.put_register_at(0, WORD_2);
        fork.put_at(0, 3);
        assert_eq!(
            outputs(fork.kernel()),
            reference(order, 5, 3, WORD_2),
            "{about}: the fork, put"
        );
        assert_eq!(
            outputs(drive.kernel()),
            reference(order, 5, 6, WORD_1),
            "{about}: the original, untouched"
        );

        let program = drive.into_kernel().into_program();
        let mut fresh = program.create_kernel();
        assert_eq!(
            fresh.input_value("packet"),
            Some(Value::Reg128(Bits128([0, 0]), RegLanes::I32x4)),
            "{about}: a new kernel starts at zero"
        );
        Assigner::bind(fresh.as_mut(), &[], &["packet"], &[])
            .expect("its inputs")
            .put_register_at(0, WORD_2);
        assert_eq!(
            outputs(fresh.as_mut()),
            reference(order, 0, 0, WORD_2),
            "{about}: a new kernel, put"
        );
    }
}

/// The interpreter's provenance-scan state takes the same flat form
/// as its default state.
#[test]
fn the_provenance_scan_state_takes_the_flat_form() {
    for order in ORDERS {
        let text = source(order);
        let k = polydat::dsl::compile_polydat_interpreter(&text).expect("builds");
        let program = k.program().clone();
        let mut state = program.create_provscan_state();
        state.set_inputs(&flat(order, 5, 6, WORD_1));
        for (name, want) in expected_registers(6, WORD_1) {
            assert_eq!(state.pull(&program, name), &want, "{order:?}: {name}");
        }
        state.set_inputs(&flat(order, 5, 3, WORD_2));
        for (name, want) in expected_registers(3, WORD_2) {
            assert_eq!(state.pull(&program, name), &want, "{order:?}: {name}");
        }
        let _ = polydat::library::emit::take_rows();
    }
}

/// A coordinate declared with any type that is neither `u64` nor a
/// register type is still refused at the build, on every engine.
#[test]
fn a_coordinate_of_another_type_is_still_refused() {
    for ty in ["u8", "i64", "f64", "u128", "i128", "str", "dyn", "vec_f32"] {
        let text = format!("input cycle: u64\ninput d: {ty}\nout := cycle + 1\n");
        for engine in engines() {
            match compile_polydat_with(&text, engine) {
                Err(e) => {
                    let message = e.to_string();
                    assert!(
                        message.contains("a coordinate is a u64 or a register word")
                            && message.contains(&format!("\n  d (declared `{ty}`)\n")),
                        "{engine} `{ty}`: {message}"
                    );
                }
                Ok(_) => panic!("{engine}: `input d: {ty}` built"),
            }
        }
    }
}

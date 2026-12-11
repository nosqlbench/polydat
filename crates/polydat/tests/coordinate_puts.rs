// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Putting one coordinate (`Assigner::put_at`) changes that
//! register and no other, on every engine and in every provenance
//! mode (runtime_model.md, Terms, "Change"): the steps that read it
//! are not current, and the steps that read only another coordinate
//! keep their values and do not run. A put is a change whatever the
//! value; no engine compares.
//!
//! Each of three coordinates feeds a side channel of its own
//! (`emit_row`, which pushes one row per run onto a thread-local
//! buffer), so the rows drained after a call name the steps that ran.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::kernel::{Assigner, WriteError};
use polydat::{Engine, JitMode, Kernel, Provenance};

const SOURCE: &str = "input a: u64\ninput b: u64\ninput c: u64\nextern e: u64 = 7\n\
                      za := hash(a)\nzb := hash(b)\nzc := c + e\n\
                      sa := emit_row(\"map\", \"za\", za)\n\
                      sb := emit_row(\"map\", \"zb\", zb)\n\
                      sc := emit_row(\"map\", \"zc\", zc)\n";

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

/// Pull the three side channels and name the ones that ran, by the
/// column each emitted.
fn ran(k: &mut dyn Kernel) -> Vec<String> {
    for name in ["sa", "sb", "sc"] {
        k.pull(name);
    }
    let mut columns: Vec<String> = polydat::library::emit::take_rows()
        .iter()
        .map(|row| {
            let text = format!("{row:?}");
            ["za", "zb", "zc"]
                .into_iter()
                .find(|c| text.contains(c))
                .unwrap_or_else(|| panic!("a row of one of the three columns: {text}"))
                .to_string()
        })
        .collect();
    columns.sort();
    columns
}

fn build(engine: Engine) -> Box<dyn Kernel> {
    let _ = polydat::library::emit::take_rows();
    compile(SOURCE, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine} builds: {e}"))
}

/// One coordinate put alone runs the steps that read it and no others,
/// and the values every step holds are those of the coordinates as put.
#[test]
fn a_coordinate_put_alone_changes_only_what_reads_it() {
    for engine in engines() {
        let mut k = build(engine);
        assert_eq!(k.coord_count(), 3, "{engine}");
        let mut drive = Assigner::bind(k.as_mut(), &["a", "b", "c"], &[], &[]).expect("its inputs");
        drive.kernel().put_coordinates(&[1, 2, 3]);
        assert_eq!(
            ran(drive.kernel()),
            ["za", "zb", "zc"],
            "{engine}: all three put"
        );
        assert_eq!(
            ran(drive.kernel()),
            [] as [&str; 0],
            "{engine}: nothing put"
        );

        drive.put_at(1, 20);
        assert_eq!(
            drive.kernel().input_value("b"),
            Some(Value::U64(20)),
            "{engine}"
        );
        assert_eq!(ran(drive.kernel()), ["zb"], "{engine}: b put alone");
        assert_eq!(
            drive.kernel().input_value("a"),
            Some(Value::U64(1)),
            "{engine}"
        );
        assert_eq!(
            drive.kernel().input_value("c"),
            Some(Value::U64(3)),
            "{engine}"
        );

        // A put is a change whatever the value.
        drive.put_at(1, 20);
        assert_eq!(
            ran(drive.kernel()),
            ["zb"],
            "{engine}: b put again with the value it holds"
        );

        // Two put alone before one read; a third untouched.
        drive.put_at(0, 10);
        drive.put_at(2, 30);
        assert_eq!(
            ran(drive.kernel()),
            ["za", "zc"],
            "{engine}: a and c put alone"
        );

        // The later of two puts to one coordinate is the value it holds.
        drive.put_at(0, 11);
        drive.put_at(0, 12);
        assert_eq!(
            drive.kernel().input_value("a"),
            Some(Value::U64(12)),
            "{engine}"
        );
        assert_eq!(
            ran(drive.kernel()),
            ["za"],
            "{engine}: a put twice before one read"
        );
        assert_eq!(
            drive.kernel().pull("za"),
            reference(&[12, 20, 30], "za"),
            "{engine}"
        );

        // An extern write puts no coordinate.
        drive
            .kernel()
            .set_input("e", Value::U64(8))
            .expect("e takes a u64");
        assert_eq!(ran(drive.kernel()), ["zc"], "{engine}: the extern written");
        // Nor does an eval with nothing written.
        drive.kernel().eval();
        assert_eq!(
            ran(drive.kernel()),
            [] as [&str; 0],
            "{engine}: eval with nothing put"
        );

        // A put of a prefix, then one alone past it, then all of them.
        drive.kernel().put_coordinates(&[13]);
        drive.put_at(2, 31);
        assert_eq!(
            ran(drive.kernel()),
            ["za", "zc"],
            "{engine}: a prefix and c alone"
        );
        drive.put_at(1, 21);
        drive.kernel().put_coordinates(&[14, 22, 32]);
        assert_eq!(
            ran(drive.kernel()),
            ["za", "zb", "zc"],
            "{engine}: one alone, then all three"
        );
        for name in ["za", "zb", "zc"] {
            assert_eq!(
                drive.kernel().pull(name),
                reference(&[14, 22, 32], name),
                "{engine}: {name}"
            );
        }
        // One alone joining a pending put of all of them.
        drive.kernel().put_coordinates(&[15, 23, 33]);
        drive.put_at(1, 24);
        assert_eq!(
            ran(drive.kernel()),
            ["za", "zb", "zc"],
            "{engine}: all three, then one alone"
        );
        for name in ["za", "zb", "zc"] {
            assert_eq!(
                drive.kernel().pull(name),
                reference(&[15, 24, 33], name),
                "{engine}: {name}"
            );
        }
        // And through `eval`, which runs every step.
        drive.put_at(2, 34);
        drive.kernel().eval();
        assert_eq!(
            drive.kernel().pull("zc"),
            reference(&[15, 24, 34], "zc"),
            "{engine}"
        );
        let _ = polydat::library::emit::take_rows();
    }
}

/// What the interpreter with no cones computes for `name` over
/// `coords`, with the extern at 8: the value every engine must hold.
fn reference(coords: &[u64], name: &str) -> Value {
    let mut k = compile(
        SOURCE,
        &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)),
    )
    .expect("builds");
    k.set_input("e", Value::U64(8)).expect("e takes a u64");
    k.put_coordinates(coords);
    let value = k.pull(name);
    let _ = polydat::library::emit::take_rows();
    value
}

/// A reference is of its input's kind: a coordinate's name resolves
/// to no extern reference and an extern's to no coordinate reference,
/// alike on every engine, and the typed write of an extern still
/// refuses a coordinate's name.
#[test]
fn a_reference_is_of_its_input_s_kind() {
    for engine in engines() {
        let mut k = build(engine);
        assert_eq!(
            k.coordinate("b").expect("a coordinate").index(),
            1,
            "{engine}"
        );
        let e = k.extern_ref("e").expect("an extern");
        assert_eq!(
            (e.index(), e.port_type()),
            (3, polydat::ast::PortType::U64),
            "{engine}"
        );
        assert_eq!(
            k.coordinate("e"),
            Err(WriteError::ExternSlot { slot: "e".into() }),
            "{engine}"
        );
        assert_eq!(
            k.extern_ref("a"),
            Err(WriteError::CoordinateSlot { slot: "a".into() }),
            "{engine}"
        );
        assert!(
            matches!(k.coordinate("nope"), Err(WriteError::UnknownWire { name: ref key, .. }) if key == "nope"),
            "{engine}"
        );
        assert!(
            matches!(
                k.set_input("a", Value::U64(1)),
                Err(WriteError::CoordinateSlot { .. })
            ),
            "{engine}"
        );
        let _ = polydat::library::emit::take_rows();
    }
}

/// An assigner carries to a fork of its kernel whole: the fork's
/// assigner puts and sets the same inputs, through the references and
/// plans resolved on the original, and neither kernel's writes reach
/// the other's inputs. An owned binding gives its kernel back.
#[test]
fn an_assigner_carries_to_a_fork_of_its_kernel() {
    for engine in engines() {
        let k = build(engine);
        let mut drive = Assigner::bind(k, &["c", "a"], &[], &["e"]).expect("its inputs");
        drive.kernel().put_coordinates(&[1, 2, 3]);
        assert_eq!(ran(drive.kernel()), ["za", "zb", "zc"], "{engine}");

        let mut fork = drive.fork();
        assert_eq!(
            ran(fork.kernel()),
            [] as [&str; 0],
            "{engine}: fork current"
        );
        fork.put(&[30, 10]);
        fork.set_at(0, Value::U64(8)).expect("e takes a u64");
        assert_eq!(
            ran(fork.kernel()),
            ["za", "zc"],
            "{engine}: the fork's puts"
        );
        for name in ["za", "zb", "zc"] {
            assert_eq!(
                fork.kernel().pull(name),
                reference(&[10, 2, 30], name),
                "{engine}: {name} on the fork"
            );
        }
        assert_eq!(
            ran(drive.kernel()),
            [] as [&str; 0],
            "{engine}: original untouched"
        );
        assert_eq!(
            drive.kernel().input_value("a"),
            Some(Value::U64(1)),
            "{engine}"
        );
        drive.put_at(1, 12);
        assert_eq!(ran(drive.kernel()), ["za"], "{engine}: the original's put");
        assert_eq!(
            ran(fork.kernel()),
            [] as [&str; 0],
            "{engine}: fork untouched"
        );

        let back = drive.into_kernel();
        assert_eq!(back.input_value("a"), Some(Value::U64(12)), "{engine}");
        let _ = polydat::library::emit::take_rows();
    }
}

/// An assigner is bound to its kernel and to the inputs named when it
/// was made: it puts and sets those, in the order bound, and the
/// kernel is driven through it in between.
#[test]
fn an_assigner_writes_the_inputs_it_was_bound_to() {
    for engine in engines() {
        let mut k = build(engine);
        k.put_coordinates(&[1, 2, 3]);
        assert_eq!(ran(k.as_mut()), ["za", "zb", "zc"], "{engine}");

        let mut drive = Assigner::bind(k.as_mut(), &["c", "a"], &[], &["e"]).expect("its inputs");
        assert_eq!(drive.coordinates().len(), 2, "{engine}");
        drive.put(&[30, 10]);
        assert_eq!(
            ran(drive.kernel()),
            ["za", "zc"],
            "{engine}: c and a put; b untouched"
        );
        drive.put_at(1, 11);
        assert_eq!(ran(drive.kernel()), ["za"], "{engine}: a alone");
        drive.set([Value::U64(8)]).expect("e takes a u64");
        assert_eq!(ran(drive.kernel()), ["zc"], "{engine}: e set");
        assert!(
            matches!(
                drive.set_at(0, Value::Str("x".into())),
                Err(WriteError::TypeMismatch { .. })
            ),
            "{engine}"
        );
        for name in ["za", "zb", "zc"] {
            assert_eq!(
                drive.kernel().pull(name),
                reference(&[11, 2, 30], name),
                "{engine}: {name}"
            );
        }
        // As a closure of the coordinates' values.
        let mut put = drive.into_put();
        put(&[31, 12]);
        drop(put);
        assert_eq!(
            ran(k.as_mut()),
            ["za", "zc"],
            "{engine}: through the closure"
        );

        // A name of the wrong kind, or of no input, binds nothing.
        assert!(
            matches!(
                Assigner::bind(k.as_mut(), &["e"], &[], &[]).err(),
                Some(WriteError::ExternSlot { .. })
            ),
            "{engine}"
        );
        assert!(
            matches!(
                Assigner::bind(k.as_mut(), &[], &[], &["a"]).err(),
                Some(WriteError::CoordinateSlot { .. })
            ),
            "{engine}"
        );
        assert!(
            matches!(
                Assigner::bind(k.as_mut(), &["nope"], &[], &[]).err(),
                Some(WriteError::UnknownWire { .. })
            ),
            "{engine}"
        );
        let _ = polydat::library::emit::take_rows();
    }
}

/// An assigner's put marks what reads any of its coordinates once,
/// from the union its engine worked out when it was bound: a step that
/// reads two of them runs once, a step that reads one bound and one
/// unbound coordinate runs, and a step that reads only an unbound one
/// does not. The values are those of putting the coordinates one by
/// one.
#[test]
fn an_assigner_s_put_marks_the_union_of_its_coordinates_readers() {
    const SHARED: &str = "input a: u64\ninput b: u64\ninput c: u64\n\
                          zab := hash(a + b)\nzbc := hash(b + c)\nzc := hash(c)\n\
                          sab := emit_row(\"map\", \"zab\", zab)\n\
                          sbc := emit_row(\"map\", \"zbc\", zbc)\n\
                          sc := emit_row(\"map\", \"zc\", zc)\n";
    let fired = |k: &mut dyn Kernel| -> Vec<String> {
        for name in ["sab", "sbc", "sc"] {
            k.pull(name);
        }
        let mut columns: Vec<String> = polydat::library::emit::take_rows()
            .iter()
            .map(|row| {
                let text = format!("{row:?}");
                ["zab", "zbc", "zc"]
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
        let _ = polydat::library::emit::take_rows();
        let mut k = compile(SHARED, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine} builds: {e}"));
        k.put_coordinates(&[1, 2, 3]);
        assert_eq!(fired(k.as_mut()), ["zab", "zbc", "zc"], "{engine}");

        let mut drive = Assigner::bind(k.as_mut(), &["a", "b"], &[], &[]).expect("its inputs");
        drive.put(&[10, 20]);
        assert_eq!(
            fired(drive.kernel()),
            ["zab", "zbc"],
            "{engine}: a and b put together; zc reads neither"
        );
        // Again with the values they hold: a put is a change.
        drive.put(&[10, 20]);
        assert_eq!(fired(drive.kernel()), ["zab", "zbc"], "{engine}: put again");
        let together: Vec<Value> = ["zab", "zbc", "zc"]
            .map(|n| drive.kernel().pull(n))
            .to_vec();

        // The same coordinates put one by one, on a kernel of its own.
        let mut one = compile(SHARED, &CompileOptions::default().engine(engine)).expect("builds");
        one.put_coordinates(&[1, 2, 3]);
        let mut singly = Assigner::bind(one.as_mut(), &["a", "b"], &[], &[]).expect("its inputs");
        singly.put_at(0, 10);
        singly.put_at(1, 20);
        drop(singly);
        let singly: Vec<Value> = ["zab", "zbc", "zc"].map(|n| one.pull(n)).to_vec();
        assert_eq!(together, singly, "{engine}");
        let _ = polydat::library::emit::take_rows();
    }
}

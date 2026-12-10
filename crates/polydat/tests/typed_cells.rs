// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A shared cell has one type for life (scope_model.md §6.1), and every
//! way into a cell is held to it, the same on every engine:
//!
//! - a host attaches a cell only to a `shared` binding of the cell's
//!   type (`Kernel::attach_shared_cell`), so two `shared` bindings of
//!   different types are never one register;
//! - a binder attaches a cell only to an input whose type reads every
//!   value of the cell's (`Kernel::bind_input_cell`), and a write
//!   through that input is held to the cell's type;
//! - a host's publication is refused unless the value is a stored form
//!   of the cell's type that fits it (`SharedCellInner::publish`), and
//!   a refused one leaves the value and the revision as they were;
//! - a write-through commit follows the same rule, into a narrow cell
//!   as into any other.
//!
//! The single-kernel tests run the interpreter with cones off,
//! automatic and forced, and the closure tier, native and pure native
//! in every provenance mode each has. The tests of a parent and a child
//! run every pair of engines, each in the `Raw` and `PushPull` modes,
//! with the interpreter's cones automatic and forced.

use polydat::ast::{PortType, Value};
use polydat::compile::assembly::boundary_adapter;
use polydat::dsl::compile::{CompileOptions, compile_polydat_kernel_with_options};
use polydat::kernel::subcontext::{BodyFragment, SourceContext, SubcontextBuilder};
use polydat::kernel::{SharedCellError, SharedCellInner, WriteError, bind_under};
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

/// Every engine in every provenance mode. A mode an engine does not
/// have is refused at the build, and the tests skip it.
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
        if cfg!(feature = "jit") {
            all.push(Engine::Native(mode));
            all.push(Engine::PureNative(mode));
        }
    }
    all
}

/// The engines of a parent and child pair: each engine in the `Raw` and
/// `PushPull` modes, and the interpreter with cones automatic and
/// forced.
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

/// `src` on `engine`, initialized. `None` is an engine that does not
/// have the mode.
fn build(src: &str, engine: Engine) -> Option<Box<dyn Kernel>> {
    let options = CompileOptions {
        engine,
        ..CompileOptions::default()
    };
    match compile_polydat_kernel_with_options(src, &options, None) {
        Ok(mut k) => {
            k.init().unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
            Some(k)
        }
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

/// One type a cell can have: the start of a `shared` binding of the
/// type, two values of it, a value of another type, and, for a narrow
/// type, a carrier of its stored form outside its range.
struct Cell {
    ty: PortType,
    /// The expression after `shared t :=` that makes a register of the
    /// type.
    start: String,
    /// What the register holds once initialized.
    first: Value,
    /// Another value of the type.
    second: Value,
    /// A value that is no stored form of the type.
    other: Value,
    /// A stored form of the type that does not fit it.
    outside: Option<Value>,
}

/// The catalog's adapter from `u64` to `ty`, applied to 7 in source.
fn from_seven(ty: PortType) -> String {
    let adapter = boundary_adapter(PortType::U64, ty)
        .unwrap_or_else(|| panic!("the catalog converts u64 to {ty}"));
    format!("{}(7)", adapter.meta().name)
}

fn cell_types() -> Vec<Cell> {
    let text = || Value::Str("no".into());
    let unsigned = |ty: PortType, max: u64| Cell {
        ty,
        start: from_seven(ty),
        first: Value::U64(7),
        second: Value::U64(max),
        other: text(),
        outside: Some(Value::U64(max + 1)),
    };
    let signed = |ty: PortType, min: i64| Cell {
        ty,
        start: from_seven(ty),
        first: Value::I64(7),
        second: Value::I64(min),
        other: text(),
        outside: Some(Value::I64(min - 1)),
    };
    vec![
        unsigned(PortType::U8, u64::from(u8::MAX)),
        unsigned(PortType::U16, u64::from(u16::MAX)),
        unsigned(PortType::U32, u64::from(u32::MAX)),
        Cell {
            ty: PortType::U64,
            start: "7".into(),
            first: Value::U64(7),
            second: Value::U64(u64::MAX),
            other: Value::F64(1.0),
            outside: None,
        },
        signed(PortType::I8, i64::from(i8::MIN)),
        signed(PortType::I16, i64::from(i16::MIN)),
        signed(PortType::I32, i64::from(i32::MIN)),
        Cell {
            ty: PortType::I64,
            start: from_seven(PortType::I64),
            first: Value::I64(7),
            second: Value::I64(i64::MIN),
            other: Value::F64(1.0),
            outside: None,
        },
        Cell {
            ty: PortType::F32,
            start: from_seven(PortType::F32),
            first: Value::U64(u64::from(7.0f32.to_bits())),
            second: Value::U64(u64::from(1.5f32.to_bits())),
            // An `f64` is not a stored form of an `f32`.
            other: Value::F64(1.5),
            outside: Some(Value::U64(u64::from(u32::MAX) + 1)),
        },
        Cell {
            ty: PortType::F64,
            start: "7.0".into(),
            first: Value::F64(7.0),
            second: Value::F64(-0.5),
            other: Value::U64(1),
            outside: None,
        },
        Cell {
            ty: PortType::Bool,
            start: "true".into(),
            first: Value::Bool(true),
            second: Value::Bool(false),
            other: Value::U64(1),
            outside: None,
        },
        Cell {
            ty: PortType::Str,
            start: "\"seven\"".into(),
            first: Value::Str("seven".into()),
            second: Value::Str("eight".into()),
            other: Value::U64(1),
            outside: None,
        },
    ]
}

/// A program whose `shared` binding `t` has the cell's type.
fn shared_of(cell: &Cell) -> String {
    format!("input cycle: u64\nshared t := {}\n", cell.start)
}

/// Whether a binder attaches a cell of type `cell` to an input declared
/// `input`: the input's own type, or an integer type every value of
/// which the input reads as the same number (type_system.md §4). The
/// table is written out here and not computed from the rule under
/// test.
fn binds(cell: PortType, input: PortType) -> bool {
    use PortType as P;
    cell == input
        || matches!(
            (cell, input),
            (P::U8, P::U16 | P::U32 | P::U64 | P::I16 | P::I32 | P::I64)
                | (P::U16, P::U32 | P::U64 | P::I32 | P::I64)
                | (P::U32, P::U64 | P::I64)
                | (P::I8, P::I16 | P::I32 | P::I64)
                | (P::I16, P::I32 | P::I64)
                | (P::I32, P::I64)
        )
}

/// The integer a value holds, whichever carrier it is in; values that
/// are no integer agree as they print.
fn same(a: &Value, b: &Value) -> bool {
    let number = |v: &Value| match v {
        Value::U64(n) => Some(i128::from(*n)),
        Value::I64(n) => Some(i128::from(*n)),
        _ => None,
    };
    match (number(a), number(b)) {
        (Some(a), Some(b)) => a == b,
        _ => format!("{a:?}") == format!("{b:?}"),
    }
}

/// `value`, of a cell's type, as an input of type `ty` holds it: the
/// carrier of `ty`. A signed input holds an unsigned cell's `u64`
/// storage as the `i64` with its bits; every other value a binder lets
/// an input read is that carrier already.
fn held_by(value: &Value, ty: PortType) -> Value {
    match (value, ty) {
        (Value::U64(n), PortType::I8 | PortType::I16 | PortType::I32 | PortType::I64) => {
            Value::I64(*n as i64)
        }
        _ => value.clone(),
    }
}

/// The refusal a typed write of `value` to a `ty` slot named `t` gives.
fn refusal(ty: PortType, value: &Value, out_of_range: bool) -> WriteError {
    if out_of_range {
        WriteError::OutOfRange {
            slot: "t".into(),
            expected: ty,
            value: match value {
                Value::U64(n) => i128::from(*n),
                Value::I64(n) => i128::from(*n),
                other => panic!("not a carrier: {other:?}"),
            },
        }
    } else {
        WriteError::TypeMismatch {
            slot: "t".into(),
            expected: ty,
            got: value.port_type(),
        }
    }
}

/// A `shared` binding's own cell has the binding's type on every
/// engine, and so does an output's broadcast cell, which is the type
/// `Kernel::output_type` reports.
#[test]
fn a_kernel_s_cells_have_their_declared_types() {
    for engine in engines() {
        for cell in cell_types() {
            let src = format!("{}out := t\n", shared_of(&cell));
            let Some(mut k) = build(&src, engine) else {
                continue;
            };
            let cells = k.shared_cells();
            assert_eq!(cells.len(), 1, "{engine} {}", cell.ty);
            assert_eq!(cells[0].port_type(), cell.ty, "{engine}");
            assert_eq!(cells[0].cell.port_type(), cell.ty, "{engine}");
            let broadcast = k
                .output_cell("out")
                .unwrap_or_else(|| panic!("{engine}: no broadcast cell"));
            assert_eq!(broadcast.port_type(), cell.ty, "{engine}: broadcast");
            assert_eq!(k.output_type("out"), Some(cell.ty), "{engine}");
            // Only the kernel's pulls write its broadcast cell: a host's
            // publication is refused whatever the value.
            assert_eq!(
                broadcast.publish("t", cell.other.clone()),
                Err(WriteError::ReadOnly { slot: "t".into() }),
                "{engine} {}: a host's publication to a broadcast cell",
                cell.ty
            );
            k.set_inputs(&[0]);
            assert!(same(&k.pull("out"), &cell.first), "{engine} {}", cell.ty);
            assert!(
                same(&broadcast.snapshot().0, &cell.first),
                "{engine} {}: the pull published",
                cell.ty
            );
        }
    }
}

/// A cell a host makes, with its type stated, attaches to a `shared`
/// binding of that type and to no other, with one error on every
/// engine. Attached, it is the binding's register: the kernel reads
/// what the cell holds, a second kernel attached to it reads the same,
/// and a host's publication reaches both.
///
/// A publication of a value of another type, and of a carrier outside
/// a narrow type's range, is refused with the errors a typed write
/// gives, and the cell keeps its value and its revision.
#[test]
fn a_host_made_cell_attaches_only_to_a_binding_of_its_type() {
    let types = cell_types();
    for engine in engines() {
        for binding in &types {
            let src = shared_of(binding);
            let Some(mut k) = build(&src, engine) else {
                continue;
            };
            let mut second = build(&src, engine).expect("the mode exists");
            k.set_inputs(&[0]);
            second.set_inputs(&[0]);
            for made in &types {
                let what = format!("{engine}: a {} cell on a {} binding", made.ty, binding.ty);
                let cell = SharedCellInner::standalone("t", made.ty, made.second.clone())
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(cell.port_type(), made.ty, "{what}");
                let attached = k.attach_shared_cell("t", cell.clone());
                if made.ty != binding.ty {
                    assert_eq!(
                        attached,
                        Err(SharedCellError::CellType {
                            name: "t".into(),
                            declared: binding.ty,
                            cell: made.ty,
                        }),
                        "{what}"
                    );
                    // The binding keeps the register it had.
                    assert!(
                        !std::sync::Arc::ptr_eq(&k.shared_cells()[0].cell, &cell),
                        "{what}: a refused cell was attached"
                    );
                    continue;
                }
                attached.unwrap_or_else(|e| panic!("{what}: {e}"));
                second
                    .attach_shared_cell("t", cell.clone())
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(same(&k.pull("t"), &made.second), "{what}: read");
                assert!(same(&second.pull("t"), &made.second), "{what}: read");

                // A value of another type, and one outside the range.
                let before = cell.snapshot();
                assert_eq!(
                    cell.publish("t", made.other.clone()),
                    Err(refusal(made.ty, &made.other, false)),
                    "{what}"
                );
                if let Some(outside) = &made.outside {
                    assert_eq!(
                        cell.publish("t", outside.clone()),
                        Err(refusal(made.ty, outside, true)),
                        "{what}"
                    );
                }
                let after = cell.snapshot();
                assert!(same(&before.0, &after.0), "{what}: the value moved");
                assert_eq!(before.1, after.1, "{what}: the revision moved");
                assert_eq!(cell.revision(), before.1, "{what}");
                assert!(same(&k.pull("t"), &made.second), "{what}: after a refusal");

                // A value of the type is published, counted once, and
                // read by every holder.
                assert_eq!(
                    cell.publish("t", made.first.clone()),
                    Ok(before.1 + 1),
                    "{what}"
                );
                assert!(same(&k.pull("t"), &made.first), "{what}: published");
                assert!(same(&second.pull("t"), &made.first), "{what}: published");
                // And a holder's own write is what the cell holds.
                k.set_input("t", made.second.clone())
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(same(&cell.snapshot().0, &made.second), "{what}: written");
                assert!(same(&second.pull("t"), &made.second), "{what}: written");
            }
        }
    }
}

/// A cell made holding a value its type does not admit is not made.
#[test]
fn a_cell_is_not_made_holding_what_its_type_refuses() {
    for made in cell_types() {
        assert_eq!(
            SharedCellInner::standalone("t", made.ty, made.other.clone()).map(|_| ()),
            Err(refusal(made.ty, &made.other, false)),
            "{}",
            made.ty
        );
        if let Some(outside) = &made.outside {
            assert_eq!(
                SharedCellInner::standalone("t", made.ty, outside.clone()).map(|_| ()),
                Err(refusal(made.ty, outside, true)),
                "{}",
                made.ty
            );
        }
        // `None` is the unset register of any type.
        let unset = SharedCellInner::standalone("t", made.ty, Value::None).expect("unset");
        assert_eq!(unset.snapshot(), (Value::None, 0), "{}", made.ty);
    }
}

/// Two `shared` bindings of different types are not joined, in either
/// direction and on every pair of engines: each kernel keeps its own
/// register, and a write on one is not read by the other. Two of one
/// type are joined across engines.
#[test]
fn two_shared_bindings_of_different_types_are_not_joined() {
    let types = cell_types();
    let narrow = types.iter().find(|c| c.ty == PortType::U8).expect("u8");
    let wide = types.iter().find(|c| c.ty == PortType::U16).expect("u16");
    let text = types.iter().find(|c| c.ty == PortType::Str).expect("str");
    for engine_a in pairing_engines() {
        for engine_b in pairing_engines() {
            let pair = format!("{engine_a} with {engine_b}");
            for (a, b) in [(narrow, wide), (wide, narrow), (wide, text), (text, narrow)] {
                let mut ka = build(&shared_of(a), engine_a).expect("builds");
                let mut kb = build(&shared_of(b), engine_b).expect("builds");
                ka.set_inputs(&[0]);
                kb.set_inputs(&[0]);
                let cell = ka.shared_cells()[0].cell.clone();
                assert_eq!(
                    kb.attach_shared_cell("t", cell),
                    Err(SharedCellError::CellType {
                        name: "t".into(),
                        declared: b.ty,
                        cell: a.ty,
                    }),
                    "{pair}: {} onto {}",
                    a.ty,
                    b.ty
                );
                ka.set_input("t", a.second.clone()).expect("its own type");
                assert!(same(&ka.pull("t"), &a.second), "{pair}");
                assert!(
                    same(&kb.pull("t"), &b.first),
                    "{pair}: a refused join shares nothing"
                );
            }
            // The same type joins, and both read one register.
            let mut ka = build(&shared_of(narrow), engine_a).expect("builds");
            let mut kb = build(&shared_of(narrow), engine_b).expect("builds");
            ka.set_inputs(&[0]);
            kb.set_inputs(&[0]);
            kb.attach_shared_cell("t", ka.shared_cells()[0].cell.clone())
                .unwrap_or_else(|e| panic!("{pair}: {e}"));
            ka.set_input("t", narrow.second.clone()).expect("a u8");
            assert!(same(&kb.pull("t"), &narrow.second), "{pair}: joined");
            // A value outside the type is refused on whichever kernel
            // writes it, and the register keeps what it held.
            for k in [&mut ka, &mut kb] {
                let outside = narrow.outside.clone().expect("u8 has a range");
                assert_eq!(
                    k.set_input("t", outside.clone()),
                    Err(refusal(PortType::U8, &outside, true)),
                    "{pair}"
                );
            }
            assert!(same(&ka.pull("t"), &narrow.second), "{pair}");
        }
    }
}

/// A child whose input `name` is declared `input` and whose `out` reads
/// it.
fn reader_of(name: &str, input: PortType) -> String {
    format!("input cycle: u64\nextern {name}: {input}\nout := {name}\n")
}

/// A binder attaches a parent's cell to a child's input by one rule on
/// every pair of engines, for the cell of a `shared` binding and for
/// the broadcast cell of a computed output: the input's own type, or an
/// integer type every value of which the input reads as the same
/// number. Every other cell is refused with `FromParent`, naming the
/// input's type and the cell's, where before only a narrow input
/// refused anything.
///
/// A bound child reads what the parent writes, in its input type's one
/// form: a signed input reads an unsigned cell's value as an `i64`, on
/// every engine. A write through the
/// child's input bound to the parent's register is held to the cell's
/// type, and one bound to the parent's computed output is refused
/// whatever the value: only the parent's pulls write that cell.
fn a_binder_attaches_a_cell_by_type(parent_engines: &[Engine]) {
    let types = cell_types();
    for &parent_engine in parent_engines {
        for child_engine in pairing_engines() {
            let pair = format!("{parent_engine} → {child_engine}");
            for made in &types {
                // The parent's `shared` binding, and an output computed
                // from it, of the same type.
                let parent_src = format!("{}total := t\n", shared_of(made));
                let mut parent = build(&parent_src, parent_engine).expect("builds");
                parent.set_inputs(&[0]);
                for input in &types {
                    for name in ["t", "total"] {
                        let what = format!(
                            "{pair}: the {} cell of `{name}` on a {} input",
                            made.ty, input.ty
                        );
                        let child =
                            build(&reader_of(name, input.ty), child_engine).expect("builds");
                        let bound = bind_under(parent.as_ref(), child.into_program(), &[]);
                        if !binds(made.ty, input.ty) {
                            match bound {
                                Err(KernelError::Write(e)) => assert_eq!(
                                    e,
                                    WriteError::FromParent {
                                        slot: name.into(),
                                        expected: input.ty,
                                        got: made.ty,
                                    },
                                    "{what}"
                                ),
                                Err(e) => panic!("{what}: {e}"),
                                Ok(_) => panic!("{what}: bound"),
                            }
                            continue;
                        }
                        let mut child = bound.unwrap_or_else(|e| panic!("{what}: {e}"));
                        child.set_inputs(&[0]);
                        // Live: each of the parent's values is read.
                        for value in [&made.second, &made.first] {
                            parent
                                .set_input("t", value.clone())
                                .unwrap_or_else(|e| panic!("{what}: {e}"));
                            let published = parent.pull(name);
                            assert!(same(&published, value), "{what}: the parent");
                            let read = child.pull("out");
                            assert!(same(&read, value), "{what}: read {read:?} of {value:?}");
                            // Read in the input type's one form, so an
                            // untyped reader sees one value on every
                            // engine.
                            assert_eq!(read, held_by(value, input.ty), "{what}: its form");
                        }
                        // A write through the child's input is a write to
                        // the parent's register, held to the cell's type;
                        // the parent's computed output is not written.
                        if name == "total" {
                            assert_eq!(
                                child.set_input(name, made.first.clone()),
                                Err(WriteError::ReadOnly { slot: name.into() }),
                                "{what}: a write to the parent's output"
                            );
                        }
                        if let Some(outside) = &made.outside {
                            let mut expected = refusal(made.ty, outside, true);
                            if name == "total" {
                                expected = WriteError::ReadOnly { slot: name.into() };
                            }
                            if let WriteError::OutOfRange { slot, .. } = &mut expected {
                                *slot = name.into();
                            }
                            assert_eq!(
                                child.set_input(name, outside.clone()),
                                Err(expected),
                                "{what}: a write past the cell's type"
                            );
                            assert!(same(&parent.pull("t"), &made.first), "{what}");
                        }
                    }
                }
            }
        }
    }
}

/// Split by the parent's engine so the pairs run in parallel.
#[test]
fn a_binder_attaches_a_cell_by_type_under_the_interpreter() {
    let engines: Vec<Engine> = pairing_engines()
        .into_iter()
        .filter(|e| matches!(e, Engine::Interpreter(_)))
        .collect();
    a_binder_attaches_a_cell_by_type(&engines);
}

#[test]
fn a_binder_attaches_a_cell_by_type_under_the_closure_tier() {
    let engines: Vec<Engine> = pairing_engines()
        .into_iter()
        .filter(|e| matches!(e, Engine::Closures(_)))
        .collect();
    a_binder_attaches_a_cell_by_type(&engines);
}

#[test]
fn a_binder_attaches_a_cell_by_type_under_native() {
    let engines: Vec<Engine> = pairing_engines()
        .into_iter()
        .filter(|e| matches!(e, Engine::Native(_)))
        .collect();
    a_binder_attaches_a_cell_by_type(&engines);
}

#[test]
fn a_binder_attaches_a_cell_by_type_under_pure_native() {
    let engines: Vec<Engine> = pairing_engines()
        .into_iter()
        .filter(|e| matches!(e, Engine::PureNative(_)))
        .collect();
    a_binder_attaches_a_cell_by_type(&engines);
}

/// A converted (`dyn`) input takes a cell of any type, and the cell
/// keeps its own: the entry a kernel reports for a cell bound to its
/// `dyn` slot names the cell's type, so a grandchild whose input has
/// that type binds to it through the converted slot, on every pair of
/// engines, and reads the root's writes. A write through the `dyn`
/// input is held to the cell's type, not taken as a `dyn` slot takes
/// any value.
#[test]
fn a_cell_keeps_its_type_through_a_converted_slot() {
    let types = cell_types();
    let narrow = types.iter().find(|c| c.ty == PortType::U8).expect("u8");
    let widen = boundary_adapter(PortType::U8, PortType::U64)
        .expect("the catalog widens u8")
        .meta()
        .name
        .clone();
    let mid_src = format!("input cycle: u64\nextern t: dyn\nseen := {widen}(t)\n");
    let leaf_src = format!("input cycle: u64\nextern t: u8\nout := {widen}(t)\n");
    for root_engine in pairing_engines() {
        let mut root = build(&shared_of(narrow), root_engine).expect("builds");
        root.set_inputs(&[0]);
        for mid_engine in pairing_engines() {
            for leaf_engine in pairing_engines() {
                let chain = format!("{root_engine} → {mid_engine} → {leaf_engine}");
                let mid = build(&mid_src, mid_engine).expect("builds");
                let mut mid = bind_under(root.as_ref(), mid.into_program(), &[])
                    .unwrap_or_else(|e| panic!("{chain}: {e}"));
                mid.set_inputs(&[0]);
                let carried: Vec<_> = mid
                    .cells_in_scope()
                    .into_iter()
                    .filter(|c| c.name == "t")
                    .collect();
                assert_eq!(carried.len(), 1, "{chain}");
                assert_eq!(
                    carried[0].port_type(),
                    PortType::U8,
                    "{chain}: the cell's type through a dyn slot"
                );
                assert!(
                    std::sync::Arc::ptr_eq(&carried[0].cell, &root.shared_cells()[0].cell),
                    "{chain}: the root's own cell"
                );

                let leaf = build(&leaf_src, leaf_engine).expect("builds");
                let mut leaf = bind_under(mid.as_ref(), leaf.into_program(), &[])
                    .unwrap_or_else(|e| panic!("{chain}: {e}"));
                leaf.set_inputs(&[0]);
                for value in [200u64, 7] {
                    root.set_input("t", Value::U64(value)).expect("a u8");
                    assert_eq!(mid.pull("seen"), Value::U64(value), "{chain}: mid");
                    assert_eq!(leaf.pull("out"), Value::U64(value), "{chain}: leaf");
                }

                // The `dyn` slot is the root's `u8` register.
                assert_eq!(
                    mid.set_input("t", Value::Str("no".into())),
                    Err(refusal(PortType::U8, &Value::Str("no".into()), false)),
                    "{chain}: text through a dyn slot into a u8 cell"
                );
                assert_eq!(
                    mid.set_input("t", Value::U64(256)),
                    Err(refusal(PortType::U8, &Value::U64(256), true)),
                    "{chain}: 256 through a dyn slot into a u8 cell"
                );
                assert_eq!(root.pull("t"), Value::U64(7), "{chain}");
                mid.set_input("t", Value::U64(9)).expect("a u8");
                assert_eq!(root.pull("t"), Value::U64(9), "{chain}: written through");
                assert_eq!(leaf.pull("out"), Value::U64(9), "{chain}: and read below");
                root.set_input("t", Value::U64(7)).expect("a u8");
            }
        }
    }
}

/// A result binding that writes through a parent's narrow cell commits
/// into it on every pair of engines: the value its expression produces
/// is a `u64` or `i64` carrier, a stored form of the narrow type, and
/// is held to the type's range as every other write is. Before, the
/// commit compared the carrier's own type with the cell's and refused
/// every value with `WriteThroughError::CellType`.
#[test]
fn a_write_through_commits_into_a_narrow_cell() {
    let name = |from: PortType, to: PortType| {
        boundary_adapter(from, to)
            .unwrap_or_else(|| panic!("the catalog converts {from} to {to}"))
            .meta()
            .name
            .clone()
    };
    // The cell's type, its start, the result binding, and what the
    // register holds after one commit.
    let cases = [
        (
            PortType::U8,
            format!("{}(7)", name(PortType::U64, PortType::U8)),
            format!(
                "t := {}(u64_add({}(t), 5))\n",
                name(PortType::U64, PortType::U8),
                name(PortType::U8, PortType::U64)
            ),
            Value::U64(12),
        ),
        (
            PortType::I16,
            format!("{}(7)", name(PortType::U64, PortType::I16)),
            format!(
                "t := {}(u64_add({}({}(t)), 5))\n",
                name(PortType::U64, PortType::I16),
                name(PortType::I64, PortType::U64),
                name(PortType::I16, PortType::I64)
            ),
            Value::I64(12),
        ),
    ];
    for parent_engine in pairing_engines() {
        for child_engine in pairing_engines() {
            for (ty, start, result, after) in &cases {
                let pair = format!("{parent_engine} → {child_engine} {ty}");
                let mut root = build(
                    &format!("input cycle: u64\nshared t := {start}\n"),
                    parent_engine,
                )
                .expect("builds");
                root.set_inputs(&[0]);
                let mut b = SubcontextBuilder::under(root.as_ref());
                b.context(SourceContext::new("op"));
                b.body(BodyFragment::PolydatSource(
                    "input cycle: u64\n".to_string(),
                ));
                b.add_result_bindings(result)
                    .unwrap_or_else(|e| panic!("{pair}: {e:?}"));
                let op = b.finalize().unwrap_or_else(|e| panic!("{pair}: {e:?}"));
                let mut child = op
                    .instantiate_under(root.as_ref(), child_engine, &[])
                    .unwrap_or_else(|e| panic!("{pair}: {e}"));
                assert_eq!(child.input_port_type("t"), Some(*ty), "{pair}");
                child.set_inputs(&[0]);
                child
                    .commit_write_throughs()
                    .unwrap_or_else(|e| panic!("{pair}: {e}"));
                assert!(same(&root.pull("t"), after), "{pair}: {:?}", root.pull("t"));
                // A second commit reads the first's value and writes
                // again.
                child
                    .commit_write_throughs()
                    .unwrap_or_else(|e| panic!("{pair}: {e}"));
                let twice = match after {
                    Value::U64(n) => Value::U64(n + 5),
                    Value::I64(n) => Value::I64(n + 5),
                    other => other.clone(),
                };
                assert!(
                    same(&root.pull("t"), &twice),
                    "{pair}: {:?}",
                    root.pull("t")
                );
                // The write-through extern is the narrow register: a
                // write past its range is the typed write's refusal.
                let outside = Value::U64(70_000);
                assert_eq!(
                    child.set_input("t", outside.clone()),
                    Err(refusal(*ty, &outside, true)),
                    "{pair}"
                );
            }
        }
    }
}

/// The interpreter's raw state writes a slot's own register with no
/// check, and a cell is not its own: a raw write of a value the cell's
/// type refuses does not reach the cell.
#[test]
fn a_raw_state_write_does_not_reach_a_cell_past_its_type() {
    let types = cell_types();
    let narrow = types.iter().find(|c| c.ty == PortType::U8).expect("u8");
    let mut k = build(&shared_of(narrow), Engine::Interpreter(JitMode::Off)).expect("builds");
    let cell = k.shared_cells()[0].cell.clone();
    let before = cell.snapshot();
    let interpreter = k.as_interpreter_mut().expect("the interpreter");
    let idx = interpreter.program().find_input("t").expect("t");
    interpreter.state().set_input(idx, Value::U64(200));
    assert_eq!(cell.snapshot(), (Value::U64(200), before.1 + 1));
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        interpreter.state().set_input(idx, Value::U64(256));
    }));
    let text = refused
        .expect_err("a raw write past the cell's type")
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default();
    assert!(text.contains("256 exceeds u8::MAX"), "{text}");
    assert_eq!(cell.snapshot(), (Value::U64(200), before.1 + 1));
}

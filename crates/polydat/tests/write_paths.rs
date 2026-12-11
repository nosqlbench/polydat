// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The write paths of a kernel agree on every engine and in every
//! provenance mode: the slot surface and the `Kernel` trait mixed on
//! one kernel (engines.md §3.5, §4.2), a reset (a put of each default),
//! the stored form of a value a slot admits, a cursor write, and a
//! binder that refuses a copy.

use polydat::ast::{Bits128, RegLanes, Value};
use polydat::compile::{SlotKernel, SlotReader};
use polydat::dsl::compile::{CompileOptions, InputVariance, compile, compile_to_assembler};
use polydat::iteration::cursor_partition::whole_extent_partition;
use polydat::kernel::WriteError;
use polydat::{Engine, JitMode, Kernel, Provenance};

/// Every engine in every provenance mode it builds (engines.md §4).
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    all.extend(compiled());
    all
}

/// Every compiled kernel type: the closure tier's four, native's three,
/// and pure native's two.
fn compiled() -> Vec<Engine> {
    let mut all = Vec::new();
    for mode in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(mode));
    }
    for mode in [Provenance::Raw, Provenance::Pull, Provenance::PushPull] {
        all.push(Engine::Native(mode));
    }
    if cfg!(feature = "jit") {
        for mode in [Provenance::Raw, Provenance::PushPull] {
            all.push(Engine::PureNative(mode));
        }
    }
    all
}

fn build(source: &str, engine: Engine) -> Box<dyn Kernel> {
    compile(source, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine} builds: {e}"))
}

fn slots(source: &str, engine: Engine) -> Box<dyn SlotKernel> {
    compile_to_assembler(source, &CompileOptions::default())
        .expect("assembles")
        .compile_slots(engine)
        .unwrap_or_else(|e| panic!("{engine} builds: {e}"))
}

// ── The slot surface and the trait on one kernel (W2) ─────────────

const TWO: &str = "input a: u64\ninput b: u64\nextern e: u64 = 0\n\
                   ya := a + 100\nza := a * 2\nyb := b + 1000\nye := e + a\n";

/// A put through the trait between two slot reads is a change the
/// second sees: the guard counts every put since the last evaluation,
/// however it was made.
#[test]
fn a_trait_put_between_slot_reads_is_seen() {
    for engine in compiled() {
        let mut k = slots(TWO, engine);
        let mut ya = SlotReader::bind(k.as_mut(), &["ya"]).expect("ya");
        assert_eq!(ya.eval_for(&[1, 2], 0), 101, "{engine}");
        let mut drive =
            polydat::kernel::Assigner::bind(ya.kernel() as &mut dyn Kernel, &["a"], &[], &[])
                .expect("a");
        drive.put_at(0, 5);
        drop(drive);
        assert_eq!(ya.eval_for(&[], 0), 105, "{engine}: the put is seen");
        ya.kernel().put_coordinates(&[6, 2]);
        assert_eq!(
            ya.eval_for(&[], 0),
            106,
            "{engine}: put_coordinates is seen"
        );
    }
}

/// A slot read that evaluates one output's cone leaves the other
/// outputs of a coordinate it put to be recomputed by the next read.
#[test]
fn a_slot_put_is_counted_until_what_reads_it_is_read() {
    for engine in compiled() {
        let mut k = slots(TWO, engine);
        let mut reads = SlotReader::bind(k.as_mut(), &["ya", "za"]).expect("ya, za");
        reads.eval_coords(&[1, 2]);
        assert_eq!(reads.eval_for(&[5], 0), 105, "{engine}");
        assert_eq!(reads.eval_for(&[], 1), 10, "{engine}: za reads the put a");
    }
}

/// A coordinate written by the slot surface is a put applied at once:
/// the pending record holds it, so the trait neither reports nor
/// applies the value it replaced.
#[test]
fn a_slot_write_supersedes_a_pending_put() {
    for engine in compiled() {
        let mut k = slots(TWO, engine);
        k.put_coordinates(&[1, 2]);
        k.eval_coords(&[7]);
        assert_eq!(k.input_value("a"), Some(Value::U64(7)), "{engine}");
        assert_eq!(k.input_value("b"), Some(Value::U64(2)), "{engine}");
        k.set_input("e", Value::U64(3)).expect("e");
        assert_eq!(k.pull("ya"), Value::U64(107), "{engine}: a stays 7");
        assert_eq!(k.pull("yb"), Value::U64(1002), "{engine}: b was put");
        assert_eq!(k.pull("ye"), Value::U64(10), "{engine}");
        let mut ya = SlotReader::bind(k.as_mut(), &["ya"]).expect("ya");
        assert_eq!(ya.eval_for(&[8], 0), 108, "{engine}");
        drop(ya);
        assert_eq!(k.input_value("a"), Some(Value::U64(8)), "{engine}");
        k.set_input("e", Value::U64(4)).expect("e");
        assert_eq!(k.pull("ya"), Value::U64(108), "{engine}: a stays 8");
    }
}

/// A slot read the guard answers from the cache still puts the
/// coordinates it was given: a trait read of another output sees them.
#[test]
fn a_guarded_slot_read_leaves_its_put_for_the_trait() {
    for engine in compiled() {
        let mut k = slots(TWO, engine);
        k.eval_coords(&[1, 2]);
        let mut ya = SlotReader::bind(k.as_mut(), &["ya"]).expect("ya");
        assert_eq!(ya.eval_for(&[1, 9], 0), 101, "{engine}");
        drop(ya);
        assert_eq!(k.pull("yb"), Value::U64(1009), "{engine}");
        assert_eq!(k.output_value("yb"), Value::U64(1009), "{engine}");
    }
}

/// An extern written before the first slot read is seen by it.
#[test]
fn the_first_slot_read_evaluates() {
    for engine in compiled() {
        let mut k = slots(TWO, engine);
        let mut ye = SlotReader::bind(k.as_mut(), &["ye"]).expect("ye");
        ye.kernel().set_input("e", Value::U64(40)).expect("e");
        assert_eq!(ye.eval_for(&[2], 0), 42, "{engine}");
        ye.kernel().set_input("e", Value::U64(50)).expect("e");
        assert_eq!(ye.eval_for(&[], 0), 52, "{engine}");
    }
}

// ── A reset is a put of each default (W3) ─────────────────────────

const RESET: &str = "input cycle: u64\nextern e: u64 = 7\nextern t: str = \"x\"\n\
                     const c := e + 1\n\
                     s := emit_row(\"map\", \"ze\", e)\nout := c\n";

/// A reset writes every extern's default, whatever it holds: an extern
/// already at its default is put as `set_input(default)` puts it, so
/// what reads it runs again.
#[test]
fn a_reset_puts_an_extern_at_its_default() {
    for engine in engines() {
        let mut k = build(RESET, engine);
        let _ = polydat::library::emit::take_rows();
        k.pull("s");
        assert_eq!(polydat::library::emit::take_rows().len(), 1, "{engine}");
        k.pull("s");
        assert_eq!(polydat::library::emit::take_rows().len(), 0, "{engine}");
        k.set_input("e", Value::U64(7)).expect("e");
        k.pull("s");
        assert_eq!(
            polydat::library::emit::take_rows().len(),
            1,
            "{engine}: set_input(default) puts"
        );
        k.reset_inputs();
        k.pull("s");
        assert_eq!(
            polydat::library::emit::take_rows().len(),
            1,
            "{engine}: a reset puts the default"
        );
    }
}

/// A const is fixed until `init`: a reset leaves its slot as it is on
/// every engine.
#[test]
fn a_reset_leaves_a_const_as_it_is() {
    for engine in engines() {
        let mut k = build(RESET, engine);
        assert_eq!(k.pull("out"), Value::U64(8), "{engine}");
        k.set_input("e", Value::U64(10)).expect("e");
        k.init().expect("init");
        assert_eq!(k.pull("out"), Value::U64(11), "{engine}");
        k.set_input("t", Value::Str("y".into())).expect("t");
        k.reset_inputs();
        assert_eq!(k.input_value("e"), Some(Value::U64(7)), "{engine}");
        assert_eq!(k.input_value("t"), Some(Value::Str("x".into())), "{engine}");
        assert_eq!(k.pull("out"), Value::U64(11), "{engine}: the const stays");
        k.init().expect("init");
        assert_eq!(k.pull("out"), Value::U64(8), "{engine}: init recomputes");
    }
}

// ── What a slot holds is one shape per type (W4) ──────────────────

const BIG: &str = "input cycle: u64\nextern big: i64\n\
                   v := big\nt := \"{big}\"\nj := to_json(big)\n";

/// `u64` storage written to a signed extern is held as the signed
/// carrier on every engine, so an untyped reader (a passthrough, a
/// string's interpolation, `to_json`) reads what it reads of the same
/// number written as an `i64`, on every engine alike.
#[test]
fn a_signed_slot_holds_its_carrier() {
    let mut first: Option<(Value, Value)> = None;
    for engine in engines() {
        let mut k = build(BIG, engine);
        k.set_input("big", Value::I64(-1)).expect("big");
        let read = (k.pull("t"), k.pull("j"));
        assert_eq!(read.0, Value::Str("-1".into()), "{engine}: interpolated");
        k.set_input("big", Value::U64(u64::MAX)).expect("big");
        assert_eq!(k.input_value("big"), Some(Value::I64(-1)), "{engine}");
        assert_eq!(k.pull("v"), Value::I64(-1), "{engine}");
        assert_eq!((k.pull("t"), k.pull("j")), read, "{engine}");
        let first = first.get_or_insert_with(|| read.clone());
        assert_eq!(&read, first, "{engine}: as the interpreter reads it");
    }
}

/// A register word written under another lane view is held under the
/// slot's, on every engine that carries a register extern (the compiled
/// engines refuse one at the build).
#[test]
fn a_register_slot_holds_its_lane_view() {
    let word = Bits128([1, 2]);
    for engine in engines() {
        let Ok(mut k) = compile(
            "input cycle: u64\nextern r: reg_i32x4\nrr := r\n",
            &CompileOptions::default().engine(engine),
        ) else {
            assert!(!matches!(engine, Engine::Interpreter(_)), "{engine} builds");
            continue;
        };
        k.set_input("r", Value::Reg128(word, RegLanes::Raw))
            .expect("r");
        let held = Value::Reg128(word, RegLanes::I32x4);
        assert_eq!(k.input_value("r"), Some(held.clone()), "{engine}");
        assert_eq!(k.pull("rr"), held, "{engine}");
    }
}

/// A binder's copy into a signed input is held as the carrier too.
#[test]
fn a_copy_into_a_signed_slot_holds_its_carrier() {
    for engine in engines() {
        let parent = build(
            "input cycle: u64\nextern big: u64 = 18446744073709551615\n",
            engine,
        );
        let child_program =
            build("input cycle: u64\nextern big: i64\nv := big\n", engine).into_program();
        let mut child =
            polydat::kernel::bind_under(parent.as_ref(), child_program, &[]).expect("binds");
        assert_eq!(child.input_value("big"), Some(Value::I64(-1)), "{engine}");
        assert_eq!(child.pull("v"), Value::I64(-1), "{engine}");
    }
}

// ── A cursor write needs a declared cursor (W5) ───────────────────

/// Inputs named like a cursor's are not a cursor: `set_cursor` refuses
/// the name on every engine, and writes nothing.
#[test]
fn set_cursor_needs_a_declared_cursor() {
    let source = "input cycle: u64\nextern foo__cursor: str = \"s\"\n\
                  extern foo__cursor__start_pct: u64 = 0\n\
                  out := \"{foo__cursor}/{foo__cursor__start_pct}\"\n";
    for engine in engines() {
        let mut k = build(source, engine);
        let err = k
            .set_cursor("foo", &whole_extent_partition(10))
            .expect_err("no cursor named foo");
        assert!(
            matches!(&err, WriteError::UnknownWire { name: key, .. } if key == "foo"),
            "{engine}: {err:?}"
        );
        assert_eq!(
            k.input_value("foo__cursor"),
            Some(Value::Str("s".into())),
            "{engine}"
        );
    }
}

// ── The interpreter writes only the coordinates (W7b) ─────────────

/// The interpreter's kernel writes the coordinates of a flat list and
/// no further: a value past them would land in an extern, so a list
/// longer than the coordinates is refused before anything is written,
/// as on every engine. (`polydat-core`'s own tests hold the
/// provenance-scan state it is measured against to writing the
/// coordinates alone.)
#[test]
fn raw_state_writes_only_coordinates() {
    let source = "input a: u64\nextern e: u64 = 7\nout := e\n";
    let mut k = polydat::dsl::compile_interpreter(source, &polydat::dsl::CompileOptions::default())
        .expect("builds");
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        k.put_coordinates(&[1, 2]);
    }));
    assert!(refused.is_err(), "a list longer than the coordinates");
    assert_eq!(Kernel::input_value(&k, "a"), Some(Value::U64(0)));
    assert_eq!(Kernel::input_value(&k, "e"), Some(Value::U64(7)));
    k.put_coordinates(&[1]);
    assert_eq!(Kernel::input_value(&k, "a"), Some(Value::U64(1)));
    assert_eq!(k.pull_ref("out"), &Value::U64(7));
}

// ── A const's fallback reads through its input's converter (W7f) ──

/// A const whose expression is `None` falls back to the value its
/// input's readers read: under `Warn` and `Info` an opened input holds
/// the parent's text as written, and the fallback is its converted
/// value, as under `Fixed`, where the binder converted it. Pure native
/// carries no `None`, so it builds no kernel whose const has none.
#[test]
fn a_const_fallback_reads_through_the_converter() {
    let parent_src = "input cycle: u64\nconst limit := \"10\"\n";
    let child_src =
        "input cycle: u64\nextern gate: u64\nconst limit := gate + 1\nout := limit + 1\n";
    for variance in [
        InputVariance::Fixed,
        InputVariance::Warn,
        InputVariance::Info,
    ] {
        let options = CompileOptions::default().input_variance(variance);
        for engine in engines() {
            if matches!(engine, Engine::PureNative(_)) {
                continue;
            }
            let parent = build(parent_src, engine);
            let child = compile(child_src, &options.clone().engine(engine))
                .unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"));
            let mut child = polydat::kernel::bind_under(parent.as_ref(), child.into_program(), &[])
                .unwrap_or_else(|e| panic!("{engine} {variance:?}: {e}"));
            assert_eq!(child.pull("out"), Value::U64(11), "{engine} {variance:?}");
        }
    }
}

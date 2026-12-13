// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Reading a fixed set of outputs through an `Accessor`, or through an
//! `Assigner` that carries one, on every engine and in every
//! provenance mode (engines.md §3.5): the values are those `pull`
//! returns by name, and a read of the set is **one read**
//! (runtime_model.md, Terms, "Read"). A step two of the outputs share
//! runs once in it, a volatile step included, where pulling the two
//! one after the other is two reads; an output outside the set is not
//! evaluated; and a node that fails is attributed as a pull attributes
//! it and leaves the kernel and the accessor usable.
//!
//! Runs are counted with `emit_row`, a side channel that pushes one
//! row per run onto a thread-local buffer.

use polydat::ast::{PortType, SliceArc, Value};
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::kernel::{Accessor, Assigner, ReadError};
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

/// The rows emitted on this thread since the last call, each named by
/// the column it carries, sorted.
fn rows() -> Vec<String> {
    let mut columns: Vec<String> = polydat::library::emit::take_rows()
        .iter()
        .map(|row| {
            row.split('=')
                .next()
                .unwrap_or_else(|| panic!("a `name=value` row: {row}"))
                .to_string()
        })
        .collect();
    columns.sort();
    columns
}

fn build(source: &str, engine: Engine) -> Box<dyn Kernel> {
    let _ = rows();
    compile(source, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine} builds: {e}\n{source}"))
}

/// Scalars, a string, a vector and JSON, over two coordinates and two
/// externs.
const VALUES: &str = "input cycle: u64\ninput other: u64\n\
                      extern scale: u64 = 3\nextern v: vec_f32\n\
                      n := mod(hash(cycle), 1000)\n\
                      f := unit_interval(hash(n))\n\
                      m := other * scale\n\
                      s := \"n-{n}-{m}\"\n\
                      w := vec_add(v, v)\n\
                      j := to_json(n)\n";

/// The numeric part of [`VALUES`].
const NUMBERS: &str = "input cycle: u64\ninput other: u64\nextern scale: u64 = 3\n\
                       n := mod(hash(cycle), 1000)\n\
                       f := unit_interval(hash(n))\n\
                       m := other * scale\n\
                       t := n + m\n";

fn vector(seed: f32) -> Value {
    Value::VecF32(SliceArc::from_vec(vec![seed, seed + 0.5, -seed]))
}

/// One script of writes over a kernel of [`VALUES`] or [`NUMBERS`]:
/// both coordinates, one coordinate alone, an extern, and nothing.
fn script(k: &mut dyn Kernel, step: usize, vectors: bool) {
    match step {
        0 => {
            k.put_coordinates(&[1, 2]);
            if vectors {
                k.set_input("v", vector(1.0)).expect("v takes a vec_f32");
            }
        }
        1 => k.put_coordinates(&[7, 9]),
        2 => {
            Assigner::bind(&mut *k, &["other"], &[], &[])
                .expect("a coordinate")
                .put_at(0, 40);
        }
        3 => k
            .set_input("scale", Value::U64(5))
            .expect("scale takes a u64"),
        4 => {
            if vectors {
                k.set_input("v", vector(2.0)).expect("v takes a vec_f32");
            }
        }
        5 => {}
        _ => k.put_coordinates(&[8, 9]),
    }
}

/// What an accessor reads is what `pull` returns by name on a second
/// kernel of the same engine driven the same way, and what the
/// interpreter returns, for scalars, a string, a vector and JSON,
/// across coordinate puts and extern writes.
#[test]
fn an_accessor_reads_what_pull_returns_by_name() {
    for (source, names, vectors) in [
        (VALUES, &["s", "n", "w", "j", "f", "m"][..], true),
        (NUMBERS, &["t", "n", "f", "m"][..], false),
    ] {
        for engine in engines() {
            let mut read = build(source, engine);
            let mut pulled = build(source, engine);
            let mut reference = build(source, Engine::Interpreter(JitMode::Off));
            let mut accessor = Accessor::bind(read.as_mut(), names).expect("its outputs");
            assert_eq!(accessor.len(), names.len(), "{engine}");
            assert!(!accessor.is_empty(), "{engine}");
            let mut row: Vec<Value> = Vec::new();
            for step in 0..7 {
                script(accessor.kernel(), step, vectors);
                script(pulled.as_mut(), step, vectors);
                script(reference.as_mut(), step, vectors);
                accessor.pull_into(&mut row);
                assert_eq!(row.len(), names.len(), "{engine}: step {step}");
                for (position, name) in names.iter().enumerate() {
                    assert_eq!(
                        row[position],
                        pulled.pull(name),
                        "{engine}: step {step}: {name} against pull by name"
                    );
                    assert_eq!(
                        row[position],
                        reference.pull(name),
                        "{engine}: step {step}: {name} against the interpreter"
                    );
                    assert_eq!(
                        accessor.pull_at(position),
                        row[position],
                        "{engine}: step {step}: {name} read alone"
                    );
                }
            }
        }
    }
}

/// `output_names` lists the outputs the program names, on every engine
/// and in the same order: each binding, each member of a record, the
/// externs and the tile, and a binding the program wrote under a name
/// that reads as the compiler's (`__r`). It lists none of the outputs the
/// compiler made for a part of an expression (`h__anon_0`), a module's
/// body (`__mean_of_…`) or a fold's arguments, which it listed through
/// 0.14.0; such an output is still read by name.
#[test]
fn output_names_lists_only_what_the_program_names() {
    let src = "input cycle: u64\nextern e: u64 = 3\n\
               __r := add(e, 1)\n\
               p := stability([1.0, 2.0, 3.0], 0.1, 2)\n\
               m := mean_of(for i in 0..4, map: to_f64(_))\n\
               h := hash(hash(cycle) + e)\n\
               tile t : text := \"${h}\"\n";
    let want = build(src, Engine::Interpreter(JitMode::Off)).output_names();
    assert_eq!(
        want,
        ["cycle", "e", "__r", "p.level", "p.stable", "m", "h", "t"],
        "{want:?}"
    );
    for name in ["e", "__r", "p.level", "p.stable", "m", "h", "t"] {
        assert!(want.iter().any(|n| n == name), "{name} in {want:?}");
    }
    assert!(
        want.iter()
            .all(|n| !n.contains("__anon_") && (n == "__r" || !n.starts_with("__"))),
        "{want:?}"
    );
    for engine in engines() {
        let mut k = build(src, engine);
        assert_eq!(k.output_names(), want, "{engine}");
        k.put_coordinates(&[4]);
        assert_eq!(k.pull("__r"), Value::U64(4), "{engine}");
    }
    // The intermediate `hash(cycle) + 1` of `h` is not listed, and is
    // read by its name as `g`, which binds the same expression, is.
    let nested = "input cycle: u64\nh := hash(hash(cycle) + 1)\ng := hash(cycle) + 1\n";
    for engine in engines() {
        let mut k = build(nested, engine);
        assert_eq!(k.output_names(), ["cycle", "h", "g"], "{engine}");
        assert!(k.output("h__anon_0").is_ok(), "{engine}");
        k.put_coordinates(&[4]);
        let g = k.pull("g");
        assert_eq!(k.pull("h__anon_0"), g, "{engine}");
    }
}

/// An output is resolved once to a reference carrying its index and its
/// declared type; a name that is not an output is refused, by the
/// kernel, by an accessor and by an assigner, with an error that lists
/// the kernel's outputs.
#[test]
fn an_output_is_resolved_once_and_an_unknown_name_is_refused() {
    for engine in engines() {
        let mut k = build(NUMBERS, engine);
        let k = k.as_mut();
        k.put_coordinates(&[3, 4]);
        for name in ["n", "f", "m", "t"] {
            let output = k.output(name).expect("an output");
            assert!(
                k.output_names().iter().any(|n| n == name),
                "{engine}: {name} is listed"
            );
            assert_eq!(Some(output.port_type()), k.output_type(name), "{engine}");
            let by_position = polydat::kernel::Accessor::bind(&mut *k, &[name])
                .expect("an output")
                .pull_at(0);
            assert_eq!(by_position, k.pull(name), "{engine}: {name}");
        }
        assert_eq!(
            k.output("f").expect("an output").port_type(),
            PortType::F64,
            "{engine}"
        );

        let known = k.output_names();
        let want = ReadError::UnknownOutput {
            name: "nope".to_string(),
            known: known.clone(),
        };
        assert_eq!(k.output("nope"), Err(want.clone()), "{engine}");
        assert_eq!(
            Accessor::bind(&mut *k, &["n", "nope", "also_not"]).err(),
            Some(want.clone()),
            "{engine}: the first unknown name"
        );
        assert_eq!(
            Assigner::bind(&mut *k, &["cycle"], &[], &[])
                .expect("its inputs")
                .reading(&["nope"])
                .err(),
            Some(want.clone()),
            "{engine}"
        );
        let text = want.to_string();
        assert!(text.contains("'nope'"), "{engine}: {text}");
        for name in &known {
            assert!(
                text.contains(name.as_str()),
                "{engine}: {text} lacks {name}"
            );
        }
        // An input is not an output unless the program binds it as one.
        assert!(k.output("scale").is_err() || known.iter().any(|n| n == "scale"));
    }
}

/// A volatile step two outputs of a set share is evaluated once per
/// read of the set, at every read, written to or not; pulling the two
/// outputs one after the other is two reads, and evaluates it twice.
#[test]
fn a_volatile_step_shared_by_two_outputs_runs_once_per_set_read() {
    const SOURCE: &str = "input cycle: u64\n\
                          volatile t := emit_row(\"map\", \"t\", cycle)\n\
                          a := t + 1\nb := t + 2\n";
    for engine in engines() {
        let mut k = build(SOURCE, engine);
        let mut accessor = Accessor::bind(k.as_mut(), &["a", "b"]).expect("its outputs");
        let mut row = Vec::new();
        accessor.kernel().put_coordinates(&[1]);
        accessor.pull_into(&mut row);
        assert_eq!(rows(), ["t"], "{engine}: the first read of the set");
        accessor.pull_into(&mut row);
        assert_eq!(rows(), ["t"], "{engine}: a second read, nothing written");
        accessor.pull_into(&mut row);
        assert_eq!(rows(), ["t"], "{engine}: a third");
        accessor.kernel().put_coordinates(&[2]);
        accessor.pull_into(&mut row);
        assert_eq!(rows(), ["t"], "{engine}: a read after a put");
        assert_eq!(row.len(), 2, "{engine}");

        // The same output named twice is still one read.
        let mut twice = Accessor::bind(k.as_mut(), &["a", "a", "b"]).expect("its outputs");
        twice.pull_into(&mut row);
        assert_eq!(rows(), ["t"], "{engine}: an output named twice");
        assert_eq!(row.len(), 3, "{engine}");
        assert_eq!(row[0], row[1], "{engine}");

        // Two pulls are two reads.
        k.pull("a");
        k.pull("b");
        assert_eq!(rows(), ["t", "t"], "{engine}: two pulls");
        let mut accessor = Accessor::bind(k.as_mut(), &["a", "b"]).expect("its outputs");
        accessor.pull_at(0);
        accessor.pull_at(1);
        assert_eq!(rows(), ["t", "t"], "{engine}: two reads by position");
    }
}

/// A side channel that is not volatile, in the cones of two outputs of
/// a set, runs once at the read after a put and not at the next read;
/// the coordinates put are applied once.
#[test]
fn a_side_channel_in_the_union_runs_once_after_a_put() {
    const SOURCE: &str = "input cycle: u64\ninput other: u64\n\
                          x := emit_row(\"map\", \"x\", hash(cycle))\n\
                          y := emit_row(\"map\", \"y\", hash(other))\n\
                          a := x + 1\nb := x + y\n";
    for engine in engines() {
        let mut k = build(SOURCE, engine);
        let mut accessor = Accessor::bind(k.as_mut(), &["a", "b"]).expect("its outputs");
        let mut row = Vec::new();
        accessor.kernel().put_coordinates(&[1, 2]);
        accessor.pull_into(&mut row);
        assert_eq!(rows(), ["x", "y"], "{engine}: the first read");
        accessor.pull_into(&mut row);
        assert_eq!(rows(), [] as [&str; 0], "{engine}: read again");

        accessor.kernel().put_coordinates(&[3, 4]);
        accessor.pull_into(&mut row);
        assert_eq!(rows(), ["x", "y"], "{engine}: both put");
        accessor.pull_into(&mut row);
        assert_eq!(rows(), [] as [&str; 0], "{engine}: read again");

        Assigner::bind(accessor.kernel(), &["cycle"], &[], &[])
            .expect("a coordinate")
            .put_at(0, 5);
        accessor.pull_into(&mut row);
        assert_eq!(rows(), ["x"], "{engine}: cycle put alone");
        accessor.pull_into(&mut row);
        assert_eq!(rows(), [] as [&str; 0], "{engine}: read again");
    }
}

/// A read of a set evaluates the outputs of the set and no other: a
/// side channel in the cone of an output outside it does not run until
/// that output is read.
#[test]
fn an_output_outside_the_set_is_not_evaluated() {
    const SOURCE: &str = "input cycle: u64\ninput other: u64\n\
                          p := emit_row(\"map\", \"p\", hash(cycle))\n\
                          q := emit_row(\"map\", \"q\", hash(other))\n\
                          r := emit_row(\"map\", \"r\", hash(cycle + other))\n";
    for engine in engines() {
        let mut k = build(SOURCE, engine);

        // A set of one output.
        let mut one = Accessor::bind(k.as_mut(), &["p"]).expect("its output");
        let mut row = Vec::new();
        one.kernel().put_coordinates(&[1, 2]);
        one.pull_into(&mut row);
        assert_eq!(rows(), ["p"], "{engine}: a set of one");
        assert_eq!(row.len(), 1, "{engine}");

        // A set of two leaves the third.
        let mut two = Accessor::bind(k.as_mut(), &["r", "p"]).expect("its outputs");
        two.kernel().put_coordinates(&[3, 4]);
        two.pull_into(&mut row);
        assert_eq!(rows(), ["p", "r"], "{engine}: a set of two");
        k.pull("q");
        assert_eq!(rows(), ["q"], "{engine}: the output outside, pulled");

        // A set of every output.
        let names = k.output_names();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut all = Accessor::bind(k.as_mut(), &names).expect("every output");
        all.kernel().put_coordinates(&[5, 6]);
        all.pull_into(&mut row);
        assert_eq!(rows(), ["p", "q", "r"], "{engine}: every output");
        assert_eq!(row.len(), names.len(), "{engine}");
        all.pull_into(&mut row);
        assert_eq!(rows(), [] as [&str; 0], "{engine}: every output again");
        for (position, name) in names.iter().enumerate() {
            assert_eq!(row[position], k.pull(name), "{engine}: {name}");
        }
        assert_eq!(
            rows(),
            [] as [&str; 0],
            "{engine}: pulls of current outputs"
        );

        // A set of none reads nothing and runs nothing.
        let mut none = Accessor::bind(k.as_mut(), &[]).expect("no outputs");
        none.kernel().put_coordinates(&[7, 8]);
        none.pull_into(&mut row);
        assert!(row.is_empty() && none.is_empty(), "{engine}");
        assert_eq!(rows(), [] as [&str; 0], "{engine}: a set of none");
    }
}

fn payload_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "<non-string payload>".into())
}

/// A node that fails in the cone of one output of a set fails the read
/// of the set with the message a pull of that output raises, and the
/// kernel and the accessor are usable afterwards: after the next write
/// the set reads what a kernel that never failed reads.
#[test]
fn a_failing_node_is_attributed_and_the_accessor_stays_usable() {
    const SOURCE: &str = "input cycle: u64\n\
                          doubled := cycle * 2\n\
                          checked := assert_in_range(doubled, 0, 5)\n\
                          plain := hash(cycle)\n";
    for engine in engines() {
        let mut k = build(SOURCE, engine);
        let mut pulled = build(SOURCE, engine);
        let mut clean = build(SOURCE, engine);

        pulled.put_coordinates(&[10]);
        let by_pull = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pulled.pull("checked");
        }))
        .map_err(payload_text)
        .expect_err("the pull fails");

        let mut accessor =
            Accessor::bind(k.as_mut(), &["plain", "checked", "doubled"]).expect("its outputs");
        let mut row = Vec::new();
        accessor.kernel().put_coordinates(&[10]);
        let by_set = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            accessor.pull_into(&mut row);
        }))
        .map_err(payload_text)
        .expect_err("the read of the set fails");
        assert_eq!(
            by_set, by_pull,
            "{engine}: the set's failure against the pull's"
        );
        assert!(
            by_set.contains("↳ in 'checked' (assert_in_range) while evaluating"),
            "{engine}: {by_set}"
        );

        // Still failing while the input stands, and usable after a write.
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                accessor.pull_into(&mut row);
            }))
            .is_err(),
            "{engine}: the input still stands"
        );
        accessor.kernel().put_coordinates(&[2]);
        clean.put_coordinates(&[2]);
        accessor.pull_into(&mut row);
        assert_eq!(row.len(), 3, "{engine}");
        for (position, name) in ["plain", "checked", "doubled"].into_iter().enumerate() {
            assert_eq!(row[position], clean.pull(name), "{engine}: {name}");
        }
    }
}

/// An assigner that carries a set of outputs puts and reads through
/// one object: each cycle's read is one read of the set, of the values
/// the coordinates put give.
#[test]
fn an_assigner_puts_and_then_reads_its_set() {
    const SOURCE: &str = "input a: u64\ninput b: u64\ninput c: u64\nextern e: u64 = 7\n\
                          za := hash(a)\nzb := hash(b)\nzc := c + e\n\
                          sa := emit_row(\"map\", \"za\", za)\n\
                          sb := emit_row(\"map\", \"zb\", zb)\n\
                          sc := emit_row(\"map\", \"zc\", zc)\n\
                          both := sa + sc\n";
    for engine in engines() {
        let mut k = build(SOURCE, engine);
        let mut reference = build(SOURCE, Engine::Interpreter(JitMode::Off));
        reference.put_coordinates(&[0, 2, 0]);
        k.put_coordinates(&[0, 2, 0]);

        // With no outputs named, an assigner reads nothing.
        let mut plain = Assigner::bind(k.as_mut(), &["c", "a"], &[], &["e"]).expect("its inputs");
        let mut row = vec![Value::U64(1)];
        plain.pull_into(&mut row);
        assert!(row.is_empty() && plain.outputs().is_empty(), "{engine}");
        assert_eq!(rows(), [] as [&str; 0], "{engine}: nothing read");

        let mut drive = plain.reading(&["both", "zc", "za"]).expect("its outputs");
        assert_eq!(drive.outputs().len(), 3, "{engine}");
        assert_eq!(drive.coordinates().len(), 2, "{engine}");
        // The reference puts the same coordinates one at a time.
        let mut reference = Assigner::bind(reference, &["c", "a"], &[], &[]).expect("its inputs");
        for cycle in 1..4u64 {
            drive.put(&[cycle * 10, cycle]);
            reference.put_at(0, cycle * 10);
            reference.put_at(1, cycle);
            drive.pull_into(&mut row);
            assert_eq!(rows(), ["za", "zc"], "{engine}: cycle {cycle}: b not read");
            for (position, name) in ["both", "zc", "za"].into_iter().enumerate() {
                assert_eq!(
                    row[position],
                    reference.kernel().pull(name),
                    "{engine}: cycle {cycle}: {name}"
                );
                assert_eq!(
                    drive.pull_at(position),
                    row[position],
                    "{engine}: cycle {cycle}: {name} alone"
                );
            }
            let _ = rows();
            drive.pull_into(&mut row);
            assert_eq!(
                rows(),
                [] as [&str; 0],
                "{engine}: cycle {cycle}: read again"
            );
        }
        // One coordinate alone, an extern, and the set again.
        drive.put_at(1, 99);
        reference.put_at(1, 99);
        drive.pull_into(&mut row);
        assert_eq!(rows(), ["za"], "{engine}: a put alone");
        drive.set([Value::U64(8)]).expect("e takes a u64");
        reference.kernel().set_input("e", Value::U64(8)).unwrap();
        drive.pull_into(&mut row);
        assert_eq!(rows(), ["zc"], "{engine}: e set");
        for (position, name) in ["both", "zc", "za"].into_iter().enumerate() {
            assert_eq!(
                row[position],
                reference.kernel().pull(name),
                "{engine}: {name}"
            );
        }
        // The output the set leaves out has not run on either kernel:
        // nothing has read it since `b` was first put.
        let _ = rows();
        assert_eq!(
            drive.kernel().pull("sb"),
            reference.kernel().pull("sb"),
            "{engine}"
        );
        assert_eq!(rows(), ["zb", "zb"], "{engine}: sb on both kernels");
    }
}

/// A fork, and a kernel the program creates, each read correctly
/// through an accessor bound to it, and each is a state of its own.
#[test]
fn a_fork_and_a_created_kernel_read_through_their_own_accessors() {
    for engine in engines() {
        let mut k = build(NUMBERS, engine);
        let mut reference = build(NUMBERS, Engine::Interpreter(JitMode::Off));
        let names = ["t", "f", "n"];
        k.put_coordinates(&[5, 6]);
        k.set_input("scale", Value::U64(4)).expect("a u64");

        // A fork starts with the kernel's inputs.
        let mut fork = k.fork();
        let mut row = Vec::new();
        let mut accessor = Accessor::bind(fork.as_mut(), &names).expect("its outputs");
        accessor.pull_into(&mut row);
        reference.put_coordinates(&[5, 6]);
        reference.set_input("scale", Value::U64(4)).expect("a u64");
        for (position, name) in names.into_iter().enumerate() {
            assert_eq!(
                row[position],
                reference.pull(name),
                "{engine}: fork: {name}"
            );
        }
        accessor.kernel().put_coordinates(&[8, 9]);
        accessor.pull_into(&mut row);
        reference.put_coordinates(&[8, 9]);
        for (position, name) in names.into_iter().enumerate() {
            assert_eq!(
                row[position],
                reference.pull(name),
                "{engine}: fork, written: {name}"
            );
        }
        // The original is untouched by the fork's writes.
        reference.put_coordinates(&[5, 6]);
        let mut original = Accessor::bind(k.as_mut(), &names).expect("its outputs");
        original.pull_into(&mut row);
        for (position, name) in names.into_iter().enumerate() {
            assert_eq!(
                row[position],
                reference.pull(name),
                "{engine}: original: {name}"
            );
        }

        // A created kernel starts from the program's defaults.
        let program = k.into_program();
        let mut created = program.create_kernel();
        let mut defaults = build(NUMBERS, Engine::Interpreter(JitMode::Off));
        let mut accessor = Accessor::bind(created.as_mut(), &names).expect("its outputs");
        for coords in [[1u64, 2], [3, 4]] {
            accessor.kernel().put_coordinates(&coords);
            defaults.put_coordinates(&coords);
            accessor.pull_into(&mut row);
            for (position, name) in names.into_iter().enumerate() {
                assert_eq!(
                    row[position],
                    defaults.pull(name),
                    "{engine}: created at {coords:?}: {name}"
                );
            }
        }
    }
}

/// A read of a set publishes each output through its broadcast cell,
/// as a pull of it does, so a descendant bound to one reads the value
/// the set read computed.
#[test]
fn a_set_read_publishes_as_a_pull_does() {
    for engine in engines() {
        let mut k = build(NUMBERS, engine);
        let cell = k.output_cell("t").expect("an output's cell");
        let mut accessor = Accessor::bind(k.as_mut(), &["n", "t"]).expect("its outputs");
        let mut row = Vec::new();
        for coords in [[1u64, 2], [3, 4]] {
            accessor.kernel().put_coordinates(&coords);
            accessor.pull_into(&mut row);
            assert_eq!(cell.snapshot().value, row[1], "{engine}: at {coords:?}");
        }
    }
}

/// An unset extern answers for the outputs of a set that depend on it,
/// as it answers a pull of each (engines.md §3.3): `None` on the
/// interpreter, the closure tier and native, and on pure native a
/// refusal of the read that names the extern. A set none of whose
/// outputs depends on it is served on every engine, and once the
/// extern has a value the whole set is.
#[test]
fn an_unset_extern_answers_for_the_outputs_that_depend_on_it() {
    const SOURCE: &str = "input cycle: u64\nextern mode: u64\n\
                          a := hash(cycle)\nb := cycle * mode\nc := b + 1\n";
    for engine in engines() {
        let mut k = build(SOURCE, engine);
        let mut reference = build(SOURCE, Engine::Interpreter(JitMode::Off));
        k.put_coordinates(&[3]);
        reference.put_coordinates(&[3]);
        let mut row = Vec::new();

        let mut independent = Accessor::bind(k.as_mut(), &["a"]).expect("its output");
        independent.pull_into(&mut row);
        assert_eq!(row, [reference.pull("a")], "{engine}: a alone");

        let mut accessor = Accessor::bind(k.as_mut(), &["a", "c", "b"]).expect("its outputs");
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            accessor.pull_into(&mut row);
        }));
        if matches!(engine, Engine::PureNative(_)) {
            let message = payload_text(read.expect_err("pure native refuses the read"));
            assert!(message.contains("extern 'mode'"), "{engine}: {message}");
        } else {
            read.unwrap_or_else(|p| panic!("{engine}: {}", payload_text(p)));
            assert_eq!(
                row,
                [reference.pull("a"), Value::None, Value::None],
                "{engine}: mode unset"
            );
        }

        accessor
            .kernel()
            .set_input("mode", Value::U64(4))
            .expect("mode takes a u64");
        reference.set_input("mode", Value::U64(4)).expect("a u64");
        accessor.pull_into(&mut row);
        assert_eq!(
            row,
            [
                reference.pull("a"),
                reference.pull("c"),
                reference.pull("b")
            ],
            "{engine}: mode set"
        );
    }
}

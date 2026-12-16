// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The `.polydat` programs under `examples/`, on every engine in every
//! provenance mode it builds: each compiles, runs, and answers the
//! same on every engine, its traversals included, and each of the
//! examples that shows a language form answers the values its header
//! quotes.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::kernel::Kernel;
use polydat::{Engine, JitMode, Provenance};

/// Every engine in every provenance mode it builds, pure native
/// included where the build has it.
fn every_engine() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    all.extend(
        [
            Provenance::Raw,
            Provenance::Push,
            Provenance::Pull,
            Provenance::PushPull,
        ]
        .iter()
        .map(|&p| Engine::Closures(p)),
    );
    if cfg!(feature = "jit") {
        // Native has no push-only kernel (engines.md §4).
        all.extend(
            [Provenance::Raw, Provenance::Pull, Provenance::PushPull]
                .iter()
                .map(|&p| Engine::Native(p)),
        );
        all.push(Engine::PureNative(Provenance::Auto));
    }
    all
}

/// The example `name` under `examples/`.
fn example(name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// `source` on `engine`, with `sets` written before the kernel is
/// initialized.
fn kernel(source: &str, engine: Engine, sets: &[(&str, Value)]) -> Box<dyn Kernel> {
    let options = CompileOptions::default().engine(engine);
    let program = compile(source, &options)
        .unwrap_or_else(|e| panic!("{engine}: {e}"))
        .into_program();
    let mut kernel = program.create_uninitialized();
    for (name, value) in sets {
        kernel
            .set_input(name, value.clone())
            .unwrap_or_else(|e| panic!("{engine}: {name}: {e}"));
    }
    kernel.init().unwrap_or_else(|e| panic!("{engine}: {e}"));
    kernel
}

/// The outputs a program declares, less the compiler's own.
fn outputs(kernel: &dyn Kernel) -> Vec<String> {
    kernel
        .output_names()
        .into_iter()
        .filter(|n| !n.contains("__"))
        .collect()
}

/// Every output of `kernel` at each cycle of `cycles`, and of every
/// activation of its traversals, at each of the activation's cycles,
/// up to `cycles.end` of them.
fn run(kernel: &mut dyn Kernel, cycles: std::ops::Range<u64>) -> Vec<(String, Value)> {
    let mut got = Vec::new();
    let names = outputs(kernel);
    for c in cycles.clone() {
        kernel.put_coordinates(&[c]);
        for name in &names {
            got.push((format!("{c}/{name}"), kernel.pull(name)));
        }
    }
    kernel.put_coordinates(&[cycles.start]);
    let streams = kernel.traverse_all().expect("the traversals open");
    for (t, stream) in streams.iter().enumerate() {
        for index in 0..stream.len().min(4) {
            let mut act = stream.activation(index).expect("activates");
            let body = outputs(act.kernel.as_ref());
            for c in 0..act.cycle_count().min(cycles.end) {
                let k = act.cycle(c);
                for name in &body {
                    got.push((format!("{t}/{index}/{c}/{name}"), k.pull(name)));
                }
            }
        }
    }
    got
}

/// Every example program compiles on every engine, and every engine
/// answers what the interpreter answers, at the root and in every
/// traversal, over cycles at which no value is `None` (which pure
/// native code does not carry, engines.md §3.3).
#[test]
fn every_example_runs_the_same_on_every_engine() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut checked = Vec::new();
    for entry in std::fs::read_dir(&root).expect("examples/ exists") {
        let path = entry.expect("a directory entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("polydat") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let source = std::fs::read_to_string(&path).expect("readable");
        assert!(
            source.starts_with(
                "// Copyright 2024-2026 Jonathan Shook\n// SPDX-License-Identifier: Apache-2.0\n"
            ),
            "{name} has no license header"
        );
        let mut want: Option<Vec<(String, Value)>> = None;
        // A stream example's host writes come first, so its outputs hold
        // what its script leaves (`common::stream_script`).
        let writes = crate::common::stream_script::script(&source);
        for engine in every_engine() {
            let mut k = kernel(&source, engine, &[]);
            crate::common::stream_script::replay(k.as_mut(), &writes, false, false, &name);
            let got = run(k.as_mut(), 0..4);
            match &want {
                None => want = Some(got),
                Some(want) => assert_eq!(&got, want, "{name}: {engine}"),
            }
        }
        checked.push(name);
    }
    for name in [
        "records.polydat",
        "functions.polydat",
        "fold_reducers.polydat",
        "late_constants.polydat",
        "lists.polydat",
        "stability.polydat",
        "engine_ladder.polydat",
        "polytile_demo.polydat",
        "toy_test_definition.polydat",
        "permutation_compare.polydat",
    ] {
        assert!(checked.iter().any(|c| c == name), "{name} was not run");
    }
}

/// `output` of `kernel` at `cycle`.
fn at(kernel: &mut dyn Kernel, cycle: u64, output: &str) -> Value {
    kernel.put_coordinates(&[cycle]);
    kernel.pull(output)
}

/// `records.polydat` answers what its header quotes at cycle 3.
#[test]
fn the_records_example_answers_its_header() {
    let source = example("records.polydat");
    for engine in every_engine() {
        let mut k = kernel(&source, engine, &[]);
        for (output, want) in [
            ("mid_x", 1.5),
            ("mid_y", 3.0),
            ("top_y", 6.0),
            ("span", 6.0),
            ("dx", 3.0),
            ("dy", 6.0),
            ("ahead", 4.0),
            ("pick_x", 3.0),
            ("home_y", 2.0),
            ("s.to.y", 6.0),
            ("mid.x", 1.5),
        ] {
            assert_eq!(
                at(k.as_mut(), 3, output),
                Value::F64(want),
                "{engine}: {output}"
            );
        }
        // An even cycle picks the origin.
        assert_eq!(at(k.as_mut(), 2, "pick_x"), Value::F64(0.0), "{engine}");
    }
}

/// `functions.polydat` answers what its header quotes at cycle 2.
#[test]
fn the_functions_example_answers_its_header() {
    let source = example("functions.polydat");
    for engine in every_engine() {
        let mut k = kernel(&source, engine, &[]);
        for (output, want) in [
            ("a", 4.5),
            ("b", 2.0),
            ("c", 32.0),
            ("d", 4.0),
            ("e", 2.0),
            ("f", 1.0),
        ] {
            assert_eq!(
                at(k.as_mut(), 2, output),
                Value::F64(want),
                "{engine}: {output}"
            );
        }
    }
}

/// `fold_reducers.polydat` answers what its header quotes at cycle 1,
/// and with `n` 0 the empty fold: a count and a sum of no sample are
/// 0, and a mean and a least sample `None`.
#[test]
fn the_fold_example_answers_its_header() {
    let source = example("fold_reducers.polydat");
    for engine in every_engine() {
        let mut k = kernel(&source, engine, &[]);
        for (output, want) in [
            ("total", Value::F64(36.0)),
            ("sum", Value::F64(36.0)),
            ("mean", Value::F64(4.5)),
            ("variance", Value::F64(6.0)),
            ("count", Value::U64(8)),
            ("lo", Value::F64(1.0)),
            ("hi", Value::F64(8.0)),
            ("width", Value::F64(7.0)),
            ("w.n", Value::U64(8)),
            ("w.m2", Value::F64(42.0)),
            ("evens", Value::U64(4)),
            ("evens_sum", Value::F64(12.0)),
            ("nones", Value::U64(4)),
        ] {
            assert_eq!(at(k.as_mut(), 1, output), want, "{engine}: {output}");
        }
    }
    // Pure native code carries no `None` (engines.md §3.3).
    for engine in every_engine()
        .into_iter()
        .filter(|e| !matches!(e, Engine::PureNative(_)))
    {
        let mut k = kernel(&source, engine, &[("n", Value::U64(0))]);
        for (output, want) in [
            ("count", Value::U64(0)),
            ("sum", Value::F64(0.0)),
            ("mean", Value::None),
            ("lo", Value::None),
        ] {
            assert_eq!(at(k.as_mut(), 1, output), want, "{engine}: {output}");
        }
    }
}

/// `late_constants.polydat` permutes each sweep element's range with
/// the state for its own length, and buckets by the root's const as
/// the extern set before initialization makes it, on one program.
#[test]
fn the_late_constants_example_answers_its_header() {
    let source = example("late_constants.polydat");
    for engine in every_engine() {
        for (length, bucket) in [(None, 35u64), (Some(4096u64), 1455)] {
            let sets: Vec<(&str, Value)> = length
                .map(|l| vec![("length", Value::U64(l))])
                .unwrap_or_default();
            let mut root = kernel(&source, engine, &sets);
            let n = length.unwrap_or(1000);
            // The root's permutation visits every position once.
            let mut seen: Vec<u64> = (0..n)
                .map(|c| at(root.as_mut(), c, "lfsr").as_u64())
                .collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..n).collect::<Vec<_>>(), "{engine}: {n}");
            root.put_coordinates(&[0]);
            let stream = root.traverse(0).expect("opens");
            for (index, (len, p)) in [(16u64, 8u64), (64, 62)].into_iter().enumerate() {
                let mut act = stream.activation(index).expect("activates");
                assert_eq!(act.bindings, vec![("len".to_string(), Value::U64(len))]);
                let k = act.cycle(0);
                assert_eq!(k.pull("p"), Value::U64(p), "{engine}: len {len}");
                assert_eq!(k.pull("b"), Value::U64(bucket), "{engine}: len {len}");
            }
        }
    }
}

/// `lists.polydat` answers what its header quotes.
#[test]
fn the_lists_example_answers_its_header() {
    let source = example("lists.polydat");
    for engine in every_engine() {
        let mut k = kernel(&source, engine, &[]);
        for (output, want) in [
            ("len", Value::U64(4)),
            ("lo", Value::U64(3)),
            ("hi", Value::U64(9)),
            ("has_nine", Value::Bool(true)),
            ("pos", Value::U64(1)),
            ("below", Value::U64(2)),
            ("both", Value::U64(2)),
            ("same_set", Value::Bool(true)),
            ("same", Value::Bool(true)),
            ("sum", Value::U64(22)),
            ("mean", Value::F64(5.5)),
            ("variance", Value::F64(9.0)),
            ("trues", Value::U64(2)),
            ("any_false", Value::Bool(true)),
            ("ones", Value::U64(2)),
        ] {
            assert_eq!(at(k.as_mut(), 0, output), want, "{engine}: {output}");
        }
        for (cycle, (element, flag)) in [(7u64, true), (3, false), (9, true), (3, false)]
            .into_iter()
            .enumerate()
        {
            let cycle = cycle as u64;
            assert_eq!(at(k.as_mut(), cycle, "at"), Value::U64(element), "{engine}");
            assert_eq!(at(k.as_mut(), cycle, "flag"), Value::Bool(flag), "{engine}");
        }
        if !matches!(engine, Engine::PureNative(_)) {
            assert_eq!(at(k.as_mut(), 4, "at"), Value::None, "{engine}");
            assert_eq!(at(k.as_mut(), 4, "flag"), Value::None, "{engine}");
        }
    }
}

/// `stability.polydat` answers what its header quotes.
#[test]
fn the_stability_example_answers_its_header() {
    let source = example("stability.polydat");
    for engine in every_engine() {
        let mut k = kernel(&source, engine, &[]);
        for (output, want) in [
            ("settled", Value::Bool(false)),
            ("whole.stable", Value::Bool(false)),
            ("whole.level", Value::F64(9.7)),
            ("steady", Value::Bool(true)),
            ("level", Value::F64(10.0)),
            ("profile.settled_scale", Value::U64(4)),
            ("profile.settled_value", Value::F64(10.0)),
            ("bucketed.settled_value", Value::F64(10.05)),
        ] {
            assert_eq!(at(k.as_mut(), 0, output), want, "{engine}: {output}");
        }
        assert_eq!(
            format!("{:?}", at(k.as_mut(), 0, "profile.stable")),
            format!("{:?}", at(k.as_mut(), 0, "bucketed.stable")),
            "{engine}"
        );
    }
}

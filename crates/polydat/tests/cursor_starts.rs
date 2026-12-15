// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A cursor's range keeps its start, and a bound the build folds is an
//! unsigned integer or the build is refused.
//!
//! `SourceSchema::range` is the cursor's `[start, end)` whenever the
//! build knows both bounds: literals (`range(500, 504)`) or constants it
//! folds (`range(lo, lo + 4)`), clamped by the cursor limit from the
//! start. A bound only known at run time is pulled through
//! `extent_outputs` (`cursor_range_on`). A host's range source over the
//! cursor (`RangeSourceFactory::for_cursor_on`) walks the cursor's own
//! ordinals, on every engine and provenance mode.
//!
//! A bound that folds to None, or to a value that is no unsigned
//! integer, refuses the build naming the cursor, the bound and what it
//! folded to, where the build panicked.

use std::collections::HashMap;
use std::sync::Arc;

use polydat::dsl::compile::{CompileOptions, compile, compile_interpreter};
use polydat::iteration::cursor_partition::cursor_range_on;
use polydat::iteration::source::{Cursors, DataSourceFactory, RangeSourceFactory};
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

/// The interpreter with each cone mode, and each engine in every
/// provenance mode it has, where the build has it.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for provenance in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(provenance));
    }
    if cfg!(feature = "jit") {
        for provenance in [Provenance::Raw, Provenance::Pull, Provenance::PushPull] {
            all.push(Engine::Native(provenance));
        }
        for provenance in [Provenance::Raw, Provenance::PushPull] {
            all.push(Engine::PureNative(provenance));
        }
    }
    all
}

fn kernel(src: &str, options: &CompileOptions, engine: Engine) -> Box<dyn Kernel> {
    compile(src, &options.clone().engine(engine)).unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"))
}

const LITERAL: &str = "input cycle: u64\ncursor b = range(500, 504)\ny := b.ordinal\n";
const FOLDED: &str =
    "input cycle: u64\nconst lo := 500\ncursor b = range(lo, lo + 4)\ny := b.ordinal\n";
const RUNTIME: &str =
    "input cycle: u64\nextern lo: u64 = 500\ncursor b = range(lo, lo + 4)\ny := b.ordinal\n";

/// The ordinals a range source over the kernel's first cursor yields.
fn walked(k: &mut dyn Kernel) -> Vec<u64> {
    let schema = k.cursor_schemas()[0].clone();
    let factory = RangeSourceFactory::for_cursor_on(k, &schema);
    assert_eq!(factory.schema().name, "b");
    let mut reader = factory.create_reader();
    let mut out = Vec::new();
    while let Some(item) = reader.next() {
        out.push(item.ordinal);
    }
    out
}

/// A literal range and a folded one carry their start in the schema; a
/// range only known at run time has none there and is pulled, start
/// included. Each walks 500 to 503 on every engine.
#[test]
fn a_cursor_range_keeps_its_start_on_every_engine() {
    let options = CompileOptions::default();
    for engine in engines() {
        let mut k = kernel(LITERAL, &options, engine);
        let schema = &k.cursor_schemas()[0];
        assert_eq!(schema.range, Some(500..504), "{engine}");
        assert_eq!(schema.extent(), Some(4), "{engine}");
        assert_eq!(schema.extent_outputs, None, "{engine}");
        assert_eq!(walked(k.as_mut()), [500, 501, 502, 503], "{engine}");

        let mut k = kernel(FOLDED, &options, engine);
        let schema = &k.cursor_schemas()[0];
        assert_eq!(schema.range, Some(500..504), "{engine}");
        assert!(schema.extent_outputs.is_some(), "{engine}");
        assert_eq!(walked(k.as_mut()), [500, 501, 502, 503], "{engine}");

        let mut k = kernel(RUNTIME, &options, engine);
        let schema = k.cursor_schemas()[0].clone();
        assert_eq!(schema.range, None, "{engine}");
        assert!(schema.extent_outputs.is_some(), "{engine}");
        assert_eq!(cursor_range_on(k.as_mut(), &schema), 500..504, "{engine}");
        assert_eq!(walked(k.as_mut()), [500, 501, 502, 503], "{engine}");
        k.set_input("lo", polydat::ast::Value::U64(7)).unwrap();
        assert_eq!(walked(k.as_mut()), [7, 8, 9, 10], "{engine}");
    }
}

/// The cursor limit clamps a range from its start, not from 0: with a
/// limit of 2, each form walks 500 and 501, on every engine.
#[test]
fn the_cursor_limit_clamps_a_range_from_its_start_on_every_engine() {
    let options = CompileOptions::default().cursor_limit(2);
    for engine in engines() {
        for src in [LITERAL, FOLDED] {
            let mut k = kernel(src, &options, engine);
            assert_eq!(
                k.cursor_schemas()[0].range,
                Some(500..502),
                "{engine}: {src}"
            );
            assert_eq!(walked(k.as_mut()), [500, 501], "{engine}: {src}");
        }
        let mut k = kernel(RUNTIME, &options, engine);
        let schema = k.cursor_schemas()[0].clone();
        assert_eq!(schema.range, None, "{engine}");
        assert_eq!(cursor_range_on(k.as_mut(), &schema), 500..502, "{engine}");
        assert_eq!(walked(k.as_mut()), [500, 501], "{engine}");
    }
    // A limit above the extent leaves the range as it is.
    let k = compile_interpreter(LITERAL, &CompileOptions::default().cursor_limit(100)).unwrap();
    assert_eq!(k.cursor_schemas()[0].range, Some(500..504));
}

/// The cursor advancer over a range source for the cursor injects the
/// cursor's own ordinals, so the program computes over 500 to 503.
#[test]
fn the_cursor_advancer_injects_the_ranges_ordinals() {
    let mut k = compile_interpreter(LITERAL, &CompileOptions::default()).unwrap();
    let schema = k.cursor_schemas()[0].clone();
    let factory = RangeSourceFactory::for_cursor_on(&mut k, &schema);
    let factories: HashMap<String, Arc<dyn DataSourceFactory>> = HashMap::from([(
        "b".to_string(),
        Arc::new(factory) as Arc<dyn DataSourceFactory>,
    )]);
    let mut cursors = Cursors::for_fields(k.program(), &["y"], &factories);
    assert_eq!(cursors.target_count(), 1);
    let mut seen = Vec::new();
    let mut ordinals = cursors
        .bind(&mut k as &mut dyn Kernel)
        .expect("the kernel declares the ordinal")
        .reading(&["y"])
        .expect("`y` is an output");
    while cursors.advance() {
        cursors.inject(&mut ordinals).expect("the ordinal is a u64");
        seen.push(ordinals.pull_at(0).as_u64());
    }
    assert_eq!(seen, [500, 501, 502, 503]);
}

/// A bound that folds to None, or to a value that is no unsigned
/// integer, refuses the build on every engine, naming the cursor, the
/// bound and what it folded to. Pure native, which carries no `None`,
/// refuses a constant that is None before it reaches the cursor, naming
/// the constant (engines.md §3.3).
#[test]
fn a_cursor_bound_that_folds_to_no_ordinal_is_refused_on_every_engine() {
    let cases = [
        (
            "input cycle: u64\nconst n := checked_add(18446744073709551615, 1)\ncursor q = range(0, n * 10)\ny := q.ordinal\n",
            "cursor `q`: its range end `(n * 10)` folds to None",
        ),
        (
            "input cycle: u64\nconst lo := str_to_u64(\"x\")\ncursor q = range(lo, 10)\ny := q.ordinal\n",
            "cursor `q`: its range start `lo` folds to None",
        ),
        (
            "input cycle: u64\nconst s := \"abc\"\ncursor q = until_count(s, 10)\ny := q.ordinal\n",
            "cursor `q`: its until_count base `s` folds to str \"abc\", which is not an unsigned integer",
        ),
        (
            "input cycle: u64\nconst f := 2.5\ncursor q = until_passes(f, 3)\ny := q.ordinal\n",
            "cursor `q`: its until_passes base `f` folds to f64 2.5, which is not an unsigned integer",
        ),
    ];
    for (src, want) in cases {
        for engine in engines() {
            let err = match compile(src, &CompileOptions::default().engine(engine)) {
                Ok(_) => panic!("{engine}: built\n{src}"),
                Err(e) => e,
            };
            if matches!(engine, Engine::PureNative(_)) && want.ends_with("folds to None") {
                assert!(
                    matches!(err, KernelError::Refused { .. })
                        && err
                            .to_string()
                            .contains("is None, and the pure native tier cannot carry a `None`"),
                    "{engine}: {err}\n{src}"
                );
                continue;
            }
            assert!(err.to_string().contains(want), "{engine}: {err}\n{src}");
        }
    }
}

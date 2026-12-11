// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A value's truth in a tile (polytile.md §5.8), on every engine.
//!
//! A branch's condition, the `1` or `0` a `cond` hole writes (the
//! `${if x}` hole `explain tiles` lists for a branch), and a hole
//! declared `bool` decide truth by one rule: `None`, `false`, a zero
//! number, the strings `""`, `"0"` and `"false"`, and an empty byte
//! string, JSON array, JSON object or vector are false, a JSON value is
//! read as the value it holds, and everything else is true. Each kind
//! is drawn empty or zero and not, read in a branch at the top of a
//! text tile, of a JSON tile, and inside a projection body, and through
//! the `cond` encoding, on the interpreter under each cone mode, the
//! closure tier and native in every provenance mode, and pure native.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// Every value kind a hole can read, as an expression, with its truth.
/// Kinds read through `cycle` are computed per cycle; the rest are
/// constants the build folds.
const KINDS: &[(&str, bool)] = &[
    ("(cycle * 0) as bool", false),
    ("(cycle + 1) as bool", true),
    ("0", false),
    ("7", true),
    ("cycle * 0", false),
    ("cycle + 1", true),
    ("to_i64(0)", false),
    ("to_i64(7)", true),
    ("0.0", false),
    ("2.5", true),
    ("to_f64(cycle) * 0.0", false),
    ("to_f64(cycle) + 0.5", true),
    ("\"\"", false),
    ("\"0\"", false),
    ("\"false\"", false),
    ("\"a\"", true),
    ("\"no\"", true),
    ("bytes_from_hash(cycle, 0)", false),
    ("bytes_from_hash(cycle, 3)", true),
    ("json_array()", false),
    ("json_array(1)", true),
    ("json_array(0)", true),
    ("json_object()", false),
    ("json_object(json_with(\"k\", 1))", true),
    ("str_to_json(\"null\")", false),
    ("str_to_json(\"false\")", false),
    ("str_to_json(\"true\")", true),
    ("str_to_json(\"0\")", false),
    ("str_to_json(\"0.0\")", false),
    ("str_to_json(\"-2\")", true),
    ("str_to_json(\"\\\"\\\"\")", false),
    ("str_to_json(\"\\\"0\\\"\")", false),
    ("str_to_json(\"\\\"x\\\"\")", true),
    ("xxhash3_vec(cycle, 0)", false),
    ("xxhash3_vec(cycle, 2)", true),
    ("__str_to_vec_i32(\"[]\")", false),
    ("__str_to_vec_i32(\"[0]\")", true),
    ("__str_to_vec_f64(\"[]\")", false),
    ("__str_to_vec_f64(\"[0.0]\")", true),
    ("__str_to_vec_f16(\"[]\")", false),
    ("__str_to_vec_f16(\"[1.0]\")", true),
    ("__u64_to_u128(cycle * 0)", false),
    ("__u64_to_u128(cycle + 5)", true),
    ("__u64_to_i128(cycle * 0)", false),
    ("__u64_to_i128(cycle + 5)", true),
];

/// The interpreter under each cone mode, the closure tier and native in
/// every provenance mode each has, and pure native where the build has
/// it.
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
        // Native has no push-only kernel.
        if mode != Provenance::Push {
            all.push(Engine::Native(mode));
        }
    }
    if cfg!(feature = "jit") {
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Auto));
    }
    all
}

fn text(k: &mut dyn Kernel, name: &str, engine: Engine) -> String {
    match k.pull(name) {
        Value::Str(s) => s.to_string(),
        other => panic!("{engine}: `{name}` is not a string: {other:?}"),
    }
}

/// The program over [`KINDS`], and what each of its outputs renders:
/// `w<i>` is the kind, `t` a text tile of one branch per kind, `j` a
/// JSON tile of the same, `p` the branches in a projection body, and
/// `e<i>` the kind through the `cond` encoding.
fn program() -> (String, Vec<(String, String)>) {
    let mut src = String::from("input cycle: u64\n");
    let mut text_branches = Vec::new();
    let mut json_branches = Vec::new();
    let mut expected = Vec::new();
    for (i, (expr, truth)) in KINDS.iter().enumerate() {
        src.push_str(&format!("w{i} := {expr}\n"));
        src.push_str(&format!("e{i} := tile_encode(w{i}, \"text|text|||c\")\n"));
        expected.push((format!("e{i}"), if *truth { "1" } else { "0" }.to_string()));
        text_branches.push(format!("@if w{i} {{1}} @else {{0}}"));
        json_branches.push(format!("@if w{i} {{ true }} @else {{ false }}"));
    }
    let bits: String = KINDS
        .iter()
        .map(|(_, t)| if *t { "1" } else { "0" })
        .collect::<Vec<_>>()
        .join("|");
    let json: String = KINDS
        .iter()
        .map(|(_, t)| if *t { "true" } else { "false" })
        .collect::<Vec<_>>()
        .join(", ");
    src.push_str(&format!(
        "tile t : text := \"{}\"\n",
        text_branches.join("|")
    ));
    src.push_str(&format!(
        "tile j : json := [{}]\n",
        json_branches.join(", ")
    ));
    src.push_str(&format!(
        "tile p : text := \"@for k in 0..2 sep \\\";\\\" {{{}}}\"\n",
        text_branches.join("|")
    ));
    expected.push(("t".into(), bits.clone()));
    expected.push(("j".into(), format!("[{json}]")));
    expected.push(("p".into(), format!("{bits};{bits}")));
    (src, expected)
}

/// Every kind, empty or zero and not, has its truth in a branch of a
/// text tile, of a JSON tile and of a projection body, and through the
/// `cond` encoding, on every engine.
#[test]
fn every_kind_has_one_truth_in_every_tile_form_on_every_engine() {
    let (src, expected) = program();
    for engine in engines() {
        let mut k = compile(&src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        for cycle in 0..3u64 {
            k.put_coordinates(&[cycle]);
            for (name, want) in &expected {
                assert_eq!(
                    &text(k.as_mut(), name, engine),
                    want,
                    "{engine}: `{name}` at cycle {cycle}\n{src}"
                );
            }
        }
    }
}

/// A hole declared `bool` writes the same truth: `true` or `false` at a
/// JSON value position. Only a kind with an adapter to `bool` may be
/// declared so; a string is parsed by the adapter, not read for truth.
#[test]
fn a_bool_hole_writes_the_same_truth() {
    let src = "input cycle: u64\n\
               z := cycle * 0\n\
               n := cycle + 1\n\
               tile b : json := {\"z\": ${z: bool}, \"n\": ${n: bool}}\n";
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        for cycle in 0..3u64 {
            k.put_coordinates(&[cycle]);
            assert_eq!(
                text(k.as_mut(), "b", engine),
                "{\"z\": false, \"n\": true}",
                "{engine}: at cycle {cycle}"
            );
        }
    }
}

/// `None` is false: a branch on a wire with no value takes its else
/// arm, on every engine that carries a `None`. Pure native carries
/// none and refuses the read, naming the extern (engines.md §3.3).
#[test]
fn none_is_false_in_a_branch() {
    let src = "input cycle: u64\n\
               extern unset: u64\n\
               extern unset_s: str\n\
               extern unset_j: json\n\
               tile t : text := \"@if unset {1} @else {0}|@if unset_s {1} @else {0}|@if unset_j {1} @else {0}\"\n\
               tile p : text := \"@for k in 0..2 sep \\\";\\\" {@if unset {1} @else {0}}\"\n";
    for engine in engines() {
        let mut k = compile(src, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        k.put_coordinates(&[0]);
        if matches!(engine, Engine::PureNative(_)) {
            let pulled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull("t")));
            assert!(pulled.is_err(), "{engine}: pure native reads no None");
            continue;
        }
        assert_eq!(text(k.as_mut(), "t", engine), "0|0|0", "{engine}");
        assert_eq!(text(k.as_mut(), "p", engine), "0;0", "{engine}");
    }
}

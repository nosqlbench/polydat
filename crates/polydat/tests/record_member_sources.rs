// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A record's member as a comprehension source (for_traversal.md §3.3,
//! "A record's member as a source"): a list-valued member is a list wire
//! like any other, read whole (`k in rec.xs`) and inside a source
//! expression (`k in rec.xs[1..]`), in a `for` statement, a producer, a
//! `fold`'s source and a tile's `@for`, at the top of a program and in a
//! body, on every engine in every provenance mode; and the refusals of
//! one that names no list say what its base is.

use polydat::ast::Value;
use polydat::dsl::compile::CompileOptions;
use polydat::{Engine, JitMode, Kernel, KernelError, Provenance};

/// The record `rec`, whose member `xs` is `[6, 7, 8]` and `n` the
/// coordinate, then `rest`.
fn program(rest: &str) -> String {
    format!(
        "input cycle: u64\n\
         extern vals: vec_u64 = [5, 6, 7, 8, 9, 10]\n\
         pair(xs: vec_u64, n: u64) -> (xs: vec_u64, n: u64) := {{\n    xs := xs\n    n := n\n}}\n\
         mk_inner(a: u64) -> (a: u64, b: u64) := {{\n    a := a\n    b := a + 1\n}}\n\
         nest(inner: {{a: u64, b: u64}}) -> (inner: {{a: u64, b: u64}}, k: u64) := {{\n    inner := inner\n    k := 1\n}}\n\
         rec := pair(vals[1..4], cycle)\n\
         deep := nest(mk_inner(cycle))\n\
         {rest}"
    )
}

/// Every engine in every provenance mode.
fn every_mode() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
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

/// `src` built on `engine`, or `None` for a mode the engine does not
/// have.
fn build(src: &str, engine: Engine) -> Option<Box<dyn Kernel>> {
    match polydat::dsl::compile(src, &CompileOptions::default().engine(engine)) {
        Ok(k) => Some(k),
        Err(KernelError::Refused { .. }) if !matches!(engine, Engine::Interpreter(_)) => None,
        Err(e) => panic!("{engine}: {e}\n{src}"),
    }
}

/// What the activations of traversal `t` of `k` answer for `output`, at
/// the first cycle of each.
fn activations(k: &mut dyn Kernel, t: usize, output: &str, engine: Engine) -> Vec<Value> {
    let stream = k
        .traverse(t)
        .unwrap_or_else(|e| panic!("{engine}: traversal {t}: {e}"));
    (0..stream.len())
        .map(|i| {
            let mut act = stream
                .activation_on(i, engine)
                .unwrap_or_else(|e| panic!("{engine}: traversal {t}, activation {i}: {e}"));
            act.cycle(0).pull(output)
        })
        .collect()
}

fn u64s(values: &[u64]) -> Vec<Value> {
    values.iter().map(|&v| Value::U64(v)).collect()
}

/// At the top of a program: a fold over the member whole, sliced and
/// cut by a node, a fold over a producer of it, a tile's `@for` over it
/// whole and sliced, `for` statements over it, whole and sliced, and one
/// over a scalar member.
#[test]
fn a_member_list_is_a_source_at_the_top_of_a_program_on_every_engine() {
    let src = program(
        "fw := fold(for k in rec.xs, u64_add(_, _), 0)\n\
         fs := fold(for k in rec.xs[1..], u64_add(_, _), 0)\n\
         ft := fold(for k in vec_tail(rec.xs, 2), u64_add(_, _), rec.n)\n\
         p := for k in rec.xs\n\
         fp := fold(p, u64_add(_, _), 0)\n\
         tile tw := \"[@for k in rec.xs sep ',' {${k}}]\"\n\
         tile ts := \"[@for k in rec.xs[1..] sep ',' {${k}}]\"\n\
         for k in rec.xs {\n    q := k + 1\n}\n\
         for k in rec.xs[..2] {\n    q := k * 2\n}\n\
         for k in rec.n {\n    q := k + 1\n}\n",
    );
    for engine in every_mode() {
        let Some(mut k) = build(&src, engine) else {
            continue;
        };
        k.put_coordinates(&[3]);
        assert_eq!(k.pull("fw"), Value::U64(21), "{engine}");
        assert_eq!(k.pull("fs"), Value::U64(15), "{engine}");
        assert_eq!(k.pull("ft"), Value::U64(18), "{engine}");
        assert_eq!(k.pull("fp"), Value::U64(21), "{engine}");
        assert_eq!(k.pull("tw").to_display_string(), "[6,7,8]", "{engine}");
        assert_eq!(k.pull("ts").to_display_string(), "[7,8]", "{engine}");
        assert_eq!(
            activations(k.as_mut(), 0, "q", engine),
            u64s(&[7, 8, 9]),
            "{engine}"
        );
        assert_eq!(
            activations(k.as_mut(), 1, "q", engine),
            u64s(&[12, 14]),
            "{engine}"
        );
        // A scalar member yields itself, as a scalar wire does.
        assert_eq!(
            activations(k.as_mut(), 2, "q", engine),
            u64s(&[4]),
            "{engine}"
        );
    }
}

/// In a body, where the member of a record of the scope around it is
/// the body's input `rec.xs`: a fold over it sliced, a nested `for`
/// over it whole and a tile's `@for` over it sliced, each per
/// activation.
#[test]
fn a_member_list_is_a_source_in_a_body_on_every_engine() {
    let src = program(
        "for j in 0..2 {\n\
         \x20   s := fold(for k in rec.xs[1..], u64_add(_, _), j)\n\
         \x20   tile b := \"@for k in rec.xs[1..] sep '-' {${k}}\"\n\
         \x20   for k in rec.xs {\n        z := k + j\n    }\n\
         }\n",
    );
    for engine in every_mode() {
        let Some(mut k) = build(&src, engine) else {
            continue;
        };
        k.put_coordinates(&[0]);
        assert_eq!(
            activations(k.as_mut(), 0, "s", engine),
            u64s(&[15, 16]),
            "{engine}"
        );
        let outer = k.traverse(0).unwrap_or_else(|e| panic!("{engine}: {e}"));
        let mut nested = Vec::new();
        for j in 0..outer.len() {
            let mut a = outer
                .activation_on(j, engine)
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            assert_eq!(a.cycle(0).pull("b").to_display_string(), "7-8", "{engine}");
            nested.extend(activations(a.kernel.as_mut(), 0, "z", engine));
        }
        assert_eq!(nested, u64s(&[6, 7, 8, 7, 8, 9]), "{engine}");
    }
}

/// A member source that names no list wire is refused saying what its
/// base is: a name that is neither a record nor a cursor, a member the
/// record lacks, whole and inside a source expression and in a body, a
/// member of a member that is one value, and a member that is a record.
#[test]
fn a_member_source_with_no_wire_is_refused_naming_its_base() {
    let cases = [
        (
            "for k in nosuch.xs {\n    q := k\n}\n",
            "`for k in nosuch.xs` at line 17, col 1: source `nosuch.xs`: `nosuch` is neither a record nor a cursor in this scope, so it has no `xs`",
        ),
        (
            "for k in rec.ys {\n    q := k\n}\n",
            "`for k in rec.ys` at line 17, col 1: source `rec.ys`: `rec` has members `xs`, `n`, and no member `ys`",
        ),
        (
            "s := fold(for k in rec.ys[1..], u64_add(_, _), 0)\n",
            "`fold(for k in rec.ys[1..], …)` at line 17, col 6: `rec.ys`: `rec` has members `xs`, `n`, and no member `ys`",
        ),
        (
            "p := for k in nosuch.xs[1..]\n",
            "`p := for k in nosuch.xs[1..]` at line 17, col 1: `nosuch.xs`: `nosuch` is neither a record nor a cursor in this scope, so it has no `xs`",
        ),
        (
            "tile t := \"@for k in rec.ys {${k}}\"\n",
            "tile 't': projection: `for k in rec.ys` at line 17, col 1: source `rec.ys`: `rec` has members `xs`, `n`, and no member `ys`",
        ),
        (
            "for k in rec.n.z {\n    q := k\n}\n",
            "`for k in rec.n.z` at line 17, col 1: source `rec.n.z`: `rec.n` is a u64, not a record, so it has no member `z`",
        ),
        (
            "for k in deep.inner {\n    q := k\n}\n",
            "`for k in deep.inner` at line 17, col 1: source `deep.inner`: `deep.inner` is a record, with members `a`, `b`, and a source reads a list or one value; read one of its members, such as `deep.inner.a`",
        ),
        (
            "for j in 0..2 {\n    for k in rec.ys {\n        q := k\n    }\n}\n",
            "`for j in 0..2` at line 17, col 1: `rec.ys` at line 18, col 5: `rec` has members `xs`, `n`, and no member `ys`",
        ),
        (
            "for j in 0..2 {\n    s := fold(for k in nosuch.xs[1..], u64_add(_, _), j)\n}\n",
            "`for j in 0..2` at line 17, col 1: body failed to compile: `fold(for k in nosuch.xs[1..], …)` at line 18, col 10: `nosuch.xs`: `nosuch` is neither a record nor a cursor in this scope, so it has no `xs`, and no scope around it declares a cursor `nosuch`",
        ),
    ];
    for (rest, want) in cases {
        let src = program(rest);
        for engine in [
            Engine::Interpreter(JitMode::Off),
            Engine::Closures(Provenance::Auto),
        ] {
            let got = match polydat::dsl::compile(&src, &CompileOptions::default().engine(engine)) {
                Ok(_) => panic!("{engine}: built\n{src}"),
                Err(e) => e.to_string(),
            };
            assert!(
                got.ends_with(want),
                "{engine}:\n  got:  {got}\n  want: {want}"
            );
        }
    }
}

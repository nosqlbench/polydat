// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Braces in a string literal (polydat_grammar.md §9), on every engine
//! and provenance mode.
//!
//! A placeholder whose body does not parse as an expression is text and
//! reads nothing, so it adds no inferred input (§4): alone, the literal
//! is its text as written; beside a placeholder that parses, it is text
//! in the interpolated string. `{{` and `}}` are literal braces, in a
//! string with a valid placeholder and in one with no placeholder at
//! all. The same holds in a module's body and in a `for` body.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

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

fn kernel(src: &str, engine: Engine) -> Box<dyn Kernel> {
    compile(src, &CompileOptions::default().engine(engine))
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"))
}

fn text(k: &mut dyn Kernel, name: &str) -> String {
    match k.pull(name) {
        Value::Str(s) => s.to_string(),
        other => panic!("`{name}` is {other:?}"),
    }
}

/// A malformed placeholder adds no input, alone or beside a valid one,
/// and each string is its text, with `{{` read as a brace wherever the
/// string interpolates or has no placeholder.
#[test]
fn a_malformed_placeholder_is_text_and_adds_no_input_on_every_engine() {
    let src = "input cycle: u64\n\
               x := cycle + 1\n\
               s := \"sum(increase(attempt_failure{phase=\\\"healthy\\\"}[1s]))\"\n\
               m := \"{:05} {x} {phase=\\\"h\\\"}\"\n\
               e := \"a{{b}}c\"\n\
               v := \"a{{b}}c{x}\"\n\
               f := \"{:05} {{e}}\"\n";
    for engine in engines() {
        let mut k = kernel(src, engine);
        assert_eq!(k.input_names(), ["cycle"], "{engine}");
        assert_eq!(k.coord_count(), 1, "{engine}");
        k.put_coordinates(&[4]);
        assert_eq!(
            text(k.as_mut(), "s"),
            "sum(increase(attempt_failure{phase=\"healthy\"}[1s]))",
            "{engine}"
        );
        assert_eq!(text(k.as_mut(), "m"), "{:05} 5 {phase=\"h\"}", "{engine}");
        assert_eq!(text(k.as_mut(), "e"), "a{b}c", "{engine}");
        assert_eq!(text(k.as_mut(), "v"), "a{b}c5", "{engine}");
        // No placeholder parses: the text is as written, so a printf
        // format written by hand reaches printf unchanged.
        assert_eq!(text(k.as_mut(), "f"), "{:05} {{e}}", "{engine}");
    }
}

/// In a module's body and in a `for` body, a malformed placeholder is
/// text too, and is not taken for a name the scope must have.
#[test]
fn a_malformed_placeholder_in_a_module_or_a_body_reads_nothing_on_every_engine() {
    let src = "input cycle: u64\n\
               label(n: u64) -> (out: str) := {\n  out := \"m{phase=\\\"h\\\"}{n}\"\n}\n\
               l := label(cycle)\n\
               for k in 1..2 {\n  b := \"b{phase=\\\"h\\\"}{k}\"\n}\n";
    for engine in engines() {
        let mut k = kernel(src, engine);
        assert_eq!(k.input_names(), ["cycle"], "{engine}");
        k.put_coordinates(&[3]);
        assert_eq!(text(k.as_mut(), "l"), "m{phase=\"h\"}3", "{engine}");
        let streams = k.traverse_all().unwrap_or_else(|e| panic!("{engine}: {e}"));
        let mut activation = streams[0]
            .activation(0)
            .unwrap_or_else(|e| panic!("{engine}: {e:?}"));
        let body = activation.cycle(0);
        assert_eq!(text(body, "b"), "b{phase=\"h\"}1", "{engine}");
    }
}

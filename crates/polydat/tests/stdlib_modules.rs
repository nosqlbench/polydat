// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Every module of the embedded standard library
//! (`polydat-core/stdlib/*.polydat`) builds and runs, on every engine,
//! as its own documentation calls it: each module's doc carries an
//! `Example:` block, and each statement there that calls the module is
//! compiled and run, every engine answering the same value at every
//! cycle, and none of them nothing. A module that calls a node that does
//! not exist, or passes a node an argument it does not take, fails here
//! rather than in a host's program.
//!
//! `shuffle`, which `shuffled_id` is built on, is a permutation of its
//! range when its call leaves the polynomial to it, on every engine.

use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Kernel, Provenance};

/// The interpreter under each cone mode, the closure tier and native in
/// the provenance modes each has, and pure native where the build has
/// it.
fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
        Engine::Closures(Provenance::Raw),
        Engine::Closures(Provenance::PushPull),
    ];
    if cfg!(feature = "jit") {
        all.push(Engine::Native(Provenance::Raw));
        all.push(Engine::Native(Provenance::PushPull));
        all.push(Engine::PureNative(Provenance::Raw));
    }
    all
}

/// The names an example may read besides its module's arguments: the
/// cycle, a hashed cycle (`h`) and a reading index (`reading`), as the
/// docs' examples write them.
const PRELUDE: &str = "input cycle: u64\nh := hash(cycle)\nreading := cycle\n";

/// One module of the standard library: its name and the statements of
/// its doc's `Example:` block that call it.
struct Module {
    file: String,
    name: String,
    examples: Vec<String>,
}

/// Every module the standard library's files define, with its examples.
fn modules() -> Vec<Module> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../polydat-core/stdlib");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("the standard library directory")
        .map(|e| e.expect("an entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "polydat"))
        .collect();
    files.sort();
    let mut out = Vec::new();
    for path in files {
        let text = std::fs::read_to_string(&path).expect("a standard library file");
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let Some(name) = signature_name(line) else {
                continue;
            };
            // The doc is the comment block right above the signature.
            let start = lines[..i]
                .iter()
                .rposition(|l| !l.starts_with("//"))
                .map_or(0, |p| p + 1);
            out.push(Module {
                file: path.file_name().unwrap().to_string_lossy().into_owned(),
                examples: examples(&lines[start..i], &name),
                name,
            });
        }
    }
    out
}

/// The module a line declares (`name(params) -> (outputs) := {`).
fn signature_name(line: &str) -> Option<String> {
    let (name, rest) = line.split_once('(')?;
    let declares = rest.contains("->") && line.trim_end().ends_with(":= {");
    let is_name = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    (declares && is_name).then(|| name.to_string())
}

/// The statements of a doc block that call `name`, from its first
/// `Example…:` line to the end of the block. A statement whose
/// parentheses are still open continues on the next line.
fn examples(doc: &[&str], name: &str) -> Vec<String> {
    let Some(at) = doc.iter().position(|l| {
        let l = l.trim_end();
        l.contains("Example") && l.ends_with(':')
    }) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut pending = String::new();
    for line in &doc[at + 1..] {
        let body = line.trim_start_matches('/').trim();
        if body.is_empty() && pending.is_empty() {
            continue;
        }
        pending.push(' ');
        pending.push_str(body);
        if pending.matches('(').count() > pending.matches(')').count() {
            continue;
        }
        let statement = std::mem::take(&mut pending).trim().to_string();
        if statement.contains(":=") && statement.contains(&format!("{name}(")) {
            out.push(statement);
        }
    }
    out
}

/// The outputs `statement` binds.
fn targets(statement: &str) -> Vec<String> {
    let lhs = statement.split(":=").next().unwrap();
    lhs.trim()
        .trim_matches(|c| c == '(' || c == ')')
        .split(',')
        .map(|t| t.trim().to_string())
        .collect()
}

/// Each standard library module has an example, and each example runs
/// alike on every engine.
#[test]
fn every_stdlib_module_runs_its_examples_on_every_engine() {
    let modules = modules();
    assert!(modules.len() >= 27, "found {} modules", modules.len());
    for module in &modules {
        assert!(
            !module.examples.is_empty(),
            "{}: module `{}` has no `Example:` statement that calls it",
            module.file,
            module.name
        );
        for statement in &module.examples {
            let src = format!("{PRELUDE}{statement}\n");
            let outputs = targets(statement);
            let mut want: Option<Vec<String>> = None;
            for engine in engines() {
                let mut k: Box<dyn Kernel> =
                    compile(&src, &CompileOptions::default().engine(engine)).unwrap_or_else(|e| {
                        panic!("{}: `{}` on {engine}: {e}\n{src}", module.file, module.name)
                    });
                let mut got = Vec::new();
                for cycle in 0..16u64 {
                    k.put_coordinates(&[cycle]);
                    for name in &outputs {
                        let ty = k.output_type(name).expect("the output");
                        let value = polydat::derive_support::DeclaredValue::new(k.pull(name), ty)
                            .into_untyped();
                        assert!(
                            !matches!(value, polydat::ast::Value::None),
                            "{}: `{statement}` on {engine}: `{name}` has no value at cycle {cycle}",
                            module.file
                        );
                        got.push(value.to_display_string());
                    }
                }
                match &want {
                    None => want = Some(got),
                    Some(want) => assert_eq!(
                        &got, want,
                        "{}: `{statement}` on {engine} differs from the interpreter",
                        module.file
                    ),
                }
            }
        }
    }
}

/// `shuffle` with the polynomial left to it, called by name past it,
/// and `shuffled_id` over it, each visit every value of the range once,
/// on every engine, for a range that is a power of two and one that is
/// not.
#[test]
fn a_default_shuffle_is_a_permutation_on_every_engine() {
    for size in [1000u64, 1024] {
        let src = format!(
            "input cycle: u64\n\
             a := shuffle(cycle, size: {size})\n\
             b := shuffle(cycle, 0, {size})\n\
             c := shuffled_id(input: cycle, size: {size})\n"
        );
        let mut want: Option<Vec<u64>> = None;
        for engine in engines() {
            let mut k = compile(&src, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"));
            let mut seen = vec![false; size as usize];
            let mut order = Vec::new();
            for cycle in 0..size {
                k.put_coordinates(&[cycle]);
                let a = k.pull("a").as_u64();
                assert_eq!(
                    k.pull("b").as_u64(),
                    a,
                    "{engine}: a 0 polynomial is the default"
                );
                assert_eq!(k.pull("c").as_u64(), a, "{engine}: shuffled_id is shuffle");
                assert!(a < size, "{engine}: {a} is out of [0, {size})");
                assert!(!seen[a as usize], "{engine}: {a} twice, at cycle {cycle}");
                seen[a as usize] = true;
                order.push(a);
            }
            match &want {
                None => want = Some(order),
                Some(want) => assert_eq!(&order, want, "{engine}: another order"),
            }
        }
    }
}

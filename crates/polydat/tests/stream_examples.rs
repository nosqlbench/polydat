// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The stream examples (`examples/streams_*.polydat`): each one's
//! script of host writes, its `//: ` lines, replayed on every engine and
//! provenance mode, every value its comments state checked
//! (`common::stream_script`).

use crate::common::stream_script::{Step, replay, script};
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::{Engine, JitMode, Provenance};

fn engines() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
        Engine::Interpreter(JitMode::Force),
    ];
    for p in [
        Provenance::Raw,
        Provenance::Push,
        Provenance::Pull,
        Provenance::PushPull,
    ] {
        all.push(Engine::Closures(p));
    }
    if cfg!(feature = "jit") {
        for p in [Provenance::Raw, Provenance::Pull, Provenance::PushPull] {
            all.push(Engine::Native(p));
        }
        for p in [Provenance::Raw, Provenance::PushPull] {
            all.push(Engine::PureNative(p));
        }
    }
    all
}

/// The stream examples, by name.
pub(crate) fn stream_examples() -> Vec<(String, String)> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut found: Vec<(String, String)> = std::fs::read_dir(&root)
        .expect("examples/ exists")
        .filter_map(|e| {
            let path = e.ok()?.path();
            let name = path.file_name()?.to_string_lossy().to_string();
            (name.starts_with("streams_") && name.ends_with(".polydat"))
                .then(|| (name, std::fs::read_to_string(&path).expect("readable")))
        })
        .collect();
    found.sort();
    found
}

#[test]
fn every_stream_example_answers_what_its_comments_state() {
    let examples = stream_examples();
    for name in [
        "streams_basics.polydat",
        "streams_carried.polydat",
        "streams_sliding.polydat",
        "streams_segments.polydat",
        "streams_windowed_rule.polydat",
        "streams_shared.polydat",
        "streams_writers.polydat",
        "streams_fibers.polydat",
        "streams_distributed.polydat",
        "streams_child_segments.polydat",
    ] {
        assert!(examples.iter().any(|(n, _)| n == name), "{name} is missing");
    }
    for (name, source) in &examples {
        let steps = script(source);
        assert!(
            steps.iter().any(|s| match s {
                Step::On(_, inner) => matches!(**inner, Step::Expect(..)),
                s => matches!(s, Step::Expect(..)),
            }),
            "{name} states no value"
        );
        for engine in engines() {
            let mut k = compile(source, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{name}: {engine}: {e}"));
            let pure = matches!(engine, Engine::PureNative(_));
            replay(k.as_mut(), &steps, true, pure, &format!("{name}: {engine}"));
        }
    }
}

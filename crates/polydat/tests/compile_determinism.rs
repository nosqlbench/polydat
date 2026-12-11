// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Compiling one program twice gives one program: the same nodes in
//! the same order, and every named output at the same node and port.
//!
//! A cone numbers its output ports as it finds the outputs its members
//! produce. That order was once the order of a hash map, which differs
//! from one compile to the next, so the same output of the same cone
//! had a different port in each (engines.md §2).

use polydat::dsl::compile::{CompileOptions, compile_interpreter};

/// A program whose one cone has several named outputs.
const MIXED: &str = "input cycle: u64\n\
                     h := hash(cycle)\n\
                     bucket := mod(h, 1000)\n\
                     scaled := add(mul(bucket, 3), 7)\n\
                     label := format_u64(scaled, 10)\n\
                     name := combinations(h, \"0-9A-F;0-9;A-Z\")\n";

/// The nodes of the compiled program, and where each output is.
fn layout(src: &str) -> (Vec<String>, Vec<(String, usize, usize)>) {
    let kernel = compile_interpreter(src, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{src}"));
    let program = kernel.program();
    let nodes = (0..program.node_count())
        .map(|i| program.node_meta(i).name.clone())
        .collect();
    let mut outputs: Vec<(String, usize, usize)> = program
        .output_names()
        .into_iter()
        .map(|name| {
            let (node, port) = program.resolve_output(name).expect("a named output");
            (name.to_string(), node, port)
        })
        .collect();
    outputs.sort();
    (nodes, outputs)
}

#[test]
fn a_program_compiles_to_the_same_layout_every_time() {
    let first = layout(MIXED);
    // The cone is there to be numbered when native code is built in.
    if cfg!(feature = "jit") {
        assert!(
            first.0.iter().any(|name| name.starts_with("jit_cone[")),
            "{:?}",
            first.0
        );
    }
    // A hash map's order is drawn per map, so compiles in one process
    // differed as often as compiles in separate ones.
    for round in 0..32 {
        assert_eq!(layout(MIXED), first, "compile {round}");
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The questions a host asks about values crossing a scope boundary,
//! each answered by running two programs: a parent scope and a child
//! bound under it.
//!
//! `docs/guides/host_questions.md` quotes this output, and the suite
//! holds the guide to it, so every answer there is what polydat does.
//!
//! Run with: `cargo run -p polydat --example host_questions`

use polydat::Kernel;
use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile_to_assembler};
use polydat::kernel::bind_under;

/// A kernel of `source` on the default engine.
fn kernel(source: &str) -> Box<dyn Kernel> {
    compile_to_assembler(source, &CompileOptions::default())
        .and_then(|asm| asm.compile(polydat::Engine::default()))
        .unwrap_or_else(|e| panic!("{e}\n{source}"))
}

/// A kernel of `source` bound under `parent`.
fn child_of(parent: &dyn Kernel, source: &str) -> Box<dyn Kernel> {
    bind_under(parent, kernel(source).into_program(), &[])
        .unwrap_or_else(|e| panic!("{e}\n{source}"))
}

/// What an input holds, as a host reads it without evaluating anything.
fn held(kernel: &dyn Kernel, input: &str) -> String {
    match kernel.input_value(input) {
        Some(Value::None) | None => "nothing yet".to_string(),
        Some(value) => value.to_display_string(),
    }
}

/// The parent scope: two constants and one value computed per cycle.
const PARENT: &str = "input cycle: u64\n\
                      const buckets := 16\n\
                      const table := \"users\"\n\
                      slot := hash(cycle) % buckets\n";

fn main() {
    let mut parent = kernel(PARENT);

    println!("== A constant reaches a child when the child is bound ==");
    let mut reader = child_of(
        parent.as_ref(),
        "input cycle: u64\n\
         extern buckets: u64\n\
         extern table: str\n\
         label := \"{table}/{buckets}\"\n",
    );
    println!(
        "before any cycle, buckets holds: {}",
        held(reader.as_ref(), "buckets")
    );
    println!(
        "before any cycle, table holds: {}",
        held(reader.as_ref(), "table")
    );
    reader.put_coordinates(&[0]);
    println!("label = {}", reader.pull("label").to_display_string());

    println!();
    println!("== A value computed per cycle reaches a child when the parent computes it ==");
    let mut follower = child_of(
        parent.as_ref(),
        "input cycle: u64\n\
         extern slot: u64\n\
         next := slot + 1\n",
    );
    println!(
        "before any cycle, slot holds: {}",
        held(follower.as_ref(), "slot")
    );
    for cycle in [7u64, 8] {
        parent.put_coordinates(&[cycle]);
        let slot = parent.pull("slot").to_display_string();
        follower.put_coordinates(&[cycle]);
        println!(
            "cycle {cycle}: parent slot = {slot}, child next = {}",
            follower.pull("next").to_display_string()
        );
    }

    println!();
    println!("== What a child knows when it is constructed ==");
    // Under a parent that has computed nothing yet. A child bound under
    // one that has pulled `slot` reads that pull, which the parent's
    // cell holds; it is still a value of a cycle, not a fact of the
    // scope.
    let unstarted = kernel(PARENT);
    let knows = child_of(
        unstarted.as_ref(),
        "input cycle: u64\n\
         extern buckets: u64\n\
         extern slot: u64\n\
         out := slot + buckets\n",
    );
    for (name, port_type) in knows.externs() {
        println!("{name}: {port_type} holds: {}", held(knows.as_ref(), &name));
    }

    println!();
    println!("== Needing at construction a fact about a per-cycle value ==");
    // The fact is the constant the value is made from. The child takes
    // the constant and makes the value itself.
    let mut maker = child_of(
        parent.as_ref(),
        "input cycle: u64\n\
         extern buckets: u64\n\
         slot := hash(cycle) % buckets\n",
    );
    println!(
        "at construction, buckets holds: {}",
        held(maker.as_ref(), "buckets")
    );
    for cycle in [7u64, 8] {
        parent.put_coordinates(&[cycle]);
        maker.put_coordinates(&[cycle]);
        println!(
            "cycle {cycle}: parent slot = {}, child slot = {}",
            parent.pull("slot").to_display_string(),
            maker.pull("slot").to_display_string()
        );
    }

    println!();
    println!("== A child that declares a name itself owns it ==");
    let mut owner = child_of(
        parent.as_ref(),
        "input cycle: u64\n\
         const buckets := 4\n\
         slot := hash(cycle) % buckets\n",
    );
    owner.put_coordinates(&[7]);
    println!(
        "child buckets = {}",
        owner.pull("buckets").to_display_string()
    );
    println!(
        "parent buckets = {}",
        parent.pull("buckets").to_display_string()
    );
}

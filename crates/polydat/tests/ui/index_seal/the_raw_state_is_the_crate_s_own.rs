// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The raw-state seal (engines.md §3.5): the interpreter's evaluation
// state writes a slot's register by a bare index with no type check, so
// it is the crate's own. A host writes through the `Kernel` trait, and
// an input is read by name (`Kernel::input_value`). Must not compile.
use polydat::ast::Value;
use polydat::Kernel;
fn main() {
    let mut k = polydat::dsl::compile_interpreter(
        "input p\nextern t: u64 = 2\nr := p * t\n",
        &polydat::dsl::CompileOptions::default(),
    )
    .unwrap();
    k.state().set_input(1, Value::Str("not a u64".into()));
    let _ = k.state_ref();
    let _ = k.program().create_state();
    let _ = k.input_value(1usize);
}

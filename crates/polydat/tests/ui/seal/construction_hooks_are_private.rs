// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The construction seal: the interpreter kernel's hooks that change its
// program before it is shared (`mark_inherited_outputs`, which panicked
// on a program already shared, `set_ast`, `set_traversals`,
// `set_cursor_schemas`) are crate-private, so a host cannot reach a
// program another kernel holds. Must not compile.
use polydat::dsl::compile::{compile_interpreter, CompileOptions};
fn main() {
    let mut kernel = compile_interpreter("input cycle: u64\n", &CompileOptions::default()).unwrap();
    kernel.mark_inherited_outputs(vec!["cycle".to_string()]);
}

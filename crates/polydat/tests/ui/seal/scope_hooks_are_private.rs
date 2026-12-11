// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The scope seal: the interpreter kernel's transit cells and broadcasts
// are the binder's (`replace_transit_cells`, `advance_broadcasts`,
// `shared_cells_in_scope`); a host reaches them through the `Kernel`
// trait (`set_transit_cells`, `publish_broadcasts`, `cells_in_scope`),
// as on every engine. Must not compile.
use polydat::dsl::compile::{compile_interpreter, CompileOptions};
fn main() {
    let mut kernel = compile_interpreter("input cycle: u64\n", &CompileOptions::default()).unwrap();
    kernel.replace_transit_cells(Vec::new());
}

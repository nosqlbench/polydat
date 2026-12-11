// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The index seal (engines.md §3.5): an input's position from a kernel
// of one program reads nothing of a kernel of another. A host reads an
// input by name (`input_value`, `input_default`, `input_is_cell_bound`);
// the reads by position are the kernel's sealed hooks. Must not compile.
fn main() {
    let a = polydat::dsl::compile::compile("input x\nextern e: u64 = 1\ny := x + e\n", &polydat::dsl::compile::CompileOptions::default())
        .unwrap();
    let b = polydat::dsl::compile::compile("input p\nextern t: u64 = 2\nr := p * t\n", &polydat::dsl::compile::CompileOptions::default())
        .unwrap();
    let e = a.extern_ref("e").unwrap().index();
    let _ = b.input_value_at(e);
    let _ = b.input_default_at(e);
    let _ = b.input_is_cell_bound(e);
    let _ = b.input_index("t");
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The index seal (engines.md §3.5): an output's position, read from a
// reference resolved on a kernel of one program, cannot be pulled on a
// kernel of another. The pull by position is the kernel's sealed hook,
// which only an `Accessor` or `Assigner` bound to the kernel reaches.
// Must not compile.
fn main() {
    let a = polydat::dsl::compile::compile("input x\ny := x + 1\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let mut b =
        polydat::dsl::compile::compile("input p\ninput q\nr := p * q\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let y = a.output("y").unwrap().index();
    let _ = b.pull_at(y);
}

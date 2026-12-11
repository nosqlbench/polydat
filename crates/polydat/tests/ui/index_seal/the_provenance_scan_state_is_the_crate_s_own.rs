// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The provenance-scan seal (engines.md §3.5): the provenance-scan state
// is the alternative the interpreter's dependent lists are measured
// against, and only `polydat-core`'s own tests make one. It holds no
// program of its own, so its read took a program that could be another
// kernel's. A host drives a kernel. Must not compile.
use polydat::kernel::ProvScanState;
fn main() {
    let k = polydat::dsl::compile::compile_interpreter("input p\nr := p\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let program = k.program().clone();
    let mut scan: ProvScanState = program.create_provscan_state();
    let _ = scan.pull(&program, "r");
}

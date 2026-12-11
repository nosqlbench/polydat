// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The index seal (engines.md §3.5): a compiled kernel's buffer slot is
// never in a host's hands. The slot surface's methods that resolve or
// take a slot are sealed, and a host reads slots through a `SlotReader`
// bound to the kernel. Must not compile.
use polydat::dsl::compile::{compile_to_assembler, CompileOptions};
fn main() {
    let engine = polydat::Engine::Closures(polydat::Provenance::Raw);
    let a = compile_to_assembler("input x\ny := x + 1\n", &CompileOptions::default())
        .unwrap()
        .compile_slots(engine)
        .unwrap();
    let mut b = compile_to_assembler("input p\ninput q\nr := p * q\n", &CompileOptions::default())
        .unwrap()
        .compile_slots(engine)
        .unwrap();
    let y = a.resolve_output("y").unwrap();
    let _ = b.get_slot(y);
    let _ = b.eval_for_slot(&[1, 2], y);
    let _ = b.read_vec_f32(y);
}

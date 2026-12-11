// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The index seal (engines.md §3.5): a `SlotReader` is made by `bind`,
// which resolves its slots on the kernel it is given; its fields are
// private, so it cannot be assembled from a kernel and slots found
// elsewhere. Must not compile.
use polydat::SlotReader;
use polydat::dsl::compile::{compile_to_assembler, CompileOptions};
fn main() {
    let mut b = compile_to_assembler("input p\ninput q\nr := p * q\n", &CompileOptions::default())
        .unwrap()
        .compile_slots(polydat::Engine::Closures(polydat::Provenance::Raw))
        .unwrap();
    let _ = SlotReader {
        kernel: b.as_mut(),
        outputs: Vec::new(),
        slots: vec![0],
    };
}

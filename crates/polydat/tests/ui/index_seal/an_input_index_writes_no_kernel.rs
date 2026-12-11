// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The index seal (engines.md §3.5): an extern's position, read from a
// reference resolved on a kernel of one program, cannot be written on a
// kernel of another, where it names another input. The write by
// position is the kernel's sealed hook, which only an `Assigner` bound
// to the kernel reaches. Must not compile.
use polydat::ast::Value;
fn main() {
    let a = polydat::dsl::compile::compile("input x\nextern e: u64 = 1\ny := x + e\n", &polydat::dsl::compile::CompileOptions::default())
        .unwrap();
    let mut b = polydat::dsl::compile::compile("input p\nextern s: str = \"a\"\nextern t: u64 = 2\nr := p * t\n", &polydat::dsl::compile::CompileOptions::default())
    .unwrap();
    let e = a.extern_ref("e").unwrap().index();
    let _ = b.set_input_at(e, Value::U64(9));
    let _ = b.init_input_at(e, Value::U64(9));
}

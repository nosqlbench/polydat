// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The reference seal (engines.md §3.5, carried_folds.md §5.5): the `_at`
// writes of a stream take a stream's reference, and no other: an
// extern's or a coordinate's reference names no stream, so a host cannot
// append through one. Must not compile.
fn main() {
    let mut k = polydat::dsl::compile::compile(
        "input cycle: u64\nextern e: f64 = 1.0\nextern xs: stream(f64)\n",
        &polydat::dsl::compile::CompileOptions::default(),
    )
    .unwrap();
    let e = k.extern_ref("e").unwrap();
    let c = k.coordinate("cycle").unwrap();
    k.append_at(&e, polydat::ast::Value::F64(2.0)).unwrap();
    k.close_segment_at(&c).unwrap();
}

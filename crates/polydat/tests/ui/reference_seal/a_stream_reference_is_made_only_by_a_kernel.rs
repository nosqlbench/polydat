// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The reference seal (engines.md §3.5, carried_folds.md §5.5): a
// stream's reference is made by `Kernel::stream_ref`, which resolves it
// on that kernel and gives it the kernel's program's identity; its
// fields are private, so it cannot be assembled from a position and an
// identity, or another program's identity given to it. Must not compile.
use polydat::kernel::StreamRef;
fn main() {
    let k = polydat::dsl::compile::compile(
        "input cycle: u64\nextern xs: stream(f64)\n",
        &polydat::dsl::compile::CompileOptions::default(),
    )
    .unwrap();
    let _ = StreamRef {
        index: 0,
        program: k.program_id(),
    };
}

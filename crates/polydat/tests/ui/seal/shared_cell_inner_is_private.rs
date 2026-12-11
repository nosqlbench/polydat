// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// The cell seal: a cell is the one public `SharedCell`, which a host
// makes with `SharedCell::new`; the register behind it, with its intent
// word and bit, is crate-private. Must not compile.
use polydat::kernel::SharedCellInner;
fn main() {}

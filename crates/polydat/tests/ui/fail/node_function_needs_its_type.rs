// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0
#[polydat::polydat_node(category = Math)]
fn f(x: u64, g: polydat::derive_support::Const<&polydat::derive_support::NodeFunction>) -> u64 { let _ = g; x }
fn main() {}

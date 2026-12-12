// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0
#[polydat::polydat_node(category = Math)]
fn f(x: u64, #[poly_function("fn(u64) -> u64")] g: polydat::derive_support::Const<u64>) -> u64 { x + *g }
fn main() {}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

#[polydat::polydat_node(category = Diagnostic)]
fn f(#[poly_default(1u64)] v: polydat::derive_support::DeclaredValue) -> String { v.port_type().to_string() }
fn main() {}

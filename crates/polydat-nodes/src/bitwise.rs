// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Bitwise and two-wire integer arithmetic nodes.
//!
//! These nodes operate on pairs of u64 wire inputs (no constants).
//! They complement the existing const-param arithmetic nodes (`add`,
//! `mul`, `div`, `mod`) which take one wire and one constant.
//!
//! `u64_add`, `u64_sub`, `u64_mul` and the shifts wrap: their answer is
//! defined for every pair. A division or remainder by zero, and a
//! `checked_*` operation whose exact answer is outside `u64`, have no
//! answer, and answer `None` (none_semantics.md, "Nodes that answer
//! None"); native code tests for it with one compare and branch.
//!
//! All nodes support P2 (compiled_u64 or a kit) and P3 (JIT) execution.

/// `a + b`, wrapping past `u64::MAX`.
#[polydat::polydat_node(category = Arithmetic, simd = "reg_add_i64", simd_total)]
fn u64_add(a: u64, b: u64) -> u64 {
    a.wrapping_add(b)
}

/// `a - b`, wrapping below zero.
#[polydat::polydat_node(category = Arithmetic, simd = "reg_sub_i64", simd_total)]
fn u64_sub(a: u64, b: u64) -> u64 {
    a.wrapping_sub(b)
}

/// `a * b`, wrapping past `u64::MAX`.
#[polydat::polydat_node(category = Arithmetic, simd = "reg_mul_i64", simd_total)]
fn u64_mul(a: u64, b: u64) -> u64 {
    a.wrapping_mul(b)
}

/// `a / b`, rounded toward zero; `None` when `b` is zero, since a
/// quotient by zero does not exist. The `/` operator over two `u64`s.
#[polydat::polydat_node(category = Arithmetic)]
fn u64_div(a: u64, b: u64) -> Option<u64> {
    a.checked_div(b)
}

/// `a % b`; `None` when `b` is zero, since a remainder by zero does not
/// exist. The `%` operator over two `u64`s.
#[polydat::polydat_node(category = Arithmetic)]
fn u64_mod(a: u64, b: u64) -> Option<u64> {
    a.checked_rem(b)
}

#[polydat::polydat_node(category = Arithmetic)]
fn u64_and(a: u64, b: u64) -> u64 {
    a & b
}

#[polydat::polydat_node(category = Arithmetic)]
fn u64_or(a: u64, b: u64) -> u64 {
    a | b
}

#[polydat::polydat_node(category = Arithmetic)]
fn u64_xor(a: u64, b: u64) -> u64 {
    a ^ b
}

#[polydat::polydat_node(category = Arithmetic)]
fn u64_shl(a: u64, b: u64) -> u64 {
    a.wrapping_shl(b as u32)
}

#[polydat::polydat_node(category = Arithmetic)]
fn u64_shr(a: u64, b: u64) -> u64 {
    a.wrapping_shr(b as u32)
}

#[polydat::polydat_node(category = Arithmetic)]
fn u64_not(input: u64) -> u64 {
    !input
}

/// `a + b` exactly; `None` when the sum is past `u64::MAX`. Use
/// `u64_add` for the wrapping sum.
#[polydat::polydat_node(category = Arithmetic)]
fn checked_add(a: u64, b: u64) -> Option<u64> {
    a.checked_add(b)
}

/// `a - b` exactly; `None` when `b` is greater than `a`, since the
/// difference is below zero. Use `u64_sub` for the wrapping difference.
#[polydat::polydat_node(category = Arithmetic)]
fn checked_sub(a: u64, b: u64) -> Option<u64> {
    a.checked_sub(b)
}

/// `a * b` exactly; `None` when the product is past `u64::MAX`. Use
/// `u64_mul` for the wrapping product.
#[polydat::polydat_node(category = Arithmetic)]
fn checked_mul(a: u64, b: u64) -> Option<u64> {
    a.checked_mul(b)
}

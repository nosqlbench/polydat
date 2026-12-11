// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Bitwise and two-wire integer arithmetic nodes.
//!
//! These nodes operate on pairs of wire inputs (no constants): the
//! `u64_*` forms on unsigned integers and the `i64_*` forms on signed
//! ones, the nodes the arithmetic, bitwise and shift operators lower to
//! (polydat_grammar.md §6.2). They complement the existing const-param
//! arithmetic nodes (`add`, `mul`, `div`, `mod`) which take one wire
//! and one constant.
//!
//! `u64_add`, `u64_sub`, `u64_mul`, their `i64_*` siblings and the
//! shifts wrap: their answer is defined for every pair. A division or
//! remainder by zero (and a signed one of `i64::MIN` by `-1`), and a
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

/// `!input` over an unsigned integer: every bit inverted. `!` over an
/// unsigned integer desugars to it (polydat_grammar.md §6.3).
#[polydat::polydat_node(category = Arithmetic)]
fn u64_not(input: u64) -> u64 {
    !input
}

/// `!input` over a signed integer: every bit of its two's complement
/// inverted, so `!0` is `-1` and `!-1` is `0`. `!` over a signed
/// integer desugars to it (polydat_grammar.md §6.3).
#[polydat::polydat_node(category = Arithmetic)]
fn i64_not(input: i64) -> i64 {
    !input
}

/// `a + b` over two signed integers, wrapping past either end of
/// `i64`. The `+` operator over signed integers (polydat_grammar.md
/// §6.2); native code runs it as the word's `iadd`, which is the same
/// instruction on a two's complement word as `u64_add`'s.
#[polydat::polydat_node(category = Arithmetic)]
fn i64_add(a: i64, b: i64) -> i64 {
    a.wrapping_add(b)
}

/// `a - b` over two signed integers, wrapping past either end of
/// `i64`. The `-` operator over signed integers.
#[polydat::polydat_node(category = Arithmetic)]
fn i64_sub(a: i64, b: i64) -> i64 {
    a.wrapping_sub(b)
}

/// `a * b` over two signed integers, wrapping past either end of
/// `i64`. The `*` operator over signed integers.
#[polydat::polydat_node(category = Arithmetic)]
fn i64_mul(a: i64, b: i64) -> i64 {
    a.wrapping_mul(b)
}

/// `a / b` over two signed integers, rounded toward zero; `None` when
/// `b` is zero, and when `a` is `i64::MIN` and `b` is `-1`, whose
/// quotient is past `i64::MAX`. The `/` operator over signed integers.
#[polydat::polydat_node(category = Arithmetic)]
fn i64_div(a: i64, b: i64) -> Option<i64> {
    a.checked_div(b)
}

/// `a % b` over two signed integers, with the sign of `a`; `None` when
/// `b` is zero, and when `a` is `i64::MIN` and `b` is `-1`, as for
/// `i64_div`. The `%` operator over signed integers.
#[polydat::polydat_node(category = Arithmetic)]
fn i64_mod(a: i64, b: i64) -> Option<i64> {
    a.checked_rem(b)
}

/// `-input` over a signed integer, wrapping as `i64_sub` does, so the
/// negation of `i64::MIN`, past `i64::MAX`, is `i64::MIN`. Unary `-`
/// over an integer desugars to it (polydat_grammar.md §6.3).
#[polydat::polydat_node(category = Arithmetic)]
fn i64_neg(input: i64) -> i64 {
    input.wrapping_neg()
}

/// `a & b` over two signed integers, bit by bit on their two's
/// complement. The `&` operator over signed integers.
#[polydat::polydat_node(category = Arithmetic)]
fn i64_and(a: i64, b: i64) -> i64 {
    a & b
}

/// `a | b` over two signed integers, bit by bit on their two's
/// complement. The `|` operator over signed integers.
#[polydat::polydat_node(category = Arithmetic)]
fn i64_or(a: i64, b: i64) -> i64 {
    a | b
}

/// `a ^ b` over two signed integers, bit by bit on their two's
/// complement. The `^` operator over signed integers.
#[polydat::polydat_node(category = Arithmetic)]
fn i64_xor(a: i64, b: i64) -> i64 {
    a ^ b
}

/// `a << b` over a signed integer, by the low six bits of the count
/// `b`, as `u64_shl` shifts. The `<<` operator over a signed integer.
#[polydat::polydat_node(category = Arithmetic)]
fn i64_shl(a: i64, b: u64) -> i64 {
    a.wrapping_shl(b as u32)
}

/// `a >> b` over a signed integer: the arithmetic shift, which copies
/// the sign bit in, by the low six bits of the count `b`. So `-8 >> 1`
/// is `-4`. The `>>` operator over a signed integer.
#[polydat::polydat_node(category = Arithmetic)]
fn i64_shr(a: i64, b: u64) -> i64 {
    a.wrapping_shr(b as u32)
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

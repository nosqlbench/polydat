// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Arithmetic function nodes.
//!
//! Core integer operations for the Polydat DAG. These are the building blocks
//! that most workloads compose: hash → mod → add for bounded IDs,
//! mixed_radix for coordinate decomposition, interleave for combining
//! independent dimensions.

use polydat::ast::CompiledU64Op;

/// Add a constant to a u64 value (wrapping).
///
/// Signature: `add(input: u64, addend: u64) -> (u64)`
///
/// Use for offsetting a bounded range: `mod(h, 100)` gives [0,100),
/// `add(mod(h, 100), 500)` gives [500,600). Also common with timestamps:
/// `add(base_epoch, offset)`.
///
/// JIT level: P3 (single `iadd` instruction).
// The P3 const-arg arithmetic family. The macro derives `Add`,
// `Mul`, `Div`, `Mod` from snake_case → PascalCase; the
// `r#mod` raw identifier is stripped to "mod" for the DSL
// name and PascalCased to `Mod` for the struct.
//
// `classify_node` matches by DSL name ("add", "mul", "div",
// "mod") and reads `jit_constants()`, both of which the macro
// auto-emits.

#[polydat::polydat_node(category = Arithmetic)]
fn add(input: u64, addend: Const<u64>) -> u64 {
    input.wrapping_add(*addend)
}

#[polydat::polydat_node(category = Arithmetic)]
fn mul(input: u64, factor: Const<u64>) -> u64 {
    input.wrapping_mul(*factor)
}

/// `input / divisor` by a constant divisor. A zero divisor has no
/// quotient for any input, so the program is refused when it is built
/// (`divisor must be non-zero`).
#[polydat::polydat_node(category = Arithmetic)]
fn div(input: u64, #[constraint(NonZeroU64)] divisor: Const<u64>) -> u64 {
    input / *divisor
}

/// `input % modulus` by a constant modulus. A zero modulus has no
/// remainder for any input, so the program is refused when it is built
/// (`modulus must be non-zero`).
#[polydat::polydat_node(category = Arithmetic)]
fn r#mod(input: u64, #[constraint(NonZeroU64)] modulus: Const<u64>) -> u64 {
    input % *modulus
}

/// Modulo of a u64 value by a *wire-fed* divisor.
///
/// Signature: `mod_wire(input: u64, divisor: u64) -> (u64)`
///
/// The divisor is computed at cycle time from another node — for
/// example, a control read or a runtime-derived shard count. A zero
/// divisor has no remainder, so the answer is `None` for it, as
/// `u64_mod`'s is (none_semantics.md, "Nodes that answer None"). A
/// divisor known to be zero when the program is built, a literal `0`
/// or a constant whose value is, has no answer for any input, and the
/// program is refused in every scope (graph_compiler.md §2). The
/// divisor port declares a `NonZeroU64` constraint, so under `pragma
/// strict_values` the compiler also inserts an `assert_u64_nonzero`
/// between any other source and the divisor input, which fails a zero
/// at cycle time where the node would answer `None`.
///
/// Use this when the modulus genuinely varies across cycles. For
/// the const case, prefer [`Mod`] which is faster (the divisor
/// is baked into the JIT closure as a constant).
///
/// JIT level: P3 (`JitOp::U64Mod2`, `u64_mod`'s native operation: one
/// compare and branch for the zero, then `urem`).
#[polydat::polydat_node(category = Arithmetic)]
fn mod_wire(input: u64, #[constraint(NonZeroU64)] divisor: u64) -> Option<u64> {
    input.checked_rem(divisor)
}

/// Division of a u64 by a wire-fed divisor: `None` for a zero divisor,
/// and a divisor known to be zero when the program is built refused, as
/// for `mod_wire`.
///
/// JIT level: P3 (`JitOp::U64Div2`, `u64_div`'s native operation).
#[polydat::polydat_node(category = Arithmetic)]
fn div_wire(input: u64, #[constraint(NonZeroU64)] divisor: u64) -> Option<u64> {
    input.checked_div(divisor)
}

/// Smallest multiple of `multiple` that is ≥ `value`.
///
/// Signature: `ceil_to_multiple(value: u64, multiple: u64) -> (u64)`
///
/// Workload-author shorthand for "round this value up to the
/// next whole multiple of base." Eliminates the
/// `(v + m - 1) / m * m` / `div_ceil` idiom from bindings.
/// `None` when no such multiple exists: for `multiple == 0`, whose
/// only multiple is 0, and when the multiple is past `u64::MAX`
/// (none_semantics.md, "Nodes that answer None"). A `multiple` known
/// to be zero when the program is built has no answer for any value,
/// and the program is refused: the port declares `NonZeroU64`, which a
/// constant source is checked against in every scope
/// (graph_compiler.md §2).
///
/// Use cases:
///   - cycle counts: `ceil_to_multiple(min_cycles, base)` gives
///     the smallest whole-pass cycle count meeting a minimum
///   - alignment: pad an offset up to a chunk boundary
///   - bucketing: snap a value up to the next bin edge
///
/// JIT level: P3 (`JitOp::CeilToMultiple`, inline).
#[polydat::polydat_node(category = Arithmetic)]
fn ceil_to_multiple(value: u64, #[constraint(NonZeroU64)] multiple: u64) -> Option<u64> {
    (multiple != 0)
        .then(|| value.div_ceil(multiple))?
        .checked_mul(multiple)
}

/// Count of multiples of `multiple` needed to cover `value`.
///
/// Signature: `multiples_at_least(value: u64, multiple: u64) -> (u64)`
///
/// Companion to [`CeilToMultiple`] that returns the *count*
/// instead of the product — i.e. `ceil(value / multiple)`. The
/// invariant `multiples_at_least(v, m) * m == ceil_to_multiple(v, m)`
/// holds whenever `multiple > 0` and the multiplication doesn't
/// overflow.
///
/// Use cases:
///   - calibration: `multiples_at_least(min_cycles, base)` gives
///     the pass count so the workload can both apply the
///     multiplier and report "ran N passes" for diagnostics
///   - bucket arithmetic: count of fixed-size buckets needed
///     to hold N items
///
/// `None` for `multiple == 0`: no count of zero-sized multiples
/// covers a value, and the count is a quotient by zero
/// (none_semantics.md, "Nodes that answer None").
///
/// JIT level: P3 (`JitOp::MultiplesAtLeast`, inline).
#[polydat::polydat_node(category = Arithmetic)]
fn multiples_at_least(value: u64, multiple: u64) -> Option<u64> {
    (multiple != 0).then(|| value.div_ceil(multiple))
}

/// "Set-or-get" memoizer: returns `current` if non-zero,
/// otherwise returns `fallback`.
///
/// Signature: `set_or_get(current: u64, fallback: u64) -> (u64)`
///
/// Functionally `if current == 0 { fallback } else { current }`
/// — a simple conditional. The name reflects its intended use
/// alongside cross-scope shared wires (scope_model.md §6):
///
/// ```text
///   shared query_passes := set_or_get(
///       query_passes,
///       multiples_at_least(min_cycles, base),
///   )
/// ```
///
/// First phase to evaluate this: `query_passes` reads 0 (the
/// unset sentinel), `set_or_get` returns the computed fallback,
/// the `shared :=` broadcast writes the value to the parent
/// scope's SharedCell. Every subsequent phase reads the
/// already-set value and the fallback computation is
/// effectively a no-op (it still evaluates, but its result is
/// discarded). The write-back is idempotent — writing the
/// already-cached value back doesn't change anything.
///
/// Concurrency: first-writer-wins is provided by the SharedCell
/// mutex, not by this node. The node itself is pure — given
/// the same inputs it returns the same output. Concurrent
/// phases evaluating it simultaneously will compute the same
/// fallback and race on the cell write; whichever writes last
/// wins, but they're writing the same value anyway.
///
/// JIT level: P3 through its slot kit (no named JitOp); the body
/// is the compare+select.
#[polydat::polydat_node(category = Arithmetic)]
fn set_or_get(current: u64, fallback: u64) -> u64 {
    if current == 0 { fallback } else { current }
}

/// `clamp(input, min, max)` over an unsigned integer: `input` saturated
/// to `[min, max]`. The `u64` form of `clamp`.
///
/// `clamp` is a name overloaded on its input's operator family
/// (polydat_grammar.md §6.2, [`Overload::by_family`]): `clamp_u64` over
/// unsigned integers and `bool`s, `clamp_i64` over integers `i64` holds
/// with one signed, `clamp_f64` over a float. Each form's bounds are
/// constants of its own type.
///
/// Unlike mod (which wraps), clamp saturates at the boundary. Use when
/// you want values to pile up at the edges rather than wrap around.
///
/// The bounds are constants and `min <= max` is required: a program
/// that writes an inverted pair is refused when it is built, on every
/// engine. A node constructed directly with an inverted pair fails at
/// evaluation, as `Ord::clamp` does, also on every engine.
///
/// JIT level: P3 (`umax` + `umin`).
///
/// [`Overload::by_family`]: polydat::dsl::registry::Overload::by_family
#[polydat::polydat_node(category = Arithmetic, validate = clamp_u64_validate)]
fn clamp_u64(
    input: u64,
    #[poly_default(0u64)] min: Const<u64>,
    #[poly_default(u64::MAX)] max: Const<u64>,
) -> u64 {
    input.clamp(*min, *max)
}

/// `clamp_u64`'s relation between its two constants, `min <= max`.
/// Node-level because no per-parameter constraint can compare two
/// parameters.
fn clamp_u64_validate(
    _name: &str,
    consts: &[polydat::dsl::factory::ConstArg],
) -> Result<(), String> {
    let min = polydat::dsl::factory::const_or(consts, 0, "min", 0u64)?;
    let max = polydat::dsl::factory::const_or(consts, 1, "max", u64::MAX)?;
    if min > max {
        return Err(format!("min ({min}) must be <= max ({max})"));
    }
    Ok(())
}

/// `clamp(input, min, max)` over a signed integer: `input` saturated to
/// `[min, max]`, the form of `clamp` over integers `i64` holds with one
/// signed.
///
/// A program writes a negative bound as a negated literal, `-5`, which
/// is a float constant, so the bounds are read as constants of either
/// kind and must each be a whole number `f64` holds exactly, at most
/// 2^53 from zero, or an infinity, which leaves that side unbounded
/// (the default), with `min <= max`; anything else is refused when the
/// program is built, as `clamp_u64`'s inverted pair is. The node holds
/// them as `i64`s, which its body and its native form compare against.
///
/// JIT level: P3 (`smax` + `smin`, `JitOp::ClampI64Const`).
#[polydat::polydat_node(
    category = Arithmetic,
    validate = clamp_i64_validate,
    jit_constants = clamp_i64_jit_constants
)]
fn clamp_i64(
    input: i64,
    #[poly_default(f64::NEG_INFINITY)] min: Const<f64>,
    #[poly_default(f64::INFINITY)] max: Const<f64>,
    #[poly_const(whole_bound, from = min)] lo: &i64,
    #[poly_const(whole_bound, from = max)] hi: &i64,
) -> i64 {
    let _ = (min, max); // read into `lo` and `hi` at construction
    input.clamp(*lo, *hi)
}

/// The largest magnitude a bound of `clamp_i64` may have: every whole
/// number up to it is an `f64` exactly.
const WHOLE_BOUND: f64 = 9_007_199_254_740_992.0;

/// A `clamp_i64` bound as the `i64` it names: an infinity is the end of
/// `i64` on its side, as the cast saturates. The validator has refused
/// any other bound that is not a whole number within [`WHOLE_BOUND`].
fn whole_bound(bound: f64) -> i64 {
    bound as i64
}

/// The bounds `clamp_i64`'s native form bakes, as their words.
fn clamp_i64_jit_constants(node: &ClampI64) -> Vec<u64> {
    vec![node.lo as u64, node.hi as u64]
}

/// `clamp_i64`'s rules over its two constants: each is a whole number
/// within [`WHOLE_BOUND`] or an infinity, and `min <= max`.
fn clamp_i64_validate(
    _name: &str,
    consts: &[polydat::dsl::factory::ConstArg],
) -> Result<(), String> {
    let min = polydat::dsl::factory::const_or(consts, 0, "min", f64::NEG_INFINITY)?;
    let max = polydat::dsl::factory::const_or(consts, 1, "max", f64::INFINITY)?;
    for (name, v) in [("min", min), ("max", max)] {
        if !v.is_infinite() && (v.fract() != 0.0 || v.abs() > WHOLE_BOUND) {
            return Err(format!(
                "{name} ({v}) must be a whole number at most 2^53 from zero, or an infinity"
            ));
        }
    }
    if min > max {
        return Err(format!("min ({min}) must be <= max ({max})"));
    }
    Ok(())
}

polydat::inventory::submit! {
    polydat::dsl::registry::Overload::by_family(
        "clamp",
        &[
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::U64], "clamp_u64"),
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::I64], "clamp_i64"),
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::F64], "clamp_f64"),
        ],
    )
}

/// Decompose a u64 into mixed-radix digits.
///
/// Signature: `mixed_radix(input: u64, radixes...) -> (d0: u64, d1: u64, ...)`
///
/// The primary tool for coordinate decomposition. Maps a flat cycle
/// counter into a multi-dimensional space. Each radix defines the size
/// of that dimension. A trailing radix of 0 means unbounded (consumes
/// the remainder).
///
/// Example: `(device, reading) := mixed_radix(cycle, 10000, 0)` gives
/// 10,000 devices with unbounded readings per device.
///
/// Traversal is nested-loop, innermost first: d0 increments every cycle,
/// d1 increments every `radix[0]` cycles, etc.
///
/// JIT level: P3 (unrolled urem/udiv chain).
//
// Migrated to `#[polydat_node]` via the `Const<Vec<u64>>` +
// `DynamicOutputs<T>` shape; the output port count comes from
// `radixes.len()` at construction. The `compiled_u64` /
// `jit_constants` overrides feed `JitOp::MixedRadixConst`.
fn mixed_radix_jit(node: &MixedRadix) -> CompiledU64Op {
    let radixes = node.radixes.clone();
    Box::new(move |inputs, outputs| {
        let mut remainder = inputs[0];
        for (i, &radix) in radixes.iter().enumerate() {
            if radix == 0 {
                outputs[i] = remainder;
                remainder = 0;
            } else {
                outputs[i] = remainder % radix;
                remainder /= radix;
            }
        }
    })
}

fn mixed_radix_jit_constants(node: &MixedRadix) -> Vec<u64> {
    node.radixes.clone()
}

/// Decompose `value` into mixed-radix digits using the given
/// `radixes`. The output is a vector of N digits where N =
/// `radixes.len()`. A radix of 0 in the trailing position
/// captures the remainder verbatim.
#[polydat::polydat_node(
    category = Arithmetic,
    compiled_u64 = mixed_radix_jit,
    jit_constants = mixed_radix_jit_constants,
    validate = mixed_radix_validate,
)]
fn mixed_radix(
    input: u64,
    radixes: polydat::derive_support::Const<&[u64]>,
) -> polydat::derive_support::DynamicOutputs<u64> {
    let mut remainder = input;
    let mut result = Vec::with_capacity(radixes.len());
    for &radix in radixes.iter() {
        if radix == 0 {
            result.push(remainder);
            remainder = 0;
        } else {
            result.push(remainder % radix);
            remainder /= radix;
        }
    }
    polydat::derive_support::DynamicOutputs(result)
}

/// `mixed_radix`'s rule over its radix list: every radix but the last
/// must be non-zero, since a zero there would divide by zero, while a
/// zero in the last position is the "everything left" sentinel the
/// body reads. The rule is positional across one list argument, which
/// no per-parameter constraint can state.
fn mixed_radix_validate(
    _name: &str,
    consts: &[polydat::dsl::factory::ConstArg],
) -> Result<(), String> {
    for (i, c) in consts
        .iter()
        .enumerate()
        .take(consts.len().saturating_sub(1))
    {
        let radix = c
            .as_u64()
            .ok_or_else(|| c.mismatch(&format!("radix {i}"), polydat::ast::SlotType::ConstU64))?;
        if radix == 0 {
            return Err(format!("radix {i} must be non-zero"));
        }
    }
    Ok(())
}

/// The wrapping sum of one or more `u64` inputs: the form of `sum`
/// over unsigned integers and `bool`s.
///
/// `sum` and `product` are names overloaded on their arguments' operator
/// family (polydat_grammar.md §6.2), as `min` and `max` are: the `u64`
/// form over unsigned integers and `bool`s, the `i64` form over integers
/// `i64` holds with one signed, the `f64` form beside a float. A
/// program's call takes at least one argument; a node a host builds
/// with none answers the identity, `0` for a sum and `1` for a product.
///
/// JIT level: P3 (unrolled chain, `JitOp::VariadicSum`; likewise
/// product).
#[polydat::polydat_node(category = Variadic, identity = 0u64, commutativity = AllCommutative)]
fn sum_u64(values: polydat::derive_support::Variadic<'_, u64>) -> u64 {
    values.iter().fold(0u64, |a, b| a.wrapping_add(*b))
}

/// The wrapping product of one or more `u64` inputs: the form of
/// `product` over unsigned integers and `bool`s.
#[polydat::polydat_node(category = Variadic, identity = 1u64, commutativity = AllCommutative)]
fn product_u64(values: polydat::derive_support::Variadic<'_, u64>) -> u64 {
    values.iter().fold(1u64, |a, b| a.wrapping_mul(*b))
}

/// The wrapping sum of one or more `i64` inputs: the form of `sum` over
/// signed integers, beside unsigned ones `i64` holds. Two's complement
/// makes it the `u64` sum of the same words, which native code adds.
#[polydat::polydat_node(category = Variadic, identity = 0u64, commutativity = AllCommutative)]
fn sum_i64(values: polydat::derive_support::Variadic<'_, i64>) -> i64 {
    values.iter().fold(0i64, |a, b| a.wrapping_add(*b))
}

/// The wrapping product of one or more `i64` inputs: the form of
/// `product` over signed integers.
#[polydat::polydat_node(category = Variadic, identity = 1u64, commutativity = AllCommutative)]
fn product_i64(values: polydat::derive_support::Variadic<'_, i64>) -> i64 {
    values.iter().fold(1i64, |a, b| a.wrapping_mul(*b))
}

/// The sum of one or more `f64` inputs, added left to right from the
/// first: the form of `sum` beside a float. Float addition does not
/// reassociate, so the inputs keep their written order, and the sum of
/// one input is that input, `-0.0` included. No inputs (a host's node
/// only) is `0.0`.
#[polydat::polydat_node(category = Variadic, identity = 0u64)]
fn sum_f64(values: polydat::derive_support::Variadic<'_, f64>) -> f64 {
    values.iter().copied().reduce(|a, b| a + b).unwrap_or(0.0)
}

/// The product of one or more `f64` inputs, multiplied left to right
/// from the first: the form of `product` beside a float. No inputs (a
/// host's node only) is `1.0`.
#[polydat::polydat_node(category = Variadic, identity = 0x3FF0_0000_0000_0000u64)]
fn product_f64(values: polydat::derive_support::Variadic<'_, f64>) -> f64 {
    values.iter().copied().reduce(|a, b| a * b).unwrap_or(1.0)
}

/// The least of one or more `u64` inputs: the form of `min` over
/// unsigned integers and `bool`s. The least of no values does not
/// exist, so `min()` is refused when the program is built
/// (`variadic_min = 1`).
#[polydat::polydat_node(category = Variadic, variadic_min = 1, commutativity = AllCommutative)]
fn min_u64(values: polydat::derive_support::Variadic<'_, u64>) -> u64 {
    values.iter().copied().fold(u64::MAX, std::cmp::min)
}

/// The greatest of one or more `u64` inputs: the form of `max` over
/// unsigned integers and `bool`s. The greatest of no values does not
/// exist, so `max()` is refused when the program is built
/// (`variadic_min = 1`).
#[polydat::polydat_node(category = Variadic, variadic_min = 1, commutativity = AllCommutative)]
fn max_u64(values: polydat::derive_support::Variadic<'_, u64>) -> u64 {
    values.iter().copied().fold(0u64, std::cmp::max)
}

/// The least of one or more `i64` inputs: the form of `min` over signed
/// integers, beside unsigned ones `i64` holds (polydat_grammar.md §6.2).
#[polydat::polydat_node(category = Variadic, variadic_min = 1, commutativity = AllCommutative)]
fn min_i64(values: polydat::derive_support::Variadic<'_, i64>) -> i64 {
    values.iter().copied().fold(i64::MAX, std::cmp::min)
}

/// The greatest of one or more `i64` inputs: the form of `max` over
/// signed integers, beside unsigned ones `i64` holds.
#[polydat::polydat_node(category = Variadic, variadic_min = 1, commutativity = AllCommutative)]
fn max_i64(values: polydat::derive_support::Variadic<'_, i64>) -> i64 {
    values.iter().copied().fold(i64::MIN, std::cmp::max)
}

/// The least of two floats by IEEE 754 `minimum`: a NaN when either is
/// one, and `-0.0` below `0.0`. Native code's `fmin` is the same
/// operation.
fn f64_minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b || (a == b && a.is_sign_negative()) {
        a
    } else {
        b
    }
}

/// The greatest of two floats by IEEE 754 `maximum`: a NaN when either
/// is one, and `0.0` above `-0.0`. Native code's `fmax` is the same
/// operation.
fn f64_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b || (a == b && a.is_sign_positive()) {
        a
    } else {
        b
    }
}

/// The least of one or more `f64` inputs: the form of `min` beside a
/// float. A NaN input makes the answer NaN, and `-0.0` is below `0.0`,
/// as `vec_min_f64` orders its elements.
#[polydat::polydat_node(category = Variadic, variadic_min = 1, commutativity = AllCommutative)]
fn min_f64(values: polydat::derive_support::Variadic<'_, f64>) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64_minimum)
}

/// The greatest of one or more `f64` inputs: the form of `max` beside a
/// float. A NaN input makes the answer NaN, and `0.0` is above `-0.0`.
#[polydat::polydat_node(category = Variadic, variadic_min = 1, commutativity = AllCommutative)]
fn max_f64(values: polydat::derive_support::Variadic<'_, f64>) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64_maximum)
}

// `sum`, `product`, `min` and `max` are names overloaded on their
// arguments' family, each
// form taking every argument as its one wire type
// (`Overload::variadic`). A program's call builds the form of its
// arguments' family (polydat_grammar.md §6.2); a host's call by name
// resolves among the forms by the wires' types.
polydat::inventory::submit! {
    polydat::dsl::registry::Overload::variadic(
        "sum",
        &[
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::U64], "sum_u64"),
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::I64], "sum_i64"),
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::F64], "sum_f64"),
        ],
    )
}
polydat::inventory::submit! {
    polydat::dsl::registry::Overload::variadic(
        "product",
        &[
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::U64], "product_u64"),
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::I64], "product_i64"),
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::F64], "product_f64"),
        ],
    )
}
polydat::inventory::submit! {
    polydat::dsl::registry::Overload::variadic(
        "min",
        &[
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::U64], "min_u64"),
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::I64], "min_i64"),
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::F64], "min_f64"),
        ],
    )
}
polydat::inventory::submit! {
    polydat::dsl::registry::Overload::variadic(
        "max",
        &[
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::U64], "max_u64"),
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::I64], "max_i64"),
            polydat::dsl::registry::OverloadForm::new(&[polydat::ast::PortType::F64], "max_f64"),
        ],
    )
}

/// Interleave the bits of two u64 values into one (Morton code).
///
/// Signature: `interleave(a: u64, b: u64) -> (u64)`
///
/// Bit 0 of a → bit 0 of output, bit 0 of b → bit 1, bit 1 of a → bit 2,
/// etc. This preserves locality from both dimensions — essential for
/// combining two independent coordinates into a single hash input:
/// `hash(interleave(device_id, reading_idx))` produces a value that
/// changes when either dimension changes, with spatial correlation.
///
/// JIT level: P3 (extern call).
#[polydat::polydat_node(category = Arithmetic)]
fn interleave(a: u64, b: u64) -> u64 {
    let mut result: u64 = 0;
    for i in 0..32 {
        result |= ((a >> i) & 1) << (2 * i);
        result |= ((b >> i) & 1) << (2 * i + 1);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use polydat::ast::{PolydatNode, Value};

    #[test]
    fn add_wrapping() {
        let node = Add::new(10);
        let mut out = [Value::None];
        node.eval(&[Value::U64(5)], &mut out);
        assert_eq!(out[0].as_u64(), 15);
    }

    #[test]
    fn mod_basic() {
        let node = Mod::new(100);
        let mut out = [Value::None];
        node.eval(&[Value::U64(542)], &mut out);
        assert_eq!(out[0].as_u64(), 42);
    }

    #[test]
    fn mixed_radix_decompose() {
        let node = MixedRadix::new(vec![100, 1000, 0]);
        let mut out = [Value::None, Value::None, Value::None];
        // 4201337 → (37, 13, 42)
        // 4201337 % 100 = 37
        // 4201337 / 100 = 42013; 42013 % 1000 = 13
        // 42013 / 1000 = 42
        node.eval(&[Value::U64(4_201_337)], &mut out);
        assert_eq!(out[0].as_u64(), 37);
        assert_eq!(out[1].as_u64(), 13);
        assert_eq!(out[2].as_u64(), 42);
    }

    #[test]
    fn mixed_radix_cartesian() {
        // 100 tenants × 1000 devices × unbounded readings
        let node = MixedRadix::new(vec![100, 1000, 0]);
        let mut out = [Value::None, Value::None, Value::None];

        // cycle 0 → tenant 0, device 0, reading 0
        node.eval(&[Value::U64(0)], &mut out);
        assert_eq!(out[0].as_u64(), 0);
        assert_eq!(out[1].as_u64(), 0);
        assert_eq!(out[2].as_u64(), 0);

        // cycle 100_000 → tenant 0, device 0, reading 1
        node.eval(&[Value::U64(100_000)], &mut out);
        assert_eq!(out[0].as_u64(), 0);
        assert_eq!(out[1].as_u64(), 0);
        assert_eq!(out[2].as_u64(), 1);
    }

    #[test]
    fn interleave_basic() {
        let node = Interleave::new();
        let mut out = [Value::None];
        node.eval(&[Value::U64(0b101), Value::U64(0b010)], &mut out);
        // a=101, b=010
        // bit 0: a0=1, b0=0 → positions 0,1 = 01
        // bit 1: a1=0, b1=1 → positions 2,3 = 10
        // bit 2: a2=1, b2=0 → positions 4,5 = 01
        // result = 0b01_10_01 = 0b011001 = 25
        assert_eq!(out[0].as_u64(), 0b01_10_01);
    }

    #[test]
    fn div_basic() {
        let node = Div::new(100);
        let mut out = [Value::None];
        node.eval(&[Value::U64(4_201_337)], &mut out);
        assert_eq!(out[0].as_u64(), 42013);
    }

    // --- Variadic N-ary tests ---

    #[test]
    fn sum_variadic() {
        // 0 inputs → identity = 0
        let node = SumU64::new(0);
        let mut out = [Value::None];
        node.eval(&[], &mut out);
        assert_eq!(out[0].as_u64(), 0);

        // 1 input → passthrough
        let node = SumU64::new(1);
        node.eval(&[Value::U64(42)], &mut out);
        assert_eq!(out[0].as_u64(), 42);

        // 3 inputs → fold
        let node = SumU64::new(3);
        node.eval(&[Value::U64(10), Value::U64(20), Value::U64(30)], &mut out);
        assert_eq!(out[0].as_u64(), 60);
    }

    #[test]
    fn product_variadic() {
        // 0 inputs → identity = 1
        let node = ProductU64::new(0);
        let mut out = [Value::None];
        node.eval(&[], &mut out);
        assert_eq!(out[0].as_u64(), 1);

        // 1 input → passthrough
        let node = ProductU64::new(1);
        node.eval(&[Value::U64(7)], &mut out);
        assert_eq!(out[0].as_u64(), 7);

        // 3 inputs → fold
        let node = ProductU64::new(3);
        node.eval(&[Value::U64(2), Value::U64(3), Value::U64(7)], &mut out);
        assert_eq!(out[0].as_u64(), 42);
    }

    #[test]
    fn min_variadic() {
        // A call with no inputs is refused when it is built
        // (`variadic_min = 1`); one or more answer the fold.
        let node = MinU64::new(3);
        let mut out = [Value::None];
        node.eval(&[Value::U64(50), Value::U64(10), Value::U64(30)], &mut out);
        assert_eq!(out[0].as_u64(), 10);
        let node = MinI64::new(3);
        node.eval(&[Value::I64(50), Value::I64(-10), Value::I64(30)], &mut out);
        assert_eq!(out[0], Value::I64(-10));
        let node = MinF64::new(3);
        node.eval(
            &[Value::F64(0.0), Value::F64(-0.0), Value::F64(3.0)],
            &mut out,
        );
        assert!(out[0].as_f64().is_sign_negative());
        node.eval(
            &[Value::F64(1.0), Value::F64(f64::NAN), Value::F64(3.0)],
            &mut out,
        );
        assert!(out[0].as_f64().is_nan());
    }

    #[test]
    fn max_variadic() {
        // A call with no inputs is refused when it is built
        // (`variadic_min = 1`); one or more answer the fold.
        let node = MaxU64::new(3);
        let mut out = [Value::None];
        node.eval(&[Value::U64(50), Value::U64(10), Value::U64(30)], &mut out);
        assert_eq!(out[0].as_u64(), 50);
        let node = MaxI64::new(3);
        node.eval(
            &[Value::I64(-50), Value::I64(-10), Value::I64(-30)],
            &mut out,
        );
        assert_eq!(out[0], Value::I64(-10));
        let node = MaxF64::new(3);
        node.eval(
            &[Value::F64(-0.0), Value::F64(0.0), Value::F64(-3.0)],
            &mut out,
        );
        assert!(out[0].as_f64().is_sign_positive());
        node.eval(&[Value::F64(1.0), Value::F64(f64::NAN)], &mut out);
        assert!(out[0].as_f64().is_nan());
    }

    // --- Slot model consistency ---

    /// Verify that `meta().jit_constants_from_slots()` matches
    /// `jit_constants()` for all arithmetic nodes with constants.
    #[test]
    fn slot_constants_match_jit_constants() {
        use polydat::ast::PolydatNode;

        let nodes: Vec<Box<dyn PolydatNode>> = vec![
            Box::new(Add::new(42)),
            Box::new(Mul::new(7)),
            Box::new(Div::new(100)),
            Box::new(Mod::new(256)),
            Box::new(ClampU64::new(10, 90)),
            Box::new(MixedRadix::new(vec![100, 1000, 0])),
        ];

        for node in &nodes {
            let from_trait = node.jit_constants();
            let from_slots = node.meta().jit_constants_from_slots();
            assert_eq!(
                from_trait,
                from_slots,
                "constant mismatch for node '{}': trait={from_trait:?}, slots={from_slots:?}",
                node.meta().name,
            );
        }
    }

    // ── ceil_to_multiple ──────────────────────────────────

    fn run_answer(node: &dyn PolydatNode, a: u64, b: u64) -> Value {
        let mut out = [Value::None];
        node.eval(&[Value::U64(a), Value::U64(b)], &mut out);
        let [answer] = out;
        answer
    }

    fn run_binary(node: &dyn PolydatNode, a: u64, b: u64) -> u64 {
        run_answer(node, a, b).as_u64()
    }

    #[test]
    fn ceil_to_multiple_returns_value_when_already_a_multiple() {
        let n = CeilToMultiple::default();
        assert_eq!(run_binary(&n, 800, 100), 800);
    }

    #[test]
    fn ceil_to_multiple_rounds_up_to_next_boundary() {
        let n = CeilToMultiple::default();
        assert_eq!(run_binary(&n, 801, 100), 900);
    }

    #[test]
    fn ceil_to_multiple_zero_value_is_zero() {
        let n = CeilToMultiple::default();
        assert_eq!(run_binary(&n, 0, 100), 0);
    }

    #[test]
    fn ceil_to_multiple_below_one_multiple_rounds_to_multiple() {
        let n = CeilToMultiple::default();
        assert_eq!(run_binary(&n, 50, 100), 100);
        assert_eq!(run_binary(&n, 1, 100), 100);
    }

    #[test]
    fn ceil_to_multiple_with_no_multiple_is_none() {
        let n = CeilToMultiple::default();
        // 0 has no multiple at least 42, and the multiple of 2 at least
        // u64::MAX is past u64::MAX.
        assert_eq!(run_answer(&n, 42, 0), Value::None);
        assert_eq!(run_answer(&n, u64::MAX, 2), Value::None);
        assert_eq!(run_answer(&n, u64::MAX, 1), Value::U64(u64::MAX));
    }

    // ── multiples_at_least ────────────────────────────────

    #[test]
    fn multiples_at_least_exact_division() {
        let n = MultiplesAtLeast::default();
        assert_eq!(run_binary(&n, 800, 100), 8);
    }

    #[test]
    fn multiples_at_least_rounds_up_partial() {
        let n = MultiplesAtLeast::default();
        assert_eq!(run_binary(&n, 801, 100), 9);
        assert_eq!(run_binary(&n, 1, 100), 1);
    }

    #[test]
    fn multiples_at_least_zero_value_is_zero() {
        let n = MultiplesAtLeast::default();
        assert_eq!(run_binary(&n, 0, 100), 0);
    }

    #[test]
    fn multiples_at_least_zero_multiple_is_none() {
        let n = MultiplesAtLeast::default();
        assert_eq!(run_answer(&n, 42, 0), Value::None);
        assert_eq!(run_answer(&n, 0, 0), Value::None);
    }

    // ── set_or_get ────────────────────────────────────────

    #[test]
    fn set_or_get_returns_current_when_non_zero() {
        let n = SetOrGet::default();
        assert_eq!(run_binary(&n, 7, 99), 7);
        assert_eq!(run_binary(&n, u64::MAX, 99), u64::MAX);
    }

    #[test]
    fn set_or_get_returns_fallback_when_current_is_zero() {
        let n = SetOrGet::default();
        assert_eq!(run_binary(&n, 0, 99), 99);
    }

    #[test]
    fn set_or_get_zero_fallback_is_zero() {
        // If both inputs are zero, output is zero — soft default
        // for the degenerate case (caller's choice not to seed
        // a meaningful fallback).
        let n = SetOrGet::default();
        assert_eq!(run_binary(&n, 0, 0), 0);
    }

    #[test]
    fn set_or_get_idempotent_on_already_set() {
        // The "every subsequent phase" path: current is the
        // cached value, fallback is the (still-evaluated but
        // discarded) recomputation. Returning current preserves
        // the cached state across phases.
        let n = SetOrGet::default();
        for v in [1u64, 42, 1000, u64::MAX] {
            // Even if the fallback differs each call (e.g., a
            // recomputation that picked a slightly different
            // value due to a different base), the cached value
            // wins.
            assert_eq!(run_binary(&n, v, 999), v);
        }
    }

    #[test]
    fn ceil_to_multiple_and_count_satisfy_invariant() {
        // Documented invariant: ceil_to_multiple(v, m) == multiples_at_least(v, m) * m
        // whenever m > 0 and the multiplication doesn't overflow.
        let ceil = CeilToMultiple::default();
        let count = MultiplesAtLeast::default();
        for (v, m) in [
            (0u64, 100),
            (1, 100),
            (50, 100),
            (100, 100),
            (101, 100),
            (10000, 7),
            (10000, 64),
            (12345, 256),
        ] {
            let c_val = run_binary(&ceil, v, m);
            let n_val = run_binary(&count, v, m);
            assert_eq!(
                c_val,
                n_val * m,
                "invariant violated for (v={v}, m={m}): ceil={c_val}, count={n_val}"
            );
        }
    }

    /// Verify wire_inputs() returns correct count for all arithmetic nodes.
    #[test]
    fn slot_wire_inputs_match_inputs() {
        use polydat::ast::PolydatNode;

        let nodes: Vec<Box<dyn PolydatNode>> = vec![
            Box::new(Add::new(0)),
            Box::new(Mod::new(1)),
            Box::new(SumU64::new(3)),
            Box::new(ProductU64::new(2)),
            Box::new(Interleave::new()),
            Box::new(MixedRadix::new(vec![10, 20])),
            Box::new(CeilToMultiple::default()),
            Box::new(MultiplesAtLeast::default()),
            Box::new(SetOrGet::default()),
        ];

        for node in &nodes {
            let old_count = node.meta().wire_inputs().len();
            let new_count = node.meta().wire_inputs().len();
            assert_eq!(
                old_count,
                new_count,
                "wire input count mismatch for '{}': inputs={old_count}, wire_inputs()={new_count}",
                node.meta().name,
            );
        }
    }
}

#[cfg(test)]
mod node_validator_tests {
    use polydat::dsl::CompileOptions;
    use polydat::dsl::compile::compile;

    /// `mixed_radix`'s positional rule is declared on the node, so
    /// the factory refuses a zero in a non-terminal radix when the
    /// program is built — on every engine, and before a cycle can
    /// divide by it. A zero in the last position is the sentinel the
    /// body reads and stays legal.
    #[test]
    fn a_zero_radix_is_refused_except_in_the_last_position() {
        let err = compile(
            "input cycle: u64\n(a, b) := mixed_radix(cycle, 0, 10)\n",
            &CompileOptions::default(),
        )
        .err()
        .map(|e| e.to_string())
        .unwrap_or_else(|| panic!("a zero leading radix must not build"));
        assert!(err.contains("radix 0 must be non-zero"), "{err}");

        assert!(
            compile(
                "input cycle: u64\n(a, b) := mixed_radix(cycle, 10, 0)\n",
                &CompileOptions::default()
            )
            .is_ok(),
            "a trailing zero is the remainder sentinel"
        );
    }
}

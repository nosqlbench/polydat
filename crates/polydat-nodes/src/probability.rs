// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Probability modeling nodes.
//!
//! Deterministic building blocks for modeling probabilistic behavior in
//! Polydat graphs. All hash-based nodes are pure functions — "randomness"
//! comes from hashing the input, not from a stateful RNG. The same input
//! always produces the same output.
//!
//! Primary use cases: model adapter result kernels (simulated latency,
//! error injection, bimodal distributions), but usable anywhere in a
//! Polydat pipeline.
//!
//! `DefaultOr` rides the rule that PolyWire (`Value`-typed) args
//! auto-emit `accepts_none_inputs() -> true`, so the body's coalesce
//! logic sees `Value::None` instead of the kernel's Rule 1
//! short-circuit.
//!
//! `OneOf` rides the `Const<Vec<String>>` workload-list shape; its
//! non-empty-values check fires at eval time rather than at
//! construction (the macro-emitted `new()` is infallible).
//! `OneOfWeighted` rides the `#[poly_const]` setup pattern, parsing
//! the spec once into a cached `WeightedTable`.

#[cfg(test)]
use polydat::ast::PolydatNode;
use polydat::ast::{PortType, Value};
use polydat::derive_support::PolydatSetup;
use polydat::dsl::registry::{Overload, OverloadForm};

/// Convert a u64 hash to a value in the unit interval [0.0, 1.0).
///
/// Uses the same method as `UnitInterval`: divide by (u64::MAX + 1) as f64.
#[inline]
fn hash_to_unit(v: u64) -> f64 {
    (v as f64) / ((u64::MAX as f64) + 1.0)
}

// ---------------------------------------------------------------------------
// FairCoin: 50/50 binary outcome from a hashed input.
// ---------------------------------------------------------------------------

/// Fair coin flip: `true` or `false` with 50/50 probability.
///
/// Signature: `fair_coin(input: u64) -> bool`
///
/// `true` exactly where `mod(hash(input), 2)` is `1`. Use when you need
/// a simple binary decision with equal weight — for example, choosing
/// between two data centers or two code paths during workload
/// modeling. The answer is a truth value: it reads as written under
/// `!`, `&&`, `||`, `if` and `select`, and as `1` or `0` where a number
/// is wanted, through the catalog's exact widening (`sum` over coins
/// counts them).
///
/// Deterministic: the same input always produces the same output.
///
/// JIT level: P3 (`JitOp::FairCoin`, inlined SplitMix + mask).
#[polydat::polydat_node(category = Probability)]
fn fair_coin(input: u64) -> bool {
    let h = crate::hash::splitmix64_u64(input);
    h & 1 == 1
}

// ---------------------------------------------------------------------------
// UnfairCoin: biased binary outcome from a hashed input.
// ---------------------------------------------------------------------------

/// Unfair coin flip: `true` with probability `p`, else `false`.
///
/// Signature: `unfair_coin(input: u64, p: f64) -> bool`
///
/// The `p` parameter is an init-time constant in [0.0, 1.0]. The input
/// is hashed to a unit interval and compared against `p`: if the hashed
/// value is less than `p`, the output is `true`; otherwise `false`. The
/// answer is a truth value, as `fair_coin`'s is.
///
/// Use for modeling probabilistic events: error injection rates,
/// cache miss ratios, slow-path probability. Compose with `select()`
/// to branch on the outcome:
///
/// ```polydat
/// is_slow := unfair_coin(cycle, 0.1)
/// latency := select(is_slow, slow_latency, fast_latency)
/// ```
///
/// Unlike `n_of`, which guarantees exact counts over a window,
/// `unfair_coin` treats each input independently — over large
/// sample sizes the fraction converges to `p`, but any given
/// window may vary.
///
/// JIT level: P3 (`JitOp::UnfairCoinConst`).
#[polydat::polydat_node(category = Probability)]
fn unfair_coin(input: u64, #[constraint(RangeF64 { min: 0.0, max: 1.0 })] p: Const<f64>) -> bool {
    // The range is declared, so the factory refuses a bad `p` when the
    // node is built and names the parameter, as `chance` does. A panic
    // here would fire only on engines that run this body and not on
    // one that lowers past it, so the same program would answer garbage
    // through a cone and be refused elsewhere.
    let h = crate::hash::splitmix64_u64(input);
    hash_to_unit(h) < *p
}

// ---------------------------------------------------------------------------
// Select: 3-way conditional selection between two u64 values.
// ---------------------------------------------------------------------------

/// `select(cond, if_true, if_false)` over an unsigned integer condition:
/// `if_true` when `cond != 0`, else `if_false`. The first form of
/// `select`.
///
/// Signature: `select(cond: u64, if_true: u64, if_false: u64) -> u64`
///
/// `select` is a name overloaded on its condition's type
/// (polydat_grammar.md §18.1): this form takes an unsigned integer, and
/// `select_on_bool` a `bool`, such as `unfair_coin`'s, `n_of`'s or a
/// comparison's. A call builds the form its condition reaches as
/// written, so neither condition is converted first.
///
/// Three wire inputs. All inputs are always evaluated (no short-circuit)
/// because Polydat is a DAG, not a control flow graph. Use to pick between
/// two pre-computed alternatives based on a signal:
///
/// ```polydat
/// latency := select(is_slow, slow_latency, fast_latency)
/// ```
///
/// Combine with `fair_coin`, `unfair_coin`, or `n_of` for the condition,
/// and any pair of compatible values for the branches.
///
/// JIT level: P3 (`JitOp::SelectU64`, a native conditional select).
#[polydat::polydat_node(category = Probability)]
fn select_on_u64(cond: u64, if_true: u64, if_false: u64) -> u64 {
    if cond != 0 { if_true } else { if_false }
}

/// `select(cond, if_true, if_false)` over a `bool` condition: `if_true`
/// when `cond` is true, else `if_false`.
///
/// Signature: `select(cond: bool, if_true: u64, if_false: u64) -> u64`
///
/// The form of `select` a `bool` condition builds: `unfair_coin`,
/// `n_of`, `fair_coin` and a comparison reach it as written.
///
/// JIT level: P3 (`JitOp::SelectU64`, a native conditional select: a
/// `bool` is carried as the word `0` or `1`).
#[polydat::polydat_node(category = Probability)]
fn select_on_bool(cond: bool, if_true: u64, if_false: u64) -> u64 {
    if cond { if_true } else { if_false }
}

polydat::inventory::submit! {
    Overload::new(
        "select",
        &[
            OverloadForm::new(&[PortType::U64, PortType::U64, PortType::U64], "select_on_u64"),
            OverloadForm::new(&[PortType::Bool, PortType::U64, PortType::U64], "select_on_bool"),
        ],
    )
}

// ---------------------------------------------------------------------------
// Chance: unfair_coin's outcome as the float 1.0 or 0.0.
// ---------------------------------------------------------------------------

/// The indicator of a biased event, as a float: `1.0` with probability
/// `p`, else `0.0`.
///
/// Signature: `chance(input: u64, p: f64) -> f64`
///
/// The same event `unfair_coin(input, p)` answers as a truth value,
/// written as the number arithmetic counts it by: an expected value is
/// `chance(...) * amount`, a rate the mean of `chance(...)`. Use
/// `unfair_coin` to branch on the event, and `chance` to compute with
/// it:
///
/// ```polydat
/// surcharge := chance(cycle, 0.3) * 0.05
/// ```
///
/// The `p` parameter is an init-time constant in [0.0, 1.0].
///
/// JIT level: P3 (`JitOp::ChanceConst`, which stores the float's bits).
#[polydat::polydat_node(category = Probability)]
fn chance(input: u64, #[constraint(RangeF64 { min: 0.0, max: 1.0 })] p: Const<f64>) -> f64 {
    // The range is declared, so the factory refuses a bad `p` when the
    // node is built and names the parameter, at the program that wrote
    // it rather than on some later cycle's evaluation.
    let h = crate::hash::splitmix64_u64(input);
    let unit = hash_to_unit(h);
    if unit < *p { 1.0 } else { 0.0 }
}

// ---------------------------------------------------------------------------
// NofM: deterministic exact-count selection (renamed operator surface
// stays `n_of`; struct emitted as `NOf`).
// ---------------------------------------------------------------------------

/// N-of-M deterministic fractional selection.
///
/// Signature: `n_of(input: u64, n: u64, m: u64) -> bool`
///
/// `true` for exactly `n` out of every `m` consecutive inputs, `false`
/// otherwise. Which specific inputs are selected within each window
/// is determined by hashing, so the pattern is not simply "first n".
/// The answer is a truth value, as `fair_coin`'s is.
///
/// This differs from `unfair_coin(input, n/m)`: unfair_coin is
/// probabilistic (each input independently has probability n/m),
/// while `n_of` guarantees exact counts over each window of m inputs.
///
/// Use for precise fraction control: exactly 3 out of every 10 cycles
/// are "special", exactly 1 out of every 100 is an error, etc.
///
/// ```polydat
/// is_special := n_of(cycle, 3, 10)
/// ```
///
/// Both `n` and `m` are init-time constant parameters, and both of
/// their rules are checked when the node is built: `1 <= m <= 65536` by
/// the per-parameter range constraint, and `n <= m` by the node-level
/// validator, which is where a relation between two parameters belongs.
/// Neither rule depends on the body running, so both hold on every
/// engine.
///
/// The window is at most 65 536 positions because each call ranks its
/// position against every other one in the window, `m` hashes per
/// cycle. At the bound that is about a tenth of a millisecond a cycle;
/// unbounded, a large `m` was a hang, one call taking longer than any
/// run. The bound keeps every output of an `m` that was usable as it
/// was.
///
/// JIT level: P3 (`JitOp::NOfConst`).
#[polydat::polydat_node(category = Probability, validate = n_of_validate)]
fn n_of(
    input: u64,
    n: Const<u64>,
    #[constraint(RangeU64 { min: 1, max: 65536 })] m: Const<u64>,
) -> bool {
    // Both rules are declared and both are checked when the node is
    // built: `m` non-zero by the per-parameter constraint above, and
    // `n <= m` by `n_of_validate`, which a per-parameter constraint
    // cannot say because it is a relation between two of them.
    //
    // A panic here would fire on the interpreter and the closure tier
    // and not at all on the native tier, where the body is never run,
    // so `n_of(cycle, 9, 3)` would answer `true` there rather than fail. A
    // rule a body states is only as reliable as the body's chance of
    // running.
    n_of_m_eval(input, *n, *m) == 1
}

/// `n_of`'s relation between its two constants. Node-level because no
/// per-parameter constraint can compare two parameters.
fn n_of_validate(_name: &str, consts: &[polydat::dsl::factory::ConstArg]) -> Result<(), String> {
    let n = polydat::dsl::factory::const_or(consts, 0, "n", 0u64)?;
    let m = polydat::dsl::factory::const_or(consts, 1, "m", 0u64)?;
    if n > m {
        return Err(format!("n ({n}) must be <= m ({m})"));
    }
    Ok(())
}

pub use polydat::numeric::n_of_m::n_of_m_eval;

// ---------------------------------------------------------------------------
// OneOf: uniform selection from a Const<Vec<String>> workload-list.
//
// The macro's VariadicConsts arity consumes every trailing string
// literal in the call site as the `values` vector. The non-empty
// check lives in the body and fires on first eval.
// ---------------------------------------------------------------------------

/// Uniform selection from N constant string values.
///
/// Signature: `one_of(input: u64, values...) -> str`
///
/// Takes one wire input (u64) and N constant string values captured at
/// construction time. Hashes the input, takes mod N, and returns the
/// corresponding value. All values have equal probability.
///
/// Use for simple uniform selection when all outcomes are equally likely —
/// data center names, partition keys, categorical labels.
///
/// ```polydat
/// color := one_of(cycle, "red", "green", "blue")
/// ```
///
/// JIT level: no u64 kit (`Const<Vec<_>>`); lowered through its slot
/// kit, called from native code on P3.
#[polydat::polydat_node(category = Probability)]
fn one_of(input: u64, values: Const<&[String]>) -> String {
    assert!(!values.is_empty(), "one_of: values must be non-empty");
    let h = crate::hash::splitmix64_u64(input);
    let idx = (h % values.len() as u64) as usize;
    values[idx].clone()
}

// ---------------------------------------------------------------------------
// OneOfWeighted: weighted selection driven by a parsed const spec.
//
// The spec is parsed once at construction (`#[poly_const]` setup)
// into a `WeightedTable`, then a borrow of the cached struct is
// handed to the eval body. Bad specs panic inside
// `WeightedTable::parse`, which the macro invokes from
// `OneOfWeighted::new`, so a malformed spec fails at construction.
// ---------------------------------------------------------------------------

/// Pre-parsed value table for `one_of_weighted`. The cumulative
/// vector is normalised so the last entry is exactly 1.0, letting
/// the eval body locate the matching bucket with a single binary
/// search.
pub struct WeightedTable {
    /// Output values in declaration order.
    pub values: Vec<String>,
    /// Cumulative weights, normalised to [0.0, 1.0]. The last
    /// entry is always 1.0.
    pub cumulative: Vec<f64>,
}

impl PolydatSetup for WeightedTable {}

impl WeightedTable {
    /// Single-call setup. The `#[polydat_node]` macro invokes
    /// this exactly once in the generated `OneOfWeighted::new()`.
    /// Panics on a malformed spec.
    pub fn parse(spec: &str) -> Self {
        let mut values = Vec::new();
        let mut weights = Vec::new();
        for elem in spec.split([';', ',']) {
            let elem = elem.trim();
            if elem.is_empty() {
                continue;
            }
            let parts: Vec<&str> = elem.splitn(2, ':').collect();
            assert_eq!(
                parts.len(),
                2,
                "one_of_weighted: expected 'value:weight', got '{elem}'"
            );
            values.push(parts[0].to_string());
            let w: f64 = parts[1].parse().expect("one_of_weighted: invalid weight");
            assert!(w > 0.0, "one_of_weighted: weight must be positive, got {w}");
            weights.push(w);
        }
        assert!(
            !values.is_empty(),
            "one_of_weighted: spec must be non-empty"
        );

        let total: f64 = weights.iter().sum();
        assert!(total > 0.0, "one_of_weighted: total weight must be > 0");

        let mut cumulative = Vec::with_capacity(weights.len());
        let mut running = 0.0;
        for w in &weights {
            running += w / total;
            cumulative.push(running);
        }
        // Clamp the last entry to exactly 1.0 to avoid floating-point edge cases.
        if let Some(last) = cumulative.last_mut() {
            *last = 1.0;
        }

        Self { values, cumulative }
    }
}

/// Weighted selection from a spec string, returning a String.
///
/// Signature: `one_of_weighted(input: u64, spec: &str) -> str`
///
/// The `spec` parameter is an init-time constant string with the format
/// `"value:weight,value:weight,..."`. Weights are positive numbers that
/// do not need to sum to any particular total — they are normalised
/// internally. Example: `"red:60,blue:30,green:10"`.
///
/// Implementation: at init time, weights are normalised to cumulative
/// proportions. At eval time, the input is hashed to the unit interval
/// and a binary search locates the matching bucket.
///
/// Use when outcomes have unequal probability — error codes with
/// realistic frequency distributions, region selection weighted by
/// traffic share, etc.
///
/// ```polydat
/// status := one_of_weighted(cycle, "200:80,404:10,500:5,503:5")
/// ```
///
/// JIT level: no u64 kit (String output); lowered through its slot
/// kit from native code.
#[polydat::polydat_node(category = Probability)]
fn one_of_weighted(
    input: u64,
    spec: Const<&str>,
    #[poly_const(WeightedTable::parse, from = spec)] table: &WeightedTable,
) -> String {
    let _ = spec;
    let h = crate::hash::splitmix64_u64(input);
    let unit = hash_to_unit(h);
    // Binary search: find the first cumulative entry >= unit.
    let idx = match table
        .cumulative
        .binary_search_by(|c| c.partial_cmp(&unit).unwrap())
    {
        Ok(i) => i,
        Err(i) => i,
    };
    // Clamp to valid range (should not be needed, but defensive).
    let idx = idx.min(table.values.len() - 1);
    table.values[idx].clone()
}

// ---------------------------------------------------------------------------
// Blend: weighted linear blend of two f64 values carried as u64-bits.
// ---------------------------------------------------------------------------

/// Weighted linear blend of two f64 values.
///
/// Signature: `blend(a: u64, b: u64, mix: f64) -> u64`
///
/// Computes `a * (1.0 - mix) + b * mix` where `mix` is an init-time
/// constant in [0.0, 1.0]. Inputs `a` and `b` are f64 values carried
/// in the u64 buffer via `to_bits` / `from_bits`.
///
/// Use when you need to crossfade between two signal sources —
/// blending a fast-path latency model with a slow-path model,
/// interpolating between two noise generators, etc.
///
/// ```polydat
/// blended := blend(fast_latency, slow_latency, 0.3)
/// ```
///
/// JIT level: P3 (`JitOp::BlendConst`).
#[polydat::polydat_node(category = Probability)]
fn blend(a: u64, b: u64, #[constraint(RangeF64 { min: 0.0, max: 1.0 })] mix: Const<f64>) -> u64 {
    // Declared, not panicked: refused at build, on every engine, with
    // the parameter named. See `unfair_coin`.
    let a_f = f64::from_bits(a);
    let b_f = f64::from_bits(b);
    let result = a_f * (1.0 - *mix) + b_f * *mix;
    result.to_bits()
}

// ---------------------------------------------------------------------------
// DefaultOr: None-aware coalesce. Migrated to `#[polydat_node]` via
// PolyWire (`Value`-typed) args — the macro auto-emits
// `accepts_none_inputs() -> true` because every PolyWire arg is
// inherently None-tolerant (None is one of the polymorphic variants).
// The return-type `Value` rides the `SameAsInput` output-type
// dispatch keyed off the first PolyWire arg (`value`), preserving
// the variant-preserving semantics: U64 in → U64 out, Str in → Str
// out, etc.
// ---------------------------------------------------------------------------

/// Returns the first input if it is not `None`, otherwise the second.
///
/// Signature: `default_or(value: Value, fallback: Value) -> Value`
///
/// This is the Polydat equivalent of SQL's `COALESCE` or Rust's
/// `Option::unwrap_or`. The node is polymorphic over the `Value`
/// variant — it passes whatever variant comes in (U64 / F64 / Bool /
/// Str / etc.) through unchanged. The output port type tracks the
/// first PolyWire arg's runtime port type via
/// `OutputType::SameAsInput`.
///
/// The fallback is of the value's type (`same_type`): its port is
/// declared with the value's type, so the assembler adapts a fallback
/// of another type through the catalog, as it does any mistyped wire,
/// and refuses one the catalog has no adapter for (type_system.md
/// §6.1). `default_or(rate, 1)` over an `f64` `rate` answers `1.0`, and
/// `default_or(rate, "x")` is a `TypeMismatch` at the build, on every
/// engine.
#[polydat::polydat_node(category = Probability, same_type(value, fallback))]
fn default_or(value: Value, fallback: Value) -> Value {
    if matches!(value, Value::None) {
        fallback
    } else {
        value
    }
}

/// `has_value(value)` — `true` when `value` is not `None`, `false` when
/// it is: the one test of absence, over a value of any type.
///
/// A program that decides for itself what a missing value means reads
/// it here, as a reducer that skips a missing sample does
/// (`welford_step`, comprehension_forms.md §9.5.5), where `default_or`
/// would stand a value in for it.
#[polydat::polydat_node(category = Probability)]
fn has_value(value: Value) -> bool {
    !matches!(value, Value::None)
}

/// `value_if(cond, value)` — `value` when `cond` is true, and `None`
/// when it is false: absence written as a condition.
///
/// What a computation answers when the value it computes does not
/// exist, as the least of no samples does not (`min_of`): `None`, never
/// a number made up for it (none_semantics.md). The output is of
/// `value`'s type.
#[polydat::polydat_node(category = Probability)]
fn value_if(cond: bool, value: Value) -> Option<Value> {
    cond.then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use polydat::kernel::Kernel as _;

    /// Build a probability node through the factory — the path a
    /// program takes, and the one that enforces a declared
    /// `ConstConstraint`. `wires` u64 inputs, one f64 constant.
    fn build_probability_node(name: &str, wires: usize, c: f64) -> Result<(), String> {
        use polydat::ast::PortType;
        use polydat::compile::assembly::WireRef;
        let refs: Vec<WireRef> = (0..wires)
            .map(|i| WireRef::input(format!("w{i}")))
            .collect();
        let types: Vec<PortType> = vec![PortType::U64; wires];
        polydat::dsl::factory::build_node(
            &polydat::dsl::factory::BuildContext::default(),
            name,
            &refs,
            &types,
            &[polydat::dsl::ConstArg::Float(c)],
        )
        .map(|_| ())
    }

    // --- FairCoin ---

    #[test]
    fn fair_coin_returns_a_bool() {
        let node = FairCoin::new();
        let mut out = [Value::None];
        for i in 0..100u64 {
            node.eval(&[Value::U64(i)], &mut out);
            assert!(
                matches!(out[0], Value::Bool(_)),
                "fair_coin({i}) returned {:?}, expected a bool",
                out[0]
            );
        }
    }

    #[test]
    fn fair_coin_deterministic() {
        let node = FairCoin::new();
        let mut out1 = [Value::None];
        let mut out2 = [Value::None];
        node.eval(&[Value::U64(42)], &mut out1);
        node.eval(&[Value::U64(42)], &mut out2);
        assert_eq!(out1[0].as_bool(), out2[0].as_bool());
    }

    #[test]
    fn fair_coin_roughly_balanced() {
        let node = FairCoin::new();
        let mut out = [Value::None];
        let mut ones = 0u64;
        let n = 10_000u64;
        for i in 0..n {
            node.eval(&[Value::U64(i)], &mut out);
            ones += u64::from(out[0].as_bool());
        }
        // Expect roughly 50%, allow 45-55% range
        let ratio = ones as f64 / n as f64;
        assert!(
            (0.45..=0.55).contains(&ratio),
            "fair_coin ratio {ratio} outside expected 0.45-0.55"
        );
    }

    #[test]
    fn fair_coin_compiled_u64() {
        let node = FairCoin::new();
        let compiled = node.compiled_u64().expect("should have compiled_u64");
        let inputs = [42u64];
        let mut outputs = [0u64];
        compiled(&inputs, &mut outputs);
        assert!(outputs[0] == 0 || outputs[0] == 1);

        // Should match eval: a `bool` is carried as the word 0 or 1.
        let mut eval_out = [Value::None];
        node.eval(&[Value::U64(42)], &mut eval_out);
        assert_eq!(outputs[0], u64::from(eval_out[0].as_bool()));
    }

    // --- UnfairCoin ---

    #[test]
    fn unfair_coin_always_false_when_p_is_0() {
        let node = UnfairCoin::new(0.0);
        let mut out = [Value::None];
        for i in 0..100u64 {
            node.eval(&[Value::U64(i)], &mut out);
            assert_eq!(
                out[0],
                Value::Bool(false),
                "unfair_coin(p=0.0) should always return false"
            );
        }
    }

    #[test]
    fn unfair_coin_always_true_when_p_is_1() {
        let node = UnfairCoin::new(1.0);
        let mut out = [Value::None];
        for i in 0..100u64 {
            node.eval(&[Value::U64(i)], &mut out);
            assert_eq!(
                out[0],
                Value::Bool(true),
                "unfair_coin(p=1.0) should always return true"
            );
        }
    }

    #[test]
    fn unfair_coin_respects_probability() {
        let node = UnfairCoin::new(0.2);
        let mut out = [Value::None];
        let mut ones = 0u64;
        let n = 10_000u64;
        for i in 0..n {
            node.eval(&[Value::U64(i)], &mut out);
            ones += u64::from(out[0].as_bool());
        }
        let ratio = ones as f64 / n as f64;
        assert!(
            (0.15..=0.25).contains(&ratio),
            "unfair_coin(p=0.2) ratio {ratio} outside expected 0.15-0.25"
        );
    }

    #[test]
    fn unfair_coin_compiled_u64() {
        let node = UnfairCoin::new(0.5);
        let compiled = node.compiled_u64().expect("should have compiled_u64");
        let inputs = [42u64];
        let mut outputs = [0u64];
        compiled(&inputs, &mut outputs);
        assert!(outputs[0] == 0 || outputs[0] == 1);

        let mut eval_out = [Value::None];
        node.eval(&[Value::U64(42)], &mut eval_out);
        assert_eq!(outputs[0], u64::from(eval_out[0].as_bool()));
    }

    /// The declared `RangeF64` is refused where the node is built, so
    /// it is refused once and on every engine, including one that
    /// lowers past the body.
    #[test]
    fn unfair_coin_rejects_invalid_p() {
        for bad in [1.5f64, -0.1] {
            let built = build_probability_node("unfair_coin", 1, bad);
            let err = built.expect_err(&format!("p={bad} must be refused"));
            assert!(err.contains("p"), "the parameter is named: {err}");
        }
        assert!(build_probability_node("unfair_coin", 1, 0.5).is_ok());
    }

    // --- Select ---

    #[test]
    fn select_true_branch() {
        let node = SelectOnU64::new();
        let mut out = [Value::None];
        node.eval(&[Value::U64(1), Value::U64(100), Value::U64(200)], &mut out);
        assert_eq!(out[0].as_u64(), 100);
    }

    #[test]
    fn select_false_branch() {
        let node = SelectOnU64::new();
        let mut out = [Value::None];
        node.eval(&[Value::U64(0), Value::U64(100), Value::U64(200)], &mut out);
        assert_eq!(out[0].as_u64(), 200);
    }

    #[test]
    fn select_nonzero_is_true() {
        let node = SelectOnU64::new();
        let mut out = [Value::None];
        // Any nonzero value is truthy
        node.eval(&[Value::U64(999), Value::U64(10), Value::U64(20)], &mut out);
        assert_eq!(out[0].as_u64(), 10);
    }

    #[test]
    fn select_compiled_u64() {
        let node = SelectOnU64::new();
        let compiled = node.compiled_u64().expect("should have compiled_u64");
        let mut outputs = [0u64];

        compiled(&[1, 100, 200], &mut outputs);
        assert_eq!(outputs[0], 100);

        compiled(&[0, 100, 200], &mut outputs);
        assert_eq!(outputs[0], 200);
    }

    /// The `bool` form picks by the condition's truth.
    #[test]
    fn select_on_bool_picks_by_its_condition() {
        let node = SelectOnBool::new();
        let mut out = [Value::None];
        node.eval(
            &[Value::Bool(true), Value::U64(100), Value::U64(200)],
            &mut out,
        );
        assert_eq!(out[0].as_u64(), 100);
        node.eval(
            &[Value::Bool(false), Value::U64(100), Value::U64(200)],
            &mut out,
        );
        assert_eq!(out[0].as_u64(), 200);
    }

    /// `select` builds the form its condition reaches as written: an
    /// unsigned integer the `_on_u64` form, a `bool` (a coin, `n_of`, a
    /// comparison) the `_on_bool` form, with no conversion between.
    #[test]
    fn select_resolves_by_its_condition() {
        use polydat::dsl::registry::resolve_call;
        let u = PortType::U64;
        assert_eq!(resolve_call("select", &[u, u, u]), Ok("select_on_u64"));
        assert_eq!(
            resolve_call("select", &[PortType::Bool, u, u]),
            Ok("select_on_bool")
        );
    }

    // --- Chance ---

    #[test]
    fn chance_returns_f64() {
        let node = Chance::new(0.5);
        let mut out = [Value::None];
        for i in 0..100u64 {
            node.eval(&[Value::U64(i)], &mut out);
            let f = out[0].as_f64();
            assert!(
                f == 0.0 || f == 1.0,
                "chance({i}) returned f64 {f}, expected 0.0 or 1.0"
            );
        }
    }

    #[test]
    fn chance_always_0_when_p_is_0() {
        let node = Chance::new(0.0);
        let mut out = [Value::None];
        for i in 0..100u64 {
            node.eval(&[Value::U64(i)], &mut out);
            assert_eq!(out[0], Value::F64(0.0));
        }
    }

    #[test]
    fn chance_always_1_when_p_is_1() {
        let node = Chance::new(1.0);
        let mut out = [Value::None];
        for i in 0..100u64 {
            node.eval(&[Value::U64(i)], &mut out);
            assert_eq!(out[0], Value::F64(1.0));
        }
    }

    #[test]
    fn chance_compiled_u64() {
        let node = Chance::new(0.5);
        let compiled = node.compiled_u64().expect("should have compiled_u64");
        let inputs = [42u64];
        let mut outputs = [0u64];
        compiled(&inputs, &mut outputs);
        let f = f64::from_bits(outputs[0]);
        assert!(f == 0.0 || f == 1.0);

        let mut eval_out = [Value::None];
        node.eval(&[Value::U64(42)], &mut eval_out);
        assert_eq!(f, eval_out[0].as_f64());
    }

    // --- NofM (operator `n_of`, struct `NOf`) ---

    #[test]
    fn n_of_m_exact_count() {
        let node = NOf::new(3, 10);
        let mut out = [Value::None];
        // Check multiple windows
        for window in 0..10u64 {
            let mut count = 0u64;
            for pos in 0..10u64 {
                let input = window * 10 + pos;
                node.eval(&[Value::U64(input)], &mut out);
                count += u64::from(out[0].as_bool());
            }
            assert_eq!(
                count, 3,
                "n_of(3, 10) window {window}: expected exactly 3 selected, got {count}"
            );
        }
    }

    #[test]
    fn n_of_m_all_selected() {
        let node = NOf::new(5, 5);
        let mut out = [Value::None];
        for i in 0..20u64 {
            node.eval(&[Value::U64(i)], &mut out);
            assert_eq!(
                out[0],
                Value::Bool(true),
                "n_of(5, 5) should always be true"
            );
        }
    }

    #[test]
    fn n_of_m_none_selected() {
        let node = NOf::new(0, 5);
        let mut out = [Value::None];
        for i in 0..20u64 {
            node.eval(&[Value::U64(i)], &mut out);
            assert_eq!(
                out[0],
                Value::Bool(false),
                "n_of(0, 5) should always be false"
            );
        }
    }

    #[test]
    fn n_of_m_deterministic() {
        let node = NOf::new(2, 7);
        let mut out1 = [Value::None];
        let mut out2 = [Value::None];
        for i in 0..50u64 {
            node.eval(&[Value::U64(i)], &mut out1);
            node.eval(&[Value::U64(i)], &mut out2);
            assert_eq!(out1[0].as_bool(), out2[0].as_bool());
        }
    }

    #[test]
    fn n_of_m_compiled_u64() {
        let node = NOf::new(3, 10);
        let compiled = node.compiled_u64().expect("should have compiled_u64");

        // Check that compiled matches eval for a full window
        for i in 0..10u64 {
            let mut c_out = [0u64];
            compiled(&[i], &mut c_out);

            let mut e_out = [Value::None];
            node.eval(&[Value::U64(i)], &mut e_out);

            assert_eq!(
                c_out[0],
                u64::from(e_out[0].as_bool()),
                "compiled/eval mismatch at input {i}"
            );
        }
    }

    // `m > 0` and `n <= m` are not checked from the body, so there is
    // nothing here to assert about a directly constructed `NOf`. Both
    // rules are refused when the node is built, which
    // `const_constraint_tests` below covers on every engine.

    #[test]
    fn n_of_m_not_first_n() {
        // Verify that the selected positions are shuffled, not just 0..n
        let node = NOf::new(1, 10);
        let mut out = [Value::None];
        let mut selected_positions = Vec::new();
        for window in 0..20u64 {
            for pos in 0..10u64 {
                let input = window * 10 + pos;
                node.eval(&[Value::U64(input)], &mut out);
                if out[0].as_bool() {
                    selected_positions.push(pos);
                }
            }
        }
        // With 20 windows and 1-of-10, we get 20 positions.
        // If they were all position 0, the set would be {0}.
        // With hashing, we should see multiple distinct positions.
        let unique: std::collections::HashSet<u64> = selected_positions.iter().copied().collect();
        assert!(
            unique.len() > 1,
            "n_of should select different positions across windows, got only {:?}",
            unique
        );
    }

    // --- OneOf ---

    #[test]
    fn one_of_selects_from_values() {
        let node = OneOf::new(vec!["alpha".into(), "beta".into(), "gamma".into()]);
        let mut out = [Value::None];
        for i in 0..100u64 {
            node.eval(&[Value::U64(i)], &mut out);
            let s = out[0].as_str().to_string();
            assert!(
                s == "alpha" || s == "beta" || s == "gamma",
                "one_of({i}) returned '{s}', expected one of alpha/beta/gamma"
            );
        }
    }

    #[test]
    fn one_of_deterministic() {
        let node = OneOf::new(vec!["x".into(), "y".into(), "z".into()]);
        let mut out1 = [Value::None];
        let mut out2 = [Value::None];
        for i in 0..50u64 {
            node.eval(&[Value::U64(i)], &mut out1);
            node.eval(&[Value::U64(i)], &mut out2);
            assert_eq!(out1[0].as_str(), out2[0].as_str());
        }
    }

    #[test]
    fn one_of_roughly_uniform() {
        let values = vec!["a".into(), "b".into(), "c".into()];
        let node = OneOf::new(values);
        let mut out = [Value::None];
        let mut counts = [0u64; 3];
        let n = 9_000u64;
        for i in 0..n {
            node.eval(&[Value::U64(i)], &mut out);
            match out[0].as_str() {
                "a" => counts[0] += 1,
                "b" => counts[1] += 1,
                "c" => counts[2] += 1,
                other => panic!("unexpected value: {other}"),
            }
        }
        // Each should be roughly n/3 = 3000, allow 25-42% range
        for (idx, &c) in counts.iter().enumerate() {
            let ratio = c as f64 / n as f64;
            assert!(
                (0.25..=0.42).contains(&ratio),
                "one_of bucket {idx} ratio {ratio} outside expected 0.25-0.42"
            );
        }
    }

    #[test]
    fn one_of_single_value() {
        let node = OneOf::new(vec!["only".into()]);
        let mut out = [Value::None];
        for i in 0..20u64 {
            node.eval(&[Value::U64(i)], &mut out);
            assert_eq!(out[0].as_str(), "only");
        }
    }

    #[test]
    #[should_panic(expected = "one_of: values must be non-empty")]
    fn one_of_rejects_empty() {
        // The non-empty check fires on eval (macro-emitted `new` is
        // infallible). The assembly path catches this earlier via
        // the macro's VariadicConsts arity.
        let node = OneOf::new(vec![]);
        let mut out = [Value::None];
        node.eval(&[Value::U64(0)], &mut out);
    }

    // --- OneOfWeighted ---

    #[test]
    fn one_of_weighted_selects_from_spec() {
        let node = OneOfWeighted::new("red:60,blue:30,green:10".to_string());
        let mut out = [Value::None];
        for i in 0..100u64 {
            node.eval(&[Value::U64(i)], &mut out);
            let s = out[0].as_str().to_string();
            assert!(
                s == "red" || s == "blue" || s == "green",
                "one_of_weighted({i}) returned '{s}'"
            );
        }
    }

    #[test]
    fn one_of_weighted_deterministic() {
        let node = OneOfWeighted::new("a:50,b:50".to_string());
        let mut out1 = [Value::None];
        let mut out2 = [Value::None];
        for i in 0..50u64 {
            node.eval(&[Value::U64(i)], &mut out1);
            node.eval(&[Value::U64(i)], &mut out2);
            assert_eq!(out1[0].as_str(), out2[0].as_str());
        }
    }

    #[test]
    fn one_of_weighted_respects_weights() {
        let node = OneOfWeighted::new("heavy:90,light:10".to_string());
        let mut out = [Value::None];
        let mut heavy = 0u64;
        let n = 10_000u64;
        for i in 0..n {
            node.eval(&[Value::U64(i)], &mut out);
            if out[0].as_str() == "heavy" {
                heavy += 1;
            }
        }
        let ratio = heavy as f64 / n as f64;
        // Expect ~90%, allow 80-97% range
        assert!(
            (0.80..=0.97).contains(&ratio),
            "one_of_weighted heavy ratio {ratio} outside expected 0.80-0.97"
        );
    }

    #[test]
    fn one_of_weighted_single_value() {
        let node = OneOfWeighted::new("only:1".to_string());
        let mut out = [Value::None];
        for i in 0..20u64 {
            node.eval(&[Value::U64(i)], &mut out);
            assert_eq!(out[0].as_str(), "only");
        }
    }

    #[test]
    fn one_of_weighted_semicolon_delimiter() {
        let node = OneOfWeighted::new("x:50;y:50".to_string());
        let mut out = [Value::None];
        node.eval(&[Value::U64(0)], &mut out);
        let s = out[0].as_str().to_string();
        assert!(s == "x" || s == "y");
    }

    #[test]
    #[should_panic(expected = "one_of_weighted: spec must be non-empty")]
    fn one_of_weighted_rejects_empty() {
        OneOfWeighted::new("".to_string());
    }

    #[test]
    #[should_panic(expected = "one_of_weighted: expected 'value:weight'")]
    fn one_of_weighted_rejects_bad_format() {
        OneOfWeighted::new("noweight".to_string());
    }

    // --- Blend ---

    #[test]
    fn blend_pure_a_when_mix_is_0() {
        let node = Blend::new(0.0);
        let a: f64 = 10.0;
        let b: f64 = 20.0;
        let mut out = [Value::None];
        node.eval(
            &[Value::U64(a.to_bits()), Value::U64(b.to_bits())],
            &mut out,
        );
        let result = f64::from_bits(out[0].as_u64());
        assert!(
            (result - 10.0).abs() < 1e-10,
            "blend(mix=0) should return a, got {result}"
        );
    }

    #[test]
    fn blend_pure_b_when_mix_is_1() {
        let node = Blend::new(1.0);
        let a: f64 = 10.0;
        let b: f64 = 20.0;
        let mut out = [Value::None];
        node.eval(
            &[Value::U64(a.to_bits()), Value::U64(b.to_bits())],
            &mut out,
        );
        let result = f64::from_bits(out[0].as_u64());
        assert!(
            (result - 20.0).abs() < 1e-10,
            "blend(mix=1) should return b, got {result}"
        );
    }

    #[test]
    fn blend_half_mix() {
        let node = Blend::new(0.5);
        let a: f64 = 10.0;
        let b: f64 = 20.0;
        let mut out = [Value::None];
        node.eval(
            &[Value::U64(a.to_bits()), Value::U64(b.to_bits())],
            &mut out,
        );
        let result = f64::from_bits(out[0].as_u64());
        assert!(
            (result - 15.0).abs() < 1e-10,
            "blend(mix=0.5) of 10.0 and 20.0 should be 15.0, got {result}"
        );
    }

    #[test]
    fn blend_quarter_mix() {
        let node = Blend::new(0.25);
        let a: f64 = 0.0;
        let b: f64 = 100.0;
        let mut out = [Value::None];
        node.eval(
            &[Value::U64(a.to_bits()), Value::U64(b.to_bits())],
            &mut out,
        );
        let result = f64::from_bits(out[0].as_u64());
        assert!(
            (result - 25.0).abs() < 1e-10,
            "blend(mix=0.25) of 0.0 and 100.0 should be 25.0, got {result}"
        );
    }

    #[test]
    fn blend_compiled_u64() {
        let node = Blend::new(0.5);
        let compiled = node.compiled_u64().expect("should have compiled_u64");
        let a: f64 = 10.0;
        let b: f64 = 20.0;
        let inputs = [a.to_bits(), b.to_bits()];
        let mut outputs = [0u64];
        compiled(&inputs, &mut outputs);
        let result = f64::from_bits(outputs[0]);
        assert!((result - 15.0).abs() < 1e-10);

        // Should match eval
        let mut eval_out = [Value::None];
        node.eval(
            &[Value::U64(a.to_bits()), Value::U64(b.to_bits())],
            &mut eval_out,
        );
        assert_eq!(outputs[0], eval_out[0].as_u64());
    }

    /// As `unfair_coin`: declared, so refused at build on every engine.
    #[test]
    fn blend_rejects_a_mix_outside_the_unit_interval() {
        for bad in [1.5f64, -0.1] {
            let built = build_probability_node("blend", 2, bad);
            let err = built.expect_err(&format!("mix={bad} must be refused"));
            assert!(err.contains("mix"), "the parameter is named: {err}");
        }
        assert!(build_probability_node("blend", 2, 0.3).is_ok());
    }

    // --- DefaultOr ---

    #[test]
    fn default_or_returns_value_when_not_none() {
        // Macro-emitted `new(value_type, fallback_type)` — PolyWire
        // args contribute a `<argname>_type: PortType` ctor param
        // each.
        let node = DefaultOr::new(PortType::Str);
        let mut out = [Value::None];
        node.eval(
            &[Value::Str("alice".into()), Value::Str("fallback".into())],
            &mut out,
        );
        assert_eq!(out[0].as_str(), "alice");
    }

    #[test]
    fn default_or_returns_fallback_when_none() {
        let node = DefaultOr::new(PortType::Str);
        let mut out = [Value::None];
        node.eval(&[Value::None, Value::Str("fallback".into())], &mut out);
        assert_eq!(out[0].as_str(), "fallback");
    }

    #[test]
    fn default_or_works_with_u64() {
        let node = DefaultOr::new(PortType::U64);
        let mut out = [Value::None];
        // Non-None u64 passes through
        node.eval(&[Value::U64(42), Value::U64(0)], &mut out);
        assert!(matches!(out[0], Value::U64(42)));
        // None falls back
        node.eval(&[Value::None, Value::U64(99)], &mut out);
        assert!(matches!(out[0], Value::U64(99)));
    }

    #[test]
    fn default_or_with_extern_input() {
        // Full integration: build a Polydat program with an extern input,
        // wire through default_or, verify None→fallback and set→value.
        use polydat::compile::assembly::{PolydatAssembler, WireRef};
        use polydat::library::identity::PortPassthrough;

        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        // Add an extern input (defaults to None)
        asm.add_input(
            "captured_name",
            Value::None,
            PortType::Str,
            polydat::kernel::InputKind::ExternalWrite,
        );
        // Passthrough so the input is a node
        asm.add_node(
            "__port_captured_name",
            Box::new(PortPassthrough::new("captured_name", PortType::Str)),
            vec![WireRef::input("captured_name")],
        );
        // Fallback constant
        asm.add_node(
            "fallback",
            Box::new(polydat::library::identity::ConstStr::new(
                "anonymous".to_string(),
            )),
            vec![],
        );
        // default_or wired to extern input + fallback
        asm.add_node(
            "greeting",
            Box::new(DefaultOr::new(PortType::Str)),
            vec![
                WireRef::node("__port_captured_name"),
                WireRef::node("fallback"),
            ],
        );
        asm.add_output("greeting", WireRef::node("greeting"));

        let mut kernel = asm.compile_interpreter().unwrap();

        // Before any capture: input is None → should get fallback
        kernel.put_coordinates(&[0]);
        let val = kernel.pull_ref("greeting");
        assert_eq!(
            val.to_display_string(),
            "anonymous",
            "unset extern should produce fallback, got: {:?}",
            val
        );

        // Set the capture input
        kernel
            .set_input("captured_name", Value::Str("alice".into()))
            .expect("a str extern");
        let val = kernel.pull_ref("greeting");
        assert_eq!(
            val.to_display_string(),
            "alice",
            "set extern should produce captured value, got: {:?}",
            val
        );

        // Reset captures → back to None → fallback again
        polydat::Kernel::reset_inputs(&mut kernel);
        let val = kernel.pull_ref("greeting");
        assert_eq!(
            val.to_display_string(),
            "anonymous",
            "reset extern should produce fallback again, got: {:?}",
            val
        );
    }
}

#[cfg(test)]
mod const_constraint_tests {
    use polydat::dsl::CompileOptions;
    use polydat::dsl::compile::compile;

    /// A constraint declared on a const argument is checked when the
    /// node is built, so a bad literal is a compile error naming the
    /// node and the parameter rather than a panic on some later cycle
    /// from inside the body.
    #[test]
    fn a_declared_const_constraint_refuses_at_assembly() {
        for (src, want) in [
            (
                "input cycle: u64\nx := chance(cycle, 1.5)\n",
                "p must be in [0, 1]",
            ),
            (
                "input cycle: u64\nx := n_of(cycle, 1, 0)\n",
                "m must be in [1, 65536]",
            ),
        ] {
            let err = compile(src, &CompileOptions::default())
                .err()
                .map(|e| e.to_string())
                .unwrap_or_else(|| panic!("should not build: {src}"));
            assert!(err.contains(want), "{src}: {err}");
        }
        // The same nodes with values their constraints allow.
        for src in [
            "input cycle: u64\nx := chance(cycle, 0.3)\n",
            "input cycle: u64\nx := n_of(cycle, 3, 10)\n",
        ] {
            assert!(compile(src, &CompileOptions::default()).is_ok(), "{src}");
        }
    }

    /// A relation between two parameters is not a per-parameter
    /// constraint, so `n_of` declares a node-level validator for it.
    /// That validator runs at assembly, which is the only place the
    /// rule holds on every engine: as a body panic it fired on the
    /// interpreter and the closure tier and was silently skipped on
    /// the native tier, where the body is never run.
    #[test]
    fn a_relation_between_parameters_is_refused_on_every_engine() {
        use polydat::dsl::compile::compile;
        use polydat::{Engine, JitMode, Provenance};

        let src = "input cycle: u64\nx := n_of(cycle, 9, 3)\n";
        for engine in [
            Engine::Interpreter(JitMode::Off),
            Engine::Closures(Provenance::Auto),
            Engine::Native(Provenance::Auto),
        ] {
            let err = compile(src, &CompileOptions::default().engine(engine))
                .err()
                .map(|e| e.to_string())
                .unwrap_or_else(|| panic!("{engine:?} must refuse n > m, not build it"));
            assert!(err.contains("must be <= m"), "{engine:?}: {err}");
        }
    }
}

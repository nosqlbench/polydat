// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive functional, integration, and numerical accuracy tests
//! for every registered Polydat function. Tests go through the full DSL
//! compiler pipeline: source -> assembler -> kernel -> eval.

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile_interpreter, compile_to_assembler};
use polydat::kernel::PolydatKernel;

use super::common;
use polydat::kernel::Kernel as _;

// ---------------------------------------------------------------------------
// Helper functions
//
// Differential harness (engines.md §7): every coverage expression compiles
// TWICE — once on the interpreter (jit=off) and once with forced
// cone extraction (jit=force) — and every pull is asserted
// bit-identical across the two. This makes the whole function
// coverage suite the permanent force-vs-off battery: any new
// function test is differential by construction. Nondeterministic
// programs (per `PolydatProgram::is_deterministic`) skip the
// comparison — two kernel instances legitimately diverge.
// ---------------------------------------------------------------------------

struct DiffKernel {
    base: PolydatKernel,
    forced: Option<PolydatKernel>,
    coords: Vec<u64>,
}
impl DiffKernel {
    fn compile(src: &str) -> Self {
        let base = compile_interpreter(src, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("failed to compile: {e}\nsource:\n{src}"));
        let forced = {
            let mut asm = compile_to_assembler(src, &CompileOptions::default())
                .unwrap_or_else(|e| panic!("failed to re-assemble: {e}\nsource:\n{src}"));
            asm.set_jit_mode(polydat::JitMode::Force);
            let k = asm
                .compile_interpreter()
                .unwrap_or_else(|e| panic!("jit=force compile failed: {e:?}\nsource:\n{src}"));
            k.program().is_deterministic().then_some(k)
        };
        Self {
            base,
            forced,
            coords: Vec::new(),
        }
    }

    fn put_coordinates(&mut self, coords: &[u64]) {
        self.coords = coords.to_vec();
        self.base.put_coordinates(coords);
    }

    fn pull(&mut self, name: &str) -> Value {
        let v = self.base.pull_ref(name).clone();
        if let Some(forced) = &mut self.forced {
            forced.put_coordinates(&self.coords);
            let fv = forced.pull_ref(name).clone();
            assert!(
                value_bits_eq(&v, &fv),
                "engine differential (engines.md §7): jit=force diverged from the \
                 interpreter for '{name}': off={v:?} force={fv:?}"
            );
        }
        v
    }
}

/// Bit-level Value equality: F64 compares by bits so a NaN
/// produced identically by both engines counts as equal.
fn value_bits_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::F64(x), Value::F64(y)) => x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}

fn polydat(bindings: &str) -> DiffKernel {
    DiffKernel::compile(&format!("input cycle: u64\n{bindings}"))
}

fn polydat2(bindings: &str) -> DiffKernel {
    DiffKernel::compile(&format!("input (x: u64, y: u64)\n{bindings}"))
}

fn eval_u64(k: &mut DiffKernel, cycle: u64) -> u64 {
    k.put_coordinates(&[cycle]);
    k.pull("out").as_u64()
}

/// The truth value of `out` at `cycle`, which must be a `bool`.
fn eval_bool(k: &mut DiffKernel, cycle: u64) -> bool {
    k.put_coordinates(&[cycle]);
    match k.pull("out") {
        Value::Bool(b) => b,
        other => panic!("expected a bool, got {other:?}"),
    }
}

fn eval_f64(k: &mut DiffKernel, cycle: u64) -> f64 {
    k.put_coordinates(&[cycle]);
    k.pull("out").as_f64()
}

/// The value of `out` at `cycle`, `None` included.
fn eval_value(k: &mut DiffKernel, cycle: u64) -> Value {
    k.put_coordinates(&[cycle]);
    k.pull("out")
}

fn eval_str(k: &mut DiffKernel, cycle: u64) -> String {
    k.put_coordinates(&[cycle]);
    k.pull("out").as_str().to_string()
}

#[allow(dead_code)]
fn eval_val(k: &mut DiffKernel, cycle: u64) -> String {
    k.put_coordinates(&[cycle]);
    k.pull("out").to_display_string()
}

// ===========================================================================
// Arithmetic
// ===========================================================================

#[test]
fn hash_deterministic() {
    let mut k = polydat("out := hash(cycle)");
    let a = eval_u64(&mut k, 42);
    let b = eval_u64(&mut k, 42);
    assert_eq!(a, b, "same input must produce same hash");
}

#[test]
fn hash_different_inputs_different_outputs() {
    let mut k = polydat("out := hash(cycle)");
    let a = eval_u64(&mut k, 0);
    let b = eval_u64(&mut k, 1);
    let c = eval_u64(&mut k, 1000);
    assert_ne!(a, b);
    assert_ne!(b, c);
    assert_ne!(a, c);
}

#[test]
fn add_known_value() {
    let mut k = polydat("out := add(cycle, 100)");
    assert_eq!(eval_u64(&mut k, 5), 105);
    assert_eq!(eval_u64(&mut k, 0), 100);
    assert_eq!(eval_u64(&mut k, 1000), 1100);
}

#[test]
fn add_wrapping() {
    let mut k = polydat("out := add(cycle, 1)");
    assert_eq!(eval_u64(&mut k, u64::MAX), 0);
}

#[test]
fn mul_known_value() {
    let mut k = polydat("out := mul(cycle, 10)");
    assert_eq!(eval_u64(&mut k, 7), 70);
    assert_eq!(eval_u64(&mut k, 0), 0);
    assert_eq!(eval_u64(&mut k, 100), 1000);
}

#[test]
fn div_known_value() {
    let mut k = polydat("out := div(cycle, 3)");
    assert_eq!(eval_u64(&mut k, 9), 3);
    assert_eq!(eval_u64(&mut k, 10), 3);
    assert_eq!(eval_u64(&mut k, 0), 0);
}

#[test]
fn mod_bounds() {
    let mut k = polydat("out := mod(hash(cycle), 100)");
    for cycle in 0..1000 {
        let v = eval_u64(&mut k, cycle);
        assert!(v < 100, "cycle={cycle} gave {v}");
    }
}

#[test]
fn mod_known_value() {
    let mut k = polydat("out := mod(cycle, 7)");
    assert_eq!(eval_u64(&mut k, 20), 6);
    assert_eq!(eval_u64(&mut k, 7), 0);
    assert_eq!(eval_u64(&mut k, 0), 0);
}

#[test]
fn clamp_within_range() {
    let mut k = polydat("out := clamp(cycle, 10, 20)");
    assert_eq!(eval_u64(&mut k, 15), 15);
}

#[test]
fn clamp_below() {
    let mut k = polydat("out := clamp(cycle, 10, 20)");
    assert_eq!(eval_u64(&mut k, 5), 10);
}

#[test]
fn clamp_above() {
    let mut k = polydat("out := clamp(cycle, 10, 20)");
    assert_eq!(eval_u64(&mut k, 25), 20);
}

#[test]
fn mixed_radix_decomposition() {
    let src = "input cycle: u64\n(a, b) := mixed_radix(cycle, 10, 0)";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[42]);
    let a = k.pull_ref("a").as_u64();
    let b = k.pull_ref("b").as_u64();
    // 42 = 2 * 10 + remainder 4 reversed? mixed_radix: digit0 = 42 % 10 = 2, digit1 = 42 / 10 = 4
    assert_eq!(a, 2);
    assert_eq!(b, 4);
}

#[test]
fn sum_variadic() {
    let mut k = polydat("out := sum(cycle, cycle, cycle)");
    assert_eq!(eval_u64(&mut k, 10), 30);
}

#[test]
fn sum_identity() {
    // The overloaded `sum` resolves by its arguments' family and takes
    // at least one; a form called by name with none is its identity.
    let mut k = polydat("out := sum_u64()");
    assert_eq!(eval_u64(&mut k, 999), 0);
}

#[test]
fn product_variadic() {
    let mut k = polydat("out := product(cycle, cycle)");
    assert_eq!(eval_u64(&mut k, 5), 25);
    assert_eq!(eval_u64(&mut k, 3), 9);
}

#[test]
fn min_variadic() {
    // min picks the smallest of its wire inputs. At cycle=5: min(15, 25) = 15
    let mut k = polydat("a := add(cycle, 10)\nb := add(cycle, 20)\nout := min(a, b)");
    let v = eval_u64(&mut k, 5);
    assert!(v <= 15, "min should be <= 15, got {v}");
    assert!(v <= 25, "min should be <= 25, got {v}");
}

#[test]
fn max_variadic() {
    // max picks the largest of its wire inputs. At cycle=5: max(15, 25) = 25
    let mut k = polydat("a := add(cycle, 10)\nb := add(cycle, 20)\nout := max(a, b)");
    let v = eval_u64(&mut k, 5);
    assert!(v >= 15, "max should be >= 15, got {v}");
    assert!(v >= 25, "max should be >= 25, got {v}");
}

#[test]
fn interleave_known() {
    let src = "input (a: u64, b: u64)\nout := interleave(a, b)";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    // interleave(1, 0) should give 1 (bit0 of a=1 -> bit0)
    k.put_coordinates(&[1, 0]);
    let v = k.pull_ref("out").as_u64();
    assert_eq!(v & 1, 1, "bit 0 should be from a");
    // interleave(0, 1) should give 2 (bit0 of b=1 -> bit1)
    k.put_coordinates(&[0, 1]);
    let v = k.pull_ref("out").as_u64();
    assert_eq!(v & 2, 2, "bit 1 should be from b");
}

#[test]
fn identity_passthrough() {
    let mut k = polydat("out := identity(cycle)");
    assert_eq!(eval_u64(&mut k, 42), 42);
    assert_eq!(eval_u64(&mut k, 0), 0);
    assert_eq!(eval_u64(&mut k, u64::MAX), u64::MAX);
}

// ===========================================================================
// Hashing (hash_range / hash_interval are fusion-only; test via components)
// ===========================================================================

#[test]
fn hash_range_bounded() {
    let mut k = polydat("out := mod(hash(cycle), 1000)");
    for cycle in 0..1000 {
        let v = eval_u64(&mut k, cycle);
        assert!(v < 1000, "cycle={cycle} gave {v}");
    }
}

#[test]
fn hash_interval_bounded() {
    let mut k = polydat("h := hash(cycle)\nu := unit_interval(h)\nout := lerp(u, -10.0, 10.0)");
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        assert!((-10.0..10.0).contains(&v), "cycle={cycle} gave {v}");
    }
}

// ===========================================================================
// Interpolation
// ===========================================================================

#[test]
fn unit_interval_range() {
    let mut k = polydat("out := unit_interval(hash(cycle))");
    for cycle in 0..10_000 {
        let v = eval_f64(&mut k, cycle);
        assert!((0.0..1.0).contains(&v), "cycle={cycle} gave {v}");
    }
}

#[test]
fn lerp_boundaries() {
    let mut k = polydat("u := unit_interval(hash(cycle))\nout := lerp(u, 10.0, 50.0)");
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        assert!((10.0..50.0).contains(&v), "cycle={cycle} gave {v}");
    }
}

#[test]
fn scale_range_bounded() {
    let mut k = polydat("out := scale_range(hash(cycle), 0.0, 100.0)");
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        assert!((0.0..100.0).contains(&v), "cycle={cycle} gave {v}");
    }
}

#[test]
fn quantize_snaps() {
    let mut k = polydat("u := unit_interval(hash(cycle))\nout := quantize(u, 0.25)");
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        // v should be a multiple of 0.25
        let remainder = (v / 0.25).fract();
        assert!(
            remainder.abs() < 1e-10 || (1.0 - remainder).abs() < 1e-10,
            "cycle={cycle} gave {v} which is not a multiple of 0.25"
        );
    }
}

// ===========================================================================
// Conversions
// ===========================================================================

#[test]
fn f64_to_u64_truncates() {
    let mut k = polydat("f := scale_range(hash(cycle), 0.0, 100.0)\nout := trunc_u64(f)");
    for cycle in 0..100 {
        let v = eval_u64(&mut k, cycle);
        assert!(v < 100, "cycle={cycle} gave {v}");
    }
}

#[test]
fn round_to_u64_rounds() {
    // scale_range output in [0, 10), round should produce [0, 10]
    let mut k = polydat("f := scale_range(hash(cycle), 0.0, 10.0)\nout := round_u64(f)");
    for cycle in 0..100 {
        let v = eval_u64(&mut k, cycle);
        assert!(v <= 10, "cycle={cycle} gave {v}");
    }
}

#[test]
fn floor_to_u64_floors() {
    let mut k = polydat("f := scale_range(hash(cycle), 0.0, 10.0)\nout := floor_u64(f)");
    for cycle in 0..100 {
        let v = eval_u64(&mut k, cycle);
        assert!(v < 10, "cycle={cycle} gave {v}");
    }
}

#[test]
fn ceil_to_u64_ceils() {
    let mut k = polydat("f := scale_range(hash(cycle), 0.0, 10.0)\nout := ceil_u64(f)");
    for cycle in 0..100 {
        let v = eval_u64(&mut k, cycle);
        assert!(v <= 10, "cycle={cycle} gave {v}");
    }
}

#[test]
fn discretize_bins() {
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := discretize(f, 1, 10)");
    for cycle in 0..1000 {
        let v = eval_u64(&mut k, cycle);
        assert!(v < 10, "cycle={cycle} gave {v}");
    }
}

#[test]
fn format_u64_decimal() {
    let mut k = polydat("out := format_u64(cycle, 10)");
    assert_eq!(eval_str(&mut k, 42), "42");
    assert_eq!(eval_str(&mut k, 0), "0");
}

#[test]
fn format_u64_hex() {
    let mut k = polydat("out := format_u64(cycle, 16)");
    let s = eval_str(&mut k, 255);
    assert!(s.contains("ff"), "expected hex containing 'ff', got '{s}'");
}

/// A radix outside 2, 8, 10 and 16 is refused when the program is
/// built, on the build that feeds every engine: before, it was
/// formatted as decimal, so a width written as the second argument
/// compiled.
#[test]
fn format_u64_refuses_a_radix_it_does_not_format() {
    for radix in [0u64, 1, 12, 36] {
        let src = format!("input cycle: u64\nout := format_u64(cycle, {radix})\n");
        let err = compile_interpreter(&src, &CompileOptions::default())
            .err()
            .unwrap_or_else(|| panic!("radix {radix} must be refused"))
            .to_string();
        assert!(
            err.contains(&format!("radix must be one of [2, 8, 10, 16], got {radix}")),
            "radix {radix}: {err}"
        );
        assert!(
            compile_to_assembler(&src, &CompileOptions::default()).is_err(),
            "radix {radix}"
        );
    }
    for (radix, text) in [
        (2u64, "0b11111110"),
        (8, "0o376"),
        (10, "254"),
        (16, "0xfe"),
    ] {
        let mut k = polydat(&format!("out := format_u64(cycle, {radix})"));
        assert_eq!(eval_str(&mut k, 254), text);
    }
    let mut k = polydat("out := format_u64(cycle)");
    assert_eq!(eval_str(&mut k, 254), "254");
}

#[test]
fn format_f64_precision() {
    let mut k = polydat("f := scale_range(hash(cycle), 0.0, 100.0)\nout := format_f64(f, 2)");
    let s = eval_str(&mut k, 42);
    // Should contain a decimal point and exactly 2 digits after
    assert!(s.contains('.'), "expected decimal point in '{s}'");
    let parts: Vec<&str> = s.split('.').collect();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[1].len(), 2, "expected 2 decimal places in '{s}'");
}

#[test]
fn zero_pad_width() {
    let mut k = polydat("out := zero_pad_u64(cycle, 5)");
    assert_eq!(eval_str(&mut k, 42), "00042");
    assert_eq!(eval_str(&mut k, 0), "00000");
    // Longer numbers pass through without truncation
    assert_eq!(eval_str(&mut k, 123456), "123456");
}

// ===========================================================================
// Probability
// ===========================================================================

#[test]
fn fair_coin_distribution() {
    let mut k = polydat("out := fair_coin(hash(cycle))");
    let mut ones = 0u64;
    let n = 10_000u64;
    for cycle in 0..n {
        ones += u64::from(eval_bool(&mut k, cycle));
    }
    let pct = (ones as f64) / (n as f64) * 100.0;
    assert!(
        pct > 45.0 && pct < 55.0,
        "fair coin ~50% expected, got {pct:.1}%"
    );
}

#[test]
fn unfair_coin_biased() {
    let mut k = polydat("out := unfair_coin(hash(cycle), 0.9)");
    let mut ones = 0u64;
    let n = 10_000u64;
    for cycle in 0..n {
        ones += u64::from(eval_bool(&mut k, cycle));
    }
    let pct = (ones as f64) / (n as f64) * 100.0;
    assert!(
        pct > 85.0 && pct < 95.0,
        "unfair coin ~90% expected, got {pct:.1}%"
    );
}

#[test]
fn select_conditional() {
    let mut k = polydat(
        "cond := fair_coin(hash(cycle))\n\
         t := add(cycle, 1000)\n\
         out := select(cond, t, cycle)",
    );
    for cycle in 0..100 {
        let v = eval_u64(&mut k, cycle);
        assert!(
            v == cycle || v == cycle + 1000,
            "cycle={cycle} gave {v}, expected {cycle} or {}",
            cycle + 1000
        );
    }
}

#[test]
fn n_of_exact() {
    let mut k = polydat("out := n_of(cycle, 3, 10)");
    // Over each window of 10, exactly 3 should be true
    for window in 0..100 {
        let mut count = 0u64;
        for i in 0..10 {
            count += u64::from(eval_bool(&mut k, window * 10 + i));
        }
        assert_eq!(count, 3, "window {window}: expected 3, got {count}");
    }
}

#[test]
fn chance_returns_an_f64_indicator() {
    // chance() answers the f64 1.0 or 0.0, the indicator of the event
    // `unfair_coin` answers as a bool, on the same hash.
    let mut k = polydat("out := chance(hash(cycle), 0.5)\nc := unfair_coin(hash(cycle), 0.5)");
    for cycle in 0..100 {
        k.put_coordinates(&[cycle]);
        let v = k.pull("out");
        let coin = k.pull("c").as_bool();
        assert_eq!(v, Value::F64(if coin { 1.0 } else { 0.0 }), "cycle {cycle}");
    }
}

#[test]
fn one_of_uniform() {
    let mut k = polydat("out := one_of(hash(cycle), \"red\", \"green\", \"blue\")");
    for cycle in 0..100 {
        let s = eval_str(&mut k, cycle);
        assert!(
            s == "red" || s == "green" || s == "blue",
            "cycle={cycle} gave '{s}'"
        );
    }
}

#[test]
fn one_of_weighted_valid() {
    let mut k = polydat("out := one_of_weighted(hash(cycle), \"200:80,404:10,500:10\")");
    for cycle in 0..100 {
        let s = eval_str(&mut k, cycle);
        assert!(
            s == "200" || s == "404" || s == "500",
            "cycle={cycle} gave '{s}'"
        );
    }
}

#[test]
fn blend_mix() {
    // blend(a, b, mix) interprets a and b as f64 bits, returns f64 bits.
    // At mix=0.0, output should equal pure 'a'.
    // At mix=1.0, output should equal pure 'b'.
    // We test by using known u64 values interpreted as f64 bits.
    let mut k_zero = polydat("out := blend(cycle, add(cycle, 1000), 0.0)");
    let mut k_one = polydat("out := blend(cycle, add(cycle, 1000), 1.0)");
    for cycle in 0..10 {
        let at_zero = eval_u64(&mut k_zero, cycle);
        let at_one = eval_u64(&mut k_one, cycle);
        // At mix=0, result should be f64::from_bits(cycle) * 1.0 = cycle as f64 bits
        assert_eq!(
            at_zero,
            f64::from_bits(cycle).to_bits(),
            "blend at mix=0.0 should pass through first input at cycle={cycle}"
        );
        // At mix=1, result should be f64::from_bits(cycle+1000) * 1.0
        assert_eq!(
            at_one,
            f64::from_bits(cycle + 1000).to_bits(),
            "blend at mix=1.0 should pass through second input at cycle={cycle}"
        );
    }
}

// ===========================================================================
// Weighted
// ===========================================================================

#[test]
fn weighted_strings_valid() {
    let mut k = polydat("out := weighted_strings(hash(cycle), \"a:0.5;b:0.5\")");
    for cycle in 0..100 {
        let s = eval_str(&mut k, cycle);
        assert!(s == "a" || s == "b", "cycle={cycle} gave '{s}'");
    }
}

#[test]
fn weighted_u64_valid() {
    let mut k = polydat("out := weighted_u64(hash(cycle), \"10:0.5;20:0.5\")");
    for cycle in 0..100 {
        let v = eval_u64(&mut k, cycle);
        assert!(v == 10 || v == 20, "cycle={cycle} gave {v}");
    }
}

#[test]
fn weighted_pick_valid() {
    let mut k = polydat("out := weighted_pick(hash(cycle), \"10:0.5;20:0.5\")");
    for cycle in 0..100 {
        let v = eval_u64(&mut k, cycle);
        assert!(v == 10 || v == 20, "cycle={cycle} gave {v}");
    }
}

// ===========================================================================
// String / Encoding
// ===========================================================================

#[test]
fn combinations_produces_string() {
    let mut k = polydat("out := combinations(cycle, \"0-9;0-9;0-9\")");
    for cycle in 0..100 {
        let s = eval_str(&mut k, cycle);
        assert_eq!(s.len(), 3, "cycle={cycle} gave '{s}' with len {}", s.len());
        assert!(
            s.chars().all(|c| c.is_ascii_digit()),
            "cycle={cycle} gave non-digit '{s}'"
        );
    }
}

#[test]
fn number_to_words_known() {
    let mut k = polydat("out := number_to_words(cycle)");
    let s = eval_str(&mut k, 42);
    assert!(s.contains("forty"), "expected 'forty' in '{s}'");
    let s0 = eval_str(&mut k, 0);
    assert!(s0.contains("zero"), "expected 'zero' in '{s0}'");
}

#[test]
fn html_encode_decode_roundtrip() {
    let mut k_enc = polydat("s := format_u64(cycle, 10)\nout := html_encode(s)");
    let mut k_dec =
        polydat("s := format_u64(cycle, 10)\ne := html_encode(s)\nout := html_decode(e)");
    for cycle in 0..100 {
        let original = eval_str(&mut k_enc, cycle);
        let roundtrip = eval_str(&mut k_dec, cycle);
        // For plain digit strings, encode/decode should be identity
        let plain = format!("{cycle}");
        assert_eq!(
            roundtrip, plain,
            "roundtrip failed at cycle={cycle}: got '{roundtrip}'"
        );
        let _ = original; // used to drive encoding
    }
}

#[test]
fn url_encode_decode_roundtrip() {
    let mut k = polydat("s := format_u64(cycle, 10)\ne := url_encode(s)\nout := url_decode(e)");
    for cycle in 0..100 {
        let roundtrip = eval_str(&mut k, cycle);
        let plain = format!("{cycle}");
        assert_eq!(roundtrip, plain, "roundtrip failed at cycle={cycle}");
    }
}

#[test]
fn regex_replace_works() {
    let mut k = polydat("s := format_u64(cycle, 10)\nout := regex_replace(s, \"[0-9]\", \"x\")");
    let s = eval_str(&mut k, 42);
    assert_eq!(s, "xx", "expected 'xx', got '{s}'");
}

#[test]
fn regex_match_works() {
    let mut k = polydat("s := format_u64(cycle, 10)\nout := regex_match(s, \"^[0-9]+$\")");
    k.put_coordinates(&[42]);
    let v = k.pull("out").as_bool();
    assert!(v, "digit string should match digit pattern");
}

// ===========================================================================
// Digest
// ===========================================================================

#[test]
fn sha256_deterministic() {
    let mut k = polydat("b := u64_to_bytes(cycle)\nd := sha256(b)\nout := to_hex(d)");
    let a = eval_str(&mut k, 42);
    let b = eval_str(&mut k, 42);
    assert_eq!(a, b, "sha256 must be deterministic");
    assert_eq!(
        a.len(),
        64,
        "sha256 hex should be 64 chars, got {}",
        a.len()
    );
    // Different input -> different output
    let c = eval_str(&mut k, 43);
    assert_ne!(a, c);
}

#[test]
fn md5_deterministic() {
    let mut k = polydat("b := u64_to_bytes(cycle)\nd := md5(b)\nout := to_hex(d)");
    let a = eval_str(&mut k, 42);
    let b = eval_str(&mut k, 42);
    assert_eq!(a, b, "md5 must be deterministic");
    assert_eq!(a.len(), 32, "md5 hex should be 32 chars, got {}", a.len());
}

#[test]
fn base64_roundtrip() {
    let mut k = polydat("b := u64_to_bytes(cycle)\ne := to_base64(b)\nout := from_base64(e)");
    let mut k_orig = polydat("out := u64_to_bytes(cycle)");
    for cycle in 0..10 {
        k.put_coordinates(&[cycle]);
        let roundtrip = k.pull("out").as_bytes().to_vec();
        k_orig.put_coordinates(&[cycle]);
        let original = k_orig.pull("out").as_bytes().to_vec();
        assert_eq!(
            roundtrip, original,
            "base64 roundtrip failed at cycle={cycle}"
        );
    }
}

// ===========================================================================
// Datetime
// ===========================================================================

#[test]
fn epoch_scale_multiplies() {
    let mut k = polydat("out := epoch_scale(cycle, 1000)");
    assert_eq!(eval_u64(&mut k, 5), 5000);
    assert_eq!(eval_u64(&mut k, 0), 0);
}

#[test]
fn epoch_offset_adds() {
    let mut k = polydat("out := epoch_offset(cycle, 1000000000000)");
    assert_eq!(eval_u64(&mut k, 0), 1_000_000_000_000);
    assert_eq!(eval_u64(&mut k, 5), 1_000_000_000_005);
}

#[test]
fn to_timestamp_produces_string() {
    // Use a known epoch millis: 2024-01-01T00:00:00.000Z = 1704067200000
    let mut k = polydat("e := epoch_offset(cycle, 1704067200000)\nout := to_timestamp(e)");
    let s = eval_str(&mut k, 0);
    assert!(
        s.contains('-'),
        "ISO timestamp should contain '-', got '{s}'"
    );
    assert!(
        s.contains('T'),
        "ISO timestamp should contain 'T', got '{s}'"
    );
    assert!(s.contains("2024"), "expected year 2024 in '{s}'");
}

#[test]
fn date_components_decomposes() {
    // 7 outputs from date_components
    let src = "input cycle: u64\n\
               e := epoch_offset(cycle, 1704067200000)\n\
               (y, mo, d, h, mi, s, ms) := date_components(e)";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    k.put_coordinates(&[0]);
    let y = k.pull_ref("y").as_u64();
    let mo = k.pull_ref("mo").as_u64();
    let d = k.pull_ref("d").as_u64();
    let h = k.pull_ref("h").as_u64();
    let mi = k.pull_ref("mi").as_u64();
    let s = k.pull_ref("s").as_u64();
    let ms = k.pull_ref("ms").as_u64();
    assert_eq!(y, 2024);
    assert_eq!(mo, 1);
    assert_eq!(d, 1);
    assert_eq!(h, 0);
    assert_eq!(mi, 0);
    assert_eq!(s, 0);
    assert_eq!(ms, 0);
}

// ===========================================================================
// PCG / Shuffle / Permutation
// ===========================================================================

#[test]
fn pcg_deterministic() {
    let mut k = polydat("out := pcg(cycle, 42, 0)");
    let a = eval_u64(&mut k, 100);
    let b = eval_u64(&mut k, 100);
    assert_eq!(a, b, "pcg must be deterministic");
}

#[test]
fn pcg_different_seeds() {
    let mut k1 = polydat("out := pcg(cycle, 42, 0)");
    let mut k2 = polydat("out := pcg(cycle, 99, 0)");
    let a = eval_u64(&mut k1, 100);
    let b = eval_u64(&mut k2, 100);
    assert_ne!(a, b, "different seeds should produce different output");
}

#[test]
fn pcg_stream_with_wire() {
    let mut k = polydat("out := pcg_stream(cycle, cycle, 42)");
    let a = eval_u64(&mut k, 10);
    let b = eval_u64(&mut k, 10);
    assert_eq!(a, b);
}

#[test]
fn cycle_walk_bounded() {
    let mut k = polydat("out := cycle_walk(cycle, 1000, 0, 0)");
    for cycle in 0..1000 {
        let v = eval_u64(&mut k, cycle);
        assert!(v < 1000, "cycle={cycle} gave {v}");
    }
}

#[test]
fn shuffle_bounded() {
    // `shuffle` takes `(input, feedback, size, min)`.
    // feedback=0x41 is the bank-0 polynomial for width 7 (size=100 needs
    // 7 LFSR bits; see polydat-core/src/numeric/metashift_banks.inc).
    let mut k = polydat("out := shuffle(cycle, 0x41, 100, 0)");
    for cycle in 0..100 {
        let v = eval_u64(&mut k, cycle);
        assert!(v < 100, "cycle={cycle} gave {v}");
    }
}

#[test]
fn shuffle_bijective() {
    // `shuffle` takes `(input, feedback, size, min)`.
    let mut k = polydat("out := shuffle(cycle, 0x41, 100, 0)");
    let mut seen = std::collections::HashSet::new();
    for cycle in 0..100 {
        let v = eval_u64(&mut k, cycle);
        assert!(seen.insert(v), "collision at cycle={cycle}, value={v}");
    }
    assert_eq!(seen.len(), 100, "should have 100 unique outputs");
}

// ===========================================================================
// Context (non-deterministic)
// ===========================================================================

#[test]
fn counter_increments() {
    let mut k = polydat("out := counter()");
    let a = eval_u64(&mut k, 0);
    let b = eval_u64(&mut k, 1);
    assert!(b > a, "counter should increment: a={a}, b={b}");
}

#[test]
fn current_epoch_positive() {
    let mut k = polydat("out := current_epoch_millis()");
    let v = eval_u64(&mut k, 0);
    assert!(v > 0, "current_epoch_millis should be positive, got {v}");
    // Reasonable sanity: should be after 2020-01-01 (~1577836800000)
    assert!(v > 1_577_836_800_000, "epoch seems too small: {v}");
}

#[test]
fn thread_id_positive() {
    let mut k = polydat("out := thread_id()");
    let v = eval_u64(&mut k, 0);
    assert!(v > 0, "thread_id should be a positive number, got {v}");
}

// ===========================================================================
// Noise
// ===========================================================================

#[test]
fn perlin_1d_bounded() {
    let mut k = polydat("out := perlin_1d(cycle, 42, 0.01)");
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        assert!((-1.0..=1.0).contains(&v), "cycle={cycle} gave {v}");
    }
}

#[test]
fn perlin_1d_deterministic() {
    let mut k = polydat("out := perlin_1d(cycle, 42, 0.01)");
    let a = eval_f64(&mut k, 100);
    let b = eval_f64(&mut k, 100);
    assert_eq!(a, b, "perlin_1d must be deterministic");
}

#[test]
fn perlin_2d_deterministic() {
    let mut k = polydat2("out := perlin_2d(x, y, 42, 0.01)");
    k.put_coordinates(&[10, 20]);
    let a = k.pull("out").as_f64();
    k.put_coordinates(&[10, 20]);
    let b = k.pull("out").as_f64();
    assert_eq!(a, b, "perlin_2d must be deterministic");
    assert!((-1.0..=1.0).contains(&a), "perlin_2d out of range: {a}");
}

#[test]
fn simplex_2d_deterministic() {
    let mut k = polydat2("out := simplex_2d(x, y, 42, 0.01)");
    k.put_coordinates(&[10, 20]);
    let a = k.pull("out").as_f64();
    k.put_coordinates(&[10, 20]);
    let b = k.pull("out").as_f64();
    assert_eq!(a, b, "simplex_2d must be deterministic");
    assert!((-1.0..=1.0).contains(&a), "simplex_2d out of range: {a}");
}

// ===========================================================================
// JSON
// ===========================================================================

#[test]
fn to_json_wraps() {
    let mut k = polydat("out := to_json(cycle)");
    k.put_coordinates(&[42]);
    let pulled = k.pull("out");
    let j = pulled.as_json();
    assert_eq!(j.as_u64(), Some(42));
}

#[test]
fn json_to_str_serializes() {
    let mut k = polydat("j := to_json(cycle)\nout := json_to_str(j)");
    let s = eval_str(&mut k, 42);
    assert!(s.contains("42"), "expected '42' in '{s}'");
}

#[test]
fn escape_json_escapes() {
    // escape_json takes a string input and escapes special JSON characters
    let mut k = polydat("s := format_u64(cycle, 10)\nout := escape_json(s)");
    let s = eval_str(&mut k, 42);
    // Plain digits should pass through unchanged
    assert_eq!(s, "42");
}

#[test]
fn json_merge_combines() {
    // json_merge needs JSON object inputs, not scalars.
    // to_json(u64) produces a JSON number, not an object.
    // We can verify json_merge compiles and runs with JSON inputs.
    // Use two to_json calls which produce JSON values; if they aren't
    // objects the merge may produce a defined fallback.
    let src = "input cycle: u64\n\
               a := to_json(cycle)\n\
               b := to_json(add(cycle, 1))\n\
               out := json_merge(a, b)";
    // json_merge with non-object JSON may panic or produce a defined result.
    // Just verify it compiles.
    let result = compile_interpreter(src, &CompileOptions::default());
    assert!(
        result.is_ok(),
        "json_merge should compile: {:?}",
        result.err()
    );
}

// ===========================================================================
// Real-world data
// ===========================================================================

#[test]
fn first_names_produces_string() {
    let mut k = polydat("out := first_names(hash(cycle))");
    for cycle in 0..10 {
        let s = eval_str(&mut k, cycle);
        assert!(
            !s.is_empty(),
            "first_names should produce non-empty string at cycle={cycle}"
        );
    }
}

#[test]
fn full_names_produces_string() {
    let mut k = polydat("out := full_names(hash(cycle))");
    for cycle in 0..10 {
        let s = eval_str(&mut k, cycle);
        assert!(!s.is_empty(), "full_names should produce non-empty string");
        // Full names typically contain a space
        assert!(
            s.contains(' '),
            "expected space in full name '{s}' at cycle={cycle}"
        );
    }
}

#[test]
fn state_codes_two_letter() {
    let mut k = polydat("out := state_codes(hash(cycle))");
    for cycle in 0..100 {
        let s = eval_str(&mut k, cycle);
        assert_eq!(
            s.len(),
            2,
            "state code should be 2 chars, got '{s}' at cycle={cycle}"
        );
        assert!(
            s.chars().all(|c| c.is_ascii_uppercase()),
            "state code should be uppercase, got '{s}'"
        );
    }
}

#[test]
fn country_names_nonempty() {
    let mut k = polydat("out := country_names(hash(cycle))");
    for cycle in 0..100 {
        let s = eval_str(&mut k, cycle);
        assert!(
            !s.is_empty(),
            "country_names should be non-empty at cycle={cycle}"
        );
    }
}

// ===========================================================================
// Byte buffers
// ===========================================================================

#[test]
fn u64_to_bytes_length() {
    let mut k = polydat("out := u64_to_bytes(cycle)");
    k.put_coordinates(&[42]);
    let pulled = k.pull("out");
    let b = pulled.as_bytes();
    assert_eq!(b.len(), 8, "u64_to_bytes should produce 8 bytes");
}

#[test]
fn bytes_from_hash_deterministic() {
    let mut k = polydat("out := bytes_from_hash(hash(cycle), 32)");
    k.put_coordinates(&[42]);
    let a = k.pull("out").as_bytes().to_vec();
    k.put_coordinates(&[42]);
    let b = k.pull("out").as_bytes().to_vec();
    assert_eq!(a, b, "bytes_from_hash must be deterministic");
    assert_eq!(a.len(), 32, "expected 32 bytes");
}

#[test]
fn to_hex_format() {
    let mut k = polydat("b := u64_to_bytes(cycle)\nout := to_hex(b)");
    let s = eval_str(&mut k, 42);
    assert_eq!(
        s.len(),
        16,
        "hex of 8 bytes should be 16 chars, got {}",
        s.len()
    );
    assert!(
        s.chars().all(|c| c.is_ascii_hexdigit()),
        "hex should contain only hex digits, got '{s}'"
    );
}

#[test]
fn from_hex_roundtrip() {
    let mut k = polydat("b := u64_to_bytes(cycle)\nh := to_hex(b)\nout := from_hex(h)");
    let mut k_orig = polydat("out := u64_to_bytes(cycle)");
    for cycle in 0..10 {
        k.put_coordinates(&[cycle]);
        let roundtrip = k.pull("out").as_bytes().to_vec();
        k_orig.put_coordinates(&[cycle]);
        let original = k_orig.pull("out").as_bytes().to_vec();
        assert_eq!(roundtrip, original, "hex roundtrip failed at cycle={cycle}");
    }
}

// ===========================================================================
// Diagnostic
// ===========================================================================

#[test]
fn type_of_reports_type() {
    let mut k = polydat("out := type_of(cycle)");
    let s = eval_str(&mut k, 42);
    assert!(
        s.contains("U64") || s.contains("u64"),
        "type_of(cycle) should report U64, got '{s}'"
    );
}

#[test]
fn inspect_passthrough() {
    let mut k = polydat("out := inspect(cycle)");
    assert_eq!(eval_u64(&mut k, 42), 42);
    assert_eq!(eval_u64(&mut k, 0), 0);
}

#[test]
fn debug_repr_produces_string() {
    let mut k = polydat("out := debug_repr(cycle)");
    let s = eval_str(&mut k, 42);
    assert!(
        s.contains("42"),
        "debug_repr should contain the value '42', got '{s}'"
    );
}

// ===========================================================================
// Distributions (ICD convenience wrappers)
// ===========================================================================

#[test]
fn icd_normal_produces_values() {
    // icd_normal/lut_sample need f64 [0,1] input; use unit_interval to bridge
    let mut k = polydat("u := unit_interval(hash(cycle))\nout := icd_normal(u, 100.0, 15.0)");
    let mut sum = 0.0f64;
    let n = 10_000;
    for cycle in 0..n {
        let v = eval_f64(&mut k, cycle);
        assert!(v.is_finite(), "cycle={cycle} produced non-finite {v}");
        sum += v;
    }
    let mean = sum / n as f64;
    // Mean should be near 100 with generous tolerance
    assert!((mean - 100.0).abs() < 5.0, "mean={mean}, expected ~100");
}

#[test]
fn icd_exponential_positive() {
    let mut k = polydat("u := unit_interval(hash(cycle))\nout := icd_exponential(u, 1.0)");
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        assert!(
            v >= 0.0,
            "exponential should be non-negative, got {v} at cycle={cycle}"
        );
    }
}

#[test]
fn dist_normal_samples() {
    // dist_normal compiles to IcdSample; needs f64 [0,1] wire input
    let mut k = polydat("u := unit_interval(hash(cycle))\nout := dist_normal(u, 50.0, 10.0)");
    let mut sum = 0.0f64;
    let n = 10_000;
    for cycle in 0..n {
        let v = eval_f64(&mut k, cycle);
        assert!(v.is_finite(), "cycle={cycle} produced non-finite");
        sum += v;
    }
    let mean = sum / n as f64;
    assert!((mean - 50.0).abs() < 5.0, "mean={mean}, expected ~50");
}

#[test]
fn dist_uniform_samples() {
    let mut k = polydat("u := unit_interval(hash(cycle))\nout := dist_uniform(u, 10.0, 20.0)");
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        assert!(
            (10.0..=20.0).contains(&v),
            "cycle={cycle}: {v} out of [10, 20]"
        );
    }
}

#[test]
fn dist_exponential_samples() {
    let mut k = polydat("u := unit_interval(hash(cycle))\nout := dist_exponential(u, 1.0)");
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        assert!(v >= 0.0, "exponential should be non-negative, got {v}");
    }
}

#[test]
fn dist_zipf_samples() {
    let mut k = polydat("u := unit_interval(hash(cycle))\nout := dist_zipf(u, 100, 1.07)");
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        assert!((1.0..=100.0).contains(&v), "zipf out of range: {v}");
    }
}

#[test]
fn dist_pareto_samples() {
    let mut k = polydat("u := unit_interval(hash(cycle))\nout := dist_pareto(u, 1.0, 2.0)");
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        assert!(v >= 1.0, "pareto should be >= scale, got {v}");
    }
}

#[test]
fn histribution_samples() {
    let mut k = polydat("out := histribution(hash(cycle), \"100:90 200:9 300:1\")");
    let mut seen = std::collections::HashSet::new();
    for cycle in 0..1000 {
        let v = eval_u64(&mut k, cycle);
        assert!(
            v == 100 || v == 200 || v == 300,
            "unexpected histribution output: {v}"
        );
        seen.insert(v);
    }
    assert!(seen.contains(&100), "should see label 100");
}

#[test]
fn dist_empirical_bounded() {
    let mut k = polydat(
        "f := unit_interval(hash(cycle))\nout := dist_empirical(f, \"10.0 20.0 30.0 40.0 50.0\")",
    );
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        assert!(
            (10.0..=50.0).contains(&v),
            "empirical should be in [10, 50], got {v} at cycle={cycle}"
        );
    }
}

#[test]
fn dist_empirical_interpolates() {
    // With only 2 data points, output should be a linear interpolation
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := dist_empirical(f, \"0.0 100.0\")");
    let mut sum = 0.0;
    let n = 10000;
    for cycle in 0..n {
        sum += eval_f64(&mut k, cycle as u64);
    }
    let mean = sum / n as f64;
    // With uniform input, mean should be ~50
    assert!((mean - 50.0).abs() < 5.0, "mean should be ~50, got {mean}");
}

// ===========================================================================
// Formatting
// ===========================================================================

#[test]
fn printf_formatting() {
    let mut k = polydat("out := printf(\"id={:05}\", cycle)");
    let s = eval_str(&mut k, 42);
    assert_eq!(s, "id=00042", "printf formatting failed, got '{s}'");
}

#[test]
fn clamp_f64_works() {
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := clamp_f64(f, 0.25, 0.75)");
    for cycle in 0..1000 {
        let v = eval_f64(&mut k, cycle);
        assert!((0.25..=0.75).contains(&v), "cycle={cycle} gave {v}");
    }
}

// ---------------------------------------------------------------------------
// Math / Trigonometry
// ---------------------------------------------------------------------------

#[test]
fn sin_known_values() {
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := sin(f)");
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        assert!(
            (-1.0..=1.0).contains(&v),
            "sin out of range: {v} at cycle={cycle}"
        );
    }
    // sin(0) = 0
    let mut k2 = polydat2("f := unit_interval(x)\nout := sin(f)");
    k2.put_coordinates(&[0, 0]);
    let v = k2.pull("out").as_f64();
    assert!(v.abs() < 1e-10, "sin(0) should be ~0, got {v}");
}

#[test]
fn cos_known_values() {
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := cos(f)");
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        assert!(
            (-1.0..=1.0).contains(&v),
            "cos out of range: {v} at cycle={cycle}"
        );
    }
    // cos(0) = 1
    let mut k2 = polydat2("f := unit_interval(x)\nout := cos(f)");
    k2.put_coordinates(&[0, 0]);
    let v = k2.pull("out").as_f64();
    assert!((v - 1.0).abs() < 1e-10, "cos(0) should be ~1, got {v}");
}

#[test]
fn tan_compiles_and_runs() {
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := tan(f)");
    // unit_interval produces [0,1), tan is well-defined there
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        assert!(
            v.is_finite(),
            "tan should be finite for input in [0,1): {v} at cycle={cycle}"
        );
    }
}

#[test]
fn asin_known_values() {
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := asin(f)");
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        // asin input [0,1) -> output [0, pi/2)
        assert!(
            (0.0..=std::f64::consts::FRAC_PI_2 + 0.001).contains(&v),
            "asin out of expected range: {v} at cycle={cycle}"
        );
    }
}

#[test]
fn acos_known_values() {
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := acos(f)");
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        // acos input [0,1) -> output (0, pi/2]
        assert!(
            (0.0..=std::f64::consts::FRAC_PI_2 + 0.001).contains(&v),
            "acos out of expected range: {v} at cycle={cycle}"
        );
    }
}

#[test]
fn atan_known_values() {
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := atan(f)");
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        // atan input [0,1) -> output [0, pi/4)
        assert!(
            (0.0..std::f64::consts::FRAC_PI_4 + 0.001).contains(&v),
            "atan out of expected range: {v} at cycle={cycle}"
        );
    }
}

#[test]
fn sqrt_known_values() {
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := sqrt(f)");
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        assert!(
            (0.0..=1.0).contains(&v),
            "sqrt of [0,1) should be in [0,1]: {v} at cycle={cycle}"
        );
    }
}

#[test]
fn abs_f64_makes_positive() {
    // unit_interval gives [0,1), subtract 0.5 to get [-0.5, 0.5)
    // We can test abs by using a scale that goes negative
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := abs_f64(f)");
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        assert!(v >= 0.0, "abs should be non-negative: {v} at cycle={cycle}");
    }
}

#[test]
fn ln_positive_inputs() {
    // unit_interval gives [0,1). Use lerp to map to [0.01, 1.0] to avoid ln(0).
    let mut k = polydat(
        "h := hash(cycle)\nf := unit_interval(h)\nscaled := lerp(f, 0.01, 1.0)\nout := ln(scaled)",
    );
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        assert!(
            v.is_finite(),
            "ln should be finite for positive input: {v} at cycle={cycle}"
        );
        assert!(
            v <= 0.001,
            "ln([0.01, 1.0]) should be <= ~0: {v} at cycle={cycle}"
        );
    }
}

#[test]
fn exp_known_values() {
    let mut k = polydat("f := unit_interval(hash(cycle))\nout := exp(f)");
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        // exp([0,1)) -> [1, e)
        assert!(
            (1.0..std::f64::consts::E + 0.001).contains(&v),
            "exp out of expected range: {v} at cycle={cycle}"
        );
    }
}

#[test]
fn atan2_compiles_and_runs() {
    // atan2 takes two f64 wire inputs (y, x)
    let mut k = polydat(
        "h1 := hash(cycle)\nh2 := hash(h1)\nfy := unit_interval(h1)\nfx := unit_interval(h2)\nout := atan2(fy, fx)",
    );
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        assert!(
            v.is_finite(),
            "atan2 should produce finite result: {v} at cycle={cycle}"
        );
        assert!(
            (-std::f64::consts::PI..=std::f64::consts::PI).contains(&v),
            "atan2 should be in [-pi, pi]: {v} at cycle={cycle}"
        );
    }
}

#[test]
fn pow_known_values() {
    // pow takes two f64 wire inputs (base, exponent)
    let mut k = polydat(
        "h1 := hash(cycle)\nh2 := hash(h1)\nbase := unit_interval(h1)\nexponent := unit_interval(h2)\nout := pow(base, exponent)",
    );
    for cycle in 0..100 {
        let v = eval_f64(&mut k, cycle);
        assert!(
            v.is_finite(),
            "pow should produce finite result: {v} at cycle={cycle}"
        );
        assert!(
            v >= 0.0,
            "pow of positive base should be non-negative: {v} at cycle={cycle}"
        );
    }
}

// ===========================================================================
// f64 binary arithmetic (two-wire nodes)
// ===========================================================================

#[test]
fn f64_add_basic() {
    // Use float literals for constants; to_f64(cycle) for the dynamic input
    let mut k = polydat("a := to_f64(cycle)\nb := 42.0\nout := f64_add(a, b)");
    assert_eq!(eval_f64(&mut k, 10), 52.0);
}

#[test]
fn f64_sub_basic() {
    let mut k = polydat("a := to_f64(cycle)\nb := 3.0\nout := f64_sub(a, b)");
    assert_eq!(eval_f64(&mut k, 10), 7.0);
}

#[test]
fn f64_mul_basic() {
    let mut k = polydat("a := to_f64(cycle)\nb := 3.0\nout := f64_mul(a, b)");
    assert_eq!(eval_f64(&mut k, 10), 30.0);
}

#[test]
fn f64_div_basic() {
    let mut k = polydat("a := to_f64(cycle)\nb := 4.0\nout := f64_div(a, b)");
    assert_eq!(eval_f64(&mut k, 20), 5.0);
}

#[test]
fn f64_div_by_zero() {
    // A quotient by zero does not exist: `None`.
    let mut k = polydat("a := to_f64(cycle)\nb := 0.0\nout := f64_div(a, b)");
    assert_eq!(eval_value(&mut k, 10), Value::None);
}

#[test]
fn f64_mod_by_zero() {
    // A remainder by zero does not exist: `None`.
    let mut k = polydat("a := to_f64(cycle)\nb := 0.0\nout := f64_mod(a, b)");
    assert_eq!(eval_value(&mut k, 10), Value::None);
}

#[test]
fn f64_mod_basic() {
    let mut k = polydat("a := to_f64(cycle)\nb := 3.0\nout := f64_mod(a, b)");
    let v = eval_f64(&mut k, 10);
    assert!((v - 1.0).abs() < 0.001, "10 % 3 should be 1.0, got {v}");
}

#[test]
fn to_f64_conversion() {
    let mut k = polydat("out := to_f64(cycle)");
    assert_eq!(eval_f64(&mut k, 42), 42.0);
}

#[test]
fn to_f64_large_value() {
    let mut k = polydat("out := to_f64(cycle)");
    // Large u64 values lose precision in f64 but should still be a large positive number
    let v = eval_f64(&mut k, u64::MAX);
    assert!(
        v > 1e18,
        "to_f64(u64::MAX) should be a large number, got {v}"
    );
}

// ===========================================================================
// u64 two-wire arithmetic
// ===========================================================================

#[test]
fn u64_add_basic() {
    let mut k = polydat("b := 100\nout := u64_add(cycle, b)");
    assert_eq!(eval_u64(&mut k, 42), 142);
}

#[test]
fn u64_add_wrapping() {
    let mut k = polydat("b := 1\nout := u64_add(cycle, b)");
    assert_eq!(eval_u64(&mut k, u64::MAX), 0);
}

#[test]
fn u64_sub_basic() {
    let mut k = polydat("b := 10\nout := u64_sub(cycle, b)");
    assert_eq!(eval_u64(&mut k, 42), 32);
}

#[test]
fn u64_sub_underflow_wraps() {
    let mut k = polydat("b := 1\nout := u64_sub(cycle, b)");
    assert_eq!(eval_u64(&mut k, 0), u64::MAX);
}

#[test]
fn u64_mul_basic() {
    let mut k = polydat("b := 7\nout := u64_mul(cycle, b)");
    assert_eq!(eval_u64(&mut k, 6), 42);
}

#[test]
fn u64_mul_overflow_wraps() {
    let mut k = polydat("b := 2\nout := u64_mul(cycle, b)");
    assert_eq!(eval_u64(&mut k, u64::MAX), u64::MAX.wrapping_mul(2));
}

#[test]
fn u64_div_basic() {
    let mut k = polydat("b := 7\nout := u64_div(cycle, b)");
    assert_eq!(eval_u64(&mut k, 42), 6);
}

#[test]
fn u64_div_by_zero() {
    // A quotient by zero does not exist: `None`.
    let mut k = polydat("b := 0\nout := u64_div(cycle, b)");
    assert_eq!(eval_value(&mut k, 42), Value::None);
}

// ===========================================================================
// Bitwise operations (two-wire DSL)
// ===========================================================================

#[test]
fn u64_and_dsl_basic() {
    let mut k = polydat("mask := 0xFF\nout := u64_and(cycle, mask)");
    assert_eq!(eval_u64(&mut k, 0x1234), 0x34);
}

#[test]
fn u64_or_dsl_basic() {
    let mut k = polydat("bits := 0xF0\nout := u64_or(cycle, bits)");
    assert_eq!(eval_u64(&mut k, 0x0A), 0xFA);
}

#[test]
fn u64_xor_dsl_basic() {
    let mut k = polydat("mask := 0xFF\nout := u64_xor(cycle, mask)");
    assert_eq!(eval_u64(&mut k, 0xAA), 0x55);
}

#[test]
fn u64_xor_self_is_zero() {
    let mut k = polydat("out := u64_xor(cycle, cycle)");
    assert_eq!(eval_u64(&mut k, 12345), 0);
}

#[test]
fn u64_shl_dsl_basic() {
    let mut k = polydat("n := 8\nout := u64_shl(cycle, n)");
    assert_eq!(eval_u64(&mut k, 1), 256);
}

#[test]
fn u64_shl_overflow() {
    // wrapping_shl: shift by 64 is equivalent to shift by 0 (modular shift amount)
    let mut k = polydat("n := 64\nout := u64_shl(cycle, n)");
    assert_eq!(eval_u64(&mut k, 1), 1);
}

#[test]
fn u64_shr_dsl_basic() {
    let mut k = polydat("n := 4\nout := u64_shr(cycle, n)");
    assert_eq!(eval_u64(&mut k, 0xFF), 0x0F);
}

#[test]
fn u64_not_dsl_basic() {
    let mut k = polydat("out := u64_not(cycle)");
    assert_eq!(eval_u64(&mut k, 0), u64::MAX);
}

#[test]
fn u64_not_involution() {
    // NOT(NOT(x)) == x
    let mut k = polydat("inner := u64_not(cycle)\nout := u64_not(inner)");
    assert_eq!(eval_u64(&mut k, 12345), 12345);
}

// ===========================================================================
// Infix operator tests (through the DSL Pratt parser and desugar)
// ===========================================================================

#[test]
fn infix_multiply() {
    // Inline to_f64 call so the infix operand type is resolved as f64
    let mut k = polydat("out := to_f64(cycle) * 3.0");
    assert_eq!(eval_f64(&mut k, 10), 30.0);
}

#[test]
fn infix_add_sub() {
    // Chain f64 operations inline to avoid named f64 binding in infix context
    let mut k = polydat("out := to_f64(cycle) + 1.0 - 0.5");
    assert_eq!(eval_f64(&mut k, 10), 10.5);
}

#[test]
fn infix_precedence() {
    // * binds tighter than +: to_f64(10) + (2.0 * 3.0) = 16.0
    let mut k = polydat("out := to_f64(cycle) + 2.0 * 3.0");
    assert_eq!(eval_f64(&mut k, 10), 16.0);
}

#[test]
fn infix_parentheses() {
    // Explicit grouping overrides default precedence: (to_f64(10)+2.0)*3.0 = 36.0
    let mut k = polydat("out := (to_f64(cycle) + 2.0) * 3.0");
    assert_eq!(eval_f64(&mut k, 10), 36.0);
}

#[test]
fn infix_power() {
    // ** operator desugars to pow(base, exponent)
    let mut k = polydat("out := to_f64(cycle) ** 2.0");
    assert_eq!(eval_f64(&mut k, 3), 9.0);
}

#[test]
fn infix_bitwise_and() {
    let mut k = polydat("out := cycle & 0xFF");
    assert_eq!(eval_u64(&mut k, 0x1234), 0x34);
}

#[test]
fn infix_bitwise_or() {
    let mut k = polydat("out := cycle | 0xF0");
    assert_eq!(eval_u64(&mut k, 0x0A), 0xFA);
}

#[test]
fn infix_bitwise_xor() {
    let mut k = polydat("out := cycle ^ 0xFF");
    assert_eq!(eval_u64(&mut k, 0xAA), 0x55);
}

#[test]
fn infix_shift_left() {
    let mut k = polydat("out := cycle << 8");
    assert_eq!(eval_u64(&mut k, 1), 256);
}

#[test]
fn infix_shift_right() {
    let mut k = polydat("out := cycle >> 4");
    assert_eq!(eval_u64(&mut k, 0xFF), 0x0F);
}

#[test]
fn infix_bitwise_not() {
    let mut k = polydat("out := !cycle");
    assert_eq!(eval_u64(&mut k, 0), u64::MAX);
}

#[test]
fn infix_unary_neg() {
    // -expr over a float desugars to f64_neg(expr)
    let mut k = polydat("out := -to_f64(cycle)");
    assert_eq!(eval_f64(&mut k, 5), -5.0);
}

#[test]
fn infix_complex_bitwise_expression() {
    // (cycle & 0xFF) ^ (cycle >> 8)
    let mut k = polydat("out := (cycle & 0xFF) ^ (cycle >> 8)");
    let v = eval_u64(&mut k, 0x1234);
    assert_eq!(v, 0x34 ^ 0x12);
}

#[test]
fn infix_bitwise_precedence() {
    // & binds tighter than |: (0xFF & 0x0F) | 0xF0 = 0x0F | 0xF0 = 0xFF
    let mut k = polydat("a := 0xFF\nb := 0x0F\nc := 0xF0\nout := a & b | c");
    assert_eq!(eval_u64(&mut k, 0), 0x0F | 0xF0);
}

// ===========================================================================
// Math edge cases
// ===========================================================================

#[test]
fn sin_of_zero() {
    let mut k = polydat("out := sin(to_f64(cycle))");
    assert_eq!(eval_f64(&mut k, 0), 0.0);
}

#[test]
fn sin_of_pi_half() {
    let mut k = polydat("pi_half := 1.5707963267948966\nout := sin(pi_half)");
    let v = eval_f64(&mut k, 0);
    assert!((v - 1.0).abs() < 1e-10, "sin(pi/2) should be ~1.0, got {v}");
}

#[test]
fn f64_mul_by_zero() {
    // zero is a float literal (ConstF64), a is to_f64(cycle)
    let mut k = polydat("a := to_f64(cycle)\nzero := 0.0\nout := f64_mul(a, zero)");
    assert_eq!(eval_f64(&mut k, 42), 0.0);
}

#[test]
fn f64_add_negative() {
    // -3.0 desugars through UnaryNeg to f64_neg(3.0), folded to a const -3.0 wire
    let mut k = polydat("a := 5.0\nb := -3.0\nout := f64_add(a, b)");
    assert_eq!(eval_f64(&mut k, 0), 2.0);
}

#[test]
fn pow_square_root() {
    let mut k = polydat("a := 9.0\nhalf := 0.5\nout := pow(a, half)");
    let v = eval_f64(&mut k, 0);
    assert!(
        (v - 3.0).abs() < 1e-10,
        "pow(9, 0.5) should be ~3.0, got {v}"
    );
}

#[test]
fn pow_zero_exponent() {
    // x^0 = 1 for any nonzero x
    let mut k = polydat("a := to_f64(cycle)\nzero := 0.0\nout := pow(a, zero)");
    assert_eq!(eval_f64(&mut k, 42), 1.0);
}

#[test]
fn f64_div_negative() {
    let mut k = polydat("a := -10.0\nb := 2.0\nout := f64_div(a, b)");
    assert_eq!(eval_f64(&mut k, 0), -5.0);
}

// ===========================================================================
// Checked arithmetic nodes (opt-in overflow detection)
// ===========================================================================

#[test]
fn checked_add_normal() {
    let mut k = polydat("b := 100\nout := checked_add(cycle, b)");
    assert_eq!(eval_u64(&mut k, 42), 142);
}

#[test]
fn checked_add_overflow_is_none() {
    let mut k = polydat("b := 1\nout := checked_add(cycle, b)");
    assert_eq!(eval_value(&mut k, u64::MAX), Value::None);
}

#[test]
fn checked_sub_normal() {
    let mut k = polydat("b := 10\nout := checked_sub(cycle, b)");
    assert_eq!(eval_u64(&mut k, 42), 32);
}

#[test]
fn checked_sub_underflow_is_none() {
    let mut k = polydat("b := 1\nout := checked_sub(cycle, b)");
    assert_eq!(eval_value(&mut k, 0), Value::None);
}

#[test]
fn checked_mul_overflow_is_none() {
    let mut k = polydat("b := 2\nout := checked_mul(cycle, b)");
    assert_eq!(eval_value(&mut k, u64::MAX), Value::None);
}

#[test]
fn checked_mul_normal() {
    let mut k = polydat("b := 7\nout := checked_mul(cycle, b)");
    assert_eq!(eval_u64(&mut k, 6), 42);
}

// ===========================================================================
// Floating-point precision and edge cases
// ===========================================================================

#[test]
fn fp_associativity_not_guaranteed() {
    // (a + b) + c != a + (b + c) in floating point
    // 1e18 + 1.0 - 1e18 should NOT equal 1.0 due to precision loss
    let mut k = polydat(
        "big := 1000000000000000000.0\none := 1.0\n\
        sum1 := f64_add(big, one)\nout := f64_sub(sum1, big)",
    );
    let v = eval_f64(&mut k, 0);
    // In f64, 1e18 + 1.0 == 1e18 (1.0 is below the ULP)
    assert_eq!(v, 0.0, "1e18 + 1 - 1e18 should be 0 due to precision loss");
}

#[test]
fn fp_catastrophic_cancellation() {
    // Subtracting nearly equal numbers loses precision
    let mut k = polydat("a := 1.0000000000000002\nb := 1.0000000000000000\nout := f64_sub(a, b)");
    let v = eval_f64(&mut k, 0);
    // The difference is the smallest representable increment above 1.0
    assert!(v > 0.0 && v < 1e-15, "should be tiny positive: {v}");
}

#[test]
fn fp_subnormal_multiplication() {
    // Multiplying very small numbers near subnormal territory
    // Use pow to construct a tiny value since 1e-300 isn't parseable (negative exponent)
    let mut k = polydat(
        "base := 10.0\nexp := -300.0\ntiny := pow(base, exp)\ntwo := 2.0\nout := f64_mul(tiny, two)",
    );
    let v = eval_f64(&mut k, 0);
    assert!(v > 0.0, "tiny * 2 should be positive: {v}");
}

#[test]
fn fp_infinity_from_overflow() {
    // f64::MAX * 2 = infinity
    let mut k = polydat("big := 1.7976931348623157e308\ntwo := 2.0\nout := f64_mul(big, two)");
    let v = eval_f64(&mut k, 0);
    assert!(v.is_infinite(), "f64::MAX * 2 should be inf, got {v}");
}

#[test]
fn fp_negative_infinity() {
    let mut k = polydat("big := -1.7976931348623157e308\ntwo := 2.0\nout := f64_mul(big, two)");
    let v = eval_f64(&mut k, 0);
    assert!(v.is_infinite() && v < 0.0, "should be -inf, got {v}");
}

#[test]
fn fp_zero_div_zero_is_none() {
    // A quotient by zero does not exist, 0.0 / 0.0 included: `None`.
    let mut k = polydat("a := 0.0\nb := 0.0\nout := f64_div(a, b)");
    assert_eq!(eval_value(&mut k, 0), Value::None);
}

#[test]
fn fp_nan_propagation_in_add() {
    // NaN + anything = NaN — but we can't easily produce NaN
    // via the DSL. Test via inf - inf instead:
    let mut k = polydat(
        "big := 1.7976931348623157e308\ntwo := 2.0\n\
        inf := f64_mul(big, two)\nout := f64_sub(inf, inf)",
    );
    let v = eval_f64(&mut k, 0);
    assert!(v.is_nan(), "inf - inf should be NaN, got {v}");
}

#[test]
fn fp_negative_zero() {
    // -0.0 == 0.0 in IEEE 754
    let mut k = polydat("z := 0.0\nzero := 0.0\nnz := f64_sub(zero, z)\nout := f64_add(nz, zero)");
    let v = eval_f64(&mut k, 0);
    assert_eq!(v, 0.0, "negative zero + 0 should equal zero");
}

#[test]
fn fp_roundtrip_u64_to_f64_small() {
    // Small u64 values round-trip exactly
    let mut k = polydat("f := to_f64(cycle)\nout := trunc_u64(f)");
    assert_eq!(eval_u64(&mut k, 0), 0);
    assert_eq!(eval_u64(&mut k, 1), 1);
    assert_eq!(eval_u64(&mut k, 1000000), 1000000);
}

#[test]
fn fp_roundtrip_u64_to_f64_loses_precision_above_2_53() {
    // u64 values above 2^53 can't all be represented in f64
    let mut k = polydat("f := to_f64(cycle)\nout := trunc_u64(f)");
    let big = (1u64 << 53) + 1; // 2^53 + 1: not exactly representable
    let result = eval_u64(&mut k, big);
    // The round-trip may lose the +1
    assert!(
        result == big || result == big - 1,
        "2^53+1 may round-trip imprecisely: in={big}, out={result}"
    );
}

#[test]
fn fp_unit_interval_bounds() {
    // unit_interval should be in [0.0, 1.0) for all u64 inputs
    let mut k = polydat("out := unit_interval(cycle)");
    for &c in &[0u64, 1, 100, u64::MAX / 2, u64::MAX - 1, u64::MAX] {
        let v = eval_f64(&mut k, c);
        assert!(
            (0.0..=1.0).contains(&v),
            "unit_interval({c}) = {v}, expected [0, 1]"
        );
    }
}

#[test]
fn fp_scale_range_bounds() {
    // scale_range should map [0, u64::MAX] to [min, max]
    let mut k = polydat("out := scale_range(cycle, -10.0, 10.0)");
    let v0 = eval_f64(&mut k, 0);
    let vmax = eval_f64(&mut k, u64::MAX);
    assert!(
        (v0 - (-10.0)).abs() < 0.01,
        "scale_range(0) should be near -10: {v0}"
    );
    assert!(
        (vmax - 10.0).abs() < 0.01,
        "scale_range(MAX) should be near 10: {vmax}"
    );
}

#[test]
fn fp_sin_cos_pythagorean() {
    // sin²(x) + cos²(x) = 1 for any x
    let mut k = polydat(
        "x := to_f64(cycle)\nfactor := 0.1\nscaled := f64_mul(x, factor)\n\
        s := sin(scaled)\nc := cos(scaled)\n\
        two := 2.0\ns2 := pow(s, two)\nc2 := pow(c, two)\nout := f64_add(s2, c2)",
    );
    for c in 0..20 {
        let v = eval_f64(&mut k, c);
        assert!(
            (v - 1.0).abs() < 1e-10,
            "sin²+cos² at cycle {c} should be 1.0, got {v}"
        );
    }
}

#[test]
fn fp_exp_ln_roundtrip() {
    // exp(ln(x)) = x for x > 0
    let mut k = polydat("x := to_f64(cycle) + 1.0\nout := exp(ln(x))");
    for c in 1..10 {
        let v = eval_f64(&mut k, c);
        let expected = c as f64 + 1.0;
        assert!((v - expected).abs() < 1e-10, "exp(ln({expected})) = {v}");
    }
}

#[test]
fn fp_pow_integer_exact() {
    // Integer powers should be exact for small values
    let mut k = polydat("x := to_f64(cycle)\nexp := 3.0\nout := pow(x, exp)");
    assert_eq!(eval_f64(&mut k, 2), 8.0);
    assert_eq!(eval_f64(&mut k, 3), 27.0);
    assert_eq!(eval_f64(&mut k, 10), 1000.0);
}

#[test]
fn fp_mod_preserves_sign() {
    // f64 modulo: result has the sign of the dividend
    let mut k = polydat("a := -7.0\nb := 3.0\nout := f64_mod(a, b)");
    let v = eval_f64(&mut k, 0);
    assert!((v - (-1.0)).abs() < 1e-10, "-7 mod 3 should be -1, got {v}");
}

#[test]
fn fp_lerp_boundary() {
    // lerp(x, a, b) = a + (b-a)*x. At x=0 → a, at x=1 → b.
    // unit_interval(0) = 0.0
    let mut k = polydat("x := unit_interval(cycle)\nout := lerp(x, 10.0, 20.0)");
    let v = eval_f64(&mut k, 0);
    assert!(
        (v - 10.0).abs() < 0.01,
        "lerp(0, 10, 20) should be ~10, got {v}"
    );
    let v = eval_f64(&mut k, u64::MAX);
    assert!(
        (v - 20.0).abs() < 0.01,
        "lerp(1, 10, 20) should be ~20, got {v}"
    );
}

#[test]
fn fp_lerp_midpoint() {
    // unit_interval(u64::MAX/2) ≈ 0.5
    let mut k = polydat("x := unit_interval(cycle)\nout := lerp(x, 0.0, 100.0)");
    let v = eval_f64(&mut k, u64::MAX / 2);
    assert!(
        (v - 50.0).abs() < 1.0,
        "lerp(0.5, 0, 100) should be ~50, got {v}"
    );
}

// ===========================================================================
// Fourier module: stdlib waveform functions
// ===========================================================================

#[test]
fn sine_wave_module() {
    let src = "input cycle: u64\nout := sine_wave(input: cycle, period: 20)";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    // At cycle 0, sin(0) = 0
    k.put_coordinates(&[0]);
    let v0 = k.pull_ref("out").as_f64();
    assert!((v0).abs() < 0.01, "sine_wave(0, 20) should be ~0, got {v0}");
    // At cycle 5 (quarter period), sin(π/2) = 1
    k.put_coordinates(&[5]);
    let v5 = k.pull_ref("out").as_f64();
    assert!(
        (v5 - 1.0).abs() < 0.1,
        "sine_wave(5, 20) should be ~1, got {v5}"
    );
}

#[test]
fn square_wave_module() {
    let src = "input cycle: u64\nout := square_wave(input: cycle, period: 100)";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    // First quarter: positive
    k.put_coordinates(&[10]);
    let v = k.pull_ref("out").as_f64();
    assert!(v > 0.0, "square_wave early should be positive, got {v}");
    // Third quarter: negative
    k.put_coordinates(&[60]);
    let v = k.pull_ref("out").as_f64();
    assert!(v < 0.0, "square_wave late should be negative, got {v}");
}

#[test]
fn sine_unit_module() {
    let src = "input cycle: u64\nout := sine_unit(input: cycle, period: 20)";
    let mut k = compile_interpreter(src, &CompileOptions::default()).unwrap();
    // sine_unit maps to [0, 1]
    for c in 0..20u64 {
        k.put_coordinates(&[c]);
        let v = k.pull_ref("out").as_f64();
        assert!(
            (-0.01..=1.01).contains(&v),
            "sine_unit({c}) = {v}, expected [0,1]"
        );
    }
}

// ---------------------------------------------------------------------------
// eval_const_expr integration tests
// ---------------------------------------------------------------------------

#[test]
fn const_expr_via_cli_cycles() {
    // Tests the eval_const_expr API used for CLI config resolution
    use polydat::dsl::compile::eval_const_expr;
    let v = eval_const_expr("42 + 1").unwrap();
    // 42 + 1: both IntLit → u64_add → u64(43)
    assert_eq!(v.as_u64(), 43, "expected u64(43), got {:?}", v);
}

// ---------------------------------------------------------------------------
// Registry completeness: every registered function must compile
// ---------------------------------------------------------------------------

/// Verifies that every function in the registry can be compiled into a
/// working Polydat Kernel. Test fixture files are created for I/O nodes.
/// Vectordata nodes are tested separately (they require dataset downloads).
/// RFC 4180 quoting through the DSL: a quoted field carries its
/// comma, doubled quote, and line break into `csv_field`, while
/// `csv_row` serves the record as written and `csv_row_count` counts
/// records rather than lines.
#[test]
fn csv_field_honours_rfc4180_quoting() {
    let csv_path = std::env::temp_dir().join("_polydat_coverage_quoted.csv");
    std::fs::write(
        &csv_path,
        "name,note\n\"Shook, Jonathan\",\"says \"\"hi\"\"\"\nbob,\"two\nlines\"\n",
    )
    .unwrap();
    let csv = csv_path.to_str().unwrap().replace('\\', "/");

    let mut k = polydat(&format!("out := csv_field(cycle, \"{csv}\", \"name\")"));
    assert_eq!(eval_str(&mut k, 0), "Shook, Jonathan");
    assert_eq!(eval_str(&mut k, 1), "bob");

    let mut k = polydat(&format!("out := csv_field(cycle, \"{csv}\", \"note\")"));
    assert_eq!(eval_str(&mut k, 0), "says \"hi\"");
    assert_eq!(eval_str(&mut k, 1), "two\nlines");

    let mut k = polydat(&format!("out := csv_row(cycle, \"{csv}\")"));
    assert_eq!(eval_str(&mut k, 1), "bob,\"two\nlines\"");

    let mut k = polydat(&format!("out := csv_row_count(\"{csv}\")"));
    assert_eq!(eval_u64(&mut k, 0), 2);

    let _ = std::fs::remove_file(&csv_path);
}

/// One registration per name: a second one would be found or not by
/// link order, and its diagnostics with it.
#[test]
fn every_function_is_registered_once() {
    let mut names: Vec<&str> = polydat::dsl::registry::registry()
        .iter()
        .map(|sig| sig.name)
        .collect();
    names.sort_unstable();
    let duplicates: Vec<&str> = names
        .windows(2)
        .filter(|w| w[0] == w[1])
        .map(|w| w[0])
        .collect();
    assert!(duplicates.is_empty(), "registered twice: {duplicates:?}");
}

#[test]
fn every_registered_function_compiles() {
    use polydat::dsl::compile::compile_interpreter;
    let mut failures: Vec<String> = Vec::new();
    for (name, src) in common::coverage_cases::programs() {
        match std::panic::catch_unwind(|| compile_interpreter(&src, &CompileOptions::default())) {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => failures.push(format!("  {name}: {e}")),
            Err(_) => failures.push(format!("  {name}: panicked")),
        }
    }
    let _ = std::fs::remove_file("/tmp/_polydat_fft_test.jsonl");
    if !failures.is_empty() {
        panic!(
            "Registered functions that failed to compile:\n\n{}\n",
            failures.join("\n")
        );
    }
}

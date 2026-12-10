// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The round-number families: the powers, Fibonacci steps, and
//! nearest-pick the `floor_*`, `ceiling_*`, and `closest_*` nodes and
//! their native lowerings compute with, and the twelve selectors
//! themselves ([`floor_base10`] to [`closest_binomial`]), the one copy
//! the nodes and native code both run.
//!
//! A selector answers a member of its family. Every member is a
//! positive finite number, so for an `x` that is not one (`x <= 0`,
//! NaN, an infinity) no member is the largest below it or the nearest
//! to it, and the selector answers `None` (none_semantics.md, "Nodes
//! that answer None"). Native code reads that `None` as a NaN, which no
//! selector answers for a value.

// ---------------------------------------------------------------------------
// Private helpers (not nodes — plain module fns callable from node bodies).
// ---------------------------------------------------------------------------

/// True only for a strictly-positive, finite `x`. Every family selector
/// gates on this and answers `None` otherwise.
#[inline]
pub fn positive_finite(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// Largest power of ten `10^n <= x`. Assumes `positive_finite(x)`.
///
/// The exponent is taken from `log10(x).floor()` but reconstructed with
/// `powi` (exact for `|result| < 2^53`) and corrected by at most one step,
/// so a one-ulp `log10` error at an exact power-of-ten boundary can't leak.
///
/// `pub` so non-node callers can reuse the exact `floor_base10` formula
/// without re-deriving it (DRY). `floor_base10` the node is just this
/// function behind the `positive_finite` guard, so a caller that already
/// guarantees a strictly-positive, finite `x` (e.g. the CQL batch-stride
/// planner, which floors `budget / row_size`) can call this directly.
#[inline]
pub fn floor_pow10(x: f64) -> f64 {
    let mut e = x.log10().floor() as i32;
    let mut p = 10f64.powi(e);
    if p > x {
        e -= 1;
        p = 10f64.powi(e);
    } else if p * 10.0 <= x {
        e += 1;
        p = 10f64.powi(e);
    }
    p
}

/// Largest power of two `2^n <= x`. Assumes `positive_finite(x)`.
///
/// Same `powi` + one-step-correction scheme as [`floor_pow10`].
#[inline]
pub fn floor_pow2(x: f64) -> f64 {
    let mut e = x.log2().floor() as i32;
    let mut p = 2f64.powi(e);
    if p > x {
        e -= 1;
        p = 2f64.powi(e);
    } else if p * 2.0 <= x {
        e += 1;
        p = 2f64.powi(e);
    }
    p
}

/// Pick whichever of `lo` / `hi` is nearer to `x` by absolute distance.
/// Ties resolve to `lo` (the floor), per the `closest_*` contract.
#[inline]
pub fn pick_closest(x: f64, lo: f64, hi: f64) -> f64 {
    if (hi - x).abs() < (x - lo).abs() {
        hi
    } else {
        lo
    }
}

/// Largest Fibonacci number (`1, 2, 3, 5, 8, …`) that is `<= x`, or
/// `None` when `x < 1` (nothing in the sequence is that small). Assumes
/// finite `x`.
pub fn floor_fibonacci_val(x: f64) -> Option<f64> {
    if x < 1.0 {
        return None;
    }
    let (mut a, mut b) = (1.0f64, 2.0f64);
    while b <= x {
        let next = a + b;
        a = b;
        b = next;
        if !b.is_finite() {
            return Some(a);
        }
    }
    Some(a)
}

/// Smallest Fibonacci number (`1, 2, 3, 5, 8, …`) that is `>= x`; `1.0` for
/// `x <= 1`. Assumes `positive_finite(x)`.
pub fn ceiling_fibonacci_val(x: f64) -> f64 {
    let (mut a, mut b) = (1.0f64, 2.0f64);
    if x <= a {
        return a;
    }
    loop {
        if b >= x {
            return b;
        }
        let next = a + b;
        a = b;
        b = next;
        if !b.is_finite() {
            return b;
        }
    }
}

// ---------------------------------------------------------------------------
// The selectors.
// ---------------------------------------------------------------------------

/// Largest power of ten `<= x`: `10^floor(log10(x))`; `None` unless `x`
/// is positive and finite.
pub fn floor_base10(x: f64) -> Option<f64> {
    positive_finite(x).then(|| floor_pow10(x))
}

/// Smallest power of ten `>= x`: `10^ceil(log10(x))`; `None` unless `x`
/// is positive and finite.
pub fn ceiling_base10(x: f64) -> Option<f64> {
    let lo = floor_base10(x)?;
    Some(if lo == x { lo } else { lo * 10.0 })
}

/// Power of ten nearest to `x` by absolute distance (ties to the
/// floor); `None` unless `x` is positive and finite.
pub fn closest_base10(x: f64) -> Option<f64> {
    Some(pick_closest(x, floor_base10(x)?, ceiling_base10(x)?))
}

/// `x` rounded down to a multiple of its base-ten magnitude
/// `10^floor(log10(x))`; `None` unless `x` is positive and finite.
pub fn floor_decade(x: f64) -> Option<f64> {
    let base = floor_base10(x)?;
    Some((x / base).floor() * base)
}

/// `x` rounded up to a multiple of its base-ten magnitude; `None`
/// unless `x` is positive and finite.
pub fn ceiling_decade(x: f64) -> Option<f64> {
    let base = floor_base10(x)?;
    Some((x / base).ceil() * base)
}

/// `x` rounded to the nearest multiple of its base-ten magnitude;
/// `None` unless `x` is positive and finite.
pub fn closest_decade(x: f64) -> Option<f64> {
    let base = floor_base10(x)?;
    Some((x / base).round() * base)
}

/// Largest Fibonacci number `<= x`; `None` unless `x` is finite and at
/// least 1, the sequence's least member.
pub fn floor_fibonacci(x: f64) -> Option<f64> {
    if !positive_finite(x) {
        return None;
    }
    floor_fibonacci_val(x)
}

/// Smallest Fibonacci number `>= x`; `None` unless `x` is positive and
/// finite.
pub fn ceiling_fibonacci(x: f64) -> Option<f64> {
    positive_finite(x).then(|| ceiling_fibonacci_val(x))
}

/// Fibonacci number nearest to `x` by absolute distance (ties to the
/// floor); `None` unless `x` is positive and finite. Below 1 the only
/// candidate is the ceiling, 1.
pub fn closest_fibonacci(x: f64) -> Option<f64> {
    let hi = ceiling_fibonacci(x)?;
    Some(match floor_fibonacci_val(x) {
        Some(lo) => pick_closest(x, lo, hi),
        None => hi,
    })
}

/// Largest power of two `<= x`: `2^floor(log2(x))`; `None` unless `x`
/// is positive and finite.
pub fn floor_binomial(x: f64) -> Option<f64> {
    positive_finite(x).then(|| floor_pow2(x))
}

/// Smallest power of two `>= x`: `2^ceil(log2(x))`; `None` unless `x`
/// is positive and finite.
pub fn ceiling_binomial(x: f64) -> Option<f64> {
    let lo = floor_binomial(x)?;
    Some(if lo == x { lo } else { lo * 2.0 })
}

/// Power of two nearest to `x` by absolute distance (ties to the
/// floor); `None` unless `x` is positive and finite.
pub fn closest_binomial(x: f64) -> Option<f64> {
    Some(pick_closest(x, floor_binomial(x)?, ceiling_binomial(x)?))
}

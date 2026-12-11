// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Float text, byte-identical to Rust's formatting and faster.
//!
//! A tile encodes an `f64` hole as `format!("{f:?}")` when the hole has
//! no format and as `format!("{f:.N}")` under a `.N` precision
//! (polytile.md §7.1). Those bytes are the tile's contract on every engine, so a
//! faster writer is only admissible if it produces the same bytes for
//! every value. This module is that writer, and
//! `tests/float_text.rs` is the proof: a differential over edge values,
//! arithmetic series, and a million seeded bit patterns, for the
//! shortest form and every precision 0 through 9.
//!
//! **Shortest form** ([`write_shortest`]). Rust's `Debug` for `f64`
//! prints the shortest round-trip digits, as a decimal with at least
//! one fractional digit (`100.0`, `0.1`, `-0.0`) when the magnitude is
//! in `[1e-4, 1e16)` and otherwise in exponent form (`1e16`,
//! `1.5e-7`). The `ryu` crate produces the same shortest digits and,
//! for every class but one, the same layout; the exception is
//! `[1e-5, 1e-4)`, which ryu lays out as `0.00005` and Rust as `5e-5`.
//! The writer takes ryu's text and re-lays out that one class from
//! ryu's digits. The digits themselves agree except on a tie: a value
//! whose exact decimal expansion is one digit longer than its shortest
//! form and ends in 5 (`2231889947293916.25`, whose shortest forms
//! `…916.2` and `…916.3` both round-trip), where ryu rounds to the
//! even digit and Rust rounds up. The writer detects a tie exactly from
//! the float's odd mantissa and exponent and falls back to `format!`
//! for it, so the proof's random sweep is what establishes that no
//! other class differs.
//!
//! **Fixed precision** ([`write_fixed`]). `format!("{f:.N}")` rounds
//! the exact binary value to `N` fractional digits, half to even on the
//! exact decimal expansion. Rounding the shortest digits is not the
//! same operation (0.295 is below the tie in binary, so `.2` gives
//! `0.29`, where rounding the text `0.295` half-even gives `0.30`).
//! The writer decodes the float to `m * 2^e` and computes
//! `round(m * 10^N * 2^e)` in `u128` arithmetic: for `e < 0` the
//! quotient and remainder of a shift, compared against the half; for
//! `e >= 0` a left shift with no rounding at all. That is exact
//! wherever `m * 10^N * 2^max(e,0)` fits in 128 bits, which covers
//! `N <= 22` and magnitudes below about `2^(75 - 3.33 N)` (`1.6e29` at
//! `N = 9`); every other case falls back to `format!`, so the output is
//! Rust's own where the fast path does not reach. A magnitude below the
//! fast path's shift range is exactly zero at any supported precision
//! and is written as such without a fallback.

use std::fmt;

/// Powers of ten that fit `u128` alongside a 53-bit mantissa.
const POW10: [u128; 23] = {
    let mut t = [1u128; 23];
    let mut i = 1;
    while i < 23 {
        t[i] = t[i - 1] * 10;
        i += 1;
    }
    t
};

/// The largest precision the exact fast path serves.
const MAX_FAST_PRECISION: usize = POW10.len() - 1;

/// Write `f` exactly as `format!("{f:?}")` does.
pub fn write_shortest<W: fmt::Write>(f: f64, out: &mut W) -> fmt::Result {
    write_shortest_or_null(f, || false, out)
}

/// [`write_shortest`], but `null` for a float JSON has no number for
/// (NaN, an infinity) when `json` answers true, as [`write_json`]
/// writes it. `json` is asked only for such a float, so a finite one
/// costs what it costs [`write_shortest`]: a tile hole passes whether it
/// stands at a JSON value position, which it reads only then.
#[inline]
pub fn write_shortest_or_null<W: fmt::Write>(
    f: f64,
    json: impl FnOnce() -> bool,
    out: &mut W,
) -> fmt::Result {
    if !f.is_finite() {
        return write_non_finite(f, json(), out);
    }
    // A whole number below 1e16 is its integer digits and `.0`, as
    // `Debug` lays it out, `-0.0` included: no shortest-digit search
    // is needed for it.
    if f.fract() == 0.0 && f.abs() < 1e16 {
        return write_whole(f, out);
    }
    let mut buf = ryu::Buffer::new();
    let text = buf.format_finite(f);
    if shortest_is_tie(f, text) {
        return write!(out, "{f:?}");
    }
    // ryu lays out every class as Rust does except `[1e-5, 1e-4)`,
    // where ryu writes `0.0000d...` and Rust writes `d.dddde-5`.
    let (sign, body) = match text.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", text),
    };
    let Some(digits) = body.strip_prefix("0.0000") else {
        return out.write_str(text);
    };
    out.write_str(sign)?;
    out.write_str(&digits[..1])?;
    if digits.len() > 1 {
        out.write_char('.')?;
        out.write_str(&digits[1..])?;
    }
    out.write_str("e-5")
}

/// A whole `f` below 1e16 in magnitude as `Debug` writes it: its sign,
/// its integer digits and `.0`. Kept out of line, so the writer it is
/// called from stays the size its callers inline.
#[inline(never)]
fn write_whole<W: fmt::Write>(f: f64, out: &mut W) -> fmt::Result {
    if f.is_sign_negative() {
        out.write_char('-')?;
    }
    // Below 1e16 the magnitude is an exact `u64`.
    let mut n = f.abs() as u64;
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    out.write_str(std::str::from_utf8(&buf[i..]).expect("ascii digits"))?;
    out.write_str(".0")
}

/// Whether the shortest digits of finite, non-zero `f` are a tie: the
/// exact binary value lies exactly halfway between two shortest
/// candidates, where ryu rounds to the even digit and Rust's `Debug`
/// rounds up (`flt2dec::strategy::dragon::format_shortest`). `text` is
/// ryu's rendering of `f`.
///
/// The exact value is `m' * 2^e'` with `m'` odd. When `e' >= 0` its
/// decimal expansion is an integer that the shortest form reproduces
/// or ends in an even digit, so there is no tie. When `e' < 0` the
/// expansion is `X = m' * 5^j` over `10^j`, an odd multiple of five,
/// so it ends in 5; it is a tie exactly when the shortest form has one
/// digit fewer than `X`. `X` above `10^18` has more digits than any
/// shortest form plus one, so only a small `X` needs the count.
#[inline]
fn shortest_is_tie(f: f64, text: &str) -> bool {
    let bits = f.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e) = if exp_bits == 0 {
        (frac, -1074)
    } else {
        (frac | (1u64 << 52), exp_bits - 1075)
    };
    let tz = m.trailing_zeros() as i32;
    let e = e + tz;
    if e >= 0 {
        return false;
    }
    let j = (-e) as u32;
    // `5^j` for `j > 26` is above `10^18` on its own.
    if j > 26 {
        return false;
    }
    let x = (m >> tz) as u128 * 5u128.pow(j);
    if x >= POW10[18] {
        return false;
    }
    let n = significant_digits(text);
    POW10[n] <= x && x < POW10[n + 1]
}

/// The count of significant digits in ryu's text: its digits before
/// any exponent, without leading zeros and without the trailing zeros
/// the fixed layouts add (`12340000000.0`, `100.0`).
#[inline]
fn significant_digits(text: &str) -> usize {
    let bytes = text.as_bytes();
    let end = bytes.iter().position(|&b| b == b'e').unwrap_or(bytes.len());
    let mantissa = &bytes[..end];
    let Some(first) = mantissa.iter().position(|b| (b'1'..=b'9').contains(b)) else {
        return 0;
    };
    let last = mantissa
        .iter()
        .rposition(|b| (b'1'..=b'9').contains(b))
        .expect("a first nonzero digit implies a last");
    mantissa[first..=last]
        .iter()
        .filter(|b| b.is_ascii_digit())
        .count()
}

/// Whether [`write_shortest`] takes the ryu path for `f`, or falls
/// back to `format!` on a tie. Exposed so the proof can report its
/// fallback rate.
pub fn shortest_is_fast(f: f64) -> bool {
    if !f.is_finite() || f == 0.0 {
        return true;
    }
    let mut buf = ryu::Buffer::new();
    !shortest_is_tie(f, buf.format_finite(f))
}

/// Write `f` exactly as `format!("{f:.prec$}")` does.
pub fn write_fixed<W: fmt::Write>(f: f64, prec: usize, out: &mut W) -> fmt::Result {
    write_fixed_or_null(f, prec, || false, out)
}

/// [`write_fixed`], but `null` for a float JSON has no number for when
/// `json` answers true, as [`write_shortest_or_null`] is to
/// [`write_shortest`]: a precision never applies to `null`.
#[inline]
pub fn write_fixed_or_null<W: fmt::Write>(
    f: f64,
    prec: usize,
    json: impl FnOnce() -> bool,
    out: &mut W,
) -> fmt::Result {
    if !f.is_finite() {
        return write_non_finite(f, json(), out);
    }
    let Some(q) = fixed_scaled(f, prec) else {
        return write!(out, "{f:.prec$}");
    };
    let mut buf = [0u8; 48];
    let len = layout_fixed(f.is_sign_negative(), q, prec, &mut buf);
    out.write_str(std::str::from_utf8(&buf[len..]).expect("ascii"))
}

/// `round_half_even(|f| * 10^prec)` as an integer, or `None` where the
/// value does not fit the exact `u128` path and `format!` must serve.
#[inline]
fn fixed_scaled(f: f64, prec: usize) -> Option<u128> {
    if prec > MAX_FAST_PRECISION {
        return None;
    }
    let bits = f.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e) = if exp_bits == 0 {
        (frac, -1074)
    } else {
        (frac | (1u64 << 52), exp_bits - 1075)
    };
    if m == 0 {
        return Some(0);
    }
    // `m < 2^53` and `10^22 < 2^74`, so `t < 2^127`.
    let t = m as u128 * POW10[prec];
    if e >= 0 {
        // An integer-valued float: `t << e` has no fraction to round.
        if e as u32 > t.leading_zeros() {
            return None;
        }
        return Some(t << e);
    }
    let s = (-e) as u32;
    if s >= 128 {
        // `t < 2^127 <= 2^(s-1)`, so the scaled value is below one
        // half and rounds to zero; it cannot be a tie.
        return Some(0);
    }
    let q = t >> s;
    let rem = t & ((1u128 << s) - 1);
    let half = 1u128 << (s - 1);
    Some(if rem > half || (rem == half && q & 1 == 1) {
        q + 1
    } else {
        q
    })
}

/// Lay `q / 10^prec` out as sign, integer digits, and `prec`
/// fractional digits, right-aligned in `buf`; returns the start index.
#[inline]
fn layout_fixed(negative: bool, q: u128, prec: usize, buf: &mut [u8; 48]) -> usize {
    // The same digit loop in `u64` where the scaled value fits (every
    // value a tile is likely to hold) and in `u128` otherwise; a
    // `u128` division is several times a `u64` one.
    macro_rules! put_scaled {
        ($q:expr, $scale:expr) => {{
            let mut i = buf.len();
            let mut q = $q;
            let mut frac = q % $scale;
            q /= $scale;
            for _ in 0..prec {
                i -= 1;
                buf[i] = b'0' + (frac % 10) as u8;
                frac /= 10;
            }
            if prec > 0 {
                i -= 1;
                buf[i] = b'.';
            }
            loop {
                i -= 1;
                buf[i] = b'0' + (q % 10) as u8;
                q /= 10;
                if q == 0 {
                    break;
                }
            }
            i
        }};
    }
    let mut i = if q <= u64::MAX as u128 {
        put_scaled!(q as u64, POW10[prec] as u64)
    } else {
        put_scaled!(q, POW10[prec])
    };
    if negative {
        i -= 1;
        buf[i] = b'-';
    }
    i
}

/// The text of a float that is not finite: `null` as JSON
/// ([`write_json`]), and otherwise as `format!` writes it under any
/// precision, `NaN`, `inf` or `-inf`. Out of the line of a finite
/// float's writing.
#[cold]
#[inline(never)]
fn write_non_finite<W: fmt::Write>(f: f64, json: bool, out: &mut W) -> fmt::Result {
    if json {
        return write_json(f, out);
    }
    out.write_str(if f.is_nan() {
        "NaN"
    } else if f.is_sign_negative() {
        "-inf"
    } else {
        "inf"
    })
}

/// Write `f` as JSON text: `null` where [`crate::ast::float_json`]
/// answers `null` (NaN and the infinities, which JSON has no number
/// for), and otherwise the text [`write_shortest`] writes, `-0.0`
/// among it. A tile hole at a JSON value position writes a float
/// through this, under any format.
pub fn write_json<W: fmt::Write>(f: f64, out: &mut W) -> fmt::Result {
    if crate::ast::float_json(f).is_null() {
        out.write_str("null")
    } else {
        write_shortest(f, out)
    }
}

/// [`write_shortest`] into a new `String`.
pub fn shortest_string(f: f64) -> String {
    let mut s = String::with_capacity(24);
    let _ = write_shortest(f, &mut s);
    s
}

/// [`write_fixed`] into a new `String`.
pub fn fixed_string(f: f64, prec: usize) -> String {
    let mut s = String::with_capacity(24 + prec);
    let _ = write_fixed(f, prec, &mut s);
    s
}

/// Whether [`write_fixed`] takes the exact fast path for `f` at
/// `prec`, or falls back to `format!`. Exposed so the proof can report
/// its fallback rate.
pub fn fixed_is_fast(f: f64, prec: usize) -> bool {
    f.is_finite() && fixed_scaled(f, prec).is_some()
}

// ── Narrow floats: the shortest text at their own width ────────────

/// Write an `f32` as the shortest text that reads back as the same
/// `f32` (type_system.md §3.5): `0.1` for the `f32` nearest 0.1, where
/// the `f64` holding it reads `0.10000000149011612`. The layout is the
/// `f64` text's, Rust's `Debug`: a decimal with at least one
/// fractional digit (`1.0`, `-0.0`) for a magnitude in `[1e-4, 1e16)`,
/// exponent form outside it (`1e-5`, `3.4028235e38`), and `NaN`,
/// `inf`, `-inf`.
pub fn write_shortest_f32<W: fmt::Write>(f: f32, out: &mut W) -> fmt::Result {
    write!(out, "{f:?}")
}

/// Write an `f16` as the shortest text that reads back as the same
/// `f16`, in the layout [`write_shortest_f32`] describes: `0.1` for
/// the `f16` nearest 0.1, which holds 0.0999755859375.
pub fn write_shortest_f16<W: fmt::Write>(h: half::f16, out: &mut W) -> fmt::Result {
    if !h.is_finite() {
        return write_shortest(h.to_f64(), out);
    }
    write_shortest(f16_decimal(h), out)
}

/// [`write_shortest_f32`] into a new `String`.
pub fn shortest_f32_string(f: f32) -> String {
    let mut s = String::with_capacity(16);
    let _ = write_shortest_f32(f, &mut s);
    s
}

/// [`write_shortest_f16`] into a new `String`.
pub fn shortest_f16_string(h: half::f16) -> String {
    let mut s = String::with_capacity(12);
    let _ = write_shortest_f16(h, &mut s);
    s
}

/// The `f64` the shortest text of `f` names ([`write_shortest_f32`]):
/// the number a reader of that text gets, which is what a narrow float
/// is written as where the writer takes an `f64`, as a JSON number is.
/// `0.1` for the `f32` nearest 0.1; NaN and the infinities are
/// themselves.
pub fn f32_decimal(f: f32) -> f64 {
    if !f.is_finite() {
        return f64::from(f);
    }
    shortest_f32_string(f)
        .parse()
        .unwrap_or_else(|_| f64::from(f))
}

/// [`f32_decimal`] for an `f16`: the `f64` its shortest text names.
/// The shortest text is the one with the fewest significant digits,
/// at most five, that reads back as the same `f16`.
pub fn f16_decimal(h: half::f16) -> f64 {
    let wide = h.to_f64();
    if !h.is_finite() || wide == 0.0 {
        return wide;
    }
    for digits in 0..5 {
        let text = format!("{wide:.digits$e}");
        if let Ok(read) = text.parse::<f64>()
            && half::f16::from_f64(read) == h
        {
            return read;
        }
    }
    wide
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortest_matches_debug_on_named_values() {
        for f in [
            0.0,
            -0.0,
            1.0,
            100.0,
            0.1,
            1e-5,
            5e-5,
            9.99e-5,
            1e-4,
            1e15,
            1e16,
            1.5e300,
            5e-324,
            f64::MAX,
            f64::MIN,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.000012345,
        ] {
            assert_eq!(
                shortest_string(f),
                format!("{f:?}"),
                "{:#018x}",
                f.to_bits()
            );
        }
    }

    #[test]
    fn fixed_matches_format_on_named_values() {
        for f in [
            0.0,
            -0.0,
            0.5,
            1.5,
            2.5,
            0.295,
            4.35,
            2.675,
            1.005,
            1e21,
            1e29,
            1e30,
            1e300,
            5e-324,
            -1e-30,
            // 123456789.123456789, as the nearest double reads.
            123_456_789.123_456_79,
        ] {
            for prec in 0..=9 {
                assert_eq!(
                    fixed_string(f, prec),
                    format!("{f:.prec$}"),
                    "{:#018x} .{prec}",
                    f.to_bits()
                );
            }
        }
        assert!(!fixed_is_fast(1e300, 2));
        assert!(fixed_is_fast(1e21, 9));
        assert!(fixed_is_fast(5e-324, 9));
    }
}

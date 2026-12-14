// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Printf-style formatting node.
//!
//! Takes a format string and N inputs, produces a formatted String.
//! Uses `{}` placeholders (Rust-style, not C printf-style), with
//! optional format specifiers.
//!
//! Supported specifiers:
//! - `{}` — default display
//! - `{:05}` — zero-padded to width 5 (u64)
//! - `{:.2}` — 2 decimal places (f64)
//! - `{:x}` — lowercase hex (u64)
//! - `{:X}` — uppercase hex (u64)
//! - `{:b}` — binary (u64)
//! - `{:o}` — octal (u64)
//!
//! `printf` takes a `Const<&str>` format string, a `#[poly_const]`
//! cached `ParsedFormat`, and `&[Value]` variadic wires. The cached
//! `ParsedFormat` is computed once at construction (in the
//! `parse_format` setup-fn) so per-eval work is just iterating the
//! pre-parsed segments.

use crate::ast::Value;
use crate::derive_support::PolydatSetup;

/// A parsed format segment: either literal text or a placeholder.
#[derive(Debug, Clone)]
pub enum Segment {
    /// Literal text, copied as is.
    Literal(String),
    /// A placeholder, formatted from the next argument.
    Placeholder(FormatSpec),
}

#[derive(Debug, Clone)]
/// One placeholder's formatting: which argument, and how to render it.
pub struct FormatSpec {
    /// Input index (sequential, 0-based)
    index: usize,
    /// Optional width
    width: Option<usize>,
    /// Optional precision (decimal places)
    precision: Option<usize>,
    /// Fill character for width (default space, '0' for zero-pad)
    fill: char,
    /// Conversion: 'd' (decimal, default), 'x' (hex), 'X' (HEX), 'b' (binary), 'o' (octal)
    conversion: char,
}

/// Pre-parsed format string cached on the `Printf` node. The
/// `#[polydat_node]` macro invokes `parse_format` once at
/// construction; eval reads the segments directly with no
/// per-call parsing.
#[derive(Debug, Clone)]
pub struct ParsedFormat {
    segments: Vec<Segment>,
}

impl PolydatSetup for ParsedFormat {}

/// Printf-style N→1 formatting node. Variadic: accepts 0..N wire inputs.
///
/// Signature: `printf(format: str, in_0, in_1, ...) -> (str)`
///
/// Format string uses Rust-style `{}` placeholders with optional specifiers:
/// `{:05}` (zero-pad), `{:.2}` (precision), `{:x}` (hex), `{:X}` (HEX),
/// `{:b}` (binary), `{:o}` (octal). Inputs are matched positionally.
///
/// Use for constructing complex formatted strings from multiple Polydat wires:
/// `printf("user-{:05}-score-{:.1}", id, score)` → "user-00042-score-98.6"
///
/// Every type is accepted: each input is read by the type of the wire
/// that feeds it (`DeclaredValue`), and the format specifier determines
/// how it renders. A bare `{}` writes a value in its text form
/// (type_system.md §3.5), an `f32` or `f16` as the shortest text that
/// reads back as it at its own width (`0.1`); a `{:.N}` writes a float's
/// exact value to `N` places, a narrow float's included.
///
/// None propagation through string interpolation (none_semantics.md,
/// Rule 1): if any REFERENCED input is `Value::None`, the whole result
/// is `Value::None`. The body itself doesn't materialise this —
/// the Polydat kernel's Rule 1 guard (engines.rs) emits
/// `Value::None` on every output for any node whose inputs
/// include `Value::None` and which doesn't opt into
/// `accepts_none_inputs`. Printf doesn't opt in, so the kernel
/// guard fires before this body is invoked at production time.
///
/// Rationale: `Value::None` is the canonical "absent" sentinel.
/// The Polydat Kernel's `lookup` / `get_constant` already treat
/// None-valued outputs as "not present in this scope" and fall
/// through to the parent scope. String interpolation keeps that
/// discipline: an unresolved `{X}` in a source-level string literal compiles
/// to a `printf` call with the unresolved name's slot, and when
/// that slot evaluates to None the printf result should likewise
/// be None so the binding doesn't shadow upstream defaults. The
/// canonical end-to-end coverage for this lives in
/// `tests/scope_composition.rs::const_with_unbound_interpolation_*`.
#[crate::polydat_node(category = Formatting, compiled_slot = printf_compiled)]
fn printf(
    format: Const<&str>,
    #[poly_const(ParsedFormat::from_format_str, from = format)] parsed: &ParsedFormat,
    parts: &[crate::derive_support::DeclaredValue],
) -> String {
    parsed.render_with(parts.len(), |i| FmtArg::from(&parts[i]))
}

/// The compiled form of `printf`: each argument read from its slots as
/// the formatter takes it, a string by reference to the bytes its pair
/// names and a number or a `bool` from its bits, and the text rendered
/// into the step's own string entry, whose allocation every run after
/// the first reuses. When an argument is of any other type, every
/// argument is read as the macro's kit reads it
/// (`derive_support::read_poly`), by the type of its wire, and
/// formatted as the node's body formats it; so every engine writes the
/// same text.
fn printf_compiled(
    node: &Printf,
    wire_types: &[crate::ast::PortType],
    _engine: crate::Engine,
) -> crate::ast::CompiledSlotKit {
    use crate::ast::SlotShape;
    let parsed = node.parsed.clone();
    // Each argument's first slot and its wire's type.
    let mut at = 0usize;
    let parts: Vec<(usize, crate::ast::PortType)> = wire_types
        .iter()
        .map(|&ty| {
            let first = at;
            at += ty.slot_width();
            (first, ty)
        })
        .collect();
    let direct = parts.iter().all(|&(_, ty)| {
        use crate::ast::PortType;
        matches!(
            ty,
            PortType::U64 | PortType::F64 | PortType::Bool | PortType::Str
        )
    });
    crate::ast::CompiledSlotKit::new(
        vec![crate::ast::ScratchElem::Str],
        move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [crate::ast::ScratchBuf]| {
            let mut text = Utf8Sink(scratch[0].str_bytes_mut());
            text.0.clear();
            if direct {
                let arg = |i: usize| {
                    let (first, ty) = parts[i];
                    slot_arg(ty, &inputs[first..]).expect("an argument read from its slots")
                };
                parsed.render_into(parts.len(), arg, &mut text);
            } else {
                let values: Vec<crate::derive_support::DeclaredValue> = parts
                    .iter()
                    .map(|&(first, ty)| {
                        crate::derive_support::DeclaredValue::new(
                            crate::derive_support::read_poly(ty, &inputs[first..]),
                            ty,
                        )
                    })
                    .collect();
                parsed.render_into(parts.len(), |i| FmtArg::from(&values[i]), &mut text);
            }
            let (ptr, len) = scratch[0].ptr_len();
            outputs[0] = ptr;
            outputs[1] = len;
        },
    )
}

/// An argument of `printf`'s compiled form read from `slots`, its
/// wire's slots, by the wire's type `ty`: what [`FmtArg::from`] makes
/// of the value the macro's kit would decode there, for a `u64`, an
/// `f64`, a `bool` or a `str` (the types the kit reads `direct`);
/// `None` for any other type.
fn slot_arg(ty: crate::ast::PortType, slots: &[u64]) -> Option<FmtArg<'_>> {
    use crate::ast::PortType;
    Some(match ty {
        PortType::U64 => FmtArg::U64(slots[0]),
        PortType::F64 => FmtArg::F64(f64::from_bits(slots[0])),
        PortType::Bool => FmtArg::Bool(slots[0] != 0),
        // SAFETY: the pair was published by the producing step into
        // storage with a proven owner (its own scratch, an extern's
        // stored value, an interned constant), which keeps it alive and
        // unchanged until that producer runs again, after this step
        // (axioms S3, S4).
        PortType::Str => match unsafe { crate::compile::marshal::arg_ref(ty, slots) } {
            crate::ast::ValueRef::Str(s) => FmtArg::Str(s),
            _ => unreachable!("a str wire's slots are a string's pair"),
        },
        _ => return None,
    })
}

/// A string entry's bytes as a text sink: what `printf`'s compiled form
/// renders into. Only `str`s are written, so the bytes stay UTF-8.
struct Utf8Sink<'a>(&'a mut Vec<u8>);

impl std::fmt::Write for Utf8Sink<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

/// One argument to a format, as the formatter needs it: a scalar by
/// value, a string by reference, anything else as the `Value` whose
/// display form is used. The P1 node builds these from its `Value`
/// inputs so a string argument is formatted without being copied
/// first.
pub enum FmtArg<'a> {
    /// An unsigned integer.
    U64(u64),
    /// A float.
    F64(f64),
    /// An `f32` or `f16`: its exact value, which a `{:.N}` writes, and
    /// the shortest text that reads back as it at its own width, which
    /// a bare `{}` writes.
    Narrow {
        /// The `f64` holding the narrow float's number.
        exact: f64,
        /// Its shortest text at its own width.
        text: String,
    },
    /// A boolean.
    Bool(bool),
    /// A string, by reference.
    Str(&'a str),
    /// Any other value, rendered in its display form.
    Value(Value),
}

impl<'a> From<&'a Value> for FmtArg<'a> {
    fn from(v: &'a Value) -> Self {
        match v {
            Value::U64(x) => FmtArg::U64(*x),
            Value::F64(x) => FmtArg::F64(*x),
            Value::Bool(b) => FmtArg::Bool(*b),
            Value::Str(s) => FmtArg::Str(s),
            other => FmtArg::Value(other.clone()),
        }
    }
}

impl<'a> From<&'a crate::derive_support::DeclaredValue> for FmtArg<'a> {
    fn from(v: &'a crate::derive_support::DeclaredValue) -> Self {
        use crate::ast::PortType;
        use crate::library::support::float_text;
        match (v.declared_type(), v.value()) {
            (PortType::F32, Value::U64(bits)) => {
                let f = f32::from_bits(*bits as u32);
                FmtArg::Narrow {
                    exact: f64::from(f),
                    text: float_text::shortest_f32_string(f),
                }
            }
            (PortType::F16, Value::U64(bits)) => {
                let h = half::f16::from_bits(*bits as u16);
                FmtArg::Narrow {
                    exact: h.to_f64(),
                    text: float_text::shortest_f16_string(h),
                }
            }
            (_, value) => FmtArg::from(value),
        }
    }
}

impl ParsedFormat {
    /// Setup-fn for `#[poly_const(...)]`: parse a format string
    /// into a list of segments. Called once at node construction;
    /// the resulting `ParsedFormat` is cached on the struct field
    /// and borrowed by every eval call.
    pub fn from_format_str(fmt: &str) -> Self {
        Self {
            segments: parse_format(fmt),
        }
    }

    /// Render the format over `argc` arguments fetched by index.
    /// Panics, as the node always has, when a placeholder names an
    /// argument that was not supplied.
    pub fn render_with<'a>(&self, argc: usize, arg: impl Fn(usize) -> FmtArg<'a>) -> String {
        let mut result = String::new();
        self.render_into(argc, arg, &mut result);
        result
    }

    /// Render into any text sink.
    pub fn render_into<'a, W: std::fmt::Write>(
        &self,
        argc: usize,
        arg: impl Fn(usize) -> FmtArg<'a>,
        out: &mut W,
    ) {
        for seg in &self.segments {
            match seg {
                Segment::Literal(s) => {
                    let _ = out.write_str(s);
                }
                Segment::Placeholder(spec) => {
                    if spec.index >= argc {
                        panic!(
                            "printf: format references input #{} but only {argc} wire input(s) supplied",
                            spec.index,
                        );
                    }
                    let _ = write_arg(&arg(spec.index), spec, out);
                }
            }
        }
    }
}

/// Write `arg` as `spec` formats it into `out`: what [`format_arg`]
/// answers, with no string of its own where no width pads it.
fn write_arg<W: std::fmt::Write>(
    arg: &FmtArg<'_>,
    spec: &FormatSpec,
    out: &mut W,
) -> std::fmt::Result {
    if spec.width.is_some() {
        return out.write_str(&format_arg(arg, spec));
    }
    match arg {
        FmtArg::U64(v) => match spec.conversion {
            'x' => write!(out, "{v:x}"),
            'X' => write!(out, "{v:X}"),
            'b' => write!(out, "{v:b}"),
            'o' => write!(out, "{v:o}"),
            _ => write!(out, "{v}"),
        },
        FmtArg::F64(v) => write_f64(*v, spec, out),
        FmtArg::Narrow { exact, text } => match spec.precision {
            Some(_) => write_f64(*exact, spec, out),
            None => out.write_str(text),
        },
        FmtArg::Bool(v) => write!(out, "{v}"),
        FmtArg::Str(v) => out.write_str(v),
        FmtArg::Value(val) => out.write_str(&val.to_display_string()),
    }
}

/// [`format_f64`] with no width, written into `out`.
fn write_f64<W: std::fmt::Write>(v: f64, spec: &FormatSpec, out: &mut W) -> std::fmt::Result {
    match spec.precision {
        Some(prec) => write!(out, "{v:.prec$}"),
        None => write!(out, "{v:?}"),
    }
}

fn format_arg(arg: &FmtArg<'_>, spec: &FormatSpec) -> String {
    match arg {
        FmtArg::U64(v) => format_u64(*v, spec),
        FmtArg::F64(v) => format_f64(*v, spec),
        FmtArg::Narrow { exact, text } => match spec.precision {
            Some(_) => format_f64(*exact, spec),
            None => apply_width(text, spec),
        },
        FmtArg::Bool(v) => v.to_string(),
        FmtArg::Str(v) => {
            if let Some(w) = spec.width {
                format!("{:>width$}", v, width = w)
            } else {
                v.to_string()
            }
        }
        // Every other value renders in its display form,
        // `Value::to_display_string`: an `i64` as `-1`, not the Rust
        // debug form `I64(-1)`; an extension value through its
        // reflected display, so a Streamer or Partition interpolates as
        // the author would expect. `None` never reaches here: `printf`
        // does not take it, so an interpolation over it is `None`
        // (none_semantics.md Rule 1).
        FmtArg::Value(val) => val.to_display_string(),
    }
}

fn format_u64(v: u64, spec: &FormatSpec) -> String {
    let raw = match spec.conversion {
        'x' => format!("{v:x}"),
        'X' => format!("{v:X}"),
        'b' => format!("{v:b}"),
        'o' => format!("{v:o}"),
        _ => v.to_string(),
    };
    apply_width(&raw, spec)
}

fn format_f64(v: f64, spec: &FormatSpec) -> String {
    let raw = if let Some(prec) = spec.precision {
        format!("{v:.prec$}")
    } else {
        // Bare `{}` for f64 uses Debug formatting so whole-number
        // floats render as `1.0` instead of `1`, matching
        // `Value::F64::to_display_string`. Authors who want
        // integer-style output for whole floats specify a
        // precision (`{:.0}`) or convert via `format_u64`.
        format!("{v:?}")
    };
    apply_width(&raw, spec)
}

fn apply_width(s: &str, spec: &FormatSpec) -> String {
    if let Some(w) = spec.width {
        if s.len() < w {
            let pad = w - s.len();
            let fill = spec.fill;
            format!("{}{s}", std::iter::repeat_n(fill, pad).collect::<String>())
        } else {
            s.to_string()
        }
    } else {
        s.to_string()
    }
}

fn parse_format(fmt: &str) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut literal = String::new();
    let chars: Vec<char> = fmt.chars().collect();
    let mut i = 0;
    let mut placeholder_idx = 0;

    while i < chars.len() {
        if chars[i] == '{' && i + 1 < chars.len() && chars[i + 1] == '{' {
            literal.push('{');
            i += 2;
        } else if chars[i] == '{' {
            if !literal.is_empty() {
                segments.push(Segment::Literal(std::mem::take(&mut literal)));
            }
            // Find closing }
            let start = i + 1;
            while i < chars.len() && chars[i] != '}' {
                i += 1;
            }
            let spec_str: String = chars[start..i].iter().collect();
            let spec = parse_spec(&spec_str, placeholder_idx);
            segments.push(Segment::Placeholder(spec));
            placeholder_idx += 1;
            i += 1; // skip }
        } else if chars[i] == '}' && i + 1 < chars.len() && chars[i + 1] == '}' {
            literal.push('}');
            i += 2;
        } else {
            literal.push(chars[i]);
            i += 1;
        }
    }

    if !literal.is_empty() {
        segments.push(Segment::Literal(literal));
    }

    segments
}

fn parse_spec(spec: &str, index: usize) -> FormatSpec {
    let mut result = FormatSpec {
        index,
        width: None,
        precision: None,
        fill: ' ',
        conversion: 'd',
    };

    if spec.is_empty() {
        return result;
    }

    // Strip leading ':'
    let spec = spec.strip_prefix(':').unwrap_or(spec);
    if spec.is_empty() {
        return result;
    }

    let chars: Vec<char> = spec.chars().collect();
    let mut pos = 0;

    // Check for zero-fill
    if pos < chars.len()
        && chars[pos] == '0'
        && pos + 1 < chars.len()
        && chars[pos + 1].is_ascii_digit()
    {
        result.fill = '0';
        pos += 1;
    }

    // Width
    let width_start = pos;
    while pos < chars.len() && chars[pos].is_ascii_digit() {
        pos += 1;
    }
    if pos > width_start {
        let w: String = chars[width_start..pos].iter().collect();
        result.width = Some(w.parse().unwrap());
    }

    // Precision
    if pos < chars.len() && chars[pos] == '.' {
        pos += 1;
        let prec_start = pos;
        while pos < chars.len() && chars[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos > prec_start {
            let p: String = chars[prec_start..pos].iter().collect();
            result.precision = Some(p.parse().unwrap());
        }
    }

    // Conversion
    if pos < chars.len() {
        result.conversion = chars[pos];
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::PolydatNode;

    /// A value with no formatting of its own interpolates in its
    /// display form, never the Rust debug form (`I64(-1)`).
    #[test]
    fn printf_writes_other_values_in_their_display_form() {
        let node = Printf::new(
            "{} {} {} {}".to_string(),
            vec![crate::ast::PortType::Dyn; 4],
            4,
        );
        let mut out = [Value::None];
        node.eval(
            &[
                Value::I64(-1),
                Value::I128(crate::ast::Bits128::from_i128(-2)),
                Value::Json(std::sync::Arc::new(serde_json::json!({"a": 1}))),
                Value::VecI64(crate::ast::SliceArc::from_vec(vec![3, 4])),
            ],
            &mut out,
        );
        assert_eq!(out[0].as_str(), r#"-1 -2 {"a":1} [3,4]"#);
    }

    #[test]
    fn printf_simple() {
        let node = Printf::new(
            "hello {}".to_string(),
            vec![crate::ast::PortType::Dyn; 1],
            1,
        );
        let mut out = [Value::None];
        node.eval(&[Value::U64(42)], &mut out);
        assert_eq!(out[0].as_str(), "hello 42");
    }

    #[test]
    fn printf_multiple() {
        let node = Printf::new(
            "{} + {} = {}".to_string(),
            vec![crate::ast::PortType::Dyn; 3],
            3,
        );
        let mut out = [Value::None];
        node.eval(&[Value::U64(1), Value::U64(2), Value::U64(3)], &mut out);
        assert_eq!(out[0].as_str(), "1 + 2 = 3");
    }

    #[test]
    fn printf_zero_pad() {
        let node = Printf::new("{:05}".to_string(), vec![crate::ast::PortType::Dyn; 1], 1);
        let mut out = [Value::None];
        node.eval(&[Value::U64(42)], &mut out);
        assert_eq!(out[0].as_str(), "00042");
    }

    #[test]
    fn printf_hex() {
        let node = Printf::new("{:x}".to_string(), vec![crate::ast::PortType::Dyn; 1], 1);
        let mut out = [Value::None];
        node.eval(&[Value::U64(255)], &mut out);
        assert_eq!(out[0].as_str(), "ff");
    }

    #[test]
    fn printf_hex_upper() {
        let node = Printf::new("{:X}".to_string(), vec![crate::ast::PortType::Dyn; 1], 1);
        let mut out = [Value::None];
        node.eval(&[Value::U64(255)], &mut out);
        assert_eq!(out[0].as_str(), "FF");
    }

    #[test]
    fn printf_precision() {
        let node = Printf::new("{:.2}".to_string(), vec![crate::ast::PortType::Dyn; 1], 1);
        let mut out = [Value::None];
        node.eval(&[Value::F64(3.14159)], &mut out);
        assert_eq!(out[0].as_str(), "3.14");
    }

    #[test]
    fn printf_mixed() {
        let node = Printf::new(
            "id={:05} val={:.1}".to_string(),
            vec![crate::ast::PortType::Dyn; 2],
            2,
        );
        let mut out = [Value::None];
        node.eval(&[Value::U64(7), Value::F64(98.6)], &mut out);
        assert_eq!(out[0].as_str(), "id=00007 val=98.6");
    }

    #[test]
    fn printf_literal_braces() {
        let node = Printf::new(
            "{{escaped}} {}".to_string(),
            vec![crate::ast::PortType::Dyn; 1],
            1,
        );
        let mut out = [Value::None];
        node.eval(&[Value::U64(1)], &mut out);
        assert_eq!(out[0].as_str(), "{escaped} 1");
    }

    #[test]
    fn printf_no_placeholders() {
        let node = Printf::new(
            "just text".to_string(),
            vec![crate::ast::PortType::Dyn; 0],
            0,
        );
        let mut out = [Value::None];
        node.eval(&[], &mut out);
        assert_eq!(out[0].as_str(), "just text");
    }

    #[test]
    fn printf_string_input() {
        let node = Printf::new(
            "hello {}".to_string(),
            vec![crate::ast::PortType::Dyn; 1],
            1,
        );
        let mut out = [Value::None];
        node.eval(&[Value::Str("world".into())], &mut out);
        assert_eq!(out[0].as_str(), "hello world");
    }

    // ────────────────────────────────────────────────────────
    // None propagation (none_semantics.md, Rule 1)
    //
    // String interpolation evaluates to Value::None when any
    // referenced input is Value::None. The canonical
    // None-propagation surface is the Polydat kernel's
    // Rule 1 guard (engines.rs): any
    // node whose inputs include Value::None and which doesn't
    // override `accepts_none_inputs` emits None on every output
    // BEFORE the body is invoked. The body therefore never
    // observes a None-tainted `parts` slice at production time.
    //
    // End-to-end coverage of the kernel-level None-propagation
    // through printf lives in `tests/scope_composition.rs`
    // (`const_with_unbound_interpolation_falls_through_to_outer`).
    // There are no direct-eval unit tests for a body-side check:
    // the body never sees a None input.
    // ────────────────────────────────────────────────────────

    #[test]
    fn printf_all_present_unchanged() {
        // Sanity: a multi-arg format with no None inputs. This
        // is the regression guard for the overwhelming common
        // case the body actually handles.
        let node = Printf::new(
            "a={} b={}".to_string(),
            vec![crate::ast::PortType::Dyn; 2],
            2,
        );
        let mut out = [Value::None];
        node.eval(&[Value::U64(1), Value::U64(2)], &mut out);
        assert_eq!(out[0].as_str(), "a=1 b=2");
    }

    #[test]
    fn printf_no_placeholders_still_renders() {
        // Edge: a format with no placeholders. The result is
        // the literal string.
        let node = Printf::new(
            "static text".to_string(),
            vec![crate::ast::PortType::Dyn; 0],
            0,
        );
        let mut out = [Value::None];
        node.eval(&[], &mut out);
        assert_eq!(out[0].as_str(), "static text");
    }
}

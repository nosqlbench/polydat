// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Row emission as a graph node.
//!
//! The `polydat` binary's `--emit` option is a source transform: it
//! appends one binding,
//! `volatile __emit := emit_row(format, names, a, b, ...)`, to the
//! program. The node sees every wire it names through ordinary
//! wiring, so emission is part of the kernel rather than a decorator
//! around it. The node follows the currency rule every side channel
//! does and emits when it runs; the binary's binding is `volatile` so
//! that it runs at every pull, which is what makes a run emit one row
//! per cycle when no value the row names changed. In a program with top-level `for` traversals the binding
//! is appended inside each traversal body and observes that body's
//! scope.
//!
//! Rows accumulate in a thread-local buffer so concurrent fibers never
//! contend. The harness drains each fiber's buffer with [`take_rows`]
//! at chunk boundaries and decides on ordering.

use std::cell::RefCell;

use polydat::ast::Value;
use polydat::derive_support::DeclaredValue;

thread_local! {
    static ROWS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Formats supported by `emit_row`. Parsed from the node's `format`
/// constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitFormat {
    /// `name=value` pairs separated by single spaces.
    Map,
    /// Comma-separated values; strings are quoted when they contain a
    /// comma, quote, or newline.
    Csv,
    /// One JSON object per row.
    Jsonl,
    /// The values' text as it is, one per line. This is how a tile is
    /// emitted: `--emit tile:<name>` selects the tile and this format.
    Text,
}

impl EmitFormat {
    /// The format named by `s`, case-insensitively, if any.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "map" => Some(Self::Map),
            "csv" => Some(Self::Csv),
            "json" | "jsonl" => Some(Self::Jsonl),
            "text" => Some(Self::Text),
            _ => None,
        }
    }
}

/// The header line for a format, if the format has one.
pub fn header(format: EmitFormat, names: &[&str]) -> Option<String> {
    match format {
        EmitFormat::Csv => Some(names.join(",")),
        EmitFormat::Map | EmitFormat::Jsonl | EmitFormat::Text => None,
    }
}

/// Render one row of values known by their variant without touching
/// the buffer: [`render_declared_row`] with every value declared `dyn`.
pub fn render_row(format: EmitFormat, names: &[&str], values: &[Value]) -> String {
    let declared: Vec<DeclaredValue> = values
        .iter()
        .map(|v| DeclaredValue::new(v.clone(), polydat::ast::PortType::Dyn))
        .collect();
    render_declared_row(format, names, &declared)
}

/// Render one row without touching the buffer, each value read by the
/// type its wire declares.
///
/// A `jsonl` row is a JSON object of each value's JSON projection
/// (`Value::to_json_value_as`), where a float JSON has no number for (NaN,
/// `inf`, `-inf`) is `null`, alone or in a list (`ast::float_json`). A
/// `map`, `csv` or `text` row writes each value's text
/// (`Value::to_display_string_as`), where such a float is `NaN`, `inf`
/// or `-inf`. An `f32` or `f16` is written in both as the shortest text
/// that reads back as it at its own width: the `f32` nearest 0.1 is
/// `0.1`.
///
/// A value that is not there (`None`) is written as each format writes
/// absence, so the row is written and never told apart from a present
/// value by guessing: `jsonl` writes `null`; `csv` an empty field, where
/// an empty string is the quoted `""`; `map` leaves the `name=` pair
/// out; and `text` writes an empty line.
pub fn render_declared_row(format: EmitFormat, names: &[&str], values: &[DeclaredValue]) -> String {
    let absent = |v: &DeclaredValue| matches!(v.value(), Value::None);
    match format {
        EmitFormat::Text => values
            .iter()
            .map(|v| v.to_display_string())
            .collect::<Vec<_>>()
            .join("\n"),
        EmitFormat::Map => names
            .iter()
            .zip(values)
            .filter(|(_, v)| !absent(v))
            .map(|(n, v)| format!("{n}={}", v.to_display_string()))
            .collect::<Vec<_>>()
            .join(" "),
        EmitFormat::Csv => values
            .iter()
            .map(|v| {
                if absent(v) {
                    String::new()
                } else {
                    csv_cell(&v.to_display_string())
                }
            })
            .collect::<Vec<_>>()
            .join(","),
        EmitFormat::Jsonl => {
            let mut map = serde_json::Map::with_capacity(names.len());
            for (n, v) in names.iter().zip(values) {
                map.insert((*n).to_string(), v.to_json_value());
            }
            serde_json::Value::Object(map).to_string()
        }
    }
}

/// A present value's CSV field: quoted when it holds a comma, a quote
/// or a newline, and when it is empty, so the empty string is `""` and
/// an empty field is a value that is not there.
fn csv_cell(s: &str) -> String {
    if s.is_empty() || s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Drain the calling thread's emitted rows.
pub fn take_rows() -> Vec<String> {
    ROWS.with(|r| std::mem::take(&mut *r.borrow_mut()))
}

/// Append one formatted row to the calling thread's buffer and return
/// the number of values emitted. `format` is `map`, `csv`, `jsonl`
/// (or `json`), or `text`, and any other is refused when the program
/// is built rather than read as `map`;
/// `names` is the comma-separated list of wire names in the same order
/// as the variadic values.
///
/// The node accepts `None` (none_semantics.md, "Side channels"): a
/// value that is not there is written as the format writes absence
/// ([`render_row`]), so a cycle whose row holds one still emits its row.
#[polydat::polydat_node(
    category = Diagnostic,
    purity = SideChannel(Other),
    variadic_min = 0,
    accepts_none,
    validate = emit_row_validate
)]
fn emit_row(format: Const<&str>, names: Const<&str>, values: &[DeclaredValue]) -> u64 {
    let fmt = EmitFormat::parse(&format)
        .unwrap_or_else(|| panic!("emit_row: no format is named {:?}", *format));
    let names: Vec<&str> = names
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let row = render_declared_row(fmt, &names, values);
    ROWS.with(|r| r.borrow_mut().push(row));
    values.len() as u64
}

/// `emit_row`'s check of its `format` constant: one of the formats
/// [`EmitFormat::parse`] names.
fn emit_row_validate(
    _name: &str,
    consts: &[polydat::dsl::factory::ConstArg],
) -> Result<(), String> {
    let format: String = polydat::dsl::factory::const_or(consts, 0, "format", String::new())?;
    match EmitFormat::parse(&format) {
        Some(_) => Ok(()),
        None => Err(format!(
            "format must be one of map, csv, jsonl, json or text, got {format:?}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polydat::ast::PolydatNode;

    #[test]
    fn csv_quotes_only_when_needed() {
        let vals = [
            Value::U64(1),
            Value::Str("a,b".into()),
            Value::Str("plain".into()),
        ];
        let row = render_row(EmitFormat::Csv, &["x", "y", "z"], &vals);
        assert_eq!(row, "1,\"a,b\",plain");
    }

    #[test]
    fn map_and_jsonl_shapes() {
        let vals = [Value::U64(7), Value::F64(1.5)];
        assert_eq!(render_row(EmitFormat::Map, &["a", "b"], &vals), "a=7 b=1.5");
        assert_eq!(
            render_row(EmitFormat::Jsonl, &["a", "b"], &vals),
            r#"{"a":7,"b":1.5}"#
        );
    }

    /// A `jsonl` row writes a float JSON has no number for as `null`,
    /// alone and in a list, and `-0.0` as its number; the text formats
    /// write the float's text.
    #[test]
    fn a_jsonl_row_writes_a_non_finite_float_as_null() {
        let list = Value::VecF32(polydat::ast::SliceArc::from_vec(vec![f32::NAN, -0.0, 2.5]));
        let vals = [
            Value::F64(f64::NAN),
            Value::F64(f64::INFINITY),
            Value::F64(f64::NEG_INFINITY),
            Value::F64(-0.0),
            list,
        ];
        let names = ["n", "p", "m", "z", "v"];
        let row = render_row(EmitFormat::Jsonl, &names, &vals);
        assert_eq!(
            row,
            r#"{"n":null,"p":null,"m":null,"z":-0.0,"v":[null,-0.0,2.5]}"#
        );
        serde_json::from_str::<serde_json::Value>(&row).expect("a JSONL row is JSON");
        assert_eq!(
            render_row(EmitFormat::Csv, &names[..4], &vals[..4]),
            "NaN,inf,-inf,-0.0"
        );
    }

    /// A value that is not there is written as each format writes
    /// absence, and the row is written: `null` in `jsonl`, an empty
    /// field in `csv` (the empty string being `""`), the pair left out
    /// in `map`, and an empty line in `text`.
    #[test]
    fn a_none_value_is_written_as_absence_and_the_row_is_kept() {
        let vals = [Value::U64(1), Value::None, Value::Str("".into())];
        let names = ["a", "b", "c"];
        assert_eq!(
            render_row(EmitFormat::Jsonl, &names, &vals),
            r#"{"a":1,"b":null,"c":""}"#
        );
        assert_eq!(render_row(EmitFormat::Csv, &names, &vals), r#"1,,"""#);
        assert_eq!(render_row(EmitFormat::Map, &names, &vals), "a=1 c=");
        assert_eq!(render_row(EmitFormat::Text, &names[1..2], &vals[1..2]), "");
        let node = EmitRow::new(
            "jsonl".to_string(),
            "x".to_string(),
            vec![polydat::ast::PortType::Dyn],
            1,
        );
        assert!(node.accepts_none_inputs());
        let mut out = [Value::None];
        node.eval(&[Value::None], &mut out);
        assert_eq!(take_rows(), vec![r#"{"x":null}"#.to_string()]);
    }

    #[test]
    fn rows_accumulate_per_thread_and_drain() {
        let node = EmitRow::new(
            "csv".to_string(),
            "a".to_string(),
            vec![polydat::ast::PortType::Dyn],
            1,
        );
        let mut out = [Value::None];
        node.eval(&[Value::U64(3)], &mut out);
        node.eval(&[Value::U64(4)], &mut out);
        assert_eq!(out[0].as_u64(), 1);
        assert_eq!(take_rows(), vec!["3".to_string(), "4".to_string()]);
        assert!(take_rows().is_empty());
    }
}

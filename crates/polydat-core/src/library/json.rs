// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! JSON construction, serialization, and manipulation nodes.
//!
//! JSON is a first-class `Value` type in the GK. Nodes can produce
//! and consume `Value::Json(std::sync::Arc::new(serde_json::Value))` directly, avoiding
//! serialization/deserialization round-trips when passing structured
//! data between nodes or to adapters that consume JSON natively.
//!
//! Objects are built compositionally: `json_with(key, value)`
//! produces a single-pair partial Json, and the variadic
//! `json_object(parts...)` merges them. Workload syntax:
//!
//! ```text
//! record := json_object(
//!     json_with("name", name_wire),
//!     json_with("age", age_wire),
//! )
//! ```

use crate::ast::{Value, ValueRef};
use half::f16;

// =================================================================
// Construction: build JSON values from inputs
// =================================================================

/// Build a single-pair partial JSON object: `{ key: value }`.
///
/// Signature: `(value: any) -> (json)` with const `key: &str`.
///
/// The compositional building block for `json_object`. Each
/// `json_with` produces a one-entry Json Object that the variadic
/// `json_object` merger flattens. The value is converted via
/// `value_to_json`, so any `Value` variant works as the input:
///   - U64 / F64 → JSON number
///   - Bool → JSON bool
///   - Str → JSON string
///   - Json → nested as-is
#[crate::polydat_node(category = Json)]
fn json_with(
    key: crate::derive_support::Const<&str>,
    value: Value,
) -> std::sync::Arc<serde_json::Value> {
    let mut m = serde_json::Map::new();
    m.insert(key.0.to_string(), value_to_json(&value));
    std::sync::Arc::new(serde_json::Value::Object(m))
}

/// Merge N partial Json Objects into a single Json Object.
///
/// Signature: `(parts_0: json, parts_1: json, ...) -> (json)`
///
/// Variadic merger over Json inputs. Each input is expected to be a
/// Json Object (typically produced by `json_with`); non-Object
/// variants are silently skipped — keeping the operator
/// composable with conditional `if(...)` branches that may yield
/// `null`. Later parts shadow earlier on key collision.
#[crate::polydat_node(category = Json, variadic_min = 0)]
fn json_object(parts: &[Value]) -> std::sync::Arc<serde_json::Value> {
    std::sync::Arc::new(json_object_of(parts))
}

/// The merge `json_object` performs, over borrowed views
/// (compiled_handles.md §6): the body the node calls on its `Value` inputs.
pub(crate) fn json_object_of_refs<'a>(
    parts: impl IntoIterator<Item = ValueRef<'a>>,
) -> serde_json::Value {
    let mut merged = serde_json::Map::new();
    for v in parts {
        if let ValueRef::Json(serde_json::Value::Object(map)) = v {
            for (k, val) in map {
                merged.insert(k.clone(), val.clone());
            }
        }
    }
    serde_json::Value::Object(merged)
}

/// The merge `json_object` performs, over owned values.
pub(crate) fn json_object_of(parts: &[Value]) -> serde_json::Value {
    json_object_of_refs(parts.iter().map(ValueRef::from))
}

/// The array `json_array` builds, over borrowed views.
pub(crate) fn json_array_of_refs<'a>(
    elems: impl IntoIterator<Item = ValueRef<'a>>,
) -> serde_json::Value {
    serde_json::Value::Array(elems.into_iter().map(|v| json_of_ref(v)).collect())
}

/// The array `json_array` builds, over owned values.
pub(crate) fn json_array_of(elems: &[Value]) -> serde_json::Value {
    json_array_of_refs(elems.iter().map(ValueRef::from))
}

/// Build a JSON array from N inputs.
///
/// Signature: `(elem_0: any, elem_1: any, ...) -> (json)`
///
/// Each element is converted through `value_to_json`, which
/// dispatches on the `Value` variant.
#[crate::polydat_node(category = Json, variadic_min = 0)]
fn json_array(elems: &[Value]) -> std::sync::Arc<serde_json::Value> {
    std::sync::Arc::new(json_array_of(elems))
}

/// Wrap a single value as a JSON value.
///
/// Signature: `(input: any) -> (json)`
///
/// Useful for promoting a scalar to JSON for further composition.
/// Each variant is coerced through `value_to_json`.
#[crate::polydat_node(category = Json)]
fn to_json(input: Value) -> std::sync::Arc<serde_json::Value> {
    std::sync::Arc::new(value_to_json(&input))
}

/// Merge two JSON objects into one (shallow merge, right wins).
///
/// Signature: `(left: json, right: json) -> (json)`
#[crate::polydat_node(category = Json)]
fn json_merge(
    left: &serde_json::Value,
    right: &serde_json::Value,
) -> std::sync::Arc<serde_json::Value> {
    let mut result = left.clone();
    if let (serde_json::Value::Object(base), serde_json::Value::Object(overlay)) =
        (&mut result, right)
    {
        for (k, v) in overlay {
            base.insert(k.clone(), v.clone());
        }
    }
    std::sync::Arc::new(result)
}

// =================================================================
// Serialization: JSON ↔ String
// =================================================================

/// A JSON value as text: a JSON string is its own text, and any other
/// value (an object, an array, a number, a boolean, `null`) is its
/// compact serialization.
///
/// Signature: `json_to_str(input: json) -> (str)`
///
/// Workload-callable AND the auto-adapter the assembly phase inserts
/// on Json → Str boundaries; `compile::assembly` constructs the
/// `JsonToStr` struct for the auto-adapter slot, and
/// [`crate::convert::to_port`] reaches it through the boundary
/// catalog. So `"abc"` held as JSON converts to `abc`, the same text a
/// tile writes for it in a text position (polytile.md §4.3,
/// type_system.md §3).
#[crate::polydat_node(category = Conversions)]
fn json_to_str(input: &serde_json::Value) -> String {
    match input {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Serialize a JSON value to a pretty-printed string.
#[crate::polydat_node(category = Json)]
fn json_to_str_pretty(input: &serde_json::Value) -> String {
    serde_json::to_string_pretty(input).expect("a JSON value always serializes")
}

/// Parse a JSON string into a JSON value, or `None` for text that is
/// not JSON: it denotes no value, and JSON's `null` is a value a
/// document can hold (none_semantics.md, "Nodes that answer None").
#[crate::polydat_node(category = Json)]
fn str_to_json(input: &str) -> Option<std::sync::Arc<serde_json::Value>> {
    serde_json::from_str(input).ok().map(std::sync::Arc::new)
}

/// Escape a string for safe embedding in a JSON string value.
///
/// Signature: `(input: str) -> (str)`
///
/// Escape a string for embedding inside JSON. Escapes `"`,
/// `\`, control characters, etc. Does NOT add surrounding
/// quotes — the result is the interior of a JSON string.
#[crate::polydat_node(category = Json)]
fn escape_json(input: String) -> String {
    // serde_json::to_string adds quotes; strip them for interior-only.
    let json_str = serde_json::to_string(&input).expect("a string always serializes");
    json_str[1..json_str.len() - 1].to_string()
}

// =================================================================
// Field access
// =================================================================

/// Extract a field from a JSON object by key.
///
/// Extract a single field by key from a JSON object input. Returns
/// the field's value, which is `null` for a field that holds `null`,
/// and `None` for a field the object does not have, or an input that
/// is not an object (none_semantics.md, "Nodes that answer None").
#[crate::polydat_node(category = Json)]
fn json_field(
    input: &serde_json::Value,
    key: crate::derive_support::Const<&str>,
) -> Option<std::sync::Arc<serde_json::Value>> {
    input.get(*key).cloned().map(std::sync::Arc::new)
}

// =================================================================
// Helpers
// =================================================================

pub(crate) fn value_to_json(v: &Value) -> serde_json::Value {
    json_of_ref(ValueRef::from(v))
}

/// The JSON coercion over a borrowed view (compiled_handles.md §6), so a caller
/// need not own a `Value`: the canonical typed-to-JSON projection
/// (`Value::to_json_value`), bytes as their lowercase hex string as
/// everywhere else (type_system.md §3.5).
pub(crate) fn json_of_ref(v: ValueRef<'_>) -> serde_json::Value {
    v.to_json_value()
}

/// Flatten a JSON tree into a single newline-separated text by
/// concatenating every leaf value's textual form.
///
/// Walks the tree depth-first; for each leaf:
///   - Strings emit their text verbatim (newlines inside the
///     string survive — important when the JSON carries
///     multi-line content like CQL `create_statement`).
///   - Numbers / booleans emit their natural string form.
///   - Nulls are skipped.
/// Successive leaves are joined with `\n`.
///
/// Use case: probe-phase regex matches over a multi-row body.
/// `regex_match(json_text(body), "(?im)^TABLE …")` lets the
/// regex see the actual newlines inside `create_statement`-shape
/// columns; the previous `regex_match(exactly_one_value(body), …)`
/// shape silently degrades when the body isn't unary AND when
/// the upstream wire is forced through a `JsonToStr` adapter
/// that escapes newlines as `\n` literals.
///
/// The input is a PolyWire so non-Json values fall through their
/// display form (a Str input is already textual; numeric/bool
/// scalars render naturally), useful when the upstream wire is
/// heterogeneous (e.g. a body extern that sometimes carries a
/// string, sometimes a JSON value).
///
/// A `None` input is `None` (none_semantics.md Rule 1): the text of a
/// value that is not there is no text, not the empty string, so
/// `str_eq(json_text(body), "")` is `None` for a body that never
/// arrived and `1` only for one that holds nothing.
#[crate::polydat_node(category = Json, propagates_none)]
fn json_text(input: Value) -> String {
    json_text_of(&input)
}

/// The text `json_text` produces, as an owned `String`.
pub(crate) fn json_text_of(input: &Value) -> String {
    let mut buf = String::new();
    json_text_into(input, &mut buf);
    buf
}

/// The text `json_text` produces, written into any text sink.
pub(crate) fn json_text_into<W: std::fmt::Write>(input: &Value, out: &mut W) {
    json_text_ref_into(ValueRef::from(input), out);
}

/// `json_text` over a borrowed view, into any sink. The node never
/// reaches here with `None`, which the kernel propagates for it.
pub(crate) fn json_text_ref_into<W: std::fmt::Write>(input: ValueRef<'_>, out: &mut W) {
    match input {
        ValueRef::Json(j) => {
            let mut first = true;
            walk_json_leaves(j, out, &mut first);
        }
        other => {
            let _ = out.write_str(&other.display());
        }
    }
}

fn walk_json_leaves<W: std::fmt::Write>(j: &serde_json::Value, out: &mut W, first: &mut bool) {
    use serde_json::Value as J;
    let mut leaf = |out: &mut W, text: &str| {
        if !*first {
            let _ = out.write_char('\n');
        }
        *first = false;
        let _ = out.write_str(text);
    };
    match j {
        J::String(s) => leaf(out, s),
        J::Number(n) => leaf(out, &n.to_string()),
        J::Bool(b) => leaf(out, if *b { "true" } else { "false" }),
        J::Null => {}
        J::Array(arr) => {
            for item in arr {
                walk_json_leaves(item, out, first);
            }
        }
        J::Object(obj) => {
            for value in obj.values() {
                walk_json_leaves(value, out, first);
            }
        }
    }
}

// The `body_column_<t>` family: one column of a JSON result body as a
// typed wire. `<t>` is every vector carrier, so a column of any of
// them reaches the list nodes (`vec_len_<t>`, `vec_set_eq_<t>`, ...)
// of its carrier, and `str`, whose column is a `vec_str`, the list of
// strings the `vec_*_str` nodes read. A bool column has no carrier and
// no node; `json_field` reads one row's value.
//
// This is the canonical capture path for tabular result data into
// typed wires. Adapter result bodies that already serialize to
// `[{ "key": 1, ... }, { "key": 2, ... }, ...]`-shaped JSON expose
// per-column wires for downstream readers (the recall evaluator,
// custom metrics, etc.) without string round-trips through the metric
// reader.
//
// Extraction rules, the same for every column type (`extract_column`):
// - Body shape `[{...}, {...}, ...]`: walks each row, looks up the
//   column by name, and reads it as the column's type.
// - Body shape `{ "rows": [...] }`: walks `rows`; same per-row
//   extraction as above. Matches common envelope formats (Jolokia,
//   HTTP wrappers).
// - Body shape `{ "key": value, ... }` (single row at top level):
//   produces a single-element column.
// - An empty array, or an envelope whose `rows` is empty, is a body
//   with no rows, and its column is the empty one.
//
// Missing data is `None`, never a shorter list or an empty one
// (none_semantics.md, "Nodes that answer None"):
// - A `None` body, one that never arrived, is `None` (Rule 1).
// - A body that is not JSON, or JSON of another shape (a number, a
//   string, an array that holds something other than rows), is `None`:
//   it has no column to read.
// - A row whose column is absent, `null`, or not a value of the
//   column's type makes the whole result `None`. A list silently short
//   one entry is a wrong count everywhere downstream, which is why
//   `str_to_vec_i32` refuses to drop one too; so
//   `vec_set_eq_i32(body_column_i32(body, "id"), expected)` is `None`
//   for a response that never arrived or lacks the column, never `1`.

/// The `body_column_<t>` node of each vector carrier `$t`, whose
/// values `$read` reads from one JSON value. The family is defined
/// here once; the invocation below names the carriers.
macro_rules! body_column_nodes {
    ($($t:ident: $read:ident, $what:literal);+ $(;)?) => { paste::paste! { $(
        #[doc = "`body_column_" $t "(body, \"name\")` — the named column of every row of a JSON result body, each value read as " $what ", as a `vec_" $t "` wire."]
        ///
        /// The column is `None` when the body is `None`, is not JSON,
        /// or is of no row shape, and when any row's value is absent,
        /// `null`, or not a value of the column's type; a body with no
        /// rows has the empty column. `column` is a const string with
        /// no default.
        #[crate::polydat_node(category = Json, propagates_none)]
        fn [<body_column_ $t>](
            body: Value,
            column: crate::derive_support::Const<&str>,
        ) -> Option<Vec<$t>> {
            match &body {
                Value::Json(j) => extract_column(j, column.0, $read::<$t>),
                _ => None,
            }
        }
    )+ } };
}

body_column_nodes! {
    i8: json_value_as_int, "an integer in the i8 range (a number, or a string that parses as one)";
    i16: json_value_as_int, "an integer in the i16 range (a number, or a string that parses as one)";
    i32: json_value_as_int, "an integer in the i32 range (a number, or a string that parses as one)";
    i64: json_value_as_int, "an integer in the i64 range (a number, or a string that parses as one)";
    f16: json_value_as_float, "the f16 nearest a finite number (a number, or a string that parses as one) within the f16 range";
    f32: json_value_as_float, "the f32 nearest a finite number (a number, or a string that parses as one) within the f32 range";
    f64: json_value_as_float, "a finite number (a number, or a string that parses as one)";
}

/// `body_column_str(body, "name")` — the named column of every row of a
/// JSON result body, each value a string, as a `vec_str` wire.
///
/// A text column — names, labels, UUIDs as an adapter writes them —
/// as one list, which the `vec_*_str` list nodes read as the numeric
/// columns' lists are read by theirs. The body shapes and the `None`
/// rules are `body_column_i32`'s: the column is `None` when the body is
/// `None`, is not JSON, or is of no row shape, and when any row's value
/// is absent, `null`, or not a string. A number is not read as its
/// text; a body with no rows has the empty list.
#[crate::polydat_node(category = Json, propagates_none)]
fn body_column_str(
    body: Value,
    column: crate::derive_support::Const<&str>,
) -> Option<Vec<std::sync::Arc<str>>> {
    let Value::Json(j) = &body else {
        return None;
    };
    extract_column(j, column.0, |v| v.as_str().map(std::sync::Arc::from))
}

/// Walk a JSON value extracting `column` from every row, each value
/// read by `read`. Handles top-level array, `{ rows: [...] }`
/// envelope, and bare object forms — the same shapes adapter
/// `ResultBody::to_json()` produces across CQL / HTTP / stdout
/// drivers. `None` when any row lacks the column or holds a value
/// `read` does not read, and when the value is of no row shape.
fn extract_column<T>(
    json: &serde_json::Value,
    column: &str,
    read: impl Fn(&serde_json::Value) -> Option<T>,
) -> Option<Vec<T>> {
    let rows_of = |rows: &[serde_json::Value]| -> Option<Vec<T>> {
        rows.iter().map(|row| read(row.get(column)?)).collect()
    };
    match json {
        serde_json::Value::Array(rows) => rows_of(rows),
        serde_json::Value::Object(obj) => {
            // Two shapes can land here: an envelope object with a
            // `rows` array (preferred), or a single row object
            // whose column we extract as a one-element vector.
            // Try envelope first to match the common
            // `{rows: [...]}` shape adapters use.
            if let Some(serde_json::Value::Array(rows)) = obj.get("rows") {
                return rows_of(rows);
            }
            obj.get(column).and_then(read).map(|n| vec![n])
        }
        _ => None,
    }
}

/// Read a JSON value as an integer of type `T`: an integer number in
/// `T`'s range, or a string that parses as one. `None` for anything
/// else: a number outside the range or with a fraction, `null`, a
/// boolean, an object or an array. A value that is not the column's
/// integer is not read as the nearest one.
fn json_value_as_int<T: TryFrom<i64> + std::str::FromStr>(v: &serde_json::Value) -> Option<T> {
    match v {
        serde_json::Value::Number(n) => n.as_i64().and_then(|i| T::try_from(i).ok()),
        serde_json::Value::String(s) => s.trim().parse::<T>().ok(),
        _ => None,
    }
}

/// A float carrier's element, narrowed from the `f64` a JSON value
/// reads as.
trait ColumnFloat: Sized {
    /// The element nearest `x`, or `None` when `x` is outside the
    /// type's finite range.
    fn nearest(x: f64) -> Option<Self>;
}

impl ColumnFloat for f64 {
    fn nearest(x: f64) -> Option<Self> {
        Some(x)
    }
}

impl ColumnFloat for f32 {
    fn nearest(x: f64) -> Option<Self> {
        let narrowed = x as f32;
        narrowed.is_finite().then_some(narrowed)
    }
}

impl ColumnFloat for f16 {
    fn nearest(x: f64) -> Option<Self> {
        let narrowed = f16::from_f64(x);
        narrowed.is_finite().then_some(narrowed)
    }
}

/// Read a JSON value as a float of type `T`: a number, or a string
/// that parses as a finite one, narrowed to the nearest `T`. `None` for
/// anything else: text that names no number or a non-finite one
/// (`"NaN"`, `"inf"`), a number outside `T`'s finite range, `null`, a
/// boolean, an object or an array.
fn json_value_as_float<T: ColumnFloat>(v: &serde_json::Value) -> Option<T> {
    let x = match v {
        serde_json::Value::Number(n) => n.as_f64()?,
        serde_json::Value::String(s) => s.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    if x.is_finite() { T::nearest(x) } else { None }
}

// =================================================================
// Vector operations: normalize and random generation
// =================================================================

/// L2-normalize a bracket-encoded float vector string `[1.0,2.0,3.0]`.
///
/// Parses the bracket-format vector, computes the L2 norm, and returns
/// a normalized vector in the same bracket format. A vector whose norm
/// is effectively zero (the zero vector, or `[]`) has no direction and
/// passes through unchanged.
///
/// Text that is not a bracketed list of numbers, or a list with an
/// element that is not a number, is `None` (none_semantics.md, "Nodes
/// that answer None"): it is not a vector, so it has no normalization,
/// and dropping the element that does not parse would answer a vector
/// of another dimension.
///
/// Signature: `normalize_vector(vector: str) -> (output: str)`
#[crate::polydat_node(category = Json)]
fn normalize_vector(vector: &str) -> Option<String> {
    let (inner, count) = bracketed(vector)?;
    let mut values: Vec<f64> = Vec::with_capacity(count);
    if count > 0 {
        for v in inner.split(',') {
            values.push(v.trim().parse::<f64>().ok()?);
        }
    }
    let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm < 1e-15 {
        return Some(vector.to_string());
    }
    let normalized: Vec<String> = values.iter().map(|v| format!("{}", v / norm)).collect();
    Some(format!("[{}]", normalized.join(",")))
}

/// Generate a deterministic f64 vector as a bracket-encoded JSON array string.
///
/// Uses xxHash3 to derive pseudo-random values in `[min, max)` for each
/// dimension. The seed and dimension are provided at cycle time; `min`
/// and `max` are constants set at construction.
///
/// Signature: `random_vector(seed: u64, dim: u64) -> (output: str)`
/// Consts: `min: f64 = 0.0`, `max: f64 = 1.0`
#[crate::polydat_node(category = Json)]
fn random_vector(
    seed: u64,
    dim: u64,
    #[poly_default(0.0f64)] min: crate::derive_support::Const<f64>,
    #[poly_default(1.0f64)] max: crate::derive_support::Const<f64>,
) -> String {
    let min_v = *min;
    let max_v = *max;
    let range = max_v - min_v;
    let mut h = seed;
    // `dim` is a wire (`buffer_for`).
    let mut values: Vec<String> = crate::derive_support::buffer_for(dim, "random_vector");
    for _ in 0..dim {
        h = xxhash_rust::xxh3::xxh3_64(&h.to_le_bytes());
        let unit = (h as f64) / (u64::MAX as f64); // [0, 1)
        values.push(format!("{}", min_v + range * unit));
    }
    format!("[{}]", values.join(","))
}

// =================================================================
// Array inspection: operate on bracket-encoded arrays like [1,2,3]
// =================================================================

/// The inside of a bracket-encoded array string and how many elements
/// it holds, its comma-separated parts: `0` for `[]`, and `None` for
/// text that is not bracketed. Nothing is allocated: a node reading
/// one element walks to it.
fn bracketed(input: &str) -> Option<(&str, usize)> {
    let inner = input.trim().strip_prefix('[')?.strip_suffix(']')?;
    let count = if inner.trim().is_empty() {
        0
    } else {
        inner.bytes().filter(|&b| b == b',').count() + 1
    };
    Some((inner, count))
}

/// `array_len(array)` — how many elements a JSON array holds: `0` for
/// `[]`, and `None` for a value that is not an array, which has no
/// count (none_semantics.md, "Nodes that answer None").
///
/// Text reaches it as JSON through `as json` (`array_len(s as json)`),
/// which reads the text once.
#[crate::polydat_node(category = Json)]
fn array_len(array: &serde_json::Value) -> Option<u64> {
    array.as_array().map(|elems| elems.len() as u64)
}

/// `array_at(array, index)` — the element of a JSON array at `index`,
/// as JSON, the type of the element, as `for k in {array}` yields each
/// element. The index wraps modulo the array's length. `None` for an
/// empty array, which has no element at any index, and for a value that
/// is not an array.
///
/// An element is shared with nothing: the node answers a copy of it,
/// as `json_field` answers a field. Text reaches it as JSON through
/// `as json` (`array_at(s as json, i)`).
#[crate::polydat_node(category = Json)]
fn array_at(array: &serde_json::Value, index: u64) -> Option<std::sync::Arc<serde_json::Value>> {
    let elems = array.as_array()?;
    let len = elems.len() as u64;
    (len != 0).then(|| std::sync::Arc::new(elems[(index % len) as usize].clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{PolydatNode, PortType, Value};
    use serde_json::json;

    #[test]
    fn body_column_i32_extracts_array_of_rows() {
        // Standard CQL SELECT shape: top-level array of row objects.
        let body = Value::Json(std::sync::Arc::new(serde_json::json!([
            { "key": 4, "value": 0.5 },
            { "key": 17, "value": 0.4 },
            { "key": 42, "value": 0.3 },
        ])));
        let node = BodyColumnI32::new(PortType::Json, "key".to_string());
        let mut out = [Value::None];
        node.eval(&[body], &mut out);
        let Value::VecI32(slice) = &out[0] else {
            panic!("expected VecI32, got {:?}", out[0])
        };
        assert_eq!(slice.as_slice(), &[4, 17, 42]);
    }

    #[test]
    fn body_column_i32_extracts_envelope_rows() {
        // Envelope shape: { "rows": [...] }.
        let body = Value::Json(std::sync::Arc::new(serde_json::json!({
            "rows": [
                { "id": 1 },
                { "id": 7 },
                { "id": 13 },
            ],
            "metadata": "ignored",
        })));
        let node = BodyColumnI32::new(PortType::Json, "id".to_string());
        let mut out = [Value::None];
        node.eval(&[body], &mut out);
        let Value::VecI32(slice) = &out[0] else {
            panic!("expected VecI32")
        };
        assert_eq!(slice.as_slice(), &[1, 7, 13]);
    }

    /// The column of `rows` read by `body_column_i32`, as the node
    /// answers it.
    fn column_of(rows: serde_json::Value) -> Value {
        let node = BodyColumnI32::new(PortType::Json, "key".to_string());
        let mut out = [Value::U64(7)];
        node.eval(&[Value::Json(std::sync::Arc::new(rows))], &mut out);
        out[0].clone()
    }

    /// A row that lacks the column, or holds something that is not an
    /// i32 there, makes the whole column `None`: the list is never
    /// silently short.
    #[test]
    fn body_column_i32_is_none_when_a_row_lacks_the_column() {
        for rows in [
            serde_json::json!([{ "key": 1 }, { "other": 2 }, { "key": 3 }]),
            serde_json::json!([{ "key": 1 }, { "key": "not_an_int" }]),
            serde_json::json!([{ "key": 1 }, { "key": null }]),
            serde_json::json!([{ "key": 1 }, { "key": 2.5 }]),
            serde_json::json!([{ "key": 1 }, { "key": 3_000_000_000u64 }]),
            serde_json::json!({ "rows": [{ "key": 1 }, {}] }),
            serde_json::json!({ "other": 1 }),
            serde_json::json!(42),
            serde_json::json!(["not a row"]),
        ] {
            assert_eq!(column_of(rows.clone()), Value::None, "{rows}");
        }
    }

    #[test]
    fn body_column_i32_string_numeric_parses() {
        // Stringified numbers parse — common for some adapters
        // that don't preserve native numeric typing.
        let body = Value::Json(std::sync::Arc::new(serde_json::json!([
            { "key": "42" },
            { "key": "-7" },
        ])));
        let node = BodyColumnI32::new(PortType::Json, "key".to_string());
        let mut out = [Value::None];
        node.eval(&[body], &mut out);
        let Value::VecI32(slice) = &out[0] else {
            panic!("expected VecI32")
        };
        assert_eq!(slice.as_slice(), &[42, -7]);
    }

    #[test]
    fn body_column_i32_empty_body_produces_empty_vec() {
        let body = Value::Json(std::sync::Arc::new(serde_json::json!([])));
        let node = BodyColumnI32::new(PortType::Json, "key".to_string());
        let mut out = [Value::None];
        node.eval(&[body], &mut out);
        let Value::VecI32(slice) = &out[0] else {
            panic!("expected VecI32")
        };
        assert!(slice.as_slice().is_empty());
    }

    /// A body that is not JSON has no column: the node answers `None`
    /// rather than an empty list, which `vec_set_eq_i32` would find
    /// equal to another empty one.
    #[test]
    fn body_column_i32_non_json_input_is_none() {
        let node = BodyColumnI32::new(PortType::Json, "key".to_string());
        let mut out = [Value::U64(7)];
        node.eval(&[Value::Str("not json".into())], &mut out);
        assert_eq!(out[0], Value::None);
        assert!(node.may_answer_none());
        assert!(
            !node.accepts_none_inputs(),
            "a None body propagates by the kernel's rule"
        );
    }

    /// `json_text` flattens a multi-row describe-keyspace body
    /// to newline-joined leaves. The actual newlines INSIDE
    /// `create_statement` strings survive verbatim, so a
    /// line-anchored regex can match the table-declaration
    /// line. This is the workload-of-record probe shape:
    /// `regex_match(json_text(body), "(?im)^…TABLE foo\(…")`.
    #[test]
    fn json_text_flattens_multirow_describe_for_regex() {
        let body = Value::Json(std::sync::Arc::new(serde_json::json!([
            {
                "keyspace_name": "system_views",
                "type": "table",
                "name": "sai_column_indexes",
                "create_statement": "CREATE TABLE system_views.sai_column_indexes (\n    keyspace_name text,\n    table_name text\n);"
            },
            {
                "keyspace_name": "system_views",
                "type": "table",
                "name": "indexes",
                "create_statement": "CREATE VIRTUAL TABLE system_views.indexes (\n    keyspace_name text\n);"
            },
        ])));

        let node = JsonText::new(PortType::Json);
        let mut out = [Value::None];
        node.eval(&[body], &mut out);

        let text = match &out[0] {
            Value::Str(s) => s.clone(),
            other => panic!("expected Str, got {other:?}"),
        };

        // The actual schema-text newlines are intact (not the
        // `\n` literal escape sequences a JSON-stringification
        // would produce).
        assert!(text.contains("CREATE TABLE system_views.sai_column_indexes (\n"));
        assert!(text.contains("CREATE VIRTUAL TABLE system_views.indexes (\n"));

        // The workload's intended regex (with the CREATE-prefix
        // fix) matches the flattened text.
        let pat = regex::Regex::new(
            r"(?im)^\s*(?:CREATE\s+)?(?:VIRTUAL\s+)?TABLE\s+system_views\.sai_column_indexes\s*\(",
        )
        .unwrap();
        assert!(
            pat.is_match(&text),
            "regex should match the flattened schema text"
        );
    }

    /// Helper: drive `json_with(key, value)` through one eval and
    /// return the resulting `Value::Json` partial-object. The
    /// `value_pt` is the wire-type the test wants attached to the
    /// PolyWire input port (`json_with` accepts any Value variant).
    fn jw(key: &str, value_pt: PortType, value: Value) -> Value {
        let node = JsonWith::new(key.to_string(), value_pt);
        let mut out = [Value::None];
        node.eval(&[value], &mut out);
        std::mem::replace(&mut out[0], Value::None)
    }

    #[test]
    fn json_object_basic() {
        // Compositional form: three json_with parts merged.
        let name = jw("name", PortType::Str, Value::Str("Alice".into()));
        let age = jw("age", PortType::U64, Value::U64(30));
        let active = jw("active", PortType::Bool, Value::Bool(true));

        let node = JsonObject::new(3);
        let mut out = [Value::None];
        node.eval(&[name, age, active], &mut out);
        let j = out[0].as_json();
        assert_eq!(j["name"], "Alice");
        assert_eq!(j["age"], 30);
        assert_eq!(j["active"], true);
    }

    #[test]
    fn json_object_nested() {
        // Inner object: { x: 10, y: 20 }.
        let inner_x = jw("x", PortType::U64, Value::U64(10));
        let inner_y = jw("y", PortType::U64, Value::U64(20));
        let inner_node = JsonObject::new(2);
        let mut inner_out = [Value::None];
        inner_node.eval(&[inner_x, inner_y], &mut inner_out);

        // Outer: { point: <inner> }.
        let point = jw(
            "point",
            PortType::Json,
            std::mem::replace(&mut inner_out[0], Value::None),
        );
        let outer = JsonObject::new(1);
        let mut out = [Value::None];
        outer.eval(&[point], &mut out);
        let j = out[0].as_json();
        assert_eq!(j["point"]["x"], 10);
        assert_eq!(j["point"]["y"], 20);
    }

    #[test]
    fn json_object_later_part_wins_on_collision() {
        // Documents the merge-order semantic: later json_with shadows
        // earlier, mirroring how json_merge treats right-wins.
        let first = jw("k", PortType::U64, Value::U64(1));
        let second = jw("k", PortType::U64, Value::U64(2));
        let node = JsonObject::new(2);
        let mut out = [Value::None];
        node.eval(&[first, second], &mut out);
        assert_eq!(out[0].as_json()["k"], 2);
    }

    #[test]
    fn json_object_skips_non_json_parts() {
        // Composability with conditional branches that may yield
        // non-Json (e.g. `if(cond, json_with(...), null)`).
        let valid = jw("k", PortType::U64, Value::U64(1));
        let node = JsonObject::new(2);
        let mut out = [Value::None];
        node.eval(&[valid, Value::None], &mut out);
        let j = out[0].as_json();
        assert_eq!(j["k"], 1);
        assert_eq!(j.as_object().unwrap().len(), 1);
    }

    #[test]
    fn json_array_basic() {
        let node = JsonArray::new(3);
        let mut out = [Value::None];
        node.eval(
            &[Value::U64(1), Value::Str("two".into()), Value::F64(3.0)],
            &mut out,
        );
        let j = out[0].as_json();
        let arr = j.as_array().unwrap();
        assert_eq!(arr.len(), 3);
        assert_eq!(arr[0], 1);
        assert_eq!(arr[1], "two");
        assert_eq!(arr[2], 3.0);
    }

    #[test]
    fn json_to_str_compact() {
        let node = JsonToStr::new();
        let mut out = [Value::None];
        let input = Value::Json(std::sync::Arc::new(json!({"a": 1, "b": "hello"})));
        node.eval(&[input], &mut out);
        let s = out[0].as_str();
        assert!(s.contains("\"a\":1") || s.contains("\"a\": 1"));
        assert!(s.contains("\"b\":\"hello\"") || s.contains("\"b\": \"hello\""));
    }

    #[test]
    fn json_to_str_gives_a_json_string_its_own_text() {
        let node = JsonToStr::new();
        for (input, want) in [
            (json!("it's \"quoted\""), "it's \"quoted\""),
            (json!(""), ""),
            (json!([1, "a"]), "[1,\"a\"]"),
            (json!(2.5), "2.5"),
            (json!(true), "true"),
            (json!(null), "null"),
        ] {
            let mut out = [Value::None];
            node.eval(&[Value::Json(std::sync::Arc::new(input))], &mut out);
            assert_eq!(out[0].as_str(), want);
        }
    }

    #[test]
    fn str_to_json_roundtrip() {
        let to_str = JsonToStr::new();
        let from_str = StrToJson::default();
        let original = Value::Json(std::sync::Arc::new(json!({"key": [1, 2, 3]})));
        let mut mid = [Value::None];
        let mut out = [Value::None];
        to_str.eval(std::slice::from_ref(&original), &mut mid);
        from_str.eval(&[mid[0].clone()], &mut out);
        assert_eq!(out[0].as_json(), original.as_json());
    }

    #[test]
    fn escape_json_basic() {
        let node = EscapeJson::new();
        let mut out = [Value::None];
        node.eval(&[Value::Str("hello \"world\"\nline2".into())], &mut out);
        let s = out[0].as_str();
        assert!(s.contains("\\\""));
        assert!(s.contains("\\n"));
        assert!(!s.starts_with('"'));
    }

    #[test]
    fn json_merge_basic() {
        let node = JsonMerge::new();
        let mut out = [Value::None];
        let left = Value::Json(std::sync::Arc::new(json!({"a": 1, "b": 2})));
        let right = Value::Json(std::sync::Arc::new(json!({"b": 99, "c": 3})));
        node.eval(&[left, right], &mut out);
        let j = out[0].as_json();
        assert_eq!(j["a"], 1);
        assert_eq!(j["b"], 99); // right wins
        assert_eq!(j["c"], 3);
    }

    #[test]
    fn json_field_basic() {
        let node = JsonField::new("name".to_string());
        let mut out = [Value::None];
        node.eval(
            &[Value::Json(std::sync::Arc::new(
                json!({"name": "Alice", "age": 30}),
            ))],
            &mut out,
        );
        assert_eq!(out[0].as_json(), &json!("Alice"));
    }

    #[test]
    fn json_field_missing() {
        // A field the object does not have is `None`, and one holding
        // `null` is `null`.
        let node = JsonField::new("missing".to_string());
        let mut out = [Value::U64(7)];
        node.eval(
            &[Value::Json(std::sync::Arc::new(json!({"name": "Alice"})))],
            &mut out,
        );
        assert_eq!(out[0], Value::None);
        node.eval(
            &[Value::Json(std::sync::Arc::new(json!({"missing": null})))],
            &mut out,
        );
        assert!(out[0].as_json().is_null());
        assert!(node.may_answer_none());
    }

    #[test]
    fn text_that_is_not_json_or_not_an_array_is_none() {
        let mut out = [Value::U64(7)];
        StrToJson::default().eval(&[Value::Str("{not json".into())], &mut out);
        assert_eq!(out[0], Value::None);
        StrToJson::default().eval(&[Value::Str("null".into())], &mut out);
        assert!(out[0].as_json().is_null());
        let j = |v: serde_json::Value| Value::Json(std::sync::Arc::new(v));
        let len = |v: serde_json::Value| {
            let mut out = [Value::U64(7)];
            ArrayLen::default().eval(&[j(v)], &mut out);
            out[0].clone()
        };
        assert_eq!(len(json!([])), Value::U64(0));
        assert_eq!(len(json!([1, [2, 3]])), Value::U64(2));
        assert_eq!(len(json!("[1, 2]")), Value::None);
        assert_eq!(len(json!({"a": 1})), Value::None);
        let at = |v: serde_json::Value, i: u64| {
            let mut out = [Value::U64(7)];
            ArrayAt::default().eval(&[j(v), Value::U64(i)], &mut out);
            out[0].clone()
        };
        assert_eq!(at(json!(["a", {"b": [1, 2]}]), 3), j(json!({"b": [1, 2]})));
        assert_eq!(at(json!([1, 2]), 0), j(json!(1)));
        assert_eq!(at(json!([]), 0), Value::None);
        assert_eq!(at(json!("a, b"), 0), Value::None);
    }

    #[test]
    fn to_json_from_u64() {
        let node = ToJson::new(PortType::U64);
        let mut out = [Value::None];
        node.eval(&[Value::U64(42)], &mut out);
        assert_eq!(out[0].as_json(), &json!(42));
    }

    #[test]
    fn json_pretty_print() {
        let node = JsonToStrPretty::default();
        let mut out = [Value::None];
        node.eval(
            &[Value::Json(std::sync::Arc::new(json!({"a": 1})))],
            &mut out,
        );
        let s = out[0].as_str();
        assert!(s.contains('\n'), "pretty print should have newlines");
    }
}

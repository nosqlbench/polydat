// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Clause source values (comprehension_forms.md §3.1).
//!
//! A `clause(name, source)` binds a name to the values
//! produced by its source. Sources split into two families:
//!
//! - **Discrete stream producers** — literal lists, integer
//!   ranges, generator functions, workload-param references.
//!   Cardinality is `Bounded`, `BoundedAtMost`, or `Unbounded`.
//! - **Continuous measures** — real intervals with an
//!   integrable measure (uniform on bounded intervals; named
//!   probability distributions like Normal / Exponential).
//!   Cardinality is `Continuous`; V8 requires an enclosing
//!   sampling `order(_, strategy, Some(n))` before dispense.
//!
//! Sources are stream producers — they do not pre-materialize
//! into `Vec<Value>`. This is the load-bearing model property
//! of comprehension_forms.md §3.1 and §6.2.

use serde::{Deserialize, Serialize};

use super::cardinality::{CardinalityClass, Interval, MeasureName, ProductMeasure};

/// A clause's source of values.
///
/// Discrete variants produce a stream of `Value` via the
/// runtime evaluator; continuous variants describe a measure
/// that a downstream sampling strategy will draw from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Source {
    /// Literal comma list (e.g., `[1, 2, 4, 8]`). Stream
    /// producer over the list contents.
    Literal {
        /// The values, in order.
        values: Vec<LiteralValue>,
    },

    /// Integer half-open range `lo..hi` with optional step.
    /// Default step is 1. Its values are `lo, lo + step, …` while they
    /// are short of `hi` in the step's direction, so a negative step
    /// walks down (`10..0..-3` is 10, 7, 4, 1), and a step that runs
    /// away from `hi` yields nothing ([`int_range_len`]). The text
    /// refuses a step of 0, and one built with it yields nothing.
    /// Its element is `i64` when a value is negative and `u64`
    /// otherwise ([`Source::int_range_kind`]).
    IntRange {
        /// The first value.
        lo: i64,
        /// One past the last, in the step's direction.
        hi: i64,
        /// The step between values, 1 by default.
        step: i64,
    },

    /// Generator function call expressed as a Polydat source string.
    /// Its eval class follows its free names (comprehension_forms.md §10.7.0): an
    /// expression that references no name is context-free and is
    /// evaluated at compile, so a clause over it becomes a literal of
    /// its values; one that references a name (an outer coordinate,
    /// a parameter, a wire) is evaluated at traversal.
    Generator {
        /// The generator call, as Polydat source.
        expr: String,
        /// How many values it yields, when known: the count the
        /// compile established by evaluating a context-free call
        /// whose values are not literal-representable (a partition
        /// list, for one). `None` for a call evaluated at traversal,
        /// whose cardinality is `Unbounded` until then.
        cardinality_hint: Option<u64>,
    },

    /// Reference to a workload-level parameter that resolves to
    /// a list of values. Cardinality is the parameter's
    /// declared list length.
    WorkloadParamList {
        /// The parameter's name.
        name: String,
        /// The list's length, when known.
        len_hint: Option<u64>,
    },

    /// Real interval (continuous source). Combined with a
    /// `measure` to form a `Continuous` cardinality.
    /// Integrability is checked at parse via V8.
    ContinuousInterval {
        /// The interval.
        interval: Interval,
        /// The measure drawn from.
        measure: ProductMeasure,
    },

    /// Named continuous distribution. The distribution carries
    /// its own support; the `support` field records the
    /// effective interval for V8's check.
    Distribution {
        /// The distribution.
        distribution: MeasureName,
        /// Its effective support.
        support: Interval,
        /// Its parameters, in the order of
        /// [`MeasureName::parameter_names`]; empty for the standard
        /// parameters ([`MeasureName::default_params`]).
        params: Vec<f64>,
    },
}

/// A literal value carried in a `Source::Literal`. Subset of
/// the polydat `Value` type — the kinds clauses can directly
/// bind. Extension to richer value types lives in the source
/// evaluator, not the AST.
///
/// Serialized untagged, so a scalar literal is its bare value
/// (`1` / `"x"` / `true` / `1.5`). A [`LiteralValue::Json`] is
/// written wrapped as `{"$json": <value>}`, because its bare value
/// would read back as another variant: a JSON string `"a"` as
/// `String`, a JSON number as `Int`. So every literal reads back as
/// the literal written. A bare object or array, which no scalar
/// variant reads, still reads as `Json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LiteralValue {
    /// An integer.
    Int(i64),
    /// An integer above `i64::MAX`, which only a `u64` holds. An
    /// integer that fits `i64` is `Int`, so every integer has one
    /// form ([`LiteralValue::unsigned`]). After `Int`, so an untagged
    /// read takes an integer as `Int` when it fits.
    UInt(u64),
    /// A float.
    Float(f64),
    /// A string.
    String(String),
    /// A boolean.
    Bool(bool),
    /// A JSON value carrying its own kind: an item of a JSON list a
    /// generator supplied at run time, bound where the element is
    /// declared `json`. Last, so an untagged read tries the scalar
    /// forms first. Written as `{"$json": <value>}`, so it reads back
    /// as `Json` whatever its kind.
    Json(#[serde(with = "json_item")] serde_json::Value),
}

/// The serialized form of [`LiteralValue::Json`]: the item wrapped
/// as `{"$json": <value>}`, so it reads back as `Json` whatever its
/// kind. Reading also takes a bare object or array as the item.
mod json_item {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// The key the item is wrapped under.
    const KEY: &str = "$json";

    /// Writes `{"$json": value}`.
    pub fn serialize<S: Serializer>(value: &serde_json::Value, s: S) -> Result<S::Ok, S::Error> {
        let mut wrapped = serde_json::Map::with_capacity(1);
        wrapped.insert(KEY.to_owned(), value.clone());
        serde_json::Value::Object(wrapped).serialize(s)
    }

    /// Reads `{"$json": value}` as `value`, and a bare object or
    /// array as itself. A bare scalar is refused here, so an untagged
    /// read of a scalar never lands on `Json`: it is one of the scalar
    /// variants, which are tried first.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<serde_json::Value, D::Error> {
        match serde_json::Value::deserialize(d)? {
            serde_json::Value::Object(mut map) if map.len() == 1 && map.contains_key(KEY) => {
                Ok(map.remove(KEY).unwrap_or(serde_json::Value::Null))
            }
            v @ (serde_json::Value::Object(_) | serde_json::Value::Array(_)) => Ok(v),
            _ => Err(serde::de::Error::custom(
                "a JSON item is written as {\"$json\": <value>}, or as a bare object or array",
            )),
        }
    }
}

impl LiteralValue {
    /// The literal of an unsigned integer: `Int` when it fits `i64`,
    /// `UInt` above.
    pub fn unsigned(n: u64) -> Self {
        match i64::try_from(n) {
            Ok(n) => LiteralValue::Int(n),
            Err(_) => LiteralValue::UInt(n),
        }
    }

    /// The one type a list of literals binds its element as
    /// (for_traversal.md §3.3), by the operator families of
    /// polydat_grammar.md §6.2, each literal a constant: integers that
    /// are all at least 0, with or without `bool`s, are `u64`; integers
    /// with a negative one, `i64` (each nonnegative one is a constant
    /// `i64` holds), unless one is above `i64::MAX`, which no integer
    /// type holds beside a negative; a float beside numbers and `bool`s
    /// is `f64`; `bool`s alone are `bool`, strings alone `str`, and JSON
    /// items alone `json`. A string beside a value of another kind is
    /// refused. `Ok(None)` for an empty list.
    pub fn list_kind(values: &[LiteralValue]) -> Result<Option<LiteralKind>, String> {
        let any = |f: fn(&LiteralValue) -> bool| values.iter().any(f);
        let all = |f: fn(&LiteralValue) -> bool| values.iter().all(f);
        if values.is_empty() {
            return Ok(None);
        }
        let numeric = |v: &LiteralValue| {
            matches!(
                v,
                LiteralValue::Int(_)
                    | LiteralValue::UInt(_)
                    | LiteralValue::Float(_)
                    | LiteralValue::Bool(_)
            )
        };
        if all(numeric) {
            if any(|v| matches!(v, LiteralValue::Float(_))) {
                return Ok(Some(LiteralKind::F64));
            }
            if all(|v| matches!(v, LiteralValue::Bool(_))) {
                return Ok(Some(LiteralKind::Bool));
            }
            let negative = values
                .iter()
                .find(|v| matches!(v, LiteralValue::Int(n) if *n < 0));
            let past_i64 = values.iter().find_map(|v| match v {
                LiteralValue::UInt(n) => Some(*n),
                _ => None,
            });
            return match (negative, past_i64) {
                (Some(LiteralValue::Int(neg)), Some(big)) => Err(format!(
                    "the list holds {neg} and {big}, and no integer type holds every value \
                     of both: {big} is past i64::MAX"
                )),
                (Some(_), _) => Ok(Some(LiteralKind::I64)),
                (None, _) => Ok(Some(LiteralKind::U64)),
            };
        }
        if all(|v| matches!(v, LiteralValue::String(_))) {
            return Ok(Some(LiteralKind::Str));
        }
        if all(|v| matches!(v, LiteralValue::Json(_))) {
            return Ok(Some(LiteralKind::Json));
        }
        let kinds: Vec<&str> = values
            .iter()
            .map(|v| match v {
                LiteralValue::Int(n) if *n < 0 => "i64",
                LiteralValue::Int(_) | LiteralValue::UInt(_) => "u64",
                LiteralValue::Float(_) => "f64",
                LiteralValue::String(_) => "str",
                LiteralValue::Bool(_) => "bool",
                LiteralValue::Json(_) => "json",
            })
            .fold(Vec::new(), |mut seen, k| {
                if !seen.contains(&k) {
                    seen.push(k);
                }
                seen
            });
        Err(format!(
            "the list mixes {} values; a comprehension element has one type",
            kinds.join(" and ")
        ))
    }
}

/// The type the values of a literal source take, one for every value
/// of the source ([`LiteralValue::list_kind`],
/// [`Source::int_range_kind`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiteralKind {
    /// Unsigned integers.
    U64,
    /// Signed integers.
    I64,
    /// Floats; an integer among them is the float of its value.
    F64,
    /// Strings.
    Str,
    /// Booleans.
    Bool,
    /// JSON items.
    Json,
}

/// How many values the integer range `lo..hi` by `step` holds
/// ([`Source::IntRange`]): `lo, lo + step, …` while short of `hi` in the
/// step's direction. A step that runs away from `hi` holds none, and so
/// does a step of 0.
pub fn int_range_len(lo: i64, hi: i64, step: i64) -> u64 {
    let span = i128::from(hi) - i128::from(lo);
    let step = i128::from(step);
    if step == 0 || span == 0 || (span > 0) != (step > 0) {
        return 0;
    }
    // At most 2^64 - 1 for a step of 1 over the whole `i64` span.
    (span.unsigned_abs().div_ceil(step.unsigned_abs())) as u64
}

impl Source {
    /// The type an integer range's values take: `i64` when a value is
    /// negative, by the operator families (polydat_grammar.md §6.2: a
    /// negative literal is an `i64`, and a nonnegative bound beside it a
    /// constant `i64` holds), `u64` otherwise. A range that holds no
    /// value is `i64` when a bound is negative. `None` for a source
    /// that is not an [`Source::IntRange`].
    pub fn int_range_kind(&self) -> Option<LiteralKind> {
        let Source::IntRange { lo, hi, step } = self else {
            return None;
        };
        let len = int_range_len(*lo, *hi, *step);
        let least = match len {
            0 => (*lo).min(*hi),
            n => {
                let last = i128::from(*lo) + i128::from(n - 1) * i128::from(*step);
                i128::from(*lo).min(last) as i64
            }
        };
        Some(if least < 0 {
            LiteralKind::I64
        } else {
            LiteralKind::U64
        })
    }
}

impl Source {
    /// The names this source references (comprehension_forms.md §10.7.0): a generator
    /// expression's parsed free identifiers (`concat(foo)`), those of each
    /// bound and the step of a range with computed bounds (`b` in `0..b`,
    /// [`range_operand_spans`]), and its `{name}` interpolation
    /// placeholders, and a workload parameter list's own name. Literals,
    /// ranges of literals, and intervals reference nothing. A source with
    /// no references is context-free.
    pub fn referenced_names(&self) -> std::collections::BTreeSet<String> {
        self.names_by(crate::refs::referenced_names)
    }

    /// [`Self::referenced_names`], each expression's names read by `read`
    /// ([`expression_names`]).
    fn names_by(
        &self,
        read: fn(&str) -> std::collections::BTreeSet<String>,
    ) -> std::collections::BTreeSet<String> {
        let mut out = std::collections::BTreeSet::new();
        match self {
            Source::WorkloadParamList { name, .. } => {
                out.insert(name.clone());
            }
            Source::Generator { expr, .. } => {
                // A range is no expression of the language: each of its
                // operands is one.
                match range_operand_spans(expr) {
                    Some(spans) => {
                        for span in spans {
                            let operand = &expr[span];
                            // A number reads nothing and a name reads
                            // itself, with no expression parsed: a
                            // source's names are asked for each time it
                            // is evaluated.
                            if crate::comprehension::spec::read_number(operand).is_some() {
                                continue;
                            }
                            if is_name(operand) {
                                out.insert(operand.to_string());
                                continue;
                            }
                            out.extend(expression_names(operand, read));
                        }
                    }
                    None => out.extend(expression_names(expr, read)),
                }
            }
            Source::Literal { .. }
            | Source::IntRange { .. }
            | Source::ContinuousInterval { .. }
            | Source::Distribution { .. } => {}
        }
        out
    }

    /// The names evaluating this source reads from the prior axes and
    /// the scope it is evaluated in (comprehension_forms.md §5 V3,
    /// §10.9.1). This differs from [`Self::referenced_names`] in two
    /// forms. A composed name (`{k_{k}_limits}`) reads its leaves
    /// (`k`) here; the name they compose to is known only once the
    /// leaves are bound, and is read when the source is evaluated. The
    /// cursor form `all(<cursor>)` reads the cursor's extent outputs
    /// ([`cursor_extent_names`]), not a value named after the cursor.
    /// A projection, the whole source (`rows.partitions`) or inside its
    /// expression (`p.xs[1..]`), reads the wire its levels flatten to
    /// ([`whole_projection`], [`crate::refs::source_reads`]), not the
    /// name the projection is taken of, and so does a whole placeholder
    /// of a member path (`{rec.xs}`). A placeholder inside an expression
    /// reads as the bare name does, and the names beside it as they read
    /// without it: `vec_tail(xs, {n})` reads `n`
    /// and `xs`.
    pub fn names_read(&self) -> std::collections::BTreeSet<String> {
        let mut out = std::collections::BTreeSet::new();
        match self {
            // A whole placeholder of a member path (`{rec.xs}`) reads the
            // wire the path flattens to, as the bare path does.
            Source::WorkloadParamList { name, .. } if is_name_path(name) && name.contains('.') => {
                if let Some(projection) = whole_projection(name) {
                    out.insert(projection.wire());
                }
            }
            Source::WorkloadParamList { name, .. } => {
                crate::refs::collect_string_interpolation_refs(&format!("{{{name}}}"), &mut out);
            }
            Source::Generator { expr, .. } => {
                if let Some(cursor) = all_cursor_argument(expr) {
                    out.extend(cursor_extent_names(cursor));
                } else if let Some(projection) = whole_projection(expr) {
                    out.insert(projection.wire());
                } else {
                    out.extend(self.names_by(crate::refs::source_reads));
                }
            }
            Source::Literal { .. }
            | Source::IntRange { .. }
            | Source::ContinuousInterval { .. }
            | Source::Distribution { .. } => {}
        }
        out
    }

    /// The projection this source is, when it is one whole
    /// ([`whole_projection`]): `rows.partitions` in `p in
    /// rows.partitions`.
    pub fn projection(&self) -> Option<crate::refs::ProjectionRef> {
        match self {
            Source::Generator { expr, .. } => whole_projection(expr),
            _ => None,
        }
    }

    /// The projections a generator expression reads inside itself,
    /// where the source is not one projection whole: `rows.cursor` in
    /// `subdivide(rows.cursor, 4)`, `p.xs` in `p.xs[1..]`. Each reads the
    /// wire it flattens to ([`Self::names_read`]): a record's member is a
    /// wire of the scope like any other, and the compile refuses one of
    /// a cursor, which a source reads only whole (for_traversal.md
    /// §3.3).
    pub fn inner_projections(&self) -> Vec<crate::refs::ProjectionRef> {
        let Source::Generator { expr, .. } = self else {
            return Vec::new();
        };
        if whole_projection(expr).is_some() {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Ok(parsed) = crate::lexer::lex(expr).and_then(crate::parser::parse_expression) {
            crate::refs::collect_projection_refs(&parsed, &mut out);
        }
        out
    }

    /// Declare this source's cardinality class for use by
    /// `clause` metadata propagation.
    pub fn cardinality(&self) -> CardinalityClass {
        match self {
            Source::Literal { values } => CardinalityClass::Bounded(values.len() as u64),
            Source::IntRange { lo, hi, step } => {
                CardinalityClass::Bounded(int_range_len(*lo, *hi, *step))
            }
            Source::Generator {
                cardinality_hint, ..
            } => match cardinality_hint {
                Some(n) => CardinalityClass::Bounded(*n),
                None => CardinalityClass::Unbounded,
            },
            Source::WorkloadParamList { len_hint, .. } => match len_hint {
                Some(n) => CardinalityClass::Bounded(*n),
                None => CardinalityClass::Unbounded,
            },
            Source::ContinuousInterval { interval, measure } => CardinalityClass::Continuous {
                intervals: vec![interval.clone()],
                measure: measure.clone(),
            },
            Source::Distribution { support, .. } => CardinalityClass::Continuous {
                intervals: vec![support.clone()],
                measure: ProductMeasure::Named(*self.distribution_name()),
            },
        }
    }

    /// `true` if this source is continuous (Continuous /
    /// Distribution variants). Used by V7 (zip must be all
    /// discrete) and V9 (union must be all discrete) without
    /// a full cardinality computation.
    pub fn is_continuous(&self) -> bool {
        matches!(
            self,
            Source::ContinuousInterval { .. } | Source::Distribution { .. }
        )
    }

    /// `true` if this source is discrete (every variant except
    /// the continuous ones).
    pub fn is_discrete(&self) -> bool {
        !self.is_continuous()
    }

    fn distribution_name(&self) -> &MeasureName {
        match self {
            Source::Distribution { distribution, .. } => distribution,
            _ => panic!("distribution_name called on non-Distribution source"),
        }
    }
}

// ── iteration interior and string-comprehension striping
//    (comprehension_forms.md §3.1.2, §3.1.3) ──

/// The string-comprehension separator rule (comprehension_forms.md
/// §3.1.3), in one place
/// so the parse-time (`source_parser`) and runtime (`eval`)
/// striping can never drift: split on runs of comma / semicolon /
/// ASCII whitespace, trim, drop empties. Every other character
/// (`:` `.` `-` `/` …) stays in the token. Returns the raw token
/// substrings; callers type them (Value or LiteralValue).
pub fn split_string_comprehension(s: &str) -> Vec<&str> {
    s.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace())
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect()
}

// ── a range's operands (comprehension_forms.md §3.1.3) ──

/// The byte spans in `text` of the bounds and the step of a range,
/// `a..b`, `a..=b`, `a..b..s` or `a..b step s`, when `text` is one: the
/// parts between its `..` operators that stand outside every bracket and
/// string literal, read by the comprehension text's one rule for strings
/// ([`scan`](super::scan::scan)), each with the whitespace around it
/// left out. A step written ` step s` after the end is a part of its
/// own, as `..s` is. `None` for text with no such operator.
///
/// Each operand is an expression of the language, a bare name a
/// reference to the wire it names (§3.1.4): `0..b` reads `b` as
/// `0..{b}` does.
pub fn range_operand_spans(text: &str) -> Option<Vec<std::ops::Range<usize>>> {
    // Text with no `..` anywhere is no range, and is not scanned: a
    // source's names are asked for each time it is evaluated.
    if !text.contains("..") {
        return None;
    }
    let trimmed = |start: usize, end: usize| {
        let part = &text[start..end];
        let lead = part.len() - part.trim_start().len();
        start + lead..start + lead + part.trim().len()
    };
    let mut spans = Vec::new();
    let mut start = 0;
    for at in super::scan::scan(text).top_level_matches("..") {
        spans.push(trimmed(start, at));
        start = at + 2;
        if text[start..].starts_with('=') {
            start += 1;
        }
    }
    if spans.is_empty() {
        return None;
    }
    match super::scan::scan(&text[start..]).find_top_level(" step ") {
        Some(at) => {
            spans.push(trimmed(start, start + at));
            spans.push(trimmed(start + at + 6, text.len()));
        }
        None => spans.push(trimmed(start, text.len())),
    }
    Some(spans)
}

/// The name a placeholder that is no name of the language is read as
/// while a source's expression is parsed for the names it reads
/// ([`expression_names`]). No name of a program begins with `__`.
const PLACEHOLDER_MARK: &str = "__placeholder";

/// The names the source expression `text` reads, each expression of it
/// read by `read` (comprehension_forms.md §3.1.5): its placeholders
/// stand outside the expression grammar, so each is read first and the
/// text parsed without it, and the names beside a placeholder are read
/// as they are without one.
///
/// A placeholder that is a whole operand of a name (`{n}` in
/// `vec_tail(xs, {n})`, `{rec.n}`) reads exactly as the bare name does,
/// so it is parsed as that name. Any other placeholder (a composed name
/// `{t_{n}}`, one beside a larger token `pre_{size}`) reads its leaves,
/// and the name it composes is known only when the leaves are bound, so
/// it is parsed as a name of none and reads only its leaves. A
/// placeholder inside a string literal is read by the string's own
/// rule, as the expression grammar reads one.
fn expression_names(
    text: &str,
    read: fn(&str) -> std::collections::BTreeSet<String>,
) -> std::collections::BTreeSet<String> {
    // A text with no brace holds no placeholder, and is not scanned for
    // one: a source's names are asked for each time it is evaluated.
    let found = if text.contains('{') {
        super::scan::placeholders(text)
    } else {
        Vec::new()
    };
    if found.is_empty() {
        let mut out = read(text);
        crate::refs::collect_string_interpolation_refs(text, &mut out);
        return out;
    }
    let mut out = std::collections::BTreeSet::new();
    let mut parsed = String::with_capacity(text.len());
    let mut at = 0;
    for placeholder in found {
        parsed.push_str(&text[at..placeholder.span.start]);
        let written = &text[placeholder.span.clone()];
        let body = written[1..written.len() - 1].trim();
        if placeholder.whole && is_name_path(body) {
            parsed.push_str(body);
        } else {
            crate::refs::collect_string_interpolation_refs(written, &mut out);
            parsed.push_str(PLACEHOLDER_MARK);
        }
        at = placeholder.span.end;
    }
    parsed.push_str(&text[at..]);
    out.extend(
        read(&parsed)
            .into_iter()
            .filter(|name| !name.contains(PLACEHOLDER_MARK)),
    );
    // What a placeholder inside a string literal reads.
    crate::refs::collect_string_interpolation_refs(&parsed, &mut out);
    out
}

/// Whether a placeholder's body is a name: an identifier, or a dotted
/// path of identifiers (`rec.xs`), which reads the wire its levels
/// flatten to as the bare path does.
fn is_name_path(body: &str) -> bool {
    !body.is_empty() && body.split('.').all(is_name)
}

/// Whether `text` is one identifier, and no keyword literal.
fn is_name(text: &str) -> bool {
    let mut chars = text.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !matches!(text, "true" | "false")
}

// ── the cursor form `all(<cursor>)` (comprehension_forms.md §10.9.1) ──

/// The cursor `text` enumerates when it is the source form
/// `all(<cursor>)`, whitespace aside; `None` for any other text.
pub fn all_cursor_argument(text: &str) -> Option<&str> {
    let cursor = text.trim().strip_prefix("all(")?.strip_suffix(')')?.trim();
    let mut chars = cursor.chars();
    let starts = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    (starts && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')).then_some(cursor)
}

// ── a projection as a whole source (for_traversal.md §3.3) ──

/// The projection `text` is when it is one dotted name and nothing
/// else, whitespace aside: `rows.partitions`, `q.cursor.idx`. Each level
/// is an identifier. `None` for any other text, a number such as `1.5`
/// and a range such as `a..b` included. The projection's span is the
/// start of `text`, which is all a source's text knows of its position.
pub fn whole_projection(text: &str) -> Option<crate::refs::ProjectionRef> {
    let is_ident = |level: &str| {
        let mut chars = level.chars();
        chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    let (base, path) = text.trim().split_once('.')?;
    (is_ident(base) && path.split('.').all(is_ident)).then(|| crate::refs::ProjectionRef {
        base: base.to_string(),
        path: path.to_string(),
        span: crate::lexer::Span::new(1, 1),
    })
}

/// The auxiliary outputs a `cursor <name> = ...` declaration compiles
/// to, holding its extent: `[start, end]`. `all(<cursor>)` reads these.
pub fn cursor_extent_names(cursor: &str) -> [String; 2] {
    [
        format!("__cursor_extent_{cursor}_start"),
        format!("__cursor_extent_{cursor}_end"),
    ]
}

/// The cursor whose extent the output `name` holds, when `name` is one
/// of [`cursor_extent_names`].
pub fn cursor_of_extent_name(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("__cursor_extent_")?;
    rest.strip_suffix("_start")
        .or_else(|| rest.strip_suffix("_end"))
        .filter(|cursor| !cursor.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_literal_reads_back_as_the_literal_written() {
        use serde_json::json;
        let literals = [
            LiteralValue::Int(-3),
            LiteralValue::UInt(u64::MAX),
            LiteralValue::Float(1.5),
            LiteralValue::String("a".into()),
            LiteralValue::Bool(true),
            LiteralValue::Json(json!("a")),
            LiteralValue::Json(json!(7)),
            LiteralValue::Json(json!(true)),
            LiteralValue::Json(json!(null)),
            LiteralValue::Json(json!([1, "b"])),
            LiteralValue::Json(json!({"k": 1})),
            LiteralValue::Json(json!({"$json": 1})),
        ];
        for lit in literals {
            let text = serde_json::to_string(&lit).unwrap();
            let back: LiteralValue = serde_json::from_str(&text).unwrap();
            assert_eq!(back, lit, "{text}");
        }
        // The hand-written forms keep reading as before.
        let bare: LiteralValue = serde_json::from_str("\"x\"").unwrap();
        assert_eq!(bare, LiteralValue::String("x".into()));
        let obj: LiteralValue = serde_json::from_str("{\"k\": 1}").unwrap();
        assert_eq!(obj, LiteralValue::Json(json!({"k": 1})));
    }

    /// A range's operands are the parts between its top-level `..`s and
    /// after its ` step `, trimmed; a `..` inside brackets or a string
    /// splits nothing, and text with none is no range.
    #[test]
    fn range_operand_spans_are_the_bounds_and_the_step() {
        let parts = |text: &'static str| {
            range_operand_spans(text)
                .map(|spans| spans.into_iter().map(|s| &text[s]).collect::<Vec<_>>())
        };
        assert_eq!(parts("0..b"), Some(vec!["0", "b"]));
        assert_eq!(parts(" lo ..= hi "), Some(vec!["lo", "hi"]));
        assert_eq!(parts("0..c..s"), Some(vec!["0", "c", "s"]));
        assert_eq!(parts("b..c step s"), Some(vec!["b", "c", "s"]));
        assert_eq!(parts("0..(b + 1)"), Some(vec!["0", "(b + 1)"]));
        assert_eq!(parts("{lo}..{hi}"), Some(vec!["{lo}", "{hi}"]));
        assert_eq!(parts("concat(1..3, 7..9)"), None);
        assert_eq!(parts("\"a..b\""), None);
        assert_eq!(parts("fib(n)"), None);
    }

    /// A placeholder inside an expression reads its name as the bare
    /// name does, and the names beside it are read as they are without
    /// it; a member path reads its wire; a composed name and a
    /// placeholder beside a larger token read their leaves alone; a
    /// placeholder inside a string reads by the string's rule.
    #[test]
    fn a_placeholder_in_an_expression_reads_as_the_bare_name_does() {
        let names = |expr: &str| {
            Source::Generator {
                expr: expr.into(),
                cardinality_hint: None,
            }
            .names_read()
            .into_iter()
            .collect::<Vec<_>>()
        };
        assert_eq!(names("vec_tail(xs, {n})"), names("vec_tail(xs, n)"));
        assert_eq!(names("vec_tail(xs, {n})"), ["n", "xs"]);
        assert_eq!(names("xs[{lo}..{hi}]"), ["hi", "lo", "xs"]);
        assert_eq!(names("vec_tail(xs, {n} + m)"), ["m", "n", "xs"]);
        assert_eq!(names("vec_tail(xs, {rec.n})"), ["rec__n", "xs"]);
        assert_eq!(names("vec_tail(xs, rec.n)"), ["rec__n", "xs"]);
        assert_eq!(names("vec_tail({t_{k}}, n)"), ["k", "n"]);
        assert_eq!(names("vec_tail(pre_{size}, n)"), ["n", "size"]);
        assert_eq!(names("str_len(\"a_{w}\") + {n}"), ["n", "w"]);
        assert_eq!(
            names_of(Source::WorkloadParamList {
                name: "rec.xs".into(),
                len_hint: None,
            }),
            ["rec__xs"]
        );
    }

    fn names_of(s: Source) -> Vec<String> {
        s.names_read().into_iter().collect()
    }

    /// A bare name a range's bound or step reads is a name the source
    /// reads, as the placeholder is, alone and in an expression.
    #[test]
    fn a_range_reads_the_bare_names_of_its_operands() {
        let names = |expr: &str| {
            Source::Generator {
                expr: expr.into(),
                cardinality_hint: None,
            }
            .names_read()
            .into_iter()
            .collect::<Vec<_>>()
        };
        assert_eq!(names("0..b"), ["b"]);
        assert_eq!(names("0..{b}"), ["b"]);
        assert_eq!(names("lo..=hi step s"), ["hi", "lo", "s"]);
        assert_eq!(names("1..(2 * k)"), ["k"]);
        assert_eq!(names("1..(2 * {k}) step n"), ["k", "n"]);
        assert_eq!(names("0..f(x, 1)"), ["x"]);
        assert_eq!(names("0..10"), Vec::<String>::new());
    }

    /// A composed name reads its leaves, and the cursor form reads the
    /// cursor's extent; every other source reads what it references.
    #[test]
    fn names_read_are_the_leaves_of_a_composition_and_a_cursor_extent() {
        let names = |s: Source| s.names_read().into_iter().collect::<Vec<_>>();
        assert_eq!(
            names(Source::WorkloadParamList {
                name: "k_{k}_limits".into(),
                len_hint: None,
            }),
            ["k"]
        );
        assert_eq!(
            names(Source::WorkloadParamList {
                name: "k_values".into(),
                len_hint: None,
            }),
            ["k_values"]
        );
        assert_eq!(
            names(Source::Generator {
                expr: " all( row ) ".into(),
                cardinality_hint: None,
            }),
            ["__cursor_extent_row_end", "__cursor_extent_row_start"]
        );
        assert_eq!(
            names(Source::Generator {
                expr: "pow2({n})".into(),
                cardinality_hint: None,
            }),
            ["n"]
        );
        assert_eq!(
            names(Source::Generator {
                expr: " rows.partitions ".into(),
                cardinality_hint: None,
            }),
            ["rows__partitions"]
        );
        assert_eq!(
            whole_projection("q.cursor.idx").map(|p| (p.base.clone(), p.path.clone(), p.wire())),
            Some(("q".into(), "cursor.idx".into(), "q__cursor__idx".into()))
        );
        for not_one in ["1.5", "a..b", "a.", ".b", "f(a.b)", "a.b + 1", "rows"] {
            assert_eq!(whole_projection(not_one), None, "{not_one}");
        }
        let inner = Source::Generator {
            expr: "subdivide(rows.cursor, 4)".into(),
            cardinality_hint: None,
        };
        assert_eq!(inner.projection(), None);
        assert_eq!(
            inner
                .inner_projections()
                .iter()
                .map(|p| p.dotted())
                .collect::<Vec<_>>(),
            ["rows.cursor"]
        );
        assert_eq!(all_cursor_argument("all(1)"), None);
        assert_eq!(all_cursor_argument("all(a, b)"), None);
        for extent in cursor_extent_names("row") {
            assert_eq!(cursor_of_extent_name(&extent), Some("row"));
        }
        assert_eq!(cursor_of_extent_name("row"), None);
    }

    #[test]
    fn literal_cardinality_is_list_length() {
        let s = Source::Literal {
            values: vec![
                LiteralValue::Int(1),
                LiteralValue::Int(2),
                LiteralValue::Int(3),
            ],
        };
        assert!(matches!(s.cardinality(), CardinalityClass::Bounded(3)));
    }

    /// An integer has one literal form, `Int` up to `i64::MAX` and
    /// `UInt` above, and its serialized form reads back as that form.
    #[test]
    fn an_unsigned_literal_keeps_its_value_through_serde() {
        assert_eq!(
            LiteralValue::unsigned(i64::MAX as u64),
            LiteralValue::Int(i64::MAX)
        );
        assert_eq!(
            LiteralValue::unsigned(u64::MAX),
            LiteralValue::UInt(u64::MAX)
        );
        for v in [
            LiteralValue::Int(-3),
            LiteralValue::Int(i64::MAX),
            LiteralValue::UInt(1 << 63),
            LiteralValue::UInt(u64::MAX),
        ] {
            let json = serde_json::to_string(&v).unwrap();
            let back: LiteralValue = serde_json::from_str(&json).unwrap();
            assert_eq!(back, v, "{json}");
        }
    }

    #[test]
    fn int_range_step_1() {
        let s = Source::IntRange {
            lo: 1,
            hi: 10,
            step: 1,
        };
        assert!(matches!(s.cardinality(), CardinalityClass::Bounded(9)));
    }

    #[test]
    fn int_range_with_step() {
        let s = Source::IntRange {
            lo: 0,
            hi: 10,
            step: 2,
        };
        // 0,2,4,6,8 = 5 values
        assert!(matches!(s.cardinality(), CardinalityClass::Bounded(5)));
    }

    #[test]
    fn int_range_empty() {
        let s = Source::IntRange {
            lo: 5,
            hi: 5,
            step: 1,
        };
        assert!(matches!(s.cardinality(), CardinalityClass::Bounded(0)));
    }

    #[test]
    fn generator_without_hint_is_unbounded() {
        let s = Source::Generator {
            expr: "live_query()".into(),
            cardinality_hint: None,
        };
        assert!(matches!(s.cardinality(), CardinalityClass::Unbounded));
    }

    #[test]
    fn generator_with_hint_is_bounded() {
        let s = Source::Generator {
            expr: "first_100()".into(),
            cardinality_hint: Some(100),
        };
        assert!(matches!(s.cardinality(), CardinalityClass::Bounded(100)));
    }

    #[test]
    fn continuous_interval_produces_continuous_class() {
        let s = Source::ContinuousInterval {
            interval: Interval::closed(0.0, 1.0),
            measure: ProductMeasure::Uniform,
        };
        match s.cardinality() {
            CardinalityClass::Continuous { intervals, measure } => {
                assert_eq!(intervals.len(), 1);
                assert!(matches!(measure, ProductMeasure::Uniform));
            }
            other => panic!("expected Continuous, got {other:?}"),
        }
        assert!(s.is_continuous());
        assert!(!s.is_discrete());
    }

    #[test]
    fn distribution_source_classification() {
        let s = Source::Distribution {
            distribution: MeasureName::Normal,
            support: Interval {
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
                lo_open: true,
                hi_open: true,
            },
            params: vec![0.0, 1.0],
        };
        assert!(s.is_continuous());
        match s.cardinality() {
            CardinalityClass::Continuous {
                measure: ProductMeasure::Named(MeasureName::Normal),
                ..
            } => {}
            other => panic!("expected Continuous with Named(Normal), got {other:?}"),
        }
    }
}

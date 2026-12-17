// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Source-string grammar parser — turns the user-facing
//! source expression (e.g. `"1..10"`, `"[a, b, c]"`,
//! `"fib(8)"`) into a typed [`Source`] value.
//!
//! comprehension_forms.md §3.1 specifies the source forms, and
//! the parsing lives here so every polydat consumer shares one
//! source-grammar implementation.
//!
//! Recognized forms:
//!
//! | Source text | Produces |
//! |---|---|
//! | `1..10` | `IntRange { lo: 1, hi: 10, step: 1 }` |
//! | `1..=10` | `IntRange { lo: 1, hi: 11, step: 1 }` (inclusive end) |
//! | `1..10 step 2` | `IntRange { lo: 1, hi: 10, step: 2 }` |
//! | `[a, b, c]` | `Literal { values: [Str, Str, Str] }` |
//! | `[1, 2, 3]` | `Literal { values: [Int, Int, Int] }` |
//! | `[1.0, 2.5]` | `Literal { values: [Float, Float] }` |
//! | `[true, false]` | `Literal { values: [Bool, Bool] }` |
//! | `{name}` | `WorkloadParamList { name: "name", len_hint: None }` |
//! | `fib(8)` (or any `ident(...)`) | `Generator { expr, cardinality_hint: None }` |
//! | `0.0..1.0` | `ContinuousInterval { interval, measure: Uniform }` |
//! | `normal(0, 1)` | `Distribution { Normal, support: the measure's own, params }` |
//! | `exponential(1) on 0.0..1.0` | `Distribution { Exponential, support: the interval, params }` |
//!
//! Any other text is a `Generator` expression the runtime
//! evaluates; `SourceParseError::Unrecognized` is not produced by
//! this path.

use crate::comprehension::cardinality::{Interval, MeasureName, ProductMeasure};
use crate::comprehension::scan::{scan, unescape, whole_string};
use crate::comprehension::source::{LiteralValue, Source};

/// Parse a source-expression string into a typed [`Source`].
pub fn parse_source(text: &str) -> Result<Source, SourceParseError> {
    let trimmed = text.trim();

    // Workload-param reference: `{name}` — accepts both the
    // simple form (`{foo}`) and the dynamic form
    // (`{a_{b}_c}`). Dynamic placeholders surface as the
    // outer name with `_` separators; the runtime interpolator
    // resolves the nesting before lookup.
    if let Some(name) = strip_curly(trimmed) {
        return Ok(Source::WorkloadParamList {
            name,
            len_hint: None,
        });
    }
    if let Some(dyn_text) = strip_dynamic_curly(trimmed) {
        return Ok(Source::WorkloadParamList {
            name: dyn_text,
            len_hint: None,
        });
    }

    // String comprehension (comprehension_forms.md §3.1.3): a wholly-quoted string in
    // source position. Quote-kind selects the iteration interior:
    //   - double `"…"` → iterable: token-strip (comma/semicolon/
    //     whitespace; colons etc. retained) into a literal list.
    //   - single `'…'` → atomic: one whole-string element.
    // (Outside the source slot a quoted token is a plain string
    // literal; this branch only runs because we're parsing a
    // comprehension source.)
    // A quoted string that holds a placeholder is read at run time,
    // where the placeholder substitutes text inside the quotes before
    // the quote kind is applied (§3.1.3): `'table_{region}'`. So is
    // one that holds an escaped brace, which is written there as the
    // brace: `'a_\{b\}'` is the string `a_{b}`.
    if quoted_with_placeholder(trimmed) {
        return Ok(Source::Generator {
            expr: trimmed.to_string(),
            cardinality_hint: None,
        });
    }
    // One string literal and nothing else, read by the one rule of
    // `comprehension::scan`: `"a", "b"` is two strings, a list, and
    // `"x\"y"` is one string holding a quote.
    if let Some((quote, body)) = whole_string(trimmed) {
        let inner = unescape(body, quote);
        if quote == '"' {
            let values = super::super::source::split_string_comprehension(&inner)
                .into_iter()
                .map(|token| parse_literal_value(token, false))
                .collect::<Result<_, _>>()?;
            return Ok(Source::Literal { values });
        }
        return Ok(Source::Literal {
            values: vec![LiteralValue::String(inner)],
        });
    }

    // List comprehension sugar `[…]` (comprehension_forms.md §3.1.3, §3.1.4).
    //   - Pure-literal list (numbers / bools / quoted strings,
    //     no spread, no bare references) → `Source::Literal`,
    //     baked at parse time with a static cardinality (the
    //     historical fast path, unchanged).
    //   - Otherwise — any bare-identifier *reference* element or
    //     a `…`/`...` spread — defers to `Source::Generator`
    //     carrying the bracket text verbatim, so the runtime
    //     evaluator (`eval::try_eval_bracket_list`) resolves each
    //     element against the kernel and applies spread peeling.
    if trimmed.ends_with(']') && scan(trimmed).is_one_group('[') {
        let inner = &trimmed[1..trimmed.len() - 1];
        if has_empty_element(inner) {
            return Err(SourceParseError::EmptyElement(trimmed.to_string()));
        }
        if bracket_is_pure_literal(inner) {
            return parse_literal_list(inner);
        }
        return Ok(Source::Generator {
            expr: trimmed.to_string(),
            cardinality_hint: None,
        });
    }

    // A named continuous measure (comprehension_forms.md §3.1,
    // §10.7.5): `normal(0, 1)`, and
    // `normal(0, 1) on 0.0..1.0` for the measure restricted to an
    // interval. Before the range and call branches, which would read
    // the interval alone or take the call for a generator.
    if let Some(result) = parse_distribution(trimmed) {
        return result;
    }

    // Range: contains `..` and starts with a number-ish.
    if let Some(idx) = find_top_level(trimmed, "..") {
        return match parse_range(trimmed, idx) {
            // A range whose bounds are not numeric literals, such as
            // `1..(2 * {k})` or `0..{n}`, is evaluated at run time,
            // when what its bounds read is bound (§3.1). A range with
            // an endpoint missing is not a range.
            Err(SourceParseError::InvalidRange(_)) if range_has_both_ends(trimmed, idx) => {
                Ok(Source::Generator {
                    expr: trimmed.to_string(),
                    cardinality_hint: None,
                })
            }
            other => other,
        };
    }

    // Function-call shape: `ident(...)` → Generator
    if looks_like_function_call(trimmed) {
        return Ok(Source::Generator {
            expr: trimmed.to_string(),
            cardinality_hint: None,
        });
    }

    // Bare scalar literal: `10`, `"hello"`, `true`, `3.14` →
    // single-element Literal: `k in 10` dispenses exactly one
    // tuple.
    if let Some(value) = try_parse_bare_scalar(trimmed) {
        return Ok(Source::Literal {
            values: vec![value?],
        });
    }

    // Bare comma-separated list: `k in 1,2,3` and `y in a,b,c`
    // without brackets are a Literal list (the bare label list of
    // comprehension_forms.md §3.1.4). The check is conservative:
    // require a top-level comma and that no element contains
    // syntax that would suggest a more complex expression
    // (parens, brackets, braces, operators).
    // An unbracketed list of literals, some of them quoted strings,
    // `"x", "y"`, is the same list bracketed: each element is a
    // literal, read as one by the one rule for strings, so a comma or a
    // keyword inside a string is part of it.
    if has_empty_element(trimmed) {
        return Err(SourceParseError::EmptyElement(trimmed.to_string()));
    }
    if trimmed.contains(',')
        && (looks_like_bare_value_list(trimmed)
            || (list_elements(trimmed).len() > 1 && bracket_is_pure_literal(trimmed)))
    {
        return parse_literal_list(trimmed);
    }

    // Fallback: a Generator expression. Any other expression text
    // (e.g. `pre_{outer}`, `mod_in(cycle, p)`, `range(0, {n})`) is
    // resolved by the runtime evaluator via the Polydat Kernel
    // chain; its cardinality is unknown here
    // (cardinality_hint=None), and it renders back verbatim.
    Ok(Source::Generator {
        expr: trimmed.to_string(),
        cardinality_hint: None,
    })
}

/// Whether `text` is one wholly quoted string, of either quote kind,
/// that holds an unescaped `{`, a placeholder to substitute, or an
/// escaped brace (`\{`, `\}`), which the run time writes as the brace.
fn quoted_with_placeholder(text: &str) -> bool {
    let Some((_, inner)) = whole_string(text) else {
        return false;
    };
    let bytes = inner.as_bytes();
    (0..bytes.len()).any(|i| {
        let escaped = i > 0 && bytes[i - 1] == b'\\';
        (bytes[i] == b'{' && !escaped) || (matches!(bytes[i], b'{' | b'}') && escaped)
    })
}

/// A named continuous measure written as a source: `normal(0, 1)`
/// draws from the measure's own support, and `normal(0, 1) on
/// 0.0..1.0` restricts it to the interval. `None` when the text
/// names no measure, so the caller reads it as something else.
///
/// The arguments are the measure's parameters in the order
/// [`MeasureName::parameter_names`] gives; none means the standard
/// ones. A name from the closed set with arguments that are not its
/// own is an error, not a fall-through: `normal(1)` is a mistake to
/// report, never a generator call.
///
/// A measure is always a call. A bare measure name before `on` can be
/// nothing else, so `normal on 0.0..1.0` is the error that says to
/// write the call. A bare name alone is not decided here, because it
/// is also how a clause names a wire of the enclosing scope
/// ([`bare_measure_name`]).
fn parse_distribution(text: &str) -> Option<Result<Source, SourceParseError>> {
    let (call, support_text) = match split_on_keyword(text, " on ") {
        Some((call, rest)) => (call, Some(rest)),
        None => (text, None),
    };
    if support_text.is_some()
        && let Some(measure) = bare_measure_name(call)
    {
        return Some(Err(SourceParseError::BareMeasure { measure }));
    }
    let (name, args) = split_call(call)?;
    let measure = MeasureName::from_text(name)?;
    Some(build_distribution(text, measure, args, support_text))
}

/// The measure source `text` denotes, or the error its arguments or
/// its interval earn.
fn build_distribution(
    text: &str,
    measure: MeasureName,
    args: &str,
    support_text: Option<&str>,
) -> Result<Source, SourceParseError> {
    let invalid = || SourceParseError::InvalidRange(text.to_string());
    // Every way the arguments can be wrong is one error, which names
    // the measure and the parameters it takes.
    let arguments = || SourceParseError::MeasureArguments {
        measure,
        found: args.trim().to_string(),
    };
    let mut params = Vec::new();
    for arg in args.split(',') {
        let arg = arg.trim();
        if arg.is_empty() {
            if params.is_empty() && args.trim().is_empty() {
                break;
            }
            return Err(arguments());
        }
        params.push(arg.parse::<f64>().map_err(|_| arguments())?);
    }
    // A parameter outside its domain is its own error, naming the
    // measure, the parameter, its domain and the value.
    if params.len() == measure.parameter_names().len()
        && let Some(out) = measure.parameter_out_of_domain(&params)
    {
        return Err(SourceParseError::MeasureParameterDomain(out));
    }
    let params = measure.resolve_params(&params).map_err(|_| arguments())?;
    let support = match support_text {
        None => measure.support(&params),
        Some(interval_text) => match parse_range_text(interval_text)? {
            Source::ContinuousInterval { interval, .. } => interval,
            _ => return Err(invalid()),
        },
    };
    Ok(Source::Distribution {
        distribution: measure,
        support,
        params,
    })
}

/// The measure `text` names when it is a measure's name and nothing
/// else: `uniform01`, `normal`. A measure is always written as a call
/// (polydat_grammar.md §16.2), so this text is not a measure source.
/// [`parse_source`] reads it as it reads any bare name, a wire of the
/// enclosing scope evaluated when the traversal opens, because a
/// program may have a wire of that name. Where the surrounding
/// comprehension shows the name can only have been meant as the
/// measure, the caller reports [`SourceParseError::BareMeasure`].
pub(crate) fn bare_measure_name(text: &str) -> Option<MeasureName> {
    MeasureName::from_text(text.trim())
}

/// `name(args)` split into its head and its argument text, or `None`
/// when the text is not one call and nothing else.
fn split_call(text: &str) -> Option<(&str, &str)> {
    let text = text.trim();
    let open = text.find('(')?;
    let inner = text.strip_suffix(')')?;
    let name = text[..open].trim();
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    Some((name, &inner[open + 1..]))
}

/// Split `text` at `keyword` outside any bracket or string literal,
/// the way a measure's interval is written after its call. The scan
/// is [`scan`]'s, whose positions are character boundaries, so text of
/// any characters splits without a panic.
fn split_on_keyword<'a>(text: &'a str, keyword: &str) -> Option<(&'a str, &'a str)> {
    let i = scan(text).find_top_level(keyword)?;
    Some((&text[..i], &text[i + keyword.len()..]))
}

/// Conservative bare-comma-list detector. The form
/// `k in 1,2,3` (no brackets) is a literal list; this matches
/// it without misclassifying expression-like text. Same shape
/// as `looks_like_literal_list` in
/// `polydat::iteration::comprehension::eval`.
fn looks_like_bare_value_list(text: &str) -> bool {
    // Each element is one word (comprehension_forms.md §3.1.4): `j in`
    // and `#for k in b` are no words, and a list of them is no list.
    let words = text
        .split(',')
        .all(|element| !element.trim().contains(char::is_whitespace));
    words
        && !text.chars().any(|c| {
            matches!(
                c,
                '(' | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '\''
                    | '"'
                    | '+'
                    | '*'
                    | '/'
                    | '%'
                    | '='
                    | '<'
                    | '>'
                    | '!'
                    | '&'
                    | '|'
                    | '~'
                    | '^'
                    | '?'
                    | '#'
            )
        })
}

/// Detect dynamic-placeholder text like `{a_{b}_c}` (nested
/// braces). Returns the contained text as the name; the runtime
/// interpolator handles the nesting at lookup time. The brace that opens
/// the text closes at its end, so `{a}..{b}`, two placeholders, is no
/// placeholder.
fn strip_dynamic_curly(s: &str) -> Option<String> {
    let s = s.trim();
    if !scan(s).is_one_group('{') {
        return None;
    }
    let inner = &s[1..s.len() - 1];
    // Must contain at least one nested `{` — distinguishes
    // dynamic from the simple `{name}` form `strip_curly`
    // already handled.
    if !inner.contains('{') {
        return None;
    }
    Some(inner.to_string())
}

/// Parse a comma-separated literal list, each element read by
/// [`parse_literal_value`]: a number by the expression lexer's rules, a
/// quoted string, a bool, and any other word as the string it is. The
/// element type the values share is the typing's to decide
/// ([`LiteralValue::list_kind`]).
fn parse_literal_list(inner: &str) -> Result<Source, SourceParseError> {
    let values: Vec<LiteralValue> = list_elements(inner)
        .into_iter()
        .map(|s| parse_literal_value(s, true))
        .collect::<Result<_, _>>()?;
    Ok(Source::Literal { values })
}

/// Whether a list's inside, split at its commas outside every bracket
/// and string literal ([`scan`]), has an element that is empty: a comma
/// first, last or after another. The inside of `[]`, empty, has none,
/// and text with no comma outside its brackets is one element.
fn has_empty_element(inner: &str) -> bool {
    if inner.trim().is_empty() {
        return false;
    }
    let parts = scan(inner).split_top_level(',');
    parts.len() > 1 && parts.iter().any(|part| part.trim().is_empty())
}

/// The elements of a list's inside, split at its commas outside every
/// bracket and string literal ([`scan`]), trimmed, empty ones dropped
/// (a source with one is refused before, [`has_empty_element`]).
fn list_elements(inner: &str) -> Vec<&str> {
    scan(inner)
        .split_top_level(',')
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

/// True when every element of a bracket list is a pure literal
/// (a number as the expression lexer reads one, a bool, or one string
/// literal) and there is no spread (`…`/`...`). Such lists bake to
/// `Source::Literal` at parse time. A bare-identifier element (a
/// reference) or a spread makes the list eval-time
/// (`Source::Generator`) (comprehension_forms.md §3.1.4).
fn bracket_is_pure_literal(inner: &str) -> bool {
    let elems = list_elements(inner);
    if elems.is_empty() {
        return true; // `[]` is a (degenerate) literal list
    }
    elems.iter().all(|e| {
        if e.ends_with('…') || e.ends_with("...") {
            return false; // spread → eval-time
        }
        e.eq_ignore_ascii_case("true")
            || e.eq_ignore_ascii_case("false")
            || whole_string(e).is_some()
            || read_number(e).is_some()
    })
}

/// The number `text` is, read by the expression lexer's rules
/// (polydat_grammar.md §2.3), when it is one number literal and
/// nothing else, a leading `-` allowed: `1`, `0x10`, `1K`, `2Mi`,
/// `1.5`, `1e3`, `5m` (`0.005`), `-1`. So a source list reads `0x10`
/// and `1K` as the numbers an expression reads, not as words.
///
/// An integer is [`LiteralValue::unsigned`] of its value, and a
/// negated one the signed integer an expression's `-1` is,
/// `LiteralValue::Int(-1)`; a negated integer `i64` does not hold
/// (`-9223372036854775809`) and a literal the lexer refuses (`0x`
/// past `u64`, an SI product past `u64`) are `Some(Err)`, which the
/// source refuses rather than reading the text as a word. `None` for
/// text that is not one number, which a bare list reads as a word.
pub fn read_number(text: &str) -> Option<Result<LiteralValue, String>> {
    let text = text.trim();
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest.trim_start()),
        None => (false, text),
    };
    if !digits.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let tokens = match crate::lexer::lex(digits) {
        Ok(tokens) => tokens,
        Err(e) => return Some(Err(format!("`{text}`: {e}"))),
    };
    let kind = match tokens.as_slice() {
        [one] => &one.kind,
        [one, eof] if eof.kind == crate::lexer::TokenKind::Eof => &one.kind,
        _ => return None,
    };
    Some(match (kind, negative) {
        (crate::lexer::TokenKind::IntLit(n), false) => Ok(LiteralValue::unsigned(*n)),
        (crate::lexer::TokenKind::IntLit(n), true) => 0i64
            .checked_sub_unsigned(*n)
            .map(LiteralValue::Int)
            .ok_or_else(|| format!("`{text}` is below the least i64, {}", i64::MIN)),
        (crate::lexer::TokenKind::FloatLit(f), false) => Ok(LiteralValue::Float(*f)),
        (crate::lexer::TokenKind::FloatLit(f), true) => Ok(LiteralValue::Float(-*f)),
        _ => return None,
    })
}

/// The literal value of one element's text. With `read_quotes`, an
/// element that is one string literal is the string it denotes, its
/// escapes read ([`unescape`]), and a number is read by the expression
/// lexer's rules ([`read_number`]); without it, as for a token of a
/// string comprehension, a quote is a character like any other and a
/// token is a number only in decimal, as the run time strips a string
/// into its tokens.
fn parse_literal_value(s: &str, read_quotes: bool) -> Result<LiteralValue, SourceParseError> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("true") {
        return Ok(LiteralValue::Bool(true));
    }
    if s.eq_ignore_ascii_case("false") {
        return Ok(LiteralValue::Bool(false));
    }
    if read_quotes {
        if let Some((quote, body)) = whole_string(s) {
            return Ok(LiteralValue::String(unescape(body, quote)));
        }
        if let Some(number) = read_number(s) {
            return number.map_err(SourceParseError::InvalidLiteral);
        }
        return Ok(LiteralValue::String(s.to_string()));
    }
    // A token of a string comprehension.
    if let Ok(n) = s.parse::<i64>() {
        return Ok(LiteralValue::Int(n));
    }
    if let Ok(n) = s.parse::<u64>() {
        return Ok(LiteralValue::UInt(n));
    }
    if let Ok(f) = s.parse::<f64>() {
        return Ok(LiteralValue::Float(f));
    }
    Ok(LiteralValue::String(s.to_string()))
}

/// Parse a range expression starting at `dotdot_idx` (the
/// position of `..`).
fn parse_range_text(text: &str) -> Result<Source, SourceParseError> {
    let text = text.trim();
    match find_top_level(text, "..") {
        Some(idx) => parse_range(text, idx),
        None => Err(SourceParseError::InvalidRange(text.to_string())),
    }
}

/// Whether the range text has something on both sides of its first
/// `..`, the `=` of an inclusive end aside.
fn range_has_both_ends(text: &str, dotdot_idx: usize) -> bool {
    let after = &text[dotdot_idx + 2..];
    let after = after.strip_prefix('=').unwrap_or(after);
    !text[..dotdot_idx].trim().is_empty() && !after.trim().is_empty()
}

fn parse_range(text: &str, dotdot_idx: usize) -> Result<Source, SourceParseError> {
    let lo_str = text[..dotdot_idx].trim();
    let after = &text[dotdot_idx + 2..];

    // `..=` inclusive form
    let (inclusive_end, after) = if let Some(rest) = after.strip_prefix('=') {
        (true, rest)
    } else {
        (false, after)
    };

    // Optional ` step N` suffix or the three-segment form
    // `..N` (e.g. `1..10..2`, `1..=10..2`). Both are step
    // suffixes. Check ` step ` first since it's the documented
    // form.
    let (rhs, step_text) = if let Some(step_pos) = after.find(" step ") {
        (after[..step_pos].trim(), Some(after[step_pos + 6..].trim()))
    } else if let Some(step_pos) = after.find("..") {
        // The `lo..hi..step` shape: the second `..` is
        // the step separator.
        (after[..step_pos].trim(), Some(after[step_pos + 2..].trim()))
    } else {
        (after.trim(), None)
    };
    let invalid = || SourceParseError::InvalidRange(text.to_string());
    // Each bound and the step is a number as an expression reads it
    // (`0xA`, `1K`, `-2`), or the range is not one of literals.
    let number = |t: &str| match read_number(t) {
        Some(Ok(n)) => Ok(n),
        Some(Err(e)) => Err(SourceParseError::InvalidLiteral(e)),
        None => Err(invalid()),
    };
    // A step of zero never reaches the end: refused, as a division by
    // a zero constant is, whether the bounds are literals or are
    // computed when the traversal opens.
    if let Some(Some(Ok(LiteralValue::Int(0)))) = step_text.map(read_number) {
        return Err(SourceParseError::ZeroStep(text.to_string()));
    }
    if let Some(Some(Ok(LiteralValue::Float(f)))) = step_text.map(read_number)
        && f == 0.0
    {
        return Err(SourceParseError::ZeroStep(text.to_string()));
    }
    let lo = number(lo_str)?;
    let hi = number(rhs)?;
    let step = step_text.map(number).transpose()?;

    match (lo, hi, step) {
        // Integer bounds and step: an integer range. A step that runs
        // away from the end yields nothing, and a negative step walks
        // down; an inclusive end is one step's direction past it.
        (
            LiteralValue::Int(lo),
            LiteralValue::Int(hi),
            step @ (None | Some(LiteralValue::Int(_))),
        ) => {
            let step = match step {
                Some(LiteralValue::Int(s)) => s,
                _ => 1,
            };
            let hi = if inclusive_end {
                hi.checked_add(step.signum()).ok_or_else(invalid)?
            } else {
                hi
            };
            Ok(Source::IntRange { lo, hi, step })
        }
        // Float bounds and no step: a continuous interval.
        (lo @ (LiteralValue::Int(_) | LiteralValue::Float(_)), hi, None)
            if matches!(hi, LiteralValue::Int(_) | LiteralValue::Float(_))
                && (matches!(lo, LiteralValue::Float(_))
                    || matches!(hi, LiteralValue::Float(_))) =>
        {
            let as_f64 = |v: &LiteralValue| match v {
                LiteralValue::Int(n) => *n as f64,
                LiteralValue::Float(f) => *f,
                _ => unreachable!("matched as a number"),
            };
            Ok(Source::ContinuousInterval {
                interval: Interval {
                    lo: as_f64(&lo),
                    hi: as_f64(&hi),
                    lo_open: false,
                    hi_open: !inclusive_end,
                },
                measure: ProductMeasure::Uniform,
            })
        }
        // Anything else (a bound past `i64`, a float step) is the
        // range the run time evaluates.
        _ => Err(invalid()),
    }
}

fn strip_curly(s: &str) -> Option<String> {
    let s = s.trim();
    if s.starts_with('{') && s.ends_with('}') {
        let inner = &s[1..s.len() - 1];
        let trimmed = inner.trim();
        if !trimmed.is_empty() && trimmed.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return Some(trimmed.to_string());
        }
    }
    None
}

/// Try to parse `s` as a bare scalar literal — int, float,
/// bool, or quoted string. Returns `None` if `s` is not a
/// well-formed scalar (e.g., a bare identifier without
/// quotes); bare identifiers ambiguously could be names rather
/// than string literals, so we don't accept them here.
fn try_parse_bare_scalar(s: &str) -> Option<Result<LiteralValue, SourceParseError>> {
    if s.eq_ignore_ascii_case("true") {
        return Some(Ok(LiteralValue::Bool(true)));
    }
    if s.eq_ignore_ascii_case("false") {
        return Some(Ok(LiteralValue::Bool(false)));
    }
    if let Some((quote, body)) = whole_string(s) {
        return Some(Ok(LiteralValue::String(unescape(body, quote))));
    }
    read_number(s).map(|n| n.map_err(SourceParseError::InvalidLiteral))
}

fn looks_like_function_call(s: &str) -> bool {
    let Some(open) = s.find('(') else {
        return false;
    };
    if !s.ends_with(')') {
        return false;
    }
    let name = &s[..open];
    !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_')
}

/// Find the first occurrence of `needle` outside every bracket and
/// string literal ([`scan`]).
fn find_top_level(s: &str, needle: &str) -> Option<usize> {
    scan(s).find_top_level(needle)
}

/// Errors that can arise during source-string parsing.
#[derive(Debug, Clone, PartialEq)]
pub enum SourceParseError {
    /// The source text doesn't match any recognized shape.
    Unrecognized(String),
    /// A range expression couldn't be parsed (bad endpoint
    /// types, malformed step suffix, etc.).
    InvalidRange(String),
    /// A range written with a step of zero (`1..4 step 0`, `1..4..0`),
    /// which never reaches its end. The range's text.
    ZeroStep(String),
    /// A number the expression lexer refuses, or a negated integer
    /// below the least `i64`: what was written, and why.
    InvalidLiteral(String),
    /// A measure's name written without its call, where only the
    /// measure can have been meant: before `on`, or under an order
    /// that samples, which a bare name's wire cannot feed.
    BareMeasure {
        /// The measure named.
        measure: MeasureName,
    },
    /// A measure called with arguments that are not its parameters:
    /// the wrong number of them, or one that is not a finite number.
    MeasureArguments {
        /// The measure called.
        measure: MeasureName,
        /// The argument text between the parentheses, as written.
        found: String,
    },
    /// A measure called with a parameter outside its domain
    /// (`exponential(-2)`, `normal(0, 0)`), naming the measure, the
    /// parameter, its domain and the value.
    MeasureParameterDomain(crate::comprehension::cardinality::ParameterOutOfDomain),
    /// A list, bracketed or bare, with an element that is empty: a
    /// comma before its first element (`[, 5]`), after its last
    /// (`[5,]`) or after another (`[1,, 2]`). The list as written.
    EmptyElement(String),
}

/// How a measure's call is written: `normal()` for the standard
/// measure and `normal(mean, stddev)` with its parameters, or the one
/// form `uniform01()` for a measure that has none.
fn measure_call_forms(measure: MeasureName) -> String {
    let name = measure.text();
    let parameters = measure.parameter_names();
    if parameters.is_empty() {
        format!("`{name}()`")
    } else {
        format!(
            "`{name}()` for the standard measure or `{name}({})`",
            parameters.join(", ")
        )
    }
}

impl std::fmt::Display for SourceParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SourceParseError::BareMeasure { measure } => write!(
                f,
                "`{}` is the name of a measure, and a measure is written as a call: \
                 write {}",
                measure.text(),
                measure_call_forms(*measure)
            ),
            SourceParseError::MeasureArguments { measure, found } => {
                let name = measure.text();
                let parameters = measure.parameter_names();
                match parameters.len() {
                    0 => write!(f, "the measure `{name}` takes no parameters")?,
                    1 => write!(
                        f,
                        "the measure `{name}` takes 1 parameter ({}), a finite number",
                        parameters[0]
                    )?,
                    n => write!(
                        f,
                        "the measure `{name}` takes {n} parameters ({}), each a finite number",
                        parameters.join(", ")
                    )?,
                }
                write!(
                    f,
                    "; found `{name}({found})`. Write {}",
                    measure_call_forms(*measure)
                )
            }
            SourceParseError::Unrecognized(s) => {
                write!(f, "unrecognized source expression: {s:?}")
            }
            SourceParseError::InvalidRange(s) => {
                write!(f, "invalid range expression: {s:?}")
            }
            SourceParseError::ZeroStep(s) => write!(
                f,
                "the range `{s}` has a step of 0, which never reaches its end; \
                 a step is a nonzero number"
            ),
            SourceParseError::InvalidLiteral(s) => write!(f, "invalid number literal {s}"),
            SourceParseError::EmptyElement(list) => write!(
                f,
                "the list `{list}` has an empty element; {}",
                crate::parser::LIST_RULE
            ),
            SourceParseError::MeasureParameterDomain(out) => write!(f, "{out}"),
        }
    }
}

impl std::error::Error for SourceParseError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_range_exclusive() {
        let s = parse_source("1..10").unwrap();
        assert!(matches!(
            s,
            Source::IntRange {
                lo: 1,
                hi: 10,
                step: 1
            }
        ));
    }

    /// A placeholder at each end of a range is a range with computed
    /// bounds, not one composed placeholder, and a composed name is
    /// still one.
    #[test]
    fn placeholders_at_both_ends_are_a_range() {
        for text in ["{lo}..{hi}", "{lo}..={hi}", "{lo}..{hi}..{s}", "lo..hi"] {
            assert_eq!(
                parse_source(text).unwrap(),
                Source::Generator {
                    expr: text.into(),
                    cardinality_hint: None,
                },
                "{text}"
            );
        }
        assert_eq!(
            parse_source("{a_{b}_c}").unwrap(),
            Source::WorkloadParamList {
                name: "a_{b}_c".into(),
                len_hint: None,
            }
        );
    }

    #[test]
    fn double_quoted_source_is_string_comprehension_striped() {
        // comprehension_forms.md §3.1.3: double-quoted source → token-strip.
        let s = parse_source(r#""rerank_def, rerank_1x, rerank_2x""#).unwrap();
        match s {
            Source::Literal { values } => {
                assert_eq!(
                    values,
                    vec![
                        LiteralValue::String("rerank_def".into()),
                        LiteralValue::String("rerank_1x".into()),
                        LiteralValue::String("rerank_2x".into()),
                    ]
                );
            }
            other => panic!("expected striped Literal, got {other:?}"),
        }
    }

    #[test]
    fn single_quoted_source_is_atomic() {
        // comprehension_forms.md §3.1.3: single-quoted source → one whole element.
        let s = parse_source("'rerank_def, rerank_1x'").unwrap();
        match s {
            Source::Literal { values } => {
                assert_eq!(
                    values,
                    vec![LiteralValue::String("rerank_def, rerank_1x".into())]
                );
            }
            other => panic!("expected atomic Literal, got {other:?}"),
        }
    }

    #[test]
    fn int_range_inclusive() {
        let s = parse_source("1..=10").unwrap();
        assert!(matches!(
            s,
            Source::IntRange {
                lo: 1,
                hi: 11,
                step: 1
            }
        ));
    }

    #[test]
    fn int_range_with_step() {
        let s = parse_source("0..100 step 10").unwrap();
        assert!(matches!(
            s,
            Source::IntRange {
                lo: 0,
                hi: 100,
                step: 10
            }
        ));
    }

    #[test]
    fn literal_int_list() {
        let s = parse_source("[1, 2, 3]").unwrap();
        match s {
            Source::Literal { values } => {
                assert_eq!(values.len(), 3);
                assert_eq!(values[0], LiteralValue::Int(1));
                assert_eq!(values[2], LiteralValue::Int(3));
            }
            other => panic!("expected Literal, got {other:?}"),
        }
    }

    #[test]
    fn bracket_bare_words_are_references_not_strings() {
        // comprehension_forms.md §3.1.4: bare-word bracket elements are wire
        // *references*, not string literals — so the list defers
        // to a Generator (resolved at eval time) rather than
        // baking `["a","b","c"]`. To get string literals, quote
        // them (see `literal_quoted_strings`).
        let s = parse_source("[a, b, c]").unwrap();
        match s {
            Source::Generator { expr, .. } => assert_eq!(expr, "[a, b, c]"),
            other => panic!("expected deferred Generator, got {other:?}"),
        }
    }

    #[test]
    fn bracket_with_spread_defers_to_generator() {
        let s = parse_source("[xs…]").unwrap();
        assert!(
            matches!(s, Source::Generator { .. }),
            "spread list must defer: {s:?}"
        );
    }

    #[test]
    fn literal_quoted_strings() {
        let s = parse_source(r#"["hello", "world"]"#).unwrap();
        match s {
            Source::Literal { values } => {
                assert_eq!(values[0], LiteralValue::String("hello".into()));
                assert_eq!(values[1], LiteralValue::String("world".into()));
            }
            other => panic!("expected Literal, got {other:?}"),
        }
    }

    #[test]
    fn literal_float_list() {
        let s = parse_source("[1.5, 2.5, 3.5]").unwrap();
        match s {
            Source::Literal { values } => {
                assert_eq!(values[0], LiteralValue::Float(1.5));
            }
            other => panic!("expected Literal, got {other:?}"),
        }
    }

    #[test]
    fn workload_param_ref() {
        let s = parse_source("{profiles}").unwrap();
        match s {
            Source::WorkloadParamList { name, .. } => assert_eq!(name, "profiles"),
            other => panic!("expected WorkloadParamList, got {other:?}"),
        }
    }

    #[test]
    fn generator_function_call() {
        let s = parse_source("fib(8)").unwrap();
        match s {
            Source::Generator { expr, .. } => assert_eq!(expr, "fib(8)"),
            other => panic!("expected Generator, got {other:?}"),
        }
    }

    #[test]
    fn continuous_interval_via_floats() {
        let s = parse_source("0.0..1.0").unwrap();
        match s {
            Source::ContinuousInterval { interval, measure } => {
                assert_eq!(interval.lo, 0.0);
                assert_eq!(interval.hi, 1.0);
                assert!(matches!(measure, ProductMeasure::Uniform));
            }
            other => panic!("expected ContinuousInterval, got {other:?}"),
        }
    }

    #[test]
    fn continuous_interval_inclusive() {
        let s = parse_source("0.0..=1.0").unwrap();
        match s {
            Source::ContinuousInterval { interval, .. } => {
                assert!(!interval.hi_open);
            }
            other => panic!("expected ContinuousInterval, got {other:?}"),
        }
    }

    #[test]
    fn unrecognized_source_falls_back_to_generator() {
        // The source grammar accepts arbitrary expression text and
        // the runtime evaluator resolves it via the Polydat Kernel
        // chain, so an unrecognized shape passes through as a
        // Generator expression rather than failing the parse.
        let s = parse_source("totally nonsense").unwrap();
        match s {
            Source::Generator { expr, .. } => assert_eq!(expr, "totally nonsense"),
            other => panic!("expected Generator, got {other:?}"),
        }
    }

    #[test]
    fn empty_literal_list() {
        let s = parse_source("[]").unwrap();
        match s {
            Source::Literal { values } => assert!(values.is_empty()),
            other => panic!("expected empty Literal, got {other:?}"),
        }
    }

    /// A named measure is a source of its own: the call alone draws
    /// from the measure's support, and `on <interval>` restricts it.
    #[test]
    fn a_named_measure_parses_as_a_distribution() {
        match parse_source("normal(0, 1)").unwrap() {
            Source::Distribution {
                distribution: MeasureName::Normal,
                support,
                params,
            } => {
                assert_eq!(params, vec![0.0, 1.0]);
                assert!(support.lo.is_infinite() && support.hi.is_infinite());
            }
            other => panic!("expected a normal distribution, got {other:?}"),
        }
        match parse_source("exponential(2) on 0.0..1.0").unwrap() {
            Source::Distribution {
                distribution: MeasureName::Exponential,
                support,
                params,
            } => {
                assert_eq!(params, vec![2.0]);
                assert_eq!(support, Interval::half_open(0.0, 1.0));
            }
            other => panic!("expected a restricted exponential, got {other:?}"),
        }
        // No arguments takes the measure's standard parameters, and a
        // Pareto's support starts at its scale.
        match parse_source("pareto(3, 2)").unwrap() {
            Source::Distribution {
                support, params, ..
            } => {
                assert_eq!(params, vec![3.0, 2.0]);
                assert_eq!(support.lo, 3.0);
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            parse_source("uniform01()").unwrap(),
            Source::Distribution {
                distribution: MeasureName::Uniform01,
                ..
            }
        ));
    }

    /// Only the closed set of measures is a distribution; any other
    /// call is the generator it always was.
    #[test]
    fn a_call_that_names_no_measure_is_still_a_generator() {
        for text in ["fib(8)", "partitions(\"*/4\", 100)", "range(0, 10)"] {
            assert!(
                matches!(parse_source(text).unwrap(), Source::Generator { .. }),
                "{text}"
            );
        }
        // An interval alone keeps its uniform measure.
        assert!(matches!(
            parse_source("0.0..1.0").unwrap(),
            Source::ContinuousInterval { .. }
        ));
    }

    /// A measure's arguments are its own: a wrong count is the error
    /// the measure's parameter table names, not a generator call.
    #[test]
    fn a_measure_with_the_wrong_arguments_is_an_error() {
        for text in ["normal(1)", "normal(0, 1, 2)", "beta(a, b)", "gamma(1,)"] {
            assert!(parse_source(text).is_err(), "{text}");
        }
    }

    /// The error for a measure's arguments names the measure, the
    /// parameters it takes, what was written, and what to write.
    #[test]
    fn a_measure_argument_error_names_the_measure_and_its_parameters() {
        let e = parse_source("normal(1)").unwrap_err();
        assert_eq!(
            e,
            SourceParseError::MeasureArguments {
                measure: MeasureName::Normal,
                found: "1".to_string(),
            }
        );
        assert_eq!(
            e.to_string(),
            "the measure `normal` takes 2 parameters (mean, stddev), each a finite number; \
             found `normal(1)`. Write `normal()` for the standard measure or \
             `normal(mean, stddev)`"
        );
        assert_eq!(
            parse_source("exponential(1, 2) on 0.0..1.0")
                .unwrap_err()
                .to_string(),
            "the measure `exponential` takes 1 parameter (rate), a finite number; \
             found `exponential(1, 2)`. Write `exponential()` for the standard measure or \
             `exponential(rate)`"
        );
        assert_eq!(
            parse_source("uniform01(3)").unwrap_err().to_string(),
            "the measure `uniform01` takes no parameters; found `uniform01(3)`. \
             Write `uniform01()`"
        );
        // An argument that is not a number is the same error.
        assert!(matches!(
            parse_source("beta(a, b)").unwrap_err(),
            SourceParseError::MeasureArguments {
                measure: MeasureName::Beta,
                ..
            }
        ));
    }

    /// A bare measure name before `on` can only be the measure, so it
    /// is the error that says to write the call. A bare name alone is
    /// a wire of the enclosing scope, as any bare name is: a program
    /// may have a wire called `beta`.
    #[test]
    fn a_bare_measure_name_is_a_measure_only_as_a_call() {
        assert_eq!(
            parse_source("normal on 0.0..1.0").unwrap_err().to_string(),
            "`normal` is the name of a measure, and a measure is written as a call: \
             write `normal()` for the standard measure or `normal(mean, stddev)`"
        );
        for text in ["uniform01", "normal", "beta"] {
            assert!(
                matches!(parse_source(text).unwrap(), Source::Generator { .. }),
                "{text}"
            );
        }
    }

    /// A source's strings are read by the one rule of
    /// `comprehension::scan`: two quoted strings are a list of two, an
    /// escaped quote is part of its string, and a comma inside a string
    /// separates nothing.
    #[test]
    fn strings_in_a_source_are_read_by_the_one_rule() {
        let s = |v: &str| LiteralValue::String(v.to_string());
        for (text, values) in [
            (r#""x", "a order lex/1""#, vec![s("x"), s("a order lex/1")]),
            (r#"["a,b", 'c]d']"#, vec![s("a,b"), s("c]d")]),
            (
                r#"["x\"y", 'it\'s', "b\\s"]"#,
                vec![s("x\"y"), s("it's"), s("b\\s")],
            ),
            (r#"'a, b where c'"#, vec![s("a, b where c")]),
            (r#""a where b""#, vec![s("a"), s("where"), s("b")]),
            (r#"["é", "b"]"#, vec![s("é"), s("b")]),
            (r#"[", "]"#, vec![s(", ")]),
        ] {
            assert_eq!(
                parse_source(text).unwrap(),
                Source::Literal { values },
                "`{text}`"
            );
        }
    }

    /// A measure parameter outside its domain is refused when the source
    /// is parsed, naming the measure, the parameter, its domain and the
    /// value, for every measure that has parameters.
    #[test]
    fn a_measure_parameter_outside_its_domain_is_refused_at_parse() {
        for (text, says) in [
            (
                "normal(0, -1)",
                "`normal`'s parameter stddev is a finite number greater than 0; found -1.0",
            ),
            ("normal(0, 0)", "parameter stddev"),
            (
                "exponential(-2)",
                "`exponential`'s parameter rate is a finite number greater than 0; found -2.0",
            ),
            ("pareto(0, 1)", "parameter scale"),
            ("pareto(1, 0)", "parameter shape"),
            ("beta(0, 0)", "`beta`'s parameter alpha"),
            ("beta(1, -0.5)", "`beta`'s parameter beta"),
            ("log_normal(1, 0)", "parameter stddev"),
            ("gamma(0, 1)", "parameter shape"),
            ("gamma(1, -1)", "parameter scale"),
            (
                "normal(inf, 1)",
                "`normal`'s parameter mean is a finite number; found inf",
            ),
            ("exponential(-2) on 0.0..1.0", "parameter rate"),
        ] {
            let err = parse_source(text).unwrap_err();
            assert!(
                matches!(err, SourceParseError::MeasureParameterDomain(_)),
                "`{text}`: {err:?}"
            );
            assert!(err.to_string().contains(says), "`{text}`: {err}");
        }
        for text in [
            "normal(-3, 0.5)",
            "log_normal(-1, 2)",
            "beta(0.5, 0.5)",
            "uniform01()",
        ] {
            assert!(parse_source(text).is_ok(), "{text}");
        }
    }

    /// A measure's ` on ` is found at a character boundary in text of any
    /// characters (it was a byte scan that panicked inside `é`).
    #[test]
    fn a_keyword_scan_over_non_ascii_text_does_not_panic() {
        for text in [
            "é on ü",
            "ü(1) on é..ö",
            "[\"é\", \"b\"]",
            "normal(0, 1) on é",
        ] {
            let _ = parse_source(text);
        }
    }
}

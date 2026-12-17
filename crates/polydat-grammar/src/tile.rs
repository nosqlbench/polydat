// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The tile template grammar (polytile.md §2.2): holes, projections,
//! branches, and the doubled-open escape, parsed over configurable
//! delimiters and sigil. The textual front end for Polytile; the
//! structural front end (§3) lowers to the same pieces.

use crate::PortType;

use super::ast::{Expr, TileHole, TileOptions, TilePiece};
use super::comprehension::scan;
use super::lexer::{Span, lex_at};
use super::parser::{for_source_from_text, parse_expression};

/// Parse a tile body into pieces under `opts`, for a tile of
/// `encoding` (`None` is `text`). `span` is the tile statement's
/// position, used for diagnostics.
///
/// Under the `json` encoding the parser follows the JSON string state
/// of the static text, as the lowering does ([`json_string_state`]):
/// a directive that stands inside a JSON string literal has a header
/// written as JSON string text, with its quotes and backslashes
/// escaped, so the header is unescaped one level before it is read
/// (polytile.md §2.2). Every other header is read as written.
pub fn parse_template(
    text: &str,
    encoding: Option<&str>,
    opts: &TileOptions,
    span: Span,
) -> Result<Vec<TilePiece>, String> {
    let json = encoding == Some("json");
    let mut p = TemplateParser {
        chars: text.chars().collect(),
        pos: 0,
        opts,
        span,
        json,
        state: JsonStringState::new(json && opts.in_string),
    };
    let pieces = p.pieces(false)?;
    if p.pos < p.chars.len() {
        return Err(p.err("unexpected `}` closing a block that was never opened"));
    }
    Ok(pieces)
}

/// Whether static JSON text that begins inside a string literal when
/// `in_string` is set ends inside one: a `"` outside a string opens
/// one, and inside a string a `\` escapes the character after it and
/// an unescaped `"` closes it.
///
/// This is the rule that places a hole of a `json` tile at a value
/// position or inside a string (polytile.md §4.3), and that tells the
/// template parser whether a directive's header is JSON string text.
/// Each static run is read on its own, from the state the text before
/// it left; holes and directive headers do not change the state, a
/// directive's body begins in the state at the directive, and the text
/// after a directive continues from that same state.
pub fn json_string_state(in_string: bool, text: &str) -> bool {
    let mut state = JsonStringState::new(in_string);
    text.chars().for_each(|c| state.advance(c));
    state.in_string
}

/// The JSON string state across one static run ([`json_string_state`]).
#[derive(Clone, Copy)]
struct JsonStringState {
    in_string: bool,
    escaped: bool,
}

impl JsonStringState {
    fn new(in_string: bool) -> Self {
        JsonStringState {
            in_string,
            escaped: false,
        }
    }

    fn advance(&mut self, c: char) {
        if !self.in_string {
            self.in_string = c == '"';
        } else if self.escaped {
            self.escaped = false;
        } else if c == '\\' {
            self.escaped = true;
        } else if c == '"' {
            self.in_string = false;
        }
    }

    /// The state a new static run begins in: the same string state,
    /// with no escape pending across the piece between.
    fn next_run(self) -> Self {
        JsonStringState::new(self.in_string)
    }
}

struct TemplateParser<'a> {
    chars: Vec<char>,
    pos: usize,
    opts: &'a TileOptions,
    span: Span,
    /// Whether the tile's encoding is `json`, whose static text has a
    /// string state.
    json: bool,
    /// The JSON string state of the static text read so far.
    state: JsonStringState,
}

impl TemplateParser<'_> {
    fn err(&self, msg: &str) -> String {
        format!(
            "tile at {}: {msg} (template offset {})",
            self.span, self.pos
        )
    }

    fn starts_with(&self, s: &str) -> bool {
        let sc: Vec<char> = s.chars().collect();
        self.chars[self.pos..].starts_with(&sc)
    }

    fn take(&mut self, s: &str) {
        self.pos += s.chars().count();
    }

    fn rest(&self) -> String {
        self.chars[self.pos..].iter().collect()
    }

    /// Follow `text`, read as static text, in the JSON string state.
    fn track(&mut self, text: &str) {
        if self.json {
            text.chars().for_each(|c| self.state.advance(c));
        }
    }

    /// Whether the text at the parse position stands inside a JSON
    /// string literal of a `json` tile.
    fn in_json_string(&self) -> bool {
        self.json && self.state.in_string
    }

    /// Parse pieces until end of text, or until an unmatched `}` when
    /// `in_block` (the caller consumes it).
    fn pieces(&mut self, in_block: bool) -> Result<Vec<TilePiece>, String> {
        let open = self.opts.open.clone();
        let doubled = format!("{open}{open}");
        let sigil = self.opts.sigil.clone();
        let mut out: Vec<TilePiece> = Vec::new();
        let mut static_buf = String::new();
        // Braces inside static text (JSON objects, for instance) are
        // balanced within the block; only an unmatched `}` ends it.
        let mut static_depth = 0i32;
        let flush = |buf: &mut String, out: &mut Vec<TilePiece>| {
            if !buf.is_empty() {
                out.push(TilePiece::Static(std::mem::take(buf)));
            }
        };
        while self.pos < self.chars.len() {
            if self.starts_with(&doubled) {
                self.take(&doubled);
                static_buf.push_str(&open);
                self.track(&open);
                continue;
            }
            if self.starts_with(&open) {
                flush(&mut static_buf, &mut out);
                out.push(TilePiece::Hole(self.hole()?));
                self.state = self.state.next_run();
                continue;
            }
            if self.starts_with(&sigil) {
                let after: String = self.rest().chars().skip(sigil.chars().count()).collect();
                if after.starts_with("for") && after[3..].starts_with(char::is_whitespace) {
                    flush(&mut static_buf, &mut out);
                    out.push(self.projection()?);
                    continue;
                }
                if after.starts_with("if") && after[2..].starts_with(char::is_whitespace) {
                    flush(&mut static_buf, &mut out);
                    out.push(self.branch()?);
                    continue;
                }
            }
            let c = self.chars[self.pos];
            if c == '{' {
                static_depth += 1;
            } else if c == '}' {
                if in_block && static_depth == 0 {
                    break;
                }
                static_depth -= 1;
            }
            static_buf.push(c);
            if self.json {
                self.state.advance(c);
            }
            self.pos += 1;
        }
        flush(&mut static_buf, &mut out);
        Ok(out)
    }

    /// `${ expr [: type] [| format] [!] }`. Positioned at the open delimiter.
    fn hole(&mut self) -> Result<TileHole, String> {
        let start = self.pos;
        self.take(&self.opts.open.clone());
        let inner = self.until_close()?;
        let text = inner.trim().to_string();
        if text.is_empty() {
            return Err(self.err("empty hole"));
        }
        let (mut body, raw) = match text.strip_suffix('!') {
            Some(b) => (b.trim().to_string(), true),
            None => (text.clone(), false),
        };
        let mut format = None;
        if let Some(idx) = rfind_top_level(&body, '|')
            && !body[..idx].ends_with('|')
            && body[idx + 1..]
                .trim()
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || ".<>^-+#0_".contains(c))
            && !body[idx + 1..].trim().is_empty()
        {
            format = Some(body[idx + 1..].trim().to_string());
            body = body[..idx].trim().to_string();
        }
        let mut decl_type = None;
        if let Some(idx) = rfind_top_level(&body, ':')
            && let Some(kw) = body.get(idx + 1..).map(str::trim)
            && let Some(message) = PortType::retired_keyword_message(kw)
        {
            return Err(self.err(&format!("hole `{text}`: {message}")));
        }
        if let Some(idx) = rfind_top_level(&body, ':')
            && let Some(kw) = body.get(idx + 1..).map(str::trim)
            && PortType::from_keyword(kw).is_some()
        {
            decl_type = Some(kw.to_string());
            body = body[..idx].trim().to_string();
        }
        if body.is_empty() {
            return Err(self.err(&format!("hole `{text}` has no expression")));
        }
        let expr = parse_hole_expr(&body, self.span).map_err(|e| {
            // `${x: integer}`: the suffix looked like a declaration but
            // is not a type keyword, so it stayed in the expression.
            if let Some(idx) = rfind_top_level(&body, ':')
                && let Some(word) = body.get(idx + 1..).map(str::trim)
                && !word.is_empty()
                && word.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                return self.err(&format!(
                    "hole `{text}`: unknown type '{word}'; types are the port-type keywords (u64, i64, f64, str, bool, json, bytes, ...)"
                ));
            }
            self.err(&format!("hole `{text}`: {e}"))
        })?;
        let _ = start;
        Ok(TileHole {
            expr,
            decl_type,
            format,
            raw,
            span: self.span,
        })
    }

    /// Consume up to and including the close delimiter at bracket depth
    /// zero, returning the enclosed text.
    fn until_close(&mut self) -> Result<String, String> {
        let close = self.opts.close.clone();
        let mut depth = 0i32;
        let mut quote: Option<char> = None;
        let mut buf = String::new();
        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            if let Some(q) = quote {
                buf.push(c);
                self.pos += 1;
                if c == '\\' && self.pos < self.chars.len() {
                    buf.push(self.chars[self.pos]);
                    self.pos += 1;
                } else if c == q {
                    quote = None;
                }
                continue;
            }
            if depth == 0 && self.starts_with(&close) {
                self.take(&close);
                return Ok(buf);
            }
            match c {
                '"' | '\'' => quote = Some(c),
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                _ => {}
            }
            buf.push(c);
            self.pos += 1;
        }
        Err(self.err(&format!("unterminated hole; expected `{close}`")))
    }

    /// `@for <source> [sep "..."] { body }`. Positioned at the sigil.
    fn projection(&mut self) -> Result<TilePiece, String> {
        self.take(&self.opts.sigil.clone());
        self.take("for");
        let header = self.header_until_brace(HeaderKind::For)?;
        let (source_text, sep) = split_sep(&header);
        let source = for_source_from_text(source_text.trim(), self.span, true)
            .map_err(|e| self.err(&format!("projection: {e}")))?;
        // The body begins in the string state at the directive, and the
        // text after the directive continues from that state.
        let at = self.state.next_run();
        self.state = at;
        let body = self.block()?;
        self.state = at;
        Ok(TilePiece::Projection {
            source,
            sep,
            body,
            span: self.span,
        })
    }

    /// `@if cond { body } [@else { body }]`. Positioned at the sigil.
    fn branch(&mut self) -> Result<TilePiece, String> {
        self.take(&self.opts.sigil.clone());
        self.take("if");
        let header = self.header_until_brace(HeaderKind::If)?;
        let cond = parse_hole_expr(header.trim(), self.span)
            .map_err(|e| self.err(&format!("branch condition `{}`: {e}", header.trim())))?;
        // Each arm begins in the string state at the directive, and the
        // text after the directive continues from that state.
        let at = self.state.next_run();
        self.state = at;
        let then = self.block()?;
        self.state = at;
        let save = self.pos;
        self.skip_ws();
        let else_kw = format!("{}else", self.opts.sigil);
        let otherwise = if self.starts_with(&else_kw) {
            self.take(&else_kw);
            self.skip_ws();
            let otherwise = self.block()?;
            self.state = at;
            Some(otherwise)
        } else {
            self.pos = save;
            None
        };
        Ok(TilePiece::Branch {
            cond,
            then,
            otherwise,
            span: self.span,
        })
    }

    /// Text up to a `{` at bracket depth zero that is not a `{name}`
    /// placeholder. A hole cannot appear in a directive header, so the
    /// open delimiter is not considered here. Leaves the brace
    /// unconsumed.
    ///
    /// Inside a JSON string of a `json` tile the header is JSON string
    /// text, so it is unescaped one level and read up to the end of
    /// that string ([`json_unescaped`]); elsewhere it is read as
    /// written. Either way a quoted string in it is read by the
    /// expression grammar's rule ([`scan::string_literal_len`]), so a
    /// `\` escapes the quote after it.
    fn header_until_brace(&mut self, kind: HeaderKind) -> Result<String, String> {
        let rest = &self.chars[self.pos..];
        let (view, raw_at) = if self.in_json_string() {
            json_unescaped(rest)
        } else {
            (rest.to_vec(), (0..=rest.len()).collect())
        };
        match scan_header(&view, self.opts, kind) {
            Ok(end) => {
                self.pos += raw_at[end];
                Ok(view[..end].iter().collect())
            }
            Err((at, msg)) => {
                self.pos += raw_at[at];
                Err(self.err(msg))
            }
        }
    }

    /// A `{ ... }` block; returns its pieces. Positioned at `{`.
    fn block(&mut self) -> Result<Vec<TilePiece>, String> {
        if self.pos >= self.chars.len() || self.chars[self.pos] != '{' {
            return Err(self.err("expected `{`"));
        }
        self.pos += 1;
        let mut body = self.pieces(true)?;
        if self.pos >= self.chars.len() || self.chars[self.pos] != '}' {
            return Err(self.err("unterminated block; expected `}`"));
        }
        self.pos += 1;
        trim_block(&mut body);
        Ok(body)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }
}

/// The braces of a directive block delimit it; the whitespace that pads
/// them for readability is not part of the body. `@if x { "hot" }`
/// renders `"hot"`, and `@for` items concatenate without stray blanks.
fn trim_block(body: &mut Vec<TilePiece>) {
    if let Some(TilePiece::Static(s)) = body.first_mut() {
        let t = s.trim_start().to_string();
        *s = t;
    }
    if let Some(TilePiece::Static(s)) = body.last_mut() {
        let t = s.trim_end().to_string();
        *s = t;
    }
    body.retain(|p| !matches!(p, TilePiece::Static(s) if s.is_empty()));
}

/// Which directive a header belongs to; decides what "complete" means.
#[derive(Clone, Copy)]
enum HeaderKind {
    For,
    If,
}

/// Where the header at the start of `chars` ends: the index of the `{`
/// that opens the directive's block, a `{` at bracket depth zero that is
/// not a `{name}` placeholder, outside every quoted string. On failure,
/// the index the scan stopped at and why.
fn scan_header(
    chars: &[char],
    opts: &TileOptions,
    kind: HeaderKind,
) -> Result<usize, (usize, &'static str)> {
    let starts_with = |at: usize, s: &str| {
        let sc: Vec<char> = s.chars().collect();
        chars[at..].starts_with(&sc)
    };
    let mut depth = 0i32;
    let mut pos = 0usize;
    while pos < chars.len() {
        let c = chars[pos];
        if matches!(c, '"' | '\'') {
            // A quoted string, by the expression grammar's rule: a `\`
            // escapes the character after it.
            let text: String = chars[pos..].iter().collect();
            match scan::string_literal_len(&text) {
                Some(len) => pos += text[..len].chars().count(),
                None => return Err((chars.len(), "directive has no `{` block")),
            }
            continue;
        }
        // A hole cannot appear in a directive header; a delimiter
        // here means the block never came. (Delimiters that begin
        // with `{` are checked as blocks below instead.)
        if depth == 0 && !opts.open.starts_with('{') && starts_with(pos, &opts.open) {
            return Err((
                pos,
                "directive has no `{` block; a hole cannot appear in a directive header",
            ));
        }
        if depth == 0 && c == '{' {
            // `{name}` is an interpolation placeholder when it is
            // attached to header text (`1..{n}`, `{a}..{b}`), and when
            // the header so far still needs it (`k in {words} {`,
            // `where {k} < {limit} {`). Otherwise a free-standing
            // `{name}` after whitespace is the block (`@if x {plain}`),
            // unless an operator follows it, which continues the
            // header (`@if x {y} > 0 {`).
            const HEADER_PUNCT: &str = "<>=!+-*/%.,()[]&|?:";
            let header: String = chars[..pos].iter().collect();
            let placeholder = placeholder_len(chars, pos).is_some_and(|len| {
                let before = header
                    .chars()
                    .last()
                    .is_some_and(|b| HEADER_PUNCT.contains(b));
                // What follows continues the header only when it can:
                // a closing bracket at depth zero closes nothing of the
                // header, and the sigil or a hole's open delimiter
                // begins the body, as in `@for k in 1..3 {{{x}}}%%if c`
                // under the sigil `%%` and the delimiters `{{` and `}}`.
                let after = chars
                    .get(pos + len)
                    .is_some_and(|a| HEADER_PUNCT.contains(*a) && !")]".contains(*a))
                    && !starts_with(pos + len, &opts.sigil)
                    && !starts_with(pos + len, &opts.open);
                if before || after {
                    return true;
                }
                // A header that is not complete without it needs it,
                // whatever follows: `k in {words} {{{x}}}` under the
                // delimiters `{{` and `}}`, where the block's brace
                // and a hole's delimiter run together.
                if !header_complete(kind, &header) {
                    return true;
                }
                let rest: String = chars[pos + len..].iter().collect();
                rest.trim_start()
                    .starts_with(|c: char| HEADER_PUNCT.contains(c) && !"()[]".contains(c))
                    && !rest.trim_start().starts_with(&opts.open)
                    && !rest.trim_start().starts_with(&opts.sigil)
            });
            match placeholder_len(chars, pos) {
                Some(len) if placeholder => {
                    pos += len;
                    continue;
                }
                _ => return Ok(pos),
            }
        }
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            _ => {}
        }
        pos += 1;
    }
    Err((chars.len(), "directive has no `{` block"))
}

/// JSON string text at the start of `raw` unescaped one level, up to the
/// unescaped `"` that ends the string, and for each character of the
/// result the offset in `raw` it was read from, with one more entry for
/// where the string ends.
///
/// A JSON escape (`\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`,
/// `\uXXXX`) is the character it stands for; a backslash before any
/// other character is kept with it, as written.
fn json_unescaped(raw: &[char]) -> (Vec<char>, Vec<usize>) {
    let mut view = Vec::with_capacity(raw.len());
    let mut at = Vec::with_capacity(raw.len() + 1);
    let mut i = 0;
    while i < raw.len() {
        let c = raw[i];
        if c == '"' {
            break;
        }
        at.push(i);
        if c != '\\' || i + 1 >= raw.len() {
            view.push(c);
            i += 1;
            continue;
        }
        // The character an escape stands for, and how many characters
        // of `raw` it spans.
        let unescaped = match raw[i + 1] {
            '"' => Some(('"', 2)),
            '\\' => Some(('\\', 2)),
            '/' => Some(('/', 2)),
            'b' => Some(('\u{8}', 2)),
            'f' => Some(('\u{c}', 2)),
            'n' => Some(('\n', 2)),
            'r' => Some(('\r', 2)),
            't' => Some(('\t', 2)),
            'u' => raw
                .get(i + 2..i + 6)
                .map(|hex| hex.iter().collect::<String>())
                .and_then(|hex| u32::from_str_radix(&hex, 16).ok())
                .and_then(char::from_u32)
                .map(|ch| (ch, 6)),
            _ => None,
        };
        match unescaped {
            Some((ch, span)) => {
                view.push(ch);
                i += span;
            }
            None => {
                view.push('\\');
                i += 1;
            }
        }
    }
    at.push(i);
    (view, at)
}

/// `text` as the inside of a JSON string literal: the escaping that
/// [`json_unescaped`] reads back.
fn json_escaped(text: &str) -> String {
    let quoted = serde_json::to_string(text).expect("a string serializes");
    quoted[1..quoted.len() - 1].to_string()
}

/// Whether header text so far already forms a whole directive header.
/// A `for` header must parse as a source and not end mid-expression or
/// at a keyword that takes what follows it (`where`, `order`, `in`, a
/// range's `step`); an `if` header must parse as an expression.
fn header_complete(kind: HeaderKind, header: &str) -> bool {
    let h = header.trim();
    if h.is_empty() {
        return false;
    }
    match kind {
        HeaderKind::If => parse_hole_expr(h, Span::new(0, 0)).is_ok(),
        HeaderKind::For => {
            let dangling = h.ends_with(|c: char| "<>=!+-*/%&|,(".contains(c))
                || ["where", "order", "in", "&&", "||"]
                    .iter()
                    .any(|kw| h.ends_with(kw))
                // A range's ` step` takes the step after it, a
                // placeholder among them: `0..{n} step {s} {`.
                || h.ends_with(" step");
            if dangling {
                return false;
            }
            let (source, _) = split_sep(h);
            for_source_from_text(source.trim(), Span::new(0, 0), true).is_ok()
        }
    }
}

/// Split a trailing `sep "<text>"` off a directive header, the
/// separator a string literal read by the expression grammar's rule
/// (`\"`, `\\`, `\n` and `\t` are escapes). The header is already
/// unescaped from JSON string text where it stood in a JSON string.
fn split_sep(header: &str) -> (String, Option<String>) {
    let t = header.trim_end();
    let read = scan::scan(t);
    if read.unclosed().is_none()
        && let Some(open) = read.code().last().filter(|c| matches!(c.ch, '"' | '\''))
        && let Some((quote, body)) = scan::whole_string(&t[open.at..])
        && let Some(head) = t[..open.at].trim_end().strip_suffix("sep")
        && head.ends_with(char::is_whitespace)
    {
        return (
            head.trim_end().to_string(),
            Some(scan::unescape(body, quote)),
        );
    }
    (t.to_string(), None)
}

/// Parse `text`, a hole's expression, a branch's condition or a
/// projection generator's, as one expression of the tile or `for`
/// source at `at`: every position in it is `at`, in `at`'s file
/// ([`lex_at`]), so a refusal of the expression names the file and the
/// line the construct is written on.
pub fn parse_hole_expr(text: &str, at: Span) -> Result<Expr, String> {
    let tokens = lex_at(text, at)?;
    parse_expression(tokens)
}

/// Index of the last `needle` at bracket depth zero and outside quotes.
fn rfind_top_level(s: &str, needle: char) -> Option<usize> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut found = None;
    for (i, c) in s.char_indices() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ if depth == 0 && c == needle => found = Some(i),
            _ => {}
        }
    }
    found
}

/// Length of a placeholder at `pos`, if the text there is one:
/// `{identifier}`, or a composed name whose parts are themselves
/// placeholders, `{limit_{k}}` (comprehension_forms.md §3.1.5), the
/// placeholders a `for` statement's header takes.
fn placeholder_len(chars: &[char], pos: usize) -> Option<usize> {
    let mut i = pos + 1;
    let first = *chars.get(i)?;
    if !(first.is_ascii_alphabetic() || first == '_' || first == '{') {
        return None;
    }
    loop {
        match chars.get(i)? {
            c if c.is_ascii_alphanumeric() || *c == '_' => i += 1,
            '{' => i += placeholder_len(chars, i)?,
            '}' => return Some(i + 1 - pos),
            _ => return None,
        }
    }
}

/// Render pieces back to template text under `opts`, for a tile of
/// `encoding` (`None` is `text`), the inverse of [`parse_template`] up
/// to whitespace inside directives.
///
/// Under the `json` encoding a directive that stands inside a JSON
/// string literal has its header written as JSON string text, escaped,
/// which is how [`parse_template`] reads it back.
pub fn render_template(pieces: &[TilePiece], encoding: Option<&str>, opts: &TileOptions) -> String {
    let json = encoding == Some("json");
    let mut out = String::new();
    render_pieces(pieces, json, json && opts.in_string, opts, &mut out);
    out
}

/// `text` with the blanks just inside its brackets dropped, after a `[`
/// or `(` and before a `]` or `)`, outside its quoted strings: the same
/// header, which reads the same.
fn tight_brackets(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if matches!(c, '"' | '\'') {
            let rest: String = chars[i..].iter().collect();
            let len = scan::string_literal_len(&rest)
                .map_or(chars.len() - i, |len| rest[..len].chars().count());
            out.extend(&chars[i..i + len]);
            i += len;
            continue;
        }
        if c.is_whitespace() {
            let after_open = out.ends_with(['[', '(']);
            let mut j = i;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            let before_close = chars.get(j).is_some_and(|n| matches!(n, ']' | ')'));
            if !after_open && !before_close {
                out.extend(&chars[i..j]);
            }
            i = j;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// [`render_template`] of `pieces` whose text begins in the JSON string
/// state `in_string`, into `out`.
fn render_pieces(
    pieces: &[TilePiece],
    json: bool,
    mut in_string: bool,
    opts: &TileOptions,
    out: &mut String,
) {
    // A header inside a JSON string is JSON string text. A hole cannot
    // appear in a header, so one that holds the open delimiter (`[ `
    // in a union's `[ for …` under the delimiters `[ ` and `]]`) is
    // written with the blanks inside its brackets dropped, where that
    // takes the delimiter out of it.
    let header = |text: String, in_string: bool| {
        let text = if text.contains(opts.open.as_str()) {
            let tight = tight_brackets(&text);
            if tight.contains(opts.open.as_str()) {
                text
            } else {
                tight
            }
        } else {
            text
        };
        if in_string { json_escaped(&text) } else { text }
    };
    // A block's closing brace, after a blank unless the text before it
    // ends in the sigil and a directive's keyword, which a blank after
    // would make a directive (`@if` of static text before `}`).
    let close = |out: &mut String| {
        let keyword = ["for", "if"]
            .iter()
            .any(|k| out.ends_with(&format!("{}{k}", opts.sigil)));
        out.push_str(if keyword { "}" } else { " }" });
    };
    for piece in pieces {
        match piece {
            TilePiece::Static(s) => {
                out.push_str(&s.replace(&opts.open, &format!("{}{}", opts.open, opts.open)));
                if json {
                    in_string = json_string_state(in_string, s);
                }
            }
            TilePiece::Hole(h) => {
                out.push_str(&opts.open);
                out.push_str(&h.to_text());
                out.push_str(&opts.close);
            }
            TilePiece::Projection {
                source, sep, body, ..
            } => {
                let mut text = format!("for {}", source.to_text());
                if let Some(s) = sep {
                    text.push_str(" sep ");
                    text.push_str(&scan::escape(s, '"'));
                }
                out.push_str(&opts.sigil);
                out.push_str(&header(text, in_string));
                out.push_str(" { ");
                render_pieces(body, json, in_string, opts, out);
                close(out);
            }
            TilePiece::Branch {
                cond,
                then,
                otherwise,
                ..
            } => {
                let text = format!("if {}", super::pprint::pp_expr(cond));
                out.push_str(&opts.sigil);
                out.push_str(&header(text, in_string));
                out.push_str(" { ");
                render_pieces(then, json, in_string, opts, out);
                close(out);
                if let Some(o) = otherwise {
                    out.push(' ');
                    out.push_str(&opts.sigil);
                    out.push_str("else { ");
                    render_pieces(o, json, in_string, opts, out);
                    close(out);
                }
            }
        }
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The one structural reading of comprehension text that every scanner
//! of it shares (polydat_grammar.md §16.2, "Strings in comprehension
//! text").
//!
//! A comprehension's text is split several times before any part of it
//! is parsed: at its `where` and `order` modifiers, at its clause
//! boundaries, at ` in `, at the commas of a list or a call, at a
//! measure's ` on `, at a range's `..`. Each of those splits looks only
//! at text that stands outside every string literal, and each reads a
//! string literal by the same rule, the expression grammar's:
//!
//! - a string opens at a `"` or a `'` that stands outside a string;
//! - inside it, a `\` escapes the character after it, whatever that is,
//!   so `\"` and `\\` do not end the string;
//! - it closes at the next unescaped quote of the kind that opened it.
//!
//! [`scan`] reads the text once by that rule and gives every character
//! outside a string with the bracket depth it stands at, so a splitter
//! is a filter over that one pass rather than its own walk over bytes.
//! Every position it gives is a character boundary, so slicing the text
//! there cannot panic whatever the text holds. [`unescape`] is the
//! value of a string's body by the same grammar, which the predicate
//! lexer and the source parser read a quoted value with.

/// A character of comprehension text outside every string literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Code {
    /// Its byte offset in the text, always a character boundary.
    pub at: usize,
    /// The character.
    pub ch: char,
    /// The number of brackets (`(`, `[`, `{`) open around it. An
    /// opening bracket stands at the depth outside it, and a closing
    /// bracket at the depth outside the bracket it closes, so the
    /// brackets of a top-level group are at depth 0.
    pub depth: usize,
}

/// The text read once: its characters outside string literals, and the
/// string a quote opened and never closed, if one did.
#[derive(Debug, Clone)]
pub struct Scan<'a> {
    text: &'a str,
    code: Vec<Code>,
    unclosed: Option<(usize, char)>,
    unbalanced: Option<(usize, char)>,
}

/// Read `text` by the comprehension text's one rule for strings and
/// brackets (the module docs).
pub fn scan(text: &str) -> Scan<'_> {
    let mut code = Vec::with_capacity(text.len());
    let mut depth = 0usize;
    let mut unclosed = None;
    // The brackets open at this point, innermost last, each with where
    // it opened; and the first bracket that does not pair.
    let mut open: Vec<(usize, char)> = Vec::new();
    let mut unbalanced = None;
    let mut at = 0;
    while let Some(ch) = text[at..].chars().next() {
        match ch {
            '"' | '\'' => {
                code.push(Code { at, ch, depth });
                match string_literal_len(&text[at..]) {
                    Some(len) => at += len,
                    None => {
                        unclosed = Some((at, ch));
                        break;
                    }
                }
                continue;
            }
            '(' | '[' | '{' => {
                code.push(Code { at, ch, depth });
                open.push((at, ch));
                depth += 1;
            }
            ')' | ']' | '}' => {
                let pairs = open
                    .pop()
                    .is_some_and(|(_, opener)| closer_of(opener) == ch);
                if !pairs && unbalanced.is_none() {
                    unbalanced = Some((at, ch));
                }
                depth = depth.saturating_sub(1);
                code.push(Code { at, ch, depth });
            }
            _ => code.push(Code { at, ch, depth }),
        }
        at += ch.len_utf8();
    }
    // A bracket still open at the end is unbalanced too, unless an
    // unclosed string hid its closer.
    if unbalanced.is_none() && unclosed.is_none() {
        unbalanced = open.first().copied();
    }
    Scan {
        text,
        code,
        unclosed,
        unbalanced,
    }
}

/// The bracket that closes `opener`.
fn closer_of(opener: char) -> char {
    match opener {
        '(' => ')',
        '[' => ']',
        _ => '}',
    }
}

/// The byte length of the string literal `text` begins with, its quotes
/// included, by the one rule of this module: `None` when `text` does
/// not begin with a quote, or the string it opens is never closed.
pub fn string_literal_len(text: &str) -> Option<usize> {
    let mut chars = text.char_indices();
    let (_, quote) = chars.next().filter(|(_, c)| matches!(c, '"' | '\''))?;
    while let Some((at, c)) = chars.next() {
        if c == '\\' {
            chars.next();
        } else if c == quote {
            return Some(at + c.len_utf8());
        }
    }
    None
}

impl<'a> Scan<'a> {
    /// The text that was read.
    pub fn text(&self) -> &'a str {
        self.text
    }

    /// Every character outside a string literal, in order. The quote
    /// that opens a string is one of them; its body and its closing
    /// quote are not.
    pub fn code(&self) -> &[Code] {
        &self.code
    }

    /// The offset and the character of the first bracket outside every
    /// string that does not pair: a closer of another kind than the
    /// bracket it would close (`[ a }`), a closer with nothing open, or,
    /// failing those, the outermost opener that is never closed. `None`
    /// when every bracket pairs, or when an unclosed string hides the
    /// rest of the text ([`Self::unclosed`]).
    pub fn unbalanced(&self) -> Option<(usize, char)> {
        self.unbalanced
    }

    /// The offset and the quote of a string the text opens and never
    /// closes.
    pub fn unclosed(&self) -> Option<(usize, char)> {
        self.unclosed
    }

    /// The offset of every occurrence of `keyword` that begins at
    /// bracket depth 0 outside every string, scanning left to right
    /// and resuming after each match. `keyword` holds no quote or
    /// bracket, so a match that begins outside a string lies wholly
    /// outside one.
    pub fn top_level_matches(&self, keyword: &str) -> Vec<usize> {
        let mut found = Vec::new();
        let mut resume = 0usize;
        for c in &self.code {
            if c.at >= resume && c.depth == 0 && self.text[c.at..].starts_with(keyword) {
                found.push(c.at);
                resume = c.at + keyword.len();
            }
        }
        found
    }

    /// The offset of the first occurrence of `keyword` at bracket depth
    /// 0 outside every string.
    pub fn find_top_level(&self, keyword: &str) -> Option<usize> {
        self.code
            .iter()
            .find(|c| c.depth == 0 && self.text[c.at..].starts_with(keyword))
            .map(|c| c.at)
    }

    /// The text split at every `sep` at bracket depth 0 outside every
    /// string, each part as written (untrimmed).
    pub fn split_top_level(&self, sep: char) -> Vec<&'a str> {
        let mut parts = Vec::new();
        let mut start = 0;
        for c in &self.code {
            if c.depth == 0 && c.ch == sep {
                parts.push(&self.text[start..c.at]);
                start = c.at + sep.len_utf8();
            }
        }
        parts.push(&self.text[start..]);
        parts
    }

    /// The offset of the bracket that closes the one opening the text,
    /// when the text begins with `(`, `[` or `{`.
    pub fn close_of_leading_bracket(&self) -> Option<usize> {
        let first = self.code.first()?;
        if first.at != 0 || !matches!(first.ch, '(' | '[' | '{') {
            return None;
        }
        self.code[1..]
            .iter()
            .find(|c| c.depth == 0 && matches!(c.ch, ')' | ']' | '}'))
            .map(|c| c.at)
    }

    /// Whether the text, trimmed of nothing, is one bracketed group:
    /// it opens with `open` and the bracket that closes it is its last
    /// character.
    pub fn is_one_group(&self, open: char) -> bool {
        self.text.starts_with(open)
            && self
                .close_of_leading_bracket()
                .is_some_and(|close| close + 1 == self.text.len())
    }
}

/// The quote and the raw body of `text` when it is one string literal
/// and nothing else: it opens with a quote, and the quote that closes
/// that string is its last character. `"a" , "b"` is two strings, not
/// one.
pub fn whole_string(text: &str) -> Option<(char, &str)> {
    let quote = text.chars().next().filter(|c| matches!(c, '"' | '\''))?;
    if string_literal_len(text)? != text.len() {
        return None;
    }
    Some((quote, &text[1..text.len() - 1]))
}

/// The value of a string literal's body by the expression grammar's
/// escapes: `\n` is a newline, `\t` a tab, `\\` a backslash, and a
/// backslash before the quote that delimits the string is that quote;
/// a backslash before anything else stands for itself and keeps the
/// character after it.
pub fn unescape(body: &str, quote: char) -> String {
    let mut out = String::with_capacity(body.len());
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some(q) if q == quote => out.push(q),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// `value` written as a string literal delimited by `quote` that
/// [`unescape`] reads back to `value`: a backslash, the quote, a
/// newline and a tab are escaped.
pub fn escape(value: &str, quote: char) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push(quote);
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// One placeholder of comprehension text that stands outside its string
/// literals ([`placeholders`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placeholder {
    /// Its bytes, its braces included: `{n}`, `{a_{b}}`.
    pub span: std::ops::Range<usize>,
    /// Whether it is a whole operand: no character of a larger token
    /// touches it, so it reads a value rather than substituting text
    /// (comprehension_forms.md §3.1.5). `{n}` in `f({n}, 1)`, `{n} + 1`
    /// and `0..{n}` is one; `{size}` in `x_{size}` and `{a}` in
    /// `{a}.{b}` is not, nor is an empty `{}`.
    pub whole: bool,
}

/// The placeholders of `text` that stand outside its string literals,
/// outermost only, in order (comprehension_forms.md §3.1.5). An escaped
/// brace (`\{`) opens none, and a brace that never closes ends the
/// reading. A character that makes a placeholder beside it part of a
/// larger token is a letter, a digit, `_`, `.`, a brace, a quote or a
/// backslash; a range's `..` (and `..=`) is an operator, not a path's
/// dot, so `0..{n}` and `{a}..{b}` stand alone. A path's dot joins across
/// whitespace, as the language reads `xs . n` as `xs.n`
/// (polydat_grammar.md §11.1): `{n}` in `xs. {n}` stands in a member's
/// place, as in `xs.{n}`, and is no operand.
// Inlined across crates: an evaluation of a source binds its operands
// through it (`polydat-core`'s `kernel::interp::bind_operands`), and a
// call that is not costs a fold over a list wire instructions per cycle.
#[inline]
pub fn placeholders(text: &str) -> Vec<Placeholder> {
    let joins =
        |c: char| c.is_alphanumeric() || matches!(c, '_' | '.' | '{' | '}' | '\'' | '"' | '\\');
    let bytes = text.as_bytes();
    let n = bytes.len();
    let escaped_brace =
        |i: usize| bytes[i] == b'\\' && i + 1 < n && (bytes[i + 1] == b'{' || bytes[i + 1] == b'}');
    let mut out = Vec::new();
    let mut quote: Option<u8> = None;
    let mut i = 0;
    while i < n {
        let c = bytes[i];
        if let Some(q) = quote {
            if c == b'\\' && i + 1 < n {
                i += 2;
                continue;
            }
            if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if escaped_brace(i) {
            i += 2;
            continue;
        }
        if c == b'"' || c == b'\'' {
            quote = Some(c);
            i += 1;
            continue;
        }
        if c != b'{' {
            i += 1;
            continue;
        }
        // The brace that closes this one.
        let mut depth = 0usize;
        let mut j = i;
        let mut close = None;
        while j < n {
            if escaped_brace(j) {
                j += 2;
                continue;
            }
            match bytes[j] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(j);
                        break;
                    }
                }
                _ => {}
            }
            j += 1;
        }
        let Some(close) = close else {
            break;
        };
        let (head, tail) = (&text[..i], &text[close + 1..]);
        let (lean_head, lean_tail) = (head.trim_end(), tail.trim_start());
        let before = if lean_head.ends_with("..") {
            None
        } else if lean_head.ends_with('.') {
            Some('.')
        } else {
            head.chars().next_back()
        };
        let after = if lean_tail.starts_with("..") {
            None
        } else if lean_tail.starts_with('.') {
            Some('.')
        } else {
            tail.chars().next()
        };
        out.push(Placeholder {
            span: i..close + 1,
            whole: !before.is_some_and(joins) && !after.is_some_and(joins) && close > i + 1,
        });
        i = close + 1;
    }
    out
}

/// [`placeholders`] for a reader that runs once, when a program is
/// built (a refusal's text, a module body's renaming): kept out of line,
/// so the inlined copy an evaluation binds its operands through is the
/// only one a crate that reads placeholders per evaluation holds.
#[inline(never)]
pub fn placeholders_at_build(text: &str) -> Vec<Placeholder> {
    placeholders(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A placeholder is a whole operand where it stands alone, beside an
    /// operator, a bracket, a comma or a range's `..`, and is none beside
    /// a name, a path's dot or another placeholder; one inside a string
    /// is no placeholder of the text.
    #[test]
    fn a_placeholder_is_whole_where_no_token_touches_it() {
        let read = |text: &str| {
            placeholders(text)
                .into_iter()
                .map(|p| (text[p.span].to_string(), p.whole))
                .collect::<Vec<_>>()
        };
        let own = |pairs: &[(&str, bool)]| {
            pairs
                .iter()
                .map(|(t, w)| (t.to_string(), *w))
                .collect::<Vec<_>>()
        };
        assert_eq!(read("vec_tail(xs, {n} + 1)"), own(&[("{n}", true)]));
        assert_eq!(
            read("xs[{lo}..{hi}]"),
            own(&[("{lo}", true), ("{hi}", true)])
        );
        assert_eq!(read("{t_{n}}"), own(&[("{t_{n}}", true)]));
        assert_eq!(read("pre_{size}"), own(&[("{size}", false)]));
        assert_eq!(read("{a}.{b}"), own(&[("{a}", false), ("{b}", false)]));
        // A path's dot joins across whitespace; a range's dots do not.
        assert_eq!(read("xs. {n}"), own(&[("{n}", false)]));
        assert_eq!(read("xs .{n}"), own(&[("{n}", false)]));
        assert_eq!(read("{a} . {b}"), own(&[("{a}", false), ("{b}", false)]));
        assert_eq!(read("{lo} .. {hi}"), own(&[("{lo}", true), ("{hi}", true)]));
        assert_eq!(read("'t_{x}', {y}"), own(&[("{y}", true)]));
        assert_eq!(read(r"\{n\}"), own(&[]));
        assert_eq!(read("{}"), own(&[("{}", false)]));
    }

    #[test]
    fn a_string_hides_keywords_brackets_and_commas() {
        let text = r#"w in "a where b, (c" where {w} != 1"#;
        let s = scan(text);
        assert_eq!(s.top_level_matches(" where "), vec![20]);
        assert_eq!(s.split_top_level(',').len(), 1);
        assert_eq!(s.unclosed(), None);
    }

    #[test]
    fn a_backslash_escapes_the_quote_inside_a_string() {
        let text = r#""x\" where \"y""#;
        let s = scan(text);
        assert!(s.top_level_matches(" where ").is_empty());
        assert_eq!(whole_string(text), Some(('"', r#"x\" where \"y"#)));
        assert_eq!(unescape(r#"x\" where \"y"#, '"'), r#"x" where "y"#);
    }

    #[test]
    fn a_bracket_that_does_not_pair_is_reported_where_it_stands() {
        assert_eq!(scan("[ a where {3}} b ]").unbalanced(), Some((13, '}')));
        assert_eq!(scan("a )").unbalanced(), Some((2, ')')));
        assert_eq!(scan("[ (a ]").unbalanced(), Some((5, ']')));
        assert_eq!(scan("x [ {a_{b}} ").unbalanced(), Some((2, '[')));
        assert_eq!(scan(r#"[ {a_{b}}, "}" ]"#).unbalanced(), None);
        assert_eq!(scan("a \"[").unbalanced(), None);
    }

    #[test]
    fn an_unclosed_string_is_reported_where_it_opens() {
        assert_eq!(scan(r#"a "b\""#).unclosed(), Some((2, '"')));
        assert_eq!(scan("a 'b").unclosed(), Some((2, '\'')));
    }

    #[test]
    fn two_strings_are_not_one() {
        assert_eq!(whole_string(r#""a", "b""#), None);
        assert_eq!(whole_string(r#""a""#), Some(('"', "a")));
        assert_eq!(whole_string("\""), None);
    }

    #[test]
    fn positions_are_character_boundaries_in_multibyte_text() {
        let text = "é, ü in ö where ß";
        let s = scan(text);
        for c in s.code() {
            assert!(text.is_char_boundary(c.at));
        }
        assert_eq!(
            s.find_top_level(" where "),
            Some(text.find(" where ").unwrap())
        );
        assert_eq!(s.split_top_level(',').len(), 2);
    }

    #[test]
    fn escape_and_unescape_round_trip() {
        for value in [
            "plain",
            "a\"b",
            "a'b",
            "back\\slash",
            "x where y",
            "a, b",
            "[c]",
            "line\nbreak",
            "tab\there",
            "trailing\\",
            "é ü",
        ] {
            for quote in ['"', '\''] {
                let written = escape(value, quote);
                let (q, body) = whole_string(&written).expect(&written);
                assert_eq!(q, quote);
                assert_eq!(unescape(body, quote), value, "{written}");
            }
        }
    }

    #[test]
    fn the_leading_group_closes_where_its_depth_returns() {
        let s = scan("[a, (b]), \"]\"] tail");
        assert_eq!(s.close_of_leading_bracket(), Some(7));
        assert!(scan("(a, \")\")").is_one_group('('));
        assert!(!scan("(a)(b)").is_one_group('('));
    }
}

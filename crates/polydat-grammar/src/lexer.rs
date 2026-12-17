// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Lexer for the Polydat DSL.
//!
//! Tokenizes `.polydat` source text into a flat token stream. The grammar
//! is line-oriented but the lexer doesn't enforce line structure —
//! that's the parser's job.

/// A source location for error reporting: a line and column, and the
/// file they are in where that is not the program's own source.
///
/// A position keeps its file wherever the expression that holds it goes,
/// so a refusal raised in a library module's body names the library's
/// file for a position of the body, and the program's position for an
/// argument the caller wrote and the inlining substituted into the body.
/// It prints as a refusal begins: `line 3, col 7`, or
/// `reducers.polydat line 170, col 10`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    /// The line, from 1.
    pub line: usize,
    /// The column, from 1.
    pub col: usize,
    /// The file the position is in: `None` for the program's own source
    /// (or text with no file), `Some` for a module file the compiler
    /// read ([`lex_in`]).
    pub origin: Option<SourceOrigin>,
}

impl Span {
    /// The position `line`, `col` of the program's own source.
    pub const fn new(line: usize, col: usize) -> Self {
        Self {
            line,
            col,
            origin: None,
        }
    }

    /// The position `line`, `col` of the same file as `self`.
    pub const fn moved_to(self, line: usize, col: usize) -> Self {
        Self {
            line,
            col,
            origin: self.origin,
        }
    }
}

impl std::fmt::Display for Span {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(origin) = self.origin {
            write!(f, "{origin} ")?;
        }
        write!(f, "line {}, col {}", self.line, self.col)
    }
}

/// The file a [`Span`] is in, by the name a refusal gives it
/// (`reducers.polydat`). Copied with its span; equal for the same name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SourceOrigin(&'static str);

impl SourceOrigin {
    /// The origin named `label`. Each distinct name is kept once for the
    /// life of the process, so a span stays `Copy`; a process reads a
    /// bounded set of module files.
    pub fn named(label: &str) -> Self {
        static NAMES: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashSet<&'static str>>,
        > = std::sync::OnceLock::new();
        let names = NAMES.get_or_init(Default::default);
        let mut names = names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&kept) = names.get(label) {
            return Self(kept);
        }
        let kept: &'static str = Box::leak(label.to_string().into_boxed_str());
        names.insert(kept);
        Self(kept)
    }

    /// The file's name.
    pub fn label(self) -> &'static str {
        self.0
    }
}

impl std::fmt::Display for SourceOrigin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

/// A token with its source location.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// What the token is.
    pub kind: TokenKind,
    /// Where it appears.
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
/// The kinds of token the lexer produces.
pub enum TokenKind {
    /// A bare identifier: `cycle`, `hash`, `temp_lut`
    Ident(String),
    /// `const` keyword — declares an effectively-const binding.
    /// Replaces the former `final` / `init` distinction; both
    /// surfaces collapsed into one. The value is materialized at
    /// the earliest opportunity (compile-time fold if possible,
    /// scope-init pull otherwise) and is then immutable for the
    /// scope's lifetime. Independent of provenance: a `const`
    /// binding's RHS may reference workload params, iter-vars
    /// bound by an enclosing comprehension, or other in-scope
    /// names — whatever the Polydat compiler can resolve.
    Const,
    /// `input` keyword — declares one per-cycle kernel input slot.
    /// Surface: `input <name>[: <type>]` (single) or
    /// `input (<name>[: <type>], ...)` (tuple sugar). Mirrors the
    /// module-signature param-list shape.
    Input,
    /// `extern` keyword
    Extern,
    /// `shared` keyword
    Shared,
    /// `volatile` keyword: the modifier that makes a binding
    /// re-evaluated on every pull and never constant-folded.
    Volatile,
    /// `cursor` keyword
    Cursor,
    /// `type` keyword: opens a record type declaration,
    /// `type Name := {member: type, …}` (type_system.md §8). A hard
    /// keyword, so no binding, parameter or wire is named `type`;
    /// names that begin with it (`type_of`) are ordinary names.
    Type,
    /// `over` keyword — the partition-source binding on cursor
    /// declarations (cursor_partitions.md §7.2): `cursor q = range(0, N) over p`.
    /// Soft keyword: only recognised at statement level after
    /// a cursor decl's constructor expression; in expression
    /// position it's a plain identifier.
    Over,
    /// `pragma` keyword (opens a scope directive,
    /// polydat_grammar.md §14). Followed by an `Ident` naming the
    /// pragma. Distinct from line comments, so the parser sees
    /// pragmas as first-class statements.
    Pragma,
    /// `for` followed by its raw comprehension text (for_traversal.md §2). The
    /// lexer captures everything after the keyword up to a `{` at
    /// nesting depth zero or the end of a line at nesting depth zero
    /// (a bracketed union runs across lines), whichever comes
    /// first, so the comprehension grammar stays owned by the
    /// comprehension parser rather than being re-tokenized here.
    For(String),
    /// `tile` keyword (polytile.md §2.1). The body after `:=` is captured raw
    /// into a [`TokenKind::TileBody`] when it is a block or heredoc.
    Tile,
    /// A raw tile body and how it was written.
    TileBody(String, crate::ast::TileBodyKind),
    /// `_`, the hole (polydat_grammar.md §8.2): it marks a parameter a
    /// partial application leaves open, `scale(k: 1.5, x: _)`. A reserved
    /// token, so nothing is named `_`; a name that begins with it
    /// (`_tmp`) is an ordinary name.
    Underscore,
    /// `.` (field access: `base.ordinal`)
    Dot,
    /// Integer literal: `1000`, `0xFF`
    IntLit(u64),
    /// Float literal: `72.0`, `3.14`
    FloatLit(f64),
    /// String literal (contents only, no quotes): `"hello {name}"`
    StringLit(String),
    /// `:=` (binding operator, used by every binding shape:
    /// cycle bindings, `const`, `shared`, `volatile`)
    ColonEq,
    /// `=` — the extern default (`extern name: type = default`)
    /// and the cursor declaration (`cursor name = expr`); bindings
    /// use `:=`.
    Eq,
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `,`
    Comma,
    /// `:`
    Colon,
    /// `->`
    Arrow,
    /// `+`
    Plus,
    /// `-` (both binary subtract and unary negate)
    Minus,
    /// `*`
    Star,
    /// `/`
    Slash,
    /// `%`
    Percent,
    /// `^` (bitwise XOR)
    Caret,
    /// `**` (power)
    StarStar,
    /// `<<` (shift left)
    ShiftLeft,
    /// `>>` (shift right)
    ShiftRight,
    /// `&` (bitwise AND)
    Ampersand,
    /// `&&` (logical AND — polydat_grammar.md §7)
    AmpAmp,
    /// `|` (bitwise OR)
    Pipe,
    /// `||` (logical OR — polydat_grammar.md §7)
    PipePipe,
    /// `!` (unary bitwise NOT)
    Bang,
    /// `<` (less-than comparison)
    Lt,
    /// `>` (greater-than comparison)
    Gt,
    /// `==` (equal-to comparison)
    EqEq,
    /// `!=` (not-equal-to comparison)
    BangEq,
    /// `<=` (less-than-or-equal comparison)
    LtEq,
    /// `>=` (greater-than-or-equal comparison)
    GtEq,
    /// End of input
    Eof,
}

/// A token as a refusal shows it: the source text it stands for
/// (`` `:=` ``, `` `hash` ``, `` `1.5` ``), never its Rust form.
impl std::fmt::Display for TokenKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text: std::borrow::Cow<'_, str> = match self {
            TokenKind::Ident(name) => name.as_str().into(),
            TokenKind::Const => "const".into(),
            TokenKind::Input => "input".into(),
            TokenKind::Extern => "extern".into(),
            TokenKind::Shared => "shared".into(),
            TokenKind::Volatile => "volatile".into(),
            TokenKind::Cursor => "cursor".into(),
            TokenKind::Type => "type".into(),
            TokenKind::Over => "over".into(),
            TokenKind::Pragma => "pragma".into(),
            TokenKind::For(text) => format!("for {text}").into(),
            TokenKind::Tile => "tile".into(),
            TokenKind::TileBody(..) => return f.write_str("a tile body"),
            TokenKind::Underscore => "_".into(),
            TokenKind::Dot => ".".into(),
            TokenKind::IntLit(v) => v.to_string().into(),
            TokenKind::FloatLit(v) => format!("{v:?}").into(),
            TokenKind::StringLit(s) => format!("{s:?}").into(),
            TokenKind::ColonEq => ":=".into(),
            TokenKind::Eq => "=".into(),
            TokenKind::LParen => "(".into(),
            TokenKind::RParen => ")".into(),
            TokenKind::LBracket => "[".into(),
            TokenKind::RBracket => "]".into(),
            TokenKind::LBrace => "{".into(),
            TokenKind::RBrace => "}".into(),
            TokenKind::Comma => ",".into(),
            TokenKind::Colon => ":".into(),
            TokenKind::Arrow => "->".into(),
            TokenKind::Plus => "+".into(),
            TokenKind::Minus => "-".into(),
            TokenKind::Star => "*".into(),
            TokenKind::Slash => "/".into(),
            TokenKind::Percent => "%".into(),
            TokenKind::Caret => "^".into(),
            TokenKind::StarStar => "**".into(),
            TokenKind::ShiftLeft => "<<".into(),
            TokenKind::ShiftRight => ">>".into(),
            TokenKind::Ampersand => "&".into(),
            TokenKind::AmpAmp => "&&".into(),
            TokenKind::Pipe => "|".into(),
            TokenKind::PipePipe => "||".into(),
            TokenKind::Bang => "!".into(),
            TokenKind::Lt => "<".into(),
            TokenKind::Gt => ">".into(),
            TokenKind::EqEq => "==".into(),
            TokenKind::BangEq => "!=".into(),
            TokenKind::LtEq => "<=".into(),
            TokenKind::GtEq => ">=".into(),
            TokenKind::Eof => return f.write_str("the end of the input"),
        };
        write!(f, "`{text}`")
    }
}

/// Lex source text into tokens: the program's own source, whose spans
/// name no file ([`lex_in`]).
pub fn lex(source: &str) -> Result<Vec<Token>, String> {
    lex_in(source, None)
}

/// Lex the text of the file `origin` into tokens, each span naming the
/// file (`None` for the program's own source), so every position the
/// parser builds from them does.
pub fn lex_in(source: &str, origin: Option<SourceOrigin>) -> Result<Vec<Token>, String> {
    lex_placed(source, &|line, col| Span { line, col, origin })
}

/// Lex text the compiler reads a second time, out of a construct at
/// `at`: a tile's hole or directive header, a string's `{…}`
/// placeholder, or a `for` source's generator. Every token, and every
/// position the parser builds from them, is `at`, in `at`'s file, so a
/// refusal of the text names where the construct is written: a line of
/// the text is no line of the file, and text with no file would name
/// none.
pub fn lex_at(source: &str, at: Span) -> Result<Vec<Token>, String> {
    lex_placed(source, &|_, _| at)
}

/// Lex `source`, the token at `line`, `col` of the text positioned at
/// `at(line, col)` ([`lex_in`], [`lex_at`]).
fn lex_placed(source: &str, at: &dyn Fn(usize, usize) -> Span) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = source.chars().collect();
    let mut pos = 0;
    let mut line = 1;
    let mut col = 1;
    // Set by the `tile` keyword; the next `:=` captures a raw body.
    let mut tile_pending = false;

    while pos < chars.len() {
        let c = chars[pos];

        // Skip whitespace (but track line/col)
        if c == '\n' {
            line += 1;
            col = 1;
            pos += 1;
            // A tile header and its `:=` sit on one line; a header that
            // ends without one is the parser's error to report, not a
            // reason to read the next binding's value as a tile body.
            tile_pending = false;
            continue;
        }
        if c.is_ascii_whitespace() {
            col += 1;
            pos += 1;
            continue;
        }

        // Skip hash comments (# to end of line, YAML-style)
        if c == '#' {
            while pos < chars.len() && chars[pos] != '\n' {
                pos += 1;
            }
            continue;
        }

        // Skip comments (// and /* */)
        if c == '/' && pos + 1 < chars.len() {
            if chars[pos + 1] == '/' {
                // Line comment (// or ///) — skip to end of line
                while pos < chars.len() && chars[pos] != '\n' {
                    pos += 1;
                }
                continue;
            }
            if chars[pos + 1] == '*' {
                // Block comment /* ... */ — skip to closing */
                pos += 2;
                col += 2;
                while pos + 1 < chars.len() {
                    if chars[pos] == '\n' {
                        line += 1;
                        col = 1;
                    }
                    if chars[pos] == '*' && chars[pos + 1] == '/' {
                        pos += 2;
                        col += 2;
                        break;
                    }
                    pos += 1;
                    col += 1;
                }
                continue;
            }
        }

        // Arithmetic operator `/` (not a comment start)
        if c == '/' {
            let span = at(line, col);
            tokens.push(Token {
                kind: TokenKind::Slash,
                span,
            });
            pos += 1;
            col += 1;
            continue;
        }

        let span = at(line, col);

        // A tile binds a wire, so its body follows `:=` like any other
        // binding's value. A block that follows the header directly is
        // left to the parser, which reports the missing `:=`.

        // A heredoc anywhere else is a string literal: `<<<` ... `>>>`
        // with one newline trimmed from each end. This is how a
        // template handed in by a host arrives as an argument, as in
        // `doc := polytile("json", <<< ... >>>)`.
        if !tile_pending
            && chars[pos..].starts_with(&['<', '<', '<'])
            && let Some((body, _, consumed, newlines, end_col)) =
                capture_tile_body(&chars, pos, col)?
        {
            tokens.push(Token {
                kind: TokenKind::StringLit(body),
                span,
            });
            pos += consumed;
            if newlines > 0 {
                line += newlines;
                col = end_col;
            } else {
                col += consumed;
            }
            continue;
        }

        // Two-character operators
        if c == ':' && pos + 1 < chars.len() && chars[pos + 1] == '=' {
            tokens.push(Token {
                kind: TokenKind::ColonEq,
                span,
            });
            pos += 2;
            col += 2;
            if tile_pending {
                tile_pending = false;
                if let Some((body, kind, consumed, newlines, end_col)) =
                    capture_tile_body(&chars, pos, col)?
                {
                    tokens.push(Token {
                        kind: TokenKind::TileBody(body, kind),
                        span: at(line, col),
                    });
                    pos += consumed;
                    if newlines > 0 {
                        line += newlines;
                        col = end_col;
                    } else {
                        col += consumed;
                    }
                }
            }
            continue;
        }
        if c == '-' && pos + 1 < chars.len() && chars[pos + 1] == '>' {
            tokens.push(Token {
                kind: TokenKind::Arrow,
                span,
            });
            pos += 2;
            col += 2;
            continue;
        }

        // Number literal (integer or float).
        // The `-` character is always lexed as `Minus`; negative values
        // are handled by the parser via `UnaryNeg`.
        if c.is_ascii_digit() {
            let start = pos;

            // Check for hex: 0x...
            if pos + 1 < chars.len()
                && chars[pos] == '0'
                && (chars[pos + 1] == 'x' || chars[pos + 1] == 'X')
            {
                pos += 2;
                col += 2;
                let hex_start = pos;
                while pos < chars.len() && chars[pos].is_ascii_hexdigit() {
                    pos += 1;
                    col += 1;
                }
                let hex: String = chars[hex_start..pos].iter().collect();
                let val = u64::from_str_radix(&hex, 16)
                    .map_err(|e| format!("invalid hex literal at {span}: {e}"))?;
                tokens.push(Token {
                    kind: TokenKind::IntLit(val),
                    span,
                });
                continue;
            }

            while pos < chars.len() && chars[pos].is_ascii_digit() {
                pos += 1;
                col += 1;
            }

            // Check for float
            let mut is_float = false;
            if pos < chars.len()
                && chars[pos] == '.'
                && pos + 1 < chars.len()
                && chars[pos + 1].is_ascii_digit()
            {
                is_float = true;
                pos += 1;
                col += 1;
                while pos < chars.len() && chars[pos].is_ascii_digit() {
                    pos += 1;
                    col += 1;
                }
                // Scientific notation
                if pos < chars.len() && (chars[pos] == 'e' || chars[pos] == 'E') {
                    pos += 1;
                    col += 1;
                    if pos < chars.len() && (chars[pos] == '+' || chars[pos] == '-') {
                        pos += 1;
                        col += 1;
                    }
                    while pos < chars.len() && chars[pos].is_ascii_digit() {
                        pos += 1;
                        col += 1;
                    }
                }
            } else if pos < chars.len() && (chars[pos] == 'e' || chars[pos] == 'E') {
                // Scientific notation without a decimal point: 1e10, 2E-3
                is_float = true;
                pos += 1;
                col += 1;
                if pos < chars.len() && (chars[pos] == '+' || chars[pos] == '-') {
                    pos += 1;
                    col += 1;
                }
                while pos < chars.len() && chars[pos].is_ascii_digit() {
                    pos += 1;
                    col += 1;
                }
            }

            // SI suffix literals (polydat_grammar.md §2.3).
            // Suffix attaches to the just-lexed
            // numeric literal when the next 1-2 chars form
            // a known suffix AND the char after the suffix
            // isn't an identifier-continuation character
            // (so `Kilometers` stays a valid identifier
            // following an unrelated `1`).
            let suffix_consumed = match peek_si_suffix(&chars, pos) {
                Some((multiplier, len, is_subunit)) => {
                    pos += len;
                    col += len;
                    Some((multiplier, is_subunit))
                }
                None => None,
            };

            if is_float {
                let num: String = chars[start..pos - suffix_len_consumed(suffix_consumed)]
                    .iter()
                    .collect();
                let mut val: f64 = num
                    .parse()
                    .map_err(|e| format!("invalid float at {span}: {e}"))?;
                if let Some((mult, is_sub)) = suffix_consumed {
                    if is_sub {
                        val /= mult as f64;
                    } else {
                        val *= mult as f64;
                    }
                }
                // SI-promoted floats become U64 when the
                // result is exactly integral (`1.5G` →
                // 1_500_000_000 → U64), per polydat_grammar.md
                // §2.3.
                if suffix_consumed.is_some()
                    && val.fract() == 0.0
                    && val >= 0.0
                    && val <= u64::MAX as f64
                {
                    tokens.push(Token {
                        kind: TokenKind::IntLit(val as u64),
                        span,
                    });
                } else {
                    tokens.push(Token {
                        kind: TokenKind::FloatLit(val),
                        span,
                    });
                }
            } else {
                // Skip trailing underscore separators in int literals
                let num_end = pos - suffix_len_consumed(suffix_consumed);
                let num: String = chars[start..num_end]
                    .iter()
                    .filter(|c| **c != '_')
                    .collect();
                let val: u64 = num
                    .parse()
                    .map_err(|e| format!("invalid integer at {span}: {e}"))?;
                match suffix_consumed {
                    Some((mult, true)) => {
                        // Sub-unit suffix on integer →
                        // float (`5m` = 0.005).
                        let f = val as f64 / mult as f64;
                        tokens.push(Token {
                            kind: TokenKind::FloatLit(f),
                            span,
                        });
                    }
                    Some((mult, false)) => {
                        let v = val.checked_mul(mult).ok_or_else(|| {
                            format!("integer literal with SI suffix overflows u64 at {span}")
                        })?;
                        tokens.push(Token {
                            kind: TokenKind::IntLit(v),
                            span,
                        });
                    }
                    None => {
                        tokens.push(Token {
                            kind: TokenKind::IntLit(val),
                            span,
                        });
                    }
                }
            }
            continue;
        }

        // Single-character tokens
        match c {
            '(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            ')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '[' => {
                tokens.push(Token {
                    kind: TokenKind::LBracket,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            ']' => {
                tokens.push(Token {
                    kind: TokenKind::RBracket,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '{' => {
                tokens.push(Token {
                    kind: TokenKind::LBrace,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '}' => {
                tokens.push(Token {
                    kind: TokenKind::RBrace,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            ',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '=' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    tokens.push(Token {
                        kind: TokenKind::EqEq,
                        span,
                    });
                    pos += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Eq,
                        span,
                    });
                    pos += 1;
                    col += 1;
                }
                continue;
            }
            ':' => {
                tokens.push(Token {
                    kind: TokenKind::Colon,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '*' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '*' {
                    tokens.push(Token {
                        kind: TokenKind::StarStar,
                        span,
                    });
                    pos += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Star,
                        span,
                    });
                    pos += 1;
                    col += 1;
                }
                continue;
            }
            '%' => {
                tokens.push(Token {
                    kind: TokenKind::Percent,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '^' => {
                tokens.push(Token {
                    kind: TokenKind::Caret,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '<' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '<' {
                    tokens.push(Token {
                        kind: TokenKind::ShiftLeft,
                        span,
                    });
                    pos += 2;
                    col += 2;
                } else if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    tokens.push(Token {
                        kind: TokenKind::LtEq,
                        span,
                    });
                    pos += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Lt,
                        span,
                    });
                    pos += 1;
                    col += 1;
                }
                continue;
            }
            '>' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '>' {
                    tokens.push(Token {
                        kind: TokenKind::ShiftRight,
                        span,
                    });
                    pos += 2;
                    col += 2;
                } else if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    tokens.push(Token {
                        kind: TokenKind::GtEq,
                        span,
                    });
                    pos += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Gt,
                        span,
                    });
                    pos += 1;
                    col += 1;
                }
                continue;
            }
            '.' => {
                tokens.push(Token {
                    kind: TokenKind::Dot,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '&' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '&' {
                    tokens.push(Token {
                        kind: TokenKind::AmpAmp,
                        span,
                    });
                    pos += 2;
                    col += 2;
                    continue;
                }
                tokens.push(Token {
                    kind: TokenKind::Ampersand,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '|' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '|' {
                    tokens.push(Token {
                        kind: TokenKind::PipePipe,
                        span,
                    });
                    pos += 2;
                    col += 2;
                    continue;
                }
                tokens.push(Token {
                    kind: TokenKind::Pipe,
                    span,
                });
                pos += 1;
                col += 1;
                continue;
            }
            '!' => {
                if pos + 1 < chars.len() && chars[pos + 1] == '=' {
                    tokens.push(Token {
                        kind: TokenKind::BangEq,
                        span,
                    });
                    pos += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Bang,
                        span,
                    });
                    pos += 1;
                    col += 1;
                }
                continue;
            }
            _ => {}
        }

        // String literal (double-quoted or single-quoted)
        if c == '"' || c == '\'' {
            let quote = c;
            pos += 1;
            col += 1;
            let mut s = String::new();
            while pos < chars.len() && chars[pos] != quote {
                if chars[pos] == '\\' && pos + 1 < chars.len() {
                    pos += 1;
                    col += 1;
                    match chars[pos] {
                        'n' => s.push('\n'),
                        't' => s.push('\t'),
                        '\\' => s.push('\\'),
                        c if c == quote => s.push(c),
                        other => {
                            s.push('\\');
                            s.push(other);
                        }
                    }
                } else {
                    s.push(chars[pos]);
                }
                pos += 1;
                col += 1;
            }
            if pos < chars.len() {
                pos += 1; // skip closing quote
                col += 1;
            } else {
                return Err(format!("unterminated string at {span}"));
            }
            tokens.push(Token {
                kind: TokenKind::StringLit(s),
                span,
            });
            continue;
        }

        // Identifier or keyword
        if c.is_ascii_alphabetic() || c == '_' {
            let start = pos;
            while pos < chars.len() && (chars[pos].is_ascii_alphanumeric() || chars[pos] == '_') {
                pos += 1;
                col += 1;
            }
            let word: String = chars[start..pos].iter().collect();
            let kind = match word.as_str() {
                "const" => TokenKind::Const,
                "input" => TokenKind::Input,
                "extern" => TokenKind::Extern,
                "shared" => TokenKind::Shared,
                "volatile" => TokenKind::Volatile,
                "cursor" => TokenKind::Cursor,
                "type" => TokenKind::Type,
                "over" => TokenKind::Over,
                "pragma" => TokenKind::Pragma,
                "_" => TokenKind::Underscore,
                "tile" => {
                    tile_pending = true;
                    TokenKind::Tile
                }
                "for" => {
                    // A comprehension written as an argument of a call,
                    // as a list literal's element, or as a parameter's
                    // type, is one item of a list: it ends at a comma
                    // that begins no further clause.
                    let open = tokens.iter().fold(0i64, |depth, t| match t.kind {
                        TokenKind::LParen | TokenKind::LBracket => depth + 1,
                        TokenKind::RParen | TokenKind::RBracket => depth - 1,
                        _ => depth,
                    });
                    // A `(` that groups, `(for k in 1, 2) / 6`, opens
                    // no list: only a call's does, after its name.
                    let before = tokens.len().checked_sub(2).map(|i| &tokens[i].kind);
                    let in_list = open > 0
                        && match tokens.last().map(|t| &t.kind) {
                            Some(TokenKind::LParen) => {
                                matches!(before, Some(TokenKind::Ident(_)))
                            }
                            Some(TokenKind::LBracket | TokenKind::Comma | TokenKind::Colon) => true,
                            _ => false,
                        };
                    // A string that does not close on its line is refused
                    // where it opens: the header would otherwise run on
                    // through the lines after it, inside an open bracket.
                    let (text, consumed) = match capture_for_text(&chars, pos, in_list) {
                        Ok(captured) => captured,
                        Err(quote) => {
                            let (mut l, mut c) = (line, col);
                            for ch in &chars[pos..quote] {
                                if *ch == '\n' {
                                    l += 1;
                                    c = 1;
                                } else {
                                    c += 1;
                                }
                            }
                            return Err(format!(
                                "unterminated string at {}: a string in a `for` header closes on \
                                 the line it opens on (polydat_grammar.md §16.1)",
                                at(l, c)
                            ));
                        }
                    };
                    // A bracketed union runs across lines: the position keeps
                    // counting them.
                    for c in &chars[pos..pos + consumed] {
                        if *c == '\n' {
                            line += 1;
                            col = 1;
                        } else {
                            col += 1;
                        }
                    }
                    pos += consumed;
                    tokens.push(Token {
                        kind: TokenKind::For(text),
                        span,
                    });
                    continue;
                }
                _ => TokenKind::Ident(word),
            };
            tokens.push(Token { kind, span });
            continue;
        }

        return Err(format!("unexpected character '{c}' at {}", at(line, col)));
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: at(line, col),
    });
    Ok(tokens)
}

/// Capture a raw tile body after `tile ... :=` (polytile.md §2.1).
///
/// Skips whitespace, then: a `{` or `[` starts a balanced, string-aware
/// block that includes its brackets; `<<<` starts a heredoc ending at
/// `>>>`, with one leading and one trailing newline trimmed. Anything
/// else, such as a string literal, is left to the main loop and `None`
/// is returned. On success returns the body, its kind, the chars
/// consumed from `start`, the newlines crossed, and the column after
/// the body.
type TileBodyCapture = (String, crate::ast::TileBodyKind, usize, usize, usize);

fn capture_tile_body(
    chars: &[char],
    start: usize,
    start_col: usize,
) -> Result<Option<TileBodyCapture>, String> {
    use crate::ast::TileBodyKind;
    let mut pos = start;
    let mut col = start_col;
    let mut newlines = 0;
    while pos < chars.len() && chars[pos].is_whitespace() {
        if chars[pos] == '\n' {
            newlines += 1;
            col = 1;
        } else {
            col += 1;
        }
        pos += 1;
    }
    if pos >= chars.len() {
        return Ok(None);
    }
    let body_start = pos;
    let kind;
    match chars[pos] {
        '{' | '[' => {
            kind = TileBodyKind::Block;
            let mut depth = 0i32;
            let mut quote: Option<char> = None;
            loop {
                if pos >= chars.len() {
                    return Err("unterminated tile body: block never closed".to_string());
                }
                let c = chars[pos];
                if c == '\n' {
                    newlines += 1;
                    col = 0;
                }
                if let Some(q) = quote {
                    if c == '\\' && pos + 1 < chars.len() {
                        pos += 2;
                        col += 2;
                        continue;
                    }
                    if c == q {
                        quote = None;
                    }
                } else {
                    match c {
                        '"' => quote = Some(c),
                        '{' | '[' => depth += 1,
                        '}' | ']' => depth -= 1,
                        _ => {}
                    }
                }
                pos += 1;
                col += 1;
                if depth == 0 && quote.is_none() {
                    break;
                }
            }
        }
        '<' if chars[pos..].starts_with(&['<', '<', '<']) => {
            kind = TileBodyKind::Heredoc;
            pos += 3;
            col += 3;
            let text_start = pos;
            loop {
                if pos + 2 >= chars.len() {
                    return Err(
                        "unterminated tile body: heredoc never closed with `>>>`".to_string()
                    );
                }
                if chars[pos..].starts_with(&['>', '>', '>']) {
                    break;
                }
                if chars[pos] == '\n' {
                    newlines += 1;
                    col = 0;
                }
                pos += 1;
                col += 1;
            }
            let mut text: String = chars[text_start..pos].iter().collect();
            if let Some(t) = text.strip_prefix('\n') {
                text = t.to_string();
            }
            if let Some(t) = text.strip_suffix('\n') {
                text = t.to_string();
            }
            pos += 3;
            col += 3;
            return Ok(Some((text, kind, pos - start, newlines, col)));
        }
        _ => return Ok(None),
    }
    let text: String = chars[body_start..pos].iter().collect();
    Ok(Some((
        dedent_block(&text),
        kind,
        pos - start,
        newlines,
        col,
    )))
}

/// A block body keeps the author's layout but not the indentation of
/// the statement it sits in: the common leading whitespace of the lines
/// after the first is removed, so a tile declared inside a `for` body
/// renders the same bytes as one at top level.
fn dedent_block(text: &str) -> String {
    let mut lines = text.split('\n');
    let first = lines.next().unwrap_or("");
    let rest: Vec<&str> = lines.collect();
    let indent = rest
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.chars().take_while(|c| *c == ' ' || *c == '\t').count())
        .min()
        .unwrap_or(0);
    if indent == 0 {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    out.push_str(first);
    for line in rest {
        out.push('\n');
        let skip = line
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .count()
            .min(indent);
        out.push_str(&line.chars().skip(skip).collect::<String>());
    }
    out
}

/// Capture the raw comprehension text after a `for` keyword.
///
/// Scans from `start` until a `{` at paren/bracket depth zero, a `)`
/// or `]` the text did not open, or a newline, stopping early at a
/// `//` or `#` comment. String literals are skipped whole so braces and
/// commas inside them do not count. Returns the trimmed text and the
/// number of chars consumed; the `{`, the closer and the newline are
/// left for the main loop. A string literal closes on the line it opens
/// on: one that meets the end of its line or of the text unclosed is
/// refused with the offset of its opening quote, since inside a bracket
/// the capture would otherwise run on through the lines after it
/// (polydat_grammar.md §16.1).
///
/// `in_list` says the comprehension is one item of a list, a call's
/// argument (`fold(for i in 0..{n}, step, 0.0)`) or a parameter's type
/// (`source: for`): there it also ends at a comma at depth zero that
/// does not begin another clause (`, j in 0..3`), and the comma is left
/// for the main loop. A list source in such a comprehension is written
/// in brackets, `k in [1, 2, 3]`, since its bare form's commas would
/// end it.
fn capture_for_text(chars: &[char], start: usize, in_list: bool) -> Result<(String, usize), usize> {
    let mut pos = start;
    let mut depth = 0usize;
    let mut text = String::new();
    while pos < chars.len() {
        let c = chars[pos];
        match c {
            '\n' if depth == 0 => break,
            '\n' => {
                // Inside brackets the capture runs on: a union's members
                // sit one per line (comprehension_forms.md §8.2).
                text.push(' ');
                pos += 1;
                continue;
            }
            '{' if depth == 0 => {
                // `{name}` inside a `where` predicate is a coordinate
                // reference, not the start of the block. A block brace
                // is never immediately followed by an identifier and a
                // closing brace.
                match placeholder_len(chars, pos) {
                    Some(n) => {
                        text.extend(chars[pos..pos + n].iter());
                        pos += n;
                        continue;
                    }
                    None => break,
                }
            }
            '#' if depth == 0 => break,
            '/' if depth == 0 && pos + 1 < chars.len() && chars[pos + 1] == '/' => break,
            '#' => {
                skip_comment(chars, &mut pos);
                continue;
            }
            '/' if pos + 1 < chars.len() && chars[pos + 1] == '/' => {
                skip_comment(chars, &mut pos);
                continue;
            }
            '"' | '\'' => {
                let quote = c;
                let opened = pos;
                text.push(c);
                pos += 1;
                while pos < chars.len() && chars[pos] != quote && chars[pos] != '\n' {
                    if chars[pos] == '\\' && pos + 1 < chars.len() && chars[pos + 1] != '\n' {
                        text.push(chars[pos]);
                        pos += 1;
                    }
                    text.push(chars[pos]);
                    pos += 1;
                }
                if pos < chars.len() && chars[pos] == quote {
                    text.push(quote);
                    pos += 1;
                } else {
                    return Err(opened);
                }
                continue;
            }
            '(' | '[' => depth += 1,
            ',' if depth == 0 && in_list && !begins_clause(chars, pos + 1) => break,
            // A closer the text never opened closes a bracket around
            // the `for`, as in `(!for k in 1..3)`, which the printer
            // writes: the comprehension ends before it.
            ')' | ']' if depth == 0 => break,
            ')' | ']' => depth -= 1,
            _ => {}
        }
        text.push(c);
        pos += 1;
    }
    Ok((text.trim().to_string(), pos - start))
}

/// Whether a comprehension clause, `name in …`, begins at `at`, after
/// any whitespace: what a comma inside a comprehension that is one item
/// of a list must be followed by for the comprehension to go on past it
/// ([`capture_for_text`]).
fn begins_clause(chars: &[char], at: usize) -> bool {
    let mut pos = at;
    let skip = |pos: &mut usize| {
        while *pos < chars.len() && chars[*pos].is_whitespace() {
            *pos += 1;
        }
    };
    skip(&mut pos);
    let name = |pos: &mut usize| {
        let start = *pos;
        while *pos < chars.len() && (chars[*pos].is_ascii_alphanumeric() || chars[*pos] == '_') {
            *pos += 1;
        }
        *pos > start && !chars[start].is_ascii_digit()
    };
    if chars.get(pos) == Some(&'(') {
        // A zip group's names, `(a, b) in …`.
        pos += 1;
        loop {
            skip(&mut pos);
            if !name(&mut pos) {
                return false;
            }
            skip(&mut pos);
            match chars.get(pos) {
                Some(',') => pos += 1,
                Some(')') => {
                    pos += 1;
                    break;
                }
                _ => return false,
            }
        }
    } else {
        if !name(&mut pos) || pos >= chars.len() || !chars[pos].is_whitespace() {
            return false;
        }
    }
    skip(&mut pos);
    chars.get(pos) == Some(&'i')
        && chars.get(pos + 1) == Some(&'n')
        && chars
            .get(pos + 2)
            .is_none_or(|c| !(c.is_ascii_alphanumeric() || *c == '_'))
}

/// Length of a placeholder starting at `pos`, if the text there is
/// one: `{identifier}`, a member path `{rec.xs}`, or a composed name
/// whose parts are themselves placeholders, `{limit_{k}}`
/// (comprehension_forms.md §3.1.5). A block's brace is followed by
/// whitespace or a statement, never by a name and a closing brace alone.
pub(crate) fn placeholder_len(chars: &[char], pos: usize) -> Option<usize> {
    let mut i = pos + 1;
    let first = *chars.get(i)?;
    if !(first.is_ascii_alphabetic() || first == '_' || first == '{') {
        return None;
    }
    loop {
        match chars.get(i)? {
            c if c.is_ascii_alphanumeric() || *c == '_' || *c == '.' => i += 1,
            '{' => i += placeholder_len(chars, i)?,
            '}' => return Some(i + 1 - pos),
            _ => return None,
        }
    }
}

/// Peek for an SI suffix (polydat_grammar.md §2.3) at `pos`. Returns `Some((multiplier, len, is_subunit))`
/// on a match, `None` otherwise.
///
/// Two-char binary suffixes (`Ki`, `Mi`, `Gi`, `Ti`, `Pi`)
/// are checked first to avoid `K` greedy-eating the `K` of
/// `Ki`. Decimal suffixes (`K`, `M`, `G`, `T`, `P`) and sub-
/// unit suffixes (`m`, `u`, `n`) are length-1.
///
/// A match requires the char *after* the suffix to NOT be
/// an identifier-continuation character — so `1Kilometers`
/// stays as IntLit(1) + Ident("Kilometers"), not `1000000`.
fn peek_si_suffix(chars: &[char], pos: usize) -> Option<(u64, usize, bool)> {
    if pos >= chars.len() {
        return None;
    }
    // Try 2-char binary suffixes first.
    if pos + 1 < chars.len() && chars[pos + 1] == 'i' {
        let mult = match chars[pos] {
            'K' => 1u64 << 10,
            'M' => 1u64 << 20,
            'G' => 1u64 << 30,
            'T' => 1u64 << 40,
            'P' => 1u64 << 50,
            _ => 0,
        };
        if mult > 0 {
            // Check that the suffix isn't part of an identifier.
            let next = chars.get(pos + 2);
            if !next.is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_') {
                return Some((mult, 2, false));
            }
        }
    }
    // 1-char decimal suffixes.
    let (mult, is_subunit) = match chars[pos] {
        'K' => (1_000u64, false),
        'M' => (1_000_000u64, false),
        'G' => (1_000_000_000u64, false),
        'T' => (1_000_000_000_000u64, false),
        'P' => (1_000_000_000_000_000u64, false),
        'm' => (1_000u64, true),         // 10⁻³
        'u' => (1_000_000u64, true),     // 10⁻⁶
        'n' => (1_000_000_000u64, true), // 10⁻⁹
        _ => return None,
    };
    let next = chars.get(pos + 1);
    if !next.is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_') {
        Some((mult, 1, is_subunit))
    } else {
        None
    }
}

/// Length consumed for the SI suffix, or 0 when no suffix
/// was applied. Used by the numeric-literal branch to
/// recover the digit-only end-position when slicing the
/// literal text out for parsing.
fn suffix_len_consumed(suffix: Option<(u64, bool)>) -> usize {
    match suffix {
        // We applied either a 1-char or 2-char suffix; the
        // caller only stored the multiplier and is_subunit
        // pair, so we re-derive: binary multipliers (powers
        // of 2 from 2^10 up) take 2 chars, others take 1.
        Some((m, _)) => {
            if m.is_power_of_two() && m >= (1 << 10) {
                2
            } else {
                1
            }
        }
        None => 0,
    }
}

/// Advance `pos` past a line comment inside a bracketed `for` capture:
/// to the newline, which the caller then folds into the capture.
fn skip_comment(chars: &[char], pos: &mut usize) {
    while *pos < chars.len() && chars[*pos] != '\n' {
        *pos += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Text lexed at a position takes that position, in its file, for
    /// every token and for a refusal of the text, whatever line of the
    /// text the token is on.
    #[test]
    fn text_lexed_at_a_position_is_at_that_position() {
        let at = Span {
            line: 7,
            col: 3,
            origin: Some(SourceOrigin::named("lib.polydat")),
        };
        let tokens = lex_at("f(x,\n  y)", at).unwrap();
        assert!(tokens.iter().all(|t| t.span == at), "{tokens:?}");
        let refused = lex_at("x $ y", at).unwrap_err();
        assert_eq!(
            refused,
            "unexpected character '$' at lib.polydat line 7, col 3"
        );
    }

    /// The comprehension after `for` ends at a closer it did not open,
    /// so a `for` inside brackets, as the printer writes an operand,
    /// leaves the closer to the expression.
    #[test]
    fn a_for_in_brackets_leaves_the_closer() {
        let tokens = lex("x := (!for k in [1, 2])\ny := 1").unwrap();
        let kinds: Vec<&TokenKind> = tokens.iter().map(|t| &t.kind).collect();
        assert!(
            kinds
                .iter()
                .any(|k| matches!(k, TokenKind::For(text) if text == "k in [1, 2]")),
            "{kinds:?}"
        );
        assert!(
            kinds.iter().any(|k| matches!(k, TokenKind::RParen)),
            "{kinds:?}"
        );
    }

    #[test]
    fn lex_cycle_binding() {
        let tokens = lex("seed := hash(cycle)").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Ident(ref s) if s == "seed"));
        assert!(matches!(tokens[1].kind, TokenKind::ColonEq));
        assert!(matches!(tokens[2].kind, TokenKind::Ident(ref s) if s == "hash"));
        assert!(matches!(tokens[3].kind, TokenKind::LParen));
        assert!(matches!(tokens[4].kind, TokenKind::Ident(ref s) if s == "cycle"));
        assert!(matches!(tokens[5].kind, TokenKind::RParen));
    }

    #[test]
    fn lex_const_binding() {
        let tokens = lex("const lut := dist_normal(72.0, 5.0)").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Const));
        assert!(matches!(tokens[1].kind, TokenKind::Ident(ref s) if s == "lut"));
        assert!(matches!(tokens[2].kind, TokenKind::ColonEq));
        assert!(matches!(tokens[3].kind, TokenKind::Ident(ref s) if s == "dist_normal"));
        assert!(matches!(tokens[5].kind, TokenKind::FloatLit(v) if v == 72.0));
        assert!(matches!(tokens[7].kind, TokenKind::FloatLit(v) if v == 5.0));
    }

    #[test]
    fn lex_input_keyword_tuple() {
        let tokens = lex("input (cycle: u64, thread: u64)").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Input));
        assert!(matches!(tokens[1].kind, TokenKind::LParen));
        assert!(matches!(tokens[2].kind, TokenKind::Ident(ref s) if s == "cycle"));
    }

    #[test]
    fn lex_destructuring() {
        let tokens = lex("(a, b, c) := mixed_radix(cycle, 100, 1000, 0)").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::LParen));
        assert!(matches!(tokens[1].kind, TokenKind::Ident(ref s) if s == "a"));
    }

    #[test]
    fn lex_string_with_interpolation() {
        let tokens = lex(r#"id := "{code}-{seq}""#).unwrap();
        // id(0) :=(1) string(2)
        assert!(matches!(tokens[2].kind, TokenKind::StringLit(ref s) if s == "{code}-{seq}"));
    }

    #[test]
    fn lex_named_args() {
        let tokens = lex("dist_normal(mean: 72.0, stddev: 5.0)").unwrap();
        assert!(matches!(tokens[2].kind, TokenKind::Ident(ref s) if s == "mean"));
        assert!(matches!(tokens[3].kind, TokenKind::Colon));
        assert!(matches!(tokens[4].kind, TokenKind::FloatLit(v) if v == 72.0));
    }

    #[test]
    fn lex_array_literal() {
        let tokens = lex("[60.0, 20.0, 15.0, 5.0]").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::LBracket));
        assert!(matches!(tokens[1].kind, TokenKind::FloatLit(v) if v == 60.0));
        assert!(matches!(tokens[8].kind, TokenKind::RBracket));
    }

    #[test]
    fn lex_comments_stripped() {
        let tokens = lex("// this is a comment\nseed := hash(cycle)").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Ident(ref s) if s == "seed"));
    }

    #[test]
    fn lex_arrow() {
        let tokens = lex("(x: u64) -> (y: u64)").unwrap();
        // ( x : u64 ) -> ...
        // 0 1 2  3  4  5
        assert!(matches!(tokens[5].kind, TokenKind::Arrow));
    }

    #[test]
    fn lex_large_int() {
        let tokens = lex("1710000000000").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::IntLit(1710000000000)));
    }

    #[test]
    fn lex_hex_int() {
        let tokens = lex("0xFF").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::IntLit(255)));
    }

    #[test]
    fn lex_block_comment() {
        let tokens = lex("a := /* skip this */ hash(b)").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Ident(ref s) if s == "a"));
        assert!(matches!(tokens[1].kind, TokenKind::ColonEq));
        assert!(matches!(tokens[2].kind, TokenKind::Ident(ref s) if s == "hash"));
    }

    #[test]
    fn lex_block_comment_multiline() {
        let tokens = lex("a := 42\n/* this\nis\na\nblock */\nb := 7").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Ident(ref s) if s == "a"));
        assert!(matches!(tokens[2].kind, TokenKind::IntLit(42)));
        assert!(matches!(tokens[3].kind, TokenKind::Ident(ref s) if s == "b"));
    }

    #[test]
    fn lex_doc_comment() {
        // Triple-slash doc comments are stripped like line comments
        let tokens = lex("/// doc comment\nseed := hash(cycle)").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Ident(ref s) if s == "seed"));
    }

    #[test]
    fn lex_input_keyword_bare() {
        let tokens = lex("input cycle: u64").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Input));
        assert!(matches!(tokens[1].kind, TokenKind::Ident(ref s) if s == "cycle"));
        assert!(matches!(tokens[2].kind, TokenKind::Colon));
        assert!(matches!(tokens[3].kind, TokenKind::Ident(ref s) if s == "u64"));
    }

    #[test]
    fn lex_arithmetic_operators() {
        let tokens = lex("a + b * 2.0 - c / d % e ^ f").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Ident(ref s) if s == "a"));
        assert!(matches!(tokens[1].kind, TokenKind::Plus));
        assert!(matches!(tokens[2].kind, TokenKind::Ident(ref s) if s == "b"));
        assert!(matches!(tokens[3].kind, TokenKind::Star));
        assert!(matches!(tokens[4].kind, TokenKind::FloatLit(v) if v == 2.0));
        assert!(matches!(tokens[5].kind, TokenKind::Minus));
        assert!(matches!(tokens[6].kind, TokenKind::Ident(ref s) if s == "c"));
        assert!(matches!(tokens[7].kind, TokenKind::Slash));
        assert!(matches!(tokens[8].kind, TokenKind::Ident(ref s) if s == "d"));
        assert!(matches!(tokens[9].kind, TokenKind::Percent));
        assert!(matches!(tokens[10].kind, TokenKind::Ident(ref s) if s == "e"));
        assert!(matches!(tokens[11].kind, TokenKind::Caret));
        assert!(matches!(tokens[12].kind, TokenKind::Ident(ref s) if s == "f"));
    }

    #[test]
    fn lex_minus_binary_vs_negative_literal() {
        // After an identifier, `-` is a binary Minus, not a negative literal.
        let tokens = lex("x - 3").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Ident(ref s) if s == "x"));
        assert!(matches!(tokens[1].kind, TokenKind::Minus));
        assert!(matches!(tokens[2].kind, TokenKind::IntLit(3)));
    }

    #[test]
    fn lex_negative_via_minus_token() {
        // `-3.0` is lexed as Minus + FloatLit(3.0); the parser
        // handles negation via UnaryNeg.
        let tokens = lex("-3.0").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Minus));
        assert!(matches!(tokens[1].kind, TokenKind::FloatLit(v) if v == 3.0));

        // `-3` is Minus + IntLit(3).
        let tokens = lex("-3").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Minus));
        assert!(matches!(tokens[1].kind, TokenKind::IntLit(3)));
    }

    #[test]
    fn lex_scientific_notation() {
        let tokens = lex("1e10").unwrap();
        assert!(matches!(&tokens[0].kind, TokenKind::FloatLit(v) if (*v - 1e10).abs() < 1e5));
    }

    #[test]
    fn lex_scientific_notation_negative_exponent() {
        let tokens = lex("1e-10").unwrap();
        assert!(matches!(&tokens[0].kind, TokenKind::FloatLit(v) if *v > 0.0 && *v < 1e-5));
    }

    #[test]
    fn lex_scientific_notation_with_decimal() {
        let tokens = lex("2.5e3").unwrap();
        assert!(matches!(&tokens[0].kind, TokenKind::FloatLit(v) if (*v - 2500.0).abs() < 0.1));
    }

    #[test]
    fn lex_scientific_notation_positive_exponent() {
        let tokens = lex("3E+5").unwrap();
        assert!(matches!(&tokens[0].kind, TokenKind::FloatLit(v) if (*v - 3e5).abs() < 1.0));
    }

    #[test]
    fn lex_sci_uppercase_e() {
        let t = lex("2.5E3").unwrap();
        assert!(matches!(&t[0].kind, TokenKind::FloatLit(v) if (*v - 2500.0).abs() < 0.1));
    }

    #[test]
    fn lex_sci_explicit_positive_exp() {
        let t = lex("1e+10").unwrap();
        assert!(matches!(&t[0].kind, TokenKind::FloatLit(v) if (*v - 1e10).abs() < 1e5));
    }

    #[test]
    fn lex_sci_decimal_negative_exp() {
        let t = lex("3.14e-2").unwrap();
        assert!(matches!(&t[0].kind, TokenKind::FloatLit(v) if (*v - 0.0314).abs() < 0.001));
    }

    #[test]
    fn lex_sci_zero_exponent() {
        let t = lex("0.5e0").unwrap();
        assert!(matches!(&t[0].kind, TokenKind::FloatLit(v) if (*v - 0.5).abs() < 0.001));
    }

    #[test]
    fn lex_sci_very_small() {
        let t = lex("1e-300").unwrap();
        assert!(matches!(&t[0].kind, TokenKind::FloatLit(v) if *v > 0.0 && *v < 1e-299));
    }

    #[test]
    fn lex_sci_uppercase_no_decimal() {
        let t = lex("1E10").unwrap();
        assert!(matches!(&t[0].kind, TokenKind::FloatLit(v) if (*v - 1e10).abs() < 1e5));
    }

    #[test]
    fn lex_slash_vs_comment() {
        // Single `/` is Slash, `//` is a comment.
        let tokens = lex("a / b // comment").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::Ident(ref s) if s == "a"));
        assert!(matches!(tokens[1].kind, TokenKind::Slash));
        assert!(matches!(tokens[2].kind, TokenKind::Ident(ref s) if s == "b"));
        assert!(matches!(tokens[3].kind, TokenKind::Eof));
    }

    // ── SI suffixes (polydat_grammar.md §2.3) ──

    #[test]
    fn lex_si_decimal_k_m_g_t_p() {
        let tokens = lex("1K 1M 1G 1T 1P").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::IntLit(1_000)));
        assert!(matches!(tokens[1].kind, TokenKind::IntLit(1_000_000)));
        assert!(matches!(tokens[2].kind, TokenKind::IntLit(1_000_000_000)));
        assert!(matches!(
            tokens[3].kind,
            TokenKind::IntLit(1_000_000_000_000)
        ));
        assert!(matches!(
            tokens[4].kind,
            TokenKind::IntLit(1_000_000_000_000_000)
        ));
    }

    #[test]
    fn lex_si_binary_ki_mi_gi_ti_pi() {
        let tokens = lex("1Ki 1Mi 1Gi 1Ti 1Pi").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::IntLit(1024)));
        assert!(matches!(tokens[1].kind, TokenKind::IntLit(1_048_576)));
        assert!(matches!(tokens[2].kind, TokenKind::IntLit(1_073_741_824)));
        assert!(matches!(
            tokens[3].kind,
            TokenKind::IntLit(1_099_511_627_776)
        ));
        assert!(matches!(
            tokens[4].kind,
            TokenKind::IntLit(1_125_899_906_842_624)
        ));
    }

    #[test]
    fn lex_si_subunit_m_u_n() {
        // Sub-unit suffixes promote integer to float (5m = 0.005).
        let tokens = lex("5m 5u 5n").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::FloatLit(v) if (v - 0.005).abs() < 1e-12));
        assert!(matches!(tokens[1].kind, TokenKind::FloatLit(v) if (v - 0.000_005).abs() < 1e-15));
        assert!(
            matches!(tokens[2].kind, TokenKind::FloatLit(v) if (v - 0.000_000_005).abs() < 1e-18)
        );
    }

    #[test]
    fn lex_si_float_base_with_decimal_suffix() {
        // 1.5K = 1500, integral → IntLit per polydat_grammar.md §2.3
        let tokens = lex("1.5K").unwrap();
        assert!(
            matches!(tokens[0].kind, TokenKind::IntLit(1_500)),
            "1.5K should be IntLit(1500), got {:?}",
            tokens[0].kind
        );
    }

    #[test]
    fn lex_si_float_base_non_integral_stays_float() {
        // 1.5G = 1_500_000_000.0 — integral → IntLit
        // 1.5K = 1500 — integral → IntLit
        // 1.25K = 1250 — integral → IntLit
        // To force float: an irrational-result combination.
        // 0.001K = 1.0 → still integral → IntLit. Hmm. Let's
        // try a sub-unit float: 1.5m = 0.0015, non-integral.
        let tokens = lex("1.5m").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::FloatLit(v) if (v - 0.0015).abs() < 1e-12));
    }

    #[test]
    fn lex_si_kilometers_stays_identifier() {
        // The K of `Kilometers` is followed by an
        // identifier-cont char; suffix doesn't apply.
        let tokens = lex("1 Kilometers").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::IntLit(1)));
        assert!(matches!(tokens[1].kind, TokenKind::Ident(ref s) if s == "Kilometers"));
    }

    #[test]
    fn lex_si_overflow_errors_loud() {
        // 1P × 1000 doesn't overflow but multiplying by P
        // a value already at u64::MAX/1000 + 1 would. Use
        // a value that 1P would overflow: 100000P = 10^20 > u64::MAX.
        let err = lex("100000P").unwrap_err();
        assert!(err.contains("overflows u64"), "{err}");
    }

    #[test]
    fn lex_si_in_range_expression() {
        // SI literals work in range positions, as in
        // `1K..1M..100K`. The lexer does not interpret
        // ranges; it produces the numeric tokens.
        let tokens = lex("1K..1M..100K").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::IntLit(1_000)));
        // The IntLits' positions depend on how `..` is
        // tokenized, so the test walks the IntLits rather than
        // indexing them.
        let int_lits: Vec<u64> = tokens
            .iter()
            .filter_map(|t| match &t.kind {
                TokenKind::IntLit(v) => Some(*v),
                _ => None,
            })
            .collect();
        assert_eq!(int_lits, vec![1_000, 1_000_000, 100_000]);
    }

    #[test]
    fn lex_si_disambiguation_two_char_first() {
        // `1Ki` should match the 2-char binary suffix, NOT
        // 1-char `K` followed by `i` identifier.
        let tokens = lex("1Ki").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::IntLit(1024)));
        // No leftover identifier after the suffix.
        assert!(matches!(tokens[1].kind, TokenKind::Eof));
    }

    #[test]
    fn lex_si_followed_by_operator_applies_suffix() {
        // `1K+5` — `K` followed by `+` (not ident-cont) → suffix applies.
        let tokens = lex("1K+5").unwrap();
        assert!(matches!(tokens[0].kind, TokenKind::IntLit(1000)));
        assert!(matches!(tokens[1].kind, TokenKind::Plus));
        assert!(matches!(tokens[2].kind, TokenKind::IntLit(5)));
    }
}

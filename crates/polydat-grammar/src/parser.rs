// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Recursive descent parser for the Polydat DSL.
//!
//! Parses a token stream (from the lexer) into an AST.
//! Infix arithmetic expressions (`+`, `-`, `*`, `/`, `%`, `^`) are
//! handled by a Pratt (precedence-climbing) parser that produces
//! `Expr::BinOp` nodes, later desugared by the compiler into
//! function calls.
//!
//! ## String interpolation
//!
//! String literals containing `{ … }` placeholders
//! (polydat_grammar.md §9) are desugared to a `printf` call over
//! the placeholder bodies. The bodies are parsed as full Polydat
//! expressions via [`parse_expression`] — same entry the rest of
//! the language uses — so anything that can appear on a binding
//! right-hand side can appear inside a placeholder.
//!
//! Examples:
//!
//! - `"hello"` — no placeholders → `Expr::StringLit("hello")`.
//! - `"{name}"` — bare identifier → `printf("{}", name)`.
//! - `"x={a + b}"` — infix expression → `printf("x={}", a + b)`.
//! - `"{format_u64(hash(cycle), 10)}@example.com"` — nested call
//!   → `printf("{}@example.com", format_u64(hash(cycle), 10))`.
//! - `"{row.id}"` — field access → `printf("{}", row.id)`.
//! - `"{{literal braces}}"` — escaped → stays a `StringLit` (printf
//!   emits `{` / `}` from `{{` / `}}` at format time).
//! - `"x={:05}"` — printf format spec, not a Polydat expression → stays
//!   a `StringLit`; the user is calling printf by hand.
//! - `"missing close {abc"` — unterminated placeholder → stays a
//!   `StringLit`.
//!
//! The desugaring is pure syntactic sugar. The resulting `printf`
//! call goes through the standard binding/assembly path: each
//! placeholder expression compiles to a node, the printf node
//! ingests their outputs as wires, and at evaluation time
//! `Value::to_display_string()` renders each input into its slot.
//! No special runtime support is needed beyond `printf`.

use crate::ast::*;
use crate::lexer::{Span, Token, TokenKind};

/// The rule every comma-separated list keeps, as a refusal of one that
/// breaks it states it (polydat_grammar.md §1.4).
pub(crate) const LIST_RULE: &str = "a list holds a value between each two commas, and no comma \
                                    before its first element or after its last \
                                    (polydat_grammar.md §1.4)";

/// Parser state.
struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    /// The delimiters and sigil a tile is read under when it names
    /// none of its own: the host's, when one supplied them.
    tile_defaults: TileOptions,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            tile_defaults: TileOptions::default(),
        }
    }

    fn peek(&self) -> &TokenKind {
        &self.tokens[self.pos].kind
    }

    fn span(&self) -> Span {
        self.tokens[self.pos].span
    }

    /// The kind of the token after the current one, or the current one
    /// at the end of the input.
    fn peek_next(&self) -> &TokenKind {
        &self.tokens[(self.pos + 1).min(self.tokens.len() - 1)].kind
    }

    /// Whether the current token is a `.` that begins a member access:
    /// one not followed by another `.`, which with it is a range's `..`
    /// (a slice's, `x[a..b]`, polydat_grammar.md §6.4).
    fn at_member_dot(&self) -> bool {
        matches!(self.peek(), TokenKind::Dot) && !matches!(self.peek_next(), TokenKind::Dot)
    }

    /// Whether the current token is the `..` of a range.
    fn at_range_dots(&self) -> bool {
        matches!(self.peek(), TokenKind::Dot) && matches!(self.peek_next(), TokenKind::Dot)
    }

    /// Whether the current token is on the line of the token before it,
    /// so a `[` there indexes what precedes it rather than opening a list
    /// on a line of its own; the lexer gives the parser no line ends, as
    /// for a call's `(` (polydat_grammar.md §6.4).
    fn on_previous_line(&self) -> bool {
        self.pos > 0 && self.tokens[self.pos - 1].span.line == self.tokens[self.pos].span.line
    }

    fn advance(&mut self) -> &Token {
        let tok = &self.tokens[self.pos];
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        tok
    }

    /// After an element of a comma-separated list closed by `close`
    /// (`)` or `]`), whether another element follows: a comma is taken,
    /// and the list goes on. A list holds a value between each two
    /// commas and no comma after its last element (polydat_grammar.md
    /// §1.4), so a comma before `close` or before another comma is
    /// refused, naming `what` the list is.
    fn list_comma(
        &mut self,
        close: &TokenKind,
        what: impl FnOnce() -> String,
    ) -> Result<bool, String> {
        if !matches!(self.peek(), TokenKind::Comma) {
            return Ok(false);
        }
        let at = self.span();
        self.advance();
        if self.peek() == close || matches!(self.peek(), TokenKind::Comma) {
            return Err(format!(
                "{}: the comma at {at} is followed by {}, not another element; {LIST_RULE}",
                what(),
                self.peek()
            ));
        }
        Ok(true)
    }

    /// Refuse a comma that opens a list, before its first element,
    /// naming `what` the list is (polydat_grammar.md §1.4).
    fn no_leading_comma(&self, what: impl FnOnce() -> String) -> Result<(), String> {
        if matches!(self.peek(), TokenKind::Comma) {
            return Err(format!(
                "{}: the comma at {} comes before its first element; {LIST_RULE}",
                what(),
                self.span()
            ));
        }
        Ok(())
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<&Token, String> {
        if self.peek() == expected {
            Ok(self.advance())
        } else {
            Err(format!(
                "expected {}, got {} at {}",
                expected,
                self.peek(),
                self.span()
            ))
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match self.peek().clone() {
            // The boolean literals are no names (polydat_grammar.md
            // §2.6): nothing is declared, bound or passed by them.
            TokenKind::Ident(name) if name == "true" || name == "false" => Err(format!(
                "`{name}` is a boolean literal, not a name, at {}",
                self.span()
            )),
            TokenKind::Ident(name) => {
                self.advance();
                Ok(name)
            }
            // `input` is a soft keyword: at statement start it's a
            // declaration, elsewhere (module-signature param names,
            // call-site named args, body references like `hash(input)`)
            // it is a plain identifier. This mirrors the convention
            // in `nbrs/stdlib/modeling.polydat` where `input:` is the
            // canonical parameter name for cycle-driven modules.
            TokenKind::Input => {
                self.advance();
                Ok("input".to_string())
            }
            // `cursor` is a soft keyword (cursor_partitions.md §7.2).
            // At statement start
            // it opens a `cursor q = …` decl; in identifier position
            // (param names, binding LHS, body references) it's the
            // workload-level cursor parameter.
            TokenKind::Cursor => {
                self.advance();
                Ok("cursor".to_string())
            }
            // `over` is a soft keyword used only by the cursor-decl
            // syntax (cursor_partitions.md §7.2). In identifier
            // position it's a plain identifier, so a wire may be
            // named `over`.
            TokenKind::Over => {
                self.advance();
                Ok("over".to_string())
            }
            // `_` is reserved (polydat_grammar.md §8.2): it is the hole
            // of a partial application, and names nothing.
            TokenKind::Underscore => Err(format!(
                "`_` at {} is reserved: it is the hole of a partial application \
                 (`m(a: 1, b: _)`), and names nothing; choose another name",
                self.span()
            )),
            _ => Err(format!(
                "expected identifier, got {} at {}",
                self.peek(),
                self.span()
            )),
        }
    }

    /// Expect a type name: an identifier that is a type keyword
    /// ([`crate::PortType::from_keyword`]). Any other name is refused
    /// where it is written: a spelling polydat retired with the keyword
    /// to write instead ([`crate::PortType::retired_keyword`]), and any
    /// other name as not a type keyword, so no declaration compiles
    /// with a type that does not exist.
    fn expect_type_name(&mut self) -> Result<String, String> {
        let span = self.span();
        let name = self.expect_ident()?;
        if crate::PortType::from_keyword(&name).is_some() {
            return Ok(name);
        }
        let message = crate::PortType::retired_keyword_message(&name)
            .unwrap_or_else(|| format!("`{name}` is not a type keyword"));
        Err(format!("{message} (at {})", span))
    }

    /// Expect a type as a declaration writes it ([`TypeExpr`]): a
    /// record type `{name: type, …}`, a function type, the comprehension
    /// type `for`, a type keyword, or the name of a `type` alias. A
    /// retired spelling of a keyword is refused where it is written,
    /// with the keyword to write instead; any other name is taken as an
    /// alias, which the compiler resolves or refuses.
    fn expect_type(&mut self) -> Result<TypeExpr, String> {
        if matches!(self.peek(), TokenKind::LBrace) {
            return Ok(TypeExpr::Record(self.expect_record_members()?));
        }
        // `for` with nothing after it is the type of a parameter that
        // takes a comprehension at build (module_system.md §8).
        if matches!(self.peek(), TokenKind::For(text) if text.is_empty()) {
            self.advance();
            return Ok(TypeExpr::Named("for".to_string()));
        }
        if self.at_function_type() {
            return self.expect_function_type();
        }
        let span = self.span();
        let name = self.expect_ident()?;
        if crate::PortType::from_keyword(&name).is_none()
            && let Some(message) = crate::PortType::retired_keyword_message(&name)
        {
            return Err(format!("{message} (at {})", span));
        }
        Ok(TypeExpr::Named(name))
    }

    /// Whether a stream type starts here: `stream` followed by `(`
    /// (carried_folds.md §3.1). `stream` is a type word only there, as
    /// `fn` is, so a name `stream` anywhere else is an ordinary name.
    fn at_stream_type(&self) -> bool {
        matches!(self.peek(), TokenKind::Ident(name) if name == "stream")
            && matches!(
                self.tokens.get(self.pos + 1).map(|t| &t.kind),
                Some(TokenKind::LParen)
            )
    }

    /// Expect a stream type, `stream(T[, keep: N][, distributed: B])`,
    /// the parser on `stream`: `T` a type keyword or the name of a
    /// record type, each named argument at most once, `keep` an integer
    /// literal and `distributed` `true` or `false`. Answers its canonical
    /// text, `stream(T, keep: N)` with the arguments in that order and
    /// each one written, which the compiler reads back
    /// ([`crate::StreamType::parse`]).
    fn expect_stream_type(&mut self) -> Result<String, String> {
        let span = self.span();
        self.advance(); // consume `stream`
        self.expect(&TokenKind::LParen)?;
        let element = self.expect_ident()?;
        if crate::PortType::from_keyword(&element).is_none()
            && let Some(message) = crate::PortType::retired_keyword_message(&element)
        {
            return Err(format!("{message} (at {span})"));
        }
        let mut keep: Option<u64> = None;
        let mut distributed: Option<bool> = None;
        while matches!(self.peek(), TokenKind::Comma) {
            self.advance();
            let at = self.span();
            let arg = self.expect_ident()?;
            self.expect(&TokenKind::Colon)?;
            match arg.as_str() {
                "keep" if keep.is_none() => match self.peek().clone() {
                    TokenKind::IntLit(v) => {
                        self.advance();
                        keep = Some(v);
                    }
                    _ => {
                        return Err(format!(
                            "a stream type's `keep` is an integer literal: how many elements \
                             the stream keeps (at {at})"
                        ));
                    }
                },
                "distributed" if distributed.is_none() => match self.peek().clone() {
                    TokenKind::Ident(b) if b == "true" || b == "false" => {
                        self.advance();
                        distributed = Some(b == "true");
                    }
                    _ => {
                        return Err(format!(
                            "a stream type's `distributed` is `true` or `false` (at {at})"
                        ));
                    }
                },
                "keep" | "distributed" => {
                    return Err(format!("a stream type names `{arg}` twice (at {at})"));
                }
                other => {
                    return Err(format!(
                        "a stream type takes `keep:` and `distributed:`, not `{other}:` (at {at})"
                    ));
                }
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(crate::StreamType {
            element,
            keep: keep.unwrap_or(1),
            distributed: distributed.unwrap_or(false),
        }
        .to_text())
    }

    /// Expect a module output's stream type, `stream(T)`, the parser on
    /// `stream` (carried_folds.md §3.4.1): `T` a type keyword or the
    /// name of a record type. It names no `keep:`, which is the `keep:`
    /// of the fold the body binds the output to. Answers
    /// [`TypeExpr::Named`] of its text, `stream(T)`, which
    /// [`crate::StreamType::parse`] reads back.
    fn expect_output_stream_type(&mut self) -> Result<TypeExpr, String> {
        let span = self.span();
        let start = self.pos;
        let text = self.expect_stream_type()?;
        let parsed = crate::StreamType::parse(&text).expect("the canonical text reads back");
        // `stream`, `(`, the element and `)`: anything more is a named
        // argument.
        if self.pos - start > 4 {
            return Err(format!(
                "a module output of a stream type is `stream({})`: the stream it answers keeps \
                 what the `keep:` of the fold that binds it says, and is the module's own \
                 (at {span})",
                parsed.element
            ));
        }
        Ok(TypeExpr::Named(format!("stream({})", parsed.element)))
    }

    /// Whether a function type starts here: `fn` followed by `(`.
    fn at_function_type(&self) -> bool {
        matches!(self.peek(), TokenKind::Ident(name) if name == "fn")
            && matches!(
                self.tokens.get(self.pos + 1).map(|t| &t.kind),
                Some(TokenKind::LParen)
            )
    }

    /// Expect a function type, `fn(T, …) -> T` (type_system.md §9), the
    /// parser on `fn`. Its result is one type: a record type for several
    /// values. `fn(...) -> T` is the function of any parameters that
    /// answers a `T`.
    fn expect_function_type(&mut self) -> Result<TypeExpr, String> {
        self.advance(); // consume `fn`
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        let at_dot = |p: &Self, k: usize| {
            matches!(
                p.tokens.get(p.pos + k).map(|t| &t.kind),
                Some(TokenKind::Dot)
            )
        };
        let variadic = at_dot(self, 0) && at_dot(self, 1) && at_dot(self, 2);
        if variadic {
            self.advance();
            self.advance();
            self.advance();
        }
        while !variadic && !matches!(self.peek(), TokenKind::RParen | TokenKind::Eof) {
            params.push(self.expect_type()?);
            if !self.list_comma(&TokenKind::RParen, || "a function type's parameters".into())? {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        if !matches!(self.peek(), TokenKind::Arrow) {
            return Err(format!(
                "a function type takes its result after `->`, `fn(f64) -> f64`; got {} at \
                 {}",
                self.peek(),
                self.span()
            ));
        }
        self.advance(); // consume `->`
        let result = self.expect_type()?;
        Ok(TypeExpr::Function {
            params,
            variadic,
            result: Box::new(result),
        })
    }

    /// Expect a record type's members, `{name: type, …}`, the parser on
    /// the `{`. A record has at least one member, and no two of one
    /// name.
    fn expect_record_members(&mut self) -> Result<Vec<RecordMember>, String> {
        let span = self.span();
        self.expect(&TokenKind::LBrace)?;
        let mut members: Vec<RecordMember> = Vec::new();
        while !matches!(self.peek(), TokenKind::RBrace | TokenKind::Eof) {
            let at = self.span();
            let name = self.expect_ident()?;
            if members.iter().any(|m| m.name == name) {
                return Err(format!(
                    "record type at {}: member `{name}` is declared twice \
                 (at {}); a record's members have distinct names",
                    span, at
                ));
            }
            self.expect(&TokenKind::Colon)?;
            let ty = self.expect_type()?;
            members.push(RecordMember { name, ty });
            if matches!(self.peek(), TokenKind::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        if members.is_empty() {
            return Err(format!(
                "record type at {} has no members; a record has at least one",
                span
            ));
        }
        Ok(members)
    }

    fn at_eof(&self) -> bool {
        matches!(self.peek(), TokenKind::Eof)
    }
}

/// Parse a token stream into a PolydatFile AST.
pub fn parse(tokens: Vec<Token>) -> Result<PolydatFile, String> {
    parse_with_tile_defaults(tokens, &TileOptions::default())
}

/// [`parse`] reading every tile that names no delimiters or sigil of
/// its own under `tile_defaults`.
///
/// A tile body is raw text until it is read, and what it means depends
/// on the delimiters it is read under, so a host that supplies its own
/// supplies them here rather than re-reading afterwards: the text is
/// admitted once, under the reading that was intended. A tile that
/// names any delimiter of its own keeps all of them.
pub fn parse_with_tile_defaults(
    tokens: Vec<Token>,
    tile_defaults: &TileOptions,
) -> Result<PolydatFile, String> {
    let mut parser = Parser::new(tokens);
    parser.tile_defaults = tile_defaults.clone();
    let mut statements = Vec::new();

    while !parser.at_eof() {
        parse_statement_into(&mut parser, &mut statements)?;
    }

    Ok(PolydatFile { statements })
}

/// Parse a token stream as a single Polydat expression.
///
/// Used by string-interpolation desugaring to compile placeholder
/// bodies (`{ … }` inside string literals) the same way any
/// other binding right-hand side is compiled. Identifiers,
/// nested function calls, infix arithmetic, and field access
/// all work uniformly because this is the same `parse_expr`
/// entry the compiler uses elsewhere.
///
/// ```text
/// // "{format_u64(hash(cycle), 10)}" → printf("{}", format_u64(hash(cycle), 10))
/// // "{a + b}"                       → printf("{}", a + b)
/// ```
///
/// Returns an error if the tokens don't form a single complete
/// expression, or if there are trailing tokens after the
/// expression ends.
pub fn parse_expression(tokens: Vec<Token>) -> Result<Expr, String> {
    let mut parser = Parser::new(tokens);
    let expr = parse_expr(&mut parser)?;
    if !parser.at_eof() {
        let span = parser.span();
        return Err(format!(
            "expected end of expression at {}, got {}",
            span,
            parser.peek()
        ));
    }
    Ok(expr)
}

/// Parse one type from `tokens`, the whole of them: a keyword (`u64`,
/// `vec_f64`), a `type` alias's name, a record type, or a function type
/// (`fn(vec_f64) -> f64`), as a parameter declares one (type_system.md
/// §9). A library node's parameter that takes a function names its type
/// so, and the compiler reads it through this.
///
/// Returns an error if the tokens don't form a single complete type, or
/// if there are trailing tokens after it.
pub fn parse_type(tokens: Vec<Token>) -> Result<TypeExpr, String> {
    let mut parser = Parser::new(tokens);
    let ty = parser.expect_type()?;
    if !parser.at_eof() {
        let span = parser.span();
        return Err(format!(
            "expected end of type at {}, got {}",
            span,
            parser.peek()
        ));
    }
    Ok(ty)
}

/// Parse one statement and append the resulting AST node(s) to
/// `out`. Most statement kinds map 1-to-1, but the tuple form of
/// `input (a: u64, b: u64)` desugars into N `InputDecl` statements
/// at parse time — hence the `Vec` sink rather than a single
/// return value.
fn parse_statement_into(p: &mut Parser, out: &mut Vec<Statement>) -> Result<(), String> {
    match p.peek() {
        TokenKind::Pragma => out.push(parse_pragma(p)?),
        TokenKind::Input => parse_input_decl(p, out)?,
        TokenKind::Extern => out.push(parse_extern_port(p)?),
        TokenKind::Cursor => out.push(parse_cursor_decl(p)?),
        TokenKind::For(_) => out.push(parse_for_statement(p)?),
        TokenKind::Tile => out.push(parse_tile(p)?),
        TokenKind::Type => out.push(parse_type_def(p)?),
        TokenKind::Const | TokenKind::Shared | TokenKind::Volatile => {
            out.push(parse_modified_binding(p)?);
        }
        TokenKind::LParen => out.push(parse_destructuring_binding(p)?),
        // A binding of `_`, refused as the reserved name it is.
        TokenKind::Underscore => out.push(parse_cycle_binding(p)?),
        TokenKind::Ident(_) => {
            // Lookahead to distinguish:
            //   name := expr              → cycle binding
            //   name(p: type) -> ... := { → module def
            if is_module_def(p) {
                out.push(parse_module_def(p)?);
            } else if is_polytile_binding(p) {
                out.push(parse_polytile_binding(p)?);
            } else {
                out.push(parse_cycle_binding(p)?);
            }
        }
        _ => {
            return Err(format!("unexpected token {} at {}", p.peek(), p.span()));
        }
    }
    Ok(())
}

/// `type Name := {member: type, …}` (type_system.md §8) or
/// `type Name := fn(T, …) -> T` (type_system.md §9): a name for a record
/// type or a function type.
fn parse_type_def(p: &mut Parser) -> Result<Statement, String> {
    let span = p.span();
    p.expect(&TokenKind::Type)?;
    let name = p.expect_ident()?;
    if crate::PortType::from_keyword(&name).is_some() {
        return Err(format!(
            "`type {name}` at {}: `{name}` is a type keyword, so it names no \
             record type; choose another name",
            span
        ));
    }
    p.expect(&TokenKind::ColonEq)?;
    let ty = if matches!(p.peek(), TokenKind::LBrace) {
        TypeExpr::Record(p.expect_record_members()?)
    } else if p.at_function_type() {
        p.expect_function_type()?
    } else {
        return Err(format!(
            "`type {name}` at {}: expected a record type `{{name: type, …}}` \
             or a function type `fn(T, …) -> T` after `:=`, got {}",
            span,
            p.peek()
        ));
    };
    Ok(Statement::TypeDef(TypeDef { name, ty, span }))
}

/// `for <source> { statements }` (for_traversal.md §2).
///
/// The lexer already captured the source text. A bare identifier names
/// a bound producer; anything else is comprehension text handed to the
/// comprehension parser, so the traversal grammar has one owner.
fn parse_for_statement(p: &mut Parser) -> Result<Statement, String> {
    let span = p.span();
    let text = match p.peek().clone() {
        TokenKind::For(text) => text,
        other => {
            return Err(format!("expected `for`, got {other} at {}", span));
        }
    };
    p.advance();
    let source = for_source_from_text(&text, span, true)?;
    if !matches!(p.peek(), TokenKind::LBrace) {
        return Err(format!(
            "`for {text}` at {} needs a `{{` block on the same line; \
             to bind a producer instead, write `name := for {text}`",
            span
        ));
    }
    p.advance();
    let mut body = Vec::new();
    while !matches!(p.peek(), TokenKind::RBrace | TokenKind::Eof) {
        parse_statement_into(p, &mut body)?;
    }
    p.expect(&TokenKind::RBrace)?;
    Ok(Statement::For(ForStmt { source, body, span }))
}

/// `tile name [: encoding] [(options)] := body` (polytile.md §2.1).
///
/// The lexer captured block and heredoc bodies raw into a `TileBody`
/// token; a string-literal body arrives as an ordinary string token.
fn parse_tile(p: &mut Parser) -> Result<Statement, String> {
    let span = p.span();
    p.expect(&TokenKind::Tile)?;
    let name = p.expect_ident()?;
    let encoding = if matches!(p.peek(), TokenKind::Colon) {
        p.advance();
        Some(p.expect_ident()?)
    } else {
        None
    };
    let mut options = p.tile_defaults.clone();
    if matches!(p.peek(), TokenKind::LParen) {
        p.advance();
        while !matches!(p.peek(), TokenKind::RParen | TokenKind::Eof) {
            let key = p.expect_ident()?;
            match key.as_str() {
                "delims" => {
                    options.open = expect_string(p, "delims open")?;
                    options.close = expect_string(p, "delims close")?;
                    if options.open.is_empty() || options.close.is_empty() {
                        return Err(format!(
                            "tile '{name}' at {}: delimiters must not be empty",
                            span
                        ));
                    }
                }
                "sigil" => {
                    options.sigil = expect_string(p, "sigil")?;
                    if options.sigil.is_empty() {
                        return Err(format!(
                            "tile '{name}' at {}: sigil must not be empty",
                            span
                        ));
                    }
                }
                "strict" => options.strict = true,
                "instring" => options.in_string = true,
                other => {
                    return Err(format!(
                        "tile '{name}' at {}: unknown option '{other}'; options are delims, sigil, strict, instring",
                        span
                    ));
                }
            }
            if matches!(p.peek(), TokenKind::Comma) {
                p.advance();
            }
        }
        p.expect(&TokenKind::RParen)?;
    }
    // A tile binds a wire, so `:=` precedes every body form; the lexer
    // captures a block or heredoc body right after it.
    if !matches!(p.peek(), TokenKind::ColonEq) {
        return Err(format!(
            "tile '{name}' at {}: expected `:=` before the body; a tile binds a wire, \
             as in `tile {name} : json := {{ ... }}` or `tile {name} := \"...\"`, got {}",
            span,
            p.peek()
        ));
    }
    p.advance();
    let (body_kind, body) = match p.peek().clone() {
        TokenKind::TileBody(text, kind) => {
            p.advance();
            (kind, text)
        }
        TokenKind::StringLit(s) => {
            p.advance();
            (TileBodyKind::Literal, s)
        }
        other => {
            return Err(format!(
                "tile '{name}' at {}: expected a body (a `{{ }}` or `[ ]` block, `<<< >>>` heredoc, or string), got {other}",
                span
            ));
        }
    };
    if let Some(enc) = &encoding
        && !matches!(enc.as_str(), "json" | "text" | "csv")
    {
        return Err(format!(
            "tile '{name}' at {}: unknown encoding '{enc}'; encodings are json, text, csv",
            span
        ));
    }
    let pieces = super::tile::parse_template(&body, encoding.as_deref(), &options, span)
        .map_err(|e| format!("tile '{name}': {e}"))?;
    Ok(Statement::Tile(TileDef {
        name,
        encoding,
        options,
        body_kind,
        pieces,
        span,
    }))
}

/// `name := polytile(...)` or `name := polytile_json(...)`: a tile
/// whose body arrives as an argument (polytile.md §5.6).
fn is_polytile_binding(p: &Parser) -> bool {
    p.pos + 3 < p.tokens.len()
        && matches!(&p.tokens[p.pos].kind, TokenKind::Ident(_))
        && matches!(&p.tokens[p.pos + 1].kind, TokenKind::ColonEq)
        && matches!(&p.tokens[p.pos + 2].kind, TokenKind::Ident(f) if f == "polytile" || f == "polytile_json")
        && matches!(&p.tokens[p.pos + 3].kind, TokenKind::LParen)
}

/// `name := polytile("<encoding>", "<template>" [, open: "..", close: "..", sigil: ".."])`
/// `name := polytile_json("<structural json>" [, options])`
///
/// The body is a string literal or a heredoc, taken raw: it is
/// compiled as a template, never evaluated, so interpolation inside it
/// belongs to the tile. This is the form a host that only holds strings
/// emits as a program transform.
fn parse_polytile_binding(p: &mut Parser) -> Result<Statement, String> {
    let span = p.span();
    let name = p.expect_ident()?;
    p.expect(&TokenKind::ColonEq)?;
    let func = p.expect_ident()?;
    p.expect(&TokenKind::LParen)?;
    let at = |what: &str| format!("{func} for '{name}' at {}: {what}", span);
    let encoding = if func == "polytile" {
        let e = expect_string(p, "the encoding").map_err(|m| at(&m))?;
        if !matches!(p.peek(), TokenKind::Comma) {
            return Err(at("expected `,` and then the template"));
        }
        p.advance();
        Some(e)
    } else {
        None
    };
    let body = expect_string(p, "the template body (a string or a `<<< >>>` heredoc)")
        .map_err(|m| at(&m))?;
    let mut options = p.tile_defaults.clone();
    while matches!(p.peek(), TokenKind::Comma) {
        p.advance();
        if matches!(p.peek(), TokenKind::RParen) {
            break;
        }
        let key = p.expect_ident()?;
        p.expect(&TokenKind::Colon)
            .map_err(|_| at(&format!("option `{key}` needs `: \"value\"`")))?;
        match key.as_str() {
            "open" => options.open = expect_string(p, "open").map_err(|m| at(&m))?,
            "close" => options.close = expect_string(p, "close").map_err(|m| at(&m))?,
            "sigil" => options.sigil = expect_string(p, "sigil").map_err(|m| at(&m))?,
            "strict" => options.strict = expect_bool(p, "strict").map_err(|m| at(&m))?,
            "instring" => options.in_string = expect_bool(p, "instring").map_err(|m| at(&m))?,
            other => {
                return Err(at(&format!(
                    "unknown option '{other}'; options are open, close, sigil, strict, instring"
                )));
            }
        }
    }
    p.expect(&TokenKind::RParen).map_err(|m| at(&m))?;
    if options.open.is_empty() || options.close.is_empty() || options.sigil.is_empty() {
        return Err(at("delimiters and sigil must not be empty"));
    }
    let tile = match encoding {
        Some(enc) => super::tile_structural::tile_from_text(&name, &enc, &body, &options, span)?,
        None => super::tile_structural::tile_from_json_text(&name, &body, &options, span)?,
    };
    Ok(Statement::Tile(tile))
}

/// The value of a `bool` option, the literal `true` or `false`
/// (polydat_grammar.md §2.6); anything else is refused, naming the
/// option, rather than read as `false`.
fn expect_bool(p: &mut Parser, what: &str) -> Result<bool, String> {
    match p.peek().clone() {
        TokenKind::Ident(v) if v == "true" || v == "false" => {
            p.advance();
            Ok(v == "true")
        }
        other => Err(format!(
            "option `{what}` takes `true` or `false`, and got {other} at {}",
            p.span()
        )),
    }
}

fn expect_string(p: &mut Parser, what: &str) -> Result<String, String> {
    match p.peek().clone() {
        TokenKind::StringLit(s) => {
            p.advance();
            Ok(s)
        }
        other => Err(format!(
            "expected a string for {what}, got {other} at {}",
            p.span()
        )),
    }
}

/// Classify and parse the text after `for`.
pub fn for_source_from_text(
    text: &str,
    span: Span,
    allow_producer: bool,
) -> Result<ForSource, String> {
    if text.is_empty() {
        return Err(format!("`for` at {span} has no comprehension"));
    }
    let is_ident = text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && text
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    if is_ident {
        if allow_producer {
            return Ok(ForSource::producer(text, span));
        }
        return Err(format!(
            "`for {text}` at {span}: a producer expression needs comprehension text such as `k in 1..10`, \
             or a derivation such as `{text} where {{k}} > 1` or `{text} order halton/5`",
        ));
    }
    // A derivation: `<producer>` and its `where` and `order` modifiers,
    // split by the rule an inline comprehension's are, so a derivation
    // takes them in any number and order. The head is a bare identifier
    // and the text has no `in` clause.
    {
        let (base, modifiers) = crate::comprehension::spec::split_modifiers(text);
        let base = base.trim();
        let base_is_ident = !base.is_empty()
            && base.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            && base
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
        if base_is_ident && !modifiers.is_empty() {
            return Ok(ForSource::derived(base, modifiers, span));
        }
    }
    let algebra = crate::comprehension::spec::parse_comprehension_algebra(text)
        .map_err(|e| format!("`for {text}` at {span}: {e}"))?;
    // Built through the constructor, which refuses a tree the text
    // cannot write back. Text this parser accepts should always be
    // writable, so a refusal here is a round-trip gap between the two
    // halves of the comprehension grammar rather than an author error,
    // and says so.
    ForSource::comprehension(algebra, span).ok_or_else(|| {
        format!(
            "`for {text}` at {span}: parsed, but the comprehension it denotes has no text \
             form, so it could not be written back; this is a gap between the comprehension \
             parser and its renderer, not an error in the program",
        )
    })
}

fn parse_pragma(p: &mut Parser) -> Result<Statement, String> {
    let span = p.span();
    p.expect(&TokenKind::Pragma)?;
    let name = p.expect_ident()?;
    Ok(Statement::Pragma { name, span })
}

/// Lookahead: is this a module def? Pattern: ident ( ident : ident ...,
/// or ident ( ) -> for a module of no parameters.
fn is_module_def(p: &Parser) -> bool {
    // Need at least: ident ( <param-name> : type
    // The param name accepts plain idents AND the soft keyword
    // `input` (canonical for cycle-driven modules — see
    // `nbrs/stdlib/modeling.polydat`).
    if p.pos + 4 >= p.tokens.len() {
        return false;
    }
    // A module of no parameters, `welford_init() -> (w: Welford) := {…}`:
    // a call is never followed by `->`.
    if matches!(&p.tokens[p.pos].kind, TokenKind::Ident(_))
        && matches!(&p.tokens[p.pos + 1].kind, TokenKind::LParen)
        && matches!(&p.tokens[p.pos + 2].kind, TokenKind::RParen)
        && matches!(&p.tokens[p.pos + 3].kind, TokenKind::Arrow)
    {
        return true;
    }
    let third_is_param_name = matches!(
        &p.tokens[p.pos + 2].kind,
        TokenKind::Ident(_) | TokenKind::Input | TokenKind::Underscore,
    );
    matches!(&p.tokens[p.pos].kind, TokenKind::Ident(_))
        && matches!(&p.tokens[p.pos + 1].kind, TokenKind::LParen)
        && third_is_param_name
        && matches!(&p.tokens[p.pos + 3].kind, TokenKind::Colon)
}

/// `name(param: type, ...) -> (output: type, ...) := { body }`
fn parse_module_def(p: &mut Parser) -> Result<Statement, String> {
    let span = p.span();
    let name = p.expect_ident()?;

    // Parse params: (name: type, ...)
    p.expect(&TokenKind::LParen)?;
    let mut params = Vec::new();
    while !matches!(p.peek(), TokenKind::RParen) {
        let pname = p.expect_ident()?;
        p.expect(&TokenKind::Colon)?;
        let ptype = p.expect_type()?;
        params.push(TypedParam {
            name: pname,
            typ: ptype,
        });
        if !p.list_comma(&TokenKind::RParen, || {
            format!("the parameters of module '{name}'")
        })? {
            break;
        }
    }
    p.expect(&TokenKind::RParen)?;

    // Parse -> (output: type, ...)
    p.expect(&TokenKind::Arrow)?;
    p.expect(&TokenKind::LParen)?;
    let mut outputs = Vec::new();
    while !matches!(p.peek(), TokenKind::RParen) {
        let oname = p.expect_ident()?;
        p.expect(&TokenKind::Colon)?;
        // An output of a stream type answers the product stream of the
        // segmented fold its body binds to it (carried_folds.md §3.4.1),
        // which keeps what that fold's `keep:` says.
        let otype = if p.at_stream_type() {
            p.expect_output_stream_type()?
        } else {
            p.expect_type()?
        };
        outputs.push(TypedParam {
            name: oname,
            typ: otype,
        });
        if !p.list_comma(&TokenKind::RParen, || {
            format!("the outputs of module '{name}'")
        })? {
            break;
        }
    }
    p.expect(&TokenKind::RParen)?;

    // Parse := { body }
    p.expect(&TokenKind::ColonEq)?;
    p.expect(&TokenKind::LBrace)?;

    let mut body = Vec::new();
    while !matches!(p.peek(), TokenKind::RBrace | TokenKind::Eof) {
        parse_statement_into(p, &mut body)?;
    }
    p.expect(&TokenKind::RBrace)?;

    Ok(Statement::ModuleDef(ModuleDef {
        name,
        params,
        outputs,
        body,
        span,
    }))
}

/// `extern name: type = default`
fn parse_extern_port(p: &mut Parser) -> Result<Statement, String> {
    let span = p.span();
    p.advance(); // consume 'extern'

    let name = p.expect_ident()?;
    p.expect(&TokenKind::Colon)?;
    let typ = if p.at_stream_type() {
        p.expect_stream_type()?
    } else {
        p.expect_type_name()?
    };

    // Optional default: = expr
    let default = if matches!(p.peek(), TokenKind::Eq) {
        p.advance(); // consume '='
        Some(parse_expr(p)?)
    } else {
        None
    };

    Ok(Statement::ExternPort(ExternPort {
        name,
        typ,
        default,
        span,
    }))
}

/// Parse an `input` declaration. Two surface forms, both emit one
/// [`Statement::InputDecl`] per declared slot:
///
/// - `input <name>[: <type>]` — bare single
/// - `input (<name>[: <type>][, ...])` — tuple form mirroring the
///   module-signature param-list shape (see
///   a host-provided cycle module). Desugars to N InputDecls.
///
/// Empty tuple `input ()` is rejected — declare zero inputs by
/// simply omitting the `input` line.
fn parse_input_decl(p: &mut Parser, out: &mut Vec<Statement>) -> Result<(), String> {
    let keyword_span = p.span();
    p.advance(); // consume 'input'

    if matches!(p.peek(), TokenKind::LParen) {
        // Tuple form: input (a: u64, b: u64, ...)
        p.advance(); // consume '('
        if matches!(p.peek(), TokenKind::RParen) {
            return Err(format!(
                "`input ()` is empty; omit the line entirely to declare zero inputs \
                 (at {})",
                keyword_span,
            ));
        }
        loop {
            let span = p.span();
            let name = p.expect_ident()?;
            let ty = if matches!(p.peek(), TokenKind::Colon) {
                p.advance();
                Some(p.expect_type_name()?)
            } else {
                None
            };
            out.push(Statement::InputDecl(InputDecl { name, ty, span }));
            if matches!(p.peek(), TokenKind::Comma) {
                p.advance();
            } else {
                break;
            }
        }
        p.expect(&TokenKind::RParen)?;
    } else {
        // Bare form: input name[: type]
        let span = p.span();
        let name = p.expect_ident()?;
        let ty = if matches!(p.peek(), TokenKind::Colon) {
            p.advance();
            Some(p.expect_type_name()?)
        } else {
            None
        };
        out.push(Statement::InputDecl(InputDecl { name, ty, span }));
    }
    Ok(())
}

/// `cursor name = Cursor()` or `cursor name = expr [over partition_source]`
///
/// The trailing `over <expr>` clause (cursor_partitions.md §7.2) names a partition
/// source the cursor narrows by — see [`CursorDecl::over`].
fn parse_cursor_decl(p: &mut Parser) -> Result<Statement, String> {
    let span = p.span();
    p.advance(); // consume 'cursor'
    let name = p.expect_ident()?;
    p.expect(&TokenKind::Eq)?;
    let constructor = parse_expr(p)?;
    // Optional `over <expr>` clause — partition narrowing source.
    let over = if matches!(p.peek(), TokenKind::Over) {
        p.advance();
        Some(parse_expr(p)?)
    } else {
        None
    };
    Ok(Statement::Cursor(CursorDecl {
        name,
        constructor,
        over,
        span,
    }))
}

/// `<modifier>* name := expr` where each modifier ∈ {const,
/// shared, volatile, ...}. Modifiers may appear in any order;
/// duplicates and the contradictory `const` + `volatile` and
/// `const` + `shared` combos are rejected (see
/// [`BindingModifier::try_from_iter`]).
fn parse_modified_binding(p: &mut Parser) -> Result<Statement, String> {
    let start_span = p.span();
    let mut collected: Vec<WireModifier> = Vec::new();

    loop {
        let m = match p.peek() {
            TokenKind::Const => WireModifier::Const,
            TokenKind::Shared => WireModifier::Shared,
            TokenKind::Volatile => WireModifier::Volatile,
            _ => break,
        };
        if collected.contains(&m) {
            return Err(format!(
                "duplicate `{}` modifier at {}",
                format!("{m:?}").to_lowercase(),
                p.span(),
            ));
        }
        collected.push(m);
        p.advance();
    }

    let modifier =
        BindingModifier::try_from_iter(collected).map_err(|e| format!("{e} at {}", start_span,))?;

    match p.peek() {
        // Soft keywords (`input`, `cursor`, `over`) and regular
        // identifiers are all accepted as binding names. The
        // soft-keyword recognition lives in `expect_ident`; this
        // guard just dispatches to the binding-with-modifier
        // path when the upcoming token can serve as an ident.
        TokenKind::Ident(_) | TokenKind::Input | TokenKind::Cursor | TokenKind::Over => {
            parse_cycle_binding_with_modifier(p, modifier)
        }
        _ => Err(format!(
            "expected binding name after modifiers at {}",
            p.span()
        )),
    }
}

/// `name := expr`
fn parse_cycle_binding(p: &mut Parser) -> Result<Statement, String> {
    parse_cycle_binding_with_modifier(p, BindingModifier::NONE)
}

fn parse_cycle_binding_with_modifier(
    p: &mut Parser,
    modifier: BindingModifier,
) -> Result<Statement, String> {
    let span = p.span();
    let name = p.expect_ident()?;
    // Optional type annotation — `shared name: f64 := expr`. Pins the
    // shared CELL's type for life (scope_model.md §"Type stability");
    // literal inference (`1` vs `1.0`) stops being load-bearing. Only
    // `shared` bindings carry a cell whose type the annotation can pin,
    // so it is rejected elsewhere rather than silently ignored.
    let type_annotation = if matches!(p.peek(), TokenKind::Colon) {
        p.advance(); // consume ':'
        // A `shared` stream, `shared x: stream(T, …) := []`, is the
        // register of a stream the scope owns (carried_folds.md §3.11.1);
        // its type is held as its canonical text, as an extern's is.
        let typ = if p.at_stream_type() {
            TypeExpr::Named(p.expect_stream_type()?)
        } else {
            p.expect_type()?
        };
        if !modifier.is_shared() {
            return Err(format!(
                "type annotation `{name}: {typ}` is only supported on `shared`                  bindings (it pins the shared cell's type). For a plain typed                  slot use `extern {name}: {typ} = …` at {}",
                span,
            ));
        }
        Some(typ)
    } else {
        None
    };
    p.expect(&TokenKind::ColonEq)?;
    let value = parse_expr(p)?;

    Ok(Statement::Binding(Binding {
        targets: vec![name],
        value,
        modifier,
        type_annotation,
        span,
        author: BindingAuthor::Program,
    }))
}

/// `(a, b, c) := expr`
fn parse_destructuring_binding(p: &mut Parser) -> Result<Statement, String> {
    let span = p.span();
    p.advance(); // consume '('
    let mut targets = Vec::new();
    loop {
        targets.push(p.expect_ident()?);
        if matches!(p.peek(), TokenKind::Comma) {
            p.advance();
        } else {
            break;
        }
    }
    p.expect(&TokenKind::RParen)?;
    p.expect(&TokenKind::ColonEq)?;
    let value = parse_expr(p)?;

    Ok(Statement::Binding(Binding {
        targets,
        value,
        modifier: BindingModifier::NONE,
        type_annotation: None,
        span,
        author: BindingAuthor::Program,
    }))
}

/// Parse an expression with operator precedence (Pratt parsing).
///
/// Handles infix arithmetic operators (`+`, `-`, `*`, `/`, `%`, `^`)
/// with correct precedence and associativity. Atoms are literals,
/// identifiers, function calls, parenthesized groups, and unary negation.
fn parse_expr(p: &mut Parser) -> Result<Expr, String> {
    parse_expr_bp(p, 0)
}

/// Pratt parser core: parse expression with minimum binding power.
///
/// Precedence levels (lowest to highest):
///   Level 0a: `||` (logical Or)      — bp (1, 2)
///   Level 0b: `&&` (logical And)     — bp (3, 4)
///   Level 1: `==` `!=`               — bp (5, 6)
///   Level 2: `<` `>` `<=` `>=`       — bp (7, 8)
///   Level 3: `|`  (BitOr)            — bp (9, 10)
///   Level 4: `^`  (BitXor)           — bp (11, 12)
///   Level 5: `&`  (BitAnd)           — bp (13, 14)
///   Level 6: `<<` `>>` (Shl/Shr)     — bp (15, 16)
///   Level 7: `+` `-` (Add/Sub)       — bp (17, 18)
///   Level 8: `*` `/` `%`             — bp (19, 20)
///   Level 9: `**` (Pow, right)       — bp (22, 21)
///   Level 10: `-` `!` (unary, in parse_atom)
///
/// `||` / `&&` sit *below* comparison (polydat_grammar.md §6.1,
/// §7; the lowest
/// bands) so `a > b && c > d` parses as `(a > b) && (c > d)`, and
/// `||` binds looser than `&&` (C/Rust convention). Comparison ops
/// sit below arithmetic/bitwise so `a + b < c * d` parses as
/// `(a + b) < (c * d)`; equality below relational so `a < b == c`
/// parses as `(a < b) == c`.
fn parse_expr_bp(p: &mut Parser, min_bp: u8) -> Result<Expr, String> {
    let mut lhs = parse_atom(p)?;
    // The `as <type>` postfix cast (polydat_grammar.md §10) binds tightly to the
    // atom (Rust convention): `a + b as u64` is `a + (b as u64)`;
    // parenthesise to cast a whole sub-expression.
    lhs = parse_postfix_as(p, lhs)?;

    while let Some(op_kind) = binary_operator(p.peek()) {
        let (l_bp, r_bp) = binding_power(op_kind);
        if l_bp < min_bp {
            break;
        }

        p.advance(); // consume operator token
        let rhs = parse_expr_bp(p, r_bp)?;
        lhs = Expr::BinOp(Box::new(lhs), op_kind, Box::new(rhs));
    }

    Ok(lhs)
}

/// The binary operator a token spells, if it spells one.
pub fn binary_operator(kind: &TokenKind) -> Option<BinOpKind> {
    Some(match kind {
        TokenKind::PipePipe => BinOpKind::Or,
        TokenKind::AmpAmp => BinOpKind::And,
        TokenKind::EqEq => BinOpKind::Eq,
        TokenKind::BangEq => BinOpKind::Ne,
        TokenKind::Lt => BinOpKind::Lt,
        TokenKind::Gt => BinOpKind::Gt,
        TokenKind::LtEq => BinOpKind::Le,
        TokenKind::GtEq => BinOpKind::Ge,
        TokenKind::Pipe => BinOpKind::BitOr,
        TokenKind::Caret => BinOpKind::BitXor,
        TokenKind::Ampersand => BinOpKind::BitAnd,
        TokenKind::ShiftLeft => BinOpKind::Shl,
        TokenKind::ShiftRight => BinOpKind::Shr,
        TokenKind::Plus => BinOpKind::Add,
        TokenKind::Minus => BinOpKind::Sub,
        TokenKind::Star => BinOpKind::Mul,
        TokenKind::Slash => BinOpKind::Div,
        TokenKind::Percent => BinOpKind::Mod,
        TokenKind::StarStar => BinOpKind::Pow,
        _ => return None,
    })
}

/// The binding powers `(left, right)` of a binary operator: the one
/// precedence table of the language (polydat_grammar.md §6.1), whose
/// levels `parse_expr_bp` lists. Expressions and comprehension `where` predicates
/// ([`crate::comprehension::predicate`]) both parse with it. A higher
/// power binds tighter; `left < right` associates to the left and
/// `left > right` to the right. The unary operators `-` and `!` bind
/// tighter than every binary operator: each applies to the atom after
/// it.
pub fn binding_power(op: BinOpKind) -> (u8, u8) {
    match op {
        BinOpKind::Or => (1, 2),
        BinOpKind::And => (3, 4),
        BinOpKind::Eq | BinOpKind::Ne => (5, 6),
        BinOpKind::Lt | BinOpKind::Gt | BinOpKind::Le | BinOpKind::Ge => (7, 8),
        BinOpKind::BitOr => (9, 10),
        BinOpKind::BitXor => (11, 12),
        BinOpKind::BitAnd => (13, 14),
        BinOpKind::Shl | BinOpKind::Shr => (15, 16),
        BinOpKind::Add | BinOpKind::Sub => (17, 18),
        BinOpKind::Mul | BinOpKind::Div | BinOpKind::Mod => (19, 20),
        BinOpKind::Pow => (22, 21),
    }
}

/// Parse trailing `as <type>` casts on an expression (polydat_grammar.md §10).
/// `as` is a *soft* keyword (contextual): only the postfix `as <type>`
/// form is a cast; `as` is otherwise a normal identifier.
fn parse_postfix_as(p: &mut Parser, mut expr: Expr) -> Result<Expr, String> {
    while matches!(p.peek(), TokenKind::Ident(s) if s.as_str() == "as") {
        let span = p.span();
        p.advance(); // consume `as`
        let ty_name = match p.peek() {
            TokenKind::Ident(name) => name.clone(),
            other => return Err(format!("expected a type name after `as`, found {other}")),
        };
        p.advance(); // consume the type name
        let port_type = crate::PortType::from_keyword(&ty_name).ok_or_else(|| {
            crate::PortType::retired_keyword_message(&ty_name).unwrap_or_else(|| {
                format!(
                    "unknown type `{ty_name}` in `... as {ty_name}` cast; `as` names a type, \
                     and renames a parameter only after a hole (`b: _ as {ty_name}`)"
                )
            })
        })?;
        expr = Expr::Cast(Box::new(expr), port_type, span);
    }
    Ok(expr)
}

/// Parse an atomic expression: literal, identifier, function call,
/// parenthesized group, or unary negation.
/// Parses the block form of conditional selection:
/// `if <cond> { <then> } else { <else> }`, including `else if` chains.
///
/// This is **surface sugar only**. It desugars here, at parse time, into the
/// existing `if(cond, then, else)` call intrinsic, exactly as `a + b` is sugar
/// for `u64_add(a, b)`. Everything downstream is therefore inherited rather than
/// duplicated: branch-type dispatch (Str > F64 > U64), automatic u64→f64
/// widening of the narrower branch, and the compiled `select_*` node selection
/// all live in `binding.rs`'s desugar and behave identically for both spellings.
///
/// Two semantic points that follow from Polydat being a dataflow kernel language
/// rather than an imperative one, and which the block syntax deliberately does
/// not pretend otherwise about:
///
/// * **Both branches always evaluate.** There is no short-circuit; `select_*`
///   picks between two values that have both already been computed. A branch is
///   not a guard, so it cannot be used to avoid a division by zero or an
///   out-of-range read on the untaken side.
/// * **`else` is mandatory.** Every Polydat expression yields a value and there
///   is no unit type, so a one-armed `if` would have nothing to produce when the
///   condition is false.
fn parse_if_block(p: &mut Parser, span: Span) -> Result<Expr, String> {
    let cond = parse_expr(p)?;

    if !matches!(p.peek(), TokenKind::LBrace) {
        return Err(format!(
            "expected `{{` to open the then-branch of an `if` expression, got {} at {}. \
             Block form is `if <cond> {{ <then> }} else {{ <else> }}`; the call form `if(cond, a, b)` \
             is also accepted.",
            p.peek(),
            p.span()
        ));
    }
    p.advance();
    let then_expr = parse_expr(p)?;
    p.expect(&TokenKind::RBrace)?;

    match p.peek().clone() {
        TokenKind::Ident(word) if word == "else" => {
            p.advance();
        }
        other => {
            return Err(format!(
                "expected `else` after the then-branch of an `if` expression, got {} at {}. \
                 `else` is required: a Polydat expression always produces a value, so there is no \
                 result for the false path without it.",
                other,
                p.span()
            ));
        }
    }

    // `else if ...` chains by recursing: the else-branch is itself an if-expression.
    let else_expr = match p.peek().clone() {
        TokenKind::Ident(word) if word == "if" => {
            let else_span = p.span();
            p.advance();
            parse_if_block(p, else_span)?
        }
        TokenKind::LBrace => {
            p.advance();
            let e = parse_expr(p)?;
            p.expect(&TokenKind::RBrace)?;
            e
        }
        other => {
            return Err(format!(
                "expected `{{` or `if` after `else`, got {} at {}",
                other,
                p.span()
            ));
        }
    };

    // Desugar to the call intrinsic; `binding.rs` handles it from here.
    Ok(Expr::Call(CallExpr {
        func: "if".into(),
        args: vec![
            Arg::Positional(cond),
            Arg::Positional(then_expr),
            Arg::Positional(else_expr),
        ],
        span,
    }))
}

/// Parse an atom: a unary operator over an atom, or a primary followed
/// by any member accesses (`f(x).level`, `(e).m`, `f(x).a.b`), which
/// bind tighter than a unary operator: `-f(x).a` is `-(f(x).a)`.
fn parse_atom(p: &mut Parser) -> Result<Expr, String> {
    let span = p.span();
    match p.peek() {
        TokenKind::Minus => {
            // Unary negation: `-expr`
            p.advance();
            let inner = parse_atom(p)?;
            Ok(Expr::UnaryNeg(Box::new(inner), span))
        }
        TokenKind::Bang => {
            // Unary bitwise NOT: `!expr`
            p.advance();
            let inner = parse_atom(p)?;
            Ok(Expr::UnaryBitNot(Box::new(inner), span))
        }
        _ => {
            let mut expr = parse_primary(p)?;
            loop {
                if p.at_member_dot() {
                    let at = p.span();
                    p.advance();
                    let member = p.expect_ident()?;
                    expr = Expr::member(expr, member, at);
                } else if matches!(p.peek(), TokenKind::LBracket) && p.on_previous_line() {
                    expr = parse_index(p, expr)?;
                } else {
                    return Ok(expr);
                }
            }
        }
    }
}

/// Parse the postfix `[…]` after `base`, at its `[`: an index `base[i]`
/// or a slice `base[lo..hi]`, `base[lo..=hi]`, `base[lo..]`,
/// `base[..hi]` (polydat_grammar.md §6.4). Each is sugar for the list
/// node it names, as `a + b` is for an operator's node: `base[i]` is
/// `vec_at(base, i)`, `base[lo..hi]` is `vec_slice(base, lo, hi)`, an
/// open start is `0`, an open end is `u64::MAX` (the end of every
/// list), and `..=hi` is `..hi + 1`.
fn parse_index(p: &mut Parser, base: Expr) -> Result<Expr, String> {
    let span = p.span();
    p.advance(); // consume '['
    let call = |func: &str, args: Vec<Expr>| {
        Expr::Call(CallExpr {
            func: func.to_string(),
            args: args.into_iter().map(Arg::Positional).collect(),
            span,
        })
    };
    let lo = if p.at_range_dots() {
        None
    } else {
        Some(parse_expr(p)?)
    };
    if !p.at_range_dots() {
        p.expect(&TokenKind::RBracket)?;
        let index = lo.expect("an index without a range has its expression");
        return Ok(call("vec_at", vec![base, index]));
    }
    p.advance();
    p.advance(); // consume `..`
    let inclusive = matches!(p.peek(), TokenKind::Eq);
    if inclusive {
        p.advance();
    }
    let hi = if matches!(p.peek(), TokenKind::RBracket) {
        if inclusive {
            return Err(format!(
                "a slice's `..=` names its last position, and `]` follows it at {}; \
                 write `[lo..]` for the rest of the list",
                p.span()
            ));
        }
        Expr::IntLit(u64::MAX, span)
    } else {
        let end = parse_expr(p)?;
        if inclusive {
            Expr::BinOp(
                Box::new(end),
                BinOpKind::Add,
                Box::new(Expr::IntLit(1, span)),
            )
        } else {
            end
        }
    };
    p.expect(&TokenKind::RBracket)?;
    let lo = lo.unwrap_or(Expr::IntLit(0, span));
    Ok(call("vec_slice", vec![base, lo, hi]))
}

/// Parse a primary expression: a literal, a name, a call, a dotted
/// name, a parenthesized group, a list, or a `for` producer.
fn parse_primary(p: &mut Parser) -> Result<Expr, String> {
    let span = p.span();

    match p.peek().clone() {
        TokenKind::LParen => {
            // Parenthesized grouping (not a function call — that is
            // handled inside the Ident branch below).
            p.advance(); // consume '('
            let inner = parse_expr(p)?;
            p.expect(&TokenKind::RParen)?;
            Ok(inner)
        }
        TokenKind::StringLit(s) => {
            p.advance();
            Ok(parse_interpolated_string(s, span))
        }
        TokenKind::IntLit(v) => {
            p.advance();
            Ok(Expr::IntLit(v, span))
        }
        TokenKind::FloatLit(v) => {
            p.advance();
            Ok(Expr::FloatLit(v, span))
        }
        TokenKind::LBracket => parse_array_lit(p),
        // A hole is a call's argument (polydat_grammar.md §8.2), parsed
        // there; anywhere else `_` is reserved.
        TokenKind::Underscore => Err(format!(
            "`_` at {} is reserved: it is the hole of a partial application, \
             written only as a call's argument (`m(a: 1, b: _)`), and is no value",
            span
        )),
        TokenKind::For(text) => {
            p.advance();
            let source = for_source_from_text(&text, span, false)?;
            Ok(Expr::For(Box::new(source)))
        }
        TokenKind::Ident(name) => {
            p.advance();
            // `if` is a SOFT keyword, like `over` and `input`: it stays a plain
            // identifier to the lexer, and only the shape that follows decides how
            // it parses. `if(` is the long-standing call form and is left entirely
            // alone; anything else is the block form below. Keeping it soft is what
            // lets both spellings coexist without a lexer change or a migration.
            if name == "if" && !matches!(p.peek(), TokenKind::LParen) {
                parse_if_block(p, span)
            } else if matches!(p.peek(), TokenKind::LParen) && p.span().line == span.line {
                // Function call: name(args...), its `(` on the name's
                // line. A `(` that opens the next line starts the next
                // statement (`x := cycle` then `(a, b) := …`), since
                // the lexer gives the parser no line ends.
                parse_call(p, name, span)
            } else if p.at_member_dot() {
                parse_field_chain(p, name, span)
            } else if name == "true" || name == "false" {
                // The boolean literals (polydat_grammar.md §2.6): a
                // `bool` wherever they are written, never a name.
                Ok(Expr::BoolLit(name == "true", span))
            } else {
                Ok(Expr::Ident(name, span))
            }
        }
        // `input` is a soft keyword: usable as a plain identifier in
        // expressions (e.g. `hash(input)` inside a module body where
        // `input` is the parameter name).
        TokenKind::Input => {
            p.advance();
            let name = "input".to_string();
            if p.at_member_dot() {
                parse_field_chain(p, name, span)
            } else {
                Ok(Expr::Ident(name, span))
            }
        }
        // `cursor` is also a soft keyword in expression position:
        // the `over cursor.partitions` form (cursor_partitions.md §7.2) reads a
        // projection of a name spelled `cursor`. The statement-level
        // `cursor q = …` decl is handled by `parse_statement_into`
        // before expression parsing kicks in.
        TokenKind::Cursor => {
            p.advance();
            let name = "cursor".to_string();
            if p.at_member_dot() {
                parse_field_chain(p, name, span)
            } else {
                Ok(Expr::Ident(name, span))
            }
        }
        // `over` is a soft keyword used only by the cursor-decl
        // syntax; in expression position it's a plain identifier,
        // so a wire may be named `over`.
        TokenKind::Over => {
            p.advance();
            let name = "over".to_string();
            if p.at_member_dot() {
                parse_field_chain(p, name, span)
            } else {
                Ok(Expr::Ident(name, span))
            }
        }
        _ => Err(format!("expected expression, got {} at {}", p.peek(), span)),
    }
}

/// Desugar a string literal that contains `{ … }` placeholders
/// into a `printf` call.
///
/// String interpolation (polydat_grammar.md §9): `{name}` references resolve
/// to other bindings or workload parameters; the compiler
/// splits the template into a format string and the placeholder
/// expressions, then wires them into a `Printf` node that
/// formats at evaluation time. This is pure syntactic sugar —
/// no special runtime support beyond the standard node path.
///
/// Implementation: each placeholder body is lexed and parsed as
/// a full Polydat expression via the same `parse_expression` entry
/// the rest of the language uses, so nesting, function calls,
/// arithmetic, and field access all work uniformly:
///
/// | Input                                            | Result                                     |
/// |--------------------------------------------------|--------------------------------------------|
/// | `"hello"`                                        | `Expr::StringLit("hello")`                 |
/// | `"hello {name}"`                                 | `printf("hello {}", name)`                 |
/// | `"{a}-{b}"`                                      | `printf("{}-{}", a, b)`                    |
/// | `"{format_u64(hash(cycle), 10)}@example.com"`    | `printf("{}@example.com", format_u64(hash(cycle), 10))` |
/// | `"x={a + b}"`                                    | `printf("x={}", a + b)`                    |
/// | `"{x:05}"`                                       | `Expr::StringLit("{x:05}")` (format spec — left to printf) |
/// | `"{:05} {x}"`                                    | `printf("{{:05}} {}", x)` (the format spec is text) |
/// | `"{{literal}}"`                                  | `Expr::StringLit("{literal}")` (escaped braces) |
///
/// The placeholder scan is brace- and string-aware: `}` inside
/// a quoted string or inside nested parentheses doesn't
/// terminate the placeholder. `{{` and `}}` are literal braces.
/// A placeholder whose body does not parse as a complete
/// expression is literal text, braces included, and reads
/// nothing: beside a placeholder that parses it is text in the
/// format string, and a literal none of whose placeholders parses
/// stays a `StringLit` exactly as written, `{{` included, so a
/// printf format written by hand reaches `printf` unchanged. A
/// literal with no placeholder at all is its text with each `{{`
/// and `}}` read as one brace.
fn parse_interpolated_string(s: String, span: Span) -> Expr {
    let segments = match scan_interpolation_segments(&s) {
        Some(segs) => segs,
        None => return Expr::StringLit(s, span), // unbalanced — leave alone
    };

    if !segments
        .iter()
        .any(|seg| matches!(seg, Segment::Placeholder(_)))
    {
        // Only text and escaped braces: the escapes are the braces.
        let text = segments
            .iter()
            .map(|seg| match seg {
                Segment::Literal(text) => unescape_braces(text),
                Segment::Placeholder(_) => String::new(),
            })
            .collect();
        return Expr::StringLit(text, span);
    }

    // Build the printf format string and gather the placeholder
    // expressions, parsing each via the standard expression
    // parser so nested calls / arithmetic / field access all
    // work uniformly. A body that does not parse is text.
    let mut format_str = String::with_capacity(s.len());
    let mut placeholder_exprs: Vec<Expr> = Vec::new();
    for seg in segments {
        match seg {
            Segment::Literal(text) => format_str.push_str(&text),
            Segment::Placeholder(body) => match parse_placeholder_body(&body, span) {
                Ok(expr) => {
                    placeholder_exprs.push(expr);
                    format_str.push_str("{}");
                }
                Err(_) => {
                    format_str.push_str("{{");
                    format_str.push_str(&escape_braces(&body));
                    format_str.push_str("}}");
                }
            },
        }
    }
    if placeholder_exprs.is_empty() {
        // No placeholder parses: the literal is text, as written.
        return Expr::StringLit(s, span);
    }

    let mut args: Vec<Arg> = Vec::with_capacity(placeholder_exprs.len() + 1);
    args.push(Arg::Positional(Expr::StringLit(format_str, span)));
    for e in placeholder_exprs {
        args.push(Arg::Positional(e));
    }
    Expr::Call(CallExpr {
        func: "printf".into(),
        args,
        span,
    })
}

/// `text` with each `{{` read as `{` and each `}}` as `}`.
fn unescape_braces(text: &str) -> String {
    text.replace("{{", "{").replace("}}", "}")
}

/// `text` with each brace doubled, so a format string or a literal
/// reads it as that brace.
pub(crate) fn escape_braces(text: &str) -> String {
    text.replace('{', "{{").replace('}', "}}")
}

/// Whether a string literal whose text is `text`, written between
/// quotes as it stands, parses back to a `StringLit` of the same text:
/// false for text the parser would read a placeholder or an escaped
/// brace in, which a printer writes with its braces doubled
/// ([`escape_braces`]).
pub(crate) fn string_text_round_trips(text: &str) -> bool {
    matches!(
        parse_interpolated_string(text.to_string(), Span::new(0, 0)),
        Expr::StringLit(ref t, _) if t == text
    )
}

/// One piece of an interpolated string after segmentation.
enum Segment {
    /// Literal text to copy into the format string. Includes
    /// printf's own `{{` / `}}` escapes verbatim — printf's
    /// `parse_format` pass turns them into single-brace output.
    Literal(String),
    /// A `{ … }` placeholder body, with the surrounding braces
    /// stripped, which is lexed and parsed as a Polydat expression.
    Placeholder(String),
}

/// Walk the input, splitting at each `{` that opens a
/// placeholder (i.e. not part of `{{`). Brace and string
/// awareness: nested `(`/`[`/`{` increase depth, the matching
/// closer decreases it, and `}` only terminates a placeholder
/// when at depth zero and not inside a `"…"` string literal.
///
/// Returns `None` if a placeholder is unterminated — the caller
/// treats the whole input as a non-interpolated literal.
fn scan_interpolation_segments(s: &str) -> Option<Vec<Segment>> {
    let chars: Vec<char> = s.chars().collect();
    let mut segments: Vec<Segment> = Vec::new();
    let mut literal = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        // Escaped braces: keep verbatim in the literal so printf
        // emits a single-brace output.
        if c == '{' && i + 1 < chars.len() && chars[i + 1] == '{' {
            literal.push_str("{{");
            i += 2;
            continue;
        }
        if c == '}' && i + 1 < chars.len() && chars[i + 1] == '}' {
            literal.push_str("}}");
            i += 2;
            continue;
        }
        if c == '{' {
            if !literal.is_empty() {
                segments.push(Segment::Literal(std::mem::take(&mut literal)));
            }
            let body_start = i + 1;
            let body_end = find_placeholder_end(&chars, body_start)?;
            let body: String = chars[body_start..body_end].iter().collect();
            segments.push(Segment::Placeholder(body));
            i = body_end + 1; // skip the `}`
            continue;
        }
        literal.push(c);
        i += 1;
    }
    if !literal.is_empty() {
        segments.push(Segment::Literal(literal));
    }
    Some(segments)
}

/// Find the index of the `}` that closes the placeholder
/// starting at `start`. Tracks paren/bracket/brace depth and
/// double-quoted string state so unbalanced sub-expressions
/// inside a placeholder body don't terminate it prematurely.
fn find_placeholder_end(chars: &[char], start: usize) -> Option<usize> {
    let mut depth: i32 = 0;
    let mut in_string = false;
    let mut i = start;
    while i < chars.len() {
        let c = chars[i];
        if in_string {
            if c == '\\' && i + 1 < chars.len() {
                // Skip the escape sequence (eg \" or \\). One
                // char of lookahead is enough — we only need to
                // avoid mistaking the next char for a string
                // terminator.
                i += 2;
                continue;
            }
            if c == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match c {
            '"' => in_string = true,
            '(' | '[' | '{' => depth += 1,
            ')' | ']' => depth -= 1,
            '}' => {
                if depth == 0 {
                    return Some(i);
                }
                depth -= 1;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Lex and parse a placeholder body as a single Polydat expression,
/// every position in it `span`, the string that holds it, in its file
/// ([`lex_at`](crate::lexer::lex_at)).
fn parse_placeholder_body(body: &str, span: Span) -> Result<Expr, String> {
    let body = body.trim();
    if body.is_empty() {
        return Err("empty placeholder".into());
    }
    let tokens = crate::lexer::lex_at(body, span)?;
    parse_expression(tokens)
}

/// Parse a dotted field-access chain (`a.b`, `q.cursor.idx`) —
/// the base name has already been consumed and the parser sits
/// on the first `.`. Intermediate levels flatten into the
/// source using the established `__` wire convention, so
/// `q.cursor.idx` yields `FieldAccess { source: "q__cursor",
/// field: "idx" }` — the same shape one-level access lowers to,
/// reading the wire `q__cursor__idx`.
fn parse_field_chain(p: &mut Parser, base: String, span: Span) -> Result<Expr, String> {
    p.advance(); // consume the first '.'
    let mut source = base;
    let mut field = p.expect_ident()?;
    while p.at_member_dot() {
        p.advance();
        source = format!("{source}__{field}");
        field = p.expect_ident()?;
    }
    Ok(Expr::FieldAccess {
        source,
        field,
        span,
    })
}

/// Parse `name(args...)` — the name has already been consumed.
fn parse_call(p: &mut Parser, func: String, span: Span) -> Result<Expr, String> {
    p.advance(); // consume '('
    let mut args = Vec::new();

    p.no_leading_comma(|| format!("the arguments of `{func}`"))?;
    if !matches!(p.peek(), TokenKind::RParen) {
        loop {
            args.push(parse_arg(p)?);
            if !p.list_comma(&TokenKind::RParen, || format!("the arguments of `{func}`"))? {
                break;
            }
        }
    }

    p.expect(&TokenKind::RParen)?;
    Ok(Expr::Call(CallExpr { func, args, span }))
}

/// Parse a single argument: either `name: expr` (named) or `expr` (positional).
///
/// `name` accepts both plain identifiers and the soft keyword
/// `input` — the latter is the canonical parameter name in
/// host-provided cycle-driven modules.
fn parse_arg(p: &mut Parser) -> Result<Arg, String> {
    let arg_name: Option<String> = match p.peek() {
        TokenKind::Ident(name) => Some(name.clone()),
        TokenKind::Input => Some("input".to_string()),
        _ => None,
    };
    if let Some(name) = arg_name
        && p.pos + 1 < p.tokens.len()
        && matches!(p.tokens[p.pos + 1].kind, TokenKind::Colon)
    {
        p.advance(); // consume ident/keyword
        p.advance(); // consume ':'
        let value = parse_arg_value(p)?;
        return Ok(Arg::Named(name, value));
    }
    let expr = parse_arg_value(p)?;
    Ok(Arg::Positional(expr))
}

/// Parse an argument's value: an expression, or a hole `_`, `_ as name`
/// (polydat_grammar.md §8.2). A hole stands alone as the argument: `as`
/// after it is an alias, never a cast, and nothing else follows it.
fn parse_arg_value(p: &mut Parser) -> Result<Expr, String> {
    if !matches!(p.peek(), TokenKind::Underscore) {
        return parse_expr(p);
    }
    let span = p.span();
    p.advance(); // consume `_`
    let mut alias = None;
    if matches!(p.peek(), TokenKind::Ident(s) if s == "as") {
        p.advance(); // consume `as`
        alias = Some(p.expect_ident()?);
    }
    if !matches!(p.peek(), TokenKind::Comma | TokenKind::RParen) {
        return Err(format!(
            "the hole `_` at {} is the whole argument, `b: _` or `b: _ as name`, \
             and got {} after it; a hole is no value, so nothing computes with it",
            span,
            p.peek()
        ));
    }
    Ok(Expr::Hole { alias, span })
}

/// Parse `[expr, expr, ...]`
fn parse_array_lit(p: &mut Parser) -> Result<Expr, String> {
    let span = p.span();
    p.advance(); // consume '['
    let mut elements = Vec::new();

    p.no_leading_comma(|| format!("the list literal at {span}"))?;
    if !matches!(p.peek(), TokenKind::RBracket) {
        loop {
            elements.push(parse_expr(p)?);
            if !p.list_comma(&TokenKind::RBracket, || {
                format!("the list literal at {span}")
            })? {
                break;
            }
        }
    }

    p.expect(&TokenKind::RBracket)?;
    Ok(Expr::ArrayLit(elements, span))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::lex;
    use crate::pprint::pp_file;

    fn parse_str(s: &str) -> PolydatFile {
        let tokens = lex(s).unwrap();
        parse(tokens).unwrap()
    }

    fn parse_str_err(s: &str) -> String {
        let tokens = lex(s).unwrap();
        match parse(tokens) {
            Ok(_) => panic!("expected parse error from: {s:?}"),
            Err(e) => e,
        }
    }

    /// A list written with commas holds a value between each two and no
    /// comma before its first element or after its last
    /// (polydat_grammar.md §1.4): a list literal, a call's arguments, a
    /// module's parameters and outputs and a function type's parameters
    /// refuse an empty element, naming the list and the comma; a record
    /// type alone may end with a comma, and `[]` and `f()` are empty.
    #[test]
    fn a_list_with_an_empty_element_is_refused_naming_the_list() {
        let rule = "a list holds a value between each two commas, and no comma before its first \
                    element or after its last (polydat_grammar.md §1.4)";
        for (src, want) in [
            (
                "v := [, 5, 6]\n",
                "the list literal at line 1, col 6: the comma at line 1, col 7 comes before its first element; ",
            ),
            (
                "v := [1,, 2]\n",
                "the list literal at line 1, col 6: the comma at line 1, col 8 is followed by `,`, not another element; ",
            ),
            (
                "v := [1, 2,]\n",
                "the list literal at line 1, col 6: the comma at line 1, col 11 is followed by `]`, not another element; ",
            ),
            (
                "v := hash(1,)\n",
                "the arguments of `hash`: the comma at line 1, col 12 is followed by `)`, not another element; ",
            ),
            (
                "v := hash(, 1)\n",
                "the arguments of `hash`: the comma at line 1, col 11 comes before its first element; ",
            ),
            (
                "m(a: u64,) -> (b: u64) := {\n    b := a\n}\n",
                "the parameters of module 'm': the comma at line 1, col 9 is followed by `)`, not another element; ",
            ),
            (
                "m(a: u64) -> (b: u64,,) := {\n    b := a\n}\n",
                "the outputs of module 'm': the comma at line 1, col 21 is followed by `,`, not another element; ",
            ),
            (
                "m(f: fn(f64,) -> f64) -> (b: u64) := {\n    b := 1\n}\n",
                "a function type's parameters: the comma at line 1, col 12 is followed by `)`, not another element; ",
            ),
        ] {
            assert_eq!(parse_str_err(src), format!("{want}{rule}"), "{src}");
        }
        assert_eq!(
            parse_str_err("m(a: u64 b: u64) -> (c: u64) := {\n    c := a\n}\n"),
            "expected `)`, got `b` at line 1, col 10"
        );
        for src in [
            "type R := {a: u64, b: u64,}\n",
            "v := []\n",
            "v := cycle_count()\n",
            "v := [1, 2]\n",
        ] {
            parse_str(src);
        }
    }

    /// A string literal in a `for` header closes on the line it opens
    /// on (polydat_grammar.md §16.1). With one unclosed inside a bracket
    /// the header ran on through the next lines, taking in their
    /// comment and statement, and its printed form did not parse; it is
    /// refused where it opens, at the top of the header and inside it.
    #[test]
    fn a_for_header_string_that_does_not_close_on_its_line_is_refused() {
        for (src, at) in [
            (
                "for k in [\"a, \"b\"] {\n    # sweep\n    q := k\n}\n",
                "line 1, col 17",
            ),
            ("for k in 'a {\n    q := k\n}\n", "line 1, col 10"),
            (
                "s := for k in [1, 2] where {k} == \"x order lex\n# sweep\nt := 1\n",
                "line 1, col 35",
            ),
        ] {
            assert_eq!(
                lex(src).unwrap_err(),
                format!(
                    "unterminated string at {at}: a string in a `for` header closes on the line \
                     it opens on (polydat_grammar.md §16.1)"
                ),
                "{src}"
            );
        }
        // The `for` superfuzzer's mutant: a quote dropped inside the
        // first list leaves the header's last string open, inside the
        // bracket the list's own quotes no longer close, and the header
        // took in the `# sweep` comment and the next statement.
        let mutant = r#"input cycle: u64
extern fz_st: stream(u64, keep: 4)
sweep2 := for k1 in ["é", 'it\'s', "a where b", 'it\'s'] , k1 in ["日本", "q\"r", "p, q in r "p, q in r", "é"] where {k1} >= "verify" order reverse_lex where {k1} >= "日本"   # sweep
derived3 := for sweep2 where {k1} >= "x order lex/1" order reverse_lex
for k4 in ["naïve", "p, q in r", 'it\'s', "naïve"] , k5 in ["a where b", "naïve"] , k6 in ["x order lex/1", 'it\'s'] , k4 in ['it\'s', 'ü on ß'] , k5 in ["q\"r", "a where b", "x order lx/1"] , k6 in ["x order lex/1", 'it\'s'] where {k4} >= "read" order reverse_lex where {k5} >= "cold"{ // traverse
    prod8 := for k7 in ['it\'s', "a where b", "naïve"] , k7 in ["a where b", "a where b", "q\"r", "x order lex/1"] where {k7} >= "x order lex/1" order reverse_lex where {k7} >= "cold"
    w9 := mod(cycle, 45)
    s10 := "{k4}-{cycle}"
    tup11 := "{k4}|{k5}|{k6}"
}
"#;
        assert_eq!(
            lex(mutant).unwrap_err(),
            "unterminated string at line 3, col 168: a string in a `for` header closes on the line \
             it opens on (polydat_grammar.md §16.1)"
        );
        // Closed on its line, a string in the header is taken, and the
        // printed form parses back to the same header.
        let file = parse_str("for k in [\"a, \", \"b\"] {\n    q := k\n}\n");
        let printed = pp_file(&file);
        assert_eq!(pp_file(&parse_str(&printed)), printed);
        assert!(printed.contains("for k in [\"a, \", \"b\"] {"), "{printed}");
    }

    /// A comprehension that is one item of a list, a call's argument or
    /// a list literal's element, goes on past a comma that begins a
    /// further clause, a zip group's among them, and ends at any other
    /// (polydat_grammar.md §16.1); its printed form parses back the same.
    #[test]
    fn a_comprehension_in_a_list_ends_at_the_comma_that_begins_no_clause() {
        let groups = "for (a, b) in (xs, ys), (c, d) in (xs, ys) where {a} > 1 order lex/3";
        for (src, items) in [
            (format!("s := f({groups}, 2)\n"), 2),
            (format!("s := [{groups}, 2]\n"), 2),
            ("s := [for k in 0..3, j in 0..2, 2]\n".to_string(), 2),
            ("s := [1, for k in 0..3 order lex/2]\n".to_string(), 2),
        ] {
            let file = parse_str(&src);
            let Statement::Binding(b) = &file.statements[0] else {
                panic!("{src}");
            };
            let n = match &b.value {
                Expr::Call(c) => c.args.len(),
                Expr::ArrayLit(items, _) => items.len(),
                other => panic!("{src}: {other:?}"),
            };
            assert_eq!(n, items, "{src}");
            let printed = pp_file(&file);
            assert_eq!(pp_file(&parse_str(&printed)), printed, "{src}");
            assert_eq!(parse_str(&printed).statements.len(), 1, "{printed}");
        }
        // A `(` that groups opens no list, so a bare list source inside
        // it is the comprehension's, and the printer's parentheses
        // around an operand read back as written.
        let src = "s := (for k in 0.7, 1.0, 2.4 where {k} > 1 order shells) / 6\n";
        let file = parse_str(src);
        let Statement::Binding(b) = &file.statements[0] else {
            panic!("{src}");
        };
        assert!(
            matches!(&b.value, Expr::BinOp(lhs, _, _) if matches!(**lhs, Expr::For(_))),
            "{:?}",
            b.value
        );
        let printed = pp_file(&file);
        assert_eq!(pp_file(&parse_str(&printed)), printed);
    }

    fn cycle_modifier_of(f: &PolydatFile) -> BindingModifier {
        match &f.statements[0] {
            Statement::Binding(b) => b.modifier,
            other => panic!("expected cycle binding, got {other:?}"),
        }
    }

    /// A binding whose value ends in a bare name ends at its line: a
    /// destructuring binding on the next line is a statement of its own,
    /// not a call of that name. A call's `(` is on its name's line.
    #[test]
    fn a_parenthesis_opening_the_next_line_starts_a_statement() {
        let f = parse_str("x := cycle\n(a, b) := mixed_radix(cycle, 10, 0)\n");
        assert_eq!(f.statements.len(), 2, "{:?}", f.statements);
        match &f.statements[0] {
            Statement::Binding(b) => {
                assert!(matches!(b.value, Expr::Ident(ref n, _) if n == "cycle"))
            }
            other => panic!("expected a binding, got {other:?}"),
        }
        match &f.statements[1] {
            Statement::Binding(b) => assert_eq!(b.targets, ["a", "b"]),
            other => panic!("expected a binding, got {other:?}"),
        }
        let call = parse_str("y := hash(cycle)\n");
        match &call.statements[0] {
            Statement::Binding(b) => assert!(matches!(b.value, Expr::Call(_))),
            other => panic!("expected a binding, got {other:?}"),
        }
    }

    /// Every place a type is named refuses the spellings retired in
    /// 0.10.0 with the keyword to write instead, and accepts that
    /// keyword.
    #[test]
    fn a_retired_type_spelling_is_refused_with_its_keyword_everywhere_a_type_is_named() {
        let positions = [
            ("extern x: {T}\n", "extern x: {K}\n"),
            ("input x: {T}\n", "input x: {K}\n"),
            ("input (a: u64, x: {T})\n", "input (a: u64, x: {K})\n"),
            (
                "m(a: {T}) -> (b: u64) := {\n b := 1\n}\n",
                "m(a: {K}) -> (b: u64) := {\n b := 1\n}\n",
            ),
            (
                "m(a: u64) -> (b: {T}) := {\n b := 1\n}\n",
                "m(a: u64) -> (b: {K}) := {\n b := 1\n}\n",
            ),
            ("shared x: {T} := 1\n", "shared x: {K} := 1\n"),
            ("y := x as {T}\n", "y := x as {K}\n"),
            ("tile t := \"${x:{T}}\"\n", "tile t := \"${x:{K}}\"\n"),
        ];
        for (retired, keyword) in [
            ("String", "str"),
            ("Str", "str"),
            ("Json", "json"),
            ("Ext", "ext"),
        ] {
            for (refused, accepted) in positions {
                let refused = refused.replace("{T}", retired);
                let err = parse_str_err(&refused);
                assert!(
                    err.contains(&format!(
                        "`{retired}` is no longer a type keyword; write `{keyword}`"
                    )),
                    "{refused:?}: {err}"
                );
                parse_str(&accepted.replace("{K}", keyword));
            }
        }
    }

    /// A declaration that names a type which does not exist is refused
    /// where it is written, in every declaration form: inputs and
    /// module outputs included, which once compiled with the unknown
    /// name ignored.
    #[test]
    fn a_declaration_naming_no_type_is_refused() {
        for src in [
            "extern x: strr\n",
            "input x: strr\n",
            "input (a: u64, x: strr)\n",
        ] {
            let err = parse_str_err(src);
            assert!(
                err.contains("`strr` is not a type keyword"),
                "{src:?}: {err}"
            );
        }
        // Where a record type may be written, a name that is no keyword
        // is a `type` alias, which the compiler resolves or refuses
        // (type_system.md §8.2); the parser keeps it as written.
        for src in [
            "m(a: strr) -> (b: u64) := {\n b := 1\n}\n",
            "m(a: u64) -> (b: strr) := {\n b := 1\n}\n",
            "shared x: strr := 1\n",
        ] {
            let f = parse_str(src);
            assert!(pp_file(&f).contains("strr"), "{src:?}");
        }
        // A retired spelling is refused there too, with its keyword.
        let err = parse_str_err("m(a: String) -> (b: u64) := {\n b := 1\n}\n");
        assert!(err.contains("write `str`"), "{err}");
    }

    /// `type Name := {…}` declares a record type; member access binds to
    /// a call, a parenthesized expression and a dotted name, tighter
    /// than a unary operator (type_system.md §8.3).
    #[test]
    fn record_types_and_member_access_parse() {
        let f = parse_str(
            "type W := {n: u64, inner: {a: f64}}\n\
             m(w: W) -> (o: {x: u64, y: W}) := {\n o := w\n}\n\
             shared s: {a: u64} := f(1)\n\
             a := f(x).m\nb := (g(x)).m.n\nc := (p).q\nd := -f(x).m\n",
        );
        let printed = pp_file(&f);
        for expected in [
            "type W := {n: u64, inner: {a: f64}}",
            "m(w: W) -> (o: {x: u64, y: W})",
            "shared s: {a: u64} := f(1)",
            "a := f(x).m",
            "b := g(x).m.n",
            "c := p.q",
            "d := (-f(x).m)",
        ] {
            assert!(printed.contains(expected), "{expected}: {printed}");
        }
        assert_eq!(pp_file(&parse_str(&printed)), printed);
        for (src, refusal) in [
            ("type W := {}\n", "has no members"),
            (
                "type W := {a: u64, a: f64}\n",
                "member `a` is declared twice",
            ),
            ("type u64 := {a: u64}\n", "is a type keyword"),
            ("type W := u64\n", "expected a record type"),
            ("type := 1\n", "expected identifier"),
        ] {
            let err = parse_str_err(src);
            assert!(err.contains(refusal), "{src:?}: {err}");
        }
    }

    #[test]
    fn parse_volatile_modifier() {
        let f = parse_str("volatile x := 42");
        let m = cycle_modifier_of(&f);
        assert!(m.is_volatile() && !m.is_const() && !m.is_shared());
    }

    #[test]
    fn parse_modifiers_in_any_order_yields_same_set() {
        let m1 = cycle_modifier_of(&parse_str("shared volatile x := 42"));
        let m2 = cycle_modifier_of(&parse_str("volatile shared x := 42"));
        assert_eq!(
            m1, m2,
            "ordering shouldn't matter: `shared volatile` and `volatile shared` collapse to the same set"
        );
        assert!(m1.is_shared() && m1.is_volatile());
    }

    #[test]
    fn parse_rejects_shared_const_in_either_order() {
        for src in ["const shared x := 42", "shared const x := 42"] {
            let err = parse_str_err(src);
            assert!(
                err.contains("const") && err.contains("shared"),
                "error should name the conflicting keywords: {err}"
            );
        }
    }

    #[test]
    fn parse_shared_volatile_combination() {
        let m = cycle_modifier_of(&parse_str("shared volatile x := 42"));
        assert!(m.is_shared() && m.is_volatile() && !m.is_const());
    }

    #[test]
    fn parse_rejects_const_volatile_combo() {
        let err = parse_str_err("const volatile x := 42");
        assert!(
            err.contains("const") && err.contains("volatile"),
            "error should name the conflicting keywords: {err}"
        );
    }

    #[test]
    fn parse_rejects_volatile_const_combo_same_as_const_volatile() {
        // Order-independent rejection.
        let err = parse_str_err("volatile const x := 42");
        assert!(err.contains("const") && err.contains("volatile"));
    }

    #[test]
    fn parse_rejects_duplicate_modifier() {
        let err = parse_str_err("const const x := 42");
        assert!(
            err.contains("duplicate"),
            "error should call out duplicate: {err}"
        );
    }

    #[test]
    fn parse_volatile_const_binding() {
        // `volatile const x := 42` — const binding with volatile
        // modifier. The grammar accepts modifier stacking; the
        // `const + volatile` combination is rejected by
        // `BindingModifier::from_iter` as semantically
        // contradictory, but `volatile` alone (no const) is fine
        // and the parser must accept the lexical sequence.
        let f = parse_str("volatile x := 42");
        match &f.statements[0] {
            Statement::Binding(b) => {
                assert!(b.modifier.is_volatile());
                assert!(!b.modifier.is_const());
            }
            other => panic!("expected binding, got {other:?}"),
        }
    }

    #[test]
    fn parse_input_bare() {
        let f = parse_str("input cycle: u64");
        assert_eq!(f.statements.len(), 1);
        match &f.statements[0] {
            Statement::InputDecl(d) => {
                assert_eq!(d.name, "cycle");
                assert_eq!(d.ty.as_deref(), Some("u64"));
            }
            other => panic!("expected InputDecl, got {other:?}"),
        }
    }

    #[test]
    fn parse_input_bare_untyped() {
        let f = parse_str("input cycle");
        match &f.statements[0] {
            Statement::InputDecl(d) => {
                assert_eq!(d.name, "cycle");
                assert!(d.ty.is_none(), "no type annotation");
            }
            other => panic!("expected InputDecl, got {other:?}"),
        }
    }

    #[test]
    fn parse_input_tuple_form() {
        // Tuple form desugars to N InputDecl statements, mirroring
        // the module-signature param-list shape.
        let f = parse_str("input (cycle: u64, q: f64)");
        assert_eq!(f.statements.len(), 2);
        match &f.statements[0] {
            Statement::InputDecl(d) => {
                assert_eq!(d.name, "cycle");
                assert_eq!(d.ty.as_deref(), Some("u64"));
            }
            other => panic!("expected InputDecl, got {other:?}"),
        }
        match &f.statements[1] {
            Statement::InputDecl(d) => {
                assert_eq!(d.name, "q");
                assert_eq!(d.ty.as_deref(), Some("f64"));
            }
            other => panic!("expected InputDecl, got {other:?}"),
        }
    }

    #[test]
    fn parse_input_tuple_empty_rejected() {
        // `input ()` is malformed — to declare zero inputs, omit the line.
        let tokens = crate::lexer::lex("input ()").unwrap();
        let err = parse(tokens).unwrap_err();
        assert!(
            err.contains("empty"),
            "error should mention empty tuple: {err}"
        );
    }

    #[test]
    fn parse_const_binding() {
        let f = parse_str("const lut := dist_normal(72.0, 5.0)");
        assert_eq!(f.statements.len(), 1);
        match &f.statements[0] {
            Statement::Binding(b) => {
                assert_eq!(b.targets, vec!["lut"]);
                assert!(b.modifier.is_const());
                match &b.value {
                    Expr::Call(c) => {
                        assert_eq!(c.func, "dist_normal");
                        assert_eq!(c.args.len(), 2);
                    }
                    _ => panic!("expected call"),
                }
            }
            _ => panic!("expected const binding"),
        }
    }

    #[test]
    fn parse_cycle_binding() {
        let f = parse_str("seed := hash(cycle)");
        match &f.statements[0] {
            Statement::Binding(b) => {
                assert_eq!(b.targets, vec!["seed"]);
                match &b.value {
                    Expr::Call(c) => {
                        assert_eq!(c.func, "hash");
                        assert_eq!(c.args.len(), 1);
                    }
                    _ => panic!("expected call"),
                }
            }
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_destructuring() {
        let f = parse_str("(tenant, device, reading) := mixed_radix(cycle, 100, 1000, 0)");
        match &f.statements[0] {
            Statement::Binding(b) => {
                assert_eq!(b.targets, vec!["tenant", "device", "reading"]);
                match &b.value {
                    Expr::Call(c) => {
                        assert_eq!(c.func, "mixed_radix");
                        assert_eq!(c.args.len(), 4);
                    }
                    _ => panic!("expected call"),
                }
            }
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_named_args() {
        let f = parse_str("const lut := dist_normal(mean: 72.0, stddev: 5.0)");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => {
                    assert!(matches!(&c.args[0], Arg::Named(n, _) if n == "mean"));
                    assert!(matches!(&c.args[1], Arg::Named(n, _) if n == "stddev"));
                }
                _ => panic!("expected call"),
            },
            _ => panic!("expected const binding"),
        }
    }

    #[test]
    fn parse_string_lit_plain() {
        // Bare strings without `{name}` placeholders stay as
        // `Expr::StringLit`.
        let f = parse_str(r#"id := "static text""#);
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::StringLit(s, _) => assert_eq!(s, "static text"),
                _ => panic!("expected string lit"),
            },
            _ => panic!("expected binding"),
        }
    }

    #[test]
    fn parse_string_lit_interpolated() {
        // Strings containing `{ident}` placeholders compile to a
        // `printf(fmt, idents...)` call so the named idents flow
        // as wires from the surrounding scope.
        let f = parse_str(r#"id := "{code}-{seq}""#);
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => {
                    assert_eq!(c.func, "printf");
                    assert_eq!(c.args.len(), 3);
                    match &c.args[0] {
                        Arg::Positional(Expr::StringLit(s, _)) => assert_eq!(s, "{}-{}"),
                        _ => panic!("expected format string as first arg"),
                    }
                    match &c.args[1] {
                        Arg::Positional(Expr::Ident(n, _)) => assert_eq!(n, "code"),
                        _ => panic!("expected ident `code`"),
                    }
                    match &c.args[2] {
                        Arg::Positional(Expr::Ident(n, _)) => assert_eq!(n, "seq"),
                        _ => panic!("expected ident `seq`"),
                    }
                }
                other => panic!("expected printf call, got {other:?}"),
            },
            _ => panic!("expected binding"),
        }
    }

    #[test]
    fn parse_string_lit_format_spec_left_alone() {
        // printf format specs (`{:05}`, `{:x}`, `{:.3}`) and
        // empty positional placeholders (`{}`) aren't valid GK
        // expressions, so the literal is preserved untouched
        // for printf's own parser.
        let f = parse_str(r#"id := "x={:05}""#);
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::StringLit(s, _) => assert_eq!(s, "x={:05}"),
                _ => panic!("expected literal"),
            },
            _ => panic!("expected binding"),
        }
    }

    #[test]
    fn parse_string_lit_nested_call() {
        // Function calls inside placeholders (polydat_grammar.md §9)
        // parse as full expressions and become printf args.
        let f = parse_str(r#"email := "{format_u64(hash(cycle), 10)}@example.com""#);
        let call = match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => c,
                other => panic!("expected printf call, got {other:?}"),
            },
            _ => panic!("expected binding"),
        };
        assert_eq!(call.func, "printf");
        assert_eq!(call.args.len(), 2);
        match &call.args[0] {
            Arg::Positional(Expr::StringLit(s, _)) => assert_eq!(s, "{}@example.com"),
            other => panic!("expected format string, got {other:?}"),
        }
        match &call.args[1] {
            Arg::Positional(Expr::Call(inner)) => {
                assert_eq!(inner.func, "format_u64");
                assert_eq!(inner.args.len(), 2);
                match &inner.args[0] {
                    Arg::Positional(Expr::Call(h)) => assert_eq!(h.func, "hash"),
                    other => panic!("expected hash(...) call, got {other:?}"),
                }
                match &inner.args[1] {
                    Arg::Positional(Expr::IntLit(10, _)) => {}
                    other => panic!("expected literal 10, got {other:?}"),
                }
            }
            other => panic!("expected format_u64 call, got {other:?}"),
        }
    }

    #[test]
    fn parse_string_lit_arithmetic_in_placeholder() {
        // Infix arithmetic inside placeholders parses via the
        // standard Pratt expression path.
        let f = parse_str(r#"id := "x={a + b * 2}""#);
        let call = match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => c,
                other => panic!("expected call, got {other:?}"),
            },
            _ => panic!("expected binding"),
        };
        assert_eq!(call.func, "printf");
        match &call.args[1] {
            Arg::Positional(Expr::BinOp(_, BinOpKind::Add, _)) => {}
            other => panic!("expected addition, got {other:?}"),
        }
    }

    #[test]
    fn parse_string_lit_field_access() {
        // Field access (`base.ordinal`) inside placeholders.
        let f = parse_str(r#"k := "row {row.id}""#);
        let call = match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => c,
                other => panic!("expected call, got {other:?}"),
            },
            _ => panic!("expected binding"),
        };
        assert_eq!(call.func, "printf");
        match &call.args[1] {
            Arg::Positional(Expr::FieldAccess { source, field, .. }) => {
                assert_eq!(source, "row");
                assert_eq!(field, "id");
            }
            other => panic!("expected field access, got {other:?}"),
        }
    }

    #[test]
    fn parse_string_lit_escaped_braces() {
        // Doubled braces (`{{`, `}}`) keep printf's escape
        // semantics — they emit literal `{` / `}` at format time
        // and don't open a placeholder.
        let f = parse_str(r#"k := "{{not a placeholder}} but {real}""#);
        let call = match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => c,
                other => panic!("expected call, got {other:?}"),
            },
            _ => panic!("expected binding"),
        };
        match &call.args[0] {
            Arg::Positional(Expr::StringLit(s, _)) => {
                assert_eq!(s, "{{not a placeholder}} but {}");
            }
            other => panic!("expected fmt string, got {other:?}"),
        }
        match &call.args[1] {
            Arg::Positional(Expr::Ident(n, _)) => assert_eq!(n, "real"),
            other => panic!("expected ident `real`, got {other:?}"),
        }
    }

    #[test]
    fn parse_string_lit_unterminated_falls_back() {
        // An unterminated `{` makes the whole string stay literal.
        let f = parse_str(r#"k := "missing close {abc""#);
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::StringLit(s, _) => assert_eq!(s, "missing close {abc"),
                other => panic!("expected literal, got {other:?}"),
            },
            _ => panic!("expected binding"),
        }
    }

    /// The value of the one binding `src` writes.
    fn bound(src: &str) -> Expr {
        match &parse_str(src).statements[0] {
            Statement::Binding(b) => b.value.clone(),
            other => panic!("expected binding, got {other:?}"),
        }
    }

    #[test]
    fn parse_string_lit_with_only_malformed_placeholders_stays_as_written() {
        // A body that is no expression is text, and a literal none of
        // whose placeholders parses keeps its text, `{{` included.
        for (src, text) in [
            (
                r#"s := "sum(increase(attempt_failure{phase=\"healthy\"}[1s]))""#,
                r#"sum(increase(attempt_failure{phase="healthy"}[1s]))"#,
            ),
            (r#"s := "{} {{x}}""#, "{} {{x}}"),
        ] {
            match bound(src) {
                Expr::StringLit(s, _) => assert_eq!(s, text),
                other => panic!("expected literal, got {other:?}"),
            }
        }
    }

    #[test]
    fn parse_string_lit_malformed_placeholder_beside_a_valid_one_is_text() {
        // `{:05}` and `{phase="h"}` are text in the format string; only
        // `{x}` is a placeholder.
        let call = match bound(r#"s := "{:05} {x} {phase=\"h\"} {{y}}""#) {
            Expr::Call(c) => c,
            other => panic!("expected call, got {other:?}"),
        };
        assert_eq!(call.func, "printf");
        assert_eq!(call.args.len(), 2);
        match &call.args[0] {
            Arg::Positional(Expr::StringLit(s, _)) => {
                assert_eq!(s, r#"{{:05}} {} {{phase="h"}} {{y}}"#)
            }
            other => panic!("expected fmt string, got {other:?}"),
        }
        assert!(matches!(&call.args[1], Arg::Positional(Expr::Ident(n, _)) if n == "x"));
    }

    #[test]
    fn parse_string_lit_with_no_placeholder_reads_escaped_braces_as_braces() {
        match bound(r#"s := "a{{b}}c""#) {
            Expr::StringLit(s, _) => assert_eq!(s, "a{b}c"),
            other => panic!("expected literal, got {other:?}"),
        }
    }

    #[test]
    fn a_string_literal_prints_back_to_its_own_text() {
        // Text the parser would read a placeholder or an escape in is
        // printed with its braces doubled, and reads back the same.
        for text in ["a{b}c", "{:05}", "{} {{x}}", "a{{b}}", "{:05} {x}", "plain"] {
            let printed = crate::pprint::pp_expr(&Expr::StringLit(text.into(), Span::new(1, 1)));
            match bound(&format!("s := {printed}")) {
                Expr::StringLit(s, _) => assert_eq!(s, text, "{printed}"),
                other => panic!("{printed}: expected literal, got {other:?}"),
            }
        }
    }

    #[test]
    fn parse_string_lit_parens_in_placeholder() {
        // Function-call parens inside a placeholder don't
        // confuse the brace scanner; the matching `}` is found
        // at depth zero.
        let f = parse_str(r#"k := "{abs(x - y)}""#);
        let call = match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => c,
                other => panic!("expected call, got {other:?}"),
            },
            _ => panic!("expected binding"),
        };
        assert_eq!(call.func, "printf");
        match &call.args[1] {
            Arg::Positional(Expr::Call(inner)) => assert_eq!(inner.func, "abs"),
            other => panic!("expected abs call, got {other:?}"),
        }
    }

    /// The value of the one binding `src` holds.
    fn bound_value(src: &str) -> Expr {
        match &parse_str(src).statements[0] {
            Statement::Binding(b) => b.value.clone(),
            other => panic!("expected a binding, got {other:?}"),
        }
    }

    /// `func(args…)` as the parser writes it, compared by its printed
    /// form, which names the call and its arguments.
    fn printed(e: &Expr) -> String {
        crate::pprint::pp_expr(e)
    }

    /// A postfix `[i]` is `vec_at` and a postfix `[lo..hi]` `vec_slice`,
    /// over any list-valued expression, the open ends `0` and `u64::MAX`
    /// and `..=hi` the end `hi + 1` (polydat_grammar.md §6.4).
    #[test]
    fn a_postfix_index_and_slice_are_their_list_nodes() {
        let cases = [
            ("x := a[0]", "vec_at(a, 0)"),
            ("x := a[i + 1]", "vec_at(a, (i + 1))"),
            ("x := p.stable[0]", "vec_at(p.stable, 0)"),
            ("x := f(w).center[2]", "vec_at(f(w).center, 2)"),
            ("x := [a, b][1]", "vec_at([a, b], 1)"),
            ("x := a[1..3]", "vec_slice(a, 1, 3)"),
            ("x := a[lo..hi]", "vec_slice(a, lo, hi)"),
            ("x := a[lo..=hi]", "vec_slice(a, lo, (hi + 1))"),
            ("x := a[2..]", "vec_slice(a, 2, 18446744073709551615)"),
            ("x := a[..n]", "vec_slice(a, 0, n)"),
            ("x := a[..=n]", "vec_slice(a, 0, (n + 1))"),
            ("x := a[..]", "vec_slice(a, 0, 18446744073709551615)"),
            ("x := a[1..3][0]", "vec_at(vec_slice(a, 1, 3), 0)"),
            ("x := a[0].m", "vec_at(a, 0).m"),
            ("x := -a[0]", "(-vec_at(a, 0))"),
            (
                "x := a[0] + b[1] * 2",
                "(vec_at(a, 0) + (vec_at(b, 1) * 2))",
            ),
            ("x := a[vec_len(a) - 1]", "vec_at(a, (vec_len(a) - 1))"),
        ];
        for (src, want) in cases {
            let e = bound_value(src);
            assert_eq!(printed(&e), want, "{src}");
            // The printed call parses back to the same tree.
            let again = bound_value(&format!("x := {}", printed(&e)));
            assert_eq!(printed(&again), want, "{src}");
        }
    }

    /// A `[` that opens a line is not an index of what ends the line
    /// before it, as a `(` that opens a line is no call: the lexer gives
    /// the parser no line ends, and statement boundaries decide. A list
    /// literal after a comma is a list, and `..` in brackets is a range,
    /// never a member access.
    #[test]
    fn a_postfix_bracket_is_on_its_expressions_line() {
        let err = parse_str_err("x := a\n[1, 2]\n");
        assert!(!err.is_empty());
        // On the same line it indexes; on the next line of a call's
        // arguments it is the next argument's list.
        assert_eq!(printed(&bound_value("x := f(a,\n[1, 2])")), "f(a, [1, 2])");
        assert_eq!(
            printed(&bound_value("x := f(\n  a\n)[0]")),
            "vec_at(f(a), 0)"
        );
        assert!(!parse_str_err("x := f(a\n[1])").is_empty());
        // `lo` a name: its `.` and the next are the range, no member.
        assert_eq!(printed(&bound_value("x := a[b..c]")), "vec_slice(a, b, c)");
        assert_eq!(
            printed(&bound_value("x := a[p.q..r.s]")),
            "vec_slice(a, p.q, r.s)"
        );
        // A list literal of lists is no index.
        assert!(matches!(bound_value("x := [[1], [2]]"), Expr::ArrayLit(..)));
    }

    /// A slice's `..=` names its last position, so it is not open.
    #[test]
    fn an_inclusive_slice_names_its_end() {
        let err = parse_str_err("x := a[1..=]");
        assert!(err.contains("`..=` names its last position"), "{err}");
        let err = parse_str_err("x := a[]");
        assert!(err.contains("expected expression"), "{err}");
    }

    #[test]
    fn parse_array_lit() {
        let f = parse_str("const weights := [60.0, 20.0, 15.0, 5.0]");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::ArrayLit(elems, _) => assert_eq!(elems.len(), 4),
                _ => panic!("expected array lit"),
            },
            _ => panic!("expected const binding"),
        }
    }

    #[test]
    fn parse_nested_call() {
        let f = parse_str("x := hash(interleave(a, b))");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => {
                    assert_eq!(c.func, "hash");
                    assert_eq!(c.args.len(), 1);
                    match &c.args[0] {
                        Arg::Positional(Expr::Call(inner)) => {
                            assert_eq!(inner.func, "interleave");
                            assert_eq!(inner.args.len(), 2);
                        }
                        _ => panic!("expected nested call"),
                    }
                }
                _ => panic!("expected call"),
            },
            _ => panic!("expected binding"),
        }
    }

    #[test]
    fn parse_full_program() {
        let src = r#"
            // Const bindings (compile-time fold or scope-init pull)
            const temp_lut := dist_normal(mean: 72.0, stddev: 5.0)
            const weights := [60.0, 20.0, 15.0]

            // Cycle bindings (per-cycle eval)
            input cycle: u64
            (tenant, device) := mixed_radix(cycle, 100, 0)
            tenant_h := hash(tenant)
            code := mod(tenant_h, 10000)
            device_id := "{code}-{seq}"
        "#;
        let f = parse_str(src);
        assert_eq!(f.statements.len(), 7);
    }

    #[test]
    fn parse_mixed_positional_named() {
        let f = parse_str("const lut := dist_normal(72.0, 5.0, resolution: 2000)");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => {
                    assert!(matches!(&c.args[0], Arg::Positional(_)));
                    assert!(matches!(&c.args[1], Arg::Positional(_)));
                    assert!(matches!(&c.args[2], Arg::Named(n, _) if n == "resolution"));
                }
                _ => panic!("expected call"),
            },
            _ => panic!("expected const binding"),
        }
    }

    #[test]
    fn parse_simple_addition() {
        let f = parse_str("y := a + b");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::BinOp(lhs, BinOpKind::Add, rhs) => {
                    assert!(matches!(**lhs, Expr::Ident(ref s, _) if s == "a"));
                    assert!(matches!(**rhs, Expr::Ident(ref s, _) if s == "b"));
                }
                _ => panic!("expected BinOp Add, got {:?}", b.value),
            },
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_precedence_mul_over_add() {
        // `a + b * c` should parse as `a + (b * c)`
        let f = parse_str("y := a + b * c");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::BinOp(lhs, BinOpKind::Add, rhs) => {
                    assert!(matches!(**lhs, Expr::Ident(ref s, _) if s == "a"));
                    match &**rhs {
                        Expr::BinOp(rl, BinOpKind::Mul, rr) => {
                            assert!(matches!(**rl, Expr::Ident(ref s, _) if s == "b"));
                            assert!(matches!(**rr, Expr::Ident(ref s, _) if s == "c"));
                        }
                        _ => panic!("expected inner Mul"),
                    }
                }
                _ => panic!("expected outer Add"),
            },
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_parenthesized_grouping() {
        // `(a + b) * c` — parens override precedence
        let f = parse_str("y := (a + b) * c");
        match &f.statements[0] {
            Statement::Binding(b) => {
                match &b.value {
                    Expr::BinOp(lhs, BinOpKind::Mul, rhs) => {
                        match &**lhs {
                            Expr::BinOp(_, BinOpKind::Add, _) => {} // correct
                            _ => panic!("expected inner Add in lhs"),
                        }
                        assert!(matches!(**rhs, Expr::Ident(ref s, _) if s == "c"));
                    }
                    _ => panic!("expected outer Mul"),
                }
            }
            _ => panic!("expected cycle binding"),
        }
    }

    /// Helper: unwrap a binding's value as the `if` call the block form desugars to.
    fn if_call(src: &str) -> CallExpr {
        let f = parse_str(src);
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => {
                    assert_eq!(
                        c.func, "if",
                        "block form must desugar to the `if` intrinsic"
                    );
                    assert_eq!(c.args.len(), 3, "if intrinsic takes (cond, then, else)");
                    c.clone()
                }
                other => panic!("expected Call, got {:?}", other),
            },
            _ => panic!("expected binding"),
        }
    }

    #[test]
    fn if_block_desugars_to_the_call_intrinsic() {
        // The whole point: the block form is sugar, not a second construct. It must
        // produce exactly what the long-standing call form produces, so branch-type
        // dispatch and widening in binding.rs apply to it unchanged.
        let block = if_call("y := if c { a } else { b }");
        let call = if_call("y := if(c, a, b)");
        for (i, (bl, ca)) in block.args.iter().zip(call.args.iter()).enumerate() {
            match (bl, ca) {
                (Arg::Positional(Expr::Ident(x, _)), Arg::Positional(Expr::Ident(y, _))) => {
                    assert_eq!(x, y, "arg {} differs between block and call form", i);
                }
                _ => panic!("expected plain idents in both forms"),
            }
        }
    }

    #[test]
    fn if_block_accepts_expressions_in_condition_and_branches() {
        let c = if_call("y := if segments > 0 { total / segments } else { 0 }");
        assert!(
            matches!(
                &c.args[0],
                Arg::Positional(Expr::BinOp(_, BinOpKind::Gt, _))
            ),
            "condition should parse as a full expression"
        );
        assert!(
            matches!(
                &c.args[1],
                Arg::Positional(Expr::BinOp(_, BinOpKind::Div, _))
            ),
            "then-branch should parse as a full expression"
        );
    }

    #[test]
    fn if_block_chains_else_if() {
        // `else if` nests as the else-branch, so the chain is right-associative.
        let c = if_call("y := if a { 1 } else if b { 2 } else { 3 }");
        match &c.args[2] {
            Arg::Positional(Expr::Call(inner)) => {
                assert_eq!(inner.func, "if");
                assert!(matches!(
                    &inner.args[1],
                    Arg::Positional(Expr::IntLit(2, _))
                ));
                assert!(matches!(
                    &inner.args[2],
                    Arg::Positional(Expr::IntLit(3, _))
                ));
            }
            other => panic!("expected nested if in else position, got {:?}", other),
        }
    }

    #[test]
    fn if_block_nests_inside_other_expressions() {
        // It is an expression, so it composes like one.
        let f = parse_str("y := 1 + if c { 2 } else { 3 }");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::BinOp(_, BinOpKind::Add, rhs) => {
                    assert!(matches!(**rhs, Expr::Call(ref c) if c.func == "if"));
                }
                other => panic!("expected Add with an if on the rhs, got {:?}", other),
            },
            _ => panic!("expected binding"),
        }
    }

    #[test]
    fn if_call_form_still_parses_as_a_call() {
        // `if` stays a soft keyword: `if(` must not be captured by the block form.
        let c = if_call("y := if(c, a, b)");
        assert_eq!(c.args.len(), 3);
    }

    #[test]
    fn if_block_requires_else() {
        // Every Polydat expression yields a value, so a one-armed if has no result
        // on the false path. The error must say that rather than failing cryptically.
        let err = parse_str_err("y := if c { a }");
        assert!(
            err.contains("else"),
            "error should name the missing else: {}",
            err
        );
    }

    #[test]
    fn if_block_reports_a_missing_brace_helpfully() {
        let err = parse_str_err("y := if c a else b");
        assert!(
            err.contains("if <cond>"),
            "error should show the block form: {}",
            err
        );
    }

    #[test]
    fn parse_unary_negation() {
        let f = parse_str("y := -x");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::UnaryNeg(inner, _) => {
                    assert!(matches!(**inner, Expr::Ident(ref s, _) if s == "x"));
                }
                _ => panic!("expected UnaryNeg"),
            },
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_func_call_with_infix_arg() {
        // `sin(cycle * 0.25)` — infix inside function args
        let f = parse_str("y := sin(cycle * 0.25)");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::Call(c) => {
                    assert_eq!(c.func, "sin");
                    assert_eq!(c.args.len(), 1);
                    match &c.args[0] {
                        Arg::Positional(Expr::BinOp(_, BinOpKind::Mul, _)) => {}
                        _ => panic!("expected Mul inside sin() arg"),
                    }
                }
                _ => panic!("expected call"),
            },
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_power_right_associative() {
        // `a ** b ** c` should parse as `a ** (b ** c)` (right-associative)
        let f = parse_str("y := a ** b ** c");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::BinOp(lhs, BinOpKind::Pow, rhs) => {
                    assert!(matches!(**lhs, Expr::Ident(ref s, _) if s == "a"));
                    match &**rhs {
                        Expr::BinOp(rl, BinOpKind::Pow, rr) => {
                            assert!(matches!(**rl, Expr::Ident(ref s, _) if s == "b"));
                            assert!(matches!(**rr, Expr::Ident(ref s, _) if s == "c"));
                        }
                        _ => panic!("expected inner Pow"),
                    }
                }
                _ => panic!("expected outer Pow"),
            },
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_negate_function_call() {
        // `-sin(x)` — unary negation of a function call
        let f = parse_str("y := -sin(x)");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::UnaryNeg(inner, _) => match &**inner {
                    Expr::Call(c) => assert_eq!(c.func, "sin"),
                    _ => panic!("expected Call inside UnaryNeg"),
                },
                _ => panic!("expected UnaryNeg"),
            },
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_all_operators() {
        // Ensure all operators parse without error.
        let f = parse_str("y := a + b - c * d / e % f ** g");
        match &f.statements[0] {
            Statement::Binding(_) => {} // just checking it parses
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_star_star_power() {
        // `x ** 2.0` parses as BinOp(x, Pow, 2.0)
        let f = parse_str("y := x ** 2.0");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::BinOp(lhs, BinOpKind::Pow, rhs) => {
                    assert!(matches!(**lhs, Expr::Ident(ref s, _) if s == "x"));
                    assert!(matches!(**rhs, Expr::FloatLit(v, _) if v == 2.0));
                }
                _ => panic!("expected BinOp Pow, got {:?}", b.value),
            },
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_caret_is_xor() {
        // `a ^ b` parses as BinOp(a, BitXor, b)
        let f = parse_str("y := a ^ b");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::BinOp(lhs, BinOpKind::BitXor, rhs) => {
                    assert!(matches!(**lhs, Expr::Ident(ref s, _) if s == "a"));
                    assert!(matches!(**rhs, Expr::Ident(ref s, _) if s == "b"));
                }
                _ => panic!("expected BinOp BitXor, got {:?}", b.value),
            },
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_bitand_binds_tighter_than_bitor() {
        // `a & b | c` should parse as `(a & b) | c`
        let f = parse_str("y := a & b | c");
        match &f.statements[0] {
            Statement::Binding(b) => {
                match &b.value {
                    Expr::BinOp(lhs, BinOpKind::BitOr, rhs) => {
                        match &**lhs {
                            Expr::BinOp(_, BinOpKind::BitAnd, _) => {} // correct
                            _ => panic!("expected inner BitAnd in lhs"),
                        }
                        assert!(matches!(**rhs, Expr::Ident(ref s, _) if s == "c"));
                    }
                    _ => panic!("expected outer BitOr"),
                }
            }
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_shift_left() {
        // `a << 4` parses as BinOp(a, Shl, 4)
        let f = parse_str("y := a << 4");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::BinOp(lhs, BinOpKind::Shl, rhs) => {
                    assert!(matches!(**lhs, Expr::Ident(ref s, _) if s == "a"));
                    assert!(matches!(**rhs, Expr::IntLit(4, _)));
                }
                _ => panic!("expected BinOp Shl, got {:?}", b.value),
            },
            _ => panic!("expected cycle binding"),
        }
    }

    #[test]
    fn parse_cursor_without_over_clause() {
        let f = parse_str("cursor q = range(0, 100)");
        match &f.statements[0] {
            Statement::Cursor(c) => {
                assert_eq!(c.name, "q");
                assert!(c.over.is_none(), "no `over` → over is None");
            }
            other => panic!("expected Cursor, got {other:?}"),
        }
    }

    #[test]
    fn parse_cursor_with_over_iter_var() {
        let f = parse_str("cursor q = range(0, 100) over p");
        match &f.statements[0] {
            Statement::Cursor(c) => {
                assert_eq!(c.name, "q");
                match &c.over {
                    Some(Expr::Ident(name, _)) => assert_eq!(name, "p"),
                    other => panic!("expected Some(Ident('p')), got {other:?}"),
                }
            }
            other => panic!("expected Cursor, got {other:?}"),
        }
    }

    #[test]
    fn parse_cursor_with_over_dotted_param_projection() {
        let f = parse_str("cursor q = range(0, 100) over cursor.partitions");
        match &f.statements[0] {
            Statement::Cursor(c) => {
                assert!(c.over.is_some(), "should have over clause");
                // `cursor.partitions` parses as a field access.
                match &c.over {
                    Some(Expr::FieldAccess { .. }) => {} // OK
                    Some(other) => panic!("expected FieldAccess, got {other:?}"),
                    None => panic!("expected Some"),
                }
            }
            other => panic!("expected Cursor, got {other:?}"),
        }
    }

    #[test]
    fn parse_cursor_over_does_not_swallow_following_statement() {
        let f = parse_str("cursor q = range(0, 100) over p\nother := 42");
        assert_eq!(f.statements.len(), 2);
    }

    #[test]
    fn parse_chained_field_access_flattens_intermediate_levels() {
        // Cursor scalar projections (cursor_partitions.md §7.2): `q.cursor.idx` reads the
        // wire `q__cursor__idx` — intermediate dot levels
        // flatten into the FieldAccess source using the same
        // `__` convention one-level access lowers to.
        let f = parse_str("i := q.cursor.idx");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::FieldAccess { source, field, .. } => {
                    assert_eq!(source, "q__cursor");
                    assert_eq!(field, "idx");
                }
                other => panic!("expected FieldAccess, got {other:?}"),
            },
            other => panic!("expected binding, got {other:?}"),
        }
        // Deeper chains keep flattening.
        let f = parse_str("x := a.b.c.d");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::FieldAccess { source, field, .. } => {
                    assert_eq!(source, "a__b__c");
                    assert_eq!(field, "d");
                }
                other => panic!("expected FieldAccess, got {other:?}"),
            },
            other => panic!("expected binding, got {other:?}"),
        }
    }

    #[test]
    fn parse_unary_bitnot() {
        // `!x` parses as UnaryBitNot(x)
        let f = parse_str("y := !x");
        match &f.statements[0] {
            Statement::Binding(b) => match &b.value {
                Expr::UnaryBitNot(inner, _) => {
                    assert!(matches!(**inner, Expr::Ident(ref s, _) if s == "x"));
                }
                _ => panic!("expected UnaryBitNot, got {:?}", b.value),
            },
            _ => panic!("expected cycle binding"),
        }
    }
}

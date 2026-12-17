// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A comprehension's `where` predicate, parsed to a tree.
//!
//! A predicate is a Polydat boolean expression over the tuple's
//! elements, each written `{name}`, or `{rec.n}` for a record member,
//! which reads the wire its levels flatten to, `rec__n`
//! (comprehension_forms.md §10.9.1). It
//! parses with the language's one precedence table,
//! [`crate::parser::binding_power`]: unary `!` and `-` bind tighter
//! than every binary operator, arithmetic binds tighter than
//! comparison, comparison tighter than `&&`, and `&&` tighter than
//! `||`, so `!{done} || {retry}` is `(!{done}) || {retry}`. Membership,
//! `{name} in [v1, v2, …]`, binds as a relational comparison. A string
//! is quoted, as everywhere in the language (`{region} == "us-east"`);
//! a bare word is a name, which a predicate has none of beside its
//! `{name}` elements.
//!
//! The tree holds the structure the runtime evaluates directly and the
//! predicate analyzer factorizes: `||`, `&&`, `!`, the six comparisons,
//! and membership, over element references and literals. Arithmetic
//! (`+ - * / % **`) is an [`PredicateKind::Arith`] node that keeps its
//! operands, and any other expression (a function call, a cast, a
//! bitwise operator) is an [`PredicateKind::Expr`] leaf; the runtime
//! evaluates both as a Polydat expression from their text, and the
//! optimizer reads an `Arith` node's operands to decide whether it can
//! fail. Every node carries the byte range of its text in the
//! predicate, enclosing parentheses included.

use std::collections::BTreeSet;
use std::ops::Range;

use crate::ast::BinOpKind;
use crate::parser::binding_power;

/// One node of a parsed predicate and the byte range of its text.
#[derive(Debug, Clone, PartialEq)]
pub struct Predicate {
    /// What the node is.
    pub kind: PredicateKind,
    /// Its text's byte range in the predicate, enclosing parentheses
    /// included.
    pub span: Range<usize>,
}

/// The kinds of predicate node.
#[derive(Debug, Clone, PartialEq)]
pub enum PredicateKind {
    /// `p || q || …`: true when any operand is.
    Or(Vec<Predicate>),
    /// `p && q && …`: true when every operand is.
    And(Vec<Predicate>),
    /// `!p`: true when the operand is not.
    Not(Box<Predicate>),
    /// `a OP b` for one of the six comparisons.
    Compare(Comparison, Box<Predicate>, Box<Predicate>),
    /// `a in [v1, v2, …]`: true when `a` equals any item.
    In(Box<Predicate>, Vec<Predicate>),
    /// `{name}`: the value the tuple, or the scope it was drawn in,
    /// binds to `name`. A record member's path, `{rec.n}`, is the
    /// element of the wire its levels flatten to, `rec__n`; the node's
    /// text writes the path as written.
    Element(String),
    /// A literal value.
    Literal(PredicateLiteral),
    /// `a OP b` for one of the arithmetic operators `+ - * / % **`,
    /// evaluated as a Polydat expression from its text.
    Arith(BinOpKind, Box<Predicate>, Box<Predicate>),
    /// Any other Polydat expression, evaluated from its text.
    Expr,
}

/// A comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Comparison {
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
}

impl Comparison {
    /// The operator's spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Comparison::Eq => "==",
            Comparison::Ne => "!=",
            Comparison::Lt => "<",
            Comparison::Le => "<=",
            Comparison::Gt => ">",
            Comparison::Ge => ">=",
        }
    }

    /// The comparison with its operands swapped: `a < b` is `b > a`.
    pub fn swapped(self) -> Self {
        match self {
            Comparison::Lt => Comparison::Gt,
            Comparison::Le => Comparison::Ge,
            Comparison::Gt => Comparison::Lt,
            Comparison::Ge => Comparison::Le,
            other => other,
        }
    }
}

/// A literal in a predicate.
#[derive(Debug, Clone, PartialEq)]
pub enum PredicateLiteral {
    /// An integer, negative when written with a leading `-`.
    Int(i128),
    /// A float.
    Float(f64),
    /// A quoted string, `"load"` or `'load'`.
    Str(String),
    /// `true` or `false`.
    Bool(bool),
}

impl Predicate {
    /// This node's text in `source`, the predicate it was parsed from.
    pub fn text<'a>(&self, source: &'a str) -> &'a str {
        &source[self.span.clone()]
    }
}

/// Parse a predicate. An error names what the predicate grammar does
/// not accept; the caller may still evaluate the whole text as a
/// Polydat expression.
pub fn parse_predicate(text: &str) -> Result<Predicate, String> {
    let tokens = tokenize(text)?;
    let mut parser = Parser { tokens, pos: 0 };
    let predicate = parser.expression(0)?;
    match parser.tokens.get(parser.pos) {
        None => Ok(predicate),
        Some(token) => Err(format!(
            "unexpected `{}` in predicate `{text}`",
            &text[token.span.clone()]
        )),
    }
}

/// The names a predicate reads (comprehension_forms.md §5 V3).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PredicateReads {
    /// Every `{name}` element: a name the tuple binds, or one the scope
    /// the predicate is evaluated in supplies; a record member's
    /// `{rec.n}` as the wire it reads, `rec__n`.
    pub elements: BTreeSet<String>,
    /// Every bare word the predicate reads as a name. A predicate reads
    /// a scope only through `{name}`, so no scope supplies one.
    pub bare: BTreeSet<String>,
}

/// The names `text` reads, as the runtime evaluates it: the elements and
/// literals of its tree directly, and each opaque expression as the
/// language's expression it is once its elements are interpolated, so a
/// callee, a cast's type, and `true` and `false` are not names. A
/// predicate that does not parse is read whole as one expression.
pub fn predicate_reads(text: &str) -> PredicateReads {
    let mut reads = PredicateReads::default();
    match parse_predicate(text) {
        Ok(tree) => collect_reads(&tree, text, &mut reads),
        Err(_) => expression_reads(text, &mut reads),
    }
    reads
}

/// The record members `text` reads through an element placeholder
/// (`{rec.n}`, `{deep.inner.a}`), in order, each once: each reads the
/// wire its levels flatten to ([`PredicateKind::Element`]), which a
/// build refuses, naming the record's members, when the scope has none.
/// A placeholder inside a quoted string is no element, and none of them.
pub fn predicate_projections(text: &str) -> Vec<crate::refs::ProjectionRef> {
    let mut out: Vec<crate::refs::ProjectionRef> = Vec::new();
    for token in tokenize(text).unwrap_or_default() {
        if let Tok::Element(body) = token.tok
            && let Some((base, path)) = body.split_once('.')
            && !out.iter().any(|p| p.base == base && p.path == path)
        {
            out.push(crate::refs::ProjectionRef {
                base: base.to_string(),
                path: path.to_string(),
                span: crate::lexer::Span::new(1, 1),
            });
        }
    }
    out
}

fn collect_reads(node: &Predicate, text: &str, reads: &mut PredicateReads) {
    match &node.kind {
        PredicateKind::Or(parts) | PredicateKind::And(parts) => {
            for part in parts {
                collect_reads(part, text, reads);
            }
        }
        PredicateKind::Not(inner) => collect_reads(inner, text, reads),
        PredicateKind::Compare(_, a, b) | PredicateKind::Arith(_, a, b) => {
            collect_reads(a, text, reads);
            collect_reads(b, text, reads);
        }
        PredicateKind::In(needle, items) => {
            collect_reads(needle, text, reads);
            for item in items {
                collect_reads(item, text, reads);
            }
        }
        PredicateKind::Element(name) => {
            reads.elements.insert(name.clone());
        }
        PredicateKind::Literal(_) => {}
        PredicateKind::Expr => expression_reads(node.text(text), reads),
    }
}

/// An opaque expression's reads. The runtime binds every element
/// placeholder of its text (`{name}`, `{rec.n}`), and interpolates every
/// other `{name}`, inside a quoted string too, before it evaluates the
/// rest as an expression; each of those is an element, a member's path
/// the wire it flattens to ([`PredicateKind::Element`]), and each name
/// the rest references is a bare word.
fn expression_reads(text: &str, reads: &mut PredicateReads) {
    let mut plain = String::with_capacity(text.len());
    let mut at = 0;
    if let Ok(tokens) = tokenize(text) {
        for token in tokens {
            if let Tok::Element(body) = token.tok {
                plain.push_str(&text[at..token.span.start]);
                plain.push('0');
                at = token.span.end;
                reads.elements.insert(element_name(&body));
            }
        }
    }
    plain.push_str(&text[at..]);
    let mut interpolated = BTreeSet::new();
    crate::refs::collect_string_interpolation_refs(&plain, &mut interpolated);
    reads.bare.extend(
        crate::refs::referenced_names(&plain)
            .into_iter()
            .filter(|name| !interpolated.contains(name)),
    );
    reads.elements.extend(interpolated);
}

#[derive(Debug, Clone)]
enum Tok {
    Element(String),
    Ident(String),
    Int(i128),
    Float(f64),
    Str(String),
    Op(BinOpKind),
    Bang,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Other,
}

#[derive(Debug, Clone)]
struct Token {
    tok: Tok,
    span: Range<usize>,
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Whether the body of a placeholder is an element's name: an
/// identifier, or a record member's path of identifiers (`rec.n`,
/// `deep.inner.a`).
fn is_element_path(body: &str) -> bool {
    body.split('.').all(|level| {
        let mut chars = level.chars();
        chars.next().is_some_and(is_ident_start) && chars.all(is_ident_char)
    })
}

/// The name an element written `{body}` reads: the body itself, or for a
/// record member's path the wire its levels flatten to (`rec.n` reads
/// `rec__n`), as the bare path does in an expression and a placeholder of
/// it does in a source.
fn element_name(body: &str) -> String {
    if body.contains('.') {
        body.replace('.', "__")
    } else {
        body.to_string()
    }
}

fn tokenize(text: &str) -> Result<Vec<Token>, String> {
    const OPERATORS: [(&str, Option<BinOpKind>); 22] = [
        ("||", Some(BinOpKind::Or)),
        ("&&", Some(BinOpKind::And)),
        ("==", Some(BinOpKind::Eq)),
        ("!=", Some(BinOpKind::Ne)),
        ("<=", Some(BinOpKind::Le)),
        (">=", Some(BinOpKind::Ge)),
        ("<<", Some(BinOpKind::Shl)),
        (">>", Some(BinOpKind::Shr)),
        ("**", Some(BinOpKind::Pow)),
        ("|", Some(BinOpKind::BitOr)),
        ("&", Some(BinOpKind::BitAnd)),
        ("^", Some(BinOpKind::BitXor)),
        ("<", Some(BinOpKind::Lt)),
        (">", Some(BinOpKind::Gt)),
        ("+", Some(BinOpKind::Add)),
        ("-", Some(BinOpKind::Sub)),
        ("*", Some(BinOpKind::Mul)),
        ("/", Some(BinOpKind::Div)),
        ("%", Some(BinOpKind::Mod)),
        ("!", None),
        ("(", None),
        (")", None),
    ];
    let mut tokens = Vec::new();
    let mut i = 0;
    'scan: while i < text.len() {
        let c = text[i..].chars().next().expect("in bounds");
        let start = i;
        if c.is_whitespace() {
            i += c.len_utf8();
            continue;
        }
        if c == '{' {
            let rest = &text[i + 1..];
            let name_len = rest
                .find(|ch: char| !is_ident_char(ch) && ch != '.')
                .unwrap_or(rest.len());
            let body = &rest[..name_len];
            if is_element_path(body) && rest[name_len..].starts_with('}') {
                tokens.push(Token {
                    tok: Tok::Element(body.to_string()),
                    span: start..i + name_len + 2,
                });
                i += name_len + 2;
                continue;
            }
        }
        if c == '"' || c == '\'' {
            // The string ends where the comprehension text's one rule
            // ends it (crate::comprehension::scan): at the next
            // unescaped quote of its kind. Its value reads the
            // expression grammar's escapes.
            let rest = &text[i..];
            let Some(end) = super::scan::string_literal_len(rest) else {
                return Err(format!("unterminated string in predicate `{text}`"));
            };
            let value = super::scan::unescape(&rest[1..end - 1], c);
            tokens.push(Token {
                tok: Tok::Str(value),
                span: start..i + end,
            });
            i += end;
            continue;
        }
        if c.is_ascii_digit() {
            // A number is read by the expression lexer's rules
            // (polydat_grammar.md §2.3), so a predicate reads `0x10`,
            // `1K` and `5m` as the numbers an expression reads.
            let (tok, len) = number_token(&text[i..])?;
            tokens.push(Token {
                tok,
                span: i..i + len,
            });
            i += len;
            continue;
        }
        if is_ident_start(c) {
            let rest = &text[i..];
            let len = rest
                .find(|ch: char| !is_ident_char(ch))
                .unwrap_or(rest.len());
            tokens.push(Token {
                tok: Tok::Ident(rest[..len].to_string()),
                span: i..i + len,
            });
            i += len;
            continue;
        }
        for (spelling, op) in OPERATORS {
            if text[i..].starts_with(spelling) {
                let tok = match (spelling, op) {
                    (_, Some(op)) => Tok::Op(op),
                    ("!", None) => Tok::Bang,
                    ("(", None) => Tok::LParen,
                    _ => Tok::RParen,
                };
                tokens.push(Token {
                    tok,
                    span: i..i + spelling.len(),
                });
                i += spelling.len();
                continue 'scan;
            }
        }
        let tok = match c {
            '[' => Tok::LBracket,
            ']' => Tok::RBracket,
            ',' => Tok::Comma,
            _ => Tok::Other,
        };
        tokens.push(Token {
            tok,
            span: i..i + c.len_utf8(),
        });
        i += c.len_utf8();
    }
    Ok(tokens)
}

/// The number literal at the start of `text`, which starts with a
/// digit, as the expression lexer reads it, and its length in bytes: an
/// integer (`12`, `0x1F`, `1K`, `2Mi`) or a float (`1.5`, `1e-3`, `5m`).
/// The candidate is the run of characters a number can hold; the lexer
/// says where in it the number ends, so `1abc` is the number `1` before
/// the word `abc`, as an expression reads it.
fn number_token(text: &str) -> Result<(Tok, usize), String> {
    let bytes = text.as_bytes();
    let hex = text.starts_with("0x") || text.starts_with("0X");
    let mut j = 0;
    while j < bytes.len() {
        let b = bytes[j];
        let digit_after = j + 1 < bytes.len() && bytes[j + 1].is_ascii_digit();
        let exponent_sign = !hex
            && matches!(b, b'+' | b'-')
            && j > 0
            && matches!(bytes[j - 1], b'e' | b'E')
            && digit_after;
        if b.is_ascii_alphanumeric() || b == b'_' || (b == b'.' && digit_after) || exponent_sign {
            j += 1;
        } else {
            break;
        }
    }
    let candidate = &text[..j];
    let tokens =
        crate::lexer::lex(candidate).map_err(|e| format!("bad number `{candidate}`: {e}"))?;
    let tok = match tokens.first().map(|t| &t.kind) {
        Some(crate::lexer::TokenKind::IntLit(n)) => Tok::Int(i128::from(*n)),
        Some(crate::lexer::TokenKind::FloatLit(f)) => Tok::Float(*f),
        _ => return Err(format!("bad number `{candidate}`")),
    };
    // The candidate is ASCII, so a column is a byte offset plus one.
    let len = match tokens.get(1) {
        Some(next) if next.kind != crate::lexer::TokenKind::Eof => next.span.col - 1,
        _ => candidate.len(),
    };
    Ok((tok, len))
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

/// An infix operator of the predicate grammar.
#[derive(Clone, Copy)]
enum Infix {
    Binary(BinOpKind),
    In,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos).map(|t| &t.tok)
    }

    fn peek_at(&self, offset: usize) -> Option<&Tok> {
        self.tokens.get(self.pos + offset).map(|t| &t.tok)
    }

    fn next(&mut self) -> Result<Token, String> {
        let token = self
            .tokens
            .get(self.pos)
            .cloned()
            .ok_or_else(|| "the predicate ends early".to_string())?;
        self.pos += 1;
        Ok(token)
    }

    /// A Pratt parse at `min_bp`, with the binding powers of
    /// [`binding_power`].
    fn expression(&mut self, min_bp: u8) -> Result<Predicate, String> {
        let mut lhs = self.prefixed()?;
        lhs = self.postfix_as(lhs)?;
        loop {
            let infix = match self.peek() {
                Some(Tok::Op(op)) => Infix::Binary(*op),
                Some(Tok::Ident(word)) if word == "in" => Infix::In,
                _ => break,
            };
            let (l_bp, r_bp) = match infix {
                Infix::Binary(op) => binding_power(op),
                Infix::In => binding_power(BinOpKind::Lt),
            };
            if l_bp < min_bp {
                break;
            }
            self.pos += 1;
            lhs = match infix {
                Infix::In => {
                    let (items, end) = self.list()?;
                    Predicate {
                        span: lhs.span.start..end,
                        kind: PredicateKind::In(Box::new(lhs), items),
                    }
                }
                Infix::Binary(op) => {
                    let rhs = self.expression(r_bp)?;
                    combine(op, lhs, rhs)
                }
            };
        }
        Ok(lhs)
    }

    /// An atom behind any number of unary operators.
    fn prefixed(&mut self) -> Result<Predicate, String> {
        match self.peek() {
            Some(Tok::Bang) => {
                let start = self.next()?.span.start;
                let operand = self.prefixed()?;
                Ok(Predicate {
                    span: start..operand.span.end,
                    kind: PredicateKind::Not(Box::new(operand)),
                })
            }
            Some(Tok::Op(BinOpKind::Sub)) => {
                let start = self.next()?.span.start;
                let operand = self.prefixed()?;
                let span = start..operand.span.end;
                let kind = match operand.kind {
                    PredicateKind::Literal(PredicateLiteral::Int(n)) => {
                        PredicateKind::Literal(PredicateLiteral::Int(-n))
                    }
                    PredicateKind::Literal(PredicateLiteral::Float(f)) => {
                        PredicateKind::Literal(PredicateLiteral::Float(-f))
                    }
                    _ => PredicateKind::Expr,
                };
                Ok(Predicate { kind, span })
            }
            _ => self.atom(),
        }
    }

    /// `<expr> as <type>` casts, each an expression leaf.
    fn postfix_as(&mut self, mut operand: Predicate) -> Result<Predicate, String> {
        while matches!(self.peek(), Some(Tok::Ident(w)) if w == "as")
            && matches!(self.peek_at(1), Some(Tok::Ident(_)))
        {
            self.pos += 1;
            let end = self.next()?.span.end;
            operand = Predicate {
                span: operand.span.start..end,
                kind: PredicateKind::Expr,
            };
        }
        Ok(operand)
    }

    fn atom(&mut self) -> Result<Predicate, String> {
        let token = self.next()?;
        let span = token.span.clone();
        let kind = match token.tok {
            Tok::LParen => {
                let inner = self.expression(0)?;
                let close = self.next()?;
                if !matches!(close.tok, Tok::RParen) {
                    return Err("expected `)` in predicate".to_string());
                }
                return Ok(Predicate {
                    kind: inner.kind,
                    span: span.start..close.span.end,
                });
            }
            Tok::Element(body) => PredicateKind::Element(element_name(&body)),
            Tok::Int(n) => PredicateKind::Literal(PredicateLiteral::Int(n)),
            Tok::Float(f) => PredicateKind::Literal(PredicateLiteral::Float(f)),
            Tok::Str(s) => PredicateKind::Literal(PredicateLiteral::Str(s)),
            Tok::Ident(word) if matches!(self.peek(), Some(Tok::LParen)) => {
                // A call: its arguments are the callee's, evaluated
                // with the call.
                let _ = word;
                let end = self.skip_group()?;
                return Ok(Predicate {
                    kind: PredicateKind::Expr,
                    span: span.start..end,
                });
            }
            Tok::Ident(word) => match word.as_str() {
                "true" => PredicateKind::Literal(PredicateLiteral::Bool(true)),
                "false" => PredicateKind::Literal(PredicateLiteral::Bool(false)),
                // A bare word is a name, evaluated as the language
                // evaluates one; it is never a string.
                _ => PredicateKind::Expr,
            },
            _ => return Err("expected a value in predicate".to_string()),
        };
        Ok(Predicate { kind, span })
    }

    /// Skip a parenthesized group, returning the end of its `)`.
    fn skip_group(&mut self) -> Result<usize, String> {
        let mut depth = 0usize;
        loop {
            let token = self.next()?;
            match token.tok {
                Tok::LParen => depth += 1,
                Tok::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(token.span.end);
                    }
                }
                _ => {}
            }
        }
    }

    /// `[item, item, …]` after `in`, and the end of its `]`.
    fn list(&mut self) -> Result<(Vec<Predicate>, usize), String> {
        if !matches!(self.next()?.tok, Tok::LBracket) {
            return Err("expected `[` after `in`".to_string());
        }
        let mut items = Vec::new();
        if matches!(self.peek(), Some(Tok::RBracket)) {
            return Ok((items, self.next()?.span.end));
        }
        loop {
            items.push(self.expression(0)?);
            let token = self.next()?;
            match token.tok {
                Tok::Comma => {}
                Tok::RBracket => return Ok((items, token.span.end)),
                _ => return Err("expected `,` or `]` in an `in` list".to_string()),
            }
        }
    }
}

/// `lhs op rhs` as a node: `||` and `&&` gather their chains,
/// comparisons compare, arithmetic keeps its operands, and any other
/// operator is an expression leaf.
fn combine(op: BinOpKind, lhs: Predicate, rhs: Predicate) -> Predicate {
    let span = lhs.span.start..rhs.span.end;
    let comparison = match op {
        BinOpKind::Eq => Comparison::Eq,
        BinOpKind::Ne => Comparison::Ne,
        BinOpKind::Lt => Comparison::Lt,
        BinOpKind::Le => Comparison::Le,
        BinOpKind::Gt => Comparison::Gt,
        BinOpKind::Ge => Comparison::Ge,
        BinOpKind::Or => {
            let parts = gather(lhs, rhs, |k| match k {
                PredicateKind::Or(parts) => Some(parts),
                _ => None,
            });
            return Predicate {
                kind: PredicateKind::Or(parts),
                span,
            };
        }
        BinOpKind::And => {
            let parts = gather(lhs, rhs, |k| match k {
                PredicateKind::And(parts) => Some(parts),
                _ => None,
            });
            return Predicate {
                kind: PredicateKind::And(parts),
                span,
            };
        }
        BinOpKind::Add
        | BinOpKind::Sub
        | BinOpKind::Mul
        | BinOpKind::Div
        | BinOpKind::Mod
        | BinOpKind::Pow => {
            return Predicate {
                kind: PredicateKind::Arith(op, Box::new(lhs), Box::new(rhs)),
                span,
            };
        }
        _ => {
            return Predicate {
                kind: PredicateKind::Expr,
                span,
            };
        }
    };
    Predicate {
        kind: PredicateKind::Compare(comparison, Box::new(lhs), Box::new(rhs)),
        span,
    }
}

/// The operands of a chain: `lhs`'s own operands when it is the same
/// chain written without parentheses, then `rhs`.
fn gather(
    lhs: Predicate,
    rhs: Predicate,
    parts_of: impl Fn(PredicateKind) -> Option<Vec<Predicate>>,
) -> Vec<Predicate> {
    let span = lhs.span.clone();
    let mut parts = match parts_of(lhs.kind.clone()) {
        Some(parts) if parts.first().map(|p| p.span.start) == Some(span.start) => parts,
        _ => vec![lhs],
    };
    parts.push(rhs);
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The predicate with its structure written out: every node that is
    /// not a leaf parenthesized.
    fn shape(text: &str) -> String {
        fn walk(p: &Predicate, text: &str) -> String {
            match &p.kind {
                PredicateKind::Or(parts) => format!(
                    "({})",
                    parts
                        .iter()
                        .map(|q| walk(q, text))
                        .collect::<Vec<_>>()
                        .join(" || ")
                ),
                PredicateKind::And(parts) => format!(
                    "({})",
                    parts
                        .iter()
                        .map(|q| walk(q, text))
                        .collect::<Vec<_>>()
                        .join(" && ")
                ),
                PredicateKind::Not(inner) => format!("(!{})", walk(inner, text)),
                PredicateKind::Compare(c, a, b) => {
                    format!("({} {} {})", walk(a, text), c.as_str(), walk(b, text))
                }
                PredicateKind::In(a, items) => format!(
                    "({} in [{}])",
                    walk(a, text),
                    items
                        .iter()
                        .map(|q| walk(q, text))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                PredicateKind::Element(name) => format!("{{{name}}}"),
                PredicateKind::Literal(PredicateLiteral::Int(n)) => n.to_string(),
                PredicateKind::Literal(PredicateLiteral::Float(f)) => f.to_string(),
                PredicateKind::Literal(PredicateLiteral::Str(s)) => format!("'{s}'"),
                PredicateKind::Literal(PredicateLiteral::Bool(b)) => b.to_string(),
                PredicateKind::Arith(..) | PredicateKind::Expr => format!("<{}>", p.text(text)),
            }
        }
        walk(&parse_predicate(text).unwrap(), text)
    }

    /// A record member's placeholder is the element of the wire its
    /// levels flatten to, as an operand and inside an expression, and
    /// is read as that wire; one inside a string is no element; a
    /// placeholder whose levels are no identifiers is no element.
    #[test]
    fn a_members_placeholder_is_the_element_of_its_wire() {
        assert_eq!(shape("{x} > {b.lo}"), "({x} > {b__lo})");
        assert_eq!(shape("{x} > {deep.inner.a}"), "({x} > {deep__inner__a})");
        let elements = |text: &str| {
            let reads = predicate_reads(text);
            assert!(reads.bare.is_empty(), "{text}: {:?}", reads.bare);
            reads.elements.into_iter().collect::<Vec<_>>()
        };
        assert_eq!(elements("{x} > {b.lo}"), ["b__lo", "x"]);
        assert_eq!(elements("to_f64({x}) > to_f64({b.lo})"), ["b__lo", "x"]);
        assert_eq!(elements("{x} * {b.hi} > 1.0"), ["b__hi", "x"]);
        assert_eq!(elements("{x} in [{b.lo}, 2]"), ["b__lo", "x"]);
        assert_eq!(predicate_reads("{x}.{y} > 1").elements.len(), 2);
        assert!(parse_predicate("{x} > {b.}").is_err());
        let projections = |text: &str| {
            predicate_projections(text)
                .iter()
                .map(|p| p.dotted())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            projections("{b.lo} < {x} && f({deep.inner.a}, {b.lo})"),
            ["b.lo", "deep.inner.a"]
        );
        assert!(projections("{x} == \"{b.lo}\"").is_empty());
    }

    /// Unary `!` binds tighter than `&&`, which binds tighter than
    /// `||`.
    #[test]
    fn not_binds_tighter_than_and_and_or() {
        assert_eq!(shape("!{done} || {retry}"), "((!{done}) || {retry})");
        assert_eq!(shape("!{a} && {b}"), "((!{a}) && {b})");
        assert_eq!(shape("{a} || !{b}"), "({a} || (!{b}))");
        assert_eq!(shape("!({a} || {b})"), "(!({a} || {b}))");
        assert_eq!(shape("!!{a}"), "(!(!{a}))");
    }

    /// Every pair of adjacent precedence levels, in both orders.
    #[test]
    fn every_operator_pair_binds_by_the_one_table() {
        let cases = [
            ("{a} || {b} && {c}", "({a} || ({b} && {c}))"),
            ("{a} && {b} || {c}", "(({a} && {b}) || {c})"),
            ("{a} && {b} && {c}", "({a} && {b} && {c})"),
            ("{a} || {b} || {c}", "({a} || {b} || {c})"),
            ("({a} || {b}) && {c}", "(({a} || {b}) && {c})"),
            ("{a} == 1 && {b} != 2", "(({a} == 1) && ({b} != 2))"),
            ("{a} < 1 || {b} >= 2", "(({a} < 1) || ({b} >= 2))"),
            ("{a} < {b} == {c}", "(({a} < {b}) == {c})"),
            ("{a} == {b} < {c}", "({a} == ({b} < {c}))"),
            ("{a} <= 1 && {a} > -1", "(({a} <= 1) && ({a} > -1))"),
            ("!{a} == {b}", "((!{a}) == {b})"),
            ("!{a} < 3", "((!{a}) < 3)"),
            ("{a} + 1 > {b} * 2", "(<{a} + 1> > <{b} * 2>)"),
            ("{a} + {b} * 2 == 7", "(<{a} + {b} * 2> == 7)"),
            (
                "{a} % 2 == 0 || {b} ** 2 > 3",
                "((<{a} % 2> == 0) || (<{b} ** 2> > 3))",
            ),
            ("{a} & 1 == 1", "(<{a} & 1> == 1)"),
            ("{a} | 1 < 3", "(<{a} | 1> < 3)"),
            ("{a} << 1 >= 4 && true", "((<{a} << 1> >= 4) && true)"),
            (
                "{a} in [1, 2] && {b} == x",
                "(({a} in [1, 2]) && ({b} == <x>))",
            ),
            ("{a} in [1] || !{b}", "(({a} in [1]) || (!{b}))"),
            ("u64_add({a}, {b}) > 7", "(<u64_add({a}, {b})> > 7)"),
            ("!is_even({a}) && {b}", "((!<is_even({a})>) && {b})"),
            ("{a} as f64 > 1.5", "(<{a} as f64> > 1.5)"),
            ("-{a} < 0", "(<-{a}> < 0)"),
            ("\"s0\" != 2", "('s0' != 2)"),
            ("{b} == 'us-east'", "({b} == 'us-east')"),
            // A bare word is a name, never a string.
            ("{b} == us-east", "({b} == <us-east>)"),
            ("{b} in [s0, \"s1\"]", "({b} in [<s0>, 's1'])"),
        ];
        for (text, expected) in cases {
            assert_eq!(shape(text), expected, "{text}");
        }
    }

    /// A node's span is its own text, parentheses included, so the
    /// analyzer can hand an operand on as written.
    #[test]
    fn spans_cover_each_operand_as_written() {
        let text = "({a} > 1 || {b} < 2) && !{c}";
        let p = parse_predicate(text).unwrap();
        let PredicateKind::And(parts) = &p.kind else {
            panic!("{p:?}")
        };
        assert_eq!(parts[0].text(text), "({a} > 1 || {b} < 2)");
        assert_eq!(parts[1].text(text), "!{c}");
        assert_eq!(p.text(text), text);
    }

    /// Arithmetic keeps its operator and operands, grouped by the one
    /// table; a bitwise operator, a call, and a cast stay opaque.
    #[test]
    fn arithmetic_keeps_its_operands() {
        let text = "{a} + {b} * 2 > 3";
        let p = parse_predicate(text).unwrap();
        let PredicateKind::Compare(Comparison::Gt, lhs, _) = &p.kind else {
            panic!("{p:?}")
        };
        let PredicateKind::Arith(BinOpKind::Add, a, product) = &lhs.kind else {
            panic!("{lhs:?}")
        };
        assert_eq!(a.kind, PredicateKind::Element("a".into()));
        assert!(matches!(
            &product.kind,
            PredicateKind::Arith(BinOpKind::Mul, b, two)
                if b.kind == PredicateKind::Element("b".into())
                    && two.kind == PredicateKind::Literal(PredicateLiteral::Int(2))
        ));
        for opaque in ["{a} & 1", "u64_add({a}, 1)", "{a} as f64"] {
            assert_eq!(parse_predicate(opaque).unwrap().kind, PredicateKind::Expr);
        }
    }

    #[test]
    fn what_the_grammar_does_not_accept_is_an_error() {
        for text in ["", "{a} >", "({a} > 1", "{a} in 3", "{a} . b", "\"open"] {
            assert!(parse_predicate(text).is_err(), "{text}");
        }
    }
}

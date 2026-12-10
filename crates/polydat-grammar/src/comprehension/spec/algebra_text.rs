// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The comprehension text as the algebra reads it (comprehension_forms.md
//! §8.1, §8.2): a flat clause list goes through the clause parser and
//! `clauses_to_algebra`; a bracketed union,
//! `[ for <member>, for <member>, … ]`, lowers each member by the same
//! rule, so any position that takes a comprehension takes every form.
//! The trailing `where` and `order` modifiers of either apply to the
//! whole, in the order they are written, each wrapping what precedes
//! it; a `where` directly after a `where` joins it (§7.2 F1).

use crate::comprehension::ast::Comprehension;
use crate::comprehension::parse::{parse_comprehension_text, parse_order_spec};

use super::from_clauses::{clauses_to_algebra, convert_order, order_over};

/// Parse comprehension text to the algebra. A text beginning with `[`
/// is a union of the `for`-introduced members inside the brackets,
/// each parsed by this function; anything else is a clause list with
/// its modifiers.
pub fn parse_comprehension_algebra(text: &str) -> Result<Comprehension, String> {
    let trimmed = text.trim();
    // A quote that never closes hides every keyword and bracket after
    // it from the scans below, and a predicate holding one reads
    // differently once it is joined to another or printed in
    // parentheses. Refuse it here, where the text is still whole.
    if let Some(quote) = unclosed_quote(trimmed) {
        return Err(format!(
            "a string opened with `{quote}` is never closed in `{trimmed}`"
        ));
    }
    let Some(inside_and_tail) = trimmed.strip_prefix('[') else {
        let (head, modifiers) = split_modifiers(trimmed);
        let clauses = parse_comprehension_text(&head)?;
        let body = clauses_to_algebra(&clauses).map_err(|e| e.to_string())?;
        return apply_modifiers(body, modifiers);
    };
    let close = matching_close(inside_and_tail)
        .ok_or_else(|| "union: missing the `]` that closes `[`".to_string())?;
    let inside = &inside_and_tail[..close];
    let tail = &inside_and_tail[close + 1..];

    let members = split_members(inside)?;
    if members.is_empty() {
        return Err("union: no members between `[` and `]`; each is introduced by `for`".into());
    }
    let members = members
        .iter()
        .map(|m| parse_comprehension_algebra(m))
        .collect::<Result<Vec<_>, _>>()?;
    let comp = Comprehension::union(members);

    // The union's own modifiers, after `]`.
    let (rest, modifiers) = split_modifiers(tail);
    if !rest.trim().is_empty() {
        return Err(format!(
            "union: unexpected text after `]`: `{}`",
            rest.trim()
        ));
    }
    apply_modifiers(comp, modifiers)
}

/// The quote character of a string literal that `text` opens and does
/// not close, by the rule the scans of this module read quotes with: a
/// string runs from a `"` or a `'` to the next one of the same kind.
fn unclosed_quote(text: &str) -> Option<char> {
    let mut quote: Option<char> = None;
    for c in text.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None => {}
        }
    }
    quote
}

/// A trailing modifier of a comprehension, with its text.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Modifier {
    /// `where <predicate>`.
    Where(String),
    /// `order <strategy>`.
    Order(String),
}

/// Split `text` into the comprehension before its first trailing
/// modifier and the modifiers after it, in source order. A modifier
/// begins at a ` where ` or ` order ` keyword that stands outside
/// every bracket and every quoted string, and runs to the next one.
fn split_modifiers(text: &str) -> (String, Vec<Modifier>) {
    /// What turns a modifier's text into the modifier.
    type Make = fn(String) -> Modifier;
    const KEYWORDS: [(&str, Make); 2] =
        [(" where ", Modifier::Where), (" order ", Modifier::Order)];
    // Each keyword found: where it starts, where its text starts, and
    // which modifier it opens.
    let mut found: Vec<(usize, usize, Make)> = Vec::new();
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut skip_to = 0usize;
    for (i, c) in text.char_indices() {
        if i < skip_to {
            continue;
        }
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                }
            }
            None => match c {
                '"' | '\'' => quote = Some(c),
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth = depth.saturating_sub(1),
                ' ' if depth == 0 => {
                    for (keyword, make) in KEYWORDS {
                        if text[i..].starts_with(keyword) {
                            found.push((i, i + keyword.len(), make));
                            // The keyword's last space may open the
                            // next keyword only if text follows it.
                            skip_to = i + keyword.len() - 1;
                            break;
                        }
                    }
                }
                _ => {}
            },
        }
    }
    let head_end = found.first().map_or(text.len(), |(start, _, _)| *start);
    let modifiers = found
        .iter()
        .enumerate()
        .map(|(n, (_, body_start, make))| {
            // The next keyword may open on this keyword's last space
            // (`where where`), before this one's text starts: the text
            // between them is then empty.
            let body_end = found
                .get(n + 1)
                .map_or(text.len(), |(start, _, _)| *start)
                .max(*body_start);
            make(text[*body_start..body_end].trim().to_string())
        })
        .collect();
    (text[..head_end].to_string(), modifiers)
}

/// Wrap `comp` in its modifiers, in the order they were written. A
/// `where` directly on a filter joins its predicate to the filter's
/// (§7.2 F1: `filter(filter(c, p), q)` is `filter(c, p && q)`).
fn apply_modifiers(
    mut comp: Comprehension,
    modifiers: Vec<Modifier>,
) -> Result<Comprehension, String> {
    for modifier in modifiers {
        comp = match modifier {
            Modifier::Where(predicate) => {
                if predicate.is_empty() {
                    return Err("`where` with no predicate after it".into());
                }
                match comp {
                    Comprehension::Filter {
                        child,
                        predicate: first,
                    } => Comprehension::filter(*child, format!("({first}) && ({predicate})")),
                    other => Comprehension::filter(other, predicate),
                }
            }
            Modifier::Order(spec) => {
                let order = parse_order_spec(&spec)?;
                let (strategy, truncation, seed) =
                    convert_order(&order).map_err(|e| e.to_string())?;
                order_over(comp, strategy, truncation, seed).map_err(|e| e.to_string())?
            }
        };
    }
    Ok(comp)
}

/// The byte index of the `]` that closes the `[` just before `s`,
/// skipping nested brackets and quoted text.
fn matching_close(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    for (i, c) in s.char_indices() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                }
            }
            None => match c {
                '"' | '\'' => quote = Some(c),
                '(' | '[' | '{' => depth += 1,
                ')' | '}' => depth = depth.saturating_sub(1),
                ']' => {
                    if depth == 0 {
                        return Some(i);
                    }
                    depth -= 1;
                }
                _ => {}
            },
        }
    }
    None
}

/// Split the inside of a union's brackets into its members: each is
/// introduced by the keyword `for` at bracket depth zero, and a comma
/// may end it.
fn split_members(inside: &str) -> Result<Vec<String>, String> {
    let mut starts: Vec<usize> = Vec::new();
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let bytes = inside.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                }
            }
            None => match c {
                '"' | '\'' => quote = Some(c),
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth = depth.saturating_sub(1),
                'f' if depth == 0 && inside[i..].starts_with("for") => {
                    let before_ok =
                        i == 0 || matches!(bytes[i - 1] as char, ' ' | '\t' | '\n' | '\r' | ',');
                    let after_ok = inside[i + 3..]
                        .chars()
                        .next()
                        .is_none_or(|n| n.is_whitespace() || n == '[');
                    if before_ok && after_ok {
                        starts.push(i);
                        i += 3;
                        continue;
                    }
                }
                _ => {}
            },
        }
        i += 1;
    }
    let Some(&first) = starts.first() else {
        if inside.trim().is_empty() {
            return Ok(Vec::new());
        }
        return Err(format!(
            "union: members are introduced by `for`; found `{}`",
            inside.trim()
        ));
    };
    if !inside[..first].trim().is_empty() {
        return Err(format!(
            "union: members are introduced by `for`; found `{}` before the first",
            inside[..first].trim()
        ));
    }
    let mut members = Vec::with_capacity(starts.len());
    for (n, &start) in starts.iter().enumerate() {
        let end = starts.get(n + 1).copied().unwrap_or(inside.len());
        let member = inside[start + 3..end].trim().trim_end_matches(',').trim();
        if member.is_empty() {
            return Err("union: a `for` with no comprehension after it".into());
        }
        members.push(member.to_string());
    }
    Ok(members)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_text_is_a_clause_list() {
        let c = parse_comprehension_algebra("k in 1..3, limit in 10,20").unwrap();
        assert!(matches!(c, Comprehension::Cartesian { .. }));
    }

    /// A measure's bare name under a sampling order is refused with
    /// the error that says to write the call, wherever the clause
    /// stands under the order; a wire of that name read in `lex` order
    /// is not a measure and parses.
    #[test]
    fn a_bare_measure_name_under_a_sampling_order_is_refused_by_name() {
        let e = parse_comprehension_algebra("u in uniform01 order halton/3").unwrap_err();
        assert!(
            e.contains("`uniform01` is the name of a measure") && e.contains("write `uniform01()`"),
            "{e}"
        );
        let e = parse_comprehension_algebra("k in 1..3, u in normal where {k} > 1 order sobol/4")
            .unwrap_err();
        assert!(
            e.contains("clause \"u\"")
                && e.contains(
                    "write `normal()` for the standard measure or `normal(mean, stddev)`"
                ),
            "{e}"
        );
        let e =
            parse_comprehension_algebra("[ for u in gamma, for u in 0.0..1.0 ] order shuffle/2")
                .unwrap_err();
        assert!(e.contains("`gamma` is the name of a measure"), "{e}");

        assert!(parse_comprehension_algebra("u in uniform01() order halton/3").is_ok());
        assert!(parse_comprehension_algebra("u in beta").is_ok());
        assert!(parse_comprehension_algebra("u in beta order lex/2").is_ok());
    }

    /// A modifier keyword directly after another has no text of its
    /// own: a doubled `where` is the error that says so, and a doubled
    /// `order` an empty order spec.
    #[test]
    fn a_doubled_modifier_keyword_is_an_error_and_not_a_panic() {
        let e = parse_comprehension_algebra("k in 0..4 where where {k} == 1").unwrap_err();
        assert!(e.contains("`where` with no predicate after it"), "{e}");
        let e = parse_comprehension_algebra("k in 0..4 order order lex").unwrap_err();
        assert!(e.contains("order spec is empty"), "{e}");
        let e = parse_comprehension_algebra("k in 0..4 where order lex").unwrap_err();
        assert!(e.contains("`where` with no predicate after it"), "{e}");
    }

    /// A string that never closes is refused, whichever part of the
    /// text holds it: joined to another predicate or printed in
    /// parentheses, it would swallow what follows.
    #[test]
    fn an_unclosed_string_is_refused() {
        for text in [
            "k in a,b where {k} < \"load",
            "k in a,b where {k} != \"a\" where {k} < \"load",
            "k in partitions('*/4, 100)",
            "[ for k in a,b where {k} == \"a, for k in c,d ]",
        ] {
            let e = parse_comprehension_algebra(text).unwrap_err();
            assert!(e.contains("is never closed"), "{text}: {e}");
        }
        assert!(parse_comprehension_algebra("k in a,b where {k} == \"it's\"").is_ok());
    }

    #[test]
    fn a_bracketed_text_is_a_union_of_its_members() {
        let c = parse_comprehension_algebra(
            "[ for k in 1..3 where {k} > 1, for k in 10..12 order lex/1, ]",
        )
        .unwrap();
        let Comprehension::Union { children } = c else {
            panic!("expected a union, got {c:?}");
        };
        assert_eq!(children.len(), 2);
        assert!(matches!(children[0], Comprehension::Filter { .. }));
        assert!(matches!(children[1], Comprehension::Order { .. }));
    }

    #[test]
    fn a_union_takes_its_own_modifiers_after_the_bracket() {
        let c = parse_comprehension_algebra(
            "[ for k in 1..3, for k in 10..12 ] where {k} > 2 order halton/2",
        )
        .unwrap();
        let Comprehension::Order { child, .. } = c else {
            panic!("expected an order, got {c:?}");
        };
        let Comprehension::Filter { child, .. } = *child else {
            panic!("expected a filter under the order");
        };
        assert!(matches!(*child, Comprehension::Union { .. }));
    }

    /// The trailing modifiers apply in the order they are written,
    /// each to everything before it; a `where` directly after a `where`
    /// joins it. The text of each tree parses back to the tree.
    #[test]
    fn modifiers_chain_in_source_order() {
        let c = parse_comprehension_algebra("k in 1..9 where {k} > 2 where {k} < 5").unwrap();
        let Comprehension::Filter { child, predicate } = &c else {
            panic!("expected one filter, got {c:?}");
        };
        assert_eq!(predicate, "({k} > 2) && ({k} < 5)");
        assert!(matches!(**child, Comprehension::Clause { .. }));
        assert_eq!(
            parse_comprehension_algebra(&c.to_text().unwrap()).unwrap(),
            c
        );

        for text in [
            "k in 1..9 order shuffle order lex/2",
            "k in 1..9 order halton/5 where {k} > 2",
            "k in 1..9 where {k} > 2 order halton/5 where {k} < 8 order lex/1",
            "[ for k in 1..3, for k in 10..12 ] order halton/4 where {k} > 2",
        ] {
            let c = parse_comprehension_algebra(text).unwrap();
            assert_eq!(c.to_text().as_deref(), Some(text));
        }
        let c = parse_comprehension_algebra("k in 1..9 order halton/5 where {k} > 2").unwrap();
        let Comprehension::Filter { child, .. } = c else {
            panic!("the where is outermost");
        };
        assert!(matches!(*child, Comprehension::Order { .. }));

        // A keyword inside brackets or a quoted string is not one.
        let c = parse_comprehension_algebra("k in 1..9 where {k} == \" order x\"").unwrap();
        assert!(matches!(c, Comprehension::Filter { .. }));
        let err = parse_comprehension_algebra("k in 1..9 order nosuch").unwrap_err();
        assert!(err.contains("nosuch"), "{err}");
    }

    #[test]
    fn unions_nest() {
        let c =
            parse_comprehension_algebra("[ for [ for k in 1..2, for k in 3..4 ], for k in 9..9 ]")
                .unwrap();
        let Comprehension::Union { children } = c else {
            panic!("expected a union, got {c:?}");
        };
        assert_eq!(children.len(), 2);
        assert!(matches!(children[0], Comprehension::Union { .. }));
    }

    #[test]
    fn members_must_be_introduced_by_for() {
        let err = parse_comprehension_algebra("[ k in 1..3, for k in 10..12 ]").unwrap_err();
        assert!(err.contains("introduced by `for`"), "{err}");
        let err = parse_comprehension_algebra("[ for k in 1..3").unwrap_err();
        assert!(err.contains("missing the `]`"), "{err}");
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! R0b — associativity flattening (comprehension_forms.md §7.1 A1,
//! A2).
//!
//! - A1: `union(union(a, b), c) → union(a, b, c)` (and the
//!   right-nested form).
//! - A2: `cartesian(cartesian(a, b), c) → cartesian(a, b, c)`.
//!
//! Zip is NOT associative (§7.1 A3) — nested zips are a parse
//! error and never appear in valid input.
//!
//! Each flatten strictly decreases AST node count, and a stream stage
//! per pull goes with each inner node.
//!
//! What the flat cartesian caches is not what the nested ones did
//! (comprehension_forms.md §6.2): it caches every operand after its
//! first when one of them is not addressed by position. Flattening
//! `cartesian(cartesian(a, b), filter(c))` makes it cache `b` as well
//! as `c`, where the nested form read `cartesian(a, b)` by position and
//! cached only `c`; flattening `cartesian(filter(a), cartesian(b, c))`
//! makes it cache `b` and `c`, where the nested form cached their
//! product. The delta states which, and a growth is the declared trade
//! of §10.10.2, bounded by the inner operands' counts.

use super::cartesian_cache;
use super::finding::{ComplexityDelta, MemoryChange};
use crate::iteration::comprehension::ast::Comprehension;

/// Why flattening costs less compute.
const RATIONALE: &str = "one n-ary stream replaces nested ones, a stage less per pull";

/// Flatten a union of unions or a cartesian of cartesians by one level,
/// with what it costs; `None` when nothing nests.
///
/// A union holds nothing, so flattening one changes no working set. A
/// cartesian's delta compares the caches the nested cartesians declare
/// with the one the flat cartesian declares; a flatten that would grow
/// them to a cache with no bound known at compile time is not made,
/// which the compiler's shapes do not produce today (an inner cartesian
/// read by position has every operand bounded).
pub fn apply(ast: &Comprehension) -> Option<(Comprehension, ComplexityDelta)> {
    match ast {
        Comprehension::Union { children } => {
            let flat = flatten(children, union_operands)?;
            Some((
                Comprehension::Union { children: flat },
                ComplexityDelta::less_compute(MemoryChange::Equal, RATIONALE),
            ))
        }
        Comprehension::Cartesian { children } => {
            let flat = flatten(children, cartesian_operands)?;
            // The caches of the outer cartesian and of each inner one.
            let nested = std::iter::once(children)
                .chain(children.iter().filter_map(cartesian_operands))
                .try_fold(0u64, |total, operands| {
                    Some(total.saturating_add(cartesian_cache(operands)?))
                });
            let memory = MemoryChange::between(nested, cartesian_cache(&flat))?;
            Some((
                Comprehension::Cartesian { children: flat },
                ComplexityDelta::less_compute(memory, RATIONALE),
            ))
        }
        _ => None,
    }
}

/// The operands of `c` when it is a union.
fn union_operands(c: &Comprehension) -> Option<&Vec<Comprehension>> {
    match c {
        Comprehension::Union { children } => Some(children),
        _ => None,
    }
}

/// The operands of `c` when it is a cartesian.
fn cartesian_operands(c: &Comprehension) -> Option<&Vec<Comprehension>> {
    match c {
        Comprehension::Cartesian { children } => Some(children),
        _ => None,
    }
}

/// `children` with each child that `inner` opens replaced by its own
/// children; `None` when `inner` opens none.
fn flatten(
    children: &[Comprehension],
    inner: fn(&Comprehension) -> Option<&Vec<Comprehension>>,
) -> Option<Vec<Comprehension>> {
    if !children.iter().any(|c| inner(c).is_some()) {
        return None;
    }
    let mut flat = Vec::with_capacity(children.len());
    for child in children {
        match inner(child) {
            Some(grandchildren) => flat.extend(grandchildren.iter().cloned()),
            None => flat.push(child.clone()),
        }
    }
    Some(flat)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::source::{LiteralValue, Source};

    fn clause(name: &str, vs: &[i64]) -> Comprehension {
        Comprehension::clause(
            name,
            Source::Literal {
                values: vs.iter().map(|n| LiteralValue::Int(*n)).collect(),
            },
        )
    }

    #[test]
    fn flatten_left_nested_union() {
        let inner = Comprehension::union(vec![clause("a", &[1]), clause("b", &[2])]);
        let ast = Comprehension::union(vec![inner, clause("c", &[3])]);
        let (result, _) = apply(&ast).unwrap();
        match result {
            Comprehension::Union { children } => {
                assert_eq!(children.len(), 3);
                // Each child is a clause; ordering preserved.
                assert!(matches!(&children[0], Comprehension::Clause { name, .. } if name == "a"));
                assert!(matches!(&children[2], Comprehension::Clause { name, .. } if name == "c"));
            }
            other => panic!("expected Union, got {other:?}"),
        }
    }

    #[test]
    fn flatten_right_nested_cartesian() {
        let inner = Comprehension::cartesian(vec![clause("b", &[2]), clause("c", &[3])]);
        let ast = Comprehension::cartesian(vec![clause("a", &[1]), inner]);
        let (result, _) = apply(&ast).unwrap();
        match result {
            Comprehension::Cartesian { children } => {
                assert_eq!(children.len(), 3);
            }
            other => panic!("expected Cartesian, got {other:?}"),
        }
    }

    /// Flattening a cartesian states what it does to the cache: none
    /// over operands read by position, the trade when an inner
    /// cartesian read by position joins a cache, and less when a cached
    /// product becomes a cache of the inner operands.
    #[test]
    fn a_flatten_declares_what_it_does_to_the_cache() {
        let kept = |name: &str, vs: &[i64]| {
            Comprehension::filter(clause(name, vs), format!("{{{name}}} > 0"))
        };
        let memory = |ast: &Comprehension| apply(ast).unwrap().1.memory();
        let addressed = Comprehension::cartesian(vec![
            Comprehension::cartesian(vec![clause("a", &[1, 2]), clause("b", &[1, 2, 3])]),
            clause("c", &[1, 2]),
        ]);
        assert_eq!(memory(&addressed), MemoryChange::Equal);
        // Nested: `c` is cached, 2 tuples. Flat: `b` and `c`, 5.
        let grows = Comprehension::cartesian(vec![
            Comprehension::cartesian(vec![clause("a", &[1, 2]), clause("b", &[1, 2, 3])]),
            kept("c", &[1, 2]),
        ]);
        assert_eq!(memory(&grows), MemoryChange::Declared { bound: 5 });
        // Nested: the product of `b` and `c` is cached, 12 tuples.
        // Flat: `b` and `c`, 7.
        let shrinks = Comprehension::cartesian(vec![
            kept("a", &[1, 2]),
            Comprehension::cartesian(vec![clause("b", &[1, 2, 3]), clause("c", &[1, 2, 3, 4])]),
        ]);
        assert_eq!(memory(&shrinks), MemoryChange::Less);
    }

    #[test]
    fn does_not_flatten_unrelated_combinator() {
        // union containing a cartesian — different operators
        // don't flatten into each other.
        let inner = Comprehension::cartesian(vec![clause("b", &[1]), clause("c", &[2])]);
        let ast = Comprehension::union(vec![inner, clause("a", &[1])]);
        // Need V2 to pass — both children must have same shape.
        // Here `inner` has (b,c) shape and `a` clause has (a)
        // shape, so the union wouldn't validate. But for the
        // structural R0b test we only check that the rewrite
        // doesn't fire.
        assert!(apply(&ast).is_none());
    }

    #[test]
    fn does_not_flatten_already_flat() {
        let ast = Comprehension::cartesian(vec![clause("a", &[1]), clause("b", &[2])]);
        assert!(apply(&ast).is_none());
    }
}

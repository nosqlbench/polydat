// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! R5 — per-axis filter pushdown (comprehension_forms.md §7.3 D2's
//! optimizer direction, §10.2 R5).
//!
//! `filter(cartesian(c1, ..., cN), p) →
//!  cartesian(c1, ..., filter(ci, p_i), ..., cN)`
//!
//! when the predicate analyzer reports `factorization =
//! PerAxis(p_i)`. The optimizer wraps each cartesian child
//! whose coordinate appears in the analyzer's per-axis map
//! with the corresponding per-axis sub-predicate.
//!
//! Children not mentioned in the factorization keep their
//! original form. Predicates that the analyzer can't factor
//! per-axis (Conjunctive cross-cutting, Disjunctive,
//! Opaque) leave R5 dormant.
//!
//! A pushed sub-predicate tests values the filter as written may
//! never test, so it moves only when it is total over its axis
//! ([`CompiledPredicate::is_total`]): `{k} > 5` over a range moves,
//! and `{w} > 2` over strings, or `u64_mod({k}, 3) == 0`, stays.
//!
//! Guard:
//! - Outer is `Filter`.
//! - Child is `Cartesian`.
//! - Predicate's `Factorization` is `PerAxis(_)`.
//! - Every pushed sub-predicate is total over the child it wraps.
//! - Every child after the first one a sub-predicate moves into cannot
//!   fail: a pushed filter may empty its child, and the product then
//!   never evaluates those children, whose failure the filter as
//!   written would meet.
//! - No non-`Lex` order ranks the filter's survivors (§5 V5); the
//!   optimizer's walker enforces this.
//! - The cache the cartesian then holds has a bound known at compile
//!   time, or the cartesian held it already (§10.10.2's declared
//!   trade).

use super::cartesian_cache;
use super::finding::{ComplexityDelta, MemoryChange};
use crate::iteration::comprehension::ast::Comprehension;
use crate::iteration::comprehension::predicate::{
    CompiledPredicate, CoordSet, Factorization, PredicateInfo, element_kind,
};

/// R5's rewrite of `ast` and what it costs, or `None` when the guard
/// fails.
///
/// The analyzer is a closure so the optimizer (which doesn't depend on
/// predicate internals) can pass `|p, c| predicate::analyze(p, c)`.
///
/// The delta is less compute, and on memory the change to the cache of
/// the cartesian: none when it already cached the children after its
/// first, and the declared trade when it read them by position before
/// and caches them now, bounded by their counts (comprehension_forms.md
/// §10.10.2). A rewrite that would make the cartesian cache what it did
/// not, with no bound known at compile time, is not made; a cartesian
/// that reads by position has every child bounded, so this guards a
/// case the compiler's shapes do not produce today.
pub fn apply<F>(ast: &Comprehension, analyze: &F) -> Option<(Comprehension, ComplexityDelta)>
where
    F: Fn(&str, &CoordSet) -> PredicateInfo,
{
    let Comprehension::Filter { child, predicate } = ast else {
        return None;
    };
    let Comprehension::Cartesian {
        children: cart_children,
    } = child.as_ref()
    else {
        return None;
    };

    // The cartesian's names, each classified by its clause.
    let coords = CoordSet::of(child);

    let info = analyze(predicate, &coords);
    let per_axis = match info.factorization {
        Factorization::PerAxis(m) => m,
        _ => return None,
    };

    // For each axis with a per-axis sub-predicate, find the
    // cartesian child that binds that axis and wrap it with
    // the sub-filter. Children without a mention stay as-is.
    let mut new_children: Vec<Comprehension> = Vec::with_capacity(cart_children.len());
    let mut any_change = false;
    for child in cart_children {
        let child_coords = child.coordinate_names();
        // Collect all per-axis sub-predicates this child owns.
        let owned_subs: Vec<String> = per_axis
            .iter()
            .filter_map(|(axis, sub_pred)| {
                if child_coords.iter().any(|n| n == axis) {
                    Some(sub_pred.clone())
                } else {
                    None
                }
            })
            .collect();
        if owned_subs.is_empty() {
            new_children.push(child.clone());
        } else {
            // A pushed predicate tests every value of its axis, some of
            // which the filter as written never tests: those of a tuple
            // an earlier conjunct rejects, or of a product another axis
            // empties. It moves only when no evaluation of it can fail
            // over that axis's values; otherwise the filter stays where
            // it is written.
            let total = owned_subs
                .iter()
                .all(|sub| CompiledPredicate::new(sub).is_total(&|name| element_kind(child, name)));
            if !total {
                return None;
            }
            any_change = true;
            let combined_pred = if owned_subs.len() == 1 {
                owned_subs.into_iter().next().unwrap()
            } else {
                // Fold multiple per-axis subs that bind into
                // the same child (rare — a cartesian child
                // typically binds one axis).
                owned_subs
                    .iter()
                    .map(|s| format!("({s})"))
                    .collect::<Vec<_>>()
                    .join(" && ")
            };
            new_children.push(Comprehension::filter(child.clone(), combined_pred));
        }
    }

    if !any_change {
        return None;
    }
    // A pushed filter may empty the child it wraps, and the product
    // then never evaluates the children after it, which the filter as
    // written, over the whole product, does. Their failure is part of
    // the outcome (§10.6: the error class is compared), so the filter
    // moves only when every child after the first one it moves into
    // cannot fail.
    let first = new_children
        .iter()
        .zip(cart_children)
        .position(|(new, old)| new != old)
        .expect("a child changed");
    if !cart_children[first + 1..].iter().all(cannot_fail) {
        return None;
    }
    // The filter is no longer over the cartesian but in it, so the
    // cartesian may cache the children after its first. That is the
    // trade R5 declares, and only with a bound known now.
    let memory = MemoryChange::between(
        cartesian_cache(cart_children),
        cartesian_cache(&new_children),
    )?;
    Some((
        Comprehension::Cartesian {
            children: new_children,
        },
        ComplexityDelta::less_compute(
            memory,
            "each pushed predicate is tested once per value of its axis, not once per tuple; \
             the cartesian may cache the children after its first",
        ),
    ))
}

/// Whether evaluating `c` can never end in an error: its sources are
/// values the text holds (a literal list, an integer range, a
/// continuous interval or measure), each filter in it is total over
/// what it filters, and it holds no strict zip, which fails on
/// operands of unequal length, and no order, whose selection can fail
/// to be held. A source evaluated at run time can fail, and is not
/// counted on.
fn cannot_fail(c: &Comprehension) -> bool {
    use crate::iteration::comprehension::source::Source;
    use crate::iteration::comprehension::strategy::ZipMode;
    match c {
        Comprehension::Clause { source, .. } => matches!(
            source,
            Source::Literal { .. }
                | Source::IntRange { .. }
                | Source::ContinuousInterval { .. }
                | Source::Distribution { .. }
        ),
        Comprehension::Filter { child, predicate } => {
            cannot_fail(child)
                && CompiledPredicate::new(predicate).is_total(&|name| element_kind(child, name))
        }
        Comprehension::Zip { children, mode } => {
            *mode != ZipMode::Strict && children.iter().all(cannot_fail)
        }
        Comprehension::Cartesian { children } | Comprehension::Union { children } => {
            children.iter().all(cannot_fail)
        }
        Comprehension::Order { .. } => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::predicate::analyze;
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
    fn r5_pushes_per_axis_filter_into_one_child() {
        // filter(cartesian(k, limit), "{k} > 5")
        // → cartesian(filter(k, "{k} > 5"), limit)
        let cart =
            Comprehension::cartesian(vec![clause("k", &[1, 5, 10]), clause("limit", &[100, 200])]);
        let ast = Comprehension::filter(cart, "{k} > 5");
        let (result, _) = apply(&ast, &analyze).unwrap();
        match result {
            Comprehension::Cartesian { children } => {
                assert_eq!(children.len(), 2);
                // k-child wrapped in filter
                assert!(matches!(&children[0], Comprehension::Filter { .. }));
                // limit-child unwrapped
                assert!(
                    matches!(&children[1], Comprehension::Clause { name, .. } if name == "limit")
                );
            }
            other => panic!("expected Cartesian, got {other:?}"),
        }
    }

    #[test]
    fn r5_pushes_per_axis_conjunction_to_both_children() {
        // filter(cartesian(k, limit), "{k} > 5 && {limit} < 200")
        // → cartesian(filter(k, "{k} > 5"), filter(limit, "{limit} < 200"))
        let cart = Comprehension::cartesian(vec![
            clause("k", &[1, 5, 10]),
            clause("limit", &[100, 200, 300]),
        ]);
        let ast = Comprehension::filter(cart, "{k} > 5 && {limit} < 200");
        let (result, _) = apply(&ast, &analyze).unwrap();
        match result {
            Comprehension::Cartesian { children } => {
                assert!(matches!(&children[0], Comprehension::Filter { .. }));
                assert!(matches!(&children[1], Comprehension::Filter { .. }));
            }
            other => panic!("expected Cartesian, got {other:?}"),
        }
    }

    #[test]
    fn r5_does_not_fire_for_cross_axis_predicate() {
        // filter(cartesian(k, limit), "{k} * {limit} > 100")
        // — cross-axis; analyzer marks Conjunctive, R5 doesn't fire.
        let cart =
            Comprehension::cartesian(vec![clause("k", &[1, 5, 10]), clause("limit", &[10, 100])]);
        let ast = Comprehension::filter(cart, "{k} * {limit} > 100");
        assert_eq!(apply(&ast, &analyze), None);
    }

    #[test]
    fn r5_does_not_fire_without_cartesian_child() {
        let ast = Comprehension::filter(clause("k", &[1, 2, 3]), "{k} > 0");
        // No cartesian to push into; even though the
        // predicate is PerAxis, the cartesian guard fails.
        assert_eq!(apply(&ast, &analyze), None);
    }

    #[test]
    fn r5_does_not_fire_for_opaque_predicate() {
        let cart = Comprehension::cartesian(vec![clause("k", &[1]), clause("l", &[2])]);
        let ast = Comprehension::filter(cart, "polynomial_factorization({k}) > 0");
        assert_eq!(apply(&ast, &analyze), None);
    }

    fn words(name: &str, vs: &[&str]) -> Comprehension {
        Comprehension::clause(
            name,
            Source::Literal {
                values: vs
                    .iter()
                    .map(|v| LiteralValue::String((*v).into()))
                    .collect(),
            },
        )
    }

    /// A per-axis predicate that can fail over its axis's values stays
    /// where it is written: ordering strings against a number, a call,
    /// division by an element, and arithmetic over strings. One that
    /// cannot fail moves.
    #[test]
    fn r5_moves_only_a_total_predicate() {
        let product =
            || Comprehension::cartesian(vec![words("w", &["a", "b"]), clause("k", &[1, 2])]);
        for stays in [
            "{w} > 2",
            "u64_add({k}, 1) > 1",
            "{k} / {k} == 1",
            "{k} % 0 == 1",
            "{w} + 1 > 2",
            "{w}",
            "{k} > 1 && {w} > 2",
        ] {
            let ast = Comprehension::filter(product(), stays);
            assert_eq!(apply(&ast, &analyze), None, "{stays}");
        }
        for moves in [
            "{w} == \"a\"",
            "{w} != 2",
            "{k} > 1",
            "{w} in [\"a\", 2]",
            "{w} < \"b\" && {k} > 1",
        ] {
            let ast = Comprehension::filter(product(), moves);
            assert!(apply(&ast, &analyze).is_some(), "{moves}");
        }
    }

    /// A filter that would empty a child does not move in front of a
    /// later child that can fail: the product as written meets that
    /// failure, and the rewrite, never evaluating the later child,
    /// would not. Behind a child that cannot fail it moves.
    #[test]
    fn r5_keeps_a_later_failure() {
        let failing = Comprehension::filter(words("w", &["a", "b"]), "{w} > 2");
        let ast = Comprehension::filter(
            Comprehension::cartesian(vec![clause("k", &[0, 0]), failing.clone()]),
            "{k} > 0",
        );
        assert_eq!(apply(&ast, &analyze), None);
        let ast = Comprehension::filter(
            Comprehension::cartesian(vec![failing, clause("k", &[0, 0])]),
            "{k} > 0",
        );
        assert!(apply(&ast, &analyze).is_some());
    }

    /// Mixed-case `TRUE` is a bare name, which reads None, and `!true`
    /// keeps nothing: neither conjunct is dropped as trivially true, so
    /// the filter stays where it is written.
    #[test]
    fn r5_keeps_a_conjunct_that_is_not_the_literal_true() {
        let product = || Comprehension::cartesian(vec![clause("a", &[1, 2]), clause("b", &[1, 2])]);
        for stays in [
            "{a} > 0 && TRUE",
            "{a} > 0 && !true",
            "{a} >= 9223372036854775809",
        ] {
            let ast = Comprehension::filter(product(), stays);
            assert_eq!(apply(&ast, &analyze), None, "{stays}");
        }
    }
}

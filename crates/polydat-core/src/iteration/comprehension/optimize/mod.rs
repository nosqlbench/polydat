// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Post-parse optimizer — comprehension_forms.md §10.
//!
//! Required pass upstream of compilation. Takes an AST and
//! produces a canonical, push-down form with these properties
//! (§10.6):
//!
//! 1. **Semantic-preserving.** Output produces the same
//!    dispense sequence (per §9.2).
//! 2. **Idempotent.** `optimize(optimize(C)) == optimize(C)`.
//! 3. **Decidable termination.** Each rewrite strictly decreases the
//!    measure (the multiset of the heights of the filters' inputs,
//!    then the node count), so the optimizer halts.
//! 4. **Working sets stay declared.** Every working set of the
//!    rewritten tree's program is declared and bounded per §9.3. A
//!    rewrite that grows one (R0b, R5: the cache of a cartesian)
//!    declares that trade, with a bound known at compile time, in its
//!    [`ComplexityDelta`] (§10.10.2).
//! 5. **No rejections.** Validity is decided on the tree as written,
//!    before any rewrite, and every rewrite keeps a valid tree valid.
//!
//! ## R-rule catalog
//!
//! Priority order: R0a → R0b → R4 → R5 → R6 (§10.10.5).
//! R1 and R2 apply at compilation. R3 and R7 are retired (§10.2):
//! R3 never fired, since R0a's I5 drops its order first, and R7
//! dropped an order the evaluation already reads through.
//!
//! - **R0a — identity elimination** (I1–I5): singleton
//!   combinators, trivially-true filter, `order(Lex, None)`.
//! - **R0b — associativity flattening** (A1, A2): nested
//!   union / cartesian collapse to n-ary form.
//! - **R1 — `order(Lex)` → `ORDER_STREAMING`**: the IR
//!   compiler emits `ORDER_STREAMING` for `order(Lex, _)` and
//!   `ORDER_MATERIALIZE` otherwise, carrying the input's
//!   `metadata.index_addressable`. Not an AST rewrite; recorded
//!   in the reducibility catalog as an IR-compilation
//!   eligibility.
//! - **R2 — `order(c, strategy, Some(n))` → `indexed_order`**:
//!   metadata-driven. The working set is the selection, sized by
//!   `strategy_working_set` in `metadata.rs`'s propagation rule,
//!   and `ORDER_MATERIALIZE` selects positions from its input's
//!   shape when it evaluates.
//! - **R4 — `filter(union(...), p)` → `union(filter(...))`**:
//!   AST rewrite. Distribute filter into each union child, except
//!   under a non-`Lex` order that ranks the filter's survivors.
//! - **R5 — per-axis filter pushdown**: AST rewrite. Consults
//!   the predicate analyzer (§10.9) for factorization; when
//!   `factorization = PerAxis` and every per-axis sub-predicate is
//!   total over its axis, splits the filter into per-axis filters
//!   wrapping each cartesian child, except under a non-`Lex` order
//!   that ranks the filter's survivors. Declares the trade of less
//!   compute for the cartesian's cache, bounded at compile time.
//! - **R6 — chained filter folding** (F1): AST rewrite.
//!   `filter(filter(c, p), q)` → `filter(c, p && q)`.
//!
//! ## Module layout
//!
//! - [`finding`] — `ReducibilityFinding`, `Reduction`,
//!   `ComplexityDelta`.
//! - [`r0a_identity`] — I1–I5 elimination.
//! - [`r0b_flatten`] — A1, A2 flattening.
//! - [`r4_distribute`] — filter over union.
//! - [`r5_factorize`] — per-axis filter pushdown.
//! - [`r6_filter_fold`] — chained filter folding.

use super::ast::Comprehension;
use super::ir::compile::cartesian_hold;
use super::ir::op::CartesianHold;
use super::predicate::CoordSet;
use super::strategies::for_name;
use super::strategy::StrategyName;

pub mod finding;
pub mod r0a_identity;
pub mod r0b_flatten;
pub mod r4_distribute;
pub mod r5_factorize;
pub mod r6_filter_fold;

pub use finding::{
    Admission, ComplexityDelta, MemoryChange, Ordering as ComplexityOrdering, ReducibilityFinding,
    Reduction, RuleId,
};

/// Top-level optimizer entry. Applies the R-rule catalog to a
/// fixed point and returns the optimized AST.
///
/// Per comprehension_forms.md §10.6 the function is total — it
/// never rejects. Validation (V1–V9) runs on the tree as written,
/// before this; the optimizer assumes its input is well-formed and
/// keeps it so.
///
/// The optimizer is a thin loop over the reducibility analyzer
/// (§10.10): ask `analyze_reducibility` for a finding; apply
/// its witness if non-empty; repeat. The empty finding ends
/// the loop.
pub fn optimize(ast: Comprehension) -> Comprehension {
    let mut current = ast;
    let mut steps_remaining = max_steps(&current);
    while steps_remaining > 0 {
        match analyze_reducibility(&current) {
            ReducibilityFinding {
                reduction: Some(Reduction::Rewrite { witness, .. }),
                ..
            } => {
                current = witness;
            }
            ReducibilityFinding {
                reduction: Some(Reduction::Replace { with }),
                ..
            } => {
                current = with;
            }
            _ => break,
        }
        steps_remaining -= 1;
    }
    current
}

/// Reducibility analyzer entry — comprehension_forms.md §10.10.
///
/// Walks the AST bottom-up trying each R-rule in priority
/// order. Returns the first non-empty finding; returns
/// the empty finding when no rule fires.
pub fn analyze_reducibility(ast: &Comprehension) -> ReducibilityFinding {
    analyze_at(ast, Place::Free)
}

/// Where a node sits relative to the orders above it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    /// No non-`Lex` order ranks this node's tuples by position.
    Free,
    /// A non-`Lex` order ranks this node's tuples by their positions in
    /// its input (comprehension_forms.md §5 V5): a filter here keeps
    /// its input's shape, so R4 and R5, which reshape that input, do
    /// not fire. `through_orders` holds when the ranking order selects
    /// from the shape and so reads through an untruncated order here
    /// (§7.4 O1).
    Ranked { through_orders: bool },
}

impl Place {
    /// The place of a child of `node`, which sits at `self`.
    fn of_child(self, node: &Comprehension) -> Place {
        // The input of a ranked filter keeps its shape too: an order
        // that selects from the shape ranks the survivors by their
        // positions beneath the untruncated orders there.
        if let (Comprehension::Filter { .. }, Place::Ranked { through_orders }) = (node, self) {
            return Place::Ranked { through_orders };
        }
        let Comprehension::Order {
            strategy,
            truncation,
            ..
        } = node
        else {
            return Place::Free;
        };
        let inherited = truncation.is_none()
            && self
                == Place::Ranked {
                    through_orders: true,
                };
        if *strategy != StrategyName::Lex {
            Place::Ranked {
                through_orders: inherited || for_name(*strategy).selects_from_shape(),
            }
        } else if inherited {
            self
        } else {
            Place::Free
        }
    }
}

fn analyze_at(ast: &Comprehension, place: Place) -> ReducibilityFinding {
    // Bottom-up: try to rewrite each child first.
    // Rewriting a child returns a new parent that wraps the
    // rewritten child; subsequent rule attempts then see the
    // updated subtree on the next outer-loop iteration.
    if let Some(finding) = try_rewrite_child_first(ast, place) {
        return finding;
    }
    // No rewrite in a child — try rules at this node.
    try_rules_at_node(ast, place)
}

/// Attempt to rewrite a child; return a finding that wraps
/// the rewritten subtree in this node's variant.
fn try_rewrite_child_first(ast: &Comprehension, place: Place) -> Option<ReducibilityFinding> {
    let children: Vec<Comprehension> = ast.children().cloned().collect();
    for (i, child) in children.iter().enumerate() {
        let child_finding = analyze_at(child, place.of_child(ast));
        let rewritten = match child_finding.reduction {
            Some(Reduction::Rewrite { witness, .. }) => witness,
            Some(Reduction::Replace { with }) => with,
            None => continue,
        };
        // Re-build this node with the rewritten child at position i.
        let new_ast = replace_child_at(ast, i, rewritten);
        return Some(ReducibilityFinding {
            reduction: Some(Reduction::Rewrite {
                rule: child_finding.rule.unwrap_or(RuleId::R0a),
                witness: new_ast,
            }),
            rule: child_finding.rule,
            improvement: child_finding.improvement,
        });
    }
    None
}

/// A rule's rewrite at one node: the rule, its witness, and what the
/// witness costs against the node.
type Fired = (RuleId, Comprehension, ComplexityDelta);

/// Try every R-rule at this node in priority order.
/// The first to fire with an admissible delta
/// ([`ComplexityDelta::is_admissible`]) wins.
///
/// Each rule's delta is what it does in the worst case (§10.10.3):
///
/// - R0a drops an operator that passes every tuple through: less
///   compute, and no working set grows (dropping a filter or a
///   singleton zip can let a cartesian above read by position).
/// - R0b and R5 state their own, from the cache of the cartesian they
///   reshape: less compute, and a growth of that cache is the declared
///   trade.
/// - R4 moves a filter and changes neither cost: it leaves a filter
///   over each member of a union, for R5 and R6 to act on (a
///   structural rewrite).
/// - R6 folds two filter stages into one: less compute.
fn try_rules_at_node(ast: &Comprehension, place: Place) -> ReducibilityFinding {
    let reshapes = place == Place::Free;
    let rules: [&dyn Fn() -> Option<Fired>; 5] = [
        &|| {
            r0a_identity::apply(ast).map(|witness| {
                let delta = ComplexityDelta::less_compute(
                    MemoryChange::Equal,
                    "drops an operator that passes every tuple through",
                );
                (RuleId::R0a, witness, delta)
            })
        },
        &|| r0b_flatten::apply(ast).map(|(witness, delta)| (RuleId::R0b, witness, delta)),
        &|| {
            r4_distribute::apply(ast).filter(|_| reshapes).map(|witness| {
                let delta = ComplexityDelta::structural(
                    "each tuple is still tested once; each member's filter is one R5 and R6 act on",
                );
                (RuleId::R4, witness, delta)
            })
        },
        &|| {
            r5_factorize::apply(ast, &|p, c| super::predicate::analyze(p, c))
                .filter(|_| reshapes)
                .map(|(witness, delta)| (RuleId::R5, witness, delta))
        },
        &|| {
            r6_filter_fold::apply(ast).map(|witness| {
                let delta = ComplexityDelta::less_compute(
                    MemoryChange::Equal,
                    "one filter stage per tuple instead of two, testing the same predicates",
                );
                (RuleId::R6, witness, delta)
            })
        },
    ];
    match rules
        .iter()
        .find_map(|rule| rule().filter(|(_, _, delta)| delta.is_admissible()))
    {
        Some((rule, witness, improvement)) => ReducibilityFinding {
            reduction: Some(Reduction::Rewrite { rule, witness }),
            rule: Some(rule),
            improvement,
        },
        None => ReducibilityFinding {
            reduction: None,
            rule: None,
            improvement: ComplexityDelta::equal(),
        },
    }
}

/// The most tuples the cartesian of `children` caches as compiled
/// (comprehension_forms.md §6.2): 0 when it reads its operands by
/// position, and `None` when its cache has no bound known at compile
/// time. R0b and R5 compare it before and after they reshape a
/// cartesian.
fn cartesian_cache(children: &[Comprehension]) -> Option<u64> {
    match cartesian_hold(children) {
        CartesianHold::Positional => Some(0),
        CartesianHold::Cached { bound } => bound,
    }
}

/// Replace the i-th child of `ast` with `replacement`. Used by
/// the bottom-up walker to plumb child rewrites back into the
/// parent node.
fn replace_child_at(ast: &Comprehension, i: usize, replacement: Comprehension) -> Comprehension {
    match ast {
        Comprehension::Clause { .. } => unreachable!("clause has no children"),
        Comprehension::Cartesian { children } => {
            let mut new_children = children.clone();
            new_children[i] = replacement;
            Comprehension::Cartesian {
                children: new_children,
            }
        }
        Comprehension::Zip { children, mode } => {
            let mut new_children = children.clone();
            new_children[i] = replacement;
            Comprehension::Zip {
                children: new_children,
                mode: *mode,
            }
        }
        Comprehension::Union { children } => {
            let mut new_children = children.clone();
            new_children[i] = replacement;
            Comprehension::Union {
                children: new_children,
            }
        }
        Comprehension::Filter { predicate, .. } => Comprehension::Filter {
            child: Box::new(replacement),
            predicate: predicate.clone(),
        },
        Comprehension::Order {
            strategy,
            truncation,
            seed,
            ..
        } => Comprehension::Order {
            child: Box::new(replacement),
            strategy: *strategy,
            truncation: *truncation,
            seed: *seed,
        },
    }
}

/// Bound on optimizer iterations. Per comprehension_forms.md §10.6
/// (property 3) the optimizer halts because each rewrite strictly
/// decreases a well-founded measure: the multiset of the heights of
/// the filters' inputs, then the node count. Iterations are bounded as
/// `node_count^2` to guard against any bug in a rule that
/// would otherwise loop.
fn max_steps(ast: &Comprehension) -> usize {
    let n = ast.node_count();
    n.saturating_mul(n).saturating_add(16)
}

/// The `CoordSet` of a comprehension: its names, each classified by
/// its clause. R5 uses this when invoking the predicate analyzer.
pub fn coord_set_for(ast: &Comprehension) -> CoordSet {
    CoordSet::of(ast)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::source::{LiteralValue, Source};
    use crate::iteration::comprehension::strategy::StrategyName;

    fn clause(name: &str, vs: &[i64]) -> Comprehension {
        Comprehension::clause(
            name,
            Source::Literal {
                values: vs.iter().map(|n| LiteralValue::Int(*n)).collect(),
            },
        )
    }

    #[test]
    fn optimize_well_formed_ast_does_not_panic() {
        let ast = Comprehension::cartesian(vec![clause("k", &[1, 2]), clause("limit", &[10, 20])]);
        let _ = optimize(ast);
    }

    #[test]
    fn optimize_singleton_cartesian_eliminates() {
        // R0a I2: singleton cartesian → its only child.
        let ast = Comprehension::cartesian(vec![clause("k", &[1, 2, 3])]);
        let optimized = optimize(ast);
        assert!(matches!(optimized, Comprehension::Clause { .. }));
    }

    #[test]
    fn optimize_lex_none_eliminates() {
        // R0a I5: order(c, Lex, None) → c.
        let inner = clause("k", &[1, 2, 3]);
        let ast = Comprehension::order(inner.clone(), StrategyName::Lex, None);
        let optimized = optimize(ast);
        assert_eq!(optimized, inner);
    }

    fn kept(name: &str, vs: &[i64]) -> Comprehension {
        Comprehension::filter(clause(name, vs), format!("{{{name}}} > 0"))
    }

    fn range(name: &str, n: i64) -> Comprehension {
        Comprehension::clause(
            name,
            Source::IntRange {
                lo: 0,
                hi: n,
                step: 1,
            },
        )
    }

    /// The program of `ast` as written.
    fn program(ast: &Comprehension) -> crate::iteration::comprehension::ir::Program {
        use crate::iteration::comprehension::validate::{Mode, validate};
        crate::iteration::comprehension::ir::compile(
            &validate(ast, Mode::Permissive).unwrap_or_else(|e| panic!("{ast:?}: {e}")),
        )
    }

    /// The working sets `ast`'s program declares, summed; `None` when
    /// one has no bound.
    fn declared(ast: &Comprehension) -> Option<u64> {
        crate::iteration::comprehension::ir::check_bounds(&program(ast)).total_barrier_working_set()
    }

    /// What `ast`'s program holds once it has dispensed every tuple.
    fn held(ast: &Comprehension) -> u64 {
        use crate::iteration::comprehension::ir::interpret;
        let mut stream = interpret(&program(ast));
        while stream.advance().unwrap().is_some() {}
        let mut held = Vec::new();
        stream.holdings(&mut held);
        held.iter().map(|h| h.tuples).sum()
    }

    /// `a ≤ b`, where `None` is a working set with no bound.
    fn at_most(a: Option<u64>, b: Option<u64>) -> bool {
        match (a, b) {
            (_, None) => true,
            (None, Some(_)) => false,
            (Some(a), Some(b)) => a <= b,
        }
    }

    /// Each rule's declared delta holds against the working sets the
    /// programs of the tree and its witness declare
    /// ([`check_bounds`](crate::iteration::comprehension::ir::check_bounds)),
    /// and the witness holds no more than it declares when it runs: a
    /// `Less` declares less, an `Equal` no more, and the trade no more
    /// than the input's working sets and the declared bound.
    #[test]
    fn each_rule_declares_what_it_does_to_the_working_sets() {
        use crate::iteration::comprehension::strategy::StrategyName;
        let cases: Vec<(RuleId, Admission, MemoryChange, Comprehension)> = vec![
            // A singleton cartesian is dropped.
            (
                RuleId::R0a,
                Admission::Improvement,
                MemoryChange::Equal,
                Comprehension::cartesian(vec![kept("a", &[1, 2])]),
            ),
            // Dropping a trivially true filter lets the cartesian read
            // by position: less than the delta's worst case.
            (
                RuleId::R0a,
                Admission::Improvement,
                MemoryChange::Equal,
                Comprehension::cartesian(vec![
                    clause("a", &[1, 2]),
                    Comprehension::filter(clause("b", &[1, 2, 3]), "true"),
                ]),
            ),
            (
                RuleId::R0b,
                Admission::Improvement,
                MemoryChange::Equal,
                Comprehension::cartesian(vec![
                    Comprehension::cartesian(vec![clause("a", &[1, 2]), clause("b", &[1, 2, 3])]),
                    clause("c", &[1, 2]),
                ]),
            ),
            (
                RuleId::R0b,
                Admission::DeclaredTrade,
                MemoryChange::Declared { bound: 5 },
                Comprehension::cartesian(vec![
                    Comprehension::cartesian(vec![clause("a", &[1, 2]), clause("b", &[1, 2, 3])]),
                    kept("c", &[1, 2]),
                ]),
            ),
            (
                RuleId::R0b,
                Admission::Improvement,
                MemoryChange::Less,
                Comprehension::cartesian(vec![
                    kept("a", &[1, 2]),
                    Comprehension::cartesian(vec![
                        clause("b", &[1, 2, 3]),
                        clause("c", &[1, 2, 3, 4]),
                    ]),
                ]),
            ),
            (
                RuleId::R4,
                Admission::Structural,
                MemoryChange::Equal,
                Comprehension::filter(
                    Comprehension::union(vec![clause("a", &[1, 2]), clause("a", &[3, 4])]),
                    "{a} > 1",
                ),
            ),
            (
                RuleId::R4,
                Admission::Structural,
                MemoryChange::Equal,
                Comprehension::cartesian(vec![
                    clause("x", &[1, 2]),
                    Comprehension::filter(
                        Comprehension::union(vec![clause("a", &[1, 2]), clause("a", &[3, 4])]),
                        "{a} > 1",
                    ),
                ]),
            ),
            // The cartesian read by position; it caches `b` now.
            (
                RuleId::R5,
                Admission::DeclaredTrade,
                MemoryChange::Declared { bound: 6 },
                Comprehension::filter(
                    Comprehension::cartesian(vec![range("a", 3), range("b", 6)]),
                    "{b} > 1",
                ),
            ),
            // The cartesian cached `b` already.
            (
                RuleId::R5,
                Admission::Improvement,
                MemoryChange::Equal,
                Comprehension::filter(
                    Comprehension::cartesian(vec![range("a", 3), kept("b", &[1, 2, 3])]),
                    "{a} > 1",
                ),
            ),
            // Under a truncated `Lex` order, which streams. (No non-`Lex`
            // order has a filter under a cartesian beneath it: V4
            // refuses that input, so R5 never fires inside an order's
            // evaluation by position.)
            (
                RuleId::R5,
                Admission::DeclaredTrade,
                MemoryChange::Declared { bound: 6 },
                Comprehension::order(
                    Comprehension::filter(
                        Comprehension::cartesian(vec![range("a", 3), range("b", 6)]),
                        "{b} > 1",
                    ),
                    StrategyName::Lex,
                    Some(4),
                ),
            ),
            (
                RuleId::R6,
                Admission::Improvement,
                MemoryChange::Equal,
                Comprehension::filter(
                    Comprehension::filter(
                        Comprehension::cartesian(vec![range("a", 3), range("b", 4)]),
                        "{a} > {b}",
                    ),
                    "{a} != {b}",
                ),
            ),
        ];
        for (rule, admission, memory, ast) in cases {
            let finding = analyze_reducibility(&ast);
            assert_eq!(finding.rule, Some(rule), "{ast:?}");
            let delta = &finding.improvement;
            assert_eq!(delta.admission(), Some(admission), "{ast:?}");
            assert_eq!(delta.memory(), memory, "{ast:?}");
            let Some(Reduction::Rewrite { witness, .. }) = finding.reduction else {
                panic!("{ast:?}: no rewrite");
            };
            let (before, after) = (declared(&ast), declared(&witness));
            let holds = match delta.memory() {
                MemoryChange::Less => at_most(after, before) && after != before,
                MemoryChange::Equal => at_most(after, before),
                MemoryChange::Declared { bound } => {
                    at_most(after, before.map(|b| b.saturating_add(bound)))
                }
            };
            assert!(
                holds,
                "{rule:?} declared {memory:?}, and the working sets went from {before:?} to \
                 {after:?}: {ast:?} -> {witness:?}"
            );
            assert!(
                at_most(Some(held(&witness)), after),
                "{witness:?} holds more than it declares"
            );
        }
    }

    /// comprehension_forms.md §11.3: R5 moves the first sub-space's
    /// filter onto `limit`, whose cartesian then caches the 40 values
    /// that pass under a bound of 50, and the second sub-space's order
    /// holds its 20 positions whether or not the tree is optimized.
    #[test]
    fn the_union_of_modified_sub_spaces_declares_what_the_gallery_says() {
        use crate::iteration::comprehension::ir::{Op, check_bounds};
        use crate::iteration::comprehension::strategy::StrategyName;
        let inclusive = |name: &str, hi: i64| {
            Comprehension::clause(
                name,
                Source::IntRange {
                    lo: 1,
                    hi: hi + 1,
                    step: 1,
                },
            )
        };
        let ast = Comprehension::union(vec![
            Comprehension::filter(
                Comprehension::cartesian(vec![clause("k", &[10]), inclusive("limit", 50)]),
                "{limit} > 10",
            ),
            Comprehension::order(
                Comprehension::cartesian(vec![clause("k", &[100]), inclusive("limit", 500)]),
                StrategyName::Halton,
                Some(20),
            ),
        ]);
        assert_eq!(declared(&ast), Some(20));
        let optimized = optimize(ast);
        let program = program(&optimized);
        let ops: Vec<String> = program
            .ops()
            .iter()
            .map(|op| match op {
                Op::PushClause { name, .. } => format!("push {name}"),
                Op::Filter { .. } => "filter".into(),
                Op::Cartesian { n, hold } => format!("cartesian {n} {hold:?}"),
                Op::OrderMaterialize { .. } => "order".into(),
                Op::Union { n } => format!("union {n}"),
                Op::Dispense => "dispense".into(),
                other => format!("{other:?}"),
            })
            .collect();
        assert_eq!(
            ops,
            [
                "push k",
                "push limit",
                "filter",
                "cartesian 2 Cached { bound: Some(50) }",
                "order",
                "union 2",
                "dispense"
            ]
        );
        assert_eq!(check_bounds(&program).total_barrier_working_set(), Some(70));
        assert_eq!(held(&optimized), 40 + 20);
    }

    /// An untruncated `Lex` order over a filter (the shape the retired
    /// R3 commuted) is dropped by R0a's I5.
    #[test]
    fn identity_elimination_drops_an_untruncated_lex_order_over_a_filter() {
        use crate::iteration::comprehension::strategy::StrategyName;
        let ast = Comprehension::order(kept("a", &[1, 2]), StrategyName::Lex, None);
        let finding = analyze_reducibility(&ast);
        assert_eq!(finding.rule, Some(RuleId::R0a));
        assert_eq!(
            finding.reduction,
            Some(Reduction::Rewrite {
                rule: RuleId::R0a,
                witness: kept("a", &[1, 2]),
            })
        );
    }

    /// The height of `c`: 0 for a clause, one more than its tallest
    /// child otherwise.
    fn height(c: &Comprehension) -> usize {
        c.children().map(|c| height(c) + 1).max().unwrap_or(0)
    }

    /// §10.6 property 3's measure: the heights of the filters' inputs,
    /// tallest first (compared as a multiset), then the node count.
    fn measure(c: &Comprehension) -> (Vec<usize>, usize) {
        fn filters(c: &Comprehension, out: &mut Vec<usize>) {
            if let Comprehension::Filter { child, .. } = c {
                out.push(height(child));
            }
            c.children().for_each(|c| filters(c, out));
        }
        let mut heights = Vec::new();
        filters(c, &mut heights);
        heights.sort_unstable_by(|a, b| b.cmp(a));
        (heights, c.node_count())
    }

    /// Every rewrite strictly decreases the measure, R4 and R5 among
    /// them, which add nodes and can grow a working set; so the
    /// optimizer reaches its fixed point well inside its step bound,
    /// and R5 does not apply to its own output.
    #[test]
    fn every_rewrite_decreases_the_termination_measure() {
        use crate::iteration::comprehension::strategy::StrategyName;
        let product = |a: &str, b: &str| Comprehension::cartesian(vec![range(a, 3), range(b, 4)]);
        let trees = [
            Comprehension::filter(
                Comprehension::union(vec![
                    Comprehension::filter(
                        Comprehension::union(vec![product("a", "b"), product("a", "b")]),
                        "{a} > 0 && {b} > 1",
                    ),
                    Comprehension::cartesian(vec![
                        Comprehension::cartesian(vec![range("a", 2)]),
                        range("b", 2),
                    ]),
                ]),
                "{a} < 2",
            ),
            Comprehension::filter(
                Comprehension::filter(
                    Comprehension::cartesian(vec![
                        Comprehension::cartesian(vec![range("a", 3), range("b", 2)]),
                        range("c", 2),
                    ]),
                    "{a} > 0",
                ),
                "{b} > 0 && {c} < 1",
            ),
            Comprehension::order(
                Comprehension::order(
                    Comprehension::cartesian(vec![
                        Comprehension::filter(product("a", "b"), "{a} > 0"),
                        Comprehension::order(range("c", 3), StrategyName::Lex, None),
                    ]),
                    StrategyName::Shuffle,
                    None,
                ),
                StrategyName::Halton,
                Some(5),
            ),
        ];
        for tree in trees {
            let mut current = tree.clone();
            let mut steps = 0;
            while let Some(Reduction::Rewrite { witness, rule }) =
                analyze_reducibility(&current).reduction
            {
                assert!(
                    measure(&witness) < measure(&current),
                    "{rule:?} did not decrease the measure: {current:?} -> {witness:?}"
                );
                current = witness;
                steps += 1;
            }
            assert!(steps > 1 && steps < max_steps(&tree), "{steps} steps");
            assert_eq!(optimize(tree), current);
        }
    }

    #[test]
    fn optimize_is_idempotent() {
        let ast = Comprehension::cartesian(vec![
            Comprehension::cartesian(vec![clause("a", &[1])]),
            clause("b", &[2]),
        ]);
        let once = optimize(ast.clone());
        let twice = optimize(once.clone());
        assert_eq!(once, twice);
    }
}

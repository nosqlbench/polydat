// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `ReducibilityFinding` and related types — comprehension_forms.md
//! §10.10.2.
//!
//! A finding represents either "no rewrite applies" (empty) or
//! "this rule rewrites C into the witness AST C'." Findings
//! also carry a [`ComplexityDelta`] declaring what the rewrite does
//! to compute and memory, which must be one of the shapes
//! [`ComplexityDelta::admission`] admits.

use serde::{Deserialize, Serialize};

use crate::iteration::comprehension::ast::Comprehension;

/// Identifier for each R-rule in the optimizer catalog
/// (§10.2 + §10.10.3).
///
/// R3 and R7 are retired and have no variant; the other identifiers
/// keep their numbers. R3 (an untruncated `Lex` order commuted with a
/// filter) never fired, since R0a's I5 drops every such order first;
/// R7 (an untruncated order under one that selects from the shape)
/// dropped an order the evaluation already reads through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RuleId {
    /// Identity elimination: a singleton combinator or a trivial filter is dropped.
    R0a,
    /// Associativity flattening: nested unions or cartesians of one kind become one n-ary node.
    R0b,
    /// `order(Lex)` is a counter wrapper: it becomes a truncated lexicographic walk.
    R1,
    /// Push-down of a truncated order to an index-addressable child's closed form.
    R2,
    /// A filter distributes over a union.
    R4,
    /// A per-axis filter pushes down into a cartesian's axes.
    R5,
    /// A chain of filters folds into one.
    R6,
    // The catalog ends at R6 (comprehension_forms.md §14.1); R8–R10
    // name rewrites outside it, which no finding carries.
    /// Range narrowing from a bounded predicate; outside the catalog.
    R8,
    /// Discrete-set substitution from an `in` predicate; outside the
    /// catalog.
    R9,
    /// Monotonic-cutoff truncation; outside the catalog.
    R10,
}

/// Output of the reducibility analyzer (comprehension_forms.md §10.10.2).
#[derive(Debug, Clone, PartialEq)]
pub struct ReducibilityFinding {
    /// `Some` if a rewrite applies; `None` is the empty
    /// finding (no rule fires).
    pub reduction: Option<Reduction>,
    /// Which rule fired (mirrors `reduction.rule` if it's a
    /// Rewrite). Useful for logging / diagnostics.
    pub rule: Option<RuleId>,
    /// What the witness costs against the input, in a shape
    /// [`ComplexityDelta::admission`] admits when the finding is
    /// non-empty.
    pub improvement: ComplexityDelta,
}

/// The rewrite carried by a non-empty finding.
#[derive(Debug, Clone, PartialEq)]
pub enum Reduction {
    /// Replace the entire AST with `with` (whole-tree swap).
    Replace {
        /// The AST that replaces the whole input.
        with: Comprehension,
    },
    /// Rewrite via a tagged R-rule. The `witness` is the new
    /// AST; `rule` is the catalog identifier.
    Rewrite {
        /// The catalog rule that fired.
        rule: RuleId,
        /// The rewritten AST.
        witness: Comprehension,
    },
}

/// What a rewrite does to the cost of evaluating the tree, along the
/// (compute, memory) dimensions (comprehension_forms.md §10.10.2 and
/// §10.10.3's catalog table).
///
/// A delta states the worst case over the trees its finding is made
/// for. Its fields are private, so a delta is one of the shapes its
/// constructors make, and [`admission`](Self::admission) says which of
/// them a non-empty finding may carry:
///
/// - **an improvement**: strictly less on one dimension and not more on
///   the other;
/// - **a declared trade**: strictly less compute for more memory, where
///   the growth is a working set an op of the rewritten program declares
///   with a bound the compiler derives from the source cardinalities
///   (§9.3, §9.4 item 2). [`MemoryChange`] has no variant for a growth
///   without such a bound, so no rule can declare one;
/// - **a structural rewrite**: equal on both dimensions, made for the
///   form it leaves: R4 leaves a filter over each member of a union for
///   R5 and R6 to act on. It cannot loop, since every rewrite strictly
///   decreases §10.6 property 3's measure.
///
/// The empty finding carries [`equal`](Self::equal), which is none of
/// these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexityDelta {
    compute_order: Ordering,
    memory: MemoryChange,
    /// Whether an `Equal`/`Equal` delta is a structural rewrite's,
    /// which is admitted, rather than the empty finding's.
    structural: bool,
    rationale: &'static str,
}

/// Three-way asymptotic ordering for one complexity dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ordering {
    /// Asymptotically less.
    Less,
    /// Asymptotically the same.
    Equal,
    /// Asymptotically more.
    Greater,
}

/// How a rewrite changes the working sets the compiled program declares
/// (comprehension_forms.md §9.3), in the worst case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryChange {
    /// Less is declared.
    Less,
    /// No more is declared.
    Equal,
    /// More is declared: the rewritten program has a working set, of at
    /// most `bound` tuples, larger than what the input declared in its
    /// place. The compiler derives `bound` from the source
    /// cardinalities. A growth whose bound is known only when the
    /// program runs has no variant.
    Declared {
        /// The most tuples the working set that grows holds.
        bound: u64,
    },
}

impl MemoryChange {
    /// The change from a working set of `before` tuples to one of
    /// `after`, where `None` is a working set whose count is unknown
    /// until the program runs.
    ///
    /// `None` when the change is a growth to a working set with no
    /// bound: a rewrite that would make it is not admissible and does
    /// not fire. Two unbounded working sets compare `Equal`, since one
    /// replaces the other.
    pub fn between(before: Option<u64>, after: Option<u64>) -> Option<MemoryChange> {
        match (before, after) {
            (None, None) => Some(MemoryChange::Equal),
            (Some(_), None) => None,
            (None, Some(_)) => Some(MemoryChange::Less),
            (Some(b), Some(a)) => Some(match a.cmp(&b) {
                std::cmp::Ordering::Less => MemoryChange::Less,
                std::cmp::Ordering::Equal => MemoryChange::Equal,
                std::cmp::Ordering::Greater => MemoryChange::Declared { bound: a },
            }),
        }
    }

    /// The ordering this change is on the memory dimension.
    pub fn order(self) -> Ordering {
        match self {
            MemoryChange::Less => Ordering::Less,
            MemoryChange::Equal => Ordering::Equal,
            MemoryChange::Declared { .. } => Ordering::Greater,
        }
    }
}

/// Which of the shapes a non-empty finding may carry a
/// [`ComplexityDelta`] is (comprehension_forms.md §10.10.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// Strictly less on one dimension, not more on the other.
    Improvement,
    /// Strictly less compute, for a working set declared with a bound
    /// derived at compile time.
    DeclaredTrade,
    /// Equal on both dimensions; made for the form it leaves.
    Structural,
}

impl ComplexityDelta {
    /// Strictly less compute, with `memory` as the change to the
    /// declared working sets: `Less` for less of both, `Equal` for less
    /// compute alone, and `Declared` for the trade of
    /// comprehension_forms.md §10.10.2.
    pub fn less_compute(memory: MemoryChange, rationale: &'static str) -> Self {
        Self {
            compute_order: Ordering::Less,
            memory,
            structural: false,
            rationale,
        }
    }

    /// Strictly less memory, no change to compute.
    pub fn less_memory(rationale: &'static str) -> Self {
        Self {
            compute_order: Ordering::Equal,
            memory: MemoryChange::Less,
            structural: false,
            rationale,
        }
    }

    /// A structural rewrite: no change to either dimension, made for
    /// the form it leaves.
    pub fn structural(rationale: &'static str) -> Self {
        Self {
            compute_order: Ordering::Equal,
            memory: MemoryChange::Equal,
            structural: true,
            rationale,
        }
    }

    /// No rewrite. The empty finding carries it, and no non-empty one
    /// may.
    pub fn equal() -> Self {
        Self {
            compute_order: Ordering::Equal,
            memory: MemoryChange::Equal,
            structural: false,
            rationale: "no rewrite",
        }
    }

    /// How the compute cost of the witness compares to the input's.
    pub fn compute_order(&self) -> Ordering {
        self.compute_order
    }

    /// How the declared memory of the witness compares to the input's.
    pub fn memory_order(&self) -> Ordering {
        self.memory.order()
    }

    /// The change to the declared working sets, with the bound of one
    /// that grows.
    pub fn memory(&self) -> MemoryChange {
        self.memory
    }

    /// Why the orderings hold.
    pub fn rationale(&self) -> &'static str {
        self.rationale
    }

    /// Which admitted shape this delta is, or `None` when a non-empty
    /// finding may not carry it (comprehension_forms.md §10.10.2).
    pub fn admission(&self) -> Option<Admission> {
        match (self.compute_order, self.memory) {
            (Ordering::Less, MemoryChange::Less | MemoryChange::Equal)
            | (Ordering::Equal, MemoryChange::Less) => Some(Admission::Improvement),
            (Ordering::Less, MemoryChange::Declared { .. }) => Some(Admission::DeclaredTrade),
            (Ordering::Equal, MemoryChange::Equal) if self.structural => {
                Some(Admission::Structural)
            }
            _ => None,
        }
    }

    /// Whether a non-empty finding may carry this delta.
    pub fn is_admissible(&self) -> bool {
        self.admission().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each constructor's delta is admitted as the shape it is, and the
    /// empty finding's is not.
    #[test]
    fn admission_admits_improvements_declared_trades_and_structural_rewrites() {
        use MemoryChange::{Declared, Equal, Less};
        let why = "test";
        assert_eq!(
            ComplexityDelta::less_compute(Equal, why).admission(),
            Some(Admission::Improvement)
        );
        assert_eq!(
            ComplexityDelta::less_compute(Less, why).admission(),
            Some(Admission::Improvement)
        );
        assert_eq!(
            ComplexityDelta::less_memory(why).admission(),
            Some(Admission::Improvement)
        );
        let trade = ComplexityDelta::less_compute(Declared { bound: 12 }, why);
        assert_eq!(trade.admission(), Some(Admission::DeclaredTrade));
        assert_eq!(trade.compute_order(), Ordering::Less);
        assert_eq!(trade.memory_order(), Ordering::Greater);
        assert_eq!(trade.memory(), Declared { bound: 12 });
        assert_eq!(
            ComplexityDelta::structural(why).admission(),
            Some(Admission::Structural)
        );
        assert_eq!(ComplexityDelta::equal().admission(), None);
        assert!(!ComplexityDelta::equal().is_admissible());
    }

    /// A growth to a working set with no bound is no change a rule can
    /// declare; every other pair of working sets is one.
    #[test]
    fn a_memory_change_is_declared_only_with_a_bound() {
        assert_eq!(MemoryChange::between(Some(3), None), None);
        assert_eq!(MemoryChange::between(None, None), Some(MemoryChange::Equal));
        assert_eq!(
            MemoryChange::between(None, Some(9)),
            Some(MemoryChange::Less)
        );
        assert_eq!(
            MemoryChange::between(Some(9), Some(3)),
            Some(MemoryChange::Less)
        );
        assert_eq!(
            MemoryChange::between(Some(3), Some(3)),
            Some(MemoryChange::Equal)
        );
        assert_eq!(
            MemoryChange::between(Some(3), Some(9)),
            Some(MemoryChange::Declared { bound: 9 })
        );
    }

    #[test]
    fn rule_id_round_trip_serde() {
        let r = RuleId::R5;
        let json = serde_json::to_string(&r).unwrap();
        let back: RuleId = serde_json::from_str(&json).unwrap();
        assert_eq!(r, back);
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Resource-bound checker (comprehension_forms.md §9.3).
//!
//! Given an IR `Program`, compute the closed-form peak-memory
//! bound symbolically. Per comprehension_forms.md §9.3:
//!
//! ```text
//! memory(C) ≤
//!     O(depth(C))                                 // operator stack
//!   + Σ (per-operator steady-state, see §6.2)     // O(1) for streaming ops
//!   + Σ (zip(Cycle) buffered-operand bounds)      // barrier 1
//!   + Σ (ORDER_MATERIALIZE working-set size)      // barrier 2
//!   + Σ (cartesian cache of later operands)       // §6.2
//! ```
//!
//! This checker emits a [`ResourceBound`] structure rather than
//! a single number — consumers (TUI, planner diagnostics, the
//! optimizer's bounds-improvement test) get separated terms.
//!
//! ## What a bound promises
//!
//! Each [`Bound`] is an upper bound on what the stream of its op
//! holds when the program runs: the tuples it has taken in and keeps,
//! and for an order the positions it selected. The interpreter reports
//! the other side ([`TupleStream::holdings`](super::interpreter::TupleStream::holdings)),
//! each [`Holding`](super::interpreter::Holding) naming its op, and
//! for every op `Σ holdings ≤ Σ bounds`
//! ([`ResourceBound::working_set_at`]). The suite runs programs of
//! every barrier kind and checks exactly that
//! (`tests/resource_bounds_verification.rs`).

use serde::{Deserialize, Serialize};

use super::op::{CartesianHold, Op};
use super::program::Program;
use crate::iteration::comprehension::ast::Comprehension;
use crate::iteration::comprehension::metadata::CycleOperand;
use crate::iteration::comprehension::runtime::indexed_working_sets;
use crate::iteration::comprehension::strategy::ZipMode;

/// Closed-form peak-memory estimate for an IR `Program`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceBound {
    /// Operator-stack depth term (O(depth(C))).
    pub stack_depth: usize,

    /// Sum of streaming-operator steady-state (O(1) per op
    /// above its arity). Reported as an opcode count so the
    /// caller can multiply by their per-op cost estimate. An
    /// `ORDER_MATERIALIZE`'s input is evaluated by position, not as
    /// streams, and adds no op here.
    pub streaming_op_count: usize,

    /// Per-barrier working-set bound. Each entry is one working set
    /// the program holds; the total memory cost is the sum. An
    /// `ORDER_MATERIALIZE` contributes its own selection and, at the
    /// same `op_index`, one entry for each working set the evaluation
    /// of its input holds.
    pub barriers: Vec<Bound>,
}

/// A single barrier's working-set bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bound {
    /// Which IR position the barrier sits at.
    pub op_index: usize,
    /// Symbolic description of the barrier (e.g.,
    /// `"ORDER_MATERIALIZE(halton, indexed=true, truncation=Some(50))"`).
    pub description: String,
    /// The most tuples the working set holds; for an order's
    /// selection, the most positions. `None` when nothing bounds it:
    /// the count of what it holds is known only when the program
    /// runs.
    pub working_set_size: Option<u64>,
}

impl ResourceBound {
    /// Sum the per-barrier working sets. Returns `None` when
    /// any barrier has an unbounded working set.
    pub fn total_barrier_working_set(&self) -> Option<u64> {
        let mut total: u64 = 0;
        for b in &self.barriers {
            let w = b.working_set_size?;
            total = total.saturating_add(w);
        }
        Some(total)
    }

    /// The working set declared for the op at `op_index`: the sum of
    /// the bounds there. `None` when no working set is declared for
    /// that op, `Some(None)` when one is declared without a bound, and
    /// `Some(Some(n))` when the op's stream holds at most `n` tuples.
    ///
    /// This is the figure a [`Holding`](super::interpreter::Holding)
    /// with the same `op_index` is held to.
    pub fn working_set_at(&self, op_index: usize) -> Option<Option<u64>> {
        let mut declared = self
            .barriers
            .iter()
            .filter(|b| b.op_index == op_index)
            .map(|b| b.working_set_size)
            .peekable();
        declared.peek()?;
        Some(declared.try_fold(0u64, |total, size| Some(total.saturating_add(size?))))
    }
}

/// Compute the resource bound for a program.
///
/// Every op that holds a working set contributes its bound: an
/// `ORDER_MATERIALIZE` its selection and what the evaluation of its
/// input holds, a cycle zip the operands it buffers, and a cartesian
/// the cache of its later operands when its op declares one
/// ([`CartesianHold::Cached`]).
pub fn check_bounds(program: &Program) -> ResourceBound {
    let mut bounds = ResourceBound {
        stack_depth: program.stack_depth(),
        streaming_op_count: 0,
        barriers: Vec::new(),
    };

    for (i, op) in program.ops().iter().enumerate() {
        if op.is_barrier() {
            barriers_for(i, op, &mut bounds.barriers);
        } else if !matches!(op, Op::Dispense) {
            bounds.streaming_op_count += 1;
        }
    }

    bounds
}

/// The bounds of the working sets the barrier `op` at `op_index`
/// holds, appended to `out`.
fn barriers_for(op_index: usize, op: &Op, out: &mut Vec<Bound>) {
    match op {
        Op::OrderMaterialize {
            strategy,
            truncation,
            seed,
            input_index_fn,
            input,
        } => {
            // The order is evaluated by position
            // (`runtime::evaluate_indexed`), so its working sets are
            // that evaluation's: its selection, or its samples, first,
            // then whatever the evaluation of its input holds.
            let order =
                Comprehension::order_seeded((**input).clone(), *strategy, *truncation, *seed);
            let mut sets = Vec::new();
            indexed_working_sets(&order, &mut sets);
            for (at, set) in sets.into_iter().enumerate() {
                let description = if at == 0 {
                    format!(
                        "ORDER_MATERIALIZE({}, indexed={}, truncation={truncation:?})",
                        strategy.as_str(),
                        input_index_fn.is_some()
                    )
                } else {
                    format!("{} under ORDER_MATERIALIZE", set.what)
                };
                out.push(Bound {
                    op_index,
                    description,
                    working_set_size: set.bound,
                });
            }
        }
        Op::Zip {
            n,
            mode: ZipMode::Cycle,
            operands,
        } => {
            // zip(Cycle) buffers the operands its plan marks buffered;
            // the working set is their bounds summed. A zip without a
            // plan, or with a buffered operand of unknown count, has
            // no bound at this layer.
            let mut total: Option<u64> = (!operands.is_empty()).then_some(0);
            for operand in operands {
                if let CycleOperand::Buffered { bound } = operand {
                    total = match (total, bound) {
                        (Some(t), Some(b)) => Some(t.saturating_add(*b)),
                        _ => None,
                    };
                }
            }
            out.push(Bound {
                op_index,
                description: format!("ZIP(Cycle, {n})"),
                working_set_size: total,
            });
        }
        Op::Cartesian {
            n,
            hold: CartesianHold::Cached { bound },
        } => out.push(Bound {
            op_index,
            description: format!("CARTESIAN({n}, cached)"),
            working_set_size: *bound,
        }),
        _ => unreachable!("non-barrier op classified as barrier"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::source::{LiteralValue, Source};
    use crate::iteration::comprehension::strategy::StrategyName;
    use crate::iteration::comprehension::validate::{Mode, validate};

    /// The program of `ast`, validated first, as every program
    /// compiled from a tree is.
    fn program_of(ast: &Comprehension) -> Program {
        crate::iteration::comprehension::ir::compile(&validate(ast, Mode::Permissive).unwrap())
    }

    fn push_clause(name: &str) -> Op {
        Op::PushClause {
            name: name.into(),
            source: Source::Literal { values: vec![] },
        }
    }

    fn clause(name: &str, vs: &[i64]) -> Comprehension {
        Comprehension::clause(
            name,
            Source::Literal {
                values: vs.iter().map(|n| LiteralValue::Int(*n)).collect(),
            },
        )
    }

    #[test]
    fn empty_program_has_zero_bounds() {
        let p = Program::new(vec![]);
        let b = check_bounds(&p);
        assert_eq!(b.stack_depth, 0);
        assert_eq!(b.streaming_op_count, 0);
        assert!(b.barriers.is_empty());
    }

    #[test]
    fn streaming_program_has_no_barriers() {
        let p = Program::new(vec![
            push_clause("a"),
            push_clause("b"),
            Op::Cartesian {
                n: 2,
                hold: CartesianHold::Positional,
            },
            Op::Filter {
                predicate: "true".into(),
            },
            Op::Dispense,
        ]);
        let b = check_bounds(&p);
        assert_eq!(b.stack_depth, 2);
        assert!(b.barriers.is_empty());
        assert_eq!(b.streaming_op_count, 4); // push, push, cartesian, filter (dispense excluded)
        assert_eq!(b.working_set_at(2), None);
    }

    /// An order's bound is the most its selection holds: its own
    /// count, the truncation or the input's count, whichever is less.
    #[test]
    fn order_materialize_reports_its_selection() {
        let ks: Vec<i64> = (0..80).collect();
        let truncated = Comprehension::order(clause("k", &ks), StrategyName::Halton, Some(50));
        let b = check_bounds(&program_of(&truncated));
        assert_eq!(b.barriers.len(), 1);
        assert_eq!(b.barriers[0].working_set_size, Some(50));
        assert_eq!(b.total_barrier_working_set(), Some(50));
        assert_eq!(b.working_set_at(0), Some(Some(50)));

        let short = Comprehension::order(clause("k", &[1, 2, 3]), StrategyName::Halton, Some(50));
        let b = check_bounds(&program_of(&short));
        assert_eq!(b.barriers[0].working_set_size, Some(3));

        let whole = Comprehension::order(clause("k", &ks), StrategyName::Shuffle, None);
        let b = check_bounds(&program_of(&whole));
        assert_eq!(b.barriers[0].working_set_size, Some(80));
    }

    /// An order over a filter ranks the survivors (§5 V5): the op
    /// declares the selection of survivors, at most the truncation, and
    /// nothing for the survivors themselves, which the evaluation does
    /// not hold. An order over an order declares both selections at
    /// the one op.
    #[test]
    fn an_order_declares_what_its_evaluation_holds() {
        let ks: Vec<i64> = (0..20).collect();
        let ranked = Comprehension::order(
            Comprehension::filter(clause("k", &ks), "{k} > 4"),
            StrategyName::Shuffle,
            Some(6),
        );
        let b = check_bounds(&program_of(&ranked));
        assert_eq!(b.barriers.len(), 1, "{:?}", b.barriers);
        assert_eq!(b.working_set_at(0), Some(Some(6)));

        let chain = Comprehension::order(
            Comprehension::order(clause("k", &ks), StrategyName::Shuffle, Some(9)),
            StrategyName::Halton,
            Some(6),
        );
        let b = check_bounds(&program_of(&chain));
        let sizes: Vec<Option<u64>> = b.barriers.iter().map(|x| x.working_set_size).collect();
        assert_eq!(sizes, vec![Some(6), Some(9)]);
        assert!(b.barriers.iter().all(|x| x.op_index == 0));
        assert!(
            b.barriers[1]
                .description
                .contains("under ORDER_MATERIALIZE")
        );
        assert_eq!(b.working_set_at(0), Some(Some(15)));
    }

    #[test]
    fn zip_cycle_without_a_plan_reports_an_unknown_size() {
        let p = Program::new(vec![
            push_clause("a"),
            push_clause("b"),
            Op::Zip {
                n: 2,
                mode: ZipMode::Cycle,
                operands: Vec::new(),
            },
            Op::Dispense,
        ]);
        let b = check_bounds(&p);
        assert_eq!(b.barriers.len(), 1);
        assert!(b.barriers[0].working_set_size.is_none());
        assert!(b.total_barrier_working_set().is_none());
        assert_eq!(b.working_set_at(2), Some(None));
    }

    #[test]
    fn zip_cycle_sums_its_buffered_operands() {
        let p = Program::new(vec![
            push_clause("a"),
            push_clause("b"),
            push_clause("c"),
            Op::Zip {
                n: 3,
                mode: ZipMode::Cycle,
                operands: vec![
                    CycleOperand::Streamed,
                    CycleOperand::Buffered { bound: Some(4) },
                    CycleOperand::Indexed,
                ],
            },
            Op::Dispense,
        ]);
        let b = check_bounds(&p);
        assert_eq!(b.barriers.len(), 1);
        assert_eq!(b.barriers[0].working_set_size, Some(4));
    }

    /// A cartesian that caches its later operands declares the cache
    /// and is counted as a barrier, not a streaming op; one that reads
    /// by position declares nothing.
    #[test]
    fn a_cached_cartesian_reports_its_cache() {
        let kept = Comprehension::filter(clause("b", &[1, 2, 3]), "{b} > 0");
        let cached = Comprehension::cartesian(vec![clause("a", &[1, 2]), kept]);
        let program = program_of(&cached);
        let b = check_bounds(&program);
        let at = program.len() - 2;
        assert_eq!(b.barriers.len(), 1, "{:?}", b.barriers);
        assert_eq!(b.barriers[0].op_index, at);
        assert_eq!(b.barriers[0].working_set_size, Some(3));
        assert!(b.barriers[0].description.contains("CARTESIAN"));
        // push a, push b, filter.
        assert_eq!(b.streaming_op_count, 3);

        let positional =
            Comprehension::cartesian(vec![clause("a", &[1, 2]), clause("b", &[1, 2, 3])]);
        assert!(check_bounds(&program_of(&positional)).barriers.is_empty());
    }

    #[test]
    fn multiple_barriers_sum() {
        let ks: Vec<i64> = (0..40).collect();
        let ast = Comprehension::cartesian(vec![
            Comprehension::order(clause("a", &ks), StrategyName::Halton, Some(10)),
            Comprehension::order(clause("b", &ks), StrategyName::Shuffle, Some(20)),
        ]);
        let b = check_bounds(&program_of(&ast));
        assert_eq!(b.barriers.len(), 2);
        assert_eq!(b.total_barrier_working_set(), Some(30));
    }
}

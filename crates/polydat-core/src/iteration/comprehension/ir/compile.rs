// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! AST → IR compiler — comprehension_forms.md §9.1.
//!
//! Bottom-up tree walk: each AST node emits its children's IR
//! sequences in left-to-right order, then its own operator(s).
//! `cartesian` / `zip` / `union` use N-arity opcodes; `filter`
//! and `order(Lex, _)` use unary wrappers. The terminal
//! `Dispense` is appended at the end.
//!
//! `order(Lex, _)` compiles to `Op::OrderStreaming` (R1). A
//! non-`Lex` order compiles to one `Op::OrderMaterialize` holding
//! its input, which the interpreter evaluates as a traversal does:
//! R2 over an index-addressable input, the survivors' ranking over a
//! filter, sampling over a continuous space. No IR is emitted for
//! that input.
//!
//! The compiler also decides what each op holds, so that the op
//! declares it: a cycle zip's operand plan, and whether a cartesian
//! reads its operands by position or caches the ones after the first
//! ([`CartesianHold`]), from what it knows of the stream each operand
//! compiles to (`StreamShape`).

use crate::iteration::comprehension::ast::Comprehension;
use crate::iteration::comprehension::metadata::{cycle_length, cycle_operands};
use crate::iteration::comprehension::runtime::count_bound;
use crate::iteration::comprehension::strategy::{StrategyName, ZipMode};
use crate::iteration::comprehension::validate::Validated;

use super::interpreter::clause_stream_len;
use super::op::{CartesianHold, Op, OrderStreamingKind};
use super::program::Program;

/// Compile a validated AST to a `Program`. The result is
/// ready for execution by [`super::interpreter::interpret`].
///
/// The argument is the proof that
/// [`validate`](crate::iteration::comprehension::validate()) accepted
/// the tree (comprehension_forms.md §9.6), which is why this function
/// cannot fail (§9.4 item 1) and why no program exists for a tree no
/// validation judged. Per §9.4 and §10.6 a surface compiles the
/// optimized tree ([`Validated::optimized`]). Compiling the tree as
/// written is well-defined, and is what the optimizer's equivalence
/// tests compare against: an `ORDER_MATERIALIZE` evaluates its input
/// by position either way, so the tree as written costs more work, not
/// a larger order working set (§12 item 5).
pub fn compile(ast: &Validated) -> Program {
    compile_tree(ast.tree())
}

/// The program of `ast`.
fn compile_tree(ast: &Comprehension) -> Program {
    let mut ops = Vec::new();
    emit(ast, &mut ops);
    ops.push(Op::Dispense);
    Program::new(ops)
}

/// What the compiler knows of the stream a subtree compiles to.
struct StreamShape {
    /// The most tuples the stream dispenses; `None` when nothing
    /// bounds it.
    bound: Option<u64>,
    /// Whether `bound` is the count, not only a bound on it.
    exact: bool,
    /// Whether the stream is sure to answer the tuple at a position
    /// ([`TupleStream::indexed_len`](super::interpreter::TupleStream::indexed_len)).
    /// A non-`Lex` order's stream does once it has evaluated, and one
    /// that fails to evaluate ends its consumer with that error.
    positional: bool,
}

/// The shape of the stream `c` compiles to, following what each
/// stream of the interpreter answers for its length.
fn stream_shape(c: &Comprehension) -> StreamShape {
    match c {
        Comprehension::Clause { source, .. } => StreamShape {
            bound: Some(clause_stream_len(source)),
            exact: true,
            positional: true,
        },
        Comprehension::Cartesian { children } => {
            let shapes: Vec<StreamShape> = children.iter().map(stream_shape).collect();
            let bounds: Option<Vec<u64>> = shapes.iter().map(|s| s.bound).collect();
            // The product as the stream computes it: it fits when
            // every partial product does.
            let fits = bounds
                .as_ref()
                .and_then(|b| b.iter().try_fold(1u64, |acc, n| acc.checked_mul(*n)))
                .is_some();
            let bound = if children.is_empty() || shapes.iter().any(|s| s.bound == Some(0)) {
                Some(0)
            } else {
                bounds.map(|b| b.iter().fold(1u64, |acc, n| acc.saturating_mul(*n)))
            };
            StreamShape {
                bound,
                exact: shapes.iter().all(|s| s.exact),
                positional: !children.is_empty() && shapes.iter().all(|s| s.positional) && fits,
            }
        }
        Comprehension::Zip { children, mode } => {
            let shapes: Vec<StreamShape> = children.iter().map(stream_shape).collect();
            let known: Vec<u64> = shapes.iter().filter_map(|s| s.bound).collect();
            let all_known = known.len() == shapes.len();
            let exact = shapes.iter().all(|s| s.exact);
            let bound = match mode {
                // Lockstep ends with its shortest operand.
                ZipMode::Strict | ZipMode::Truncate => known.iter().copied().min(),
                ZipMode::Cycle if known.contains(&0) => Some(0),
                ZipMode::Cycle => all_known.then(|| cycle_length(&known)),
            };
            // A strict zip is addressed only when its operands are as
            // long as each other, which only exact counts show.
            let lengths_agree = match mode {
                ZipMode::Strict => exact && all_known && known.iter().all(|n| *n == known[0]),
                ZipMode::Truncate | ZipMode::Cycle => true,
            };
            StreamShape {
                bound,
                exact,
                positional: !children.is_empty()
                    && shapes.iter().all(|s| s.positional)
                    && lengths_agree,
            }
        }
        Comprehension::Union { children } => {
            let shapes: Vec<StreamShape> = children.iter().map(stream_shape).collect();
            let bound = shapes
                .iter()
                .try_fold(0u64, |acc, s| acc.checked_add(s.bound?));
            StreamShape {
                bound,
                exact: shapes.iter().all(|s| s.exact),
                positional: shapes.iter().all(|s| s.positional) && bound.is_some(),
            }
        }
        Comprehension::Filter { child, .. } => StreamShape {
            bound: stream_shape(child).bound,
            exact: false,
            positional: false,
        },
        Comprehension::Order {
            child,
            strategy: StrategyName::Lex,
            truncation,
            ..
        } => {
            let inner = stream_shape(child);
            StreamShape {
                bound: match (inner.bound, *truncation) {
                    (Some(n), Some(t)) => Some(n.min(t)),
                    (bound, cap) => bound.or(cap),
                },
                exact: inner.exact,
                positional: inner.positional,
            }
        }
        Comprehension::Order { .. } => StreamShape {
            bound: count_bound(c),
            exact: false,
            positional: true,
        },
    }
}

/// How the cartesian of `children` holds the operands after its first:
/// by position when every operand's stream is sure to be addressed and
/// the product fits a position, and otherwise in a cache bounded by
/// the sum of those operands' tuple counts.
///
/// The optimizer asks it too, for the working set a rewrite that
/// reshapes a cartesian's operands makes it declare (R0b, R5).
pub(in crate::iteration::comprehension) fn cartesian_hold(
    children: &[Comprehension],
) -> CartesianHold {
    let shapes: Vec<StreamShape> = children.iter().map(stream_shape).collect();
    let fits = shapes
        .iter()
        .try_fold(1u64, |acc, s| acc.checked_mul(s.bound?))
        .is_some();
    if !shapes.is_empty() && shapes.iter().all(|s| s.positional) && fits {
        return CartesianHold::Positional;
    }
    CartesianHold::Cached {
        bound: shapes
            .iter()
            .skip(1)
            .try_fold(0u64, |acc, s| Some(acc.saturating_add(s.bound?))),
    }
}

/// Recursive emit walker.
fn emit(ast: &Comprehension, ops: &mut Vec<Op>) {
    match ast {
        Comprehension::Clause { name, source } => {
            ops.push(Op::PushClause {
                name: name.clone(),
                source: source.clone(),
            });
        }
        Comprehension::Cartesian { children } => {
            for child in children {
                emit(child, ops);
            }
            ops.push(Op::Cartesian {
                n: children.len(),
                hold: cartesian_hold(children),
            });
        }
        Comprehension::Zip { children, mode } => {
            for child in children {
                emit(child, ops);
            }
            let operands = match mode {
                ZipMode::Cycle => cycle_operands(
                    &children
                        .iter()
                        .map(Comprehension::metadata)
                        .collect::<Vec<_>>(),
                ),
                ZipMode::Strict | ZipMode::Truncate => Vec::new(),
            };
            ops.push(Op::Zip {
                n: children.len(),
                mode: *mode,
                operands,
            });
        }
        Comprehension::Union { children } => {
            for child in children {
                emit(child, ops);
            }
            ops.push(Op::Union { n: children.len() });
        }
        Comprehension::Filter { child, predicate } => {
            emit(child, ops);
            ops.push(Op::Filter {
                predicate: predicate.clone(),
            });
        }
        Comprehension::Order {
            child,
            strategy,
            truncation,
            seed,
        } => {
            if matches!(strategy, StrategyName::Lex) {
                emit(child, ops);
                ops.push(Op::OrderStreaming {
                    kind: OrderStreamingKind::Lex,
                    truncation: *truncation,
                });
            } else {
                ops.push(Op::OrderMaterialize {
                    strategy: *strategy,
                    truncation: *truncation,
                    seed: *seed,
                    input_index_fn: child.metadata().index_addressable,
                    input: child.clone(),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::source::{LiteralValue, Source};
    use crate::iteration::comprehension::validate::{Mode, validate};

    fn clause(name: &str, vs: &[i64]) -> Comprehension {
        Comprehension::clause(
            name,
            Source::Literal {
                values: vs.iter().map(|n| LiteralValue::Int(*n)).collect(),
            },
        )
    }

    /// The program of `ast`, validated first, as every caller of
    /// [`compile`] must.
    fn compiled(ast: &Comprehension) -> Program {
        compile(&validate(ast, Mode::Permissive).unwrap())
    }

    fn hold_of(ast: &Comprehension) -> CartesianHold {
        compiled(ast)
            .ops()
            .iter()
            .rev()
            .find_map(|op| match op {
                Op::Cartesian { hold, .. } => Some(*hold),
                _ => None,
            })
            .expect("a cartesian op")
    }

    /// A cartesian over operands addressed by position holds nothing;
    /// one with an operand that only streams caches the operands after
    /// its first, bounded by their counts.
    #[test]
    fn a_cartesian_declares_how_it_holds_its_later_operands() {
        let kept = |name: &str, vs: &[i64]| {
            Comprehension::filter(clause(name, vs), format!("{{{name}}} > -1000"))
        };
        let a = || clause("a", &[1, 2, 3]);
        let positional = [
            Comprehension::cartesian(vec![a(), clause("b", &[1, 2])]),
            Comprehension::cartesian(vec![
                a(),
                Comprehension::union(vec![clause("b", &[1]), clause("b", &[2, 3])]),
                Comprehension::zip(
                    vec![clause("c", &[1, 2]), clause("d", &[3, 4])],
                    ZipMode::Strict,
                ),
            ]),
            Comprehension::cartesian(vec![
                a(),
                Comprehension::order(clause("b", &[1, 2, 3, 4]), StrategyName::Shuffle, Some(2)),
            ]),
        ];
        for ast in &positional {
            assert_eq!(hold_of(ast), CartesianHold::Positional, "{ast:?}");
        }
        // A filter in any position makes the stream cache the operands
        // after the first: `b` and `c` here, 2 + 4 tuples at most.
        for at in 0..3 {
            let mut children = vec![a(), clause("b", &[1, 2]), clause("c", &[1, 2, 3, 4])];
            children[at] = match at {
                0 => kept("a", &[1, 2, 3]),
                1 => kept("b", &[1, 2]),
                _ => kept("c", &[1, 2, 3, 4]),
            };
            assert_eq!(
                hold_of(&Comprehension::cartesian(children)),
                CartesianHold::Cached { bound: Some(6) },
                "filter at {at}"
            );
        }
        // A product too large for a position is not addressed.
        let wide = |name: &str| {
            Comprehension::clause(
                name,
                Source::IntRange {
                    lo: 0,
                    hi: 1 << 40,
                    step: 1,
                },
            )
        };
        assert_eq!(
            hold_of(&Comprehension::cartesian(vec![wide("a"), wide("b")])),
            CartesianHold::Cached {
                bound: Some(1 << 40)
            }
        );
    }

    #[test]
    fn compile_single_clause_emits_3_opcodes() {
        let ast = clause("k", &[1, 2, 3]);
        let prog = compiled(&ast);
        assert_eq!(prog.len(), 2);
        // [PUSH_CLAUSE, DISPENSE]
        assert!(matches!(prog.ops()[0], Op::PushClause { .. }));
        assert!(matches!(prog.ops()[1], Op::Dispense));
    }

    #[test]
    fn compile_cartesian_emits_children_then_combinator() {
        let ast = Comprehension::cartesian(vec![clause("a", &[1, 2]), clause("b", &[10, 20])]);
        let prog = compiled(&ast);
        // [PUSH a, PUSH b, CARTESIAN(2), DISPENSE]
        assert_eq!(prog.len(), 4);
        match &prog.ops()[2] {
            Op::Cartesian {
                n: 2,
                hold: CartesianHold::Positional,
            } => {}
            other => panic!("expected Cartesian(2), got {other:?}"),
        }
    }

    #[test]
    fn compile_order_lex_emits_streaming() {
        let inner = clause("k", &[1, 2, 3]);
        let ast = Comprehension::order(inner, StrategyName::Lex, Some(2));
        let prog = compiled(&ast);
        // [PUSH, ORDER_STREAMING(Lex, Some(2)), DISPENSE]
        assert!(matches!(
            prog.ops()[1],
            Op::OrderStreaming {
                kind: OrderStreamingKind::Lex,
                truncation: Some(2)
            }
        ));
    }

    #[test]
    fn compile_order_halton_emits_materialize_indexed() {
        // halton over a cartesian (index-addressable) → R2 fires.
        let cart = Comprehension::cartesian(vec![clause("a", &[1, 2, 3]), clause("b", &[10, 20])]);
        let ast = Comprehension::order(cart, StrategyName::Halton, Some(3));
        let prog = compiled(&ast);
        let last_non_dispense = &prog.ops()[prog.len() - 2];
        match last_non_dispense {
            Op::OrderMaterialize {
                strategy: StrategyName::Halton,
                truncation: Some(3),
                input_index_fn: Some(_),
                ..
            } => {}
            other => panic!("expected OrderMaterialize indexed, got {other:?}"),
        }
    }

    #[test]
    fn compile_order_halton_over_filter_is_naive() {
        // Filter destroys index addressability → R2 does NOT
        // fire → the op carries no index function.
        let cart = Comprehension::cartesian(vec![clause("a", &[1, 2, 3]), clause("b", &[10, 20])]);
        let filtered = Comprehension::filter(cart, "{a} > 0");
        let ast = Comprehension::order(filtered, StrategyName::Halton, Some(2));
        let prog = compiled(&ast);
        let order_op = prog
            .ops()
            .iter()
            .find(|op| matches!(op, Op::OrderMaterialize { .. }))
            .unwrap();
        assert!(matches!(
            order_op,
            Op::OrderMaterialize {
                input_index_fn: None,
                ..
            }
        ));
    }

    #[test]
    fn compile_zip_emits_zip_with_mode() {
        let ast = Comprehension::zip(
            vec![clause("x", &[1, 2, 3]), clause("y", &[10, 20, 30])],
            ZipMode::Strict,
        );
        let prog = compiled(&ast);
        assert!(matches!(
            prog.ops()[2],
            Op::Zip {
                n: 2,
                mode: ZipMode::Strict,
                ..
            }
        ));
    }

    /// A cycle zip carries its operands' plan: addressable operands
    /// are indexed, and of the rest the largest streams.
    #[test]
    fn compile_zip_cycle_carries_the_operand_plan() {
        use crate::iteration::comprehension::metadata::CycleOperand;
        let ast = Comprehension::zip(
            vec![
                clause("x", &[1, 2, 3]),
                Comprehension::filter(clause("y", &[1, 2]), "{y} > 0"),
                Comprehension::filter(clause("z", &[1, 2, 3, 4]), "{z} > 0"),
            ],
            ZipMode::Cycle,
        );
        let prog = compiled(&ast);
        let plan = prog.ops().iter().find_map(|op| match op {
            Op::Zip { operands, .. } => Some(operands.clone()),
            _ => None,
        });
        assert_eq!(
            plan,
            Some(vec![
                CycleOperand::Indexed,
                CycleOperand::Buffered { bound: Some(2) },
                CycleOperand::Streamed,
            ])
        );
    }

    #[test]
    fn compile_terminates_with_dispense() {
        let ast = clause("k", &[1]);
        let prog = compiled(&ast);
        assert!(matches!(prog.ops().last(), Some(Op::Dispense)));
    }

    /// An order's authored seed compiles into its materialize op.
    #[test]
    fn compile_carries_the_authored_seed() {
        let ast = Comprehension::order_seeded(
            clause("k", &[1, 2, 3, 4]),
            StrategyName::Shuffle,
            Some(2),
            Some(42),
        );
        let prog = compiled(&ast);
        assert!(
            prog.ops().iter().any(|op| matches!(
                op,
                Op::OrderMaterialize {
                    strategy: StrategyName::Shuffle,
                    truncation: Some(2),
                    seed: Some(42),
                    ..
                }
            )),
            "{:?}",
            prog.ops()
        );
    }
}

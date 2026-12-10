// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! §9.3 resource-bound checker verification.
//!
//! Two things are held here:
//!
//!   1. The bound checker's output describes the right kind of bound:
//!      no barrier for a streaming program, and an entry for each
//!      working set a program holds (an order's selection, a cycle
//!      zip's buffered operands, a cartesian's cache).
//!   2. Each declared working set against what execution holds
//!      (comprehension_forms.md §9.8). A program is run to its end and
//!      its stream is asked what it holds
//!      (`TupleStream::holdings`); every op that holds a tuple must
//!      have declared a working set (`ResourceBound::working_set_at`),
//!      with a bound, and hold no more than it. This is done for every
//!      barrier kind, and over compositions of them.

use polydat::iteration::comprehension::ast::Comprehension;
use polydat::iteration::comprehension::cardinality::{Interval, ProductMeasure};
use polydat::iteration::comprehension::ir::{
    CartesianHold, Holding, HoldingKind, Op, Program, ResourceBound, check_bounds, compile,
    interpret,
};
use polydat::iteration::comprehension::source::{LiteralValue, Source};
use polydat::iteration::comprehension::strategy::{StrategyName, ZipMode};
use polydat::iteration::comprehension::validate::{Mode, validate};

fn clause(name: &str, vs: &[i64]) -> Comprehension {
    Comprehension::clause(
        name,
        Source::Literal {
            values: vs.iter().map(|n| LiteralValue::Int(*n)).collect(),
        },
    )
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

/// `name` over `0..n`, keeping the values above `above`: a stream that
/// only dispenses in order, with `n - above - 1` tuples.
fn kept(name: &str, n: i64, above: i64) -> Comprehension {
    Comprehension::filter(range(name, n), format!("{{{name}}} > {above}"))
}

fn unit(name: &str) -> Comprehension {
    Comprehension::clause(
        name,
        Source::ContinuousInterval {
            interval: Interval::closed(0.0, 1.0),
            measure: ProductMeasure::Uniform,
        },
    )
}

/// The program a surface compiles for `ast`: validated, optimized,
/// compiled.
fn program_of(ast: &Comprehension) -> Program {
    compile(
        &validate(ast, Mode::Permissive)
            .unwrap_or_else(|e| panic!("{ast:?}: {e}"))
            .optimized(),
    )
}

fn bounds_for(ast: Comprehension) -> ResourceBound {
    check_bounds(&program_of(&ast))
}

/// What running a program found.
struct Ran {
    declared: ResourceBound,
    held: Vec<Holding>,
    tuples: usize,
}

impl Ran {
    /// The tuples held in working sets of `kind`.
    fn held_in(&self, kind: HoldingKind) -> u64 {
        self.held
            .iter()
            .filter(|h| h.kind == kind)
            .map(|h| h.tuples)
            .sum()
    }
}

/// Assert every op that holds a tuple declared a working set, with a
/// bound, and holds no more than it.
fn assert_within(declared: &ResourceBound, held: &[Holding], what: &dyn std::fmt::Debug) {
    let mut ops: Vec<usize> = held.iter().map(|h| h.op_index).collect();
    ops.sort_unstable();
    ops.dedup();
    for op in ops {
        let holds: u64 = held
            .iter()
            .filter(|h| h.op_index == op)
            .map(|h| h.tuples)
            .sum();
        match declared.working_set_at(op) {
            None => panic!(
                "op {op} holds {holds} tuples and declares no working set, for {what:?}: \
                 held {held:?}, declared {:?}",
                declared.barriers
            ),
            Some(None) => panic!(
                "op {op} holds {holds} tuples under a working set with no bound, for {what:?}"
            ),
            Some(Some(bound)) => assert!(
                holds <= bound,
                "op {op} holds {holds} tuples and declares at most {bound}, for {what:?}: \
                 held {held:?}, declared {:?}",
                declared.barriers
            ),
        }
    }
}

/// Run the program of `ast` to its end and hold what it holds to what
/// it declared, before the first pull, at the end, and after a replay.
fn run(ast: &Comprehension) -> Ran {
    let program = program_of(ast);
    let declared = check_bounds(&program);
    let mut stream = interpret(&program);
    let mut held = Vec::new();
    stream.holdings(&mut held);
    assert!(held.is_empty(), "held before the first pull: {held:?}");
    let mut tuples = 0;
    while stream
        .advance()
        .unwrap_or_else(|e| panic!("{ast:?}: {e}"))
        .is_some()
    {
        tuples += 1;
        // Nothing is held past its bound on the way, either.
        if tuples <= 3 {
            let mut now = Vec::new();
            stream.holdings(&mut now);
            assert_within(&declared, &now, ast);
        }
    }
    stream.holdings(&mut held);
    assert_within(&declared, &held, ast);
    // A replay dispenses the same tuples from what is already held.
    stream.rewind();
    let mut again = 0;
    while stream.advance().unwrap().is_some() {
        again += 1;
    }
    assert_eq!(again, tuples, "{ast:?}");
    let mut after = Vec::new();
    stream.holdings(&mut after);
    assert_eq!(after, held, "a replay changed what is held, for {ast:?}");
    Ran {
        declared,
        held,
        tuples,
    }
}

// ---- Streaming programs have no barriers ----

#[test]
fn cartesian_only_has_no_barriers() {
    let ast = Comprehension::cartesian(vec![clause("a", &[1, 2, 3]), clause("b", &[10, 20])]);
    let b = bounds_for(ast);
    assert!(b.barriers.is_empty());
    assert_eq!(b.total_barrier_working_set(), Some(0));
}

#[test]
fn union_only_has_no_barriers() {
    let ast = Comprehension::union(vec![clause("k", &[1, 2]), clause("k", &[10, 20])]);
    let b = bounds_for(ast);
    assert!(b.barriers.is_empty());
}

#[test]
fn zip_strict_has_no_barriers() {
    let ast = Comprehension::zip(
        vec![clause("a", &[1, 2, 3]), clause("b", &[10, 20, 30])],
        ZipMode::Strict,
    );
    let b = bounds_for(ast);
    assert!(b.barriers.is_empty());
}

#[test]
fn filter_streams() {
    let ast = Comprehension::filter(clause("k", &[1, 2, 3, 4, 5]), "true");
    let b = bounds_for(ast);
    assert!(b.barriers.is_empty());
}

#[test]
fn order_lex_streams() {
    let ast = Comprehension::order(clause("k", &[1, 2, 3]), StrategyName::Lex, Some(2));
    let b = bounds_for(ast);
    // Lex compiles to OrderStreaming — not a barrier.
    assert!(b.barriers.is_empty());
}

// ---- Materializing programs have barriers ----

#[test]
fn order_halton_has_barrier_sized_by_truncation() {
    let ast = Comprehension::order(
        Comprehension::cartesian(vec![clause("a", &[1, 2, 3]), clause("b", &[10, 20])]),
        StrategyName::Halton,
        Some(4),
    );
    let b = bounds_for(ast);
    assert_eq!(b.barriers.len(), 1);
    assert_eq!(b.barriers[0].working_set_size, Some(4));
    assert!(b.barriers[0].description.to_lowercase().contains("halton"));
}

#[test]
fn order_shuffle_has_barrier_sized_by_truncation() {
    let ast = Comprehension::order(
        clause("k", &[1, 2, 3, 4, 5]),
        StrategyName::Shuffle,
        Some(3),
    );
    let b = bounds_for(ast);
    assert_eq!(b.barriers.len(), 1);
    assert_eq!(b.barriers[0].working_set_size, Some(3));
}

/// A truncation past the input bounds nothing the input does not: the
/// selection is no longer than the input.
#[test]
fn an_order_is_bounded_by_its_input_when_that_is_less() {
    let ast = Comprehension::order(clause("k", &[1, 2, 3]), StrategyName::Shuffle, Some(50));
    assert_eq!(bounds_for(ast).barriers[0].working_set_size, Some(3));
    let whole = Comprehension::order(clause("k", &[1, 2, 3, 4]), StrategyName::Shuffle, None);
    assert_eq!(bounds_for(whole).barriers[0].working_set_size, Some(4));
}

#[test]
fn zip_cycle_over_addressable_operands_has_no_barrier() {
    // Cycling reads the shorter operand at `i mod 3`.
    let ast = Comprehension::zip(
        vec![
            clause("k", &[1, 2, 3, 4, 5]),
            clause("color", &[100, 200, 300]),
        ],
        ZipMode::Cycle,
    );
    let b = bounds_for(ast);
    assert!(b.barriers.is_empty());
}

#[test]
fn zip_cycle_buffers_its_shorter_unaddressable_operands() {
    // The longest operand that is not addressable streams; the other
    // is buffered, and the addressable one is indexed.
    let ast = Comprehension::zip(
        vec![
            Comprehension::filter(clause("k", &[1, 2, 3, 4, 5]), "{k} > 0"),
            Comprehension::filter(clause("color", &[100, 200, 300]), "{color} > 0"),
            clause("size", &[1, 2]),
        ],
        ZipMode::Cycle,
    );
    let b = bounds_for(ast);
    assert_eq!(b.barriers.len(), 1);
    assert_eq!(b.barriers[0].working_set_size, Some(3));
}

#[test]
fn two_orders_two_barriers() {
    let ast = Comprehension::order(
        Comprehension::order(
            clause("k", &[1, 2, 3, 4, 5]),
            StrategyName::Shuffle,
            Some(3),
        ),
        StrategyName::Halton,
        Some(2),
    );
    let b = bounds_for(ast);
    // The inner order truncates, so the outer one orders its selection
    // (comprehension_forms.md §7.4 O2) and both orders are barriers.
    assert_eq!(b.barriers.len(), 2);
    // total = 3 (inner) + 2 (outer)
    assert_eq!(b.total_barrier_working_set(), Some(5));
}

#[test]
fn an_order_reads_through_an_untruncated_inner_order_one_barrier() {
    // Halton selects from the shape, so its evaluation reads through
    // the untruncated shuffle under it (comprehension_forms.md §7.4 O1):
    // only the outer order's selection is held.
    let ast = Comprehension::order(
        Comprehension::order(clause("k", &[1, 2, 3, 4, 5]), StrategyName::Shuffle, None),
        StrategyName::Halton,
        Some(2),
    );
    let b = bounds_for(ast);
    assert_eq!(b.barriers.len(), 1);
    assert_eq!(b.barriers[0].working_set_size, Some(2));
}

/// A cartesian with an operand that only streams caches the operands
/// after its first, and declares the cache: the sum of their counts.
#[test]
fn a_cartesian_over_an_unaddressable_operand_declares_its_cache() {
    let ast = Comprehension::cartesian(vec![
        clause("a", &[1, 2, 3]),
        kept("b", 5, 1),
        clause("c", &[7, 8]),
    ]);
    let program = program_of(&ast);
    let at = program.len() - 2;
    assert!(matches!(
        program.ops()[at],
        Op::Cartesian {
            n: 3,
            hold: CartesianHold::Cached { bound: Some(7) }
        }
    ));
    assert!(program.ops()[at].is_barrier());
    let b = check_bounds(&program);
    assert_eq!(b.barriers.len(), 1);
    assert_eq!(b.barriers[0].op_index, at);
    assert_eq!(b.barriers[0].working_set_size, Some(7));
    assert_eq!(b.working_set_at(at), Some(Some(7)));
    assert_eq!(b.working_set_at(0), None);
}

// ---- Stack depth tracking ----

#[test]
fn stack_depth_grows_with_combinator_arity() {
    let ast = Comprehension::cartesian(vec![
        clause("a", &[1]),
        clause("b", &[2]),
        clause("c", &[3]),
        clause("d", &[4]),
    ]);
    let b = bounds_for(ast);
    // 4 PushClause ops → max depth 4 right before CARTESIAN(4)
    // pops them.
    assert!(b.stack_depth >= 4);
}

#[test]
fn streaming_op_count_excludes_dispense() {
    let ast = Comprehension::cartesian(vec![clause("a", &[1]), clause("b", &[2])]);
    let b = bounds_for(ast);
    // Ops: PUSH(a), PUSH(b), CARTESIAN, [DISPENSE].
    // streaming_op_count = 3 (dispense excluded).
    assert_eq!(b.streaming_op_count, 3);
}

// ---- What execution holds, against what is declared ----

const STRATEGIES: [StrategyName; 9] = [
    StrategyName::ReverseLex,
    StrategyName::Shuffle,
    StrategyName::Halton,
    StrategyName::Sobol,
    StrategyName::Lhs,
    StrategyName::Extrema,
    StrategyName::Shells,
    StrategyName::Diagonal,
    StrategyName::Antidiagonal,
];

/// A streaming program holds nothing when it runs.
#[test]
fn a_streaming_program_holds_nothing() {
    let shapes = [
        Comprehension::cartesian(vec![range("a", 4), clause("b", &[1, 2])]),
        Comprehension::union(vec![range("k", 3), clause("k", &[10, 20])]),
        Comprehension::zip(vec![range("a", 3), range("b", 3)], ZipMode::Strict),
        Comprehension::zip(vec![range("a", 3), range("b", 5)], ZipMode::Truncate),
        Comprehension::zip(vec![range("a", 3), range("b", 5)], ZipMode::Cycle),
        kept("k", 9, 3),
        Comprehension::order(kept("k", 9, 3), StrategyName::Lex, Some(2)),
    ];
    for shape in &shapes {
        let ran = run(shape);
        assert!(ran.held.is_empty(), "{shape:?}: {:?}", ran.held);
        assert!(ran.declared.barriers.is_empty(), "{shape:?}");
        assert!(ran.tuples > 0, "{shape:?}");
    }
}

/// Every non-`Lex` order, untruncated and truncated, over a product
/// addressed by position: it holds its selection, one position per
/// tuple it emits, and never more than it declared.
#[test]
fn an_order_holds_no_more_than_it_declares() {
    let product = || Comprehension::cartesian(vec![range("a", 6), clause("b", &[1, 2, 3, 4])]);
    let mut held_something = 0;
    for strategy in STRATEGIES {
        for truncation in [None, Some(1), Some(5), Some(24), Some(1000)] {
            let ast = Comprehension::order_seeded(product(), strategy, truncation, Some(3));
            if validate(&ast, Mode::Permissive).is_err() {
                continue;
            }
            let ran = run(&ast);
            assert_eq!(ran.declared.barriers.len(), 1, "{ast:?}");
            let held = ran.held_in(HoldingKind::OrderMaterialize);
            // A reversal is held as its bounds; every other order
            // holds a position for each tuple it emits.
            if strategy == StrategyName::ReverseLex {
                assert_eq!(held, 0, "{ast:?}");
            } else {
                assert_eq!(held, ran.tuples as u64, "{ast:?}");
                held_something += 1;
            }
        }
    }
    assert!(held_something >= 30, "{held_something}");
}

/// An order over a filter ranks the survivors (§5 V5): it holds the
/// positions of the survivors it keeps, within its bound, whether or
/// not the truncation is reached.
#[test]
fn an_order_over_a_filter_holds_no_more_than_it_declares() {
    let grid = || Comprehension::cartesian(vec![range("a", 6), range("b", 5)]);
    for strategy in STRATEGIES {
        for truncation in [None, Some(2), Some(8), Some(100)] {
            for predicate in ["{a} > {b}", "{a} == 1 || {b} == 1", "{a} > 100"] {
                let ast = Comprehension::order_seeded(
                    Comprehension::filter(grid(), predicate),
                    strategy,
                    truncation,
                    Some(9),
                );
                if validate(&ast, Mode::Permissive).is_err() {
                    continue;
                }
                let ran = run(&ast);
                assert!(
                    ran.held_in(HoldingKind::OrderMaterialize) <= 30,
                    "{ast:?}: {:?}",
                    ran.held
                );
            }
        }
    }
}

/// An order that samples a continuous space holds its samples, with
/// and without a filter over them, and an order over an order holds
/// both selections.
#[test]
fn a_sampling_order_and_an_order_chain_hold_no_more_than_they_declare() {
    let space = || Comprehension::cartesian(vec![unit("x"), unit("y"), range("k", 3)]);
    for strategy in [
        StrategyName::Halton,
        StrategyName::Sobol,
        StrategyName::Lhs,
        StrategyName::Shuffle,
    ] {
        let sampled = Comprehension::order(space(), strategy, Some(16));
        let ran = run(&sampled);
        assert_eq!(ran.tuples, 16, "{sampled:?}");
        assert_eq!(ran.held_in(HoldingKind::OrderMaterialize), 16);
        let filtered = Comprehension::order(
            Comprehension::filter(space(), "{x} < 0.5"),
            strategy,
            Some(16),
        );
        let ran = run(&filtered);
        assert!(
            ran.held_in(HoldingKind::OrderMaterialize) <= 16,
            "{filtered:?}"
        );
    }
    let corners = Comprehension::order(space(), StrategyName::Extrema, Some(1));
    let ran = run(&corners);
    assert!(ran.held_in(HoldingKind::OrderMaterialize) > 0);

    // `shuffle/7` then `halton/4`: the inner selection and the outer.
    let chain = Comprehension::order(
        Comprehension::order(range("k", 20), StrategyName::Shuffle, Some(7)),
        StrategyName::Halton,
        Some(4),
    );
    let ran = run(&chain);
    assert_eq!(ran.held_in(HoldingKind::OrderMaterialize), 7 + 4);
    assert_eq!(ran.declared.total_barrier_working_set(), Some(11));
}

/// Zips in each mode. Strict and truncating zips hold nothing. A cycle
/// zip holds the operands its plan buffers, whatever their lengths
/// against the streamed one, and nothing when every operand is
/// addressed.
#[test]
fn a_zip_holds_no_more_than_it_declares() {
    for mode in [ZipMode::Strict, ZipMode::Truncate] {
        let ast = Comprehension::zip(vec![kept("a", 6, 1), kept("b", 6, 1)], mode);
        let ran = run(&ast);
        assert_eq!(ran.tuples, 4);
        assert!(ran.held.is_empty(), "{ast:?}");
    }
    // (operands, tuples buffered): the longest unaddressable operand
    // streams and the others are buffered.
    let cases: Vec<(Vec<Comprehension>, u64)> = vec![
        (vec![range("a", 5), range("b", 3)], 0),
        (vec![kept("a", 9, 3), range("b", 3)], 0),
        (vec![kept("a", 9, 3), kept("b", 4, 0)], 3),
        (vec![kept("a", 4, 0), kept("b", 9, 3)], 3),
        (vec![kept("a", 9, 3), kept("b", 4, 0), kept("c", 6, 3)], 5),
        (vec![kept("a", 9, 6), kept("b", 8, 0), range("c", 2)], 7),
        // A buffered operand that keeps fewer than its bound.
        (vec![kept("a", 9, 0), kept("b", 8, 5)], 2),
    ];
    for (operands, buffered) in cases {
        let ast = Comprehension::zip(operands, ZipMode::Cycle);
        let ran = run(&ast);
        assert_eq!(ran.held_in(HoldingKind::ZipCycle), buffered, "{ast:?}");
        assert_eq!(ran.held.len(), usize::from(buffered > 0), "{ast:?}");
    }
}

/// The cartesian cache. A cartesian with an operand that only streams
/// drains every operand after its first into a cache; what it holds
/// there is declared by its op and bounded by `check_bounds`.
///
/// The second shape is the one the optimizer makes: R5 pushes a
/// per-axis predicate under the cartesian, which leaves a filter as an
/// operand. Before the op declared its cache, this program held four
/// tuples at an op with no working set, which `assert_within` reports.
#[test]
fn a_cartesian_cache_holds_no_more_than_it_declares() {
    // (shape, tuples cached, tuples dispensed)
    let cases = [
        (
            Comprehension::cartesian(vec![range("a", 3), kept("b", 6, 1)]),
            4,
            12,
        ),
        (
            Comprehension::filter(
                Comprehension::cartesian(vec![range("a", 3), range("b", 6)]),
                "{b} > 1",
            ),
            4,
            12,
        ),
        // The filter is the first operand: the later ones are cached
        // all the same.
        (
            Comprehension::cartesian(vec![kept("a", 5, 2), range("b", 3), range("c", 4)]),
            7,
            24,
        ),
        // Every operand streams; an empty one ends the caching.
        (
            Comprehension::cartesian(vec![kept("a", 4, 0), kept("b", 4, 9), kept("c", 4, 0)]),
            0,
            0,
        ),
        (
            Comprehension::cartesian(vec![kept("a", 4, 0), kept("b", 4, 1), kept("c", 4, 2)]),
            3,
            6,
        ),
    ];
    for (ast, cached, tuples) in cases {
        let program = program_of(&ast);
        let cartesian = program
            .ops()
            .iter()
            .position(|op| matches!(op, Op::Cartesian { .. }))
            .expect("a cartesian op");
        assert!(
            matches!(
                program.ops()[cartesian],
                Op::Cartesian {
                    hold: CartesianHold::Cached { bound: Some(_) },
                    ..
                }
            ),
            "{:?}",
            program.ops()
        );
        let ran = run(&ast);
        assert_eq!(ran.tuples, tuples, "{ast:?}");
        assert_eq!(ran.held_in(HoldingKind::CartesianCache), cached, "{ast:?}");
        if cached > 0 {
            assert_eq!(
                ran.held,
                vec![Holding {
                    op_index: cartesian,
                    kind: HoldingKind::CartesianCache,
                    tuples: cached,
                }]
            );
            assert!(ran.declared.working_set_at(cartesian).is_some());
        }
    }
}

/// A cartesian over operands addressed by position, orders among
/// them, declares no cache and holds none: each order holds its own
/// selection.
#[test]
fn a_positional_cartesian_holds_only_what_its_operands_hold() {
    let ast = Comprehension::cartesian(vec![
        range("a", 3),
        Comprehension::order(range("b", 9), StrategyName::Shuffle, Some(4)),
        Comprehension::zip(vec![range("c", 2), range("d", 3)], ZipMode::Cycle),
    ]);
    let ran = run(&ast);
    assert_eq!(ran.tuples, 3 * 4 * 3);
    assert_eq!(ran.held_in(HoldingKind::CartesianCache), 0);
    assert_eq!(ran.held_in(HoldingKind::OrderMaterialize), 4);
    assert_eq!(ran.declared.barriers.len(), 1);
}

/// One operand of each kind a composition is built from, binding
/// `name` (and `name`-suffixed names where it binds two).
fn operands(name: &str) -> Vec<Comprehension> {
    let second = format!("{name}2");
    vec![
        range(name, 4),
        kept(name, 7, 2),
        Comprehension::order(range(name, 9), StrategyName::Shuffle, Some(3)),
        Comprehension::order(range(name, 5), StrategyName::ReverseLex, None),
        Comprehension::order(kept(name, 9, 3), StrategyName::Halton, Some(2)),
        Comprehension::order(kept(name, 9, 3), StrategyName::Lex, Some(2)),
        Comprehension::zip(vec![kept(name, 6, 1), kept(&second, 4, 0)], ZipMode::Cycle),
        Comprehension::zip(vec![range(name, 3), kept(&second, 9, 5)], ZipMode::Truncate),
        Comprehension::cartesian(vec![range(name, 2), kept(&second, 5, 2)]),
        Comprehension::union(vec![kept(name, 5, 2), range(name, 2)]),
    ]
}

/// Compositions of every barrier kind with every other, two and three
/// deep, under each combinator and under an order: whatever any op of
/// any of them holds, it declared.
#[test]
fn compositions_hold_no_more_than_they_declare() {
    let mut shapes = Vec::new();
    for a in operands("a") {
        for b in operands("b") {
            shapes.push(Comprehension::cartesian(vec![a.clone(), b.clone()]));
            for mode in [ZipMode::Truncate, ZipMode::Cycle] {
                shapes.push(Comprehension::zip(vec![a.clone(), b.clone()], mode));
            }
            for c in operands("c").into_iter().step_by(3) {
                shapes.push(Comprehension::cartesian(vec![
                    a.clone(),
                    b.clone(),
                    c.clone(),
                ]));
                shapes.push(Comprehension::cartesian(vec![
                    c.clone(),
                    Comprehension::zip(vec![a.clone(), b.clone()], ZipMode::Cycle),
                ]));
            }
        }
        for other in operands("a") {
            if a.coordinate_names() == other.coordinate_names() {
                shapes.push(Comprehension::union(vec![a.clone(), other]));
            }
        }
    }
    let ordered: Vec<Comprehension> = shapes
        .iter()
        .step_by(5)
        .flat_map(|shape| {
            [
                Comprehension::order(shape.clone(), StrategyName::Shuffle, Some(5)),
                Comprehension::order(shape.clone(), StrategyName::Lex, Some(5)),
                Comprehension::filter(
                    shape.clone(),
                    format!("{{{}}} > 0", shape.coordinate_names()[0]),
                ),
            ]
        })
        .collect();
    shapes.extend(ordered);

    let (mut ran, mut orders, mut zips, mut caches) = (0, 0, 0, 0);
    for shape in &shapes {
        if validate(shape, Mode::Permissive).is_err() {
            continue;
        }
        let found = run(shape);
        ran += 1;
        orders += u64::from(found.held_in(HoldingKind::OrderMaterialize) > 0);
        zips += u64::from(found.held_in(HoldingKind::ZipCycle) > 0);
        caches += u64::from(found.held_in(HoldingKind::CartesianCache) > 0);
    }
    assert!(ran >= 500, "{ran} of {} shapes ran", shapes.len());
    assert!(orders >= 100, "{orders} programs held an order's selection");
    assert!(zips >= 100, "{zips} programs held a cycle zip's buffer");
    assert!(caches >= 100, "{caches} programs held a cartesian's cache");
}

/// The same check through the consumption surface: a coordinate
/// stream reports what it holds, against the bounds of its compiled
/// program.
#[test]
fn a_coordinate_stream_reports_what_it_holds() {
    let ast = Comprehension::cartesian(vec![
        range("a", 2),
        kept("b", 6, 2),
        Comprehension::order(range("c", 9), StrategyName::Shuffle, Some(4)),
    ]);
    let compiled = polydat::iteration::comprehension::surfaces::compile(&ast).unwrap();
    let declared = check_bounds(compiled.program());
    let mut stream = compiled.coordinate_stream();
    assert!(stream.holdings().is_empty());
    let mut tuples = 0;
    while stream.advance().unwrap().is_some() {
        tuples += 1;
    }
    assert_eq!(tuples, 2 * 3 * 4);
    let held = stream.holdings();
    assert_within(&declared, &held, &ast);
    // The cache holds `b`'s three survivors and `c`'s four selected
    // tuples; the order holds its four positions.
    let of = |kind: HoldingKind| -> u64 {
        held.iter()
            .filter(|h| h.kind == kind)
            .map(|h| h.tuples)
            .sum()
    };
    assert_eq!(of(HoldingKind::CartesianCache), 7);
    assert_eq!(of(HoldingKind::OrderMaterialize), 4);
    // A sibling stream of the same program holds nothing of this one's.
    assert!(compiled.coordinate_stream().holdings().is_empty());
}

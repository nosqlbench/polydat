// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Pattern recognizer catalog — comprehension_forms.md §10.9.5.
//!
//! Each recognizer matches one shape of the predicate's parsed tree
//! (`parse_predicate`, the tree the runtime evaluates) and produces
//! partial [`PredicateInfo`] data. The analyzer
//! ([`super::analyzer::analyze`]) composes the recognizers to build
//! the full info. A literal is what the predicate grammar reads it as
//! (`true` and `false` in lowercase alone; `TRUE` is a bare name), and
//! every sub-predicate the info carries is the text the author wrote,
//! never one rebuilt from a parsed value.
//!
//! ## Catalog (§10.9.5)
//!
//! - `true` (trivially true) and `false` (trivially false)
//! - `{a} OP K` for OP ∈ {==, !=, <, <=, >, >=}, with `K` a literal the
//!   analyzer holds exactly (an integer within `i64`, a float, a
//!   string, a boolean)
//! - `{a} OP {b}` (cross-axis)
//! - `p1 && p2` (recursive)
//! - `p1 || p2` (recursive)
//! - `!p`; the negation of a trivially-true predicate is trivially
//!   false
//! - `K1 <= {a} && {a} <= K2` (range fold)
//! - `{a} in [K1, K2, K3]` (discrete-set membership)
//!
//! Patterns NOT in this catalog return `Opaque(UnknownPattern)`.
//! Per §10.9.4 property 2 ("Conservatively incomplete"):
//! missing an optimization is acceptable; asserting a false
//! property is not.

use super::coordset::{CoordKind, CoordSet};
use super::info::{
    ConstValue, Determinism, Factorization, Monotonicity, OpaqueReason, PerAxisMap, PredicateInfo,
    RangeConstraint,
};
use super::{Comparison, Predicate, PredicateKind, PredicateLiteral, parse_predicate};

/// Extract `{name}` interpolation references from a predicate
/// string. Mirrors the helper in `validate.rs`'s V3 check.
pub fn extract_coord_refs(predicate: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = predicate.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{'
            && let Some(close) = predicate[i + 1..].find('}')
        {
            let name = predicate[i + 1..i + 1 + close].trim();
            if !name.is_empty()
                && name.chars().all(|c| c.is_alphanumeric() || c == '_')
                && !out.contains(&name.to_string())
            {
                out.push(name.to_string());
            }
            i += close + 2;
            continue;
        }
        i += 1;
    }
    out
}

/// Top-level entry — try recognizers in priority order.
/// Returns the most specific match.
pub fn recognize(predicate: &str, coords: &CoordSet) -> PredicateInfo {
    let coord_refs = extract_coord_refs(predicate);

    // Continuous-coord short-circuit. Any reference to a
    // continuous-classified coord makes the whole predicate
    // Opaque(Continuous) (comprehension_forms.md §14.2).
    for r in &coord_refs {
        if matches!(coords.get(r).map(|c| c.kind), Some(CoordKind::Continuous)) {
            return PredicateInfo {
                factorization: Factorization::Opaque(OpaqueReason::Continuous),
                monotonicity: PerAxisMap::new(),
                range_constraint: PerAxisMap::new(),
                determinism: Determinism::Deterministic,
                coords_referenced: coord_refs,
            };
        }
    }

    // The predicate is recognized from its tree, the one the runtime
    // evaluates (`parse_predicate`), never from a second reading of
    // its text: a literal is what the grammar reads it as (`true` is
    // the literal only in lowercase; `TRUE` is a bare name), and every
    // per-axis sub-predicate a rewrite moves is the text the author
    // wrote for it. Text the grammar does not parse is evaluated
    // whole as an expression, and is opaque here.
    let trimmed = predicate.trim();
    let opaque = |reason: OpaqueReason, coord_refs: Vec<String>| PredicateInfo {
        factorization: Factorization::Opaque(reason),
        monotonicity: PerAxisMap::new(),
        range_constraint: PerAxisMap::new(),
        determinism: classify_determinism(trimmed),
        coords_referenced: coord_refs,
    };
    let Ok(tree) = parse_predicate(trimmed) else {
        return opaque(OpaqueReason::UnknownPattern, coord_refs);
    };
    let texts = |parts: &[Predicate]| -> Vec<String> {
        parts.iter().map(|p| p.text(trimmed).to_string()).collect()
    };
    let recognized = match &tree.kind {
        // Trivially true: the literal `true`. Folded by R0a; reported
        // so callers see the shape.
        PredicateKind::Literal(PredicateLiteral::Bool(true)) => Some(PredicateInfo {
            factorization: Factorization::PerAxis(PerAxisMap::new()),
            monotonicity: PerAxisMap::new(),
            range_constraint: PerAxisMap::new(),
            determinism: Determinism::Deterministic,
            coords_referenced: coord_refs.clone(),
        }),
        // Trivially false: the literal `false`, as written.
        PredicateKind::Literal(PredicateLiteral::Bool(false)) => {
            Some(trivially_false(trimmed, coord_refs.clone()))
        }
        // Disjunction, conjunction, and negation, as the predicate
        // grammar groups them: `!` binds tighter than `&&`, and `&&`
        // tighter than `||`. Each operand is recognized from its text.
        PredicateKind::Or(parts) => {
            return recognize_disjunction(&texts(parts), coords, coord_refs);
        }
        PredicateKind::And(parts) => {
            return recognize_conjunction(&texts(parts), coords, coord_refs);
        }
        PredicateKind::Not(inner) => {
            let inner_info = recognize(inner.text(trimmed), coords);
            return invert_predicate(&inner_info, trimmed, coord_refs);
        }
        // Discrete set — `{a} in [K1, K2, …]`.
        PredicateKind::In(needle, items) => {
            recognize_discrete_set(trimmed, needle, items, coords, &coord_refs)
        }
        // Per-axis `{a} OP K` / `K OP {a}`, and cross-axis `{a} OP {b}`.
        PredicateKind::Compare(op, lhs, rhs) => {
            recognize_comparison(trimmed, *op, lhs, rhs, coords, &coord_refs)
        }
        _ => None,
    };
    recognized.unwrap_or_else(|| opaque(OpaqueReason::UnknownPattern, coord_refs))
}

/// A predicate that holds for no tuple, the literal `false` or the
/// negation of a trivially-true one, as `text` writes it.
fn trivially_false(text: &str, coord_refs: Vec<String>) -> PredicateInfo {
    PredicateInfo {
        factorization: Factorization::Conjunctive(vec![text.to_string()]),
        monotonicity: PerAxisMap::new(),
        range_constraint: PerAxisMap::new(),
        determinism: Determinism::Deterministic,
        coords_referenced: coord_refs,
    }
}

/// The analyzer's value of a literal, or `None` when it cannot hold
/// the literal exactly: an integer outside `i64`, which the grammar
/// reads as `i128`. A predicate holding such a literal is opaque, so
/// no rewrite carries a value other than the one written.
fn literal_value(node: &Predicate) -> Option<ConstValue> {
    match &node.kind {
        PredicateKind::Literal(PredicateLiteral::Int(n)) => {
            i64::try_from(*n).ok().map(ConstValue::Int)
        }
        PredicateKind::Literal(PredicateLiteral::Float(f)) => Some(ConstValue::Float(*f)),
        PredicateKind::Literal(PredicateLiteral::Str(s)) => Some(ConstValue::String(s.clone())),
        PredicateKind::Literal(PredicateLiteral::Bool(b)) => Some(ConstValue::Bool(*b)),
        _ => None,
    }
}

/// The element a node reads when it is one `{name}` of the
/// comprehension's coordinates.
fn coordinate<'a>(node: &'a Predicate, coords: &CoordSet) -> Option<&'a str> {
    match &node.kind {
        PredicateKind::Element(name) if coords.contains(name) => Some(name),
        _ => None,
    }
}

/// Detect non-deterministic constructs in the predicate text.
/// Conservative: any reference to a function name we
/// recognize as non-deterministic (PRNG, time, etc.) marks
/// `Determinism::Opaque`.
fn classify_determinism(predicate: &str) -> Determinism {
    const NONDET_FUNCTIONS: &[&str] = &[
        "random",
        "rand",
        "pcg(",
        "pcg_stream(",
        "now(",
        "time(",
        "uuid(",
        "thread_id(",
        "wall_clock(",
    ];
    let lower = predicate.to_lowercase();
    for fn_name in NONDET_FUNCTIONS {
        if lower.contains(fn_name) {
            return Determinism::Opaque;
        }
    }
    Determinism::Deterministic
}

// ---- comparisons ----

/// A comparison of one coordinate with a literal, `{a} OP K` or
/// `K OP {a}`, is per-axis on `a`, its sub-predicate the authored
/// `text`; a comparison of two coordinates, `{a} OP {b}`, is a
/// cross-axis conjunct. Anything else, and a literal the analyzer
/// cannot hold exactly, is not recognized.
fn recognize_comparison(
    text: &str,
    op: Comparison,
    lhs: &Predicate,
    rhs: &Predicate,
    coords: &CoordSet,
    coord_refs: &[String],
) -> Option<PredicateInfo> {
    match (coordinate(lhs, coords), coordinate(rhs, coords)) {
        (Some(axis), None) => {
            let value = literal_value(rhs)?;
            Some(per_axis_info(axis, op, value, text, coord_refs))
        }
        (None, Some(axis)) => {
            let value = literal_value(lhs)?;
            Some(per_axis_info(axis, op.swapped(), value, text, coord_refs))
        }
        (Some(a), Some(b)) if a != b => Some(PredicateInfo {
            factorization: Factorization::Conjunctive(vec![text.to_string()]),
            monotonicity: PerAxisMap::new(),
            range_constraint: PerAxisMap::new(),
            determinism: Determinism::Deterministic,
            coords_referenced: coord_refs.to_vec(),
        }),
        _ => None,
    }
}

/// `{axis} OP value`, written as `text`: per-axis on `axis` with
/// `text` as its sub-predicate, monotone for an ordering comparison,
/// and the range the comparison bounds the axis to.
fn per_axis_info(
    axis: &str,
    op: Comparison,
    rhs: ConstValue,
    text: &str,
    coord_refs: &[String],
) -> PredicateInfo {
    let mut factor = PerAxisMap::new();
    factor.insert(axis, text.to_string());

    let mut mono = PerAxisMap::new();
    let direction = match op {
        Comparison::Lt | Comparison::Le => Monotonicity::Decreasing,
        Comparison::Gt | Comparison::Ge => Monotonicity::Increasing,
        Comparison::Eq | Comparison::Ne => Monotonicity::None,
    };
    if !matches!(direction, Monotonicity::None) {
        mono.insert(axis, direction);
    }

    let mut range = PerAxisMap::new();
    let constraint = match op {
        Comparison::Eq => RangeConstraint::Discrete(vec![rhs.clone()]),
        Comparison::Ne => RangeConstraint::None,
        Comparison::Lt => RangeConstraint::Bounded {
            lo: None,
            hi: Some(rhs.clone()),
            lo_inclusive: false,
            hi_inclusive: false,
        },
        Comparison::Le => RangeConstraint::Bounded {
            lo: None,
            hi: Some(rhs.clone()),
            lo_inclusive: false,
            hi_inclusive: true,
        },
        Comparison::Gt => RangeConstraint::Bounded {
            lo: Some(rhs.clone()),
            hi: None,
            lo_inclusive: false,
            hi_inclusive: false,
        },
        Comparison::Ge => RangeConstraint::Bounded {
            lo: Some(rhs.clone()),
            hi: None,
            lo_inclusive: true,
            hi_inclusive: false,
        },
    };
    range.insert(axis, constraint);

    PredicateInfo {
        factorization: Factorization::PerAxis(factor),
        monotonicity: mono,
        range_constraint: range,
        determinism: Determinism::Deterministic,
        coords_referenced: coord_refs.to_vec(),
    }
}

// ---- conjunction ----

fn recognize_conjunction(
    parts: &[String],
    coords: &CoordSet,
    coord_refs: Vec<String>,
) -> PredicateInfo {
    let sub_infos: Vec<PredicateInfo> = parts.iter().map(|p| recognize(p, coords)).collect();

    // If every sub-info is PerAxis with disjoint axes, the
    // conjunction is PerAxis.
    let mut merged_factor = PerAxisMap::<String>::new();
    let mut all_per_axis = true;
    for info in &sub_infos {
        match &info.factorization {
            Factorization::PerAxis(m) => {
                for (axis, expr) in m.iter() {
                    if merged_factor.get(axis).is_some() {
                        // Two sub-predicates on the same axis —
                        // fold them with `&&`.
                        let existing = merged_factor.get(axis).cloned().unwrap();
                        merged_factor.insert(axis, format!("({existing}) && ({expr})"));
                    } else {
                        merged_factor.insert(axis, expr.to_string());
                    }
                }
            }
            _ => {
                all_per_axis = false;
                break;
            }
        }
    }

    // Merge per-axis monotonicity + range. For PerAxis merges,
    // intersection rules apply: monotonicity must agree;
    // range_constraint Bounded variants intersect.
    //
    // The conjunction is monotone in an axis only when every conjunct
    // that reads the axis is monotone in it, in the same direction. A
    // conjunct that reads the axis and reports no direction for it
    // (`{a} != 7`, `{a} in [...]`, `{a} < {b}`, an opaque one) can turn
    // the conjunction false again at a greater value, so it demotes the
    // axis to `None`: `{a} > 3 && {a} != 7` is not increasing in `a`.
    // A conjunct that does not read the axis leaves it as it is.
    let mut merged_mono = PerAxisMap::<Monotonicity>::new();
    let mut merged_range = PerAxisMap::<RangeConstraint>::new();
    for info in &sub_infos {
        let axes = info
            .monotonicity
            .iter()
            .map(|(axis, _)| axis.to_string())
            .chain(info.coords_referenced.iter().cloned())
            .collect::<Vec<_>>();
        for axis in &axes {
            if !coords.contains(axis) {
                continue;
            }
            let dir = info
                .monotonicity
                .get(axis)
                .copied()
                .unwrap_or(Monotonicity::None);
            match merged_mono.get(axis).copied() {
                None => merged_mono.insert(axis.as_str(), dir),
                Some(existing) if existing == dir => {}
                // Conflicting directions: the conjunction is monotone
                // in neither, and `None` stays `None` against whatever
                // a later conjunct says.
                _ => merged_mono.insert(axis.as_str(), Monotonicity::None),
            }
        }
        for (axis, range) in info.range_constraint.iter() {
            match merged_range.get(axis).cloned() {
                None => merged_range.insert(axis, range.clone()),
                Some(existing) => {
                    let intersected = intersect_ranges(&existing, range);
                    merged_range.insert(axis, intersected);
                }
            }
        }
    }

    let determinism = if sub_infos
        .iter()
        .all(|i| i.determinism == Determinism::Deterministic)
    {
        Determinism::Deterministic
    } else {
        Determinism::Opaque
    };

    let factorization = if all_per_axis {
        Factorization::PerAxis(merged_factor)
    } else {
        Factorization::Conjunctive(parts.to_vec())
    };

    PredicateInfo {
        factorization,
        monotonicity: merged_mono,
        range_constraint: merged_range,
        determinism,
        coords_referenced: coord_refs,
    }
}

fn intersect_ranges(a: &RangeConstraint, b: &RangeConstraint) -> RangeConstraint {
    match (a, b) {
        (
            RangeConstraint::Bounded {
                lo: lo_a,
                hi: hi_a,
                lo_inclusive: li_a,
                hi_inclusive: hi_inc_a,
            },
            RangeConstraint::Bounded {
                lo: lo_b,
                hi: hi_b,
                lo_inclusive: li_b,
                hi_inclusive: hi_inc_b,
            },
        ) => {
            // Pick the tighter lo / hi.
            let (lo, lo_inclusive) = pick_lo(lo_a.as_ref(), *li_a, lo_b.as_ref(), *li_b);
            let (hi, hi_inclusive) = pick_hi(hi_a.as_ref(), *hi_inc_a, hi_b.as_ref(), *hi_inc_b);
            RangeConstraint::Bounded {
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
            }
        }
        (RangeConstraint::Discrete(vs), RangeConstraint::Bounded { .. })
        | (RangeConstraint::Bounded { .. }, RangeConstraint::Discrete(vs)) => {
            // Keep the discrete set; its elements are
            // self-contained and the bounded constraint is
            // implied.
            RangeConstraint::Discrete(vs.clone())
        }
        (RangeConstraint::Discrete(vs_a), RangeConstraint::Discrete(vs_b)) => {
            let intersection: Vec<ConstValue> =
                vs_a.iter().filter(|v| vs_b.contains(v)).cloned().collect();
            RangeConstraint::Discrete(intersection)
        }
        (RangeConstraint::None, other) | (other, RangeConstraint::None) => other.clone(),
    }
}

fn pick_lo(
    a: Option<&ConstValue>,
    a_inc: bool,
    b: Option<&ConstValue>,
    b_inc: bool,
) -> (Option<ConstValue>, bool) {
    match (a, b) {
        (None, None) => (None, false),
        (Some(v), None) => (Some(v.clone()), a_inc),
        (None, Some(v)) => (Some(v.clone()), b_inc),
        (Some(av), Some(bv)) => {
            let cmp = compare_const(av, bv);
            if cmp.is_lt() {
                (Some(bv.clone()), b_inc)
            } else if cmp.is_gt() {
                (Some(av.clone()), a_inc)
            } else {
                // Equal — exclusive wins (tighter).
                (Some(av.clone()), a_inc && b_inc)
            }
        }
    }
}

fn pick_hi(
    a: Option<&ConstValue>,
    a_inc: bool,
    b: Option<&ConstValue>,
    b_inc: bool,
) -> (Option<ConstValue>, bool) {
    match (a, b) {
        (None, None) => (None, false),
        (Some(v), None) => (Some(v.clone()), a_inc),
        (None, Some(v)) => (Some(v.clone()), b_inc),
        (Some(av), Some(bv)) => {
            let cmp = compare_const(av, bv);
            if cmp.is_lt() {
                (Some(av.clone()), a_inc)
            } else if cmp.is_gt() {
                (Some(bv.clone()), b_inc)
            } else {
                (Some(av.clone()), a_inc && b_inc)
            }
        }
    }
}

fn compare_const(a: &ConstValue, b: &ConstValue) -> std::cmp::Ordering {
    match (a, b) {
        (ConstValue::Int(a), ConstValue::Int(b)) => a.cmp(b),
        (ConstValue::Float(a), ConstValue::Float(b)) => {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        }
        (ConstValue::Int(a), ConstValue::Float(b)) => (*a as f64)
            .partial_cmp(b)
            .unwrap_or(std::cmp::Ordering::Equal),
        (ConstValue::Float(a), ConstValue::Int(b)) => a
            .partial_cmp(&(*b as f64))
            .unwrap_or(std::cmp::Ordering::Equal),
        _ => std::cmp::Ordering::Equal,
    }
}

// ---- disjunction ----

fn recognize_disjunction(
    parts: &[String],
    coords: &CoordSet,
    coord_refs: Vec<String>,
) -> PredicateInfo {
    let sub_infos: Vec<PredicateInfo> = parts.iter().map(|p| recognize(p, coords)).collect();

    // Per §10.9.5's disjunction rule: Disjunctive only if
    // every disjunct is Conjunctive / PerAxis; otherwise
    // Opaque.
    let all_known = sub_infos.iter().all(|i| {
        matches!(
            i.factorization,
            Factorization::PerAxis(_) | Factorization::Conjunctive(_)
        )
    });
    let factorization = if all_known {
        Factorization::Disjunctive(parts.to_vec())
    } else {
        Factorization::Opaque(OpaqueReason::UnknownPattern)
    };

    let determinism = if sub_infos
        .iter()
        .all(|i| i.determinism == Determinism::Deterministic)
    {
        Determinism::Deterministic
    } else {
        Determinism::Opaque
    };

    // Disjunction loses per-axis monotonicity claims (the
    // union of strict-monotone slices isn't monotone). A range is
    // claimed for an axis only when every disjunct constrains it, and
    // is then the union of theirs: a disjunct that says nothing of the
    // axis admits any value of it, so `{a} == 1 || {b} == 2` bounds
    // neither `a` nor `b`.
    let mut merged_range = PerAxisMap::<RangeConstraint>::new();
    if let Some((first, rest)) = sub_infos.split_first() {
        for (axis, range) in first.range_constraint.iter() {
            let mut union = Some(range.clone());
            for info in rest {
                union = match (union, info.range_constraint.get(axis)) {
                    (Some(so_far), Some(next)) => Some(union_ranges(&so_far, next)),
                    _ => None,
                };
            }
            if let Some(union) = union {
                merged_range.insert(axis, union);
            }
        }
    }

    PredicateInfo {
        factorization,
        monotonicity: PerAxisMap::new(),
        range_constraint: merged_range,
        determinism,
        coords_referenced: coord_refs,
    }
}

fn union_ranges(a: &RangeConstraint, b: &RangeConstraint) -> RangeConstraint {
    match (a, b) {
        (RangeConstraint::Discrete(va), RangeConstraint::Discrete(vb)) => {
            let mut merged = va.clone();
            for v in vb {
                if !merged.contains(v) {
                    merged.push(v.clone());
                }
            }
            RangeConstraint::Discrete(merged)
        }
        // Mixed types: drop the constraint (can't union
        // Bounded with Discrete soundly without more work).
        _ => RangeConstraint::None,
    }
}

// ---- negation ----

/// The negation `text` of a predicate whose analysis is `inner`.
///
/// The negation of a trivially-true predicate (per-axis over no axis)
/// is trivially false, never trivially true: `!true` keeps no tuple.
/// Inverting a predicate over ONE axis is per-axis on that axis, its
/// sub-predicate the authored negation `text`. A per-axis predicate
/// over several axes is the conjunction of its parts, and its negation
/// is the disjunction of their negations, which is not per-axis:
/// `!(A && B)` keeps a tuple that fails either part, where `!A && !B`
/// keeps only one that fails both. That and every other shape is
/// Opaque, so no rewrite moves it.
fn invert_predicate(inner: &PredicateInfo, text: &str, coord_refs: Vec<String>) -> PredicateInfo {
    let factorization = match &inner.factorization {
        Factorization::PerAxis(m) if m.is_empty() => {
            return trivially_false(text, coord_refs);
        }
        Factorization::PerAxis(m) if m.len() == 1 => {
            let mut inverted = PerAxisMap::<String>::new();
            for (axis, _) in m.iter() {
                inverted.insert(axis, text.to_string());
            }
            Factorization::PerAxis(inverted)
        }
        Factorization::Opaque(reason) => Factorization::Opaque(reason.clone()),
        _ => Factorization::Opaque(OpaqueReason::UnknownPattern),
    };

    // Invert monotonicity direction.
    let mut inverted_mono = PerAxisMap::<Monotonicity>::new();
    for (axis, dir) in inner.monotonicity.iter() {
        let new = match dir {
            Monotonicity::Increasing => Monotonicity::Decreasing,
            Monotonicity::Decreasing => Monotonicity::Increasing,
            Monotonicity::None => Monotonicity::None,
        };
        inverted_mono.insert(axis, new);
    }

    // A negated predicate makes no range claim: the complement of
    // a range is not one range.
    let inverted_range = PerAxisMap::<RangeConstraint>::new();

    PredicateInfo {
        factorization,
        monotonicity: inverted_mono,
        range_constraint: inverted_range,
        determinism: inner.determinism,
        coords_referenced: coord_refs,
    }
}

// ---- discrete-set membership ----

/// `{a} in [K1, K2, …]`, written as `text`, over a coordinate `a` and
/// literals the analyzer holds exactly: per-axis on `a` with `text` as
/// its sub-predicate, and the discrete range of the literals.
fn recognize_discrete_set(
    text: &str,
    needle: &Predicate,
    items: &[Predicate],
    coords: &CoordSet,
    coord_refs: &[String],
) -> Option<PredicateInfo> {
    let name = coordinate(needle, coords)?;
    let values: Vec<ConstValue> = items.iter().map(literal_value).collect::<Option<_>>()?;
    if values.is_empty() {
        return None;
    }

    let mut factor = PerAxisMap::new();
    factor.insert(name, text.to_string());
    let mut range = PerAxisMap::new();
    range.insert(name, RangeConstraint::Discrete(values));

    Some(PredicateInfo {
        factorization: Factorization::PerAxis(factor),
        monotonicity: PerAxisMap::new(),
        range_constraint: range,
        determinism: Determinism::Deterministic,
        coords_referenced: coord_refs.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coords(names: &[&str]) -> CoordSet {
        CoordSet::all_discrete(names.iter().copied())
    }

    #[test]
    fn recognize_per_axis_eq() {
        let info = recognize("{k} == 5", &coords(&["k", "limit"]));
        match info.factorization {
            Factorization::PerAxis(m) => {
                assert!(m.get("k").is_some());
                assert!(m.get("limit").is_none());
            }
            other => panic!("expected PerAxis, got {other:?}"),
        }
        assert_eq!(info.coords_referenced, vec!["k"]);
        let range = info.range_constraint.get("k").unwrap();
        assert!(matches!(range, RangeConstraint::Discrete(vs) if vs.len() == 1));
    }

    #[test]
    fn recognize_per_axis_gt() {
        let info = recognize("{k} > 10", &coords(&["k"]));
        assert!(matches!(info.factorization, Factorization::PerAxis(_)));
        assert_eq!(info.monotonicity.get("k"), Some(&Monotonicity::Increasing));
        let range = info.range_constraint.get("k").unwrap();
        match range {
            RangeConstraint::Bounded {
                lo: Some(ConstValue::Int(10)),
                hi: None,
                ..
            } => {}
            other => panic!("expected Bounded lo=10, got {other:?}"),
        }
    }

    #[test]
    fn recognize_per_axis_le_reversed() {
        // `5 <= {k}` should canonicalize to `{k} >= 5`.
        let info = recognize("5 <= {k}", &coords(&["k"]));
        assert_eq!(info.monotonicity.get("k"), Some(&Monotonicity::Increasing));
        let range = info.range_constraint.get("k").unwrap();
        match range {
            RangeConstraint::Bounded {
                lo: Some(ConstValue::Int(5)),
                lo_inclusive: true,
                ..
            } => {}
            other => panic!("expected Bounded lo=5 inclusive, got {other:?}"),
        }
    }

    #[test]
    fn recognize_cross_axis_comparison_is_conjunctive() {
        let info = recognize("{k} == {limit}", &coords(&["k", "limit"]));
        assert!(matches!(info.factorization, Factorization::Conjunctive(_)));
    }

    #[test]
    fn recognize_conjunction_of_per_axis() {
        let info = recognize("{k} > 5 && {limit} < 100", &coords(&["k", "limit"]));
        match &info.factorization {
            Factorization::PerAxis(m) => {
                assert!(m.get("k").is_some());
                assert!(m.get("limit").is_some());
            }
            other => panic!("expected PerAxis, got {other:?}"),
        }
        assert_eq!(info.monotonicity.get("k"), Some(&Monotonicity::Increasing));
        assert_eq!(
            info.monotonicity.get("limit"),
            Some(&Monotonicity::Decreasing)
        );
    }

    #[test]
    fn recognize_conjunction_range_fold() {
        let info = recognize("10 <= {k} && {k} <= 100", &coords(&["k"]));
        match &info.factorization {
            Factorization::PerAxis(m) => {
                assert!(m.get("k").is_some());
            }
            other => panic!("expected PerAxis after range fold, got {other:?}"),
        }
        let range = info.range_constraint.get("k").unwrap();
        match range {
            RangeConstraint::Bounded {
                lo: Some(ConstValue::Int(10)),
                hi: Some(ConstValue::Int(100)),
                lo_inclusive: true,
                hi_inclusive: true,
            } => {}
            other => panic!("expected folded [10, 100], got {other:?}"),
        }
    }

    #[test]
    fn recognize_disjunction_per_axis_is_disjunctive() {
        let info = recognize("{k} == 1 || {k} == 100", &coords(&["k"]));
        assert!(matches!(info.factorization, Factorization::Disjunctive(_)));
    }

    /// `!(p)` over a per-axis comparison inverts it; `!{k} > 0` is
    /// `(!{k}) > 0`, which no recognizer claims.
    #[test]
    fn recognize_negation_per_axis() {
        let info = recognize("!({k} > 0)", &coords(&["k"]));
        match info.factorization {
            Factorization::PerAxis(m) => {
                assert_eq!(m.get("k").map(String::as_str), Some("!({k} > 0)"));
                assert_eq!(info.monotonicity.get("k"), Some(&Monotonicity::Decreasing));
            }
            other => panic!("unexpected factorization {other:?}"),
        }
        let info = recognize("!{k} > 0", &coords(&["k"]));
        assert!(matches!(
            info.factorization,
            Factorization::Opaque(OpaqueReason::UnknownPattern)
        ));
    }

    /// Negating a predicate over several axes is not per-axis: it is
    /// opaque, so no rewrite moves it onto the axes.
    #[test]
    fn a_negation_over_several_axes_is_opaque() {
        let info = recognize("!({a} > 1 && {b} < 2)", &coords(&["a", "b"]));
        assert!(
            matches!(info.factorization, Factorization::Opaque(_)),
            "{:?}",
            info.factorization
        );
    }

    /// A range folded from a lower and an upper bound is monotone in
    /// neither direction.
    #[test]
    fn a_folded_range_asserts_no_monotonicity() {
        let info = recognize("10 <= {k} && {k} <= 100", &coords(&["k"]));
        assert_eq!(info.monotonicity.get("k"), Some(&Monotonicity::None));
        let info = recognize("{k} <= 100 && 10 <= {k} && {k} <= 50", &coords(&["k"]));
        assert_eq!(info.monotonicity.get("k"), Some(&Monotonicity::None));
    }

    /// A disjunction bounds an axis only when every disjunct does.
    #[test]
    fn a_disjunction_bounds_only_an_axis_every_disjunct_constrains() {
        let info = recognize("{a} == 1 || {b} == 2", &coords(&["a", "b"]));
        assert!(info.range_constraint.get("a").is_none());
        assert!(info.range_constraint.get("b").is_none());
        let info = recognize("{k} == 1 || {k} == 100", &coords(&["k"]));
        assert!(matches!(
            info.range_constraint.get("k"),
            Some(RangeConstraint::Discrete(values)) if values.len() == 2
        ));
    }

    #[test]
    fn recognize_discrete_set() {
        let info = recognize("{k} in [1, 7, 42]", &coords(&["k"]));
        match &info.factorization {
            Factorization::PerAxis(m) => assert!(m.get("k").is_some()),
            other => panic!("expected PerAxis, got {other:?}"),
        }
        let range = info.range_constraint.get("k").unwrap();
        match range {
            RangeConstraint::Discrete(vs) => {
                assert_eq!(vs.len(), 3);
                assert_eq!(vs[0], ConstValue::Int(1));
                assert_eq!(vs[1], ConstValue::Int(7));
                assert_eq!(vs[2], ConstValue::Int(42));
            }
            other => panic!("expected Discrete, got {other:?}"),
        }
    }

    #[test]
    fn unknown_pattern_is_opaque() {
        let info = recognize("complicated_function({k}) > 0", &coords(&["k"]));
        assert!(matches!(
            info.factorization,
            Factorization::Opaque(OpaqueReason::UnknownPattern)
        ));
    }

    #[test]
    fn nondeterministic_function_marks_opaque_determinism() {
        let info = recognize("random() > 0.5", &coords(&[]));
        assert_eq!(info.determinism, Determinism::Opaque);
    }

    #[test]
    fn continuous_coord_short_circuit() {
        use crate::iteration::comprehension::predicate::coordset::{CoordInfo, CoordKind};
        let mut coords = CoordSet::new();
        coords.push(CoordInfo {
            name: "theta".to_string(),
            kind: CoordKind::Continuous,
        });
        let info = recognize("{theta} > 1.5", &coords);
        assert!(matches!(
            info.factorization,
            Factorization::Opaque(OpaqueReason::Continuous)
        ));
    }

    #[test]
    fn extract_coord_refs_simple() {
        assert_eq!(extract_coord_refs("{k} > 0"), vec!["k"]);
        assert_eq!(
            extract_coord_refs("{k} * {limit} <= 1000"),
            vec!["k", "limit"]
        );
    }

    #[test]
    fn a_call_argument_is_not_an_operand() {
        let info = recognize(
            "f({k} && {j}) && {limit} > 1",
            &coords(&["k", "j", "limit"]),
        );
        match &info.factorization {
            Factorization::Conjunctive(parts) => {
                assert_eq!(parts, &["f({k} && {j})", "{limit} > 1"]);
            }
            other => panic!("expected Conjunctive, got {other:?}"),
        }
    }

    /// `&&` binds tighter than `||`: a disjunction whose second operand
    /// is a conjunction is a disjunction of the two, not a conjunction.
    #[test]
    fn and_binds_tighter_than_or() {
        let info = recognize("{k} > 1 || {j} > 2 && {k} < 9", &coords(&["k", "j"]));
        match &info.factorization {
            Factorization::Disjunctive(parts) => {
                assert_eq!(parts, &["{k} > 1", "{j} > 2 && {k} < 9"]);
            }
            other => panic!("expected Disjunctive, got {other:?}"),
        }
        let info = recognize("({k} > 1 || {j} > 2) && {k} < 9", &coords(&["k", "j"]));
        match &info.factorization {
            Factorization::Conjunctive(parts) => {
                assert_eq!(parts, &["({k} > 1 || {j} > 2)", "{k} < 9"]);
            }
            other => panic!("expected Conjunctive, got {other:?}"),
        }
    }

    /// A parenthesized comparison is the comparison, and its
    /// sub-predicate is the text as written, parentheses included.
    #[test]
    fn parentheses_around_a_comparison_are_transparent() {
        let info = recognize("(({k} > 10))", &coords(&["k"]));
        match &info.factorization {
            Factorization::PerAxis(m) => assert_eq!(m.get("k").unwrap(), "(({k} > 10))"),
            other => panic!("expected PerAxis, got {other:?}"),
        }
        let info = recognize("(({k} > 1) && ({k} < 9))", &coords(&["k"]));
        assert!(matches!(info.factorization, Factorization::PerAxis(_)));
    }

    /// A literal is what the predicate grammar reads it as: only
    /// lowercase `true` and `false` are literals, and `TRUE`, `FALSE`
    /// and `True` are bare names, which read None. So a conjunct `TRUE`
    /// is not dropped as trivially true, and `{flag} == TRUE` is not
    /// rewritten to `{flag} == true`.
    #[test]
    fn only_lowercase_true_and_false_are_literals() {
        let c = coords(&["a", "flag"]);
        assert_eq!(
            recognize("true", &c).factorization,
            Factorization::PerAxis(PerAxisMap::new())
        );
        for name in ["TRUE", "True", "FALSE", "{flag} == TRUE", "{a} > 0 && TRUE"] {
            let info = recognize(name, &c);
            assert!(
                !matches!(&info.factorization, Factorization::PerAxis(m) if !m.iter().any(|(_, t)| t.contains("TRUE"))),
                "`{name}`: {:?}",
                info.factorization
            );
        }
        assert!(matches!(
            recognize("{a} > 0 && TRUE", &c).factorization,
            Factorization::Conjunctive(_)
        ));
        assert!(matches!(
            recognize("{flag} == TRUE", &c).factorization,
            Factorization::Opaque(_)
        ));
    }

    /// The negation of a trivially-true predicate is trivially false:
    /// `!true` keeps no tuple, so a conjunction holding it is not
    /// per-axis on the other conjuncts alone.
    #[test]
    fn the_negation_of_true_is_false() {
        let c = coords(&["a"]);
        assert_eq!(
            recognize("!true", &c).factorization,
            Factorization::Conjunctive(vec!["!true".to_string()])
        );
        assert!(matches!(
            recognize("{a} > 0 && !true", &c).factorization,
            Factorization::Conjunctive(_)
        ));
        // The negation of that is not claimed trivially true again: it
        // is opaque, which no rewrite moves, and is sound.
        assert!(matches!(
            recognize("!!true", &c).factorization,
            Factorization::Opaque(_)
        ));
    }

    /// A per-axis sub-predicate is the authored text, and a literal the
    /// analyzer cannot hold exactly makes the predicate opaque rather
    /// than rounded: `9223372036854775809` is not an `i64`.
    #[test]
    fn a_sub_predicate_is_the_authored_text() {
        let c = coords(&["a"]);
        for text in [
            "{a} >= 1.50",
            "5 < {a}",
            "{a} == 'x'",
            "{a} in [1, 2.0, \"q\"]",
            "!({a} > 3)",
        ] {
            match &recognize(text, &c).factorization {
                Factorization::PerAxis(m) => assert_eq!(m.get("a").unwrap(), text),
                other => panic!("`{text}`: expected PerAxis, got {other:?}"),
            }
        }
        for text in [
            "{a} >= 9223372036854775809",
            "{a} in [1, 9223372036854775809]",
            "{a} > 0 && {a} < 99999999999999999999",
        ] {
            let info = recognize(text, &c);
            assert!(
                !matches!(info.factorization, Factorization::PerAxis(_)),
                "`{text}`: {:?}",
                info.factorization
            );
        }
    }

    /// A conjunction is monotone in an axis only when every conjunct
    /// that reads it is monotone in it the same way: `!=`, `in`, a
    /// cross-axis comparison and an opaque conjunct each demote it.
    #[test]
    fn a_non_monotone_conjunct_demotes_its_axis() {
        let c = coords(&["a", "b"]);
        assert_eq!(
            recognize("{a} > 3 && {a} > 5", &c).monotonicity.get("a"),
            Some(&Monotonicity::Increasing)
        );
        assert_eq!(
            recognize("{a} > 3 && {b} == 5", &c).monotonicity.get("a"),
            Some(&Monotonicity::Increasing)
        );
        for text in [
            "{a} > 3 && {a} != 7",
            "{a} != 7 && {a} > 3",
            "{a} > 3 && {a} in [4, 9]",
            "{a} > 3 && {a} < {b}",
            "{a} > 3 && u64_mod({a}, 2) == 0",
            "{a} > 3 && {a} < 9",
        ] {
            let mono = recognize(text, &c).monotonicity;
            assert!(
                matches!(mono.get("a"), None | Some(Monotonicity::None)),
                "`{text}`: {mono:?}"
            );
        }
    }
}

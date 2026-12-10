// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Coordinate set with per-coord classification —
//! comprehension_forms.md §10.9.2.
//!
//! The predicate analyzer takes a `CoordSet` (not a bare list
//! of names) so it can detect continuous-coord references and
//! mark them `Opaque(Continuous)`. The set's per-coord kind
//! is supplied by the caller — typically derived from the
//! wrapped comprehension's metadata (`Metadata::index_addressable`
//! variant + cardinality classification).

use serde::{Deserialize, Serialize};

use crate::iteration::comprehension::ast::Comprehension;
use crate::iteration::comprehension::metadata::IndexFn;

/// A coordinate's name plus its discrete/continuous
/// classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordInfo {
    /// The coordinate's name.
    pub name: String,
    /// Discrete or continuous.
    pub kind: CoordKind,
}

/// Coordinate cardinality classification used by the
/// predicate analyzer. Mirrors the discrete-vs-continuous
/// split that drives `OpaqueReason::Continuous`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordKind {
    /// Enumerable values.
    Discrete,
    /// A real interval, sampled.
    Continuous,
}

/// Coordinate-name set with per-coord classification.
/// Preserves declaration order so the analyzer's output (and
/// downstream `R5`) sees axes in the same order they appear in
/// the wrapped comprehension's tuple shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordSet {
    coords: Vec<CoordInfo>,
}

impl CoordSet {
    /// An empty set.
    pub fn new() -> Self {
        Self { coords: Vec::new() }
    }

    /// Add a coordinate at the end.
    pub fn push(&mut self, info: CoordInfo) {
        self.coords.push(info);
    }

    /// All-discrete coord set from a name list. Convenience
    /// for tests and discrete-only call sites.
    pub fn all_discrete<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            coords: names
                .into_iter()
                .map(|n| CoordInfo {
                    name: n.into(),
                    kind: CoordKind::Discrete,
                })
                .collect(),
        }
    }

    /// Build the set for a comprehension: its names in declaration
    /// order, each classified by the clause that binds it. A name is
    /// continuous when its clause's source is a continuous space, and
    /// discrete otherwise, wherever the clause sits in the tree: the
    /// position of a name among the axes of a hybrid index says nothing
    /// of its kind, since that index lists its discrete axes first, and
    /// a filter's output keeps no index at all. A name bound more than
    /// once (the arms of a union) is continuous if any binding is.
    pub fn of(comprehension: &Comprehension) -> Self {
        let mut coords: Vec<CoordInfo> = Vec::new();
        collect_kinds(comprehension, &mut coords);
        Self { coords }
    }

    /// The coordinates, in declaration order.
    pub fn iter(&self) -> impl Iterator<Item = &CoordInfo> {
        self.coords.iter()
    }

    /// The names, in declaration order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.coords.iter().map(|c| c.name.as_str())
    }

    /// The coordinate named, if any.
    pub fn get(&self, name: &str) -> Option<&CoordInfo> {
        self.coords.iter().find(|c| c.name == name)
    }

    /// Whether the named coordinate is continuous.
    pub fn is_continuous(&self, name: &str) -> bool {
        matches!(self.get(name).map(|c| c.kind), Some(CoordKind::Continuous))
    }

    /// Whether the set has the named coordinate.
    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// The number of coordinates.
    pub fn len(&self) -> usize {
        self.coords.len()
    }

    /// Whether the set has no coordinate.
    pub fn is_empty(&self) -> bool {
        self.coords.is_empty()
    }
}

impl Default for CoordSet {
    fn default() -> Self {
        Self::new()
    }
}

/// Record each clause's name and kind, in declaration order.
fn collect_kinds(comprehension: &Comprehension, coords: &mut Vec<CoordInfo>) {
    match comprehension {
        Comprehension::Clause { name, .. } => {
            let continuous = matches!(
                comprehension.metadata().index_addressable,
                Some(IndexFn::Continuous { .. })
            );
            match coords.iter_mut().find(|c| c.name == *name) {
                Some(seen) if continuous => seen.kind = CoordKind::Continuous,
                Some(_) => {}
                None => coords.push(CoordInfo {
                    name: name.clone(),
                    kind: if continuous {
                        CoordKind::Continuous
                    } else {
                        CoordKind::Discrete
                    },
                }),
            }
        }
        Comprehension::Cartesian { children }
        | Comprehension::Zip { children, .. }
        | Comprehension::Union { children } => {
            for child in children {
                collect_kinds(child, coords);
            }
        }
        Comprehension::Filter { child, .. } | Comprehension::Order { child, .. } => {
            collect_kinds(child, coords)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::spec::parse_comprehension_algebra;

    fn set(text: &str) -> CoordSet {
        CoordSet::of(&parse_comprehension_algebra(text).expect("parses"))
    }

    #[test]
    fn all_discrete_convenience() {
        let s = CoordSet::all_discrete(["k", "limit"]);
        assert_eq!(s.len(), 2);
        assert!(!s.is_continuous("k"));
        assert!(!s.is_continuous("limit"));
        assert!(s.contains("k"));
        assert!(!s.contains("missing"));
    }

    #[test]
    fn discrete_clauses_are_discrete() {
        let s = set("k in 1..4, limit in [10, 100]");
        assert_eq!(s.len(), 2);
        assert!(!s.is_continuous("k"));
        assert!(!s.is_continuous("limit"));
    }

    #[test]
    fn continuous_clauses_are_continuous() {
        let s = set("alpha in 0.0..1.0, beta in 0.0..1.0 order halton/4");
        assert!(s.is_continuous("alpha"));
        assert!(s.is_continuous("beta"));
    }

    /// A name's kind is its clause's, whichever side of a discrete
    /// clause it is written on.
    #[test]
    fn a_hybrid_space_classifies_each_name_by_its_clause() {
        let s = set("k in 0..5, theta in 0.0..1.0 order halton/4");
        assert!(!s.is_continuous("k"));
        assert!(s.is_continuous("theta"));
        let s = set("theta in 0.0..1.0, k in 0..5 order halton/4");
        assert!(s.is_continuous("theta"));
        assert!(!s.is_continuous("k"));
    }

    /// A filter's output has no index function; the names under it
    /// keep their clauses' kinds.
    #[test]
    fn a_filter_keeps_its_clauses_kinds() {
        let s = set("theta in 0.0..1.0, k in 0..5 where {k} > 1 order halton/4");
        assert!(s.is_continuous("theta"));
        assert!(!s.is_continuous("k"));
    }
}

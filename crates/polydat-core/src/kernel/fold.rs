// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The record of a source's compile-constant fold.
//!
//! A source that is built for more than one engine (a `for` body, a
//! scope module, a tile's projection body) is folded once: by the first
//! program built from it, on whichever engine that is. That build
//! evaluates each compile-constant node through its `eval` and writes
//! its values, `None` included, into the source's [`FoldRecord`], and
//! every later program of the same source takes the values from the
//! record and runs none of the steps (engines.md §3.1).
//!
//! A step is named in the record by what is the same in every program
//! of the source: the canonical hash of its node, which covers the
//! node's function, its constants and the canonical hashes of the
//! constant nodes it reads (scope_model.md §8), and its ordinal among
//! the compile-constant nodes with that hash, in graph order. A
//! compile-constant node reads compile-constant nodes alone, and no
//! engine fuses one into a cone or a segment with a node that is not,
//! so the name is the same in the graph the compiler resolved and in
//! the graph an engine made of it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::ast::Value;

/// The name of a compile-constant step in a [`FoldRecord`]: its node's
/// canonical hash, and its ordinal among the compile-constant nodes of
/// the graph that have that hash, in graph order.
pub(crate) type FoldKey = ([u8; 32], u32);

/// What the first build of a source folded: the output values of each
/// compile-constant step, and the records of the sources nested in it.
///
/// One record belongs to one source. A `for` body's
/// [`BodySource`](crate::dsl::traversal::BodySource), a
/// [`ScopeModule`](crate::kernel::subcontext::ScopeModule) and a tile's
/// projection body each hold their own, and hand it to every program
/// they build. A root program is built once and keeps none of its own
/// values: its record holds only the records of the sources inside it.
///
/// A host that compiles one source on several engines itself, and wants
/// the source folded once across them, passes the same record in
/// [`CompileOptions::folds`](crate::dsl::compile::CompileOptions::folds)
/// to each compile.
pub struct FoldRecord {
    /// Each folded step's output values, in port order, each the value
    /// its node's `eval` answered, `Value::None` included. `None` for a
    /// record that keeps no values of its own.
    values: Option<Mutex<HashMap<FoldKey, Arc<[Value]>>>>,
    /// The records of the sources nested in this one, by where each
    /// stands in it.
    children: Mutex<HashMap<String, Arc<FoldRecord>>>,
}

impl FoldRecord {
    /// The record of a source that may be built more than once: the
    /// first program built with it folds the source's compile-constant
    /// steps, and every later one is given their values.
    pub fn new() -> Arc<Self> {
        Arc::new(FoldRecord {
            values: Some(Mutex::new(HashMap::new())),
            children: Mutex::new(HashMap::new()),
        })
    }

    /// The record of a source that is built once: it keeps no values,
    /// and holds the records of the sources nested in it.
    pub(crate) fn once() -> Arc<Self> {
        Arc::new(FoldRecord {
            values: None,
            children: Mutex::new(HashMap::new()),
        })
    }

    /// Whether this record keeps the values of its source's steps.
    pub(crate) fn keeps(&self) -> bool {
        self.values.is_some()
    }

    /// The record of the source nested in this one at `place`, made on
    /// the first ask and the same one on every ask after, so a nested
    /// source that is lowered again when its parent is built for
    /// another engine is still folded once.
    pub(crate) fn child(&self, place: &str) -> Arc<FoldRecord> {
        self.children
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(place.to_string())
            .or_insert_with(FoldRecord::new)
            .clone()
    }

    /// The output values recorded for the step `key`, in port order.
    pub(crate) fn get(&self, key: &FoldKey) -> Option<Arc<[Value]>> {
        self.values
            .as_ref()?
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(key)
            .cloned()
    }

    /// Record the output values of the step `key`, in port order. The
    /// first record of a step stands: a step is folded once.
    pub(crate) fn put(&self, key: FoldKey, values: Arc<[Value]>) {
        if let Some(recorded) = &self.values {
            recorded
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .entry(key)
                .or_insert(values);
        }
    }

    /// How many steps this record holds values for.
    pub fn len(&self) -> usize {
        self.values.as_ref().map_or(0, |v| {
            v.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len()
        })
    }

    /// Whether this record holds no step's values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl std::fmt::Debug for FoldRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FoldRecord")
            .field("keeps", &self.keeps())
            .field("steps", &self.len())
            .finish_non_exhaustive()
    }
}

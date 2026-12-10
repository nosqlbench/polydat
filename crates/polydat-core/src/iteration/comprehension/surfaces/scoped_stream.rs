// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `ScopedKernelStream<K>` — second-order consumption surface
//! (comprehension_forms.md §9.5).
//!
//! Wraps a [`CoordinateStream`] + a parent `K`. Each
//! `advance()` pulls one coord tuple from the underlying IR
//! and applies `parent.scope(&coords)` to produce a
//! [`ScopedKernelInstance`].
//!
//! Per §9.5.2's independence contract: this stream's
//! cursor is **independent** of any other `CoordinateStream`
//! or `ScopedKernelStream` instantiated from the same
//! `CompiledComprehension`. Pulling from this stream does NOT
//! advance any sibling.

use std::sync::Arc;

use crate::iteration::comprehension::ir::Program;

use super::coord_stream::CoordinateStream;
use super::instance::{KernelScope, ScopedKernelInstance};
use super::scope_once::scope_once_with;
use crate::iteration::comprehension::runtime::RuntimeError;

/// Second-order stream. Each `advance()` yields one
/// `ScopedKernelInstance<K::Scoped>`, `None`, or the coordinate
/// stream's error.
///
/// Construct via [`crate::iteration::comprehension::surfaces::CompiledComprehension::scoped_kernel_stream`].
pub struct ScopedKernelStream<K: KernelScope> {
    /// Underlying first-order stream. Owns its dispense
    /// cursor; independent of any sibling streamer.
    coord_stream: CoordinateStream,
    /// Captured parent kernel. Each `advance` uses `scope`
    /// against this same parent.
    parent: K,
}

impl<K: KernelScope> ScopedKernelStream<K> {
    pub(crate) fn new(program: Arc<Program>, parent: K) -> Self {
        let coord_stream = CoordinateStream::new(program);
        Self {
            coord_stream,
            parent,
        }
    }

    /// Pull the next scoped instance. Internally:
    /// 1. Pull one coord tuple from the underlying
    ///    `CoordinateStream`.
    /// 2. Apply `parent.scope(&coords)` (comprehension_forms.md §9.5.3's
    ///    `scope_once` semantic).
    /// 3. Return the wrapped instance.
    ///
    /// The coordinate stream's error, where it is found, ends this
    /// stream the same way. A tuple the parent's `scope` refuses is
    /// [`RuntimeError::ScopeBind`], naming the tuple; the stream has
    /// already moved past it, so the next `advance` binds the next
    /// tuple.
    pub fn advance(&mut self) -> Result<Option<ScopedKernelInstance<K::Scoped>>, RuntimeError> {
        self.coord_stream
            .advance()?
            .map(|coords| scope_once_with(&self.parent, &coords))
            .transpose()
    }
}

impl<K: KernelScope> Iterator for ScopedKernelStream<K> {
    type Item = Result<ScopedKernelInstance<K::Scoped>, RuntimeError>;

    /// The next instance, or the error of the coordinate stream that
    /// ends the stream (after which `None`), or the
    /// [`RuntimeError::ScopeBind`] of a tuple the parent's `scope`
    /// refuses, which is followed by the next tuple's instance.
    fn next(&mut self) -> Option<Self::Item> {
        let coords = self.coord_stream.next()?;
        Some(coords.and_then(|coords| scope_once_with(&self.parent, &coords)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::ast::Comprehension;
    use crate::iteration::comprehension::source::{LiteralValue, Source};
    use crate::iteration::comprehension::strategies::{Tuple, TupleValue};
    use crate::iteration::comprehension::surfaces::compile;

    #[derive(Debug, Clone)]
    struct MockKernel(String);

    impl KernelScope for MockKernel {
        type Scoped = (String, Vec<(String, TupleValue)>);
        fn scope(&self, coords: &Tuple) -> Result<Self::Scoped, crate::KernelError> {
            Ok((self.0.clone(), coords.bindings.clone()))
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
    fn advance_produces_scoped_instances() {
        let compiled = compile(&clause("k", &[1, 2, 3])).unwrap();
        let parent = MockKernel("p".into());
        let mut stream = compiled.scoped_kernel_stream(parent);
        let mut count = 0;
        while let Some(inst) = stream.advance().unwrap() {
            assert_eq!(inst.scoped.0, "p");
            assert_eq!(inst.coords.bindings.len(), 1);
            count += 1;
        }
        assert_eq!(count, 3);
    }

    #[test]
    fn dispense_order_matches_coord_stream() {
        let compiled = compile(&clause("k", &[10, 20, 30])).unwrap();
        let parent = MockKernel("p".into());
        let coord_values: Vec<TupleValue> = compiled
            .coordinate_stream()
            .map(|t| t.unwrap().bindings[0].1.clone())
            .collect();
        let scoped_values: Vec<TupleValue> = compiled
            .scoped_kernel_stream(parent)
            .map(|inst| inst.unwrap().coords.bindings[0].1.clone())
            .collect();
        assert_eq!(coord_values, scoped_values);
    }
}

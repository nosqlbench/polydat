// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Immutable IR Program wrapper — comprehension_forms.md §9.1.
//!
//! `Program` is the public surface of the compiled IR. It's
//! `#[non_exhaustive]` and accessible by value but cannot be built or
//! mutated outside this module tree: `ir::compile::compile` is the
//! only path from AST to IR (the optimizer, §10, is the AST→AST
//! pass the compile stage runs before it), it takes a
//! [`Validated`](crate::iteration::comprehension::validate::Validated)
//! tree, and the resulting program is frozen. A program serializes,
//! for display and diagnostics, and does not deserialize: a program
//! read back from bytes would be one no validation stands behind
//! (comprehension_forms.md §9.6).

use serde::Serialize;

use super::op::Op;

/// An immutable IR program — a finite, ordered sequence of
/// [`Op`]s ending in [`Op::Dispense`].
///
/// `Program` is the immutable public API of
/// comprehension_forms.md §9.1. `ir::compile::compile` is the only
/// way to obtain one, from a validated tree; consumers read via `ops`
/// and [`stack_depth`](Program::stack_depth).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[non_exhaustive]
pub struct Program {
    ops: Vec<Op>,
}

impl Program {
    /// Construct a Program from the ops the compiler emitted. Visible
    /// to the IR modules only: the compiler is the caller.
    pub(super) fn new(ops: Vec<Op>) -> Self {
        Self { ops }
    }

    /// The opcode sequence. Borrowed; the program owns the
    /// vec.
    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// Number of opcodes.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the program has no opcode.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Maximum stack depth this program reaches during
    /// interpretation. Used by the bounds checker (§9.3's
    /// `O(depth(C))` operator-stack term).
    pub fn stack_depth(&self) -> usize {
        let mut depth: i64 = 0;
        let mut max_depth: i64 = 0;
        for op in &self.ops {
            let (pop, push) = op.stack_effect();
            depth -= pop as i64;
            depth += push as i64;
            if depth > max_depth {
                max_depth = depth;
            }
        }
        max_depth as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::ir::op::CartesianHold;
    use crate::iteration::comprehension::source::Source;
    use crate::iteration::comprehension::strategy::ZipMode;

    fn push_clause(name: &str) -> Op {
        Op::PushClause {
            name: name.into(),
            source: Source::Literal { values: vec![] },
        }
    }

    #[test]
    fn stack_depth_simple() {
        // PUSH, PUSH, CARTESIAN(2), DISPENSE — max depth 2.
        let p = Program::new(vec![
            push_clause("a"),
            push_clause("b"),
            Op::Cartesian {
                n: 2,
                hold: CartesianHold::Positional,
            },
            Op::Dispense,
        ]);
        assert_eq!(p.stack_depth(), 2);
    }

    #[test]
    fn stack_depth_nested() {
        // PUSH, PUSH, PUSH, CARTESIAN(3), DISPENSE — max depth 3.
        let p = Program::new(vec![
            push_clause("a"),
            push_clause("b"),
            push_clause("c"),
            Op::Cartesian {
                n: 3,
                hold: CartesianHold::Positional,
            },
            Op::Dispense,
        ]);
        assert_eq!(p.stack_depth(), 3);
    }

    #[test]
    fn stack_depth_zip_then_cartesian() {
        // PUSH a, PUSH b, ZIP(2), PUSH c, CARTESIAN(2)
        let p = Program::new(vec![
            push_clause("a"),
            push_clause("b"),
            Op::Zip {
                n: 2,
                mode: ZipMode::Strict,
                operands: Vec::new(),
            },
            push_clause("c"),
            Op::Cartesian {
                n: 2,
                hold: CartesianHold::Positional,
            },
            Op::Dispense,
        ]);
        assert_eq!(p.stack_depth(), 2);
    }

    /// A program serializes as its ops, for display; it has no
    /// deserializer to read one back through.
    #[test]
    fn serializes_its_ops() {
        let p = Program::new(vec![push_clause("a"), Op::Dispense]);
        let json: serde_json::Value = serde_json::to_value(&p).unwrap();
        assert_eq!(json["ops"].as_array().map(Vec::len), Some(2));
        assert_eq!(json["ops"][0]["op"], "push_clause");
        assert_eq!(json["ops"][1]["op"], "dispense");
    }

    /// A program and a validated tree cannot be read back from bytes:
    /// neither implements `Deserialize`, so neither can be produced
    /// from input no validation stands behind
    /// (comprehension_forms.md §9.6). The check is made when this test
    /// is compiled.
    #[test]
    fn a_program_and_a_validated_tree_do_not_deserialize() {
        use crate::iteration::comprehension::validate::Validated;
        use std::marker::PhantomData;

        /// Answers whether `T` deserializes: the inherent constant
        /// applies only when it does, and otherwise the trait's
        /// default is read.
        struct Probe<T>(PhantomData<T>);
        trait Fallback {
            const DESERIALIZES: bool = false;
        }
        impl<T> Fallback for Probe<T> {}
        #[allow(dead_code)]
        impl<T: serde::de::DeserializeOwned> Probe<T> {
            const DESERIALIZES: bool = true;
        }

        const {
            assert!(Probe::<Op>::DESERIALIZES, "the probe sees a type that does");
            assert!(!Probe::<Program>::DESERIALIZES);
            assert!(!Probe::<Validated>::DESERIALIZES);
        }
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The interpreter's reading of a free widening (type_system.md §6.1).
//!
//! A widening whose carrier word is the same in both types is no node:
//! the consumer is wired to the producer itself, and every compiled
//! engine reads the producer's slot as the consumer's port type. The
//! interpreter gathers `Value`s, and a `Value::Bool` is not the `Value`
//! of an integer, nor a `u32`'s `Value::U64` that of an `i64`. So the
//! interpreter's program holds each node that reads such a wire inside a
//! [`WidenedReads`], which converts those inputs and calls the node.
//! Every other node is the program's own, and the interpreter's
//! per-node path is the same for it as for a program with no widening.

use crate::ast::{
    Commutativity, CompiledMembersKit, CompiledSlotKit, CompiledU64MaybeOp, CompiledU64Op,
    FusionSubgraph, NodeMeta, PolydatNode, PortType, Purity, ScratchBuf, ScratchElem, SimdVariant,
    Value,
};

/// A node of the interpreter's program that reads some input through a
/// free widening whose `Value` carrier changes
/// (`compile::assembly::changes_carrier`): it converts those inputs to
/// the carrier of the type each port reads (`compile::assembly::widen_word`)
/// and evaluates the node it holds over them.
///
/// It is the node it holds in every other respect: its metadata, name,
/// purity, `None` handling and compiled forms are the held node's, so
/// `explain`, `Kernel::regions`, the constant fold and the tier probes
/// see that node. Only the interpreter's program holds one; no compiled
/// engine is built from it.
pub(crate) struct WidenedReads {
    /// The node that reads the inputs.
    inner: Box<dyn PolydatNode>,
    /// The ports it reads through a free widening, each with the type
    /// the port reads its wire as.
    widened: Box<[(usize, PortType)]>,
}

impl WidenedReads {
    /// `node`, reading the inputs `widened` names as the types given;
    /// `node` itself when `widened` is empty.
    pub(crate) fn wrap(
        node: Box<dyn PolydatNode>,
        widened: Box<[(usize, PortType)]>,
    ) -> Box<dyn PolydatNode> {
        if widened.is_empty() {
            node
        } else {
            Box::new(Self {
                inner: node,
                widened,
            })
        }
    }

    /// Fill `buf` with `inputs`, each widened input in its port type's
    /// carrier.
    fn widen_into(&self, inputs: &[Value], buf: &mut Vec<Value>) {
        buf.clear();
        buf.extend_from_slice(inputs);
        for &(port, to) in self.widened.iter() {
            if let Some(slot) = buf.get_mut(port) {
                let value = std::mem::replace(slot, Value::None);
                *slot = crate::compile::assembly::widen_word(value, to);
            }
        }
    }
}

impl PolydatNode for WidenedReads {
    fn meta(&self) -> &NodeMeta {
        self.inner.meta()
    }

    fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
        let mut buf = Vec::with_capacity(inputs.len());
        self.widen_into(inputs, &mut buf);
        self.inner.eval(&buf, outputs);
    }

    /// The held node's scratch, then one buffer of `Value`s this node
    /// widens the inputs into, so a state evaluates it without
    /// allocating.
    fn scratch_layout(&self) -> Vec<ScratchElem> {
        let mut layout = self.inner.scratch_layout();
        layout.push(ScratchElem::Value);
        layout
    }

    fn eval_in(&self, scratch: &mut [ScratchBuf], inputs: &[Value], outputs: &mut [Value]) {
        match scratch.split_last_mut() {
            Some((ScratchBuf::Value(buf), inner)) => {
                let mut taken = std::mem::take(buf);
                self.widen_into(inputs, &mut taken);
                self.inner.eval_in(inner, &taken, outputs);
                *buf = taken;
            }
            // A state built from another layout: widen into a buffer of
            // its own.
            _ => {
                let mut buf = Vec::with_capacity(inputs.len());
                self.widen_into(inputs, &mut buf);
                self.inner.eval_in(scratch, &buf, outputs);
            }
        }
    }

    fn commutativity(&self) -> Commutativity {
        self.inner.commutativity()
    }

    fn accepts_none_inputs(&self) -> bool {
        self.inner.accepts_none_inputs()
    }

    fn may_answer_none(&self) -> bool {
        self.inner.may_answer_none()
    }

    fn compiled_u64(&self) -> Option<CompiledU64Op> {
        self.inner.compiled_u64()
    }

    fn compiled_u64_maybe(&self) -> Option<CompiledU64MaybeOp> {
        self.inner.compiled_u64_maybe()
    }

    fn compiled_slot(
        &self,
        wire_types: &[PortType],
        engine: crate::compile::select::Engine,
    ) -> Option<CompiledSlotKit> {
        self.inner.compiled_slot(wire_types, engine)
    }

    fn compiled_slot_members(
        &self,
        wire_types: &[PortType],
        engine: crate::compile::select::Engine,
    ) -> Option<CompiledMembersKit> {
        self.inner.compiled_slot_members(wire_types, engine)
    }

    fn jit_constants(&self) -> Vec<u64> {
        self.inner.jit_constants()
    }

    fn late_template(&self) -> Option<(&dyn PolydatNode, usize)> {
        self.inner.late_template()
    }

    fn purity(&self) -> Purity {
        self.inner.purity()
    }

    fn simd_variant(&self) -> Option<SimdVariant> {
        self.inner.simd_variant()
    }

    fn fusion_subgraph(&self) -> Option<FusionSubgraph<'_>> {
        self.inner.fusion_subgraph()
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! How a compiled step runs a node that takes a `None` input itself
//! (none_semantics.md Rule 2).
//!
//! A compiled closure reads slot bits, and a slot's bits do not say
//! that the slot holds `None`: that is kept in the kernel's mask. So a
//! node that consumes a `None` (`default_or`, `to_json`, a tile's
//! render) cannot be given one through its closure. When any input of
//! such a step is `None`, the step runs the node's own evaluation
//! over typed values instead, which is the evaluation the interpreter
//! runs: the inputs are decoded from their slots, with `None` for the
//! masked ones, and the outputs are written back the way the closure
//! writes them, a carrier as its bits and a by-reference value into
//! the scratch entry the step publishes that output from.
//!
//! The path is taken only when a `None` is present, which is when an
//! extern has no value. With none present the step runs its closure.

use crate::ast::{PolydatNode, PortType, ScratchBuf, SlotColor, SlotShape, Value};

/// Where one output port's value goes.
#[derive(Clone, Copy)]
enum Home {
    /// One slot of carrier bits.
    Carrier,
    /// Two slots of limbs, low word first.
    Limbs,
    /// The scratch entry at this index of the kernel's arena, published
    /// as its `(ptr, len)` pair.
    Scratch(usize),
}

/// The typed evaluation of one None-accepting step.
pub(crate) struct NonePath {
    /// The node, as an index into the kernel's node table.
    node: usize,
    /// Per input port: its offset among the step's input slots and the
    /// type of the wire feeding it.
    inputs: Vec<(usize, PortType)>,
    /// Per output port: its offset among the step's output slots, its
    /// width in slots, and where its value goes.
    outputs: Vec<(usize, usize, Home)>,
}

impl NonePath {
    /// The path for `node`, the program's node `index`, fed by wires of
    /// `wire_types`. `output_slots` are the step's output slots in port
    /// order and `pairs` the `(first slot, arena index)` of each of its
    /// scratch-backed outputs.
    ///
    /// Fails for a node with a by-reference output that no scratch
    /// entry backs: there is nowhere for the value to live, so the
    /// engine refuses the node and it runs where it can be evaluated
    /// exactly.
    pub(crate) fn new(
        node: &dyn PolydatNode,
        index: usize,
        wire_types: &[PortType],
        output_slots: &[usize],
        pairs: &[(usize, usize)],
    ) -> Result<Self, String> {
        let mut offset = 0;
        let inputs = wire_types
            .iter()
            .map(|ty| {
                let at = offset;
                offset += ty.slot_width();
                (at, *ty)
            })
            .collect();
        let mut offset = 0;
        let mut outputs = Vec::with_capacity(node.meta().outs.len());
        for port in &node.meta().outs {
            let width = port.typ.slot_width();
            let home = match port.typ.slot_color() {
                SlotColor::Imm1 => Home::Carrier,
                SlotColor::Imm2 => Home::Limbs,
                SlotColor::Ref2 => {
                    let first = output_slots[offset];
                    let entry = pairs
                        .iter()
                        .find(|(slot, _)| *slot == first)
                        .ok_or_else(|| {
                            format!(
                                "node '{}' takes a `None` input itself, and its {} output '{}' \
                             has no storage of the step's own to hold what it would answer \
                             (docs/design/none_semantics.md Rule 2)",
                                node.meta().name,
                                port.typ,
                                port.name
                            )
                        })?;
                    Home::Scratch(entry.1)
                }
            };
            outputs.push((offset, width, home));
            offset += width;
        }
        Ok(NonePath {
            node: index,
            inputs,
            outputs,
        })
    }

    /// Evaluate the node over typed values. `gather` holds the step's
    /// input slots and `input_none` says which of them hold `None`;
    /// `scatter` receives the output slots and `output_none` which of
    /// them hold `None`. `scratch` is the kernel's whole arena.
    pub(crate) fn run(
        &self,
        nodes: &[Box<dyn PolydatNode>],
        gather: &[u64],
        input_none: impl Fn(usize) -> bool,
        scatter: &mut [u64],
        output_none: &mut [bool],
        scratch: &mut [ScratchBuf],
    ) {
        let node = &nodes[self.node];
        let inputs: Vec<Value> = self
            .inputs
            .iter()
            .map(|&(at, ty)| {
                if input_none(at) {
                    Value::None
                } else {
                    crate::compile::marshal::decode_slot(&gather[at..at + ty.slot_width()], ty)
                }
            })
            .collect();
        let mut values = vec![Value::None; self.outputs.len()];
        node.eval(&inputs, &mut values);
        for (value, &(at, width, home)) in values.iter().zip(&self.outputs) {
            let none = matches!(value, Value::None);
            output_none[at..at + width].fill(none);
            if none {
                continue;
            }
            match (home, value) {
                (Home::Carrier, Value::U64(n)) => scatter[at] = *n,
                (Home::Carrier, Value::I64(n)) => scatter[at] = *n as u64,
                (Home::Carrier, Value::F64(f)) => scatter[at] = f.to_bits(),
                (Home::Carrier, Value::Bool(b)) => scatter[at] = u64::from(*b),
                (
                    Home::Limbs,
                    Value::U128(limbs) | Value::I128(limbs) | Value::Reg128(limbs, _),
                ) => {
                    scatter[at] = limbs.0[0];
                    scatter[at + 1] = limbs.0[1];
                }
                (Home::Scratch(entry), value) => {
                    scratch[entry].set_from_value(value);
                    (scatter[at], scatter[at + 1]) = scratch[entry].ptr_len();
                }
                (_, other) => panic!(
                    "node '{}' answered a {} where its output port declares another type",
                    node.meta().name,
                    other.port_type()
                ),
            }
        }
    }
}

// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! How compiled code evaluates a node over typed values when a `None`
//! is present (none_semantics.md Rule 1 and Rule 2).
//!
//! A compiled closure and native code read slot bits, and a slot's
//! bits do not say that the slot holds `None`: that is kept in the
//! kernel's mask. So a node that consumes a `None` (`default_or`,
//! `to_json`, a tile's render) cannot be given one through its closure
//! or inside a native segment. [`NonePath`] is the one evaluation of a
//! node over typed values from slots, which is the evaluation the
//! interpreter runs: the inputs are decoded from their slots, with
//! `None` for the masked ones, and the outputs are written back the
//! way compiled code writes them, a carrier as its bits and a
//! by-reference value into the scratch entry that output is published
//! from.
//!
//! Two kinds of step use it:
//!
//! - A closure step whose node takes a `None` itself runs it when any
//!   of its inputs is `None`.
//! - A native segment with such a member runs a `SegmentPath` when a
//!   `None` arrives on one of its boundary inputs: every member is
//!   evaluated in order, each through its own [`NonePath`], with
//!   Rule 1 applied to the members that do not take a `None`. The
//!   segment then answers what its nodes would have answered un-fused.
//!
//! Either path is taken only when a `None` is present, which is when an
//! extern has no value. With none present the step runs its closure or
//! its native code.

use crate::ast::{PolydatNode, PortType, ScratchBuf, SlotColor, SlotShape, Value};
use crate::compile::fold::{carrier_bits, limbs_of, scratch_holds};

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

/// The evaluation of one node over typed values from slots.
pub(crate) struct NonePath {
    /// The node, as an index into the kernel's node table.
    node: usize,
    /// Per input port: its offset among the step's input slots and the
    /// type of the wire feeding it.
    inputs: Vec<(usize, PortType)>,
    /// Per output port: its offset among the step's output slots, its
    /// declared type, and where its value goes.
    outputs: Vec<(usize, PortType, Home)>,
}

impl NonePath {
    /// The path for `node`, the program's node `index`, fed by wires of
    /// `wire_types`. `output_slots` are the node's output slots in port
    /// order and `pairs` the `(first slot, arena index)` of each of its
    /// scratch-backed outputs.
    ///
    /// Fails for a node with a by-reference output that no scratch
    /// entry backs: there is nowhere for the value to live.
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
                                "node '{}' is evaluated over typed values when a `None` \
                                 reaches it, and its {} output '{}' has no storage of the \
                                 step's own to hold what it would answer \
                                 (docs/design/none_semantics.md Rule 2)",
                                node.meta().name,
                                port.typ,
                                port.name
                            )
                        })?;
                    Home::Scratch(entry.1)
                }
            };
            outputs.push((offset, port.typ, home));
            offset += width;
        }
        Ok(NonePath {
            node: index,
            inputs,
            outputs,
        })
    }

    /// Evaluate the node over a kernel's buffer: its inputs are read
    /// from `input_slots` of `buffer`, with `None` where `none` says
    /// so, and its outputs are written to `output_slots`, each with its
    /// place in `none` set or cleared. `gather` and `scatter` are the
    /// kernel's transfer buffers, at least as long as the slot lists,
    /// and `scratch` is the kernel's whole arena.
    ///
    /// Kept out of line: it runs only while a `None` is present, and
    /// its callers are the step functions every evaluation inlines.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_over(
        &self,
        nodes: &[Box<dyn PolydatNode>],
        input_slots: &[usize],
        output_slots: &[usize],
        buffer: &mut [u64],
        none: &mut [bool],
        gather: &mut [u64],
        scatter: &mut [u64],
        scratch: &mut [ScratchBuf],
    ) {
        for (i, &slot) in input_slots.iter().enumerate() {
            gather[i] = buffer[slot];
        }
        let n_out = output_slots.len();
        let mut output_none = vec![false; n_out];
        self.run(
            nodes,
            gather,
            |i| none[input_slots[i]],
            &mut scatter[..n_out],
            &mut output_none,
            scratch,
        );
        for (i, &slot) in output_slots.iter().enumerate() {
            none[slot] = output_none[i];
            if !output_none[i] {
                buffer[slot] = scatter[i];
            }
        }
    }

    /// Evaluate the node over typed values. `gather` holds the node's
    /// input slots and `input_none` says which of them hold `None`;
    /// `scatter` receives the output slots and `output_none` which of
    /// them hold `None`. `scratch` is the kernel's whole arena.
    fn run(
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
        for (port, (value, &(at, ty, home))) in values.iter().zip(&self.outputs).enumerate() {
            let none = matches!(value, Value::None);
            output_none[at..at + ty.slot_width()].fill(none);
            if none {
                continue;
            }
            // Encoded by the port's declared type, as a fold seeds a
            // slot (`compile::fold`): a value of another type has no
            // bits in this port, and is a failure of the node, which
            // the step's guard reports under the node's name.
            let written = match home {
                Home::Carrier => carrier_bits(ty, value).map(|bits| scatter[at] = bits),
                Home::Limbs => limbs_of(ty, value).map(|limbs| {
                    scatter[at] = limbs[0];
                    scatter[at + 1] = limbs[1];
                }),
                Home::Scratch(entry) => scratch_holds(&scratch[entry], ty, value).then(|| {
                    scratch[entry].set_from_value(value);
                    (scatter[at], scatter[at + 1]) = scratch[entry].ptr_len();
                }),
            };
            if written.is_none() {
                let meta = node.meta();
                panic!(
                    "node '{}' answered a {} on its output '{}', which declares {}",
                    meta.name,
                    value.type_name(),
                    meta.outs[port].name,
                    ty
                );
            }
        }
    }
}

/// One member of a native segment, for the segment's typed evaluation.
#[cfg(feature = "jit")]
pub(crate) struct SegmentMember {
    /// The member's evaluation over typed values.
    pub(crate) path: NonePath,
    /// The buffer slots the member reads, in port order.
    pub(crate) input_slots: Vec<usize>,
    /// The buffer slots the member writes, in port order.
    pub(crate) output_slots: Vec<usize>,
    /// The member takes a `None` input itself (none_semantics.md
    /// Rule 2); one that does not answers `None` for one (Rule 1).
    pub(crate) takes_none: bool,
}

/// The typed evaluation of a native segment that holds a member taking
/// a `None` input itself: what the segment does in place of its native
/// code when a `None` arrives on one of its boundary inputs
/// (engines.md §3.3).
///
/// The members are evaluated one by one in the segment's order, which
/// is the order its native code runs them, and each writes the slots
/// native code would have written, so the next member and every later
/// step read them as they read a native run's.
#[cfg(feature = "jit")]
pub(crate) struct SegmentPath {
    members: Vec<SegmentMember>,
    /// The slot where the segment names the member it is in, as its
    /// native code does before a helper call, for the failure path
    /// (engines.md §3.4).
    tracker: usize,
}

#[cfg(feature = "jit")]
impl SegmentPath {
    /// The path over `members`, in the segment's order, naming the
    /// running member in the slot `tracker`.
    pub(crate) fn new(members: Vec<SegmentMember>, tracker: usize) -> Self {
        SegmentPath { members, tracker }
    }

    /// Evaluate every member over `buffer`. A member that does not take
    /// a `None` and has one among its inputs marks its outputs `None`
    /// without running; every other member runs over typed values. A
    /// member's panic leaves through this call with the tracker slot
    /// holding the member's position in the segment.
    ///
    /// Kept out of line, as [`NonePath::run_over`] is.
    #[cold]
    #[inline(never)]
    pub(crate) fn run(
        &self,
        nodes: &[Box<dyn PolydatNode>],
        buffer: &mut [u64],
        none: &mut [bool],
        gather: &mut [u64],
        scatter: &mut [u64],
        scratch: &mut [ScratchBuf],
    ) {
        for (position, member) in self.members.iter().enumerate() {
            if !member.takes_none && member.input_slots.iter().any(|&s| none[s]) {
                for &s in &member.output_slots {
                    none[s] = true;
                }
                continue;
            }
            buffer[self.tracker] = position as u64;
            member.path.run_over(
                nodes,
                &member.input_slots,
                &member.output_slots,
                buffer,
                none,
                gather,
                scatter,
                scratch,
            );
        }
    }
}

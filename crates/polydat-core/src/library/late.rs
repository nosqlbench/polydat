// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A node whose state constants arrive when the kernel is initialized
//! (polydat_grammar.md §8, "state constants").
//!
//! A state constant determines data a node derives once and then reads
//! (`shuffle`'s polynomial, `dist_zipf`'s lookup table, `cycle_walk`'s
//! round keys) while its code is the same for every value. When such a
//! constant takes a value fixed only at initialization, the program is
//! not specialized for it: one program image serves every value.
//!
//! - [`LateMemo`] builds the node for a tuple of late values, once per
//!   distinct tuple per program, and keeps it in an `Arc` under a small
//!   number of its own: the derived state (a `#[poly_const]` setup's
//!   output) is built once however many kernels and activations share
//!   the value.
//! - When a kernel is initialized, the late values are computed from its
//!   inputs and validated by building (or finding) their node, and the
//!   node's number is written into an input slot of the kernel's own,
//!   with each of the node's native constants (`jit_constants`) in a
//!   slot after it (`kernel::late::StateSite`).
//! - [`LateNode`] stands in the graph for the node. Its wires are the
//!   node's own, the number's slot, then the native constants' slots:
//!   an interpreted evaluation compares the number with the one it last
//!   saw, kept in the node's state entry ([`ScratchElem::State`]), and
//!   runs the node; native code reads each constant from its slot where
//!   it bakes an immediate for a value known at build (`JitOp::Late`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::ast::{
    CompiledSlotKit, NodeMeta, PolydatNode, Port, PortType, ScratchBuf, ScratchElem, Slot,
    SlotShape, SlotType, Value,
};
use crate::compile::assembly::WireRef;
use crate::dsl::factory::{BuildContext, ConstArg};

/// The number a late node's slot holds before the kernel is initialized:
/// no node.
pub(crate) const UNSET: u64 = u64::MAX;

/// One constant of a node that takes a value only when the kernel is
/// initialized: where it stands among the node's constants, its
/// parameter, and the parameter's slot type.
#[derive(Debug, Clone)]
pub(crate) struct LateParam {
    /// Its index among the node's constants.
    pub(crate) index: usize,
    /// The constant parameter.
    pub(crate) parameter: String,
    /// The parameter's slot type.
    pub(crate) slot: SlotType,
}

/// How to build a node from its late values: the call as the compiler
/// lowered it, with a placeholder at each late constant.
pub(crate) struct LateRecipe {
    pub(crate) func: String,
    pub(crate) wires: Vec<WireRef>,
    pub(crate) wire_types: Vec<PortType>,
    pub(crate) consts: Vec<ConstArg>,
    pub(crate) late: Vec<LateParam>,
    pub(crate) context: BuildContext,
}

/// What a memo holds: each node it built, by its number, and the number
/// of each tuple of values.
#[derive(Default)]
struct Built {
    nodes: Vec<Arc<dyn PolydatNode>>,
    by_value: HashMap<String, usize>,
}

/// The nodes a program built for its late values, by value: one per
/// distinct tuple, shared by every kernel of the program.
pub(crate) struct LateMemo {
    recipe: LateRecipe,
    built: Mutex<Built>,
}

impl std::fmt::Debug for LateMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LateMemo")
            .field("func", &self.recipe.func)
            .field("nodes", &self.len())
            .finish()
    }
}

/// The constant a parameter of slot type `slot` takes for `value`, as
/// the compiler turns a constant's value into its literal: an integer
/// below zero is the negated literal, read as a float; a `bool` fills
/// only a `bool` parameter.
pub(crate) fn const_arg_of(value: &Value, slot: SlotType) -> Result<ConstArg, String> {
    Ok(match value {
        Value::U64(v) => ConstArg::Int(*v),
        Value::I64(v) if *v >= 0 => ConstArg::Int(v.unsigned_abs()),
        Value::I64(v) => ConstArg::Float(*v as f64),
        Value::F64(x) => ConstArg::Float(*x),
        Value::Str(s) => ConstArg::Str(s.to_string()),
        Value::Bool(b) if slot == SlotType::ConstBool => ConstArg::Bool(*b),
        Value::Bool(b) => return Err(format!("expects {}, got bool {b}", slot.type_name())),
        Value::None => return Err("has no value when the kernel is initialized".to_string()),
        other => {
            return Err(format!(
                "expects {}, got {}",
                slot.type_name(),
                other.type_name()
            ));
        }
    })
}

impl LateMemo {
    /// The memo of `recipe`, holding nothing yet.
    pub(crate) fn new(recipe: LateRecipe) -> Arc<Self> {
        Arc::new(LateMemo {
            recipe,
            built: Mutex::new(Built::default()),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Built> {
        self.built
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The node built for `values`, one per late constant in order, and
    /// its number: built on the first ask for them, the same `Arc` and
    /// number on every ask after. A value the node refuses is the
    /// [`KernelError::Specialization`](crate::KernelError::InitConstant)
    /// the kernel's initialization reports, in the words the refusal of
    /// the literal at build uses.
    pub(crate) fn node_for(
        &self,
        values: &[Value],
    ) -> Result<(usize, Arc<dyn PolydatNode>), crate::KernelError> {
        let key = crate::kernel::late::canonical_key(values);
        let mut built = self.lock();
        if let Some(&id) = built.by_value.get(&key) {
            return Ok((id, built.nodes[id].clone()));
        }
        let r = &self.recipe;
        let func = &r.func;
        let refused = |parameter: &str, value: &Value, reason: String| {
            let prefix = format!("bad constant {func}: ");
            crate::KernelError::InitConstant {
                node: func.clone(),
                parameter: parameter.to_string(),
                value: value.clone(),
                reason: reason.strip_prefix(&prefix).unwrap_or(&reason).to_string(),
            }
        };
        let mut consts = r.consts.clone();
        for (late, value) in r.late.iter().zip(values) {
            let constant = const_arg_of(value, late.slot)
                .map_err(|e| refused(&late.parameter, value, format!("{} {e}", late.parameter)))?;
            consts[late.index] = constant;
        }
        let node =
            crate::dsl::factory::build_node(&r.context, func, &r.wires, &r.wire_types, &consts)
                .map_err(|e| {
                    let parameter = r
                        .late
                        .iter()
                        .map(|l| l.parameter.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    refused(&parameter, values.first().unwrap_or(&Value::None), e)
                })?;
        let node: Arc<dyn PolydatNode> = Arc::from(node);
        let id = built.nodes.len();
        built.nodes.push(node.clone());
        built.by_value.insert(key, id);
        Ok((id, node))
    }

    /// The node numbered `id`, which a kernel's initialization wrote
    /// into its slot.
    ///
    /// # Panics
    ///
    /// When no node has that number: a kernel run before it was
    /// initialized.
    fn node(&self, id: u64) -> Arc<dyn PolydatNode> {
        let built = self.lock();
        match built.nodes.get(id as usize) {
            Some(node) => node.clone(),
            None => panic!(
                "{}: the kernel was not initialized, and the node its constants fixed at \
                 initialization build does not exist yet",
                self.recipe.func
            ),
        }
    }

    /// How many distinct tuples of late values this memo has built a
    /// node for.
    pub(crate) fn len(&self) -> usize {
        self.lock().nodes.len()
    }
}

/// The node a kernel last ran, by its number, with the node's own
/// scratch: a kernel's state entry of a [`LateNode`].
struct LateHeld {
    id: u64,
    node: Arc<dyn PolydatNode>,
    scratch: Vec<ScratchBuf>,
}

/// The kit form of [`LateHeld`]: the node's compiled closure, and its
/// scratch where it is not the step's own.
struct LateKitHeld {
    id: u64,
    op: InnerOp,
    /// `None` where the closure's scratch is the step's own entries
    /// after the state entry, which the engine owns as it owns any
    /// step's (the storage of a by-reference output).
    scratch: Option<Vec<ScratchBuf>>,
}

/// The `u64` form of [`LateKitHeld`], for a node whose closure is a
/// plain `u64` op: the op itself.
struct LateU64Held {
    id: u64,
    op: crate::ast::CompiledU64Op,
}

impl LateU64Held {
    /// Fill `state` with the op of the node numbered `id`, and hand it
    /// back: the first read of a kernel, or the first after it was
    /// initialized again for other values.
    #[cold]
    #[inline(never)]
    fn bind<'s>(
        state: &'s mut crate::ast::NodeState,
        memo: &LateMemo,
        id: u64,
    ) -> &'s crate::ast::CompiledU64Op {
        let node = memo.node(id);
        let op = node.compiled_u64().unwrap_or_else(|| {
            panic!(
                "{}: the node built for the values the kernel holds offers no `u64` closure",
                node.meta().name
            )
        });
        state.replace(LateU64Held { id, op });
        &state
            .get_mut::<LateU64Held>()
            .expect("the entry was just filled")
            .op
    }
}

/// A node's compiled closure, in whichever form it offers.
enum InnerOp {
    U64(crate::ast::CompiledU64Op),
    U64Maybe(crate::ast::CompiledU64MaybeOp),
    Slot(crate::ast::SlotOp),
}

impl InnerOp {
    #[inline]
    fn run(&self, inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]) -> bool {
        match self {
            InnerOp::U64(op) => {
                op(inputs, outputs);
                true
            }
            InnerOp::U64Maybe(op) => op(inputs, outputs),
            InnerOp::Slot(op) => op.run(inputs, outputs, scratch),
        }
    }

    /// `node`'s own closure over wires of `own_types`, in the first form
    /// it offers, with the scratch it declares.
    ///
    /// # Panics
    ///
    /// When the node offers no closure: a node built for another value
    /// of the constants its template took offers the forms the template
    /// does.
    fn of(
        node: &dyn PolydatNode,
        own_types: &[PortType],
        engine: crate::compile::select::Engine,
    ) -> (Self, Vec<ScratchElem>) {
        if let Some(op) = node.compiled_u64() {
            (InnerOp::U64(op), Vec::new())
        } else if let Some(op) = node.compiled_u64_maybe() {
            (InnerOp::U64Maybe(op), Vec::new())
        } else if let Some(kit) = node.compiled_slot(own_types, engine) {
            (InnerOp::Slot(kit.op), kit.scratch)
        } else {
            panic!(
                "{}: the node built for the values the kernel holds offers no closure",
                node.meta().name
            )
        }
    }
}

/// A node one or more of whose state constants take a value only when
/// the kernel is initialized: the program's one image of it, which
/// every kernel runs with the node built for its own values.
pub(crate) struct LateNode {
    meta: NodeMeta,
    /// The node built from placeholders, never run: its ports, its
    /// forms, and the native lowering its values take.
    template: Box<dyn PolydatNode>,
    memo: Arc<LateMemo>,
    /// How many of the wires are the node's own; the number's slot
    /// follows them, then the native constants' slots.
    own: usize,
    /// The template's `accepts_none_inputs`, which the interpreter asks
    /// at every evaluation: answered without a second call.
    accepts_none: bool,
}

impl LateNode {
    /// The stand-in for `template` (built from placeholders, with
    /// `own` wires), reading the number of its node from the wire after
    /// those, and its `native` constants from the ones after that.
    pub(crate) fn new(
        template: Box<dyn PolydatNode>,
        memo: Arc<LateMemo>,
        own: usize,
        native: usize,
    ) -> Self {
        let mut meta = template.meta().clone();
        meta.ins
            .push(Slot::Wire(Port::new("__late_node", PortType::U64)));
        for j in 0..native {
            meta.ins.push(Slot::Wire(Port::new(
                format!("__late_const_{j}"),
                PortType::U64,
            )));
        }
        LateNode {
            meta,
            accepts_none: template.accepts_none_inputs(),
            template,
            memo,
            own,
        }
    }
}

impl PolydatNode for LateNode {
    fn meta(&self) -> &NodeMeta {
        &self.meta
    }

    /// The node of the number on its wire, evaluated over its own
    /// wires: a stateless evaluation, one that keeps no node between
    /// calls.
    fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
        let node = self.memo.node(inputs[self.own].as_u64());
        let mut scratch: Vec<ScratchBuf> = node
            .scratch_layout()
            .into_iter()
            .map(ScratchBuf::new)
            .collect();
        node.eval_in(&mut scratch, &inputs[..self.own], outputs);
    }

    fn scratch_layout(&self) -> Vec<ScratchElem> {
        vec![ScratchElem::State]
    }

    /// The node this kernel's initialization numbered, kept in the
    /// state entry, evaluated over its own wires.
    fn eval_in(&self, scratch: &mut [ScratchBuf], inputs: &[Value], outputs: &mut [Value]) {
        let id = match &inputs[self.own] {
            Value::U64(id) => *id,
            _ => UNSET,
        };
        let state = scratch[0].node_state();
        match state.get_mut::<LateHeld>() {
            Some(held) if held.id == id => {
                held.node
                    .eval_in(&mut held.scratch, &inputs[..self.own], outputs);
            }
            _ => {
                let node = self.memo.node(id);
                let mut scratch: Vec<ScratchBuf> = node
                    .scratch_layout()
                    .into_iter()
                    .map(ScratchBuf::new)
                    .collect();
                node.eval_in(&mut scratch, &inputs[..self.own], outputs);
                state.replace(LateHeld { id, node, scratch });
            }
        }
    }

    fn accepts_none_inputs(&self) -> bool {
        self.accepts_none
    }

    fn may_answer_none(&self) -> bool {
        self.template.may_answer_none()
    }

    fn purity(&self) -> crate::ast::Purity {
        self.template.purity()
    }

    /// A closure over the node this kernel's initialization numbered, in
    /// the form the node offers its own closure: the number is compared
    /// with the one the kernel ran last, and the node's closure runs
    /// over its own wires. `None` where the node offers no closure.
    fn compiled_slot(
        &self,
        wire_types: &[PortType],
        engine: crate::compile::select::Engine,
    ) -> Option<CompiledSlotKit> {
        let own_types: Vec<PortType> = wire_types.get(..self.own)?.to_vec();
        // The scratch the node's own closure declares, a by-reference
        // output's storage among it, is the step's: the engine owns it
        // after the state entry.
        let elems: Vec<ScratchElem> = if self.template.compiled_u64().is_some()
            || self.template.compiled_u64_maybe().is_some()
        {
            Vec::new()
        } else {
            self.template.compiled_slot(&own_types, engine)?.scratch
        };
        let own_slots: usize = own_types.iter().map(|t| t.slot_width()).sum();
        let memo = self.memo.clone();
        // A node whose own closure is a plain `u64` op, the common case
        // (`shuffle`, `cycle_walk`, `hash_range`, `div`): the state entry
        // holds that op itself, so a read runs it with no form to
        // dispatch on and no scratch to choose.
        if self.template.compiled_u64().is_some() && !self.template.may_answer_none() {
            return Some(CompiledSlotKit::new(
                vec![ScratchElem::State],
                move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]| {
                    let id = inputs[own_slots];
                    let state = scratch[0].node_state();
                    match state.get_mut::<LateU64Held>() {
                        Some(held) if held.id == id => (held.op)(&inputs[..own_slots], outputs),
                        _ => LateU64Held::bind(state, &memo, id)(&inputs[..own_slots], outputs),
                    }
                },
            ));
        }
        let step_elems = elems.clone();
        let run = move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]| -> bool {
            let id = inputs[own_slots];
            let (state, step) = scratch.split_at_mut(1);
            let state = state[0].node_state();
            if let Some(held) = state.get_mut::<LateKitHeld>()
                && held.id == id
            {
                let scratch = match &mut held.scratch {
                    Some(own) => own.as_mut_slice(),
                    None => step,
                };
                return held.op.run(&inputs[..own_slots], outputs, scratch);
            }
            {
                let node = memo.node(id);
                let (op, elems) = InnerOp::of(node.as_ref(), &own_types, engine);
                let scratch =
                    (elems != step_elems).then(|| elems.into_iter().map(ScratchBuf::new).collect());
                state.replace(LateKitHeld { id, op, scratch });
            }
            let held = state
                .get_mut::<LateKitHeld>()
                .expect("the entry was just filled");
            let scratch = match &mut held.scratch {
                Some(own) => own.as_mut_slice(),
                None => step,
            };
            held.op.run(&inputs[..own_slots], outputs, scratch)
        };
        let mut layout = vec![ScratchElem::State];
        layout.extend(elems);
        Some(if self.template.may_answer_none() {
            CompiledSlotKit::may_answer_none(layout, run)
        } else {
            CompiledSlotKit::new(layout, move |i, o, s| {
                run(i, o, s);
            })
        })
    }

    fn late_template(&self) -> Option<(&dyn PolydatNode, usize)> {
        Some((self.template.as_ref(), self.own + 1))
    }
}

/// How many native constants a node built from late state constants
/// carries on wires for `engine`: its `jit_constants`, where the engine
/// compiles the program to native code (native and pure native) and the
/// node's native lowering takes them from slots
/// (`codegen::late_slot_form`), and none where it does not, where the
/// node's closure or the interpreter runs it instead.
pub(crate) fn native_constants(node: &dyn PolydatNode, engine: Option<crate::Engine>) -> usize {
    // The interpreter's cones could read them too, and a late node
    // joins one when it carries them; but a cone reads each boundary
    // input as a value on every evaluation, and measured on
    // `clamp_f64(to_f64(cycle), 0.0, k)` the cone with the node in it
    // (reading the number's slot and both constants') cost more per
    // cycle than the cone without it and the node interpreted. Only the
    // engines that compile the whole program to native code carry them.
    let native = matches!(
        engine,
        None | Some(crate::Engine::Native(_)) | Some(crate::Engine::PureNative(_))
    );
    #[cfg(feature = "jit")]
    {
        if native && crate::compile::jit::late_slot_form(node) {
            return node.jit_constants().len();
        }
    }
    let _ = (node, native);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A memo builds one node per distinct tuple of values, numbers them
    /// in order, and hands the same `Arc` back for a value it has seen.
    #[test]
    fn a_memo_builds_once_per_value() {
        let memo = LateMemo::new(LateRecipe {
            func: "const_u64".to_string(),
            wires: Vec::new(),
            wire_types: Vec::new(),
            consts: vec![ConstArg::Int(1)],
            late: vec![LateParam {
                index: 0,
                parameter: "value".to_string(),
                slot: SlotType::ConstU64,
            }],
            context: BuildContext::default(),
        });
        let (ia, a) = memo.node_for(&[Value::U64(1024)]).unwrap();
        let (ib, b) = memo.node_for(&[Value::U64(4096)]).unwrap();
        let (ic, c) = memo.node_for(&[Value::U64(1024)]).unwrap();
        assert!(Arc::ptr_eq(&a, &c));
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!((ia, ib, ic), (0, 1, 0));
        assert_eq!(memo.len(), 2);
        match memo.node_for(&[Value::Str("x".into())]) {
            Err(crate::KernelError::InitConstant { parameter, .. }) => {
                assert_eq!(parameter, "value")
            }
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("a string built a u64 constant"),
        }
    }
}

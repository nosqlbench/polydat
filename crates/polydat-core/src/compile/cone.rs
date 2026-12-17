// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Cone-level JIT inside the interpreter kernel (engines.md §2, §8).
//!
//! At assembly time, maximal cones of JIT-eligible nodes with
//! scalar boundaries collapse into one synthetic `JitConeNode`
//! each, compiled to native code by the P3 codegen. The
//! cone node is an ordinary `PolydatNode`: the walker, scope
//! chains, shared cells, None propagation, node_clean caching, and
//! the enrich-and-re-raise panic contract all see a plain node.
//!
//! Boundary marshalling covers every one-slot immediate and every
//! `Ref2` kind, borrowed into its pair for the call and copied out
//! after it; interior fusion follows whatever the P3 classifier
//! accepts. Extraction is recoverable:
//! member nodes move into the cone only after codegen succeeds, so
//! a cone whose code generation fails leaves its members exactly as
//! the interpreter would have compiled them. Under `JitMode::Auto` the
//! failure is recorded on the tree's `CompileLedger` and the compile
//! goes on; under `JitMode::Force` it fails the compile (engines.md
//! §2.1).
//!
//! A component that is not convex is first split into the convex pieces
//! native code and pure native code form from it
//! (`fusion_units::convex_pieces`, engines.md §8). A cone reads at most
//! [`MAX_CONE_INPUTS`] distinct boundary inputs, and a convex piece that
//! reads more is cut into pieces within the bound, each compiled on its
//! own (engines.md §2.2).

/// The most distinct boundary inputs one cone piece reads: an
/// implementation bound on each piece, not on the component it is cut
/// from. A component over it is cut into pieces within it, and a single
/// node over it stays on the interpreter and is recorded on the ledger
/// (engines.md §2.2).
pub const MAX_CONE_INPUTS: usize = 64;

/// How much of the interpreter's graph is fused into native cones: the
/// interpreter engine's one knob, carried by
/// [`Engine::Interpreter`](crate::Engine::Interpreter) and settable per
/// assembler with `set_jit_mode`. It is a property of the kernel being
/// built, never of the process: two hosts in one process compiling
/// under different modes get the kernels they each asked for.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum JitMode {
    /// Pure interpreter, no native code: the differential baseline.
    Off,
    /// Cone extraction with the cost model (fused cones of >= 2 nodes):
    /// what a host gets when it names none.
    #[default]
    Auto,
    /// Every eligible node joins a cone (threshold 1). Used by the
    /// differential battery and for isolating marshalling regressions.
    Force,
}

#[cfg(not(feature = "jit"))]
pub(crate) fn extract_jit_cones(
    _dag: &mut super::assembly::ResolvedDag,
    _mode: JitMode,
) -> Result<(), super::assembly::AssemblyError> {
    Ok(())
}

#[cfg(feature = "jit")]
pub(crate) use jit_impl::extract_jit_cones;

#[cfg(feature = "jit")]
mod jit_impl {
    use super::{JitMode, MAX_CONE_INPUTS};
    use crate::ast::{NodeMeta, PolydatNode, Port, PortType, Purity, Slot, SlotShape, Value};
    use crate::compile::assembly::{AssemblyError, PolydatAssembler, ResolvedDag};
    use crate::compile::jit::{JitOp, classify_node_typed};
    use crate::kernel::{ConeFallback, ConeFallbackKind};
    use crate::kernel::{InputDef, InputKind, WireSource};
    use std::collections::HashMap;

    /// A fused subgraph compiled to native code, standing in the
    /// program as one ordinary node (engines.md §2). The node is shared by
    /// every state of the program; the slot buffer its native code
    /// runs over, and the scratch entries its members' kits write
    /// into, belong to the state that evaluates it, which hands them
    /// in through [`PolydatNode::eval_in`] (axiom S3).
    pub(crate) struct JitConeNode {
        meta: NodeMeta,
        code_fn: crate::compile::jit::NativeFn,
        total_slots: usize,
        /// The members' scratch entries, after the slot buffer in the
        /// cone's scratch layout, with the validator's pairs.
        scratch: crate::compile::jit::ScratchPlan,
        /// Where each member lives, for the failure path (engines.md §3.4): the
        /// member that failed is named as the program names it, with
        /// its outputs under the program's names; the cone is no frame.
        attribution: std::sync::Arc<crate::compile::Attribution>,
        /// First buffer slot per boundary input, in port order.
        in_slots: Vec<usize>,
        /// Buffer slot per output port, in `meta.outs` order.
        out_slots: Vec<usize>,
        in_types: Vec<PortType>,
        out_types: Vec<PortType>,
        /// The original member nodes, in topological order — kept alive
        /// for the LUT / constant memory the native code references,
        /// walked by identity hashing (`fusion_subgraph`), and
        /// evaluated one by one when a `None` arrives
        /// ([`Self::eval_members`]).
        members: Vec<Box<dyn PolydatNode>>,
        /// Local member wiring (`Input(i)` = this node's i-th
        /// outer input; `NodeOutput(j, p)` = member j) — the
        /// stored subgraph identity hashing recurses through.
        sub_wiring: Vec<Vec<WireSource>>,
        /// A member takes a `None` input itself (none_semantics.md
        /// Rule 2), or a boundary input may hold a `None` a node
        /// answered for present inputs (`ConePlan::sees_answer`), so
        /// the cone takes one too and evaluates its members un-fused
        /// when one arrives (engines.md §3.3).
        takes_none: bool,
        /// A member may answer `None` for present inputs, so the cone
        /// may too: its code leaves at that member, and the cone
        /// evaluates its members un-fused.
        answers: bool,
        /// Per output port: (local member index, member port).
        out_ports: Vec<(usize, usize)>,
        /// The finalized code and the kits it calls, kept alive for
        /// the life of the program.
        _module: crate::compile::jit::JitCode,
        /// How the code is called: under the catch when it calls a
        /// helper, bare otherwise.
        run: ConeRun,
    }

    /// How a cone's code is called.
    #[derive(Clone, Copy)]
    enum ConeRun {
        /// The code calls no helper and no member can answer `None`:
        /// it cannot fail and always runs to its end.
        Bare,
        /// The code calls no helper, and a member's dedicated operation
        /// may answer `None` ([`JitOp::leaves_on_none`]): it cannot
        /// fail, and may leave at that member.
        BareLeaves,
        /// The code calls a helper, which may fail or, through a kit,
        /// answer `None`: it runs under the catch.
        Caught,
    }

    impl PolydatNode for JitConeNode {
        fn meta(&self) -> &NodeMeta {
            &self.meta
        }

        fn fusion_subgraph(&self) -> Option<crate::ast::FusionSubgraph<'_>> {
            Some(crate::ast::FusionSubgraph {
                members: &self.members,
                wiring: &self.sub_wiring,
                out_ports: &self.out_ports,
            })
        }

        /// A cone with a member that takes a `None` input itself takes
        /// one too: the interpreter hands it the inputs as they are and
        /// it evaluates its members un-fused ([`Self::eval_members`]).
        /// A cone whose members all propagate a `None` does not, so
        /// the interpreter answers `None` for it without calling it
        /// (none_semantics.md Rule 1), which is what every member
        /// answers un-fused.
        fn accepts_none_inputs(&self) -> bool {
            self.takes_none
        }

        /// A cone with a member that may answer `None` for present
        /// inputs may answer one on the outputs that member reaches.
        fn may_answer_none(&self) -> bool {
            self.answers
        }

        /// The state owns the cone's slot buffer and its members'
        /// scratch entries (axiom S3): one `Slots` entry, then the
        /// entries the members' kits declared, handed in at every
        /// evaluation.
        fn scratch_layout(&self) -> Vec<crate::ast::ScratchElem> {
            let mut layout = vec![crate::ast::ScratchElem::Slots];
            layout.extend(self.scratch.elems.iter().copied());
            layout
        }

        fn eval_in(
            &self,
            scratch: &mut [crate::ast::ScratchBuf],
            inputs: &[Value],
            outputs: &mut [Value],
        ) {
            let (slots, members) = scratch.split_at_mut(1);
            let crate::ast::ScratchBuf::Slots(buf) = &mut slots[0] else {
                unreachable!("a cone's scratch is its slot buffer");
            };
            self.eval_with::<false>(buf, members, inputs, &[], &[], false, outputs)
        }

        /// An evaluation without a state's scratch (a node evaluated
        /// on its own): a buffer and entries of the call's own.
        fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
            let mut buf = crate::kernel::lines::Lines::default();
            let mut members: Vec<crate::ast::ScratchBuf> = self
                .scratch
                .elems
                .iter()
                .map(|e| crate::ast::ScratchBuf::new(*e))
                .collect();
            self.eval_with::<false>(&mut buf, &mut members, inputs, &[], &[], false, outputs)
        }
    }

    impl JitConeNode {
        /// Evaluate over `buf` and the members' scratch: the boundary
        /// inputs are borrowed into their slots for the duration of the
        /// call, the native code runs, and every output is copied out
        /// as an owned `Value` (the interpreter never holds a reference
        /// into a buffer).
        ///
        /// Native code cannot carry a `None`. A cone that takes one
        /// ([`Self::accepts_none_inputs`](PolydatNode::accepts_none_inputs))
        /// evaluates its members un-fused when an input is `None`; the
        /// interpreter never calls any other cone with one. When a
        /// member's kit answers `None`, the code leaves there and the
        /// cone evaluates its members un-fused too.
        ///
        /// The buffer keeps its slots between evaluations: every slot
        /// the code reads is a boundary input, written here at every
        /// evaluation, or one the code wrote before reading it. It is
        /// made on the first evaluation, in cache lines of its own
        /// ([`Lines`](crate::kernel::lines::Lines)), and never resized.
        ///
        /// With `LATE`, `inputs` are the boundary inputs before the ones
        /// the cone reads its late nodes' slots on, and `late` holds the
        /// words of those, which the state bound when it was initialized
        /// ([`LateConeNode`]): each is stored into its slot of
        /// `late_slots` when they were bound since the last store
        /// (`fresh`) or the buffer is new, and none is read as a value.
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn eval_with<const LATE: bool>(
            &self,
            buf: &mut crate::kernel::lines::Lines<u64>,
            members: &mut [crate::ast::ScratchBuf],
            inputs: &[Value],
            late: &[u64],
            late_slots: &[usize],
            fresh: bool,
            outputs: &mut [Value],
        ) {
            if self.takes_none && inputs.iter().any(|v| matches!(v, Value::None)) {
                return self.eval_members(inputs, late, outputs);
            }
            let mut store = fresh;
            if buf.len() != self.total_slots + 1 {
                *buf = crate::kernel::lines::Lines::filled(self.total_slots + 1, 0);
                store = true;
            }
            for (i, v) in inputs.iter().enumerate() {
                let start = self.in_slots[i];
                if crate::compile::marshal::encode_slots(v, self.in_types[i], &mut buf[start..])
                    .is_none()
                {
                    panic!(
                        "cone `{}` boundary input [{i}] expected {:?}, got {:?}",
                        self.meta.name,
                        self.in_types[i],
                        v.port_type()
                    );
                }
            }
            if LATE && store {
                for (&slot, &word) in late_slots.iter().zip(late) {
                    buf[slot] = word;
                }
            }
            // Native code names the member it is in before each helper
            // call (the slot past the layout); a failure is re-raised
            // attributed to that member with the program's context and
            // output names, and the interpreter re-raises it as is
            // (engines.md §3.4).
            let code_fn = self.code_fn;
            let cp = buf.as_ptr();
            let mp = buf.as_mut_ptr();
            let sc = members.as_mut_ptr();
            match self.run {
                // Code that calls no helper cannot fail: it runs bare.
                ConeRun::Bare => {
                    unsafe { (code_fn)(cp, mp, sc) };
                }
                // A member's dedicated operation answered `None` and
                // the code left there: as for a kit's, below.
                ConeRun::BareLeaves => {
                    if unsafe { (code_fn)(cp, mp, sc) } != 0 {
                        return self.eval_members(inputs, late, outputs);
                    }
                }
                ConeRun::Caught => {
                    buf[self.total_slots] = u64::MAX;
                    let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        crate::compile::jit::invoke_with_catch(move || unsafe {
                            (code_fn)(cp, mp, sc)
                        })
                    }));
                    drop(capture);
                    match outcome {
                        Err(payload) => {
                            let step = buf[self.total_slots] as usize;
                            self.attribution.reraise(payload, step, buf, None);
                        }
                        // A member answered `None` for present inputs and
                        // the code left there: the members are evaluated
                        // un-fused, which answers that `None` where it
                        // reaches. Every member is pure, so running the
                        // ones before it again is not seen.
                        Ok(left) if left != 0 => return self.eval_members(inputs, late, outputs),
                        Ok(_) => {}
                    }
                }
            }
            #[cfg(debug_assertions)]
            for &(slot, idx) in &self.scratch.refs {
                let (p, l) = members[idx].ptr_len();
                assert!(
                    buf[slot] == p && buf[slot + 1] == l,
                    "S9 ref-validator: cone `{}` slot pair ({slot}, {}) does not name \
                     scratch[{idx}]",
                    self.meta.name,
                    slot + 1
                );
            }
            for (k, slot) in self.out_slots.iter().enumerate() {
                outputs[k] = crate::compile::marshal::decode_output(buf, *slot, self.out_types[k]);
            }
        }

        /// Evaluate the members one by one over `Value`s, in their
        /// order, as the interpreter evaluates them un-fused
        /// (`EngineCore::eval_node`): a member that does not take a
        /// `None` and has one among its inputs answers `None` on every
        /// output without running (none_semantics.md Rule 1), and every
        /// other member runs its own `eval`. This is the cone's answer
        /// when a `None` arrives on its boundary, which its native code
        /// cannot carry, and when a member answered `None` for present
        /// inputs and the native code left there.
        ///
        /// A member's failure is re-raised attributed to the member,
        /// with the values it was called with, as the native path
        /// attributes one (engines.md §3.4).
        ///
        /// Kept out of line: it runs only while a `None` is in play,
        /// and the native path it is called from runs every cycle.
        ///
        /// `late` holds the words of the boundary inputs after `inputs`
        /// (a [`LateConeNode`]'s), each a number.
        #[cold]
        #[inline(never)]
        fn eval_members(&self, inputs: &[Value], late: &[u64], outputs: &mut [Value]) {
            let full: Vec<Value>;
            let inputs = if late.is_empty() {
                inputs
            } else {
                full = inputs
                    .iter()
                    .cloned()
                    .chain(late.iter().map(|&w| Value::U64(w)))
                    .collect();
                &full
            };
            let mut values: Vec<Vec<Value>> = Vec::with_capacity(self.members.len());
            for (m, member) in self.members.iter().enumerate() {
                // Each member reads a free widening's wire as its port's
                // type (`assembly::read_type`), as the interpreter does.
                let ins: Vec<Value> = crate::compile::assembly::read_values(
                    member.as_ref(),
                    self.sub_wiring[m].iter().map(|src| match src {
                        WireSource::Input(i) => (inputs[*i].clone(), self.in_types[*i]),
                        WireSource::NodeOutput(j, p) => {
                            (values[*j][*p].clone(), self.members[*j].meta().outs[*p].typ)
                        }
                    }),
                );
                let mut outs = vec![Value::None; member.meta().outs.len()];
                if member.accepts_none_inputs() || !ins.iter().any(|v| matches!(v, Value::None)) {
                    let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        member.eval(&ins, &mut outs)
                    }));
                    drop(capture);
                    if let Err(payload) = outcome {
                        self.attribution.reraise_values(payload, m, &ins);
                    }
                }
                values.push(outs);
            }
            for (k, (j, p)) in self.out_ports.iter().enumerate() {
                outputs[k] = values[*j][*p].clone();
            }
        }
    }

    /// A native cone that holds a node whose state constants are fixed
    /// at initialization (engines.md §3.7), which reads that node's
    /// slots (its number and native constants) on its last boundary
    /// inputs. The interpreter gathers only the boundary inputs before
    /// them (`PolydatProgram::gathered`), and the state's
    /// initialization binds their words into this node's last scratch
    /// entry (`library::late::bind_words`): an evaluation stores each
    /// word into its slot and reads none of them as a value. It is its
    /// cone in every other respect.
    pub(crate) struct LateConeNode {
        cone: JitConeNode,
        /// The slot of each late boundary input, in their order.
        late_slots: Box<[usize]>,
    }

    impl PolydatNode for LateConeNode {
        fn meta(&self) -> &NodeMeta {
            self.cone.meta()
        }

        fn fusion_subgraph(&self) -> Option<crate::ast::FusionSubgraph<'_>> {
            self.cone.fusion_subgraph()
        }

        fn accepts_none_inputs(&self) -> bool {
            self.cone.accepts_none_inputs()
        }

        fn may_answer_none(&self) -> bool {
            self.cone.may_answer_none()
        }

        /// The cone's scratch, then the binding entry of the words of
        /// its late boundary inputs.
        fn scratch_layout(&self) -> Vec<crate::ast::ScratchElem> {
            let mut layout = self.cone.scratch_layout();
            layout.push(crate::ast::ScratchElem::Late);
            layout
        }

        /// # Panics
        ///
        /// When the words are not bound: a kernel run before it was
        /// initialized.
        fn eval_in(
            &self,
            scratch: &mut [crate::ast::ScratchBuf],
            inputs: &[Value],
            outputs: &mut [Value],
        ) {
            let Some((last, rest)) = scratch.split_last_mut() else {
                unreachable!("a late cone's scratch ends in its binding");
            };
            let (slots, members) = rest.split_at_mut(1);
            let crate::ast::ScratchBuf::Slots(buf) = &mut slots[0] else {
                unreachable!("a cone's scratch is its slot buffer");
            };
            if inputs.len() == self.cone.in_slots.len() {
                // Every boundary input handed in as a value.
                return self.cone.eval_with::<false>(
                    buf,
                    members,
                    inputs,
                    &[],
                    &[],
                    false,
                    outputs,
                );
            }
            let words = match last {
                crate::ast::ScratchBuf::Late(crate::ast::LateBinding(Some(bound))) => bound.words(),
                _ => None,
            };
            let Some((words, fresh)) = words else {
                panic!(
                    "{}: the kernel was not initialized, and the nodes its constants fixed at \
                     initialization build are not bound",
                    self.cone.meta.name
                );
            };
            self.cone.eval_with::<true>(
                buf,
                members,
                inputs,
                words,
                &self.late_slots,
                fresh,
                outputs,
            )
        }

        /// An evaluation without a state's scratch, over every boundary
        /// input as a value.
        fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
            self.cone.eval(inputs, outputs)
        }
    }

    /// A planned-but-rejected cone is diagnosable state, never
    /// silent (audit channel, Debug level — rejections are normal
    /// cost-model outcomes, not user-facing failures).
    ///
    /// Returns the reason, which the caller records for each member
    /// ([`Kernel::regions`](crate::Kernel::regions)).
    fn audit_skip(member_count: usize, reason: &str) -> String {
        crate::library::support::audit::debug(&format!(
            "jit cone: leaving a {member_count}-member component on the interpreter: {reason}"
        ));
        reason.to_string()
    }

    /// Why a node that is not eligible is not: the first of the
    /// conditions of [`node_eligible`] it fails.
    fn ineligible_reason(node: &dyn PolydatNode, wire_types: &[PortType]) -> crate::NotNative {
        if !matches!(node.purity(), Purity::Pure) {
            return crate::NotNative::NotPure;
        }
        if matches!(classify_node_typed(node, wire_types), JitOp::Fallback) {
            return crate::NotNative::NoNativeForm;
        }
        let meta = node.meta();
        let unmarshalable = meta
            .outs
            .iter()
            .map(|p| p.typ)
            .chain(wire_types.iter().copied())
            .chain(meta.wire_inputs().iter().map(|p| p.typ))
            .find(|t| !scalar_ok(*t));
        match unmarshalable {
            Some(ty) => crate::NotNative::BoundaryType(ty),
            None => crate::NotNative::NoNativeForm,
        }
    }

    /// Marshalable boundary types: every one-slot immediate, encoded
    /// as the bits its `Wire` impl injects (a signed narrow carrier
    /// sign-extended, an unsigned or float one as its bits;
    /// type_system_alignment.md §2), and every `Ref2` kind, borrowed
    /// into its pair for the call and copied out after it
    /// (compiled_handles.md §4). The 128-bit immediates stay out until
    /// they have a boundary encoding of their own.
    fn scalar_ok(ty: PortType) -> bool {
        use crate::ast::SlotColor;
        match ty.slot_color() {
            SlotColor::Imm1 | SlotColor::Ref2 => true,
            SlotColor::Imm2 => false,
        }
    }

    /// A node may join a cone iff the P3 classifier can lower it with
    /// its wire types known, it is pure, and every wire port is a
    /// single-slot value this push can marshal. The None rule
    /// (engines.md §3.3)
    /// is applied by the caller, which knows where each input comes
    /// from.
    fn node_eligible(node: &dyn PolydatNode, wire_types: &[PortType]) -> bool {
        matches!(node.purity(), Purity::Pure)
            && !matches!(classify_node_typed(node, wire_types), JitOp::Fallback)
            && node.meta().outs.iter().all(|p| scalar_ok(p.typ))
            && wire_types.iter().all(|t| scalar_ok(*t))
            && node.meta().wire_inputs().iter().all(|p| scalar_ok(p.typ))
    }

    /// The hoisting classes (compile-constant, scope-init, dynamic;
    /// graph_compiler.md §3), read from the one
    /// classifier the program carries, so that extraction can
    /// restrict fusion to per-cycle work. Const and scope-init
    /// subgraphs belong to the fold passes (which evaluate them
    /// once); fusing them would demote them to per-pull native
    /// evaluation and — for multi-output cones — block
    /// `fold_init_constants`' single-output replacement, breaking
    /// `get_constant` consumers like `eval_const_expr`.
    ///
    /// Reading the program's classifier, rather than walking the graph
    /// again, keeps the `volatile` output modifier and volatility's
    /// downstream propagation in the answer, so a node a program
    /// declares volatile never reads here as const and is never fused
    /// into a cone the fold evaluates once.
    ///
    /// Returns each node's lifecycle and whether it is volatile.
    fn classify_lifecycles(dag: &ResolvedDag) -> (Vec<crate::kernel::EvalLifecycle>, Vec<bool>) {
        let classes = crate::kernel::PolydatProgram::classify_lifecycle(
            &dag.nodes,
            &dag.wiring,
            &dag.input_defs,
            &dag.output_map,
            &dag.output_modifiers,
        );
        (classes.lifecycle, classes.nondeterministic)
    }

    /// Dedup/lookup key for a boundary wire source.
    fn src_key(src: &WireSource) -> (u8, usize, usize) {
        match src {
            WireSource::Input(i) => (0, *i, 0),
            WireSource::NodeOutput(j, p) => (1, *j, *p),
        }
    }

    struct ConePlan {
        /// Member node indices, ascending (inherits topo order).
        members: Vec<usize>,
        /// Boundary input sources, deduped, in first-use order.
        boundary_in: Vec<WireSource>,
        in_types: Vec<PortType>,
        /// Boundary output ports `(member_idx, port)`, first-use order.
        boundary_out: Vec<(usize, usize)>,
        out_types: Vec<PortType>,
        /// A boundary input comes from a node that may answer `None`
        /// for present inputs, or one downstream of it: the cone takes
        /// the `None` and evaluates its members un-fused, so it reaches
        /// only the members that read it.
        sees_answer: bool,
        /// How many of the last boundary inputs read the slots of a
        /// member whose state constants are fixed at initialization (its
        /// number and native constants), which the state binds when it
        /// is initialized ([`LateConeNode`]).
        late_in: usize,
    }

    /// Replace eligible cones in `dag` with compiled cone nodes.
    ///
    /// A cone whose code generation fails keeps its members as
    /// interpreter nodes. Under `Auto` the failure is recorded on the
    /// tree's ledger and the DAG is left valid and topologically sorted;
    /// under `Force` it is returned as [`AssemblyError::NativeCone`]
    /// (engines.md §2.1). A node that alone reads more than
    /// [`MAX_CONE_INPUTS`] boundary inputs stays on the interpreter under
    /// either mode and is recorded (engines.md §2.2).
    pub(crate) fn extract_jit_cones(
        dag: &mut ResolvedDag,
        mode: JitMode,
    ) -> Result<(), AssemblyError> {
        let n = dag.nodes.len();
        let min_members = match mode {
            JitMode::Off => {
                dag.not_native = vec![Some(crate::NotNative::EngineBuildsNoNativeCode); n];
                return Ok(());
            }
            JitMode::Auto => 2,
            JitMode::Force => 1,
        };
        if n == 0 {
            return Ok(());
        }

        let (lifecycles, volatile) = classify_lifecycles(dag);
        // Eligibility in topological order, because the None rule
        // (engines.md §3.3) for a None-tolerant node depends on its
        // sources: native code cannot carry a None, so a node that
        // would see one and produce a value (`tile_encode` writes
        // `null`, `to_json` keeps going) may join only when every input
        // is an intra-cone wire from an eligible node or a source that
        // always has a value, where no None can arrive as the program
        // is built. A cone that holds such a node evaluates its members
        // un-fused if a host later clears an extern upstream of it
        // (`JitConeNode::eval_members`). Every other node answers None
        // for a None fused or not.
        let mut eligible: Vec<bool> = vec![false; n];
        // Why each node is not in a cone, for the nodes that end in
        // none ([`Kernel::regions`](crate::Kernel::regions)). An
        // eligible node is too small a segment alone until a cone
        // takes it or a more specific reason is found.
        let mut why: Vec<Option<crate::NotNative>> = vec![None; n];
        // Whether a node is downstream of an extern with no value at
        // build, so that a `None` is what reaches it. A node that
        // takes one itself stays out of a cone then, as it stays out
        // of a native segment (`hybrid`): its cone would never run its
        // native code.
        let mut reads_unset: Vec<bool> = vec![false; n];
        // Whether a node may answer `None` for present inputs or is
        // downstream of one that may: a cone that reads such a node
        // across its boundary takes the `None` and evaluates its
        // members un-fused, since the `None` may reach some members
        // and not others (`ConePlan::sees_answer`).
        let mut answer_reach: Vec<bool> = vec![false; n];
        for i in 0..n {
            reads_unset[i] = dag.wiring[i].iter().any(|src| match src {
                WireSource::Input(k) => {
                    *k >= dag.coord_count
                        && matches!(dag.input_defs[*k].default, crate::ast::Value::None)
                }
                WireSource::NodeOutput(j, _) => reads_unset[*j],
            });
            answer_reach[i] = dag.nodes[i].may_answer_none()
                || dag.wiring[i]
                    .iter()
                    .any(|src| matches!(src, WireSource::NodeOutput(j, _) if answer_reach[*j]));
            if lifecycles[i] != crate::kernel::EvalLifecycle::Dynamic {
                why[i] = Some(crate::NotNative::EvaluatedOnce);
                continue;
            }
            let nd = dag.nodes[i].as_ref();
            let wire_types = crate::compile::assembly::wire_types_of(dag, i);
            if !node_eligible(nd, &wire_types) {
                why[i] = Some(ineligible_reason(nd, &wire_types));
                continue;
            }
            // A node that may answer `None` for present inputs joins a
            // cone through a kit that says so: the cone's code leaves
            // when it does, and the cone evaluates its members un-fused.
            // One whose native form cannot say so stays an interpreter
            // node, which keeps the `None` it answers.
            if nd.may_answer_none() && !classify_node_typed(nd, &wire_types).says_none() {
                why[i] = Some(crate::NotNative::AnswersNone);
                continue;
            }
            if (nd.accepts_none_inputs() && reads_unset[i])
                || !crate::compile::none_rule_admits(
                    nd,
                    &dag.wiring[i],
                    &eligible,
                    &dag.nodes,
                    dag.coord_count,
                )
            {
                why[i] = Some(crate::NotNative::ConsumesNone);
                continue;
            }
            eligible[i] = true;
            why[i] = Some(crate::NotNative::TooSmall);
        }

        // Connected components over eligible-to-eligible wires, by the
        // rule every fusing engine shares (compile::fusion_units). A
        // volatile node never shares a cone with a node that is not: a
        // cone runs whole, so every read that re-evaluates the volatile
        // node would re-run the cached work upstream of it too.
        let preds: Vec<Vec<usize>> = dag
            .wiring
            .iter()
            .map(|w| {
                w.iter()
                    .filter_map(|src| match src {
                        WireSource::NodeOutput(j, _) => Some(*j),
                        WireSource::Input(_) => None,
                    })
                    .collect()
            })
            .collect();
        // Nor does a node that reads an extern a host can clear share
        // one with a node that does not depend on it: a `None` on a
        // cone's boundary is answered by the cone as a whole, and it
        // must reach only the outputs that depend on the extern.
        let class: Vec<u64> = volatile.iter().map(|&v| v as u64).collect();
        let unset_read = crate::compile::externs::unset_read_inputs(
            &dag.input_defs,
            dag.coord_count,
            &dag.const_inits,
        );
        let reads: Vec<Vec<usize>> = dag
            .wiring
            .iter()
            .map(|w| {
                w.iter()
                    .filter_map(|src| match src {
                        WireSource::Input(c) if unset_read.get(*c) == Some(&true) => Some(*c),
                        _ => None,
                    })
                    .collect()
            })
            .collect();
        let class = crate::compile::fusion_units::refine_by_externs(&preds, &reads, &class);
        let components = crate::compile::fusion_units::components(&preds, &eligible, &class);

        // Consumer adjacency over the ORIGINAL node graph — the
        // convexity walk below routes through it.
        let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, ps) in preds.iter().enumerate() {
            for &j in ps {
                consumers[j].push(i);
            }
        }

        // Every node's output types, read before the members leave the
        // graph: a cone's boundary input may be an output of a node an
        // earlier cone took.
        let out_types: Vec<Vec<PortType>> = dag
            .nodes
            .iter()
            .map(|nd| nd.meta().outs.iter().map(|p| p.typ).collect())
            .collect();
        let mut nodes_opt: Vec<Option<Box<dyn PolydatNode>>> = std::mem::take(&mut dag.nodes)
            .into_iter()
            .map(Some)
            .collect();
        let mut cones: Vec<(ConePlan, JitConeNode)> = Vec::new();

        // A connected component is not necessarily convex: an
        // eligible→ineligible→eligible sandwich whose ends connect
        // through another eligible path lands both ends in one component
        // while the middle stays out, and fusing it would make the
        // middle both a consumer and a producer of the cone, a cycle in
        // the spliced graph. Such a component is split into the convex
        // pieces every fusing engine forms from it (engines.md §8), and
        // each piece is then cut to the input bound. The nodes are in
        // topological order, the order `convex_pieces` walks.
        let topo: Vec<usize> = (0..n).collect();
        let convex: Vec<Vec<usize>> = components
            .into_iter()
            .filter(|members| members.len() >= min_members)
            .flat_map(|members| {
                if crate::compile::fusion_units::is_convex(&members, &consumers) {
                    vec![members]
                } else {
                    crate::compile::fusion_units::convex_pieces(&members, &preds, &topo, false)
                }
            })
            .collect();

        for members in &convex {
            if members.len() < min_members {
                continue;
            }
            let split = split_by_inputs(dag, members, &preds);
            for (node, inputs) in split.over_bound {
                why[node] = Some(crate::NotNative::TooManyInputs {
                    inputs,
                    bound: MAX_CONE_INPUTS,
                });
                record_fallback(
                    dag,
                    &[node],
                    &nodes_opt,
                    inputs,
                    ConeFallbackKind::InputBound,
                    format!(
                        "{inputs} distinct boundary inputs exceed the {MAX_CONE_INPUTS}-input \
                         piece bound"
                    ),
                );
            }
            for piece in &split.pieces {
                if piece.len() < min_members {
                    continue;
                }
                let plan = match plan_cone(dag, piece, &nodes_opt, &out_types) {
                    Ok(mut plan) => {
                        plan.sees_answer = plan.boundary_in.iter().any(
                            |src| matches!(src, WireSource::NodeOutput(j, _) if answer_reach[*j]),
                        );
                        plan
                    }
                    // plan_cone audit-logs its own rejection reason;
                    // the piece stays on the interpreter.
                    Err(reason) => {
                        for &m in piece {
                            why[m] = Some(crate::NotNative::SegmentNotBuilt(reason.clone()));
                        }
                        continue;
                    }
                };
                match build_cone(dag, &plan, &mut nodes_opt) {
                    Ok(cone) => {
                        for &m in &plan.members {
                            why[m] = None;
                        }
                        // Formation is diagnosable state too: cone-aware
                        // reporting keys on this line, through its audit
                        // sink or its `log` logger, to verify extraction
                        // actually ran.
                        crate::library::support::audit::debug(&format!(
                            "jit cone: fused {} members ({} boundary in, {} out): {}",
                            plan.members.len(),
                            plan.boundary_in.len(),
                            plan.boundary_out.len(),
                            cone.meta().name,
                        ));
                        cones.push((plan, cone));
                    }
                    // build_cone restored the members. Force builds
                    // native code or fails; Auto keeps the members on
                    // the interpreter and records the fallback.
                    Err(e) => {
                        if mode == JitMode::Force {
                            return Err(AssemblyError::NativeCone {
                                cone: label_of(plan.members.iter().map(|&m| {
                                    nodes_opt[m]
                                        .as_ref()
                                        .map_or("", |nd| nd.meta().name.as_str())
                                })),
                                reason: e,
                            });
                        }
                        for &m in &plan.members {
                            why[m] = Some(crate::NotNative::SegmentNotBuilt(e.clone()));
                        }
                        record_fallback(
                            dag,
                            &plan.members,
                            &nodes_opt,
                            plan.boundary_in.len(),
                            ConeFallbackKind::Codegen,
                            e,
                        );
                    }
                }
            }
        }

        if cones.is_empty() {
            dag.nodes = nodes_opt.into_iter().map(Option::unwrap).collect();
            dag.not_native = why;
            return Ok(());
        }
        rebuild(dag, nodes_opt, cones, why);
        Ok(())
    }

    /// Record on the tree's ledger that the cone of `members` stays on
    /// the interpreter, and write the same to the audit channel.
    fn record_fallback(
        dag: &ResolvedDag,
        members: &[usize],
        nodes: &[Option<Box<dyn PolydatNode>>],
        boundary_inputs: usize,
        kind: ConeFallbackKind,
        reason: String,
    ) {
        let names: Vec<String> = members
            .iter()
            .map(|&m| {
                nodes[m]
                    .as_ref()
                    .map_or_else(String::new, |nd| nd.meta().name.clone())
            })
            .collect();
        let mut outputs: Vec<String> = dag
            .output_map
            .iter()
            .filter(|(_, (j, _))| members.contains(j))
            .map(|(name, _)| name.clone())
            .collect();
        outputs.sort_unstable();
        crate::library::support::audit::warn(&format!(
            "jit cone: {} stays on the interpreter ({kind:?}): {reason}",
            label_of(names.iter().map(String::as_str)),
        ));
        dag.ledger.record_cone_fallback(ConeFallback {
            context: dag.context.clone(),
            members: names,
            outputs,
            boundary_inputs,
            kind,
            reason,
        });
    }

    /// A component cut into pieces within [`MAX_CONE_INPUTS`], and the
    /// nodes no piece can hold, each with the boundary inputs it reads.
    struct InputSplit {
        pieces: Vec<Vec<usize>>,
        over_bound: Vec<(usize, usize)>,
    }

    /// Cut the convex component `members` (ascending, so topological)
    /// into pieces of at most [`MAX_CONE_INPUTS`] distinct boundary
    /// inputs each. A component within the bound is one piece.
    ///
    /// Members join the open piece in topological order until the next
    /// one would take its boundary over the bound; that member opens the
    /// next piece. Each piece is a run of the component's topological
    /// order, and a run of a convex component is convex: a path between
    /// two of its members passes only through nodes between them in that
    /// order, and a member between them is in the run, while a path
    /// through a node outside the component would leave the component
    /// and come back. Every wire between pieces runs forward, so the
    /// pieces form no cycle. Each run is then cut into its connected
    /// parts, which stay convex and never read more than the run did, so
    /// a pull runs only the part its output needs. Every piece keeps the
    /// component's class, so lifecycle, volatility, extern set, and
    /// purity hold as they held for the component. A member that alone
    /// reads more than the bound is in no piece.
    fn split_by_inputs(dag: &ResolvedDag, members: &[usize], preds: &[Vec<usize>]) -> InputSplit {
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut over_bound = Vec::new();
        let mut run: Vec<usize> = Vec::new();
        let mut read: std::collections::HashSet<(u8, usize, usize)> = Default::default();
        // The distinct sources `m` reads from outside `run`, not yet in
        // `read`.
        let fresh = |m: usize, run: &[usize], read: &std::collections::HashSet<_>| {
            let mut keys: Vec<(u8, usize, usize)> = dag.wiring[m]
                .iter()
                .filter(|src| {
                    !matches!(src, WireSource::NodeOutput(j, _) if run.binary_search(j).is_ok())
                })
                .map(src_key)
                .filter(|k| !read.contains(k))
                .collect();
            keys.sort_unstable();
            keys.dedup();
            keys
        };
        for &m in members {
            let keys = fresh(m, &run, &read);
            if read.len() + keys.len() <= MAX_CONE_INPUTS {
                read.extend(keys);
                run.push(m);
                continue;
            }
            if !run.is_empty() {
                runs.push(std::mem::take(&mut run));
                read.clear();
            }
            let keys = fresh(m, &run, &read);
            if keys.len() > MAX_CONE_INPUTS {
                over_bound.push((m, keys.len()));
                continue;
            }
            read.extend(keys);
            run.push(m);
        }
        if !run.is_empty() {
            runs.push(run);
        }
        if runs.len() == 1 && over_bound.is_empty() {
            return InputSplit {
                pieces: runs,
                over_bound,
            };
        }
        let mut in_run = vec![false; preds.len()];
        let classes = vec![0u64; preds.len()];
        let mut pieces = Vec::new();
        for run in runs {
            for &m in &run {
                in_run[m] = true;
            }
            pieces.extend(crate::compile::fusion_units::components(
                preds, &in_run, &classes,
            ));
            for &m in &run {
                in_run[m] = false;
            }
        }
        InputSplit { pieces, over_bound }
    }

    /// Compute the cone's boundaries; `Err` rejects the piece (dead
    /// outputs, a mistyped or None-tolerant boundary, an unmarshalable
    /// edge type) with the reason.
    /// `out_types` are every node's output types, the graph's before any
    /// cone took its members.
    fn plan_cone(
        dag: &ResolvedDag,
        members: &[usize],
        nodes: &[Option<Box<dyn PolydatNode>>],
        out_types: &[Vec<PortType>],
    ) -> Result<ConePlan, String> {
        let is_member = |j: usize| members.binary_search(&j).is_ok();

        let mut boundary_in: Vec<WireSource> = Vec::new();
        let mut in_types: Vec<PortType> = Vec::new();
        // The boundary inputs a member whose state constants are fixed
        // at initialization reads its slots on (`late_template`), which
        // go last.
        let mut late_in: Vec<(WireSource, PortType)> = Vec::new();
        let mut seen_in: HashMap<(u8, usize, usize), usize> = HashMap::new();
        for &m in members {
            let member = nodes[m]
                .as_ref()
                .ok_or_else(|| "a member is already in another segment".to_string())?;
            let member_ports: Vec<PortType> =
                member.meta().wire_inputs().iter().map(|p| p.typ).collect();
            // Each wire's own type, which a boundary input is
            // marshaled as, and the type the member reads it as, which
            // differs where the wire reaches its port through a free
            // widening (`assembly::read_type`): the member reads the
            // same slot.
            let own_types: Vec<PortType> = dag.wiring[m]
                .iter()
                .map(|src| match src {
                    WireSource::Input(i) => dag.input_defs[*i].port_type,
                    WireSource::NodeOutput(j, p) => out_types[*j][*p],
                })
                .collect();
            let wire_types =
                crate::compile::assembly::read_types_of(member.as_ref(), own_types.iter().copied());
            // A node that lowers as a slot call runs the kit built for
            // its wire types (compiled_handles.md §6), so its advertised
            // port types do not bind its wires: a variadic that inspects
            // `Value`s at P1 reads each wire as the wire is. A named
            // native lowering takes its ports as declared.
            let typed_by_wires = matches!(
                classify_node_typed(member.as_ref(), &wire_types),
                JitOp::SlotCall { .. }
            );
            let late_from = member
                .late_template()
                .map_or(usize::MAX, |(_, base)| base.saturating_sub(1));
            for (k, src) in dag.wiring[m].iter().enumerate() {
                let ty = wire_types[k];
                // Inside a cone every wire is exactly its port's type.
                if !typed_by_wires
                    && let Some(expected) = member_ports.get(k)
                    && *expected != ty
                {
                    return Err(audit_skip(
                        members.len(),
                        &format!(
                            "input [{k}] of `{}` is a {ty:?} wire on a {expected:?} port",
                            member.meta().name
                        ),
                    ));
                }
                let intra = matches!(src, WireSource::NodeOutput(j, _) if is_member(*j));
                // engines.md §3.3: a None-tolerant member must not sit on a
                // boundary a None could reach it across (see the
                // eligibility pass); a component split can put it there.
                // A source that always has a value is a safe boundary.
                // (A node already taken into another cone is computed,
                // so it is not one.)
                let safe = match src {
                    WireSource::Input(i) => *i < dag.coord_count,
                    WireSource::NodeOutput(j, _) => nodes[*j]
                        .as_deref()
                        .is_some_and(crate::compile::is_literal_constant),
                };
                if !intra && !safe && member.accepts_none_inputs() {
                    return Err(audit_skip(
                        members.len(),
                        &format!(
                            "`{}` tolerates None inputs and input [{k}] is a boundary wire",
                            member.meta().name
                        ),
                    ));
                }
                if intra {
                    continue;
                }
                let key = src_key(src);
                if seen_in.contains_key(&key) {
                    continue;
                }
                let own = own_types[k];
                if !scalar_ok(own) {
                    return Err(audit_skip(
                        members.len(),
                        &format!("boundary input of type {own:?} is not marshalable"),
                    ));
                }
                seen_in.insert(key, boundary_in.len() + late_in.len());
                if k >= late_from && matches!(src, WireSource::Input(_)) {
                    late_in.push((src.clone(), own));
                } else {
                    boundary_in.push(src.clone());
                    in_types.push(own);
                }
            }
        }
        let late_in = {
            let n = late_in.len();
            for (src, ty) in late_in {
                boundary_in.push(src);
                in_types.push(ty);
            }
            n
        };
        // `split_by_inputs` cut the component into pieces within the
        // bound.
        debug_assert!(boundary_in.len() <= MAX_CONE_INPUTS);
        // A cone with no boundary inputs is a compile-time
        // constant: it would evaluate exactly once (node_clean)
        // and belongs to const folding, not per-cycle fusion.
        // It also breaks lifecycle analysis (a no-input node
        // claiming per-cycle outputs). Leave it interpreted.
        if boundary_in.is_empty() {
            // Normal outcome for const subgraphs — the fold passes
            // own them; not worth an audit line.
            return Err("it reads no input, so the constant fold owns it".to_string());
        }

        let mut boundary_out: Vec<(usize, usize)> = Vec::new();
        let mut seen_out: HashMap<(usize, usize), usize> = HashMap::new();
        let mut note_out = |j: usize, p: usize| {
            if let std::collections::hash_map::Entry::Vacant(e) = seen_out.entry((j, p)) {
                e.insert(boundary_out.len());
                boundary_out.push((j, p));
            }
        };
        for (i, wiring) in dag.wiring.iter().enumerate() {
            if is_member(i) {
                continue;
            }
            for src in wiring {
                if let WireSource::NodeOutput(j, p) = src
                    && is_member(*j)
                {
                    note_out(*j, *p);
                }
            }
        }
        // The named outputs the members produce, in node and port
        // order: the map's own order differs from one compile to the
        // next, and the cone's port numbers must not.
        let mut named: Vec<(usize, usize)> = dag
            .output_map
            .values()
            .copied()
            .filter(|(j, _)| is_member(*j))
            .collect();
        named.sort_unstable();
        for (j, p) in named {
            note_out(j, p);
        }
        if boundary_out.is_empty() {
            // Dead subgraph (no observable outputs) — DCE
            // territory, not worth an audit line.
            return Err("no output of it is read".to_string());
        }
        let out_types: Vec<PortType> = boundary_out
            .iter()
            .map(|(j, p)| out_types[*j][*p])
            .collect();
        if out_types.iter().any(|t| !scalar_ok(*t)) {
            return Err(audit_skip(
                members.len(),
                "a boundary output type is not marshalable",
            ));
        }

        Ok(ConePlan {
            members: members.to_vec(),
            boundary_in,
            in_types,
            boundary_out,
            out_types,
            sees_answer: false,
            late_in,
        })
    }

    /// A boundary input's declared default, of its own type; the cone
    /// is always evaluated with its inputs bound, so the default is
    /// never read, but the definition is typed like any input's.
    fn default_for(ty: PortType) -> Value {
        match ty {
            PortType::F64 => Value::F64(0.0),
            PortType::Bool => Value::Bool(false),
            PortType::Str => Value::Str("".into()),
            PortType::Bytes => Value::Bytes(Vec::new().into()),
            PortType::Json => Value::Json(std::sync::Arc::new(serde_json::Value::Null)),
            PortType::U64 => Value::U64(0),
            _ => Value::None,
        }
    }

    /// Attempt native compilation of the planned cone. Codegen runs
    /// before the members leave the graph permanently: on any error
    /// they are restored and the caller keeps the interpreter form.
    fn build_cone(
        dag: &ResolvedDag,
        plan: &ConePlan,
        nodes: &mut [Option<Box<dyn PolydatNode>>],
    ) -> Result<JitConeNode, String> {
        let local: HashMap<usize, usize> = plan
            .members
            .iter()
            .enumerate()
            .map(|(l, &g)| (g, l))
            .collect();
        let in_pos: HashMap<(u8, usize, usize), usize> = plan
            .boundary_in
            .iter()
            .enumerate()
            .map(|(i, s)| (src_key(s), i))
            .collect();

        let sub_wiring: Vec<Vec<WireSource>> = plan
            .members
            .iter()
            .map(|&m| {
                dag.wiring[m]
                    .iter()
                    .map(|src| match src {
                        WireSource::NodeOutput(j, p) if local.contains_key(j) => {
                            WireSource::NodeOutput(local[j], *p)
                        }
                        other => WireSource::Input(in_pos[&src_key(other)]),
                    })
                    .collect()
            })
            .collect();
        let sub_input_defs: Vec<InputDef> = plan
            .in_types
            .iter()
            .enumerate()
            .map(|(i, ty)| InputDef {
                name: format!("c{i}"),
                default: default_for(*ty),
                port_type: *ty,
                kind: InputKind::Coordinate,
                type_origin: crate::kernel::TypeOrigin::Declared,
                converts_to: None,
            })
            .collect();
        let mut sub_output_map: HashMap<String, (usize, usize)> = HashMap::new();
        let mut sub_output_order: Vec<String> = Vec::new();
        for (k, (j, p)) in plan.boundary_out.iter().enumerate() {
            let name = format!("o{k}");
            sub_output_map.insert(name.clone(), (local[j], *p));
            sub_output_order.push(name);
        }

        let taken: Vec<Box<dyn PolydatNode>> = plan
            .members
            .iter()
            .map(|&m| nodes[m].take().expect("cone member present"))
            .collect();
        let member_label = label_of(taken.iter().map(|n| n.meta().name.as_str()));

        let mut sub = ResolvedDag {
            nodes: taken,
            wiring: sub_wiring,
            input_defs: sub_input_defs,
            coord_count: plan.boundary_in.len(),
            output_map: sub_output_map,
            output_order: sub_output_order,
            cursor_schemas: Vec::new(),
            source: String::new(),
            // A member's failure is reported against the program the
            // cone stands in, as the same node's failure is reported on
            // every other engine (engines.md §3.4); the cone is not a
            // frame of its own.
            context: dag.context.clone(),
            output_modifiers: HashMap::new(),
            const_outputs: std::collections::HashSet::new(),
            const_inits: Vec::new(),
            // A cone is a fragment of the program that stands in the
            // tree's ledger already, not a program of its own: its
            // kernel is recorded nowhere.
            ledger: crate::kernel::CompileLedger::new(),
            resources: dag.resources.clone(),
            // A cone holds no compile-constant node: the fold owns
            // those, in the program the cone stands in.
            folds: None,
            not_native: Vec::new(),
            ranks: Vec::new(),
            labels: dag.labels.clone(),
            listed: dag.listed.clone(),
            module_bindings: dag.module_bindings.clone(),
        };

        let restore = |sub_nodes: Vec<Box<dyn PolydatNode>>,
                       nodes: &mut [Option<Box<dyn PolydatNode>>]| {
            for (&m, nd) in plan.members.iter().zip(sub_nodes) {
                nodes[m] = Some(nd);
            }
        };

        let layout = match PolydatAssembler::build_jit_layout(&sub, false, false) {
            Ok(l) => l,
            Err(e) => {
                restore(sub.nodes, nodes);
                return Err(e);
            }
        };
        let (coord_slots, total_slots, jit_steps, jit_outputs, scratch, _volatile) = layout;
        // Boundary inputs occupy the first slots, each as wide as its
        // type.
        let mut in_slots = Vec::with_capacity(plan.in_types.len());
        let mut next = 0usize;
        for ty in &plan.in_types {
            in_slots.push(next);
            next += ty.slot_width();
        }
        debug_assert_eq!(coord_slots, next);
        let compiled = crate::compile::jit::compile_jit_entry(&jit_steps, Some(total_slots));
        let (code_fn, code) = match compiled {
            Ok(parts) => parts,
            Err(e) => {
                restore(sub.nodes, nodes);
                return Err(e);
            }
        };

        let run = if code.fallible() {
            ConeRun::Caught
        } else if code.leaves() {
            ConeRun::BareLeaves
        } else {
            ConeRun::Bare
        };
        let out_slots: Vec<usize> = (0..plan.boundary_out.len())
            .map(|k| jit_outputs[&format!("o{k}")])
            .collect();
        // Port metadata mirrors the fused subgraph rather than
        // being synthesized: outputs clone the member's original
        // port (lifecycle analysis and downstream diagnostics see
        // what the interpreter form would have declared); inputs
        // clone the source port where one exists (graph inputs are
        // per-cycle by definition).
        let meta = NodeMeta {
            name: member_label,
            ins: plan
                .boundary_in
                .iter()
                .zip(&plan.in_types)
                .enumerate()
                .map(|(i, (src, ty))| {
                    // A boundary producer is an ineligible node, still
                    // in the slot vec, or a member of an earlier piece
                    // of the same component, already taken, whose port
                    // is built from the wire's type.
                    let mut port = match src {
                        WireSource::NodeOutput(j, p) => nodes[*j]
                            .as_ref()
                            .map(|nd| nd.meta().outs[*p].clone())
                            .unwrap_or_else(|| Port::new("", *ty)),
                        WireSource::Input(_) => Port::new("", *ty),
                    };
                    port.name = format!("c{i}");
                    port.constraint = None;
                    Slot::Wire(port)
                })
                .collect(),
            outs: plan
                .boundary_out
                .iter()
                .enumerate()
                .map(|(k, (j, p))| {
                    let mut port = sub.nodes[local[j]].meta().outs[*p].clone();
                    port.name = format!("o{k}");
                    port.constraint = None;
                    port
                })
                .collect(),
        };
        let out_ports: Vec<(usize, usize)> = plan
            .boundary_out
            .iter()
            .map(|(j, p)| (local[j], *p))
            .collect();
        // A member's failure names the member's outputs as the program
        // names them (engines.md §3.4), not as the cone numbers them: the boundary
        // outputs take the program's names for the attribution.
        let mut named = sub.output_map.clone();
        for (k, (j, p)) in plan.boundary_out.iter().enumerate() {
            let names: Vec<String> = dag
                .output_map
                .iter()
                .filter(|(_, v)| **v == (*j, *p))
                .map(|(n, _)| n.clone())
                .collect();
            if !names.is_empty()
                && let Some(target) = named.remove(&format!("o{k}"))
            {
                for n in names {
                    named.insert(n, target);
                }
            }
        }
        let numbered = std::mem::replace(&mut sub.output_map, named);
        let attribution = std::sync::Arc::new(PolydatAssembler::attribution_of(&sub));
        sub.output_map = numbered;
        Ok(JitConeNode {
            attribution,
            in_slots,
            meta,
            code_fn,
            total_slots,
            out_slots,
            in_types: plan.in_types.clone(),
            out_types: plan.out_types.clone(),
            takes_none: plan.sees_answer || sub.nodes.iter().any(|nd| nd.accepts_none_inputs()),
            answers: sub.nodes.iter().any(|nd| nd.may_answer_none()),
            members: sub.nodes,
            sub_wiring: sub.wiring,
            out_ports,
            scratch,
            run,
            _module: code,
        })
    }

    /// Diagnostic name carrying the fused members, so an enriched
    /// eval panic attributes the interior functions.
    fn label_of<'a>(members: impl ExactSizeIterator<Item = &'a str>) -> String {
        const SHOWN: usize = 6;
        let count = members.len();
        let names: Vec<&str> = members.take(SHOWN).collect();
        let suffix = if count > SHOWN {
            format!("+{} more", count - SHOWN)
        } else {
            String::new()
        };
        format!("jit_cone[{}{}]", names.join("+"), suffix)
    }

    /// Splice the compiled cones into the DAG and restore
    /// topological order.
    fn rebuild(
        dag: &mut ResolvedDag,
        nodes_opt: Vec<Option<Box<dyn PolydatNode>>>,
        cones: Vec<(ConePlan, JitConeNode)>,
        mut why: Vec<Option<crate::NotNative>>,
    ) {
        let old_n = nodes_opt.len();
        // (old_idx, port) → (cone_ordinal, cone_out_port)
        let mut cone_port: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
        for (ci, (plan, _)) in cones.iter().enumerate() {
            for (k, (j, p)) in plan.boundary_out.iter().enumerate() {
                cone_port.insert((*j, *p), (ci, k));
            }
        }

        let mut kept_map: HashMap<usize, usize> = HashMap::new();
        let mut new_nodes: Vec<Box<dyn PolydatNode>> = Vec::new();
        let mut new_wiring: Vec<Vec<WireSource>> = Vec::new();
        for (old, slot) in nodes_opt.into_iter().enumerate() {
            if let Some(node) = slot {
                kept_map.insert(old, new_nodes.len());
                new_nodes.push(node);
                new_wiring.push(dag.wiring[old].clone());
            }
        }
        let cone_base = new_nodes.len();
        let mut cone_plans: Vec<ConePlan> = Vec::with_capacity(cones.len());
        for (plan, cone) in cones {
            if plan.late_in > 0 {
                let late_slots = cone.in_slots[cone.in_slots.len() - plan.late_in..].into();
                new_nodes.push(Box::new(LateConeNode { cone, late_slots }));
            } else {
                new_nodes.push(Box::new(cone));
            }
            new_wiring.push(plan.boundary_in.clone());
            cone_plans.push(plan);
        }

        let remap = |src: &WireSource| -> WireSource {
            match src {
                WireSource::Input(i) => WireSource::Input(*i),
                WireSource::NodeOutput(j, p) => {
                    if let Some(&nj) = kept_map.get(j) {
                        WireSource::NodeOutput(nj, *p)
                    } else {
                        let (ci, k) = cone_port[&(*j, *p)];
                        WireSource::NodeOutput(cone_base + ci, k)
                    }
                }
            }
        };
        for wiring in new_wiring.iter_mut() {
            for src in wiring.iter_mut() {
                *src = remap(src);
            }
        }
        let mut new_output_map: HashMap<String, (usize, usize)> = HashMap::new();
        for (name, (j, p)) in dag.output_map.iter() {
            let (nj, np) = match remap(&WireSource::NodeOutput(*j, *p)) {
                WireSource::NodeOutput(a, b) => (a, b),
                WireSource::Input(_) => unreachable!("outputs map to nodes"),
            };
            new_output_map.insert(name.clone(), (nj, np));
        }

        // Kahn topo sort — consumers of cone interiors may sit at
        // indices below the spliced cone node.
        let m = new_nodes.len();
        let mut indegree = vec![0usize; m];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); m];
        for (i, wiring) in new_wiring.iter().enumerate() {
            let mut producers: Vec<usize> = wiring
                .iter()
                .filter_map(|s| match s {
                    WireSource::NodeOutput(j, _) => Some(*j),
                    WireSource::Input(_) => None,
                })
                .collect();
            producers.sort_unstable();
            producers.dedup();
            indegree[i] = producers.len();
            for j in producers {
                dependents[j].push(i);
            }
        }
        let mut order: Vec<usize> = Vec::with_capacity(m);
        let mut ready: std::collections::BinaryHeap<std::cmp::Reverse<usize>> = (0..m)
            .filter(|&i| indegree[i] == 0)
            .map(std::cmp::Reverse)
            .collect();
        while let Some(std::cmp::Reverse(i)) = ready.pop() {
            order.push(i);
            for &d in &dependents[i] {
                indegree[d] -= 1;
                if indegree[d] == 0 {
                    ready.push(std::cmp::Reverse(d));
                }
            }
        }
        assert_eq!(
            order.len(),
            m,
            "cone splice must not introduce a cycle (old_n={old_n})"
        );
        let mut pos = vec![0usize; m];
        for (new_idx, &i) in order.iter().enumerate() {
            pos[i] = new_idx;
        }

        // Each kept node's reason moves with it; a cone has none.
        let mut placed: Vec<Option<crate::NotNative>> = vec![None; m];
        for (&old, &new) in &kept_map {
            placed[new] = why[old].take();
        }
        dag.not_native = order.iter().map(|&i| placed[i].take()).collect();
        // Each node's place in the canonical order, which the graph's
        // indices held until now: a kept node's own, a cone's members'.
        let mut ranks: Vec<Box<[usize]>> = vec![Box::from([]); m];
        for (&old, &new) in &kept_map {
            ranks[new] = Box::from([old]);
        }
        for (ci, plan) in cone_plans.iter().enumerate() {
            ranks[cone_base + ci] = plan.members.clone().into_boxed_slice();
        }
        dag.ranks = order
            .iter()
            .map(|&i| std::mem::take(&mut ranks[i]))
            .collect();

        let mut sorted_nodes: Vec<Option<Box<dyn PolydatNode>>> =
            new_nodes.into_iter().map(Some).collect();
        dag.nodes = order
            .iter()
            .map(|&i| sorted_nodes[i].take().expect("each node placed once"))
            .collect();
        dag.wiring = order
            .iter()
            .map(|&i| {
                new_wiring[i]
                    .iter()
                    .map(|s| match s {
                        WireSource::Input(k) => WireSource::Input(*k),
                        WireSource::NodeOutput(j, p) => WireSource::NodeOutput(pos[*j], *p),
                    })
                    .collect()
            })
            .collect();
        dag.output_map = new_output_map
            .into_iter()
            .map(|(name, (j, p))| (name, (pos[j], p)))
            .collect();
        let _ = cone_plans;
    }
}

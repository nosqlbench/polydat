// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! JIT kernel types: the pure native kernels.
//!
//! `JitCore` holds the shared buffer, slot map, and module handle.
//! The two kernel structs (`JitKernelRaw` and `JitKernelPushPull`)
//! wrap a `JitCore` and a
//! compiled function pointer, providing `eval` and accessor methods.

use std::collections::HashMap;

use cranelift_jit::JITModule;

use crate::ast::PolydatNode;
use crate::kernel::ProvMask;

/// Finalized native code, shared by every kernel created from one
/// program. The module's memory is never written after finalization,
/// so sharing it across threads is sound; the wrapper exists so a
/// kernel clone is a new state over the same code. The slot kits the
/// code calls by address live beside it, for as long as it does.
///
/// The code is mapped exactly as long as some clone of this handle
/// exists. Everything that holds an entry point into the code holds a
/// clone beside it (a pure native kernel, a hybrid kernel's segment, a
/// cone node of an interpreter program, and so every fork and every
/// kernel bound from a program that owns one of those), and dropping
/// the last clone returns the pages to the allocator.
#[derive(Clone)]
pub struct JitCode(std::sync::Arc<FinalizedModule>);

/// A JIT module after finalization, which nothing writes again, the
/// kits its code calls, and whether the code calls anything at all.
struct FinalizedModule {
    #[allow(dead_code)]
    module: MappedModule,
    #[allow(dead_code)]
    kits: Vec<super::codegen::SlotKitRef>,
    fallible: bool,
}

/// A [`JITModule`] that owns its memory: dropping it frees the code
/// and data pages the module allocated.
///
/// A `JITModule` dropped on its own leaks every page it allocated, so
/// that function pointers taken from it stay valid for the life of the
/// process; a process that builds kernels for as long as it runs then
/// accumulates one executable mapping per build until the operating
/// system refuses another (`vm.max_map_count` on Linux). This wrapper
/// is the owner instead: while the module is being built it frees what
/// a refused build allocated, and inside a [`JitCode`] it frees the
/// finalized code when the last holder of an entry point is gone.
pub(super) struct MappedModule(std::mem::ManuallyDrop<JITModule>);

impl MappedModule {
    /// Takes ownership of `module` and of the memory it allocates.
    pub(super) fn new(module: JITModule) -> Self {
        MappedModule(std::mem::ManuallyDrop::new(module))
    }
}

impl std::ops::Deref for MappedModule {
    type Target = JITModule;

    fn deref(&self) -> &JITModule {
        &self.0
    }
}

impl std::ops::DerefMut for MappedModule {
    fn deref_mut(&mut self) -> &mut JITModule {
        &mut self.0
    }
}

impl Drop for MappedModule {
    fn drop(&mut self) {
        // SAFETY: the module is taken exactly once, here, and never
        // used again. `free_memory` requires that no function of the
        // module is executing and that none of its pointers is called
        // afterwards: before finalization no pointer has been handed
        // out, and after it the module lives in a `JitCode`, a clone of
        // which sits beside every entry point taken from it, so this
        // drop runs only once the last such holder is itself being
        // dropped, which nothing can be evaluating.
        unsafe { std::mem::ManuallyDrop::take(&mut self.0).free_memory() }
    }
}

/// The scratch a native kernel's state owns: one entry per entry the
/// steps' kits declare, and the `(first slot, entry)` pairs of the
/// scratch-backed `Ref2` outputs among them (axiom S9(a)).
#[derive(Clone, Default)]
pub(crate) struct ScratchPlan {
    pub(crate) elems: Vec<crate::ast::ScratchElem>,
    pub(crate) refs: Vec<(usize, usize)>,
}

// SAFETY: the module is finalized before it is wrapped and never
// touched again; only its code runs, from any thread.
unsafe impl Send for FinalizedModule {}
unsafe impl Sync for FinalizedModule {}

impl JitCode {
    pub(super) fn new(
        module: MappedModule,
        kits: Vec<super::codegen::SlotKitRef>,
        fallible: bool,
    ) -> Self {
        JitCode(std::sync::Arc::new(FinalizedModule {
            module,
            kits,
            fallible,
        }))
    }

    /// Whether the code can fail: it calls a helper, and a helper can
    /// raise a node's failure through the longjmp catch. Code with no
    /// call is arithmetic over the buffer, which cannot fail, so the
    /// site that runs it needs no catch around it (the jump buffer, the
    /// panic capture, and the unwind guard are the fixed cost of an
    /// evaluation on the pure tier).
    pub(crate) fn fallible(&self) -> bool {
        self.0.fallible
    }
}

/// Shared fields for all JIT kernel variants. A clone is a new state
/// of the same program: the code and the nodes are shared, everything
/// else is the clone's own (engines.md §3.5), and every extern
/// pair in its buffer points into its own storage (axiom S3), never
/// into the state it was cloned from.
pub(super) struct JitCore {
    /// The engine this kernel runs, as it reports it: the tier and
    /// the provenance mode it was built with. State rather than a
    /// property of the type, so one kernel type can serve a tier
    /// that runs native code and one that runs none.
    pub(super) engine: crate::compile::select::Engine,
    pub(super) buffer: Vec<u64>,
    pub(super) coord_count: usize,
    pub(super) output_map: HashMap<String, usize>,
    /// Slots the raw readers refuse: `Ref2` pairs (axiom S2). Set by
    /// the assembler once the layout is known; empty means no such
    /// slot.
    pub(super) guard_slots: Vec<bool>,
    /// Port type of each named output, for `get_value`'s decode.
    pub(super) output_types: HashMap<String, crate::ast::PortType>,
    /// The extern inputs, written through at every set.
    pub(super) externs: crate::compile::externs::Externs,
    /// The traversals the program declares (for_traversal.md), opened through the
    /// `Kernel` trait.
    pub(super) traversals: std::sync::Arc<[crate::dsl::traversal::Traversal]>,
    pub(super) _module: JitCode,
    /// Whether the code calls a helper, and so runs under the catch.
    pub(super) fallible: bool,
    pub(super) _nodes: std::sync::Arc<Vec<Box<dyn PolydatNode>>>,
    /// The coordinates set through the `Kernel` trait, pending
    /// evaluation.
    pub(super) drive: crate::compile::Drive,
    /// Where each step came from, for the failure path (engines.md §3.4).
    pub(super) sites: std::sync::Arc<crate::compile::Attribution>,
    /// The slot past the layout where native code names the step it
    /// is in before calling a helper; `u64::MAX` before any.
    pub(super) tracker: usize,
    /// The scratch entries the steps' kits write into, owned by this
    /// state (axiom S3); native code receives the base pointer.
    pub(super) scratch: Vec<crate::ast::ScratchBuf>,
    /// Axiom S9(a): (first slot of a Ref pair → scratch index) for
    /// every scratch-backed Ref output.
    pub(super) ref_scratch: Vec<(usize, usize)>,
    /// The steps that are never current (runtime_model.md, R1.v): a
    /// nondeterministic node or one downstream of it. Every write
    /// clears their clean flags, so the next pull whose cone holds one
    /// runs it again.
    pub(super) volatile_steps: Vec<usize>,
    /// The fusion units, and which of them each output slot's cone
    /// holds.
    pub(super) cones: ConePlan,
    /// A clean flag per unit: set when the unit runs, cleared by a write
    /// to an input in its provenance (runtime_model.md R2).
    pub(super) unit_clean: Vec<u8>,
    /// The units of the never-current steps, cleared at every write.
    pub(super) volatile_units: Vec<usize>,
    /// The program's one function, taking a list of units to run.
    pub(super) entry: super::codegen::NativeDispatchFn,
    /// Each output by index, as the host names it: its slot and type,
    /// filled on the first pull by index so a pull does not look an
    /// output up by name.
    pub(super) outputs_at: Vec<(usize, crate::ast::PortType)>,
    /// The units that are side channels and not volatile, sorted. A
    /// side channel is a unit of its own, and its run is observed, so
    /// its flag is cleared only by a write to an input it depends on or
    /// by `invalidate_all`, in both provenance modes
    /// ([`crate::compile::is_side_channel`]). A volatile side channel
    /// is not here: every read clears its flag, as any volatile unit's.
    pub(super) side_units: Vec<usize>,
    /// Those of `side_units` that are compile-constant, sorted: the
    /// build ran them, and they are current in every kernel of the
    /// program from then on.
    pub(super) folded_side_units: Vec<usize>,
    /// Per input slot, the units of `side_units` that read it, directly
    /// or not: what a write to the slot clears on the raw kernel, which
    /// keeps no other dependents list. Empty when the program has no
    /// such unit, and on the push-pull kernel, whose own dependents
    /// lists hold every unit.
    pub(super) side_dependents: Vec<Vec<usize>>,
}

/// Clear every flag but those at the sorted indices `kept`.
fn clear_except(flags: &mut [u8], kept: &[usize]) {
    let mut from = 0;
    for &k in kept {
        flags[from..k].fill(0);
        from = k + 1;
    }
    flags[from..].fill(0);
}

/// What a pull on this tier runs: the fusion units of its output's
/// cone, in order, as a compiled kernel walks an output's precomputed
/// cone order (runtime_model.md R2). The units are the planner's
/// (`compile::fusion_units`): connected, convex groups of steps, each
/// one block of the program's function. A pull hands the function its
/// cone's units, and the function runs the ones that are not current
/// and nothing else, so its cost is its cone's and not the program's.
/// Every output's cone is found at build, into a table by slot, so a
/// pull indexes it rather than searching or hashing.
#[derive(Clone, Default)]
pub(super) struct ConePlan {
    /// Each step's input slots.
    inputs: std::sync::Arc<[Box<[usize]>]>,
    /// The step that writes each slot, or `usize::MAX` for a slot no
    /// step writes (an input or an extern).
    producer: std::sync::Arc<[usize]>,
    /// The unit each step belongs to.
    unit_of: std::sync::Arc<[u32]>,
    /// Each unit's steps.
    members: std::sync::Arc<[Box<[usize]>]>,
    /// Every unit, in order, for a full evaluation.
    all: std::sync::Arc<[u32]>,
    /// Each slot's cone, by the slot it ends in: the units it holds, in
    /// order. Every output's is found at build; another slot's, one a
    /// raw read by slot asks for, when first asked.
    by_slot: Vec<Option<std::sync::Arc<[u32]>>>,
    /// Beside each cone in `by_slot`, the slots no step writes that its
    /// units read, sorted: the inputs and externs a pull of the slot
    /// reads, through every member of every unit it runs, and the slot
    /// itself when no step writes it. The units split where extern
    /// dependencies differ (`fusion_units::refine_by_externs`), so its
    /// externs a host can clear are exactly the ones the slot depends
    /// on. Only the refusal of an unset extern consults it.
    reads_by_slot: Vec<Option<std::sync::Arc<[usize]>>>,
}

impl ConePlan {
    pub(super) fn new(
        steps: &[(super::codegen::JitOp, Vec<usize>, Vec<usize>)],
        slots: usize,
        units: &crate::compile::fusion_units::UnitPlan,
        outputs: impl IntoIterator<Item = usize>,
    ) -> Self {
        let mut producer = vec![usize::MAX; slots + 1];
        for (i, (_, _, outs)) in steps.iter().enumerate() {
            for &s in outs {
                if s < producer.len() {
                    producer[s] = i;
                }
            }
        }
        let mut plan = ConePlan {
            inputs: steps
                .iter()
                .map(|(_, ins, _)| ins.clone().into_boxed_slice())
                .collect(),
            producer: producer.into(),
            unit_of: units.unit_of.iter().map(|&u| u as u32).collect(),
            members: units
                .units
                .iter()
                .map(|m| m.clone().into_boxed_slice())
                .collect(),
            all: (0..units.units.len() as u32).collect(),
            by_slot: vec![None; slots + 1],
            reads_by_slot: vec![None; slots + 1],
        };
        for slot in outputs {
            plan.of(slot);
        }
        plan
    }

    /// The number of units.
    pub(super) fn unit_count(&self) -> usize {
        self.all.len()
    }

    /// The unit a step belongs to.
    pub(super) fn unit_of(&self, step: usize) -> usize {
        self.unit_of[step] as usize
    }

    /// The unit whose step writes `slot`; `None` for a slot no step
    /// writes (an input, an extern, or a value folded at build).
    fn unit_of_slot(&self, slot: usize) -> Option<usize> {
        let step = self
            .producer
            .get(slot)
            .copied()
            .filter(|&p| p != usize::MAX)?;
        Some(self.unit_of[step] as usize)
    }

    /// Every unit, in order.
    pub(super) fn all(&self) -> &[u32] {
        &self.all
    }

    /// The units of the cone `slot` depends on, in order, found once.
    /// A unit runs whole, so the set is closed over every member's
    /// producers, not only the producers of the steps the output reads:
    /// a member outside the cone still runs, and its inputs must be
    /// current when it does.
    #[inline]
    pub(super) fn of(&mut self, slot: usize) -> &[u32] {
        if self.by_slot.get(slot).is_none_or(|c| c.is_none()) {
            self.find(slot);
        }
        self.by_slot[slot].as_deref().unwrap_or(&[])
    }

    /// The slots no step writes that a pull of `slot` reads, sorted;
    /// see `reads_by_slot`.
    fn reads_of(&mut self, slot: usize) -> &[usize] {
        if self.reads_by_slot.get(slot).is_none_or(|r| r.is_none()) {
            self.find(slot);
        }
        self.reads_by_slot[slot].as_deref().unwrap_or(&[])
    }

    #[cold]
    fn find(&mut self, slot: usize) {
        if slot >= self.by_slot.len() {
            self.by_slot.resize(slot + 1, None);
            self.reads_by_slot.resize(slot + 1, None);
        }
        {
            let mut unit_seen = vec![false; self.members.len()];
            let producer_of = |s: usize| self.producer.get(s).copied().filter(|&p| p != usize::MAX);
            let mut stack: Vec<usize> = producer_of(slot).into_iter().collect();
            let mut units: Vec<u32> = Vec::new();
            let mut reads: Vec<usize> = Vec::new();
            if stack.is_empty() {
                reads.push(slot);
            }
            while let Some(step) = stack.pop() {
                let unit = self.unit_of[step];
                if unit_seen[unit as usize] {
                    continue;
                }
                unit_seen[unit as usize] = true;
                units.push(unit);
                for &m in self.members[unit as usize].iter() {
                    for &s in self.inputs[m].iter() {
                        match producer_of(s) {
                            Some(p) => stack.push(p),
                            None => reads.push(s),
                        }
                    }
                }
            }
            // Unit numbers are in dependency order, so sorted is a valid
            // order to run them in.
            units.sort_unstable();
            units.dedup();
            reads.sort_unstable();
            reads.dedup();
            self.by_slot[slot] = Some(units.into());
            self.reads_by_slot[slot] = Some(reads.into());
        }
    }
}

impl Clone for JitCore {
    fn clone(&self) -> Self {
        let mut core = JitCore {
            engine: self.engine,
            buffer: self.buffer.clone(),
            coord_count: self.coord_count,
            output_map: self.output_map.clone(),
            guard_slots: self.guard_slots.clone(),
            output_types: self.output_types.clone(),
            externs: self.externs.clone(),
            traversals: self.traversals.clone(),
            _module: self._module.clone(),
            fallible: self.fallible,
            _nodes: self._nodes.clone(),
            drive: self.drive.clone(),
            sites: self.sites.clone(),
            tracker: self.tracker,
            scratch: self.scratch.clone(),
            ref_scratch: self.ref_scratch.clone(),
            volatile_steps: self.volatile_steps.clone(),
            cones: self.cones.clone(),
            unit_clean: self.unit_clean.clone(),
            volatile_units: self.volatile_units.clone(),
            entry: self.entry,
            outputs_at: self.outputs_at.clone(),
            side_units: self.side_units.clone(),
            folded_side_units: self.folded_side_units.clone(),
            side_dependents: self.side_dependents.clone(),
        };
        // Every pair points into this state's own storage (axiom S3):
        // a step's scratch entry, the value an extern stores.
        for &(slot, idx) in &core.ref_scratch {
            let (p, l) = core.scratch[idx].ptr_len();
            core.buffer[slot] = p;
            core.buffer[slot + 1] = l;
        }
        core.externs.seed(&mut core.buffer, None);
        core
    }
}

impl JitCore {
    /// Nothing to mark here: a bound cell's value arrives at the next
    /// refresh, which dirties the slot's readers (or every unit, on the
    /// raw kernel) when it takes the value.
    fn dirty_input(&mut self, _slot: usize) {}

    /// The program's identity: the node list, which every kernel created
    /// from the program and every fork shares, and no other program has.
    fn program_identity(&self) -> usize {
        std::sync::Arc::as_ptr(&self._nodes) as *const () as usize
    }

    /// The broadcast cell for a named output, created on the first ask,
    /// as the other compiled engines make theirs. An output whose unit
    /// has not run in this round starts the cell at `None`, as the
    /// interpreter's does, until the first pull publishes.
    fn output_cell_for(&self, name: &str) -> Option<crate::kernel::SharedCell> {
        let slot = *self.output_map.get(name)?;
        let uncomputed = self
            .cones
            .unit_of_slot(slot)
            .is_some_and(|u| self.unit_clean[u] == 0);
        let initial = if uncomputed {
            crate::ast::Value::None
        } else {
            let ty = self
                .output_types
                .get(name)
                .copied()
                .unwrap_or(crate::ast::PortType::U64);
            self.slot_value(slot, ty)
        };
        Some(self.externs.output_cell(slot, initial))
    }

    /// Publish the value at `slot` through its broadcast cell, if a
    /// descendant asked for one. Out of line: only a program composed
    /// under reaches it, and the pull path keeps only the flag check.
    #[cold]
    #[inline(never)]
    pub(super) fn publish_slot(&self, slot: usize, value: &crate::ast::Value) {
        if let Some(cell) = self.externs.published_output(slot) {
            cell.publish(value.clone());
        }
    }

    /// Axiom S2 typed accessor core (borrow ties to `&self`), as the
    /// closure tier and the hybrid have it. The pure tier owns the
    /// same scratch and the same `(slot → entry)` map, so the typed
    /// borrows read the same way here; `guard_slots` is this core's
    /// name for the per-slot `Ref2` mask.
    fn ref_entry(&self, slot: usize) -> &crate::ast::ScratchBuf {
        match self.ref_scratch.iter().find(|(s, _)| *s == slot) {
            Some(&(_, idx)) => &self.scratch[idx],
            None if self.guard_slots.get(slot).copied().unwrap_or(false) => panic!(
                "slot {slot} is a Ref pair owned by the CALLER (a kernel \
                 input) — read it on the caller side"
            ),
            None => panic!("slot {slot} is not a Ref2-colored slot"),
        }
    }

    /// The value at `slot` decoded as `ty`, a pair copied out.
    pub(super) fn slot_value(&self, slot: usize, ty: crate::ast::PortType) -> crate::ast::Value {
        crate::compile::marshal::decode_output(&self.buffer, slot, ty)
    }

    /// One native function is the program.
    pub(super) fn plan(&self) -> crate::EnginePlan {
        crate::EnginePlan {
            native_segments: 1,
            ..Default::default()
        }
    }

    /// Every unit is not current, except a compile-constant side
    /// channel, which ran when the program was built and never runs
    /// again ([`crate::compile::is_side_channel`]); the next pull or
    /// evaluation applies the pending write first. What a host's
    /// `invalidate_all` does, and the state a kernel created from a
    /// shared program starts in.
    pub(super) fn invalidate_all(&mut self) {
        clear_except(&mut self.unit_clean, &self.folded_side_units);
        self.drive.stale = true;
    }

    /// Record which steps are side channels (`alone`, per step) and,
    /// for the raw kernel, per input slot the units that read the slot
    /// (`dependents`; empty for push-pull). Called by the builder once,
    /// before the constant fold.
    pub(super) fn set_side_channels(&mut self, alone: &[bool], dependents: &[Vec<usize>]) {
        let mut side: Vec<usize> = alone
            .iter()
            .enumerate()
            .filter(|&(_, &a)| a)
            .map(|(step, _)| self.cones.unit_of(step))
            .filter(|u| self.volatile_units.binary_search(u).is_err())
            .collect();
        side.sort_unstable();
        side.dedup();
        self.side_dependents = if side.is_empty() {
            Vec::new()
        } else {
            dependents
                .iter()
                .map(|units| {
                    units
                        .iter()
                        .copied()
                        .filter(|u| side.binary_search(u).is_ok())
                        .collect()
                })
                .collect()
        };
        self.side_units = side;
    }

    /// The side channels that read input `slot` are not current.
    #[inline]
    pub(super) fn dirty_side_dependents(&mut self, slot: usize) {
        if let Some(units) = self.side_dependents.get(slot) {
            for &u in units {
                self.unit_clean[u] = 0;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        total_slots: usize,
        coord_count: usize,
        output_map: HashMap<String, usize>,
        code: JitCode,
        nodes: Vec<Box<dyn PolydatNode>>,
        scratch: ScratchPlan,
        volatile_steps: Vec<usize>,
        entry: super::codegen::NativeDispatchFn,
        cones: ConePlan,
    ) -> Self {
        let mut volatile_units: Vec<usize> =
            volatile_steps.iter().map(|&s| cones.unit_of(s)).collect();
        volatile_units.sort_unstable();
        volatile_units.dedup();
        let unit_count = cones.unit_count();
        let mut core = Self {
            // The pure tier, not `Native`: this core belongs to a
            // kernel that refused every node without a native lowering
            // rather than running its closure, and `engine()` reports
            // what ran. The raw builder overwrites the mode.
            engine: crate::compile::select::Engine::PureNative(
                crate::compile::select::Provenance::PushPull,
            ),
            buffer: vec![0u64; total_slots + 1],
            coord_count,
            output_map,
            guard_slots: Vec::new(),
            output_types: HashMap::new(),
            externs: crate::compile::externs::Externs::coordinates_only(coord_count),
            traversals: Vec::new().into(),
            fallible: code.fallible(),
            _module: code,
            _nodes: std::sync::Arc::new(nodes),
            drive: crate::compile::Drive::default(),
            sites: std::sync::Arc::default(),
            tracker: total_slots,
            scratch: scratch
                .elems
                .iter()
                .map(|e| crate::ast::ScratchBuf::new(*e))
                .collect(),
            ref_scratch: scratch.refs,
            volatile_steps,
            cones,
            unit_clean: vec![0u8; unit_count],
            volatile_units,
            entry,
            outputs_at: Vec::new(),
            side_units: Vec::new(),
            folded_side_units: Vec::new(),
            side_dependents: Vec::new(),
        };
        // Every pair names its own entry from the start (axiom S3), as
        // a clone's do. A pull runs only its cone, so a step outside
        // every cone pulled so far has not run, and its pair must still
        // name its entry, empty until the step writes it (S9(a)).
        for &(slot, idx) in &core.ref_scratch {
            let (p, l) = core.scratch[idx].ptr_len();
            core.buffer[slot] = p;
            core.buffer[slot + 1] = l;
        }
        core
    }

    /// Run the units of `slot`'s cone that are not current, or of the
    /// whole program for `None`. The function is handed the cone's
    /// precomputed order and the clean flags: it tests each unit's flag
    /// itself, runs the stale ones, and marks each current as it ends.
    ///
    /// An unset extern that native code reads is refused here, before
    /// the run, when the units about to run read it (engines.md §3.3):
    /// native code cannot carry a `None`. While every extern native code
    /// reads has a value this is one integer check.
    #[inline]
    pub(super) fn run_units(&mut self, slot: Option<usize>) {
        if self.externs.any_unset_read() {
            self.refuse_unset_read(slot);
        }
        let units: &[u32] = match slot {
            Some(s) => self.cones.of(s),
            None => self.cones.all(),
        };
        // The order lives behind an `Arc` the run does not touch, so
        // its address holds across the call.
        let list = units.as_ptr();
        let len = units.len() as u64;
        let entry = self.entry;
        let buf_const = self.buffer.as_ptr();
        let buf_mut = self.buffer.as_mut_ptr();
        let sc = self.scratch.as_mut_ptr();
        let clean = self.unit_clean.as_mut_ptr();
        self.run(move || unsafe {
            (entry)(buf_const, buf_mut, sc, list, len, clean);
        });
    }

    /// A new round on the raw kernel, which keeps no dependents lists
    /// for pure units: every unit is dirty, except a side channel, whose
    /// flag only a write to an input it depends on clears
    /// (`dirty_side_dependents`). Rerunning a current pure unit is not
    /// observed; rerunning a current side channel is.
    #[inline]
    pub(super) fn dirty_all_units(&mut self) {
        if self.side_units.is_empty() {
            self.unit_clean.fill(0);
        } else {
            clear_except(&mut self.unit_clean, &self.side_units);
        }
    }

    /// The units that hold volatile steps are dirty again: every read
    /// does this (runtime_model.md R1.v). Volatile and non-volatile
    /// nodes never share a unit, so the steps upstream of a volatile
    /// step keep their currency.
    pub(super) fn dirty_volatile_units(&mut self) {
        for &u in &self.volatile_units {
            self.unit_clean[u] = 0;
        }
    }

    /// The output at `index` in the host's order: its slot and type.
    fn output_at(&mut self, index: usize) -> (usize, crate::ast::PortType) {
        if self.outputs_at.is_empty() {
            self.outputs_at = self
                .externs
                .output_names()
                .iter()
                .map(|n| {
                    let slot = self.output_map[n];
                    let ty = self
                        .output_types
                        .get(n)
                        .copied()
                        .unwrap_or(crate::ast::PortType::U64);
                    (slot, ty)
                })
                .collect();
        }
        *self
            .outputs_at
            .get(index)
            .unwrap_or_else(|| panic!("no output at index {index}"))
    }

    /// Whether the program has a volatile step, which every read
    /// re-evaluates (R1.v).
    #[inline]
    fn has_volatile(&self) -> bool {
        !self.volatile_steps.is_empty()
    }

    /// Axiom S9(a): every scratch-backed pair in the buffer names its
    /// own entry, checked after a run in debug builds.
    #[cfg(debug_assertions)]
    fn validate_refs(&self) {
        for &(slot, idx) in &self.ref_scratch {
            let (p, l) = self.scratch[idx].ptr_len();
            assert!(
                self.buffer[slot] == p && self.buffer[slot + 1] == l,
                "S9 ref-validator: slot pair ({slot}, {}) = ({:#x}, {}) does not match \
                 scratch[{idx}] = ({p:#x}, {l})",
                slot + 1,
                self.buffer[slot],
                self.buffer[slot + 1],
            );
        }
    }

    /// Install the extern inputs, written through into the buffer now.
    pub(super) fn set_externs(&mut self, externs: crate::compile::externs::Externs) {
        externs.seed(&mut self.buffer, None);
        self.externs = externs;
    }

    /// Set an extern by name; returns its slot for dirty marking.
    fn set_extern(
        &mut self,
        name: &str,
        value: crate::ast::Value,
    ) -> Result<usize, crate::kernel::WriteError> {
        Ok(self.externs.set(name, value, &mut self.buffer)?.0)
    }

    /// [`Self::set_extern`] by input index.
    fn set_extern_at(
        &mut self,
        index: usize,
        value: crate::ast::Value,
    ) -> Result<usize, crate::kernel::WriteError> {
        Ok(self.externs.set_at(index, value, &mut self.buffer)?.0)
    }

    /// Bind a `shared` binding to `cell` (engines.md §3.6). The
    /// next pull or evaluation reads it.
    fn attach_cell(
        &mut self,
        name: &str,
        cell: crate::kernel::SharedCell,
    ) -> Result<(), crate::kernel::SharedCellError> {
        self.externs.attach_cell(name, cell)?;
        self.drive.stale = true;
        Ok(())
    }

    /// Take what cells other holders published: each changed slot is
    /// written through, and the slots come back for the caller to dirty
    /// what reads them. Out of line, as a refresh is rare; the caller
    /// checks `cells_dirty` first.
    #[cold]
    #[inline(never)]
    pub(super) fn take_refreshed(&mut self) -> Vec<usize> {
        self.externs.refresh_cells(&mut self.buffer);
        self.externs.take_changed()
    }

    /// Run one native evaluation inside the longjmp catch. The caller
    /// has taken what cells other holders published and refused an
    /// unset extern the run reads.
    #[inline]
    fn run(&mut self, native: impl FnOnce()) {
        // Code that calls no helper cannot fail: it runs bare. Otherwise
        // native code names the step it is in before each helper call;
        // a failure before any names none. The capture guard is armed
        // for the run, so the helper's panic is recorded quietly and
        // re-raised enriched, as the interpreter re-raises a node's
        // (engines.md §3.4).
        if !self.fallible {
            native();
        } else {
            self.buffer[self.tracker] = u64::MAX;
            let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                super::codegen::invoke_with_catch(native)
            }));
            drop(capture);
            if let Err(payload) = outcome {
                let step = self.buffer[self.tracker] as usize;
                let sites = std::sync::Arc::clone(&self.sites);
                sites.reraise(payload, step, &self.buffer, None);
            }
        }
        #[cfg(debug_assertions)]
        self.validate_refs();
    }

    /// Refuse the run of `slot`'s cone, or of every unit for `None`,
    /// when one of its units reads an unset extern, naming the first.
    /// A cone that reads none of the unset externs runs, as the other
    /// engines answer an output that does not depend on one.
    #[cold]
    #[inline(never)]
    fn refuse_unset_read(&mut self, slot: Option<usize>) {
        let unset = match slot {
            None => self.externs.first_unset(|_| true),
            Some(s) => {
                let reads = self.cones.reads_of(s);
                self.externs
                    .first_unset(|x| reads.binary_search(&x).is_ok())
            }
        };
        let Some((name, ty)) = unset else {
            return;
        };
        panic!(
            "extern '{name}' ({ty}) has no value and this evaluation reads it, on \
             the pure native tier, which cannot carry a `None`: every step is native \
             code and there is no closure to propagate one through. Either it was \
             declared without a default and never set, or a host cleared it after \
             the build. Set it with set_input before pulling; where a `const` reads \
             it, give it a default in its declaration, because a const is evaluated \
             when the kernel is built, before a host can set anything. Or run this \
             program on `native`, which answers a cleared extern with `None` as the \
             interpreter does (docs/design/engines.md §3.3)"
        );
    }

    /// The compile-constant fold of the runtime model on this tier: a
    /// step no input reaches runs at build, once, and is current from
    /// then on, so what is knowable at build is known at build and
    /// fails at build.
    ///
    /// The other two compiled tiers keep a step list and run the
    /// constant steps out of it. This tier has one compiled function
    /// and no list, so the constant steps are compiled a second time
    /// into an entry of their own, run once over this core's buffer and
    /// scratch, and dropped with the code that held them. The steps
    /// carry absolute slot indices, so the entry writes the same slots
    /// the whole-program function would have.
    ///
    /// Externs are not consulted: a compile-constant step is one no
    /// input reaches, extern inputs included, so a program whose
    /// externs are still unset folds its constants anyway. That is the
    /// difference from a pull or an evaluation, whose caller refuses an
    /// unset extern the run reads before [`Self::run`] (engines.md §3.3).
    pub(super) fn fold_constants(
        &mut self,
        folded: &[(super::codegen::JitOp, Vec<usize>, Vec<usize>)],
        origin: &[usize],
        total_slots: usize,
    ) -> Result<(), crate::KernelError> {
        if folded.is_empty() {
            return Ok(());
        }
        // A constant side channel is observed here, once, and its unit
        // is current from now on, so no pull runs it a second time.
        // Other constant steps may share a unit with steps that are not
        // constant, so their units run as the rest do.
        let mut ran: Vec<usize> = origin
            .iter()
            .map(|&step| self.cones.unit_of(step))
            .filter(|u| self.side_units.binary_search(u).is_ok())
            .collect();
        ran.sort_unstable();
        ran.dedup();
        // Graph order is topological and a constant depends on
        // constants alone, so the filtered order is a valid order.
        let (code_fn, code) = super::codegen::compile_jit_entry(folded, Some(total_slots))
            .map_err(|reason| crate::KernelError::ConstantFold { reason })?;
        let buf_ptr_const = self.buffer.as_ptr();
        let buf_ptr_mut = self.buffer.as_mut_ptr();
        let sc = self.scratch.as_mut_ptr();
        let native = move || unsafe {
            (code_fn)(buf_ptr_const, buf_ptr_mut, sc);
        };
        if !code.fallible() {
            native();
        } else {
            self.buffer[self.tracker] = u64::MAX;
            let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                super::codegen::invoke_with_catch(native)
            }));
            drop(capture);
            if let Err(payload) = outcome {
                // The entry counts its own steps, so the tracker holds
                // an index into `folded`; the attribution is keyed by
                // the program's step, which `origin` gives back.
                let step = self.buffer[self.tracker] as usize;
                let step = origin.get(step).copied().unwrap_or(step);
                let sites = std::sync::Arc::clone(&self.sites);
                return Err(crate::KernelError::ConstantFold {
                    reason: sites.describe(payload, step, &self.buffer, None),
                });
            }
        }
        // `code` owns the executable memory the call ran in, so it is
        // kept alive to here and dropped after, not before.
        drop(code);
        for &u in &ran {
            self.unit_clean[u] = 1;
        }
        self.folded_side_units = ran;
        Ok(())
    }
}

macro_rules! jit_accessors {
    () => {
        crate::compile::ref_readers!();

        /// Returns the number of coordinate inputs this kernel accepts.
        pub fn coord_count(&self) -> usize {
            self.core.externs.coordinate_count()
        }

        /// Returns the buffer slot index for the named output, if present.
        pub fn resolve_output(&self, name: &str) -> Option<usize> {
            self.core.output_map.get(name).copied()
        }

        /// Returns the raw u64 value stored in the named output slot.
        #[inline]
        pub fn get(&self, name: &str) -> u64 {
            self.get_slot(self.core.output_map[name])
        }

        /// Returns the raw u64 value stored at the given buffer slot
        /// index. Refuses a `Ref2` slot (axiom S2): read those
        /// through [`Self::get_value`].
        #[inline]
        pub fn get_slot(&self, slot: usize) -> u64 {
            if self.core.guard_slots.get(slot).copied().unwrap_or(false) {
                panic!(
                    "slot {slot} is Ref2-colored; a raw u64 read would leak an interior \
                     address. Use get_value to decode it."
                );
            }
            self.core.buffer[slot]
        }

        /// The named output as a typed `Value`, decoded by its port type:
        /// a reference pair is copied out, so the caller never holds a
        /// reference into the buffer.
        pub fn get_value(&self, name: &str) -> crate::ast::Value {
            let slot = self.core.output_map[name];
            let ty = self
                .core
                .output_types
                .get(name)
                .copied()
                .unwrap_or(crate::ast::PortType::U64);
            crate::compile::marshal::decode_output(&self.core.buffer, slot, ty)
        }

        /// Record the slots raw readers must refuse and each output's
        /// port type. Called by the assembler after construction.
        pub(crate) fn set_slot_info(
            &mut self,
            guard_slots: Vec<bool>,
            output_types: HashMap<String, crate::ast::PortType>,
        ) {
            self.core.guard_slots = guard_slots;
            self.core.output_types = output_types;
        }

        /// Where each step came from, for the failure path (engines.md §3.4).
        pub(crate) fn set_attribution(
            &mut self,
            sites: std::sync::Arc<crate::compile::Attribution>,
        ) {
            self.core.sites = sites;
        }

        /// Run this program's compile-constant steps once, at build; see
        /// [`JitCore::fold_constants`]. Called by the assembler after
        /// the attribution is in place, so a constant that fails names
        /// its node.
        pub(crate) fn fold_constants(
            &mut self,
            folded: &[(super::codegen::JitOp, Vec<usize>, Vec<usize>)],
            origin: &[usize],
            total_slots: usize,
        ) -> Result<(), crate::KernelError> {
            self.core.fold_constants(folded, origin, total_slots)
        }

        /// Set an extern by name, as `PolydatState::set_input` does on
        /// the interpreter. The value must be of the declared port
        /// type. The value is written through into the buffer at once,
        /// whatever its color, and every step downstream of the extern
        /// reruns at the next evaluation.
        pub fn set_input(
            &mut self,
            name: &str,
            value: crate::ast::Value,
        ) -> Result<(), crate::kernel::WriteError> {
            let slot = self.core.set_extern(name, value)?;
            self.mark_input_changed(slot);
            Ok(())
        }

        /// [`Self::set_input`] by input index.
        pub fn set_input_at(
            &mut self,
            index: usize,
            value: crate::ast::Value,
        ) -> Result<(), crate::kernel::WriteError> {
            let slot = self.core.set_extern_at(index, value)?;
            self.mark_input_changed(slot);
            Ok(())
        }

        /// The kernel's externs by name and declared type.
        pub fn externs(&self) -> Vec<(&str, crate::ast::PortType)> {
            self.core.externs.names()
        }

        /// Every step downstream of a coordinate reruns at the next
        /// evaluation: the state a kernel created from a shared program
        /// starts in.
        fn mark_all_dirty(&mut self) {
            for i in 0..self.core.coord_count {
                self.mark_input_changed(i);
            }
        }

        /// The named output through the `Kernel` trait: the pending
        /// writes are applied and the output's cone runs, and nothing
        /// else (engines.md §3.1). The value is published through the
        /// output's broadcast cell when a descendant asked for one.
        fn pull_value(&mut self, name: &str) -> crate::ast::Value {
            let slot = self.core.output_map[name];
            let ty = self
                .core
                .output_types
                .get(name)
                .copied()
                .unwrap_or(crate::ast::PortType::U64);
            self.pull_publishing(slot, ty)
        }

        /// [`Self::pull_value`] by output index, through the index's
        /// slot and type rather than its name.
        fn pull_value_at(&mut self, index: usize) -> crate::ast::Value {
            let (slot, ty) = self.core.output_at(index);
            self.pull_publishing(slot, ty)
        }

        /// A pull, then the publish when a descendant is bound. The flag
        /// is checked before the pull, so a program nobody composed
        /// under pays one load and holds no value across it.
        #[inline]
        fn pull_publishing(&mut self, slot: usize, ty: crate::ast::PortType) -> crate::ast::Value {
            if self.core.externs.broadcasts() {
                let value = self.pull_slot(slot, ty);
                self.core.publish_slot(slot, &value);
                return value;
            }
            self.pull_slot(slot, ty)
        }

        /// `eval` through the `Kernel` trait: the coordinates the host
        /// put, if it put any since they were last applied, then every
        /// unit.
        fn eval_pending(&mut self) {
            if self.core.drive.put {
                self.put_pending();
            }
            self.eval(&[]);
        }

        /// Write the coordinates the host put together, each read from
        /// the pending record by index: the record is not moved out and
        /// back, which would leave a vector to drop on the pull path.
        #[inline]
        fn put_pending(&mut self) {
            self.core.drive.put = false;
            let count = self
                .core
                .drive
                .coords
                .len()
                .min(self.core.externs.coordinate_slots());
            for i in 0..count {
                let c = self.core.drive.coords[i];
                self.put_coord(i, c);
            }
        }

        /// Put one coordinate now: its register is written and its
        /// dependents are not current, and no other coordinate is
        /// touched (`Kernel::put`).
        #[inline]
        fn put_coordinate(&mut self, index: usize, value: u64) {
            self.put_coord(index, value);
            self.core.drive.put_one(index, value);
        }

        /// The cursors the program declares, with the partitions the
        /// compiler resolved where its `over` clause and extent were
        /// constant, as `PolydatProgram::cursor_schemas` reports them.
        pub fn cursor_schemas(&self) -> &[crate::iteration::source::SourceSchema] {
            self.core.externs.cursor_schemas()
        }

        /// Narrow a cursor to one partition, as `narrow_cursor` does on
        /// the interpreter: its `Ext` slot and six scalar projections
        /// are set as externs.
        pub fn set_cursor(
            &mut self,
            name: &str,
            partition: &crate::iteration::cursor_partition::Partition,
        ) -> Result<(), crate::kernel::WriteError> {
            for (slot, value) in self.core.externs.cursor_writes(name, partition)? {
                self.set_input(&slot, value)?;
            }
            Ok(())
        }
    };
}

// ── JitKernelRaw ───────────────────────────────────────────

/// Raw JIT kernel: no provenance. Every write begins a round in which
/// every pure unit is dirty; `eval` runs them all, and a pull runs its
/// output's cone, each unit at most once in the round. A side channel
/// is the exception: it keeps its currency across rounds, and runs only
/// after a write to an input it depends on
/// ([`crate::compile::is_side_channel`]).
#[derive(Clone)]
#[doc(hidden)]
pub struct JitKernelRaw {
    pub(super) core: JitCore,
}

impl JitKernelRaw {
    /// A pull through the `Kernel` trait: a pending write begins a
    /// round, then the output's cone runs.
    fn pull_slot(&mut self, slot: usize, ty: crate::ast::PortType) -> crate::ast::Value {
        if self.core.drive.stale || self.core.externs.cells_dirty() {
            // The coordinates are written once per put by the host.
            if self.core.drive.put {
                self.put_pending();
            }
            self.core.drive.stale = false;
            self.refresh_cells();
            self.core.dirty_all_units();
        } else if self.core.has_volatile() {
            self.core.dirty_volatile_units();
        }
        self.core.run_units(Some(slot));
        self.core.slot_value(slot, ty)
    }

    /// Put coordinate `i`: the register takes `c`, and the side
    /// channels that read it are not current, whatever value it held.
    #[inline]
    fn put_coord(&mut self, i: usize, c: u64) {
        self.core.buffer[i] = c;
        if !self.core.side_units.is_empty() {
            self.core.dirty_side_dependents(i);
        }
    }

    /// The plan for putting the coordinates at `slots` together. A raw
    /// kernel runs every pure unit of a cone at each round, so what a
    /// put invalidates is the side channels that read the coordinates,
    /// each once.
    fn put_plan(&self, slots: &[usize]) -> crate::kernel::PutPlan {
        crate::kernel::PutPlan::over(slots, |slot| {
            self.core
                .side_dependents
                .get(slot)
                .map_or(&[], Vec::as_slice)
        })
    }

    /// Put a plan's coordinates: the registers, then the plan's side
    /// channels marked not current, once.
    #[inline]
    fn put_planned(&mut self, plan: &crate::kernel::PutPlan, values: &[u64]) {
        for (&slot, &value) in plan.slots.iter().zip(values) {
            self.core.buffer[slot] = value;
            self.core.drive.put_one(slot, value);
        }
        for &unit in &plan.dependents {
            self.core.unit_clean[unit] = 0;
        }
    }

    /// The coordinates, written into the buffer. Each one written makes
    /// the side channels that read it not current, whatever its value.
    #[inline]
    fn write_coords(&mut self, coords: &[u64]) {
        if !self.core.side_units.is_empty() {
            return self.write_coords_observed(coords);
        }
        // Written one by one, as the other kernels write them: a slice
        // copy of a runtime length is a call to memcpy, which costs
        // more than the three stores it replaces.
        for (i, &c) in coords
            .iter()
            .enumerate()
            .take(self.core.externs.coordinate_slots())
        {
            self.core.buffer[i] = c;
        }
    }

    /// `write_coords` for a program with a side channel. Out of line, so
    /// a program without one keeps the loop above as it is.
    #[cold]
    #[inline(never)]
    fn write_coords_observed(&mut self, coords: &[u64]) {
        for (i, &c) in coords
            .iter()
            .enumerate()
            .take(self.core.externs.coordinate_slots())
        {
            self.core.buffer[i] = c;
            self.core.dirty_side_dependents(i);
        }
    }
    /// Evaluate the kernel with the given coordinate values.
    ///
    /// Predicate violations (`is_positive`, `in_range`,
    /// `is_one_of`) from JIT-lowered code surface as normal
    /// Rust panics carrying the violation message. The
    /// longjmp wrapper in `super::codegen::invoke_with_catch`
    /// handles the transition back to Rust land when the code
    /// calls a helper; code that calls none cannot fail and
    /// runs bare.
    #[inline]
    pub fn eval(&mut self, coords: &[u64]) {
        self.write_coords(coords);
        self.refresh_cells();
        self.core.dirty_all_units();
        self.core.run_units(None);
    }

    /// Take what cells other holders published. Every caller begins a
    /// round that dirties every pure unit, so a changed slot dirties
    /// only the side channels that read it.
    #[inline]
    fn refresh_cells(&mut self) {
        if self.core.externs.cells_dirty() {
            let changed = self.core.take_refreshed();
            for &slot in &changed {
                self.core.dirty_side_dependents(slot);
            }
            self.core.externs.return_changed(changed);
        }
    }

    /// Evaluate and return the value at the given buffer slot index.
    #[inline]
    pub fn eval_for_slot(&mut self, coords: &[u64], slot: usize) -> u64 {
        self.eval(coords);
        self.core.buffer[slot]
    }

    /// A write begins a round: every pure unit is dirty again, and so
    /// are the side channels that read the slot.
    fn mark_input_changed(&mut self, slot: usize) {
        self.core.dirty_all_units();
        self.core.dirty_side_dependents(slot);
    }

    jit_accessors!();
}

// ── JitKernelPushPull ──────────────────────────────────────

/// Full optimization: push-side dirty tracking + pull-side cone guard.
#[derive(Clone)]
#[doc(hidden)]
pub struct JitKernelPushPull {
    pub(super) core: JitCore,
    /// Per input slot, the units that read it, directly or not.
    pub(super) input_dependents: Vec<Vec<usize>>,
    pub(super) slot_provenance: Vec<ProvMask>,
    pub(super) changed_mask: ProvMask,
    /// Set by `set_input`: an extern changed, so the next evaluation
    /// runs whatever the cone guard says.
    pub(super) force_run: bool,
}

impl JitKernelPushPull {
    /// Put coordinate `i`: the register takes `c` and its dependents
    /// are not current, whatever value it held.
    #[inline]
    fn put_coord(&mut self, i: usize, c: u64) {
        self.core.buffer[i] = c;
        self.changed_mask.set(i);
        self.dirty_dependents(i);
    }

    /// The plan for putting the coordinates at `slots` together: the
    /// fusion units that read any of them, each once.
    fn put_plan(&self, slots: &[usize]) -> crate::kernel::PutPlan {
        crate::kernel::PutPlan::over(slots, |slot| {
            self.input_dependents.get(slot).map_or(&[], Vec::as_slice)
        })
    }

    /// Put a plan's coordinates: the registers, then the plan's units
    /// marked not current, once, and the coordinates joined to the
    /// changed-input mask.
    #[inline]
    fn put_planned(&mut self, plan: &crate::kernel::PutPlan, values: &[u64]) {
        for (&slot, &value) in plan.slots.iter().zip(values) {
            self.core.buffer[slot] = value;
            self.core.drive.put_one(slot, value);
        }
        for &unit in &plan.dependents {
            self.core.unit_clean[unit] = 0;
        }
        self.changed_mask.union_with(&plan.mask);
    }

    #[inline]
    fn set_inputs(&mut self, coords: &[u64]) {
        self.changed_mask.clear();
        for (i, &c) in coords
            .iter()
            .enumerate()
            .take(self.core.externs.coordinate_slots())
        {
            self.put_coord(i, c);
        }
        self.after_write();
    }

    /// A write makes every never-current unit run again (R1.v),
    /// whatever the cone guard would say of the pulled output.
    #[inline]
    fn after_write(&mut self) {
        if self.core.has_volatile() {
            self.core.dirty_volatile_units();
            self.force_run = true;
        }
    }

    /// The units downstream of an input slot are dirty.
    #[inline]
    fn dirty_dependents(&mut self, slot: usize) {
        if let Some(units) = self.input_dependents.get(slot) {
            for &u in units {
                self.core.unit_clean[u] = 0;
            }
        }
    }

    /// Every unit downstream of the slot reruns, and the next
    /// evaluation runs whatever the cone guard says.
    fn mark_input_changed(&mut self, slot: usize) {
        self.dirty_dependents(slot);
        self.core.dirty_volatile_units();
        self.force_run = true;
    }

    /// A pull through the `Kernel` trait: the pending coordinates dirty
    /// their dependents, then the output's cone runs its dirty units.
    fn pull_slot(&mut self, slot: usize, ty: crate::ast::PortType) -> crate::ast::Value {
        if self.core.drive.stale {
            // The coordinates are written once per put by the host; a
            // write of something else writes none of them.
            // The coordinates the host put together, once per put,
            // under a changed-input mask that begins empty.
            if self.core.drive.put {
                self.changed_mask.clear();
                self.put_pending();
            }
            self.after_write();
            self.core.drive.stale = false;
        }
        self.refresh_cells();
        // Every read re-evaluates the volatile units its cone reaches.
        if self.core.has_volatile() {
            self.core.dirty_volatile_units();
        }
        self.core.run_units(Some(slot));
        self.core.slot_value(slot, ty)
    }

    /// Evaluate the kernel with the given coordinate values.
    #[inline]
    pub fn eval(&mut self, coords: &[u64]) {
        self.set_inputs(coords);
        self.refresh_cells();
        self.force_run = false;
        self.core.run_units(None);
    }

    /// A cell another holder published to is a changed input: take its
    /// value and dirty the units that read the slot, as a write does.
    #[inline]
    fn refresh_cells(&mut self) {
        if self.core.externs.cells_dirty() {
            self.dirty_refreshed();
        }
    }

    #[cold]
    #[inline(never)]
    fn dirty_refreshed(&mut self) {
        let changed = self.core.take_refreshed();
        for &slot in &changed {
            self.mark_input_changed(slot);
        }
        self.core.externs.return_changed(changed);
    }

    /// Evaluate and return the value at the given buffer slot index,
    /// applying both push and pull optimizations.
    #[inline]
    pub fn eval_for_slot(&mut self, coords: &[u64], slot: usize) -> u64 {
        self.set_inputs(coords);
        self.refresh_cells();
        if !self.force_run
            && slot < self.slot_provenance.len()
            && !self.slot_provenance[slot].intersects(&self.changed_mask)
        {
            return self.core.buffer[slot];
        }
        self.force_run = false;
        self.core.run_units(Some(slot));
        self.core.buffer[slot]
    }

    jit_accessors!();
}

// ── The engine-independent surface (engines.md §3.5) ──────

crate::compile::impl_kernel_trait!(JitKernelRaw);
crate::compile::impl_kernel_trait!(JitKernelPushPull);
crate::compile::impl_slot_kernel!(JitKernelRaw);
crate::compile::impl_slot_kernel!(JitKernelPushPull);

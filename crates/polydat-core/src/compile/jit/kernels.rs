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
    leaves: bool,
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
    /// The `Ref2` outputs whose pair is an extern's, forwarded by its
    /// `__port_` step rather than copied into scratch of its own
    /// (compiled_handles.md §3): `(extern's first slot, port's first
    /// slot, the port's step)`.
    pub(crate) forwarded: Vec<(usize, usize, usize)>,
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
        leaves: bool,
    ) -> Self {
        JitCode(std::sync::Arc::new(FinalizedModule {
            module,
            kits,
            fallible,
            leaves,
        }))
    }

    /// Whether the code may stop at a step whose dedicated operation
    /// answered `None` (a division by zero, NaN to an integer;
    /// [`JitOp::leaves_on_none`](super::JitOp::leaves_on_none)),
    /// without calling anything: it returns the step's position plus
    /// one, the dispatched form too
    /// ([`NativeDispatchLeavingFn`](super::codegen::NativeDispatchLeavingFn)).
    /// The site that runs code which may not leave does not read what
    /// it returns.
    pub(crate) fn leaves(&self) -> bool {
        self.0.leaves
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
/// Its per-cycle state, and the struct itself, are in cache lines of
/// their own ([`Lines`](crate::kernel::lines::Lines)), so kernels on
/// other threads never share a line it writes.
#[repr(align(128))]
pub(super) struct JitCore {
    /// The engine this kernel runs, as it reports it: the tier and
    /// the provenance mode it was built with. State rather than a
    /// property of the type, so one kernel type can serve a tier
    /// that runs native code and one that runs none.
    pub(super) engine: crate::compile::select::Engine,
    pub(super) buffer: crate::kernel::lines::Lines<u64>,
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
    /// How the code is run: under the catch when it calls a helper, and
    /// with the slot it leaves a `None` in read after it when it may
    /// leave.
    pub(super) run: NativeRun,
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
    /// state (axiom S3), in cache lines of their own; native code
    /// receives the base pointer.
    pub(super) scratch: crate::kernel::lines::Lines<crate::ast::ScratchBuf>,
    /// Axiom S9(a): (first slot of a Ref pair → scratch index) for
    /// every scratch-backed Ref output.
    pub(super) ref_scratch: Vec<(usize, usize)>,
    /// The extern ports whose pair is the extern's, forwarded rather
    /// than copied (`ScratchPlan::forwarded`): `(extern's first slot,
    /// port's first slot, the port's unit)`. A clone forwards its own
    /// externs' pairs again, so no port's pair names another state's
    /// value.
    pub(super) forwarded: std::sync::Arc<[(usize, usize, usize)]>,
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
    pub(super) unit_clean: crate::kernel::lines::Lines<u8>,
    /// The units of the never-current steps, cleared at every write.
    pub(super) volatile_units: Vec<usize>,
    /// The program's one function, taking a list of units to run.
    pub(super) entry: super::codegen::NativeDispatchFn,
    /// For a raw program built to run as rounds, the same code with
    /// every step a run runs in one straight function, which a round
    /// enters once ([`JitKernelRaw::as_slot_rounds`]), and which leaves
    /// in the buffer only the outputs the rounds read
    /// (`codegen::forward_round_slots`).
    pub(super) rounds_entry: Option<super::codegen::NativeFn>,
    /// For a raw program built to run as rounds over one range's
    /// values, the loop that runs all of them in native code
    /// ([`RangeEntry`]).
    pub(super) range_entry: Option<RangeEntry>,
    /// Each output by index, as the host names it: its slot and type,
    /// filled on the first pull by index so a pull does not look an
    /// output up by name.
    pub(super) outputs_at: Vec<(usize, crate::ast::PortType)>,
    /// Per output name, its index among the declared outputs, found on
    /// the first pull by name, so a pull by name looks its name up
    /// once and then reads `outputs_at`.
    pub(super) output_positions: HashMap<String, usize>,
    /// The units that are side channels and not volatile, sorted. A
    /// side channel is a unit of its own, and its run is observed, so
    /// its flag is cleared only by a write to an input it depends on or
    /// by `invalidate_all`, in both provenance modes
    /// ([`crate::compile::is_side_channel`]). A volatile side channel
    /// is not here: every read clears its flag, as any volatile unit's.
    /// Nor is a compile-constant one, which no run list holds
    /// ([`ConePlan`]).
    pub(super) side_units: Vec<usize>,
    /// Per input slot, the units of `side_units` that read it, directly
    /// or not: what a write to the slot clears on the raw kernel, which
    /// keeps no other dependents list. Empty when the program has no
    /// such unit, and on the push-pull kernel, whose own dependents
    /// lists hold every unit.
    pub(super) side_dependents: Vec<Vec<usize>>,
}

/// How a pure native kernel runs its code ([`JitCode::fallible`],
/// [`JitCode::leaves`]).
#[derive(Clone, Copy)]
pub(super) enum NativeRun {
    /// The code calls nothing and runs to its end: it runs bare.
    Bare,
    /// The code calls a helper, which may fail: it runs under the catch.
    Caught,
    /// A step's dedicated operation may answer `None` and leave the
    /// code, which then returns the step's position plus one: the kernel
    /// fails naming the node, since the tier keeps no `None`. The code
    /// calls nothing, and runs bare.
    BareLeaves,
    /// As [`NativeRun::BareLeaves`], for code that also calls a helper:
    /// it runs under the catch.
    CaughtLeaves,
}

impl NativeRun {
    /// How the code `code` is run.
    pub(super) fn of(code: &JitCode) -> Self {
        match (code.fallible(), code.leaves()) {
            (false, false) => NativeRun::Bare,
            (true, false) => NativeRun::Caught,
            (false, true) => NativeRun::BareLeaves,
            (true, true) => NativeRun::CaughtLeaves,
        }
    }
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
///
/// A compile-constant step is a unit of its own that no cone and no
/// full evaluation holds: the build folds it and seeds its slots
/// (`JitCore::fold_constants`), so its slots are read as a value no
/// step writes, as an input's are.
#[derive(Clone, Default)]
pub(super) struct ConePlan {
    /// Each step's input slots.
    inputs: std::sync::Arc<[Box<[usize]>]>,
    /// The step that writes each slot, or `usize::MAX` for a slot no
    /// step a run runs writes (an input, an extern, or a
    /// compile-constant step's output, which the build seeds).
    producer: std::sync::Arc<[usize]>,
    /// The unit each step belongs to.
    unit_of: std::sync::Arc<[u32]>,
    /// Each unit's steps.
    members: std::sync::Arc<[Box<[usize]>]>,
    /// Every unit a run runs, in order, for a full evaluation: all but
    /// the compile-constant steps' own.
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
    /// The plan of `steps` over `slots` buffer slots, fused into
    /// `units`, with the cone of every slot of `outputs` found. A step
    /// `constant` marks is compile-constant, and a unit of its own
    /// (`codegen::pure_units`) that no run list holds.
    pub(super) fn new(
        steps: &[(super::codegen::JitOp, Vec<usize>, Vec<usize>)],
        slots: usize,
        units: &crate::compile::fusion_units::UnitPlan,
        outputs: impl IntoIterator<Item = usize>,
        constant: &[bool],
    ) -> Self {
        let folded = |step: usize| constant.get(step).copied().unwrap_or(false);
        let mut producer = vec![usize::MAX; slots + 1];
        for (i, (_, _, outs)) in steps.iter().enumerate() {
            if folded(i) {
                continue;
            }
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
            all: (0..units.units.len())
                .filter(|&u| !units.units[u].iter().all(|&m| folded(m)))
                .map(|u| u as u32)
                .collect(),
            by_slot: vec![None; slots + 1],
            reads_by_slot: vec![None; slots + 1],
        };
        for slot in outputs {
            plan.of(slot);
        }
        plan
    }

    /// The number of units a run runs: every unit but the
    /// compile-constant steps' own.
    #[cfg(test)]
    pub(super) fn unit_count(&self) -> usize {
        self.all.len()
    }

    /// The number of units, those of the compile-constant steps
    /// included: what a clean flag per unit is sized by.
    pub(super) fn unit_total(&self) -> usize {
        self.members.len()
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

    /// The steps of unit `u`, for the failure path.
    fn members_of(&self, u: usize) -> &[usize] {
        &self.members[u]
    }

    /// The units whose steps write a slot a step of unit `u` reads, for
    /// the failure path.
    fn producers_of(&self, u: usize) -> impl Iterator<Item = usize> + '_ {
        self.members[u].iter().flat_map(move |&step| {
            self.inputs[step]
                .iter()
                .filter_map(|&slot| self.unit_of_slot(slot))
        })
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
        let (units, reads) = self.trace(slot);
        self.by_slot[slot] = Some(units.into());
        self.reads_by_slot[slot] = Some(reads.into());
    }

    /// The cone `slot` ends: its units in order, and the slots no step
    /// writes that they read, sorted.
    fn trace(&self, slot: usize) -> (Vec<u32>, Vec<usize>) {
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
        (units, reads)
    }

    /// The cones of `slots` as one: the units any of them holds, each
    /// once, in order, and the slots no step writes that those units
    /// read, sorted. A cone found already is taken from the table, and
    /// another is traced.
    fn union(&self, slots: impl IntoIterator<Item = usize>) -> (Vec<u32>, Vec<usize>) {
        let mut units: Vec<u32> = Vec::new();
        let mut reads: Vec<usize> = Vec::new();
        for slot in slots {
            let found = self.by_slot.get(slot).and_then(|c| c.as_deref());
            let found_reads = self.reads_by_slot.get(slot).and_then(|r| r.as_deref());
            match (found, found_reads) {
                (Some(cone), Some(cone_reads)) => {
                    units.extend_from_slice(cone);
                    reads.extend_from_slice(cone_reads);
                }
                _ => {
                    let (cone, cone_reads) = self.trace(slot);
                    units.extend(cone);
                    reads.extend(cone_reads);
                }
            }
        }
        units.sort_unstable();
        units.dedup();
        reads.sort_unstable();
        reads.dedup();
        (units, reads)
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
            run: self.run,
            _nodes: self._nodes.clone(),
            drive: self.drive.clone(),
            sites: self.sites.clone(),
            tracker: self.tracker,
            scratch: self.scratch.clone(),
            ref_scratch: self.ref_scratch.clone(),
            forwarded: self.forwarded.clone(),
            volatile_steps: self.volatile_steps.clone(),
            cones: self.cones.clone(),
            unit_clean: self.unit_clean.clone(),
            volatile_units: self.volatile_units.clone(),
            entry: self.entry,
            rounds_entry: self.rounds_entry,
            range_entry: self.range_entry.clone(),
            outputs_at: self.outputs_at.clone(),
            output_positions: self.output_positions.clone(),
            side_units: self.side_units.clone(),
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
        // A forwarded port's pair is the extern's, which the seed has
        // just republished into this state's own value.
        for &(from, to, _) in core.forwarded.iter() {
            core.buffer[to] = core.buffer[from];
            core.buffer[to + 1] = core.buffer[from + 1];
        }
        core
    }
}

impl JitCore {
    /// Nothing to mark here: a bound cell's value arrives at the next
    /// refresh, which dirties the slot's readers (or every unit, on the
    /// raw kernel) when it takes the value.
    fn dirty_input(&mut self, _slot: usize) {}

    /// Write a register plan's words into their slots, the low limb
    /// then the high, and carry each into the record of the
    /// coordinates last put together.
    #[inline]
    fn write_register_words(
        &mut self,
        plan: &crate::kernel::RegisterPutPlan,
        words: &[crate::ast::Bits128],
    ) {
        for (&(slot, _), word) in plan.registers.iter().zip(words) {
            self.buffer[slot] = word.0[0];
            self.buffer[slot + 1] = word.0[1];
            self.drive.put_one(slot, word.0[0]);
            self.drive.put_one(slot + 1, word.0[1]);
        }
    }

    /// The program's identity: the node list, which every kernel created
    /// from the program and every fork shares, and no other program has.
    fn program_identity(&self) -> usize {
        std::sync::Arc::as_ptr(&self._nodes) as *const () as usize
    }

    /// The broadcast cell for a named output, created on the first ask,
    /// as the other compiled engines make theirs. An output that is not
    /// current starts the cell at `None`, as on every engine, until the
    /// next pull publishes: its unit has not run since the last write
    /// that reached it, or a write or a cell publication is pending that
    /// the next read takes, which this test counts whatever it reaches.
    #[cold]
    #[inline(never)]
    fn output_cell_for(&self, name: &str) -> Option<crate::kernel::SharedCell> {
        let slot = *self.output_map.get(name)?;
        let uncomputed = self.drive.stale
            || self.externs.cells_dirty()
            || self
                .cones
                .unit_of_slot(slot)
                .is_some_and(|u| self.unit_clean[u] == 0);
        // The type the output's slot is read as, by this and by every
        // pull that publishes: the cell's type.
        let ty = self
            .output_types
            .get(name)
            .copied()
            .unwrap_or(crate::ast::PortType::U64);
        let initial = if uncomputed {
            crate::ast::Value::None
        } else {
            self.slot_value(slot, ty)
        };
        Some(self.externs.output_cell(slot, ty, initial))
    }

    /// Publish the value at `slot` through its broadcast cell, if a
    /// descendant asked for one. Out of line: only a program composed
    /// under reaches it, and the pull path keeps only the flag check.
    #[cold]
    #[inline(never)]
    ///
    /// Unchecked: the cell was made with the output's type
    /// (`output_cell_for`), and `value` is the output's slot read as that
    /// type by the pull that calls this.
    pub(super) fn publish_slot(&self, slot: usize, value: &crate::ast::Value) {
        if let Some(cell) = self.externs.published_output(slot) {
            cell.publish_established(value.clone());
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

    /// Every unit is not current; the next pull or evaluation applies
    /// the pending write first. A compile-constant step, a side channel
    /// included, is not run again: the build folded it, and no run list
    /// holds its unit ([`ConePlan`]). What a host's `invalidate_all`
    /// does, and the state a kernel created from a shared program
    /// starts in.
    pub(super) fn invalidate_all(&mut self) {
        self.unit_clean.fill(0);
        self.drive.stale = true;
    }

    /// Pure native keeps no `None` mask: it counts the unset externs its
    /// code reads (`Externs::unset_read`), which a reset recounts. So a
    /// created kernel has no mask to rebuild.
    pub(super) fn reseed_none(&mut self) {}

    /// Record which steps are side channels a run may run (`alone`, per
    /// step; a compile-constant one is not) and, for the raw kernel,
    /// per input slot the units that read the slot (`dependents`; empty
    /// for push-pull). Called by the builder once, before the constant
    /// fold.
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
        let unit_count = cones.unit_total();
        let mut core = Self {
            // The pure tier, not `Native`: this core belongs to a
            // kernel that refused every node without a native lowering
            // rather than running its closure, and `engine()` reports
            // what ran. The raw builder overwrites the mode.
            engine: crate::compile::select::Engine::PureNative(
                crate::compile::select::Provenance::PushPull,
            ),
            buffer: crate::kernel::lines::Lines::filled(total_slots + 1, 0),
            coord_count,
            output_map,
            guard_slots: Vec::new(),
            output_types: HashMap::new(),
            externs: crate::compile::externs::Externs::coordinates_only(coord_count),
            traversals: Vec::new().into(),
            run: NativeRun::of(&code),
            _module: code,
            _nodes: std::sync::Arc::new(nodes),
            drive: crate::compile::Drive::default(),
            sites: std::sync::Arc::default(),
            tracker: total_slots,
            scratch: scratch
                .elems
                .iter()
                .map(|e| crate::ast::ScratchBuf::new(*e))
                .collect::<Vec<_>>()
                .into(),
            ref_scratch: scratch.refs,
            forwarded: scratch
                .forwarded
                .iter()
                .map(|&(from, to, step)| (from, to, cones.unit_of(step)))
                .collect(),
            volatile_steps,
            cones,
            unit_clean: crate::kernel::lines::Lines::filled(unit_count, 0),
            volatile_units,
            entry,
            rounds_entry: None,
            range_entry: None,
            outputs_at: Vec::new(),
            output_positions: HashMap::new(),
            side_units: Vec::new(),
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
        let list = units.as_ptr();
        let len = units.len() as u64;
        // SAFETY: the order lives behind an `Arc` the run does not
        // touch, so its address holds across the call.
        unsafe { self.enter(list, len) };
    }

    /// Run the units of a read plan that are not current: the union of
    /// its outputs' cones, handed to the function as one list, so the
    /// function is entered once for the set. An unset extern is refused
    /// as [`Self::run_units`] refuses one, when the plan's units read
    /// it.
    #[inline]
    fn run_planned(&mut self, plan: &crate::kernel::ReadPlan) {
        if self.externs.any_unset_read() {
            self.refuse_unset_among(&plan.unit_reads);
        }
        // SAFETY: the plan is borrowed for the call and the run does
        // not touch it, so the list's address holds; its units are
        // this program's, since this kernel made the plan.
        unsafe { self.enter(plan.units.as_ptr(), plan.units.len() as u64) };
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

    /// Run rounds through `entry`, the program's rounds function, while
    /// `feed` gives one
    /// ([`SlotRounds::rounds`](crate::kernel::SlotRounds::rounds)):
    /// where the code left at a step's `None`, the round's number.
    ///
    /// # Safety
    ///
    /// `entry` is this program's rounds function.
    #[inline(always)]
    unsafe fn run_rounds(
        &mut self,
        entry: super::codegen::NativeFn,
        writes: &mut [(usize, u64)],
        reads: &[usize],
        out: &mut [u64],
        feed: &mut crate::kernel::RoundFeed<'_>,
    ) -> Option<u64> {
        let mut round = 0u64;
        while feed(writes, out) {
            for &(slot, bits) in writes.iter() {
                self.buffer[slot] = bits;
            }
            let buffer = self.buffer.as_mut_ptr();
            // SAFETY: the buffer and scratch are this state's own, as for
            // every entry into the program's code.
            if unsafe { (entry)(buffer, buffer, self.scratch.as_mut_ptr()) } != 0 {
                return Some(round);
            }
            for (o, &slot) in out.iter_mut().zip(reads) {
                *o = self.buffer[slot];
            }
            round += 1;
        }
        None
    }

    /// Run the rounds of one range in the program's range loop
    /// ([`RangeEntry`]), whose slots are `range`'s and `carry`'s: the
    /// starting accumulator is written into the carried members' input
    /// slots, the loop runs every round, and the accumulator's bits are
    /// copied out of `reads`. Where a round left at a step's `None`, the
    /// round's number, with `out` holding the carried members as that
    /// round read them.
    ///
    /// # Safety
    ///
    /// `looped` is this program's range loop.
    #[inline(always)]
    unsafe fn run_range_loop(
        &mut self,
        looped: super::codegen::NativeRangeFn,
        range: &crate::kernel::RangeRounds,
        carry: &[(usize, usize, usize)],
        reads: &[usize],
        out: &mut [u64],
    ) -> Option<u64> {
        for &(member, _, to) in carry {
            self.buffer[to] = out[member];
        }
        let mut params = [range.first, range.step, range.count, 0];
        let buffer = self.buffer.as_mut_ptr();
        // SAFETY: the buffer and scratch are this state's own, as for
        // every entry into the program's code, and `params` the four
        // words the loop reads and writes.
        let left = unsafe {
            (looped)(
                buffer,
                buffer,
                self.scratch.as_mut_ptr(),
                params.as_mut_ptr(),
            )
        };
        if left != 0 {
            for &(member, _, to) in carry {
                out[member] = self.buffer[to];
            }
            return Some(params[3]);
        }
        for (o, &slot) in out.iter_mut().zip(reads) {
            *o = self.buffer[slot];
        }
        None
    }

    /// Run the rounds of one range through `entry`, the program's
    /// rounds function
    /// ([`SlotRounds::range_rounds`](crate::kernel::SlotRounds::range_rounds)):
    /// where the code left at a step's `None`, the round's number. The
    /// slots a round writes and copies are checked to be in the buffer
    /// once, before the first round, and written through the buffer's
    /// pointer per round.
    ///
    /// # Safety
    ///
    /// As for [`Self::run_rounds`].
    #[inline(always)]
    unsafe fn run_range_rounds(
        &mut self,
        entry: super::codegen::NativeFn,
        range: &crate::kernel::RangeRounds,
        carry: &[(usize, usize, usize)],
        reads: &[usize],
        out: &mut [u64],
    ) -> Option<u64> {
        let mut value = range.first;
        for &(member, _, to) in carry {
            self.buffer[to] = out[member];
        }
        // Every slot a round writes or copies is in the buffer, checked
        // once here rather than per round.
        let len = self.buffer.len();
        assert!(
            carry.iter().all(|&(_, from, to)| from < len && to < len)
                && range.element.is_none_or(|slot| slot < len),
            "a round's slot outside the buffer"
        );
        let buffer = self.buffer.as_mut_ptr();
        let scratch = self.scratch.as_mut_ptr();
        for round in 0..range.count {
            if round > 0 {
                for &(_, from, to) in carry {
                    // SAFETY: both are in the buffer (above).
                    unsafe { *buffer.add(to) = *buffer.add(from) };
                }
            }
            if let Some(slot) = range.element {
                // SAFETY: in the buffer (above).
                unsafe { *buffer.add(slot) = value };
            }
            value = value.wrapping_add(range.step);
            // SAFETY: as for `run_rounds`.
            if unsafe { (entry)(buffer, buffer, scratch) } != 0 {
                // What the body reads of the accumulator, as the round
                // that left read it.
                for &(member, _, to) in carry {
                    out[member] = self.buffer[to];
                }
                return Some(round);
            }
        }
        for (o, &slot) in out.iter_mut().zip(reads) {
            *o = self.buffer[slot];
        }
        None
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

    /// The plan for reading `outputs` together
    /// ([`ReadPlan`](crate::kernel::ReadPlan)): each one's slot and
    /// decode type, the union of their cones as one unit list, and the
    /// inputs those units read.
    fn read_plan(&self, outputs: &[crate::kernel::OutputRef]) -> crate::kernel::ReadPlan {
        let names = self.externs.output_names();
        let planned: Vec<crate::kernel::PlannedOutput> = outputs
            .iter()
            .map(|output| {
                let name = &names[output.index()];
                crate::kernel::PlannedOutput {
                    index: output.index(),
                    slot: self.output_map[name],
                    port: 0,
                    port_type: self
                        .output_types
                        .get(name)
                        .copied()
                        .unwrap_or(crate::ast::PortType::U64),
                }
            })
            .collect();
        let (units, unit_reads) = self.cones.union(planned.iter().map(|output| output.slot));
        crate::kernel::ReadPlan::over_units(planned, units, unit_reads)
    }

    /// Each output of a plan, decoded from its slot and appended in the
    /// plan's order, and published when a descendant is bound.
    #[inline]
    fn push_outputs(&self, plan: &crate::kernel::ReadPlan, into: &mut Vec<crate::ast::Value>) {
        let publishing = self.externs.broadcasts();
        for output in &plan.outputs {
            let value = self.slot_value(output.slot, output.port_type);
            if publishing {
                self.publish_slot(output.slot, &value);
            }
            into.push(value);
        }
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
        // A forwarded port whose unit is current holds its extern's pair.
        for &(from, to, unit) in self.forwarded.iter() {
            if self.unit_clean[unit] != 0 {
                assert!(
                    self.buffer[to..to + 2] == self.buffer[from..from + 2],
                    "S9 ref-validator: the forwarded pair at slot {to} is not its extern's \
                     at slot {from}"
                );
            }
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

    /// Run one native evaluation, inside the longjmp catch when the code
    /// calls a helper. The caller has taken what cells other holders
    /// published and refused an unset extern the run reads.
    ///
    /// Always inlined: a pull's cone and a set's union both reach it,
    /// and out of line it costs every pull a call (23 instructions,
    /// measured).
    ///
    /// Code that calls no helper cannot fail: it runs bare. Otherwise
    /// native code names the step it is in before each helper call; a
    /// failure before any names none. The capture guard is armed for the
    /// run, so the helper's panic is recorded quietly and re-raised
    /// enriched, as the interpreter re-raises a node's (engines.md §3.4).
    /// Code that may leave at a dedicated operation's `None` returns
    /// where it left, which is tested; other code returns nothing.
    ///
    /// # Safety
    ///
    /// `list` points at `len` unit numbers of this program, and stays
    /// valid for the call.
    #[inline(always)]
    unsafe fn enter(&mut self, list: *const u32, len: u64) {
        let entry = self.entry;
        let buf_const = self.buffer.as_ptr();
        let buf_mut = self.buffer.as_mut_ptr();
        let sc = self.scratch.as_mut_ptr();
        let clean = self.unit_clean.as_mut_ptr();
        match self.run {
            NativeRun::Bare => unsafe { (entry)(buf_const, buf_mut, sc, list, len, clean) },
            NativeRun::Caught => self.run_caught(list, len, move || unsafe {
                (entry)(buf_const, buf_mut, sc, list, len, clean)
            }),
            NativeRun::BareLeaves => {
                // SAFETY: code that may leave was compiled with a return
                // value, the one way the two entry types differ.
                let entry: super::codegen::NativeDispatchLeavingFn =
                    unsafe { std::mem::transmute(entry) };
                let left = unsafe { (entry)(buf_const, buf_mut, sc, list, len, clean) };
                if left != 0 {
                    self.answered_none(left as usize - 1);
                }
            }
            NativeRun::CaughtLeaves => unsafe { self.enter_caught_leaving(list, len) },
        }
        #[cfg(debug_assertions)]
        self.validate_refs();
    }

    /// [`Self::enter`] for code that calls a helper and may leave at a
    /// dedicated operation's `None`: under the catch, with where it left
    /// tested after. Out of line, so the paths of code that cannot leave
    /// stay as small as they were.
    ///
    /// # Safety
    ///
    /// As for [`Self::enter`].
    #[inline(never)]
    unsafe fn enter_caught_leaving(&mut self, list: *const u32, len: u64) {
        // SAFETY: code that may leave was compiled with a return value,
        // the one way the two entry types differ.
        let entry: super::codegen::NativeDispatchLeavingFn =
            unsafe { std::mem::transmute(self.entry) };
        let buf_const = self.buffer.as_ptr();
        let buf_mut = self.buffer.as_mut_ptr();
        let sc = self.scratch.as_mut_ptr();
        let clean = self.unit_clean.as_mut_ptr();
        let left = self.run_caught(list, len, move || unsafe {
            (entry)(buf_const, buf_mut, sc, list, len, clean)
        });
        if left != 0 {
            self.answered_none(left as usize - 1);
        }
    }

    /// [`Self::enter`] under the catch, over the units `list` names.
    #[inline(always)]
    fn run_caught<R>(&mut self, list: *const u32, len: u64, native: impl FnOnce() -> R) -> R {
        self.buffer[self.tracker] = u64::MAX;
        let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            super::codegen::invoke_with_catch(native)
        }));
        drop(capture);
        match outcome {
            Ok(left) => left,
            // SAFETY: `list` names `len` units and is valid for the call,
            // as for `enter`.
            Err(payload) => unsafe { self.settle_failure(list, len, payload) },
        }
    }

    /// A unit of the run over `list` failed with `payload`: report the
    /// read's first failure, the failing node first in the program's
    /// canonical order (engines.md §3.4), as every engine does. A step
    /// is its node here, so the canonical order is the step order. The
    /// listed units that did not finish and hold a step earlier than
    /// the failure are run now, one at a time under the catch, unless a
    /// unit that failed, or one kept from running by a failure, writes
    /// a slot one of their steps reads; a failure of an earlier step
    /// takes the report's place. A unit that failed or did not run
    /// stays stale. Cold: a run that fails nothing never comes here.
    ///
    /// # Safety
    ///
    /// As for [`Self::enter`].
    #[cold]
    #[inline(never)]
    unsafe fn settle_failure(
        &mut self,
        list: *const u32,
        len: u64,
        payload: Box<dyn std::any::Any + Send>,
    ) -> ! {
        let sites = std::sync::Arc::clone(&self.sites);
        let mut step = self.buffer[self.tracker] as usize;
        let mut message = sites.describe_slots(payload, step, &self.buffer, None);
        // A failure before any step was named belongs to no unit, and
        // there is nothing to settle it against.
        if self.buffer[self.tracker] == u64::MAX {
            crate::kernel::engines::reraise_enriched(message)
        }
        // SAFETY: the caller's contract.
        // Copied out unit by unit: the settlement runs units through
        // `&mut self`, which the list may borrow from.
        let units: Vec<u32> = (0..len as usize)
            // SAFETY: `list` names `len` units, valid for the call.
            .map(|i| unsafe { *list.add(i) })
            .collect();
        let mut blocked = vec![false; self.cones.unit_total()];
        if let Some(b) = blocked.get_mut(self.cones.unit_of(step)) {
            *b = true;
        }
        let entry = self.entry;
        for &u in &units {
            let u = u as usize;
            if self.unit_clean[u] != 0 || blocked[u] {
                continue;
            }
            if self.cones.producers_of(u).any(|p| blocked[p]) {
                blocked[u] = true;
                continue;
            }
            if self
                .cones
                .members_of(u)
                .iter()
                .min()
                .is_none_or(|&first| first > step)
            {
                continue;
            }
            let one = [u as u32];
            let one = one.as_ptr();
            let buf_const = self.buffer.as_ptr();
            let buf_mut = self.buffer.as_mut_ptr();
            let sc = self.scratch.as_mut_ptr();
            let clean = self.unit_clean.as_mut_ptr();
            let leaves = matches!(self.run, NativeRun::BareLeaves | NativeRun::CaughtLeaves);
            self.buffer[self.tracker] = u64::MAX;
            let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                super::codegen::invoke_with_catch(move || {
                    if leaves {
                        // SAFETY: code that may leave was compiled with
                        // a return value, as in `enter`.
                        let entry: super::codegen::NativeDispatchLeavingFn =
                            unsafe { std::mem::transmute(entry) };
                        unsafe { (entry)(buf_const, buf_mut, sc, one, 1, clean) }
                    } else {
                        unsafe { (entry)(buf_const, buf_mut, sc, one, 1, clean) };
                        0
                    }
                })
            }));
            drop(capture);
            match outcome {
                // The unit left at a `None` its dedicated operation
                // answered, which this tier refuses by name where a run
                // meets it; it did not finish, so what reads it waits.
                Ok(left) if left != 0 => blocked[u] = true,
                Ok(_) => {}
                Err(payload) => {
                    let at = self.buffer[self.tracker] as usize;
                    if at < step {
                        step = at;
                        message = sites.describe_slots(payload, at, &self.buffer, None);
                    }
                    blocked[u] = true;
                }
            }
        }
        crate::kernel::engines::reraise_enriched(message)
    }

    /// The dedicated operation of `step` answered `None` and the code
    /// left there. The tier keeps no `None`, so the run fails naming the
    /// node, as a kit's `None` fails (engines.md §3.3). The units the run
    /// did not finish stay stale, so a later run runs them again.
    #[cold]
    #[inline(never)]
    fn answered_none(&self, step: usize) -> ! {
        let name = self
            .sites
            .sites
            .get(step)
            .map_or("a node", |site| site.name.as_str());
        let message = super::codegen::answered_none_message(name);
        self.sites
            .reraise(Box::new(message), step, &self.buffer, None)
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
        Self::refuse_unset(unset);
    }

    /// Refuse the run of a read plan's units when one of them reads an
    /// unset extern: `reads` is the sorted list of the slots no step
    /// writes that the units read.
    #[cold]
    #[inline(never)]
    fn refuse_unset_among(&self, reads: &[usize]) {
        Self::refuse_unset(
            self.externs
                .first_unset(|x| reads.binary_search(&x).is_ok()),
        );
    }

    /// The refusal of a run that reads the unset extern `unset`; a run
    /// that reads none is not refused.
    fn refuse_unset(unset: Option<(&str, crate::ast::PortType)>) {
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

    /// The compile-constant fold of the runtime model on this tier:
    /// every compile-constant node is folded at build, once per source,
    /// through its node's `eval` (`compile::fold`), so what is knowable
    /// at build is known at build and fails at build. `constants` are
    /// the compile-constant steps, one per node, so a step's index is
    /// its node's.
    ///
    /// Each constant step is seeded with its node's values. It is a unit
    /// of its own that no run list holds ([`ConePlan`]), so no pull, no
    /// evaluation and no kernel of the program runs it, a side channel
    /// included.
    ///
    /// Externs are not consulted: a compile-constant step is one no
    /// input reaches, extern inputs included, so a program whose
    /// externs are still unset folds its constants anyway. That is the
    /// difference from a pull or an evaluation, whose caller refuses an
    /// unset extern the run reads before [`Self::run`] (engines.md §3.3).
    ///
    /// This tier keeps no `None`. A constant whose value is `None` is
    /// refused here, as a `None` a kit answers is refused when native
    /// code meets it, when a step a run runs reads it or it is a named
    /// output the host reads; one that only other constants read is
    /// not, since no run reads it.
    pub(super) fn fold_constants(
        &mut self,
        constants: &[usize],
        mut folds: crate::compile::fold::FoldSites,
    ) -> Result<(), crate::KernelError> {
        if constants.is_empty() {
            return Ok(());
        }
        folds.fold(&self._nodes, &self.sites)?;
        let mut none: Vec<usize> = Vec::new();
        for &step in constants {
            none.extend(folds.seed(
                &[step],
                &mut self.buffer,
                &mut self.scratch,
                &mut self.ref_scratch,
            ));
        }
        if none.is_empty() {
            return Ok(());
        }
        let is_constant = |step: usize| constants.binary_search(&step).is_ok();
        let declared: Vec<usize> = self
            .externs
            .output_names()
            .iter()
            .filter_map(|name| self.output_map.get(name).copied())
            .collect();
        let read = none.iter().copied().find(|slot| {
            declared.contains(slot)
                || self
                    .cones
                    .inputs
                    .iter()
                    .enumerate()
                    .any(|(step, ins)| !is_constant(step) && ins.contains(slot))
        });
        match read {
            None => Ok(()),
            Some(slot) => Err(crate::KernelError::Refused {
                engine: crate::compile::select::Engine::PureNative(
                    crate::compile::select::Provenance::Auto,
                ),
                reason: format!(
                    "the constant {} is None, and the pure native tier cannot carry a \
                     `None`: every step is native code and there is no closure to keep one. \
                     Run this program on `native`, which keeps the `None` as the interpreter \
                     does (docs/design/engines.md §3.3)",
                    folds.port_of_slot(&self._nodes, &self.sites, slot)
                ),
            }),
        }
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
        pub(crate) fn resolve_output(&self, name: &str) -> Option<usize> {
            self.core.output_map.get(name).copied()
        }

        /// Returns the raw u64 value stored in the named output slot.
        #[inline]
        pub fn output_word(&self, name: &str) -> u64 {
            match self.core.output_map.get(name) {
                Some(&slot) => self.get_slot(slot),
                None => {
                    crate::kernel::unknown_output(name, self.core.externs.listed_outputs().to_vec())
                }
            }
        }

        /// Returns the raw u64 value stored at the given buffer slot
        /// index. Refuses a `Ref2` slot (axiom S2): read those
        /// through [`Self::get_value`].
        #[inline]
        pub(crate) fn get_slot(&self, slot: usize) -> u64 {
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
        pub fn output_value(&self, name: &str) -> crate::ast::Value {
            let Some(&slot) = self.core.output_map.get(name) else {
                crate::kernel::unknown_output(name, self.core.externs.listed_outputs().to_vec())
            };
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

        /// Fold this program's compile-constant steps once, at build,
        /// and seed their slots; see [`JitCore::fold_constants`]. Called
        /// by the assembler after the attribution is in place, so a
        /// constant that fails names its node.
        pub(crate) fn fold_constants(
            &mut self,
            constants: &[usize],
            folds: crate::compile::fold::FoldSites,
        ) -> Result<(), crate::KernelError> {
            self.core.fold_constants(constants, folds)
        }

        /// Write an extern by name, whatever its kind: the typed write
        /// under the const guard of `set_input`. The value must be of
        /// the declared port type. The value is written through into
        /// the buffer at once, whatever its color, and every step
        /// downstream of the extern reruns at the next evaluation.
        fn write_extern(
            &mut self,
            name: &str,
            value: crate::ast::Value,
        ) -> Result<(), crate::kernel::WriteError> {
            let slot = self.core.set_extern(name, value)?;
            self.mark_input_changed(slot);
            Ok(())
        }

        /// [`Self::write_extern`] by input index.
        fn write_extern_at(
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

        /// Set an extern by name: the one write rule of every engine
        /// (`WriteError::admit`), on this kernel as through the
        /// `Kernel` trait. A const's slot is refused with
        /// `WriteError::ConstSlot`, since only initialization writes it,
        /// and a write marks the kernel for its next read.
        pub fn set_input(
            &mut self,
            name: &str,
            value: crate::ast::Value,
        ) -> Result<(), crate::kernel::WriteError> {
            if self.core.externs.is_const_name(name) {
                return Err(crate::kernel::WriteError::ConstSlot {
                    slot: name.to_string(),
                });
            }
            if self
                .core
                .externs
                .streams_view()
                .is_some_and(|s| s.defs().owns(name))
            {
                return Err(crate::kernel::stream::owned_slot(name));
            }
            self.core.drive.stale = true;
            self.write_extern(name, value)
        }

        /// [`Self::set_input`] by input index: crate-private, since an
        /// index of another program's kernel would name another input
        /// here. A host writes by name or through an `Assigner`.
        pub(crate) fn set_input_at(
            &mut self,
            index: usize,
            value: crate::ast::Value,
        ) -> Result<(), crate::kernel::WriteError> {
            if self.core.externs.is_const_index(index) {
                return Err(crate::kernel::WriteError::ConstSlot {
                    slot: self.core.externs.input_names()[index].clone(),
                });
            }
            self.core.drive.stale = true;
            self.write_extern_at(index, value)
        }

        /// [`Self::set_input_at`] as initialization writes it: a const's
        /// slot is accepted (`KernelInternals::init_input_at`).
        fn init_extern_at(
            &mut self,
            index: usize,
            value: crate::ast::Value,
        ) -> Result<(), crate::kernel::WriteError> {
            self.core.drive.stale = true;
            self.write_extern_at(index, value)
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
        /// output's broadcast cell when a descendant asked for one. The
        /// name is resolved to its output's index once, and the pull is
        /// then the pull by index; a name that is not a declared output
        /// is read through its slot, as it always was.
        fn pull_value(&mut self, name: &str) -> crate::ast::Value {
            if self.core.output_positions.is_empty() {
                self.core.output_positions = self
                    .core
                    .externs
                    .output_names()
                    .iter()
                    .enumerate()
                    .map(|(index, name)| (name.clone(), index))
                    .collect();
            }
            if let Some(&index) = self.core.output_positions.get(name) {
                return self.pull_value_at(index);
            }
            let Some(&slot) = self.core.output_map.get(name) else {
                crate::kernel::unknown_output(name, self.core.externs.listed_outputs().to_vec())
            };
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

        /// The plan for reading `outputs` together: the union of their
        /// cones as one unit list.
        fn read_plan(&self, outputs: &[crate::kernel::OutputRef]) -> crate::kernel::ReadPlan {
            self.core.read_plan(outputs)
        }

        /// A plan's outputs through the `Kernel` trait, as one read:
        /// the read begins once, the function is entered once with the
        /// union of the outputs' cones, and each output is decoded and
        /// published as a pull publishes it.
        #[inline]
        fn read_set(&mut self, plan: &crate::kernel::ReadPlan, into: &mut Vec<crate::ast::Value>) {
            into.clear();
            self.begin_read();
            self.core.run_planned(plan);
            self.core.push_outputs(plan, into);
        }

        /// `eval` through the `Kernel` trait: the coordinates the host
        /// put, if it put any since they were last applied, then every
        /// unit.
        fn eval_pending(&mut self) {
            if self.core.drive.put {
                self.put_pending();
            }
            self.eval_coords(&[]);
        }

        /// Write the coordinates the host put together, each read from
        /// the pending record by index: the record is not moved out and
        /// back, which would leave a vector to drop on the pull path.
        #[inline]
        fn put_pending(&mut self) {
            self.core.drive.put = false;
            self.note_put();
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

        /// Put the coordinate word at buffer slot `slot` now: the
        /// register is written and its dependents are not current, and
        /// no other coordinate is touched (`KernelInternals::put_resolved`).
        #[inline]
        fn put_coordinate(&mut self, slot: usize, value: u64) {
            self.put_coord(slot, value);
            self.core.drive.put_one(slot, value);
            self.note_put();
        }

        /// The slot surface's write of the coordinates, in their flat
        /// form (`SlotKernel::eval_coords`, `eval_for_slot`): a put of each
        /// coordinate `coords` reaches, made now, as on the other
        /// compiled engines (`compile::kernel_accessors`). The
        /// coordinates the `Kernel` trait put and no read has applied
        /// are applied first, and each coordinate written here takes its
        /// value in the record of the coordinates last put together.
        #[inline]
        fn put_slot_coords(&mut self, coords: &[u64]) {
            if self.core.drive.put {
                self.put_pending();
            }
            let count = coords.len().min(self.core.externs.coordinate_slots());
            for (i, &c) in coords[..count].iter().enumerate() {
                self.put_coord(i, c);
                self.note_slot_put(i);
                self.core.drive.put_one(i, c);
            }
        }

        /// Put the register word whose low limb is at buffer slot
        /// `slot` now: both limbs are written and the word's
        /// dependents are not current, and no other coordinate is
        /// touched (`KernelInternals::put_register_resolved`). The word's dependents are
        /// listed under each of its two slots, so they are marked at
        /// each limb.
        #[inline]
        fn put_register_word(&mut self, slot: usize, word: crate::ast::Bits128) {
            self.put_coordinate(slot, word.0[0]);
            self.put_coordinate(slot + 1, word.0[1]);
        }

        /// The cursors the program declares, with the partitions the
        /// compiler resolved where its `over` clause and extent were
        /// constant, as `PolydatProgram::cursor_schemas` reports them.
        pub fn cursor_schemas(&self) -> &[crate::iteration::source::SourceSchema] {
            self.core.externs.cursor_schemas()
        }

        /// Narrow a cursor to one partition, as every engine does
        /// (`Kernel::set_cursor`): its `Ext` slot and six scalar
        /// projections are set as externs, each through the typed
        /// write. A name that is not a declared cursor is
        /// `WriteError::UnknownWire`.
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
    crate::compile::no_late_links!();
    /// A pull through the `Kernel` trait: a pending write begins a
    /// round, then the output's cone runs.
    fn pull_slot(&mut self, slot: usize, ty: crate::ast::PortType) -> crate::ast::Value {
        self.begin_read();
        self.core.run_units(Some(slot));
        self.core.slot_value(slot, ty)
    }

    /// Begin a read: a pending write or a cell another holder
    /// published to begins a round, in which every pure unit is dirty;
    /// otherwise the volatile units alone are dirty again (R1.v).
    #[inline(always)]
    fn begin_read(&mut self) {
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

    /// The plan for putting `coordinates` together. A raw kernel runs
    /// every pure unit of a cone at each round, so what a put
    /// invalidates is the side channels that read the coordinates,
    /// each once.
    fn put_plan(&self, coordinates: &[crate::kernel::CoordinateRef]) -> crate::kernel::PutPlan {
        let slots: Vec<usize> = coordinates.iter().map(|c| c.slot()).collect();
        crate::kernel::PutPlan::over(&slots, |slot| {
            self.core
                .side_dependents
                .get(slot)
                .map_or(&[], Vec::as_slice)
        })
    }

    /// The plan for putting the register coordinates `registers`
    /// together: the side channels that read any of them, each once.
    fn put_register_plan(
        &self,
        registers: &[crate::kernel::RegisterCoordinateRef],
    ) -> crate::kernel::RegisterPutPlan {
        crate::kernel::RegisterPutPlan::over_slot_pairs(registers, |slot| {
            self.core
                .side_dependents
                .get(slot)
                .map_or(&[], Vec::as_slice)
        })
    }

    /// Put a plan's register coordinates: both limbs of each word,
    /// then the plan's side channels marked not current, once.
    #[inline]
    fn put_registers_planned(
        &mut self,
        plan: &crate::kernel::RegisterPutPlan,
        words: &[crate::ast::Bits128],
    ) {
        self.core.write_register_words(plan, words);
        for &unit in &plan.dependents {
            self.core.unit_clean[unit] = 0;
        }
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

    /// The `Kernel` trait put a coordinate. This kernel keeps no
    /// pull-side guard, so there is nothing to note.
    #[inline]
    fn note_put(&mut self) {}

    /// The slot surface put the coordinate at `slot`. This kernel keeps
    /// no changed-input mask, so there is nothing to note.
    #[inline]
    fn note_slot_put(&mut self, _slot: usize) {}

    /// Evaluate the kernel with the given coordinate values, a put of
    /// each coordinate they reach: a new round, which every pure unit
    /// runs in.
    ///
    /// Predicate violations (`assert_positive`, `assert_in_range`,
    /// `assert_one_of`) from JIT-lowered code surface as normal
    /// Rust panics carrying the violation message. The
    /// longjmp wrapper in `super::codegen::invoke_with_catch`
    /// handles the transition back to Rust land when the code
    /// calls a helper; code that calls none cannot fail and
    /// runs bare.
    #[inline]
    pub fn eval_coords(&mut self, coords: &[u64]) {
        self.put_slot_coords(coords);
        self.refresh_cells();
        self.core.dirty_all_units();
        // The round is begun: what was written is applied.
        self.core.drive.stale = false;
        self.core.run_units(None);
    }

    /// Take what cells other holders published. Every caller begins a
    /// round that dirties every pure unit, so a changed slot dirties
    /// only the side channels that read it. Only the check is inlined:
    /// a refresh is rare, and its work is kept out of line, as the
    /// push-pull kernel keeps it.
    #[inline]
    fn refresh_cells(&mut self) {
        if self.core.externs.cells_dirty() {
            self.dirty_refreshed();
        }
    }

    /// The side channels that read a slot a refresh changed are not
    /// current.
    #[cold]
    #[inline(never)]
    fn dirty_refreshed(&mut self) {
        let changed = self.core.take_refreshed();
        for &slot in &changed {
            self.core.dirty_side_dependents(slot);
        }
        self.core.externs.return_changed(changed);
    }

    /// Evaluate and return the value at the given buffer slot index.
    #[inline]
    pub(crate) fn eval_for_slot(&mut self, coords: &[u64], slot: usize) -> u64 {
        self.eval_coords(coords);
        self.core.buffer[slot]
    }

    /// A write begins a round: every pure unit is dirty again, and so
    /// are the side channels that read the slot.
    fn mark_input_changed(&mut self, slot: usize) {
        self.core.dirty_all_units();
        self.core.dirty_side_dependents(slot);
    }

    /// This kernel as rounds over its slots, when its program was built
    /// to run as rounds ([`JitCore::rounds_entry`]) and no step is a
    /// side channel, whose run a round would have to track per written
    /// slot.
    fn as_slot_rounds(&mut self) -> Option<&mut dyn crate::kernel::SlotRounds> {
        (self.core.rounds_entry.is_some() && self.core.side_units.is_empty())
            .then_some(self as &mut dyn crate::kernel::SlotRounds)
    }

    /// Run `rounds`, the rounds of one fold, in the program's rounds
    /// function: under one catch when the code calls a helper, bare
    /// otherwise. A step's failure is reported by running the failing
    /// round again through the dispatched function, whose failure path
    /// names the node as every run's does (engines.md §3.4).
    fn run_all_rounds(
        &mut self,
        rounds: impl FnOnce(&mut JitCore, super::codegen::NativeFn) -> Option<u64>,
    ) -> crate::kernel::RoundsEnd {
        let Some(entry) = self.core.rounds_entry else {
            unreachable!("a kernel without a rounds function runs no rounds")
        };
        if self.core.externs.any_unset_read() {
            self.core.refuse_unset_read(None);
        }
        self.refresh_cells();
        self.core.drive.stale = false;
        let left = match self.core.run {
            NativeRun::Bare | NativeRun::BareLeaves => rounds(&mut self.core, entry),
            NativeRun::Caught | NativeRun::CaughtLeaves => {
                self.core.buffer[self.core.tracker] = u64::MAX;
                let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
                let core = &mut self.core;
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    super::codegen::invoke_with_catch(|| rounds(core, entry))
                }));
                drop(capture);
                match outcome {
                    Ok(left) => left,
                    Err(payload) => {
                        // The failing round's inputs are in the buffer.
                        self.core.dirty_all_units();
                        self.core.run_units(None);
                        std::panic::resume_unwind(payload)
                    }
                }
            }
        };
        // The rounds function marks no unit of the program current.
        self.core.dirty_all_units();
        match left {
            None => crate::kernel::RoundsEnd::Done,
            Some(round) => crate::kernel::RoundsEnd::Left(round),
        }
    }

    jit_accessors!();
}

impl crate::kernel::SlotRounds for JitKernelRaw {
    fn round_input(&self, index: usize) -> Option<(usize, crate::ast::PortType)> {
        self.core.externs.round_slot(index)
    }

    fn round_output(&self, index: usize) -> Option<(usize, crate::ast::PortType)> {
        let name = self.core.externs.output_names().get(index)?;
        let ty = self.core.output_types.get(name).copied()?;
        (crate::ast::SlotShape::slot_width(&ty) == 1 || ty == crate::ast::PortType::Str)
            .then(|| (self.core.output_map[name], ty))
    }

    /// New rounds, as [`Self::eval_coords`] begins one, over the slots
    /// written: every step a run runs, in the program's rounds
    /// function ([`Self::run_all_rounds`]).
    fn rounds(
        &mut self,
        writes: &mut [(usize, u64)],
        reads: &[usize],
        out: &mut [u64],
        feed: &mut crate::kernel::RoundFeed<'_>,
    ) -> crate::kernel::RoundsEnd {
        self.run_all_rounds(|core, entry| {
            // SAFETY: the entry is this program's rounds function.
            unsafe { core.run_rounds(entry, writes, reads, out, feed) }
        })
    }

    /// The rounds of one range, as [`Self::rounds`] runs rounds: in
    /// the program's range loop when there is more than one and its
    /// slots are the ones `range` and `carry` name ([`RangeEntry`]),
    /// one call into native code for all of them, and through the
    /// rounds function otherwise, which enters a single round for less.
    fn range_rounds(
        &mut self,
        range: &crate::kernel::RangeRounds,
        carry: &[(usize, usize, usize)],
        reads: &[usize],
        out: &mut [u64],
    ) -> crate::kernel::RoundsEnd {
        let looped = self
            .core
            .range_entry
            .as_ref()
            .filter(|e| range.count > 1 && e.serves(range, carry))
            .map(|e| e.looped);
        self.run_all_rounds(|core, entry| match looped {
            // SAFETY: the loop is this program's range loop.
            Some(looped) => unsafe { core.run_range_loop(looped, range, carry, reads, out) },
            // SAFETY: the entry is this program's rounds function.
            None => unsafe { core.run_range_rounds(entry, range, carry, reads, out) },
        })
    }
}

/// A raw program's range loop (`codegen::RangeLoop`): the function,
/// and the slots it was compiled over, the element's and, per carried
/// accumulator member, its output slot and its input slot.
#[derive(Clone)]
pub(crate) struct RangeEntry {
    pub(crate) looped: super::codegen::NativeRangeFn,
    pub(crate) element: Option<usize>,
    pub(crate) carry: Box<[(usize, usize)]>,
}

impl RangeEntry {
    /// Whether the loop runs the rounds of `range` with `carry`: the
    /// slots they write and copy are the ones it was compiled over.
    fn serves(&self, range: &crate::kernel::RangeRounds, carry: &[(usize, usize, usize)]) -> bool {
        range.element == self.element
            && carry.len() == self.carry.len()
            && carry
                .iter()
                .zip(self.carry.iter())
                .all(|(&(_, from, to), &(f, t))| from == f && to == t)
    }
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
    /// The coordinates the slot surface put since the last evaluation
    /// of every unit: what the cone guard of `eval_for_slot` tests a
    /// slot's provenance against. A guarded read runs one cone, so it
    /// leaves the mask as it is.
    pub(super) changed_mask: ProvMask,
    /// Something the mask does not hold changed since the last
    /// evaluation of every unit: an extern, a coordinate the `Kernel`
    /// trait put, a volatile unit, or nothing evaluated yet. The next
    /// guarded evaluation runs whatever the mask says.
    pub(super) force_run: bool,
}

impl JitKernelPushPull {
    crate::compile::no_late_links!();
    /// Put coordinate `i`: the register takes `c` and its dependents
    /// are not current, whatever value it held.
    #[inline]
    fn put_coord(&mut self, i: usize, c: u64) {
        self.core.buffer[i] = c;
        self.dirty_dependents(i);
    }

    /// The `Kernel` trait put a coordinate: the next guarded evaluation
    /// runs. The trait's reads do not consult the guard, so its puts
    /// keep no mask.
    #[inline]
    fn note_put(&mut self) {
        self.force_run = true;
    }

    /// The slot surface put the coordinate at `slot`: it joins the
    /// changed-input mask.
    #[inline]
    fn note_slot_put(&mut self, slot: usize) {
        self.changed_mask.set(slot);
    }

    /// The plan for putting `coordinates` together: the fusion units
    /// that read any of them, each once.
    fn put_plan(&self, coordinates: &[crate::kernel::CoordinateRef]) -> crate::kernel::PutPlan {
        let slots: Vec<usize> = coordinates.iter().map(|c| c.slot()).collect();
        crate::kernel::PutPlan::over(&slots, |slot| {
            self.input_dependents.get(slot).map_or(&[], Vec::as_slice)
        })
    }

    /// The plan for putting the register coordinates `registers`
    /// together: the fusion units that read any of them, each once.
    fn put_register_plan(
        &self,
        registers: &[crate::kernel::RegisterCoordinateRef],
    ) -> crate::kernel::RegisterPutPlan {
        crate::kernel::RegisterPutPlan::over_slot_pairs(registers, |slot| {
            self.input_dependents.get(slot).map_or(&[], Vec::as_slice)
        })
    }

    /// Put a plan's register coordinates: both limbs of each word,
    /// then the plan's units marked not current, once, and the put
    /// noted for the guard.
    #[inline]
    fn put_registers_planned(
        &mut self,
        plan: &crate::kernel::RegisterPutPlan,
        words: &[crate::ast::Bits128],
    ) {
        self.core.write_register_words(plan, words);
        for &unit in &plan.dependents {
            self.core.unit_clean[unit] = 0;
        }
        self.note_put();
    }

    /// Put a plan's coordinates: the registers, then the plan's units
    /// marked not current, once, and the put noted for the guard.
    #[inline]
    fn put_planned(&mut self, plan: &crate::kernel::PutPlan, values: &[u64]) {
        for (&slot, &value) in plan.slots.iter().zip(values) {
            self.core.buffer[slot] = value;
            self.core.drive.put_one(slot, value);
        }
        for &unit in &plan.dependents {
            self.core.unit_clean[unit] = 0;
        }
        self.note_put();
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
        self.begin_read();
        self.core.run_units(Some(slot));
        self.core.slot_value(slot, ty)
    }

    /// Begin a read: the pending coordinates dirty their dependents,
    /// a cell another holder published to dirties its readers, and the
    /// volatile units are dirty again (R1.v).
    #[inline(always)]
    fn begin_read(&mut self) {
        if self.core.drive.stale {
            // The coordinates the host put together are written once
            // per put; a write of something else writes none of them.
            if self.core.drive.put {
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
    }

    /// Evaluate the kernel with the given coordinate values, a put of
    /// each coordinate they reach, running every unit that is not
    /// current.
    #[inline]
    pub fn eval_coords(&mut self, coords: &[u64]) {
        self.put_slot_coords(coords);
        self.after_write();
        self.refresh_cells();
        self.core.run_units(None);
        // Every unit ran, and what was written is applied.
        self.changed_mask.clear();
        self.force_run = false;
        self.core.drive.stale = false;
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
    /// applying both push and pull optimizations. The guard returns the
    /// slot as it stands when no input in its provenance changed since
    /// every unit last ran; otherwise the slot's cone runs its units
    /// that are not current. That run is one cone, so what it noted
    /// stays noted for the next guarded read of another slot.
    #[inline]
    pub(crate) fn eval_for_slot(&mut self, coords: &[u64], slot: usize) -> u64 {
        self.put_slot_coords(coords);
        self.after_write();
        self.refresh_cells();
        if !self.force_run
            && slot < self.slot_provenance.len()
            && !self.slot_provenance[slot].intersects(&self.changed_mask)
        {
            return self.core.buffer[slot];
        }
        self.core.run_units(Some(slot));
        self.core.buffer[slot]
    }

    jit_accessors!();
}

// ── The engine-independent surface (engines.md §3.5) ──────

crate::compile::impl_kernel_trait!(JitKernelRaw, slot_rounds);
crate::compile::impl_kernel_trait!(JitKernelPushPull);
crate::compile::impl_slot_kernel!(JitKernelRaw);
crate::compile::impl_slot_kernel!(JitKernelPushPull);

#[cfg(all(test, feature = "bench-tiers"))]
mod line_tests {
    use crate::dsl::compile::{CompileOptions, compile_to_assembler};
    use crate::kernel::lines::LINE;

    /// A pure native kernel's scratch entries, which its kits rewrite per
    /// cycle, start a cache line of their own in every kernel, so no
    /// kernel another thread runs shares a line this one writes
    /// (`kernel::lines`).
    #[test]
    fn a_pure_native_kernel_keeps_its_scratch_entries_in_lines_of_its_own() {
        let src = "input cycle: u64\nh := hash(cycle)\ns := \"{h}-x\"\nt := \"{s}{h}\"\n";
        for _ in 0..3 {
            let kernel = compile_to_assembler(src, &CompileOptions::default())
                .expect("assembles")
                .compile_pure_native_raw()
                .expect("builds");
            let scratch = &kernel.core.scratch;
            assert!(!scratch.is_empty(), "the strings have scratch entries");
            assert!((scratch.as_ptr() as usize).is_multiple_of(LINE));
        }
    }
}

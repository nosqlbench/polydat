// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Kernel compilation: assembled DAG → fast executable kernel.
//!
//! Everything in this module is on the path between
//! [`assembly::PolydatAssembler`] and an executable kernel. The
//! pipeline:
//!
//! ```text
//! PolydatAssembler ──resolve──▶ ResolvedDag ──compile(Engine)──┐
//!   (fusion, adapters,                                              │
//!    round-trip lint,          ┌────────────────────────────────────┤
//!    topo sort)                ▼                  ▼                 ▼
//!                  Interpreter(JitMode)  Closures(Provenance)  Native(Provenance)
//!                  cone::extract_jit_cones  closures::           hybrid::
//!                  → PolydatKernel          CompiledKernel*      HybridKernel*
//! ```
//!
//! The host names the engine ([`select::Engine`]); under
//! `Provenance::Auto` the selector picks the provenance mode from the
//! graph's shape. `Engine::PureNative` builds the pure native kernels
//! (`jit::JitKernel*`): Cranelift code for the whole program, with no
//! closure fallback (engines.md §1).
//!
//! - [`assembly`]: the public construction surface
//!   ([`assembly::PolydatAssembler`] + [`assembly::WireRef`]) and
//!   the per-engine compile paths.
//! - [`fusion`]: graph-level subgraph fusion pass; runs during
//!   assembly after wiring resolution.
//! - [`roundtrip_lint`]: the structural type-round-trip lint run at
//!   resolution.
//! - [`cone`]: cone-level JIT inside the interpreter kernel
//!   (engines.md §2), under a [`cone::JitMode`].
//! - [`lattice`]: the engine-mix report of a compiled program.
//! - [`select`]: the engine and provenance enums, and the heuristic
//!   that picks a provenance mode under `Provenance::Auto`.
//! - [`closures`]: the closure tier, one generated op per node over
//!   a flat u64 slot buffer, by-reference outputs as `Ref2` pairs.
//! - [`hybrid`]: the native engine (native segments + closure steps
//!   sharing a flat u64 buffer).
//! - [`marshal`]: the boundary marshalling between slots and `Value`s.
//! - `externs`: extern inputs and `shared` cells on the compiled
//!   engines.
//! - [`simd_plan`], `simd_tier1`: scalar-flow SIMD promotion.
//! - `jit`: Cranelift lowering and the pure native kernels
//!   (feature-gated on `jit`).

pub mod assembly;
pub mod closures;
pub mod cone;
#[cfg(all(test, feature = "jit"))]
mod cone_tests;
#[cfg(test)]
mod constant_read_tests;
pub(crate) mod externs;
pub(crate) mod fold;
pub mod fusion;
#[cfg(feature = "jit")]
pub(crate) mod fusion_units;
pub mod hybrid;
#[cfg(feature = "jit")]
pub mod jit;
pub mod lattice;
/// The boundary marshalling a compiled node kit reads its arguments
/// and writes its outputs through (compiled_handles.md §4): a node
/// crate's kits use it as the core's own do.
pub mod marshal;
pub(crate) mod none_path;
pub mod roundtrip_lint;
pub mod select;
pub mod simd_plan;
#[cfg(feature = "jit")]
pub mod simd_tier1;

/// Axiom S2 typed accessors, shared by the P2 and hybrid kernel
/// types (both expose `self.core.ref_entry(slot)`). Each returns
/// a borrow whose lifetime ties to `&self`, so the borrow checker
/// statically prevents holding a slice across the next
/// `eval(&mut self)` — stale Ref reads are compile errors.
macro_rules! ref_readers {
    () => {
        /// Borrow a `vec_f32` output's current contents.
        pub(crate) fn read_vec_f32(&self, slot: usize) -> &[f32] {
            match self.core.ref_entry(slot) {
                crate::ast::ScratchBuf::F32(v) => v,
                other => panic!("slot {slot} is not f32-lane scratch: {other:?}"),
            }
        }
        /// Borrow a `vec_f64` output's current contents.
        pub(crate) fn read_vec_f64(&self, slot: usize) -> &[f64] {
            match self.core.ref_entry(slot) {
                crate::ast::ScratchBuf::F64(v) => v,
                other => panic!("slot {slot} is not f64-lane scratch: {other:?}"),
            }
        }
        /// Borrow a `vec_f16` output's current contents.
        pub(crate) fn read_vec_f16(&self, slot: usize) -> &[half::f16] {
            match self.core.ref_entry(slot) {
                crate::ast::ScratchBuf::F16(v) => v,
                other => panic!("slot {slot} is not f16-lane scratch: {other:?}"),
            }
        }
        /// Borrow a `vec_i8` output's current contents.
        pub(crate) fn read_vec_i8(&self, slot: usize) -> &[i8] {
            match self.core.ref_entry(slot) {
                crate::ast::ScratchBuf::I8(v) => v,
                other => panic!("slot {slot} is not i8-lane scratch: {other:?}"),
            }
        }
        /// Borrow a `vec_i16` output's current contents.
        pub(crate) fn read_vec_i16(&self, slot: usize) -> &[i16] {
            match self.core.ref_entry(slot) {
                crate::ast::ScratchBuf::I16(v) => v,
                other => panic!("slot {slot} is not i16-lane scratch: {other:?}"),
            }
        }
        /// Borrow a `vec_i32` output's current contents.
        pub(crate) fn read_vec_i32(&self, slot: usize) -> &[i32] {
            match self.core.ref_entry(slot) {
                crate::ast::ScratchBuf::I32(v) => v,
                other => panic!("slot {slot} is not i32-lane scratch: {other:?}"),
            }
        }
        /// Borrow a `vec_u64` output's current contents.
        pub(crate) fn read_vec_u64(&self, slot: usize) -> &[u64] {
            match self.core.ref_entry(slot) {
                crate::ast::ScratchBuf::U64(v) => v,
                other => panic!("slot {slot} is not u64-lane scratch: {other:?}"),
            }
        }
        /// Borrow a `vec_bool` output's current contents.
        pub(crate) fn read_vec_bool(&self, slot: usize) -> &[bool] {
            match self.core.ref_entry(slot) {
                crate::ast::ScratchBuf::Bool(v) => v,
                other => panic!("slot {slot} is not bool-lane scratch: {other:?}"),
            }
        }
        /// Borrow a `vec_i64` output's current contents.
        pub(crate) fn read_vec_i64(&self, slot: usize) -> &[i64] {
            match self.core.ref_entry(slot) {
                crate::ast::ScratchBuf::I64(v) => v,
                other => panic!("slot {slot} is not i64-lane scratch: {other:?}"),
            }
        }
        /// Borrow a `vec_str` output's current contents.
        pub(crate) fn read_vec_str(&self, slot: usize) -> &[std::sync::Arc<str>] {
            match self.core.ref_entry(slot) {
                crate::ast::ScratchBuf::VecStr(v) => v,
                other => panic!("slot {slot} is not string-list scratch: {other:?}"),
            }
        }
    };
}
pub(crate) use ref_readers;

/// The accessors every compiled kernel type carries, whichever tier it
/// belongs to: reading an output by name or by slot, the externs and
/// the cursors it declares, applying the coordinates a `Kernel` caller
/// left pending before a pull or an eval, and the slot surface's
/// coordinate write. Every one of them delegates to `self.core` and to
/// three hooks of the type, so none decides anything about evaluation
/// — which is why seven types can share one copy.
///
/// Every mode puts a coordinate alike (`put_coord`): its register is
/// written and what reads it is marked through the mode's own list. The
/// hooks are what a provenance mode varies:
///
/// - `note_put()` records that the `Kernel` trait put a coordinate: a
///   kernel with the pull-side guard (engines.md §4.2) runs its next
///   guarded evaluation whatever its changed-input mask says, and the
///   others have nothing to record. The trait's own reads do not
///   consult the guard, so its per-cycle puts keep no mask.
/// - `note_slot_put(slot)` records a coordinate the slot surface put,
///   in the changed-input mask of a kernel that keeps one.
macro_rules! kernel_accessors {
    () => {
        /// How many inputs are coordinates. (The core's `coord_count`
        /// field counts the buffer slots all inputs occupy.)
        pub fn coord_count(&self) -> usize {
            self.core.externs.coordinate_count()
        }

        /// The slot of a named output.
        pub(crate) fn resolve_output(&self, name: &str) -> Option<usize> {
            self.core.output_map.get(name).copied()
        }

        /// Read an output by pre-resolved slot index. Panics on
        /// Ref2-colored slots (axiom S2) — use `read_vec_*`.
        #[inline]
        pub(crate) fn get_slot(&self, slot: usize) -> u64 {
            self.core.guard_ref_slot(slot);
            self.core.buffer[slot]
        }

        /// Read a named output variate after `eval()`. Panics on
        /// Ref2-colored outputs (axiom S2) — use `read_vec_*`.
        #[inline]
        pub fn output_word(&self, name: &str) -> u64 {
            let Some(&slot) = self.core.output_map.get(name) else {
                crate::kernel::unknown_output(name, self.core.externs.listed_outputs().to_vec())
            };
            self.core.guard_ref_slot(slot);
            self.core.buffer[slot]
        }

        /// The named output as a typed `Value`, decoded by its port
        /// type: a `Ref2` output is copied out through its pair
        /// (compiled_handles.md §4), so the caller never holds a
        /// pointer; a slot that holds `None` reads as `None`.
        pub fn output_value(&self, name: &str) -> crate::ast::Value {
            self.core.value_of(name)
        }

        /// A named output, its cone run if a write is pending.
        pub fn pull_output(&mut self, name: &str) -> crate::ast::Value {
            self.core.pull_named(name)
        }

        /// The named output through the `Kernel` trait: the pending
        /// coordinates are applied, a round begins if a write is pending, and
        /// only the output's cone runs.
        fn pull_value(&mut self, name: &str) -> crate::ast::Value {
            if self.core.drive.stale && self.core.drive.put {
                return self.put_then_pull(name);
            }
            self.pull_output(name)
        }

        /// The pull of `name` that first applies the coordinates the
        /// host put, out of line as [`Self::put_then_pull_at`] is.
        #[inline(never)]
        fn put_then_pull(&mut self, name: &str) -> crate::ast::Value {
            self.put_pending();
            self.pull_output(name)
        }

        /// [`Self::pull_value`] by output index. The pull that applies a
        /// put is a function of its own, entered from here as a tail
        /// call: the put runs once a cycle, and inlined into every pull
        /// it grew each pull of a program that reads many outputs.
        #[inline]
        fn pull_value_at(&mut self, index: usize) -> crate::ast::Value {
            if self.core.drive.stale && self.core.drive.put {
                return self.put_then_pull_at(index);
            }
            self.core.pull_at(index)
        }

        /// The pull of the output at `index` that first applies the
        /// coordinates the host put.
        #[inline(never)]
        fn put_then_pull_at(&mut self, index: usize) -> crate::ast::Value {
            self.put_pending();
            self.core.pull_at(index)
        }

        /// The plan for reading `outputs` together: the union of their
        /// cones as one step order.
        fn read_plan(&self, outputs: &[crate::kernel::OutputRef]) -> crate::kernel::ReadPlan {
            self.core.read_plan(outputs)
        }

        /// A plan's outputs through the `Kernel` trait, as one read:
        /// the pending coordinates are applied, and the union of the
        /// outputs' cones runs once.
        #[inline]
        fn read_set(&mut self, plan: &crate::kernel::ReadPlan, into: &mut Vec<crate::ast::Value>) {
            self.apply_pending_coords();
            self.core.read_planned(plan, into);
        }

        /// The coordinates the host put, applied once per put: each
        /// one written is a change, with no comparison of values. A
        /// write of something else (an extern, a cursor) leaves the
        /// coordinates as they are and writes none of them. The round
        /// itself begins in the core, which clears the pending flag.
        #[inline]
        fn apply_pending_coords(&mut self) {
            if self.core.drive.stale && self.core.drive.put {
                self.put_pending();
            }
        }

        /// Put coordinate `i`: the register takes `c` and its
        /// dependents are not current, whatever value it held.
        #[inline]
        fn put_coord(&mut self, i: usize, c: u64) {
            self.core.buffer[i] = c;
            self.core.dirty_input(i);
        }

        /// Write the coordinates the host put together, each read from
        /// the pending record by index: the record is not moved out and
        /// back, which would leave a vector to drop on the pull path.
        /// (Borrowing the record apart from the buffer and the flags, to
        /// read it unchecked, measured two to four instructions a cycle
        /// more, not fewer.)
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
        /// coordinate `coords` reaches, made now. The coordinates the
        /// `Kernel` trait put and no read has applied are applied first,
        /// since this write begins a read; each coordinate written here
        /// then takes its value in the record of the coordinates last
        /// put together, so the trait neither applies nor reports the
        /// value it replaced (engines.md §3.5).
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

        /// The plan for putting `coordinates` together: the steps that
        /// read any of them, each once.
        fn put_plan(&self, coordinates: &[crate::kernel::CoordinateRef]) -> crate::kernel::PutPlan {
            let slots: Vec<usize> = coordinates.iter().map(|c| c.slot()).collect();
            crate::kernel::PutPlan::over(&slots, |slot| {
                self.core.dirty.get(slot).map_or(&[], Vec::as_slice)
            })
        }

        /// The plan for putting the register coordinates `registers`
        /// together: the steps that read any of them, each once.
        fn put_register_plan(
            &self,
            registers: &[crate::kernel::RegisterCoordinateRef],
        ) -> crate::kernel::RegisterPutPlan {
            crate::kernel::RegisterPutPlan::over_slot_pairs(registers, |slot| {
                self.core.dirty.get(slot).map_or(&[], Vec::as_slice)
            })
        }

        /// Put a plan's register coordinates: both limbs of each word,
        /// then the plan's steps marked not current, once, and the put
        /// noted where the kernel keeps the pull-side guard.
        #[inline]
        fn put_registers_planned(
            &mut self,
            plan: &crate::kernel::RegisterPutPlan,
            words: &[crate::ast::Bits128],
        ) {
            for (&(slot, _), word) in plan.registers.iter().zip(words) {
                self.core.buffer[slot] = word.0[0];
                self.core.buffer[slot + 1] = word.0[1];
                self.core.drive.put_one(slot, word.0[0]);
                self.core.drive.put_one(slot + 1, word.0[1]);
            }
            for &step in &plan.dependents {
                self.core.clean[step] = false;
            }
            self.note_put();
        }

        /// Put a plan's coordinates: the registers, then the plan's
        /// steps marked not current, once, and the put noted where the
        /// kernel keeps the pull-side guard.
        #[inline]
        fn put_planned(&mut self, plan: &crate::kernel::PutPlan, values: &[u64]) {
            for (&slot, &value) in plan.slots.iter().zip(values) {
                self.core.buffer[slot] = value;
                self.core.drive.put_one(slot, value);
            }
            for &step in &plan.dependents {
                self.core.clean[step] = false;
            }
            self.note_put();
        }

        /// `eval` through the `Kernel` trait: the coordinates the host
        /// put, if it put any since they were last applied, then every
        /// step.
        fn eval_pending(&mut self) {
            if self.core.drive.put {
                self.put_pending();
            }
            self.eval_coords(&[]);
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

        crate::compile::ref_readers!();
    };
}
pub(crate) use kernel_accessors;

/// Note what step `i` of a kernel answered on the run it just made
/// under the mask (engines.md §3.3): `Some(true)` when its node
/// answered `None` for inputs that all have a value, `Some(false)` for
/// a value, and `None` when it did not answer for present inputs (a
/// `None` input) or cannot answer `None`.
///
/// `answered` holds per step whether its last answer was `None`, and
/// `count` how many hold `true`: while any does, a slot may hold a
/// `None` no extern put there, and the kernel's steps run under the
/// mask. When the last such answer becomes a value with no extern
/// unset, no slot holds `None`, and the mask is cleared of every bit
/// the steps not run since left there: a step downstream of the answer
/// depends on the input whose change made it a value, so it is not
/// current and runs again before it is read.
#[inline]
pub(crate) fn note_answer(
    answered: &mut [bool],
    count: &mut usize,
    none: &mut [bool],
    any_none: bool,
    i: usize,
    answer: Option<bool>,
) {
    let now = answer == Some(true);
    if answered[i] == now {
        return;
    }
    answered[i] = now;
    if now {
        *count += 1;
    } else {
        *count -= 1;
        if *count == 0 && !any_none {
            none.fill(false);
        }
    }
}

/// The None rule for fusion (engines.md §3.3): whether a node may join
/// the run of fused code being formed, as far as `None` is concerned.
/// The one predicate
/// both fusers apply — the interpreter's cone planner and the hybrid's
/// segment batcher — so that what one admits the other admits.
///
/// Native code cannot carry a `None`. A node that propagates one
/// (none_semantics.md Rule 1) may join any run: a `None` on a boundary
/// input makes every output of a run of such nodes `None`, which is
/// what each of them answers un-fused. A node that *consumes* one and
/// keeps going — `to_json` writes `null`, a tile's render writes
/// `null` for a hole, a `printf` with an `Option` argument writes its
/// own text — may join only when a `None` cannot arrive at it as the
/// program is built: every one of its inputs comes from inside, or
/// from a source that always has a value ([`never_none`]).
///
/// A host can still clear an extern upstream of such a run after the
/// build. The run then holds a member whose answer to the `None` is not
/// `None`, so it does not run its native code: it evaluates its members
/// one by one over typed values, which gives what the un-fused nodes
/// give (the interpreter's cone node in `cone`, a native segment's
/// `none_path::SegmentPath`).
///
/// A node that may *answer* `None` for inputs that all have a value
/// ([`may_answer_none`](crate::ast::PolydatNode::may_answer_none):
/// `vec_at` past the end) joins a run when its kit says when it does
/// ([`SlotOp::MayAnswerNone`](crate::ast::SlotOp::MayAnswerNone)):
/// the run's native code leaves at it on a `None`, and the members
/// after it are evaluated one by one over typed values. A member that
/// takes a `None` itself may then follow it in the run, since the
/// `None` reaches that member through the typed evaluation. Both fusers
/// check that before this predicate, and keep a node whose kit cannot
/// say so out of every run (`NotNative::AnswersNone`). A run that reads
/// such a node across its boundary evaluates its members one by one
/// for its `None`, which need not reach every member.
///
/// `eligible` is indexed by node and filled in topological order, so a
/// node's producers are decided before it is. The first `coordinates`
/// inputs are the coordinates.
#[cfg(feature = "jit")]
///
/// A node whose state constants are fixed at initialization reads its
/// state's slots on wires of its own after its node's (`late_template`):
/// initialization writes each with a number, so none is ever `None`, and
/// only the node's own wires are judged.
pub(crate) fn none_rule_admits(
    node: &dyn crate::ast::PolydatNode,
    wiring: &[crate::kernel::WireSource],
    eligible: &[bool],
    nodes: &[Box<dyn crate::ast::PolydatNode>],
    coordinates: usize,
) -> bool {
    let own = node
        .late_template()
        .map_or(wiring.len(), |(_, base)| base.saturating_sub(1));
    !node.accepts_none_inputs()
        || wiring.iter().take(own).all(|src| {
            matches!(src, crate::kernel::WireSource::NodeOutput(j, _) if eligible[*j])
                || never_none(src, nodes, coordinates)
        })
}

/// Whether the wire `src` always carries a value: a coordinate, which
/// is a number from the moment a kernel exists and is only ever set to
/// one, or a literal constant, a `const_*` node with no input. An
/// extern is not such a source, since it may be unset or cleared, and
/// neither is a computed node, which answers `None` for a `None` input.
#[cfg(feature = "jit")]
pub(crate) fn never_none(
    src: &crate::kernel::WireSource,
    nodes: &[Box<dyn crate::ast::PolydatNode>],
    coordinates: usize,
) -> bool {
    match src {
        crate::kernel::WireSource::Input(i) => *i < coordinates,
        crate::kernel::WireSource::NodeOutput(j, _) => is_literal_constant(nodes[*j].as_ref()),
    }
}

/// Whether `node` is a literal constant: a `const_*` node with no
/// input, whose one value is the literal it was built with.
#[cfg(feature = "jit")]
pub(crate) fn is_literal_constant(node: &dyn crate::ast::PolydatNode) -> bool {
    let meta = node.meta();
    meta.name.starts_with("const_") && meta.wire_inputs().is_empty()
}

/// Whether `node` is a side channel: it declares
/// [`Purity::SideChannel`](crate::ast::Purity::SideChannel), so a run
/// of it is observed outside the kernel.
///
/// # When a side channel runs
///
/// Every engine, in every provenance mode, runs a side channel by the
/// one evaluation rule (engines.md §3.1, runtime_model.md R1) and by
/// nothing else, because a run more or a run fewer is seen:
///
/// - A side channel no input reaches is compile-constant. It runs once,
///   when its source is first built, as every compile-constant step
///   does, and no kernel of the program runs it again: not a pull, an
///   `eval`, a write, `invalidate_all`, a kernel created from the
///   program, or a fork. A source built for more than one engine (a
///   `for` body, a scope module, a tile's projection body) is folded by
///   the first program built from it, and a later program takes the
///   step's value from the source's
///   [`FoldRecord`](crate::kernel::FoldRecord) and does not run it
///   ([`fold`]).
/// - Any other side channel is not current in a new kernel, and stops
///   being current when an input in its provenance changes or the host
///   calls `invalidate_all`. It runs once at the first read, a `pull`
///   or an `eval`, whose cone contains it while it is not current, and
///   is current from then on.
/// - A volatile side channel, one under a `volatile` binding or
///   downstream of a nondeterministic node, is never current across
///   reads, so it runs once in every read whose cone contains it.
///
/// A provenance mode may rerun a current *pure* step, since nothing
/// sees that. It may not rerun a current side channel, so each
/// compiled engine keeps a side channel's currency in every mode: the
/// closure tier and the hybrid consult a side channel's clean flag
/// even where they consult no pure step's (`run_order`, `run_fresh`),
/// and pure native keeps a side channel in a fusion unit of its own
/// whose flag only a write to an input it depends on, or
/// `invalidate_all`, clears (`jit::kernels`). The interpreter keeps a
/// clean flag per node in its one mode.
pub(crate) fn is_side_channel(node: &dyn crate::ast::PolydatNode) -> bool {
    matches!(node.purity(), crate::ast::Purity::SideChannel { .. })
}

/// The highest tier a node can reach, given the types of the wires
/// feeding it: the one answer to a question four places were asking
/// separately.
///
/// The order is the one every builder walks. Native first, since a node
/// with a lowering joins a segment; then the compiled forms, in the
/// order `assembly::node_step_op` tries them — a copy step, the scalar
/// `compiled_u64`, the node's own slot kit; then the interpreter.
///
/// The wire types are not optional. `compiled_slot` is offered per call
/// site with the types the kernel fixed, so a caller without them can
/// only ask the first two questions, and the three callers that
/// reported a tier rather than selecting one did exactly that — they
/// asked `compiled_u64().is_some()` and called a node with a slot kit
/// `Phase1`, which is what the binary printed for `printf`.
pub fn node_tier(
    node: &dyn crate::ast::PolydatNode,
    wire_types: &[crate::ast::PortType],
) -> crate::ast::CompileLevel {
    #[cfg(feature = "jit")]
    if !matches!(
        crate::compile::jit::classify_node_typed(node, wire_types),
        crate::compile::jit::JitOp::Fallback
    ) {
        return crate::ast::CompileLevel::Phase3;
    }
    let meta = node.meta();
    let is_copy =
        (meta.name == "identity" || meta.name.starts_with("__port_")) && meta.outs.len() == 1;
    let has_kit = node
        .compiled_slot(
            wire_types,
            crate::compile::select::Engine::Closures(crate::compile::select::Provenance::Auto),
        )
        .is_some();
    if is_copy || node.compiled_u64().is_some() || has_kit {
        crate::ast::CompileLevel::Phase2
    } else {
        crate::ast::CompileLevel::Phase1
    }
}

/// The provenance of every buffer slot: which input slots reach it,
/// as an exact multi-word mask, for the pull-side cone guard of every
/// compiled kernel. `input_dependents` is indexed by input slot (a
/// multi-slot input repeats its list per slot) and lists the steps
/// downstream of that slot; `step_output_slots` gives each step's
/// output slots, which all take the step's mask. A coordinate slot's
/// provenance is itself.
pub(crate) fn slot_provenance(
    coord_count: usize,
    total_slots: usize,
    step_output_slots: &[&[usize]],
    input_dependents: &[Vec<usize>],
) -> Vec<crate::kernel::ProvMask> {
    use crate::kernel::ProvMask;
    let step_count = step_output_slots.len();
    let mut step_prov: Vec<ProvMask> = (0..step_count).map(|_| ProvMask::empty()).collect();
    for (input_slot, deps) in input_dependents.iter().enumerate() {
        for &step in deps {
            if step < step_count {
                step_prov[step].set(input_slot);
            }
        }
    }
    let mut slots: Vec<ProvMask> = (0..total_slots).map(|_| ProvMask::empty()).collect();
    for (i, slot) in slots.iter_mut().enumerate().take(coord_count) {
        slot.set(i);
    }
    for (step, outs) in step_output_slots.iter().enumerate() {
        for &slot in outs.iter() {
            if slot < slots.len() {
                slots[slot] = step_prov[step].clone();
            }
        }
    }
    slots
}

/// The coordinates a host set last on a compiled kernel and whether
/// they have been evaluated: what the [`Kernel`](crate::kernel::Kernel)
/// trait's `put_coordinates` and `pull` keep between calls.
#[derive(Clone, Default)]
pub(crate) struct Drive {
    /// The coordinates last put together, in their flat form: a word
    /// per buffer slot, so a register coordinate is two. A later put of
    /// one coordinate, through the trait or the slot surface, writes its
    /// value here too, so the record is the registers' values once the
    /// put is applied, and what `input_value_at` reports.
    pub(crate) coords: Vec<u64>,
    pub(crate) stale: bool,
    /// The host put the coordinates and the kernel has not applied
    /// them yet. A put is a change of each register it writes,
    /// whatever the value, so the coordinates are applied once per
    /// put and never again: applying them a second time would be a
    /// put the host did not make.
    pub(crate) put: bool,
}

impl Drive {
    /// The host put the leading coordinates: they are pending until the
    /// next read applies them. `slots` is how many the kernel has; a
    /// longer list is refused before anything is written
    /// ([`Kernel::put_coordinates`](crate::kernel::Kernel::put_coordinates)). The
    /// test is made only when the list's length is not the last one's,
    /// which a list that passed it once is not.
    #[inline]
    pub(crate) fn put_all(&mut self, coords: &[u64], slots: usize) {
        if self.coords.len() == coords.len() {
            // The per-cycle case, a list as long as the last: written
            // one by one, since a slice copy of a runtime length is a
            // call to memcpy, which costs more than the few stores it
            // replaces.
            for (pending, &c) in self.coords.iter_mut().zip(coords) {
                *pending = c;
            }
        } else {
            self.put_resized(coords, slots);
        }
        self.stale = true;
        self.put = true;
    }

    /// [`Self::put_all`] of a list of another length than the last:
    /// refused when longer than the coordinates. A shorter list while
    /// the last put is pending writes its leading values over the
    /// pending ones and keeps the rest, which that put still owes its
    /// registers, so the coordinates past it are left as the host put
    /// them, as on the interpreter. Once the last put is applied, the
    /// record is the list alone, so no coordinate the host did not put
    /// is written again.
    fn put_resized(&mut self, coords: &[u64], slots: usize) {
        if coords.len() > slots {
            crate::kernel::too_many_coordinates(coords.len(), slots);
        }
        if self.put && coords.len() < self.coords.len() {
            self.coords[..coords.len()].copy_from_slice(coords);
        } else {
            self.coords.clear();
            self.coords.extend_from_slice(coords);
        }
    }

    /// The host put the coordinate word at buffer slot `slot` alone,
    /// and the kernel has written its register: a write is pending
    /// evaluation, and the record of the coordinates last put
    /// together, which is their flat form, follows the register, so a
    /// pending put of them all carries this value.
    #[inline]
    pub(crate) fn put_one(&mut self, slot: usize, value: u64) {
        self.stale = true;
        if let Some(pending) = self.coords.get_mut(slot) {
            *pending = value;
        }
    }
}

/// The slot surface of a compiled kernel: the extended API, over and
/// above the [`Kernel`](crate::kernel::Kernel) trait every engine
/// answers.
///
/// Every compiled engine lays its program out over one flat `u64` slot
/// buffer (engines.md §6). That layout is an implementation detail, and
/// this trait is where it is admitted: a raw `u64` instead of a
/// `Value`, an evaluation that returns one word, a borrow into the
/// scratch a by-reference output writes. The interpreter does not
/// implement it and cannot — its buffers are typed `Value`s and it has
/// no slot to name — which is the point: the shape of this trait *is*
/// the thing the compiled tiers share and the interpreter does not.
///
/// **This is not the surface for running a program.** Driving a kernel
/// is `Kernel`, on every engine, and a host that never names an engine
/// never sees this trait. Reach for it when the implementation detail
/// is the subject: a differential test asserting on what was laid out,
/// a benchmark measuring a tier without the `Value` construction and
/// the name lookup a `pull` pays, a diagnostic reporting on a slot.
///
/// A slot is never in a host's hands. A slot number of one kernel names
/// another word of another kernel's buffer, so the methods that take
/// one are sealed, and a host reads slots through a [`SlotReader`]
/// bound to this kernel, which resolves the outputs named on it and
/// reads that kernel alone. The methods here take a name or the
/// coordinates, which are the program's own contract.
///
/// It is a subtrait rather than a wider `Kernel`, so it is opt-in at
/// the import: a caller who does not write `use SlotKernel` does not
/// have these methods on their kernel at all. And it is reachable
/// without naming a kernel type, through
/// [`PolydatAssembler::compile_slots`](crate::compile::assembly::PolydatAssembler::compile_slots),
/// which hands back a `Box<dyn SlotKernel>` that upcasts to
/// `Box<dyn Kernel>` wherever the ordinary surface will do.
pub trait SlotKernel: crate::kernel::Kernel {
    /// The raw `u64` a named output's slot holds, as it stands: no
    /// evaluation, no decoding. [`SlotReader::word_at`] is the same read
    /// by a bound position. Panics on a `Ref2` output (axiom S2), which
    /// has no scalar to read — use a [`SlotReader`]'s `vec_*_at`
    /// borrows.
    fn output_word(&self, name: &str) -> u64;

    /// A named output as it stands, decoded by its port type, a `Ref2`
    /// output copied out through its pair so the caller never holds a
    /// pointer: the output's counterpart of
    /// [`Kernel::input_value`](crate::kernel::Kernel::input_value).
    /// Nothing is evaluated; [`Kernel::pull`](crate::kernel::Kernel::pull)
    /// evaluates the output's cone first.
    fn output_value(&self, name: &str) -> crate::ast::Value;

    /// Set the coordinates and run every step, the whole program in
    /// one call. [`Kernel::eval`](crate::kernel::Kernel::eval) is the
    /// same evaluation over coordinates already written with
    /// `put_coordinates`; this is the form that takes them, which is what a
    /// loop over a coordinate range wants. `coords` is the flat form
    /// `put_coordinates` takes, written into the buffer's leading slots: a
    /// `u64` coordinate is one value and a register coordinate two,
    /// its low limb then its high.
    ///
    /// The write is a put of each coordinate `coords` reaches, made now
    /// (engines.md §3.5): the coordinates the `Kernel` trait put and no
    /// read applied are applied first, and the trait's record of the
    /// coordinates last put takes each value written, so a later pull
    /// neither applies the value replaced nor reports it.
    fn eval_coords(&mut self, coords: &[u64]);

    /// The buffer slot a named output writes. Sealed: what a
    /// [`SlotReader`] resolves its outputs with.
    fn resolve_output(&self, _: crate::kernel::Seal, name: &str) -> Option<usize>;

    /// The raw `u64` in `slot`. Sealed; panics on a `Ref2` slot.
    fn get_slot(&self, _: crate::kernel::Seal, slot: usize) -> u64;

    /// [`Self::eval_coords`], then the raw `u64` in `slot`, evaluating what
    /// `slot` needs. In a mode with the pull-side guard (engines.md
    /// §4.2) the slot is returned as it stands when no input in its
    /// provenance changed since every step last ran, a put through the
    /// trait and an extern write included. Sealed.
    fn eval_for_slot(&mut self, _: crate::kernel::Seal, coords: &[u64], slot: usize) -> u64;

    /// Borrow the `vec_f32` scratch of `slot`. Sealed.
    fn read_vec_f32(&self, _: crate::kernel::Seal, slot: usize) -> &[f32];
    /// Borrow the `vec_f64` scratch of `slot`. Sealed.
    fn read_vec_f64(&self, _: crate::kernel::Seal, slot: usize) -> &[f64];
    /// Borrow the `vec_f16` scratch of `slot`. Sealed.
    fn read_vec_f16(&self, _: crate::kernel::Seal, slot: usize) -> &[half::f16];
    /// Borrow the `vec_i8` scratch of `slot`. Sealed.
    fn read_vec_i8(&self, _: crate::kernel::Seal, slot: usize) -> &[i8];
    /// Borrow the `vec_i16` scratch of `slot`. Sealed.
    fn read_vec_i16(&self, _: crate::kernel::Seal, slot: usize) -> &[i16];
    /// Borrow the `vec_i32` scratch of `slot`. Sealed.
    fn read_vec_i32(&self, _: crate::kernel::Seal, slot: usize) -> &[i32];
    /// Borrow the `vec_i64` scratch of `slot`. Sealed.
    fn read_vec_i64(&self, _: crate::kernel::Seal, slot: usize) -> &[i64];
    /// Borrow the `vec_u64` scratch of `slot`. Sealed.
    fn read_vec_u64(&self, _: crate::kernel::Seal, slot: usize) -> &[u64];
    /// Borrow the `vec_bool` scratch of `slot`. Sealed.
    fn read_vec_bool(&self, _: crate::kernel::Seal, slot: usize) -> &[bool];
    /// Borrow the `vec_str` scratch of `slot`. Sealed.
    fn read_vec_str(&self, _: crate::kernel::Seal, slot: usize) -> &[std::sync::Arc<str>];

    /// [`Kernel::fork`](crate::kernel::Kernel::fork), as a kernel with
    /// this surface: what [`SlotReader::fork`] binds its outputs on.
    fn fork_slots(&self) -> Box<dyn SlotKernel>;
}

/// How a [`SlotReader`] holds its kernel, as
/// [`HeldKernel`](crate::kernel::HeldKernel) is how an
/// [`Assigner`](crate::kernel::Assigner) and an
/// [`Accessor`](crate::kernel::Accessor) hold theirs: borrowed (`&mut K`,
/// for a concrete compiled kernel or `dyn SlotKernel`), or owned
/// (`Box<K>`).
///
/// Sealed: a reader resolves its slots on the kernel it holds and reads
/// them every cycle unchecked, so what holds the kernel must give back
/// the same kernel each time. The forms polydat implements do, and
/// nothing outside polydat implements it.
pub trait HeldSlotKernel: held_slots::Form {
    /// The kernel held: a concrete compiled kernel, read without a
    /// virtual call, or `dyn SlotKernel`.
    type Kernel: SlotKernel + ?Sized;

    /// The kernel held.
    fn slot_kernel_ref(&self) -> &Self::Kernel;

    /// The kernel held, mutably.
    fn slot_kernel_mut(&mut self) -> &mut Self::Kernel;
}

mod held_slots {
    /// What keeps [`HeldSlotKernel`](super::HeldSlotKernel) to
    /// polydat's own forms.
    pub trait Form {}
}

impl<K: SlotKernel + ?Sized> held_slots::Form for &mut K {}

impl<K: SlotKernel + ?Sized> HeldSlotKernel for &mut K {
    type Kernel = K;

    #[inline]
    fn slot_kernel_ref(&self) -> &K {
        self
    }

    #[inline]
    fn slot_kernel_mut(&mut self) -> &mut K {
        self
    }
}

impl<K: SlotKernel + ?Sized> held_slots::Form for Box<K> {}

impl<K: SlotKernel + ?Sized> HeldSlotKernel for Box<K> {
    type Kernel = K;

    #[inline]
    fn slot_kernel_ref(&self) -> &K {
        self
    }

    #[inline]
    fn slot_kernel_mut(&mut self) -> &mut K {
        self
    }
}

/// A fixed set of one compiled kernel's outputs, bound to that kernel
/// by their buffer slots: the slot surface ([`SlotKernel`]) a test or a
/// benchmark reads raw words and scratch borrows through.
///
/// It holds the kernel as an [`Assigner`](crate::kernel::Assigner) and
/// an [`Accessor`](crate::kernel::Accessor) do (`K`, borrowed or owned:
/// [`HeldSlotKernel`]), resolves each output named on it when it is
/// bound, and reads that kernel alone, so a slot of another program's
/// kernel has no way in. Positions are the order the outputs were named
/// in. While it lives the kernel is reached through it
/// ([`Self::kernel`]), it is given back by [`Self::into_kernel`], and the
/// binding carries to a fork of the kernel whole ([`Self::fork`]).
///
/// The example names the crate it is in; through the `polydat` facade
/// the path is `polydat::compile::SlotReader`.
///
/// ```
/// use polydat_core::compile::SlotReader;
///
/// let asm = polydat_core::dsl::compile::compile_to_assembler(
///     "input cycle: u64\ninput shard: u64\nlabel := \"{shard}/{cycle}\"\n",
///     &polydat_core::dsl::compile::CompileOptions::default(),
/// )?;
/// let mut kernel = asm.compile_slots(polydat_core::Engine::Closures(
///     polydat_core::Provenance::Raw,
/// ))?;
/// let mut reads = SlotReader::bind(kernel.as_mut(), &["cycle", "shard"])?;
/// for cycle in 0..3u64 {
///     reads.eval_coords(&[cycle, 7]);
///     assert_eq!(reads.word_at(0), cycle);
///     assert_eq!(reads.word_at(1), 7);
/// }
/// // One output's cone, and its word, in one call.
/// assert_eq!(reads.eval_for(&[9, 7], 0), 9);
/// // A name the kernel does not bind is refused when the set is bound.
/// assert!(SlotReader::bind(kernel.as_mut(), &["nope"]).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SlotReader<K: HeldSlotKernel> {
    kernel: K,
    outputs: Vec<crate::kernel::OutputRef>,
    slots: Vec<usize>,
}

impl<K: HeldSlotKernel> std::fmt::Debug for SlotReader<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotReader")
            .field(
                "engine",
                &crate::kernel::Kernel::engine(self.kernel.slot_kernel_ref()),
            )
            .field("outputs", &self.outputs)
            .field("slots", &self.slots)
            .finish()
    }
}

impl<K: HeldSlotKernel> SlotReader<K> {
    /// Bind `kernel`'s outputs named, in the order given, which is the
    /// order the readers' positions take. `kernel` is borrowed
    /// (`kernel.as_mut()`, or `&mut` a concrete compiled kernel) or owned
    /// (a `Box`, given back by [`Self::into_kernel`]). A name that is not
    /// an output of the kernel is refused with
    /// [`ReadError::UnknownOutput`](crate::kernel::ReadError::UnknownOutput),
    /// which lists the kernel's outputs.
    pub fn bind(kernel: K, outputs: &[&str]) -> Result<Self, crate::kernel::ReadError> {
        let held = kernel.slot_kernel_ref();
        let mut refs = Vec::with_capacity(outputs.len());
        let mut slots = Vec::with_capacity(outputs.len());
        for name in outputs {
            let output = crate::kernel::Kernel::output(held, name)?;
            let slot = held
                .resolve_output(crate::kernel::SEAL, name)
                .ok_or_else(|| crate::kernel::ReadError::UnknownOutput {
                    name: (*name).to_string(),
                    known: crate::kernel::Kernel::output_names(held),
                })?;
            refs.push(output);
            slots.push(slot);
        }
        Ok(SlotReader {
            kernel,
            outputs: refs,
            slots,
        })
    }

    /// [`SlotKernel::eval_coords`]: put `coords` and run every step.
    #[inline]
    pub fn eval_coords(&mut self, coords: &[u64]) {
        self.kernel.slot_kernel_mut().eval_coords(coords);
    }

    /// Put `coords`, evaluate what the output at `position` needs, and
    /// return its raw word: the whole read in one call and one `u64`,
    /// which is what a tier benchmark wants. The put is
    /// [`SlotKernel::eval_coords`]'s. In a mode with the pull-side guard
    /// (engines.md §4.2) the word is returned as it stands when no
    /// input in its provenance changed since every step last ran.
    ///
    /// # Panics
    ///
    /// If `position` is past the bound outputs, or the output is a
    /// `Ref2` output (axiom S2).
    #[inline]
    pub fn eval_for(&mut self, coords: &[u64], position: usize) -> u64 {
        let slot = self.slots[position];
        self.kernel
            .slot_kernel_mut()
            .eval_for_slot(crate::kernel::SEAL, coords, slot)
    }

    /// The raw word the output at `position` holds, as it stands: no
    /// evaluation, no decoding.
    ///
    /// # Panics
    ///
    /// If `position` is past the bound outputs, or the output is a
    /// `Ref2` output (axiom S2), which has no scalar to read.
    #[inline]
    pub fn word_at(&self, position: usize) -> u64 {
        self.kernel
            .slot_kernel_ref()
            .get_slot(crate::kernel::SEAL, self.slots[position])
    }

    /// The 128-bit word a register output at `position` holds, as it
    /// stands: its two slots, low limb first.
    ///
    /// # Panics
    ///
    /// If `position` is past the bound outputs, or the output is not of
    /// a register type (`reg128` or a `reg_*` lane view).
    pub fn register_at(&self, position: usize) -> crate::ast::Bits128 {
        let ty = self.outputs[position].port_type();
        assert!(
            crate::ast::RegLanes::of(ty).is_some(),
            "output {position} is {ty:?}, not a register word"
        );
        let slot = self.slots[position];
        let kernel = self.kernel.slot_kernel_ref();
        crate::ast::Bits128([
            kernel.get_slot(crate::kernel::SEAL, slot),
            kernel.get_slot(crate::kernel::SEAL, slot + 1),
        ])
    }

    /// Borrow the `vec_f32` output at `position`'s current contents.
    /// The borrow ties to `&self`, so holding one across the next
    /// evaluation is a compile error rather than a stale read (axiom
    /// S2).
    ///
    /// # Panics
    ///
    /// If the output is not a `vec_f32` output this kernel writes.
    pub fn vec_f32_at(&self, position: usize) -> &[f32] {
        self.kernel
            .slot_kernel_ref()
            .read_vec_f32(crate::kernel::SEAL, self.slots[position])
    }
    /// Borrow the `vec_f64` output at `position`'s current contents.
    pub fn vec_f64_at(&self, position: usize) -> &[f64] {
        self.kernel
            .slot_kernel_ref()
            .read_vec_f64(crate::kernel::SEAL, self.slots[position])
    }
    /// Borrow the `vec_f16` output at `position`'s current contents.
    pub fn vec_f16_at(&self, position: usize) -> &[half::f16] {
        self.kernel
            .slot_kernel_ref()
            .read_vec_f16(crate::kernel::SEAL, self.slots[position])
    }
    /// Borrow the `vec_i8` output at `position`'s current contents.
    pub fn vec_i8_at(&self, position: usize) -> &[i8] {
        self.kernel
            .slot_kernel_ref()
            .read_vec_i8(crate::kernel::SEAL, self.slots[position])
    }
    /// Borrow the `vec_i16` output at `position`'s current contents.
    pub fn vec_i16_at(&self, position: usize) -> &[i16] {
        self.kernel
            .slot_kernel_ref()
            .read_vec_i16(crate::kernel::SEAL, self.slots[position])
    }
    /// Borrow the `vec_i32` output at `position`'s current contents.
    pub fn vec_i32_at(&self, position: usize) -> &[i32] {
        self.kernel
            .slot_kernel_ref()
            .read_vec_i32(crate::kernel::SEAL, self.slots[position])
    }
    /// Borrow the `vec_i64` output at `position`'s current contents.
    pub fn vec_i64_at(&self, position: usize) -> &[i64] {
        self.kernel
            .slot_kernel_ref()
            .read_vec_i64(crate::kernel::SEAL, self.slots[position])
    }
    /// Borrow the `vec_u64` output at `position`'s current contents.
    pub fn vec_u64_at(&self, position: usize) -> &[u64] {
        self.kernel
            .slot_kernel_ref()
            .read_vec_u64(crate::kernel::SEAL, self.slots[position])
    }
    /// Borrow the `vec_bool` output at `position`'s current contents.
    pub fn vec_bool_at(&self, position: usize) -> &[bool] {
        self.kernel
            .slot_kernel_ref()
            .read_vec_bool(crate::kernel::SEAL, self.slots[position])
    }
    /// Borrow the `vec_str` output at `position`'s current contents:
    /// its strings, each shared with the step's scratch.
    pub fn vec_str_at(&self, position: usize) -> &[std::sync::Arc<str>] {
        self.kernel
            .slot_kernel_ref()
            .read_vec_str(crate::kernel::SEAL, self.slots[position])
    }

    /// The bound outputs, in order.
    pub fn outputs(&self) -> &[crate::kernel::OutputRef] {
        &self.outputs
    }

    /// How many outputs are bound: the positions the readers take.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether no output is bound.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// The kernel this reader is bound to, to drive between reads.
    #[inline]
    pub fn kernel(&mut self) -> &mut K::Kernel {
        self.kernel.slot_kernel_mut()
    }

    /// The kernel, given back: the binding ends.
    pub fn into_kernel(self) -> K {
        self.kernel
    }

    /// This binding on a fork of its kernel
    /// ([`Kernel::fork`](crate::kernel::Kernel::fork)): the same outputs,
    /// with the slots this one resolved, on a new kernel it owns. A fork
    /// is a kernel of the same program, so its slots are this one's, and
    /// nothing is resolved again.
    pub fn fork(&self) -> SlotReader<Box<dyn SlotKernel>> {
        SlotReader {
            kernel: self.kernel.slot_kernel_ref().fork_slots(),
            outputs: self.outputs.clone(),
            slots: self.slots.clone(),
        }
    }
}

/// [`SlotKernel`] for a compiled kernel, forwarding to the inherent
/// methods the type already has. The trait is the surface; the
/// inherent copies are what it forwards to and what this crate calls.
macro_rules! impl_slot_kernel {
    ($ty:ident) => {
        impl crate::compile::SlotKernel for $ty {
            fn output_word(&self, name: &str) -> u64 {
                $ty::output_word(self, name)
            }
            fn output_value(&self, name: &str) -> crate::ast::Value {
                $ty::output_value(self, name)
            }
            fn eval_coords(&mut self, coords: &[u64]) {
                $ty::eval_coords(self, coords)
            }
            fn resolve_output(&self, _: crate::kernel::Seal, name: &str) -> Option<usize> {
                $ty::resolve_output(self, name)
            }
            #[inline]
            fn get_slot(&self, _: crate::kernel::Seal, slot: usize) -> u64 {
                $ty::get_slot(self, slot)
            }
            #[inline]
            fn eval_for_slot(
                &mut self,
                _: crate::kernel::Seal,
                coords: &[u64],
                slot: usize,
            ) -> u64 {
                $ty::eval_for_slot(self, coords, slot)
            }
            fn read_vec_f32(&self, _: crate::kernel::Seal, slot: usize) -> &[f32] {
                $ty::read_vec_f32(self, slot)
            }
            fn read_vec_f64(&self, _: crate::kernel::Seal, slot: usize) -> &[f64] {
                $ty::read_vec_f64(self, slot)
            }
            fn read_vec_f16(&self, _: crate::kernel::Seal, slot: usize) -> &[half::f16] {
                $ty::read_vec_f16(self, slot)
            }
            fn read_vec_i8(&self, _: crate::kernel::Seal, slot: usize) -> &[i8] {
                $ty::read_vec_i8(self, slot)
            }
            fn read_vec_i16(&self, _: crate::kernel::Seal, slot: usize) -> &[i16] {
                $ty::read_vec_i16(self, slot)
            }
            fn read_vec_i32(&self, _: crate::kernel::Seal, slot: usize) -> &[i32] {
                $ty::read_vec_i32(self, slot)
            }
            fn read_vec_i64(&self, _: crate::kernel::Seal, slot: usize) -> &[i64] {
                $ty::read_vec_i64(self, slot)
            }
            fn read_vec_u64(&self, _: crate::kernel::Seal, slot: usize) -> &[u64] {
                $ty::read_vec_u64(self, slot)
            }
            fn read_vec_bool(&self, _: crate::kernel::Seal, slot: usize) -> &[bool] {
                $ty::read_vec_bool(self, slot)
            }
            fn read_vec_str(&self, _: crate::kernel::Seal, slot: usize) -> &[std::sync::Arc<str>] {
                $ty::read_vec_str(self, slot)
            }
            fn fork_slots(&self) -> Box<dyn crate::compile::SlotKernel> {
                // The fork `Kernel::fork` makes: a clone of this state.
                Box::new(self.clone())
            }
        }
    };
}
pub(crate) use impl_slot_kernel;

/// The [`Kernel`](crate::kernel::Kernel) impl every compiled kernel
/// shares: the type's inherent `eval_pending`, `pull_value`,
/// `pull_value_at`, `read_plan`, `read_set`, `set_input`,
/// `set_input_at`, `set_cursor`,
/// `mark_all_dirty`, and a `core` with `drive`, `externs`,
/// `coord_count`, `output_types`, `output_map`, `buffer`,
/// `traversals`, and `plan`/`invalidate_all`/`attach_cell`/
/// `slot_value`.
macro_rules! impl_kernel_trait {
    ($ty:ident) => {
        crate::compile::impl_kernel_trait!($ty, {});
    };
    // A kernel that runs as rounds over its slots
    // ([`crate::kernel::SlotRounds`]): its `KernelInternals` hands
    // itself out as one.
    ($ty:ident, slot_rounds) => {
        crate::compile::impl_kernel_trait!($ty, {
            fn slot_rounds(
                &mut self,
                _: crate::kernel::Seal,
            ) -> Option<&mut dyn crate::kernel::SlotRounds> {
                self.as_slot_rounds()
            }
        });
    };
    ($ty:ident, { $($rounds:tt)* }) => {
        impl crate::kernel::Kernel for $ty {
            fn engine(&self) -> crate::compile::select::Engine {
                self.core.engine
            }
            fn put_coordinates(&mut self, coords: &[u64]) {
                let slots = self.core.externs.coordinate_slots();
                self.core.drive.put_all(coords, slots);
            }
            fn coord_slots(&self) -> usize {
                self.core.externs.coordinate_slots()
            }
            fn set_input(
                &mut self,
                name: &str,
                value: crate::ast::Value,
            ) -> Result<(), crate::kernel::WriteError> {
                $ty::set_input(self, name, value)
            }
            fn const_inits(&self) -> &[crate::kernel::ConstInit] {
                self.core.externs.const_inits()
            }
            fn set_cursor(
                &mut self,
                name: &str,
                partition: &crate::iteration::cursor_partition::Partition,
            ) -> Result<(), crate::kernel::WriteError> {
                $ty::set_cursor(self, name, partition)
            }
            fn eval(&mut self) {
                self.eval_pending();
                self.core.drive.stale = false;
            }
            fn pull(&mut self, name: &str) -> crate::ast::Value {
                self.pull_value(name)
            }
            fn input_names(&self) -> Vec<String> {
                self.core.externs.input_names().to_vec()
            }
            /// In declaration order, as the interpreter lists them: the
            /// assembler sets them on every compiled kernel, the outputs
            /// the program wrote (`compile::assembly::ListedOutputs`).
            fn output_names(&self) -> Vec<String> {
                self.core.externs.listed_outputs().to_vec()
            }
            fn output_type(&self, name: &str) -> Option<crate::ast::PortType> {
                self.core.output_types.get(name).copied()
            }
            /// As the assembler found them in the graph this kernel
            /// was compiled from.
            fn dataset_sources(&self, name: &str) -> Option<crate::kernel::DatasetSources> {
                self.core.externs.dataset_sources(name)
            }
            fn externs(&self) -> Vec<(String, crate::ast::PortType)> {
                self.core
                    .externs
                    .names()
                    .into_iter()
                    .map(|(n, t)| (n.to_string(), t))
                    .collect()
            }
            fn cursor_schemas(&self) -> &[crate::iteration::source::SourceSchema] {
                self.core.externs.cursor_schemas()
            }
            fn input_value(&self, name: &str) -> Option<crate::ast::Value> {
                self.core.externs.value(name).or_else(|| {
                    let i = self
                        .core
                        .externs
                        .input_names()
                        .iter()
                        .position(|n| n == name)?;
                    crate::kernel::KernelInternals::input_value_at(self, crate::kernel::SEAL, i)
                })
            }
            fn traversals(&self) -> &[crate::dsl::traversal::Traversal] {
                &self.core.traversals
            }
            fn plan(&self) -> crate::EnginePlan {
                self.core.plan()
            }
            fn regions(&self) -> crate::EngineRegions {
                self.core.externs.regions()
            }
            fn traverse(
                &mut self,
                index: usize,
            ) -> Result<crate::kernel::TraversalStream, crate::kernel::TraverseError> {
                let traversal = self.core.traversals.get(index).cloned().ok_or(
                    crate::kernel::TraverseError::NoTraversal {
                        index,
                        declared: self.core.traversals.len(),
                    },
                )?;
                crate::kernel::activation::open_traversal(self, traversal)
            }
            fn invalidate_all(&mut self) {
                self.mark_all_dirty();
                self.core.invalidate_all();
            }
            fn shared_cells(&self) -> Vec<crate::kernel::SharedCellEntry> {
                self.core.externs.shared_cells()
            }
            fn output_cell(&self, name: &str) -> Option<crate::kernel::SharedCell> {
                self.core.output_cell_for(name)
            }
            fn output_modifier(&self, name: &str) -> Option<crate::dsl::ast::BindingModifier> {
                self.core
                    .output_map
                    .contains_key(name)
                    .then(|| self.core.externs.output_modifier(name))
            }
            fn cells_in_scope(&self) -> Vec<crate::kernel::SharedCellEntry> {
                self.core.externs.cells_in_scope()
            }
            fn set_transit_cells(&mut self, cells: Vec<crate::kernel::SharedCellEntry>) {
                self.core.externs.set_transit_cells(cells);
            }
            fn input_port_type(&self, name: &str) -> Option<crate::ast::PortType> {
                self.core.externs.input_port_type(name)
            }
            fn bind_input_cell(
                &mut self,
                name: &str,
                cell: crate::kernel::SharedCell,
            ) -> Result<bool, crate::kernel::SharedCellError> {
                let Some(slot) = self.core.externs.bind_cell(name, cell)? else {
                    return Ok(false);
                };
                // The slot's value is the cell's from the next refresh,
                // so everything downstream of it reruns.
                self.core.dirty_input(slot);
                Ok(true)
            }
            fn attach_shared_cell(
                &mut self,
                name: &str,
                cell: crate::kernel::SharedCell,
            ) -> Result<(), crate::kernel::SharedCellError> {
                if crate::kernel::stream::owns(self, name) {
                    return Err(crate::kernel::SharedCellError::StreamOwned {
                        name: name.to_string(),
                    });
                }
                self.core.attach_cell(name, cell)
            }
            fn into_program(
                mut self: Box<Self>,
            ) -> std::sync::Arc<dyn crate::kernel::KernelProgram> {
                self.mark_all_dirty();
                self.core.invalidate_all();
                std::sync::Arc::new(crate::kernel::SharedKernel(*self))
            }
            fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
                self.core.externs.ledger()
            }
            fn resources(&self) -> &crate::resource::ResourceScope {
                self.core.externs.resources()
            }
            fn canonical_hash(&self) -> [u8; 32] {
                crate::kernel::program_identity(
                    self.core.externs.graph_identity(),
                    self.core.externs.inherited_outputs().iter(),
                    crate::kernel::Kernel::cursor_schemas(self),
                    crate::kernel::Kernel::traversals(self),
                )
            }
            fn coord_count(&self) -> usize {
                self.core.externs.coordinate_count()
            }
            /// A put of each extern's default, whatever the extern holds:
            /// no value is compared with the default, so the reset marks
            /// what `set_input(default)` marks. A const's slot is left as
            /// it is, fixed until `init` (runtime_model.md, Terms,
            /// "Initialization"), and so is a slot bound to a cell.
            fn reset_inputs(&mut self) {
                let count = self.core.externs.input_names().len();
                for index in self.core.externs.coordinate_count()..count {
                    if self.core.externs.is_cell_bound_at(index)
                        || self.core.externs.is_const_index(index)
                    {
                        continue;
                    }
                    let Some(default) = self.core.externs.default_at(index) else {
                        continue;
                    };
                    // The typed write, so what depends on the input is
                    // marked as any write marks it.
                    if let Err(e) = $ty::set_input_at(self, index, default) {
                        unreachable!("a default is held to its slot's type at assembly: {e}");
                    }
                }
                crate::kernel::stream::after_reset(self);
            }
            fn fork(&self) -> Box<dyn crate::kernel::Kernel> {
                // A clone is a new state of the same program with this
                // one's values: shared slots keep their cells, transit
                // cells travel, and broadcast cells stay with the
                // original, which is what descendants are bound to.
                Box::new(self.clone())
            }
            fn publish_broadcasts(&mut self) {
                if !self.core.externs.broadcasts() {
                    return;
                }
                let names: Vec<String> = self.core.externs.output_names().to_vec();
                for name in names {
                    let Some(&slot) = self.core.output_map.get(&name) else {
                        continue;
                    };
                    if self.core.externs.published_output(slot).is_none() {
                        continue;
                    }
                    // The pull by name publishes through the cell. A
                    // failure is left for the pull that needs the value.
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        self.pull_value(&name);
                    }));
                }
            }
            fn commit_write_throughs(&mut self) -> Result<(), crate::kernel::WriteThroughError> {
                let pairs = self.core.externs.write_throughs().to_vec();
                let mut pending = Vec::with_capacity(pairs.len());
                for (export, source) in &pairs {
                    // The type the slot writes by: the cell's, where it
                    // is bound to one, as on every engine. A slot bound
                    // to a parent's broadcast cell is no target, and is
                    // refused before its source is pulled, as on the
                    // interpreter.
                    let externs = &self.core.externs;
                    let slot_type = match externs.slot_writes(export) {
                        Some(crate::kernel::engines::SlotWrites::Typed(ty)) => ty,
                        Some(crate::kernel::engines::SlotWrites::ReadOnly) => {
                            return Err(crate::kernel::WriteThroughError::Write {
                                cell: export.clone(),
                                error: crate::kernel::WriteError::ReadOnly {
                                    slot: export.clone(),
                                },
                            });
                        }
                        Some(crate::kernel::engines::SlotWrites::Declared) | None => {
                            match externs.input_port_type(export) {
                                Some(ty) => ty,
                                None => continue,
                            }
                        }
                    };
                    let value = self.pull_value(source);
                    let value =
                        crate::kernel::check_write_through_type(export, source, slot_type, value)?;
                    pending.push((export.clone(), value));
                }
                for (export, value) in pending {
                    crate::kernel::Kernel::set_input(self, &export, value).map_err(|error| {
                        crate::kernel::WriteThroughError::Write {
                            cell: export.clone(),
                            error,
                        }
                    })?;
                }
                // Then the appends to `shared` streams this kernel made
                // as a writer (carried_folds.md §3.11.3).
                crate::kernel::stream::commit(self).map_err(crate::kernel::WriteThroughError::stream)
            }
            fn program_id(&self) -> crate::kernel::ProgramId {
                crate::kernel::ProgramId(self.core.program_identity())
            }
            fn input_type_origin(&self, name: &str) -> Option<crate::kernel::TypeOrigin> {
                self.core.externs.input_type_origin(name)
            }
        }

        impl crate::kernel::KernelInternals for $ty {
            fn input_index(&self, _: crate::kernel::Seal, name: &str) -> Option<usize> {
                self.core
                    .externs
                    .input_names()
                    .iter()
                    .position(|n| n == name)
            }
            fn output_index(&self, _: crate::kernel::Seal, name: &str) -> Option<usize> {
                self.core
                    .externs
                    .output_names()
                    .iter()
                    .position(|n| n == name)
            }
            fn set_input_at(
                &mut self,
                _: crate::kernel::Seal,
                index: usize,
                value: crate::ast::Value,
            ) -> Result<(), crate::kernel::WriteError> {
                $ty::set_input_at(self, index, value)
            }
            fn init_input_at(
                &mut self,
                _: crate::kernel::Seal,
                index: usize,
                value: crate::ast::Value,
            ) -> Result<(), crate::kernel::WriteError> {
                $ty::init_extern_at(self, index, value)
            }
            #[inline]
            fn pull_at(&mut self, _: crate::kernel::Seal, index: usize) -> crate::ast::Value {
                self.pull_value_at(index)
            }
            fn input_value_at(
                &self,
                _: crate::kernel::Seal,
                index: usize,
            ) -> Option<crate::ast::Value> {
                if index < self.core.externs.coordinate_count() {
                    // A coordinate's words: pending where the host put
                    // them and no read has applied them, the buffer's
                    // otherwise.
                    return self.core.externs.coordinate_value(index, |slot| {
                        let pending = self.core.drive.coords.get(slot).copied();
                        pending.unwrap_or(self.core.buffer[slot])
                    });
                }
                self.core.externs.value_at(index)
            }
            fn input_default_at(
                &self,
                _: crate::kernel::Seal,
                index: usize,
            ) -> Option<crate::ast::Value> {
                if index < self.core.externs.coordinate_count() {
                    return self.core.externs.coordinate_value(index, |_| 0);
                }
                self.core.externs.default_at(index)
            }
            fn input_is_cell_bound_at(&self, _: crate::kernel::Seal, index: usize) -> bool {
                self.core.externs.is_cell_bound_at(index)
            }
            fn input_cell_at(
                &self,
                _: crate::kernel::Seal,
                index: usize,
            ) -> Option<crate::kernel::SharedCell> {
                self.core.externs.cell_at(index)
            }
            fn plan_put(
                &self,
                _: crate::kernel::Seal,
                coordinates: &[crate::kernel::CoordinateRef],
            ) -> crate::kernel::PutPlan {
                self.put_plan(coordinates)
            }
            #[inline]
            fn put_planned(
                &mut self,
                _: crate::kernel::Seal,
                plan: &crate::kernel::PutPlan,
                values: &[u64],
            ) {
                $ty::put_planned(self, plan, values);
            }
            fn put_resolved(
                &mut self,
                _: crate::kernel::Seal,
                coordinate: crate::kernel::CoordinateRef,
                value: u64,
            ) {
                let slot = coordinate.slot();
                assert!(
                    slot < self.core.externs.coordinate_slots(),
                    "coordinate slot {slot} is not one of this kernel's {}",
                    self.core.externs.coordinate_slots()
                );
                self.put_coordinate(slot, value);
            }
            fn put_register_resolved(
                &mut self,
                _: crate::kernel::Seal,
                coordinate: crate::kernel::RegisterCoordinateRef,
                word: crate::ast::Bits128,
            ) {
                let slot = coordinate.slot();
                assert!(
                    slot + 1 < self.core.externs.coordinate_slots(),
                    "register coordinate slots {slot} and {} are not among this kernel's {}",
                    slot + 1,
                    self.core.externs.coordinate_slots()
                );
                self.put_register_word(slot, word);
            }
            fn plan_put_registers(
                &self,
                _: crate::kernel::Seal,
                registers: &[crate::kernel::RegisterCoordinateRef],
            ) -> crate::kernel::RegisterPutPlan {
                self.put_register_plan(registers)
            }
            #[inline]
            fn put_registers_planned(
                &mut self,
                _: crate::kernel::Seal,
                plan: &crate::kernel::RegisterPutPlan,
                words: &[crate::ast::Bits128],
            ) {
                $ty::put_registers_planned(self, plan, words);
            }
            fn plan_read(
                &self,
                _: crate::kernel::Seal,
                outputs: &[crate::kernel::OutputRef],
            ) -> crate::kernel::ReadPlan {
                self.read_plan(outputs)
            }
            #[inline]
            fn read_planned(
                &mut self,
                _: crate::kernel::Seal,
                plan: &crate::kernel::ReadPlan,
                into: &mut Vec<crate::ast::Value>,
            ) {
                $ty::read_set(self, plan, into);
            }
            fn set_write_throughs(&mut self, _: crate::kernel::Seal, pairs: Vec<(String, String)>) {
                self.core.externs.set_write_throughs(pairs);
            }
            fn set_inherited_outputs(&mut self, _: crate::kernel::Seal, names: Vec<String>) {
                self.core.externs.set_inherited_outputs(names);
            }
            fn late_state(
                &self,
                _: crate::kernel::Seal,
            ) -> Option<&crate::kernel::late::LateState> {
                self.core.externs.late_state()
            }
            fn set_late_state(
                &mut self,
                _: crate::kernel::Seal,
                late: crate::kernel::late::LateState,
            ) {
                self.core.externs.set_late_state(late);
            }
            fn streams_ref(
                &self,
                _: crate::kernel::Seal,
            ) -> Option<&crate::kernel::stream::StreamsState> {
                self.core.externs.streams_view()
            }
            fn take_streams(
                &mut self,
                _: crate::kernel::Seal,
            ) -> Option<Box<crate::kernel::stream::StreamsState>> {
                self.core.externs.streams_slot().take()
            }
            fn put_streams(
                &mut self,
                _: crate::kernel::Seal,
                state: Box<crate::kernel::stream::StreamsState>,
            ) {
                *self.core.externs.streams_slot() = Some(state);
            }
            fn set_stream_defs(
                &mut self,
                _: crate::kernel::Seal,
                defs: std::sync::Arc<crate::kernel::stream::StreamDefs>,
            ) {
                *self.core.externs.streams_slot() =
                    Some(Box::new(crate::kernel::stream::StreamsState::new(defs)));
                crate::kernel::stream::own_cell(self, true);
            }
            /// The steps that run the late node of the slots' number run
            /// the node's own closure from here on, where the engine
            /// relinks its steps (engines.md §3.7); the engine reads the
            /// number from its slot otherwise.
            fn bind_late(
                &mut self,
                _: crate::kernel::Seal,
                slots: &[(usize, u64)],
                node: &std::sync::Arc<dyn crate::ast::PolydatNode>,
            ) {
                self.relink_late(slots, node);
            }
            /// A compiled kernel keeps the traversals; each carries the
            /// comprehension its producer resolved to at compile time.
            fn set_traversals(
                &mut self,
                _: crate::kernel::Seal,
                traversals: Vec<crate::dsl::traversal::Traversal>,
                _producers: Vec<crate::dsl::traversal::Producer>,
            ) {
                self.core.traversals = traversals.into();
            }
            fn slot_value(
                &self,
                _: crate::kernel::Seal,
                slot: usize,
                ty: crate::ast::PortType,
            ) -> crate::ast::Value {
                self.core.slot_value(slot, ty)
            }
            /// Only for an output fixed for the kernel's life, a const or
            /// a value folded at build: a computed output's slot holds its
            /// last evaluated value, which is not the scope's.
            ///
            /// A `const` captured at initialization answers from its slot,
            /// which initialization writes, so its value is there before
            /// anything evaluates its output.
            fn folded_value(
                &self,
                _: crate::kernel::Seal,
                name: &str,
            ) -> Option<crate::ast::Value> {
                if !self.core.externs.is_fixed_output(name) {
                    return None;
                }
                if let Some(c) = self
                    .core
                    .externs
                    .const_inits()
                    .iter()
                    .find(|c| c.name == name)
                {
                    return crate::kernel::KernelInternals::input_value_at(
                        self,
                        crate::kernel::SEAL,
                        c.slot_index,
                    );
                }
                let slot = *self.core.output_map.get(name)?;
                let ty = *self.core.output_types.get(name)?;
                Some(self.core.slot_value(slot, ty))
            }
            fn set_cursor_range(
                &mut self,
                _: crate::kernel::Seal,
                index: usize,
                range: std::ops::Range<u64>,
            ) {
                self.core.externs.set_cursor_range(index, range);
            }
            fn reset_to_program(&mut self, _: crate::kernel::Seal) {
                // The coordinates start at zero, as the interpreter's
                // do in a kernel it creates: whatever was put on the
                // kernel that became the program is not the new one's,
                // and no put of it is pending.
                let slots = self.core.externs.coordinate_slots();
                self.core.buffer[..slots].fill(0);
                self.core.drive.coords.clear();
                self.core.drive.put = false;
                self.core.externs.reset_to_program(&mut self.core.buffer);
                // The `shared` streams the program declares get a cell of
                // their own over the new cells, which the kernel's
                // initialization seeds (carried_folds.md §3.11.2).
                crate::kernel::stream::own_cell(self, false);
                // The steps are the program's again: a created kernel
                // runs no node a late constant's initialization bound
                // until its own initialization binds one.
                self.unlink_late();
                // The `None` mask, where the engine keeps one, is the
                // externs' as they now stand, not the one cloned from
                // the kernel that became the program.
                self.core.reseed_none();
                self.mark_all_dirty();
                // Nothing is current but what the build folded, whatever
                // the kernel that became the program had run.
                self.core.invalidate_all();
            }
            $($rounds)*
        }
    };
}
pub(crate) use impl_kernel_trait;

/// The late-node relinking of an engine whose steps read a late node's
/// number from its slot (engines.md §3.7): nothing to relink or undo.
macro_rules! no_late_links {
    () => {
        /// Nothing to relink: the engine reads the number from its slot.
        #[inline]
        fn relink_late(
            &mut self,
            _slots: &[(usize, u64)],
            _node: &std::sync::Arc<dyn crate::ast::PolydatNode>,
        ) {
        }

        /// Nothing to undo.
        #[inline]
        fn unlink_late(&mut self) {}
    };
}
pub(crate) use no_late_links;

/// The bookkeeping every compiled engine keeps, whatever its steps
/// are: the evaluation round and what ran in it, the clean flags and
/// what a write dirties, the extern writes and the cell refresh, the
/// reference pairs a step publishes, and reading an output back.
///
/// Both compiled cores carry the same fields for these, and this macro
/// gives them one copy of the methods. None of them touches the step
/// list, which is the one thing the two tiers genuinely differ about:
/// a step on the closure tier is always a closure, and on the native
/// tier it is a closure or a run of native code. That difference lives
/// in the run loops, which stay per tier (engines.md §8).
macro_rules! shared_core_methods {
    () => {
        /// Axiom S2 typed accessor core: resolve a Ref pair's first
        /// slot to its kernel-owned scratch entry. The returned
        /// borrow ties to `&self`, so holding it across the next
        /// `eval(&mut self)` is a compile error — stale reads are
        /// statically impossible.
        fn ref_entry(&self, slot: usize) -> &crate::ast::ScratchBuf {
            match self.ref_scratch.iter().find(|(s, _)| *s == slot) {
                Some(&(_, idx)) => &self.scratch[idx],
                None if self.ref_slots.get(slot).copied().unwrap_or(false) => panic!(
                    "slot {slot} is a Ref pair owned by the CALLER (a kernel \
                     input) — read it on the caller side"
                ),
                None => panic!("slot {slot} is not a Ref2-colored slot"),
            }
        }

        /// Run `body`, which runs steps of `order` in order, with the
        /// failure path armed: a panic inside a step is caught quietly,
        /// settled to the read's first failure ([`Self::settle_failure`])
        /// and re-raised enriched, as the interpreter re-raises a node's
        /// (engines.md §3.4), and every reference pair is checked
        /// afterwards in a debug build.
        ///
        /// `#[inline]` is load-bearing: this wraps every `eval`, and
        /// without it the native rung of the ladder pays a call and
        /// about seven percent.
        #[inline]
        fn run_guarded(&mut self, order: &[usize], body: impl FnOnce(&mut Self)) {
            let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(self)));
            drop(capture);
            if let Err(payload) = outcome {
                self.settle_failure(order, payload);
            }
            #[cfg(debug_assertions)]
            self.validate_refs();
        }

        /// A step of `order` failed with `payload`: report the read's
        /// first failure, the failing node first in the program's
        /// canonical order (engines.md §3.4), whatever order this
        /// engine ran its steps in. The steps of `order` that have not
        /// run in the round and hold a node earlier than the failure
        /// are run now, each under its own catch, unless one of their
        /// inputs comes from a step that failed or from one downstream
        /// of it; a failure of an earlier node takes the report's place.
        /// The failed steps, and the ones they kept from running, stay
        /// not current. Cold: a read that fails nothing never comes
        /// here, so the order costs a read that succeeds nothing.
        #[cold]
        #[inline(never)]
        fn settle_failure(&mut self, order: &[usize], payload: Box<dyn std::any::Any + Send>) -> ! {
            let sites = std::sync::Arc::clone(&self.sites);
            let failed = self.cur_step;
            // `run_fresh` keeps no per-step record: the steps before the
            // failed one ran, in step order, and that is the record.
            if self.all.len() == order.len() && !self.all_ran {
                for &j in order.iter().take_while(|&&j| j != failed) {
                    self.ran[j] = self.epoch;
                }
            }
            let mut node = self.failing_node();
            let mut message = sites.describe_slots(payload, node, &self.buffer, Some(&self.none));
            let mut blocked = vec![false; self.buffer.len()];
            let block = |blocked: &mut Vec<bool>, slots: &[usize]| {
                for &s in slots {
                    if let Some(b) = blocked.get_mut(s) {
                        *b = true;
                    }
                }
            };
            block(&mut blocked, self.step_output_slots(failed));
            for &t in order {
                if t == failed || self.all_ran || self.ran[t] == self.epoch {
                    continue;
                }
                if self
                    .step_input_slots(t)
                    .iter()
                    .any(|&s| blocked.get(s).copied().unwrap_or(false))
                {
                    let outs = self.step_output_slots(t).to_vec();
                    block(&mut blocked, &outs);
                    continue;
                }
                if self.step_first_node(t) > node {
                    continue;
                }
                let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
                let outcome =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_order(&[t])));
                drop(capture);
                if let Err(payload) = outcome {
                    let at = self.failing_node();
                    if at < node {
                        node = at;
                        message = sites.describe_slots(payload, at, &self.buffer, Some(&self.none));
                    }
                    let outs = self.step_output_slots(t).to_vec();
                    block(&mut blocked, &outs);
                }
            }
            crate::kernel::engines::reraise_enriched(message)
        }

        /// Axiom S9(a): every scratch-backed reference pair in the
        /// buffer names the scratch entry that owns it. The pairs are
        /// published when the core is built (`publish_scratch_refs`)
        /// and again by every step that writes its entry, so this holds
        /// for a step that has not run and for one whose output is
        /// `None`, which leaves its entry and its pair as they were.
        ///
        /// Gated to `debug_assertions` to match its call sites, which
        /// compile out in release.
        #[cfg(debug_assertions)]
        fn validate_refs(&self) {
            for &(slot, idx) in &self.ref_scratch {
                let (p, l) = self.scratch[idx].ptr_len();
                assert!(
                    self.buffer[slot] == p && self.buffer[slot + 1] == l,
                    "S9 ref-validator: slot pair ({slot}, {}) = ({:#x}, {}) \
                     does not match scratch[{idx}] = ({p:#x}, {l}) — a slot \
                     op failed to republish or wrote the wrong slots",
                    slot + 1,
                    self.buffer[slot],
                    self.buffer[slot + 1],
                );
            }
        }

        fn attach_cell(
            &mut self,
            name: &str,
            cell: crate::kernel::SharedCell,
        ) -> Result<(), crate::kernel::SharedCellError> {
            let slot = self.externs.attach_cell(name, cell)?;
            self.dirty_input(slot);
            self.drive.stale = true;
            Ok(())
        }

        /// Start a new round. Inlined into every evaluation and every
        /// pull that begins a round: it is a few stores and two checks,
        /// and a call to it out of line costs as much as its body, which
        /// `#[inline]` alone left to the inliner's budget for its callers
        /// (`pull_at` grows with every lane its decode handles).
        #[inline(always)]
        fn begin_epoch(&mut self) {
            if self.externs.cells_dirty() {
                self.externs.refresh_cells(&mut self.buffer);
            }
            self.dirty_refreshed();
            self.epoch += 1;
            self.all_ran = false;
            for &i in self.volatile_steps.iter() {
                self.clean[i] = false;
            }
            self.drive.stale = false;
        }

        /// A read that begins no round still re-evaluates every volatile
        /// step its cone reaches, once, and the steps downstream of it
        /// (runtime_model.md R1.v); steps upstream of a volatile step
        /// keep their currency. A new round already leaves every
        /// volatile step unrun. Most programs have no volatile step and
        /// pay the emptiness check.
        #[inline]
        fn rearm_volatile(&mut self) {
            if self.volatile_steps.is_empty() {
                return;
            }
            for &i in self.volatile_steps.iter() {
                self.ran[i] = 0;
            }
            self.all_ran = false;
        }

        #[inline]
        fn dirty_input(&mut self, slot: usize) {
            if let Some(deps) = self.dirty.get(slot) {
                for &i in deps {
                    self.clean[i] = false;
                }
            }
        }
        /// Inlined into every evaluation, so only the check lives here:
        /// a cell refresh changing a slot is rare, and its work is kept
        /// out of line where it does not grow the hot path.
        #[inline]
        fn dirty_refreshed(&mut self) {
            if self.externs.has_changed() {
                self.dirty_refreshed_slots();
            }
        }

        #[cold]
        #[inline(never)]
        fn dirty_refreshed_slots(&mut self) {
            let changed = self.externs.take_changed();
            for &slot in &changed {
                // The cell's value is the slot's now: a slot that was
                // unset (an extern with no default, bound to a parent's
                // cell) holds a value, and one the cell cleared holds
                // none, as a direct write would leave it.
                if let Some(mask) = self.none.get_mut(slot) {
                    *mask = self.externs.slot_is_unset(slot);
                }
                if let Some(deps) = self.plan.input_dependents.get(slot) {
                    for &i in deps {
                        self.ran[i] = 0;
                        self.clean[i] = false;
                    }
                    self.all_ran = false;
                }
            }
            self.externs.return_changed(changed);
            self.refresh_any_none();
        }

        /// Recompute whether an extern is unset, after an extern's
        /// value changed. When the last one leaves, the mask is cleared:
        /// of every bit while no step's last answer is `None`
        /// (`answered_count`), and otherwise of every bit but those a
        /// step that may answer `None`, or one downstream of it, wrote
        /// (`kept_none`), since a current such step does not run again
        /// to write its bit. A kept bit that came from the extern is
        /// written again when its step reruns, which it does, being
        /// downstream of the extern. When the answer changes the core
        /// is told (`none_presence_changed`), since what a step does
        /// with a `None` present may differ from what it does without
        /// one.
        #[inline]
        fn refresh_any_none(&mut self) {
            let was = self.any_none;
            self.any_none = self.externs.any_unset();
            if was && !self.any_none {
                if self.answered_count == 0 {
                    self.none.fill(false);
                } else {
                    for (bit, &kept) in self.none.iter_mut().zip(self.kept_none.iter()) {
                        *bit &= kept;
                    }
                }
            }
            if was != self.any_none {
                self.none_presence_changed();
            }
        }

        /// Rebuild the `None` mask from the externs as they now stand,
        /// as the build seeds it: every slot clear but an unset
        /// extern's and an output a compile-constant step answered
        /// `None` on when the build folded it (`folded_none`), which
        /// stays current, with those steps' answers noted
        /// (`folded_answered`); and `any_none` whether an extern is
        /// unset. What a kernel created from a program starts with,
        /// whatever mask the kernel it was cloned from held.
        fn reseed_none(&mut self) {
            let was = self.any_none;
            self.none.fill(false);
            for &slot in self.folded_none.iter() {
                self.none[slot] = true;
            }
            self.answered.fill(false);
            for &i in self.folded_answered.iter() {
                self.answered[i] = true;
            }
            self.answered_count = self.folded_answered.len();
            self.any_none = self.externs.mark_unset(&mut self.none);
            if was != self.any_none {
                self.none_presence_changed();
            }
        }

        #[inline]
        fn eval_all(&mut self) {
            let fresh = self.drive.stale;
            if fresh {
                self.begin_epoch();
            } else {
                self.refresh_cells();
                self.rearm_volatile();
            }
            if fresh && !self.use_clean && !self.masked() {
                let all = std::sync::Arc::clone(&self.all);
                self.run_guarded(&all, |core| core.run_fresh());
            } else {
                let all = std::sync::Arc::clone(&self.all);
                self.run_steps(&all);
            }
        }

        fn extern_written(&mut self, slot: usize, unset: bool) {
            self.none[slot] = unset;
            self.refresh_any_none();
            self.dirty_input(slot);
            self.drive.stale = true;
        }

        #[inline]
        fn guard_ref_slot(&self, slot: usize) {
            if self.ref_slots.get(slot).copied().unwrap_or(false) {
                panic!(
                    "S2 pointer containment: slot {slot} is Ref2-colored; raw u64 readers \
                     would leak an interior address. Use the typed borrow-checked accessor \
                     (read_vec_*), the boundary decode, or copy out."
                );
            }
        }

        /// Every step is not current, except the compile-constant
        /// ones: those ran when the program was built and are current
        /// for good, so nothing a host does to a kernel runs a constant
        /// side channel again ([`crate::compile::is_side_channel`]).
        /// What a host's `invalidate_all` does, and the state a kernel
        /// created from a shared program starts in.
        fn invalidate_all(&mut self) {
            self.clean.fill(false);
            for &i in self.constant_steps.iter() {
                self.clean[i] = true;
            }
            self.all_ran = false;
            self.drive.stale = true;
        }

        /// A pull by index publishes as a pull by name does, so a child
        /// bound to this output reads what the parent computed. The flag
        /// is checked before the pull rather than after it: holding the
        /// value across the check cost the native rungs 6 percent.
        #[inline]
        fn pull_at(&mut self, index: usize) -> crate::ast::Value {
            if self.externs.broadcasts() {
                return self.pull_at_publishing(index);
            }
            self.pull_at_value(index)
        }

        /// `pull_at` under a descendant: the pull, then the publish.
        #[cold]
        #[inline(never)]
        fn pull_at_publishing(&mut self, index: usize) -> crate::ast::Value {
            let value = self.pull_at_value(index);
            let slot = self.resolved_outputs[index]
                .as_ref()
                .expect("resolved by the pull")
                .0;
            self.publish_slot(slot, &value);
            value
        }

        #[inline(always)]
        fn pull_at_value(&mut self, index: usize) -> crate::ast::Value {
            if self.resolved_outputs.len() <= index {
                self.resolved_outputs.resize(index + 1, None);
            }
            if self.resolved_outputs[index].is_none() {
                let name = self
                    .externs
                    .output_names()
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| {
                        panic!(
                            "no output at index {index}; this kernel declares {}",
                            self.externs.output_names().len()
                        )
                    });
                let slot = self.output_map[&name];
                let ty = self
                    .output_types
                    .get(&name)
                    .copied()
                    .unwrap_or(crate::ast::PortType::U64);
                let cone = self
                    .plan
                    .cones
                    .get(&name)
                    .map(|c| std::sync::Arc::<[usize]>::from(c.as_slice()));
                let can_fail = cone
                    .as_ref()
                    .is_some_and(|c| c.iter().any(|&i| self.step_can_fail(i)));
                self.resolved_outputs[index] = Some((slot, ty, cone, can_fail));
            }
            if self.drive.stale {
                self.begin_epoch();
            } else {
                self.refresh_cells();
                self.rearm_volatile();
            }
            let resolved = self.resolved_outputs[index]
                .as_ref()
                .expect("resolved above");
            let (slot, ty, can_fail) = (resolved.0, resolved.1, resolved.3);
            if let Some(order) = &resolved.2 {
                // Borrowed across the run rather than cloned: the order
                // lives behind an `Arc` this state holds, and running
                // steps never touches the resolved outputs.
                let order: *const [usize] = &**order;
                let order = unsafe { &*order };
                if can_fail {
                    self.run_steps(order);
                } else {
                    // No step of the cone can fail, so there is no
                    // failure to capture and attribute.
                    self.run_order(order);
                }
            }
            self.slot_value(slot, ty)
        }

        /// The plan for reading `outputs` together
        /// ([`ReadPlan`](crate::kernel::ReadPlan)): each one's slot and
        /// decode type, and the union of their cones as one step order.
        /// A cone lists its steps in step order, which is run order,
        /// so the sorted union is a run order with each step once.
        /// Whether a step of it can fail is worked out for both
        /// answers `step_can_fail_when` gives, so a read tests one flag.
        fn read_plan(&self, outputs: &[crate::kernel::OutputRef]) -> crate::kernel::ReadPlan {
            let names = self.externs.output_names();
            let mut steps: Vec<usize> = Vec::new();
            let planned = outputs
                .iter()
                .map(|output| {
                    let name = &names[output.index()];
                    if let Some(cone) = self.plan.cones.get(name) {
                        steps.extend_from_slice(cone);
                    }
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
            steps.sort_unstable();
            steps.dedup();
            let fallible = steps.iter().any(|&i| self.step_can_fail_when(i, false));
            let fallible_with_none = steps.iter().any(|&i| self.step_can_fail_when(i, true));
            crate::kernel::ReadPlan::over_steps(planned, steps, fallible, fallible_with_none)
        }

        /// Read a plan's outputs as one read: the round or the read
        /// begins once (a pending write, the cells, the volatile
        /// steps), the plan's one order runs, each step at most once,
        /// under one failure guard when a step of it can fail, and
        /// each output is decoded from its slot, published when a
        /// descendant is bound, and pushed in the plan's order.
        #[inline]
        fn read_planned(
            &mut self,
            plan: &crate::kernel::ReadPlan,
            into: &mut Vec<crate::ast::Value>,
        ) {
            into.clear();
            if self.drive.stale {
                self.begin_epoch();
            } else {
                self.refresh_cells();
                self.rearm_volatile();
            }
            let can_fail = if self.any_none {
                plan.fallible_with_none
            } else {
                plan.fallible
            };
            if can_fail {
                self.run_steps(&plan.steps);
            } else {
                self.run_order(&plan.steps);
            }
            let publishing = self.externs.broadcasts();
            for output in &plan.outputs {
                let value = self.slot_value(output.slot, output.port_type);
                if publishing {
                    self.publish_slot(output.slot, &value);
                }
                into.push(value);
            }
        }

        /// Publish the value at `slot` through its broadcast cell, if a
        /// descendant asked for one.
        ///
        /// Unchecked: the cell was made with the output's type
        /// (`output_cell_for`), and `value` is the output's slot read as
        /// that type by the pull that calls this.
        fn publish_slot(&self, slot: usize, value: &crate::ast::Value) {
            if let Some(cell) = self.externs.published_output(slot) {
                cell.publish_established(value.clone());
            }
        }

        /// A pull by name: the name is resolved to its output's index
        /// once, and the pull is then [`Self::pull_at`]'s, which keeps
        /// the output's slot, type and cone resolved, so a pull by name
        /// looks one name up and clones nothing. A name that is not a
        /// declared output is pulled by its cone, as it always was.
        #[inline]
        fn pull_named(&mut self, name: &str) -> crate::ast::Value {
            if self.output_positions.is_empty() {
                self.output_positions = self
                    .externs
                    .output_names()
                    .iter()
                    .enumerate()
                    .map(|(index, name)| (name.clone(), index))
                    .collect();
            }
            match self.output_positions.get(name) {
                Some(&index) => self.pull_at(index),
                None => self.pull_named_by_cone(name),
            }
        }

        /// A pull of `name` by its cone, for a name that is not a
        /// declared output. A name no output of the program has is the
        /// panic every engine raises for it.
        #[cold]
        #[inline(never)]
        fn pull_named_by_cone(&mut self, name: &str) -> crate::ast::Value {
            if !self.output_map.contains_key(name) {
                crate::kernel::unknown_output(name, self.externs.listed_outputs().to_vec());
            }
            if self.drive.stale {
                self.begin_epoch();
            } else {
                self.refresh_cells();
                self.rearm_volatile();
            }
            let plan = std::sync::Arc::clone(&self.plan);
            if let Some(order) = plan.cones.get(name) {
                self.run_steps(order);
            }
            let value = self.value_of(name);
            self.broadcast(name, &value);
            value
        }

        /// Publish a freshly computed output through its broadcast cell,
        /// if a descendant asked for one, so a child that bound its
        /// matching input slot to the same cell reads the new value
        /// (cross_fiber_invalidation.md §3.1, "broadcast outputs").
        ///
        /// A program nobody built a subscope under has no cells at all,
        /// and pays the emptiness check.
        #[inline]
        fn broadcast(&mut self, name: &str, value: &crate::ast::Value) {
            if !self.externs.broadcasts() {
                return;
            }
            if let Some(&slot) = self.output_map.get(name) {
                self.publish_slot(slot, value);
            }
        }

        /// The broadcast cell for a named output, created on the first
        /// ask. The interpreter seeds one per output at construction;
        /// a compiled kernel makes them only when a descendant binds to
        /// one, so a program with no subscope under it allocates none.
        ///
        /// Keyed by the output's slot, which is what `output_map`
        /// answers and what the buffer is indexed by, so the vector is
        /// as long as the buffer rather than as long as the output list.
        #[cold]
        #[inline(never)]
        fn output_cell_for(&self, name: &str) -> Option<crate::kernel::SharedCell> {
            let slot = *self.output_map.get(name)?;
            // The type the output's slot is read as, by `value_of` and
            // by every pull that publishes: the cell's type.
            let ty = self
                .output_types
                .get(name)
                .copied()
                .unwrap_or(crate::ast::PortType::U64);
            // An output that is not current starts the cell at `None`,
            // as on every engine, until the next pull publishes.
            let initial = if self.output_current(slot) {
                self.slot_value(slot, ty)
            } else {
                crate::ast::Value::None
            };
            Some(self.externs.output_cell(slot, ty, initial))
        }

        /// Whether the value at output `slot` is current: the step that
        /// writes it has run since the last write the kernel received
        /// and since the last publication to a cell it holds. This tier
        /// does not record which steps a write reaches until the round
        /// it begins, so any pending write, a coordinate put included,
        /// and any cell moved since its last refresh counts, and from
        /// then a step is current once it has run in the round. A
        /// compile-constant step is current for good, and a slot no
        /// step writes is an input's, current once no put is pending.
        fn output_current(&self, slot: usize) -> bool {
            let step = match self.slot_step.get(slot) {
                Some(Some(step)) => *step,
                _ => return !self.drive.put,
            };
            if self.constant_steps.contains(&step) {
                return true;
            }
            if self.drive.stale || self.externs.cells_dirty() || self.epoch == 0 {
                return false;
            }
            self.all_ran || self.ran[step] == self.epoch
        }

        #[inline]
        fn refresh_cells(&mut self) {
            if self.externs.cells_dirty() {
                self.externs.refresh_cells(&mut self.buffer);
                self.dirty_refreshed();
            }
        }

        /// Point every scratch-backed reference pair at the scratch
        /// entry that owns it (axiom S3). A core does this when it is
        /// built, so a pair names its entry before its step first
        /// writes it: empty until then, and never a null pointer. A
        /// step whose first evaluation answers `None` publishes
        /// nothing, and the mask that says so is cleared whole when the
        /// last `None` leaves the kernel (`refresh_any_none`); the pair
        /// such a slot is left holding is this one.
        fn publish_scratch_refs(&mut self) {
            for &(slot, idx) in &self.ref_scratch {
                let (p, l) = self.scratch[idx].ptr_len();
                self.buffer[slot] = p;
                self.buffer[slot + 1] = l;
            }
        }

        /// Every pair into storage this core owns, published again: a
        /// clone's scratch entries and stored extern values are its
        /// own, at other addresses than the original's.
        fn republish_refs(&mut self) {
            self.publish_scratch_refs();
            self.externs.seed(&mut self.buffer, None);
        }

        #[inline]
        fn run_steps(&mut self, order: &[usize]) {
            self.run_guarded(order, |core| core.run_order(order));
        }

        fn set_extern(
            &mut self,
            name: &str,
            value: crate::ast::Value,
        ) -> Result<usize, crate::kernel::WriteError> {
            let (slot, unset) = self.externs.set(name, value, &mut self.buffer)?;
            self.extern_written(slot, unset);
            Ok(slot)
        }

        fn set_extern_at(
            &mut self,
            index: usize,
            value: crate::ast::Value,
        ) -> Result<usize, crate::kernel::WriteError> {
            let (slot, unset) = self.externs.set_at(index, value, &mut self.buffer)?;
            self.extern_written(slot, unset);
            Ok(slot)
        }

        fn slot_value(&self, slot: usize, ty: crate::ast::PortType) -> crate::ast::Value {
            if self.none.get(slot).copied().unwrap_or(false) {
                return crate::ast::Value::None;
            }
            crate::compile::marshal::decode_output(&self.buffer, slot, ty)
        }

        fn value_of(&self, name: &str) -> crate::ast::Value {
            let Some(&slot) = self.output_map.get(name) else {
                crate::kernel::unknown_output(name, self.externs.listed_outputs().to_vec())
            };
            let ty = self
                .output_types
                .get(name)
                .copied()
                .unwrap_or(crate::ast::PortType::U64);
            self.slot_value(slot, ty)
        }
    };
}
pub(crate) use shared_core_methods;

/// The dirty-register plan of a compiled kernel: which steps each input
/// slot invalidates when it changes, and which steps each named output
/// needs. The evaluation loops consume only this, and provenance derives
/// it, so a narrower plan would need no change to the loops
/// (engines.md §3.1).
pub(crate) struct Invalidation {
    /// Per input slot (coordinates and externs alike), the steps that
    /// depend on it, transitively.
    pub(crate) input_dependents: Vec<Vec<usize>>,
    /// Per named output, the steps of its cone in evaluation order.
    pub(crate) cones: std::collections::HashMap<String, Vec<usize>>,
}

impl Invalidation {
    /// The plan provenance gives: every step downstream of an input is
    /// invalidated by it, and every step upstream of an output is in
    /// its cone. `inputs` and `outputs` are each step's slots;
    /// `output_slots` names the outputs.
    pub(crate) fn from_provenance(
        input_dependents: Vec<Vec<usize>>,
        step_inputs: &[&[usize]],
        step_outputs: &[&[usize]],
        output_slots: &std::collections::HashMap<String, usize>,
        total_slots: usize,
    ) -> Self {
        let step_count = step_inputs.len();
        let mut slot_step: Vec<Option<usize>> = vec![None; total_slots];
        for (i, outs) in step_outputs.iter().enumerate() {
            for &s in outs.iter() {
                slot_step[s] = Some(i);
            }
        }
        let cones = output_slots
            .iter()
            .map(|(name, &slot)| {
                let mut wanted = vec![false; step_count];
                let mut stack: Vec<usize> = slot_step[slot].into_iter().collect();
                while let Some(i) = stack.pop() {
                    if wanted[i] {
                        continue;
                    }
                    wanted[i] = true;
                    stack.extend(step_inputs[i].iter().filter_map(|&s| slot_step[s]));
                }
                (
                    name.clone(),
                    (0..step_count).filter(|&i| wanted[i]).collect(),
                )
            })
            .collect();
        Self {
            input_dependents,
            cones,
        }
    }

    /// The plan with the compile-constant steps `constants` (sorted)
    /// out of every cone. The build folds such a step and seeds its
    /// slots, and no run runs it again, so a pull of an output it
    /// reaches has nothing of it to test or run: a constant output's
    /// cone is empty, and a read of it runs no step and needs no
    /// failure guard, whatever the constant's type or the node that
    /// made it. No input reaches a constant step, so no input's
    /// dependents hold one.
    pub(crate) fn without_constants(mut self, constants: &[usize]) -> Self {
        if constants.is_empty() {
            return self;
        }
        for cone in self.cones.values_mut() {
            cone.retain(|i| constants.binary_search(i).is_err());
        }
        self
    }
}

/// Where each compiled step came from, for the failure path only
/// (engines.md §3.4). A step's panic is caught at the step
/// boundary and re-raised enriched exactly as the interpreter enriches
/// a node's: the node's name, the outputs it feeds, the program's
/// diagnostic context, and its input values decoded from the buffer
/// where the slot types allow. `sites` is indexed by program node:
/// the closure and pure-native kernels have one step per node, and
/// the hybrid kernel names the failing member of a segment through
/// its tracker slot.
#[derive(Default)]
pub(crate) struct Attribution {
    pub(crate) sites: Vec<NodeSite>,
    /// The program's diagnostic context (`PolydatProgram::context`).
    pub(crate) context: String,
}

/// One node's identity for the failure path.
pub(crate) struct NodeSite {
    /// The node's function.
    pub(crate) name: String,
    /// The declared outputs the node feeds, sorted.
    pub(crate) outputs: Vec<String>,
    /// The node as a failure names it: what the program wrote for it
    /// (`kernel::engines::failure_label`).
    pub(crate) shown: String,
    /// `(first slot, port type)` of every input port, in port order.
    pub(crate) inputs: Vec<(usize, crate::ast::PortType)>,
}

impl Attribution {
    /// The inputs of `step` as diagnostic text, from the buffer, each
    /// copied out and printed as the interpreter prints the same value:
    /// `None` where the mask says so, and the port type alone where the
    /// slot cannot be decoded, so the report itself never fails.
    fn inputs_of(&self, step: usize, buffer: &[u64], none: Option<&[bool]>) -> Vec<String> {
        let Some(site) = self.sites.get(step) else {
            return Vec::new();
        };
        let _quiet = crate::kernel::engines::EvalPanicCaptureGuard::arm();
        site.inputs
            .iter()
            .map(|&(slot, ty)| {
                if none.is_some_and(|m| m.get(slot).copied().unwrap_or(false)) {
                    return "None".to_string();
                }
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::kernel::engines::format_value_for_diag(&marshal::decode_output(
                        buffer, slot, ty,
                    ))
                }))
                .unwrap_or_else(|_| format!("{ty:?}"))
            })
            .collect()
    }

    /// Re-raise a step's panic enriched as the interpreter enriches a
    /// node's (`kernel::engines::enrich_panic`). `step` beyond the
    /// sites (native code that failed before naming a step) reports an
    /// unknown node, as the interpreter does for an index it lacks.
    #[cfg(feature = "jit")]
    pub(crate) fn reraise(
        &self,
        payload: Box<dyn std::any::Any + Send>,
        step: usize,
        buffer: &[u64],
        none: Option<&[bool]>,
    ) -> ! {
        crate::kernel::engines::reraise_enriched(self.describe_slots(payload, step, buffer, none))
    }

    /// The message [`Self::reraise`] raises, returned instead: a kernel
    /// that settles which of several failures a read reports builds
    /// each one's message when it fails, from the buffer as it is then.
    pub(crate) fn describe_slots(
        &self,
        payload: Box<dyn std::any::Any + Send>,
        step: usize,
        buffer: &[u64],
        none: Option<&[bool]>,
    ) -> String {
        let inputs = self.inputs_of(step, buffer, none);
        self.enriched(payload, step, &inputs)
    }

    /// [`Self::reraise`] for a node that was evaluated over typed
    /// values outside any buffer: `inputs` are the values it was called
    /// with, printed as the interpreter prints them. An interpreter
    /// cone uses it for a member it evaluates un-fused (engines.md
    /// §3.3).
    #[cfg(feature = "jit")]
    pub(crate) fn reraise_values(
        &self,
        payload: Box<dyn std::any::Any + Send>,
        step: usize,
        inputs: &[crate::ast::Value],
    ) -> ! {
        crate::kernel::engines::reraise_enriched(self.describe_values(payload, step, inputs))
    }

    /// The message [`Self::reraise_values`] raises, returned instead.
    /// The build-time constant fold uses it: a node it evaluates over
    /// typed values (`compile::fold`) and that fails there fails before
    /// any kernel exists, so it is an error the builder returns.
    pub(crate) fn describe_values(
        &self,
        payload: Box<dyn std::any::Any + Send>,
        step: usize,
        inputs: &[crate::ast::Value],
    ) -> String {
        let inputs: Vec<String> = inputs
            .iter()
            .map(crate::kernel::engines::format_value_for_diag)
            .collect();
        self.enriched(payload, step, &inputs)
    }

    /// The enriched message for a failure of `step`, whose inputs are
    /// already printed.
    fn enriched(
        &self,
        payload: Box<dyn std::any::Any + Send>,
        step: usize,
        inputs: &[String],
    ) -> String {
        crate::kernel::engines::note_failed_member(step);
        let shown = self
            .sites
            .get(step)
            .map(|s| s.shown.clone())
            .unwrap_or_else(|| format!("an unknown node #{step}"));
        crate::kernel::engines::enrich_panic(payload, &shown, &self.context, inputs)
    }
}

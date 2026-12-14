// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Hybrid kernel: per-node optimal compilation level.
//!
//! Splits the DAG into segments based on each node's compilation
//! capability. JIT-able nodes are batched into native code segments.
//! Non-JIT-able nodes run as Phase 2 closures. All segments share
//! the same flat u64 buffer.
//!
//! This is the "best of all worlds" kernel — no node pays more
//! overhead than it needs to.
//!
//! Three kernel types. They differ in what `put_coordinates` marks and
//! whether `eval_for_slot` consults the cone guard; the shared step
//! loop reads the mode's `use_clean` flag per step:
//!
//! | Type | Push (per-step skip) | Pull (cone guard) |
//! |------|---------------------|-------------------|
//! | `HybridKernelRaw` | — | — |
//! | `HybridKernelPull` | — | yes |
//! | `HybridKernelPushPull` | yes | yes |

use std::collections::HashMap;

use crate::ast::SlotShape;
use crate::ast::{CompiledU64Op, PolydatNode};
use crate::kernel::WireSource;

#[cfg(feature = "jit")]
use crate::compile::jit::{self, JitOp};

/// A step in the hybrid kernel: either JIT native code or a Phase 2 closure.
enum HybridStep {
    /// A batch of nodes compiled to native code via Cranelift.
    /// The function reads/writes directly to the shared buffer.
    #[cfg(feature = "jit")]
    Jit(JitSegment),
    /// A single node executed via its Phase 2 closure.
    Closure(ClosureStep),
}

#[cfg(feature = "jit")]
struct JitSegment {
    code_fn: crate::compile::jit::NativeFn,
    /// The finalized native code, shared by every kernel created from
    /// one program.
    _module: crate::compile::jit::JitCode,
    /// Whether the code calls a helper, and so runs under the longjmp
    /// catch; code with no call runs bare.
    fallible: bool,
    /// The slots the segment reads and writes, for cones and for the
    /// `None` check native code cannot make itself.
    input_slots: Vec<usize>,
    output_slots: Vec<usize>,
    /// The program nodes in the segment, in step order; the tracker
    /// slot names the one a failure belongs to.
    nodes: Vec<usize>,
    /// How the segment evaluates its members over typed values, one by
    /// one, in place of its native code: when a `None` is on one of its
    /// boundary inputs and a member takes `None` inputs itself
    /// (none_semantics.md Rule 2) or the `None` is one a step answered,
    /// and after its native code left at a member that answered `None`
    /// (`answers`). Absent for a segment of members that all propagate
    /// a `None` and that sees only an extern's, which answers `None` on
    /// every output without running.
    none_path: Option<crate::compile::none_path::SegmentPath>,
    /// A member's kit may answer `None` for present inputs. Its native
    /// code then leaves at that member and returns the member's
    /// position plus one; `none_path` evaluates the members after it.
    answers: bool,
    /// A boundary input may hold a `None` a step upstream answered: the
    /// segment reads its inputs' mask on every run.
    sees_answer: bool,
}

/// A native segment planned and not yet compiled: its place in the step
/// order and what its `JitSegment` will hold.
#[cfg(feature = "jit")]
struct PendingSegment {
    step: usize,
    batch: Vec<(JitOp, Vec<usize>, Vec<usize>)>,
    input_slots: Vec<usize>,
    output_slots: Vec<usize>,
    nodes: Vec<usize>,
    none_path: Option<crate::compile::none_path::SegmentPath>,
    answers: bool,
    sees_answer: bool,
}

impl HybridStep {
    fn input_slots(&self) -> &[usize] {
        match self {
            #[cfg(feature = "jit")]
            HybridStep::Jit(seg) => &seg.input_slots,
            HybridStep::Closure(cs) => &cs.input_slots,
        }
    }
    fn output_slots(&self) -> &[usize] {
        match self {
            #[cfg(feature = "jit")]
            HybridStep::Jit(seg) => &seg.output_slots,
            HybridStep::Closure(cs) => &cs.output_slots,
        }
    }
    /// A node of the step may answer `None` for inputs that all have a
    /// value: what the step answered is noted (`compile::note_answer`).
    fn answers(&self) -> bool {
        match self {
            #[cfg(feature = "jit")]
            HybridStep::Jit(seg) => seg.answers,
            HybridStep::Closure(cs) => cs.answers,
        }
    }
    /// The step's outputs may hold a `None` a step answered for present
    /// inputs: it may answer one, or an input may hold one.
    fn keeps_mask(&self) -> bool {
        match self {
            #[cfg(feature = "jit")]
            HybridStep::Jit(seg) => seg.answers || seg.sees_answer,
            HybridStep::Closure(cs) => cs.answers || cs.sees_answer,
        }
    }
    /// The program node a failure in this step belongs to: a closure's
    /// own, or the member native code named in the tracker slot.
    #[cfg_attr(not(feature = "jit"), allow(unused_variables))]
    fn failing_node(&self, buffer: &[u64], tracker: usize) -> usize {
        match self {
            #[cfg(feature = "jit")]
            HybridStep::Jit(seg) => seg
                .nodes
                .get(buffer[tracker] as usize)
                .copied()
                .unwrap_or(usize::MAX),
            HybridStep::Closure(cs) => cs.node,
        }
    }
}

/// A closure step's op: pure-scalar u64 closure, or a slot op
/// with kernel-owned scratch for typed-slice ports
/// (type_system_alignment.md §4, compiled_handles.md §3).
enum ClosureOp {
    U64(CompiledU64Op),
    Slot(crate::ast::CompiledSlotOp),
    /// A slot op that may answer `None` for present inputs: `false`
    /// when it does ([`crate::ast::SlotOp::MayAnswerNone`]).
    Maybe(crate::ast::CompiledSlotMaybeOp),
    /// A u64 op that may answer `None` for present inputs, with no
    /// scratch ([`crate::ast::PolydatNode::compiled_u64_maybe`]).
    U64Maybe(crate::ast::CompiledU64MaybeOp),
}

struct ClosureStep {
    op: ClosureOp,
    input_slots: Vec<usize>,
    output_slots: Vec<usize>,
    /// `[start, end)` into the kernel's scratch arena.
    scratch_range: (usize, usize),
    /// The node's evaluation over typed values, for a node that takes
    /// `None` inputs itself (none_semantics.md Rule 2), which runs it
    /// when one is present, or that may answer `None` and whose op
    /// cannot say so, which runs it always.
    none_path: Option<crate::compile::none_path::NonePath>,
    /// The node takes a `None` input itself.
    takes_none: bool,
    /// The node may answer `None` for present inputs, through its op
    /// ([`ClosureOp::Maybe`]) or, when the op cannot say so, through
    /// `none_path`, which the step then runs in place of its op.
    answers: bool,
    /// The node may answer `None` and its op cannot say so.
    answers_typed: bool,
    /// An input may hold a `None` a step upstream answered.
    sees_answer: bool,
    /// The program node, for the failure path.
    node: usize,
}

/// An output resolved for pulls by index: its slot, its type, its cone
/// order, and whether any step of that order can fail.
type ResolvedOutput = (
    usize,
    crate::ast::PortType,
    Option<std::sync::Arc<[usize]>>,
    bool,
);

/// Common fields shared by all hybrid kernel variants. A clone is a new
/// state of the same program: the steps and the nodes are shared,
/// everything else is the clone's own (engines.md §3.5), and
/// every pair in its buffer points into its own storage (axiom S3),
/// never into the state it was cloned from. Its per-cycle state, and the
/// struct itself, are in cache lines of their own
/// ([`Lines`](crate::kernel::lines::Lines)), so kernels on other threads
/// never share a line it writes.
#[repr(align(128))]
struct HybridCore {
    /// The engine this kernel runs, as it reports it: the tier and
    /// the provenance mode it was built with. State rather than a
    /// property of the type, so one kernel type can serve a tier
    /// that runs native code and one that runs none.
    engine: crate::compile::select::Engine,
    buffer: crate::kernel::lines::Lines<u64>,
    coord_count: usize,
    steps: std::sync::Arc<Vec<HybridStep>>,
    output_map: HashMap<String, usize>,
    gather_buf: crate::kernel::lines::Lines<u64>,
    scatter_buf: crate::kernel::lines::Lines<u64>,
    /// Kernel-owned vector storage; vector-producing ports'
    /// (ptr, len) slots view entries here (type_system_alignment.md
    /// §4, compiled_handles.md §3). The entries, which the steps
    /// rewrite per cycle, are in cache lines of their own.
    scratch: crate::kernel::lines::Lines<crate::ast::ScratchBuf>,
    /// Axiom S2: per-slot Ref2 mask — raw readers panic on these.
    ref_slots: Vec<bool>,
    /// Axiom S9(a): (first slot of a Ref pair → scratch index).
    ref_scratch: Vec<(usize, usize)>,
    /// Port type of each named output, for `get_value`.
    output_types: HashMap<String, crate::ast::PortType>,
    /// The extern inputs, written through at every set.
    externs: crate::compile::externs::Externs,
    /// The traversals the program declares (for_traversal.md), opened through the
    /// `Kernel` trait.
    traversals: std::sync::Arc<[crate::dsl::traversal::Traversal]>,
    /// Per declared output, its slot, type, and cone, resolved on the
    /// first index-keyed pull (`pull_at`, runtime_model.md §6).
    resolved_outputs: Vec<Option<ResolvedOutput>>,
    /// Per output name, its index among the declared outputs, found on
    /// the first pull by name: what a pull by name resolves its name
    /// through, once, before it takes the path of a pull by index.
    output_positions: std::collections::HashMap<String, usize>,
    /// Keep source nodes alive so JIT-baked pointers remain valid.
    nodes: std::sync::Arc<Vec<Box<dyn PolydatNode>>>,
    /// The coordinates set through the `Kernel` trait, pending
    /// evaluation; `stale` means a write happened since the last
    /// evaluation round.
    drive: crate::compile::Drive,
    /// Per slot: the slot holds `None` (none_semantics.md Rule 1).
    none: crate::kernel::lines::Lines<bool>,
    /// Per step: the evaluation round it last ran in, so a new round
    /// forgets every run without a scan.
    ran: crate::kernel::lines::Lines<u64>,
    /// The evaluation round: advanced by the first evaluation after a
    /// write, so a mode without per-step currency runs a step once per
    /// round rather than once per reader. Bookkeeping only: it wipes
    /// nothing, and every output stands until an input in its
    /// provenance is written. 0 is never a round.
    epoch: u64,
    /// Every step ran in the round: a full evaluation happened.
    all_ran: bool,
    /// Per step: its outputs are current for the inputs it depends on.
    /// Cleared through the plan when an input changes, whichever call
    /// changed it; never set for a volatile step.
    clean: crate::kernel::lines::Lines<bool>,
    /// Whether this kernel's provenance mode skips current steps.
    use_clean: bool,
    /// The dirty-register plan: what each input invalidates, what each
    /// output needs.
    plan: std::sync::Arc<crate::compile::Invalidation>,
    /// Per step: nondeterministic or downstream of one, never current.
    volatile: std::sync::Arc<[bool]>,
    /// Per step: skipped when current in every provenance mode. A side
    /// channel ([`crate::compile::is_side_channel`]), since a redundant
    /// run would be observed, and a compile-constant step, whose value
    /// the build folded through its nodes' `eval` and seeded
    /// (`compile::fold`), and which no run writes again.
    guarded: std::sync::Arc<[bool]>,
    /// Per slot: the step that writes it.
    slot_step: std::sync::Arc<[Option<usize>]>,
    /// Where each step came from, for the failure path (engines.md §3.4).
    sites: std::sync::Arc<crate::compile::Attribution>,
    /// The step running, for the failure path.
    cur_step: usize,
    /// The slot past the layout where a segment names the member it is
    /// in before calling a helper.
    tracker: usize,
    /// Every step, in order: what `eval` runs.
    all: std::sync::Arc<[usize]>,
    /// Per input slot, the steps an input change marks not current:
    /// the plan's dependents in a push mode; in a raw or pull-only
    /// mode, which never consult a pure step's currency, only the side
    /// channels among them (an optimization over the plan, not a change
    /// to it).
    dirty: std::sync::Arc<[Vec<usize>]>,
    /// An extern is unset, so any slot downstream of it may hold `None`
    /// (engines.md §3.3).
    any_none: bool,
    /// Per step: a node of it answered `None` for present inputs on
    /// its last run (`compile::note_answer`).
    answered: crate::kernel::lines::Lines<bool>,
    /// How many steps of `answered` hold `true`: while any does, or an
    /// extern is unset, or a step answers over typed values, the steps
    /// run under the mask; otherwise no slot holds `None`, and they run
    /// on the none-free path ([`HybridCore::masked`]).
    answered_count: usize,
    /// A closure step answers `None` over typed values, which writes
    /// the mask on every run: the steps always run under it.
    typed_answers: bool,
    /// Per slot: a step that may answer `None` for present inputs, or
    /// is downstream of one, writes it, so its bit stays when the last
    /// unset extern leaves while some step's answer is `None`. Empty
    /// when no step may answer one.
    kept_none: std::sync::Arc<[bool]>,
    /// The output slots of the compile-constant steps that answered
    /// `None` when the build folded them: what a kernel created from
    /// the program keeps in its mask, since those steps do not run
    /// again.
    folded_none: std::sync::Arc<[usize]>,
    /// The compile-constant steps that answered `None` when the build
    /// folded them, which `answered` holds for the kernel's life.
    folded_answered: std::sync::Arc<[usize]>,
    /// The steps that are never current, invalidated at every round.
    volatile_steps: std::sync::Arc<[usize]>,
    /// The compile-constant steps: run when the program was built, and
    /// current from then on in every kernel of it.
    constant_steps: std::sync::Arc<[usize]>,
}

impl Clone for HybridCore {
    fn clone(&self) -> Self {
        let mut core = HybridCore {
            engine: self.engine,
            buffer: self.buffer.clone(),
            coord_count: self.coord_count,
            steps: self.steps.clone(),
            output_map: self.output_map.clone(),
            gather_buf: self.gather_buf.clone(),
            scatter_buf: self.scatter_buf.clone(),
            scratch: self.scratch.clone(),
            ref_slots: self.ref_slots.clone(),
            ref_scratch: self.ref_scratch.clone(),
            output_types: self.output_types.clone(),
            externs: self.externs.clone(),
            traversals: self.traversals.clone(),
            resolved_outputs: self.resolved_outputs.clone(),
            output_positions: self.output_positions.clone(),
            nodes: self.nodes.clone(),
            drive: self.drive.clone(),
            none: self.none.clone(),
            ran: self.ran.clone(),
            epoch: self.epoch,
            all_ran: self.all_ran,
            clean: self.clean.clone(),
            use_clean: self.use_clean,
            plan: self.plan.clone(),
            volatile: self.volatile.clone(),
            guarded: self.guarded.clone(),
            slot_step: self.slot_step.clone(),
            sites: self.sites.clone(),
            cur_step: self.cur_step,
            tracker: self.tracker,
            all: self.all.clone(),
            dirty: self.dirty.clone(),
            any_none: self.any_none,
            answered: self.answered.clone(),
            answered_count: self.answered_count,
            typed_answers: self.typed_answers,
            kept_none: self.kept_none.clone(),
            folded_none: self.folded_none.clone(),
            folded_answered: self.folded_answered.clone(),
            volatile_steps: self.volatile_steps.clone(),
            constant_steps: self.constant_steps.clone(),
        };
        core.republish_refs();
        core
    }
}

impl HybridCore {
    crate::compile::shared_core_methods!();
}

impl HybridCore {
    /// Whether this kernel skips current steps, and with it which steps
    /// an input change marks: every dependent, or only the side
    /// channels when a pure step's currency is never consulted.
    fn set_use_clean(&mut self, on: bool) {
        self.use_clean = on;
        let guarded = std::sync::Arc::clone(&self.guarded);
        self.dirty = self
            .plan
            .input_dependents
            .iter()
            .map(|deps| {
                if on {
                    deps.clone()
                } else {
                    deps.iter().copied().filter(|&i| guarded[i]).collect()
                }
            })
            .collect::<Vec<_>>()
            .into();
    }

    /// The program's identity: the step list, which every kernel created
    /// from the program and every fork shares, and no other program has.
    fn program_identity(&self) -> usize {
        std::sync::Arc::as_ptr(&self.steps) as *const () as usize
    }

    /// Whether step `i` can fail: a closure runs a node's Rust body,
    /// which may panic, and a native segment can fail when it calls a
    /// helper (`JitCode::fallible`), or, while some slot may hold
    /// `None` (an extern is unset, or the segment sees a `None` a step
    /// answered), when it has a typed evaluation, which runs its
    /// members' Rust bodies.
    #[inline]
    fn step_can_fail(&self, i: usize) -> bool {
        self.step_can_fail_when(i, self.any_none)
    }

    /// [`Self::step_can_fail`] with the presence of a `None` given
    /// (`any_none`: some slot holds one) and not read from the kernel
    /// as it is now: a plan made once for many reads asks both ways.
    #[inline]
    fn step_can_fail_when(&self, i: usize, any_none: bool) -> bool {
        // Without native code there is no segment, and `any_none` has
        // nothing to decide.
        #[cfg(not(feature = "jit"))]
        let _ = any_none;
        match &self.steps[i] {
            #[cfg(feature = "jit")]
            HybridStep::Jit(seg) => {
                seg.fallible || ((any_none || seg.sees_answer) && seg.none_path.is_some())
            }
            _ => true,
        }
    }

    /// A `None` entered the kernel or the last one left it. Whether a
    /// segment with a typed evaluation can fail depends on which
    /// ([`Self::step_can_fail`]), and a resolved output caches that for
    /// its cone, so each resolved output's answer is computed again.
    fn none_presence_changed(&mut self) {
        for index in 0..self.resolved_outputs.len() {
            let Some((_, _, Some(cone), _)) = &self.resolved_outputs[index] else {
                continue;
            };
            let can_fail = cone.iter().any(|&i| self.step_can_fail(i));
            if let Some(resolved) = &mut self.resolved_outputs[index] {
                resolved.3 = can_fail;
            }
        }
    }

    /// The program node the step now running belongs to, for the
    /// failure path (engines.md §3.4). A step here can be a run of native code over
    /// several nodes, so the tracker slot names the member. Read by
    /// `run_guarded`.
    #[inline]
    fn failing_node(&self) -> usize {
        self.steps[self.cur_step].failing_node(&self.buffer, self.tracker)
    }

    /// The slots step `i` reads, for the failure path
    /// (`settle_failure`).
    fn step_input_slots(&self, i: usize) -> &[usize] {
        self.steps[i].input_slots()
    }

    /// The slots step `i` writes, for the failure path.
    fn step_output_slots(&self, i: usize) -> &[usize] {
        self.steps[i].output_slots()
    }

    /// The first program node of step `i` in the canonical order, for
    /// the failure path: a closure's own node, or a segment's first
    /// member.
    fn step_first_node(&self, i: usize) -> usize {
        match &self.steps[i] {
            #[cfg(feature = "jit")]
            HybridStep::Jit(seg) => seg.nodes.iter().copied().min().unwrap_or(usize::MAX),
            HybridStep::Closure(cs) => cs.node,
        }
    }

    /// The steps of `order` that have not run in the round, in order:
    /// under the mask while a slot may hold `None` ([`Self::masked`]),
    /// and on the none-free path otherwise, chosen once for the order
    /// rather than per step.
    #[inline]
    fn run_order(&mut self, order: &[usize]) {
        if self.masked() {
            self.run_order_masked(order);
        } else {
            self.run_order_in::<false>(order);
        }
    }

    /// [`Self::run_order`] under the mask, out of line: the none-free
    /// loop, which every kernel with no `None` in it runs, holds
    /// nothing for it.
    #[inline(never)]
    fn run_order_masked(&mut self, order: &[usize]) {
        self.run_order_in::<true>(order);
    }

    /// [`Self::run_order`] with every step under the mask (`MASKED`) or
    /// on the none-free path. On the none-free path a step that answers
    /// `None` puts the first `None` in the kernel, and the steps after
    /// it in `order` run under the mask.
    #[inline(always)]
    fn run_order_in<const MASKED: bool>(&mut self, order: &[usize]) {
        let steps = &self.steps;
        for &i in order {
            if self.all_ran || self.ran[i] == self.epoch {
                continue;
            }
            let never = self.volatile[i];
            if (self.use_clean || self.guarded[i]) && self.clean[i] && !never {
                self.ran[i] = self.epoch;
                continue;
            }
            self.cur_step = i;
            let answer = run_hybrid_step::<MASKED>(
                &steps[i],
                &self.nodes,
                &mut self.buffer,
                &mut self.none,
                &mut self.gather_buf,
                &mut self.scatter_buf,
                &mut self.scratch,
            );
            self.ran[i] = self.epoch;
            self.clean[i] = !never;
            if MASKED {
                if steps[i].answers() {
                    crate::compile::note_answer(
                        &mut self.answered,
                        &mut self.answered_count,
                        &mut self.none,
                        self.any_none,
                        i,
                        answer,
                    );
                }
            } else if answer == Some(true) {
                self.answered_none(i);
                return self.run_order_masked(order);
            }
        }
    }

    /// Step `i` answered `None` on the none-free path, and put its bits
    /// in the mask: the answer is noted, so the kernel runs under the
    /// mask from here on, until no step's answer is `None`.
    #[cold]
    #[inline(never)]
    fn answered_none(&mut self, i: usize) {
        crate::compile::note_answer(
            &mut self.answered,
            &mut self.answered_count,
            &mut self.none,
            self.any_none,
            i,
            Some(true),
        );
    }

    /// Whether the steps run under the mask: an extern is unset, a
    /// step's last answer is `None`, or a step answers over typed
    /// values. Otherwise no slot holds `None`.
    #[inline(always)]
    fn masked(&self) -> bool {
        self.any_none | (self.answered_count != 0) | self.typed_answers
    }

    /// Every step, in order, in a round just begun, in a mode without
    /// per-step skipping and with no slot holding `None`: the same
    /// steps the general loop would run, without the bookkeeping a
    /// partial round needs. A current side channel is still skipped,
    /// since its run is observed, and so is a folded constant, which is
    /// current for good. A step that answers `None` puts the
    /// first `None` in the kernel, and the steps after it run under the
    /// mask.
    #[inline]
    fn run_fresh(&mut self) {
        let steps = &self.steps;
        for (i, step) in steps.iter().enumerate() {
            if self.guarded[i] {
                let never = self.volatile[i];
                if self.clean[i] && !never {
                    continue;
                }
                self.cur_step = i;
                let answer = run_hybrid_step::<false>(
                    step,
                    &self.nodes,
                    &mut self.buffer,
                    &mut self.none,
                    &mut self.gather_buf,
                    &mut self.scatter_buf,
                    &mut self.scratch,
                );
                // Current once it has run: a side channel that fails
                // stays not current and runs again at the next read
                // (engines.md §3.5).
                self.clean[i] = !never;
                if answer == Some(true) {
                    return self.fresh_answered_none(i);
                }
            } else {
                self.cur_step = i;
                let answer = run_hybrid_step::<false>(
                    step,
                    &self.nodes,
                    &mut self.buffer,
                    &mut self.none,
                    &mut self.gather_buf,
                    &mut self.scatter_buf,
                    &mut self.scratch,
                );
                if answer == Some(true) {
                    return self.fresh_answered_none(i);
                }
            }
        }
        self.all_ran = true;
    }

    /// Step `i` answered `None` in [`Self::run_fresh`]: the steps up to
    /// it have run in the round, and the rest run under the mask.
    #[cold]
    #[inline(never)]
    fn fresh_answered_none(&mut self, i: usize) {
        for j in 0..=i {
            self.ran[j] = self.epoch;
        }
        self.answered_none(i);
        let all = std::sync::Arc::clone(&self.all);
        self.run_order_masked(&all);
        self.all_ran = true;
    }

    /// The native segments and the closure steps.
    fn plan(&self) -> crate::EnginePlan {
        let (native_segments, closure_steps) = self.engine_counts();
        crate::EnginePlan {
            native_segments,
            closure_steps,
            interpreted_nodes: 0,
        }
    }
}

/// The region description of a kernel whose steps are `groups`, in step
/// order, over the nodes `attribution` names, with `not_native` saying
/// per node why it runs as a closure.
fn described(
    attribution: &crate::compile::Attribution,
    groups: &[(crate::RegionKind, Vec<usize>)],
    not_native: &[Option<crate::NotNative>],
) -> crate::EngineRegions {
    let nodes: Vec<(String, Vec<String>)> = attribution
        .sites
        .iter()
        .map(|site| (site.name.clone(), site.outputs.clone()))
        .collect();
    let outputs = attribution
        .sites
        .iter()
        .enumerate()
        .flat_map(|(node, site)| site.outputs.iter().map(move |name| (name.clone(), node)));
    crate::EngineRegions::assemble(&nodes, groups, not_native, outputs)
}

/// Everything the evaluation loops once did, kept for the raw kernel's
/// `eval`, which evaluates every step in a new round.
#[inline]
fn eval_all_hybrid_steps(core: &mut HybridCore) {
    core.drive.stale = true;
    core.eval_all();
}

// ═══════════════════════════════════════════════════════════════
// Raw: no provenance, no cone guard. Eval runs all steps.
// ═══════════════════════════════════════════════════════════════

impl HybridCore {
    /// How many steps run as native segments and how many as closures:
    /// what the per-node engine choice decided for this graph.
    fn engine_counts(&self) -> (usize, usize) {
        let closures = self
            .steps
            .iter()
            .filter(|s| matches!(s, HybridStep::Closure(_)))
            .count();
        (self.steps.len() - closures, closures)
    }
}

/// Hybrid kernel with no provenance tracking.
///
/// Every `eval()` call runs all steps unconditionally. Useful as a
/// baseline and for graphs where inputs change on every evaluation.
#[derive(Clone)]
pub struct HybridKernelRaw {
    core: HybridCore,
}

impl HybridKernelRaw {
    crate::compile::kernel_accessors!();
    /// The `Kernel` trait put a coordinate. This kernel keeps no
    /// pull-side guard, so there is nothing to note.
    #[inline]
    fn note_put(&mut self) {}

    /// The slot surface put the coordinate at `slot`. This kernel keeps
    /// no changed-input mask, so there is nothing to note.
    #[inline]
    fn note_slot_put(&mut self, _slot: usize) {}

    /// Evaluate all hybrid steps unconditionally, a put of each
    /// coordinate `coords` reaches: a new round.
    #[inline]
    pub fn eval_coords(&mut self, coords: &[u64]) {
        self.put_slot_coords(coords);
        eval_all_hybrid_steps(&mut self.core);
    }

    /// Write an extern by name, whatever its kind: the typed write under
    /// the const guard of `set_input`. Every run evaluates everything,
    /// so it takes effect at the next run.
    fn write_extern(
        &mut self,
        name: &str,
        value: crate::ast::Value,
    ) -> Result<(), crate::kernel::WriteError> {
        self.core.set_extern(name, value).map(|_| ())
    }

    /// [`Self::write_extern`] by input index.
    fn write_extern_at(
        &mut self,
        index: usize,
        value: crate::ast::Value,
    ) -> Result<(), crate::kernel::WriteError> {
        self.core.set_extern_at(index, value).map(|_| ())
    }

    /// Eval all steps and return the value at `slot`.
    #[inline]
    pub(crate) fn eval_for_slot(&mut self, coords: &[u64], slot: usize) -> u64 {
        self.core.guard_ref_slot(slot);
        self.eval_coords(coords);
        self.core.buffer[slot]
    }

    /// The number of native segments and of closure steps in this
    /// kernel, in that order: what the per-node engine choice decided.
    pub fn engine_counts(&self) -> (usize, usize) {
        self.core.engine_counts()
    }
}

// ═══════════════════════════════════════════════════════════════
// Pull: cone guard only, no per-step skip.
// The slot surface's puts join changed_mask. eval_for_slot checks
// the cone, then runs ALL steps if a put reaches it.
// ═══════════════════════════════════════════════════════════════

/// Hybrid kernel with pull-side cone guard.
///
/// `eval_for_slot()` checks whether the output's transitive input
/// cone changed before running steps. If nothing in the cone changed,
/// the cached value is returned without re-evaluation.
#[derive(Clone)]
pub struct HybridKernelPull {
    core: HybridCore,
    slot_provenance: Vec<crate::kernel::ProvMask>,
    /// The coordinates the slot surface put since the last evaluation
    /// of every step: what the cone guard of `eval_for_slot` tests a
    /// slot's provenance against.
    changed_mask: crate::kernel::ProvMask,
    /// Something the mask does not hold changed since the last
    /// evaluation of every step: an extern, a coordinate the `Kernel`
    /// trait put, or nothing evaluated yet. The next guarded
    /// evaluation runs whatever the mask says.
    force_run: bool,
}

impl HybridKernelPull {
    crate::compile::kernel_accessors!();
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

    /// Every step ran: nothing is changed since.
    #[inline]
    fn evaluated(&mut self) {
        self.changed_mask.clear();
        self.force_run = false;
    }

    /// Evaluate all steps (no cone guard), a put of each coordinate
    /// `coords` reaches: a new round.
    #[inline]
    pub fn eval_coords(&mut self, coords: &[u64]) {
        self.put_slot_coords(coords);
        eval_all_hybrid_steps(&mut self.core);
        self.evaluated();
    }

    /// Cone guard: if no input in the output's provenance changed
    /// since every step last ran, the slot is current and nothing
    /// runs. Otherwise run ALL steps (no per-step skip).
    #[inline]
    pub(crate) fn eval_for_slot(&mut self, coords: &[u64], slot: usize) -> u64 {
        self.core.guard_ref_slot(slot);
        self.put_slot_coords(coords);
        if !self.force_run
            && slot < self.slot_provenance.len()
            && !self.slot_provenance[slot].intersects(&self.changed_mask)
        {
            return self.core.buffer[slot];
        }
        eval_all_hybrid_steps(&mut self.core);
        self.evaluated();
        self.core.buffer[slot]
    }

    /// Write an extern by name, whatever its kind: the typed write under
    /// the const guard of `set_input`. Every kind is written through at
    /// once, and the next guarded run runs whatever the mask says.
    fn write_extern(
        &mut self,
        name: &str,
        value: crate::ast::Value,
    ) -> Result<(), crate::kernel::WriteError> {
        self.core.set_extern(name, value)?;
        self.force_run = true;
        Ok(())
    }

    /// [`Self::write_extern`] by input index.
    fn write_extern_at(
        &mut self,
        index: usize,
        value: crate::ast::Value,
    ) -> Result<(), crate::kernel::WriteError> {
        self.core.set_extern_at(index, value)?;
        self.force_run = true;
        Ok(())
    }

    /// The number of native segments and of closure steps in this
    /// kernel, in that order: what the per-node engine choice decided.
    pub fn engine_counts(&self) -> (usize, usize) {
        self.core.engine_counts()
    }
}

// ═══════════════════════════════════════════════════════════════
// PushPull: push-side per-step skip + pull-side cone guard.
// Full optimization — the production default.
// ═══════════════════════════════════════════════════════════════

/// Hybrid kernel with both push-side per-step skip and pull-side cone guard.
///
/// Push side: `put_coordinates()` marks only steps that depend on changed inputs
/// as dirty; clean steps are skipped during `eval()`.
///
/// Pull side: `eval_for_slot()` first checks whether the output's cone of
/// influence changed at all. If not, the cached value is returned without
/// entering the eval loop.
#[derive(Clone)]
pub struct HybridKernelPushPull {
    core: HybridCore,
    slot_provenance: Vec<crate::kernel::ProvMask>,
    /// The coordinates the slot surface put since the last evaluation
    /// of every step: what the cone guard of `eval_for_slot` tests a
    /// slot's provenance against.
    changed_mask: crate::kernel::ProvMask,
    /// Something the mask does not hold changed since the last
    /// evaluation of every step: an extern, a coordinate the `Kernel`
    /// trait put, or nothing evaluated yet. The next guarded
    /// evaluation runs whatever the mask says.
    force_run: bool,
}

impl HybridKernelPushPull {
    crate::compile::kernel_accessors!();
    /// Write an extern by name, whatever its kind: the typed write under
    /// the const guard of `set_input`. Every kind is written through at
    /// once. Every step downstream of the extern reruns, and the next
    /// guarded evaluation runs whatever the mask says.
    fn write_extern(
        &mut self,
        name: &str,
        value: crate::ast::Value,
    ) -> Result<(), crate::kernel::WriteError> {
        self.core.set_extern(name, value)?;
        self.force_run = true;
        Ok(())
    }

    /// [`Self::write_extern`] by input index.
    fn write_extern_at(
        &mut self,
        index: usize,
        value: crate::ast::Value,
    ) -> Result<(), crate::kernel::WriteError> {
        self.core.set_extern_at(index, value)?;
        self.force_run = true;
        Ok(())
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

    /// Every step ran: nothing is changed since.
    #[inline]
    fn evaluated(&mut self) {
        self.changed_mask.clear();
        self.force_run = false;
    }

    /// Evaluate with push-side step skip (no cone guard), a put of
    /// each coordinate `coords` reaches: a new round.
    #[inline]
    pub fn eval_coords(&mut self, coords: &[u64]) {
        self.put_slot_coords(coords);
        self.core.drive.stale = true;
        self.core.eval_all();
        self.evaluated();
    }

    /// Cone guard + push-side skip: the full optimization.
    #[inline]
    pub(crate) fn eval_for_slot(&mut self, coords: &[u64], slot: usize) -> u64 {
        self.core.guard_ref_slot(slot);
        self.put_slot_coords(coords);
        if !self.force_run
            && slot < self.slot_provenance.len()
            && !self.slot_provenance[slot].intersects(&self.changed_mask)
        {
            return self.core.buffer[slot];
        }
        self.core.drive.stale = true;
        self.core.eval_all();
        self.evaluated();
        self.core.buffer[slot]
    }

    /// The number of native segments and of closure steps in this
    /// kernel, in that order: what the per-node engine choice decided.
    pub fn engine_counts(&self) -> (usize, usize) {
        self.core.engine_counts()
    }
}

/// Type alias for the default hybrid kernel (PushPull — full optimization).
///
/// The assembler's `compile_hybrid` returns this alias. Rename uses to
/// the concrete type if different optimization trade-offs are needed.
pub type HybridKernel = HybridKernelPushPull;

/// Flattened slot list for one node's wire inputs under per-port
/// widths (type_system_alignment.md §6): every source
/// contributes `slot_width` consecutive slots.
fn flatten_input_slots(
    wiring: &[Vec<WireSource>],
    nodes: &[Box<dyn PolydatNode>],
    node_idx: usize,
    port_offsets: &[Vec<usize>],
    input_starts: &[usize],
    input_widths: &[usize],
) -> Vec<usize> {
    let mut slots = Vec::new();
    for source in &wiring[node_idx] {
        let (start, w) = match source {
            WireSource::Input(c) => (
                input_starts.get(*c).copied().unwrap_or(*c),
                input_widths.get(*c).copied().unwrap_or(1),
            ),
            WireSource::NodeOutput(u, p) => (
                port_offsets[*u][*p],
                nodes[*u].meta().outs[*p].typ.slot_width(),
            ),
        };
        slots.extend(start..start + w);
    }
    slots
}

/// First slot of each Ref2-colored output port of one node, in
/// port order (axiom S3 pairing with CompiledSlotKit scratch).
fn flatten_ref_output_starts(
    nodes: &[Box<dyn PolydatNode>],
    node_idx: usize,
    port_offsets: &[Vec<usize>],
) -> Vec<usize> {
    nodes[node_idx]
        .meta()
        .outs
        .iter()
        .enumerate()
        .filter(|(_, out)| out.typ.slot_color() == crate::ast::SlotColor::Ref2)
        .map(|(p, _)| port_offsets[node_idx][p])
        .collect()
}

/// Flattened slot list for one node's outputs.
fn flatten_output_slots(
    nodes: &[Box<dyn PolydatNode>],
    node_idx: usize,
    port_offsets: &[Vec<usize>],
) -> Vec<usize> {
    let mut slots = Vec::new();
    for (p, out) in nodes[node_idx].meta().outs.iter().enumerate() {
        let start = port_offsets[node_idx][p];
        slots.extend(start..start + out.typ.slot_width());
    }
    slots
}

/// Build a hybrid kernel from resolved DAG data.
///
/// Each node is classified: if it can be JIT-compiled, it goes into
/// a JIT segment. If not, it becomes a closure step. Adjacent JIT-able
/// nodes are batched into a single JIT segment for efficiency.
///
/// A node this engine cannot lay out, as a refusal naming the engine.
/// Distinct from the fold failure a built kernel can still report,
/// which is the program's and not this engine's
/// ([`KernelError::ConstantFold`](crate::KernelError::ConstantFold)).
fn refused(reason: String) -> crate::KernelError {
    crate::KernelError::Refused {
        engine: crate::compile::select::Engine::Native(crate::compile::select::Provenance::Auto),
        reason,
    }
}

/// Returns a `HybridKernelPushPull` (the production default).
#[cfg(feature = "jit")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_hybrid(
    nodes: Vec<Box<dyn PolydatNode>>,
    wiring: &[Vec<WireSource>],
    coord_count: usize,
    total_slots: usize,
    port_offsets: &[Vec<usize>],
    input_starts: &[usize],
    input_widths: &[usize],
    output_map: HashMap<String, usize>,
    ref_slots: Vec<bool>,
    input_types: &[crate::ast::PortType],
    mut externs: crate::compile::externs::Externs,
    constant: Vec<bool>,
    volatile: Vec<bool>,
    attribution: std::sync::Arc<crate::compile::Attribution>,
    folds: crate::compile::fold::FoldSites,
) -> Result<HybridKernelPushPull, crate::KernelError> {
    // The kernel owns the nodes from its build on: the fold may
    // evaluate one over typed values, and native code holds pointers
    // into them. Everything before that borrows them.
    let owned_nodes = nodes;
    let nodes: &[Box<dyn PolydatNode>] = &owned_nodes;
    // A native segment's place is taken in step order and filled once
    // every segment is compiled, all of them into one module.
    let mut steps: Vec<Option<HybridStep>> = Vec::new();
    let mut pending: Vec<PendingSegment> = Vec::new();
    let mut scratch: Vec<crate::ast::ScratchBuf> = Vec::new();
    let mut ref_scratch: Vec<(usize, usize)> = Vec::new();
    let mut max_inputs = 0usize;
    let mut max_outputs = 0usize;
    let graph = GraphView {
        nodes,
        wiring,
        port_offsets,
        input_types,
    };

    // Classify each node
    let classifications: Vec<(JitOp, Vec<usize>, Vec<usize>)> = nodes
        .iter()
        .enumerate()
        .map(|(node_idx, node)| {
            // Classified with the wire types known (compiled_handles.md §6), as
            // cones and pure-P3 layouts are: a variadic node whose
            // wires its helper cannot decode falls back to its closure.
            let jit_op = jit::classify_node_typed(node.as_ref(), &graph.wire_types(node_idx));

            let input_slots = flatten_input_slots(
                wiring,
                nodes,
                node_idx,
                port_offsets,
                input_starts,
                input_widths,
            );
            let output_slots = flatten_output_slots(nodes, node_idx, port_offsets);

            max_inputs = max_inputs.max(input_slots.len());
            max_outputs = max_outputs.max(output_slots.len());

            (jit_op, input_slots, output_slots)
        })
        .collect();
    // A node that would produce a value from a `None` (`to_json` keeps
    // going, a `printf` with an `Option` arg writes its own text) runs
    // as a closure when a `None` can reach it as the program is built:
    // native code cannot carry one. It joins a segment when every input
    // comes from inside or from a source that always has a value
    // (`none_rule_admits`), and that segment evaluates its members over
    // typed values if a host later clears an extern upstream of it
    // (`segment_none_path`). The cone planner admits by the same rule.
    let mut classifications = classifications;
    let mut eligible = vec![false; nodes.len()];
    // Why each node that runs as a closure does
    // ([`Kernel::regions`](crate::Kernel::regions)).
    let mut not_native: Vec<Option<crate::NotNative>> = vec![None; nodes.len()];
    for (node_idx, node) in nodes.iter().enumerate() {
        if matches!(classifications[node_idx].0, JitOp::Fallback) {
            not_native[node_idx] = Some(crate::NotNative::NoNativeForm);
            continue;
        }
        // A node that may answer `None` for present inputs joins native
        // code through a kit that says so: the code leaves the segment
        // at it, and the segment's typed evaluation goes on from there.
        // One whose native form cannot say so runs as a closure step,
        // which evaluates it over typed values.
        if node.may_answer_none() && !classifications[node_idx].0.says_none() {
            classifications[node_idx].0 = JitOp::Fallback;
            not_native[node_idx] = Some(crate::NotNative::AnswersNone);
            continue;
        }
        if !crate::compile::none_rule_admits(
            node.as_ref(),
            &wiring[node_idx],
            &eligible,
            nodes,
            externs.coordinate_count(),
        ) {
            classifications[node_idx].0 = JitOp::Fallback;
            not_native[node_idx] = Some(crate::NotNative::ConsumesNone);
            continue;
        }
        eligible[node_idx] = true;
    }
    // A node downstream of an extern with no value runs as a closure
    // too. This is the narrower case, the extern already unset at
    // build, and it keeps the `None` out of segments downstream, where
    // the boundary guard would otherwise be the only thing catching it.
    let unset = externs.unset_slots();
    if !unset.is_empty() {
        let mut tainted = vec![false; nodes.len()];
        for node_idx in 0..nodes.len() {
            tainted[node_idx] = wiring[node_idx].iter().any(|src| match src {
                WireSource::Input(c) => unset.contains(&input_starts[*c]),
                WireSource::NodeOutput(j, _) => tainted[*j],
            });
            if tainted[node_idx] {
                if !matches!(classifications[node_idx].0, JitOp::Fallback) {
                    not_native[node_idx] = Some(crate::NotNative::ReadsUnsetExtern);
                }
                classifications[node_idx].0 = JitOp::Fallback;
            }
        }
    }

    // Per node, the step it runs in: its own closure step or its segment.
    let mut node_step = vec![usize::MAX; nodes.len()];
    // The step order: every compile-constant node first, then the rest
    // in the graph's order. A constant depends on constants alone, so
    // hoisting them keeps every dependency ahead of its consumer, and
    // it keeps the cycle-time nodes contiguous: a literal between two
    // cycle-time statements does not cut a segment in two, which would
    // make each piece pay the segment's catch and step bookkeeping.
    let order: Vec<usize> = (0..nodes.len())
        .filter(|&k| constant[k])
        .chain((0..nodes.len()).filter(|&k| !constant[k]))
        .collect();
    let mut rank = vec![0usize; nodes.len()];
    for (pos, &k) in order.iter().enumerate() {
        rank[k] = pos;
    }
    // Segments are the fusion units (engines.md §8, compile::fusion_units):
    // connected, convex groups of native nodes, so two chains that share
    // nothing are two segments and a pull runs only its own. Nodes fuse
    // within one lifecycle: a segment is folded at build only if every
    // member is compile-constant, and a volatile node never joins pure
    // ones (the segment would be never current and rerun them at every
    // round). A side channel never joins any other node (it would fire
    // whenever the segment ran, rather than when its own inputs changed).
    // A node that reads an extern a host can clear never joins one that
    // does not depend on it: a `None` on a segment's boundary makes every
    // output of the segment `None`, and it must reach only the outputs
    // that depend on the extern.
    let is_side = |k: usize| crate::compile::is_side_channel(nodes[k].as_ref());
    let preds: Vec<Vec<usize>> = wiring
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
    let inputs_read: Vec<Vec<usize>> = wiring
        .iter()
        .map(|w| {
            w.iter()
                .filter_map(|src| match src {
                    WireSource::Input(c) => Some(*c),
                    WireSource::NodeOutput(..) => None,
                })
                .collect()
        })
        .collect();
    let fusible: Vec<bool> = (0..nodes.len())
        .map(|k| !matches!(classifications[k].0, JitOp::Fallback) && !is_side(k))
        .collect();
    let class: Vec<u64> = (0..nodes.len())
        .map(|k| constant[k] as u64 | (volatile[k] as u64) << 1)
        .collect();
    let unset_read = externs.unset_read_slots();
    let reads: Vec<Vec<usize>> = inputs_read
        .iter()
        .map(|ins| {
            ins.iter()
                .map(|&c| input_starts[c])
                .filter(|s| unset_read.binary_search(s).is_ok())
                .collect()
        })
        .collect();
    let class = crate::compile::fusion_units::refine_by_externs(&preds, &reads, &class);
    let plan = crate::compile::fusion_units::plan_units(
        &preds,
        &inputs_read,
        &fusible,
        &class,
        &rank,
        &|c| c & 1 == 1,
        &constant,
        &classifications
            .iter()
            .map(|(op, _, _)| op.cannot_fail())
            .collect::<Vec<_>>(),
    );
    // The regions, in step order.
    let mut groups: Vec<(crate::RegionKind, Vec<usize>)> = Vec::new();
    // Per slot: the step that writes it keeps the mask, because it may
    // answer `None` for present inputs or reads a slot such a step
    // wrote. Filled in step order, which is topological.
    let mut kept = vec![false; total_slots];
    for members in plan.units {
        let i = members[0];
        groups.push((
            if matches!(classifications[i].0, JitOp::Fallback) {
                crate::RegionKind::ClosureStep
            } else {
                crate::RegionKind::NativeSegment
            },
            members.clone(),
        ));
        if matches!(classifications[i].0, JitOp::Fallback) {
            // This node needs a closure — scalar u64 op preferred,
            // slot op for slice-bearing nodes (type_system_alignment.md
            // §4, compiled_handles.md §3).
            let (_, ref input_slots, ref output_slots) = classifications[i];
            let step = closure_step_for(
                &graph,
                i,
                input_slots.clone(),
                output_slots.clone(),
                &kept,
                &mut scratch,
                &mut ref_scratch,
            )?;
            if step.answers || step.sees_answer {
                for &s in &step.output_slots {
                    kept[s] = true;
                }
            }
            node_step[i] = steps.len();
            steps.push(Some(HybridStep::Closure(step)));
        } else {
            // Each step's scratch entries are placed in the kernel's
            // scratch (axiom S3), and its reference outputs recorded
            // for the validator (S9(a)).
            let mut member_pairs: Vec<Vec<(usize, usize)>> = Vec::with_capacity(members.len());
            for &k in &members {
                let base = scratch.len();
                classifications[k].0.place_scratch(base);
                let elems = classifications[k].0.scratch_elems().to_vec();
                let pairs = crate::compile::assembly::scratch_pairs(
                    &nodes[k].meta().name,
                    &flatten_ref_output_starts(nodes, k, port_offsets),
                    &elems,
                    base,
                );
                ref_scratch.extend(pairs.iter().copied());
                member_pairs.push(pairs);
                scratch.extend(elems.iter().map(|e| crate::ast::ScratchBuf::new(*e)));
            }
            // One native segment for the batch: its boundary inputs are
            // the slots the batch reads and does not write, its outputs
            // every slot it writes. Slots closures fill with Ref pairs
            // are Ref2 slots to the S2/S9 validator, which a segment
            // may only load, store, and pass. Native code names the
            // member it is in through the tracker slot, for the failure
            // path (engines.md §3.4).
            let batch: Vec<(JitOp, Vec<usize>, Vec<usize>)> = members
                .iter()
                .map(|&k| classifications[k].clone())
                .collect();
            let written: std::collections::HashSet<usize> = batch
                .iter()
                .flat_map(|(_, _, o)| o.iter().copied())
                .collect();
            let mut input_slots: Vec<usize> = Vec::new();
            for (_, ins, _) in &batch {
                for &s in ins {
                    if !written.contains(&s) && !input_slots.contains(&s) {
                        input_slots.push(s);
                    }
                }
            }
            let output_slots: Vec<usize> = batch
                .iter()
                .flat_map(|(_, _, o)| o.iter().copied())
                .collect();
            // A member whose kit may answer `None` ends the segment's
            // native run when it does, and the typed evaluation goes on
            // from the member after it. A `None` a step upstream
            // answered may reach some members and not others, so the
            // segment evaluates its members one by one for it, as for a
            // member that takes a `None` itself.
            let answers = batch.iter().any(|(op, _, _)| op.says_none());
            let sees_answer = input_slots.iter().any(|&s| kept[s]);
            // A segment that reads nothing and answers nothing has no
            // way for a `None` to reach it.
            let none_path = if input_slots.is_empty() && !answers {
                None
            } else {
                segment_none_path(
                    &graph,
                    &members,
                    &classifications,
                    &member_pairs,
                    total_slots,
                    answers || sees_answer,
                )
            };
            if answers && none_path.is_none() {
                return Err(refused(format!(
                    "the native segment of {} has a member that may answer None, and a member \
                     whose output has no storage of the step's own to hold its typed answer \
                     (docs/design/engines.md §3.3)",
                    members
                        .iter()
                        .map(|&k| nodes[k].meta().name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
            if answers || sees_answer {
                for &s in &output_slots {
                    kept[s] = true;
                }
            }
            let segment = steps.len();
            for &k in &members {
                node_step[k] = segment;
            }
            steps.push(None);
            pending.push(PendingSegment {
                step: segment,
                batch,
                input_slots,
                output_slots,
                nodes: members,
                none_path,
                answers,
                sees_answer,
            });
        }
    }
    externs.set_regions(described(&attribution, &groups, &not_native));
    // Every segment is a function of one module, so the code of a
    // kernel whose pulls run many segments lies together rather than a
    // module, and its pages, apart per segment.
    let batches: Vec<&[jit::JitStep]> = pending.iter().map(|p| p.batch.as_slice()).collect();
    let (entries, code) = if batches.is_empty() {
        (Vec::new(), None)
    } else {
        let (entries, code) =
            jit::compile_jit_entries(&batches, Some(total_slots)).map_err(refused)?;
        (entries, Some(code))
    };
    for (p, (code_fn, fallible)) in pending.into_iter().zip(entries) {
        steps[p.step] = Some(HybridStep::Jit(JitSegment {
            code_fn,
            fallible,
            _module: code.clone().expect("a segment was compiled"),
            input_slots: p.input_slots,
            output_slots: p.output_slots,
            nodes: p.nodes,
            none_path: p.none_path,
            answers: p.answers,
            sees_answer: p.sees_answer,
        }));
    }
    let steps: Vec<HybridStep> = steps
        .into_iter()
        .map(|s| s.expect("every step is placed"))
        .collect();

    let output_types = output_types_of(nodes, port_offsets, input_starts, input_types, &output_map);
    build_pushpull_from_steps(
        steps,
        scratch,
        ref_scratch,
        ref_slots,
        wiring,
        owned_nodes,
        coord_count,
        total_slots,
        output_map,
        max_inputs,
        max_outputs,
        input_starts,
        input_widths,
        output_types,
        externs,
        constant,
        volatile,
        attribution,
        node_step,
        folds,
    )
}

/// The typed evaluation of the segment of `members`, for a segment
/// with a member that takes a `None` input itself, or one that
/// `answers` asks for (a member may answer `None`, or a boundary input
/// may hold a `None` a step answered); and `None` for any other, whose
/// answer to a `None` is `None` on every output (engines.md §3.3).
///
/// A member whose by-reference output no scratch entry of the step's
/// own backs (a kit that publishes interned bytes) has nowhere for a
/// typed answer to live, and runs its kit instead, which it does only
/// with every input present. One that has no kit, or takes a `None`
/// input itself, leaves the segment with no typed evaluation: the
/// segment keeps the all-`None` answer and the program still builds,
/// and a segment with a member that may answer `None` is then refused
/// by the caller.
///
/// `classifications` holds every node's input and output slots,
/// `member_pairs` the `(first slot, arena index)` pairs of each
/// member's scratch-backed outputs, in the members' order, and
/// `tracker` is the slot where the running member is named.
#[cfg(feature = "jit")]
fn segment_none_path(
    graph: &GraphView<'_>,
    members: &[usize],
    classifications: &[(JitOp, Vec<usize>, Vec<usize>)],
    member_pairs: &[Vec<(usize, usize)>],
    tracker: usize,
    answers: bool,
) -> Option<crate::compile::none_path::SegmentPath> {
    use crate::compile::none_path::{MemberEval, NonePath, SegmentMember, SegmentPath};
    let nodes = graph.nodes;
    if !answers && !members.iter().any(|&k| nodes[k].accepts_none_inputs()) {
        return None;
    }
    let mut paths = Vec::with_capacity(members.len());
    for (&k, pairs) in members.iter().zip(member_pairs) {
        let (op, input_slots, output_slots) = &classifications[k];
        let takes_none = nodes[k].accepts_none_inputs();
        let typed = NonePath::new(
            nodes[k].as_ref(),
            k,
            &graph.wire_types(k),
            output_slots,
            pairs,
            None,
        );
        // A member with nowhere of its own for a typed answer to live
        // runs its kit, which it does only with every input present;
        // one that takes a `None` needs its typed evaluation.
        let eval = match (typed, op) {
            (Ok(path), _) => MemberEval::Typed(path),
            (Err(_), JitOp::SlotCall { kit, scratch_base }) if !takes_none => MemberEval::Kit {
                kit: std::sync::Arc::clone(&kit.kit),
                scratch: (*scratch_base, scratch_base + kit.kit.scratch.len()),
            },
            (Err(_), _) => return None,
        };
        paths.push(SegmentMember {
            eval,
            input_slots: input_slots.clone(),
            output_slots: output_slots.clone(),
            takes_none,
        });
    }
    Some(SegmentPath::new(paths, tracker))
}

/// The port type of each named output, by the slot it names: a node
/// output port's type, or a coordinate input's declared type.
fn output_types_of(
    nodes: &[Box<dyn PolydatNode>],
    port_offsets: &[Vec<usize>],
    input_starts: &[usize],
    input_types: &[crate::ast::PortType],
    output_map: &HashMap<String, usize>,
) -> HashMap<String, crate::ast::PortType> {
    let mut slot_types: HashMap<usize, crate::ast::PortType> = HashMap::new();
    for (start, ty) in input_starts.iter().zip(input_types) {
        slot_types.insert(*start, *ty);
    }
    for (node_idx, node) in nodes.iter().enumerate() {
        for (p, out) in node.meta().outs.iter().enumerate() {
            slot_types.insert(port_offsets[node_idx][p], out.typ);
        }
    }
    output_map
        .iter()
        .map(|(name, slot)| {
            (
                name.clone(),
                slot_types
                    .get(slot)
                    .copied()
                    .unwrap_or(crate::ast::PortType::U64),
            )
        })
        .collect()
}

/// Build a hybrid kernel without JIT (all closures).
#[cfg(not(feature = "jit"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_hybrid(
    nodes: Vec<Box<dyn PolydatNode>>,
    wiring: &[Vec<WireSource>],
    coord_count: usize,
    total_slots: usize,
    port_offsets: &[Vec<usize>],
    input_starts: &[usize],
    input_widths: &[usize],
    output_map: HashMap<String, usize>,
    ref_slots: Vec<bool>,
    input_types: &[crate::ast::PortType],
    mut externs: crate::compile::externs::Externs,
    constant: Vec<bool>,
    volatile: Vec<bool>,
    attribution: std::sync::Arc<crate::compile::Attribution>,
    folds: crate::compile::fold::FoldSites,
) -> Result<HybridKernelPushPull, crate::KernelError> {
    // The kernel owns the nodes from its build on: the fold may
    // evaluate one over typed values, and native code holds pointers
    // into them. Everything before that borrows them.
    let owned_nodes = nodes;
    let nodes: &[Box<dyn PolydatNode>] = &owned_nodes;
    let mut steps: Vec<HybridStep> = Vec::new();
    let mut scratch: Vec<crate::ast::ScratchBuf> = Vec::new();
    let mut ref_scratch: Vec<(usize, usize)> = Vec::new();
    let mut max_inputs = 0usize;
    let mut max_outputs = 0usize;
    let graph = GraphView {
        nodes,
        wiring,
        port_offsets,
        input_types,
    };
    // Per slot: the step that writes it keeps the mask (as in the
    // build with native code).
    let mut kept = vec![false; total_slots];

    for node_idx in 0..nodes.len() {
        let input_slots = flatten_input_slots(
            wiring,
            nodes,
            node_idx,
            port_offsets,
            input_starts,
            input_widths,
        );
        let output_slots = flatten_output_slots(nodes, node_idx, port_offsets);

        max_inputs = max_inputs.max(input_slots.len());
        max_outputs = max_outputs.max(output_slots.len());

        let step = closure_step_for(
            &graph,
            node_idx,
            input_slots,
            output_slots,
            &kept,
            &mut scratch,
            &mut ref_scratch,
        )?;
        if step.answers || step.sees_answer {
            for &s in &step.output_slots {
                kept[s] = true;
            }
        }
        steps.push(HybridStep::Closure(step));
    }
    let node_step: Vec<usize> = (0..nodes.len()).collect();
    // Without native code every node is a closure step.
    externs.set_regions(described(
        &attribution,
        &(0..nodes.len())
            .map(|node| (crate::RegionKind::ClosureStep, vec![node]))
            .collect::<Vec<_>>(),
        &vec![Some(crate::NotNative::EngineBuildsNoNativeCode); nodes.len()],
    ));

    let output_types = output_types_of(nodes, port_offsets, input_starts, input_types, &output_map);
    build_pushpull_from_steps(
        steps,
        scratch,
        ref_scratch,
        ref_slots,
        wiring,
        owned_nodes,
        coord_count,
        total_slots,
        output_map,
        max_inputs,
        max_outputs,
        input_starts,
        input_widths,
        output_types,
        externs,
        constant,
        volatile,
        attribution,
        node_step,
        folds,
    )
}

/// The graph a builder reads a node's shape out of: the nodes, how
/// they are wired, where each port's slots begin, and the coordinate
/// and extern types a wire from an input takes. The four always travel
/// together and neither builder modifies them.
#[derive(Clone, Copy)]
struct GraphView<'a> {
    nodes: &'a [Box<dyn PolydatNode>],
    wiring: &'a [Vec<WireSource>],
    port_offsets: &'a [Vec<usize>],
    input_types: &'a [crate::ast::PortType],
}

impl GraphView<'_> {
    /// The type each input port of node `node_idx` reads its wire as,
    /// in port order: an input's declared type, or the producing
    /// port's, or the port's own where the wire reaches it through a
    /// free widening (`assembly::read_type`).
    fn wire_types(&self, node_idx: usize) -> Vec<crate::ast::PortType> {
        crate::compile::assembly::read_types_of(
            self.nodes[node_idx].as_ref(),
            self.wiring[node_idx].iter().map(|src| match src {
                WireSource::Input(c) => self
                    .input_types
                    .get(*c)
                    .copied()
                    .unwrap_or(crate::ast::PortType::U64),
                WireSource::NodeOutput(j, p) => self.nodes[*j].meta().outs[*p].typ,
            }),
        )
    }
}

/// The closure step for one node: its op, its scratch placed in the
/// kernel's arena, and its reference outputs recorded for the S9(a)
/// validator. A scalar op first, then the compiler's slot copy, then
/// the node's own kit — the same ladder `assembly::node_step_op` walks
/// for the closure tier.
///
/// Both builders reach here for a node that runs as a closure: the one
/// with the JIT for a node it classified `Fallback`, the one without
/// for every node, since without the feature there is nothing else a
/// node can be. They had the block twice, differing in where the slots
/// came from, which is why it is a parameter.
///
/// `kept` says per slot whether the step that writes it keeps the
/// mask, which decides whether this step sees an answered `None`.
fn closure_step_for(
    graph: &GraphView<'_>,
    node_idx: usize,
    input_slots: Vec<usize>,
    output_slots: Vec<usize>,
    kept: &[bool],
    scratch: &mut Vec<crate::ast::ScratchBuf>,
    ref_scratch: &mut Vec<(usize, usize)>,
) -> Result<ClosureStep, crate::KernelError> {
    let GraphView {
        nodes,
        port_offsets,
        ..
    } = *graph;
    let node = &nodes[node_idx];
    let scratch_start = scratch.len();
    let wire_types = graph.wire_types(node_idx);
    let mut pairs = Vec::new();
    // The step's scratch entries, as its kit declares them.
    let mut layout: Vec<crate::ast::ScratchElem> = Vec::new();
    let op = if let Some(op) = node.compiled_u64() {
        ClosureOp::U64(op)
    } else if let Some(op) = node.compiled_u64_maybe() {
        ClosureOp::U64Maybe(op)
    } else if let Some(op) = crate::compile::assembly::identity_op(node.as_ref()) {
        ClosureOp::U64(op)
    } else if let Some(kit) = ref_copy_or_slot(node.as_ref(), &wire_types) {
        scratch.extend(kit.scratch.iter().map(|e| crate::ast::ScratchBuf::new(*e)));
        let starts = flatten_ref_output_starts(nodes, node_idx, port_offsets);
        pairs = crate::compile::assembly::scratch_pairs(
            &node.meta().name,
            &starts,
            &kit.scratch,
            scratch_start,
        );
        layout = kit.scratch;
        match kit.op {
            crate::ast::SlotOp::Always(op) => ClosureOp::Slot(op),
            crate::ast::SlotOp::MayAnswerNone(op) => ClosureOp::Maybe(op),
        }
    } else {
        return Err(refused(format!(
            "node '{}' has no compiled form (docs/design/engines.md §8)",
            node.meta().name
        )));
    };
    // A node that takes a `None` input itself is evaluated over typed
    // values when one is present, and one that may answer `None` and
    // whose op cannot say so on every run (`compile::none_path`).
    let says_none = matches!(op, ClosureOp::Maybe(_) | ClosureOp::U64Maybe(_));
    let takes_none = node.accepts_none_inputs();
    let answers_typed = node.may_answer_none() && !says_none;
    let none_path = if takes_none || answers_typed {
        let members = crate::compile::none_path::Members::of(
            node.as_ref(),
            &wire_types,
            crate::compile::select::Engine::Native(crate::compile::select::Provenance::Auto),
            &layout,
            scratch_start,
        )
        .map_err(refused)?;
        Some(
            crate::compile::none_path::NonePath::new(
                node.as_ref(),
                node_idx,
                &wire_types,
                &output_slots,
                &pairs,
                members,
            )
            .map_err(refused)?,
        )
    } else {
        None
    };
    ref_scratch.extend(pairs);
    let sees_answer = input_slots.iter().any(|&s| kept[s]);
    Ok(ClosureStep {
        op,
        sees_answer,
        input_slots,
        output_slots,
        scratch_range: (scratch_start, scratch.len()),
        none_path,
        takes_none,
        answers: says_none || answers_typed,
        answers_typed,
        node: node_idx,
    })
}

/// Shared construction of `HybridKernelPushPull` from assembled steps.
///
/// Computes provenance bitmasks from the DAG wiring and builds the
/// step_dependents list for push-side invalidation and the slot_provenance
/// table for pull-side cone guard.
#[allow(clippy::too_many_arguments)]
fn build_pushpull_from_steps(
    steps: Vec<HybridStep>,
    scratch: Vec<crate::ast::ScratchBuf>,
    ref_scratch: Vec<(usize, usize)>,
    ref_slots: Vec<bool>,
    wiring: &[Vec<WireSource>],
    nodes: Vec<Box<dyn PolydatNode>>,
    coord_count: usize,
    total_slots: usize,
    output_map: HashMap<String, usize>,
    max_inputs: usize,
    max_outputs: usize,
    _input_starts: &[usize],
    input_widths: &[usize],
    output_types: HashMap<String, crate::ast::PortType>,
    externs: crate::compile::externs::Externs,
    constant: Vec<bool>,
    volatile: Vec<bool>,
    attribution: std::sync::Arc<crate::compile::Attribution>,
    node_step: Vec<usize>,
    mut folds: crate::compile::fold::FoldSites,
) -> Result<HybridKernelPushPull, crate::KernelError> {
    let step_count = steps.len();
    debug_assert_eq!(node_step.len(), nodes.len());
    debug_assert!(node_step.iter().all(|&s| s < step_count));
    // Node lists from the runtime model become step lists: a segment
    // depends on what any member depends on.
    let to_steps = |list: &[usize]| -> Vec<usize> {
        let mut v: Vec<usize> = list.iter().map(|&n| node_step[n]).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    // One slot past the layout is the tracker (engines.md §3.4).
    let mut buffer = vec![0u64; total_slots + 1];
    let mut none = vec![false; total_slots];
    let any_none = externs.seed(&mut buffer, Some(&mut none));
    let keeps_mask = steps.iter().any(HybridStep::keeps_mask);
    let kept_none: std::sync::Arc<[bool]> = if keeps_mask {
        let mut kept = vec![false; total_slots];
        for step in steps.iter().filter(|s| s.keeps_mask()) {
            for &s in step.output_slots() {
                kept[s] = true;
            }
        }
        kept.into()
    } else {
        Vec::new().into()
    };
    let typed_answers = steps
        .iter()
        .any(|s| matches!(s, HybridStep::Closure(cs) if cs.answers_typed));

    // Compute per-node provenance and invert into per-input step dependents.
    // Dependents come back per node; `to_steps` folds them onto steps (a
    // segment depends on what any member depends on). They also come back
    // per-INPUT; expand to per-SLOT so the kernels' slot-indexed dirty
    // tracking / changed-mask bits stay coherent under multi-slot inputs
    // (type_system_alignment.md §6). Identity for all-scalar inputs.
    let node_provenance = crate::kernel::PolydatProgram::compute_provenance(&nodes, wiring);
    let input_dependents: Vec<Vec<usize>> =
        crate::kernel::PolydatProgram::compute_dependents(&node_provenance, input_widths.len())
            .iter()
            .map(|d| to_steps(d))
            .collect();
    let step_dependents: Vec<Vec<usize>> = input_widths
        .iter()
        .enumerate()
        .flat_map(|(i, w)| {
            std::iter::repeat_n(input_dependents.get(i).cloned().unwrap_or_default(), *w)
        })
        .collect();

    let step_outs: Vec<&[usize]> = steps.iter().map(|s| s.output_slots()).collect();
    let slot_provenance =
        crate::compile::slot_provenance(coord_count, total_slots, &step_outs, &step_dependents);

    // The runtime model's lifecycle classification, passed in per node
    // from the one rule the interpreter's fold applies, folded onto the
    // steps: a segment is constant only if every member is, volatile
    // or a side channel if any member is.
    debug_assert_eq!(constant.len(), nodes.len());
    debug_assert_eq!(volatile.len(), nodes.len());
    let mut step_constant = vec![true; step_count];
    let mut step_volatile = vec![false; step_count];
    let mut guarded = vec![false; step_count];
    for (n, node) in nodes.iter().enumerate() {
        let s = node_step[n];
        step_constant[s] &= constant[n];
        step_volatile[s] |= volatile[n];
        guarded[s] |= crate::compile::is_side_channel(node.as_ref());
    }
    let volatile = step_volatile;
    let constants: Vec<usize> = (0..step_count).filter(|&i| step_constant[i]).collect();
    for &i in &constants {
        guarded[i] = true;
    }
    let step_inputs: Vec<&[usize]> = steps.iter().map(|s| s.input_slots()).collect();
    let step_outputs: Vec<&[usize]> = steps.iter().map(|s| s.output_slots()).collect();
    let plan = crate::compile::Invalidation::from_provenance(
        step_dependents.clone(),
        &step_inputs,
        &step_outputs,
        &output_map,
        total_slots,
    );
    let mut slot_step: Vec<Option<usize>> = vec![None; total_slots];
    for (i, outs) in step_outputs.iter().enumerate() {
        for &s in outs.iter() {
            slot_step[s] = Some(i);
        }
    }
    drop(step_inputs);
    drop(step_outputs);

    let dirty: Vec<Vec<usize>> = plan.input_dependents.clone();
    let volatile_steps: Vec<usize> = (0..step_count).filter(|&i| volatile[i]).collect();
    let mut kernel = HybridKernelPushPull {
        core: HybridCore {
            engine: Engine::Native(Provenance::PushPull),
            buffer: buffer.into(),
            coord_count,
            steps: std::sync::Arc::new(steps),
            output_map,
            gather_buf: crate::kernel::lines::Lines::filled(max_inputs.max(1), 0),
            scatter_buf: crate::kernel::lines::Lines::filled(max_outputs.max(1), 0),
            scratch: scratch.into(),
            ref_slots,
            ref_scratch,
            output_types,
            externs,
            traversals: Vec::new().into(),
            resolved_outputs: Vec::new(),
            output_positions: std::collections::HashMap::new(),
            // Kept before the fold, which may evaluate a step over
            // typed values, and for the native code's pointers into
            // them.
            nodes: std::sync::Arc::new(nodes),
            drive: crate::compile::Drive {
                coords: Vec::new(),
                stale: true,
                put: false,
            },
            none: none.into(),
            ran: crate::kernel::lines::Lines::filled(step_count, 0),
            epoch: 0,
            all_ran: false,
            clean: crate::kernel::lines::Lines::filled(step_count, false),
            use_clean: true,
            plan: std::sync::Arc::new(plan.without_constants(&constants)),
            volatile: volatile.into(),
            guarded: guarded.into(),
            slot_step: slot_step.into(),
            sites: attribution,
            cur_step: 0,
            tracker: total_slots,
            all: (0..step_count).collect::<Vec<usize>>().into(),
            dirty: dirty.into(),
            any_none,
            answered: crate::kernel::lines::Lines::filled(step_count, false),
            answered_count: 0,
            typed_answers,
            kept_none,
            folded_none: Vec::new().into(),
            folded_answered: Vec::new().into(),
            volatile_steps: volatile_steps.into(),
            constant_steps: constants.as_slice().into(),
        },
        slot_provenance,
        changed_mask: crate::kernel::ProvMask::empty(),
        force_run: true,
    };
    kernel.core.publish_scratch_refs();
    // The compile-constant fold of the runtime model, on this engine:
    // every compile-constant node is folded at build, once per source,
    // through its node's `eval` (`compile::fold`), so what is knowable
    // at build is known at build and fails at build. A constant step,
    // a closure step of one node or a native segment of constant nodes
    // alone, is seeded with its nodes' values and is current from then
    // on: no run of any kernel of the program runs it (`guarded`).
    let core = &mut kernel.core;
    folds.fold(&core.nodes, &core.sites)?;
    let mut step_nodes: Vec<Vec<usize>> = vec![Vec::new(); step_count];
    for (n, &s) in node_step.iter().enumerate() {
        step_nodes[s].push(n);
    }
    let mut folded_none: Vec<usize> = Vec::new();
    let mut folded_answered: Vec<usize> = Vec::new();
    for &i in &constants {
        let none = folds.seed(
            &step_nodes[i],
            &mut core.buffer,
            &mut core.scratch,
            &mut core.ref_scratch,
        );
        core.clean[i] = true;
        if !none.is_empty() {
            for &slot in &none {
                core.none[slot] = true;
            }
            folded_none.extend(none);
            folded_answered.push(i);
        }
    }
    if !folded_answered.is_empty() {
        // A `None` the fold seeded reaches the steps downstream of it,
        // and only those: their slots keep their bits when the last
        // unset extern leaves, as a `None` a step answers does.
        let mut sources = vec![false; step_count];
        for &i in &folded_answered {
            sources[i] = true;
            core.answered[i] = true;
        }
        let inputs: Vec<&[usize]> = core.steps.iter().map(|s| s.input_slots()).collect();
        let outputs: Vec<&[usize]> = core.steps.iter().map(|s| s.output_slots()).collect();
        let reached =
            crate::compile::fold::downstream_slots(&inputs, &outputs, &sources, total_slots);
        let kept: Vec<bool> = if core.kept_none.is_empty() {
            reached
        } else {
            reached
                .iter()
                .zip(core.kept_none.iter())
                .map(|(a, b)| *a || *b)
                .collect()
        };
        core.kept_none = kept.into();
        // A constant `None` is held in the mask for the kernel's life,
        // as an answer its step does not give again.
        core.answered_count = folded_answered.len();
    }
    core.folded_none = folded_none.into();
    core.folded_answered = folded_answered.into();
    kernel.core.drive.stale = true;
    Ok(kernel)
}

/// The slot kit for a closure step: a copy of a `Ref2` value into the
/// step's own scratch (`identity`, a `__port_` passthrough; axiom S3),
/// else the node's own kit.
fn ref_copy_or_slot(
    node: &dyn PolydatNode,
    wire_types: &[crate::ast::PortType],
) -> Option<crate::ast::CompiledSlotKit> {
    let meta = node.meta();
    if (meta.name == "identity" || meta.name.starts_with("__port_"))
        && meta.outs.len() == 1
        && meta.outs[0].typ.slot_color() == crate::ast::SlotColor::Ref2
    {
        return crate::compile::assembly::ref_copy_kit(meta.outs[0].typ);
    }
    node.compiled_slot(
        wire_types,
        crate::compile::select::Engine::Native(crate::compile::select::Provenance::Auto),
    )
}

// ── The engine-independent surface (engines.md §3.5) ──────

impl HybridKernelRaw {
    crate::compile::no_late_links!();
    /// Nothing to mark: every run evaluates everything.
    fn mark_all_dirty(&mut self) {}
}

impl HybridKernelPull {
    crate::compile::no_late_links!();
    /// The next guarded evaluation runs whatever the mask says.
    fn mark_all_dirty(&mut self) {
        self.force_run = true;
    }
}

impl HybridKernelPushPull {
    crate::compile::no_late_links!();
    /// The next guarded evaluation runs whatever the mask says; the
    /// caller marks the steps not current (`HybridCore::invalidate_all`).
    fn mark_all_dirty(&mut self) {
        self.force_run = true;
    }

    /// The same program with no provenance: every run evaluates
    /// everything.
    pub(crate) fn into_raw(self) -> HybridKernelRaw {
        let mut core = self.core;
        core.set_use_clean(false);
        core.engine = Engine::Native(Provenance::Raw);
        HybridKernelRaw { core }
    }

    pub(crate) fn into_pull(self) -> HybridKernelPull {
        let mut core = self.core;
        core.set_use_clean(false);
        core.engine = Engine::Native(Provenance::Pull);
        HybridKernelPull {
            core,
            slot_provenance: self.slot_provenance,
            changed_mask: crate::kernel::ProvMask::empty(),
            force_run: true,
        }
    }
}

use crate::compile::select::{Engine, Provenance};

crate::compile::impl_kernel_trait!(HybridKernelRaw);
crate::compile::impl_kernel_trait!(HybridKernelPull);
crate::compile::impl_kernel_trait!(HybridKernelPushPull);
crate::compile::impl_slot_kernel!(HybridKernelRaw);
crate::compile::impl_slot_kernel!(HybridKernelPull);
crate::compile::impl_slot_kernel!(HybridKernelPushPull);

/// One step: none_semantics.md Rules 1 and 2, then the segment or the
/// closure.
///
/// Under the mask (`MASKED`: an extern is unset, a step's last answer
/// is `None`, or a step answers over typed values), with a `None` among
/// its inputs:
///
/// - A closure step whose node does not accept one emits `None` on
///   every output without running, and one whose node does is
///   evaluated over typed values, since a closure cannot be told which
///   of its slots is `None`.
/// - A segment cannot run its native code, which cannot carry a
///   `None`. One whose members all propagate a `None` and that sees
///   only an extern's emits `None` on every output, which is what each
///   member answers un-fused, since every member depends on the extern.
///   Any other evaluates its members one by one over typed values
///   (`none_path::SegmentPath`), so each answers as it does un-fused.
///
/// A step that may answer `None` for present inputs says so: a closure
/// through its op ([`ClosureOp::Maybe`]), and a segment through the
/// position its native code returns when it leaves at a member that
/// answered one ([`segment_answered_none`]). A closure step whose op
/// cannot say so is evaluated over typed values. Either way the `None`
/// goes into the mask, and the answer is returned: `Some(true)` for
/// `None`, `Some(false)` for a value, and `None` when the step did not
/// answer for present inputs or cannot answer `None`
/// (`compile::note_answer`).
///
/// On the none-free path no slot holds `None`: no input's bit is read,
/// and no bit is written but a step's own when it answers `None`, which
/// is rare and out of line.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_hybrid_step<const MASKED: bool>(
    step: &HybridStep,
    nodes: &[Box<dyn PolydatNode>],
    buffer: &mut [u64],
    none: &mut [bool],
    gather: &mut [u64],
    scatter: &mut [u64],
    scratch: &mut [crate::ast::ScratchBuf],
) -> Option<bool> {
    if MASKED && step.input_slots().iter().any(|&s| none[s]) {
        match step {
            HybridStep::Closure(ClosureStep {
                none_path: Some(path),
                takes_none: true,
                input_slots,
                output_slots,
                ..
            }) => path.run_over(
                nodes,
                input_slots,
                output_slots,
                buffer,
                none,
                gather,
                scatter,
                scratch,
            ),
            #[cfg(feature = "jit")]
            HybridStep::Jit(JitSegment {
                none_path: Some(path),
                ..
            }) => path.run(nodes, buffer, none, gather, scatter, scratch),
            _ => {
                for &s in step.output_slots() {
                    none[s] = true;
                }
            }
        }
        return None;
    }
    let answer = match step {
        #[cfg(feature = "jit")]
        HybridStep::Jit(seg) => {
            // Through the setjmp wrapper when the code calls a helper,
            // so its failure is the longjmp the kernel catches rather
            // than an abort; bare when it calls nothing.
            let code_fn = seg.code_fn;
            let buf_const = buffer.as_ptr();
            let buf_mut = buffer.as_mut_ptr();
            let sc = scratch.as_mut_ptr();
            let left = if seg.fallible {
                crate::compile::jit::invoke_with_catch(move || unsafe {
                    (code_fn)(buf_const, buf_mut, sc)
                })
            } else {
                unsafe { (code_fn)(buf_const, buf_mut, sc) }
            };
            // Only a segment with a member that may answer `None`
            // leaves before its end.
            if left != 0 {
                segment_answered_none(
                    seg,
                    left as usize - 1,
                    nodes,
                    buffer,
                    none,
                    gather,
                    scatter,
                    scratch,
                );
                return Some(true);
            }
            seg.answers.then_some(false)
        }
        HybridStep::Closure(cs) => {
            // Such a step makes the kernel run under the mask.
            if MASKED
                && cs.answers_typed
                && let Some(path) = &cs.none_path
            {
                path.run_over(
                    nodes,
                    &cs.input_slots,
                    &cs.output_slots,
                    buffer,
                    none,
                    gather,
                    scatter,
                    scratch,
                );
                // The answer is `None` when any output is: a node may
                // answer `None` on some outputs and values on others
                // (`stability_profile`'s `settled_scale`), and a step
                // whose answer holds a `None` keeps the mask, so the bit
                // stands while the step is current and does not run
                // again.
                return Some(cs.output_slots.iter().any(|&s| none[s]));
            }
            for (i, &slot) in cs.input_slots.iter().enumerate() {
                gather[i] = buffer[slot];
            }
            let answer = match &cs.op {
                ClosureOp::U64(op) => {
                    op(
                        &gather[..cs.input_slots.len()],
                        &mut scatter[..cs.output_slots.len()],
                    );
                    None
                }
                ClosureOp::Slot(op) => {
                    op(
                        &gather[..cs.input_slots.len()],
                        &mut scatter[..cs.output_slots.len()],
                        &mut scratch[cs.scratch_range.0..cs.scratch_range.1],
                    );
                    None
                }
                ClosureOp::Maybe(op) => {
                    let answered = op(
                        &gather[..cs.input_slots.len()],
                        &mut scatter[..cs.output_slots.len()],
                        &mut scratch[cs.scratch_range.0..cs.scratch_range.1],
                    );
                    if !answered {
                        // The answer is `None`: the op wrote nothing,
                        // and the slots keep their bits under the mask.
                        set_none(&cs.output_slots, none);
                        return Some(true);
                    }
                    Some(false)
                }
                ClosureOp::U64Maybe(op) => {
                    if !op(
                        &gather[..cs.input_slots.len()],
                        &mut scatter[..cs.output_slots.len()],
                    ) {
                        set_none(&cs.output_slots, none);
                        return Some(true);
                    }
                    Some(false)
                }
            };
            for (i, &slot) in cs.output_slots.iter().enumerate() {
                buffer[slot] = scatter[i];
            }
            answer
        }
    };
    if MASKED {
        for &s in step.output_slots() {
            none[s] = false;
        }
    }
    answer
}

/// A step answered `None` for present inputs: every output's bit is
/// set, and the slots keep their bits.
#[cold]
#[inline(never)]
fn set_none(outputs: &[usize], none: &mut [bool]) {
    for &s in outputs {
        none[s] = true;
    }
}

/// A segment's native code left at the member at `position`, whose kit
/// answered `None`: the members before it ran and hold values, it
/// answers `None` on every output, and the members after it are
/// evaluated one by one over typed values
/// ([`SegmentPath::answered_none`](crate::compile::none_path::SegmentPath::answered_none)),
/// so each answers as it does un-fused.
///
/// Kept out of line: it runs only when a member answers `None`.
#[cfg(feature = "jit")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn segment_answered_none(
    seg: &JitSegment,
    position: usize,
    nodes: &[Box<dyn PolydatNode>],
    buffer: &mut [u64],
    none: &mut [bool],
    gather: &mut [u64],
    scatter: &mut [u64],
    scratch: &mut [crate::ast::ScratchBuf],
) {
    for &s in &seg.output_slots {
        none[s] = false;
    }
    seg.none_path
        .as_ref()
        .expect("a segment with a member that may answer None has a typed evaluation")
        .answered_none(position, nodes, buffer, none, gather, scatter, scratch);
}

#[cfg(all(test, feature = "bench-tiers", feature = "jit"))]
mod line_tests {
    use crate::dsl::compile::{CompileOptions, compile_to_assembler};
    use crate::kernel::lines::LINE;

    /// A native kernel's scratch entries, which its steps rewrite per
    /// cycle, start a cache line of their own in every kernel, so no
    /// kernel another thread runs shares a line this one writes
    /// (`kernel::lines`).
    #[test]
    fn a_native_kernel_keeps_its_scratch_entries_in_lines_of_its_own() {
        let src = "input cycle: u64\nh := hash(cycle)\ns := \"{h}-x\"\nt := \"{s}{h}\"\n";
        for _ in 0..3 {
            let kernel = compile_to_assembler(src, &CompileOptions::default())
                .expect("assembles")
                .compile_native_raw()
                .expect("builds");
            let scratch = &kernel.core.scratch;
            assert!(!scratch.is_empty(), "the strings have scratch entries");
            assert!((scratch.as_ptr() as usize).is_multiple_of(LINE));
        }
    }
}

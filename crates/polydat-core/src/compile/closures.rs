// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The closure tier: every node runs its generated op over a flat u64
//! slot buffer, by-reference outputs as `Ref2` pairs into step-owned
//! scratch (compiled_handles.md).
//!
//! Four kernel types, each produced by a distinct compiler path. They
//! differ in what `put_coordinates` marks and whether `eval_for_slot`
//! consults the cone guard; the shared step loop reads the mode's
//! `use_clean` flag per step.
//!
//! | Type | Push (per-node skip) | Pull (cone guard) |
//! |------|---------------------|-------------------|
//! | `CompiledKernelRaw` | — | — |
//! | `CompiledKernelPush` | yes | — |
//! | `CompiledKernelPull` | — | yes |
//! | `CompiledKernelPushPull` | yes | yes |

use std::collections::HashMap;

use crate::ast::{CompiledU64Op, PortType, ScratchBuf, ScratchElem};

/// What a P2 kernel needs beyond its steps: each named output's port
/// type for the typed reader, the externs, the provenance, and the
/// attribution for the failure path.
#[derive(Default)]
pub(crate) struct P2Extras {
    pub(crate) output_types: HashMap<String, PortType>,
    /// The kernel's extern inputs: seeded at build, host-settable,
    /// written through at every set (`compile::externs`).
    pub(crate) externs: crate::compile::externs::Externs,
    /// Per input slot, coordinates and externs alike, the steps that
    /// depend on it: the provenance the plan is derived from.
    pub(crate) input_dependents: Vec<Vec<usize>>,
    /// Where each step came from, for the failure path (engines.md §3.4).
    pub(crate) attribution: std::sync::Arc<crate::compile::Attribution>,
    /// The program's nodes: the build folds its compile-constant nodes
    /// through them, and the kernel keeps them when a step takes a
    /// `None` input itself, or may answer one and its op cannot say so,
    /// and so may evaluate its node over typed values
    /// (`compile::none_path`).
    pub(crate) nodes: std::sync::Arc<Vec<Box<dyn crate::ast::PolydatNode>>>,
    /// The program's compile-constant nodes and the fold record of its
    /// source: what the build-time fold evaluates, takes from the
    /// record, and seeds (`compile::fold`).
    pub(crate) folds: crate::compile::fold::FoldSites,
}

/// The `u64` closure of a step.
type U64Fn = dyn Fn(&[u64], &mut [u64]) + Send + Sync;
/// The `u64` closure of a step that may answer `None`.
type U64MaybeFn = dyn Fn(&[u64], &mut [u64]) -> bool + Send + Sync;
/// The kit closure of a step.
type SlotFn = dyn Fn(&[u64], &mut [u64], &mut [ScratchBuf]) + Send + Sync;
/// The kit closure of a step that may answer `None`.
type SlotMaybeFn = dyn Fn(&[u64], &mut [u64], &mut [ScratchBuf]) -> bool + Send + Sync;

/// A closure that several step lists hold: the program's, and each list
/// a kernel relinked for its constants fixed at initialization
/// ([`LateLinks`]). It is called through the pointer it keeps, as a
/// `Box` is, so a step runs it in the instructions it runs a boxed
/// closure in, and the closure lives as long as any list holds it.
#[repr(C)]
pub(crate) struct Shared<F: ?Sized> {
    /// The closure `keep` holds, as a step calls it.
    call: std::ptr::NonNull<F>,
    keep: std::sync::Arc<F>,
}

impl<F: ?Sized> Shared<F> {
    /// `op`, shared.
    pub(crate) fn new(op: Box<F>) -> Self {
        let keep: std::sync::Arc<F> = std::sync::Arc::from(op);
        Shared {
            call: std::ptr::NonNull::from(&*keep),
            keep,
        }
    }
}

impl<F: ?Sized> Clone for Shared<F> {
    fn clone(&self) -> Self {
        Shared {
            call: self.call,
            keep: std::sync::Arc::clone(&self.keep),
        }
    }
}

impl<F: ?Sized> std::ops::Deref for Shared<F> {
    type Target = F;

    #[inline(always)]
    fn deref(&self) -> &F {
        // SAFETY: `call` points at the value `keep` holds, which the
        // `Arc` never moves and keeps alive as long as `self` is, and
        // which nothing mutates.
        unsafe { self.call.as_ref() }
    }
}

// SAFETY: `Shared` is an `Arc<F>` with a pointer to its value beside it,
// so it may cross and be shared between threads exactly where the
// `Arc` may.
unsafe impl<F: ?Sized + Send + Sync> Send for Shared<F> {}
// SAFETY: as for `Send`.
unsafe impl<F: ?Sized + Send + Sync> Sync for Shared<F> {}

/// A compiled step's op: pure-scalar u64 closure, or a slot op
/// with kernel-owned scratch for typed-slice ports
/// (type_system_alignment.md §4, compiled_handles.md §3). Each closure
/// is [`Shared`], so a list of steps relinked for a kernel's late
/// constants holds the program's closures for every other step.
#[derive(Clone)]
pub(crate) enum StepOp {
    U64(Shared<U64Fn>),
    Slot(Shared<SlotFn>),
    /// A slot op that may answer `None` for present inputs: `false`
    /// when it does, which the step writes into the mask
    /// ([`crate::ast::SlotOp::MayAnswerNone`]).
    Maybe(Shared<SlotMaybeFn>),
    /// A u64 op that may answer `None` for present inputs: `false` when
    /// it does, having written nothing
    /// ([`crate::ast::PolydatNode::compiled_u64_maybe`]). It takes no
    /// scratch, as [`StepOp::U64`] does not.
    U64Maybe(Shared<U64MaybeFn>),
    /// A slot copy (`identity`, the compiler's `__port_` passthrough),
    /// run inline: no closure call, no gather.
    Copy,
}

impl StepOp {
    /// The step op of a node's `u64` closure.
    pub(crate) fn u64(op: CompiledU64Op) -> Self {
        StepOp::U64(Shared::new(op))
    }

    /// The step op of a node's `u64` closure that may answer `None`.
    pub(crate) fn u64_maybe(op: crate::ast::CompiledU64MaybeOp) -> Self {
        StepOp::U64Maybe(Shared::new(op))
    }

    /// The step op of a kit's closure.
    pub(crate) fn of_kit(op: crate::ast::SlotOp) -> Self {
        match op {
            crate::ast::SlotOp::Always(op) => StepOp::Slot(Shared::<SlotFn>::new(op)),
            crate::ast::SlotOp::MayAnswerNone(op) => StepOp::Maybe(Shared::<SlotMaybeFn>::new(op)),
        }
    }

    /// Whether the op can say that its answer is `None`.
    pub(crate) fn says_none(&self) -> bool {
        matches!(self, StepOp::Maybe(_) | StepOp::U64Maybe(_))
    }
}

/// One compiled step plus its slice of the scratch arena.
pub(crate) struct P2Step {
    /// The node's name, for construction-time diagnostics.
    pub(crate) name: String,
    pub(crate) op: StepOp,
    /// For the stand-in of a node whose state constants are fixed at
    /// initialization (`library::late::LateNode`), the types of the
    /// node's own wires, which its first input slots carry and the
    /// node's number follows: what a kernel's initialization relinks
    /// the step over ([`LateLinks`]). `None` for every other step.
    pub(crate) late_own: Option<Vec<PortType>>,
    pub(crate) input_slots: Vec<usize>,
    pub(crate) output_slots: Vec<usize>,
    /// Scratch element declarations (consumed by build_core).
    pub(crate) scratch: Vec<ScratchElem>,
    /// First slot of each Ref2-colored output port, in port
    /// order — zipped with the scratch entries to build the
    /// slot→arena map for axiom S9(a)'s validator and the S2
    /// accessors.
    pub(crate) ref_output_starts: Vec<usize>,
    /// The types of the node's input wires, which its typed evaluation
    /// decodes them by, when the step may evaluate its node over typed
    /// values: the node takes a `None` input itself (`takes_none`), or
    /// may answer one (`answers_none`) and its op cannot say so
    /// ([`StepOp::says_none`]). `None` for every other step.
    pub(crate) typed_eval: Option<Vec<PortType>>,
    /// The node handles `None` inputs itself (none_semantics.md Rule 2);
    /// every other node emits `None` when any input is `None` (Rule 1).
    pub(crate) takes_none: bool,
    /// The node may answer `None` for inputs that all have a value
    /// ([`may_answer_none`](crate::ast::PolydatNode::may_answer_none)):
    /// its op says so ([`StepOp::Maybe`]), or, for an op that cannot,
    /// the step evaluates the node over typed values on every run. The
    /// step writes the `None` into the mask either way.
    pub(crate) answers_none: bool,
    /// The node is nondeterministic or downstream of one (the runtime
    /// model's per-cycle invalidation set): never current.
    pub(crate) volatile: bool,
    /// No input reaches the node and it is not volatile: the runtime
    /// model's compile-constant lifecycle, folded at build.
    pub(crate) constant: bool,
    /// The node is a side channel
    /// ([`crate::compile::is_side_channel`]): it runs only when it is
    /// not current, in every provenance mode, because its run is
    /// observed.
    pub(crate) side: bool,
}

#[derive(Clone)]
struct CompiledStep {
    op: StepOp,
    input_slots: Vec<usize>,
    output_slots: Vec<usize>,
    scratch_range: (usize, usize),
    /// The node's evaluation over typed values, for a node that takes
    /// `None` inputs itself (none_semantics.md Rule 2), which runs it
    /// when one is present, or that may answer `None` and whose op
    /// cannot say so, which runs it always.
    none_path: Option<crate::compile::none_path::NonePath>,
    /// The node takes a `None` input itself.
    takes_none: bool,
    /// The node may answer `None` for present inputs and its op cannot
    /// say so: the step runs `none_path` in place of its op, and the
    /// kernel always runs under the mask (`KernelCore::typed_answers`).
    answers_typed: bool,
    /// The node may answer `None` for present inputs, through its op
    /// ([`StepOp::Maybe`]) or over typed values (`answers_typed`): what
    /// it answers is noted (`compile::note_answer`).
    answers: bool,
    /// Never current: nondeterministic or downstream of one.
    volatile: bool,
    /// Compile-constant: folded at build, current from then on.
    constant: bool,
    /// Skipped when current in every provenance mode: a side channel,
    /// since a redundant run would be observed, and a compile-constant
    /// step, whose value the build folded through its node's `eval`
    /// and seeded (`compile::fold`), and which no run writes again.
    guarded: bool,
}

/// A step of the program that stands in for a node whose state
/// constants are fixed at initialization, and that a kernel's
/// initialization relinks ([`LateLinks`]).
struct LateLink {
    /// The step.
    step: usize,
    /// The slot the node's number is in, which initialization writes.
    key_slot: usize,
    /// The types of the node's own wires.
    own_types: Vec<PortType>,
    /// How many input slots the node's own wires take, before the
    /// number's.
    own_slots: usize,
    /// The scratch the step keeps for the node's closure, after the
    /// stand-in's binding entry where it keeps one: what the bound
    /// node's own closure has to keep for the step to run it.
    elems: Vec<ScratchElem>,
    /// How many entries the stand-in's binding takes before them: 1
    /// for a stand-in whose closure is a kit, 0 for a `u64` op.
    skip: usize,
}

/// The program's steps for each tuple of nodes a kernel's late
/// constants bound (engines.md §3.7), shared by every kernel of the
/// program: a kernel's initialization relinks the steps it runs to the
/// list for its nodes, in which each stand-in step whose node's own
/// closure keeps the step's scratch runs that closure as its op, over
/// the node's own wires, and every other step is the program's, its
/// closure shared. The step loop runs a relinked list as it runs the
/// program's: a late node costs what its literal costs.
///
/// A stand-in step that evaluates its node over typed values
/// (`compile::none_path`: a node that takes a `None` input, or answers
/// `None` on some outputs alone), or whose node's closure keeps another
/// scratch layout than the step (a host node whose scratch depends on
/// its constant), or says `None` where the stand-in's does not, keeps
/// the stand-in, which finds the node by its number.
struct LateLinks {
    /// The program's own steps.
    base: std::sync::Arc<[CompiledStep]>,
    /// The stand-in steps a kernel may relink.
    links: Box<[LateLink]>,
    /// Per link and node number, the step relinked to that node, or
    /// `None` where the step keeps the stand-in; made by the first
    /// initialization that binds the number.
    steps: std::sync::Mutex<HashMap<(usize, u64), Option<CompiledStep>>>,
    /// The list for each tuple of numbers, one per link, kernels bound.
    lists: std::sync::Mutex<HashMap<Box<[u64]>, Steps>>,
}

impl LateLinks {
    /// The links of `steps`, the program's, from `late`, each step's
    /// own wire types and scratch where it stands in for a late node;
    /// `None` when no step may be relinked.
    fn of(
        steps: &std::sync::Arc<[CompiledStep]>,
        late: Vec<Option<(Vec<PortType>, Vec<ScratchElem>)>>,
    ) -> Option<Self> {
        let links: Vec<LateLink> = late
            .into_iter()
            .enumerate()
            .filter_map(|(i, late)| {
                let (own_types, elems) = late?;
                let step = &steps[i];
                let own_slots: usize = own_types
                    .iter()
                    .map(crate::ast::SlotShape::slot_width)
                    .sum();
                if step.none_path.is_some() || matches!(step.op, StepOp::Copy) {
                    return None;
                }
                let key_slot = *step.input_slots.get(own_slots)?;
                let skip = usize::from(elems.first() == Some(&ScratchElem::Late));
                Some(LateLink {
                    step: i,
                    key_slot,
                    own_types,
                    own_slots,
                    elems: elems[skip..].to_vec(),
                    skip,
                })
            })
            .collect();
        (!links.is_empty()).then(|| LateLinks {
            base: std::sync::Arc::clone(steps),
            links: links.into(),
            steps: std::sync::Mutex::new(HashMap::new()),
            lists: std::sync::Mutex::new(HashMap::new()),
        })
    }

    /// Make link `k`'s step relinked to `node`, numbered `id`, on the
    /// first ask for them: `node`'s own op, as the program of its
    /// literal builds it (`assembly::node_step_op`), over the node's own
    /// wires and the step's scratch after the binding entry; nothing
    /// where the step keeps the stand-in.
    fn relink(&self, k: usize, id: u64, node: &dyn crate::ast::PolydatNode) {
        let mut steps = self
            .steps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        steps.entry((k, id)).or_insert_with(|| {
            let link = &self.links[k];
            let stand_in = &self.base[link.step];
            let (op, elems) = crate::compile::assembly::node_step_op(node, &link.own_types)?;
            if matches!(op, StepOp::Copy)
                || elems != link.elems
                || op.says_none() != stand_in.op.says_none()
            {
                return None;
            }
            let mut step = stand_in.clone();
            step.op = op;
            step.input_slots.truncate(link.own_slots);
            step.scratch_range.0 += link.skip;
            Some(step)
        });
    }

    /// The steps for `ids`, the number each link's node holds
    /// ([`UNSET`](crate::library::late::UNSET) for one not bound): the
    /// program's own where no link is relinked.
    fn list(&self, ids: &[u64]) -> std::sync::Arc<[CompiledStep]> {
        let mut lists = self
            .lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(list) = lists.get(ids) {
            return std::sync::Arc::clone(list);
        }
        let steps = self
            .steps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let relinked: Vec<(usize, &CompiledStep)> = ids
            .iter()
            .enumerate()
            .filter_map(|(k, &id)| Some((self.links[k].step, steps.get(&(k, id))?.as_ref()?)))
            .collect();
        let list: std::sync::Arc<[CompiledStep]> = if relinked.is_empty() {
            std::sync::Arc::clone(&self.base)
        } else {
            let mut list = self.base.to_vec();
            for (i, step) in relinked {
                list[i] = step.clone();
            }
            list.into()
        };
        drop(steps);
        lists.insert(ids.into(), std::sync::Arc::clone(&list));
        list
    }
}

/// A list of steps, shared by the kernels that run it.
type Steps = std::sync::Arc<[CompiledStep]>;

/// An output resolved for pulls by index: its slot, its type, its cone
/// order, and whether any step of that order can fail.
type ResolvedOutput = (
    usize,
    crate::ast::PortType,
    Option<std::sync::Arc<[usize]>>,
    bool,
);

/// Common fields shared by all kernel variants. A clone is a new state
/// of the same program: the steps are shared, everything else is the
/// clone's own (engines.md §3.5), and every pair in its buffer
/// points into its own storage (axiom S3), never into the state it was
/// cloned from.
/// Its per-cycle state, and the struct itself, are in cache lines of
/// their own ([`Lines`](crate::kernel::lines::Lines)), so kernels on
/// other threads never share a line it writes.
#[repr(align(128))]
struct KernelCore {
    /// The engine this kernel runs, as it reports it: the tier and
    /// the provenance mode it was built with. State rather than a
    /// property of the type, so one kernel type can serve a tier
    /// that runs native code and one that runs none.
    engine: crate::compile::select::Engine,
    buffer: crate::kernel::lines::Lines<u64>,
    coord_count: usize,
    /// The steps the kernel runs: the program's, or the list its
    /// initialization relinked for the nodes its late constants bound
    /// ([`LateLinks`]).
    steps: std::sync::Arc<[CompiledStep]>,
    output_map: HashMap<String, usize>,
    gather_buf: crate::kernel::lines::Lines<u64>,
    scatter_buf: crate::kernel::lines::Lines<u64>,
    /// Kernel-owned vector storage; vector-producing ports'
    /// (ptr, len) slots view entries here (type_system_alignment.md
    /// §4, compiled_handles.md §3). The entries, which the steps
    /// rewrite per cycle, are in cache lines of their own.
    scratch: crate::kernel::lines::Lines<ScratchBuf>,
    /// Axiom S2: per-slot Ref2 mask — the raw readers panic on
    /// these instead of leaking addresses.
    ref_slots: Vec<bool>,
    /// Axiom S9(a): (first slot of a Ref pair → scratch arena
    /// index) for every scratch-backed Ref output.
    ref_scratch: Vec<(usize, usize)>,
    /// Port type of each named output, for `get_value`.
    output_types: HashMap<String, PortType>,
    /// The program's nodes, for the steps that evaluate one over typed
    /// values (`compile::none_path`); empty when no step does.
    nodes: std::sync::Arc<Vec<Box<dyn crate::ast::PolydatNode>>>,
    /// The extern inputs, written through at every set.
    externs: crate::compile::externs::Externs,
    /// The traversals the program declares (for_traversal.md), opened
    /// through the `Kernel` trait.
    traversals: std::sync::Arc<[crate::dsl::traversal::Traversal]>,
    /// Per declared output, its slot, type, and cone, resolved on the
    /// first index-keyed pull (`pull_at`, runtime_model.md §6).
    resolved_outputs: Vec<Option<ResolvedOutput>>,
    /// Per output name, its index among the declared outputs, found on
    /// the first pull by name: what a pull by name resolves its name
    /// through, once, before it takes the path of a pull by index.
    output_positions: std::collections::HashMap<String, usize>,
    /// The coordinates set through the `Kernel` trait, pending
    /// evaluation; `stale` means a write happened since the last
    /// evaluation round.
    drive: crate::compile::Drive,
    /// Per slot: the slot holds `None` (none_semantics.md Rule 1):
    /// an unset extern, or an output of a step that propagated one.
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
    /// Whether this kernel's provenance mode skips current steps
    /// (push-side); a mode without per-step skipping runs every step
    /// in the cone once per round.
    use_clean: bool,
    /// The dirty-register plan: what each input invalidates, what each
    /// output needs.
    plan: std::sync::Arc<crate::compile::Invalidation>,
    /// Per slot: the step that writes it, which says whether an output
    /// has been computed yet (`output_cell_for`).
    slot_step: std::sync::Arc<[Option<usize>]>,
    /// Where each step came from, for the failure path (engines.md §3.4).
    sites: std::sync::Arc<crate::compile::Attribution>,
    /// The step running, for the failure path.
    cur_step: usize,
    /// Every step, in order: what `eval` runs.
    all: std::sync::Arc<[usize]>,
    /// Per input slot, the steps an input change marks not current:
    /// the plan's dependents in a push mode; in a raw or pull-only
    /// mode, which never consult a pure step's currency, only the side
    /// channels among them (an optimization over the plan, not a change
    /// to it).
    dirty: std::sync::Arc<[Vec<usize>]>,
    /// The steps that are never current.
    volatile_steps: std::sync::Arc<[usize]>,
    /// The compile-constant steps: run when the program was built, and
    /// current from then on in every kernel of it.
    constant_steps: std::sync::Arc<[usize]>,
    /// An extern is unset, so any slot downstream of it may hold `None`
    /// (engines.md §3.3).
    any_none: bool,
    /// Per step: its node answered `None` for present inputs on its
    /// last run (`compile::note_answer`).
    answered: Vec<bool>,
    /// How many steps of `answered` hold `true`: while any does, or an
    /// extern is unset, or a step answers over typed values, the steps
    /// run under the mask; otherwise no slot holds `None`, and they run
    /// on the none-free path ([`KernelCore::masked`]).
    answered_count: usize,
    /// A step answers `None` over typed values (`answers_typed`), which
    /// writes the mask on every run: the steps always run under it.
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
    /// The compile-constant steps whose node answered `None` when the
    /// build folded them, which `answered` holds for the kernel's life.
    folded_answered: std::sync::Arc<[usize]>,
    /// The program's stand-in steps a kernel's initialization relinks,
    /// shared by every kernel of the program; `None` for a program with
    /// none.
    late: Option<std::sync::Arc<LateLinks>>,
    /// Per link of `late`, the number of the node the kernel's
    /// initialization bound it to
    /// ([`UNSET`](crate::library::late::UNSET) until one does).
    late_ids: Box<[u64]>,
}

impl Clone for KernelCore {
    fn clone(&self) -> Self {
        let mut core = KernelCore {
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
            nodes: self.nodes.clone(),
            externs: self.externs.clone(),
            traversals: self.traversals.clone(),
            resolved_outputs: self.resolved_outputs.clone(),
            output_positions: self.output_positions.clone(),
            drive: self.drive.clone(),
            none: self.none.clone(),
            ran: self.ran.clone(),
            epoch: self.epoch,
            all_ran: self.all_ran,
            clean: self.clean.clone(),
            use_clean: self.use_clean,
            plan: self.plan.clone(),
            slot_step: self.slot_step.clone(),
            sites: self.sites.clone(),
            cur_step: self.cur_step,
            all: self.all.clone(),
            dirty: self.dirty.clone(),
            volatile_steps: self.volatile_steps.clone(),
            constant_steps: self.constant_steps.clone(),
            any_none: self.any_none,
            answered: self.answered.clone(),
            answered_count: self.answered_count,
            typed_answers: self.typed_answers,
            kept_none: self.kept_none.clone(),
            folded_none: self.folded_none.clone(),
            folded_answered: self.folded_answered.clone(),
            late: self.late.clone(),
            late_ids: self.late_ids.clone(),
        };
        core.republish_refs();
        core
    }
}

impl KernelCore {
    crate::compile::shared_core_methods!();
    /// Whether step `i` can fail: a closure runs a node's Rust body,
    /// which may panic.
    #[inline]
    fn step_can_fail(&self, _i: usize) -> bool {
        true
    }

    /// [`Self::step_can_fail`] with the presence of a `None` given
    /// (`any_none`: some slot holds one): the same answer either way
    /// here.
    fn step_can_fail_when(&self, _i: usize, _any_none: bool) -> bool {
        true
    }

    /// A `None` entered the kernel or the last one left it. Nothing
    /// here depends on which: every step is a closure, and whether one
    /// can fail does not change.
    fn none_presence_changed(&mut self) {}

    /// The program's identity: its step list, which every kernel created
    /// from the program and every fork shares, and no other program has,
    /// whichever list a kernel's initialization relinked it to.
    fn program_identity(&self) -> usize {
        let steps = self.late.as_ref().map_or(&self.steps, |late| &late.base);
        std::sync::Arc::as_ptr(steps) as *const () as usize
    }

    /// Relink the steps that stand in for the late node whose number is
    /// the first of `slots` (each `(input, word)` its initialization
    /// wrote) to `node`, the node of that number ([`LateLinks`]): the
    /// kernel runs the list for the nodes its late constants bound from
    /// here on. `true` when the list changed.
    fn relink(
        &mut self,
        slots: &[(usize, u64)],
        node: &std::sync::Arc<dyn crate::ast::PolydatNode>,
    ) -> bool {
        let Some(late) = &self.late else {
            return false;
        };
        let Some((key_slot, id)) = slots
            .first()
            .and_then(|&(input, id)| Some((self.externs.input_slot(input)?, id)))
        else {
            return false;
        };
        let mut changed = false;
        for (k, link) in late.links.iter().enumerate() {
            if link.key_slot == key_slot {
                late.relink(k, id, node.as_ref());
                changed |= std::mem::replace(&mut self.late_ids[k], id) != id;
            }
        }
        if changed {
            self.steps = late.list(&self.late_ids);
        }
        changed
    }

    /// Run the program's own steps again, no node bound: what a kernel
    /// created from the program starts with. `true` when the list
    /// changed.
    fn unlink(&mut self) -> bool {
        let Some(late) = &self.late else {
            return false;
        };
        self.late_ids.fill(crate::library::late::UNSET);
        let changed = !std::sync::Arc::ptr_eq(&self.steps, &late.base);
        self.steps = std::sync::Arc::clone(&late.base);
        changed
    }

    /// The program node the step now running belongs to, for the
    /// failure path (engines.md §3.4). On this tier a step is one node, so the
    /// step index is the node index. Read by `run_guarded`.
    #[inline]
    fn failing_node(&self) -> usize {
        self.cur_step
    }

    /// The slots step `i` reads, for the failure path
    /// (`settle_failure`).
    fn step_input_slots(&self, i: usize) -> &[usize] {
        &self.steps[i].input_slots
    }

    /// The slots step `i` writes, for the failure path.
    fn step_output_slots(&self, i: usize) -> &[usize] {
        &self.steps[i].output_slots
    }

    /// The first program node of step `i` in the canonical order, for
    /// the failure path: on this tier a step is one node, and its
    /// index is the node's.
    fn step_first_node(&self, i: usize) -> usize {
        i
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
    /// on the none-free path. On the none-free path a step whose op
    /// answers `None` puts the first `None` in the kernel, and the
    /// steps after it in `order` run under the mask.
    #[inline(always)]
    fn run_order_in<const MASKED: bool>(&mut self, order: &[usize]) {
        let steps = &self.steps;
        for &i in order {
            if self.all_ran || self.ran[i] == self.epoch {
                continue;
            }
            let step = &steps[i];
            // A pure step may be recomputed redundantly in a mode
            // without per-step skipping; a side channel and a folded
            // constant may not.
            if (self.use_clean || step.guarded) && self.clean[i] && !step.volatile {
                self.ran[i] = self.epoch;
                continue;
            }
            self.cur_step = i;
            if MASKED {
                let answer = run_step(
                    step,
                    true,
                    &self.nodes,
                    &mut self.buffer,
                    &mut self.none,
                    &mut self.gather_buf,
                    &mut self.scatter_buf,
                    &mut self.scratch,
                );
                self.ran[i] = self.epoch;
                self.clean[i] = !step.volatile;
                if step.answers {
                    crate::compile::note_answer(
                        &mut self.answered,
                        &mut self.answered_count,
                        &mut self.none,
                        self.any_none,
                        i,
                        answer,
                    );
                }
            } else {
                let answered_none = run_step_fast(
                    step,
                    &mut self.buffer,
                    &mut self.gather_buf,
                    &mut self.scatter_buf,
                    &mut self.scratch,
                );
                self.ran[i] = self.epoch;
                self.clean[i] = !step.volatile;
                if answered_none {
                    self.answered_none(i);
                    return self.run_order_masked(order);
                }
            }
        }
    }

    /// Step `i`'s op answered `None` on the none-free path: its outputs'
    /// bits are set and the answer noted, so the kernel runs under the
    /// mask from here on, until no step's answer is `None`.
    #[cold]
    #[inline(never)]
    fn answered_none(&mut self, i: usize) {
        for &s in &self.steps[i].output_slots {
            self.none[s] = true;
        }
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
    /// current for good. A step whose op answers `None` puts
    /// the first `None` in the kernel, and the steps after it run under
    /// the mask.
    #[inline]
    fn run_fresh(&mut self) {
        let steps = &self.steps;
        for (i, step) in steps.iter().enumerate() {
            if step.guarded {
                if self.clean[i] && !step.volatile {
                    continue;
                }
                self.cur_step = i;
                let answered_none = run_step_fast(
                    step,
                    &mut self.buffer,
                    &mut self.gather_buf,
                    &mut self.scatter_buf,
                    &mut self.scratch,
                );
                // Current once it has run: a side channel that fails
                // stays not current and runs again at the next read
                // (engines.md §3.5).
                self.clean[i] = !step.volatile;
                if answered_none {
                    return self.fresh_answered_none(i);
                }
            } else {
                self.cur_step = i;
                let answered_none = run_step_fast(
                    step,
                    &mut self.buffer,
                    &mut self.gather_buf,
                    &mut self.scatter_buf,
                    &mut self.scratch,
                );
                if answered_none {
                    return self.fresh_answered_none(i);
                }
            }
        }
        self.all_ran = true;
    }

    /// Step `i`'s op answered `None` in [`Self::run_fresh`]: the steps
    /// up to it have run in the round, and the rest run under the mask.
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

    /// Every step is a closure.
    fn plan(&self) -> crate::EnginePlan {
        crate::EnginePlan {
            closure_steps: self.steps.len(),
            ..Default::default()
        }
    }
}

/// Build kernel core from raw step data. `use_clean` is whether the
/// kernel's provenance mode skips current steps.
#[allow(clippy::too_many_arguments)]
fn build_core(
    coord_count: usize,
    total_slots: usize,
    steps: Vec<P2Step>,
    output_map: HashMap<String, usize>,
    ref_slots: Vec<bool>,
    extras: P2Extras,
    use_clean: bool,
    engine: crate::compile::select::Engine,
) -> Result<KernelCore, crate::KernelError> {
    let P2Extras {
        output_types,
        externs,
        input_dependents,
        attribution,
        nodes,
        mut folds,
    } = extras;
    let max_inputs = steps.iter().map(|s| s.input_slots.len()).max().unwrap_or(0);
    let max_outputs = steps
        .iter()
        .map(|s| s.output_slots.len())
        .max()
        .unwrap_or(0);
    let mut scratch: Vec<ScratchBuf> = Vec::new();
    let mut ref_scratch: Vec<(usize, usize)> = Vec::new();
    let mut compiled_steps: Vec<CompiledStep> = Vec::with_capacity(steps.len());
    let late: Vec<Option<(Vec<PortType>, Vec<ScratchElem>)>> = steps
        .iter()
        .map(|s| s.late_own.clone().map(|own| (own, s.scratch.clone())))
        .collect();
    for (node, step) in steps.into_iter().enumerate() {
        compiled_steps.push({
            let start = scratch.len();
            scratch.extend(step.scratch.iter().map(|e| ScratchBuf::new(*e)));
            let pairs = crate::compile::assembly::scratch_pairs(
                &step.name,
                &step.ref_output_starts,
                &step.scratch,
                start,
            );
            // Every node is a step, in node order, so the step's index
            // is its node's.
            let none_path = match &step.typed_eval {
                None => None,
                Some(wire_types) => {
                    let refused = |reason| crate::KernelError::Refused { engine, reason };
                    let members = crate::compile::none_path::Members::of(
                        nodes[node].as_ref(),
                        wire_types,
                        engine,
                        &step.scratch,
                        start,
                    )
                    .map_err(refused)?;
                    Some(
                        crate::compile::none_path::NonePath::new(
                            nodes[node].as_ref(),
                            node,
                            wire_types,
                            &step.output_slots,
                            &pairs,
                            members,
                        )
                        .map_err(refused)?,
                    )
                }
            };
            ref_scratch.extend(pairs);
            CompiledStep {
                answers_typed: step.answers_none && !step.op.says_none(),
                // An op that can say `None` answers one whatever the node
                // declares.
                answers: step.answers_none || step.op.says_none(),
                op: step.op,
                input_slots: step.input_slots,
                output_slots: step.output_slots,
                scratch_range: (start, scratch.len()),
                none_path,
                takes_none: step.takes_none,
                volatile: step.volatile,
                constant: step.constant,
                guarded: step.side || step.constant,
            }
        });
    }
    let mut slot_step: Vec<Option<usize>> = vec![None; total_slots];
    for (i, step) in compiled_steps.iter().enumerate() {
        for &s in &step.output_slots {
            slot_step[s] = Some(i);
        }
    }
    let typed_answers = compiled_steps.iter().any(|s| s.answers_typed);
    let step_inputs: Vec<&[usize]> = compiled_steps
        .iter()
        .map(|s| s.input_slots.as_slice())
        .collect();
    let step_outputs: Vec<&[usize]> = compiled_steps
        .iter()
        .map(|s| s.output_slots.as_slice())
        .collect();
    let plan = crate::compile::Invalidation::from_provenance(
        input_dependents,
        &step_inputs,
        &step_outputs,
        &output_map,
        total_slots,
    );
    let dirty: Vec<Vec<usize>> = plan
        .input_dependents
        .iter()
        .map(|deps| {
            if use_clean {
                deps.clone()
            } else {
                deps.iter()
                    .copied()
                    .filter(|&i| compiled_steps[i].guarded)
                    .collect()
            }
        })
        .collect();
    let volatile_steps: Vec<usize> = (0..compiled_steps.len())
        .filter(|&i| compiled_steps[i].volatile)
        .collect();
    let mut buffer = vec![0u64; total_slots];
    let mut none = vec![false; total_slots];
    let any_none = externs.seed(&mut buffer, Some(&mut none));
    let step_count = compiled_steps.len();
    let constants: Vec<usize> = compiled_steps
        .iter()
        .enumerate()
        .filter(|(_, s)| s.constant)
        .map(|(i, _)| i)
        .collect();
    let mut core = KernelCore {
        engine,
        buffer: buffer.into(),
        coord_count,
        steps: compiled_steps.into(),
        output_map,
        gather_buf: crate::kernel::lines::Lines::filled(max_inputs, 0),
        scatter_buf: crate::kernel::lines::Lines::filled(max_outputs, 0),
        scratch: scratch.into(),
        ref_slots,
        ref_scratch,
        output_types,
        nodes,
        externs,
        traversals: Vec::new().into(),
        resolved_outputs: Vec::new(),
        output_positions: std::collections::HashMap::new(),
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
        use_clean,
        plan: std::sync::Arc::new(plan.without_constants(&constants)),
        slot_step: slot_step.into(),
        sites: attribution,
        cur_step: 0,
        all: (0..step_count).collect::<Vec<usize>>().into(),
        dirty: dirty.into(),
        volatile_steps: volatile_steps.into(),
        constant_steps: constants.as_slice().into(),
        any_none,
        answered: vec![false; step_count],
        answered_count: 0,
        typed_answers,
        kept_none: Vec::new().into(),
        folded_none: Vec::new().into(),
        folded_answered: Vec::new().into(),
        late: None,
        late_ids: Box::default(),
    };
    core.publish_scratch_refs();
    // The compile-constant fold of the runtime model, on this engine:
    // every compile-constant node is folded at build, once per source,
    // through its node's `eval` (`compile::fold`), so what is knowable
    // at build is known at build and fails at build. Each constant step
    // is seeded with its node's values and is current from then on: no
    // run of any kernel of the program runs it (`guarded`).
    folds.fold(&core.nodes, &core.sites)?;
    let mut folded_none: Vec<usize> = Vec::new();
    let mut folded_answered: Vec<usize> = Vec::new();
    for &i in &constants {
        let none = folds.seed(
            &[i],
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
    // A `None` a step answers for present inputs, or one the fold
    // seeded, reaches the steps downstream of it, and only those: their
    // slots keep their bits when the last unset extern leaves while an
    // answer is `None`.
    let sources: Vec<bool> = (0..step_count)
        .map(|i| core.steps[i].answers || folded_answered.contains(&i))
        .collect();
    if sources.contains(&true) {
        let inputs: Vec<&[usize]> = core
            .steps
            .iter()
            .map(|s| s.input_slots.as_slice())
            .collect();
        let outputs: Vec<&[usize]> = core
            .steps
            .iter()
            .map(|s| s.output_slots.as_slice())
            .collect();
        core.kept_none =
            crate::compile::fold::downstream_slots(&inputs, &outputs, &sources, total_slots).into();
    }
    // A constant `None` is held in the mask for the kernel's life, as
    // an answer its step does not give again.
    for &i in &folded_answered {
        core.answered[i] = true;
    }
    core.answered_count = folded_answered.len();
    core.folded_none = folded_none.into();
    core.folded_answered = folded_answered.into();
    // The nodes are kept only where a step evaluates one over typed
    // values (`compile::none_path`).
    if core.steps.iter().all(|s| s.none_path.is_none()) {
        core.nodes = std::sync::Arc::new(Vec::new());
    }
    if let Some(links) = LateLinks::of(&core.steps, late) {
        core.late_ids = vec![crate::library::late::UNSET; links.links.len()].into();
        core.late = Some(std::sync::Arc::new(links));
    }
    core.drive.stale = true;
    Ok(core)
}

/// The provenance of every slot, from the steps' output slots
/// ([`crate::compile::slot_provenance`]).
fn compute_slot_provenance(
    coord_count: usize,
    total_slots: usize,
    input_dependents: &[Vec<usize>],
    steps: &[CompiledStep],
) -> Vec<crate::kernel::ProvMask> {
    let outs: Vec<&[usize]> = steps.iter().map(|s| s.output_slots.as_slice()).collect();
    crate::compile::slot_provenance(coord_count, total_slots, &outs, input_dependents)
}

// ── The writes, which the two tiers spell differently ──────────

/// Setting an extern and dirtying what it reaches. The hybrid writes
/// these itself: its `mark_input_changed` walks a plan it rebuilds when
/// `use_clean` changes, and its `mark_all_dirty` is empty on the mode
/// that runs every step anyway. Everything a compiled kernel reads
/// rather than writes is [`crate::compile::kernel_accessors`], shared
/// with the hybrid.
macro_rules! closure_writes {
    () => {
        /// Write an extern by name, whatever its kind: the typed write
        /// under the const guard of `set_input`. The value must be of
        /// the declared port type. Every kind is written through at
        /// once, and every step downstream of the extern reruns.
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

        /// Relink the steps that stand in for the late node of `slots`'s
        /// number to `node` (`KernelCore::relink`).
        fn relink_late(
            &mut self,
            slots: &[(usize, u64)],
            node: &std::sync::Arc<dyn crate::ast::PolydatNode>,
        ) {
            if self.core.relink(slots, node) {
                self.steps_changed();
            }
        }

        /// Run the program's own steps again (`KernelCore::unlink`).
        fn unlink_late(&mut self) {
            if self.core.unlink() {
                self.steps_changed();
            }
        }

        /// Every step downstream of a coordinate reruns at the next
        /// evaluation: the state a kernel created from a shared program
        /// starts in.
        fn mark_all_dirty(&mut self) {
            for i in 0..self.core.coord_count {
                self.mark_input_changed(i);
            }
        }
    };
}

// ═══════════════════════════════════════════════════════════════
// Raw: no provenance, no cone guard. Eval runs all steps.
// ═══════════════════════════════════════════════════════════════

#[derive(Clone)]
/// The closure tier with no provenance: every evaluation runs every step.
pub struct CompiledKernelRaw {
    core: KernelCore,
    /// The steps a round runs ([`RoundSteps`]), made by the first
    /// rounds on the kernel and shared by its clones.
    round_steps: Option<std::sync::Arc<RoundSteps>>,
}

/// What one round of [`SlotRounds`](crate::kernel::SlotRounds) runs on
/// the closure tier: every step of the program but its copies and its
/// compile-constant steps, in step order, each reading its inputs from
/// the slot its copies lead back to.
///
/// A copy (`identity`, the compiler's `__port_` passthrough) writes no
/// value of its own, and every slot is written by one step, so a slot
/// a copy writes holds, after the round, what the slot it copies holds:
/// a round reads the copied slot itself (`alias`), and runs no copy. A
/// compile-constant step's slots were seeded when the program was
/// built, and no run writes them again. So a round runs the same
/// operations over the same bits, in the same order, as a fresh
/// evaluation's [`KernelCore::run_fresh`], with none of its per-step
/// bookkeeping: what the round's caller reads after it is read through
/// `alias` too.
struct RoundSteps {
    /// The steps a round runs, in step order.
    steps: Box<[RoundStep]>,
    /// Per slot, the slot whose value it holds after a round: itself,
    /// or, for a slot a copy writes, the slot the copies lead back to.
    alias: Box<[usize]>,
}

/// One step of [`RoundSteps`]: the step's position, and the slots it
/// reads, each through the copies that lead to it.
struct RoundStep {
    step: usize,
    inputs: Box<[usize]>,
}

impl RoundSteps {
    /// The round of `steps`, a program of `slots` slots.
    fn of(steps: &[CompiledStep], slots: usize) -> Self {
        let mut alias: Vec<usize> = (0..slots).collect();
        let mut round = Vec::with_capacity(steps.len());
        for (i, step) in steps.iter().enumerate() {
            if step.constant {
                continue;
            }
            if matches!(step.op, StepOp::Copy) {
                for (&from, &to) in step.input_slots.iter().zip(&step.output_slots) {
                    alias[to] = alias[from];
                }
                continue;
            }
            round.push(RoundStep {
                step: i,
                inputs: step.input_slots.iter().map(|&s| alias[s]).collect(),
            });
        }
        RoundSteps {
            steps: round.into(),
            alias: alias.into(),
        }
    }
}

impl CompiledKernelRaw {
    pub(crate) fn new(
        coord_count: usize,
        total_slots: usize,
        steps: Vec<P2Step>,
        output_map: HashMap<String, usize>,
        ref_slots: Vec<bool>,
        extras: P2Extras,
    ) -> Result<Self, crate::KernelError> {
        Ok(Self {
            core: build_core(
                coord_count,
                total_slots,
                steps,
                output_map,
                ref_slots,
                extras,
                false,
                Engine::Closures(Provenance::Raw),
            )?,
            round_steps: None,
        })
    }

    /// The plan invalidates what depends on the input; this mode runs
    /// every step of a cone once per round regardless.
    fn mark_input_changed(&mut self, slot: usize) {
        self.core.dirty_input(slot);
    }

    /// The kernel runs another list of steps: the rounds are made from
    /// it again, by the next rounds.
    fn steps_changed(&mut self) {
        self.round_steps = None;
    }

    /// The `Kernel` trait put a coordinate. This kernel keeps no
    /// pull-side guard, so there is nothing to note.
    #[inline]
    fn note_put(&mut self) {}

    /// The slot surface put the coordinate at `slot`. This kernel keeps
    /// no changed-input mask, so there is nothing to note.
    #[inline]
    fn note_slot_put(&mut self, _slot: usize) {}

    /// Evaluate every step for `coords`, a put of each coordinate it
    /// reaches: a new round.
    #[inline]
    pub fn eval_coords(&mut self, coords: &[u64]) {
        self.put_slot_coords(coords);
        self.core.drive.stale = true;
        self.core.eval_all();
    }

    /// Eval + return a specific slot. No cone guard — always evaluates.
    #[inline]
    pub(crate) fn eval_for_slot(&mut self, coords: &[u64], slot: usize) -> u64 {
        self.core.guard_ref_slot(slot);
        self.eval_coords(coords);
        self.core.buffer[slot]
    }

    /// This kernel as rounds over its slots, when no step is a side
    /// channel, whose run a round would have to track per written slot.
    /// A `None` a step answers is kept in the mask as on any
    /// evaluation, and a round that ends with one on a slot it reads
    /// says so.
    fn as_slot_rounds(&mut self) -> Option<&mut dyn crate::kernel::SlotRounds> {
        let side = self.core.dirty.iter().any(|steps| !steps.is_empty());
        (!side).then_some(self as &mut dyn crate::kernel::SlotRounds)
    }

    /// Run `rounds`, the rounds of one fold, over the program's
    /// [`RoundSteps`], under one catch. A step's failure is reported by
    /// running the failing round again as an evaluation, whose failure
    /// path names the node as every run's does (engines.md §3.4): the
    /// round's inputs are in the buffer, and the evaluation computes
    /// every other slot from them. After the rounds nothing of the
    /// program is current, so a read runs a new round, but where a
    /// round read a `None`: that round was an evaluation, and its
    /// outputs are current for the typed surface.
    fn caught_rounds(
        &mut self,
        rounds: impl FnOnce(&mut Self, &RoundSteps) -> crate::kernel::RoundsEnd,
    ) -> crate::kernel::RoundsEnd {
        let slots = self.core.buffer.len();
        let plan =
            std::sync::Arc::clone(self.round_steps.get_or_insert_with(|| {
                std::sync::Arc::new(RoundSteps::of(&self.core.steps, slots))
            }));
        self.core.begin_epoch();
        let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rounds(self, &plan)));
        drop(capture);
        match outcome {
            // The round that read a `None` was an evaluation, which left
            // the program current for the typed surface to read.
            Ok(end @ crate::kernel::RoundsEnd::NoneRead(_)) => end,
            Ok(end) => {
                self.core.drive.stale = true;
                end
            }
            Err(payload) => {
                self.core.drive.stale = true;
                self.core.eval_all();
                std::panic::resume_unwind(payload)
            }
        }
    }

    /// One round over the slots its caller wrote: the program's
    /// [`RoundSteps`] when no slot holds `None` ([`KernelCore::masked`]),
    /// and an evaluation otherwise. A step whose op answers `None` ends
    /// the round's steps there, and the round is run again as an
    /// evaluation, which carries the `None` under the mask. `Some` when
    /// a slot of `reads` holds `None` after the round, the end of the
    /// rounds there.
    #[inline(always)]
    fn round(
        &mut self,
        plan: &RoundSteps,
        reads: &[usize],
        round: u64,
    ) -> Option<crate::kernel::RoundsEnd> {
        if !self.core.masked() {
            let core = &mut self.core;
            let steps = &*core.steps;
            let whole = plan.steps.iter().all(|r| {
                !run_op_over(
                    &steps[r.step],
                    &r.inputs,
                    &mut core.buffer,
                    &mut core.gather_buf,
                    &mut core.scatter_buf,
                    &mut core.scratch,
                )
            });
            if whole {
                return None;
            }
        }
        self.core.drive.stale = true;
        self.core.eval_all();
        // An evaluation writes every slot, its copies' among them, so
        // the slots `alias` names hold what the round's outputs hold.
        if self.core.masked() && reads.iter().any(|&slot| self.core.none[slot]) {
            return Some(crate::kernel::RoundsEnd::NoneRead(round));
        }
        None
    }

    crate::compile::kernel_accessors!();
    closure_writes!();
}

impl crate::kernel::SlotRounds for CompiledKernelRaw {
    fn round_input(&self, index: usize) -> Option<(usize, PortType)> {
        self.core.externs.round_slot(index)
    }

    fn round_output(&self, index: usize) -> Option<(usize, PortType)> {
        let name = self.core.externs.output_names().get(index)?;
        let ty = self.core.output_types.get(name).copied()?;
        (crate::ast::SlotShape::slot_width(&ty) == 1 || ty == crate::ast::PortType::Str)
            .then(|| (self.core.output_map[name], ty))
    }

    /// Rounds over the slots written, each running every step but the
    /// copies and the constants ([`RoundSteps`]); a round under the
    /// mask is an evaluation, as [`Self::eval_coords`] begins one.
    fn rounds(
        &mut self,
        writes: &mut [(usize, u64)],
        reads: &[usize],
        out: &mut [u64],
        feed: &mut crate::kernel::RoundFeed<'_>,
    ) -> crate::kernel::RoundsEnd {
        self.caught_rounds(|kernel, plan| {
            let mut round = 0u64;
            while feed(writes, out) {
                for &(slot, bits) in writes.iter() {
                    kernel.core.buffer[slot] = bits;
                }
                if let Some(end) = kernel.round(plan, reads, round) {
                    return end;
                }
                for (o, &slot) in out.iter_mut().zip(reads) {
                    *o = kernel.core.buffer[plan.alias[slot]];
                }
                round += 1;
            }
            crate::kernel::RoundsEnd::Done
        })
    }

    /// The rounds of one range over the slots written, as
    /// [`Self::rounds`] runs rounds: the accumulator a round answers is
    /// carried into the next from the slot its copies lead back to.
    fn range_rounds(
        &mut self,
        range: &crate::kernel::RangeRounds,
        carry: &[(usize, usize, usize)],
        reads: &[usize],
        out: &mut [u64],
    ) -> crate::kernel::RoundsEnd {
        self.caught_rounds(|kernel, plan| {
            let mut value = range.first;
            for &(member, _, to) in carry {
                kernel.core.buffer[to] = out[member];
            }
            for round in 0..range.count {
                if round > 0 {
                    for &(_, from, to) in carry {
                        kernel.core.buffer[to] = kernel.core.buffer[plan.alias[from]];
                    }
                }
                if let Some(slot) = range.element {
                    kernel.core.buffer[slot] = value;
                }
                value = value.wrapping_add(range.step);
                if let Some(end) = kernel.round(plan, reads, round) {
                    return end;
                }
            }
            for (o, &slot) in out.iter_mut().zip(reads) {
                *o = kernel.core.buffer[plan.alias[slot]];
            }
            crate::kernel::RoundsEnd::Done
        })
    }
}

// ═══════════════════════════════════════════════════════════════
// Push: per-step skip, no cone guard. A changed input invalidates
// its dependents through the plan; a current step is skipped.
// ═══════════════════════════════════════════════════════════════

#[derive(Clone)]
/// The closure tier with per-step skipping: a changed input invalidates
/// its dependents through the plan, and a current step is skipped.
pub struct CompiledKernelPush {
    core: KernelCore,
}

impl CompiledKernelPush {
    /// The kernel runs another list of steps: nothing of this mode is
    /// made from them.
    fn steps_changed(&mut self) {}

    pub(crate) fn new(
        coord_count: usize,
        total_slots: usize,
        steps: Vec<P2Step>,
        output_map: HashMap<String, usize>,
        input_dependents: Vec<Vec<usize>>,
        ref_slots: Vec<bool>,
        extras: P2Extras,
    ) -> Result<Self, crate::KernelError> {
        // The plan in `extras` carries the dependents.
        let _ = input_dependents;
        Ok(Self {
            core: build_core(
                coord_count,
                total_slots,
                steps,
                output_map,
                ref_slots,
                extras,
                true,
                Engine::Closures(Provenance::Push),
            )?,
        })
    }

    /// The `Kernel` trait put a coordinate. This kernel keeps no
    /// pull-side guard, so there is nothing to note.
    #[inline]
    fn note_put(&mut self) {}

    /// The slot surface put the coordinate at `slot`. This kernel keeps
    /// no changed-input mask, so there is nothing to note.
    #[inline]
    fn note_slot_put(&mut self, _slot: usize) {}

    /// Every step downstream of the slot reruns.
    fn mark_input_changed(&mut self, slot: usize) {
        self.core.dirty_input(slot);
    }

    /// Evaluate every step that is not current for `coords`, a put of
    /// each coordinate it reaches: a new round.
    #[inline]
    pub fn eval_coords(&mut self, coords: &[u64]) {
        self.put_slot_coords(coords);
        self.core.drive.stale = true;
        self.core.eval_all();
    }

    /// Eval + return a specific slot. No cone guard — always enters eval loop.
    #[inline]
    pub(crate) fn eval_for_slot(&mut self, coords: &[u64], slot: usize) -> u64 {
        self.core.guard_ref_slot(slot);
        self.eval_coords(coords);
        self.core.buffer[slot]
    }

    crate::compile::kernel_accessors!();
    closure_writes!();
}

// ═══════════════════════════════════════════════════════════════
// Pull: cone guard only, no per-step skip.
// The slot surface's puts join changed_mask. eval_for_slot checks
// the cone, then runs ALL steps if a put reaches it.
// ═══════════════════════════════════════════════════════════════

#[derive(Clone)]
/// The closure tier with the cone guard: an output whose cone no changed
/// input reaches is not recomputed.
pub struct CompiledKernelPull {
    core: KernelCore,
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

impl CompiledKernelPull {
    /// The kernel runs another list of steps: nothing of this mode is
    /// made from them.
    fn steps_changed(&mut self) {}

    pub(crate) fn new(
        coord_count: usize,
        total_slots: usize,
        steps: Vec<P2Step>,
        output_map: HashMap<String, usize>,
        input_dependents: &[Vec<usize>],
        ref_slots: Vec<bool>,
        extras: P2Extras,
    ) -> Result<Self, crate::KernelError> {
        let core = build_core(
            coord_count,
            total_slots,
            steps,
            output_map,
            ref_slots,
            extras,
            false,
            Engine::Closures(Provenance::Pull),
        )?;
        let slot_provenance =
            compute_slot_provenance(coord_count, total_slots, input_dependents, &core.steps);
        Ok(Self {
            core,
            slot_provenance,
            changed_mask: crate::kernel::ProvMask::empty(),
            force_run: true,
        })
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

    /// The next guarded evaluation runs whatever the mask says: an
    /// extern is not in it.
    fn mark_input_changed(&mut self, slot: usize) {
        self.core.dirty_input(slot);
        self.force_run = true;
    }

    /// Evaluate eagerly (no cone guard), a put of each coordinate
    /// `coords` reaches. Runs all steps: a new round.
    #[inline]
    pub fn eval_coords(&mut self, coords: &[u64]) {
        self.put_slot_coords(coords);
        self.core.drive.stale = true;
        self.core.eval_all();
        self.evaluated();
    }

    /// Cone guard: if no input in the output's provenance changed
    /// since every step last ran, the slot is current and nothing
    /// runs. Otherwise run ALL steps (no per-node skip).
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

    crate::compile::kernel_accessors!();
    closure_writes!();
}

// ═══════════════════════════════════════════════════════════════
// PushPull: push-side per-step skip + pull-side cone guard.
// Full optimization.
// ═══════════════════════════════════════════════════════════════

#[derive(Clone)]
/// The closure tier with per-step skipping and the cone guard.
pub struct CompiledKernelPushPull {
    core: KernelCore,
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

impl CompiledKernelPushPull {
    /// The kernel runs another list of steps: nothing of this mode is
    /// made from them.
    fn steps_changed(&mut self) {}

    pub(crate) fn new(
        coord_count: usize,
        total_slots: usize,
        steps: Vec<P2Step>,
        output_map: HashMap<String, usize>,
        input_dependents: Vec<Vec<usize>>,
        ref_slots: Vec<bool>,
        extras: P2Extras,
    ) -> Result<Self, crate::KernelError> {
        let core = build_core(
            coord_count,
            total_slots,
            steps,
            output_map,
            ref_slots,
            extras,
            true,
            Engine::Closures(Provenance::PushPull),
        )?;
        let slot_provenance =
            compute_slot_provenance(coord_count, total_slots, &input_dependents, &core.steps);
        Ok(Self {
            core,
            slot_provenance,
            changed_mask: crate::kernel::ProvMask::empty(),
            force_run: true,
        })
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

    /// Every step downstream of the slot reruns, and the next guarded
    /// evaluation runs whatever the mask says.
    fn mark_input_changed(&mut self, slot: usize) {
        self.core.dirty_input(slot);
        self.force_run = true;
    }

    /// Eval with push-side skip (no cone guard), a put of each
    /// coordinate `coords` reaches: a new round.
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

    crate::compile::kernel_accessors!();
    closure_writes!();
}

// ── The engine-independent surface (engines.md §3.5) ──────

use crate::compile::select::{Engine, Provenance};

crate::compile::impl_kernel_trait!(CompiledKernelRaw, slot_rounds);
crate::compile::impl_kernel_trait!(CompiledKernelPush);
crate::compile::impl_kernel_trait!(CompiledKernelPull);
crate::compile::impl_kernel_trait!(CompiledKernelPushPull);
crate::compile::impl_slot_kernel!(CompiledKernelRaw);
crate::compile::impl_slot_kernel!(CompiledKernelPush);
crate::compile::impl_slot_kernel!(CompiledKernelPull);
crate::compile::impl_slot_kernel!(CompiledKernelPushPull);

/// One step under the mask: none_semantics.md Rules 1 and 2, then
/// gather, run the closure, scatter. With a `None` among its inputs, a
/// node that does not accept one emits `None` on every output without
/// running, and a node that does is evaluated over typed values, since
/// a closure cannot be told which of its slots is `None`. A node that
/// may answer `None` for present inputs says so through its op
/// ([`StepOp::Maybe`]), and the step writes the `None` into the mask;
/// one whose op cannot say so is evaluated over typed values on every
/// run. Every output's bit is written.
///
/// `check_inputs` says whether an input may hold `None`. Returns what
/// the node answered for inputs that all have a value when it may
/// answer `None` for them: `Some(true)` for `None`, `Some(false)` for a
/// value; `None` when it did not answer for present inputs, or cannot
/// answer `None` (`compile::note_answer`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_step(
    step: &CompiledStep,
    check_inputs: bool,
    nodes: &[Box<dyn crate::ast::PolydatNode>],
    buffer: &mut [u64],
    none: &mut [bool],
    gather: &mut [u64],
    scatter: &mut [u64],
    scratch: &mut [ScratchBuf],
) -> Option<bool> {
    let mut any_none = false;
    for (i, &s) in step.input_slots.iter().enumerate() {
        gather[i] = buffer[s];
        any_none |= check_inputs && none[s];
    }
    if any_none || step.answers_typed {
        // With a `None` input only a node that takes one runs; with
        // none, a node that may answer one runs over typed values.
        let path = match &step.none_path {
            Some(path) if step.takes_none || !any_none => Some(path),
            _ => None,
        };
        let Some(path) = path else {
            for &s in &step.output_slots {
                none[s] = true;
            }
            return None;
        };
        path.run_over(
            nodes,
            &step.input_slots,
            &step.output_slots,
            buffer,
            none,
            gather,
            scatter,
            scratch,
        );
        // The answer is `None` when any output is: a node may answer
        // `None` on some outputs and values on others
        // (`stability_profile`'s `settled_scale`), and a step whose
        // answer holds a `None` keeps the mask, so the bit stands while
        // the step is current and does not run again.
        return (!any_none).then(|| step.output_slots.iter().any(|&s| none[s]));
    }
    if matches!(step.op, StepOp::Copy) {
        for (&i, &o) in step.input_slots.iter().zip(&step.output_slots) {
            buffer[o] = buffer[i];
            none[o] = false;
        }
        return None;
    }
    let (n_in, n_out) = (step.input_slots.len(), step.output_slots.len());
    let answer = match &step.op {
        StepOp::Copy => unreachable!(),
        StepOp::U64(op) => {
            op(&gather[..n_in], &mut scatter[..n_out]);
            None
        }
        StepOp::Slot(op) => {
            op(
                &gather[..n_in],
                &mut scatter[..n_out],
                &mut scratch[step.scratch_range.0..step.scratch_range.1],
            );
            None
        }
        StepOp::Maybe(op) => {
            let answered = op(
                &gather[..n_in],
                &mut scatter[..n_out],
                &mut scratch[step.scratch_range.0..step.scratch_range.1],
            );
            if !answered {
                // The answer is `None`: the op wrote nothing, and the
                // slots keep their bits under the mask.
                for &s in &step.output_slots {
                    none[s] = true;
                }
                return Some(true);
            }
            Some(false)
        }
        StepOp::U64Maybe(op) => {
            if !op(&gather[..n_in], &mut scatter[..n_out]) {
                // As for `StepOp::Maybe`.
                for &s in &step.output_slots {
                    none[s] = true;
                }
                return Some(true);
            }
            Some(false)
        }
    };
    for (i, &s) in step.output_slots.iter().enumerate() {
        buffer[s] = scatter[i];
        none[s] = false;
    }
    answer
}

/// [`run_step`] when no slot holds `None` ([`KernelCore::masked`] is
/// false): gather, run, scatter, without the mask. Returns whether an
/// op that may answer `None` ([`StepOp::Maybe`]) did, having written
/// nothing; the caller then puts the `None` in the mask and runs the
/// steps after this one under it. An op that answers a value writes
/// no bit, since no step's answer is `None` while this path runs.
#[inline(always)]
fn run_step_fast(
    step: &CompiledStep,
    buffer: &mut [u64],
    gather: &mut [u64],
    scatter: &mut [u64],
    scratch: &mut [ScratchBuf],
) -> bool {
    if matches!(step.op, StepOp::Copy) {
        for (&i, &o) in step.input_slots.iter().zip(&step.output_slots) {
            buffer[o] = buffer[i];
        }
        return false;
    }
    run_op_over(step, &step.input_slots, buffer, gather, scatter, scratch)
}

/// The op of `step`, which is no copy, over the bits of `inputs`, the
/// slots it reads: gather, run, scatter, as [`run_step_fast`] runs a
/// step. Returns whether an op that may answer `None` did, having
/// written nothing. A round reads a step's inputs through the copies
/// that lead to them ([`RoundSteps`]), and every other run reads the
/// step's own input slots.
#[inline(always)]
fn run_op_over(
    step: &CompiledStep,
    inputs: &[usize],
    buffer: &mut [u64],
    gather: &mut [u64],
    scatter: &mut [u64],
    scratch: &mut [ScratchBuf],
) -> bool {
    let (n_in, n_out) = (inputs.len(), step.output_slots.len());
    let (gather, scatter) = (&mut gather[..n_in], &mut scatter[..n_out]);
    for (g, &s) in gather.iter_mut().zip(inputs) {
        *g = buffer[s];
    }
    match &step.op {
        StepOp::Copy => unreachable!("a copy runs no op"),
        StepOp::U64(op) => op(gather, scatter),
        StepOp::Slot(op) => op(
            gather,
            scatter,
            &mut scratch[step.scratch_range.0..step.scratch_range.1],
        ),
        StepOp::Maybe(op) => {
            let answered = op(
                gather,
                scatter,
                &mut scratch[step.scratch_range.0..step.scratch_range.1],
            );
            if !answered {
                return true;
            }
        }
        StepOp::U64Maybe(op) => {
            if !op(gather, scatter) {
                return true;
            }
        }
    }
    for (&s, &v) in step.output_slots.iter().zip(scatter.iter()) {
        buffer[s] = v;
    }
    false
}

#[cfg(all(test, feature = "bench-tiers"))]
mod line_tests {
    use crate::dsl::compile::{CompileOptions, compile_to_assembler};
    use crate::kernel::lines::LINE;

    /// A closure-tier kernel's scratch entries, which its steps rewrite
    /// per cycle, start a cache line of their own in every kernel, so no
    /// kernel another thread runs shares a line this one writes
    /// (`kernel::lines`).
    #[test]
    fn a_closure_kernel_keeps_its_scratch_entries_in_lines_of_its_own() {
        let src = "input cycle: u64\nh := hash(cycle)\ns := \"{h}-x\"\nt := \"{s}{h}\"\n";
        for _ in 0..3 {
            let kernel = compile_to_assembler(src, &CompileOptions::default())
                .expect("assembles")
                .compile_closures_raw()
                .expect("builds");
            let scratch = &kernel.core.scratch;
            assert!(!scratch.is_empty(), "the strings have scratch entries");
            assert!((scratch.as_ptr() as usize).is_multiple_of(LINE));
        }
    }
}

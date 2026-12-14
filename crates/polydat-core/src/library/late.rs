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
//! - A list parameter's late value takes the place of the list the
//!   program was typed with, whatever its length ([`LateParam::count`]),
//!   and a node built with other output ports than the program's is
//!   refused.
//! - [`LateNode`] stands in the graph for the node. Its wires are the
//!   node's own, the number's slot, then the native constants' slots.
//!   The interpreter binds the node it runs into the stand-in's binding
//!   entry ([`ScratchElem::Late`], [`LateBound`]) when the kernel is
//!   initialized and gathers only the node's own wires. The closure
//!   tier's initialization relinks the kernel to a list of steps in
//!   which the stand-in's step runs the node's own op
//!   (`compile::closures::LateLinks`, engines.md §3.7). Where a step is
//!   not relinked, the stand-in's closure finds the node's own closure by
//!   the number in a table the program keeps ([`ByNumber`]) and keeps
//!   nothing of the state's, but for a node whose closure keeps scratch
//!   of another layout than the step's ([`OwnScratch`]). Native code
//!   reads each constant from its slot where it bakes an immediate for a
//!   value known at build (`JitOp::Late`).
//! - The stand-in's kit says `None` where the template's does, and its
//!   members kit (`PolydatNode::compiled_slot_members`, `MembersSite`)
//!   finds the node's own by the number, so a node that answers `None`
//!   on some outputs alone runs where its literal runs, with the kit
//!   that says which.
//! - Until a kernel's first initialization sets it, a late node runs as
//!   its [`provisional`](LateMemo::provisional) node, the one the
//!   program was typed with ([`PROVISIONAL`]).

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

/// The number a late node's slot holds while the kernel's first
/// initialization has not set the node yet: the node built from the
/// placeholders the program was typed with ([`LateMemo::provisional`]).
/// What runs it then is an evaluation whose answer does not depend on
/// it (a native cone, segment or program that holds the node beside the
/// nodes of a `const` evaluated earlier), and setting the node writes
/// its slot, which marks everything downstream of it, so no answer
/// computed from the provisional node outlives initialization.
pub(crate) const PROVISIONAL: u64 = u64::MAX - 1;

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
    /// For a parameter that takes a list, how many constants the list
    /// the program was typed with has, from [`Self::index`] on: a
    /// kernel's list takes their place, whatever its own length. `None`
    /// for a parameter that takes one constant.
    pub(crate) count: Option<usize>,
}

/// How to build a node from its late values: the call as the compiler
/// lowered it, with a placeholder at each late constant, and the types
/// of the outputs the program was built for.
pub(crate) struct LateRecipe {
    pub(crate) func: String,
    pub(crate) wires: Vec<WireRef>,
    pub(crate) wire_types: Vec<PortType>,
    pub(crate) consts: Vec<ConstArg>,
    pub(crate) late: Vec<LateParam>,
    pub(crate) context: BuildContext,
    /// The template's output port types: a node built for a kernel's
    /// values has these, or the values are refused.
    pub(crate) outs: Vec<PortType>,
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
    /// The node built from the recipe's placeholders, numbered
    /// [`PROVISIONAL`]: built on the first ask.
    provisional: std::sync::OnceLock<Arc<dyn PolydatNode>>,
    /// Each node's `u64` closure, by number, where the template has
    /// one: what the stand-in's closure runs on every engine that runs
    /// closures.
    u64_ops: ByNumber<crate::ast::CompiledU64Op>,
    /// Each node's `u64` closure that may answer `None`, by number.
    maybe_ops: ByNumber<crate::ast::CompiledU64MaybeOp>,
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

/// The constants a list parameter of slot type `slot` takes for
/// `value`, one per element, as the compiler turns a list literal's
/// elements into the node's trailing constants: an integer below zero
/// is the negated literal, read as a float. Each element fits `slot`.
pub(crate) fn const_args_of_list(value: &Value, slot: SlotType) -> Result<Vec<ConstArg>, String> {
    let signed = |v: i64| {
        if v >= 0 {
            ConstArg::Int(v.unsigned_abs())
        } else {
            ConstArg::Float(v as f64)
        }
    };
    let elements: Vec<ConstArg> = match value {
        Value::VecU64(v) => v.as_slice().iter().map(|&n| ConstArg::Int(n)).collect(),
        Value::VecI64(v) => v.as_slice().iter().map(|&n| signed(n)).collect(),
        Value::VecI32(v) => v.as_slice().iter().map(|&n| signed(i64::from(n))).collect(),
        Value::VecI16(v) => v.as_slice().iter().map(|&n| signed(i64::from(n))).collect(),
        Value::VecI8(v) => v.as_slice().iter().map(|&n| signed(i64::from(n))).collect(),
        Value::VecF64(v) => v.as_slice().iter().map(|&x| ConstArg::Float(x)).collect(),
        Value::VecF32(v) => v
            .as_slice()
            .iter()
            .map(|&x| ConstArg::Float(f64::from(x)))
            .collect(),
        Value::VecBool(v) => v.as_slice().iter().map(|&b| ConstArg::Bool(b)).collect(),
        Value::VecStr(v) => v
            .as_slice()
            .iter()
            .map(|s| ConstArg::Str(s.to_string()))
            .collect(),
        Value::None => return Err("has no value when the kernel is initialized".to_string()),
        other => {
            return Err(format!(
                "expects a list of {}, got {}",
                slot.type_name(),
                other.type_name()
            ));
        }
    };
    if let Some((i, bad)) = elements.iter().enumerate().find(|(_, c)| !c.fits(slot)) {
        return Err(format!(
            "expects a list of {}, and element {i} is {}",
            slot.type_name(),
            bad.describe()
        ));
    }
    Ok(elements)
}

impl LateMemo {
    /// The memo of `recipe`, holding nothing yet.
    pub(crate) fn new(recipe: LateRecipe) -> Arc<Self> {
        Arc::new(LateMemo {
            recipe,
            built: Mutex::new(Built::default()),
            provisional: std::sync::OnceLock::new(),
            u64_ops: ByNumber::new(),
            maybe_ops: ByNumber::new(),
        })
    }

    /// The node the recipe's placeholders build, which the program's
    /// template is: what a kernel runs for the node, numbered
    /// [`PROVISIONAL`], while its first initialization has not set it.
    /// Built on the first ask, once per program.
    ///
    /// # Panics
    ///
    /// When the placeholders no longer build the node: the compiler
    /// built the template from them.
    pub(crate) fn provisional(&self) -> Arc<dyn PolydatNode> {
        Arc::clone(self.provisional.get_or_init(|| {
            let r = &self.recipe;
            let node = crate::dsl::factory::build_node(
                &r.context,
                &r.func,
                &r.wires,
                &r.wire_types,
                &r.consts,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "{}: the placeholders the program was built with no longer build \
                             the node: {e}",
                    r.func
                )
            });
            Arc::from(node)
        }))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Built> {
        self.built
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The node built for `values`, one per late constant in order, and
    /// its number: built on the first ask for them, the same `Arc` and
    /// number on every ask after. A value the node refuses is the
    /// [`KernelError::InitConstant`](crate::KernelError::InitConstant)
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
                value: crate::kernel::late::shown(value),
                reason: reason.strip_prefix(&prefix).unwrap_or(&reason).to_string(),
            }
        };
        let mut consts = r.consts.clone();
        // From the last constant back, so a list that takes another
        // number of constants than it was typed with moves none of the
        // places still to fill.
        let mut order: Vec<usize> = (0..r.late.len().min(values.len())).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(r.late[k].index));
        for k in order {
            let (late, value) = (&r.late[k], &values[k]);
            let named =
                |e: String| refused(&late.parameter, value, format!("{} {e}", late.parameter));
            match late.count {
                None => consts[late.index] = const_arg_of(value, late.slot).map_err(named)?,
                Some(count) => {
                    let elements = const_args_of_list(value, late.slot).map_err(named)?;
                    consts.splice(late.index..late.index + count, elements);
                }
            }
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
        let outs: Vec<PortType> = node.meta().outs.iter().map(|p| p.typ).collect();
        if outs != r.outs {
            let parameter = r
                .late
                .iter()
                .map(|l| l.parameter.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let shown = |types: &[PortType]| {
                types
                    .iter()
                    .map(|t| t.to_keyword())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            return Err(refused(
                &parameter,
                values.first().unwrap_or(&Value::None),
                format!(
                    "gives the node {} output(s) ({}), and the program was built for {} ({}): \
                     the value has to keep the shape the program's own value gives it",
                    outs.len(),
                    shown(&outs),
                    r.outs.len(),
                    shown(&r.outs)
                ),
            ));
        }
        let node: Arc<dyn PolydatNode> = Arc::from(node);
        let id = built.nodes.len();
        built.nodes.push(node.clone());
        built.by_value.insert(key, id);
        Ok((id, node))
    }

    /// The node numbered `id`, which a kernel's initialization wrote
    /// into its slot: [`Self::provisional`] for [`PROVISIONAL`].
    ///
    /// # Panics
    ///
    /// When no node has that number: a kernel run before it was
    /// initialized.
    fn node(&self, id: u64) -> Arc<dyn PolydatNode> {
        if id == PROVISIONAL {
            return self.provisional();
        }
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

/// What a kernel state holds of its own for a [`LateNode`], in the
/// stand-in's [`ScratchElem::Late`] entry
/// ([`LateBinding`](crate::ast::LateBinding)): the node's number in the
/// program's memo and what the state's engine runs it with. Bound when
/// the kernel is initialized (the interpreter, its native cones) or by
/// the first run after the number changed (a closure whose node keeps
/// scratch of another layout than the program was built for). A closure
/// that runs over the step's own scratch holds nothing here: it finds
/// the node's closure by its number ([`ByNumber`]).
pub(crate) struct LateBound {
    /// The node's number, as the kernel's initialization wrote it.
    pub(crate) id: u64,
    run: LateRun,
}

impl LateBound {
    /// The binding a clone of the state holds: the same node over
    /// values, with scratch entries of the clone's own; nothing for a
    /// closure's own scratch, which the clone's first run makes again
    /// (the outputs it held are in the step's entries, which the clone
    /// has copies of).
    pub(crate) fn for_clone(&self) -> Option<Self> {
        match &self.run {
            LateRun::Values { node, scratch } => Some(LateBound {
                id: self.id,
                run: LateRun::Values {
                    node: Arc::clone(node),
                    scratch: scratch.clone(),
                },
            }),
            LateRun::Words {
                words,
                unset,
                missing,
                ..
            } => Some(LateBound {
                id: self.id,
                run: LateRun::Words {
                    words: words.clone(),
                    unset: unset.clone(),
                    missing: *missing,
                    fresh: true,
                },
            }),
            LateRun::Own(_) => None,
        }
    }

    /// The words a native cone's binding holds, one per boundary input
    /// it reads a late node's slot on, in their order, and whether they
    /// were bound since the cone last stored them into its buffer,
    /// which this call takes as done; `None` while any of them is not
    /// written: a kernel run before it was initialized. Native cones are
    /// its only reader, so it exists where they do.
    #[cfg(feature = "jit")]
    #[inline(always)]
    pub(crate) fn words(&mut self) -> Option<(&[u64], bool)> {
        match &mut self.run {
            LateRun::Words {
                words,
                missing,
                fresh,
                ..
            } if *missing == 0 => Some((words, std::mem::replace(fresh, false))),
            _ => None,
        }
    }
}

/// How a state runs the node of a [`LateBound`].
enum LateRun {
    /// Over values, as the interpreter evaluates it: the node, with
    /// the scratch it declares.
    Values {
        node: Arc<dyn PolydatNode>,
        scratch: Vec<ScratchBuf>,
    },
    /// The words a native cone on the interpreter reads its late
    /// nodes' slots as, one per boundary input on them in their order,
    /// with which of them no initialization has written, how many, and
    /// whether they were written since the cone stored them into the
    /// buffer it keeps across evaluations (`fresh`).
    Words {
        words: Vec<u64>,
        unset: Vec<bool>,
        missing: usize,
        fresh: bool,
    },
    /// The scratch of the node's closure, where it keeps another layout
    /// than the step's own entries.
    Own(OwnScratch),
}

/// The scratch of a node whose closure keeps another layout than the
/// node the program was typed with (`KitSite`): entries of the state's
/// own, and which of them hold a by-reference output, each with the
/// step's entry for that output.
///
/// A run takes the step's entries into those places, runs the closure,
/// and gives them back, so the storage every output pair names is the
/// step's, which the engine owns: a clone of the state publishes its
/// pairs into its own copy of them (axiom S3), and the validator finds
/// each pair where it looks (S9). The binding itself is not cloned; the
/// clone's first run binds again.
struct OwnScratch {
    entries: Vec<ScratchBuf>,
    /// `(own entry, step entry)` for each entry that holds an output.
    outputs: Vec<(usize, usize)>,
}

impl OwnScratch {
    /// The scratch for a closure of layout `elems` in a step of layout
    /// `step_elems`: each entry that holds an output in one paired with
    /// the entry for the same output in the other, in their order.
    ///
    /// # Panics
    ///
    /// When the two hold their outputs in entries of other kinds or
    /// numbers: the nodes have other output ports, which a node built
    /// for another value of the constants its template took does not.
    fn new(func: &str, elems: Vec<ScratchElem>, step_elems: &[ScratchElem]) -> Self {
        let holds = |e: &ScratchElem| {
            !matches!(
                e,
                ScratchElem::Slots | ScratchElem::Kernels | ScratchElem::State | ScratchElem::Late
            )
        };
        let own: Vec<usize> = (0..elems.len()).filter(|&k| holds(&elems[k])).collect();
        let step: Vec<usize> = (0..step_elems.len())
            .filter(|&k| holds(&step_elems[k]))
            .collect();
        if own.len() != step.len()
            || own
                .iter()
                .zip(&step)
                .any(|(&o, &s)| elems[o] != step_elems[s])
        {
            panic!(
                "{func}: the node built for the values the kernel holds keeps its outputs in \
                 scratch {elems:?}, and the program was built for {step_elems:?}"
            );
        }
        OwnScratch {
            entries: elems.into_iter().map(ScratchBuf::new).collect(),
            outputs: own.into_iter().zip(step).collect(),
        }
    }

    /// Run `run` over these entries with the step's output entries in
    /// their places.
    fn run<R>(&mut self, step: &mut [ScratchBuf], run: impl FnOnce(&mut [ScratchBuf]) -> R) -> R {
        self.trade(step);
        let answered = run(&mut self.entries);
        self.trade(step);
        answered
    }

    /// The scratch of the state's own for the node numbered `id`, of
    /// `layout`, in the stand-in's binding `entry`: made there when the
    /// entry holds none for that number. The slot kit and the members
    /// kit of one step share it, since a node declares one layout for
    /// both.
    fn bound<'a>(
        entry: &'a mut ScratchBuf,
        id: u64,
        func: &str,
        layout: &[ScratchElem],
        step_elems: &[ScratchElem],
    ) -> &'a mut OwnScratch {
        let binding = &mut entry.late_binding().0;
        let bound =
            matches!(binding.as_deref(), Some(b) if b.id == id && matches!(b.run, LateRun::Own(_)));
        if !bound {
            *binding = Some(Box::new(LateBound {
                id,
                run: LateRun::Own(OwnScratch::new(func, layout.to_vec(), step_elems)),
            }));
        }
        let Some(LateBound {
            run: LateRun::Own(own),
            ..
        }) = binding.as_deref_mut()
        else {
            unreachable!("bound just above");
        };
        own
    }

    fn trade(&mut self, step: &mut [ScratchBuf]) {
        for &(own, at) in &self.outputs {
            std::mem::swap(&mut self.entries[own], &mut step[at]);
        }
    }
}

/// Bind the stand-in whose scratch is `scratch` to `node`, numbered
/// `id`, for evaluation over values: what the interpreter's
/// initialization does for each late node it sets
/// (`KernelInternals::bind_late`), so an evaluation reads neither the
/// number nor the constants' slots. `false`, binding nothing, when
/// `scratch` is not a stand-in's.
pub(crate) fn bind_values(scratch: &mut [ScratchBuf], id: u64, node: Arc<dyn PolydatNode>) -> bool {
    let Some(ScratchBuf::Late(binding)) = scratch.first_mut() else {
        return false;
    };
    let own: Vec<ScratchBuf> = node
        .scratch_layout()
        .into_iter()
        .map(ScratchBuf::new)
        .collect();
    binding.0 = Some(Box::new(LateBound {
        id,
        run: LateRun::Values { node, scratch: own },
    }));
    true
}

/// Write the words of `slots`, each `(input, word)` one late node's
/// initialization wrote, into the binding entry of a native cone whose
/// last scratch entry it is, at each of its `bound` boundary wires that
/// reads one of those inputs: what the interpreter's initialization
/// does for a cone that holds the node (`KernelInternals::bind_late`),
/// so the cone reads none of them as a value. `false`, writing nothing,
/// when the node keeps no such entry.
pub(crate) fn bind_words(
    scratch: &mut [ScratchBuf],
    bound: &[crate::kernel::WireSource],
    slots: &[(usize, u64)],
) -> bool {
    let Some(ScratchBuf::Late(binding)) = scratch.last_mut() else {
        return false;
    };
    let entry = binding.0.get_or_insert_with(|| {
        Box::new(LateBound {
            id: UNSET,
            run: LateRun::Words {
                words: vec![0; bound.len()],
                unset: vec![true; bound.len()],
                missing: bound.len(),
                fresh: true,
            },
        })
    });
    let LateRun::Words {
        words,
        unset,
        missing,
        fresh,
    } = &mut entry.run
    else {
        return false;
    };
    *fresh = true;
    for (k, wire) in bound.iter().enumerate() {
        if let crate::kernel::WireSource::Input(i) = wire
            && let Some(&(_, word)) = slots.iter().find(|(input, _)| input == i)
            && let (Some(w), Some(u)) = (words.get_mut(k), unset.get_mut(k))
        {
            *w = word;
            if std::mem::replace(u, false) {
                *missing -= 1;
            }
        }
    }
    true
}

/// How many node numbers [`ByNumber`] keeps in its first, inline,
/// block: the programs whose late values take few distinct values find
/// a closure with one comparison and one load.
const INLINE: usize = 16;

/// Values by node number, written once each and read without a lock:
/// the closures of the nodes a program's memo built, which every kernel
/// of the program finds by the number its slot holds. Numbers below
/// [`INLINE`] are in an inline block, the rest in blocks that double in
/// size, each made when a number first reaches it, and
/// [`PROVISIONAL`]'s in an entry of its own.
pub(crate) struct ByNumber<T> {
    inline: [std::sync::OnceLock<T>; INLINE],
    blocks: [std::sync::OnceLock<Box<[std::sync::OnceLock<T>]>>; 32],
    provisional: std::sync::OnceLock<T>,
}

impl<T> ByNumber<T> {
    pub(crate) fn new() -> Self {
        ByNumber {
            inline: std::array::from_fn(|_| std::sync::OnceLock::new()),
            blocks: std::array::from_fn(|_| std::sync::OnceLock::new()),
            provisional: std::sync::OnceLock::new(),
        }
    }

    /// The value for `id`, where one was written in the inline block:
    /// what a run looks up first, in one comparison and one load.
    #[inline(always)]
    pub(crate) fn get_inline(&self, id: u64) -> Option<&T> {
        if id < INLINE as u64 {
            return self.inline[id as usize].get();
        }
        None
    }

    /// The value for `id`, where one was written.
    #[inline]
    pub(crate) fn get(&self, id: u64) -> Option<&T> {
        if id < INLINE as u64 {
            return self.inline[id as usize].get();
        }
        self.get_outside(id)
    }

    /// [`Self::get`] for a number past the inline block.
    #[inline(never)]
    fn get_outside(&self, id: u64) -> Option<&T> {
        if id == PROVISIONAL {
            return self.provisional.get();
        }
        let (block, at) = Self::place(id)?;
        self.blocks[block].get()?.get(at)?.get()
    }

    /// The block and the place in it of a number past the inline block:
    /// block `b` holds `INLINE << b` numbers from `INLINE << b` less
    /// `INLINE`. `None` past the last block.
    fn place(id: u64) -> Option<(usize, usize)> {
        let n = id.checked_add(INLINE as u64)?;
        let block = (n.ilog2() - INLINE.ilog2()) as usize;
        if block >= 32 {
            return None;
        }
        Some((block, (n - ((INLINE as u64) << block)) as usize))
    }

    /// The value for `id`, made by `make` when none was written; one
    /// value per number whoever asks first.
    ///
    /// # Panics
    ///
    /// For a number past the last block: more distinct values than a
    /// memo numbers.
    #[cold]
    #[inline(never)]
    pub(crate) fn get_or_init(&self, id: u64, make: impl FnOnce() -> T) -> &T {
        if id < INLINE as u64 {
            return self.inline[id as usize].get_or_init(make);
        }
        if id == PROVISIONAL {
            return self.provisional.get_or_init(make);
        }
        let (block, at) = Self::place(id).unwrap_or_else(|| {
            panic!("node number {id}: more distinct late values than a program numbers")
        });
        let entries = self.blocks[block].get_or_init(|| {
            (0..INLINE << block)
                .map(|_| std::sync::OnceLock::new())
                .collect()
        });
        entries[at].get_or_init(make)
    }
}

/// `node`'s `u64` closure: the one form a stand-in whose template has
/// it runs.
///
/// # Panics
///
/// When the node offers none: a node built for another value of the
/// constants its template took offers the forms the template does.
fn u64_op_of(node: &dyn PolydatNode) -> crate::ast::CompiledU64Op {
    node.compiled_u64().unwrap_or_else(|| {
        panic!(
            "{}: the node built for the values the kernel holds offers no `u64` closure",
            node.meta().name
        )
    })
}

/// `node`'s `u64` closure that may answer `None`, as [`u64_op_of`].
fn u64_maybe_op_of(node: &dyn PolydatNode) -> crate::ast::CompiledU64MaybeOp {
    node.compiled_u64_maybe().unwrap_or_else(|| {
        panic!(
            "{}: the node built for the values the kernel holds offers no `u64` closure \
             that may answer None",
            node.meta().name
        )
    })
}

/// What the `u64` closure of a [`LateNode`] captures: the program's
/// memo, whose table holds each node's closure by number, and how many
/// of its input slots are the node's own (the number's slot follows
/// them).
struct U64Site {
    memo: Arc<LateMemo>,
    own_slots: usize,
}

impl U64Site {
    /// Run the closure of the node the number names over the node's own
    /// slots: one lookup by the number, then the closure, with nothing
    /// of the state's to read. A number past the table's inline block,
    /// and the first run of a number anywhere in the program, which
    /// makes its entry, take the path out of line, so the inline one
    /// saves no register and ends in a jump to the closure.
    #[inline(always)]
    fn run(&self, inputs: &[u64], outputs: &mut [u64]) {
        let id = inputs[self.own_slots];
        match self.memo.u64_ops.get_inline(id) {
            Some(op) => op(&inputs[..self.own_slots], outputs),
            None => self.run_found(id, inputs, outputs),
        }
    }

    /// [`Self::run`] for a node of `OWN` input slots, a number the
    /// compiler knows: the slice it hands the node's closure has a
    /// length of no register's.
    #[inline(always)]
    fn run_own<const OWN: usize>(&self, inputs: &[u64], outputs: &mut [u64]) {
        let id = inputs[OWN];
        match self.memo.u64_ops.get_inline(id) {
            Some(op) => op(&inputs[..OWN], outputs),
            None => self.run_found(id, inputs, outputs),
        }
    }

    /// [`Self::run`] for a number with no entry in the inline block.
    #[cold]
    #[inline(never)]
    fn run_found(&self, id: u64, inputs: &[u64], outputs: &mut [u64]) {
        let ops = &self.memo.u64_ops;
        let op = match ops.get(id) {
            Some(op) => op,
            None => ops.get_or_init(id, || u64_op_of(self.memo.node(id).as_ref())),
        };
        op(&inputs[..self.own_slots], outputs)
    }

    /// [`Self::run`] for a closure that may answer `None`: `false` when
    /// it does.
    #[inline(always)]
    fn run_maybe(&self, inputs: &[u64], outputs: &mut [u64]) -> bool {
        let id = inputs[self.own_slots];
        match self.memo.maybe_ops.get_inline(id) {
            Some(op) => op(&inputs[..self.own_slots], outputs),
            None => self.run_maybe_found(id, inputs, outputs),
        }
    }

    /// [`Self::run_maybe`] for a number with no entry in the inline
    /// block.
    #[cold]
    #[inline(never)]
    fn run_maybe_found(&self, id: u64, inputs: &[u64], outputs: &mut [u64]) -> bool {
        let ops = &self.memo.maybe_ops;
        let op = match ops.get(id) {
            Some(op) => op,
            None => ops.get_or_init(id, || u64_maybe_op_of(self.memo.node(id).as_ref())),
        };
        op(&inputs[..self.own_slots], outputs)
    }
}

/// A node's compiled closure, in whichever form it offers.
enum InnerOp {
    U64(crate::ast::CompiledU64Op),
    U64Maybe(crate::ast::CompiledU64MaybeOp),
    Slot(crate::ast::SlotOp),
}

impl InnerOp {
    #[inline(always)]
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

    /// The site a `u64` closure of this stand-in runs from: the memo,
    /// and the slots of the template's own wires, each port's width.
    fn u64_site(&self) -> U64Site {
        U64Site {
            memo: self.memo.clone(),
            own_slots: self
                .template
                .meta()
                .wire_inputs()
                .iter()
                .map(|p| p.typ.slot_width())
                .sum(),
        }
    }

    /// [`PolydatNode::eval_in`] where the inputs are not the node's own
    /// alone over a binding for values: the number handed in after
    /// them is checked against the binding, which is made for it when
    /// it differs, and the node runs over its own wires.
    ///
    /// # Panics
    ///
    /// When nothing is bound and no number is handed in: a kernel run
    /// before it was initialized.
    #[cold]
    #[inline(never)]
    fn eval_binding(&self, scratch: &mut [ScratchBuf], inputs: &[Value], outputs: &mut [Value]) {
        let own = &inputs[..self.own.min(inputs.len())];
        let id = inputs.get(self.own).map(|v| match v {
            Value::U64(id) => *id,
            _ => UNSET,
        });
        let bound_id = match &scratch[0] {
            ScratchBuf::Late(crate::ast::LateBinding(Some(bound)))
                if matches!(bound.run, LateRun::Values { .. }) =>
            {
                Some(bound.id)
            }
            _ => None,
        };
        if bound_id.is_none() || id.is_some_and(|id| Some(id) != bound_id) {
            let id = id.unwrap_or(UNSET);
            bind_values(scratch, id, self.memo.node(id));
        }
        if let ScratchBuf::Late(crate::ast::LateBinding(Some(bound))) = &mut scratch[0]
            && let LateRun::Values { node, scratch } = &mut bound.run
        {
            node.eval_in(scratch, own, outputs);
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
        vec![ScratchElem::Late]
    }

    /// The node bound in the state's entry, evaluated over its own
    /// wires. The interpreter hands in only those
    /// (`PolydatProgram::gathered`) and runs the node its
    /// initialization bound ([`bind_values`]), so an evaluation reads
    /// no number; a caller that hands in the number too has it checked
    /// against the binding, which is made for it when it differs.
    ///
    /// # Panics
    ///
    /// When nothing is bound and no number is handed in: a kernel run
    /// before it was initialized.
    fn eval_in(&self, scratch: &mut [ScratchBuf], inputs: &[Value], outputs: &mut [Value]) {
        if inputs.len() == self.own
            && let Some(ScratchBuf::Late(crate::ast::LateBinding(Some(bound)))) =
                scratch.first_mut()
            && let LateRun::Values { node, scratch } = &mut bound.run
        {
            return node.eval_in(scratch, inputs, outputs);
        }
        self.eval_binding(scratch, inputs, outputs)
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

    /// The node's `u64` closure, for a template that has one and never
    /// answers `None`: a closure that finds the closure of the node the
    /// kernel's number names in the program's table and runs it over the
    /// node's own slots (`U64Site`). It reads nothing of the kernel
    /// state's, so a closure-tier step runs it as it runs any `u64` op.
    fn compiled_u64(&self) -> Option<crate::ast::CompiledU64Op> {
        if self.template.may_answer_none() || self.template.compiled_u64().is_none() {
            return None;
        }
        let site = self.u64_site();
        Some(match site.own_slots {
            1 => Box::new(move |inputs: &[u64], outputs: &mut [u64]| {
                site.run_own::<1>(inputs, outputs)
            }),
            2 => Box::new(move |inputs: &[u64], outputs: &mut [u64]| {
                site.run_own::<2>(inputs, outputs)
            }),
            _ => Box::new(move |inputs: &[u64], outputs: &mut [u64]| site.run(inputs, outputs)),
        })
    }

    /// [`Self::compiled_u64`] for a template whose `u64` closure may
    /// answer `None`.
    fn compiled_u64_maybe(&self) -> Option<crate::ast::CompiledU64MaybeOp> {
        // The template's own closure only says that it has one.
        drop(self.template.compiled_u64_maybe()?);
        let site = self.u64_site();
        Some(Box::new(move |inputs: &[u64], outputs: &mut [u64]| {
            site.run_maybe(inputs, outputs)
        }))
    }

    /// A kit over the node the kernel's number names, in the form the
    /// template offers: its `u64` closure where it has one, as
    /// [`Self::compiled_u64`] runs it, with no scratch; otherwise its
    /// kit, found by the number (`KitSite`) and run over the step's
    /// scratch, after the binding entry that holds scratch of the
    /// state's own for a node whose closure keeps another layout. The
    /// kit may answer `None` exactly where the template's kit may, so a
    /// node whose kit cannot say `None` (one that answers it on some
    /// outputs alone) is placed where its literal is, and its members
    /// kit ([`Self::compiled_slot_members`]) runs in its typed
    /// evaluation. `None` where the template offers no closure.
    fn compiled_slot(
        &self,
        wire_types: &[PortType],
        engine: crate::compile::select::Engine,
    ) -> Option<CompiledSlotKit> {
        if self.template.compiled_u64().is_some() && !self.template.may_answer_none() {
            let site = self.u64_site();
            return Some(CompiledSlotKit::new(
                Vec::new(),
                move |inputs: &[u64], outputs: &mut [u64], _: &mut [ScratchBuf]| {
                    site.run(inputs, outputs)
                },
            ));
        }
        if self.template.compiled_u64_maybe().is_some() {
            let site = self.u64_site();
            return Some(CompiledSlotKit::may_answer_none(
                Vec::new(),
                move |inputs: &[u64], outputs: &mut [u64], _: &mut [ScratchBuf]| -> bool {
                    site.run_maybe(inputs, outputs)
                },
            ));
        }
        let own_types: Vec<PortType> = wire_types.get(..self.own)?.to_vec();
        // The scratch the node's own closure declares, a by-reference
        // output's storage among it, is the step's: the engine owns it.
        // The kit says `None` where the template's does, and only
        // there: one that cannot say it (a node that answers `None` on
        // some outputs alone) keeps the node where the literal's is.
        let template = self.template.compiled_slot(&own_types, engine)?;
        let says_none = template.op.may_answer_none();
        let elems = template.scratch;
        let site = KitSite {
            memo: self.memo.clone(),
            own_slots: own_types.iter().map(|t| t.slot_width()).sum(),
            own_types,
            engine,
            step_elems: elems.clone(),
            kits: ByNumber::new(),
        };
        let mut layout = vec![ScratchElem::Late];
        layout.extend(elems);
        if says_none {
            return Some(CompiledSlotKit::may_answer_none(
                layout,
                move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]| -> bool {
                    site.run(inputs, outputs, scratch)
                },
            ));
        }
        // A kit that always writes a value ends in the node's own kit,
        // with a slice of its own wires of a length known when it is
        // compiled where the node has one or two slots.
        Some(match site.own_slots {
            1 => CompiledSlotKit::new(layout, move |i, o, s| site.run_always::<1>(i, o, s)),
            2 => CompiledSlotKit::new(layout, move |i, o, s| site.run_always::<2>(i, o, s)),
            _ => CompiledSlotKit::new(layout, move |i, o, s| {
                site.run(i, o, s);
            }),
        })
    }

    /// The members kit of the node the kernel's number names, for a
    /// template whose closure is a kit ([`Self::compiled_slot`]) and
    /// that has a members kit: found by the number (`MembersSite`) and
    /// run over the step's scratch after the binding entry, the layout
    /// of [`Self::compiled_slot`]'s kit, so a compiled step runs it in
    /// place of the typed evaluation as it does for the literal's node.
    fn compiled_slot_members(
        &self,
        wire_types: &[PortType],
        engine: crate::compile::select::Engine,
    ) -> Option<crate::ast::CompiledMembersKit> {
        if self.template.compiled_u64().is_some() || self.template.compiled_u64_maybe().is_some() {
            return None;
        }
        let own_types: Vec<PortType> = wire_types.get(..self.own)?.to_vec();
        // The template's own kit only says that it has one.
        drop(self.template.compiled_slot_members(&own_types, engine)?);
        let elems = self.template.compiled_slot(&own_types, engine)?.scratch;
        let site = MembersSite {
            memo: self.memo.clone(),
            own_slots: own_types.iter().map(|t| t.slot_width()).sum(),
            own_types,
            engine,
            step_elems: elems.clone(),
            kits: ByNumber::new(),
        };
        let mut layout = vec![ScratchElem::Late];
        layout.extend(elems);
        Some(crate::ast::CompiledMembersKit::new(
            layout,
            move |inputs, outputs, scratch, none| site.run(inputs, outputs, scratch, none),
        ))
    }

    fn late_template(&self) -> Option<(&dyn PolydatNode, usize)> {
        Some((self.template.as_ref(), self.own + 1))
    }
}

/// The closure of one node a [`KitSite`] found by its number: its kit's
/// own closure where it keeps the step's scratch layout, which a run
/// calls directly, and any other closure with the layout of the scratch
/// it keeps where that is not the step's.
enum KitEntry {
    /// A kit over the step's scratch that always writes a value.
    Always(crate::ast::CompiledSlotOp),
    /// A kit over the step's scratch that may answer `None`.
    Maybe(crate::ast::CompiledSlotMaybeOp),
    /// A `u64` closure, or a kit over another layout.
    Other {
        op: InnerOp,
        /// `Some` where the closure keeps another layout than the
        /// step's entries: each kernel state then holds scratch of its
        /// own in the stand-in's binding entry ([`OwnScratch`]).
        own_layout: Option<Vec<ScratchElem>>,
    },
}

impl KitEntry {
    /// Run the closure over the step's scratch after the binding entry,
    /// `step`, or over scratch of the state's own in `entry`, the
    /// binding entry; `false` when the node's answer is `None`.
    fn run(
        &self,
        site: &KitSite,
        id: u64,
        entry: &mut ScratchBuf,
        inputs: &[u64],
        outputs: &mut [u64],
        step: &mut [ScratchBuf],
    ) -> bool {
        match self {
            KitEntry::Always(op) => {
                op(inputs, outputs, step);
                true
            }
            KitEntry::Maybe(op) => op(inputs, outputs, step),
            KitEntry::Other {
                op,
                own_layout: None,
            } => op.run(inputs, outputs, step),
            KitEntry::Other {
                op,
                own_layout: Some(layout),
            } => site.run_own(op, layout, id, entry, inputs, outputs, step),
        }
    }
}

/// What the closure of a [`LateNode`] whose template's own closure is a
/// kit captures: the program's memo, how many of its input slots are the
/// node's own, their types, the engine, the scratch the step declares
/// for the node's closure after the binding entry, and the closure of
/// each node it has run, by number.
struct KitSite {
    memo: Arc<LateMemo>,
    own_slots: usize,
    own_types: Vec<PortType>,
    engine: crate::compile::select::Engine,
    step_elems: Vec<ScratchElem>,
    kits: ByNumber<KitEntry>,
}

impl KitSite {
    /// Run the closure of the node the number names over the node's own
    /// slots and the step's scratch after the binding entry; `false`
    /// when the node's answer is `None`. A number in the table's inline
    /// block whose kit keeps the step's layout runs it here; any other
    /// takes the path out of line.
    #[inline(always)]
    fn run(&self, inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]) -> bool {
        let id = inputs[self.own_slots];
        if let Some(kit) = self.kits.get_inline(id)
            && let Some((_, step)) = scratch.split_first_mut()
        {
            match kit {
                KitEntry::Maybe(op) => return op(&inputs[..self.own_slots], outputs, step),
                KitEntry::Always(op) => {
                    op(&inputs[..self.own_slots], outputs, step);
                    return true;
                }
                KitEntry::Other { .. } => {}
            }
        }
        self.run_found(id, inputs, outputs, scratch)
    }

    /// [`Self::run`] for a node whose kit always writes a value, of
    /// `OWN` input slots, a number the compiler knows: the kit is the
    /// call the stand-in's ends in, with nothing to give back.
    #[inline(always)]
    fn run_always<const OWN: usize>(
        &self,
        inputs: &[u64],
        outputs: &mut [u64],
        scratch: &mut [ScratchBuf],
    ) {
        let id = inputs[OWN];
        if let Some(KitEntry::Always(op)) = self.kits.get_inline(id)
            && let Some((_, step)) = scratch.split_first_mut()
        {
            return op(&inputs[..OWN], outputs, step);
        }
        self.run_found(id, inputs, outputs, scratch);
    }

    /// [`Self::run`] for any other number.
    #[cold]
    #[inline(never)]
    fn run_found(
        &self,
        id: u64,
        inputs: &[u64],
        outputs: &mut [u64],
        scratch: &mut [ScratchBuf],
    ) -> bool {
        let kit = self.kit(id);
        let Some((entry, step)) = scratch.split_first_mut() else {
            unreachable!("a late kit's scratch starts with its binding entry");
        };
        kit.run(self, id, entry, &inputs[..self.own_slots], outputs, step)
    }

    /// The closure of the node numbered `id`, in the form it offers,
    /// for a number past the table's inline block, and made on the
    /// first run of the number anywhere in the program.
    #[cold]
    #[inline(never)]
    fn kit(&self, id: u64) -> &KitEntry {
        if let Some(kit) = self.kits.get(id) {
            return kit;
        }
        self.kits.get_or_init(id, || {
            let node = self.memo.node(id);
            let (op, elems) = InnerOp::of(node.as_ref(), &self.own_types, self.engine);
            if elems == self.step_elems
                && let InnerOp::Slot(op) = op
            {
                return match op {
                    crate::ast::SlotOp::Always(op) => KitEntry::Always(op),
                    crate::ast::SlotOp::MayAnswerNone(op) => KitEntry::Maybe(op),
                };
            }
            let own_layout = (elems != self.step_elems).then(|| {
                // Checked here, once per node, so no run fails on it.
                OwnScratch::new(&node.meta().name, elems.clone(), &self.step_elems);
                elems
            });
            KitEntry::Other { op, own_layout }
        })
    }

    /// Run a closure that keeps another layout than the step's over
    /// scratch of the state's own, made in the binding entry for the
    /// number when the entry holds none for it.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn run_own(
        &self,
        op: &InnerOp,
        layout: &[ScratchElem],
        id: u64,
        entry: &mut ScratchBuf,
        inputs: &[u64],
        outputs: &mut [u64],
        step: &mut [ScratchBuf],
    ) -> bool {
        let own = OwnScratch::bound(entry, id, &self.memo.recipe.func, layout, &self.step_elems);
        own.run(step, |entries| op.run(inputs, outputs, entries))
    }
}

/// The members kit of one node a [`MembersSite`] found by its number,
/// with the layout of the scratch it keeps where that is not the
/// step's.
struct MembersEntry {
    op: crate::ast::CompiledMembersOp,
    /// `Some` where the kit keeps another layout than the step's
    /// entries ([`OwnScratch`]).
    own_layout: Option<Vec<ScratchElem>>,
}

/// What the members kit of a [`LateNode`] captures
/// ([`PolydatNode::compiled_slot_members`]): as [`KitSite`], with the
/// members kit of each node it has run, by number.
struct MembersSite {
    memo: Arc<LateMemo>,
    own_slots: usize,
    own_types: Vec<PortType>,
    engine: crate::compile::select::Engine,
    step_elems: Vec<ScratchElem>,
    kits: ByNumber<MembersEntry>,
}

impl MembersSite {
    /// Run the members kit of the node the number names over the node's
    /// own slots and the step's scratch after the binding entry,
    /// flagging each output whose answer is `None`. A number in the
    /// table's inline block whose kit keeps the step's layout runs it
    /// here; any other takes the path out of line.
    #[inline(always)]
    fn run(
        &self,
        inputs: &[u64],
        outputs: &mut [u64],
        scratch: &mut [ScratchBuf],
        none: &mut [bool],
    ) {
        let id = inputs[self.own_slots];
        if let Some(kit) = self.kits.get_inline(id)
            && kit.own_layout.is_none()
            && let Some((_, step)) = scratch.split_first_mut()
        {
            return (kit.op)(&inputs[..self.own_slots], outputs, step, none);
        }
        self.run_found(id, inputs, outputs, scratch, none)
    }

    /// [`Self::run`] for any other number.
    #[cold]
    #[inline(never)]
    fn run_found(
        &self,
        id: u64,
        inputs: &[u64],
        outputs: &mut [u64],
        scratch: &mut [ScratchBuf],
        none: &mut [bool],
    ) {
        let kit = self.kit(id);
        let Some((entry, step)) = scratch.split_first_mut() else {
            unreachable!("a late members kit's scratch starts with its binding entry");
        };
        let own = &inputs[..self.own_slots];
        match &kit.own_layout {
            None => (kit.op)(own, outputs, step, none),
            Some(layout) => {
                OwnScratch::bound(entry, id, &self.memo.recipe.func, layout, &self.step_elems)
                    .run(step, |entries| (kit.op)(own, outputs, entries, none))
            }
        }
    }

    /// The members kit of the node numbered `id`, made on the first run
    /// of the number anywhere in the program.
    ///
    /// # Panics
    ///
    /// When the node offers none: a node built for another value of the
    /// constants its template took offers the kits the template does.
    #[cold]
    #[inline(never)]
    fn kit(&self, id: u64) -> &MembersEntry {
        if let Some(kit) = self.kits.get(id) {
            return kit;
        }
        self.kits.get_or_init(id, || {
            let node = self.memo.node(id);
            let kit = node
                .compiled_slot_members(&self.own_types, self.engine)
                .unwrap_or_else(|| {
                    panic!(
                        "{}: the node built for the values the kernel holds offers no members kit",
                        node.meta().name
                    )
                });
            let own_layout = (kit.scratch != self.step_elems).then(|| {
                // Checked here, once per node, so no run fails on it.
                OwnScratch::new(&node.meta().name, kit.scratch.clone(), &self.step_elems);
                kit.scratch
            });
            MembersEntry {
                op: kit.op,
                own_layout,
            }
        })
    }
}

/// How many native constants a node built from late state constants
/// carries on wires for `engine`: its `jit_constants`, where the engine
/// compiles the program, or the interpreter's cones, to native code
/// (native, pure native, the interpreter with cones) and the node's
/// native lowering takes them from slots (`codegen::late_slot_form`),
/// and none where it does not, where the node's closure or the
/// interpreter runs it instead.
pub(crate) fn native_constants(node: &dyn PolydatNode, engine: Option<crate::Engine>) -> usize {
    // The interpreter's native cones read them too: a cone that holds
    // the node reads its slots from words its state's initialization
    // bound, never as values per evaluation (`compile::cone`), and an
    // interpreted node gathers none of them (`PolydatProgram::gathered`).
    let native = match engine {
        None | Some(crate::Engine::Native(_)) | Some(crate::Engine::PureNative(_)) => true,
        Some(crate::Engine::Interpreter(mode)) => mode != crate::JitMode::Off,
        Some(_) => false,
    };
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
                count: None,
            }],
            context: BuildContext::default(),
            outs: vec![PortType::U64],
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

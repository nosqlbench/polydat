// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The node a `fold` over a comprehension lowers to
//! (comprehension_forms.md §9.5.5).
//!
//! `fold(source, step, init, map: f)` is lowered by the compiler
//! (`dsl::fold`) to one [`FoldNode`] carrying a [`FoldProgram`]: the
//! comprehension, and the per-tuple body (the map, then the step) as a
//! body program, compiled once per engine by the carrier a `for` body
//! and a tile's projection body use
//! ([`BodySource`](crate::dsl::traversal::BodySource)).
//!
//! An evaluation evaluates the comprehension in a scope of the values
//! it reads ([`evaluate_indexed`]), which keeps each source by its
//! bounds and computes a tuple from its position, then runs the body
//! once per position in the comprehension's order over one body kernel
//! the evaluating state keeps ([`BodyKernels`]): it puts the tuple's
//! values and the accumulator on the body's inputs, and reads the new
//! accumulator from its outputs. Nothing is held per position, so a
//! fold over ten million positions holds the accumulator and a few
//! words. The body runs on the engine of the kernel evaluating the
//! fold, falling back to the interpreter's program where that engine
//! refuses it, as a tile's projection body does.
//!
//! The node is the compiler's, never a program's: its outputs are the
//! accumulator's members, which only the lowering knows, so it is
//! written by hand rather than through `#[polydat_node]`, as the other
//! compiler-synthesised nodes here are (library_catalog.md,
//! "Carve-outs from the canonical path").

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::ast::{
    CompiledSlotKit, ConstValue, NodeMeta, PolydatNode, Port, PortType, ScratchBuf, ScratchElem,
    Slot, SlotShape, Value,
};
use crate::derive_support::DeclaredValue;
use crate::iteration::comprehension::Validated;
use crate::iteration::comprehension::runtime::evaluate_indexed;
use crate::kernel::interp::Lookup;
use crate::kernel::{KernelProgram, SEAL};
use crate::library::tile_render::BodyKernels;

/// A fold as the compiler lowered it: the comprehension, the body's
/// programs, and where each of the node's inputs and outputs meets the
/// body.
///
/// The node's inputs are, in order: the accumulator's starting members,
/// the values the comprehension reads by name, and the wires of the
/// enclosing scope the body reads. Its outputs are the accumulator's
/// members after the last tuple.
pub struct FoldProgram {
    /// How diagnostics name the fold: `fold at line L, col C`.
    pub(crate) label: String,
    /// The comprehension whose tuples are folded.
    pub(crate) comprehension: Validated,
    /// The body inputs that take the tuple's elements, in tuple order.
    pub(crate) elements: Vec<String>,
    /// The body inputs that take the accumulator's members, in the
    /// accumulator type's leaf order.
    pub(crate) acc_inputs: Vec<String>,
    /// The body outputs the new accumulator's members are read from.
    pub(crate) acc_outputs: Vec<String>,
    /// The accumulator's members' types.
    pub(crate) acc_types: Vec<PortType>,
    /// The names the comprehension reads from the enclosing scope, and
    /// their types: the node's inputs after the accumulator's.
    pub(crate) reads: Vec<(String, PortType)>,
    /// The body inputs that take the enclosing scope's wires: the
    /// node's last inputs.
    pub(crate) cascade: Vec<String>,
    /// Whether initializing the body reads a value a tuple writes: a
    /// constant or a state constant of the body computed from an
    /// element or the accumulator, which each tuple then fixes anew
    /// ([`Self::init_reads_tuple`]). When it reads only the enclosing
    /// scope's wires, which are the same for every tuple, the body is
    /// initialized once per evaluation.
    pub(crate) init_per_tuple: bool,
    /// The body as the parent compiled it, compiled per engine on use.
    pub(crate) body: Arc<crate::dsl::traversal::BodySource>,
    /// The body's program on the interpreter, built with the program
    /// holding the fold.
    pub(crate) interpreted: Arc<dyn KernelProgram>,
    /// The program a fold on each compiled engine runs: the engine's
    /// own, or the interpreter's where the engine refused the body. An
    /// entry is settled by the first evaluation on its engine.
    pub(crate) programs: Mutex<HashMap<crate::Engine, Arc<dyn KernelProgram>>>,
}

impl std::fmt::Debug for FoldProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FoldProgram")
            .field("label", &self.label)
            .field("elements", &self.elements)
            .field("acc", &self.acc_types)
            .finish_non_exhaustive()
    }
}

/// The scope a fold's comprehension is evaluated in: the names it reads,
/// each with the value the node's input carries and the type of its
/// wire, and the body's compile ledger.
struct FoldScope<'a> {
    reads: &'a [(String, PortType)],
    values: &'a [Value],
    ledger: &'a Arc<crate::kernel::CompileLedger>,
}

impl Lookup for FoldScope<'_> {
    fn lookup_declared(&self, name: &str) -> Option<DeclaredValue> {
        let k = self.reads.iter().position(|(n, _)| n == name)?;
        Some(DeclaredValue::new(self.values[k].clone(), self.reads[k].1))
    }

    fn ledger(&self) -> &Arc<crate::kernel::CompileLedger> {
        self.ledger
    }
}

impl FoldProgram {
    /// Whether initializing a kernel of `program`, the body's program
    /// on the interpreter, reads one of `written`, the inputs each
    /// tuple writes (its elements and the accumulator's members): a
    /// state constant fixed at initialization that reads one, directly
    /// or through a `const`, or a `const` whose expression depends on
    /// one (polydat_grammar.md §8).
    pub(crate) fn init_reads_tuple(
        program: &crate::kernel::PolydatProgram,
        written: &[String],
    ) -> bool {
        let inputs = program.input_names();
        let writes = |index: usize| inputs.get(index).is_some_and(|n| written.contains(n));
        let const_reads = program.const_inits().iter().any(|c| {
            program
                .output_map_lookup(&c.source)
                .and_then(|&(node, _)| program.input_provenance.get(node))
                .is_some_and(|prov| prov.iter_ones().any(writes))
        });
        let late_reads = program.late_state().is_some_and(|late| {
            late.input_reads()
                .any(|name| written.iter().any(|w| w == name))
        });
        const_reads || late_reads
    }

    /// How many of the node's inputs start the accumulator.
    fn acc_len(&self) -> usize {
        self.acc_types.len()
    }

    /// The body program a fold on `engine` runs: the engine's own, or
    /// the interpreter's where the engine refuses the body, which is
    /// said once.
    fn body_program_on(&self, engine: crate::Engine) -> Arc<dyn KernelProgram> {
        if matches!(engine, crate::Engine::Interpreter(_)) {
            return self.interpreted.clone();
        }
        let mut programs = self
            .programs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        programs
            .entry(engine)
            .or_insert_with(|| {
                self.body.program_on(engine).unwrap_or_else(|e| {
                    crate::library::support::audit::debug(&format!(
                        "{}: the body runs on the interpreter: {e}",
                        self.label
                    ));
                    self.interpreted.clone()
                })
            })
            .clone()
    }

    /// Fold the comprehension over `inputs`, the node's inputs, on
    /// `engine`, in a body kernel of `bodies`, into `out`, the
    /// accumulator's members after the last tuple; the starting members
    /// for an empty comprehension. An accumulator with a member that has
    /// no value at the end is `None` on every member: the fold's answer
    /// is one value, a record's members together.
    pub fn fold(
        &self,
        inputs: &[Value],
        engine: crate::Engine,
        bodies: &mut BodyKernels,
        out: &mut [Value],
    ) {
        let acc_len = self.acc_len();
        let reads_end = acc_len + self.reads.len();
        let scope = FoldScope {
            reads: &self.reads,
            values: &inputs[acc_len..reads_end],
            ledger: &self.body.ledger,
        };
        let tuples = evaluate_indexed(&self.comprehension, &scope)
            .unwrap_or_else(|e| panic!("{}: the source failed: {e}", self.label));
        for (slot, init) in out.iter_mut().zip(&inputs[..acc_len]) {
            *slot = init.clone();
        }
        let count = tuples.len();
        if count > 0 {
            let program = self.body_program_on(engine);
            let fail = |name: &str, e: crate::kernel::WriteError| -> ! {
                panic!("{}: body input `{name}`: {e}", self.label)
            };
            bodies.with_indexed(&program, engine, |kernel, indices| {
                // The body's ports by position, resolved on the first
                // fold and kept with the kernel: the elements', the
                // accumulator's and the cascade's inputs, then the
                // accumulator's outputs.
                let indices = indices.get_or_insert_with(|| {
                    self.elements
                        .iter()
                        .chain(&self.acc_inputs)
                        .chain(&self.cascade)
                        .map(|n| kernel.input_index(SEAL, n))
                        .chain(
                            self.acc_outputs
                                .iter()
                                .map(|n| kernel.output_index(SEAL, n)),
                        )
                        .collect()
                });
                let (elements, rest) = indices.split_at(self.elements.len());
                let (acc_in, rest) = rest.split_at(acc_len);
                let (cascade, acc_out) = rest.split_at(self.cascade.len());
                // The enclosing scope's wires are the same for every
                // tuple: set once.
                for ((name, index), value) in
                    self.cascade.iter().zip(cascade).zip(&inputs[reads_end..])
                {
                    if let Some(i) = *index {
                        kernel
                            .set_input_at(SEAL, i, value.clone())
                            .unwrap_or_else(|e| fail(name, e));
                    }
                }
                // A body with a constant or a state constant initializes
                // for each tuple when one reads a value the tuple writes,
                // as a tile's projection body does: each tuple is a
                // binding of its own (polydat_grammar.md §8). One that
                // reads only the enclosing scope's wires, set above for
                // every tuple, initializes once, at the first tuple.
                let init = crate::kernel::KernelInternals::late_state(kernel, SEAL).is_some()
                    || !kernel.const_inits().is_empty();
                let mut values: Vec<Value> = Vec::with_capacity(self.elements.len());
                for position in 0..count {
                    tuples.values_at(position, &mut values);
                    for ((name, index), value) in
                        self.elements.iter().zip(elements).zip(values.drain(..))
                    {
                        if let Some(i) = *index {
                            kernel
                                .set_input_at(SEAL, i, value)
                                .unwrap_or_else(|e| fail(name, e));
                        }
                    }
                    for ((name, index), value) in self.acc_inputs.iter().zip(acc_in).zip(&*out) {
                        if let Some(i) = *index {
                            kernel
                                .set_input_at(SEAL, i, value.clone())
                                .unwrap_or_else(|e| fail(name, e));
                        }
                    }
                    if init
                        && (position == 0 || self.init_per_tuple)
                        && let Err(e) = kernel.init()
                    {
                        panic!("{}: body: {e}", self.label);
                    }
                    for (slot, index) in out.iter_mut().zip(acc_out) {
                        *slot = match *index {
                            Some(i) => kernel.pull_at(SEAL, i),
                            None => Value::None,
                        };
                    }
                }
            });
        }
        if out.iter().any(|v| matches!(v, Value::None)) {
            out.iter_mut().for_each(|v| *v = Value::None);
        }
    }
}

/// The node a `fold` lowers to: its [`FoldProgram`], and the ports the
/// lowering gave it.
pub struct FoldNode {
    meta: NodeMeta,
    program: Arc<FoldProgram>,
}

impl FoldNode {
    /// The node over `program`, its inputs of `input_types` and its
    /// outputs, the accumulator's members, named `outputs`. `identity`
    /// is the fold as source text, which the node carries as a constant
    /// so two folds with other bodies are two nodes to every pass that
    /// compares nodes by what they are.
    pub(crate) fn new(
        program: Arc<FoldProgram>,
        input_types: &[PortType],
        outputs: &[String],
        identity: String,
    ) -> Self {
        let mut ins: Vec<Slot> = input_types
            .iter()
            .enumerate()
            .map(|(k, t)| Slot::Wire(Port::new(format!("in_{k}"), *t)))
            .collect();
        ins.push(Slot::Const {
            name: "fold".to_string(),
            value: ConstValue::Str(identity),
        });
        let outs = outputs
            .iter()
            .zip(&program.acc_types)
            .map(|(n, t)| Port::new(n.clone(), *t))
            .collect();
        FoldNode {
            meta: NodeMeta {
                name: "fold".to_string(),
                ins,
                outs,
            },
            program,
        }
    }
}

/// The slot a member of a one-slot type is written to, as its carrier
/// gives it; `false` for a `None`.
fn write_carrier(value: &Value, slot: &mut u64) -> bool {
    *slot = match value {
        Value::U64(x) => *x,
        Value::I64(x) => *x as u64,
        Value::F64(x) => x.to_bits(),
        Value::Bool(b) => u64::from(*b),
        _ => return false,
    };
    true
}

impl PolydatNode for FoldNode {
    fn meta(&self) -> &NodeMeta {
        &self.meta
    }

    /// A fold with a body kernel of the call's own, as a node evaluated
    /// on its own (the build's fold of a constant) is.
    fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
        self.program.fold(
            inputs,
            crate::Engine::Interpreter(crate::JitMode::Auto),
            &mut BodyKernels::default(),
            outputs,
        );
    }

    fn scratch_layout(&self) -> Vec<ScratchElem> {
        vec![ScratchElem::Kernels]
    }

    /// A fold over the body kernel the evaluating state keeps.
    fn eval_in(&self, scratch: &mut [ScratchBuf], inputs: &[Value], outputs: &mut [Value]) {
        let ScratchBuf::Kernels(bodies) = &mut scratch[0] else {
            panic!(
                "a fold's scratch holds {:?}, not its body kernel",
                scratch[0]
            );
        };
        self.program.fold(
            inputs,
            crate::Engine::Interpreter(crate::JitMode::Auto),
            bodies,
            outputs,
        );
    }

    /// The step decides what its accumulator is: one that ends with a
    /// member that has no value is the fold's `None`.
    fn may_answer_none(&self) -> bool {
        true
    }

    /// The compiled form, for an accumulator whose members are each one
    /// slot (a number or a `bool`): the inputs are read from their slots
    /// as the values their types name, once per evaluation, and the body
    /// runs on `engine`, the engine of the kernel the kit is built for,
    /// in the state's own body kernel. `None` for an accumulator with a
    /// member of another type, which the fold evaluates over typed
    /// values.
    fn compiled_slot(
        &self,
        wire_types: &[PortType],
        engine: crate::compile::select::Engine,
    ) -> Option<CompiledSlotKit> {
        if self
            .program
            .acc_types
            .iter()
            .any(|t| t.slot_color() != crate::ast::SlotColor::Imm1)
        {
            return None;
        }
        let mut reads: Vec<(usize, PortType)> = Vec::with_capacity(wire_types.len());
        let mut offset = 0usize;
        for &ty in wire_types {
            reads.push((offset, ty));
            offset += ty.slot_width().max(1);
        }
        let program = self.program.clone();
        let width = program.acc_len();
        Some(CompiledSlotKit::may_answer_none(
            vec![ScratchElem::Kernels],
            move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]| -> bool {
                let given: Vec<Value> = reads
                    .iter()
                    .map(|&(offset, ty)| crate::compile::marshal::decode_output(inputs, offset, ty))
                    .collect();
                let ScratchBuf::Kernels(bodies) = &mut scratch[0] else {
                    unreachable!("a fold step owns its body kernels");
                };
                let mut out = vec![Value::None; width];
                program.fold(&given, engine, bodies, &mut out);
                out.iter()
                    .zip(outputs.iter_mut())
                    .all(|(v, slot)| write_carrier(v, slot))
            },
        ))
    }
}

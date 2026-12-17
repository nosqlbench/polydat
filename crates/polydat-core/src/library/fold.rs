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
//! it reads
//! ([`evaluate_indexed`](crate::iteration::comprehension::evaluate_indexed),
//! each source's expressions in kernels the fold keeps across its
//! evaluations), which keeps each source by its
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
//! On the compiled engines, a fold whose elements are each one 64-bit
//! carrier and whose accumulator members are each one or a string runs
//! its body as rounds over the body's slots (`kernel::SlotRounds`): per
//! tuple, the element's and the accumulator's bits are written into the
//! body's slots, every step runs, and the new accumulator's bits are
//! read back, with no `Value` made and nothing looked up. A string
//! member rides as the pair of a string the fold holds, which each
//! round's string is copied into for the next. Native and pure native
//! run the body's pure native program, whose rounds enter one straight
//! function per tuple, which carries the values between its steps in
//! registers and stores only the accumulator's outputs, and whose range
//! loop runs every round of an integer range in one call; the closure
//! tier runs its raw closure program's steps but its copies and its
//! constants. A tuple a round cannot carry (a `None` the body meets, an
//! element not of its one-slot type) and every tuple after it is
//! folded over typed values as above, so every engine answers alike.
//! A typed fold over one integer range makes each tuple's value from
//! its position (`IndexedTuples::range_values`).
//!
//! The node's kit carries an accumulator of any type: a by-reference
//! member (a string, a list) is written into a scratch entry of the
//! evaluating state's own, so a fold over one runs on every engine.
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
use crate::iteration::comprehension::runtime::{
    IndexedTuples, SourceKernels, evaluate_indexed_kept,
};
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
    /// The kernels the comprehension's sources evaluate their
    /// expressions in, kept across the fold's evaluations, so a source
    /// over an expression (`vals[1..4]`) builds its kernel once rather
    /// than on every evaluation ([`evaluate_indexed_kept`]).
    pub(crate) sources: SourceKernels,
    /// The body inputs that take the tuple's elements, in tuple order.
    pub(crate) elements: Vec<String>,
    /// The elements' types, in tuple order.
    pub(crate) element_types: Vec<PortType>,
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
    /// The program a fold on each compiled engine runs as rounds over
    /// its slots ([`Self::rounds_engine`]), by the engine the rounds
    /// run on; `None` where that engine refused the body. Settled by
    /// the first evaluation that asks.
    pub(crate) rounds: Mutex<HashMap<crate::Engine, Option<Arc<dyn KernelProgram>>>>,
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

    /// The engine a fold on `engine` runs its body on as rounds over
    /// its slots ([`SlotRounds`](crate::kernel::SlotRounds)), when the
    /// body may be run so: every element a 64-bit carrier, every
    /// accumulator member one or a string, and an initialization that
    /// reads no tuple's value. Native and pure native run the body's pure native
    /// program, which holds native code alone; the closure tier, and
    /// native in a build without native code, whose steps are all
    /// closures, run its raw closure program. Each is the raw mode,
    /// which runs every step once per round. The interpreter runs its
    /// own body program over typed values.
    fn rounds_engine(&self, engine: crate::Engine) -> Option<crate::Engine> {
        use crate::Provenance::Raw;
        if self.init_per_tuple
            || !self
                .acc_types
                .iter()
                .all(|t| is_carrier(t) || *t == PortType::Str)
            || !self.element_types.iter().all(is_carrier)
        {
            return None;
        }
        match engine {
            crate::Engine::Interpreter(_) => None,
            crate::Engine::Closures(_) => Some(crate::Engine::Closures(Raw)),
            crate::Engine::Native(_) if cfg!(feature = "jit") => {
                Some(crate::Engine::PureNative(Raw))
            }
            crate::Engine::Native(_) => Some(crate::Engine::Closures(Raw)),
            crate::Engine::PureNative(_) => Some(crate::Engine::PureNative(Raw)),
        }
    }

    /// The body program a fold on `engine` runs as rounds, and the
    /// engine it runs on; `None` when the body is not run as rounds
    /// there, or that engine refuses it (a node with no native
    /// lowering, for pure native), which is said once.
    fn rounds_program_on(
        &self,
        engine: crate::Engine,
    ) -> Option<(Arc<dyn KernelProgram>, crate::Engine)> {
        let on = self.rounds_engine(engine)?;
        let mut rounds = self
            .rounds
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let program = rounds
            .entry(on)
            .or_insert_with(
                || match self.body.rounds_program_on(on, &self.rounds_spec()) {
                    Ok(program) => Some(program),
                    Err(e) => {
                        crate::library::support::audit::debug(&format!(
                            "{}: the body is not run as rounds on {on}: {e}",
                            self.label
                        ));
                        None
                    }
                },
            )
            .clone()?;
        Some((program, on))
    }

    /// How the body runs as rounds: a round reads the accumulator's
    /// outputs after it; and a fold of one element whose members are
    /// each one 64-bit carrier names its element's input and each
    /// member's output and input, so a range's rounds run in one loop
    /// of native code, carrying each member from the output a round
    /// answers it in to the input the next reads it from.
    fn rounds_spec(&self) -> crate::compile::assembly::RoundsSpec {
        let looped = self.elements.len() == 1 && self.acc_types.iter().all(is_carrier);
        crate::compile::assembly::RoundsSpec {
            reads: self
                .acc_outputs
                .iter()
                .cloned()
                .zip(self.acc_types.iter().map(|t| t.slot_width()))
                .collect(),
            element: looped.then(|| self.elements[0].clone()),
            carry: if looped {
                self.acc_outputs
                    .iter()
                    .cloned()
                    .zip(self.acc_inputs.iter().cloned())
                    .collect()
            } else {
                Vec::new()
            },
        }
    }

    /// The body's ports by position on `kernel`: the elements', the
    /// accumulator's and the cascade's inputs, then the accumulator's
    /// outputs.
    fn port_indices(&self, kernel: &dyn crate::kernel::Kernel) -> Vec<Option<usize>> {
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
    }

    /// Fold the comprehension over `inputs`, the node's inputs, on
    /// `engine`, in a body kernel of `bodies`, into `out`, the
    /// accumulator's members after the last tuple; the starting members
    /// for an empty comprehension. An accumulator with a member that has
    /// no value at the end is `None` on every member: the fold's answer
    /// is one value, a record's members together.
    ///
    /// Where the body may run as rounds over its slots
    /// (`FoldProgram::rounds_engine`), each tuple is one round: its elements'
    /// and the accumulator's bits are written into the body's slots,
    /// every step runs, and the new accumulator's bits are read back,
    /// with no `Value` made per tuple. From a tuple whose element is not
    /// a value of its type, or a round that ends with a `None` in the
    /// accumulator, the fold goes on over typed values, as every other
    /// fold runs: the same tuples, in the same order, through the same
    /// steps.
    pub fn fold(
        &self,
        inputs: &[Value],
        engine: crate::Engine,
        bodies: &mut BodyKernels,
        out: &mut [Value],
    ) {
        self.fold_from(inputs, engine, bodies, out);
        if out.iter().any(|v| matches!(v, Value::None)) {
            out.iter_mut().for_each(|v| *v = Value::None);
        }
    }

    /// [`Self::fold`], with the accumulator after the last tuple left as
    /// the step answered it, a member with no value beside members with
    /// one: what a carried fold keeps between two writes, so the next
    /// write's first step receives what a fold of the whole history
    /// would give it (carried_folds.md §3.3).
    pub(crate) fn fold_from(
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
        let tuples = evaluate_indexed_kept(&self.comprehension, &scope, &self.sources)
            .unwrap_or_else(|e| panic!("{}: the source failed: {e}", self.label));
        for (slot, init) in out.iter_mut().zip(&inputs[..acc_len]) {
            *slot = init.clone();
        }
        self.fold_tuples(
            &tuples,
            &inputs[reads_end..],
            engine,
            &mut Bodies::Shared(bodies),
            out,
        );
    }

    /// The tuples of the fold's comprehension evaluated over `reads`, the
    /// values of the names it reads, in [`Self::reads`]' order.
    pub(crate) fn tuples_of(&self, reads: &[Value]) -> IndexedTuples {
        let scope = FoldScope {
            reads: &self.reads,
            values: reads,
            ledger: &self.body.ledger,
        };
        evaluate_indexed_kept(&self.comprehension, &scope, &self.sources)
            .unwrap_or_else(|e| panic!("{}: the source failed: {e}", self.label))
    }

    /// Fold `tuples`, the tuples of the fold's comprehension, into `out`,
    /// which holds the starting accumulator, with the enclosing scope's
    /// wires `cascade`, on `engine`, in the body kernels `session` holds
    /// open: [`Self::fold_from`] for an owner that runs the fold again and
    /// again and has its tuples already, a carried fold
    /// (carried_folds.md §3.3). The accumulator after the last tuple is
    /// left as the step answered it, as [`Self::fold_from`] leaves it.
    pub(crate) fn fold_carried(
        &self,
        tuples: &IndexedTuples,
        cascade: &[Value],
        engine: crate::Engine,
        session: &mut FoldSession,
        out: &mut [Value],
    ) {
        self.fold_tuples(tuples, cascade, engine, &mut Bodies::Held(session), out);
    }

    /// Fold `tuples` into `out`, which holds the starting accumulator:
    /// as rounds where the body runs so, and over typed values from the
    /// first tuple the rounds do not fold.
    fn fold_tuples(
        &self,
        tuples: &IndexedTuples,
        cascade: &[Value],
        engine: crate::Engine,
        bodies: &mut Bodies<'_>,
        out: &mut [Value],
    ) {
        if tuples.is_empty() {
            return;
        }
        let typed_from = match bodies.rounds_program(self, engine) {
            Some((program, on)) => {
                self.fold_rounds(&program, on, engine, cascade, tuples, bodies, out)
            }
            None => Some(0),
        };
        if let Some(from) = typed_from {
            let program = bodies.typed_program(self, engine);
            bodies.with(&program, engine, |kernel, ports| {
                let ports = ports
                    .get_or_insert_with(|| Box::new(FoldPorts::new(self.port_indices(kernel))));
                // A typed fold may leave an input a round writes with
                // no value, on a kernel that also runs rounds.
                ports.seeded = false;
                self.put_cascade(kernel, &ports.indices, cascade);
                self.typed_tuples(kernel, &ports.indices, tuples, from, true, out);
            });
        }
    }

    /// The body input `name` refused a value: the fold fails, naming it.
    fn refused(&self, name: &str, e: crate::kernel::WriteError) -> ! {
        panic!("{}: body input `{name}`: {e}", self.label)
    }

    /// Put the enclosing scope's wires, `cascade`, on the body's
    /// inputs: the same for every tuple, so set once per evaluation.
    fn put_cascade(
        &self,
        kernel: &mut dyn crate::kernel::Kernel,
        indices: &[Option<usize>],
        cascade: &[Value],
    ) {
        let at = self.elements.len() + self.acc_len();
        let ports = &indices[at..at + self.cascade.len()];
        for ((name, index), value) in self.cascade.iter().zip(ports).zip(cascade) {
            if let Some(i) = *index {
                kernel
                    .set_input_at(SEAL, i, value.clone())
                    .unwrap_or_else(|e| self.refused(name, e));
            }
        }
    }

    /// Put the tuple's `values` and the accumulator `acc` on the
    /// body's inputs through the kernel's typed write, which admits
    /// each as a value of its input's type.
    fn put_tuple(
        &self,
        kernel: &mut dyn crate::kernel::Kernel,
        indices: &[Option<usize>],
        values: &mut Vec<Value>,
        acc: &[Value],
    ) {
        let (elements, rest) = indices.split_at(self.elements.len());
        let acc_in = &rest[..self.acc_len()];
        for ((name, index), value) in self.elements.iter().zip(elements).zip(values.drain(..)) {
            if let Some(i) = *index {
                kernel
                    .set_input_at(SEAL, i, value)
                    .unwrap_or_else(|e| self.refused(name, e));
            }
        }
        for ((name, index), value) in self.acc_inputs.iter().zip(acc_in).zip(acc) {
            if let Some(i) = *index {
                kernel
                    .set_input_at(SEAL, i, value.clone())
                    .unwrap_or_else(|e| self.refused(name, e));
            }
        }
    }

    /// Whether the body's kernel initializes at all: a body with a
    /// constant or a state constant fixed at initialization.
    fn initializes(kernel: &dyn crate::kernel::Kernel) -> bool {
        crate::kernel::KernelInternals::late_state(kernel, SEAL).is_some()
            || !kernel.const_inits().is_empty()
    }

    /// Initialize the body's kernel, which [`Self::initializes`],
    /// before a tuple when it initializes there: for each tuple when
    /// initialization reads a value the tuple writes, as a tile's
    /// projection body does, since each tuple is a binding of its own
    /// (polydat_grammar.md §8); once, at the `first` tuple the kernel
    /// folds in an evaluation, when it reads only the enclosing scope's
    /// wires, which are the same for every tuple.
    fn init_before(&self, kernel: &mut dyn crate::kernel::Kernel, first: bool) {
        if (first || self.init_per_tuple)
            && let Err(e) = kernel.init()
        {
            panic!("{}: body: {e}", self.label);
        }
    }

    /// Fold the tuples from `from` on over typed values: each tuple's
    /// values and the accumulator, `out`, put on the body's inputs
    /// through the kernel's typed write, and the new accumulator read
    /// through its pull. `fresh` when the kernel folds no tuple before
    /// `from` in this evaluation, so it initializes at `from`.
    #[inline(always)]
    fn typed_tuples(
        &self,
        kernel: &mut dyn crate::kernel::Kernel,
        indices: &[Option<usize>],
        tuples: &IndexedTuples,
        from: u64,
        fresh: bool,
        out: &mut [Value],
    ) {
        let (elements, rest) = indices.split_at(self.elements.len());
        let (acc_in, rest) = rest.split_at(self.acc_len());
        let acc_out = &rest[self.cascade.len()..];
        let initializes = Self::initializes(kernel);
        // One range's values, one element: each tuple's value made from
        // its position, with no buffer and no walk of the comprehension.
        let range = match (self.elements.as_slice(), elements) {
            ([name], &[index]) => tuples.range_values().map(|range| (name, index, range)),
            _ => None,
        };
        let mut values: Vec<Value> = Vec::with_capacity(self.elements.len());
        for position in from..tuples.len() {
            if let Some((name, index, range)) = &range {
                if let Some(i) = *index {
                    kernel
                        .set_input_at(SEAL, i, range.at(position))
                        .unwrap_or_else(|e| self.refused(name, e));
                }
            } else {
                tuples.values_at(position, &mut values);
                for ((name, index), value) in
                    self.elements.iter().zip(elements).zip(values.drain(..))
                {
                    if let Some(i) = *index {
                        kernel
                            .set_input_at(SEAL, i, value)
                            .unwrap_or_else(|e| self.refused(name, e));
                    }
                }
            }
            for ((name, index), value) in self.acc_inputs.iter().zip(acc_in).zip(&*out) {
                if let Some(i) = *index {
                    kernel
                        .set_input_at(SEAL, i, value.clone())
                        .unwrap_or_else(|e| self.refused(name, e));
                }
            }
            if initializes {
                self.init_before(kernel, fresh && position == from);
            }
            for (slot, index) in out.iter_mut().zip(acc_out) {
                *slot = match *index {
                    Some(i) => kernel.pull_at(SEAL, i),
                    None => Value::None,
                };
            }
        }
    }

    /// Fold the tuples as rounds over the body's slots, on a kernel of
    /// `program` on `on`, the engine [`Self::rounds_program_on`] chose
    /// for the fold's `engine`. `None` when every tuple was folded;
    /// otherwise the position from which the caller folds over typed
    /// values on the engine's own program:
    ///
    /// - `0` when the kernel keeps no rounds, a port of the body is not
    ///   one a round writes or reads, or the first tuple or the starting
    ///   accumulator is not of the types the rounds write;
    /// - the round's position when a round left pure native code at a
    ///   step's `None` ([`RoundsEnd::Left`](crate::kernel::RoundsEnd)),
    ///   which the engine's own program carries (native) or refuses
    ///   naming the node (pure native);
    /// - the position of a tuple not of the one-slot types, when the
    ///   rounds ran on pure native for a native fold, whose own program
    ///   carries a `None` the pure native one does not.
    ///
    /// Otherwise the typed fold goes on on this kernel: from such a
    /// tuple, and after a round that left a `None` in the accumulator on
    /// the closure tier, whose outputs the typed surface reads.
    ///
    /// The cascade, the first tuple's values and the starting
    /// accumulator are put through the typed write, which admits each
    /// as a value of its input's type and leaves every input holding
    /// one, and the body initializes then if it does. Each round writes
    /// bits of the same types over them.
    ///
    /// A string member rides as the pair of a string the plan holds
    /// ([`RoundPlan::held`]): before each round the string the last
    /// round answered is copied into it, in the storage it already has,
    /// and the round reads it there, so the step that reads it and the
    /// step that writes the next one never share storage, and no
    /// `Value` is made and nothing allocated per tuple once the string
    /// has grown to its length. The fold's answer is made from it once,
    /// after the last round.
    #[allow(clippy::too_many_arguments)]
    fn fold_rounds(
        &self,
        program: &Arc<dyn KernelProgram>,
        on: crate::Engine,
        engine: crate::Engine,
        cascade: &[Value],
        tuples: &IndexedTuples,
        bodies: &mut Bodies<'_>,
        out: &mut [Value],
    ) -> Option<u64> {
        let mut typed_from = Some(0);
        bodies.with(program, on, |kernel, ports| {
            let ports =
                ports.get_or_insert_with(|| Box::new(FoldPorts::new(self.port_indices(kernel))));
            if ports.rounds.is_none() {
                ports.rounds = Some(RoundPlan::of(self, kernel, &ports.indices));
            }
            let FoldPorts {
                indices,
                rounds: Some(Some(plan)),
                seeded,
            } = &mut **ports
            else {
                return;
            };
            // The starting accumulator and the first tuple, each of the
            // types the rounds write: a string into the string the plan
            // holds for it.
            plan.acc.clear();
            if plan.strings {
                if !plan.start_with_strings(out, &self.acc_types) {
                    return;
                }
            } else {
                for (v, &ty) in out.iter().zip(&self.acc_types) {
                    match crate::compile::fold::carrier_bits(ty, v) {
                        Some(bits) => plan.acc.push(bits),
                        None => return,
                    }
                }
            }
            if !tuples.carrier_bits_at(0, &self.element_types, &mut plan.bits) {
                return;
            }
            typed_from = None;
            self.put_cascade(kernel, indices, cascade);
            if !*seeded {
                // The inputs the rounds write, through the typed write,
                // so each holds a value of its type.
                let mut values: Vec<Value> = Vec::with_capacity(self.elements.len());
                tuples.values_at(0, &mut values);
                self.put_tuple(kernel, indices, &mut values, out);
                *seeded = true;
            }
            if Self::initializes(kernel) {
                self.init_before(kernel, true);
            }
            let RoundPlan {
                writes,
                elements,
                accumulator,
                reads,
                acc_out,
                carry,
                lanes,
                held,
                strings,
                fed,
                acc,
                bits,
            } = plan;
            let strings = *strings;
            let Some(rounds) = kernel.slot_rounds(SEAL) else {
                unreachable!("the plan was made on the kernel's rounds")
            };
            let count = tuples.len();
            let mut position = 0u64;
            let mut not_carried = false;
            let end = match tuples.range_bits().filter(|_| !strings) {
                // One range's values: each round writes the next, and
                // reads the accumulator the last one answered.
                Some((first, step)) => {
                    let range = crate::kernel::RangeRounds {
                        element: (!elements.is_empty()).then(|| writes[0].0),
                        first,
                        step,
                        count,
                    };
                    rounds.range_rounds(&range, carry, reads, acc)
                }
                None => {
                    let mut feed = |writes: &mut [(usize, u64)], acc: &[u64]| -> bool {
                        if position >= count {
                            return false;
                        }
                        if !tuples.carrier_bits_at(position, &self.element_types, bits) {
                            not_carried = true;
                            return false;
                        }
                        let (element_writes, acc_writes) = writes.split_at_mut(elements.len());
                        for (write, &k) in element_writes.iter_mut().zip(elements.iter()) {
                            write.1 = bits[k];
                        }
                        let acc = if strings {
                            feed_strings(fed, acc, held, lanes)
                        } else {
                            acc
                        };
                        for (write, &k) in acc_writes.iter_mut().zip(accumulator.iter()) {
                            write.1 = acc[k];
                        }
                        position += 1;
                        true
                    };
                    rounds.rounds(writes, reads, acc, &mut feed)
                }
            };
            // The accumulator after the last round that ended whole, as
            // typed values. A string is the one the plan holds: the one
            // the last round answered, copied there now, or, where a round
            // left or read a `None`, the one that round read, since the
            // round ran its steps over the pairs the one before answered.
            if strings {
                let cut = matches!(
                    end,
                    crate::kernel::RoundsEnd::Left(_) | crate::kernel::RoundsEnd::NoneRead(_)
                );
                answer_with_strings(out, &self.acc_types, lanes, held, acc, cut);
            } else {
                for ((slot, bits), &ty) in out.iter_mut().zip(acc.iter()).zip(&self.acc_types) {
                    *slot = carrier_value(ty, *bits);
                }
            }
            // A native fold whose rounds ran on pure native code goes on
            // on its own program, which carries a `None`; any other on
            // this kernel, whose engine is the fold's own tier. A typed
            // fold on this kernel may leave an input it writes with no
            // value, so the next rounds seed them again.
            let other_tier = matches!(
                (on, engine),
                (crate::Engine::PureNative(_), crate::Engine::Native(_))
            );
            match end {
                // Every tuple, or up to one whose element is not of its
                // one-slot type: it, and the tuples after it, are folded
                // over typed values, whose write admits it or refuses it
                // as any fold does.
                crate::kernel::RoundsEnd::Done if !not_carried => {}
                crate::kernel::RoundsEnd::Done if other_tier => typed_from = Some(position),
                crate::kernel::RoundsEnd::Done => {
                    *seeded = false;
                    self.typed_tuples(kernel, indices, tuples, position, false, out);
                }
                // The round left a `None` in the accumulator: it is read
                // through the typed surface, which the round left
                // current, and the rest are folded over typed values.
                crate::kernel::RoundsEnd::NoneRead(round) => {
                    for (slot, &i) in out.iter_mut().zip(acc_out.iter()) {
                        *slot = kernel.pull_at(SEAL, i);
                    }
                    *seeded = false;
                    self.typed_tuples(kernel, indices, tuples, round + 1, false, out);
                }
                // The round left pure native code at a step's `None`: it,
                // and the rest, are folded on the engine's own program,
                // which carries the `None` on native and names the node
                // that answered it on pure native.
                crate::kernel::RoundsEnd::Left(round) => typed_from = Some(round),
            }
        });
        typed_from
    }
}

/// Whether `ty` is one 64-bit carrier, one of the types a round
/// carries as its bits (`FoldProgram::rounds_engine`).
fn is_carrier(ty: &PortType) -> bool {
    matches!(
        ty,
        PortType::U64 | PortType::I64 | PortType::F64 | PortType::Bool
    )
}

/// The value of a 64-bit carrier's bits as its type `ty` names it,
/// one of the types a round carries (`FoldProgram::rounds_engine`): what
/// [`decode_slot`](crate::compile::marshal::decode_slot) answers for
/// them.
fn carrier_value(ty: PortType, bits: u64) -> Value {
    match ty {
        PortType::F64 => Value::F64(f64::from_bits(bits)),
        PortType::I64 => Value::I64(bits as i64),
        PortType::Bool => Value::Bool(bits != 0),
        _ => Value::U64(bits),
    }
}

/// The lanes a round of a fold with a string member is fed, `fed`:
/// `acc`, the lanes the last round read, with each string the round
/// answered copied into the string `held` holds for it, whose pair
/// takes its lanes, `lanes` giving each member's first.
#[inline(never)]
fn feed_strings<'a>(
    fed: &'a mut Vec<u64>,
    acc: &[u64],
    held: &mut [Option<String>],
    lanes: &[usize],
) -> &'a [u64] {
    fed.clear();
    fed.extend_from_slice(acc);
    for (held, &lane) in held.iter_mut().zip(lanes) {
        if let Some(held) = held {
            hold(held, acc[lane], acc[lane + 1]);
            fed[lane..lane + 2].copy_from_slice(&pair_of(held));
        }
    }
    fed
}

/// The accumulator of a fold with a string member as typed values,
/// into `out`, from `acc`, the lanes the last whole round read: a
/// carrier from its lane, a string the one `held` holds for it, the one
/// the last round answered, copied there now, or, where the rounds were
/// `cut` by a round that left or read a `None`, which ran its steps
/// over the strings the pairs of `acc` name, the one that round read.
#[inline(never)]
fn answer_with_strings(
    out: &mut [Value],
    types: &[PortType],
    lanes: &[usize],
    held: &mut [Option<String>],
    acc: &[u64],
    cut: bool,
) {
    for (((slot, &lane), &ty), held) in out.iter_mut().zip(lanes).zip(types).zip(held) {
        *slot = match held {
            Some(held) => {
                if !cut {
                    hold(held, acc[lane], acc[lane + 1]);
                }
                Value::Str(held.as_str().into())
            }
            None => carrier_value(ty, acc[lane]),
        };
    }
}

/// The pair a round writes for `held`, a string the plan holds: its
/// bytes' address and length, as a string's two slots publish them.
fn pair_of(held: &str) -> [u64; 2] {
    [held.as_ptr() as u64, held.len() as u64]
}

/// Make `held` the string whose pair is `(ptr, len)`, a string a round
/// answered: copied into the storage `held` has, which grows only when
/// the string is longer than any before it. A pair of `held` itself, a
/// step that answered the string it read, is left as it is, and a pair
/// of a part of it is moved to its start.
fn hold(held: &mut String, ptr: u64, len: u64) {
    let (ptr, len) = (ptr as usize, len as usize);
    let start = held.as_ptr() as usize;
    let end = start + held.len();
    if (start..=end).contains(&ptr) && ptr + len <= end {
        let offset = ptr - start;
        // SAFETY: the bytes are `held`'s own, `offset..offset + len`
        // within it, and a round answered them as a string, so they are
        // UTF-8 and begin and end on a character's boundary.
        unsafe {
            let bytes = held.as_mut_vec();
            bytes.copy_within(offset..offset + len, 0);
            bytes.truncate(len);
        }
        return;
    }
    let pair = [ptr as u64, len as u64];
    // SAFETY: the pair was published by the step that answered it, into
    // storage alive until that step runs again (axioms S3, S4 of
    // compiled_handles.md), and no step runs between the round and this
    // copy; the boundary decode reads it as the string it is.
    if let crate::ast::ValueRef::Str(text) =
        unsafe { crate::compile::marshal::arg_ref(PortType::Str, &pair) }
    {
        held.clear();
        held.push_str(text);
    }
}

/// What a fold keeps with each body kernel of an evaluating state
/// ([`BodyKernels::with_indexed`]): the body's ports, found once, and
/// how its rounds run on the kernel.
pub(crate) struct FoldPorts {
    /// The body's ports by position: the elements', the accumulator's
    /// and the cascade's inputs, then the accumulator's outputs.
    indices: Vec<Option<usize>>,
    /// The plan of the rounds on the kernel, found by the first
    /// evaluation that runs rounds on it; `Some(None)` for a kernel
    /// that runs none.
    rounds: Option<Option<RoundPlan>>,
    /// Every input a round writes holds a value of its type: the typed
    /// write the first rounds make of the first tuple and the starting
    /// accumulator holds from then on, until a typed fold on the
    /// kernel, which may write a `None`.
    seeded: bool,
}

impl FoldPorts {
    /// The ports of a body kernel, before any rounds.
    fn new(indices: Vec<Option<usize>>) -> Self {
        FoldPorts {
            indices,
            rounds: None,
            seeded: false,
        }
    }
}

/// Where a fold finds the body kernels it runs in: an evaluating
/// state's set, keyed by program ([`BodyKernels`]), or the ones a
/// [`FoldSession`] holds open for one fold.
pub(crate) enum Bodies<'a> {
    Shared(&'a mut BodyKernels),
    Held(&'a mut FoldSession),
}

impl Bodies<'_> {
    /// The body program the fold runs as rounds on `engine`, and the
    /// engine they run on ([`FoldProgram::rounds_program_on`]); a
    /// session resolves it once.
    fn rounds_program(
        &mut self,
        fold: &FoldProgram,
        engine: crate::Engine,
    ) -> Option<(Arc<dyn KernelProgram>, crate::Engine)> {
        match self {
            Bodies::Shared(_) => fold.rounds_program_on(engine),
            Bodies::Held(session) => {
                session.on(engine);
                session
                    .rounds
                    .get_or_insert_with(|| fold.rounds_program_on(engine))
                    .clone()
            }
        }
    }

    /// The body program the fold runs over typed values on `engine`
    /// ([`FoldProgram::body_program_on`]); a session resolves it once.
    fn typed_program(
        &mut self,
        fold: &FoldProgram,
        engine: crate::Engine,
    ) -> Arc<dyn KernelProgram> {
        match self {
            Bodies::Shared(_) => fold.body_program_on(engine),
            Bodies::Held(session) => {
                session.on(engine);
                session
                    .typed
                    .get_or_insert_with(|| fold.body_program_on(engine))
                    .clone()
            }
        }
    }

    /// Run `f` over the kernel of `program` and the fold's ports on it,
    /// the kernel created on first use.
    fn with<R>(
        &mut self,
        program: &Arc<dyn KernelProgram>,
        engine: crate::Engine,
        f: impl FnOnce(&mut dyn crate::kernel::Kernel, &mut Option<Box<FoldPorts>>) -> R,
    ) -> R {
        match self {
            Bodies::Shared(bodies) => bodies.with_indexed(program, engine, f),
            Bodies::Held(session) => {
                let at = match session
                    .kernels
                    .iter()
                    .position(|h| Arc::ptr_eq(&h.program, program))
                {
                    Some(at) => at,
                    None => {
                        session.kernels.push(HeldBody {
                            program: program.clone(),
                            kernel: program.clone().create_uninitialized(),
                            ports: None,
                        });
                        session.kernels.len() - 1
                    }
                };
                let held = &mut session.kernels[at];
                f(&mut *held.kernel, &mut held.ports)
            }
        }
    }
}

/// One body kernel a [`FoldSession`] holds, with the fold's ports on it.
struct HeldBody {
    /// Pins the program the kernel was made from.
    program: Arc<dyn KernelProgram>,
    kernel: Box<dyn crate::kernel::Kernel>,
    ports: Option<Box<FoldPorts>>,
}

/// One fold's body programs and kernels, resolved once and held open by
/// the one owner that runs the fold again and again: a carried fold's
/// state (`kernel::stream`), whose every write folds a few tuples. A
/// write then finds them with no lock taken and no lookup by name or
/// hash ([`FoldProgram::fold_carried`]).
///
/// A clone is a new, empty session, as a clone of [`BodyKernels`] is:
/// its kernels are a cache, made again on first use.
#[derive(Default)]
pub(crate) struct FoldSession {
    /// The engine the programs below were resolved for.
    engine: Option<crate::Engine>,
    rounds: Option<Option<(Arc<dyn KernelProgram>, crate::Engine)>>,
    typed: Option<Arc<dyn KernelProgram>>,
    kernels: Vec<HeldBody>,
}

impl FoldSession {
    /// Forget what was resolved for another engine than `engine`.
    #[inline]
    fn on(&mut self, engine: crate::Engine) {
        if self.engine != Some(engine) {
            *self = FoldSession {
                engine: Some(engine),
                ..FoldSession::default()
            };
        }
    }
}

impl Clone for FoldSession {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for FoldSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FoldSession")
            .field("kernels", &self.kernels.len())
            .finish_non_exhaustive()
    }
}

// SAFETY: the kernels are reached only through `&mut self`
// (`Bodies::with`), which the owning state holds exclusively; a clone is
// a new, empty session and `Debug` reads a length. A session shared
// across threads behind a `&` is therefore never used from more than one
// thread, as for `BodyKernels`.
unsafe impl Sync for FoldSession {}

/// Where each round of a fold writes and reads on one body kernel
/// ([`FoldProgram::fold_rounds`]), and the buffers the rounds use, kept
/// with the kernel so an evaluation allocates nothing.
///
/// The accumulator rides in lanes, one 64-bit word each: one lane for
/// a carrier member, two for a string member's pair.
struct RoundPlan {
    /// Each round's writes, `(slot, bits)`: the elements the body reads,
    /// then the lanes of the accumulator's members it reads.
    writes: Vec<(usize, u64)>,
    /// Per element write, the element's position in the tuple.
    elements: Vec<usize>,
    /// Per accumulator write, its lane.
    accumulator: Vec<usize>,
    /// The slots of the accumulator's lanes after a round, in order.
    reads: Vec<usize>,
    /// The accumulator's outputs by position, for a read through the
    /// typed surface.
    acc_out: Vec<usize>,
    /// Per accumulator member the body reads, when every member is a
    /// carrier, `(member, from, to)`: the member's position, the slot a
    /// round answers it in, and the slot the next round reads it from
    /// ([`SlotRounds::range_rounds`](crate::kernel::SlotRounds::range_rounds)).
    carry: Vec<(usize, usize, usize)>,
    /// Per member, its first lane.
    lanes: Vec<usize>,
    /// Per member, for a string, the string a round reads: the one the
    /// round before it answered, copied here ([`hold`]).
    held: Vec<Option<String>>,
    /// Whether a member is a string: `held` holds one.
    strings: bool,
    /// The lanes a round of a fold with a string member is fed: the
    /// last round's, each string's pair replaced by its held string's.
    fed: Vec<u64>,
    /// The accumulator's bits, by lane.
    acc: Vec<u64>,
    /// A tuple's elements' bits, by position.
    bits: Vec<u64>,
}

impl RoundPlan {
    /// The starting accumulator `out`, of the member types `types`, as
    /// the plan's lanes, for a fold with a string member: a string
    /// copied into the string the plan holds for it, whose pair takes
    /// its lanes. `false` when a member is not a value of its type.
    #[inline(never)]
    fn start_with_strings(&mut self, out: &[Value], types: &[PortType]) -> bool {
        for ((v, &ty), held) in out.iter().zip(types).zip(&mut self.held) {
            match (held, v) {
                (Some(held), Value::Str(text)) => {
                    held.clear();
                    held.push_str(text);
                    self.acc.extend(pair_of(held));
                }
                (Some(_), _) => return false,
                (None, v) => match crate::compile::fold::carrier_bits(ty, v) {
                    Some(bits) => self.acc.push(bits),
                    None => return false,
                },
            }
        }
        true
    }

    /// The plan for `fold`'s body on `kernel`, whose ports by position
    /// are `indices`: `None` when the kernel keeps no rounds, or a port
    /// the body reads or answers is not one a round writes or reads as
    /// the type the fold gives it.
    fn of(
        fold: &FoldProgram,
        kernel: &mut dyn crate::kernel::Kernel,
        indices: &[Option<usize>],
    ) -> Option<Self> {
        let rounds = kernel.slot_rounds(SEAL)?;
        let (element_ports, rest) = indices.split_at(fold.elements.len());
        let (acc_in, rest) = rest.split_at(fold.acc_len());
        let acc_out = rest[fold.cascade.len()..]
            .iter()
            .copied()
            .collect::<Option<Vec<usize>>>()?;
        let mut writes = Vec::with_capacity(element_ports.len() + acc_in.len());
        let mut elements = Vec::with_capacity(element_ports.len());
        for (k, index) in element_ports.iter().enumerate() {
            if let Some(i) = *index {
                let (slot, ty) = rounds.round_input(i)?;
                if ty != fold.element_types[k] {
                    return None;
                }
                writes.push((slot, 0));
                elements.push(k);
            }
        }
        let mut lanes = Vec::with_capacity(fold.acc_len());
        let mut width = 0usize;
        for ty in &fold.acc_types {
            lanes.push(width);
            width += ty.slot_width();
        }
        let mut accumulator = Vec::with_capacity(width);
        for (k, index) in acc_in.iter().enumerate() {
            if let Some(i) = *index {
                let (slot, ty) = rounds.round_input(i)?;
                if ty != fold.acc_types[k] {
                    return None;
                }
                for lane in 0..ty.slot_width() {
                    writes.push((slot + lane, 0));
                    accumulator.push(lanes[k] + lane);
                }
            }
        }
        let mut reads = Vec::with_capacity(width);
        for (k, &i) in acc_out.iter().enumerate() {
            let (slot, ty) = rounds
                .round_output(i)
                .filter(|&(_, ty)| ty == fold.acc_types[k])?;
            reads.extend(slot..slot + ty.slot_width());
        }
        let held: Vec<Option<String>> = fold
            .acc_types
            .iter()
            .map(|&ty| (ty == PortType::Str).then(String::new))
            .collect();
        // Only a carrier accumulator is carried slot to slot.
        let carry = if held.iter().all(Option::is_none) {
            accumulator
                .iter()
                .zip(&writes[elements.len()..])
                .map(|(&k, &(slot, _))| (k, reads[k], slot))
                .collect()
        } else {
            Vec::new()
        };
        Some(RoundPlan {
            writes,
            elements,
            accumulator,
            reads,
            acc_out,
            carry,
            lanes,
            strings: held.iter().any(Option::is_some),
            held,
            fed: Vec::with_capacity(width),
            acc: Vec::with_capacity(width),
            bits: vec![0; fold.elements.len()],
        })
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

/// Where one member of a fold's accumulator is written among the kit's
/// output slots: its offset, its type, and, for a by-reference member,
/// the kit's scratch entry its value is held in and published from.
#[derive(Clone, Copy)]
struct MemberHome {
    offset: usize,
    ty: PortType,
    scratch: Option<usize>,
}

/// Write `value`, a member's value, to its home among `outputs` and
/// `scratch`: a carrier as its bits, a 128-bit value as its two limbs,
/// a by-reference value into its scratch entry, whose pair is
/// published in its two slots (axiom S3). `false` for a `None`, or a
/// value that is not of the member's type, which no member answers.
fn write_member(
    home: MemberHome,
    value: &Value,
    outputs: &mut [u64],
    scratch: &mut [ScratchBuf],
) -> bool {
    use crate::ast::SlotColor;
    match home.ty.slot_color() {
        SlotColor::Imm1 => match crate::compile::fold::carrier_bits(home.ty, value) {
            Some(bits) => outputs[home.offset] = bits,
            None => return false,
        },
        SlotColor::Imm2 => match crate::compile::fold::limbs_of(home.ty, value) {
            Some(limbs) => outputs[home.offset..home.offset + 2].copy_from_slice(&limbs),
            None => return false,
        },
        SlotColor::Ref2 => {
            let Some(entry) = home.scratch.and_then(|k| scratch.get_mut(k)) else {
                return false;
            };
            if !crate::compile::fold::write_held(entry, home.ty, value) {
                return false;
            }
            let (ptr, len) = entry.ptr_len();
            outputs[home.offset] = ptr;
            outputs[home.offset + 1] = len;
        }
    }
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

    /// The compiled form, for an accumulator of members of any type:
    /// the inputs are read from their slots as the values their types
    /// name, once per evaluation, the body runs on `engine`, the engine
    /// of the kernel the kit is built for, in the state's own body
    /// kernel, and each member is written back as its type rides: a
    /// number or a `bool` as its bits, a 128-bit value as its limbs, and
    /// a string, a list or any other by-reference value into a scratch
    /// entry of the state's own, whose pair the member's slots publish.
    /// So a fold over a string or list accumulator runs on every engine,
    /// pure native included. A fold whose member has no value at the end
    /// answers `None`.
    fn compiled_slot(
        &self,
        wire_types: &[PortType],
        engine: crate::compile::select::Engine,
    ) -> Option<CompiledSlotKit> {
        let mut reads: Vec<(usize, PortType)> = Vec::with_capacity(wire_types.len());
        let mut offset = 0usize;
        for &ty in wire_types {
            reads.push((offset, ty));
            offset += ty.slot_width().max(1);
        }
        // The body kernels first, then one publishing entry per
        // by-reference member, in port order (`scratch_pairs`).
        let mut scratch = vec![ScratchElem::Kernels];
        let mut homes = Vec::with_capacity(self.program.acc_len());
        let mut at = 0usize;
        for &ty in &self.program.acc_types {
            let held = match ty.slot_color() {
                crate::ast::SlotColor::Ref2 => {
                    scratch.push(ty.scratch_elem()?);
                    Some(scratch.len() - 1)
                }
                _ => None,
            };
            homes.push(MemberHome {
                offset: at,
                ty,
                scratch: held,
            });
            at += ty.slot_width();
        }
        let program = self.program.clone();
        let width = program.acc_len();
        Some(CompiledSlotKit::may_answer_none(
            scratch,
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
                    .zip(&homes)
                    .all(|(v, &home)| write_member(home, v, outputs, scratch))
            },
        ))
    }
}

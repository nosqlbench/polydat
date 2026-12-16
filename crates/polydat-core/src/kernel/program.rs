// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! PolydatProgram: the immutable compiled DAG shared across all fibers.

use std::collections::HashMap;
use std::sync::Arc;

#[cfg(test)]
use super::engines::ProvScanState;
use super::engines::{EngineCore, PolydatState};
use super::{InputDef, WireSource};
use crate::ast::{PolydatNode, PortType, Value};
use crate::dsl::ast::{PolydatFile, Statement};

/// Evaluation lifecycle classification used by the const-binding
/// contract (graph_compiler.md §3.1):
/// `CompileConst` and `ScopeInit` are the effectively-const
/// lifecycle's compile-fold and initialization paths.
///
/// The variants are *ordered* — `Dynamic > ScopeInit > CompileConst`
/// — so propagation along wires is a `max()` operation: a node's
/// lifecycle is the most-dynamic of its own seed and every upstream
/// node's lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum EvalLifecycle {
    /// Foldable at Polydat compile time. No dependency on extern slots
    /// or cycle inputs.
    CompileConst,
    /// Foldable at scope activation, after `materialize_wiring_from_outer`
    /// populates iteration externs. Effectively-const for the
    /// duration of one activation.
    ScopeInit,
    /// Re-evaluated on each pull at execution time. Reaches a
    /// graph input (cycle / external-write port) or a non-deterministic
    /// source.
    Dynamic,
}

/// Exact multi-word input-provenance mask: bit `i` set means the
/// carrier transitively depends on graph input `i`, with no
/// saturation: a workload root's params and shared wires can exceed
/// 64 inputs, and each keeps its own bit. Self-sizing: `set` grows the
/// word vector to the highest observed index, so callers never
/// plumb an input-count and masks from different programs stay
/// comparable (absent words read as zero).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProvMask {
    words: Vec<u64>,
}

impl ProvMask {
    /// A mask with no bit set.
    pub fn empty() -> Self {
        Self { words: Vec::new() }
    }

    /// All bits `[0, n)` set — the "every input dirty" seed the
    /// engine cone guards start from.
    pub fn all_below(n: usize) -> Self {
        let mut m = Self::empty();
        for i in 0..n {
            m.set(i);
        }
        m
    }

    /// Zero every bit, keeping the allocated words — the
    /// per-cycle reset for hot-path change masks (no
    /// reallocation once sized).
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Set bit `idx`; returns `true` when the bit was newly set
    /// (the fixpoint walker's change signal).
    pub fn set(&mut self, idx: usize) -> bool {
        let word = idx / 64;
        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }
        let bit = 1u64 << (idx % 64);
        let newly = self.words[word] & bit == 0;
        self.words[word] |= bit;
        newly
    }

    /// Whether bit `idx` is set.
    pub fn contains(&self, idx: usize) -> bool {
        self.words
            .get(idx / 64)
            .is_some_and(|w| w & (1u64 << (idx % 64)) != 0)
    }

    /// OR `other` into `self`; returns `true` when any bit was
    /// newly set (the fixpoint walker's change signal).
    pub fn union_with(&mut self, other: &Self) -> bool {
        if other.words.len() > self.words.len() {
            self.words.resize(other.words.len(), 0);
        }
        let mut changed = false;
        for (dst, src) in self.words.iter_mut().zip(other.words.iter()) {
            let merged = *dst | *src;
            changed |= merged != *dst;
            *dst = merged;
        }
        changed
    }

    /// Whether any bit is set in both masks.
    pub fn intersects(&self, other: &Self) -> bool {
        self.words
            .iter()
            .zip(other.words.iter())
            .any(|(a, b)| a & b != 0)
    }

    /// Whether no bit is set.
    pub fn is_zero(&self) -> bool {
        self.words.iter().all(|w| *w == 0)
    }

    /// Ascending indices of the set bits.
    pub fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, w)| {
            (0..64).filter_map(move |b| (w & (1u64 << b) != 0).then_some(wi * 64 + b))
        })
    }
}

/// The per-node reachability attributes computed by the ONE
/// inventory walker ([`PolydatProgram::compute_node_inventory`]).
/// Every reachability consumer is a projection of this — see the
/// walker's doc before adding another traversal.
pub(crate) struct NodeInventory {
    /// Which inputs transitively feed each node (exact).
    pub input_provenance: Vec<ProvMask>,
    /// Nodes that are nondeterministic (nullary / declared) or
    /// downstream of one — never current.
    pub nondet_nodes: Vec<usize>,
    /// Per-node flag: dependency cone contains a
    /// `Purity::SideChannel` node.
    pub side_channel_nodes: Vec<bool>,
}

/// The lifecycle of every node and the nodes that are never current
/// (`classify_lifecycle`).
pub(crate) struct LifecycleClasses {
    pub lifecycle: Vec<EvalLifecycle>,
    /// Declared nondeterministic or `volatile`, or downstream of one.
    pub nondeterministic: Vec<bool>,
}

/// One finding of the build audit (`PolydatProgram::audit`), each by
/// the node's own name: strict mode refuses it, and a build without
/// strict warns about it, alike on every engine.
enum AuditFinding {
    /// A config wire fed from a cycle-time source.
    ConfigWire { node: String, port: String },
    /// A nondeterministic node no `volatile` or `const` output
    /// acknowledges.
    Nondeterministic { node: String },
    /// A binding nothing reads.
    Unreferenced { node: String },
}

/// The compile accounting of one program tree: how many programs have
/// been built for it, on any engine, over its lifetime. A root compile
/// mints a ledger, and every program built on the tree's behalf
/// records into the same one: each `for` body, each engine variant of
/// a body, and each constant expression a traversal source or
/// predicate compiles at open. A host reads it before and after an
/// operation to verify the program-invariance property (for_traversal.md §5.1):
/// compiling builds one program per body, and activation builds none.
///
/// Two trees never share a ledger, whatever thread or process runs
/// them; two kernels over one program do. A compile charged to a
/// ledger a host already holds is requested through
/// [`CompileOptions::ledger`](crate::dsl::compile::CompileOptions).
///
/// The ledger also holds every native cone the interpreter planned and
/// left on the interpreter because the cone could not be built
/// ([`ConeFallback`], engines.md §2.1), and every module of a source or
/// library directory that hid a standard-library module of the same
/// name ([`ModuleShadow`], module_system.md §2), and every warning of
/// the build ([`BuildWarning`](super::BuildWarning)): a degenerate comprehension, such as a
/// clause whose source is empty, and an integer fold that wraps.
#[derive(Debug, Default)]
pub struct CompileLedger {
    programs: std::sync::atomic::AtomicU64,
    cone_fallbacks: std::sync::Mutex<Vec<ConeFallback>>,
    module_shadows: std::sync::Mutex<Vec<ModuleShadow>>,
    build_warnings: std::sync::Mutex<Vec<super::BuildWarning>>,
}

/// A module a call resolved from a file in the program's source
/// directory or a library directory whose name is also a module of the
/// embedded standard library, recorded on the tree's [`CompileLedger`]
/// (module_system.md §2). A directory comes before the standard library
/// in resolution order, so the file's module is the one every call of
/// the name inlines, a standard-library module's own call of it among
/// them; the standard library's module of that name is not reachable
/// from this program.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModuleShadow {
    /// The module name both define.
    pub module: String,
    /// The file the module was resolved from, as its directory and file
    /// name join.
    pub file: std::path::PathBuf,
    /// The standard-library file that defines the hidden module, such as
    /// `reducers.polydat`.
    pub stdlib_file: String,
}

impl std::fmt::Display for ModuleShadow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "module `{}` resolves to {}, which hides the standard library's `{}` ({}); \
             a source or library directory is searched before the standard library and \
             there is no qualified name for the standard library's module, so rename the \
             file or the module to call the standard library's",
            self.module,
            self.file.display(),
            self.module,
            self.stdlib_file,
        )
    }
}

/// Why a planned native cone stayed on the interpreter (engines.md §2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConeFallbackKind {
    /// Native code generation for the cone failed.
    Codegen,
    /// A single node reads more distinct boundary inputs than one cone
    /// piece may have, so no piece can hold it.
    InputBound,
}

/// A native cone the interpreter planned under `JitMode::Auto` or
/// `JitMode::Force` and left on the interpreter, recorded on the tree's
/// [`CompileLedger`]. Its members run as interpreter nodes, and every
/// output keeps the value the interpreter computes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConeFallback {
    /// The diagnostic context of the program the cone belongs to.
    pub context: String,
    /// The members' function names in program order; its length is the
    /// cone's size.
    pub members: Vec<String>,
    /// The program outputs the members produce, sorted by name.
    pub outputs: Vec<String>,
    /// The distinct boundary inputs the cone reads.
    pub boundary_inputs: usize,
    /// Why the cone stayed on the interpreter.
    pub kind: ConeFallbackKind,
    /// The code generator's error text, or the bound the inputs exceed.
    pub reason: String,
}

impl CompileLedger {
    /// A fresh ledger with nothing recorded, shared as every holder
    /// keeps it.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The programs built for this tree so far, on every engine.
    pub fn programs(&self) -> u64 {
        self.programs.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Record one program built.
    pub(crate) fn record(&self) {
        self.programs
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// The native cones left on the interpreter so far, in the order
    /// they were planned, across every program of the tree.
    pub fn cone_fallbacks(&self) -> Vec<ConeFallback> {
        self.cone_fallbacks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Record one native cone left on the interpreter.
    #[cfg(feature = "jit")]
    pub(crate) fn record_cone_fallback(&self, fallback: ConeFallback) {
        self.cone_fallbacks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(fallback);
    }

    /// The standard-library modules a directory module hid so far, in
    /// the order the compile resolved them, each module and file once,
    /// across every program of the tree.
    pub fn module_shadows(&self) -> Vec<ModuleShadow> {
        self.module_shadows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Record one standard-library module a directory module hid; a
    /// shadow already recorded, by another program of the tree or
    /// another engine's compile of the same one, is not recorded again.
    pub(crate) fn record_module_shadow(&self, shadow: ModuleShadow) {
        let mut shadows = self
            .module_shadows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !shadows.contains(&shadow) {
            shadows.push(shadow);
        }
    }

    /// The warnings of the build so far ([`BuildWarning`](super::BuildWarning)), in the order
    /// the compile found them, each once for the place it is written,
    /// across every program of the tree: what `polydat check` prints. A
    /// strict compile refuses each instead, so a strict tree records
    /// none.
    pub fn build_warnings(&self) -> Vec<super::BuildWarning> {
        self.build_warnings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Record one warning of the build; one already recorded, by another
    /// program of the tree or another engine's compile of the same one,
    /// is not recorded again.
    pub(crate) fn record_build_warning(&self, warning: super::BuildWarning) {
        let mut warnings = self
            .build_warnings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !warnings.contains(&warning) {
            warnings.push(warning);
        }
    }
}

/// Count the programs reachable from `program`: itself plus every
/// traversal body at every depth. This is the number of compiled
/// programs a traversing kernel needs for its whole lifetime, however
/// many tuples it dispenses.
pub fn program_count(program: &PolydatProgram) -> usize {
    1 + program
        .traversals()
        .iter()
        .map(|t| program_count(&t.program))
        .sum::<usize>()
}

/// The dataset forms the output of node `start` can depend on, in a
/// graph of `nodes` wired by `wiring` over `input_defs`: the walk
/// behind [`PolydatProgram::dataset_sources`], over the graph itself so
/// that the assembler answers it for a compiled kernel from the same
/// graph it compiles.
///
/// A `forms` node is constant when everything it reads is: a node that
/// reads nothing, or one whose inputs all come from constant nodes. An
/// interpreter's program has already folded such a node into a literal;
/// the graph a compiled engine is built from has not, so the constant
/// is computed here by evaluating that sub-graph, which is what the
/// kernel's own initialization does. A dataset is opened once and
/// shared, so the forms this hands out are the ones the kernel holds.
/// A node that is not pure, or one that fails, is not a constant.
pub(crate) fn dataset_sources_of(
    nodes: &[Box<dyn PolydatNode>],
    wiring: &[Vec<WireSource>],
    input_defs: &[InputDef],
    start: usize,
) -> DatasetSources {
    /// The outputs of node `i` when it is a constant, memoized.
    fn constant(
        i: usize,
        nodes: &[Box<dyn PolydatNode>],
        wiring: &[Vec<WireSource>],
        memo: &mut [Option<Option<Vec<Value>>>],
    ) -> Option<Vec<Value>> {
        if let Some(known) = &memo[i] {
            return known.clone();
        }
        let node = &nodes[i];
        let outputs = (|| {
            if !matches!(node.purity(), crate::ast::Purity::Pure) {
                return None;
            }
            let mut wires = Vec::with_capacity(wiring[i].len());
            for source in &wiring[i] {
                match source {
                    WireSource::NodeOutput(j, port) => {
                        let value = constant(*j, nodes, wiring, memo)?.get(*port)?.clone();
                        wires.push((value, nodes[*j].meta().outs.get(*port)?.typ));
                    }
                    WireSource::Input(_) => return None,
                }
            }
            let inputs = crate::compile::assembly::read_values(node.as_ref(), wires);
            let mut outputs = vec![Value::None; node.meta().outs.len()];
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                node.eval(&inputs, &mut outputs);
            }))
            .ok()?;
            Some(outputs)
        })();
        memo[i] = Some(outputs.clone());
        outputs
    }

    let is_dataset_port = |typ: PortType| matches!(typ, PortType::Forms | PortType::Fragment);
    let mut sources = DatasetSources::default();
    let mut memo: Vec<Option<Option<Vec<Value>>>> = vec![None; nodes.len()];
    let mut seen_nodes = vec![false; nodes.len()];
    let mut seen_inputs = vec![false; input_defs.len()];
    let mut pending = vec![start];
    while let Some(i) = pending.pop() {
        if std::mem::replace(&mut seen_nodes[i], true) {
            continue;
        }
        let node = &nodes[i];
        if node
            .meta()
            .outs
            .iter()
            .any(|port| port.typ == PortType::Forms)
        {
            let forms: Vec<_> = constant(i, nodes, wiring, &mut memo)
                .into_iter()
                .flatten()
                .filter_map(|value| match value {
                    Value::Dataset(forms) => Some(forms),
                    _ => None,
                })
                .collect();
            if forms.is_empty() {
                sources.computed.push(node.meta().name.clone());
            } else {
                for value in forms {
                    if !sources.constants.contains(&value) {
                        sources.constants.push(value);
                    }
                }
                // A constant's own inputs are constants too, and
                // nothing behind them can supply other forms.
                continue;
            }
        }
        for source in &wiring[i] {
            match source {
                WireSource::NodeOutput(j, _) => pending.push(*j),
                WireSource::Input(j) => {
                    if !std::mem::replace(&mut seen_inputs[*j], true)
                        && is_dataset_port(input_defs[*j].port_type)
                    {
                        sources.inputs.push(input_defs[*j].name.clone());
                    }
                }
            }
        }
    }
    sources.inputs.sort();
    sources.computed.sort();
    sources
}

/// The dataset forms an output can depend on
/// ([`PolydatProgram::dataset_sources`]).
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct DatasetSources {
    /// The `forms` values fixed when the program was built that the
    /// output can depend on, each once.
    pub constants: Vec<crate::dataset_value::DatasetValue>,
    /// The names of the `forms` and `fragment` inputs the output can
    /// depend on. A `forms` input holds its value from the moment the
    /// kernel is bound under the scope that declares it
    /// ([`Kernel::input_value`](super::Kernel::input_value)); a
    /// `fragment` input holds nothing until a cycle.
    pub inputs: Vec<String>,
    /// The names of the nodes that compute `forms` from something not
    /// fixed when the program was built, such as a source string that
    /// arrives as an input. Their forms cannot be known before a cycle.
    pub computed: Vec<String>,
}

/// A compiled program: the nodes in topological order, their wiring,
/// the inputs, the outputs, and the metadata the compiler attached.
/// Immutable once built, and shared across kernels through an `Arc`.
pub struct PolydatProgram {
    /// Node instances in topological order.
    pub(crate) nodes: Vec<Box<dyn PolydatNode>>,
    /// For each node, the wiring of its input ports.
    pub(crate) wiring: Vec<Vec<WireSource>>,
    /// For each node, the wires the interpreter gathers into values
    /// when it evaluates the node: its wiring, less the wires it reads
    /// the slots of a node whose state constants are fixed at
    /// initialization on last (the stand-in's number and constants, a
    /// native cone's boundary inputs of them), which are bound when the
    /// kernel is initialized and never read as values
    /// ([`Self::set_late_state`]). A list of its own, so the
    /// interpreter's per-node path indexes one list, as it would the
    /// wiring.
    pub(crate) gathered: Vec<Vec<WireSource>>,
    /// All input definitions (coordinates first, then captures).
    input_defs: Vec<InputDef>,
    /// Original source text that produced this program. Arc-shared
    /// so multiple references (diagnostics, describe, debugger) don't
    /// duplicate the string. Empty if constructed programmatically.
    source: Arc<String>,
    /// Diagnostic context describing where this program came from
    /// (e.g., "workload.yaml bindings", "phase rampup (pname=label-1)").
    /// Required on all construction paths — no silent empty contexts.
    context: Arc<String>,
    /// How many of the inputs are coordinate inputs (set via put_coordinates(&[u64])).
    /// Inputs at indices [0..coord_count) are coordinates.
    /// Inputs at indices [coord_count..) are capture inputs.
    coord_count: usize,
    /// How many values the coordinates' flat form holds, which
    /// `put_coordinates` takes: one for a `u64` coordinate, two for a
    /// register coordinate.
    coord_slots: usize,
    /// How long a `put_coordinates` list may be and still be one value per
    /// input, written by index: the coordinate count of a program with
    /// no register coordinate, and zero for a program with one, every
    /// list of which is read by `register_layout`.
    indexed_coords: usize,
    /// Per coordinate, the lane view of a register coordinate and
    /// `None` for a `u64` one. Kept only when the program has a
    /// register coordinate: without one the flat form is one value per
    /// coordinate, and a state writes them by index.
    register_layout: Option<Arc<[Option<crate::ast::RegLanes>]>>,
    /// Map from output variate name to `(node_index, output_port_index)`.
    pub(crate) output_map: HashMap<String, (usize, usize)>,
    /// Outputs in declaration order: (name, node_index, port_index).
    /// Stable ordering for positional access.
    output_list: Vec<(String, usize, usize)>,
    /// Per-node input provenance (exact multi-word mask). Bit i
    /// is set if the node transitively depends on graph input i.
    /// One projection of the node inventory — see
    /// [`Self::compute_node_inventory`].
    pub(crate) input_provenance: Vec<ProvMask>,
    /// Per-input dependent node lists. For each input, the list of
    /// node indices that transitively depend on it.
    input_dependents: Vec<Vec<usize>>,
    /// Nodes that are nondeterministic (nullary / declared
    /// `Purity::Nondeterministic`) or downstream of one — shared
    /// by every state constructor's cache-invalidation seed.
    nondet_nodes: Vec<usize>,
    /// Per-node flag: dependency cone contains a
    /// `Purity::SideChannel` node.
    side_channel_nodes: Vec<bool>,
    /// The compile-constant nodes and the values each answered when the
    /// program was built, every output in port order, whatever their
    /// types and however many outputs a node has (engines.md §3.1).
    /// Every state of the program starts with each of these nodes
    /// current and holding these values, and `invalidate_all` leaves
    /// them so: none runs again in any kernel.
    constants: Arc<[(usize, Box<[crate::ast::Value]>)]>,
    /// The nodes of [`Self::constants`], for a state's `invalidate_all`.
    constant_nodes: Arc<[usize]>,
    /// Output binding modifiers: `shared` or `final`.
    /// Only populated for outputs that have a modifier; absent = default.
    output_modifiers: HashMap<String, crate::dsl::ast::BindingModifier>,
    /// Names exposed by this program *only* to pass them through
    /// the scope chain — not because the scope's own bindings or
    /// specs reference them. Set by intermediate-scope synthesis
    /// (for_each / for_combinations / do-loop) when auto-cascading
    /// workload params or other inherited values: an `extern` is
    /// declared so `materialize_wiring_from_outer` can wire the value, but the
    /// scope itself doesn't *own* the name. Display layers
    /// (scenario tree pre-map, TUI per-scope listing) use this
    /// to distinguish "names defined here" from "names visible
    /// here through inheritance."
    inherited_outputs: std::collections::HashSet<String>,
    /// Source schemas declared in the Polydat program. The runtime queries
    /// these to discover data sources and their extents.
    cursor_schemas: Vec<crate::iteration::source::SourceSchema>,
    /// The `const` bindings a kernel initializes, in dependency order.
    const_inits: Vec<crate::kernel::ConstInit>,
    /// How much of the graph was fused into native cones when the
    /// program was built: what its kernels report as their engine.
    cone_mode: crate::compile::cone::JitMode,
    /// Per node, why the cone extractor left it out of a native cone;
    /// `None` for a cone. Empty when no extractor ran.
    not_native: Vec<Option<crate::NotNative>>,
    /// Per node, its place in the canonical order
    /// (`ResolvedDag::ranks`); empty when each node's index is its
    /// place.
    node_ranks: Vec<Box<[usize]>>,
    /// Compiled `for` traversals declared at this program's top level,
    /// in document order (for_traversal.md). Each carries its child program.
    traversals: Vec<crate::dsl::traversal::Traversal>,
    /// Producer bindings (`name := for ...`) declared at this level.
    producers: Vec<crate::dsl::traversal::Producer>,
    /// Names declared with the `const` keyword in the source: literal
    /// consts, folded at build, and consts evaluated when a kernel is
    /// initialized (`const_inits`). Strict mode reads this set to find a
    /// const whose value fell through to the enclosing scope.
    pub(crate) const_outputs: std::collections::HashSet<String>,
    /// Rule 2 write-through bindings produced when this program
    /// was synthesized by the subcontext builder's finalize step
    /// (subcontext_construction.md §3.1).
    /// Each entry pairs an export name (a cell-bound input slot
    /// on this program) with the synthetic `__write_<name>`
    /// source output the rewrite emitted.
    ///
    /// Carried on the program — not just on the kernel — so any
    /// kernel built from this program automatically inherits the
    /// bindings. Without this, a kernel created from the cached
    /// program (`from_program` / `create_kernel`) would
    /// produce a kernel with empty write-throughs and the
    /// per-cycle commit would silently no-op.
    pub(crate) write_throughs: Vec<crate::kernel::KernelWriteThrough>,
    /// Retained AST that produced this program. Live metadata —
    /// read by the subscope synthesizer to integrate parent
    /// bindings' matter into child scopes. A binding's graph
    /// structure may not be contiguous in source text, so the AST
    /// is the canonical view of what defines each binding. `None`
    /// only for programmatic construction paths that bypass the
    /// parser; the DSL entry points always populate this.
    pub(crate) ast: Option<Arc<PolydatFile>>,
    /// The ledger this program was recorded in: the root's, shared by
    /// every program of the tree.
    ledger: Arc<CompileLedger>,
    /// The resource scope of the tree this program belongs to: the
    /// root's, shared by every program of the tree.
    resources: crate::resource::ResourceScope,
    /// The digest of the graph the compiler resolved, before the
    /// interpreter folded or fused it: what makes this program's
    /// canonical hash equal the compiled engines'. `None` for a program
    /// built without the compiler, whose own graph is hashed instead.
    graph_identity: Option<[u8; 32]>,
    /// The program's state constants fixed only at initialization
    /// (polydat_grammar.md §8), which every kernel of it sets when it is
    /// initialized.
    late: Option<crate::kernel::late::LateState>,
    /// The program's streams and carried folds (carried_folds.md §2.4),
    /// which every kernel of it starts with empty.
    stream_defs: Option<Arc<crate::kernel::stream::StreamDefs>>,
    /// Per output, the node that computes it as a run-time failure
    /// names it (`kernel::engines::failure_label`): what the program
    /// wrote for it. Empty for a program built without the compiler.
    failure_labels: crate::compile::assembly::FailureLabels,
    /// The outputs a host lists
    /// ([`ListedOutputs`](crate::compile::assembly::ListedOutputs)),
    /// where the compiler built the program; `None` for one built
    /// without it, which lists each output whose name the program could
    /// have written.
    listed_outputs: Option<crate::compile::assembly::ListedOutputs>,
}

unsafe impl Send for PolydatProgram {}
unsafe impl Sync for PolydatProgram {}

impl std::fmt::Debug for PolydatProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PolydatProgram")
            .field("nodes", &self.nodes.len())
            .field("inputs", &self.input_names())
            .field("coord_count", &self.coord_count)
            .finish()
    }
}

impl PolydatProgram {
    /// Create a program with explicit input definitions and output
    /// ordering, recorded in `ledger`.
    // Nine parameters describe one compiled program definition; a
    // params struct would reshape the construction protocol, not
    // clean up a lint — see `PolydatKernel::new_with_inputs`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_inputs(
        nodes: Vec<Box<dyn PolydatNode>>,
        wiring: Vec<Vec<WireSource>>,
        input_defs: Vec<InputDef>,
        coord_count: usize,
        output_map: HashMap<String, (usize, usize)>,
        output_order: Vec<String>,
        source: &str,
        context: &str,
        ledger: Arc<CompileLedger>,
    ) -> Self {
        ledger.record();
        let inventory = Self::compute_node_inventory(&nodes, &wiring);
        // A node that reads a wire through a free widening whose `Value`
        // carrier changes reads it through `WidenedReads`; every other
        // node is as built (type_system.md §6.1).
        let widened_reads = crate::compile::assembly::widened_reads_of(&nodes, &wiring, |i| {
            input_defs.get(i).map(|d| d.port_type)
        });
        let nodes: Vec<Box<dyn PolydatNode>> = nodes
            .into_iter()
            .zip(widened_reads)
            .map(|(node, widened)| super::widened::WidenedReads::wrap(node, widened))
            .collect();
        let input_dependents =
            Self::compute_dependents(&inventory.input_provenance, input_defs.len());
        let output_list = Self::build_output_list(&output_order, &output_map);
        let lanes: Vec<Option<crate::ast::RegLanes>> = input_defs
            .iter()
            .take(coord_count)
            .map(|d| crate::ast::RegLanes::of(d.port_type))
            .collect();
        let coord_slots = lanes.iter().map(|l| if l.is_some() { 2 } else { 1 }).sum();
        let register_layout: Option<Arc<[Option<crate::ast::RegLanes>]>> =
            lanes.iter().any(Option::is_some).then(|| lanes.into());
        let indexed_coords = if register_layout.is_some() {
            0
        } else {
            coord_count
        };
        let gathered = wiring.clone();
        Self {
            nodes,
            wiring,
            gathered,
            input_defs,
            coord_count,
            coord_slots,
            indexed_coords,
            register_layout,
            output_map,
            output_list,
            input_provenance: inventory.input_provenance,
            input_dependents,
            nondet_nodes: inventory.nondet_nodes,
            side_channel_nodes: inventory.side_channel_nodes,
            constants: Arc::from([]),
            constant_nodes: Arc::from([]),
            source: Arc::new(source.to_string()),
            context: Arc::new(context.to_string()),
            output_modifiers: HashMap::new(),
            inherited_outputs: std::collections::HashSet::new(),
            cursor_schemas: Vec::new(),
            const_inits: Vec::new(),
            cone_mode: crate::compile::cone::JitMode::Off,
            not_native: Vec::new(),
            node_ranks: Vec::new(),
            traversals: Vec::new(),
            producers: Vec::new(),
            const_outputs: std::collections::HashSet::new(),
            write_throughs: Vec::new(),
            ast: None,
            ledger,
            resources: crate::resource::ResourceScope::new(),
            graph_identity: None,
            late: None,
            stream_defs: None,
            failure_labels: Default::default(),
            listed_outputs: None,
        }
    }

    /// Mark a binding as declared with the `const` keyword. The
    /// const-binding contract (evaluation_model.md, "Const Binding
    /// Contract") is checked against this set.
    pub(crate) fn mark_const_output(&mut self, name: &str) {
        self.const_outputs.insert(name.to_string());
    }

    /// Set the program's Rule 2 write-through bindings. Called
    /// once by the subcontext builder's finalize step right after
    /// compile, while the program Arc is still uniquely owned.
    /// Every kernel built from this program afterwards inherits
    /// the bindings via `from_program`'s automatic seeding.
    pub(crate) fn set_write_throughs(
        &mut self,
        write_throughs: Vec<crate::kernel::KernelWriteThrough>,
    ) {
        self.write_throughs = write_throughs;
    }

    /// Read this program's Rule 2 write-through bindings.
    /// Used by `PolydatKernel::from_program` to auto-seed the
    /// kernel's `write_throughs` field, so the per-fiber
    /// re-instance path picks them up without a side channel.
    pub(crate) fn write_throughs(&self) -> &[crate::kernel::KernelWriteThrough] {
        &self.write_throughs
    }

    /// Attach the parsed AST as live metadata. Called once by
    /// every DSL compile entry point right after assembly, while
    /// the program Arc is still uniquely owned.
    pub(crate) fn set_ast(&mut self, ast: Arc<PolydatFile>) {
        self.ast = Some(ast);
    }

    /// The retained AST that produced this program, if any. The
    /// subscope synthesizer queries this to integrate parent bindings'
    /// graph structure into child scopes. Returns `None` for
    /// programs built via programmatic (non-DSL) paths.
    pub fn ast(&self) -> Option<&Arc<PolydatFile>> {
        self.ast.as_ref()
    }

    /// The compile ledger of the tree this program belongs to.
    pub fn ledger(&self) -> &Arc<CompileLedger> {
        &self.ledger
    }

    /// The resource scope of the tree this program belongs to.
    pub fn resources(&self) -> &crate::resource::ResourceScope {
        &self.resources
    }

    /// Record the resource scope of the tree, before the program is
    /// shared.
    pub(crate) fn set_resources(&mut self, resources: crate::resource::ResourceScope) {
        self.resources = resources;
    }

    /// Find the `Statement` that defines binding `name` in this
    /// program's retained AST. Matches both single-target
    /// `InitBinding`/`CycleBinding` and tuple-target destructuring
    /// bindings (where `name` is one of several targets). Returns
    /// `None` if no AST is retained or no binding defines `name`.
    pub fn binding_ast_for(&self, name: &str) -> Option<&Statement> {
        let ast = self.ast.as_ref()?;
        ast.statements.iter().find(|stmt| match stmt {
            Statement::Binding(b) => b.targets.iter().any(|t| t == name),
            _ => false,
        })
    }

    /// Compute the transitive closure of bindings needed to
    /// materialise `name` locally in a descendant scope: case 3
    /// (local matter inclusion) of the wire-reference classification.
    ///
    /// Starting from the binding that defines `name`, recursively
    /// walk the RHS expression tree following `Ident` references.
    /// For each referenced name, if it's defined by another
    /// binding in this program's AST AND is not effectively final
    /// (the four-case rule treats final as a separate cascade),
    /// include that binding too and recurse.
    ///
    /// Termination boundaries:
    /// - `final` / `shared` outputs (effectively const upstream;
    ///   caller emits as promoted-final in case 1)
    /// - `extern` ports (caller handles as case 2 cascade)
    /// - Input slots (`cycle`, etc.)
    /// - Names defined nowhere (will surface as unresolved at
    ///   compile time of the child scope)
    ///
    /// Returns the bindings in topological order (dependencies
    /// first), each statement once: a tuple-target statement whose
    /// targets are needed more than once appears at the first. The
    /// contract is wire_materialization.md, "Local inclusion".
    /// Names already in `excluded` are not re-walked,
    /// letting callers express "stop here — this name is locally
    /// defined / coordinated / already collected".
    pub fn local_inclusion_chain<'a>(
        &'a self,
        name: &str,
        excluded: &std::collections::HashSet<String>,
    ) -> Vec<&'a Statement> {
        let mut out: Vec<&'a Statement> = Vec::new();
        let mut visited: std::collections::HashSet<String> = excluded.clone();
        self.collect_chain_into(name, &mut out, &mut visited);
        out
    }

    fn collect_chain_into<'a>(
        &'a self,
        name: &str,
        out: &mut Vec<&'a Statement>,
        visited: &mut std::collections::HashSet<String>,
    ) {
        if !visited.insert(name.to_string()) {
            return;
        }
        // `final` / `shared` bindings stop the walk: they're case 1
        // (promoted-final or shared-cell) at the call site, not
        // case 3. Skip silently.
        let modifier = self.output_modifier(name);
        if modifier == crate::dsl::ast::BindingModifier::CONST
            || modifier == crate::dsl::ast::BindingModifier::SHARED
        {
            return;
        }
        let Some(stmt) = self.binding_ast_for(name) else {
            return;
        };
        let Statement::Binding(binding) = stmt else {
            return;
        };
        // The statement defines every one of its targets, so each
        // target is visited now: a tuple-target statement is included
        // once, however many of its targets the chain needs.
        for target in &binding.targets {
            visited.insert(target.clone());
        }
        let value = &binding.value;
        // Recurse into dependencies first, then push this stmt —
        // produces topo order (deps before dependents).
        let mut refs = std::collections::HashSet::new();
        crate::dsl::validate::collect_references(value, &mut refs);
        let mut refs_sorted: Vec<String> = refs.into_iter().collect();
        refs_sorted.sort();
        for r in refs_sorted {
            self.collect_chain_into(&r, out, visited);
        }
        out.push(stmt);
    }

    /// Read the input classification for slot `idx`.
    pub fn input_kind(&self, idx: usize) -> Option<crate::kernel::InputKind> {
        self.input_defs.get(idx).map(|d| d.kind)
    }

    /// Look up `name` in the output map, returning `(node_idx, port_idx)`.
    /// Public surface for the scope-init pass and other consumers
    /// outside the kernel module.
    pub fn output_map_lookup(&self, name: &str) -> Option<&(usize, usize)> {
        self.output_map.get(name)
    }

    /// Iterate every (output-name, (node_idx, port_idx)) pair.
    /// Used by the eval-panic enricher to reverse-resolve which
    /// output(s) a given node feeds when reporting which binding
    /// the panic originated from.
    pub fn output_map_iter(&self) -> impl Iterator<Item = (&String, &(usize, usize))> {
        self.output_map.iter()
    }

    /// Set the binding modifier for a named output.
    pub(crate) fn set_output_modifier(
        &mut self,
        name: &str,
        modifier: crate::dsl::ast::BindingModifier,
    ) {
        if modifier != crate::dsl::ast::BindingModifier::NONE {
            self.output_modifiers.insert(name.to_string(), modifier);
            if modifier.is_volatile() {
                self.refresh_never_current();
            }
        }
    }

    /// Recompute the nodes an engine may never treat as current.
    ///
    /// The inventory computes that set when the program is built,
    /// from the nodes' own declarations, and the output modifiers are
    /// installed after — so the build's set leaves out a node feeding
    /// a `volatile` output, and this recomputes it. `volatile` is the
    /// author's statement that a wire's value is not a function of
    /// its inputs, which is precisely the case the node cannot declare
    /// for itself, and evaluation_model.md §"Non-Deterministic Nodes"
    /// says such a node is excluded from the fold *and* never treated
    /// as current, so a volatile binding is not cached per cycle.
    fn refresh_never_current(&mut self) {
        let classes = Self::classify_lifecycle(
            &self.nodes,
            &self.wiring,
            &self.input_defs,
            &self.output_map,
            &self.output_modifiers,
        );
        let mut marked = vec![false; self.nodes.len()];
        for &i in &self.nondet_nodes {
            marked[i] = true;
        }
        for (i, nd) in classes.nondeterministic.iter().enumerate() {
            if *nd {
                marked[i] = true;
            }
        }
        self.nondet_nodes = marked
            .iter()
            .enumerate()
            .filter_map(|(i, m)| m.then_some(i))
            .collect();
    }

    /// Query the binding modifier for a named output.
    pub fn output_modifier(&self, name: &str) -> crate::dsl::ast::BindingModifier {
        self.output_modifiers
            .get(name)
            .copied()
            .unwrap_or(crate::dsl::ast::BindingModifier::NONE)
    }

    /// Return all output names that have the `shared` modifier.
    pub fn shared_outputs(&self) -> Vec<&str> {
        self.output_modifiers
            .iter()
            .filter(|(_, m)| **m == crate::dsl::ast::BindingModifier::SHARED)
            .map(|(n, _)| n.as_str())
            .collect()
    }

    /// Mark `name` as an inherited (cascade-propagated) output —
    /// declared on this program only to flow the value through
    /// to descendants via `materialize_wiring_from_outer`, not because this
    /// scope's own bindings or specs reference it.
    pub fn mark_inherited(&mut self, name: &str) {
        self.inherited_outputs.insert(name.to_string());
    }

    /// The program's state constants fixed only at initialization.
    pub(crate) fn late_state(&self) -> Option<&crate::kernel::late::LateState> {
        self.late.as_ref()
    }

    /// The program's streams, when it declares any.
    pub(crate) fn stream_defs(&self) -> Option<&Arc<crate::kernel::stream::StreamDefs>> {
        self.stream_defs.as_ref()
    }

    /// Record the program's streams, before it is shared.
    pub(crate) fn set_stream_defs(&mut self, defs: Arc<crate::kernel::stream::StreamDefs>) {
        self.stream_defs = Some(defs);
    }

    /// Record the program's late state constants, before it is shared:
    /// the wires each node reads the slots their initialization writes
    /// on last (a late node's number and constants, and a native cone's
    /// boundary inputs of them) leave what the interpreter gathers
    /// ([`Self::gathered`]), and are bound when a kernel is initialized.
    pub(crate) fn set_late_state(&mut self, late: crate::kernel::late::LateState) {
        let bound: std::collections::HashSet<usize> = late
            .slot_names()
            .filter_map(|n| self.find_input(n))
            .collect();
        self.gathered = self
            .wiring
            .iter()
            .map(|wires| {
                let own = wires.len()
                    - wires
                        .iter()
                        .rev()
                        .take_while(|w| matches!(w, WireSource::Input(i) if bound.contains(i)))
                        .count();
                wires[..own].to_vec()
            })
            .collect();
        self.late = Some(late);
    }

    /// Is `name` an inherited (cascade-propagated) output? See
    /// [`Self::mark_inherited`].
    pub fn is_inherited(&self, name: &str) -> bool {
        self.inherited_outputs.contains(name)
    }

    /// Return only the outputs *owned* by this program — names
    /// the scope's own bindings, externs, or specs declared,
    /// excluding inherited cascade-propagation outputs and the outputs
    /// the compiler made for parts of expressions and for its own nodes
    /// (`r__anon_0`, `__m_0_y`), which
    /// [`Kernel::output_names`](crate::kernel::Kernel::output_names)
    /// does not list either. Used by the scenario tree pre-map and TUI
    /// to render per-scope "what's defined here" without listing every
    /// inherited name. Output order matches `output_names`.
    pub fn own_output_names(&self) -> Vec<&str> {
        self.listed_output_names()
            .into_iter()
            .filter(|name| !self.inherited_outputs.contains(*name))
            .collect()
    }

    /// Return all output names that have the `const` modifier.
    pub fn const_outputs(&self) -> Vec<&str> {
        self.output_modifiers
            .iter()
            .filter(|(_, m)| **m == crate::dsl::ast::BindingModifier::CONST)
            .map(|(n, _)| n.as_str())
            .collect()
    }

    /// The original source text that produced this program.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Diagnostic context (e.g., "workload.yaml bindings").
    pub fn context(&self) -> &str {
        &self.context
    }

    /// Source schemas declared in this program. The runtime queries
    /// these to discover data sources, their extents, and projections.
    pub fn cursor_schemas(&self) -> &[crate::iteration::source::SourceSchema] {
        &self.cursor_schemas
    }

    /// Set source schemas (called by the compiler after processing source declarations).
    pub(crate) fn set_cursor_schemas(
        &mut self,
        schemas: Vec<crate::iteration::source::SourceSchema>,
    ) {
        self.cursor_schemas = schemas;
    }

    /// The `const` bindings a kernel of this program initializes, in the
    /// order it evaluates them.
    pub fn const_inits(&self) -> &[crate::kernel::ConstInit] {
        &self.const_inits
    }

    /// Whether the output's value is fixed for a kernel's life: a
    /// `const`, captured at initialization, or a value folded at build:
    /// a compile-constant node the build evaluated, `None` included,
    /// which stays in the graph when no literal holds its value, or a
    /// node that reads nothing and is not nondeterministic. A computed
    /// output is not, whether or not it has been pulled.
    pub(crate) fn is_fixed_output(&self, name: &str) -> bool {
        if self.const_outputs.contains(name) {
            return true;
        }
        self.output_map.get(name).is_some_and(|(node, _)| {
            self.constant_nodes.contains(node)
                || (self.wiring[*node].is_empty() && !self.nondet_nodes.contains(node))
        })
    }

    /// Record the const bindings, before the program is shared.
    pub(crate) fn set_const_inits(&mut self, inits: Vec<crate::kernel::ConstInit>) {
        self.const_inits = inits;
    }

    /// How much of the graph was fused into native cones at build.
    pub fn cone_mode(&self) -> crate::compile::cone::JitMode {
        self.cone_mode
    }

    pub(crate) fn set_cone_mode(&mut self, mode: crate::compile::cone::JitMode) {
        self.cone_mode = mode;
    }

    pub(crate) fn set_not_native(&mut self, not_native: Vec<Option<crate::NotNative>>) {
        self.not_native = not_native;
    }

    /// Record each node's place in the canonical order: the positions
    /// of the nodes it stands for, its own or a native cone's members'
    /// in member order. Empty when each node's index is its place.
    pub(crate) fn set_node_ranks(&mut self, ranks: Vec<Box<[usize]>>) {
        self.node_ranks = ranks;
    }

    /// The place in the canonical order of node `node`'s `member`: the
    /// member of a native cone, or the node itself (`member` 0). What a
    /// read with two failures compares (engines.md §3.4).
    pub(crate) fn node_rank(&self, node: usize, member: usize) -> usize {
        match self.node_ranks.get(node) {
            Some(ranks) => ranks
                .get(member)
                .or_else(|| ranks.first())
                .copied()
                .unwrap_or(node),
            None => node,
        }
    }

    /// The `for` traversals declared at this program's top level, each
    /// with its compiled child program (for_traversal.md §5.1: one program per
    /// lexical position).
    pub fn traversals(&self) -> &[crate::dsl::traversal::Traversal] {
        &self.traversals
    }

    /// Producer bindings declared at this program's top level.
    pub fn producers(&self) -> &[crate::dsl::traversal::Producer] {
        &self.producers
    }

    pub(crate) fn set_traversals(
        &mut self,
        traversals: Vec<crate::dsl::traversal::Traversal>,
        producers: Vec<crate::dsl::traversal::Producer>,
    ) {
        self.traversals = traversals;
        self.producers = producers;
    }

    /// Build ordered output list from declaration order and the output map.
    fn build_output_list(
        output_order: &[String],
        output_map: &HashMap<String, (usize, usize)>,
    ) -> Vec<(String, usize, usize)> {
        // Use declaration order from the assembler
        let mut list: Vec<(String, usize, usize)> = output_order
            .iter()
            .filter_map(|name| output_map.get(name).map(|&(ni, pi)| (name.clone(), ni, pi)))
            .collect();
        // Add any outputs not in the declaration order (shouldn't happen,
        // but defensive against manual assembler use). Sort the
        // tail by name so the ordering is deterministic across
        // processes — HashMap iteration is per-process-randomised,
        // and a deterministic tail keeps the canonical-program
        // identity (and therefore checkpoint phase-hash) stable
        // across resume invocations.
        let mut tail: Vec<(&String, &(usize, usize))> = output_map
            .iter()
            .filter(|(name, _)| !output_order.contains(*name))
            .collect();
        tail.sort_by(|a, b| a.0.cmp(b.0));
        for (name, &(ni, pi)) in tail {
            list.push((name.clone(), ni, pi));
        }
        list
    }

    /// Invert provenance into per-input dependent node lists.
    pub(crate) fn compute_dependents(
        provenance: &[ProvMask],
        num_inputs: usize,
    ) -> Vec<Vec<usize>> {
        let mut deps = vec![Vec::new(); num_inputs];
        for (node_idx, prov) in provenance.iter().enumerate() {
            for (input_idx, dep) in deps.iter_mut().enumerate() {
                if prov.contains(input_idx) {
                    dep.push(node_idx);
                }
            }
        }
        deps
    }

    /// Thin projection for callers that need only the provenance
    /// masks (assembly/select/hybrid feed them straight into
    /// [`Self::compute_dependents`]). Same ONE walker underneath.
    pub(crate) fn compute_provenance(
        nodes: &[Box<dyn PolydatNode>],
        wiring: &[Vec<WireSource>],
    ) -> Vec<ProvMask> {
        Self::compute_node_inventory(nodes, wiring).input_provenance
    }

    /// The runtime model's lifecycle classification of every node
    /// (graph_compiler.md §3.1), the one rule the interpreter's
    /// fold and every compiled engine share: a node is compile-constant
    /// when no coordinate or external-write input reaches it and neither
    /// it nor anything upstream is declared nondeterministic or
    /// `volatile`; scope-init when only iteration externs reach it;
    /// dynamic otherwise. `nondeterministic` is the declared volatility
    /// and its downstream contagion on its own, which an engine never
    /// treats as current.
    pub(crate) fn classify_lifecycle(
        nodes: &[Box<dyn PolydatNode>],
        wiring: &[Vec<WireSource>],
        input_defs: &[InputDef],
        output_map: &HashMap<String, (usize, usize)>,
        output_modifiers: &HashMap<String, crate::dsl::ast::BindingModifier>,
    ) -> LifecycleClasses {
        use crate::kernel::InputKind;
        let n = nodes.len();
        let mut lifecycle: Vec<EvalLifecycle> = vec![EvalLifecycle::CompileConst; n];
        let mut nondeterministic: Vec<bool> = vec![false; n];
        for (i, wires) in wiring.iter().enumerate() {
            for source in wires {
                if let WireSource::Input(idx) = source {
                    let kind = input_defs
                        .get(*idx)
                        .map(|d| d.kind)
                        .unwrap_or(InputKind::Coordinate);
                    let lc = match kind {
                        // A const slot holds a value fixed when the kernel is
                        // initialized, so what reads it is not per-cycle work.
                        InputKind::IterationExtern | InputKind::Const => EvalLifecycle::ScopeInit,
                        InputKind::Coordinate | InputKind::ExternalWrite => EvalLifecycle::Dynamic,
                    };
                    if lc > lifecycle[i] {
                        lifecycle[i] = lc;
                    }
                }
            }
            // Per R1.v: a node declaring `Purity::Nondeterministic` is
            // intrinsically volatile; the fold leaves it alone and the
            // canonical hash sees its shape, never a value.
            let declared = matches!(
                nodes[i].purity(),
                crate::ast::Purity::Nondeterministic { .. }
            );
            // `volatile` is the author's declaration that a wire's
            // value is nondeterministic across invocations and must not
            // be folded into the workload's identity
            // (composition_substrate.md §3, "Volatility opt-in"). Every
            // output modifier is walked, not only the
            // exposed outputs, so a binding pruned from the output list
            // still marks its producing node.
            let modifier = output_modifiers.iter().any(|(name, m)| {
                m.is_volatile()
                    && output_map
                        .get(name)
                        .map(|(ni, _)| *ni == i)
                        .unwrap_or(false)
            });
            if declared || modifier {
                lifecycle[i] = EvalLifecycle::Dynamic;
                nondeterministic[i] = true;
            }
        }
        // Propagate: a node's lifecycle is the max of its own seed and
        // every upstream node's, and volatility is contagious downstream.
        let mut changed = true;
        while changed {
            changed = false;
            for i in 0..n {
                for source in &wiring[i] {
                    if let WireSource::NodeOutput(upstream, _) = source {
                        if lifecycle[*upstream] > lifecycle[i] {
                            lifecycle[i] = lifecycle[*upstream];
                            changed = true;
                        }
                        if nondeterministic[*upstream] && !nondeterministic[i] {
                            nondeterministic[i] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        LifecycleClasses {
            lifecycle,
            nondeterministic,
        }
    }

    /// THE node-inventory walker — the ONE forward pass over the
    /// wire graph that computes every per-node reachability
    /// attribute the program carries:
    ///
    /// - **input provenance** — which inputs transitively feed
    ///   each node, as an exact multi-word [`ProvMask`], so a
    ///   consumed-params projection on a many-param workload root
    ///   sees every input it reads;
    /// - **nondeterminism contagion** — nullary or
    ///   `Purity::Nondeterministic` nodes and everything
    ///   downstream of them (per R1.v's intrinsic-volatility
    ///   carve-out; consumers of a volatile producer must not
    ///   retain stale cached values across cycles);
    /// - **side-channel contagion** — nodes whose dependency
    ///   cone contains a `Purity::SideChannel` node (`log_*`,
    ///   diagnostics), so the per-cycle fire-side-effects pass
    ///   knows which outputs to pull.
    ///
    /// Every other consumer — engine invalidation
    /// (`compute_dependents` → `input_dependents`, and the JIT's
    /// slot provenance derived from it), `extern_closure`,
    /// `cone_has_side_channel`, the two state constructors — is
    /// a PROJECTION of this inventory. Do not add another
    /// traversal over `wiring` for a per-node attribute; add a
    /// field here. (The engine cone guards — JIT and closure
    /// kernels' slot provenance / changed masks — carry the same
    /// multi-word [`ProvMask`] shape host-side; the generated
    /// machine code never sees a mask.)
    ///
    /// Fixpoint iteration (not a single topo pass) so the
    /// inventory is correct regardless of node ordering; the
    /// graphs are DAGs, so it converges in at most graph-depth
    /// rounds and in practice two.
    pub(crate) fn compute_node_inventory(
        nodes: &[Box<dyn PolydatNode>],
        wiring: &[Vec<WireSource>],
    ) -> NodeInventory {
        let n = nodes.len();
        let mut prov: Vec<ProvMask> = (0..n).map(|_| ProvMask::empty()).collect();
        let mut nondet: Vec<bool> = (0..n)
            .map(|i| {
                let nullary = wiring[i].is_empty() && nodes[i].meta().ins.is_empty();
                let declared = matches!(
                    nodes[i].purity(),
                    crate::ast::Purity::Nondeterministic { .. }
                );
                nullary || declared
            })
            .collect();
        let mut side: Vec<bool> = (0..n)
            .map(|i| matches!(nodes[i].purity(), crate::ast::Purity::SideChannel { .. }))
            .collect();

        let mut changed = true;
        while changed {
            changed = false;
            for i in 0..n {
                for source in &wiring[i] {
                    match source {
                        WireSource::Input(idx) => {
                            changed |= prov[i].set(*idx);
                        }
                        WireSource::NodeOutput(up, _) => {
                            let up = *up;
                            if up == i {
                                continue; // defensive: DAGs don't self-loop
                            }
                            let (a, b) = if up < i {
                                let (l, r) = prov.split_at_mut(i);
                                (&l[up], &mut r[0])
                            } else {
                                let (l, r) = prov.split_at_mut(up);
                                (&r[0], &mut l[i])
                            };
                            changed |= b.union_with(a);
                            if nondet[up] && !nondet[i] {
                                nondet[i] = true;
                                changed = true;
                            }
                            if side[up] && !side[i] {
                                side[i] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        NodeInventory {
            input_provenance: prov,
            nondet_nodes: (0..n).filter(|&i| nondet[i]).collect(),
            side_channel_nodes: side,
        }
    }

    /// The scratch every node of this program declares, one set per
    /// node, for a state of its own (axiom S3): storage belongs to the
    /// state, never to the shared node. Each set is in cache lines of
    /// its own, as the entries it holds are rewritten per cycle.
    fn node_scratch(&self) -> Vec<crate::kernel::lines::Lines<crate::ast::ScratchBuf>> {
        self.nodes
            .iter()
            .map(|n| {
                n.scratch_layout()
                    .into_iter()
                    .map(crate::ast::ScratchBuf::new)
                    .collect::<Vec<_>>()
                    .into()
            })
            .collect()
    }

    /// Each node's output buffers and clean flag as a new state starts
    /// them: a compile-constant node current and holding the values the
    /// build folded ([`Self::constants`]), every other node not current
    /// and holding `None`.
    fn initial_buffers(&self) -> (Vec<Vec<Value>>, Vec<bool>) {
        let mut buffers: Vec<Vec<Value>> = self
            .nodes
            .iter()
            .map(|n| vec![Value::None; n.meta().outs.len()])
            .collect();
        let mut clean = vec![false; self.nodes.len()];
        for (node, values) in self.constants.iter() {
            buffers[*node] = values.to_vec();
            clean[*node] = true;
        }
        (buffers, clean)
    }

    /// Build an EngineCore (shared by all state constructors), with what
    /// a cycle writes in cache lines of its own (`EngineCore`).
    fn build_engine_core(&self) -> EngineCore {
        let (buffers, node_clean) = self.initial_buffers();
        let inputs: Vec<Value> = self.input_defs.iter().map(|d| d.default.clone()).collect();
        let input_defaults = inputs.clone();
        let max_inputs = self.wiring.iter().map(|w| w.len()).max().unwrap_or(0);
        let input_count = inputs.len();
        EngineCore {
            buffers: buffers
                .into_iter()
                .map(crate::kernel::lines::Lines::from)
                .collect(),
            node_clean: node_clean.into(),
            inputs: inputs.into(),
            input_defaults,
            input_types: self.input_defs.iter().map(|d| d.port_type).collect(),
            shared_cells: vec![None; input_count],
            // Broadcast cells allocated by `seed_output_cells`
            // (called from kernel constructors;
            // cross_fiber_invalidation.md §3.1). Start with an
            // empty Vec — the seed pass sizes it to match output
            // count.
            output_cells: Vec::new(),
            output_asked: Box::default(),
            output_ask: std::sync::Mutex::new(()),
            broadcasting: std::sync::atomic::AtomicBool::new(false),
            input_scratch: crate::kernel::lines::Lines::filled(max_inputs, Value::None),
            node_scratch: self.node_scratch(),
            // Per-scope intent-dirty vector + bit allocator
            // (cross_fiber_invalidation.md §3.1). Fresh atomic
            // per EngineCore — one per fiber state — so cells
            // allocated through this core publish their dirty
            // intent through a single shared atomic that this
            // fiber's check_clean walker reads against the
            // cone's interest mask.
            scope_intent_words: Vec::new(),
            next_cell_bit: 0,
            last_seen: vec![0; input_count],
            cell_cones: Vec::new(),
            failure_id: crate::kernel::engines::next_failure_id(),
            failed: false,
        }
    }

    /// Create a new evaluation state for this program.
    ///
    /// The state starts with every compile-constant node current and
    /// holding the value the build folded for it. Crate-private, as the
    /// raw state is: a host creates a kernel of the program
    /// ([`KernelProgram::create_kernel`](crate::kernel::KernelProgram::create_kernel)).
    pub(crate) fn create_state(&self) -> PolydatState {
        let core = self.build_engine_core();
        // Nondeterminism contagion (R1.v's intrinsic-volatility
        // carve-out): precomputed by the ONE inventory walker at
        // construction — see `compute_node_inventory`.
        let nondeterministic_nodes: Vec<usize> = self.nondet_nodes.clone();
        PolydatState::from_parts(
            core,
            self.input_dependents.clone(),
            nondeterministic_nodes,
            Arc::clone(&self.constant_nodes),
            self.register_layout.clone(),
            self.coord_count(),
        )
    }

    /// Create the provenance-scan engine state, which the test build
    /// measures the interpreter's dependent lists against.
    #[cfg(test)]
    pub(crate) fn create_provscan_state(&self) -> ProvScanState {
        let core = self.build_engine_core();
        // Nondeterminism contagion (R1.v's intrinsic-volatility
        // carve-out): precomputed by the ONE inventory walker at
        // construction — see `compute_node_inventory`.
        let nondeterministic_nodes: Vec<usize> = self.nondet_nodes.clone();
        ProvScanState::from_parts(
            core,
            self.input_provenance.clone(),
            nondeterministic_nodes,
            self.register_layout.clone(),
            self.coord_count(),
        )
    }

    /// Return the names of all inputs.
    pub fn input_names(&self) -> Vec<String> {
        self.input_defs.iter().map(|d| d.name.clone()).collect()
    }

    /// Return the number of coordinate inputs. A register coordinate
    /// is one.
    pub fn coord_count(&self) -> usize {
        self.coord_count
    }

    /// How many values the coordinates' flat form holds, which
    /// `put_coordinates` takes: one for each `u64` coordinate and two for
    /// each register coordinate, low limb first.
    pub fn coord_slots(&self) -> usize {
        self.coord_slots
    }

    /// How long a `put_coordinates` list may be and still be one value per
    /// input, written by index: the coordinate count of a program with
    /// no register coordinate, and zero for a program with one.
    #[inline]
    pub(crate) fn indexed_coords(&self) -> usize {
        self.indexed_coords
    }

    /// Find an input by name. Returns its index.
    pub fn find_input(&self, name: &str) -> Option<usize> {
        self.input_defs.iter().position(|d| d.name == name)
    }

    /// Lookup the declared port type of a named input: for a converted
    /// input, the type its readers see, not the `Dyn` slot it is
    /// written through (input_variance.md §5).
    /// Returns `None` if the name isn't an input of this program.
    pub fn input_port_type(&self, name: &str) -> Option<crate::ast::PortType> {
        self.input_defs
            .iter()
            .find(|d| d.name == name)
            .map(|d| d.converts_to.unwrap_or(d.port_type))
    }

    /// How input `name`'s type was established (input_variance.md §3).
    pub fn input_type_origin(&self, name: &str) -> Option<crate::kernel::TypeOrigin> {
        self.input_defs
            .iter()
            .find(|d| d.name == name)
            .map(|d| d.type_origin)
    }

    /// Lookup the declared port type of an input by index: the type
    /// [`input_port_type`](Self::input_port_type) reports for the input
    /// at `idx`, so a converted input answers with the type its readers
    /// see by index as it does by name (input_variance.md §11).
    /// Returns `None` if `idx` is out of range.
    pub fn input_port_type_by_idx(&self, idx: usize) -> Option<crate::ast::PortType> {
        self.input_defs
            .get(idx)
            .map(|d| d.converts_to.unwrap_or(d.port_type))
    }

    /// The type of the slot input `idx` is written through, which is
    /// the type of the wire a node reading the input directly is fed.
    /// It is the reported type for every input but a converted one,
    /// whose slot is `Dyn` and holds the value as written while the
    /// input reports its readers' type (input_variance.md §5). The
    /// typed write checks a value against the slot, so it converts
    /// nothing, and a converter node's input wire has this type.
    /// Returns `None` if `idx` is out of range.
    pub(crate) fn input_slot_type_by_idx(&self, idx: usize) -> Option<crate::ast::PortType> {
        self.input_defs.get(idx).map(|d| d.port_type)
    }

    /// The declared default for input `idx` — the wire's initial
    /// element. The capture layer's reset semantics (an empty
    /// min/max fold restores the wire to its author-declared
    /// identity rather than leaving `Value::None` on a typed slot)
    /// read it through this accessor.
    pub fn input_default_by_idx(&self, idx: usize) -> Option<&Value> {
        self.input_defs.get(idx).map(|d| &d.default)
    }

    /// The name of the input at `idx`, if there is one.
    pub fn input_name_by_idx(&self, idx: usize) -> Option<&str> {
        self.input_defs.get(idx).map(|d| d.name.as_str())
    }

    /// Number of declared outputs.
    pub fn output_count(&self) -> usize {
        self.output_list.len()
    }

    /// Output name at index (declaration order).
    pub fn output_name(&self, idx: usize) -> &str {
        &self.output_list[idx].0
    }

    /// Return all output names in declaration order, the outputs the
    /// compiler made for parts of expressions and for its own nodes
    /// (`r__anon_0`, `__m_0_y`) included: the program's every output, by
    /// position. A host lists a kernel's outputs through
    /// [`Kernel::output_names`](crate::kernel::Kernel::output_names) or
    /// [`Self::own_output_names`], which list only the names the program
    /// wrote.
    pub fn output_names(&self) -> Vec<&str> {
        self.output_list
            .iter()
            .map(|(n, _, _)| n.as_str())
            .collect()
    }

    /// Resolve an output name to its (node_index, port_index).
    ///
    /// Dotted names follow the field-access wire convention
    /// (`q.cursor.idx` is the wire `q__cursor__idx`), so a
    /// text-context reference resolves through the same
    /// flattening the DSL compiler applies — mirroring
    /// `PolydatKernel::lookup`.
    pub fn resolve_output(&self, name: &str) -> Option<(usize, usize)> {
        if let Some(found) = self.output_map.get(name).copied() {
            return Some(found);
        }
        if name.contains('.') {
            return self.output_map.get(&name.replace('.', "__")).copied();
        }
        None
    }

    /// The dataset forms the output `name` can depend on, through any
    /// path of the program: what a host needs, before the first cycle,
    /// to know which forms a `fragment` wire's values can belong to.
    /// `None` when the program has no such output.
    ///
    /// The answer comes from the program's wiring and is conservative:
    /// every input of every node the output can read is followed, so a
    /// node that selects between two wires contributes both, and a
    /// source the output never reads at run time may be listed, while
    /// one it does read never is missed. A host that prepares
    /// statements for one set of forms per wire accepts an output with
    /// exactly one source and refuses any other.
    ///
    /// Every engine's kernel answers the same question with the same
    /// answer ([`Kernel::dataset_sources`](super::Kernel::dataset_sources)),
    /// so a host holding a compiled kernel asks that.
    ///
    /// A source is one of three things ([`DatasetSources`]): a `forms`
    /// value fixed when the program was built, which is here to be
    /// read; a `forms` or `fragment` input; or a node that computes
    /// `forms` from something that is not constant, whose forms cannot
    /// be known before a cycle.
    ///
    /// An input is read on the kernel that has it, with no other scope
    /// consulted. A `forms` input is a constant of the enclosing scope,
    /// copied into this kernel when it was bound, so
    /// [`Kernel::input_value`](super::Kernel::input_value) hands back
    /// the forms before any cycle. A `fragment` input is a per-cycle
    /// value and holds nothing until its scope computes one, so nothing
    /// is known of it at construction: a scope that must know its forms
    /// then takes the `forms` and makes the fragment itself
    /// (`extern forms: forms`, then `predicate_at(forms, q)`). The
    /// [host questions guide] shows both with running programs.
    ///
    /// [host questions guide]: https://github.com/nosqlbench/polydat/blob/main/crates/polydat/docs/guides/host_questions.md
    pub fn dataset_sources(&self, name: &str) -> Option<DatasetSources> {
        let (start, _) = self.resolve_output(name)?;
        Some(dataset_sources_of(
            &self.nodes,
            &self.wiring,
            &self.input_defs,
            start,
        ))
    }

    /// Resolve an output index to its (node_index, port_index).
    pub fn resolve_output_by_index(&self, idx: usize) -> (usize, usize) {
        let (_, ni, pi) = &self.output_list[idx];
        (*ni, *pi)
    }

    /// Output names whose dependency cone contains a side-effecting
    /// (`Purity::SideChannel`) node — `log_*`, diagnostics, etc. These
    /// are the outputs a per-cycle "fire side effects" pass must pull so
    /// the effect runs even when the value is unused. An output whose
    /// cone is side-effect-free — including a pure or volatile
    /// metric-reader value — is excluded: it is evaluated only when its
    /// value is actually consumed, never per cycle just to fire a
    /// non-existent effect.
    pub fn outputs_with_side_effects(&self) -> Vec<String> {
        self.output_list
            .iter()
            .filter(|(_, node_idx, _)| self.cone_has_side_channel(*node_idx))
            .map(|(name, _, _)| name.clone())
            .collect()
    }

    /// True if `start`'s transitive input cone contains a node declaring
    /// `Purity::SideChannel`. A projection of the construction-time
    /// node inventory — see [`Self::compute_node_inventory`].
    fn cone_has_side_channel(&self, start: usize) -> bool {
        self.side_channel_nodes.get(start).copied().unwrap_or(false)
    }

    /// Find the output index for a name (for building memoized getters).
    pub(crate) fn output_list(&self) -> &[(String, usize, usize)] {
        &self.output_list
    }

    /// The position of a named output in the output list, if declared.
    pub fn output_index(&self, name: &str) -> Option<usize> {
        self.output_list.iter().position(|(n, _, _)| n == name)
    }

    /// Look up an output's [`crate::ast::PortType`] by name.
    ///
    /// Returns `None` for names not declared as outputs of this
    /// program. Used by the binder verification path
    /// (`polydat::binder::verify_against_kernel`) to type-check
    /// adapter binding shapes against the actual kernel wire
    /// types — symmetric counterpart to `input_port_type`.
    pub fn output_port_type(&self, name: &str) -> Option<crate::ast::PortType> {
        let (node_idx, port_idx) = self.resolve_output(name)?;
        let meta = self.node_meta(node_idx);
        meta.outs.get(port_idx).map(|out| out.typ)
    }

    /// Get the provenance mask for a node by index. `None` for an
    /// out-of-range node index.
    pub fn input_provenance_for(&self, node_idx: usize) -> Option<&ProvMask> {
        self.input_provenance.get(node_idx)
    }

    /// Hash-compare two programs for AST / constant
    /// equivalence. Two programs that produce the
    /// same `canonical_hash` are functionally equivalent at
    /// compile time; their runtime instances would differ
    /// only by parent-bound values, which `materialize_wiring_from_outer`
    /// handles. Cheap (one hash compare); doesn't allocate
    /// state. The pre-walker uses this to flatten one scope
    /// into another that materialises identical content.
    pub fn is_equivalent_to(&self, other: &PolydatProgram) -> bool {
        self.canonical_hash() == other.canonical_hash()
    }

    /// The "can-flatten?" predicate. Returns true
    /// when this program adds no Polydat content the parent
    /// program doesn't already supply — i.e. when the inner
    /// scope's contribution is structurally a subset of the
    /// parent's. The pre-walker uses this for nodes that
    /// classified as `PolydatMatter::Definitions` to detect cases
    /// where the new content turns out to be parent-equivalent
    /// (rare, but correct: a binding that duplicates a parent
    /// declaration is structurally a no-op).
    ///
    /// The check is structural: true when the inner program has
    /// no outputs but its inputs' own and no inputs beyond what the
    /// parent already exposes. New bindings whose definitions equal
    /// parent bindings are not recognized as a subset.
    pub fn is_subset_of(&self, parent: &PolydatProgram) -> bool {
        // Equivalent programs flatten trivially.
        if self.is_equivalent_to(parent) {
            return true;
        }
        // The inner program contributes new content if it
        // declares outputs the parent doesn't, or constants
        // / nodes the parent doesn't carry. Cheapest check:
        // an inner program with no outputs of its own and
        // every input also declared by the parent is a
        // structural no-op. An output named for an input is the
        // input itself, which the compiler re-exports by name.
        let inputs: std::collections::HashSet<&str> =
            self.input_defs.iter().map(|d| d.name.as_str()).collect();
        if self
            .output_list
            .iter()
            .any(|(name, _, _)| !inputs.contains(name.as_str()))
        {
            return false;
        }
        // Inputs: every name declared by `self` must be
        // declared by `parent` (parent supplies the value).
        // Inner program might have empty input_defs entirely
        // — that's the "trivial wrapper" case and trivially
        // a subset.
        let parent_inputs: std::collections::HashSet<&str> =
            parent.input_defs.iter().map(|d| d.name.as_str()).collect();
        for d in &self.input_defs {
            if !parent_inputs.contains(d.name.as_str()) {
                return false;
            }
        }
        true
    }

    /// Aggregate identity over this program **plus** an outer
    /// chain of ancestor programs (innermost first; the
    /// workload-root program is last). The result is a
    /// SHA-256 over each program's `canonical_hash` in
    /// declaration order, prefixed with a versioned tag so
    /// future reshapings can be detected.
    ///
    /// **Use this when callers need "did anything in scope
    /// change?"** — including upstream bindings that feed
    /// in via auto-extern. `canonical_hash` (the per-program
    /// flavour) covers only this program's own AST and
    /// cannot detect a workload-param edit that lands in a
    /// parent kernel's const slots.
    ///
    /// `canonical_hash` stays a pure local operation (no
    /// kernel-chain dependency); Polydat refuses to walk parent
    /// scopes inside a per-program hash. The runtime owns
    /// the parent-chain walk and feeds the resulting program
    /// chain here. Callers are responsible for ensuring every
    /// piece of state that should affect identity lives in
    /// some attached Polydat module — e.g. a host injects workload
    /// `params:` as a synthetic root module
    /// (`build_workload_params_kernel`) whose `const` bindings
    /// land in const slots `canonical_hash` covers.
    pub fn instance_hash(&self, ancestors: &[&PolydatProgram]) -> [u8; 32] {
        let chain: Vec<[u8; 32]> = ancestors.iter().map(|a| a.canonical_hash()).collect();
        instance_hash_of(self.canonical_hash(), &chain)
    }

    /// Names of the non-coordinate inputs (iteration externs and
    /// external-write ports) that transitively feed the given
    /// outputs — the backward dataflow slice a scope needs from
    /// its enclosing scopes to produce exactly those outputs.
    ///
    /// A projection of the construction-time node inventory (see
    /// `Self::compute_node_inventory` — no traversal here):
    /// union the producing nodes' provenance masks, then map set
    /// bits to input names whose kind is not
    /// [`super::InputKind::Coordinate`] (coordinates are runtime
    /// dimensions like `cycle`, not outer-scope matter). Requested
    /// names this program does not declare as outputs are ignored
    /// — the caller keeps them unresolved and continues up its
    /// chain. Sorted, deduplicated.
    ///
    /// A host uses this per-ancestor to derive a phase's
    /// consumed-params closure: which workload params actually
    /// reach a given phase through the scope chain.
    pub fn extern_closure(&self, outputs: &[&str]) -> Vec<String> {
        let mut mask = ProvMask::empty();
        for (name, ni, _) in &self.output_list {
            if outputs.contains(&name.as_str())
                && let Some(prov) = self.input_provenance.get(*ni)
            {
                mask.union_with(prov);
            }
        }
        let names: std::collections::BTreeSet<String> = mask
            .iter_ones()
            .filter_map(|idx| self.input_defs.get(idx))
            .filter(|def| def.kind != super::InputKind::Coordinate)
            .map(|def| def.name.clone())
            .collect();
        names.into_iter().collect()
    }

    /// [`Self::extern_closure`] over this program's OWNED outputs
    /// — inherited passthrough re-exports excluded. Ownership is
    /// what distinguishes consumption from plumbing: the scope
    /// cascade re-exports every inherited name so descendants can
    /// materialize it, and those passthroughs must not read as
    /// "this scope needs the name".
    pub fn owned_extern_closure(&self) -> Vec<String> {
        let owned: Vec<&str> = self
            .output_names()
            .into_iter()
            .filter(|n| !self.is_inherited(n))
            .collect();
        self.extern_closure(&owned)
    }

    /// Resolve a seed of unresolved extern names THROUGH a chain
    /// of enclosing scope programs — innermost first, the same
    /// chain shape [`Self::instance_hash`] takes. Each name an
    /// ancestor outputs is replaced by that output's own extern
    /// slice ([`Self::extern_closure`] — per-output dataflow, so
    /// sibling outputs' externs are never dragged in); a
    /// passthrough re-export removes and re-adds the name, which
    /// is exactly "keep walking up"; a name no ancestor outputs
    /// stays. The returned TERMINAL set is what the outermost
    /// scope (e.g. a host's synthetic params module) must
    /// satisfy — a host's consumed-params derivation intersects
    /// it with the declared param names. Sorted, deduplicated.
    pub fn resolve_externs_through(
        seed: impl IntoIterator<Item = String>,
        ancestors: &[&PolydatProgram],
    ) -> Vec<String> {
        let mut unresolved: std::collections::BTreeSet<String> = seed.into_iter().collect();
        for prog in ancestors {
            if unresolved.is_empty() {
                break;
            }
            let outputs: std::collections::BTreeSet<&str> =
                prog.output_names().into_iter().collect();
            let produced: Vec<String> = unresolved
                .iter()
                .filter(|n| outputs.contains(n.as_str()))
                .cloned()
                .collect();
            if produced.is_empty() {
                continue;
            }
            let produced_refs: Vec<&str> = produced.iter().map(String::as_str).collect();
            let closure = prog.extern_closure(&produced_refs);
            for name in &produced {
                unresolved.remove(name);
            }
            unresolved.extend(closure);
        }
        unresolved.into_iter().collect()
    }

    /// Canonical content-addressable hash of this program
    /// (scope_model.md §8).
    ///
    /// SHA-256 over a deterministic byte sequence describing
    /// every node's kind + constant slots, every wiring edge,
    /// and the named input / output declarations, taken over
    /// the graph the compiler resolved before any engine folded
    /// or fused it, so the same program on any engine hashes
    /// alike ([`Kernel::canonical_hash`](crate::Kernel::canonical_hash)).
    /// Stable across compilations of equivalent input — two
    /// programs produced from identical source + identical
    /// workload-scope state hash to the same value, and a change
    /// that affects what the program actually computes (a renamed
    /// output, a new node, a const-slot value change, a
    /// re-routed wire) shifts the hash.
    ///
    /// A host's checkpointing uses it for per-phase identity,
    /// hashing the compiled program rather than the source body:
    /// the resume planner skips a phase only when the saved
    /// hash matches the freshly-compiled program's hash, so a
    /// `{dataset}` change that ripples into a phase's
    /// compiled form correctly invalidates that phase's
    /// saved status, while phases whose programs are
    /// unaffected stay skip-eligible.
    ///
    /// ## Determinism contract
    ///
    /// - Outputs are emitted in alphabetical order (not the
    ///   compiler's declaration order, which can shuffle
    ///   slightly across compilation passes).
    /// - For each output, the producing node and its
    ///   transitive input chain are walked in deterministic
    ///   order — wire-source list iterated in port-position
    ///   order, recursion uses the producer's stable
    ///   (already-canonical) hash as the wire reference.
    /// - Const slots are iterated in `NodeMeta.ins` order,
    ///   which is the DSL-declared positional order and is
    ///   compiler-invariant.
    /// - `Input(idx)` wires are translated to the input's
    ///   *name* (stable across runs) rather than its index
    ///   (a compile-time positional choice).
    /// - Floating-point constants hash via their bit
    ///   representation, so 0.0 vs -0.0 hash differently and
    ///   NaNs are distinguishable from each other only by
    ///   their bit pattern (rare but consistent).
    pub fn canonical_hash(&self) -> [u8; 32] {
        let graph = self
            .graph_identity
            .unwrap_or_else(|| self.identity_graph().digest());
        program_identity(
            graph,
            self.inherited_outputs.iter(),
            &self.cursor_schemas,
            &self.traversals,
        )
    }

    /// The graph this program's identity is computed over, as it stands.
    fn identity_graph(&self) -> IdentityGraph<'_> {
        IdentityGraph {
            nodes: &self.nodes,
            wiring: &self.wiring,
            input_defs: &self.input_defs,
            outputs: self
                .output_list
                .iter()
                .map(|(n, ni, pi)| (n.as_str(), *ni, *pi))
                .collect(),
            output_modifiers: &self.output_modifiers,
            const_outputs: &self.const_outputs,
        }
    }

    /// Record the digest of the graph the compiler resolved, before any
    /// engine transformed it, as this program's graph identity.
    pub(crate) fn set_graph_identity(&mut self, digest: [u8; 32]) {
        self.graph_identity = Some(digest);
    }

    /// Record how a run-time failure names each output's node
    /// ([`Self::failure_labels`]).
    pub(crate) fn set_failure_labels(&mut self, labels: crate::compile::assembly::FailureLabels) {
        self.failure_labels = labels;
    }

    /// Record the outputs a host lists ([`Self::listed_output_names`]).
    pub(crate) fn set_listed_outputs(&mut self, listed: crate::compile::assembly::ListedOutputs) {
        self.listed_outputs = Some(listed);
    }

    /// The outputs a host lists, in declaration order
    /// ([`Kernel::output_names`](crate::kernel::Kernel::output_names)):
    /// those the program wrote, and none the compiler made for a part of
    /// an expression, a module's body or a node of its own.
    pub fn listed_output_names(&self) -> Vec<&str> {
        match &self.listed_outputs {
            Some(listed) => listed.iter().map(String::as_str).collect(),
            None => self
                .output_names()
                .into_iter()
                .filter(|n| crate::kernel::is_written_name(n))
                .collect(),
        }
    }

    /// Per output, the node that computes it as a run-time failure
    /// names it: what the program wrote for it.
    pub(crate) fn failure_labels(&self) -> &std::collections::HashMap<String, String> {
        &self.failure_labels
    }
}

/// The part of a program's graph its identity covers: nodes, wiring,
/// inputs, outputs with their modifiers, and the `const` names. The
/// compiler builds one over the graph it resolved, before an engine
/// folds or fuses anything, so every engine starts from the same one
/// (scope_model.md §8).
pub(crate) struct IdentityGraph<'a> {
    pub(crate) nodes: &'a [Box<dyn PolydatNode>],
    pub(crate) wiring: &'a [Vec<WireSource>],
    pub(crate) input_defs: &'a [InputDef],
    /// `(name, node, port)` for every output.
    pub(crate) outputs: Vec<(&'a str, usize, usize)>,
    pub(crate) output_modifiers: &'a HashMap<String, crate::dsl::ast::BindingModifier>,
    pub(crate) const_outputs: &'a std::collections::HashSet<String>,
}

/// The instance hash of a program whose canonical hash is `own`, under
/// ancestors whose canonical hashes are `ancestors`, innermost first:
/// SHA-256 over a versioned tag, `own`, and each ancestor's hash in
/// order. [`PolydatProgram::instance_hash`] is this over interpreter
/// programs; a host holding kernels of any engine passes each kernel's
/// [`Kernel::canonical_hash`](crate::Kernel::canonical_hash) and gets
/// the same value (scope_model.md §8).
pub fn instance_hash_of(own: [u8; 32], ancestors: &[[u8; 32]]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"PolydatProgram-instance-v1\n");
    h.update(own);
    for a in ancestors {
        h.update(a);
    }
    h.finalize().into()
}

/// A program's canonical hash from its graph digest
/// ([`IdentityGraph::digest`]), its inherited-output names, its
/// cursors, and its traversals: what [`PolydatProgram::canonical_hash`] and
/// [`Kernel::canonical_hash`](crate::Kernel::canonical_hash) return.
pub(crate) fn program_identity<'a>(
    graph: [u8; 32],
    inherited: impl Iterator<Item = &'a String>,
    cursors: &[crate::iteration::source::SourceSchema],
    traversals: &[crate::dsl::traversal::Traversal],
) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"PolydatProgram-v2\n");
    h.update(graph);
    // Inherited-output set: names that pass through this scope
    // without it owning them, which decides scope-coordinate
    // attribution.
    let mut inherited: Vec<&String> = inherited.collect();
    inherited.sort();
    for name in inherited {
        h.update(b"inh:");
        h.update(name.as_bytes());
        h.update(b"\n");
    }
    // Cursor schemas: a different source bound is a different program.
    for schema in cursors {
        h.update(b"cursor:");
        h.update(schema.name.as_bytes());
        h.update(b":");
        h.update(format!("{:?}", schema.range).as_bytes());
        h.update(b"\n");
    }
    // Traversals, in document order: the comprehension as written and
    // the body program's own canonical hash, so a change inside a `for`
    // body is a different program.
    for t in traversals {
        h.update(b"for:");
        h.update((t.source_text.len() as u64).to_le_bytes().as_ref());
        h.update(t.source_text.as_bytes());
        h.update(b":");
        h.update(t.program.canonical_hash());
        h.update(b"\n");
    }
    h.finalize().into()
}

impl IdentityGraph<'_> {
    /// SHA-256 over the graph in canonical form: the inputs by name,
    /// then each output by name with the Merkle hash of the node
    /// producing it and its modifier flags, then the `const` names.
    pub(crate) fn digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"PolydatGraph-v2\n");

        // Inputs: name + port type + kind + declared default, sorted by
        // name, since declaration order is the compiler's choice. The
        // default is what the program computes from when nothing writes
        // the input, and is where a host fixes a value before compiling
        // (`transform::assign_values`).
        let mut inputs: Vec<&InputDef> = self.input_defs.iter().collect();
        inputs.sort_by(|a, b| a.name.cmp(&b.name));
        for def in &inputs {
            h.update(b"in:");
            h.update(def.name.as_bytes());
            h.update(b":");
            h.update(format!("{:?}", def.port_type).as_bytes());
            h.update(b":");
            h.update(format!("{:?}", def.kind).as_bytes());
            h.update(b":");
            h.update(format!("{:?}", def.default).as_bytes());
            h.update(b"\n");
        }

        // Outputs, alphabetically: each with the memoised Merkle hash
        // of the node and port producing it.
        let mut outputs = self.outputs.clone();
        outputs.sort_by(|a, b| a.0.cmp(b.0));
        let mut node_hashes: HashMap<usize, [u8; 32]> = HashMap::new();
        for (name, ni, pi) in &outputs {
            let (nh, pi_eff) = self.port_identity(*ni, *pi, &mut node_hashes);
            h.update(b"out:");
            h.update(name.as_bytes());
            h.update(b":port:");
            h.update(pi_eff.to_le_bytes().as_ref());
            h.update(b":");
            h.update(nh);
            h.update(b"\n");
            // Modifier flags as individual bytes, so the hash does not
            // depend on the modifier type's layout.
            if let Some(m) = self.output_modifiers.get(*name) {
                h.update(b"  mod:");
                h.update(if m.is_const() { b"F" } else { b"-" });
                h.update(if m.is_shared() { b"S" } else { b"-" });
                h.update(if m.is_volatile() { b"V" } else { b"-" });
                h.update(b"\n");
            }
        }

        // The names declared `const`: moving a binding in or out of
        // `const` changes when it is evaluated.
        let mut init_outs: Vec<&String> = self.const_outputs.iter().collect();
        init_outs.sort();
        for name in init_outs {
            h.update(b"init:");
            h.update(name.as_bytes());
            h.update(b"\n");
        }

        h.finalize().into()
    }

    /// The name each compile-constant node has in a
    /// [`FoldRecord`](super::FoldRecord): its canonical hash, and its
    /// ordinal among the nodes `constant` marks that have that hash, in
    /// node order. `None` for a node `constant` does not mark.
    ///
    /// The hash of a compile-constant node covers its own function and
    /// constants and those of the compile-constant nodes it reads, and
    /// nothing else, so it is the same in the graph the compiler
    /// resolved and in the graph an engine made of it. Two nodes with
    /// one hash are told apart by their order, which the compiler fixes.
    pub(crate) fn fold_keys(&self, constant: &[bool]) -> Vec<Option<super::FoldKey>> {
        let mut memo: HashMap<usize, [u8; 32]> = HashMap::new();
        let mut seen: HashMap<[u8; 32], u32> = HashMap::new();
        (0..self.nodes.len())
            .map(|ni| {
                constant.get(ni).copied().unwrap_or(false).then(|| {
                    let hash = self.node_canonical_hash(ni, &mut memo);
                    let ordinal = seen.entry(hash).or_insert(0);
                    let key = (hash, *ordinal);
                    *ordinal += 1;
                    key
                })
            })
            .collect()
    }

    /// Recursive helper: hash a single node's canonical form,
    /// memoising on node index. The hash incorporates the
    /// node's kind (`meta.name`), every const slot's value,
    /// and every wire input — wires to other nodes resolve to
    /// those nodes' canonical hashes, so the result is a
    /// Merkle-tree summary of the producer's full transitive
    /// dependency cone.
    fn node_canonical_hash(&self, ni: usize, memo: &mut HashMap<usize, [u8; 32]>) -> [u8; 32] {
        if let Some(h) = memo.get(&ni) {
            return *h;
        }
        // Insert a sentinel to handle the (theoretical)
        // cycle case — Polydat DAGs aren't supposed to cycle, but
        // guarding against an infinite recursion if a future
        // node graph violates that is cheap insurance.
        memo.insert(ni, [0u8; 32]);

        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        let meta = self.nodes[ni].meta();
        h.update(b"node:");
        h.update(meta.name.as_bytes());
        h.update(b"\n");

        // Output ports: name + type, in declaration order.
        for port in &meta.outs {
            h.update(b"  outp:");
            h.update(port.name.as_bytes());
            h.update(b":");
            h.update(format!("{:?}", port.typ).as_bytes());
            h.update(b"\n");
        }

        // Input slots in declaration order. For Wire slots,
        // pull the wire-source for that port and resolve it.
        // Const slots inline their value's bytes.
        let wires = &self.wiring[ni];
        let mut wire_idx = 0;
        for slot in &meta.ins {
            match slot {
                crate::ast::Slot::Wire(port) => {
                    h.update(b"  wirep:");
                    h.update(port.name.as_bytes());
                    h.update(b":");
                    h.update(format!("{:?}", port.typ).as_bytes());
                    h.update(b":");
                    if let Some(src) = wires.get(wire_idx) {
                        canonical_wire_source(src, self, memo, &mut h);
                    } else {
                        h.update(b"unwired");
                    }
                    h.update(b"\n");
                    wire_idx += 1;
                }
                crate::ast::Slot::Const { name, value } => {
                    h.update(b"  const:");
                    h.update(name.as_bytes());
                    h.update(b":");
                    canonical_const_value(value, &mut h);
                    h.update(b"\n");
                }
            }
        }

        let result: [u8; 32] = h.finalize().into();
        memo.insert(ni, result);
        result
    }

    /// Resolve the canonical identity behind `(ni, pi)`. For
    /// ordinary nodes this is the node's own hash and port; for
    /// fusion nodes (interpreter cones, engines.md §2) it is the ORIGINAL member's
    /// hash and port, computed by walking the stored subgraph —
    /// so program identity is extraction-invariant.
    fn port_identity(
        &self,
        ni: usize,
        pi: usize,
        memo: &mut HashMap<usize, [u8; 32]>,
    ) -> ([u8; 32], usize) {
        if let Some(sub) = self.nodes[ni].fusion_subgraph() {
            let (m, p) = sub.out_ports[pi];
            (self.fusion_member_hash(ni, &sub, m, memo), p)
        } else {
            (self.node_canonical_hash(ni, memo), pi)
        }
    }

    /// Hash one member of a fusion node's subgraph exactly as
    /// `node_canonical_hash` would have hashed it before
    /// extraction. Local `Input(i)` boundary references resolve
    /// through the fusion node's OUTER wiring, so upstream
    /// producers — including const-folded literals — hash in
    /// their post-fold form, byte-identical to the unextracted
    /// program's walk. Members form a small acyclic subgraph;
    /// recursion is bounded and unmemoised.
    fn fusion_member_hash(
        &self,
        fusion_ni: usize,
        sub: &crate::ast::FusionSubgraph<'_>,
        m: usize,
        memo: &mut HashMap<usize, [u8; 32]>,
    ) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        let meta = sub.members[m].meta();
        h.update(b"node:");
        h.update(meta.name.as_bytes());
        h.update(b"\n");
        for port in &meta.outs {
            h.update(b"  outp:");
            h.update(port.name.as_bytes());
            h.update(b":");
            h.update(format!("{:?}", port.typ).as_bytes());
            h.update(b"\n");
        }
        let wires = &sub.wiring[m];
        let mut wire_idx = 0;
        for slot in &meta.ins {
            match slot {
                crate::ast::Slot::Wire(port) => {
                    h.update(b"  wirep:");
                    h.update(port.name.as_bytes());
                    h.update(b":");
                    h.update(format!("{:?}", port.typ).as_bytes());
                    h.update(b":");
                    match wires.get(wire_idx) {
                        Some(super::WireSource::NodeOutput(j, p)) => {
                            h.update(b"node:");
                            let nh = self.fusion_member_hash(fusion_ni, sub, *j, memo);
                            h.update(nh);
                            h.update(b":port:");
                            h.update(p.to_le_bytes().as_ref());
                        }
                        Some(super::WireSource::Input(i)) => match self.wiring[fusion_ni].get(*i) {
                            Some(super::WireSource::NodeOutput(oj, op)) => {
                                h.update(b"node:");
                                let (nh, p_eff) = self.port_identity(*oj, *op, memo);
                                h.update(nh);
                                h.update(b":port:");
                                h.update(p_eff.to_le_bytes().as_ref());
                            }
                            Some(outer_input @ super::WireSource::Input(_)) => {
                                canonical_wire_source(outer_input, self, memo, &mut h);
                            }
                            None => h.update(b"unwired"),
                        },
                        None => h.update(b"unwired"),
                    }
                    h.update(b"\n");
                    wire_idx += 1;
                }
                crate::ast::Slot::Const { name, value } => {
                    h.update(b"  const:");
                    h.update(name.as_bytes());
                    h.update(b":");
                    canonical_const_value(value, &mut h);
                    h.update(b"\n");
                }
            }
        }
        h.finalize().into()
    }
}

impl PolydatProgram {
    /// Number of nodes in the program.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Total wire count (sum of all node input edges).
    pub fn wire_count(&self) -> usize {
        self.wiring.iter().map(|w| w.len()).sum()
    }

    /// Average in-degree (wires per node).
    pub fn avg_degree(&self) -> f64 {
        let n = self.nodes.len();
        if n == 0 {
            return 0.0;
        }
        self.wire_count() as f64 / n as f64
    }

    /// Access a node by index (trait object). Read-only
    /// introspection surface for reporting — evaluation stays
    /// behind the kernel APIs.
    pub fn node_ref(&self, idx: usize) -> &dyn crate::ast::PolydatNode {
        self.nodes[idx].as_ref()
    }

    /// Access a node's metadata by index.
    pub fn node_meta(&self, idx: usize) -> &crate::ast::NodeMeta {
        self.nodes[idx].meta()
    }

    /// Access the wiring for a node by index.
    /// Returns the list of `WireSource`s feeding this node's inputs.
    pub fn node_wiring(&self, idx: usize) -> &[super::WireSource] {
        &self.wiring[idx]
    }

    /// The types of the wires feeding node `idx`: a coordinate or
    /// extern takes the type of its input slot, which for a converted
    /// input is the `Dyn` its converter reads and not the type the
    /// input reports; a wire from another node takes its producing
    /// port's; and a wire that reaches its port through a free widening
    /// takes the port's, the type the node reads it as
    /// (type_system.md §6.1). What a builder passes a node's kit, and
    /// what deciding the node's tier needs.
    pub fn node_wire_types(&self, idx: usize) -> Vec<crate::ast::PortType> {
        crate::compile::assembly::read_types_of(
            self.nodes[idx].as_ref(),
            self.wiring[idx].iter().map(|src| match src {
                super::WireSource::Input(i) => self
                    .input_slot_type_by_idx(*i)
                    .unwrap_or(crate::ast::PortType::U64),
                super::WireSource::NodeOutput(j, p) => self.nodes[*j].meta().outs[*p].typ,
            }),
        )
    }

    /// Probe the compile level of a node by index.
    pub fn node_compile_level(&self, idx: usize) -> crate::ast::CompileLevel {
        crate::ast::compile_level_of(self.nodes[idx].as_ref(), &self.node_wire_types(idx))
    }

    /// What the interpreter runs of this program: its native cones as
    /// native segments and every other node interpreted
    /// ([`Kernel::plan`](crate::Kernel::plan)).
    pub fn engine_plan(&self) -> crate::EnginePlan {
        let mut plan = crate::EnginePlan::default();
        for i in 0..self.node_count() {
            // A native segment is the one kind of node that stands in
            // for a subgraph, which it says by answering
            // `fusion_subgraph`. Its `jit_cone[…]` name is a
            // diagnostic label, and reading the plan off a label would
            // make the count a fact about how the label is spelled.
            if self.node_ref(i).fusion_subgraph().is_some() {
                plan.native_segments += 1;
            } else {
                plan.interpreted_nodes += 1;
            }
        }
        plan
    }

    /// How the interpreter places this program
    /// ([`Kernel::regions`](crate::Kernel::regions)): each native cone
    /// is a native segment holding the nodes it fused, and every other
    /// node is interpreted, with the reason the cone extractor left it
    /// out. The regions are the program's nodes, in order.
    pub fn engine_regions(&self) -> crate::EngineRegions {
        use crate::{NotNative, Region, RegionKind, RegionNode};
        // The names of each node's outputs, by port.
        let mut named: Vec<Vec<(usize, String)>> = vec![Vec::new(); self.node_count()];
        let mut outputs = std::collections::HashMap::new();
        for name in self.output_names() {
            if let Some((node, port)) = self.resolve_output(name) {
                named[node].push((port, name.to_string()));
                outputs.insert(name.to_string(), node);
            }
        }
        let sorted = |mut names: Vec<String>| {
            names.sort();
            names
        };
        let regions = (0..self.node_count())
            .map(|i| {
                let node = self.node_ref(i);
                let Some(cone) = node.fusion_subgraph() else {
                    // A program no extractor ran over, or one built
                    // without native code, has no reason recorded.
                    let reason = self
                        .not_native
                        .get(i)
                        .cloned()
                        .flatten()
                        .unwrap_or(NotNative::EngineBuildsNoNativeCode);
                    return Region::new(
                        RegionKind::InterpretedNode,
                        vec![RegionNode::new(
                            self.node_meta(i).name.clone(),
                            sorted(named[i].iter().map(|(_, n)| n.clone()).collect()),
                            Some(reason),
                        )],
                    );
                };
                // A cone's port is the output of one of its members.
                let members = cone
                    .members
                    .iter()
                    .enumerate()
                    .map(|(member, fused)| {
                        let names = named[i]
                            .iter()
                            .filter(|(port, _)| {
                                cone.out_ports.get(*port).is_some_and(|(m, _)| *m == member)
                            })
                            .map(|(_, name)| name.clone())
                            .collect();
                        RegionNode::new(fused.meta().name.clone(), sorted(names), None)
                    })
                    .collect();
                Region::new(RegionKind::NativeSegment, members)
            })
            .collect();
        crate::EngineRegions::new(regions, outputs)
    }

    /// Probe the compile level of the last node.
    pub fn last_node_compile_level(&self) -> crate::ast::CompileLevel {
        if self.nodes.is_empty() {
            return crate::ast::CompileLevel::Phase1;
        }
        self.node_compile_level(self.nodes.len() - 1)
    }

    /// True when no node declares `Purity::Nondeterministic`: the
    /// program's outputs are a pure function of its inputs, so two
    /// kernels compiled from the same source produce bit-identical
    /// pulls. The engine differential tests key on this to
    /// decide whether a force-compiled twin can be compared
    /// value-for-value against the interpreter form (engines.md §7).
    pub fn is_deterministic(&self) -> bool {
        !self
            .nodes
            .iter()
            .any(|n| matches!(n.purity(), crate::ast::Purity::Nondeterministic { .. }))
    }

    /// Fold every init-lifecycle constant now, as the compiler does at the
    /// end of a build, and return how many were folded.
    pub fn fold_init_constants(
        &mut self,
    ) -> Result<usize, crate::compile::assembly::AssemblyError> {
        self.fold_init_constants_impl(None, false, None, true)
    }

    /// Fold init-time constants, emitting diagnostic events to the log.
    /// Returns `Err` when a compile-constant step cannot be computed, or
    /// for a strict-mode violation.
    pub fn fold_init_constants_with_log(
        &mut self,
        log: Option<&mut crate::dsl::events::CompileEventLog>,
    ) -> Result<usize, crate::compile::assembly::AssemblyError> {
        self.fold_init_constants_impl(log, false, None, true)
    }

    /// Every config wire fed by a cycle-time source, as `(node, port)`
    /// by the node's own name. A node fused into a native cone is
    /// checked through the cone's members: a member fed by another
    /// member reads a cycle-time value (every member is dynamic), and a
    /// member fed by a boundary input reads what the cone's own wire
    /// carries.
    pub(crate) fn config_wires_fed_by_cycle(
        nodes: &[Box<dyn PolydatNode>],
        wiring: &[Vec<WireSource>],
        is_init: &[bool],
    ) -> Vec<(String, String)> {
        let outer_is_cycle = |src: &WireSource| match src {
            WireSource::Input(_) => true,
            WireSource::NodeOutput(src_idx, _) => !is_init[*src_idx],
        };
        let mut found = Vec::new();
        for (node, wires) in nodes.iter().zip(wiring.iter()) {
            if let Some(sub) = node.fusion_subgraph() {
                for (m, member) in sub.members.iter().enumerate() {
                    let ports = member.meta().wire_inputs();
                    for (k, src) in sub.wiring[m].iter().enumerate() {
                        let Some(port) = ports.get(k) else { break };
                        if port.wire_cost != crate::ast::WireCost::Config {
                            continue;
                        }
                        let cycle = match src {
                            WireSource::Input(bi) => wires.get(*bi).is_none_or(outer_is_cycle),
                            WireSource::NodeOutput(..) => true,
                        };
                        if cycle {
                            found.push((member.meta().name.clone(), port.name.clone()));
                        }
                    }
                }
                continue;
            }
            let wire_inputs = node.meta().wire_inputs();
            for (port_idx, wire_source) in wires.iter().enumerate() {
                let Some(port) = wire_inputs.get(port_idx) else {
                    break;
                };
                if port.wire_cost != crate::ast::WireCost::Config {
                    continue;
                }
                if outer_is_cycle(wire_source) {
                    found.push((node.meta().name.clone(), port.name.clone()));
                }
            }
        }
        found
    }

    /// What the build audit finds in a resolved graph, the same on every
    /// engine: a config wire fed from a cycle-time source, a
    /// nondeterministic node no `volatile` or `const` output
    /// acknowledges, and a binding nothing reads, in that order.
    /// `is_init` marks the compile-constant nodes, from
    /// [`Self::classify_lifecycle`]. Strict mode refuses the first
    /// ([`Self::strict_violation`]); otherwise each is a warning
    /// ([`Self::audit`]).
    fn audit_findings(
        nodes: &[Box<dyn PolydatNode>],
        wiring: &[Vec<WireSource>],
        is_init: &[bool],
        output_map: &HashMap<String, (usize, usize)>,
        output_modifiers: &HashMap<String, crate::dsl::ast::BindingModifier>,
    ) -> Vec<AuditFinding> {
        let n = nodes.len();
        let mut found: Vec<AuditFinding> = Self::config_wires_fed_by_cycle(nodes, wiring, is_init)
            .into_iter()
            .map(|(node, port)| AuditFinding::ConfigWire { node, port })
            .collect();
        // A nondeterministic read is acknowledged by what consumes it,
        // through any chain of nodes: a `volatile` output (read again on
        // every read) or a `const` output (read once, at
        // initialization).
        let mut feeds_volatile = vec![false; n];
        for (out_name, (node_idx, _)) in output_map.iter() {
            if output_modifiers
                .get(out_name)
                .map(|m| m.is_volatile() || m.is_const())
                .unwrap_or(false)
            {
                feeds_volatile[*node_idx] = true;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for i in 0..n {
                if !feeds_volatile[i] {
                    continue;
                }
                for source in &wiring[i] {
                    if let WireSource::NodeOutput(upstream, _) = source
                        && !feeds_volatile[*upstream]
                    {
                        feeds_volatile[*upstream] = true;
                        changed = true;
                    }
                }
            }
        }
        for (i, node) in nodes.iter().enumerate() {
            let name = &node.meta().name;
            if wiring[i].is_empty() && !is_init[i] && !name.starts_with("__") && !feeds_volatile[i]
            {
                found.push(AuditFinding::Nondeterministic { node: name.clone() });
            }
        }
        let output_nodes: std::collections::HashSet<usize> =
            output_map.values().map(|(idx, _)| *idx).collect();
        for (i, node) in nodes.iter().enumerate() {
            let name = &node.meta().name;
            if name.starts_with("__") || output_nodes.contains(&i) {
                continue;
            }
            let consumed = wiring.iter().any(|w| {
                w.iter()
                    .any(|s| matches!(s, WireSource::NodeOutput(src, _) if *src == i))
            });
            if !consumed {
                found.push(AuditFinding::Unreferenced { node: name.clone() });
            }
        }
        found
    }

    /// What strict mode refuses in a resolved graph, on every engine: the
    /// first finding of [`Self::audit_findings`], as the error message.
    pub(crate) fn strict_violation(
        nodes: &[Box<dyn PolydatNode>],
        wiring: &[Vec<WireSource>],
        is_init: &[bool],
        output_map: &HashMap<String, (usize, usize)>,
        output_modifiers: &HashMap<String, crate::dsl::ast::BindingModifier>,
    ) -> Option<String> {
        Self::audit_findings(nodes, wiring, is_init, output_map, output_modifiers)
            .into_iter()
            .next()
            .map(|finding| match finding {
                AuditFinding::ConfigWire { node, port } => format!(
                    "strict mode: config wire '{port}' on node '{node}' is connected \
                     to a cycle-time source."
                ),
                AuditFinding::Nondeterministic { node } => format!(
                    "strict mode: non-deterministic node '{node}' used without explicit \
                     acknowledgment. Use a deterministic alternative."
                ),
                AuditFinding::Unreferenced { node } => format!(
                    "strict mode: binding '{node}' is never referenced. Remove it or mark as \
                     output."
                ),
            })
    }

    /// The build audit, run once per build by the front end every engine
    /// shares (`PolydatAssembler`), on the resolved graph before any
    /// engine plans it: in strict mode the first finding of
    /// [`Self::audit_findings`] fails the build; otherwise each finding
    /// is a warning on the audit channel and in the compile event log.
    /// So every engine warns, and refuses, alike (engines.md §3.5).
    pub(crate) fn audit(
        nodes: &[Box<dyn PolydatNode>],
        wiring: &[Vec<WireSource>],
        is_init: &[bool],
        output_map: &HashMap<String, (usize, usize)>,
        output_modifiers: &HashMap<String, crate::dsl::ast::BindingModifier>,
        strict: bool,
        mut log: Option<&mut crate::dsl::events::CompileEventLog>,
    ) -> Result<(), crate::compile::assembly::AssemblyError> {
        if strict {
            return match Self::strict_violation(
                nodes,
                wiring,
                is_init,
                output_map,
                output_modifiers,
            ) {
                Some(violation) => Err(crate::compile::assembly::AssemblyError::Other(violation)),
                None => Ok(()),
            };
        }
        use crate::dsl::events::CompileEvent;
        for finding in Self::audit_findings(nodes, wiring, is_init, output_map, output_modifiers) {
            let event = match finding {
                AuditFinding::ConfigWire { node, port } => {
                    crate::library::support::audit::warn(&format!(
                        "config wire '{port}' on node '{node}' is connected to a \
                         cycle-time source."
                    ));
                    CompileEvent::ConfigWireCycleWarning { node, port }
                }
                AuditFinding::Nondeterministic { node } => {
                    let message = format!(
                        "non-deterministic node '{node}' used without explicit acknowledgment"
                    );
                    crate::library::support::audit::warn(&message);
                    CompileEvent::Warning { message }
                }
                AuditFinding::Unreferenced { node } => {
                    // A name the compiler made is not the author's
                    // binding, and is not reported.
                    if node.contains("__") {
                        continue;
                    }
                    let message = format!("binding '{node}' is never referenced");
                    crate::library::support::audit::warn(&message);
                    CompileEvent::Warning { message }
                }
            };
            if let Some(log) = log.as_deref_mut() {
                log.push(event);
            }
        }
        Ok(())
    }

    /// Fold init-time constants with strict mode.
    pub fn fold_init_constants_strict(
        &mut self,
        log: Option<&mut crate::dsl::events::CompileEventLog>,
        strict: bool,
    ) -> Result<usize, crate::compile::assembly::AssemblyError> {
        self.fold_init_constants_impl(log, strict, None, true)
    }

    /// Fold init-time constants as one program of a source that keeps a
    /// [`FoldRecord`](super::FoldRecord). A compile-constant step the
    /// record holds a value for takes that value and is not evaluated;
    /// every other one is evaluated and its value recorded, so the
    /// source is folded once whichever engine's program is built first
    /// (engines.md §3.1). The build audit is not run: the assembler ran
    /// it on the resolved graph, as it does for every engine
    /// ([`Self::audit`]).
    pub(crate) fn fold_init_constants_recorded(
        &mut self,
        log: Option<&mut crate::dsl::events::CompileEventLog>,
        folds: Option<&super::FoldRecord>,
    ) -> Result<usize, crate::compile::assembly::AssemblyError> {
        self.fold_init_constants_impl(log, false, folds, false)
    }

    // The `0..n` node-index loops below each fan one index out
    // across several parallel structures (`self.nodes`, `self.wiring`,
    // `is_init`, `state.core.buffers`) and feed it to
    // `eval_node_public(self, i)` — iterating any single array
    // misrepresents the logic and conflicts with the `&mut self`
    // borrows, so the index form stays.
    #[allow(clippy::needless_range_loop)]
    fn fold_init_constants_impl(
        &mut self,
        mut log: Option<&mut crate::dsl::events::CompileEventLog>,
        strict: bool,
        folds: Option<&super::FoldRecord>,
        audit: bool,
    ) -> Result<usize, crate::compile::assembly::AssemblyError> {
        use crate::ast::Value;
        use crate::library::fixed::ConstF64;
        use crate::library::identity::{ConstExt, ConstHandle, ConstStr, ConstU64};

        let n = self.nodes.len();
        if n == 0 {
            return Ok(0);
        }

        // Phase 1: Classify each node by its evaluation lifecycle
        // (graph_compiler.md §3.1): every
        // node is CompileConst, ScopeInit, or Dynamic; the three are
        // ordered (Dynamic dominates ScopeInit dominates
        // CompileConst) and `max()`-propagate downstream.
        //
        // CompileConst: foldable now (no extern / cycle dependencies).
        // ScopeInit:    not foldable now, but will be at scope
        //               activation (depends on iteration externs).
        // Dynamic:      depends on cycle inputs, external-write ports, or
        //               non-deterministic sources.
        let lifecycle = Self::classify_lifecycle(
            &self.nodes,
            &self.wiring,
            &self.input_defs,
            &self.output_map,
            &self.output_modifiers,
        )
        .lifecycle;

        // is_init is the compile-const subset. Subsequent fold
        // phases below only operate on CompileConst nodes; ScopeInit
        // nodes are deferred to the scope-activation pass.
        let is_init: Vec<bool> = lifecycle
            .iter()
            .map(|lc| *lc == EvalLifecycle::CompileConst)
            .collect();

        // The build audit, where this fold is the build: a kernel the
        // assembler builds was audited by the front end every engine
        // shares, before the graph was planned, and is not audited
        // again here.
        if audit {
            Self::audit(
                &self.nodes,
                &self.wiring,
                &is_init,
                &self.output_map,
                &self.output_modifiers,
                strict,
                log.as_deref_mut(),
            )?;
        }

        let init_count = is_init.iter().filter(|&&b| b).count();
        if init_count == 0 {
            return Ok(0);
        }

        // Phase 2: Evaluate init-time nodes, on a state seeded without
        // opening a cycle. A program is compiled inside a root's cycle
        // — a traversal body, a projection body — and folding its
        // constants must not disturb what the root is part-way
        // through.
        let mut state = self.create_state();
        let dummy_inputs = vec![0u64; self.coord_slots];
        state.seed_inputs(&dummy_inputs);

        // The source's fold record, where it keeps one: a step the
        // record holds was folded by an earlier program of the same
        // source, so it takes the recorded value and is not evaluated.
        // The names are taken before any node is replaced, from the
        // graph as every engine's build sees it.
        let folds = folds.filter(|f| f.keeps());
        let fold_keys = folds.map(|_| self.identity_graph().fold_keys(&is_init));
        let fold_key = |i: usize| fold_keys.as_ref().and_then(|keys| keys[i]);

        // Every compile-constant node is evaluated here, once, whatever
        // its value's type and however many outputs it has, and its
        // values are kept with the program (`constants`): every state of
        // the program starts with it current and holding them, so no
        // kernel runs it again, a side channel included (engines.md
        // §3.1). Phase 3 below also replaces a single-output node whose
        // value a literal node can hold with that literal.
        let mut constants: Vec<(usize, Box<[Value]>)> = Vec::new();
        for i in 0..n {
            if is_init[i] {
                let ports = self.nodes[i].meta().outs.len();
                if let (Some(record), Some(key)) = (folds, fold_key(i))
                    && let Some(recorded) = record.get(&key)
                    && recorded.len() == ports
                {
                    state.core.buffers[i].clone_from_slice(&recorded);
                    state.core.node_clean[i] = true;
                    constants.push((i, recorded.to_vec().into()));
                    continue;
                }
                // A compile-constant step is one no input reaches, so
                // what it does here it will do on every pull: there is
                // nothing a later evaluation could supply that would
                // make it succeed. Skipping the fold would only move
                // the same failure to the first pull and leave this
                // engine disagreeing with the three compiled ones,
                // which fail at build. What is knowable at build is
                // known at build, and fails at build.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    state.eval_node_public(self, i);
                }));
                if let Err(payload) = result {
                    // The eval path already enriched the payload with
                    // the node, the outputs it feeds and the inputs it
                    // was called with, the way any evaluation failure
                    // is enriched. Taking its text keeps one copy of
                    // that attribution rather than wrapping a second.
                    return Err(crate::compile::assembly::AssemblyError::ConstantFold(
                        crate::kernel::engines::panic_payload_text(payload.as_ref()),
                    ));
                }
                // A value its output port does not declare fails the
                // fold, as on the compiled engines (`compile::fold`), so
                // a node that answers a value of another type is refused
                // at build on every engine alike.
                let meta = self.nodes[i].meta();
                for (port, value) in state.core.buffers[i].iter().enumerate() {
                    let Some(out) = meta.outs.get(port) else {
                        continue;
                    };
                    if !crate::compile::fold::fits(out.typ, value) {
                        return Err(crate::compile::assembly::AssemblyError::ConstantFold(
                            format!(
                                "node '{}' answered a {} on its output '{}', which declares {}",
                                meta.name,
                                value.type_name(),
                                out.name,
                                out.typ
                            ),
                        ));
                    }
                }
                // Recorded whatever the values are, `None` included: a
                // later build of the source, on any engine, seeds them
                // and runs nothing (`compile::fold`).
                if let (Some(record), Some(key)) = (folds, fold_key(i)) {
                    record.put(key, std::sync::Arc::from(&state.core.buffers[i][..]));
                }
                constants.push((i, state.core.buffers[i][..].into()));
            }
        }
        self.constant_nodes = constants.iter().map(|(i, _)| *i).collect();
        self.constants = constants.into();

        // Phase 3: Replace init-time nodes with constants.
        let mut folded = 0;
        for i in 0..n {
            if !is_init[i] || self.nodes[i].meta().outs.len() != 1 {
                continue;
            }

            let value = state.core.buffers[i][0].clone();
            if matches!(value, Value::None) {
                continue;
            }

            let const_node: Box<dyn crate::ast::PolydatNode> = match &value {
                Value::U64(v) => Box::new(ConstU64::new(*v)),
                Value::F64(v) => Box::new(ConstF64::new(*v)),
                // A Bool stays a Bool: the wire is Bool-typed, and a
                // `const_u64` here would make the interpreter read a
                // U64 where every compiled engine reads the Bool.
                Value::Bool(v) => Box::new(crate::library::fixed::ConstBool::new(*v)),
                Value::Str(s) => Box::new(ConstStr::new(s.to_string())),
                // Handles (e.g. `init prebuffered = dataset_prebuffer(...)`)
                // get a dedicated `ConstHandle` replacement so the original
                // side-effect-bearing node is removed from the program.
                // Without this, every fresh fiber's `PolydatState` would
                // walk the dirty original on first pull and re-fire its
                // eval — a per-fiber stampede that exhausts process
                // thread limits when the eval spawns HTTP workers.
                Value::Handle(arc) => {
                    let original_name = self.nodes[i].meta().name.clone();
                    // Per-node compile-time mechanic; one
                    // line per `const` binding pollutes
                    // session output with no actionable
                    // signal for the operator. Demote to
                    // Debug — visible under `--log-level
                    // debug` for compiler-pipeline
                    // inspection, silent on the default
                    // INFO console.
                    crate::library::support::audit::debug(&format!(
                        "fold: replacing init node '{original_name}' with ConstHandle \
                         (Arc<dyn Any>) — eval will not re-fire post-fold"
                    ));
                    Box::new(ConstHandle::new(arc.clone()))
                }
                // Ext-typed init values (cursor_partitions.md §2: Partition,
                // PartitionSpec, PartitionList, …) replace the
                // original node with a ConstExt leaf — same
                // shape as the Handle path so post-fold kernels
                // can read the value via `get_constant` and
                // descendant scopes see it as a stable Ext wire.
                Value::Ext(b) => {
                    let original_name = self.nodes[i].meta().name.clone();
                    crate::library::support::audit::debug(&format!(
                        "fold: replacing init node '{original_name}' with ConstExt \
                         ({}) — eval will not re-fire post-fold",
                        b.type_name(),
                    ));
                    Box::new(ConstExt::new(b.clone()))
                }
                // A dataset value fixed at build, such as the forms of
                // a facet, is surveyed once here and not by each fiber.
                #[cfg(feature = "vectordata")]
                Value::Dataset(d) => {
                    Box::new(crate::library::identity::ConstDataset::new(d.clone()))
                }
                // No dataset value exists without the feature.
                #[cfg(not(feature = "vectordata"))]
                Value::Dataset(d) => match *d {},
                _ => continue,
            };

            let node_name = self.nodes[i].meta().name.clone();
            if let Some(ref mut log) = log {
                log.push(crate::dsl::events::CompileEvent::ConstantFolded {
                    node: node_name,
                    value: value.to_display_string(),
                });
            }
            self.nodes[i] = const_node;
            self.wiring[i] = Vec::new();
            self.gathered[i] = Vec::new();
            folded += 1;
        }

        Ok(folded)
    }
}

/// Hash one [`super::WireSource`] in canonical form. Inputs
/// resolve to their *name* (stable identifier) rather than
/// their positional index. Node-output references recurse via
/// [`IdentityGraph::node_canonical_hash`].
fn canonical_wire_source(
    src: &super::WireSource,
    program: &IdentityGraph<'_>,
    memo: &mut HashMap<usize, [u8; 32]>,
    h: &mut sha2::Sha256,
) {
    use sha2::Digest;
    match src {
        super::WireSource::Input(idx) => {
            h.update(b"input:");
            if let Some(def) = program.input_defs.get(*idx) {
                h.update(def.name.as_bytes());
            } else {
                h.update(b"<oob>");
            }
        }
        super::WireSource::NodeOutput(ni, pi) => {
            h.update(b"node:");
            let (nh, pi_eff) = program.port_identity(*ni, *pi, memo);
            h.update(nh);
            h.update(b":port:");
            h.update(pi_eff.to_le_bytes().as_ref());
        }
    }
}

/// Hash one [`crate::ast::ConstValue`] in canonical form.
/// Floats hash via their bit pattern so 0.0 vs -0.0 (and
/// distinct NaN payloads) are distinguishable. Strings and
/// vectors include explicit length tags so concatenation is
/// unambiguous.
fn canonical_const_value(v: &crate::ast::ConstValue, h: &mut sha2::Sha256) {
    use crate::ast::ConstValue;
    use sha2::Digest;
    match v {
        ConstValue::U64(x) => {
            h.update(b"u64:");
            h.update(x.to_le_bytes().as_ref());
        }
        ConstValue::F64(x) => {
            h.update(b"f64:");
            h.update(x.to_bits().to_le_bytes().as_ref());
        }
        ConstValue::Str(s) => {
            h.update(b"str:");
            h.update((s.len() as u64).to_le_bytes().as_ref());
            h.update(s.as_bytes());
        }
        ConstValue::VecU64(xs) => {
            h.update(b"vu64:");
            h.update((xs.len() as u64).to_le_bytes().as_ref());
            for x in xs {
                h.update(x.to_le_bytes().as_ref());
            }
        }
        ConstValue::VecF64(xs) => {
            h.update(b"vf64:");
            h.update((xs.len() as u64).to_le_bytes().as_ref());
            for x in xs {
                h.update(x.to_bits().to_le_bytes().as_ref());
            }
        }
    }
}

#[cfg(test)]
mod canonical_hash_tests {
    use crate::dsl::{CompileOptions, compile_interpreter};

    #[test]
    fn identical_source_produces_identical_hash() {
        let src = "const dataset := \"sift1m\"\nconst count := 100\n";
        let k1 = compile_interpreter(src, &CompileOptions::default()).expect("compile1");
        let k2 = compile_interpreter(src, &CompileOptions::default()).expect("compile2");
        assert_eq!(k1.program().canonical_hash(), k2.program().canonical_hash());
    }

    #[test]
    fn different_const_value_changes_hash() {
        let a =
            compile_interpreter("const x := 100\n", &CompileOptions::default()).expect("compile a");
        let b =
            compile_interpreter("const x := 101\n", &CompileOptions::default()).expect("compile b");
        assert_ne!(
            a.program().canonical_hash(),
            b.program().canonical_hash(),
            "differing const value must change canonical hash"
        );
    }

    #[test]
    fn different_string_value_changes_hash() {
        let a = compile_interpreter("const s := \"sift1m\"\n", &CompileOptions::default())
            .expect("compile a");
        let b = compile_interpreter("const s := \"sift10m\"\n", &CompileOptions::default())
            .expect("compile b");
        assert_ne!(
            a.program().canonical_hash(),
            b.program().canonical_hash(),
            "differing string value must change canonical hash"
        );
    }

    #[test]
    fn renamed_output_changes_hash() {
        // Same RHS, different output name → different program
        // identity. The output map contributes to canonical
        // identity.
        let a = compile_interpreter("const foo := 42\n", &CompileOptions::default())
            .expect("compile a");
        let b = compile_interpreter("const bar := 42\n", &CompileOptions::default())
            .expect("compile b");
        assert_ne!(
            a.program().canonical_hash(),
            b.program().canonical_hash(),
            "renamed output must change canonical hash"
        );
    }

    #[test]
    fn comment_only_change_does_not_change_hash() {
        let a =
            compile_interpreter("const x := 42\n", &CompileOptions::default()).expect("compile a");
        let b = compile_interpreter(
            "# explanatory comment\nconst x := 42\n# trailing comment\n",
            &CompileOptions::default(),
        )
        .expect("compile b");
        assert_eq!(
            a.program().canonical_hash(),
            b.program().canonical_hash(),
            "comment-only edits should not affect canonical hash — \
             the AST is what's hashed, not the source bytes"
        );
    }

    #[test]
    fn whitespace_change_does_not_change_hash() {
        let a =
            compile_interpreter("const x := 42\n", &CompileOptions::default()).expect("compile a");
        let b = compile_interpreter("const  x  :=  42\n\n\n", &CompileOptions::default())
            .expect("compile b");
        assert_eq!(
            a.program().canonical_hash(),
            b.program().canonical_hash(),
            "whitespace-only edits should not affect canonical hash"
        );
    }

    #[test]
    fn additional_binding_changes_hash() {
        let a =
            compile_interpreter("const x := 1\n", &CompileOptions::default()).expect("compile a");
        let b = compile_interpreter("const x := 1\nconst y := 2\n", &CompileOptions::default())
            .expect("compile b");
        assert_ne!(
            a.program().canonical_hash(),
            b.program().canonical_hash(),
            "added output must change canonical hash"
        );
    }

    // -----------------------------------------------------------
    // instance_hash — aggregates over a parent-chain of programs
    // -----------------------------------------------------------

    #[test]
    fn instance_hash_with_no_ancestors_differs_from_canonical_hash() {
        // The instance form prefixes a different domain tag, so
        // even with an empty ancestor chain the two flavours are
        // distinguishable. Prevents a caller from accidentally
        // comparing an instance_hash against a canonical_hash
        // and getting a coincidental match.
        let p = compile_interpreter("const x := 1\n", &CompileOptions::default()).expect("compile");
        let prog = p.program();
        assert_ne!(prog.instance_hash(&[]), prog.canonical_hash());
    }

    #[test]
    fn instance_hash_changes_when_an_ancestor_program_changes() {
        // Parent A vs B differ only in a const-slot literal —
        // canonical_hash distinguishes them, so instance_hash
        // computed against the same child must distinguish too.
        let parent_a =
            compile_interpreter("const ds := \"v1\"\n", &CompileOptions::default()).expect("a");
        let parent_b =
            compile_interpreter("const ds := \"v2\"\n", &CompileOptions::default()).expect("b");
        let child =
            compile_interpreter("const y := 42\n", &CompileOptions::default()).expect("child");
        let cp = child.program();
        let h_a = cp.instance_hash(&[parent_a.program().as_ref()]);
        let h_b = cp.instance_hash(&[parent_b.program().as_ref()]);
        assert_ne!(
            h_a, h_b,
            "ancestor const-slot edit must change instance_hash even \
             when the child program is byte-identical"
        );
    }

    #[test]
    fn instance_hash_is_order_sensitive_in_the_chain() {
        // The chain order matters — different scope-tree paths
        // must map to different identities. The hash mixes
        // ancestor[i].canonical_hash() in chain order, so swapping
        // ancestors yields a different result.
        let g = compile_interpreter("const g := 1\n", &CompileOptions::default()).expect("g");
        let p = compile_interpreter("const p := 2\n", &CompileOptions::default()).expect("p");
        let c = compile_interpreter("const c := 3\n", &CompileOptions::default()).expect("c");
        let cp = c.program();
        let chain1 = cp.instance_hash(&[p.program().as_ref(), g.program().as_ref()]);
        let chain2 = cp.instance_hash(&[g.program().as_ref(), p.program().as_ref()]);
        assert_ne!(chain1, chain2);
    }

    #[test]
    fn instance_hash_is_deterministic_across_rebuilds() {
        // Two independent compiles of the same source feeding
        // the same child must produce the same instance_hash.
        let parent_src = "const ds := \"sift1m\"\n";
        let p1 = compile_interpreter(parent_src, &CompileOptions::default()).expect("p1");
        let p2 = compile_interpreter(parent_src, &CompileOptions::default()).expect("p2");
        let child =
            compile_interpreter("const y := 42\n", &CompileOptions::default()).expect("child");
        let cp = child.program();
        let h1 = cp.instance_hash(&[p1.program().as_ref()]);
        let h2 = cp.instance_hash(&[p2.program().as_ref()]);
        assert_eq!(h1, h2);
    }

    // ── is_equivalent_to / is_subset_of ──

    #[test]
    fn is_equivalent_to_identical_programs() {
        let src = "const x := 100\n";
        let a = compile_interpreter(src, &CompileOptions::default()).expect("a");
        let b = compile_interpreter(src, &CompileOptions::default()).expect("b");
        assert!(a.program().is_equivalent_to(b.program()));
        assert!(b.program().is_equivalent_to(a.program())); // symmetric
    }

    #[test]
    fn is_equivalent_to_differs_when_const_differs() {
        let a = compile_interpreter("const x := 100\n", &CompileOptions::default()).expect("a");
        let b = compile_interpreter("const x := 101\n", &CompileOptions::default()).expect("b");
        assert!(!a.program().is_equivalent_to(b.program()));
    }

    #[test]
    fn is_subset_of_self_is_true() {
        let p = compile_interpreter("const x := 1\n", &CompileOptions::default()).expect("p");
        // A program is trivially a subset of itself (the
        // equivalence shortcut at the top of is_subset_of).
        assert!(p.program().is_subset_of(p.program()));
    }

    #[test]
    fn is_subset_of_distinct_definitions_is_false() {
        // Inner declares a NEW output the parent doesn't —
        // structurally not a subset.
        let parent =
            compile_interpreter("const x := 1\n", &CompileOptions::default()).expect("parent");
        let inner =
            compile_interpreter("const y := 2\n", &CompileOptions::default()).expect("inner");
        assert!(!inner.program().is_subset_of(parent.program()));
    }
}

#[cfg(test)]
mod ast_metadata_tests {
    use crate::dsl::CompileOptions;
    use crate::dsl::ast::Statement;
    use crate::dsl::compile_interpreter;

    #[test]
    fn retained_ast_is_present_after_compile() {
        let src = "const dataset := \"sift1m\"\ncount := 100\n";
        let k = compile_interpreter(src, &CompileOptions::default()).expect("compile");
        assert!(
            k.program().ast().is_some(),
            "AST should be retained on program"
        );
    }

    #[test]
    fn binding_ast_for_finds_init_binding() {
        let src = "const dataset := \"sift1m\"\nratio := 2.5\n";
        let k = compile_interpreter(src, &CompileOptions::default()).expect("compile");
        let stmt = k
            .program()
            .binding_ast_for("dataset")
            .expect("dataset binding should be retrievable");
        match stmt {
            Statement::Binding(b) => assert_eq!(b.targets[0], "dataset"),
            other => panic!("expected InitBinding for 'dataset', got {other:?}"),
        }
    }

    #[test]
    fn binding_ast_for_finds_cycle_binding() {
        let src = "count := 42\n";
        let k = compile_interpreter(src, &CompileOptions::default()).expect("compile");
        let stmt = k
            .program()
            .binding_ast_for("count")
            .expect("count binding should be retrievable");
        match stmt {
            Statement::Binding(b) => {
                assert!(
                    b.targets.iter().any(|t| t == "count"),
                    "CycleBinding targets should include 'count'"
                );
            }
            other => panic!("expected CycleBinding for 'count', got {other:?}"),
        }
    }

    #[test]
    fn binding_ast_for_unknown_name_returns_none() {
        let k = compile_interpreter("const x := 1\n", &CompileOptions::default()).expect("compile");
        assert!(k.program().binding_ast_for("does_not_exist").is_none());
    }

    #[test]
    fn local_inclusion_chain_unknown_name_is_empty() {
        let k = compile_interpreter("const x := 1\n", &CompileOptions::default()).expect("compile");
        let chain = k
            .program()
            .local_inclusion_chain("missing", &std::collections::HashSet::new());
        assert!(chain.is_empty());
    }
}

/// R1.v transitive contagion: a node whose dependency cone
/// reaches a volatile producer must itself be marked
/// nondeterministic at construction time, so its clean flag
/// is never set and downstream pulls re-evaluate.
/// Without contagion, a consumer of `current_epoch_millis`
/// would return a stale cached value referencing the prior
/// cycle's timestamp.
#[cfg(test)]
mod r1v_contagion_tests {
    use crate::ast::Value;
    use crate::dsl::CompileOptions;
    use crate::dsl::compile_interpreter;

    #[test]
    fn every_read_re_evaluates_a_volatile_node() {
        // Each pull of a volatile output is a read, and every read
        // re-evaluates the volatile node (R1.v), with or without a
        // write between them.
        let src = "input cycle: u64\n\
                   c := counter()\n";
        let mut k = compile_interpreter(src, &CompileOptions::default()).expect("compile");
        k.put_coordinates(&[0]);
        let a = match k.pull_ref("c") {
            Value::U64(v) => *v,
            _ => panic!(),
        };
        let b = match k.pull_ref("c") {
            Value::U64(v) => *v,
            _ => panic!(),
        };
        let c = match k.pull_ref("c") {
            Value::U64(v) => *v,
            _ => panic!(),
        };
        assert_eq!(b, a + 1, "the second read re-evaluated the counter");
        assert_eq!(c, b + 1, "the third read re-evaluated the counter");
    }
}

#[cfg(test)]
mod provmask_tests {
    use super::ProvMask;

    /// The exactness this type exists for: bits above 63 are
    /// first-class, not aliased into a saturated top bit.
    #[test]
    fn bits_above_63_are_exact() {
        let mut a = ProvMask::empty();
        assert!(a.set(2));
        assert!(a.set(63));
        assert!(a.set(64));
        assert!(a.set(130));
        assert!(!a.set(130), "re-set reports no change");
        assert!(a.contains(2) && a.contains(63));
        assert!(a.contains(64) && a.contains(130));
        assert!(!a.contains(65) && !a.contains(129));
        assert_eq!(a.iter_ones().collect::<Vec<_>>(), vec![2, 63, 64, 130]);
    }

    #[test]
    fn union_and_intersect_across_word_boundaries() {
        let mut a = ProvMask::empty();
        a.set(1);
        let mut b = ProvMask::empty();
        b.set(100);
        assert!(!a.intersects(&b));
        assert!(a.union_with(&b), "union reports growth");
        assert!(!a.union_with(&b), "idempotent union reports none");
        assert!(a.contains(1) && a.contains(100));
        assert!(a.intersects(&b));
        assert!(ProvMask::empty().is_zero());
        assert!(!a.is_zero());
    }
}

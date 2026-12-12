// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The engine a host chooses, the provenance mode a compiled engine is
//! built with, and the selector that picks a mode from a graph's shape
//! when the host leaves it to `Provenance::Auto`.

use crate::ast::PolydatNode;
use crate::kernel::WireSource;
use std::collections::HashMap;

/// Which provenance optimization the compiler selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvMode {
    /// No provenance — eval runs all nodes unconditionally.
    Raw,
    /// Pull-side cone guard only. `put_coordinates` tracks `changed_mask`,
    /// `eval_for_slot` skips eval when the output cone is clean.
    /// Zero overhead on all-dirty graphs.
    Pull,
    /// Push + pull. Per-node dirty tracking in `put_coordinates` +
    /// cone guard. Selected whenever the graph has two or more inputs.
    PushPull,
}

/// Graph analysis results used by the engine selection heuristic.
#[derive(Debug, Clone)]
pub struct GraphAnalysis {
    /// The nodes a read of the program's own outputs runs: the union of
    /// their cones. An input answered as an output of its name, and a
    /// const's initialization output, which only `Kernel::init` reads,
    /// are not the program's own outputs.
    pub total_nodes: usize,
    /// The inputs those nodes read that can change while the kernel
    /// lives: coordinates and externs. A const's slot, which only
    /// initialization writes, is not counted, nor is an input nothing
    /// but its own output and initialization read: neither changes what
    /// a read recomputes.
    pub num_inputs: usize,
    /// Named outputs.
    pub num_outputs: usize,
    /// Per-output cone size (number of nodes in transitive dependency).
    pub output_cone_sizes: Vec<(String, usize)>,
    /// max(cone_size) / total_nodes
    pub max_cone_ratio: f64,
    /// Average cone_size / total_nodes
    pub avg_cone_ratio: f64,
}

/// Analyze a resolved DAG to compute structural metrics. `inputs` are
/// the graph's inputs by index, which `wiring` names, and `const_inits`
/// the consts its kernels evaluate at initialization, whose outputs
/// (`ConstInit::source`) no per-cycle read runs.
pub fn analyze_graph(
    nodes: &[Box<dyn PolydatNode>],
    wiring: &[Vec<WireSource>],
    output_map: &HashMap<String, (usize, usize)>,
    inputs: &[crate::kernel::InputDef],
    const_inits: &[crate::kernel::ConstInit],
) -> GraphAnalysis {
    // The cones of the program's own outputs, together.
    let mut in_cone = vec![false; nodes.len()];
    let mut stack: Vec<usize> = output_map
        .iter()
        .filter(|(name, _)| {
            !inputs.iter().any(|d| &d.name == *name)
                && !const_inits.iter().any(|c| &c.source == *name)
        })
        .map(|(_, &(node, _))| node)
        .collect();
    while let Some(idx) = stack.pop() {
        if idx >= in_cone.len() || in_cone[idx] {
            continue;
        }
        in_cone[idx] = true;
        for source in &wiring[idx] {
            if let WireSource::NodeOutput(upstream, _) = source {
                stack.push(*upstream);
            }
        }
    }
    let total_nodes = in_cone.iter().filter(|&&c| c).count();

    // Compute per-output cone size: the transitive upstream set, the
    // nodes that can reach the output, found by walking backward from
    // the output node.
    let mut output_cone_sizes = Vec::new();
    for (name, &(node_idx, _port)) in output_map {
        let cone_size = compute_cone_size(node_idx, wiring);
        output_cone_sizes.push((name.clone(), cone_size));
    }

    let max_cone = output_cone_sizes.iter().map(|(_, s)| *s).max().unwrap_or(0);
    let avg_cone: f64 = if output_cone_sizes.is_empty() {
        0.0
    } else {
        output_cone_sizes
            .iter()
            .map(|(_, s)| *s as f64)
            .sum::<f64>()
            / output_cone_sizes.len() as f64
    };

    let max_cone_ratio = if total_nodes > 0 {
        max_cone as f64 / total_nodes as f64
    } else {
        1.0
    };
    let avg_cone_ratio = if total_nodes > 0 {
        avg_cone / total_nodes as f64
    } else {
        1.0
    };

    // The distinct inputs those nodes read that can change while the
    // kernel lives.
    let mut read = vec![false; inputs.len()];
    for (sources, _) in wiring.iter().zip(&in_cone).filter(|(_, c)| **c) {
        for s in sources {
            if let WireSource::Input(idx) = s
                && inputs
                    .get(*idx)
                    .is_some_and(|d| d.kind != crate::kernel::InputKind::Const)
            {
                read[*idx] = true;
            }
        }
    }
    let num_inputs = read.iter().filter(|&&r| r).count();

    GraphAnalysis {
        total_nodes,
        num_inputs,
        num_outputs: output_map.len(),
        output_cone_sizes,
        max_cone_ratio,
        avg_cone_ratio,
    }
}

/// Count the number of nodes in the transitive upstream cone of a node.
fn compute_cone_size(node_idx: usize, wiring: &[Vec<WireSource>]) -> usize {
    let mut visited = vec![false; wiring.len()];
    let mut stack = vec![node_idx];
    let mut count = 0;
    while let Some(idx) = stack.pop() {
        if idx >= visited.len() || visited[idx] {
            continue;
        }
        visited[idx] = true;
        count += 1;
        for source in &wiring[idx] {
            if let WireSource::NodeOutput(upstream, _) = source
                && !visited[*upstream]
            {
                stack.push(*upstream);
            }
        }
    }
    count
}

/// Select the optimal provenance mode based on graph analysis.
///
/// Heuristic (engines.md §5):
/// - Pull has zero overhead on all-dirty graphs (cone check ~2ns)
/// - Pull is the safe default for selective output access
/// - PushPull when multiple inputs exist (push skip helps within
///   dirty cones when some subgraphs are stable)
/// - Raw only for tiny single-input graphs
pub fn select_prov_mode(analysis: &GraphAnalysis) -> ProvMode {
    // Tiny single-input graphs: skip provenance data entirely.
    // The overhead of tracking changed_mask isn't worth it.
    if analysis.total_nodes < 15 && analysis.num_inputs <= 1 {
        return ProvMode::Raw;
    }

    // Multiple inputs: some may be stable at runtime, enabling both
    // push-side skip (within dirty cones) and pull-side skip (clean cones).
    // PushPull is the right choice because:
    // - If an output's cone is clean: pull guard skips eval entirely
    // - If an output's cone is dirty: push skip avoids stable nodes
    // The push overhead (~10ns in put_coordinates for dependent marking)
    // is justified by the potential to skip 30-80% of nodes within
    // dirty cones.
    if analysis.num_inputs >= 2 {
        return ProvMode::PushPull;
    }

    // Single input: every node's cone includes the one input, so the
    // pull guard will always see "dirty" and fall through. Pull still
    // has zero overhead (the AND + branch costs ~2ns), so prefer it
    // over Raw for multi-output programs where not all outputs are
    // pulled every cycle.
    ProvMode::Pull
}

// ── The engine a host chooses (engines.md §3.5) ──────────

/// How much of a kernel's work is skipped when inputs repeat: the
/// provenance mode a compiled engine is built with. Every mode computes
/// the same values; the modes differ in what they recompute.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Provenance {
    /// Every evaluation runs every step.
    Raw,
    /// A changed input reruns only the steps downstream of it.
    Push,
    /// An output whose cone no changed input reaches is not recomputed.
    Pull,
    /// Both: per-step skipping and the cone guard.
    PushPull,
    /// The selector's choice from the graph's shape
    /// ([`select_prov_mode`]).
    Auto,
}

/// The engine a program runs on. Every engine accepts every program the
/// interpreter accepts, or refuses it with a reason
/// ([`KernelError::Refused`]); the choice changes how fast the program
/// runs and nothing else (docs/design/engines.md §7).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Engine {
    /// The interpreter, with as much of its graph fused into native
    /// cones as the [`JitMode`](crate::JitMode) says: what `compile()`
    /// builds, under the assembler's mode.
    Interpreter(crate::compile::cone::JitMode),
    /// The closure tier: every node runs its generated closure over
    /// one slot buffer.
    Closures(Provenance),
    /// Native code where a node has a lowering, its closure elsewhere:
    /// the P3 tier. Built in every configuration: a build without the
    /// `jit` feature runs the same kernel with every step a closure and
    /// no native segment in it, which `plan()` reports.
    Native(Provenance),
    /// Native code and nothing else: the differential tier behind
    /// [`Engine::Native`] (engines.md §8). It differs from `Native` in
    /// what it does with a node that has no native lowering: it calls
    /// the node's kit from native code where `Native` would run the
    /// node's closure, and refuses the program when the node has no kit
    /// either. A host asks for it to be told whether its program is
    /// fully native, which `Native` can never answer because it always
    /// succeeds.
    /// Refused by a build without the `jit` feature.
    ///
    /// Only [`Provenance::Raw`] and [`Provenance::PushPull`] have a
    /// pure kernel; the other named modes are refused, and
    /// [`Provenance::Auto`] resolves to one of the two.
    PureNative(Provenance),
}

impl Default for Engine {
    /// The engine a host gets when it names none: the fastest this build
    /// has, P3 with the `jit` feature and the closure tier without, with
    /// the provenance mode left to the selector. Compiled code is the
    /// default; the interpreter is a choice.
    fn default() -> Self {
        #[cfg(feature = "jit")]
        {
            Engine::Native(Provenance::Auto)
        }
        #[cfg(not(feature = "jit"))]
        {
            Engine::Closures(Provenance::Auto)
        }
    }
}

impl std::fmt::Display for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Engine::Interpreter(crate::compile::cone::JitMode::Auto) => write!(f, "interpreter"),
            Engine::Interpreter(crate::compile::cone::JitMode::Off) => {
                write!(f, "interpreter (cones off)")
            }
            Engine::Interpreter(crate::compile::cone::JitMode::Force) => {
                write!(f, "interpreter (cones forced)")
            }
            Engine::Closures(p) => write!(f, "closures ({p:?})"),
            Engine::Native(p) => write!(f, "native ({p:?})"),
            Engine::PureNative(p) => write!(f, "pure native ({p:?})"),
        }
    }
}

/// What a kernel's engine decided for its program: how much of it runs
/// as native segments, as closure steps, and on the interpreter, on
/// every engine ([`Kernel::plan`](crate::Kernel::plan)). These are the
/// counts of [`EngineRegions`], which says which node is where.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EnginePlan {
    /// Runs of nodes compiled to one native function each; on the
    /// interpreter, its native cones.
    pub native_segments: usize,
    /// Nodes that run their generated closure.
    pub closure_steps: usize,
    /// Nodes the interpreter dispatches itself.
    pub interpreted_nodes: usize,
}

impl std::fmt::Display for EnginePlan {
    /// The non-zero counts, native first: `4 native segment(s), 3
    /// closure step(s)`; `nothing` for an empty program.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut parts = Vec::new();
        if self.native_segments > 0 {
            parts.push(format!("{} native segment(s)", self.native_segments));
        }
        if self.closure_steps > 0 {
            parts.push(format!("{} closure step(s)", self.closure_steps));
        }
        if self.interpreted_nodes > 0 {
            parts.push(format!("{} interpreted node(s)", self.interpreted_nodes));
        }
        if parts.is_empty() {
            write!(f, "nothing")
        } else {
            write!(f, "{}", parts.join(", "))
        }
    }
}

/// How a kernel's engine placed its program: every execution region,
/// the nodes in each, and why a node is not in native code
/// ([`Kernel::regions`](crate::Kernel::regions), engines.md §3.5).
///
/// The regions are in the order the engine runs them, and every node of
/// the program the engine built is in exactly one. The counts by kind
/// are [`Kernel::plan`](crate::Kernel::plan)'s.
///
/// The nodes are the program's as the engine received it, so they
/// include the ones the compiler adds, which have no name of their own:
/// a constant (`const_u64`), an input's port (`__port_x`), a type
/// adapter. A node is identified by the function it calls and by the
/// names the program gave its outputs.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineRegions {
    /// The regions, in the order the engine runs them.
    pub regions: Vec<Region>,
    /// The region that produces each named output, by index into
    /// [`regions`](Self::regions).
    outputs: std::collections::HashMap<String, usize>,
}

impl EngineRegions {
    pub(crate) fn new(
        regions: Vec<Region>,
        outputs: std::collections::HashMap<String, usize>,
    ) -> Self {
        Self { regions, outputs }
    }

    /// The description of a program whose node `i` is `nodes[i]`, a
    /// function and the sorted names of its outputs: `groups` are the
    /// regions in run order, each a kind and the nodes in it, `reasons`
    /// says per node why it is not native, and `outputs` names the node
    /// that produces each named output.
    pub(crate) fn assemble(
        nodes: &[(String, Vec<String>)],
        groups: &[(RegionKind, Vec<usize>)],
        reasons: &[Option<NotNative>],
        outputs: impl IntoIterator<Item = (String, usize)>,
    ) -> Self {
        let mut region_of = vec![usize::MAX; nodes.len()];
        let regions = groups
            .iter()
            .enumerate()
            .map(|(index, (kind, members))| {
                let members = members
                    .iter()
                    .map(|&node| {
                        region_of[node] = index;
                        let (function, names) = nodes[node].clone();
                        let not_native = match kind {
                            RegionKind::NativeSegment => None,
                            _ => reasons.get(node).cloned().flatten(),
                        };
                        RegionNode::new(function, names, not_native)
                    })
                    .collect();
                Region::new(*kind, members)
            })
            .collect();
        let outputs = outputs
            .into_iter()
            .filter_map(|(name, node)| {
                let region = *region_of.get(node)?;
                (region != usize::MAX).then_some((name, region))
            })
            .collect();
        Self::new(regions, outputs)
    }

    /// The index of the region that produces the output `name`, and the
    /// region; `None` when the program has no such output.
    pub fn region_of_output(&self, name: &str) -> Option<(usize, &Region)> {
        let index = *self.outputs.get(name)?;
        Some((index, self.regions.get(index)?))
    }

    /// The counts of the regions by kind, which is what
    /// [`Kernel::plan`](crate::Kernel::plan) reports.
    pub fn plan(&self) -> EnginePlan {
        let mut plan = EnginePlan::default();
        for region in &self.regions {
            match region.kind {
                RegionKind::NativeSegment => plan.native_segments += 1,
                RegionKind::ClosureStep => plan.closure_steps += 1,
                RegionKind::InterpretedNode => plan.interpreted_nodes += 1,
            }
        }
        plan
    }
}

/// One execution region of a kernel: what the engine runs as a unit.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    /// What runs the region.
    pub kind: RegionKind,
    /// The nodes in it, in the order they run: one for a closure step
    /// and an interpreted node, the members for a native segment.
    pub nodes: Vec<RegionNode>,
}

impl Region {
    pub(crate) fn new(kind: RegionKind, nodes: Vec<RegionNode>) -> Self {
        Self { kind, nodes }
    }
}

/// What runs a [`Region`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionKind {
    /// One native function holding a run of nodes; on the interpreter,
    /// a native cone.
    NativeSegment,
    /// One node running its generated closure.
    ClosureStep,
    /// One node the interpreter dispatches itself.
    InterpretedNode,
}

impl std::fmt::Display for RegionKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RegionKind::NativeSegment => "native segment",
            RegionKind::ClosureStep => "closure step",
            RegionKind::InterpretedNode => "interpreted node",
        })
    }
}

/// One node of a [`Region`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RegionNode {
    /// The function the node calls, as programs call it: `hash`,
    /// `default_or`, and for a node the compiler adds, its own name
    /// (`const_u64`, `__port_x`).
    pub function: String,
    /// The names the program gave the node's outputs, sorted; empty for
    /// a node none of whose outputs is named.
    pub names: Vec<String>,
    /// Why the node is not in a native segment; `None` for a node that
    /// is in one.
    pub not_native: Option<NotNative>,
}

impl RegionNode {
    pub(crate) fn new(function: String, names: Vec<String>, not_native: Option<NotNative>) -> Self {
        Self {
            function,
            names,
            not_native,
        }
    }
}

impl std::fmt::Display for RegionNode {
    /// The names and the function: `a, b = hash`, or the function alone
    /// for a node with no named output.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.names.is_empty() {
            write!(f, "{}", self.function)
        } else {
            write!(f, "{} = {}", self.names.join(", "), self.function)
        }
    }
}

/// Why a node is not in a native segment.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum NotNative {
    /// The engine builds no native code: the closures engine, an
    /// interpreter with cones off, or a build without the `jit` feature.
    EngineBuildsNoNativeCode,
    /// The node has no native form for the types of its wires.
    NoNativeForm,
    /// The node is not pure: it is nondeterministic or a side channel,
    /// and a native segment runs whole.
    NotPure,
    /// A port of the node has a type a native boundary cannot carry.
    BoundaryType(crate::ast::PortType),
    /// The node is evaluated once, when the program is built or its
    /// scope is initialized, and not per cycle, so the constant fold
    /// owns it.
    EvaluatedOnce,
    /// The node handles a `None` input itself, and one could reach it
    /// here; native code can only propagate `None`.
    ConsumesNone,
    /// The node may answer `None` for inputs that all have a value
    /// ([`may_answer_none`](crate::ast::PolydatNode::may_answer_none)),
    /// and has no kit that can say so
    /// ([`SlotOp::MayAnswerNone`](crate::ast::SlotOp::MayAnswerNone)),
    /// so native code cannot tell when it does. No library node is
    /// one: a `#[polydat_node]` whose body returns `Option<T>` gets
    /// such a kit, and runs in native code.
    AnswersNone,
    /// The node is the port of an extern that has no value, or
    /// downstream of one: its `None` must stay out of native code.
    ReadsUnsetExtern,
    /// The node would be a native segment alone, which costs more to
    /// enter than it saves.
    TooSmall,
    /// The node alone reads more boundary inputs than a segment takes.
    TooManyInputs {
        /// The boundary inputs the node reads.
        inputs: usize,
        /// The most a segment takes.
        bound: usize,
    },
    /// The run of nodes it would have joined was not built, for the
    /// reason given: a boundary it cannot have, or a failed native
    /// build.
    SegmentNotBuilt(String),
}

impl std::fmt::Display for NotNative {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotNative::EngineBuildsNoNativeCode => f.write_str("the engine builds no native code"),
            NotNative::NoNativeForm => f.write_str("no native form for its wire types"),
            NotNative::NotPure => f.write_str("not pure"),
            NotNative::BoundaryType(ty) => {
                write!(f, "a {ty} port, which a native boundary cannot carry")
            }
            NotNative::EvaluatedOnce => f.write_str("evaluated once, not per cycle"),
            NotNative::ConsumesNone => f.write_str("handles a None input itself"),
            NotNative::AnswersNone => {
                f.write_str("may answer None, and has no kit that says when it does")
            }
            NotNative::ReadsUnsetExtern => f.write_str("reads an extern that has no value"),
            NotNative::TooSmall => f.write_str("would be a native segment alone"),
            NotNative::TooManyInputs { inputs, bound } => write!(
                f,
                "reads {inputs} boundary inputs, more than the {bound} a segment takes"
            ),
            NotNative::SegmentNotBuilt(reason) => write!(f, "its segment was not built: {reason}"),
        }
    }
}

/// Why a kernel was not built: the one error type of every constructor
/// that takes an [`Engine`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum KernelError {
    /// The source did not parse or compile; the message is the DSL
    /// front end's.
    Source(String),
    /// The graph did not assemble.
    Assembly(crate::compile::assembly::AssemblyError),
    /// The engine refuses this graph, which the interpreter accepts;
    /// `reason` names the node or construct.
    Refused {
        /// The engine that refused.
        engine: Engine,
        /// The node or construct it cannot run.
        reason: String,
    },
    /// A compile-constant step could not be computed. A step no input
    /// reaches runs once at build, so what it does there it will do on
    /// every pull; there is nothing a later evaluation could supply
    /// that would make it succeed. Distinct from [`Self::Refused`],
    /// which is one engine declining a program the others accept:
    /// every engine reports this one, and reports it at build.
    ConstantFold {
        /// The failure as the node reported it, enriched with the
        /// node's name, the outputs it feeds, and the program's
        /// diagnostic context, as an evaluation failure would be.
        reason: String,
    },
    /// A value written into a kernel while building it was refused: an
    /// iteration binding or a value a binder copied from a parent that
    /// does not satisfy the child's declared input.
    Write(crate::kernel::WriteError),
    /// A cell a binder offered a child's input while binding it under a
    /// parent was refused: the parent's `shared` register or computed
    /// output is of a type the input does not read
    /// ([`SharedCellError::CellType`](crate::kernel::SharedCellError::CellType)).
    Cell(crate::kernel::SharedCellError),
    /// A `const` binding, or a `shared` register's computed start,
    /// could not be computed when the kernel was initialized. Each is
    /// evaluated once, at initialization, so one that fails makes
    /// initialization fail.
    ConstInit {
        /// The const, or the register.
        name: String,
        /// Which of the two it is, which the message names.
        binding: crate::kernel::InitBinding,
        /// Why its expression failed, as the node reported it.
        reason: String,
    },
    /// Binding a child under a parent could not join the child
    /// program's resource scope to the parent's
    /// ([`ResourceScope::join`](crate::ResourceScope::join)).
    Resources(crate::resource::ScopeJoinError),
    /// A node whose state constant is fixed only when the kernel is
    /// initialized (polydat_grammar.md §8) refused the value it took
    /// then: `size: n` over `const n := length` with `length` 0. The
    /// node's state is derived when the kernel is initialized, so the
    /// refusal a literal meets when the program is built is met there,
    /// and the kernel is not initialized.
    InitConstant {
        /// The node, as the call names it.
        node: String,
        /// The constant parameter.
        parameter: String,
        /// The value the parameter took, as the message shows it: a
        /// number or `true`/`false` as written, a string quoted, `None`
        /// when it had none, and `a <type>` for a value of another kind.
        /// Text, not a [`Value`](crate::ast::Value): no kernel error holds a
        /// `Value`, so handling one adds no drop of a `Value` to a host's
        /// code. Where the drop of each value a host pulls is the only
        /// one in its code, the compiler keeps it inline in the read
        /// loop; a second one makes it a call at every pull.
        value: String,
        /// Why the node refused it, in the words the refusal of the
        /// same literal at build uses.
        reason: String,
    },
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelError::Source(e) => write!(f, "{e}"),
            KernelError::Assembly(e) => write!(f, "{e}"),
            KernelError::Refused { engine, reason } => {
                write!(f, "the {engine} engine refuses this program: {reason}")
            }
            KernelError::ConstantFold { reason } => {
                write!(
                    f,
                    "a value this program computes at build could not be computed: {reason}"
                )
            }
            KernelError::Write(e) => write!(f, "a value written while binding was refused: {e}"),
            KernelError::Cell(e) => write!(f, "a cell offered while binding was refused: {e}"),
            KernelError::ConstInit {
                name,
                binding,
                reason,
            } => write!(
                f,
                "{} could not be computed when the kernel was initialized: {reason}",
                binding.describe(name)
            ),
            KernelError::Resources(e) => write!(f, "binding under the parent was refused: {e}"),
            KernelError::InitConstant {
                node,
                parameter,
                value,
                reason,
            } => write!(
                f,
                "bad constant {node}: {reason} ({parameter} took {value} when the kernel was \
                 initialized)"
            ),
        }
    }
}

impl std::error::Error for KernelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            KernelError::Assembly(e) => Some(e),
            KernelError::Write(e) => Some(e),
            KernelError::Cell(e) => Some(e),
            KernelError::Resources(e) => Some(e),
            KernelError::Source(_)
            | KernelError::Refused { .. }
            | KernelError::ConstantFold { .. }
            | KernelError::ConstInit { .. }
            | KernelError::InitConstant { .. } => None,
        }
    }
}

impl From<crate::compile::assembly::AssemblyError> for KernelError {
    fn from(e: crate::compile::assembly::AssemblyError) -> Self {
        // The interpreter's build path speaks `AssemblyError`, so a
        // fold failure travels as one; it is the same failure the
        // compiled engines report directly, and reads as the same kind
        // here.
        match e {
            crate::compile::assembly::AssemblyError::ConstantFold(reason) => {
                KernelError::ConstantFold { reason }
            }
            crate::compile::assembly::AssemblyError::ConstInit {
                name,
                binding,
                reason,
            } => KernelError::ConstInit {
                name,
                binding,
                reason,
            },
            other => KernelError::Assembly(other),
        }
    }
}

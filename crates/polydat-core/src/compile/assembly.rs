// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Programmatic assembly API for building Polydat Kernels.
//!
//! The assembler validates wiring and types, auto-inserts edge adapters,
//! topologically sorts nodes, and builds a kernel on any engine: a host
//! adds nodes and wires (or takes the assembler the DSL built from
//! source) and calls [`PolydatAssembler::compile`] for an engine it
//! names ([`Engine::default`](crate::Engine::default) for the most
//! native one the build has), or
//! [`PolydatAssembler::compile_interpreter`] for the interpreter kernel
//! as a concrete type; each has a `_logged` form that records the
//! assembly events. The `try_compile*` constructors build one engine's
//! kernel as its concrete type for the differential suites and the
//! ladder.

use std::collections::HashMap;

use crate::ast::SlotShape;
use crate::ast::{PolydatNode, PortType, Value};
use crate::compile::closures::{
    CompiledKernelPull, CompiledKernelPush, CompiledKernelPushPull, CompiledKernelRaw,
};
use crate::compile::select::{self, ProvMode};
use crate::kernel::{PolydatKernel, PolydatProgram, WireSource};
use crate::library::convert::{F64ToString, U64ToF64, U64ToString};
use crate::library::json::JsonToStr;

/// A reference to a value in the assembler: either a coordinate or a
/// node output port.
#[derive(Debug, Clone)]
pub enum WireRef {
    /// A graph input, by name.
    Input(String),
    /// A node output: `(node_name, output_port_index)`.
    Node(String, usize),
}

impl WireRef {
    /// Convenience: reference the first (or only) output of a named node.
    pub fn node(name: impl Into<String>) -> Self {
        WireRef::Node(name.into(), 0)
    }

    /// Reference a specific output port of a named node.
    pub fn node_port(name: impl Into<String>, port: usize) -> Self {
        WireRef::Node(name.into(), port)
    }

    /// Reference a graph input by name.
    pub fn input(name: impl Into<String>) -> Self {
        WireRef::Input(name.into())
    }
}

struct PendingNode {
    name: String,
    node: Box<dyn PolydatNode>,
    inputs: Vec<WireRef>,
    /// Whether the scope the node was written in has `strict_values`
    /// on, when that scope is not the program's own: `Some` for a node
    /// of a module body, which decides for the node whatever the
    /// program's pragmas say, and `None` for a node of the program,
    /// which follows the program's set (polydat_grammar.md §14).
    strict_values: Option<bool>,
}

/// How a refusal of an input of the node `name`, of the function
/// `func`, names the node: what the program wrote for it, as the DSL
/// compiler labelled it ([`PolydatAssembler::label_call`]), or else the
/// node's name and its function, `'r' (mod_wire)`, as a host that adds a
/// node names it. A node the assembler or a compiler placed with no
/// label, whose name begins `__` or holds `__anon_`, is named by its
/// function alone (`` a `to_f64` the compiler placed ``): its name is
/// no name the program wrote. A function the compiler names in the same
/// way (`__port_x`, the passthrough a binding or an input is read
/// through) is no function the program wrote either: a node of it is
/// its name alone, `'ls_u'`, an input's passthrough the input, `'e'`, and
/// one of a name the compiler made `a value the compiler placed`. A
/// name is shown as the program wrote it
/// ([`wire_as_written`](crate::kernel::wire_as_written)): a record
/// member's wire `p__min` is `'p.min'`.
fn sink_shown(labels: &HashMap<String, String>, name: &str, func: &str) -> String {
    let written = crate::kernel::is_written_name;
    // An input's passthrough, `__port_x` of function `__port_x`, is the
    // input `x`.
    let input = func
        .strip_prefix("__port_")
        .filter(|_| name == func)
        .and_then(crate::kernel::wire_as_written);
    if let Some(label) = labels.get(name) {
        return label.clone();
    }
    if let Some(input) = input {
        return format!("'{input}'");
    }
    match (crate::kernel::wire_as_written(name), written(func)) {
        (None, false) => "a value the compiler placed".to_string(),
        (None, true) => format!("a `{func}` the compiler placed"),
        (Some(shown), false) => format!("'{shown}'"),
        (Some(shown), true) => format!("'{shown}' ({func})"),
    }
}

/// The wire `wire` feeds a port from, as a refusal names it: an input
/// as the program wrote it, `'p.min'` for a member's, and a node as
/// [`sink_shown`] names it.
fn wire_shown(
    labels: &HashMap<String, String>,
    wire: &WireRef,
    function_of: impl Fn(&str) -> String,
) -> String {
    match wire {
        WireRef::Input(n) => match crate::kernel::wire_as_written(n) {
            Some(shown) => format!("'{shown}'"),
            None => "a value the compiler placed".to_string(),
        },
        WireRef::Node(n, _) => sink_shown(labels, n, &function_of(n)),
    }
}

/// Errors that can occur during assembly.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum AssemblyError {
    /// A wire reference names no node output or input.
    UnknownWire(String),
    /// A wire's type does not match the port it feeds and no adapter heals it.
    TypeMismatch {
        /// The producing node, as the program wrote it: an input as
        /// `'x'`, a node by the label the DSL compiler gave it,
        /// `` `to_json(…)` at line 2, col 11 `` for a part of an
        /// expression, or else as `'r' (hash)`, and an unlabelled node
        /// the compiler placed by its function alone, never by a name
        /// the compiler made up.
        from_node: String,
        /// Its output port index.
        from_port: usize,
        /// The output's type.
        from_type: PortType,
        /// The consuming node, named as `from_node` is.
        to_node: String,
        /// Its input port index.
        to_port: usize,
        /// The type the port requires.
        to_type: PortType,
    },
    /// Two nodes were added under one name.
    DuplicateNode(String),
    /// The wiring has a cycle.
    CycleDetected,
    /// A node was wired with the wrong number of inputs.
    ArityMismatch {
        /// The node, named as [`Self::TypeMismatch`] names one.
        node_name: String,
        /// Inputs its signature takes.
        expected: usize,
        /// Inputs it was given.
        got: usize,
    },
    /// A compile-constant step could not be computed; see
    /// [`KernelError::ConstantFold`], which this becomes at the kernel
    /// boundary. Carried here so the interpreter's build path, which
    /// speaks `AssemblyError`, reports the same kind as the compiled
    /// engines do rather than folding it into `Other`.
    ConstantFold(String),
    /// A `const` binding could not be computed when the kernel was
    /// initialized; see [`KernelError::ConstInit`], which this becomes at
    /// the kernel boundary.
    ConstInit {
        /// The const, or the register.
        name: String,
        /// Which of the two it is.
        binding: crate::kernel::InitBinding,
        /// Why its expression failed, as the node reported it.
        reason: String,
    },
    /// `CompileOptions::input_variance` is `Error` and these inputs'
    /// types were inferred rather than declared, as `(name, inferred
    /// type)` (input_variance.md §4).
    OpenInputs(Vec<(String, PortType)>),
    /// These coordinates were declared with a type that is neither
    /// `u64` nor a register type, as `(name, declared type)`. A
    /// coordinate is positioned with `put_coordinates` and is one of two
    /// kinds: a `u64`, or a register word of two `u64` limbs
    /// (`reg128` and the `reg_*` views). It has no stored value of
    /// another type, so a reader typed by such a declaration would read
    /// the coordinate's number as something it is not. A value of
    /// another type is an extern's, and only an extern can be `dyn`
    /// (input_variance.md §3).
    TypedCoordinates(Vec<(String, PortType)>),
    /// This input's declared default is not a value its declared type
    /// holds: a value of another type, or a carrier outside a narrow
    /// type's range (`WriteError::check`, the rule of every write).
    InputDefault(crate::kernel::WriteError),
    /// Native code generation failed for an interpreter cone under
    /// `JitMode::Force`, which builds native code or fails (engines.md
    /// §2.1).
    NativeCone {
        /// The cone's label, naming its members.
        cone: String,
        /// The code generator's error text.
        reason: String,
    },
    /// Catch-all for errors from downstream phases (e.g., strict mode).
    Other(String),
}

impl std::fmt::Display for AssemblyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AssemblyError::UnknownWire(name) => {
                write!(f, "unknown wire: '{name}'\n\n")?;
                writeln!(f, "  No node output or coordinate named '{name}' exists.")?;
                write!(
                    f,
                    "  Check spelling, or add a node that produces this output."
                )
            }
            AssemblyError::TypeMismatch {
                from_node,
                from_port,
                from_type,
                to_node,
                to_port,
                to_type,
            } => {
                writeln!(
                    f,
                    "type mismatch: cannot connect {from_type} output to {to_type} input"
                )?;
                writeln!(f)?;
                // A node of several outputs names the one that feeds
                // the port; an input, and a node of one, is the value.
                let from = match from_port {
                    0 => from_node.clone(),
                    p => format!("output {p} of {from_node}"),
                };
                writeln!(
                    f,
                    "  {from}  ──({from_type})──▶  input {to_port} of {to_node}, which expects {to_type}"
                )?;
                writeln!(f)?;
                // Suggest auto-adapters that exist
                let suggestion = match (from_type, to_type) {
                    (PortType::U64, PortType::Str) => {
                        Some("This should auto-convert. If you see this, file a bug.")
                    }
                    (PortType::F64, PortType::Str) => {
                        Some("This should auto-convert. If you see this, file a bug.")
                    }
                    (PortType::U64, PortType::F64) => {
                        Some("This should auto-convert. If you see this, file a bug.")
                    }
                    (PortType::U64, PortType::Bytes) => {
                        Some("Add u64_to_bytes() between them to convert.")
                    }
                    (PortType::Str, PortType::Bytes) => {
                        Some("A string cannot be used directly as bytes.")
                    }
                    (PortType::U64, PortType::Json) => {
                        Some("Add to_json() between them to wrap as JSON.")
                    }
                    (PortType::Str, PortType::Json) => {
                        Some("Add str_to_json() to parse the string as JSON.")
                    }
                    (PortType::Bytes, PortType::Str) => {
                        Some("Add to_hex() or to_base64() to convert bytes to string.")
                    }
                    (PortType::Bytes, PortType::U64) => {
                        Some("bytes cannot be converted directly to a u64.")
                    }
                    _ => None,
                };
                if let Some(hint) = suggestion {
                    write!(f, "  Hint: {hint}")?;
                }
                Ok(())
            }
            AssemblyError::DuplicateNode(name) => {
                write!(f, "duplicate node name: '{name}'\n\n")?;
                write!(f, "  Two nodes cannot share the same name.")
            }
            AssemblyError::CycleDetected => {
                write!(f, "cycle detected in DAG\n\n")?;
                writeln!(
                    f,
                    "  The graph contains a loop. Polydat graphs must be acyclic"
                )?;
                write!(f, "  (data flows in one direction only).")
            }
            AssemblyError::ArityMismatch {
                node_name,
                expected,
                got,
            } => {
                write!(f, "wrong number of inputs for {node_name}\n\n")?;
                writeln!(f, "  Expected {expected} input(s), but got {got}.")?;
                if *got < *expected {
                    write!(f, "  Connect more wires to this node's input ports.")
                } else {
                    write!(f, "  Disconnect extra wires from this node.")
                }
            }
            AssemblyError::ConstantFold(msg) => write!(
                f,
                "a value this program computes at build could not be computed: {msg}"
            ),
            AssemblyError::ConstInit {
                name,
                binding,
                reason,
            } => write!(
                f,
                "{} could not be computed when the kernel was initialized: {reason}",
                binding.describe(name)
            ),
            AssemblyError::OpenInputs(inputs) => {
                writeln!(
                    f,
                    "these inputs' types were inferred, not declared, and input variance \
                     is set to refuse them:"
                )?;
                for (name, ty) in inputs {
                    writeln!(f, "  {name} (inferred {ty})")?;
                }
                write!(
                    f,
                    "Declare each one's type (`extern name: <type>`), or set \
                     `input_variance` to `Warn` or `Info` to convert what is written to them."
                )
            }
            AssemblyError::InputDefault(error) => write!(f, "an input's default: {error}"),
            AssemblyError::TypedCoordinates(inputs) => {
                writeln!(
                    f,
                    "these inputs are coordinates and are declared with a type that is neither \
                     u64 nor a register type, and a coordinate is a u64 or a register word:"
                )?;
                for (name, ty) in inputs {
                    writeln!(f, "  {name} (declared `{}`)", ty.to_keyword())?;
                }
                write!(
                    f,
                    "A coordinate is positioned with `put_coordinates` and never varies in type. \
                     Declare it `input name: u64` and convert it in the program (or with a \
                     register type, `reg128` or a `reg_*` view, for a 128-bit word), or, for a \
                     value of another type that the host writes by name with `set_input`, \
                     declare an extern: `extern name: <type>`, or `extern name: dyn` where \
                     the type may vary."
                )
            }
            AssemblyError::NativeCone { cone, reason } => write!(
                f,
                "native code generation failed for cone {cone} under JitMode::Force: {reason}"
            ),
            AssemblyError::Other(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for AssemblyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AssemblyError::InputDefault(e) => Some(e),
            _ => None,
        }
    }
}

/// The dataset forms every named output of `resolved` can depend on
/// ([`crate::kernel::PolydatProgram::dataset_sources`]), for a compiled
/// kernel to answer as the interpreter does. A program with no `forms`
/// or `fragment` wire has nothing to find and is not walked.
fn dataset_sources_of_outputs(
    resolved: &ResolvedDag,
) -> HashMap<String, crate::kernel::DatasetSources> {
    let carries_datasets = |typ: PortType| matches!(typ, PortType::Forms | PortType::Fragment);
    let any = resolved.nodes.iter().any(|node| {
        node.meta()
            .outs
            .iter()
            .any(|port| carries_datasets(port.typ))
    }) || resolved
        .input_defs
        .iter()
        .any(|input| carries_datasets(input.port_type));
    resolved
        .output_map
        .iter()
        .map(|(name, (node, _))| {
            let sources = if any {
                crate::kernel::dataset_sources_of(
                    &resolved.nodes,
                    &resolved.wiring,
                    &resolved.input_defs,
                    *node,
                )
            } else {
                Default::default()
            };
            (name.clone(), sources)
        })
        .collect()
}

/// Where the `None` of each output port of a pure native program would
/// go ([`PortReach`](crate::compile::jit::PortReach)), for the nodes that
/// declare they may answer one ([`PolydatNode::may_answer_none`]) and
/// that a run runs (a compile-constant node is folded at build, and its
/// `None` refused there, `JitCore::fold_constants`).
///
/// A port is strict when it is an output something reads by name
/// ([`ResolvedDag::read_by_name`]: a host, a tool, a fold's rounds), or
/// a step reads it that does not take a `None`; it is a presence port
/// when every step that reads it is `has_value`, or `default_or` reading
/// it as its value where both of its wires and its output are one slot
/// of an immediate, the two readers a pure native step answers from a
/// presence slot (`build_jit_layout`); and it is unread otherwise. A
/// copy (`identity`, the `__port_` of a module's or a record's member)
/// hands its source on as it is: a port read by a copy reaches where the
/// copy's output does, and the copy reads its source's presence slot as
/// its own. A copy of one word of an immediate that is an output the
/// kernel lists, a host's to read, is checked: only a read of that output sees its source's
/// `None`, so the copy reads the presence and fails there, a unit of
/// its own that no other read runs (`jit::checked_copy`); a named
/// output that is no such copy is strict.
#[cfg(feature = "jit")]
struct PureNoneReach {
    /// Per node, its ports' reach.
    ports: Vec<Vec<crate::compile::jit::PortReach>>,
    /// Per node, whether it may answer `None` and is not
    /// compile-constant: the nodes whose reach a step is built from.
    answers: Vec<bool>,
    /// Per node, the name a host reads it by, for a copy of one word of
    /// an immediate that is an output the kernel lists
    /// ([`ResolvedDag::listed`]): its read is the one that sees its
    /// source's `None`, so it reads its source's presence and fails
    /// there alone (`jit::checked_copy`).
    checked: Vec<Option<String>>,
}

#[cfg(feature = "jit")]
impl PureNoneReach {
    #[inline(never)]
    fn of(resolved: &ResolvedDag) -> Self {
        use crate::compile::jit::PortReach;
        let constant = PolydatAssembler::constant_nodes(resolved);
        let count = resolved.nodes.len();
        // Per node and port, the steps that read it and at which wire.
        let mut readers: Vec<Vec<Vec<(usize, usize)>>> = resolved
            .nodes
            .iter()
            .map(|node| vec![Vec::new(); node.meta().outs.len()])
            .collect();
        for (reader, sources) in resolved.wiring.iter().enumerate() {
            for (i, source) in sources.iter().enumerate() {
                if let WireSource::NodeOutput(n, p) = source
                    && let Some(port) = readers.get_mut(*n).and_then(|ps| ps.get_mut(*p))
                {
                    port.push((reader, i));
                }
            }
        }
        let mut ports: Vec<Vec<PortReach>> = resolved
            .nodes
            .iter()
            .map(|node| vec![PortReach::Unread; node.meta().outs.len()])
            .collect();
        let mut checked: Vec<Option<String>> = vec![None; count];
        // The outputs a host reads, which a check may stand for; the
        // program's machinery reads the others (a fold's rounds read
        // `__fold_x`) as a step does.
        let listed: std::collections::HashSet<&str> =
            resolved.listed.iter().map(String::as_str).collect();
        let mut names: Vec<(&String, usize, usize)> = resolved
            .output_map
            .iter()
            .filter(|(name, _)| resolved.read_by_name(name))
            .map(|(name, &(n, p))| (name, n, p))
            .collect();
        // In name order, so the name a check reports is the same on
        // every build.
        names.sort();
        for (name, n, p) in names {
            let one_word = resolved.nodes[n].meta().outs.get(p).is_some_and(|o| {
                o.typ.slot_width() == 1 && o.typ.slot_color() != crate::ast::SlotColor::Ref2
            });
            let reach = if listed.contains(name.as_str())
                && Self::is_copy(resolved, n)
                && one_word
                && checked[n].is_none()
            {
                checked[n] = Some(name.clone());
                PortReach::Presence
            } else {
                PortReach::Strict
            };
            if let Some(port) = ports.get_mut(n).and_then(|ps| ps.get_mut(p)) {
                *port = match (*port, reach) {
                    (PortReach::Unread, r) => r,
                    _ => PortReach::Strict,
                };
            }
        }
        // A reader comes after what it reads, so a copy's reach is known
        // before its source's is taken from it.
        for n in (0..count).rev() {
            for p in 0..ports[n].len() {
                let mut reach = ports[n][p];
                for &(reader, i) in &readers[n][p] {
                    let by = if Self::is_copy(resolved, reader) {
                        ports[reader][0]
                    } else if i == 0 && Self::answers_from_presence(resolved, reader) {
                        PortReach::Presence
                    } else {
                        PortReach::Strict
                    };
                    reach = match (reach, by) {
                        (PortReach::Strict, _) | (_, PortReach::Strict) => PortReach::Strict,
                        (PortReach::Presence, _) | (_, PortReach::Presence) => PortReach::Presence,
                        _ => PortReach::Unread,
                    };
                }
                ports[n][p] = reach;
            }
        }
        let answers = (0..count)
            .map(|i| resolved.nodes[i].may_answer_none() && !constant[i])
            .collect();
        PureNoneReach {
            ports,
            answers,
            checked,
        }
    }

    /// Whether `node` is a copy of its one wire: `identity`, or a
    /// compiler's `__port_` passthrough.
    fn is_copy(resolved: &ResolvedDag, node: usize) -> bool {
        let meta = resolved.nodes[node].meta();
        (meta.name == "identity" || meta.name.starts_with("__port_"))
            && meta.outs.len() == 1
            && resolved.wiring[node].len() == 1
    }

    /// Whether `reader` is a node a pure native step answers from its
    /// first wire's presence slot: `has_value`, or `default_or` over one
    /// slot of an immediate.
    fn answers_from_presence(resolved: &ResolvedDag, reader: usize) -> bool {
        let meta = resolved.nodes[reader].meta();
        if meta.outs.len() != 1 {
            return false;
        }
        match meta.name.as_str() {
            "has_value" => resolved.wiring[reader].len() == 1,
            "default_or" => {
                let one_word = |t: PortType| {
                    t.slot_width() == 1 && t.slot_color() != crate::ast::SlotColor::Ref2
                };
                resolved.wiring[reader].len() == 2
                    && one_word(meta.outs[0].typ)
                    && wire_types_of(resolved, reader).into_iter().all(one_word)
            }
            _ => false,
        }
    }

    /// The reach of `node`'s ports, for a node that may answer `None`
    /// and is not compile-constant.
    fn of_node(&self, node: usize) -> Option<&[crate::compile::jit::PortReach]> {
        if *self.answers.get(node)? {
            Some(&self.ports[node])
        } else {
            None
        }
    }
}

/// The pure native step of `node`, a node that may answer `None` whose
/// ports reach where `ports` says ([`PureNoneReach`]), in place of
/// `op`, its lowering (`jit::presence_slot_call`): its members kit
/// where it has one; and where a port reaches a presence reader, its
/// kit that may answer `None` on every output, or, for a node lowered to
/// a dedicated operation that leaves on its `None`
/// (`JitOp::leaves_on_none`, a division), its `u64` form that says it,
/// called as a kit. `None` where the node has none of these, or no
/// port reaches a presence reader and it has no members kit: `op`
/// stays, failing on a `None` as before. `value_slots` is how many
/// output slots its ports span.
#[cfg(feature = "jit")]
#[inline(never)]
fn presence_step(
    node: &dyn PolydatNode,
    wire_types: &[PortType],
    op: &crate::compile::jit::JitOp,
    ports: &[crate::compile::jit::PortReach],
    value_slots: usize,
) -> Option<crate::compile::jit::JitOp> {
    use crate::compile::jit::{JitOp, PortReach, PortWords, PresenceSource};
    let pure = crate::compile::select::Engine::PureNative(Provenance::Auto);
    let presence = ports.contains(&PortReach::Presence);
    let source = match (node.compiled_slot_members(wire_types, pure), op) {
        (Some(members), JitOp::SlotCall { .. }) => PresenceSource::Members(members),
        (None, JitOp::SlotCall { kit, .. }) if presence && kit.kit.op.may_answer_none() => {
            PresenceSource::Whole(std::sync::Arc::clone(&kit.kit))
        }
        (None, op) if presence && op.leaves_on_none() => {
            let maybe = node.compiled_u64_maybe()?;
            PresenceSource::Whole(std::sync::Arc::new(
                crate::ast::CompiledSlotKit::may_answer_none(Vec::new(), move |ins, outs, _| {
                    maybe(ins, outs)
                }),
            ))
        }
        _ => return None,
    };
    let scratch = match &source {
        PresenceSource::Members(members) => &members.scratch,
        PresenceSource::Whole(kit) => &kit.scratch,
    };
    // Each port's slots, and for a pair the kit's entry it names: the
    // kit's publishing entries pair with its `Ref2` ports in port order
    // (`scratch_pairs`).
    let mut publishing = scratch
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            !matches!(
                e,
                crate::ast::ScratchElem::Slots
                    | crate::ast::ScratchElem::Kernels
                    | crate::ast::ScratchElem::State
                    | crate::ast::ScratchElem::Late
            )
        })
        .map(|(k, _)| k);
    let meta = node.meta();
    let mut offset = 0;
    let words: Vec<PortWords> = meta
        .outs
        .iter()
        .map(|o| {
            let width = o.typ.slot_width();
            let at = offset;
            offset += width;
            if o.typ.slot_color() == crate::ast::SlotColor::Ref2 {
                PortWords::Pair {
                    offset: at,
                    entry: publishing.next(),
                }
            } else {
                PortWords::Immediate { offset: at, width }
            }
        })
        .collect();
    if offset != value_slots {
        return None;
    }
    let names: Vec<&str> = meta.outs.iter().map(|o| o.name.as_str()).collect();
    crate::compile::jit::presence_slot_call(
        source,
        &meta.name,
        &names,
        value_slots,
        words,
        ports.to_vec(),
    )
}

/// For a pure native kernel: a copy for each listed output that is a
/// port of a node that may answer `None` and that only `has_value`, and
/// `default_or` as its value, read besides the host, as `a` is in `a := vec_at_i32(v, i)` and
/// `d := default_or(a, 0)`. The output is read by the copy from then on,
/// so the host's read of it is the copy's, which reads the port's
/// presence and fails there alone, and the port's other readers take
/// its `None` from its presence slot ([`PureNoneReach`]). Without the
/// copy the name would make the port strict, and `d` would fail where
/// `a` is `None`. A port of one word of an immediate only, of a node a
/// run runs; every other output stays as it is, so a program with no
/// such output is built as before.
#[cfg(feature = "jit")]
#[inline(never)]
fn copy_checked_outputs(resolved: &mut ResolvedDag) {
    let constant = PolydatAssembler::constant_nodes(resolved);
    let listed: std::collections::HashSet<String> = resolved.listed.iter().cloned().collect();
    // Whether some step reads the port and each that does is a presence
    // reader reading it as its first wire: otherwise the port stays
    // strict, and keeps its name, which a failure there is reported by.
    let read_by_presence = |resolved: &ResolvedDag, n: usize, p: usize| {
        let mut reads = resolved
            .wiring
            .iter()
            .enumerate()
            .flat_map(|(reader, sources)| {
                sources.iter().enumerate().filter_map(move |(i, s)| {
                    matches!(s, WireSource::NodeOutput(m, q) if *m == n && *q == p)
                        .then_some((reader, i))
                })
            })
            .peekable();
        reads.peek().is_some()
            && reads
                .all(|(reader, i)| i == 0 && PureNoneReach::answers_from_presence(resolved, reader))
    };
    let mut names: Vec<(String, usize, usize)> = resolved
        .output_map
        .iter()
        .filter(|(name, _)| listed.contains(*name))
        .map(|(name, &(n, p))| (name.clone(), n, p))
        .filter(|&(_, n, p)| {
            let node = &resolved.nodes[n];
            let one_word = node.meta().outs.get(p).is_some_and(|o| {
                o.typ.slot_width() == 1 && o.typ.slot_color() != crate::ast::SlotColor::Ref2
            });
            node.may_answer_none()
                && !constant[n]
                && one_word
                && !PureNoneReach::is_copy(resolved, n)
        })
        .collect();
    names.sort();
    for (name, n, p) in names {
        if !read_by_presence(resolved, n, p) {
            continue;
        }
        let ty = resolved.nodes[n].meta().outs[p].typ;
        let copy = resolved.nodes.len();
        resolved
            .nodes
            .push(Box::new(crate::library::identity::Identity::new(ty)));
        resolved.wiring.push(vec![WireSource::NodeOutput(n, p)]);
        if !resolved.not_native.is_empty() {
            resolved.not_native.push(None);
        }
        if !resolved.ranks.is_empty() {
            resolved.ranks.push(vec![copy].into_boxed_slice());
        }
        resolved.output_map.insert(name, (copy, 0));
    }
}

/// Validated, topologically sorted intermediate form.
pub(crate) struct ResolvedDag {
    /// Nodes in topological order.
    pub(crate) nodes: Vec<Box<dyn PolydatNode>>,
    /// Per-node wiring (in topological order).
    pub(crate) wiring: Vec<Vec<WireSource>>,
    /// All input definitions (coordinates + captures).
    pub(crate) input_defs: Vec<crate::kernel::InputDef>,
    /// Number of coordinate inputs.
    pub(crate) coord_count: usize,
    /// Output name → (node_index_in_sorted, output_port_index).
    pub(crate) output_map: HashMap<String, (usize, usize)>,
    /// Output names in declaration order.
    pub(crate) output_order: Vec<String>,
    /// Source text for diagnostics.
    pub(crate) source: String,
    /// Diagnostic context.
    pub(crate) context: String,
    /// Output binding modifiers.
    pub(crate) output_modifiers: HashMap<String, crate::dsl::ast::BindingModifier>,
    /// Names declared with `const` (evaluation_model.md §"Const Binding
    /// Contract").
    pub(crate) const_outputs: std::collections::HashSet<String>,
    /// The const bindings a kernel initializes, in dependency order.
    pub(crate) const_inits: Vec<crate::kernel::ConstInit>,
    /// The cursors the program declares.
    pub(crate) cursor_schemas: Vec<crate::iteration::source::SourceSchema>,
    /// The compile ledger every program built from this graph records in.
    pub(crate) ledger: std::sync::Arc<crate::kernel::CompileLedger>,
    /// The resource scope of the tree every program built from this
    /// graph belongs to.
    pub(crate) resources: crate::resource::ResourceScope,
    /// Per node, why the cone extractor left it out of a native cone;
    /// `None` for a cone. Empty until the extractor has run.
    pub(crate) not_native: Vec<Option<crate::NotNative>>,
    /// Per node, the positions in the program's canonical order (the
    /// assembler's topological order) of the nodes it stands for: its
    /// own, or a native cone's members', in member order. Empty when
    /// every node is its own position, as it is until the cone
    /// extractor reorders the graph. What a read with two failures
    /// reports the first of (engines.md §3.4).
    pub(crate) ranks: Vec<Box<[usize]>>,
    /// The fold record of the source this graph was assembled from,
    /// where the source keeps one (engines.md §3.1).
    pub(crate) folds: Option<std::sync::Arc<crate::kernel::FoldRecord>>,
    /// Per output, the node that computes it as a failure names it
    /// ([`FailureLabels`]).
    pub(crate) labels: FailureLabels,
    /// The outputs a kernel lists, in declaration order
    /// ([`listed_outputs`]).
    pub(crate) listed: ListedOutputs,
    /// The outputs a module body binds, named under the prefix it was
    /// inlined under (`__m_0_y`,
    /// [`PolydatAssembler::mark_module_prefix`]). A host reads a module
    /// through the outputs its call binds, never these, so a pure
    /// native step's `None` does not fail for one of them alone
    /// ([`PureNoneReach`]).
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) module_bindings: std::sync::Arc<std::collections::HashSet<String>>,
}

/// The outputs a kernel lists
/// ([`Kernel::output_names`](crate::kernel::Kernel::output_names)), in
/// declaration order: those the program wrote, each binding, each
/// record's member, each input and tile, and none the compiler made for a
/// part of an expression (`r__anon_0`), a module's body (`__m_0_y`) or a
/// node of its own (`__fold_arg_0`), nor any a tool added to the program
/// it runs (`__emit`). Every output is still read by name.
pub(crate) type ListedOutputs = std::sync::Arc<[String]>;

/// The outputs of `order` a kernel lists ([`ListedOutputs`]): each whose
/// name the program could have written
/// ([`is_written_name`](crate::kernel::is_written_name)), and each of
/// `written`, which the program wrote under a name that reads as the
/// compiler's, but none of `tool`, which a tool added to the program it
/// runs.
fn listed_outputs(
    order: &[String],
    written: &std::collections::HashSet<String>,
    tool: &std::collections::HashSet<String>,
) -> ListedOutputs {
    order
        .iter()
        .filter(|n| !tool.contains(*n))
        .filter(|n| crate::kernel::is_written_name(n) || written.contains(*n))
        .cloned()
        .collect()
}

/// What the program wrote for each node, by the name of each output it
/// computes: the text a run-time failure names the node by on every
/// engine (engines.md §3.4), as a build refusal names it
/// ([`PolydatAssembler::label_call`]): `'checked' (assert_in_range)`,
/// `` `assert_in_range(…)` at line 2, col 10 ``, or "a `to_f64` the
/// compiler placed". Keyed by output name, which every engine and every
/// rewrite of the graph keeps, where a node's index is not kept.
pub(crate) type FailureLabels = std::sync::Arc<HashMap<String, String>>;
impl ResolvedDag {
    /// Whether the output `name` is one something reads by its name: a
    /// host, a tool, or the program's own machinery (a fold's rounds read
    /// `__fold_out_0`). A part of an expression the compiler names
    /// (`q__anon_0`) and a module body's own binding (`__m_0_y`,
    /// [`Self::module_bindings`]) are read through the wires of what
    /// reads them, never by name: a host reads a module through the
    /// outputs its call binds.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    pub(crate) fn read_by_name(&self, name: &str) -> bool {
        !name.contains("__anon_") && !self.module_bindings.contains(name)
    }

    /// Coordinate input names (for P2/P3 kernels that use positional u64 buffers).
    fn input_names(&self) -> Vec<String> {
        self.input_defs[..self.coord_count]
            .iter()
            .map(|d| d.name.clone())
            .collect()
    }

    /// The digest of this graph's identity (scope_model.md §8), taken
    /// before any engine folds or fuses it, so every engine's kernel
    /// reports the same canonical hash.
    pub(crate) fn graph_identity(&self) -> [u8; 32] {
        self.identity().digest()
    }

    /// The part of this graph its identity covers.
    fn identity(&self) -> crate::kernel::IdentityGraph<'_> {
        crate::kernel::IdentityGraph {
            nodes: &self.nodes,
            wiring: &self.wiring,
            input_defs: &self.input_defs,
            outputs: self
                .output_map
                .iter()
                .map(|(n, &(ni, pi))| (n.as_str(), ni, pi))
                .collect(),
            output_modifiers: &self.output_modifiers,
            const_outputs: &self.const_outputs,
        }
    }

    /// This graph's compile-constant nodes as a compiled build folds and
    /// seeds them ([`FoldSites`](crate::compile::fold::FoldSites)): each
    /// node's wiring, each output port's first slot and type in the
    /// compiled layout, and, when the source it was assembled from keeps
    /// a fold record, the record and each node's name in it, from the
    /// graph as resolved.
    pub(crate) fn fold_sites(&self) -> crate::compile::fold::FoldSites {
        let record = self.folds.clone().filter(|f| f.keeps());
        let classes = PolydatProgram::classify_lifecycle(
            &self.nodes,
            &self.wiring,
            &self.input_defs,
            &self.output_map,
            &self.output_modifiers,
        );
        let constant: Vec<bool> = classes
            .lifecycle
            .iter()
            .map(|lc| *lc == crate::kernel::EvalLifecycle::CompileConst)
            .collect();
        let keys = record
            .as_ref()
            .map(|_| self.identity().fold_keys(&constant));
        let layout = slot_layout(self);
        crate::compile::fold::FoldSites::new(record, &constant, keys, &self.wiring, |node| {
            self.nodes[node]
                .meta()
                .outs
                .iter()
                .enumerate()
                .map(|(port, out)| (layout.port_offsets[node][port], out.typ))
                .collect()
        })
    }
}

/// Per-port slot layout for compiled kernels
/// (type_system_alignment.md §6). Each port occupies
/// `PortType::slot_width()` consecutive buffer slots: an immediate
/// is one slot; a 128-bit value or a `Ref2` pair is two.
struct SlotLayout {
    /// Per kernel input: first slot index.
    input_starts: Vec<usize>,
    /// Total slots occupied by kernel inputs.
    coord_slots: usize,
    /// Per node, per output port: first slot index.
    port_offsets: Vec<Vec<usize>>,
    /// Total buffer length.
    total_slots: usize,
}

fn slot_layout(resolved: &ResolvedDag) -> SlotLayout {
    let mut input_starts = Vec::with_capacity(resolved.coord_count);
    let mut next = 0usize;
    for d in &resolved.input_defs {
        input_starts.push(next);
        next += d.port_type.slot_width();
    }
    let coord_slots = next;
    let mut port_offsets: Vec<Vec<usize>> = Vec::with_capacity(resolved.nodes.len());
    for node in &resolved.nodes {
        let mut po = Vec::with_capacity(node.meta().outs.len());
        for out in &node.meta().outs {
            po.push(next);
            next += out.typ.slot_width();
        }
        port_offsets.push(po);
    }
    SlotLayout {
        input_starts,
        coord_slots,
        port_offsets,
        total_slots: next,
    }
}

/// Whether a value of the integer or `bool` type `from` is the same
/// word in the carrier of `to` for every value `from` holds: both are
/// integers or `bool`s of at most 64 bits, and every value of `from` is
/// one of `to`. An unsigned carrier is zero-extended and a signed one
/// sign-extended, so a value both hold has one word in either, and
/// `false`/`true` are the words `0` and `1` (type_system.md §1.1,
/// §1.4).
pub(crate) fn is_word_widening(from: PortType, to: PortType) -> bool {
    fn range(t: PortType) -> Option<(i128, i128)> {
        Some(match t {
            PortType::Bool => (0, 1),
            PortType::U8 => (0, u8::MAX.into()),
            PortType::U16 => (0, u16::MAX.into()),
            PortType::U32 => (0, u32::MAX.into()),
            PortType::U64 => (0, u64::MAX.into()),
            PortType::I8 => (i8::MIN.into(), i8::MAX.into()),
            PortType::I16 => (i16::MIN.into(), i16::MAX.into()),
            PortType::I32 => (i32::MIN.into(), i32::MAX.into()),
            PortType::I64 => (i64::MIN.into(), i64::MAX.into()),
            _ => return None,
        })
    }
    match (range(from), range(to)) {
        (Some((fmin, fmax)), Some((tmin, tmax))) => tmin <= fmin && fmax <= tmax,
        _ => false,
    }
}

/// The type `port` reads a wire of type `wire` as: the port's own type
/// when the wire reaches it through a free widening, and the wire's
/// type otherwise.
///
/// A widening between two types whose carrier word is the same for
/// every value of the source ([`is_word_widening`]) is no node: the
/// assembler wires the consumer to the producer's output itself, and
/// the consumer reads the producer's slot as a value of its own port's
/// type (type_system.md §6.1). A port that takes the wire as it is
/// (`Port::accepts_any_type`) reads the wire's own type.
#[inline]
pub(crate) fn read_type(wire: PortType, port: &crate::ast::Port) -> PortType {
    widened_read(wire, port).unwrap_or(wire)
}

/// The type `port` widens a wire of type `wire` to, when the wire
/// reaches it through a free widening (see [`read_type`]); `None` when
/// the port reads the wire as it is.
#[inline]
pub(crate) fn widened_read(wire: PortType, port: &crate::ast::Port) -> Option<PortType> {
    (!port.accepts_any_type && wire != port.typ && is_word_widening(wire, port.typ))
        .then_some(port.typ)
}

/// A value of a word-widened wire as the port it widens into reads it
/// (see [`read_type`]): the same number, in the `Value` carrier of
/// `to`. A `bool` is `0` or `1`, a value in the unsigned carrier read
/// by a signed port is the signed carrier of the same number, and
/// `None`, or a value already in the carrier of `to`, is itself. This
/// is what the catalog's widening node would have answered, without
/// the node.
pub(crate) fn widen_word(value: Value, to: PortType) -> Value {
    let signed = matches!(
        to,
        PortType::I8 | PortType::I16 | PortType::I32 | PortType::I64
    );
    match value {
        Value::Bool(b) if signed => Value::I64(i64::from(b)),
        Value::Bool(b) => Value::U64(u64::from(b)),
        Value::U64(n) if signed => Value::I64(n as i64),
        other => other,
    }
}

/// Whether a free widening from `from` to `to` changes the `Value`
/// carrier: a `bool` becomes an integer, and a value in the unsigned
/// carrier is read by a signed port. Between two unsigned types, or two
/// signed ones, the `Value` is already the target's ([`widen_word`]).
pub(crate) fn changes_carrier(from: PortType, to: PortType) -> bool {
    let signed = |t: PortType| {
        matches!(
            t,
            PortType::I8 | PortType::I16 | PortType::I32 | PortType::I64
        )
    };
    from == PortType::Bool || (!signed(from) && signed(to))
}

/// The values `node` reads, given each wire's value and type in port
/// order: each as it is, or widened where the wire reaches its port
/// through a free widening ([`read_type`], [`widen_word`]). How a path
/// that evaluates a node over `Value`s off the per-cycle path gathers
/// its inputs.
pub(crate) fn read_values(
    node: &dyn PolydatNode,
    wires: impl IntoIterator<Item = (Value, PortType)>,
) -> Vec<Value> {
    let meta = node.meta();
    let ports = meta.wire_inputs();
    wires
        .into_iter()
        .enumerate()
        .map(
            |(k, (value, wire))| match ports.get(k).and_then(|p| widened_read(wire, p)) {
                Some(to) => widen_word(value, to),
                None => value,
            },
        )
        .collect()
}

/// The widenings of [`read_type`] among the wires of each node whose
/// `Value` carrier changes ([`changes_carrier`]), as `(port, type the
/// port reads its wire as)`: what a path that gathers a node's inputs as
/// `Value`s converts, since a `Value::Bool` is not the `Value` of an
/// integer. A widening whose source and target share a carrier, such as
/// `u8` to `u64`, needs nothing and is left out. `input_types` are the
/// graph's input slot types.
pub(crate) fn widened_reads_of(
    nodes: &[Box<dyn PolydatNode>],
    wiring: &[Vec<WireSource>],
    input_types: impl Fn(usize) -> Option<PortType>,
) -> Vec<Box<[(usize, PortType)]>> {
    nodes
        .iter()
        .zip(wiring)
        .map(|(node, wires)| {
            let meta = node.meta();
            let ports = meta.wire_inputs();
            wires
                .iter()
                .enumerate()
                .filter_map(|(k, src)| {
                    let wire = match src {
                        WireSource::Input(i) => input_types(*i)?,
                        WireSource::NodeOutput(j, p) => nodes.get(*j)?.meta().outs.get(*p)?.typ,
                    };
                    let to = widened_read(wire, ports.get(k)?)?;
                    changes_carrier(wire, to).then_some((k, to))
                })
                .collect()
        })
        .collect()
}

/// Compiled-op selection for one node: a copy step inline, then the
/// pure-scalar `compiled_u64` (cheapest dispatch), then the slot kit
/// for every other shape (type_system_alignment.md §4,
/// compiled_handles.md §3), else `None` → typed-eval
/// fallback. `wire_types` is the type of each wire input.
pub(crate) fn node_step_op(
    node: &dyn crate::ast::PolydatNode,
    wire_types: &[PortType],
) -> Option<(
    crate::compile::closures::StepOp,
    Vec<crate::ast::ScratchElem>,
)> {
    // A plain copy (`identity`, a `__port_` passthrough): an inline
    // slot copy of an immediate; a `Ref2` value is copied into the
    // step's own scratch, since a pair is never forwarded (axiom S3).
    let meta = node.meta();
    // The catalog's widening between two integer kinds whose carrier
    // word is the same for every value the source holds (`bool` to any
    // integer, `u8` to `u64`, `u32` to `i64`): a copy of the word. The
    // assembler wires such a widening as no node (`read_type`), so this
    // is a node a program names itself, as `x as u64` and a typed tile
    // hole do.
    if let ([crate::ast::Slot::Wire(input)], [output]) = (meta.ins.as_slice(), meta.outs.as_slice())
        && is_word_widening(input.typ, output.typ)
        && auto_adapter(input.typ, output.typ).is_some_and(|a| a.meta().name == meta.name)
    {
        return Some((crate::compile::closures::StepOp::Copy, Vec::new()));
    }
    if (meta.name == "identity" || meta.name.starts_with("__port_")) && meta.outs.len() == 1 {
        return Some(match meta.outs[0].typ.slot_color() {
            crate::ast::SlotColor::Ref2 => {
                let kit = ref_copy_kit(meta.outs[0].typ)?;
                (
                    crate::compile::closures::StepOp::of_kit(kit.op),
                    kit.scratch,
                )
            }
            _ => (crate::compile::closures::StepOp::Copy, Vec::new()),
        });
    }
    // `default_or(value, fallback)` and `has_value(value)`, as native
    // code lowers them: a step's op runs only over present inputs (a
    // `None` input takes the node's typed path, since both take one),
    // so `default_or` is its value, copied as `identity` copies it, and
    // `has_value` is `true`.
    if meta.name == "default_or" && meta.outs.len() == 1 {
        return Some(match meta.outs[0].typ.slot_color() {
            crate::ast::SlotColor::Ref2 => {
                let kit = ref_copy_kit(meta.outs[0].typ)?;
                (
                    crate::compile::closures::StepOp::of_kit(kit.op),
                    kit.scratch,
                )
            }
            _ => (crate::compile::closures::StepOp::Copy, Vec::new()),
        });
    }
    if meta.name == "has_value" && meta.outs.len() == 1 {
        return Some((
            crate::compile::closures::StepOp::u64(Box::new(|_: &[u64], out: &mut [u64]| {
                out[0] = 1;
            })),
            Vec::new(),
        ));
    }
    if let Some(op) = node.compiled_u64() {
        return Some((crate::compile::closures::StepOp::u64(op), Vec::new()));
    }
    if let Some(op) = node.compiled_u64_maybe() {
        return Some((crate::compile::closures::StepOp::u64_maybe(op), Vec::new()));
    }
    node.compiled_slot(
        wire_types,
        crate::compile::select::Engine::Closures(crate::compile::select::Provenance::Auto),
    )
    .map(|kit| {
        // A kit that may answer `None` is one form of a node that says
        // it may (`node_forms_agree`, which `add_node` checks for the
        // forms that need no wire types).
        debug_assert!(
            !kit.op.may_answer_none() || node.may_answer_none(),
            "node '{}': its slot kit may answer None and `may_answer_none` says it never does",
            node.meta().name
        );
        (
            crate::compile::closures::StepOp::of_kit(kit.op),
            kit.scratch,
        )
    })
}

/// Axiom S9(a): the `(first slot, scratch index)` pairs of a step's
/// scratch-backed `Ref2` outputs. A kit's scratch entries pair with
/// the step's `Ref2` output ports in port order, skipping the entries
/// that publish no pair (a native cone's slot buffer, a render's body
/// kernels, a node's own state, a late node's binding); a `Ref2`
/// output beyond the kit's publishing entries is not scratch-backed (a
/// pair into interned bytes) and is validated by nothing. `base` is the index of the kit's first entry in the
/// kernel's scratch. A kit with more publishing entries than the step
/// has `Ref2` outputs is a macro or builder bug, caught at
/// construction (axiom S3).
pub(crate) fn scratch_pairs(
    name: &str,
    ref_starts: &[usize],
    scratch: &[crate::ast::ScratchElem],
    base: usize,
) -> Vec<(usize, usize)> {
    use crate::ast::ScratchElem;
    let publishing: Vec<usize> = scratch
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            !matches!(
                e,
                ScratchElem::Slots | ScratchElem::Kernels | ScratchElem::State | ScratchElem::Late
            )
        })
        .map(|(k, _)| base + k)
        .collect();
    assert!(
        publishing.len() <= ref_starts.len(),
        "slot-op step '{name}' declares {} publishing scratch entries for {} Ref output ports",
        publishing.len(),
        ref_starts.len()
    );
    ref_starts.iter().copied().zip(publishing).collect()
}

/// Whether node `node_idx` is a `__port_` passthrough of a by-reference
/// extern, which pure native code forwards rather than copies: its one
/// wire is an input, so no step writes the slots it reads, only the
/// kernel's extern table (a write, a cell's refresh, initialization),
/// whose stored value owns the pair (compiled_handles.md §3). The
/// pair is valid until that extern is written again, and a write makes
/// every step that reads the extern, the port among them, run before
/// anything reads it, so the forwarded pair lives as long as a copy's
/// would, without the copy, and native code that forwards it calls
/// nothing.
#[cfg(feature = "jit")]
fn forwards_extern_pair(resolved: &ResolvedDag, node_idx: usize) -> bool {
    let meta = resolved.nodes[node_idx].meta();
    meta.name.starts_with("__port_")
        && meta.outs.len() == 1
        && meta.outs[0].typ.slot_color() == crate::ast::SlotColor::Ref2
        && matches!(
            resolved.wiring[node_idx].as_slice(),
            [crate::kernel::WireSource::Input(_)]
        )
}

/// How a `fold`'s body is run as rounds over its slots
/// ([`Assembler::set_rounds`], comprehension_forms.md §9.5.5): by the
/// body's port names, which the build resolves to slots.
#[derive(Clone, Debug, Default)]
// Read by the pure native build alone, which a build without native
// code has not.
#[cfg_attr(not(feature = "jit"), allow(dead_code))]
pub(crate) struct RoundsSpec {
    /// The outputs a round reads after it, the accumulator's members,
    /// each with the number of slots it spans: one for a 64-bit
    /// carrier, two for a string's pair.
    pub(crate) reads: Vec<(String, usize)>,
    /// For a fold of one element, the input its value is written to: a
    /// range's rounds then run in one loop of native code.
    pub(crate) element: Option<String>,
    /// For such a fold, each accumulator member as `(output, input)`:
    /// the output a round answers it in and the input the next round
    /// reads it from.
    pub(crate) carry: Vec<(String, String)>,
}

/// The compiled form of a copy of a `Ref2` value (`identity`, the
/// compiler's `__port_<name>` passthrough, a type assertion): the pair
/// is never forwarded (axiom S3), so the elements are copied into this
/// step's own scratch entry and its pair is published. `None` for an
/// immediate color, which is copied inline.
pub(crate) fn ref_copy_kit(ty: PortType) -> Option<crate::ast::CompiledSlotKit> {
    let elem = ty.scratch_elem()?;
    Some(crate::ast::CompiledSlotKit::new(
        vec![elem],
        move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [crate::ast::ScratchBuf]| {
            // SAFETY: the pair was published by the producing step into
            // storage alive until it reruns (axioms S3, S4), and the
            // layout typed it as the entry's element.
            let (ptr, len) = unsafe { copy_ref_into(&mut scratch[0], inputs[0], inputs[1]) };
            outputs[0] = ptr;
            outputs[1] = len;
        },
    ))
}

/// Copy the value a producer published as the pair `(ptr, len)` into
/// `entry`, a step's own scratch entry, and answer the entry's pair to
/// publish (axiom S3): the elements of a list, a string or a byte
/// string into the entry's buffer, which keeps its capacity, so a copy
/// no longer than one before allocates nothing; a list of strings as
/// each string's `Arc`, and a value held by reference as its clone, no
/// string or value copied.
///
/// # Safety
///
/// `(ptr, len)` is a pair a step published for a value of the entry's
/// element type, into storage alive for the call (axioms S3, S4).
#[inline]
pub(crate) unsafe fn copy_ref_into(
    entry: &mut crate::ast::ScratchBuf,
    ptr: u64,
    len: u64,
) -> (u64, u64) {
    use crate::ast::ScratchBuf;
    let (p, n) = (ptr as usize, len as usize);
    macro_rules! copy_into {
        ($v:expr, $t:ty) => {{
            $v.clear();
            // SAFETY: the caller's contract: the pair names `n`
            // elements of `$t` alive for the call.
            $v.extend_from_slice(unsafe { std::slice::from_raw_parts(p as *const $t, n) });
        }};
    }
    match entry {
        ScratchBuf::Str(v) | ScratchBuf::Bytes(v) => copy_into!(v, u8),
        ScratchBuf::F32(v) => copy_into!(v, f32),
        ScratchBuf::F64(v) => copy_into!(v, f64),
        ScratchBuf::F16(v) => copy_into!(v, half::f16),
        ScratchBuf::I8(v) => copy_into!(v, i8),
        ScratchBuf::I16(v) => copy_into!(v, i16),
        ScratchBuf::I32(v) => copy_into!(v, i32),
        ScratchBuf::I64(v) => copy_into!(v, i64),
        ScratchBuf::U64(v) => copy_into!(v, u64),
        ScratchBuf::Bool(v) => copy_into!(v, bool),
        // The elements are shared strings: each is cloned as its `Arc`,
        // no string copied.
        ScratchBuf::VecStr(v) => copy_into!(v, std::sync::Arc<str>),
        ScratchBuf::Value(v) => {
            v.clear();
            if n > 0 {
                // SAFETY: the caller's contract; a value pair names one
                // `Value`.
                v.push(unsafe { (*(p as *const crate::ast::Value)).clone() });
            }
        }
        ScratchBuf::Slots(_)
        | ScratchBuf::Kernels(_)
        | ScratchBuf::State(_)
        | ScratchBuf::Late(_) => {
            unreachable!("a copy owns only a value entry")
        }
    }
    entry.ptr_len()
}

/// The string a producer published as the pair `(ptr, len)`, borrowed
/// for the call: what a step that copies strings into its own scratch
/// reads them from (`derive_support::list_of_slot_kit` over `vec_str`).
///
/// # Safety
///
/// `(ptr, len)` is a pair a step published for a string, UTF-8 bytes
/// in storage alive for the call (axioms S3, S4).
#[inline]
pub(crate) unsafe fn str_of_pair<'a>(ptr: u64, len: u64) -> &'a str {
    // SAFETY: the caller's contract: the pair names `len` bytes of a
    // `str` alive for the call.
    unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(
            ptr as usize as *const u8,
            len as usize,
        ))
    }
}

/// The size in bytes of one element of the list `entry` holds, for a
/// step that reads a run of a producer's elements from inside its pair
/// (`derive_support::sub_list_slot_kit`); `None` for an entry that
/// holds no list.
pub(crate) fn list_elem_size(entry: &crate::ast::ScratchBuf) -> Option<usize> {
    use crate::ast::ScratchBuf;
    Some(match entry {
        ScratchBuf::F32(_) => std::mem::size_of::<f32>(),
        ScratchBuf::F64(_) => std::mem::size_of::<f64>(),
        ScratchBuf::F16(_) => std::mem::size_of::<half::f16>(),
        ScratchBuf::I8(_) => std::mem::size_of::<i8>(),
        ScratchBuf::I16(_) => std::mem::size_of::<i16>(),
        ScratchBuf::I32(_) => std::mem::size_of::<i32>(),
        ScratchBuf::I64(_) => std::mem::size_of::<i64>(),
        ScratchBuf::U64(_) => std::mem::size_of::<u64>(),
        ScratchBuf::Bool(_) => std::mem::size_of::<bool>(),
        ScratchBuf::VecStr(_) => std::mem::size_of::<std::sync::Arc<str>>(),
        _ => return None,
    })
}

/// The compiled form of `identity`, synthesized by the builder: a slot
/// copy, for every port color except `Ref2`, which
/// [`ref_copy_kit`] carries. The node itself is polymorphic over
/// `Value` and so has no kit of its own; the builder knows the
/// resolved port type and can supply one.
pub(crate) fn identity_op(node: &dyn crate::ast::PolydatNode) -> Option<crate::ast::CompiledU64Op> {
    let meta = node.meta();
    if meta.name != "identity" || meta.outs.len() != 1 {
        return None;
    }
    if meta.outs[0].typ.slot_color() == crate::ast::SlotColor::Ref2 {
        return None;
    }
    Some(Box::new(|inputs: &[u64], outputs: &mut [u64]| {
        outputs.copy_from_slice(inputs)
    }))
}

impl SlotLayout {
    /// Flattened input slot list for one node: every wire source
    /// contributes its full width, in port order.
    fn input_slots(&self, resolved: &ResolvedDag, node_idx: usize) -> Vec<usize> {
        let mut slots = Vec::new();
        for source in &resolved.wiring[node_idx] {
            let (start, w) = match source {
                WireSource::Input(c) => (
                    self.input_starts.get(*c).copied().unwrap_or(*c),
                    resolved
                        .input_defs
                        .get(*c)
                        .map(|d| d.port_type.slot_width())
                        .unwrap_or(1),
                ),
                WireSource::NodeOutput(u, p) => (
                    self.port_offsets[*u][*p],
                    resolved.nodes[*u].meta().outs[*p].typ.slot_width(),
                ),
            };
            slots.extend(start..start + w);
        }
        slots
    }

    /// Flattened output slot list for one node.
    fn output_slots(&self, resolved: &ResolvedDag, node_idx: usize) -> Vec<usize> {
        let mut slots = Vec::new();
        for (p, out) in resolved.nodes[node_idx].meta().outs.iter().enumerate() {
            let start = self.port_offsets[node_idx][p];
            slots.extend(start..start + out.typ.slot_width());
        }
        slots
    }

    /// Output name → first slot of the named port.
    fn named_outputs(&self, resolved: &ResolvedDag) -> HashMap<String, usize> {
        resolved
            .output_map
            .iter()
            .map(|(name, (n, p))| (name.clone(), self.port_offsets[*n][*p]))
            .collect()
    }

    /// Axiom S2: per-slot mask of the slots raw readers must refuse,
    /// over the whole buffer — kernel inputs and node outputs alike.
    /// Both slots of a Ref pair are masked, since their bits are an
    /// address and a length rather than a value; only a typed accessor
    /// or a boundary decode may read them.
    fn ref_slot_mask(&self, resolved: &ResolvedDag) -> Vec<bool> {
        use crate::ast::SlotColor;
        let mut mask = vec![false; self.total_slots];
        let mut mark = |start: usize, color: SlotColor| match color {
            SlotColor::Ref2 => {
                mask[start] = true;
                mask[start + 1] = true;
            }
            SlotColor::Imm1 | SlotColor::Imm2 => {}
        };
        for (i, d) in resolved.input_defs.iter().enumerate() {
            mark(self.input_starts[i], d.port_type.slot_color());
        }
        for (n, node) in resolved.nodes.iter().enumerate() {
            for (p, out) in node.meta().outs.iter().enumerate() {
                mark(self.port_offsets[n][p], out.typ.slot_color());
            }
        }
        mask
    }

    /// First slot of each Ref2-colored output port of one node,
    /// in port order — pairs with the node's `CompiledSlotKit`
    /// scratch entries (axiom S3).
    fn ref_output_starts(&self, resolved: &ResolvedDag, node_idx: usize) -> Vec<usize> {
        resolved.nodes[node_idx]
            .meta()
            .outs
            .iter()
            .enumerate()
            .filter(|(_, out)| out.typ.slot_color() == crate::ast::SlotColor::Ref2)
            .map(|(p, _)| self.port_offsets[node_idx][p])
            .collect()
    }

    /// Expand per-INPUT dependent-step lists to per-SLOT lists so
    /// the kernels' slot-indexed dirty tracking / changed-mask
    /// bits stay coherent under multi-slot inputs (every slot of
    /// one input shares that input's dependents). Identity for
    /// all-scalar inputs.
    fn expand_dependents(&self, resolved: &ResolvedDag, deps: &[Vec<usize>]) -> Vec<Vec<usize>> {
        let mut out = Vec::with_capacity(self.coord_slots);
        for (i, d) in resolved.input_defs.iter().enumerate() {
            for _ in 0..d.port_type.slot_width() {
                out.push(deps.get(i).cloned().unwrap_or_default());
            }
        }
        out
    }
}

/// Builder for assembling a Polydat Kernel programmatically.
pub struct PolydatAssembler {
    /// All input definitions. Coordinates come first (indices 0..coord_count).
    input_defs: Vec<crate::kernel::InputDef>,
    /// How many of the inputs are coordinates.
    coord_count: usize,
    nodes: Vec<PendingNode>,
    /// Output declarations in insertion order.
    output_order: Vec<String>,
    outputs: HashMap<String, WireRef>,
    /// Original source text for diagnostics. Set by the DSL compiler.
    source: String,
    /// Diagnostic context (e.g., "workload.yaml bindings").
    context: String,
    /// Binding modifiers for named outputs.
    output_modifiers: HashMap<String, crate::dsl::ast::BindingModifier>,
    /// The const bindings a kernel initializes, in dependency order.
    const_inits: Vec<crate::kernel::ConstInit>,
    /// `shared` registers whose starting value is computed, as
    /// `(register input, output computing the value)`.
    shared_starts: Vec<(String, String)>,
    /// The consts each late node reads, by the input that holds the
    /// node's number ([`Self::mark_late_reads`]): a const whose
    /// expression holds the node is evaluated after them.
    late_reads: HashMap<String, Vec<String>>,
    /// Inputs whose starting value, written as a literal, is a number
    /// outside the input's type: `(input, type, the number as written)`.
    /// The build refuses the first as it refuses a default the write
    /// rule does not admit ([`AssemblyError::InputDefault`]).
    refused_defaults: Vec<(String, crate::ast::PortType, crate::kernel::RefusedValue)>,
    /// A template's build is not initialized: its inputs come from a
    /// binder, and each kernel bound from it is initialized then.
    pub(crate) template: bool,
    /// Names declared with the `const` keyword. Subject to the
    /// const binding contract (evaluation_model.md §"Const Binding
    /// Contract").
    const_outputs: std::collections::HashSet<String>,
    /// The `strict_values` pragma (graph_compiler.md §2, strict-wire
    /// assertions): when true, the resolver checks a compile-time
    /// constant source against its sink port's `Port.constraint` at
    /// build and splices an `AssertValue` in front of every other
    /// constrained wire input.
    pub(crate) strict_values: bool,
    /// The `strict_values` mark nodes added now carry; see
    /// [`Self::set_scope_strict_values`].
    scope_strict_values: Option<bool>,
    /// Strict mode: an implicit type coercion is refused at wire
    /// resolution, and a config wire fed from a cycle-time source, a
    /// nondeterministic node no `volatile` output acknowledges, and a
    /// binding nothing reads are refused at build, on every engine.
    pub(crate) strict: bool,
    /// What `resolve` does with an input whose type was inferred
    /// (input_variance.md §4).
    input_variance: crate::dsl::compile::InputVariance,
    /// The inputs that are the slot of a shared cell of an enclosing
    /// scope ([`Self::set_cell_input`]): `resolve` never opens one,
    /// whatever its origin (input_variance.md §7).
    cell_inputs: std::collections::HashSet<String>,
    /// How much of the interpreter's graph `compile_interpreter()` fuses
    /// into native cones; `None` is
    /// [`JitMode::Auto`](crate::compile::cone::JitMode).
    /// `compile(Engine::Interpreter(mode))` takes its mode from the
    /// engine.
    pub(crate) jit_mode: Option<crate::compile::cone::JitMode>,
    /// The program is a `fold`'s body run as rounds over its slots
    /// (`SlotRounds`): a raw pure native build compiles, beside its
    /// dispatched function, one that runs every unit as one, and the
    /// loop of a range's rounds ([`Self::set_rounds`]).
    pub(crate) rounds: Option<RoundsSpec>,
    /// The compile ledger every program built from this assembler
    /// records in: a fresh one unless the compiler hands down the
    /// tree's.
    pub(crate) ledger: std::sync::Arc<crate::kernel::CompileLedger>,
    /// The resource scope of the tree every kernel built from this
    /// assembler belongs to: a fresh one unless the compiler hands down
    /// the tree's, or a caller sets it with [`Self::set_resources`].
    pub(crate) resources: crate::resource::ResourceScope,
    /// The cursors the program declares (engines.md §3.5), set
    /// by the DSL compiler so every kernel built from this assembler
    /// knows them.
    cursor_schemas: Vec<crate::iteration::source::SourceSchema>,
    /// The fold record of the source this assembler was filled from,
    /// where the source keeps one: a program built from the assembler
    /// takes the values of the compile-constant steps the record holds
    /// and runs none of them, and records the ones it does run
    /// (engines.md §3.1). `None` unless the compiler hands one down.
    pub(crate) folds: Option<std::sync::Arc<crate::kernel::FoldRecord>>,
    /// The pure calls placed so far, by their canonical form, with the
    /// node each built: an identical call later in the same scope is that
    /// node (type_system.md §8.6). The assembler is the scope, so a call
    /// is never shared with one of another program.
    pure_calls: HashMap<crate::dsl::call::CallKey, String>,
    /// What the program wrote for a node the DSL compiler placed, by the
    /// node's name ([`Self::label_call`]): how a refusal of one of its
    /// inputs names it, in place of a name the compiler made up.
    call_labels: HashMap<String, String>,
    /// The outputs the program wrote whose names read as the compiler's
    /// own (`__r := …`, its members `__r.level`), which
    /// [`Kernel::output_names`](crate::kernel::Kernel::output_names)
    /// lists all the same ([`Self::mark_written_output`]).
    written_outputs: std::collections::HashSet<String>,
    /// The outputs a tool added to the program it runs (the CLI's
    /// `__emit`), which a kernel never lists, whatever their names read
    /// as ([`Self::mark_tool_output`]).
    tool_outputs: std::collections::HashSet<String>,
    /// The prefix of each module body inlined into the program
    /// (`__m_0_`), under which the body's bindings are named
    /// ([`Self::mark_module_prefix`]).
    module_prefixes: Vec<String>,
}

/// `(coord_slots, total_slots, steps, named outputs, ref-slot
/// mask)` — the Phase-2 compiled layout shared by the closure
/// kernel builders.
type P2Layout = (
    usize,
    usize,
    Vec<crate::compile::closures::P2Step>,
    HashMap<String, usize>,
    Vec<bool>,
    crate::compile::closures::P2Extras,
);

/// `(coord_slots, total_slots, JIT steps, named outputs, scratch,
/// volatile steps)` — the JIT compiled layout shared by the native
/// kernel builders; the scratch is what a state owns for the steps'
/// kits, with each step's entries placed, and the volatile steps are
/// the never-current ones (runtime_model.md, R1.v).
#[cfg(feature = "jit")]
type JitLayout = (
    usize,
    usize,
    Vec<(crate::compile::jit::JitOp, Vec<usize>, Vec<usize>)>,
    HashMap<String, usize>,
    crate::compile::jit::ScratchPlan,
    Vec<usize>,
);

impl PolydatAssembler {
    /// Create a new assembler with the given coordinate names.
    pub fn new(input_names: Vec<String>) -> Self {
        let coord_count = input_names.len();
        let input_defs: Vec<crate::kernel::InputDef> = input_names
            .into_iter()
            .map(|name| crate::kernel::InputDef {
                name,
                default: crate::ast::Value::U64(0),
                port_type: crate::ast::PortType::U64,
                kind: crate::kernel::InputKind::Coordinate,
                // Declared by `set_input_type` when the program types it.
                type_origin: crate::kernel::TypeOrigin::Inferred,
                converts_to: None,
            })
            .collect();
        Self {
            input_defs,
            coord_count,
            nodes: Vec::new(),
            output_order: Vec::new(),
            outputs: HashMap::new(),
            source: String::new(),
            context: "(assembler)".into(),
            output_modifiers: HashMap::new(),
            const_inits: Vec::new(),
            shared_starts: Vec::new(),
            late_reads: HashMap::new(),
            refused_defaults: Vec::new(),
            template: false,
            const_outputs: std::collections::HashSet::new(),
            strict_values: false,
            scope_strict_values: None,
            strict: false,
            input_variance: crate::dsl::compile::InputVariance::Fixed,
            cell_inputs: std::collections::HashSet::new(),
            jit_mode: None,
            rounds: None,
            cursor_schemas: Vec::new(),
            ledger: crate::kernel::CompileLedger::new(),
            resources: crate::resource::ResourceScope::new(),
            folds: None,
            pure_calls: HashMap::new(),
            call_labels: HashMap::new(),
            written_outputs: std::collections::HashSet::new(),
            tool_outputs: std::collections::HashSet::new(),
            module_prefixes: Vec::new(),
        }
    }

    /// Mark `prefix` as the one a module body was inlined under
    /// (`__m_0_`): the outputs named under it are the body's own
    /// bindings, which a host reads only through the outputs the call
    /// binds (`ResolvedDag::module_bindings`).
    pub(crate) fn mark_module_prefix(&mut self, prefix: &str) {
        self.module_prefixes.push(prefix.to_string());
    }

    /// Label the node `node` with what the program wrote for it,
    /// `label`: the binding that names it (`'p' (stability_profile)`),
    /// or the call itself at its position (`` `stability_profile(…)` at
    /// line 2, col 6 ``) where the node's name is one the compiler made
    /// up (a nested call, a module body's, a record a call answers
    /// within an expression). A refusal of one of the node's inputs
    /// names it so.
    pub(crate) fn label_call(&mut self, node: &str, label: String) {
        self.call_labels.insert(node.to_string(), label);
    }

    /// Mark the output `name` as one the program wrote, a binding, a
    /// record's member, an input or a tile of its own, so a kernel lists
    /// it among its outputs whatever its name reads as
    /// ([`listed_outputs`]). A name the compiler made up for a part of
    /// an expression, a module's body or a node of its own is listed
    /// only where it reads as no such name.
    pub(crate) fn mark_written_output(&mut self, name: &str) {
        if !crate::kernel::is_written_name(name) {
            self.written_outputs.insert(name.to_string());
        }
    }

    /// Mark the output `name` as one a tool added to the program it runs
    /// (a [`BindingAuthor::Tool`](crate::dsl::ast::BindingAuthor::Tool)
    /// binding, such as the CLI's `__emit`), so a kernel does not list it
    /// among its outputs ([`listed_outputs`]), whatever its name reads
    /// as. It is still read by name.
    pub(crate) fn mark_tool_output(&mut self, name: &str) {
        self.tool_outputs.insert(name.to_string());
    }

    /// The node an identical pure call placed earlier in this scope
    /// built, when there is one (type_system.md §8.6).
    pub(crate) fn shared_call(&self, key: &crate::dsl::call::CallKey) -> Option<&str> {
        self.pure_calls.get(key).map(String::as_str)
    }

    /// Record that the pure call `key` is the node `node`, for an
    /// identical call later in this scope to share.
    pub(crate) fn share_call(&mut self, key: crate::dsl::call::CallKey, node: &str) {
        self.pure_calls.insert(key, node.to_string());
    }

    /// The resource scope every kernel built from this assembler reports
    /// through [`Kernel::resources`]. A caller
    /// that builds nodes itself hands each factory a
    /// [`BuildContext`](crate::dsl::factory::BuildContext) over the same
    /// scope, so the nodes and the kernel see one accessor.
    pub fn set_resources(&mut self, resources: crate::resource::ResourceScope) {
        self.resources = resources;
    }

    /// Record the cursors the program declares, with the partitions the
    /// compiler resolved for each. Every kernel built from this
    /// assembler reports them through `cursor_schemas` and narrows one
    /// through `set_cursor`.
    pub fn set_cursor_schemas(&mut self, schemas: Vec<crate::iteration::source::SourceSchema>) {
        self.cursor_schemas = schemas;
    }

    /// The cursors the program declares.
    pub fn cursor_schemas(&self) -> &[crate::iteration::source::SourceSchema] {
        &self.cursor_schemas
    }

    /// Set the `strict_types` and `strict_values` pragmas
    /// (graph_compiler.md §2). Under `strict_values` the resolver
    /// checks constant sources at build and inserts value assertion
    /// nodes on the other constrained wires. `strict_types` has no
    /// effect: wires are statically typed, so a runtime type assertion
    /// has nothing to catch. Both are off by default.
    pub fn set_strict_wires(&mut self, _strict_types: bool, strict_values: bool) {
        self.strict_values = strict_values;
    }

    /// Strict mode, on every engine this assembler builds for: an
    /// implicit type coercion, a config wire fed from a cycle-time
    /// source, a nondeterministic node no `volatile` output
    /// acknowledges, and a binding nothing reads are errors. Off by
    /// default; the DSL sets it from its `strict` option.
    pub fn set_strict(&mut self, strict: bool) {
        self.strict = strict;
    }

    /// Override the interpreter's cone mode for this compile
    /// (engines.md §2).
    /// Unset means `JitMode::Auto`.
    pub fn set_jit_mode(&mut self, mode: crate::compile::cone::JitMode) {
        self.jit_mode = Some(mode);
    }

    /// Build the program to run as rounds over its slots, as a `fold`
    /// runs its body (comprehension_forms.md §9.5.5): a raw pure native
    /// kernel then also holds a function that runs every unit of a run
    /// as one, which each round enters once, and which keeps in the
    /// buffer of a round's slots only the outputs a round reads after
    /// it, carrying every other value it computes in registers, and,
    /// for a fold of one element, the loop that runs a range's rounds in
    /// native code ([`RoundsSpec`]). Every other build is as without it.
    pub(crate) fn set_rounds(&mut self, rounds: &RoundsSpec) {
        self.rounds = Some(rounds.clone());
    }

    /// Set the source text and diagnostic context for this assembler.
    /// Called by the DSL compiler to attach the original Polydat source.
    pub fn set_context(&mut self, source: &str, context: &str) {
        self.source = source.to_string();
        self.context = context.to_string();
    }

    /// Add a node to the assembler with the given name and input wiring.
    pub fn add_node(
        &mut self,
        name: impl Into<String>,
        node: Box<dyn PolydatNode>,
        inputs: Vec<WireRef>,
    ) -> &mut Self {
        let name = name.into();
        #[cfg(debug_assertions)]
        if let Err(why) = crate::ast::node_forms_agree(node.as_ref()) {
            panic!("node '{name}' ({}): {why}", node.meta().name);
        }
        self.nodes.push(PendingNode {
            name,
            node,
            inputs,
            strict_values: self.scope_strict_values,
        });
        self
    }

    /// Set the `strict_values` mark of the nodes added from here on and
    /// return the mark it replaces. `Some(on)` says the nodes are
    /// written in a scope other than the program's own, whose pragmas
    /// decide for them; `None` says they follow the program's set. The
    /// compiler sets it while a module body inlines, so the module's
    /// own pragmas decide for the module's nodes and the host's decide
    /// for the host's (polydat_grammar.md §14).
    pub(crate) fn set_scope_strict_values(&mut self, mark: Option<bool>) -> Option<bool> {
        std::mem::replace(&mut self.scope_strict_values, mark)
    }

    /// Set the binding modifier for a named output.
    pub fn set_output_modifier(&mut self, name: &str, modifier: crate::dsl::ast::BindingModifier) {
        if modifier != crate::dsl::ast::BindingModifier::NONE {
            self.output_modifiers.insert(name.to_string(), modifier);
        }
    }

    /// Mark an output as a `const`: a value fixed for the life of every
    /// kernel built from this assembler. `name` is an output, or a node
    /// when no output has the name.
    ///
    /// A const whose value is known at build (it reads no input and no
    /// nondeterministic node) folds there. Any other const is captured
    /// when a kernel is initialized ([`crate::Kernel::init`]), the same
    /// way on every engine: its expression is evaluated once and every
    /// reader of it reads the captured value. See
    /// [`crate::kernel::ConstInit`].
    pub fn mark_const_output(&mut self, name: &str) {
        self.const_outputs.insert(name.to_string());
    }

    /// Whether `name` is an output marked as a const
    /// ([`Self::mark_const_output`]) that a node computes: one the
    /// resolver captures into a slot of its own when its value is not
    /// known at build, as [`crate::kernel::ConstInit`] records.
    pub(crate) fn is_const_output(&self, name: &str) -> bool {
        self.const_outputs.contains(name)
            && match self.outputs.get(name) {
                Some(WireRef::Node(..)) => true,
                Some(WireRef::Input(_)) => false,
                None => self.nodes.iter().any(|n| n.name == name),
            }
    }

    /// Give the `shared` register at input `name` the starting value
    /// output `source` computes. A kernel's initialization evaluates it
    /// once and writes it through the register, while nothing has
    /// written the register: a scope attached to a register another
    /// scope declared never seeds it again.
    pub(crate) fn mark_shared_start(&mut self, name: &str, source: &str) {
        self.shared_starts
            .push((name.to_string(), source.to_string()));
    }

    /// Record that the late node whose number input `key` holds takes
    /// its state constants from the consts `consts` (polydat_grammar.md
    /// §8): a kernel's initialization sets the node after they are
    /// evaluated, so a const whose expression holds the node is ordered
    /// after them.
    pub(crate) fn mark_late_reads(&mut self, key: &str, consts: Vec<String>) {
        self.late_reads.insert(key.to_string(), consts);
    }

    /// Refuse input `name`'s starting value: a literal the DSL front end
    /// read as `value`, a number outside `ty`'s range, which no carrier
    /// of the type holds to be refused by the write rule. The build
    /// fails with [`AssemblyError::InputDefault`] holding
    /// [`WriteError::OutOfRange`](crate::kernel::WriteError::OutOfRange),
    /// as it does for a default the rule refuses, so a starting value
    /// out of range is reported the same way whatever form it was
    /// written in.
    pub(crate) fn refuse_input_default(
        &mut self,
        name: &str,
        ty: crate::ast::PortType,
        value: crate::kernel::RefusedValue,
    ) {
        self.refused_defaults.push((name.to_string(), ty, value));
    }

    /// Rewrite the graph so every const whose value is not known at
    /// build is captured when a kernel is initialized, and record how
    /// ([`crate::kernel::ConstInit`]), in the order initialization
    /// evaluates them: each after the consts it reads.
    ///
    /// For a captured const `x`: its expression becomes the output
    /// `__init_x`; its value lives in the input slot `__const_x`, which
    /// only initialization writes; and every reader of its wire, the
    /// output `x` included, reads a passthrough of that slot, so nothing
    /// re-evaluates it. A const whose expression reads an input also gets
    /// an input of its own name when it has none, which a binder fills
    /// with the enclosing scope's value: what the const falls back to
    /// when its expression yields `None`.
    ///
    /// A const may not read a coordinate: a const is fixed for the
    /// kernel's life, and a coordinate advances every cycle. Consts that
    /// read each other in a cycle cannot be ordered. Both are errors.
    fn capture_consts(&mut self) -> Result<(), AssemblyError> {
        use crate::dsl::ast::BindingModifier;
        use crate::kernel::{InputKind, TypeOrigin};

        let node_of = |nodes: &[PendingNode], name: &str| nodes.iter().position(|n| n.name == name);
        // What a wire's cone reaches, walking back from `start`: the
        // inputs it reads, and whether a nondeterministic node, or
        // `start` itself through a cycle, is in it.
        let cone = |nodes: &[PendingNode], start: &str| -> (Vec<String>, bool) {
            let by_name: HashMap<&str, usize> = nodes
                .iter()
                .enumerate()
                .rev()
                .map(|(i, n)| (n.name.as_str(), i))
                .collect();
            let mut inputs: Vec<String> = Vec::new();
            let mut runtime = false;
            let mut seen = vec![false; nodes.len()];
            let first = by_name.get(start).copied();
            let mut stack: Vec<usize> = first.into_iter().collect();
            while let Some(i) = stack.pop() {
                if std::mem::replace(&mut seen[i], true) {
                    // The walk came back to where it started: the const
                    // reads itself, which only a captured const can.
                    if Some(i) == first {
                        runtime = true;
                    }
                    continue;
                }
                if matches!(
                    nodes[i].node.purity(),
                    crate::ast::Purity::Nondeterministic { .. }
                ) {
                    runtime = true;
                }
                for wire in &nodes[i].inputs {
                    match wire {
                        WireRef::Input(name) => {
                            if !inputs.contains(name) {
                                inputs.push(name.clone());
                            }
                        }
                        WireRef::Node(name, _) => stack.extend(by_name.get(name.as_str())),
                    }
                }
            }
            (inputs, runtime)
        };

        // The consts not known at build, in the order their producing
        // nodes were added, each with its wire.
        let mut captured: Vec<(usize, String, String, usize)> = Vec::new();
        for name in &self.const_outputs {
            let (node, port) = match self.outputs.get(name) {
                Some(WireRef::Node(node, port)) => (node.clone(), *port),
                Some(WireRef::Input(_)) => continue,
                None if node_of(&self.nodes, name).is_some() => (name.clone(), 0),
                None => continue,
            };
            let Some(order) = node_of(&self.nodes, &node) else {
                continue;
            };
            let (inputs, runtime) = cone(&self.nodes, &node);
            if inputs.is_empty() && !runtime {
                continue;
            }
            captured.push((order, name.clone(), node, port));
        }
        captured.sort();

        // Rewrite each: its expression under `__init_<name>`, its readers
        // on a passthrough of its slot.
        let mut records: Vec<(String, String, String, PortType, bool)> = Vec::new();
        for (_, name, node, port) in captured {
            let Some(index) = node_of(&self.nodes, &node) else {
                continue;
            };
            let Some(ty) = self.nodes[index].node.meta().outs.get(port).map(|p| p.typ) else {
                return Err(AssemblyError::UnknownWire(format!("{node}[{port}]")));
            };
            let source = format!("__init_{name}");
            let slot = format!("__const_{name}");
            // The const's own node keeps its expression under the source
            // name, so the const's name is the passthrough's.
            let renamed = node == name;
            let root = if renamed {
                source.clone()
            } else {
                node.clone()
            };
            let passthrough = if renamed || node_of(&self.nodes, &name).is_none() {
                name.clone()
            } else {
                slot.clone()
            };
            if renamed {
                self.nodes[index].name = source.clone();
            }
            let redirect = |wire: &mut WireRef| {
                if let WireRef::Node(n, p) = wire
                    && *n == node
                {
                    if *p == port {
                        *wire = WireRef::node(passthrough.clone());
                    } else {
                        *n = root.clone();
                    }
                }
            };
            for pending in &mut self.nodes {
                pending.inputs.iter_mut().for_each(redirect);
            }
            self.outputs.values_mut().for_each(redirect);
            self.add_input(&slot, crate::ast::Value::None, ty, InputKind::Const);
            self.add_node(
                &passthrough,
                Box::new(crate::library::identity::PortPassthrough::new(&slot, ty)),
                vec![WireRef::input(&slot)],
            );
            self.add_output(&source, WireRef::node_port(&root, port));
            // The expression carries the const's modifier, so a
            // nondeterministic read in it is acknowledged: the const
            // takes one reading, at initialization.
            let modifier = *self
                .output_modifiers
                .entry(name.clone())
                .or_insert(BindingModifier::CONST);
            self.set_output_modifier(&source, modifier);
            records.push((name, slot, source, ty, false));
        }
        // A `shared` register with a computed starting value: its input
        // is the slot, written at initialization while nothing has
        // written the register.
        for (name, source) in std::mem::take(&mut self.shared_starts) {
            let Some(ty) = self.input_type(&name) else {
                return Err(AssemblyError::UnknownWire(name));
            };
            records.push((name.clone(), name, source, ty, true));
        }

        // What each captured const reads, with every other captured
        // const read as its slot.
        let slot_owner: HashMap<String, String> = records
            .iter()
            .map(|(name, slot, _, _, _)| (slot.clone(), name.clone()))
            .collect();
        let mut pending: Vec<(crate::kernel::ConstInit, Vec<String>)> = Vec::new();
        for (name, slot, source, ty, register) in records {
            let root = match self.outputs.get(&source) {
                Some(WireRef::Node(n, _)) => n.clone(),
                _ => return Err(AssemblyError::UnknownWire(source)),
            };
            let (inputs, _) = cone(&self.nodes, &root);
            if let Some(coord) = inputs.iter().find(|i| {
                self.input_defs
                    .iter()
                    .any(|d| &d.name == *i && d.kind == InputKind::Coordinate)
            }) {
                // A member of a record cell or const is held under
                // `r__m`, and the program writes it `r.m`.
                let shown = crate::kernel::wire_as_written(&name).unwrap_or_else(|| name.clone());
                let what = if register {
                    format!("the starting value of shared '{shown}'")
                } else {
                    format!("const '{shown}'")
                };
                return Err(AssemblyError::Other(format!(
                    "{what} reads the coordinate '{coord}': it is evaluated once when the \
                     kernel is initialized, and a coordinate advances every cycle. Read an \
                     extern or a const instead."
                )));
            }
            // A late node in the expression is set from the consts it
            // reads, which come first.
            let deps: Vec<String> = inputs
                .iter()
                .filter_map(|i| slot_owner.get(i))
                .chain(
                    inputs
                        .iter()
                        .filter_map(|i| self.late_reads.get(i))
                        .flatten()
                        .filter(|c| slot_owner.values().any(|owner| owner == *c)),
                )
                .filter(|owner| **owner != name)
                .cloned()
                .collect();
            if !register && !inputs.is_empty() && self.input_type(&name).is_none() {
                self.add_input(
                    &name,
                    crate::ast::Value::None,
                    ty,
                    InputKind::IterationExtern,
                );
                self.set_input_origin(&name, TypeOrigin::Inferred);
            }
            let fallback = (!register && self.input_type(&name).is_some()).then(|| name.clone());
            pending.push((
                crate::kernel::ConstInit {
                    name,
                    slot,
                    source,
                    fallback,
                    register,
                    slot_index: 0,
                    source_index: 0,
                    fallback_index: None,
                },
                deps,
            ));
        }

        // Each after the consts it reads.
        let mut ordered: Vec<crate::kernel::ConstInit> = Vec::with_capacity(pending.len());
        while !pending.is_empty() {
            let (ready, rest): (Vec<_>, Vec<_>) = pending.into_iter().partition(|(_, deps)| {
                deps.iter().all(|d| {
                    ordered
                        .iter()
                        .any(|c: &crate::kernel::ConstInit| &c.name == d)
                })
            });
            if ready.is_empty() {
                let names: Vec<&str> = rest.iter().map(|(c, _)| c.name.as_str()).collect();
                return Err(AssemblyError::Other(format!(
                    "the consts {names:?} read each other in a cycle, so none can be evaluated \
                     first"
                )));
            }
            ordered.extend(ready.into_iter().map(|(c, _)| c));
            pending = rest;
        }
        let input_index = |name: &str| self.input_defs.iter().position(|d| d.name == name);
        for c in &mut ordered {
            c.slot_index = input_index(&c.slot).expect("the const's slot was just added");
            c.source_index = self
                .output_order
                .iter()
                .position(|n| n == &c.source)
                .expect("the const's source output was just added");
            c.fallback_index = c.fallback.as_deref().and_then(input_index);
        }
        self.const_inits = ordered;
        Ok(())
    }

    /// How many nodes the graph holds so far.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Designate a wire as a named output variate.
    pub fn add_output(&mut self, name: impl Into<String>, wire: WireRef) -> &mut Self {
        let name = name.into();
        if !self.outputs.contains_key(&name) {
            self.output_order.push(name.clone());
        }
        self.outputs.insert(name, wire);
        self
    }

    /// Declare an additional named input.
    ///
    /// Added after coordinate inputs. Nodes wire to it via
    /// `WireRef::input(name)` — same as coordinate inputs.
    /// `kind` controls the lifecycle classification used by the
    /// init-binding contract (see
    /// `crates/polydat/docs/design/evaluation_model.md`
    /// §"Effectively-Const Nodes"): `IterationExtern` for slots
    /// populated by `materialize_wiring_from_outer`, `ExternalWrite` for slots
    /// written by capture extraction.
    pub fn add_input(
        &mut self,
        name: impl Into<String>,
        default: crate::ast::Value,
        port_type: crate::ast::PortType,
        kind: crate::kernel::InputKind,
    ) -> &mut Self {
        self.input_defs.push(crate::kernel::InputDef {
            name: name.into(),
            default,
            port_type,
            kind,
            type_origin: crate::kernel::TypeOrigin::Declared,
            converts_to: None,
        });
        self
    }

    /// Override a declared input's port type. `new` seeds every
    /// `input_names` entry with `PortType::U64`; this applies the type
    /// from an `input <name>: <type>` declaration. No-op if the input
    /// isn't present.
    pub fn set_input_type(&mut self, name: &str, port_type: crate::ast::PortType) {
        if let Some(d) = self.input_defs.iter_mut().find(|d| d.name == name) {
            d.port_type = port_type;
            d.type_origin = crate::kernel::TypeOrigin::Declared;
        }
    }

    /// Record how input `name`'s type was established: the compiler
    /// marks an auto-extern `Inferred`, so `input_variance` can open it
    /// (input_variance.md §3). `add_input` records `Declared`.
    pub fn set_input_origin(&mut self, name: &str, origin: crate::kernel::TypeOrigin) {
        if let Some(d) = self.input_defs.iter_mut().find(|d| d.name == name) {
            d.type_origin = origin;
        }
    }

    /// Record that input `name` is the slot of a shared cell of an
    /// enclosing scope, as a scope builder's write-through extern is.
    /// The cell has one type for its lifetime, its declaration's, so the
    /// input keeps that type under every `input_variance` setting: it is
    /// never open, whatever its recorded origin (input_variance.md §7).
    pub fn set_cell_input(&mut self, name: &str) {
        self.cell_inputs.insert(name.to_string());
    }

    /// What `resolve` does with an input whose type was inferred.
    pub fn set_input_variance(&mut self, variance: crate::dsl::compile::InputVariance) {
        self.input_variance = variance;
    }

    /// Return the names of all inputs (coordinates + captures).
    pub fn input_names(&self) -> Vec<&str> {
        self.input_defs.iter().map(|d| d.name.as_str()).collect()
    }

    /// Query the output port type of a named node (first output).
    /// Returns `None` if the node is not found or has no output
    /// ports; callers surface the absence as a loud diagnostic
    /// rather than silently substituting a default.
    pub fn node_output_type(&self, name: &str) -> Option<crate::ast::PortType> {
        self.nodes
            .iter()
            .find(|n| n.name == name)
            .and_then(|n| n.node.meta().outs.first())
            .map(|p| p.typ)
    }

    /// Return the names of declared outputs.
    pub fn output_names(&self) -> Vec<&str> {
        self.outputs.keys().map(|s| s.as_str()).collect()
    }

    /// The node type a named node has, when the name is a node.
    pub fn node_type_of(&self, name: &str) -> Option<String> {
        self.nodes
            .iter()
            .find(|pn| pn.name == name)
            .map(|pn| pn.node.meta().name.clone())
    }

    /// Look up the output port type of a named node.
    ///
    /// Returns the first output port's `PortType` if the node exists.
    pub fn output_type(&self, name: &str) -> Option<PortType> {
        self.nodes
            .iter()
            .find(|pn| pn.name == name)
            .and_then(|pn| pn.node.meta().outs.first())
            .map(|port| port.typ)
    }

    /// The value a graph input starts with, by name: its declared
    /// default, `None` for an input with none.
    pub(crate) fn input_default(&self, name: &str) -> Option<&crate::ast::Value> {
        self.input_defs
            .iter()
            .find(|d| d.name == name)
            .map(|d| &d.default)
    }

    /// Look up the port type of a graph input by name.
    pub fn input_type(&self, name: &str) -> Option<PortType> {
        self.input_defs
            .iter()
            .find(|d| d.name == name)
            .map(|d| d.port_type)
    }

    /// Look up the produced port type of a `WireRef`. Returns `None`
    /// if the wire's source isn't yet known to the assembler (e.g.
    /// it points to a not-yet-added node — a bug in the binding
    /// compiler if it happens).
    pub fn wire_type(&self, wire: &WireRef) -> Option<PortType> {
        match wire {
            WireRef::Input(name) => self.input_type(name),
            WireRef::Node(name, port_idx) => self
                .nodes
                .iter()
                .find(|pn| &pn.name == name)
                .and_then(|pn| pn.node.meta().outs.get(*port_idx))
                .map(|p| p.typ),
        }
    }

    /// Validate, resolve, and build the interpreter's concrete kernel,
    /// with the cone mode the assembler was given, `JitMode::Auto` when
    /// none. The interpreter-typed counterpart of [`Self::compile`], for
    /// a caller whose subject is the interpreter's own internals.
    pub fn compile_interpreter(self) -> Result<PolydatKernel, KernelError> {
        Ok(self.build_interpreter(None)?)
    }

    /// [`Self::compile_interpreter`], recording the assembly events in
    /// `log`.
    pub fn compile_interpreter_logged(
        self,
        log: &mut crate::dsl::events::CompileEventLog,
    ) -> Result<PolydatKernel, KernelError> {
        Ok(self.build_interpreter(Some(log))?)
    }

    /// The interpreter's kernel, with the assembly events recorded in
    /// `log` when one is given: what every interpreter build reduces to.
    pub(crate) fn build_interpreter(
        self,
        mut log: Option<&mut crate::dsl::events::CompileEventLog>,
    ) -> Result<PolydatKernel, AssemblyError> {
        let jit_mode = self.jit_mode.unwrap_or_default();
        let strict = self.strict;
        let template = self.template;
        let mut resolved = self.resolve_with_log(log.as_deref_mut())?;
        Self::audit(&resolved, strict, log.as_deref_mut())?;
        let (node_total, output_total) = (resolved.nodes.len(), resolved.output_order.len());
        let identity = resolved.graph_identity();
        crate::compile::cone::extract_jit_cones(&mut resolved, jit_mode)?;
        let _coord_names = resolved.input_names();
        let modifiers = resolved.output_modifiers.clone();
        let cursors = std::mem::take(&mut resolved.cursor_schemas);
        let not_native = std::mem::take(&mut resolved.not_native);
        let ranks = std::mem::take(&mut resolved.ranks);
        let mut kernel = PolydatKernel::new_with_inputs(
            resolved.nodes,
            resolved.wiring,
            resolved.input_defs,
            resolved.coord_count,
            resolved.output_map,
            resolved.output_order,
            resolved.const_outputs,
            modifiers,
            &resolved.source,
            &resolved.context,
            log.as_deref_mut(),
            resolved.ledger.clone(),
            resolved.folds.as_deref(),
        )?;
        kernel.set_resources(resolved.resources.clone());
        kernel.set_graph_identity(identity);
        kernel.set_failure_labels(resolved.labels.clone());
        kernel.set_listed_outputs(resolved.listed.clone());
        if !cursors.is_empty() {
            kernel.set_cursor_schemas(cursors);
        }
        kernel.set_cone_mode(jit_mode);
        kernel.set_not_native(not_native);
        kernel.set_node_ranks(ranks);
        kernel.set_const_inits(resolved.const_inits);
        Self::log_summary(log, node_total, output_total);
        if template {
            return Ok(kernel);
        }
        crate::kernel::Kernel::init(&mut kernel).map_err(|e| match e {
            KernelError::ConstInit {
                name,
                binding,
                reason,
            } => AssemblyError::ConstInit {
                name,
                binding,
                reason,
            },
            other => AssemblyError::ConstInit {
                name: String::new(),
                binding: crate::kernel::InitBinding::Const,
                reason: other.to_string(),
            },
        })?;
        Ok(kernel)
    }

    /// The build audit on a resolved graph, before any engine plans it:
    /// strict mode's refusals, or the warnings they are without it
    /// (`PolydatProgram::audit`). Every engine's build runs it once, here
    /// in the front end they share, so every engine warns and refuses
    /// alike.
    fn audit(
        resolved: &ResolvedDag,
        strict: bool,
        log: Option<&mut crate::dsl::events::CompileEventLog>,
    ) -> Result<(), AssemblyError> {
        let classes = PolydatProgram::classify_lifecycle(
            &resolved.nodes,
            &resolved.wiring,
            &resolved.input_defs,
            &resolved.output_map,
            &resolved.output_modifiers,
        );
        let is_init: Vec<bool> = classes
            .lifecycle
            .iter()
            .map(|lc| *lc == crate::kernel::EvalLifecycle::CompileConst)
            .collect();
        PolydatProgram::audit(
            &resolved.nodes,
            &resolved.wiring,
            &is_init,
            &resolved.output_map,
            &resolved.output_modifiers,
            strict,
            log,
        )
    }

    /// A node with no closure form, as a refusal naming the closure
    /// tier and the reason the layout gave.
    fn refused_by_closures(reason: String) -> KernelError {
        KernelError::Refused {
            engine: Engine::Closures(Provenance::Auto),
            reason,
        }
    }

    /// A node native code cannot run, as a refusal naming the native
    /// engine and the reason the layout gave.
    fn refused_by_native(reason: String) -> KernelError {
        KernelError::Refused {
            engine: Engine::Native(Provenance::Auto),
            reason,
        }
    }

    /// The same, naming the pure tier: on `Native` a node without a
    /// native lowering runs its closure, so only the pure tier turns
    /// that into a refusal, and the error should say which engine
    /// refused.
    #[cfg_attr(not(feature = "jit"), allow(dead_code))]
    fn refused_by_pure_native(reason: String) -> KernelError {
        KernelError::Refused {
            engine: Engine::PureNative(Provenance::Auto),
            reason,
        }
    }

    /// Shared: extract P2 compiled steps + slot layout from resolved DAG.
    /// Returns None if any node lacks a compiled form.
    fn build_p2_layout(resolved: &ResolvedDag) -> Result<P2Layout, String> {
        let layout = slot_layout(resolved);

        let mut compiled_ops = Vec::with_capacity(resolved.nodes.len());
        let mut extras = crate::compile::closures::P2Extras::default();
        for (node_idx, node) in resolved.nodes.iter().enumerate() {
            compiled_ops.push(
                node_step_op(node.as_ref(), &wire_types_of(resolved, node_idx)).ok_or_else(
                    || {
                        format!(
                            "node '{}' has no compiled form (docs/design/engines.md §8)",
                            node.meta().name
                        )
                    },
                )?,
            );
        }
        extras.externs = crate::compile::externs::Externs::new(
            &resolved.input_defs,
            resolved.coord_count,
            &layout.input_starts,
            &resolved.cursor_schemas,
            &shared_outputs_of(resolved),
            resolved.ledger.clone(),
        )?;
        extras.externs.set_resources(resolved.resources.clone());
        extras.externs.set_graph_identity(resolved.graph_identity());
        extras.externs.set_output_names(&resolved.output_order);
        extras.externs.set_listed_outputs(resolved.listed.clone());
        extras
            .externs
            .set_dataset_sources(dataset_sources_of_outputs(resolved));
        extras
            .externs
            .set_output_modifiers(&resolved.output_modifiers);
        extras.externs.set_const_inits(&resolved.const_inits);
        extras.externs.set_fixed_outputs(fixed_outputs(resolved));
        extras.output_types = resolved
            .output_map
            .iter()
            .map(|(name, (n, p))| (name.clone(), resolved.nodes[*n].meta().outs[*p].typ))
            .collect();

        // The runtime model's lifecycle classification, the one rule the
        // interpreter's fold applies, and the provenance the plan is
        // derived from.
        let classes = PolydatProgram::classify_lifecycle(
            &resolved.nodes,
            &resolved.wiring,
            &resolved.input_defs,
            &resolved.output_map,
            &resolved.output_modifiers,
        );
        let inventory = PolydatProgram::compute_node_inventory(&resolved.nodes, &resolved.wiring);
        let per_input = PolydatProgram::compute_dependents(
            &inventory.input_provenance,
            resolved.input_defs.len(),
        );
        extras.input_dependents = layout.expand_dependents(resolved, &per_input);
        extras.attribution = std::sync::Arc::new(Self::attribution_of(resolved));
        extras.folds = resolved.fold_sites();
        // Every node is a closure step, in node order.
        let count = resolved.nodes.len();
        extras.externs.set_regions(crate::EngineRegions::assemble(
            &Self::region_nodes(resolved),
            &(0..count)
                .map(|node| (crate::RegionKind::ClosureStep, vec![node]))
                .collect::<Vec<_>>(),
            &vec![Some(crate::NotNative::EngineBuildsNoNativeCode); count],
            Self::output_nodes(resolved),
        ));

        let mut steps = Vec::with_capacity(resolved.nodes.len());
        for (node_idx, (op, scratch)) in compiled_ops.into_iter().enumerate() {
            let node = resolved.nodes[node_idx].as_ref();
            let (takes_none, answers_none) = (node.accepts_none_inputs(), node.may_answer_none());
            // A node whose closure cannot say `None` is evaluated over
            // typed values to answer one.
            let typed = takes_none || (answers_none && !op.says_none());
            // A stand-in for a node whose constants are fixed at
            // initialization: the types of the node's own wires, which
            // a kernel's initialization relinks the step's op over.
            let late_own = node.late_template().map(|(_, base)| {
                let mut types = wire_types_of(resolved, node_idx);
                types.truncate(base.saturating_sub(1));
                types
            });
            steps.push(crate::compile::closures::P2Step {
                name: resolved.nodes[node_idx].meta().name.clone(),
                op,
                late_own,
                input_slots: layout.input_slots(resolved, node_idx),
                output_slots: layout.output_slots(resolved, node_idx),
                ref_output_starts: layout.ref_output_starts(resolved, node_idx),
                scratch,
                typed_eval: typed.then(|| wire_types_of(resolved, node_idx)),
                takes_none,
                answers_none,
                volatile: classes.nondeterministic[node_idx],
                constant: classes.lifecycle[node_idx] == crate::kernel::EvalLifecycle::CompileConst,
                side: crate::compile::is_side_channel(resolved.nodes[node_idx].as_ref()),
            });
        }
        let output_map = layout.named_outputs(resolved);
        let ref_slots = layout.ref_slot_mask(resolved);

        Ok((
            layout.coord_slots,
            layout.total_slots,
            steps,
            output_map,
            ref_slots,
            extras,
        ))
    }

    /// Shared: resolve nodes to JIT steps + slot layout.
    ///
    /// With `forward_extern_pairs`, the layout of a pure native kernel:
    /// a `__port_` passthrough of a by-reference extern forwards the
    /// extern's pair rather than copying its elements
    /// ([`forwards_extern_pair`], compiled_handles.md §3), and the plan
    /// records each such port (`ScratchPlan::forwarded`). A native
    /// cone's layout keeps the copy.
    ///
    /// With `pure`, the layout of a pure native kernel, which keeps no
    /// `None`: a step whose kit may answer `None` (a members kit, or a
    /// kit that answers `None` on every output) runs it wrapped by
    /// [`PureNoneReach`], so its `None` reaches `has_value` and
    /// `default_or` as a presence slot of its own, fails where another
    /// step or a host reads it, and is not observed where no one does
    /// (`jit::presence_slot_call`, engines.md §3.3). The presence slots
    /// follow the layout's slots.
    #[cfg(feature = "jit")]
    pub(crate) fn build_jit_layout(
        resolved: &ResolvedDag,
        forward_extern_pairs: bool,
        pure: bool,
    ) -> Result<JitLayout, String> {
        use crate::compile::jit::{JitOp, PortReach};
        let layout = slot_layout(resolved);
        let reach = pure.then(|| PureNoneReach::of(resolved));
        let mut total_slots = layout.total_slots;
        // Per output port given one, its presence slot.
        let mut presence_slots: HashMap<(usize, usize), usize> = HashMap::new();

        // Every step's scratch entries are placed in the state's
        // scratch as the steps are laid out (axiom S3): a reference
        // output's pair names its own entry, wherever the step runs,
        // or, for a forwarded extern port, the extern's stored value.
        let mut scratch = crate::compile::jit::ScratchPlan::default();
        let mut jit_steps = Vec::new();
        for (node_idx, node) in resolved.nodes.iter().enumerate() {
            if forward_extern_pairs && forwards_extern_pair(resolved, node_idx) {
                let ins = layout.input_slots(resolved, node_idx);
                let outs = layout.output_slots(resolved, node_idx);
                scratch.forwarded.push((ins[0], outs[0], node_idx));
                jit_steps.push((JitOp::Identity, ins, outs));
                continue;
            }
            let mut ins = layout.input_slots(resolved, node_idx);
            let mut outs = layout.output_slots(resolved, node_idx);
            // A reader of a presence slot: a copy hands it on as its own,
            // `has_value` is its presence, and `default_or` its value
            // where present and its fallback otherwise.
            let present = match resolved.wiring[node_idx].first() {
                Some(WireSource::NodeOutput(n, p)) if reach.is_some() => {
                    presence_slots.get(&(*n, *p)).copied()
                }
                _ => None,
            };
            if let Some(present) = present
                && PureNoneReach::is_copy(resolved, node_idx)
            {
                presence_slots.insert((node_idx, 0), present);
                // A copy a host reads by name, and only that read, sees
                // its source's `None`.
                if let Some(output) = reach.as_ref().and_then(|r| r.checked[node_idx].as_ref())
                    && let Some(WireSource::NodeOutput(n, p)) = resolved.wiring[node_idx].first()
                {
                    let source = resolved.nodes[*n].meta();
                    let shown =
                        crate::kernel::wire_as_written(output).unwrap_or_else(|| output.clone());
                    let op = crate::compile::jit::checked_copy(
                        &shown,
                        &source.name,
                        &source.outs[*p].name,
                    );
                    ins.insert(0, present);
                    jit_steps.push((op, ins, outs));
                    continue;
                }
            } else if let Some(present) = present {
                let op = if node.meta().name == "has_value" {
                    ins = vec![present];
                    JitOp::Identity
                } else {
                    ins.insert(0, present);
                    JitOp::SelectU64
                };
                jit_steps.push((op, ins, outs));
                continue;
            }
            let wire_types = wire_types_of(resolved, node_idx);
            let mut jit_op = crate::compile::jit::classify_node_typed(node.as_ref(), &wire_types);
            if let Some(ports) = reach.as_ref().and_then(|r| r.of_node(node_idx))
                && let Some(op) =
                    presence_step(node.as_ref(), &wire_types, &jit_op, ports, outs.len())
            {
                jit_op = op;
                for (p, _) in ports
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| **r == PortReach::Presence)
                {
                    presence_slots.insert((node_idx, p), total_slots);
                    outs.push(total_slots);
                    total_slots += 1;
                }
            }
            if matches!(jit_op, JitOp::Fallback) {
                return Err(format!(
                    "node '{}' has no native form and no kit; pure native code cannot run it",
                    node.meta().name
                ));
            }
            let base = scratch.elems.len();
            jit_op.place_scratch(base);
            let elems = jit_op.scratch_elems().to_vec();
            scratch.refs.extend(scratch_pairs(
                &node.meta().name,
                &layout.ref_output_starts(resolved, node_idx),
                &elems,
                base,
            ));
            scratch.elems.extend(elems);
            jit_steps.push((jit_op, ins, outs));
        }

        let output_map = layout.named_outputs(resolved);
        // The runtime model's lifecycle classification, the one rule the
        // interpreter's fold applies: a nondeterministic node, or one
        // downstream of it, is never current on any engine.
        let classes = PolydatProgram::classify_lifecycle(
            &resolved.nodes,
            &resolved.wiring,
            &resolved.input_defs,
            &resolved.output_map,
            &resolved.output_modifiers,
        );
        let volatile: Vec<usize> = (0..resolved.nodes.len())
            .filter(|&i| classes.nondeterministic[i])
            .collect();
        Ok((
            layout.coord_slots,
            total_slots,
            jit_steps,
            output_map,
            scratch,
            volatile,
        ))
    }

    /// The slots a pure-P3 kernel's raw readers must refuse and the
    /// port type of each named output, for typed decode
    /// (compiled_handles.md §4).
    #[cfg(feature = "jit")]
    fn jit_slot_info(resolved: &ResolvedDag) -> (Vec<bool>, HashMap<String, PortType>) {
        let layout = slot_layout(resolved);
        let guard = layout.ref_slot_mask(resolved);
        let types = resolved
            .output_map
            .iter()
            .map(|(name, (n, p))| (name.clone(), resolved.nodes[*n].meta().outs[*p].typ))
            .collect();
        (guard, types)
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn jit_push_pull_from(
        mut resolved: ResolvedDag,
    ) -> Result<crate::compile::jit::JitKernelPushPull, KernelError> {
        copy_checked_outputs(&mut resolved);
        let _coord_names = resolved.input_names();
        let (coord_count, total_slots, jit_steps, output_map, scratch, volatile) =
            Self::build_jit_layout(&resolved, true, true).map_err(Self::refused_by_pure_native)?;
        let (guard, types) = Self::jit_slot_info(&resolved);
        let deps = Self::pure_native_dependents(&resolved);
        let externs = Self::pure_native_externs(&resolved)?;
        let attribution = std::sync::Arc::new(Self::attribution_of(&resolved));
        let constant = Self::constant_nodes(&resolved);
        let constants: Vec<usize> = (0..constant.len()).filter(|&i| constant[i]).collect();
        let fold_sites = resolved.fold_sites();
        let alone = Self::side_channels(&resolved);
        let mut k = crate::compile::jit::compile_jit_push_pull(
            coord_count,
            total_slots,
            jit_steps,
            output_map,
            resolved.nodes,
            deps,
            externs,
            scratch,
            volatile,
            alone,
            constant,
        )
        .map_err(Self::refused_by_pure_native)?;
        k.set_slot_info(guard, types);
        k.set_attribution(attribution);
        // After the attribution, so a constant that fails at build names
        // its node as it would at evaluation.
        k.fold_constants(&constants, fold_sites)?;
        Ok(k)
    }

    /// Per node, and so per pure-native step, whether it is
    /// compile-constant, by the runtime model's lifecycle, the one rule
    /// every engine's fold applies. The pure tier compiles one function
    /// over every step; a constant step is a unit of its own that no run
    /// list holds, folded and seeded at build
    /// (`JitCore::fold_constants`).
    #[cfg(feature = "jit")]
    fn constant_nodes(resolved: &ResolvedDag) -> Vec<bool> {
        PolydatProgram::classify_lifecycle(
            &resolved.nodes,
            &resolved.wiring,
            &resolved.input_defs,
            &resolved.output_map,
            &resolved.output_modifiers,
        )
        .lifecycle
        .iter()
        .map(|lc| *lc == crate::kernel::EvalLifecycle::CompileConst)
        .collect()
    }

    /// Per input slot, the pure-native steps that read it, directly or
    /// not, from the program's provenance: what a write to the slot
    /// makes not current.
    #[cfg(feature = "jit")]
    fn pure_native_dependents(resolved: &ResolvedDag) -> Vec<Vec<usize>> {
        slot_layout(resolved).expand_dependents(
            resolved,
            &PolydatProgram::compute_dependents(
                &PolydatProgram::compute_provenance(&resolved.nodes, &resolved.wiring),
                resolved.input_defs.len(),
            ),
        )
    }

    /// Per node, and so per pure-native step, whether it is a side
    /// channel: such a step is a fusion unit of its own, so it fires
    /// when its own inputs change and not whenever a neighbor runs.
    #[cfg(feature = "jit")]
    fn side_channels(resolved: &ResolvedDag) -> Vec<bool> {
        resolved
            .nodes
            .iter()
            .map(|n| crate::compile::is_side_channel(n.as_ref()))
            .collect()
    }

    /// The nodes of a resolved graph as a region description names
    /// them: each node's function and the sorted names of its outputs.
    pub(crate) fn region_nodes(resolved: &ResolvedDag) -> Vec<(String, Vec<String>)> {
        let mut names: Vec<Vec<String>> = vec![Vec::new(); resolved.nodes.len()];
        for (name, (node, _)) in &resolved.output_map {
            names[*node].push(name.clone());
        }
        resolved
            .nodes
            .iter()
            .zip(names)
            .map(|(node, mut names)| {
                names.sort();
                (node.meta().name.clone(), names)
            })
            .collect()
    }

    /// The node that produces each named output of a resolved graph.
    pub(crate) fn output_nodes(resolved: &ResolvedDag) -> Vec<(String, usize)> {
        resolved
            .output_map
            .iter()
            .map(|(name, (node, _))| (name.clone(), *node))
            .collect()
    }

    /// [`Self::externs_of`] for the pure native engine, described as it
    /// places every program: one native function is the program, and
    /// every node is in it.
    #[cfg(feature = "jit")]
    fn pure_native_externs(
        resolved: &ResolvedDag,
    ) -> Result<crate::compile::externs::Externs, KernelError> {
        let mut externs = Self::externs_of(resolved).map_err(Self::refused_by_pure_native)?;
        externs.set_regions(crate::EngineRegions::assemble(
            &Self::region_nodes(resolved),
            &[(
                crate::RegionKind::NativeSegment,
                (0..resolved.nodes.len()).collect(),
            )],
            &[],
            Self::output_nodes(resolved),
        ));
        Ok(externs)
    }

    /// The extern inputs of a resolved graph, at the slots the layout
    /// gives them, with the graph's identity digest: every compiled
    /// kernel built from a resolved graph, raw constructors included,
    /// reports the canonical hash the graph has (scope_model.md §8).
    fn externs_of(resolved: &ResolvedDag) -> Result<crate::compile::externs::Externs, String> {
        let layout = slot_layout(resolved);
        let mut externs = crate::compile::externs::Externs::new(
            &resolved.input_defs,
            resolved.coord_count,
            &layout.input_starts,
            &resolved.cursor_schemas,
            &shared_outputs_of(resolved),
            resolved.ledger.clone(),
        )?;
        externs.set_resources(resolved.resources.clone());
        externs.set_graph_identity(resolved.graph_identity());
        externs.set_output_names(&resolved.output_order);
        externs.set_listed_outputs(resolved.listed.clone());
        externs.set_dataset_sources(dataset_sources_of_outputs(resolved));
        externs.set_output_modifiers(&resolved.output_modifiers);
        externs.set_const_inits(&resolved.const_inits);
        externs.set_fixed_outputs(fixed_outputs(resolved));
        Ok(externs)
    }

    /// Pure native code, raw; see [`Self::try_compile_pure_jit`].
    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub(crate) fn try_compile_pure_jit_raw(
        self,
    ) -> Result<crate::compile::jit::JitKernelRaw, KernelError> {
        let resolved = self.resolve().map_err(KernelError::Assembly)?;
        Self::jit_raw_from(resolved, None)
    }

    // ── The typed tier constructors (feature `bench-tiers`) ──────
    //
    // The same kernels [`Self::compile_slots`] builds, returned as
    // their own types instead of `Box<dyn SlotKernel>`.
    //
    // There is one contract — [`Kernel`](crate::kernel::Kernel) and the
    // [`SlotKernel`](crate::compile::SlotKernel) that extends it — and
    // these do not add a second. They change only how a caller *holds*
    // it: a boxed kernel dispatches, a named one monomorphizes, and
    // both are bound by the same trait with the same semantics.
    //
    // The normative path is `compile_slots`, which picks an engine from
    // a runtime value and therefore cannot return a statically known
    // type. Only a caller that knows its tier at compile time can use
    // these, and only one kind of caller does: a benchmark measuring a
    // tier, which otherwise measures the dispatch instead of the
    // kernel. On the engine ladder that difference is about a fifth of
    // the native tier's per-cycle cost, which is large enough to hide
    // the regressions the ladder exists to catch.
    //
    // Off by default, so an ordinary build and anything a consumer
    // links has exactly one door to a kernel.

    /// The closure tier with no provenance, as its own type.
    #[cfg(feature = "bench-tiers")]
    pub fn compile_closures_raw(
        self,
    ) -> Result<crate::compile::closures::CompiledKernelRaw, KernelError> {
        let resolved = self.resolve_with_log(None)?;
        let (coord_count, total_slots, steps, output_map, ref_slots, mut extras) =
            Self::build_p2_layout(&resolved).map_err(Self::refused_by_closures)?;
        extras.nodes = std::sync::Arc::new(resolved.nodes);
        crate::compile::closures::CompiledKernelRaw::new(
            coord_count,
            total_slots,
            steps,
            output_map,
            ref_slots,
            extras,
        )
    }

    /// The native tier with no provenance, as its own type.
    #[cfg(all(feature = "bench-tiers", feature = "jit"))]
    pub fn compile_native_raw(
        self,
    ) -> Result<crate::compile::hybrid::HybridKernelRaw, KernelError> {
        let resolved = self.resolve_with_log(None)?;
        Ok(Self::hybrid_from(resolved)?.into_raw())
    }

    /// Pure native code with no provenance, as its own type.
    #[cfg(all(feature = "bench-tiers", feature = "jit"))]
    pub fn compile_pure_native_raw(self) -> Result<crate::compile::jit::JitKernelRaw, KernelError> {
        self.try_compile_pure_jit_raw()
    }

    /// Where each node lives, for the failure path (engines.md §3.4):
    /// its name, the outputs it feeds, and `(first slot, port type)`
    /// per input port, so a compiled kernel can report a step's failure as the
    /// interpreter reports the node's.
    pub(crate) fn attribution_of(resolved: &ResolvedDag) -> crate::compile::Attribution {
        let layout = slot_layout(resolved);
        let sites = resolved
            .nodes
            .iter()
            .enumerate()
            .map(|(node_idx, node)| {
                let mut outputs: Vec<String> = resolved
                    .output_map
                    .iter()
                    .filter(|(_, (n, _))| *n == node_idx)
                    .map(|(name, _)| name.clone())
                    .collect();
                outputs.sort();
                // Each input as the node reads it: its slot, and the
                // type the node reads the wire as (`read_type`).
                let (slots, wires): (Vec<usize>, Vec<PortType>) = resolved.wiring[node_idx]
                    .iter()
                    .map(|source| match source {
                        WireSource::Input(c) => (
                            layout.input_starts.get(*c).copied().unwrap_or(*c),
                            resolved
                                .input_defs
                                .get(*c)
                                .map(|d| d.port_type)
                                .unwrap_or(PortType::U64),
                        ),
                        WireSource::NodeOutput(u, p) => (
                            layout.port_offsets[*u][*p],
                            resolved.nodes[*u].meta().outs[*p].typ,
                        ),
                    })
                    .unzip();
                let inputs = slots
                    .into_iter()
                    .zip(read_types_of(node.as_ref(), wires))
                    .collect();
                crate::compile::NodeSite {
                    shown: crate::kernel::engines::failure_label(
                        &node.meta().name,
                        &outputs,
                        &resolved.labels,
                    ),
                    name: node.meta().name.to_string(),
                    outputs,
                    inputs,
                }
            })
            .collect();
        crate::compile::Attribution {
            sites,
            context: resolved.context.clone(),
        }
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn jit_raw_from(
        mut resolved: ResolvedDag,
        rounds: Option<&RoundsSpec>,
    ) -> Result<crate::compile::jit::JitKernelRaw, KernelError> {
        if rounds.is_none() {
            copy_checked_outputs(&mut resolved);
        }
        let _coord_names = resolved.input_names();
        // A body run as rounds keeps its extern ports' copies: a round
        // writes the pairs of the inputs it carries itself, so the
        // extern table is not their owner, and a forward would tie what
        // a step reads to what a step of the round before wrote. It keeps
        // its steps' `None` as the tier does without presence slots too:
        // a round leaves its code at a step's `None`, and the fold goes
        // on over typed values from that round (`library::fold`), on the
        // fold's own program, which carries the `None` on native.
        let (coord_count, total_slots, jit_steps, output_map, scratch, volatile) =
            Self::build_jit_layout(&resolved, rounds.is_none(), rounds.is_none())
                .map_err(Self::refused_by_pure_native)?;
        let (guard, types) = Self::jit_slot_info(&resolved);
        let deps = Self::pure_native_dependents(&resolved);
        let externs = Self::pure_native_externs(&resolved)?;
        let attribution = std::sync::Arc::new(Self::attribution_of(&resolved));
        let constant = Self::constant_nodes(&resolved);
        let constants: Vec<usize> = (0..constant.len()).filter(|&i| constant[i]).collect();
        let fold_sites = resolved.fold_sites();
        let alone = Self::side_channels(&resolved);
        let mut k = crate::compile::jit::compile_jit_raw_with(
            coord_count,
            total_slots,
            jit_steps,
            output_map,
            resolved.nodes,
            deps,
            externs,
            scratch,
            volatile,
            alone,
            constant,
            rounds,
        )
        .map_err(Self::refused_by_pure_native)?;
        k.set_slot_info(guard, types);
        k.set_attribution(attribution);
        // After the attribution, so a constant that fails at build names
        // its node as it would at evaluation.
        k.fold_constants(&constants, fold_sites)?;
        Ok(k)
    }

    /// Compile the conservative perfect-ordinal Tier-1 SIMD execution plan.
    ///
    /// Ordinary [`Self::compile`] semantics are unchanged. This explicit surface
    /// retains the selected scalar DAG as a fallback and synthesizes a second,
    /// register-typed DAG for one named output and driving cursor input.
    #[cfg(feature = "jit")]
    #[doc(hidden)]
    pub fn try_compile_tier1_simd_ordinal(
        self,
        driving_input: &str,
        output: &str,
    ) -> Result<crate::compile::simd_tier1::Tier1SimdExecutor, KernelError> {
        // The executor is native code over one output's cone; a graph
        // it cannot plan is refused as an engine refuses one.
        let refused = |reason: String| KernelError::Refused {
            engine: Engine::Native(crate::Provenance::Raw),
            reason: format!("the Tier-1 SIMD ordinal executor: {reason}"),
        };
        let resolved = self.resolve().map_err(|error| {
            refused(
                crate::compile::simd_tier1::Tier1SimdError::VectorGraphBuild(error.to_string())
                    .to_string(),
            )
        })?;
        crate::compile::simd_tier1::compile_tier1_ordinal(resolved, driving_input, output)
            .map_err(|error| refused(error.to_string()))
    }

    fn hybrid_from(
        resolved: ResolvedDag,
    ) -> Result<crate::compile::hybrid::HybridKernel, KernelError> {
        let _coord_names = resolved.input_names();
        let layout = slot_layout(&resolved);

        let output_map = layout.named_outputs(&resolved);
        let input_widths: Vec<usize> = resolved
            .input_defs
            .iter()
            .map(|d| d.port_type.slot_width())
            .collect();

        let ref_slots = layout.ref_slot_mask(&resolved);
        let input_types: Vec<PortType> = resolved.input_defs.iter().map(|d| d.port_type).collect();
        let externs = Self::externs_of(&resolved).map_err(Self::refused_by_native)?;
        let attribution = std::sync::Arc::new(Self::attribution_of(&resolved));
        let fold_sites = resolved.fold_sites();
        // The runtime model's lifecycle classification, the one rule the
        // interpreter's fold applies.
        let classes = PolydatProgram::classify_lifecycle(
            &resolved.nodes,
            &resolved.wiring,
            &resolved.input_defs,
            &resolved.output_map,
            &resolved.output_modifiers,
        );
        let constant: Vec<bool> = classes
            .lifecycle
            .iter()
            .map(|lc| *lc == crate::kernel::EvalLifecycle::CompileConst)
            .collect();
        crate::compile::hybrid::build_hybrid(
            resolved.nodes,
            &resolved.wiring,
            layout.coord_slots,
            layout.total_slots,
            &layout.port_offsets,
            &layout.input_starts,
            &input_widths,
            output_map,
            ref_slots,
            &input_types,
            externs,
            constant,
            classes.nondeterministic,
            attribution,
            fold_sites,
        )
    }

    /// Internal: validate, resolve wiring, insert adapters, topological sort.
    /// Report the compiled form each node has
    /// (`CompileEvent::CompileLevelSelected`), a property of the node
    /// and its wire types, so the log is the same on every engine
    /// (engines.md §7): a native form, a compiled `u64` op, a slot
    /// kit, a slot copy, or interpretation only. A node is named by
    /// the output it produces when it produces one.
    fn log_forms(resolved: &ResolvedDag, log: &mut crate::dsl::events::CompileEventLog) {
        for (node_idx, node) in resolved.nodes.iter().enumerate() {
            let wire_types = wire_types_of(resolved, node_idx);
            // Without the `jit` feature there is no native form to
            // report: every node reaches its closure, its slot copy, or
            // interpretation, which the arms below name.
            #[cfg(feature = "jit")]
            let native = !matches!(
                crate::compile::jit::classify_node_typed(node.as_ref(), &wire_types),
                crate::compile::jit::JitOp::Fallback
            );
            #[cfg(not(feature = "jit"))]
            let native = false;
            let level = if native {
                "native"
            } else {
                match node_step_op(node.as_ref(), &wire_types) {
                    Some((crate::compile::closures::StepOp::Copy, _)) => "slot copy",
                    Some((
                        crate::compile::closures::StepOp::U64(_)
                        | crate::compile::closures::StepOp::U64Maybe(_),
                        _,
                    )) => "compiled u64 op",
                    Some((
                        crate::compile::closures::StepOp::Slot(_)
                        | crate::compile::closures::StepOp::Maybe(_),
                        _,
                    )) => "slot kit",
                    None => "interpreted",
                }
            };
            let name = resolved
                .output_map
                .iter()
                .find(|(_, (ni, _))| *ni == node_idx)
                .map(|(n, _)| n.clone())
                .unwrap_or_else(|| node.meta().name.clone());
            log.push(crate::dsl::events::CompileEvent::CompileLevelSelected {
                node: name,
                level: level.to_string(),
            });
        }
    }

    /// Close the log with the program's shape
    /// (`CompileEvent::Summary`): the resolved node and output counts,
    /// the same on every engine, and the constants the build folded,
    /// counted from the log itself.
    fn log_summary(
        log: Option<&mut crate::dsl::events::CompileEventLog>,
        nodes: usize,
        outputs: usize,
    ) {
        if let Some(log) = log {
            let constants_folded = log
                .events()
                .iter()
                .filter(|e| matches!(e, crate::dsl::events::CompileEvent::ConstantFolded { .. }))
                .count();
            log.push(crate::dsl::events::CompileEvent::Summary {
                nodes,
                outputs,
                constants_folded,
            });
        }
    }

    /// Resolve with no log. Only the pure-native paths take it, and
    /// those need code generation, so it is gated as they are.
    #[cfg(feature = "jit")]
    fn resolve(self) -> Result<ResolvedDag, AssemblyError> {
        self.resolve_with_log(None)
    }

    fn resolve_with_log(
        mut self,
        mut log: Option<&mut crate::dsl::events::CompileEventLog>,
    ) -> Result<ResolvedDag, AssemblyError> {
        // Consts first: a captured const adds inputs, which the variance
        // and extern passes below see like any other.
        self.capture_consts()?;
        // A coordinate is one of two kinds, both positioned by the host
        // with `put_coordinates`: a `u64`, or a register word of two `u64`
        // limbs under the lane view of its declared register type. It
        // holds no value of another type. Typed otherwise, its readers
        // would take the number for what it is not, each engine in its
        // own way: a node body truncates it to a narrow type or refuses
        // it as a float, native code reads the word as it is, and a
        // by-reference type reads it as a pointer.
        let typed_coordinates: Vec<(String, PortType)> = self
            .input_defs
            .iter()
            .filter(|d| {
                d.kind == crate::kernel::InputKind::Coordinate
                    && d.port_type != PortType::U64
                    && crate::ast::RegLanes::of(d.port_type).is_none()
            })
            .map(|d| (d.name.clone(), d.port_type))
            .collect();
        if !typed_coordinates.is_empty() {
            return Err(AssemblyError::TypedCoordinates(typed_coordinates));
        }
        // A register coordinate starts as the zero word under its
        // declared lane view, as a `u64` coordinate starts at zero.
        for d in &mut self.input_defs {
            if d.kind == crate::kernel::InputKind::Coordinate
                && let Some(lanes) = crate::ast::RegLanes::of(d.port_type)
            {
                d.default = crate::ast::Value::Reg128(crate::ast::Bits128([0, 0]), lanes);
            }
        }
        // Input variance (input_variance.md §4). An input whose type the
        // compiler inferred rather than the author declared is *open*:
        // by the host's setting it keeps its inferred type, stops the
        // build, or takes any value, converted in front of its readers
        // by a node placed below. Coordinates are never open: they are
        // positioned with `put_coordinates` and are a `u64` or a register
        // word, as declared. Nor is the
        // slot of an enclosing scope's shared cell: the cell's type is
        // its declaration's.
        let open: Vec<usize> = self
            .input_defs
            .iter()
            .enumerate()
            .filter(|(_, d)| {
                d.kind != crate::kernel::InputKind::Coordinate
                    && d.type_origin == crate::kernel::TypeOrigin::Inferred
                    && d.port_type != PortType::Dyn
                    && !self.cell_inputs.contains(&d.name)
            })
            .map(|(i, _)| i)
            .collect();
        let variance_level = match self.input_variance {
            crate::dsl::compile::InputVariance::Fixed => None,
            crate::dsl::compile::InputVariance::Error => {
                if !open.is_empty() {
                    return Err(AssemblyError::OpenInputs(
                        open.iter()
                            .map(|&i| {
                                (
                                    self.input_defs[i].name.clone(),
                                    self.input_defs[i].port_type,
                                )
                            })
                            .collect(),
                    ));
                }
                None
            }
            crate::dsl::compile::InputVariance::Warn => {
                Some(crate::dsl::events::EventLevel::Warning)
            }
            crate::dsl::compile::InputVariance::Info => Some(crate::dsl::events::EventLevel::Info),
        };
        if variance_level.is_some() {
            for &i in &open {
                let def = &mut self.input_defs[i];
                def.converts_to = Some(def.port_type);
                def.port_type = PortType::Dyn;
            }
        }
        // An input starts with its default, which enters the slot as a
        // write does and is held to the same rule, by the slot's type:
        // an opened input's `dyn` slot takes any default, and its
        // converter converts it. The default is kept as the slot holds
        // it, under the type's carrier, so a slot holds one shape of
        // value from the start on every engine.
        // A starting value the front end refused for its range is the
        // same error, in declaration order with the rest.
        for d in &mut self.input_defs {
            if let Some((_, ty, value)) = self.refused_defaults.iter().find(|(n, ..)| *n == d.name)
            {
                return Err(AssemblyError::InputDefault(
                    crate::kernel::WriteError::OutOfRange {
                        slot: d.name.clone(),
                        expected: *ty,
                        value: value.clone(),
                    },
                ));
            }
            if d.kind != crate::kernel::InputKind::Coordinate {
                let default = std::mem::replace(&mut d.default, crate::ast::Value::None);
                d.default = crate::kernel::WriteError::admit(&d.name, d.port_type, default)
                    .map_err(AssemblyError::InputDefault)?;
            }
        }
        // An extern without a default is `None` until the host sets it,
        // and every consumer reads `None` through it; the log names each
        // one so a host knows what it must set (engines.md §3.3).
        // A cursor's slots are `None` until narrowed by design and are
        // not externs a host sets by value.
        if let Some(log) = log.as_deref_mut() {
            let cursor_slot = |name: &str| {
                self.cursor_schemas
                    .iter()
                    .any(|s| name.starts_with(&format!("{}__cursor", s.name)))
            };
            for def in &self.input_defs {
                if matches!(
                    def.kind,
                    crate::kernel::InputKind::ExternalWrite
                        | crate::kernel::InputKind::IterationExtern
                ) && def.default == crate::ast::Value::None
                    && !cursor_slot(&def.name)
                {
                    log.push(crate::dsl::events::CompileEvent::ExternWithoutDefault {
                        name: def.name.clone(),
                        port_type: def.port_type.to_string(),
                    });
                }
            }
        }
        // Build name → index map for nodes
        let mut name_to_idx: HashMap<String, usize> = HashMap::new();
        for (i, pn) in self.nodes.iter().enumerate() {
            if name_to_idx.contains_key(&pn.name) {
                return Err(AssemblyError::DuplicateNode(pn.name.clone()));
            }
            name_to_idx.insert(pn.name.clone(), i);
        }

        // Build input name → index map (covers both coords and captures)
        let input_to_idx: HashMap<String, usize> = self
            .input_defs
            .iter()
            .enumerate()
            .map(|(i, d)| (d.name.clone(), i))
            .collect();

        // Validate arity
        for pn in &self.nodes {
            let expected = pn.node.meta().wire_inputs().len();
            let got = pn.inputs.len();
            if expected != got {
                return Err(AssemblyError::ArityMismatch {
                    node_name: sink_shown(&self.call_labels, &pn.name, &pn.node.meta().name),
                    expected,
                    got,
                });
            }
        }

        let mut all_nodes: Vec<PendingNode> = Vec::new();
        let mut all_name_to_idx: HashMap<String, usize> = HashMap::new();
        let mut adapter_count = 0usize;
        let mut assertion_count = 0usize;
        let strict_values = self.strict_values;
        let strict = self.strict;
        // The assertions this pass inserts, by node index, with the
        // constraint each enforces: the structural mark
        // `constraint_proof` reads to accept an upstream guard.
        let mut inserted_guards: HashMap<usize, crate::dsl::const_constraints::ConstConstraint> =
            HashMap::new();
        // Nodes whose output the author declared `volatile`: never
        // constants, whatever their inputs.
        let volatile_nodes: std::collections::HashSet<String> = self
            .output_modifiers
            .iter()
            .filter(|(_, m)| m.is_volatile())
            .filter_map(|(name, _)| match self.outputs.get(name) {
                Some(WireRef::Node(node, _)) => Some(node.clone()),
                _ => None,
            })
            .collect();

        for pn in self.nodes {
            let idx = all_nodes.len();
            all_name_to_idx.insert(pn.name.clone(), idx);
            all_nodes.push(pn);
        }

        let mut resolved_wiring: Vec<Vec<WireSource>> = Vec::new();
        // One converter per (input, target type), shared by its readers.
        let mut converters: HashMap<(usize, PortType), usize> = HashMap::new();
        // One `f64` widening per narrow float wire, shared by every
        // untyped reader of that wire.
        let mut widenings: HashMap<WireSource, usize> = HashMap::new();

        for node_idx in 0..all_nodes.len() {
            let mut node_wiring = Vec::new();

            for (port_idx, wire_ref) in all_nodes[node_idx].inputs.clone().iter().enumerate() {
                let port = all_nodes[node_idx].node.meta().wire_inputs()[port_idx].clone();
                let expected_type = port.typ;

                let (source, source_type) = match wire_ref {
                    WireRef::Input(name) => {
                        let input_idx = input_to_idx
                            .get(name)
                            .ok_or_else(|| AssemblyError::UnknownWire(name.clone()))?;
                        let source_type = self.input_defs[*input_idx].port_type;
                        (WireSource::Input(*input_idx), source_type)
                    }
                    WireRef::Node(name, out_port) => {
                        let src_idx = all_name_to_idx
                            .get(name)
                            .ok_or_else(|| AssemblyError::UnknownWire(name.clone()))?;
                        let src_type = all_nodes[*src_idx].node.meta().outs[*out_port].typ;
                        (WireSource::NodeOutput(*src_idx, *out_port), src_type)
                    }
                };

                // A port that takes the wire as it is gets no
                // adapter and no check: converting the value would
                // change what the node reads. The port says so
                // itself (`Port::accepts_any_type`), so the check stays
                // on for the node's other ports, such as `pick`'s `Bool`
                // selectors.
                //
                // A `Dyn` input feeding a typed port reads through a
                // converter to that type (input_variance.md §5), placed
                // once per input and type and shared by every reader.
                //
                // An `f32` or `f16` wire is carried as its bit pattern
                // in `Value::U64`. A reader that reads the value by its
                // variant alone (`Port::untyped_reader`), and a `Dyn`
                // port, whose values are known by their variant, would
                // take that pattern for an integer, so such a port
                // reads the wire through the catalog's exact widening
                // to `f64` (type_system.md §2.3), placed once per wire
                // and shared by every such reader.
                // The type a free widening (`read_type`) makes the
                // sink read the wire as, when one does.
                let mut aliased_to = None;
                if matches!(source_type, PortType::F32 | PortType::F16)
                    && (port.untyped_reader || expected_type == PortType::Dyn)
                {
                    let widen_idx = match widenings.get(&source) {
                        Some(&idx) => idx,
                        None => {
                            let adapter = auto_adapter(source_type, PortType::F64)
                                .expect("the catalog widens every narrow float to f64");
                            let adapter_name = format!("__adapt_{adapter_count}");
                            adapter_count += 1;
                            let idx = all_nodes.len();
                            if let Some(ref mut log) = log {
                                let from_name = match wire_ref {
                                    WireRef::Input(n) | WireRef::Node(n, _) => n.clone(),
                                };
                                log.push(crate::dsl::events::CompileEvent::TypeWidening {
                                    from: source_type.to_keyword(),
                                    to: PortType::F64.to_keyword(),
                                    context: format!("{from_name} → {}", all_nodes[node_idx].name),
                                });
                            }
                            all_name_to_idx.insert(adapter_name.clone(), idx);
                            while resolved_wiring.len() <= idx {
                                resolved_wiring.push(Vec::new());
                            }
                            resolved_wiring[idx] = vec![source.clone()];
                            all_nodes.push(PendingNode {
                                name: adapter_name,
                                node: adapter,
                                inputs: vec![],
                                strict_values: None,
                            });
                            widenings.insert(source, idx);
                            idx
                        }
                    };
                    node_wiring.push(WireSource::NodeOutput(widen_idx, 0));
                } else if source_type == PortType::Dyn
                    && !port.accepts_any_type
                    && expected_type != PortType::Dyn
                {
                    let WireSource::Input(input_idx) = source else {
                        unreachable!("only an input slot is typed `Dyn`")
                    };
                    let conv_idx = match converters.get(&(input_idx, expected_type)) {
                        Some(&idx) => idx,
                        None => {
                            let converter = crate::convert::InputConverter::new(
                                &self.input_defs[input_idx].name,
                                expected_type,
                            );
                            let conv_name = converter.meta().name.clone();
                            let idx = all_nodes.len();
                            all_name_to_idx.insert(conv_name.clone(), idx);
                            while resolved_wiring.len() <= idx {
                                resolved_wiring.push(Vec::new());
                            }
                            resolved_wiring[idx] = vec![source.clone()];
                            all_nodes.push(PendingNode {
                                name: conv_name,
                                node: Box::new(converter),
                                inputs: vec![],
                                strict_values: None,
                            });
                            converters.insert((input_idx, expected_type), idx);
                            idx
                        }
                    };
                    node_wiring.push(WireSource::NodeOutput(conv_idx, 0));
                } else if port.accepts_any_type
                    || source_type == expected_type
                    || expected_type == PortType::Dyn
                {
                    // A `Dyn` port, which a polymorphic port is when
                    // its type is taken from a `Dyn` input (such as
                    // `default_or`'s fallback beside a `Dyn` value),
                    // holds a value of any type as it is.
                    node_wiring.push(source);
                } else if let Some(adapter) = auto_adapter(source_type, expected_type) {
                    if strict {
                        return Err(AssemblyError::Other(format!(
                            "strict mode: implicit type coercion {source_type} → {expected_type} \
                             into {}. Use an explicit conversion function (e.g., to_f64, \
                             to_i64, trunc_u64).",
                            sink_shown(
                                &self.call_labels,
                                &all_nodes[node_idx].name,
                                &all_nodes[node_idx].node.meta().name
                            )
                        )));
                    }
                    // A widening whose carrier word is the same in both
                    // types is no node: the sink reads the producer's
                    // output itself, as a value of its port's type
                    // (`read_type`), so it costs nothing on any engine.
                    let free = is_word_widening(source_type, expected_type);
                    if let Some(ref mut log) = log {
                        let from_name = match wire_ref {
                            WireRef::Input(n) => n.clone(),
                            WireRef::Node(n, _) => n.clone(),
                        };
                        let to_name = all_nodes[node_idx].name.clone();
                        log.push(
                            if free || is_lossless_widening(source_type, expected_type) {
                                crate::dsl::events::CompileEvent::TypeWidening {
                                    from: source_type.to_keyword(),
                                    to: expected_type.to_keyword(),
                                    context: format!("{from_name} → {to_name}"),
                                }
                            } else {
                                crate::dsl::events::CompileEvent::TypeAdapterInserted {
                                    from_node: from_name,
                                    to_node: to_name,
                                    adapter: format!("{source_type:?}→{expected_type:?}"),
                                }
                            },
                        );
                    }
                    if free {
                        aliased_to = Some(expected_type);
                        node_wiring.push(source);
                    } else {
                        let adapter_name = format!("__adapt_{adapter_count}");
                        adapter_count += 1;
                        let adapter_idx = all_nodes.len();
                        all_name_to_idx.insert(adapter_name.clone(), adapter_idx);

                        while resolved_wiring.len() <= adapter_idx {
                            resolved_wiring.push(Vec::new());
                        }
                        resolved_wiring[adapter_idx] = vec![source];

                        // The adapter converts for the sink, so it is
                        // written in the sink's scope and linted under
                        // that scope's pragmas.
                        let sink_mark = all_nodes[node_idx].strict_values;
                        all_nodes.push(PendingNode {
                            name: adapter_name,
                            node: adapter,
                            inputs: vec![],
                            strict_values: sink_mark,
                        });

                        node_wiring.push(WireSource::NodeOutput(adapter_idx, 0));
                    }
                } else {
                    let from_name = wire_shown(&self.call_labels, wire_ref, |n| {
                        all_nodes[all_name_to_idx[n]].node.meta().name.clone()
                    });
                    let sink = &all_nodes[node_idx];
                    return Err(AssemblyError::TypeMismatch {
                        from_node: from_name,
                        from_port: match wire_ref {
                            WireRef::Input(_) => 0,
                            WireRef::Node(_, p) => *p,
                        },
                        from_type: source_type,
                        to_node: sink_shown(&self.call_labels, &sink.name, &sink.node.meta().name),
                        to_port: port_idx,
                        to_type: expected_type,
                    });
                }

                // === Strict-wire assertion insertion (graph_compiler.md §2) ===
                //
                // After a wire is resolved (and any type adapter
                // inserted), the sink port's declared `constraint`
                // is checked. A compile-time constant source is
                // checked now in every scope, and a violation stops
                // the build: the call has no answer for any input
                // (`mod_wire(x, 0)`). Under strict_values, as the
                // scope the sink was written in sets it (a module
                // body's own pragmas, or the program's), the guard
                // this pass inserted for the same constraint needs no
                // second guard, and any other source gets an
                // `AssertValue` spliced in front of the sink.
                let sink_port = &all_nodes[node_idx].node.meta().wire_inputs()[port_idx];
                if let Some(constraint) = sink_port.constraint {
                    let last_source = node_wiring.last().expect("wire just pushed").clone();
                    let strict = all_nodes[node_idx].strict_values.unwrap_or(strict_values);
                    let proof = match constraint_proof(
                        &all_nodes,
                        &resolved_wiring,
                        &inserted_guards,
                        &volatile_nodes,
                        &last_source,
                        aliased_to,
                        &constraint,
                    ) {
                        proof @ ConstraintProof::Violated { .. } => proof,
                        proof if strict => proof,
                        _ => ConstraintProof::NotChecked,
                    };
                    if let ConstraintProof::Violated { value, message } = &proof {
                        let sink = &all_nodes[node_idx];
                        // A parser's own message says what it refused.
                        let detail = match constraint {
                            crate::dsl::const_constraints::ConstConstraint::StrParser(_) => {
                                format!(" ({message})")
                            }
                            _ => String::new(),
                        };
                        // Under strict_values the message names the
                        // pragma; elsewhere it says why a constant is
                        // refused where a value at cycle time is not.
                        let (head, tail) = if strict {
                            ("strict_values: ", "")
                        } else {
                            ("", ": the call has no answer for any input")
                        };
                        return Err(AssemblyError::Other(format!(
                            "{head}port '{}' of {} must be {}, but its \
                             source is the constant {value}{detail}{tail}",
                            sink_port.name,
                            sink_shown(&self.call_labels, &sink.name, &sink.node.meta().name),
                            crate::library::assertions::describe_constraint(&constraint),
                        )));
                    }
                    if matches!(proof, ConstraintProof::Unproven) {
                        let assert_name = format!("__assert_v_{assertion_count}");
                        assertion_count += 1;
                        let assert_idx = all_nodes.len();

                        if let Some(ref mut log) = log {
                            let from_name = match wire_ref {
                                WireRef::Input(n) => n.clone(),
                                WireRef::Node(n, _) => n.clone(),
                            };
                            log.push(crate::dsl::events::CompileEvent::AssertionInserted {
                                from_node: from_name,
                                to_node: all_nodes[node_idx].name.clone(),
                                kind: format!("{:?} value-assert {:?}", expected_type, constraint),
                            });
                        }

                        all_name_to_idx.insert(assert_name.clone(), assert_idx);
                        let assert_wiring = vec![last_source];
                        while resolved_wiring.len() <= assert_idx {
                            resolved_wiring.push(Vec::new());
                        }
                        resolved_wiring[assert_idx] = assert_wiring;

                        all_nodes.push(PendingNode {
                            name: assert_name,
                            node: crate::library::assertions::assert_value_node(
                                expected_type,
                                constraint,
                            ),
                            inputs: vec![],
                            strict_values: None,
                        });
                        inserted_guards.insert(assert_idx, constraint);

                        // Replace the just-pushed source with the
                        // assertion's output.
                        *node_wiring.last_mut().unwrap() = WireSource::NodeOutput(assert_idx, 0);
                    } else if let Some(ref mut log) = log {
                        let from_name = match wire_ref {
                            WireRef::Input(n) => n.clone(),
                            WireRef::Node(n, _) => n.clone(),
                        };
                        log.push(crate::dsl::events::CompileEvent::AssertionSkipped {
                            from_node: from_name,
                            to_node: all_nodes[node_idx].name.clone(),
                            reason: proof.skip_reason().into(),
                        });
                    }
                }
            }

            // === A node's rule over the inputs the build knows ===
            //
            // A node may state a rule over several of its inputs and
            // constants (`PolydatNode::check_constant_inputs`); the
            // wires that are compile-time constants are checked now,
            // in every scope, and a break is refused in the words a
            // port constraint's refusal uses.
            {
                let constant = |w: usize| match node_wiring.get(w) {
                    Some(WireSource::NodeOutput(idx, port)) => constant_output(
                        &all_nodes,
                        &resolved_wiring,
                        &inserted_guards,
                        &volatile_nodes,
                        *idx,
                        *port,
                        CONSTANT_DEPTH,
                    ),
                    _ => None,
                };
                let sink = &all_nodes[node_idx];
                if let Err(refusal) = sink.node.check_constant_inputs(&constant) {
                    let ports = sink.node.meta().wire_inputs();
                    let port = ports.get(refusal.input).map_or("?", |p| p.name.as_str());
                    let value = constant(refusal.input)
                        .map_or_else(|| "?".to_string(), |v| v.to_display_string());
                    return Err(AssemblyError::Other(format!(
                        "port '{port}' of {} must be {}, but its source is the \
                         constant {value}: the call has no answer for any input",
                        sink_shown(&self.call_labels, &sink.name, &sink.node.meta().name),
                        refusal.must_be,
                    )));
                }
            }

            while resolved_wiring.len() <= node_idx {
                resolved_wiring.push(Vec::new());
            }
            resolved_wiring[node_idx] = node_wiring;
        }

        while resolved_wiring.len() < all_nodes.len() {
            resolved_wiring.push(Vec::new());
        }

        // --- Node fusion optimization ---
        //
        // Recognize fusible subgraph patterns and replace them with
        // semantically equivalent fused nodes (graph_compiler.md §5.2).
        {
            let rules = crate::compile::fusion::default_rules();
            if !rules.is_empty() {
                // Collect node indices that are directly referenced by outputs.
                // These nodes must not be consumed as interior nodes by fusion.
                let mut output_nodes: Vec<usize> = Vec::new();
                for wire_ref in self.outputs.values() {
                    if let WireRef::Node(node_name, _) = wire_ref
                        && let Some(&idx) = all_name_to_idx.get(node_name)
                    {
                        output_nodes.push(idx);
                    }
                }

                // Convert to Option<Box<dyn PolydatNode>> for the fusion
                // pass, which replaces nodes in place, so each index
                // keeps its scope mark for the round-trip lint.
                let marks: Vec<Option<bool>> =
                    all_nodes.iter().map(|pn| pn.strict_values).collect();
                let mut opt_nodes: Vec<Option<Box<dyn PolydatNode>>> =
                    all_nodes.into_iter().map(|pn| Some(pn.node)).collect();

                let fused_count = crate::compile::fusion::apply_fusions(
                    &mut opt_nodes,
                    &mut resolved_wiring,
                    &mut all_name_to_idx,
                    &rules,
                    &output_nodes,
                );
                if fused_count > 0
                    && let Some(ref mut log) = log
                {
                    log.push(crate::dsl::events::CompileEvent::FusionApplied {
                        pattern: "subgraph".into(),
                        nodes_replaced: fused_count,
                    });
                }

                // Convert back, rebuilding PendingNode wrappers.
                // Fused-away nodes (None) get placeholder names.
                all_nodes = opt_nodes
                    .into_iter()
                    .enumerate()
                    .map(|(i, opt)| PendingNode {
                        name: all_name_to_idx
                            .iter()
                            .find(|&(_, &idx)| idx == i)
                            .map(|(n, _)| n.clone())
                            .unwrap_or_else(|| format!("__removed_{i}")),
                        node: opt.unwrap_or_else(|| {
                            Box::new(crate::library::identity::Identity::new(
                                crate::ast::PortType::U64,
                            ))
                        }),
                        inputs: vec![], // wiring is in resolved_wiring
                        strict_values: marks[i],
                    })
                    .collect();
            }
        }

        // --- Dead code elimination ---
        //
        // Trace backward from output nodes to find all reachable nodes.
        // Only reachable nodes participate in the topological sort and
        // end up in the final kernel. This prunes unused binding chains
        // when the caller requests a subset of outputs.
        let node_count = all_nodes.len();
        let mut reachable = vec![false; node_count];
        {
            let mut worklist: Vec<usize> = Vec::new();
            // Seed with output nodes
            for wire_ref in self.outputs.values() {
                if let WireRef::Node(node_name, _) = wire_ref
                    && let Some(&idx) = all_name_to_idx.get(node_name)
                {
                    worklist.push(idx);
                }
            }
            // Side-effecting nodes are pinned alive regardless
            // of reachability from a declared output. `log_info`
            // and friends emit one audit-log line per eval as a
            // deliberate side effect — DCE-pruning them would
            // silently drop diagnostic logging the operator
            // explicitly asked for. The set is closed and
            // matched by node-meta name so the marker survives
            // any wiring shape (passthrough, captured-but-unused,
            // synthesised wrapper, etc.).
            for (idx, pn) in all_nodes.iter().enumerate() {
                if matches!(
                    pn.node.meta().name.as_str(),
                    "log_debug" | "log_info" | "log_warn" | "log_error"
                ) {
                    worklist.push(idx);
                }
            }
            // Walk backward through wiring
            while let Some(idx) = worklist.pop() {
                if reachable[idx] {
                    continue;
                }
                reachable[idx] = true;
                for source in &resolved_wiring[idx] {
                    if let WireSource::NodeOutput(upstream, _) = source
                        && !reachable[*upstream]
                    {
                        worklist.push(*upstream);
                    }
                }
            }
        }
        let live_count = reachable.iter().filter(|&&r| r).count();

        // Every converter that survived pruning is reported at the level
        // the host asked for (input_variance.md §4), in the order it was
        // placed; an input the setting opened that nothing reads is
        // reported once too, so no opened input goes unseen.
        if let Some(log) = log.as_deref_mut() {
            let mut placed: Vec<(usize, usize, PortType)> = converters
                .iter()
                .filter(|&(_, &idx)| reachable[idx])
                .map(|(&(input, to), &idx)| (idx, input, to))
                .collect();
            placed.sort_unstable_by_key(|&(idx, _, _)| idx);
            for &(idx, input, to) in &placed {
                let def = &self.input_defs[input];
                let (origin, level) = match (def.converts_to, variance_level) {
                    (Some(_), Some(level)) => ("inferred", level),
                    _ => ("declared dyn", crate::dsl::events::EventLevel::Info),
                };
                log.push(crate::dsl::events::CompileEvent::InputConverterInserted {
                    input: def.name.clone(),
                    to: to.to_keyword().to_string(),
                    node: all_nodes[idx].name.clone(),
                    origin: origin.to_string(),
                    level,
                });
            }
            if let Some(level) = variance_level {
                for &input in &open {
                    if placed.iter().any(|&(_, i, _)| i == input) {
                        continue;
                    }
                    let def = &self.input_defs[input];
                    log.push(crate::dsl::events::CompileEvent::InputConverterInserted {
                        input: def.name.clone(),
                        to: def
                            .converts_to
                            .unwrap_or(def.port_type)
                            .to_keyword()
                            .to_string(),
                        node: "(none: nothing reads it)".to_string(),
                        origin: "inferred".to_string(),
                        level,
                    });
                }
            }
        }

        // Topological sort (Kahn's algorithm) over reachable nodes only,
        // taking the ready node the assembler added first each time: the
        // program's canonical order, declaration order wherever the
        // wiring allows, an expression's operands before the node that
        // reads them. Every engine's graph is in this order, and a read
        // in which two nodes fail reports the first of them in it, on
        // every engine (engines.md §3.4).
        let mut in_degree = vec![0usize; node_count];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); node_count];

        for (node_idx, wiring) in resolved_wiring.iter().enumerate() {
            if !reachable[node_idx] {
                continue;
            }
            for source in wiring {
                if let WireSource::NodeOutput(upstream, _) = source {
                    in_degree[node_idx] += 1;
                    dependents[*upstream].push(node_idx);
                }
            }
        }

        let mut queue: std::collections::BinaryHeap<std::cmp::Reverse<usize>> = (0..node_count)
            .filter(|i| reachable[*i] && in_degree[*i] == 0)
            .map(std::cmp::Reverse)
            .collect();
        let mut sorted_order: Vec<usize> = Vec::with_capacity(live_count);

        while let Some(std::cmp::Reverse(idx)) = queue.pop() {
            sorted_order.push(idx);
            for &dep in &dependents[idx] {
                in_degree[dep] -= 1;
                if in_degree[dep] == 0 {
                    queue.push(std::cmp::Reverse(dep));
                }
            }
        }

        if sorted_order.len() != live_count {
            return Err(AssemblyError::CycleDetected);
        }

        let mut old_to_new = vec![0usize; node_count];
        for (new_idx, &old_idx) in sorted_order.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
        }

        // Each final node's scope mark, for the round-trip lint.
        let final_marks: Vec<Option<bool>> = sorted_order
            .iter()
            .map(|&old_idx| all_nodes[old_idx].strict_values)
            .collect();
        let mut sorted_nodes: Vec<Option<Box<dyn PolydatNode>>> =
            all_nodes.into_iter().map(|pn| Some(pn.node)).collect();

        let final_nodes: Vec<Box<dyn PolydatNode>> = sorted_order
            .iter()
            .map(|&old_idx| sorted_nodes[old_idx].take().unwrap())
            .collect();

        let final_wiring: Vec<Vec<WireSource>> = sorted_order
            .iter()
            .map(|&old_idx| {
                resolved_wiring[old_idx]
                    .iter()
                    .map(|source| match source {
                        WireSource::Input(c) => WireSource::Input(*c),
                        WireSource::NodeOutput(old_up, port) => {
                            WireSource::NodeOutput(old_to_new[*old_up], *port)
                        }
                    })
                    .collect()
            })
            .collect();

        let mut final_output_map: HashMap<String, (usize, usize)> = HashMap::new();
        let mut labels: HashMap<String, String> = HashMap::new();
        for (name, wire_ref) in &self.outputs {
            match wire_ref {
                WireRef::Input(coord_name) => {
                    return Err(AssemblyError::UnknownWire(format!(
                        "output '{name}' references coordinate '{coord_name}' directly; \
                         wire through a node instead"
                    )));
                }
                WireRef::Node(node_name, port) => {
                    let old_idx = all_name_to_idx
                        .get(node_name)
                        .ok_or_else(|| AssemblyError::UnknownWire(node_name.clone()))?;
                    final_output_map.insert(name.clone(), (old_to_new[*old_idx], *port));
                    let func = &final_nodes[old_to_new[*old_idx]].meta().name;
                    labels.insert(name.clone(), sink_shown(&self.call_labels, node_name, func));
                }
            }
        }
        let labels: FailureLabels = std::sync::Arc::new(labels);
        let listed = listed_outputs(
            &self.output_order,
            &self.written_outputs,
            &self.tool_outputs,
        );
        let module_bindings: std::sync::Arc<std::collections::HashSet<String>> =
            std::sync::Arc::new(
                self.output_order
                    .iter()
                    .filter(|n| {
                        self.module_prefixes
                            .iter()
                            .any(|p| n.starts_with(p.as_str()))
                    })
                    .cloned()
                    .collect(),
            );

        // Structural type-round-trip lint (see
        // `compile::roundtrip_lint`): a value modulated `T → Y → … → T`
        // through pure conversion/formatting machinery violates the
        // native-types-stay-native principle. Warning by default; a
        // hard error when the scope the restoring node was written in
        // has strict_values on: a module body's own pragmas, or the
        // program's (graph_compiler.md §2.3, polydat_grammar.md §14.1).
        for (i, f) in crate::compile::roundtrip_lint::lint_type_round_trips(
            &final_nodes,
            &final_wiring,
            &self.input_defs,
        ) {
            if final_marks[i].unwrap_or(strict_values) {
                return Err(AssemblyError::Other(f.message()));
            }
            // Through the audit log, which the host routes; a library
            // does not write to the process's stderr on its own.
            crate::library::support::audit::warn(&f.message());
            if let Some(ref mut log) = log {
                log.push(crate::dsl::events::CompileEvent::Warning {
                    message: f.message(),
                });
            }
        }

        if let Some(log) = log {
            let resolved_view = ResolvedDag {
                nodes: final_nodes,
                wiring: final_wiring,
                input_defs: self.input_defs,
                coord_count: self.coord_count,
                output_map: final_output_map,
                output_order: self.output_order,
                source: self.source,
                context: self.context,
                output_modifiers: self.output_modifiers,
                const_outputs: self.const_outputs,
                const_inits: self.const_inits,
                cursor_schemas: self.cursor_schemas,
                ledger: self.ledger,
                resources: self.resources,
                not_native: Vec::new(),
                ranks: Vec::new(),
                folds: self.folds,
                labels,
                listed,
                module_bindings: module_bindings.clone(),
            };
            Self::log_forms(&resolved_view, log);
            return Ok(resolved_view);
        }
        Ok(ResolvedDag {
            nodes: final_nodes,
            wiring: final_wiring,
            input_defs: self.input_defs,
            coord_count: self.coord_count,
            output_map: final_output_map,
            output_order: self.output_order,
            source: self.source,
            context: self.context,
            output_modifiers: self.output_modifiers,
            const_outputs: self.const_outputs,
            const_inits: self.const_inits,
            cursor_schemas: self.cursor_schemas,
            ledger: self.ledger,
            resources: self.resources,
            not_native: Vec::new(),
            ranks: Vec::new(),
            folds: self.folds,
            labels,
            listed,
            module_bindings,
        })
    }
}

/// What the strict-wire pass knows about a constrained wire at
/// build (graph_compiler.md §2).
enum ConstraintProof {
    /// `strict_values` is off: nothing is checked.
    NotChecked,
    /// The source is a compile-time constant whose value satisfies
    /// the constraint.
    ConstantSatisfies,
    /// The source is a compile-time constant that evaluates to
    /// `None`, which the sink never reads (none_semantics.md Rule 1).
    ConstantNone,
    /// The source is the guard this pass inserted for the same
    /// constraint.
    Guarded,
    /// The source is a compile-time constant whose value fails the
    /// constraint.
    Violated {
        /// The constant, as displayed.
        value: String,
        /// The constraint's own message for the value.
        message: String,
    },
    /// Nothing is known at build; the wire needs a runtime guard.
    Unproven,
}

impl ConstraintProof {
    /// The reason the `AssertionSkipped` event gives for a wire that
    /// gets no guard.
    fn skip_reason(&self) -> &'static str {
        match self {
            ConstraintProof::NotChecked => "strict_values not enabled",
            ConstraintProof::ConstantSatisfies => "constant source satisfies the constraint",
            ConstraintProof::ConstantNone => "constant source is None",
            ConstraintProof::Guarded => "upstream assertion",
            ConstraintProof::Violated { .. } => "constant source fails the constraint",
            ConstraintProof::Unproven => "no skip rule matched",
        }
    }
}

/// Decide what the build knows about `src` against the sink's value
/// `constraint`.
///
/// - A **compile-time constant** is the output of [`constant_output`]:
///   a node with no wire inputs that is not nondeterministic, or a pure
///   node over such constants (`const z := 3 - 3`). It is evaluated
///   here and its value checked, so a violation is a build error rather
///   than a runtime failure.
/// - An **inserted guard** is an `AssertValue` this pass spliced in for
///   an equal constraint, known by its index in `inserted_guards`.
/// - Everything else, including an input slot and a nondeterministic
///   zero-input node, is unproven.
///
/// `widened_to` is the type the sink reads `src` as when it reaches the
/// sink through a free widening ([`read_type`]); a constant is checked
/// as that type's value.
fn constraint_proof(
    all_nodes: &[PendingNode],
    resolved_wiring: &[Vec<WireSource>],
    inserted_guards: &HashMap<usize, crate::dsl::const_constraints::ConstConstraint>,
    volatile_nodes: &std::collections::HashSet<String>,
    src: &WireSource,
    widened_to: Option<PortType>,
    constraint: &crate::dsl::const_constraints::ConstConstraint,
) -> ConstraintProof {
    let WireSource::NodeOutput(idx, port) = src else {
        return ConstraintProof::Unproven;
    };
    if let Some(guarded) = inserted_guards.get(idx) {
        return if crate::library::assertions::same_constraint(guarded, constraint) {
            ConstraintProof::Guarded
        } else {
            ConstraintProof::Unproven
        };
    }
    let Some(value) = constant_output(
        all_nodes,
        resolved_wiring,
        inserted_guards,
        volatile_nodes,
        *idx,
        *port,
        CONSTANT_DEPTH,
    ) else {
        return ConstraintProof::Unproven;
    };
    let value = &match widened_to {
        Some(to) => widen_word(value, to),
        None => value,
    };
    if matches!(value, crate::ast::Value::None) {
        return ConstraintProof::ConstantNone;
    }
    match crate::library::assertions::check_value(constraint, value, "the value") {
        Some(Ok(())) => ConstraintProof::ConstantSatisfies,
        Some(Err(message)) => ConstraintProof::Violated {
            value: value.to_display_string(),
            message,
        },
        None => ConstraintProof::Unproven,
    }
}

/// How many nodes deep [`constant_output`] follows a constant's inputs.
const CONSTANT_DEPTH: usize = 32;

/// The value output `port` of node `idx` has whatever the inputs, when
/// the build knows it: the node has no wire inputs and is not
/// nondeterministic (its purity is not
/// [`Purity::Nondeterministic`](crate::ast::Purity::Nondeterministic)
/// and no `volatile` output names it), or it is
/// [`Purity::Pure`](crate::ast::Purity::Pure), resolved already, and
/// every input is such a constant, `depth` nodes deep at most. An
/// assertion this pass inserted is not a constant, nor is a node whose
/// evaluation panics: the constant fold reports that with its own
/// diagnostic. `None` when the value is not known.
fn constant_output(
    all_nodes: &[PendingNode],
    resolved_wiring: &[Vec<WireSource>],
    inserted_guards: &HashMap<usize, crate::dsl::const_constraints::ConstConstraint>,
    volatile_nodes: &std::collections::HashSet<String>,
    idx: usize,
    port: usize,
    depth: usize,
) -> Option<crate::ast::Value> {
    if inserted_guards.contains_key(&idx) || volatile_nodes.contains(&all_nodes[idx].name) {
        return None;
    }
    let node = all_nodes[idx].node.as_ref();
    let purity = node.purity();
    if matches!(purity, crate::ast::Purity::Nondeterministic { .. }) {
        return None;
    }
    let inputs: Vec<crate::ast::Value> = if node.meta().wire_inputs().is_empty() {
        Vec::new()
    } else {
        if !matches!(purity, crate::ast::Purity::Pure) || depth == 0 {
            return None;
        }
        let wiring = resolved_wiring.get(idx)?;
        if wiring.len() != node.meta().wire_inputs().len() {
            return None;
        }
        wiring
            .iter()
            .map(|source| match source {
                WireSource::NodeOutput(i, p) => constant_output(
                    all_nodes,
                    resolved_wiring,
                    inserted_guards,
                    volatile_nodes,
                    *i,
                    *p,
                    depth - 1,
                ),
                WireSource::Input(_) => None,
            })
            .collect::<Option<_>>()?
    };
    let mut outputs = vec![crate::ast::Value::None; node.meta().outs.len()];
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        node.eval(&inputs, &mut outputs);
    }))
    .ok()?;
    outputs.get(port).cloned()
}

/// The `shared` bindings of a resolved graph, by name: each is an
/// extern the compiled kernels bind to a cell (engines.md §3.6).
pub(crate) fn shared_outputs_of(resolved: &ResolvedDag) -> Vec<&str> {
    let mut shared: Vec<&str> = resolved
        .output_modifiers
        .iter()
        .filter(|(_, m)| **m == crate::dsl::ast::BindingModifier::SHARED)
        .map(|(name, _)| name.as_str())
        .collect();
    shared.sort();
    shared
}

/// Whether the adapter from `from` to `to` is a lossless numeric
/// widening, the class the adapter table lists first: reported as a
/// `TypeWidening`, where every other adapter is a `TypeAdapterInserted`.
fn is_lossless_widening(from: PortType, to: PortType) -> bool {
    use PortType as P;
    matches!(
        (from, to),
        (P::U64, P::F64)
            | (P::U32, P::U64)
            | (P::U32, P::I64)
            | (P::U32, P::F64)
            | (P::I32, P::I64)
            | (P::I32, P::F64)
            | (P::I64, P::F64)
            | (P::F32, P::F64)
    )
}

/// The type each input port of node `node_idx` reads its wire as, in
/// port order: the wire's own type, or the port's where the wire
/// reaches it through a free widening ([`read_type`]).
pub(crate) fn wire_types_of(resolved: &ResolvedDag, node_idx: usize) -> Vec<PortType> {
    read_types_of(
        resolved.nodes[node_idx].as_ref(),
        resolved.wiring[node_idx].iter().map(|src| match src {
            crate::kernel::WireSource::Input(i) => resolved.input_defs[*i].port_type,
            crate::kernel::WireSource::NodeOutput(j, p) => resolved.nodes[*j].meta().outs[*p].typ,
        }),
    )
}

/// The type each input port of `node` reads its wire as, given the
/// type of each wire in port order ([`read_type`]). A wire beyond the
/// node's declared wire ports is read as it is.
pub(crate) fn read_types_of(
    node: &dyn PolydatNode,
    wires: impl IntoIterator<Item = PortType>,
) -> Vec<PortType> {
    let meta = node.meta();
    let ports = meta.wire_inputs();
    wires
        .into_iter()
        .enumerate()
        .map(|(k, wire)| ports.get(k).map_or(wire, |port| read_type(wire, port)))
        .collect()
}

/// The lossless adapter node from one port type to another, if the
/// catalog has one: what the assembler inserts between a wire and a port
/// of different types.
pub fn auto_adapter(from: PortType, to: PortType) -> Option<Box<dyn PolydatNode>> {
    use crate::library::convert::{
        BoolToStr, BoolToU64, F32ToF64, F32ToString, I32ToF64, I32ToI64, I32ToString, I64ToF64,
        I64ToString, U32ToF64, U32ToI64, U32ToString, U32ToU64,
    };
    use crate::library::polyfill as P;
    use crate::library::polyfill_128 as W;
    use crate::library::polyfill_complete as C;
    use crate::library::polyfill_narrow as N;
    match (from, to) {
        // ── Numeric widening (lossless) ─────────────────────────
        (PortType::U64, PortType::F64) => Some(Box::new(U64ToF64::new())),
        (PortType::U32, PortType::U64) => Some(Box::new(U32ToU64::new())),
        (PortType::U32, PortType::I64) => Some(Box::new(U32ToI64::new())),
        (PortType::U32, PortType::F64) => Some(Box::new(U32ToF64::new())),
        (PortType::I32, PortType::I64) => Some(Box::new(I32ToI64::new())),
        (PortType::I32, PortType::F64) => Some(Box::new(I32ToF64::new())),
        // Rounds past 2^24 and never fails, which is class A —
        // totality, not losslessness. It is the scalar counterpart of
        // the element-wise `VecI32 -> VecF32` below.
        (PortType::I32, PortType::F32) => Some(Box::new(P::I32ToF32::new())),
        (PortType::I64, PortType::F64) => Some(Box::new(I64ToF64::new())),
        (PortType::F32, PortType::F64) => Some(Box::new(F32ToF64::new())),

        // ── X → Str (every type renders as a string) ────────────
        (PortType::U64, PortType::Str) => Some(Box::new(U64ToString::new())),
        (PortType::F64, PortType::Str) => Some(Box::new(F64ToString::new())),
        (PortType::Bool, PortType::Str) => Some(Box::new(BoolToStr::new())),
        (PortType::Json, PortType::Str) => Some(Box::new(JsonToStr::new())),
        (PortType::U32, PortType::Str) => Some(Box::new(U32ToString::new())),
        (PortType::I32, PortType::Str) => Some(Box::new(I32ToString::new())),
        (PortType::I64, PortType::Str) => Some(Box::new(I64ToString::new())),
        (PortType::F32, PortType::Str) => Some(Box::new(F32ToString::new())),
        // Bytes' text is their lowercase hex, as every text of them is
        // (type_system.md §3.5).
        (PortType::Bytes, PortType::Str) => Some(Box::new(P::BytesToStr::new())),

        // ── Bool → numeric (always-defined; 1/0 mapping) ────────
        // A number's truth is no widening: `X → bool` is in the
        // boundary catalog alone, where a host writes a number to a
        // `bool` slot, and a program reads a value's truth by writing
        // it (`as bool`, `truth(x)`), polydat_grammar.md §7.2.
        (PortType::Bool, PortType::U64) => Some(Box::new(BoolToU64::new())),
        (PortType::Bool, PortType::U32) => Some(Box::new(P::BoolToU32::new())),
        (PortType::Bool, PortType::I64) => Some(Box::new(P::BoolToI64::new())),
        (PortType::Bool, PortType::I32) => Some(Box::new(P::BoolToI32::new())),
        (PortType::Bool, PortType::F64) => Some(Box::new(P::BoolToF64::new())),
        (PortType::Bool, PortType::F32) => Some(Box::new(P::BoolToF32::new())),

        // ── X → Bytes (little-endian serialize, always-defined) ─
        (PortType::U64, PortType::Bytes) => Some(Box::new(P::U64ToBytes::new())),
        (PortType::U32, PortType::Bytes) => Some(Box::new(P::U32ToBytes::new())),
        (PortType::I64, PortType::Bytes) => Some(Box::new(P::I64ToBytes::new())),
        (PortType::I32, PortType::Bytes) => Some(Box::new(P::I32ToBytes::new())),
        (PortType::F64, PortType::Bytes) => Some(Box::new(P::F64ToBytes::new())),
        (PortType::F32, PortType::Bytes) => Some(Box::new(P::F32ToBytes::new())),
        (PortType::Bool, PortType::Bytes) => Some(Box::new(P::BoolToBytes::new())),
        (PortType::VecF32, PortType::Bytes) => Some(Box::new(P::VecF32ToBytes::new())),
        (PortType::VecI32, PortType::Bytes) => Some(Box::new(P::VecI32ToBytes::new())),

        // ── X → Json (integer / bool wraps; F* and VecF32 are
        //              boundary-only because JSON has no number for a
        //              non-finite float, which they write as `null`) ──
        (PortType::U64, PortType::Json) => Some(Box::new(P::U64ToJson::new())),
        (PortType::U32, PortType::Json) => Some(Box::new(P::U32ToJson::new())),
        (PortType::I64, PortType::Json) => Some(Box::new(P::I64ToJson::new())),
        (PortType::I32, PortType::Json) => Some(Box::new(P::I32ToJson::new())),
        (PortType::Bool, PortType::Json) => Some(Box::new(P::BoolToJson::new())),
        (PortType::VecI32, PortType::Json) => Some(Box::new(P::VecI32ToJson::new())),

        // ── Vec ↔ Vec (VecI32 → VecF32 is lossless) ─────────────
        (PortType::VecI32, PortType::VecF32) => Some(Box::new(P::VecI32ToVecF32::new())),

        // ── Narrow cranelift widths (u8/i8/u16/i16/f16) ─────────
        // Lossless widenings + Display renders + Bool maps + LE
        // byte / JSON wraps, mirroring the u32/i32/f32 rows.
        // (type_system_alignment.md §2)
        (PortType::U8, PortType::U64) => Some(Box::new(N::U8ToU64::new())),
        (PortType::U8, PortType::U32) => Some(Box::new(N::U8ToU32::new())),
        (PortType::U8, PortType::U16) => Some(Box::new(N::U8ToU16::new())),
        (PortType::U8, PortType::F64) => Some(Box::new(N::U8ToF64::new())),
        (PortType::U16, PortType::U64) => Some(Box::new(N::U16ToU64::new())),
        (PortType::U16, PortType::U32) => Some(Box::new(N::U16ToU32::new())),
        (PortType::U16, PortType::F64) => Some(Box::new(N::U16ToF64::new())),
        (PortType::I8, PortType::I64) => Some(Box::new(N::I8ToI64::new())),
        (PortType::I8, PortType::I32) => Some(Box::new(N::I8ToI32::new())),
        (PortType::I8, PortType::I16) => Some(Box::new(N::I8ToI16::new())),
        (PortType::I8, PortType::F64) => Some(Box::new(N::I8ToF64::new())),
        (PortType::I16, PortType::I64) => Some(Box::new(N::I16ToI64::new())),
        (PortType::I16, PortType::I32) => Some(Box::new(N::I16ToI32::new())),
        (PortType::I16, PortType::F64) => Some(Box::new(N::I16ToF64::new())),
        (PortType::F16, PortType::F32) => Some(Box::new(N::F16ToF32::new())),
        (PortType::F16, PortType::F64) => Some(Box::new(N::F16ToF64::new())),
        // Totality fills: unsigned → strictly-larger signed, and
        // narrow int → f32 (exact, magnitude ≤ 2^24). All class A.
        (PortType::U8, PortType::I16) => Some(Box::new(N::U8ToI16::new())),
        (PortType::U8, PortType::I32) => Some(Box::new(N::U8ToI32::new())),
        (PortType::U8, PortType::I64) => Some(Box::new(N::U8ToI64::new())),
        (PortType::U8, PortType::F32) => Some(Box::new(N::U8ToF32::new())),
        (PortType::U16, PortType::I32) => Some(Box::new(N::U16ToI32::new())),
        (PortType::U16, PortType::I64) => Some(Box::new(N::U16ToI64::new())),
        (PortType::U16, PortType::F32) => Some(Box::new(N::U16ToF32::new())),
        (PortType::I8, PortType::F32) => Some(Box::new(N::I8ToF32::new())),
        (PortType::I16, PortType::F32) => Some(Box::new(N::I16ToF32::new())),
        (PortType::U8, PortType::F16) => Some(Box::new(N::U8ToF16::new())),
        (PortType::I8, PortType::F16) => Some(Box::new(N::I8ToF16::new())),
        (PortType::U8, PortType::Str) => Some(Box::new(N::U8ToString::new())),
        (PortType::U16, PortType::Str) => Some(Box::new(N::U16ToString::new())),
        (PortType::I8, PortType::Str) => Some(Box::new(N::I8ToString::new())),
        (PortType::I16, PortType::Str) => Some(Box::new(N::I16ToString::new())),
        (PortType::F16, PortType::Str) => Some(Box::new(N::F16ToString::new())),
        (PortType::Bool, PortType::U8) => Some(Box::new(N::BoolToU8::new())),
        (PortType::Bool, PortType::U16) => Some(Box::new(N::BoolToU16::new())),
        (PortType::Bool, PortType::I8) => Some(Box::new(N::BoolToI8::new())),
        (PortType::Bool, PortType::I16) => Some(Box::new(N::BoolToI16::new())),
        (PortType::Bool, PortType::F16) => Some(Box::new(N::BoolToF16::new())),
        (PortType::U8, PortType::Bytes) => Some(Box::new(N::U8ToBytes::new())),
        (PortType::U16, PortType::Bytes) => Some(Box::new(N::U16ToBytes::new())),
        (PortType::I8, PortType::Bytes) => Some(Box::new(N::I8ToBytes::new())),
        (PortType::I16, PortType::Bytes) => Some(Box::new(N::I16ToBytes::new())),
        (PortType::F16, PortType::Bytes) => Some(Box::new(N::F16ToBytes::new())),
        (PortType::U8, PortType::Json) => Some(Box::new(N::U8ToJson::new())),
        (PortType::U16, PortType::Json) => Some(Box::new(N::U16ToJson::new())),
        (PortType::I8, PortType::Json) => Some(Box::new(N::I8ToJson::new())),
        (PortType::I16, PortType::Json) => Some(Box::new(N::I16ToJson::new())),

        // ── 128-bit integers (cranelift I128) ───────────────────
        // Widenings from the 64-bit carriers, Display renders,
        // LE byte / decimal-string JSON wraps. → f64 mirrors
        // u64→f64's class-A treatment (defined for every input).
        (PortType::U64, PortType::U128) => Some(Box::new(W::U64ToU128::new())),
        (PortType::U64, PortType::I128) => Some(Box::new(W::U64ToI128::new())),
        (PortType::I64, PortType::I128) => Some(Box::new(W::I64ToI128::new())),
        // Totality fills: every ≤64-bit integer widens losslessly
        // into the 128-bit carriers (unsigned → both signednesses,
        // signed → i128), `bool` widens to both, and the nonzero
        // test `128 → bool` is total. All class A.
        (PortType::U8, PortType::U128) => Some(Box::new(W::U8ToU128::new())),
        (PortType::U8, PortType::I128) => Some(Box::new(W::U8ToI128::new())),
        (PortType::U16, PortType::U128) => Some(Box::new(W::U16ToU128::new())),
        (PortType::U16, PortType::I128) => Some(Box::new(W::U16ToI128::new())),
        (PortType::U32, PortType::U128) => Some(Box::new(W::U32ToU128::new())),
        (PortType::U32, PortType::I128) => Some(Box::new(W::U32ToI128::new())),
        (PortType::I8, PortType::I128) => Some(Box::new(W::I8ToI128::new())),
        (PortType::I16, PortType::I128) => Some(Box::new(W::I16ToI128::new())),
        (PortType::I32, PortType::I128) => Some(Box::new(W::I32ToI128::new())),
        (PortType::Bool, PortType::U128) => Some(Box::new(W::BoolToU128::new())),
        (PortType::Bool, PortType::I128) => Some(Box::new(W::BoolToI128::new())),
        (PortType::U128, PortType::F64) => Some(Box::new(W::U128ToF64::new())),
        (PortType::I128, PortType::F64) => Some(Box::new(W::I128ToF64::new())),
        (PortType::U128, PortType::Str) => Some(Box::new(W::U128ToString::new())),
        (PortType::I128, PortType::Str) => Some(Box::new(W::I128ToString::new())),
        (PortType::U128, PortType::Bytes) => Some(Box::new(W::U128ToBytes::new())),
        (PortType::I128, PortType::Bytes) => Some(Box::new(W::I128ToBytes::new())),
        (PortType::U128, PortType::Json) => Some(Box::new(W::U128ToJson::new())),
        (PortType::I128, PortType::Json) => Some(Box::new(W::I128ToJson::new())),

        // ── Register views (free bitcasts) ──────────────────────
        // Any reg→reg pair heals with a zero-cost retag — the
        // materialized "views are free bitcasts" rule
        // (type_system_alignment.md §3).
        (from, to) if crate::library::register_view::is_reg_port(from) => {
            crate::library::register_view::reg_view(to)
        }

        // ── Vector lane completion — class A (total) ────────────
        // Lossless inter-lane widenings, `→ Bytes` serialise, and
        // integer-lane `→ Json`/`→ Str`. See library/polyfill_complete.rs.
        (PortType::VecI8, PortType::VecI16) => Some(Box::new(C::VecI8ToVecI16::new())),
        (PortType::VecI8, PortType::VecI32) => Some(Box::new(C::VecI8ToVecI32::new())),
        (PortType::VecI8, PortType::VecI64) => Some(Box::new(C::VecI8ToVecI64::new())),
        (PortType::VecI8, PortType::VecF16) => Some(Box::new(C::VecI8ToVecF16::new())),
        (PortType::VecI8, PortType::VecF32) => Some(Box::new(C::VecI8ToVecF32::new())),
        (PortType::VecI8, PortType::VecF64) => Some(Box::new(C::VecI8ToVecF64::new())),
        (PortType::VecI16, PortType::VecI32) => Some(Box::new(C::VecI16ToVecI32::new())),
        (PortType::VecI16, PortType::VecI64) => Some(Box::new(C::VecI16ToVecI64::new())),
        (PortType::VecI16, PortType::VecF32) => Some(Box::new(C::VecI16ToVecF32::new())),
        (PortType::VecI16, PortType::VecF64) => Some(Box::new(C::VecI16ToVecF64::new())),
        (PortType::VecI32, PortType::VecI64) => Some(Box::new(C::VecI32ToVecI64::new())),
        (PortType::VecI32, PortType::VecF64) => Some(Box::new(C::VecI32ToVecF64::new())),
        (PortType::VecI64, PortType::VecF64) => Some(Box::new(C::VecI64ToVecF64::new())),
        (PortType::VecF16, PortType::VecF32) => Some(Box::new(C::VecF16ToVecF32::new())),
        (PortType::VecF16, PortType::VecF64) => Some(Box::new(C::VecF16ToVecF64::new())),
        (PortType::VecF32, PortType::VecF64) => Some(Box::new(C::VecF32ToVecF64::new())),
        (PortType::VecF64, PortType::Bytes) => Some(Box::new(C::VecF64ToBytes::new())),
        (PortType::VecI64, PortType::Bytes) => Some(Box::new(C::VecI64ToBytes::new())),
        (PortType::VecF16, PortType::Bytes) => Some(Box::new(C::VecF16ToBytes::new())),
        (PortType::VecI16, PortType::Bytes) => Some(Box::new(C::VecI16ToBytes::new())),
        (PortType::VecI8, PortType::Bytes) => Some(Box::new(C::VecI8ToBytes::new())),
        (PortType::VecI64, PortType::Json) => Some(Box::new(C::VecI64ToJson::new())),
        (PortType::VecI16, PortType::Json) => Some(Box::new(C::VecI16ToJson::new())),
        (PortType::VecI8, PortType::Json) => Some(Box::new(C::VecI8ToJson::new())),
        (PortType::VecI32, PortType::Str) => Some(Box::new(P::VecI32ToStr::new())),
        (PortType::VecI64, PortType::Str) => Some(Box::new(C::VecI64ToStr::new())),
        (PortType::VecI16, PortType::Str) => Some(Box::new(C::VecI16ToStr::new())),
        (PortType::VecI8, PortType::Str) => Some(Box::new(C::VecI8ToStr::new())),
        // ── A `u64` list and a `bool` list (total) ───────────────
        // As their scalars: `u64 → f64`, and `bool →` every number.
        (PortType::VecU64, PortType::VecF64) => Some(Box::new(C::VecU64ToVecF64::new())),
        (PortType::VecU64, PortType::Bytes) => Some(Box::new(C::VecU64ToBytes::new())),
        (PortType::VecU64, PortType::Json) => Some(Box::new(C::VecU64ToJson::new())),
        (PortType::VecU64, PortType::Str) => Some(Box::new(C::VecU64ToStr::new())),
        (PortType::VecBool, PortType::VecU64) => Some(Box::new(C::VecBoolToVecU64::new())),
        (PortType::VecBool, PortType::VecI64) => Some(Box::new(C::VecBoolToVecI64::new())),
        (PortType::VecBool, PortType::VecI32) => Some(Box::new(C::VecBoolToVecI32::new())),
        (PortType::VecBool, PortType::VecI16) => Some(Box::new(C::VecBoolToVecI16::new())),
        (PortType::VecBool, PortType::VecI8) => Some(Box::new(C::VecBoolToVecI8::new())),
        (PortType::VecBool, PortType::VecF64) => Some(Box::new(C::VecBoolToVecF64::new())),
        (PortType::VecBool, PortType::VecF32) => Some(Box::new(C::VecBoolToVecF32::new())),
        (PortType::VecBool, PortType::VecF16) => Some(Box::new(C::VecBoolToVecF16::new())),
        (PortType::VecBool, PortType::Bytes) => Some(Box::new(C::VecBoolToBytes::new())),
        (PortType::VecBool, PortType::Json) => Some(Box::new(C::VecBoolToJson::new())),
        (PortType::VecBool, PortType::Str) => Some(Box::new(C::VecBoolToStr::new())),
        // ── A list of strings → its text and its JSON (total) ────
        (PortType::VecStr, PortType::Str) => Some(Box::new(P::VecStrToStr::new())),
        (PortType::VecStr, PortType::Json) => Some(Box::new(P::VecStrToJson::new())),

        _ => None,
    }
}

/// The conversion `<expr> as <type>` inserts from `from` to `to`
/// (polydat_grammar.md §10, type_system.md §3): what the program asked
/// for by name, so a superset of [`auto_adapter`].
///
/// Beyond every lossless adapter, it holds:
///
/// - **Every parse of text** the catalog has, `str → T` for each `T`
///   [`boundary_adapter`] parses text into (`"5" as u8`, `"-5" as i64`,
///   `"2.5" as f64`, `"[1]" as json`, `"ff" as bytes`): the same reading
///   an extern's or a shared cell's text default takes, which fails on
///   text that is not a `T` rather than guessing.
/// - **A float's JSON** (`f as json`), which writes a NaN or an
///   infinity as `null`, beside the integers' and `bool`'s; and a float
///   list's JSON and text.
///
/// A lossy numeric narrowing is not here: `as` does not choose a
/// rounding, so `f as u64` is refused and names `trunc_u64`,
/// `round_u64`, `floor_u64` and `ceil_u64`.
pub fn cast_adapter(from: PortType, to: PortType) -> Option<Box<dyn PolydatNode>> {
    if let Some(adapter) = auto_adapter(from, to) {
        return Some(adapter);
    }
    match (from, to) {
        (PortType::Str, _)
        | (
            PortType::F64
            | PortType::F32
            | PortType::F16
            | PortType::VecF64
            | PortType::VecF32
            | PortType::VecF16,
            PortType::Json,
        )
        | (PortType::VecF64 | PortType::VecF32 | PortType::VecF16, PortType::Str) => {
            boundary_adapter(from, to)
        }
        _ => None,
    }
}

/// Boundary adapter catalog. Consulted by
/// `adapt_boundary_value` when a host-injected scope value
/// crosses into a typed slot. Strictly a superset of
/// [`auto_adapter`]: every intra-graph adapter is also a
/// boundary adapter, plus all the lossy / parseable / shape-
/// checking adapters that can panic on input the assembler
/// can't statically verify.
///
/// Boundary-only adapters fall into four classes:
///
/// - **Numeric narrowings** — `U64→{U32, I64, I32, F32}`,
///   `F64→{U64, U32, I64, I32, F32}`, etc. Range-checked,
///   panic on out-of-range.
/// - **Str → X parsers** — workload-param flow (YAML string
///   interpolations, comma-split iter-values). Panic on
///   unparseable input.
/// - **Bytes → X parsers** — wrong-length panics. Numeric
///   reads expect exactly sizeof(N) bytes; Vec reads expect
///   a multiple of sizeof(element).
/// - **Json → X extractors** — shape mismatch panics
///   (`Json::Array` expected for Vec; `Json::Number` for
///   numerics; etc.).
///
/// Plus a small set of "almost-auto" adapters that the
/// assembler does not promote because JSON has no number for a
/// non-finite float, which they write as `null`
/// (`ast::float_json`), a value that does not read back as the
/// float: `F64→Json`, `F32→Json`, `VecF32→Json`, `VecF32→Str`.
///
/// See `polydat/docs/design/type_system.md`.
pub fn boundary_adapter(from: PortType, to: PortType) -> Option<Box<dyn PolydatNode>> {
    if let Some(adapter) = auto_adapter(from, to) {
        return Some(adapter);
    }
    use crate::library::convert::{StrToBool, StrToF64, StrToU64};
    use crate::library::polyfill as P;
    use crate::library::polyfill_128 as W;
    use crate::library::polyfill_complete as C;
    use crate::library::polyfill_narrow as N;
    match (from, to) {
        // ── X → Bool: a number's truth (polydat_grammar.md §7.2) ─
        // Each is the truth rule: nonzero, `-0.0` false, `NaN` true.
        // Total, and kept to the boundary: a number's truth is a
        // reading a program writes (`as bool`), never a widening.
        (PortType::U64, PortType::Bool) => {
            Some(Box::new(crate::library::convert::U64ToBool::new()))
        }
        (PortType::U32, PortType::Bool) => Some(Box::new(P::U32ToBool::new())),
        (PortType::I64, PortType::Bool) => Some(Box::new(P::I64ToBool::new())),
        (PortType::I32, PortType::Bool) => Some(Box::new(P::I32ToBool::new())),
        (PortType::F64, PortType::Bool) => Some(Box::new(P::F64ToBool::new())),
        (PortType::F32, PortType::Bool) => Some(Box::new(P::F32ToBool::new())),
        (PortType::U8, PortType::Bool) => Some(Box::new(N::U8ToBool::new())),
        (PortType::U16, PortType::Bool) => Some(Box::new(N::U16ToBool::new())),
        (PortType::I8, PortType::Bool) => Some(Box::new(N::I8ToBool::new())),
        (PortType::I16, PortType::Bool) => Some(Box::new(N::I16ToBool::new())),
        (PortType::F16, PortType::Bool) => Some(Box::new(N::F16ToBool::new())),
        (PortType::U128, PortType::Bool) => Some(Box::new(W::U128ToBool::new())),
        (PortType::I128, PortType::Bool) => Some(Box::new(W::I128ToBool::new())),
        // ── Numeric narrowings + non-widening casts ─────────────
        (PortType::U64, PortType::U32) => Some(Box::new(P::U64ToU32::new())),
        (PortType::U64, PortType::I64) => Some(Box::new(P::U64ToI64::new())),
        (PortType::U64, PortType::I32) => Some(Box::new(P::U64ToI32::new())),
        (PortType::U64, PortType::F32) => Some(Box::new(P::U64ToF32::new())),
        (PortType::U32, PortType::I32) => Some(Box::new(P::U32ToI32::new())),
        (PortType::U32, PortType::F32) => Some(Box::new(P::U32ToF32::new())),
        (PortType::I64, PortType::U64) => Some(Box::new(P::I64ToU64::new())),
        (PortType::I64, PortType::U32) => Some(Box::new(P::I64ToU32::new())),
        (PortType::I64, PortType::I32) => Some(Box::new(P::I64ToI32::new())),
        (PortType::I64, PortType::F32) => Some(Box::new(P::I64ToF32::new())),
        (PortType::I32, PortType::U64) => Some(Box::new(P::I32ToU64::new())),
        (PortType::I32, PortType::U32) => Some(Box::new(P::I32ToU32::new())),
        (PortType::I32, PortType::F32) => Some(Box::new(P::I32ToF32::new())),
        (PortType::F64, PortType::U64) => Some(Box::new(P::F64ToU64Checked::new())),
        (PortType::F64, PortType::U32) => Some(Box::new(P::F64ToU32::new())),
        (PortType::F64, PortType::I64) => Some(Box::new(P::F64ToI64::new())),
        (PortType::F64, PortType::I32) => Some(Box::new(P::F64ToI32::new())),
        (PortType::F64, PortType::F32) => Some(Box::new(P::F64ToF32::new())),
        (PortType::F32, PortType::U64) => Some(Box::new(P::F32ToU64::new())),
        (PortType::F32, PortType::U32) => Some(Box::new(P::F32ToU32::new())),
        (PortType::F32, PortType::I64) => Some(Box::new(P::F32ToI64::new())),
        (PortType::F32, PortType::I32) => Some(Box::new(P::F32ToI32::new())),

        // ── Str → X parsers (boundary-only: panic on unparseable)
        (PortType::Str, PortType::Bool) => Some(Box::new(StrToBool::new())),
        (PortType::Str, PortType::U64) => Some(Box::new(StrToU64::new())),
        (PortType::Str, PortType::F64) => Some(Box::new(StrToF64::new())),
        (PortType::Str, PortType::U32) => Some(Box::new(P::StrToU32::new())),
        (PortType::Str, PortType::I64) => Some(Box::new(P::StrToI64::new())),
        (PortType::Str, PortType::I32) => Some(Box::new(P::StrToI32::new())),
        (PortType::Str, PortType::F32) => Some(Box::new(P::StrToF32::new())),
        (PortType::Str, PortType::Bytes) => Some(Box::new(P::StrToBytes::new())),
        (PortType::Str, PortType::Json) => Some(Box::new(P::StrToJson::new())),
        (PortType::Str, PortType::VecF32) => Some(Box::new(P::StrToVecF32::new())),
        (PortType::Str, PortType::VecI32) => Some(Box::new(P::StrToVecI32::new())),

        // ── Bytes → X (length-checked, little-endian) ───────────
        (PortType::Bytes, PortType::U64) => Some(Box::new(P::BytesToU64::new())),
        (PortType::Bytes, PortType::U32) => Some(Box::new(P::BytesToU32::new())),
        (PortType::Bytes, PortType::I64) => Some(Box::new(P::BytesToI64::new())),
        (PortType::Bytes, PortType::I32) => Some(Box::new(P::BytesToI32::new())),
        (PortType::Bytes, PortType::F64) => Some(Box::new(P::BytesToF64::new())),
        (PortType::Bytes, PortType::F32) => Some(Box::new(P::BytesToF32::new())),
        (PortType::Bytes, PortType::Bool) => Some(Box::new(P::BytesToBool::new())),
        (PortType::Bytes, PortType::Json) => Some(Box::new(P::BytesToJson::new())),
        (PortType::Bytes, PortType::VecF32) => Some(Box::new(P::BytesToVecF32::new())),
        (PortType::Bytes, PortType::VecI32) => Some(Box::new(P::BytesToVecI32::new())),

        // ── Json → X (shape-checked) ────────────────────────────
        (PortType::Json, PortType::U64) => Some(Box::new(P::JsonToU64::new())),
        (PortType::Json, PortType::U32) => Some(Box::new(P::JsonToU32::new())),
        (PortType::Json, PortType::I64) => Some(Box::new(P::JsonToI64::new())),
        (PortType::Json, PortType::I32) => Some(Box::new(P::JsonToI32::new())),
        (PortType::Json, PortType::F64) => Some(Box::new(P::JsonToF64::new())),
        (PortType::Json, PortType::F32) => Some(Box::new(P::JsonToF32::new())),
        (PortType::Json, PortType::Bool) => Some(Box::new(P::JsonToBool::new())),
        (PortType::Json, PortType::Bytes) => Some(Box::new(P::JsonToBytes::new())),
        (PortType::Json, PortType::VecF32) => Some(Box::new(P::JsonToVecF32::new())),
        (PortType::Json, PortType::VecI32) => Some(Box::new(P::JsonToVecI32::new())),

        // ── Almost-auto (a non-finite float is JSON `null`) ─────
        (PortType::F64, PortType::Json) => Some(Box::new(P::F64ToJson::new())),
        (PortType::F32, PortType::Json) => Some(Box::new(P::F32ToJson::new())),
        (PortType::VecF32, PortType::Json) => Some(Box::new(P::VecF32ToJson::new())),
        (PortType::VecF32, PortType::Str) => Some(Box::new(P::VecF32ToStr::new())),

        // ── Vec ↔ Vec (lossy round) ─────────────────────────────
        (PortType::VecF32, PortType::VecI32) => Some(Box::new(P::VecF32ToVecI32::new())),

        // ── Narrow cranelift widths (u8/i8/u16/i16/f16) ─────────
        // Range-checked narrowings + parsers + shape-checked
        // extractors, mirroring the u32/i32/f32 rows.
        (PortType::U64, PortType::U8) => Some(Box::new(N::U64ToU8::new())),
        (PortType::U32, PortType::U8) => Some(Box::new(N::U32ToU8::new())),
        (PortType::U16, PortType::U8) => Some(Box::new(N::U16ToU8::new())),
        (PortType::I64, PortType::U8) => Some(Box::new(N::I64ToU8::new())),
        (PortType::F64, PortType::U8) => Some(Box::new(N::F64ToU8::new())),
        (PortType::U64, PortType::U16) => Some(Box::new(N::U64ToU16::new())),
        (PortType::U32, PortType::U16) => Some(Box::new(N::U32ToU16::new())),
        (PortType::I64, PortType::U16) => Some(Box::new(N::I64ToU16::new())),
        (PortType::F64, PortType::U16) => Some(Box::new(N::F64ToU16::new())),
        (PortType::I64, PortType::I8) => Some(Box::new(N::I64ToI8::new())),
        (PortType::I32, PortType::I8) => Some(Box::new(N::I32ToI8::new())),
        (PortType::U64, PortType::I8) => Some(Box::new(N::U64ToI8::new())),
        (PortType::F64, PortType::I8) => Some(Box::new(N::F64ToI8::new())),
        (PortType::I64, PortType::I16) => Some(Box::new(N::I64ToI16::new())),
        (PortType::I32, PortType::I16) => Some(Box::new(N::I32ToI16::new())),
        (PortType::U64, PortType::I16) => Some(Box::new(N::U64ToI16::new())),
        (PortType::F64, PortType::I16) => Some(Box::new(N::F64ToI16::new())),
        (PortType::F64, PortType::F16) => Some(Box::new(N::F64ToF16::new())),
        (PortType::F32, PortType::F16) => Some(Box::new(N::F32ToF16::new())),
        (PortType::U64, PortType::F16) => Some(Box::new(N::U64ToF16::new())),
        (PortType::Str, PortType::U8) => Some(Box::new(N::StrToU8::new())),
        (PortType::Str, PortType::U16) => Some(Box::new(N::StrToU16::new())),
        (PortType::Str, PortType::I8) => Some(Box::new(N::StrToI8::new())),
        (PortType::Str, PortType::I16) => Some(Box::new(N::StrToI16::new())),
        (PortType::Str, PortType::F16) => Some(Box::new(N::StrToF16::new())),
        (PortType::Bytes, PortType::U8) => Some(Box::new(N::BytesToU8::new())),
        (PortType::Bytes, PortType::U16) => Some(Box::new(N::BytesToU16::new())),
        (PortType::Bytes, PortType::I8) => Some(Box::new(N::BytesToI8::new())),
        (PortType::Bytes, PortType::I16) => Some(Box::new(N::BytesToI16::new())),
        (PortType::Bytes, PortType::F16) => Some(Box::new(N::BytesToF16::new())),
        (PortType::Json, PortType::U8) => Some(Box::new(N::JsonToU8::new())),
        (PortType::Json, PortType::U16) => Some(Box::new(N::JsonToU16::new())),
        (PortType::Json, PortType::I8) => Some(Box::new(N::JsonToI8::new())),
        (PortType::Json, PortType::I16) => Some(Box::new(N::JsonToI16::new())),
        (PortType::Json, PortType::F16) => Some(Box::new(N::JsonToF16::new())),
        // f16 → Json writes a non-finite float as `null` (same as
        // f32 → Json).
        (PortType::F16, PortType::Json) => Some(Box::new(N::F16ToJson::new())),

        // ── 128-bit integers (range-checked / parse / shape) ────
        (PortType::U128, PortType::U64) => Some(Box::new(W::U128ToU64::new())),
        (PortType::I128, PortType::I64) => Some(Box::new(W::I128ToI64::new())),
        (PortType::I64, PortType::U128) => Some(Box::new(W::I64ToU128::new())),
        (PortType::U128, PortType::I128) => Some(Box::new(W::U128ToI128::new())),
        (PortType::I128, PortType::U128) => Some(Box::new(W::I128ToU128::new())),
        (PortType::F64, PortType::U128) => Some(Box::new(W::F64ToU128::new())),
        (PortType::F64, PortType::I128) => Some(Box::new(W::F64ToI128::new())),
        (PortType::Str, PortType::U128) => Some(Box::new(W::StrToU128::new())),
        (PortType::Str, PortType::I128) => Some(Box::new(W::StrToI128::new())),
        (PortType::Bytes, PortType::U128) => Some(Box::new(W::BytesToU128::new())),
        (PortType::Bytes, PortType::I128) => Some(Box::new(W::BytesToI128::new())),
        (PortType::Json, PortType::U128) => Some(Box::new(W::JsonToU128::new())),
        (PortType::Json, PortType::I128) => Some(Box::new(W::JsonToI128::new())),

        // ── Scalar matrix completion (library/polyfill_complete.rs) ──
        // Every remaining scalar→scalar narrowing / cross-sign /
        // float→int / int→narrow-float cell, so the 14×14 scalar
        // block has no `·`. All class B (range-checked, can panic).
        (PortType::U8, PortType::I8) => Some(Box::new(C::U8ToI8::new())),
        (PortType::I8, PortType::U8) => Some(Box::new(C::I8ToU8::new())),
        (PortType::I8, PortType::U16) => Some(Box::new(C::I8ToU16::new())),
        (PortType::I8, PortType::U32) => Some(Box::new(C::I8ToU32::new())),
        (PortType::I8, PortType::U64) => Some(Box::new(C::I8ToU64::new())),
        (PortType::I8, PortType::U128) => Some(Box::new(C::I8ToU128::new())),
        (PortType::U16, PortType::I8) => Some(Box::new(C::U16ToI8::new())),
        (PortType::U16, PortType::I16) => Some(Box::new(C::U16ToI16::new())),
        (PortType::U16, PortType::F16) => Some(Box::new(C::U16ToF16::new())),
        (PortType::I16, PortType::U8) => Some(Box::new(C::I16ToU8::new())),
        (PortType::I16, PortType::I8) => Some(Box::new(C::I16ToI8::new())),
        (PortType::I16, PortType::U16) => Some(Box::new(C::I16ToU16::new())),
        (PortType::I16, PortType::F16) => Some(Box::new(C::I16ToF16::new())),
        (PortType::I16, PortType::U32) => Some(Box::new(C::I16ToU32::new())),
        (PortType::I16, PortType::U64) => Some(Box::new(C::I16ToU64::new())),
        (PortType::I16, PortType::U128) => Some(Box::new(C::I16ToU128::new())),
        (PortType::U32, PortType::I8) => Some(Box::new(C::U32ToI8::new())),
        (PortType::U32, PortType::I16) => Some(Box::new(C::U32ToI16::new())),
        (PortType::U32, PortType::F16) => Some(Box::new(C::U32ToF16::new())),
        (PortType::I32, PortType::U8) => Some(Box::new(C::I32ToU8::new())),
        (PortType::I32, PortType::U16) => Some(Box::new(C::I32ToU16::new())),
        (PortType::I32, PortType::F16) => Some(Box::new(C::I32ToF16::new())),
        (PortType::I32, PortType::U128) => Some(Box::new(C::I32ToU128::new())),
        (PortType::F16, PortType::U8) => Some(Box::new(C::F16ToU8::new())),
        (PortType::F16, PortType::I8) => Some(Box::new(C::F16ToI8::new())),
        (PortType::F16, PortType::U16) => Some(Box::new(C::F16ToU16::new())),
        (PortType::F16, PortType::I16) => Some(Box::new(C::F16ToI16::new())),
        (PortType::F16, PortType::U32) => Some(Box::new(C::F16ToU32::new())),
        (PortType::F16, PortType::I32) => Some(Box::new(C::F16ToI32::new())),
        (PortType::F16, PortType::U64) => Some(Box::new(C::F16ToU64::new())),
        (PortType::F16, PortType::I64) => Some(Box::new(C::F16ToI64::new())),
        (PortType::F16, PortType::U128) => Some(Box::new(C::F16ToU128::new())),
        (PortType::F16, PortType::I128) => Some(Box::new(C::F16ToI128::new())),
        (PortType::F32, PortType::U8) => Some(Box::new(C::F32ToU8::new())),
        (PortType::F32, PortType::I8) => Some(Box::new(C::F32ToI8::new())),
        (PortType::F32, PortType::U16) => Some(Box::new(C::F32ToU16::new())),
        (PortType::F32, PortType::I16) => Some(Box::new(C::F32ToI16::new())),
        (PortType::F32, PortType::U128) => Some(Box::new(C::F32ToU128::new())),
        (PortType::F32, PortType::I128) => Some(Box::new(C::F32ToI128::new())),
        (PortType::I64, PortType::F16) => Some(Box::new(C::I64ToF16::new())),
        (PortType::U128, PortType::U8) => Some(Box::new(C::U128ToU8::new())),
        (PortType::U128, PortType::I8) => Some(Box::new(C::U128ToI8::new())),
        (PortType::U128, PortType::U16) => Some(Box::new(C::U128ToU16::new())),
        (PortType::U128, PortType::I16) => Some(Box::new(C::U128ToI16::new())),
        (PortType::U128, PortType::F16) => Some(Box::new(C::U128ToF16::new())),
        (PortType::U128, PortType::U32) => Some(Box::new(C::U128ToU32::new())),
        (PortType::U128, PortType::I32) => Some(Box::new(C::U128ToI32::new())),
        (PortType::U128, PortType::F32) => Some(Box::new(C::U128ToF32::new())),
        (PortType::U128, PortType::I64) => Some(Box::new(C::U128ToI64::new())),
        (PortType::I128, PortType::U8) => Some(Box::new(C::I128ToU8::new())),
        (PortType::I128, PortType::I8) => Some(Box::new(C::I128ToI8::new())),
        (PortType::I128, PortType::U16) => Some(Box::new(C::I128ToU16::new())),
        (PortType::I128, PortType::I16) => Some(Box::new(C::I128ToI16::new())),
        (PortType::I128, PortType::F16) => Some(Box::new(C::I128ToF16::new())),
        (PortType::I128, PortType::U32) => Some(Box::new(C::I128ToU32::new())),
        (PortType::I128, PortType::I32) => Some(Box::new(C::I128ToI32::new())),
        (PortType::I128, PortType::F32) => Some(Box::new(C::I128ToF32::new())),
        (PortType::I128, PortType::U64) => Some(Box::new(C::I128ToU64::new())),

        // ── Vector lane completion — class B (lossy / checked) ──
        // Inter-lane narrowing + float→int, Bytes/Json/Str decode &
        // parse, float-lane → Json/Str (a non-finite element is
        // `null`).
        (PortType::VecI16, PortType::VecI8) => Some(Box::new(C::VecI16ToVecI8::new())),
        (PortType::VecI16, PortType::VecF16) => Some(Box::new(C::VecI16ToVecF16::new())),
        (PortType::VecI32, PortType::VecI8) => Some(Box::new(C::VecI32ToVecI8::new())),
        (PortType::VecI32, PortType::VecI16) => Some(Box::new(C::VecI32ToVecI16::new())),
        (PortType::VecI32, PortType::VecF16) => Some(Box::new(C::VecI32ToVecF16::new())),
        (PortType::VecI64, PortType::VecI8) => Some(Box::new(C::VecI64ToVecI8::new())),
        (PortType::VecI64, PortType::VecI16) => Some(Box::new(C::VecI64ToVecI16::new())),
        (PortType::VecI64, PortType::VecI32) => Some(Box::new(C::VecI64ToVecI32::new())),
        (PortType::VecI64, PortType::VecF16) => Some(Box::new(C::VecI64ToVecF16::new())),
        (PortType::VecI64, PortType::VecF32) => Some(Box::new(C::VecI64ToVecF32::new())),
        (PortType::VecF16, PortType::VecI8) => Some(Box::new(C::VecF16ToVecI8::new())),
        (PortType::VecF16, PortType::VecI16) => Some(Box::new(C::VecF16ToVecI16::new())),
        (PortType::VecF16, PortType::VecI32) => Some(Box::new(C::VecF16ToVecI32::new())),
        (PortType::VecF16, PortType::VecI64) => Some(Box::new(C::VecF16ToVecI64::new())),
        (PortType::VecF32, PortType::VecI8) => Some(Box::new(C::VecF32ToVecI8::new())),
        (PortType::VecF32, PortType::VecI16) => Some(Box::new(C::VecF32ToVecI16::new())),
        (PortType::VecF32, PortType::VecI64) => Some(Box::new(C::VecF32ToVecI64::new())),
        (PortType::VecF32, PortType::VecF16) => Some(Box::new(C::VecF32ToVecF16::new())),
        (PortType::VecF64, PortType::VecI8) => Some(Box::new(C::VecF64ToVecI8::new())),
        (PortType::VecF64, PortType::VecI16) => Some(Box::new(C::VecF64ToVecI16::new())),
        (PortType::VecF64, PortType::VecI32) => Some(Box::new(C::VecF64ToVecI32::new())),
        (PortType::VecF64, PortType::VecI64) => Some(Box::new(C::VecF64ToVecI64::new())),
        (PortType::VecF64, PortType::VecF16) => Some(Box::new(C::VecF64ToVecF16::new())),
        (PortType::VecF64, PortType::VecF32) => Some(Box::new(C::VecF64ToVecF32::new())),
        (PortType::Bytes, PortType::VecF64) => Some(Box::new(C::BytesToVecF64::new())),
        (PortType::Bytes, PortType::VecI64) => Some(Box::new(C::BytesToVecI64::new())),
        (PortType::Bytes, PortType::VecF16) => Some(Box::new(C::BytesToVecF16::new())),
        (PortType::Bytes, PortType::VecI16) => Some(Box::new(C::BytesToVecI16::new())),
        (PortType::Bytes, PortType::VecI8) => Some(Box::new(C::BytesToVecI8::new())),
        (PortType::VecF64, PortType::Json) => Some(Box::new(C::VecF64ToJson::new())),
        (PortType::VecF16, PortType::Json) => Some(Box::new(C::VecF16ToJson::new())),
        (PortType::Json, PortType::VecF64) => Some(Box::new(C::JsonToVecF64::new())),
        (PortType::Json, PortType::VecI64) => Some(Box::new(C::JsonToVecI64::new())),
        (PortType::Json, PortType::VecF16) => Some(Box::new(C::JsonToVecF16::new())),
        (PortType::Json, PortType::VecI16) => Some(Box::new(C::JsonToVecI16::new())),
        (PortType::Json, PortType::VecI8) => Some(Box::new(C::JsonToVecI8::new())),
        (PortType::VecF64, PortType::Str) => Some(Box::new(C::VecF64ToStr::new())),
        (PortType::VecF16, PortType::Str) => Some(Box::new(C::VecF16ToStr::new())),
        (PortType::Str, PortType::VecF64) => Some(Box::new(C::StrToVecF64::new())),
        (PortType::Str, PortType::VecI64) => Some(Box::new(C::StrToVecI64::new())),
        (PortType::Str, PortType::VecF16) => Some(Box::new(C::StrToVecF16::new())),
        (PortType::Str, PortType::VecI16) => Some(Box::new(C::StrToVecI16::new())),
        (PortType::Str, PortType::VecI8) => Some(Box::new(C::StrToVecI8::new())),
        // ── A `u64` list and a `bool` list (checked / parsed) ────
        (PortType::VecU64, PortType::VecI64) => Some(Box::new(C::VecU64ToVecI64::new())),
        (PortType::VecU64, PortType::VecI32) => Some(Box::new(C::VecU64ToVecI32::new())),
        (PortType::VecU64, PortType::VecI16) => Some(Box::new(C::VecU64ToVecI16::new())),
        (PortType::VecU64, PortType::VecI8) => Some(Box::new(C::VecU64ToVecI8::new())),
        (PortType::VecU64, PortType::VecF32) => Some(Box::new(C::VecU64ToVecF32::new())),
        (PortType::VecU64, PortType::VecF16) => Some(Box::new(C::VecU64ToVecF16::new())),
        (PortType::VecI64, PortType::VecU64) => Some(Box::new(C::VecI64ToVecU64::new())),
        (PortType::VecI32, PortType::VecU64) => Some(Box::new(C::VecI32ToVecU64::new())),
        (PortType::VecI16, PortType::VecU64) => Some(Box::new(C::VecI16ToVecU64::new())),
        (PortType::VecI8, PortType::VecU64) => Some(Box::new(C::VecI8ToVecU64::new())),
        (PortType::VecF64, PortType::VecU64) => Some(Box::new(C::VecF64ToVecU64::new())),
        (PortType::VecF32, PortType::VecU64) => Some(Box::new(C::VecF32ToVecU64::new())),
        (PortType::VecF16, PortType::VecU64) => Some(Box::new(C::VecF16ToVecU64::new())),
        (PortType::Bytes, PortType::VecU64) => Some(Box::new(C::BytesToVecU64::new())),
        (PortType::Json, PortType::VecU64) => Some(Box::new(C::JsonToVecU64::new())),
        (PortType::Str, PortType::VecU64) => Some(Box::new(C::StrToVecU64::new())),
        (PortType::VecU64, PortType::VecBool) => Some(Box::new(C::VecU64ToVecBool::new())),
        (PortType::VecI64, PortType::VecBool) => Some(Box::new(C::VecI64ToVecBool::new())),
        (PortType::VecI32, PortType::VecBool) => Some(Box::new(C::VecI32ToVecBool::new())),
        (PortType::VecI16, PortType::VecBool) => Some(Box::new(C::VecI16ToVecBool::new())),
        (PortType::VecI8, PortType::VecBool) => Some(Box::new(C::VecI8ToVecBool::new())),
        (PortType::VecF64, PortType::VecBool) => Some(Box::new(C::VecF64ToVecBool::new())),
        (PortType::VecF32, PortType::VecBool) => Some(Box::new(C::VecF32ToVecBool::new())),
        (PortType::VecF16, PortType::VecBool) => Some(Box::new(C::VecF16ToVecBool::new())),
        (PortType::Bytes, PortType::VecBool) => Some(Box::new(C::BytesToVecBool::new())),
        (PortType::Json, PortType::VecBool) => Some(Box::new(C::JsonToVecBool::new())),
        (PortType::Str, PortType::VecBool) => Some(Box::new(C::StrToVecBool::new())),
        // ── A list of strings from its text and its JSON (parsers) ─
        (PortType::Str, PortType::VecStr) => Some(Box::new(P::StrToVecStr::new())),
        (PortType::Json, PortType::VecStr) => Some(Box::new(P::JsonToVecStr::new())),

        _ => None,
    }
}

// ── The one constructor (engines.md §3.5) ─────────────────

use crate::compile::select::{Engine, KernelError, Provenance};
use crate::kernel::Kernel;

/// The outputs whose value is fixed for a kernel's life: those a const
/// binding declares, and those whose producing node is compile-constant.
fn fixed_outputs(resolved: &ResolvedDag) -> std::collections::HashSet<String> {
    let classes = PolydatProgram::classify_lifecycle(
        &resolved.nodes,
        &resolved.wiring,
        &resolved.input_defs,
        &resolved.output_map,
        &resolved.output_modifiers,
    );
    resolved
        .output_map
        .iter()
        .filter(|(name, (node, _))| {
            resolved.const_outputs.contains(*name)
                || classes.lifecycle[*node] == crate::kernel::EvalLifecycle::CompileConst
        })
        .map(|(name, _)| name.clone())
        .collect()
}

impl PolydatAssembler {
    /// Build a kernel on `engine`: the interpreter, the closure tier,
    /// the hybrid kernel, or pure native code, with the provenance mode
    /// the engine names. Every engine accepts every program the
    /// interpreter accepts, or refuses it with a reason naming the node
    /// or construct ([`KernelError::Refused`]).
    pub fn compile(self, engine: Engine) -> Result<Box<dyn Kernel>, KernelError> {
        self.build_on(engine, None)
    }

    /// [`Self::compile`], recording the assembly events in `log`, for
    /// every engine.
    pub fn compile_logged(
        self,
        engine: Engine,
        log: &mut crate::dsl::events::CompileEventLog,
    ) -> Result<Box<dyn Kernel>, KernelError> {
        self.build_on(engine, Some(log))
    }

    /// The kernel on `engine`, with the assembly events recorded in
    /// `log` when one is given: what every engine build reduces to.
    pub(crate) fn build_on(
        self,
        engine: Engine,
        log: Option<&mut crate::dsl::events::CompileEventLog>,
    ) -> Result<Box<dyn Kernel>, KernelError> {
        match engine {
            // The one engine with no slot surface, and so the one this
            // function builds itself.
            Engine::Interpreter(cones) => {
                let mut asm = self;
                asm.jit_mode = Some(cones);
                Ok(Box::new(asm.build_interpreter(log)?))
            }
            // Every compiled engine is built once, by `build_slots_on`,
            // and upcast for the caller who asked for the ordinary
            // surface. One builder, two views.
            _ => Ok(self.build_slots_on(engine, log)?),
        }
    }

    /// Build on `engine` and keep the slot surface: the same kernel
    /// [`Self::compile`] builds, typed as
    /// [`SlotKernel`](crate::compile::SlotKernel) so a caller can read
    /// a buffer slot and evaluate one without boxing a `Value`.
    ///
    /// For testing, measurement and diagnostics, where the layout is
    /// the subject. Normative use is `compile`, which returns the
    /// same kernel as `Box<dyn Kernel>`; a `Box<dyn SlotKernel>`
    /// upcasts to one wherever the ordinary surface will do, so a
    /// caller that wants both needs only this call.
    ///
    /// `Engine::Interpreter` is refused, and cannot be anything else:
    /// the interpreter holds typed `Value` buffers and has no slot to
    /// name. Ask for a compiled engine, or use `compile` and the
    /// `Kernel` trait, which every engine answers.
    pub fn compile_slots(
        self,
        engine: Engine,
    ) -> Result<Box<dyn crate::compile::SlotKernel>, KernelError> {
        self.build_slots_on(engine, None)
    }

    /// [`Self::compile_slots`], recording the assembly events in `log`.
    pub fn compile_slots_logged(
        self,
        engine: Engine,
        log: &mut crate::dsl::events::CompileEventLog,
    ) -> Result<Box<dyn crate::compile::SlotKernel>, KernelError> {
        self.build_slots_on(engine, Some(log))
    }

    /// The slot surface on `engine`, initialized: its consts are
    /// evaluated.
    fn build_slots_on(
        self,
        engine: Engine,
        log: Option<&mut crate::dsl::events::CompileEventLog>,
    ) -> Result<Box<dyn crate::compile::SlotKernel>, KernelError> {
        let template = self.template;
        let mut kernel = self.build_slots_with_log(engine, log)?;
        if !template {
            crate::kernel::Kernel::init(kernel.as_mut())?;
        }
        Ok(kernel)
    }

    /// The compiled kernel on `engine`, not yet initialized.
    fn build_slots_with_log(
        self,
        engine: Engine,
        mut log: Option<&mut crate::dsl::events::CompileEventLog>,
    ) -> Result<Box<dyn crate::compile::SlotKernel>, KernelError> {
        let refused = |reason: String| KernelError::Refused { engine, reason };
        // A builder names its tier but not the provenance mode it was
        // asked for, which the caller is entitled to see back. Only a
        // refusal is restamped: a fold failure belongs to the program
        // and names no engine at all.
        let asked = |e: KernelError| match e {
            KernelError::Refused { reason, .. } => KernelError::Refused { engine, reason },
            other => other,
        };
        let strict = self.strict;
        #[cfg(feature = "jit")]
        let rounds = self.rounds.clone();
        match engine {
            Engine::Interpreter(_) => Err(refused(
                "the interpreter has no slot buffer: its buffers are typed `Value`s, so \
                 there is no slot to name. Ask for `closures`, `native` or `pure-native` \
                 for the slot surface, or compile with `compile` and drive the \
                 kernel through the `Kernel` trait, which every engine answers."
                    .into(),
            )),
            Engine::Closures(prov) => {
                let resolved = self.resolve_with_log(log.as_deref_mut())?;
                Self::audit(&resolved, strict, log.as_deref_mut())?;
                let folded = log.is_some().then(|| Self::constant_sites(&resolved));
                let (node_total, output_total) =
                    (resolved.nodes.len(), resolved.output_order.len());
                let kernel = Self::closures_from(resolved, prov).map_err(asked)?;
                Self::log_folded(kernel.as_ref(), folded, log.as_deref_mut());
                Self::log_summary(log, node_total, output_total);
                Ok(kernel)
            }
            // Available in every build. Without the `jit` feature this
            // engine's kernel has no native segment in it and every
            // step is a closure, which `plan()` reports as it reports
            // any other mix; the engine is the kernel architecture, and
            // how much of it got native code is the plan. Refusing here
            // would take a working tier away from an architecture that
            // has no code generator, which is the one place it is most
            // worth keeping every engine that can be built.
            Engine::Native(prov) => {
                {
                    let resolved = self.resolve_with_log(log.as_deref_mut())?;
                    Self::audit(&resolved, strict, log.as_deref_mut())?;
                    let folded = log.is_some().then(|| Self::constant_sites(&resolved));
                    let (node_total, output_total) =
                        (resolved.nodes.len(), resolved.output_order.len());
                    // Push without the cone guard has no native kernel
                    // (engines.md §4), so a request for it cannot be
                    // realized. Refuse it rather than build push-pull and
                    // report a mode the caller did not ask for: a kernel's
                    // reported configuration is the one it runs.
                    if prov == Provenance::Push {
                        return Err(refused(
                            "native code has no push-only kernel: push-side invalidation \
                             without the cone guard has no native form. Ask for `push-pull` \
                             for both, `pull` for the guard alone, or `auto` to let the \
                             selector choose; `push` alone is available on the closure tier."
                                .into(),
                        ));
                    }
                    let prov = Self::provenance_for(prov, &resolved);
                    let kernel = Self::hybrid_from(resolved).map_err(asked)?;
                    let kernel: Box<dyn crate::compile::SlotKernel> = match prov {
                        Provenance::Raw => Box::new(kernel.into_raw()),
                        Provenance::Pull => Box::new(kernel.into_pull()),
                        // `provenance_for` resolves `Auto` to `Raw`,
                        // `Pull`, or `PushPull`, and `Push` was refused
                        // above, so this arm is `PushPull` in practice.
                        // It refuses rather than panics if the selector
                        // ever gains a mode with no native kernel.
                        Provenance::PushPull | Provenance::Auto => Box::new(kernel),
                        Provenance::Push => {
                            return Err(refused("native code has no push-only kernel".into()));
                        }
                    };
                    Self::log_folded(kernel.as_ref(), folded, log.as_deref_mut());
                    Self::log_summary(log, node_total, output_total);
                    Ok(kernel)
                }
            }
            Engine::PureNative(prov) => {
                #[cfg(feature = "jit")]
                {
                    let resolved = self.resolve_with_log(log.as_deref_mut())?;
                    Self::audit(&resolved, strict, log.as_deref_mut())?;
                    let folded = log.is_some().then(|| Self::constant_sites(&resolved));
                    let (node_total, output_total) =
                        (resolved.nodes.len(), resolved.output_order.len());
                    // Only raw and push+pull have a pure kernel. A named
                    // mode with none is refused rather than silently
                    // answered with another, because a kernel reports
                    // the configuration it runs; `Auto` delegated the
                    // choice, so the selector's pull resolves to
                    // push+pull, whose guard subsumes it.
                    let prov = match prov {
                        Provenance::Auto => match Self::provenance_for(prov, &resolved) {
                            Provenance::Raw => Provenance::Raw,
                            _ => Provenance::PushPull,
                        },
                        named @ (Provenance::Raw | Provenance::PushPull) => named,
                        other => {
                            // The engines that do have the refused
                            // mode: the closure tier has every one, and
                            // native code has the guard alone but no
                            // push-only kernel.
                            let (mode, elsewhere) = match other {
                                Provenance::Pull => ("pull", "on `native` and on `closures`"),
                                _ => ("push", "on `closures` only"),
                            };
                            return Err(refused(format!(
                                "pure native code has no {mode} kernel: the tier keeps only \
                                 the two forms the differential needs. Ask for `raw` or \
                                 `push-pull`, or `auto` to let the selector choose; `{mode}` \
                                 alone is available {elsewhere}.",
                            )));
                        }
                    };
                    let kernel: Box<dyn crate::compile::SlotKernel> = match prov {
                        Provenance::Raw => {
                            Box::new(Self::jit_raw_from(resolved, rounds.as_ref()).map_err(asked)?)
                        }
                        _ => Box::new(Self::jit_push_pull_from(resolved).map_err(asked)?),
                    };
                    Self::log_folded(kernel.as_ref(), folded, log.as_deref_mut());
                    Self::log_summary(log, node_total, output_total);
                    Ok(kernel)
                }
                #[cfg(not(feature = "jit"))]
                {
                    let _ = (prov, log);
                    Err(refused(
                        "this build has no native code (the `jit` feature is off)".into(),
                    ))
                }
            }
        }
    }

    /// The nodes the compile-constant fold applies to, as the
    /// interpreter's fold selects them: no input reaches the node and it
    /// has one output; with the slot and type to read once the kernel is
    /// built.
    fn constant_sites(resolved: &ResolvedDag) -> Vec<(String, usize, crate::ast::PortType)> {
        let classes = PolydatProgram::classify_lifecycle(
            &resolved.nodes,
            &resolved.wiring,
            &resolved.input_defs,
            &resolved.output_map,
            &resolved.output_modifiers,
        );
        let layout = slot_layout(resolved);
        resolved
            .nodes
            .iter()
            .enumerate()
            .filter(|(i, n)| {
                classes.lifecycle[*i] == crate::kernel::EvalLifecycle::CompileConst
                    && n.meta().outs.len() == 1
            })
            .map(|(i, n)| {
                (
                    n.meta().name.clone(),
                    layout.port_offsets[i][0],
                    n.meta().outs[0].typ,
                )
            })
            .collect()
    }

    /// Record the constants the build folded, as the interpreter's fold
    /// records its own: one event per node, with the value it holds.
    fn log_folded(
        kernel: &dyn Kernel,
        sites: Option<Vec<(String, usize, crate::ast::PortType)>>,
        log: Option<&mut crate::dsl::events::CompileEventLog>,
    ) {
        let (Some(sites), Some(log)) = (sites, log) else {
            return;
        };
        for (node, slot, ty) in sites {
            let value =
                crate::kernel::KernelInternals::slot_value(kernel, crate::kernel::SEAL, slot, ty);
            if !matches!(value, crate::ast::Value::None) {
                log.push(crate::dsl::events::CompileEvent::ConstantFolded {
                    node,
                    value: value.to_display_string(),
                });
            }
        }
    }

    /// The provenance mode a compiled engine builds for `prov`: `Auto`
    /// is the selector's choice from the resolved graph's shape
    /// ([`select::select_prov_mode`]), on the closure tier and the
    /// native engine alike; a named mode is taken as given.
    fn provenance_for(prov: Provenance, resolved: &ResolvedDag) -> Provenance {
        match prov {
            Provenance::Auto => {
                let analysis = select::analyze_graph(
                    &resolved.nodes,
                    &resolved.wiring,
                    &resolved.output_map,
                    &resolved.input_defs,
                    &resolved.const_inits,
                );
                match select::select_prov_mode(&analysis) {
                    ProvMode::Raw => Provenance::Raw,
                    ProvMode::Pull => Provenance::Pull,
                    ProvMode::PushPull => Provenance::PushPull,
                }
            }
            p => p,
        }
    }

    /// The closure-tier kernel of a resolved graph in one provenance
    /// mode, or why the closure tier refuses the graph.
    fn closures_from(
        resolved: ResolvedDag,
        prov: Provenance,
    ) -> Result<Box<dyn crate::compile::SlotKernel>, KernelError> {
        let prov = Self::provenance_for(prov, &resolved);
        let (coord_count, total_slots, steps, output_map, ref_slots, mut extras) =
            Self::build_p2_layout(&resolved).map_err(Self::refused_by_closures)?;
        let dependents = (!matches!(prov, Provenance::Raw)).then(|| {
            slot_layout(&resolved).expand_dependents(
                &resolved,
                &PolydatProgram::compute_dependents(
                    &PolydatProgram::compute_provenance(&resolved.nodes, &resolved.wiring),
                    resolved.input_defs.len(),
                ),
            )
        });
        let dependents = move || dependents.expect("computed for every mode that reads it");
        // The build folds the compile-constant nodes through them, and
        // a step that takes a `None` input itself evaluates its node
        // over typed values when one is present, as one that may answer
        // `None` and whose op cannot say so does on every run.
        extras.nodes = std::sync::Arc::new(resolved.nodes);
        Ok(match prov {
            Provenance::Raw => Box::new(CompiledKernelRaw::new(
                coord_count,
                total_slots,
                steps,
                output_map,
                ref_slots,
                extras,
            )?),
            Provenance::Push => Box::new(CompiledKernelPush::new(
                coord_count,
                total_slots,
                steps,
                output_map,
                dependents(),
                ref_slots,
                extras,
            )?),
            Provenance::Pull => Box::new(CompiledKernelPull::new(
                coord_count,
                total_slots,
                steps,
                output_map,
                &dependents(),
                ref_slots,
                extras,
            )?),
            Provenance::PushPull | Provenance::Auto => Box::new(CompiledKernelPushPull::new(
                coord_count,
                total_slots,
                steps,
                output_map,
                dependents(),
                ref_slots,
                extras,
            )?),
        })
    }
}

#[cfg(test)]
mod strict_values_tests {
    use super::*;
    use crate::ast::{NodeMeta, Port, Slot, Value};
    use crate::dsl::const_constraints::ConstConstraint;
    use crate::dsl::events::{CompileEvent, CompileEventLog};

    /// A pass-through whose one input declares `NonZeroU64`.
    struct NonZeroSink {
        meta: NodeMeta,
    }

    impl NonZeroSink {
        fn new() -> Self {
            let mut port = Port::u64("divisor");
            port.constraint = Some(ConstConstraint::NonZeroU64);
            NonZeroSink {
                meta: NodeMeta {
                    name: "nonzero_sink".into(),
                    ins: vec![Slot::Wire(port)],
                    outs: vec![Port::u64("output")],
                },
            }
        }
    }

    impl PolydatNode for NonZeroSink {
        fn meta(&self) -> &NodeMeta {
            &self.meta
        }
        fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
            outputs[0] = inputs[0].clone();
        }
    }

    fn inserted(asm: PolydatAssembler) -> usize {
        let mut log = CompileEventLog::new();
        asm.resolve_with_log(Some(&mut log)).expect("resolve");
        log.events()
            .iter()
            .filter(|e| matches!(e, CompileEvent::AssertionInserted { .. }))
            .count()
    }

    /// An assertion node the compiler did not insert for the sink's
    /// constraint proves nothing: here it guards a different
    /// constraint, and the sink still gets its own guard.
    #[test]
    fn an_upstream_assertion_for_another_constraint_is_not_proof() {
        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_node(
            "ranged",
            crate::library::assertions::assert_value_node(
                PortType::U64,
                ConstConstraint::RangeU64 { min: 0, max: 10 },
            ),
            vec![WireRef::input("cycle")],
        );
        asm.add_node(
            "sink",
            Box::new(NonZeroSink::new()),
            vec![WireRef::node("ranged")],
        );
        asm.add_output("out", WireRef::node("sink"));
        asm.set_strict_wires(false, true);
        assert_eq!(inserted(asm), 1);
    }

    /// A node named like an inserted guard is not one: the mark is
    /// structural, never a name.
    #[test]
    fn a_guard_like_name_is_not_proof() {
        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_node(
            "__assert_v_0",
            Box::new(crate::library::identity::Identity::new(PortType::U64)),
            vec![WireRef::input("cycle")],
        );
        asm.add_node(
            "sink",
            Box::new(NonZeroSink::new()),
            vec![WireRef::node("__assert_v_0")],
        );
        asm.add_output("out", WireRef::node("sink"));
        asm.set_strict_wires(false, true);
        assert_eq!(inserted(asm), 1);
    }

    /// A node added under a scope's `strict_values` is checked though
    /// the program's own pragmas leave the flag off; one added outside
    /// the scope is not.
    #[test]
    fn scope_strictness_marks_only_the_nodes_added_under_it() {
        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        let before = asm.set_scope_strict_values(Some(true));
        assert_eq!(before, None);
        asm.add_node(
            "inner",
            Box::new(NonZeroSink::new()),
            vec![WireRef::input("cycle")],
        );
        asm.set_scope_strict_values(before);
        asm.add_node(
            "outer",
            Box::new(NonZeroSink::new()),
            vec![WireRef::input("cycle")],
        );
        asm.add_output("a", WireRef::node("inner"));
        asm.add_output("b", WireRef::node("outer"));
        assert_eq!(inserted(asm), 1);
    }

    /// A node added under a scope whose pragmas leave `strict_values`
    /// off is unchecked though the program's own pragmas turn it on;
    /// the program's nodes are checked.
    #[test]
    fn a_non_strict_scope_is_unchecked_under_a_strict_program() {
        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        let before = asm.set_scope_strict_values(Some(false));
        asm.add_node(
            "inner",
            Box::new(NonZeroSink::new()),
            vec![WireRef::input("cycle")],
        );
        asm.set_scope_strict_values(before);
        asm.add_node(
            "outer",
            Box::new(NonZeroSink::new()),
            vec![WireRef::input("cycle")],
        );
        asm.add_output("a", WireRef::node("inner"));
        asm.add_output("b", WireRef::node("outer"));
        asm.set_strict_wires(false, true);
        assert_eq!(inserted(asm), 1);
    }
}

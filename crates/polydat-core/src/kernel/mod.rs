// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Polydat runtime kernel: compiled DAG with pull-through evaluation.
//!
//! ## Architecture
//!
//! ```text
//! PolydatProgram (Arc, immutable, shared across all fibers)
//! ┌──────────────────────────────────────────────────────────────┐
//! │  nodes[]           — Box<dyn PolydatNode> in topological order│
//! │  wiring[]          — per-node input source tables            │
//! │  input_defs[]      — coordinates first, then externs          │
//! │  output_map/list   — name → (node_idx, port_idx), in order   │
//! │  input_dependents  — per input, the nodes downstream of it   │
//! │  traversals[]      — the `for` bodies, one program each      │
//! │  ledger            — the tree's CompileLedger                │
//! └──────────────────────────────────────────────────────────────┘
//!
//! PolydatState (per-fiber, mutable, private — never shared)
//! ┌──────────────────────────────────────────────────────────────┐
//! │  EngineCore:                                                 │
//! │    buffers[][]       — per-node output value slots:          │
//! │      ┌───────────┐                                           │
//! │      │ node 0    │ [Value, Value, ...]  (one per output port)│
//! │      │ node 1    │ [Value]                                   │
//! │      └───────────┘                                           │
//! │    node_clean[]      — whether a node's buffers are current  │
//! │    inputs[]          — current input values, coords + externs│
//! │    input_defaults[]  — what reset restores                   │
//! │    shared_cells[]    — cell-bound input slots                 │
//! │    output_cells[]    — broadcast cells of computed outputs    │
//! │    input_scratch[]   — temp buffer for node input gathering  │
//! │    node_scratch[]    — per-node memo space                   │
//! └──────────────────────────────────────────────────────────────┘
//!
//! Evaluation:
//!   1. kernel.put_coordinates(&[cycle])  → writes the coordinates and
//!                                     marks their dependents unclean
//!   2. kernel.pull("name")          → walks the output's cone, skips
//!                                     clean nodes, returns the buffer
//!
//! Workload params:
//!   Numeric and string workload params are injected into the Polydat
//!   source as constant bindings before compilation. They resolve
//!   as normal Polydat outputs — no separate globals mechanism needed.
//! ```

mod access;
pub mod activation;
mod api;
mod api_impl;
mod assign;
mod bind;
mod build_warning;
pub(crate) mod engines;
mod fold;
pub mod intern;
pub mod interp;
pub(crate) mod late;
pub mod lines;
mod manifest;
mod opt;
mod program;
mod scope;
mod state;
pub mod stream;
pub mod subcontext;
mod widened;
pub use activation::{Activation, ActivationError, CursorSlice, TraversalStream};
pub use bind::{bind_under, propagate_inputs};
pub use build_warning::{BuildWarning, WrapOp, WrapSite, WrappingFold};

pub use access::{Accessor, MemberRef, OutputRef, ReadError};
pub(crate) use access::{PlannedOutput, ReadPlan, ReadSet, too_many_coordinates, unknown_output};
pub(crate) use api::SharedKernel;
pub(crate) use api::internals::{
    KernelInternals, RangeRounds, RoundFeed, RoundsEnd, SEAL, Seal, SlotRounds,
};
pub use api::{
    Construction, Kernel, KernelProgram, Metadata, ProgramId, RefusedValue, SharedCellError,
    TraverseError, WriteError, WriteThroughError,
};
pub use assign::{Assigner, CoordinateRef, ExternRef, HeldKernel, RegisterCoordinateRef};
pub(crate) use assign::{PutPlan, RegisterPutPlan};
pub use engines::*;
pub(crate) use fold::FoldKey;
pub use fold::FoldRecord;
pub use intern::{StaticInterner, static_pair};
pub use manifest::{ManifestEntry, extract_manifest};
pub use opt::KernelOptLevel;
pub use program::*;
pub use scope::{ScopeCoord, format_scope_coordinate_path};
pub use state::*;
pub use stream::StreamRef;

use crate::ast::Value;

/// Source of a value for a node input port.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum WireSource {
    /// A named input, by index into the unified input array.
    /// Includes both coordinate inputs and capture inputs.
    Input(usize),
    /// Output of another node: `(node_index, output_port_index)`.
    NodeOutput(usize, usize),
}

/// Classification of a named input by its evaluation lifecycle.
///
/// See `crates/polydat/docs/design/evaluation_model.md` for the lifecycle classification.
/// The init-binding contract uses this to decide whether a wire
/// to an `Input(idx)` is effectively-const at scope-init time:
/// `IterationExtern` slots count as effectively-const (rebound
/// once per scope activation); `Coordinate` and `ExternalWrite`
/// slots are dynamic and disqualify any init binding that reaches
/// them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputKind {
    /// Dimensional input declared by `input (cycle: u64, ...: u64)` —
    /// dynamic, written at every coordinate advance.
    Coordinate,
    /// External slot populated by `materialize_wiring_from_outer` from an
    /// enclosing `for_each` / `for_combinations` clause —
    /// effectively-const for the duration of one scope activation.
    IterationExtern,
    /// External port declared by `extern name: type = default` —
    /// written by capture extraction during op execution; dynamic
    /// across cycle boundaries within a stanza.
    ExternalWrite,
    /// The captured value of a `const` binding (`__const_<name>`),
    /// written only when the kernel is initialized ([`ConstInit`]). A
    /// host write to it is refused (`WriteError::ConstSlot`).
    Const,
}

/// How one `const` binding is initialized.
///
/// When a kernel is initialized, `source` (the const's own expression,
/// compiled as the output `__init_<name>`) is evaluated once and its
/// value written into `slot` (`__const_<name>`), which everything that
/// reads the const reads. A `None` value falls back to the `fallback`
/// input, the value a binder copied from the enclosing scope, so a const
/// that yields nothing leaves the outer binding visible. Nothing
/// re-evaluates the const afterwards; `Kernel::init` does it again.
///
/// The assembler writes these records when it resolves a graph, for
/// every const whose value is not known at build, and resolves each
/// name to its index then, so initialization looks nothing up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstInit {
    /// The const's name, and the output that reads it.
    pub name: String,
    /// The input slot holding the captured value.
    pub slot: String,
    /// The output computing the const's expression.
    pub source: String,
    /// The input holding the enclosing scope's value, when the const's
    /// expression references names.
    pub fallback: Option<String>,
    /// Whether this is the computed starting value of a `shared`
    /// register rather than a const: `slot` is the register's own input,
    /// and initialization writes it only while nothing has written the
    /// register, so a scope attached to a register another scope
    /// declared never seeds it again.
    pub register: bool,
    /// `slot`'s index among the kernel's inputs.
    pub(crate) slot_index: usize,
    /// `source`'s index among the kernel's outputs.
    pub(crate) source_index: usize,
    /// `fallback`'s index among the kernel's inputs.
    pub(crate) fallback_index: Option<usize>,
}

/// What a [`ConstInit`] initializes, which a failure to initialize it
/// names ([`KernelError::ConstInit`](crate::KernelError::ConstInit)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitBinding {
    /// A `const` binding.
    Const,
    /// The computed starting value of a `shared` register.
    SharedStart,
}

impl InitBinding {
    /// The phrase naming the binding `name` in a message: "the const
    /// 'k'", or "the starting value of the shared register 'h'".
    pub fn describe(self, name: &str) -> String {
        match self {
            InitBinding::Const => format!("the const '{name}'"),
            InitBinding::SharedStart => {
                format!("the starting value of the shared register '{name}'")
            }
        }
    }
}

impl ConstInit {
    /// What this initializes: a const, or a shared register's start.
    pub fn binding(&self) -> InitBinding {
        if self.register {
            InitBinding::SharedStart
        } else {
            InitBinding::Const
        }
    }
}

/// Whether `name` reads as a name the program wrote: a binding, a
/// record's member (`p.level`, `p__level`), an input, or a name a host
/// gave a node, and not one the compiler makes up for a part of an
/// expression (`r__anon_0`), for a module body's binding (`__m_0_y`) or
/// for another node of its own (`__fold_arg_0`, `__destruct_3`), which
/// begin `__` or hold `__anon_`. A failure or a refusal names a node by
/// such a name only, and [`Kernel::output_names`] lists the outputs of
/// such names, with those the program wrote under a name that reads as
/// the compiler's.
pub(crate) fn is_written_name(name: &str) -> bool {
    !name.starts_with("__") && !name.contains("__anon_")
}

/// The wire or node `name` as a refusal, a type mismatch's wiring or a
/// failure shows it: as the program wrote it, a record member's wire
/// `p__level` as `p.level` (a nested member's `p__a__b` as `p.a.b`),
/// and `None` for a name the compiler made ([`is_written_name`]), which
/// is no name to show. Every place that names a wire in a sentence to
/// the program's author goes through this, so none shows the compiler's
/// spelling of a member.
pub(crate) fn wire_as_written(name: &str) -> Option<String> {
    is_written_name(name).then(|| name.replace("__", "."))
}

/// `text`, a sentence or an expression as the compiler printed it, with
/// each name in it that is a record member's wire shown as written
/// ([`wire_as_written`]): `r__a.m` reads `r.a.m`. A name the compiler
/// made is left as it is, and so is every other character.
pub(crate) fn names_as_written(text: &str) -> String {
    let is_name = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(is_name) {
        out.push_str(&rest[..start]);
        let after = &rest[start..];
        let end = after.find(|c: char| !is_name(c)).unwrap_or(after.len());
        let name = &after[..end];
        match wire_as_written(name) {
            Some(shown) => out.push_str(&shown),
            None => out.push_str(name),
        }
        rest = &after[end..];
    }
    out.push_str(rest);
    out
}

/// The text of a caught panic: its `String` or `&str` payload.
pub(crate) fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else {
        "<non-string panic payload>".to_string()
    }
}

/// Definition of a named input to the Polydat graph.
///
/// All inputs — coordinates, iteration externs, and external-write ports
/// — are defined uniformly. Coordinates default to `Value::U64(0)`,
/// captures default to `Value::None` (unset until a capture writes
/// to them) or to their declared default. The `kind` field carries
/// the lifecycle classification used by the const-binding contract
/// (evaluation_model.md, "Const Binding Contract").
#[derive(Debug, Clone)]
pub struct InputDef {
    /// Input name (e.g., "cycle", "username").
    pub name: String,
    /// Default value. Coordinates default to U64(0), captures
    /// to their declared default (or None if unset).
    pub default: Value,
    /// The declared port type for this input. Used by the assembler
    /// for type checking when wiring nodes to this input.
    pub port_type: crate::ast::PortType,
    /// Lifecycle classification. The assembler's coordinate inputs
    /// are `Coordinate`; the DSL compiler sets `IterationExtern` for
    /// iteration externs and `ExternalWrite` for `extern` ports.
    pub kind: InputKind,
    /// Whether the author wrote this input's type or the compiler
    /// inferred it (input_variance.md §3). An inferred input is *open*:
    /// the host may write a value of another type, and whether the
    /// compiler converts it is `CompileOptions::input_variance`'s call.
    pub type_origin: TypeOrigin,
    /// For a converted input: the type its consumers read, which is
    /// what the input reports as its type. The slot itself is `Dyn`
    /// and holds the value as written; `None` for every other input.
    pub converts_to: Option<crate::ast::PortType>,
}

/// How an input's type was established (input_variance.md §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeOrigin {
    /// The author wrote it: `input x: T`, `extern x: T`, `shared x`.
    /// The input is invariant, and a write of another type is refused.
    Declared,
    /// The compiler inferred it: an `input` with no type, or an
    /// auto-extern typed from the binding that reads it.
    Inferred,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Arc;

    #[test]
    fn capture_inputs_persist_across_put_coordinates() {
        // Program with 1 coordinate (cycle) + 2 capture inputs
        let program = Arc::new(PolydatProgram::with_inputs(
            vec![],
            vec![],
            vec![
                InputDef {
                    name: "cycle".into(),
                    default: Value::U64(0),
                    port_type: crate::ast::PortType::U64,
                    kind: InputKind::Coordinate,
                    type_origin: crate::kernel::TypeOrigin::Declared,
                    converts_to: None,
                },
                InputDef {
                    name: "balance".into(),
                    default: Value::F64(0.0),
                    port_type: crate::ast::PortType::F64,
                    kind: InputKind::ExternalWrite,
                    type_origin: crate::kernel::TypeOrigin::Declared,
                    converts_to: None,
                },
                InputDef {
                    name: "auth_token".into(),
                    default: Value::Str("anonymous".into()),
                    port_type: crate::ast::PortType::Str,
                    kind: InputKind::ExternalWrite,
                    type_origin: crate::kernel::TypeOrigin::Declared,
                    converts_to: None,
                },
            ],
            1, // coord_count
            HashMap::new(),
            Vec::new(),
            "",
            "(test)",
            crate::kernel::CompileLedger::new(),
        ));
        let mut state = program.create_state();

        // Default values for capture inputs
        assert_eq!(state.get_input(1), Value::F64(0.0));
        assert_eq!(state.get_input(2), Value::Str("anonymous".into()));

        // Set capture inputs individually
        state.set_input(1, Value::F64(1234.56));
        state.set_input(2, Value::Str("token_abc".into()));
        assert_eq!(state.get_input(1), Value::F64(1234.56));
        assert_eq!(state.get_input(2), Value::Str("token_abc".into()));

        // Capture inputs persist when coordinates change
        state.put_coordinates(&[42]);
        assert_eq!(state.get_input(1), Value::F64(1234.56));
        assert_eq!(state.get_input(2), Value::Str("token_abc".into()));
    }

    #[test]
    fn reset_inputs_restores_capture_defaults() {
        let program = Arc::new(PolydatProgram::with_inputs(
            vec![],
            vec![],
            vec![
                InputDef {
                    name: "cycle".into(),
                    default: Value::U64(0),
                    port_type: crate::ast::PortType::U64,
                    kind: InputKind::Coordinate,
                    type_origin: crate::kernel::TypeOrigin::Declared,
                    converts_to: None,
                },
                InputDef {
                    name: "token".into(),
                    default: Value::Str("anon".into()),
                    port_type: crate::ast::PortType::Str,
                    kind: InputKind::ExternalWrite,
                    type_origin: crate::kernel::TypeOrigin::Declared,
                    converts_to: None,
                },
            ],
            1,
            HashMap::new(),
            Vec::new(),
            "",
            "(test)",
            crate::kernel::CompileLedger::new(),
        ));
        let mut kernel = PolydatKernel::from_program(program);

        kernel
            .set_input("token", Value::Str("alice".into()))
            .unwrap();
        assert_eq!(
            Kernel::input_value(&kernel, "token"),
            Some(Value::Str("alice".into()))
        );

        // Reset the externs; the coordinates are not inputs it resets.
        Kernel::reset_inputs(&mut kernel);
        assert_eq!(
            Kernel::input_value(&kernel, "token"),
            Some(Value::Str("anon".into()))
        );
    }

    #[test]
    fn invalidate_all_keeps_inputs_and_reset_restores_defaults() {
        let program = Arc::new(PolydatProgram::with_inputs(
            vec![],
            vec![],
            vec![
                InputDef {
                    name: "cycle".into(),
                    default: Value::U64(0),
                    port_type: crate::ast::PortType::U64,
                    kind: InputKind::Coordinate,
                    type_origin: crate::kernel::TypeOrigin::Declared,
                    converts_to: None,
                },
                InputDef {
                    name: "token".into(),
                    default: Value::Str("anon".into()),
                    port_type: crate::ast::PortType::Str,
                    kind: InputKind::ExternalWrite,
                    type_origin: crate::kernel::TypeOrigin::Declared,
                    converts_to: None,
                },
            ],
            1,
            HashMap::new(),
            Vec::new(),
            "",
            "(test)",
            crate::kernel::CompileLedger::new(),
        ));
        let mut kernel = PolydatKernel::from_program(program);

        kernel.put_coordinates(&[42]);
        kernel
            .set_input("token", Value::Str("alice".into()))
            .unwrap();

        Kernel::invalidate_all(&mut kernel);
        assert_eq!(Kernel::input_value(&kernel, "cycle"), Some(Value::U64(42)));
        assert_eq!(
            Kernel::input_value(&kernel, "token"),
            Some(Value::Str("alice".into()))
        );
        // A reset puts every extern's default and leaves the
        // coordinates, which `put_coordinates` positions, as they are.
        Kernel::reset_inputs(&mut kernel);
        assert_eq!(Kernel::input_value(&kernel, "cycle"), Some(Value::U64(42)));
        assert_eq!(
            Kernel::input_value(&kernel, "token"),
            Some(Value::Str("anon".into()))
        );
    }

    // ---------------------------------------------------------------
    // WireCost tests: config wire warnings for various DAG shapes
    // ---------------------------------------------------------------

    /// A test node with one Config wire input and one Data wire input.
    /// Simulates a node with an expensive LUT that's configured by
    /// the first input and driven by the second.
    struct ConfigWireTestNode {
        meta: crate::ast::NodeMeta,
    }

    impl ConfigWireTestNode {
        fn new() -> Self {
            use crate::ast::{Port, Slot};
            Self {
                meta: crate::ast::NodeMeta {
                    name: "config_test".into(),
                    outs: vec![Port::u64("output")],
                    ins: vec![
                        Slot::Wire(Port::u64("config_param").config()),
                        Slot::Wire(Port::u64("data_input")),
                    ],
                },
            }
        }
    }

    impl crate::ast::PolydatNode for ConfigWireTestNode {
        fn meta(&self) -> &crate::ast::NodeMeta {
            &self.meta
        }
        fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
            let config = inputs[0].as_u64();
            let data = inputs[1].as_u64();
            outputs[0] = Value::U64(config.wrapping_add(data));
        }
    }

    #[test]
    fn wire_cost_no_warning_when_config_is_init_time() {
        // DAG: constant(42) → config_test.config_param
        //      cycle → hash → config_test.data_input
        // Config wire fed by init-time constant → no warning
        use crate::compile::assembly::{PolydatAssembler, WireRef};
        use crate::dsl::events::CompileEventLog;
        use crate::library::identity::ConstU64;
        use crate::library::identity::Identity;

        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_node("config_val", Box::new(ConstU64::new(42)), vec![]);
        asm.add_node(
            "hashed",
            Box::new(Identity::new(crate::ast::PortType::U64)),
            vec![WireRef::input("cycle")],
        );
        asm.add_node(
            "test_node",
            Box::new(ConfigWireTestNode::new()),
            vec![WireRef::node("config_val"), WireRef::node("hashed")],
        );
        asm.add_output("result", WireRef::node("test_node"));

        let mut log = CompileEventLog::new();
        let k = asm.compile_interpreter_logged(&mut log).unwrap();
        let _program = k.program().clone();

        // Check: no ConfigWireCycleWarning in events
        let warnings: Vec<_> = log
            .events()
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    crate::dsl::events::CompileEvent::ConfigWireCycleWarning { .. }
                )
            })
            .collect();
        assert!(
            warnings.is_empty(),
            "no warning expected when config wire is init-time: {warnings:?}"
        );
    }

    #[test]
    fn wire_cost_warning_when_config_is_cycle_time() {
        // DAG: cycle → hash → config_test.config_param  (BAD: config from cycle)
        //      cycle → config_test.data_input
        // Config wire fed by cycle-time node → should warn
        use crate::compile::assembly::{PolydatAssembler, WireRef};
        use crate::dsl::events::CompileEventLog;
        use crate::library::identity::Identity;

        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_node(
            "hashed",
            Box::new(Identity::new(crate::ast::PortType::U64)),
            vec![WireRef::input("cycle")],
        );
        asm.add_node(
            "test_node",
            Box::new(ConfigWireTestNode::new()),
            vec![
                WireRef::node("hashed"), // config_param ← cycle-time!
                WireRef::input("cycle"), // data_input ← cycle
            ],
        );
        asm.add_output("result", WireRef::node("test_node"));

        let mut log = CompileEventLog::new();
        let _k = asm.compile_interpreter_logged(&mut log).unwrap();

        let warnings: Vec<_> = log
            .events()
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    crate::dsl::events::CompileEvent::ConfigWireCycleWarning { .. }
                )
            })
            .collect();
        assert_eq!(
            warnings.len(),
            1,
            "expected exactly one config wire warning: {warnings:?}"
        );
    }

    /// The same graph under `strict`, on every engine a build can name.
    ///
    /// A config wire fed by a cycle-time source warns by default and is
    /// refused under strict, and both of the assembler's strict checks
    /// run through one function that every engine's build calls
    /// (`PolydatAssembler::audit` → `PolydatProgram::audit`). The adapter half is
    /// pinned across engines in `entry_points`; this pins the config
    /// half, which needs a node with a config-typed wire port and so
    /// lives beside the one that has it.
    #[test]
    fn strict_refuses_a_cycle_fed_config_wire_on_every_engine() {
        use crate::compile::assembly::{PolydatAssembler, WireRef};
        use crate::compile::select::{Engine, Provenance};
        use crate::library::identity::Identity;

        let build = || {
            let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
            asm.add_node(
                "hashed",
                Box::new(Identity::new(crate::ast::PortType::U64)),
                vec![WireRef::input("cycle")],
            );
            asm.add_node(
                "test_node",
                Box::new(ConfigWireTestNode::new()),
                vec![WireRef::node("hashed"), WireRef::input("cycle")],
            );
            asm.add_output("result", WireRef::node("test_node"));
            asm.set_strict(true);
            asm
        };

        let mut engines = vec![
            Engine::Interpreter(crate::JitMode::Auto),
            Engine::Closures(Provenance::Auto),
        ];
        if cfg!(feature = "jit") {
            engines.push(Engine::Native(Provenance::Auto));
            engines.push(Engine::PureNative(Provenance::Auto));
        }
        for engine in engines {
            let outcome = build().compile(engine);
            let err = match outcome {
                Err(e) => e.to_string(),
                Ok(_) => panic!("{engine}: strict must refuse a cycle-fed config wire"),
            };
            assert!(
                err.contains("config"),
                "{engine}: the refusal should name the config wire: {err}"
            );
        }
        // Without strict the same graph builds, warning rather than
        // refusing: strict is what turns the advice into an error. On
        // the interpreter, because this node is a test fixture with no
        // compiled form and the compiled tiers refuse it for that
        // unrelated reason — which is also why the refusals above are
        // checked for the word `config` rather than merely being
        // errors.
        let mut asm = build();
        asm.set_strict(false);
        assert!(
            asm.compile(Engine::Interpreter(crate::JitMode::Auto))
                .is_ok()
        );
    }

    #[test]
    fn wire_cost_warning_when_config_is_coordinate_direct() {
        // DAG: cycle → config_test.config_param  (BAD: coordinate direct to config)
        //      cycle → config_test.data_input
        use crate::compile::assembly::{PolydatAssembler, WireRef};
        use crate::dsl::events::CompileEventLog;

        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_node(
            "test_node",
            Box::new(ConfigWireTestNode::new()),
            vec![
                WireRef::input("cycle"), // config_param ← coordinate!
                WireRef::input("cycle"), // data_input ← cycle
            ],
        );
        asm.add_output("result", WireRef::node("test_node"));

        let mut log = CompileEventLog::new();
        let _k = asm.compile_interpreter_logged(&mut log).unwrap();

        let warnings: Vec<_> = log
            .events()
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    crate::dsl::events::CompileEvent::ConfigWireCycleWarning { .. }
                )
            })
            .collect();
        assert_eq!(warnings.len(), 1, "config wire from coordinate should warn");
    }

    #[test]
    fn wire_cost_no_warning_data_wire_from_cycle() {
        // DAG: constant(10) → config_test.config_param (init-time, ok)
        //      cycle → config_test.data_input           (cycle-time, ok for Data wire)
        // Only the data wire is cycle-time → no warning
        use crate::compile::assembly::{PolydatAssembler, WireRef};
        use crate::dsl::events::CompileEventLog;
        use crate::library::identity::ConstU64;

        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_node("config_val", Box::new(ConstU64::new(10)), vec![]);
        asm.add_node(
            "test_node",
            Box::new(ConfigWireTestNode::new()),
            vec![
                WireRef::node("config_val"), // config_param ← constant
                WireRef::input("cycle"),     // data_input ← cycle (Data wire, ok)
            ],
        );
        asm.add_output("result", WireRef::node("test_node"));

        let mut log = CompileEventLog::new();
        let _k = asm.compile_interpreter_logged(&mut log).unwrap();

        let warnings: Vec<_> = log
            .events()
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    crate::dsl::events::CompileEvent::ConfigWireCycleWarning { .. }
                )
            })
            .collect();
        assert!(warnings.is_empty(), "data wire from cycle should not warn");
    }

    #[test]
    fn wire_cost_diamond_config_from_init() {
        // Diamond DAG using two ConfigWireTestNodes:
        //   constant(5) → inner.config_param ─┐
        //   constant(3) → inner.data_input    ─┤→ inner.output → outer.config_param
        //   cycle → hash → outer.data_input
        // inner is fully init-time → its output feeds outer's config wire → no warning
        use crate::compile::assembly::{PolydatAssembler, WireRef};
        use crate::dsl::events::CompileEventLog;
        use crate::library::identity::ConstU64;
        use crate::library::identity::Identity;

        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_node("a", Box::new(ConstU64::new(5)), vec![]);
        asm.add_node("b", Box::new(ConstU64::new(3)), vec![]);
        asm.add_node(
            "inner",
            Box::new(ConfigWireTestNode::new()),
            vec![WireRef::node("a"), WireRef::node("b")],
        );
        asm.add_node(
            "hashed",
            Box::new(Identity::new(crate::ast::PortType::U64)),
            vec![WireRef::input("cycle")],
        );
        asm.add_node(
            "outer",
            Box::new(ConfigWireTestNode::new()),
            vec![
                WireRef::node("inner"),  // config_param ← init-time (5+3)
                WireRef::node("hashed"), // data_input ← cycle-time
            ],
        );
        asm.add_output("result", WireRef::node("outer"));

        let mut log = CompileEventLog::new();
        let _k = asm.compile_interpreter_logged(&mut log).unwrap();

        // inner's config wire from constant is fine. outer's config wire
        // from init-time inner output is also fine.
        let warnings: Vec<_> = log
            .events()
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    crate::dsl::events::CompileEvent::ConfigWireCycleWarning { .. }
                )
            })
            .collect();
        assert!(
            warnings.is_empty(),
            "init-time derived config should not warn: {warnings:?}"
        );
    }

    #[test]
    fn wire_cost_diamond_config_from_mixed() {
        // Mixed init/cycle feeding config:
        //   constant(5) → mixer.config_param ─┐
        //   cycle → mixer.data_input          ─┤→ mixer.output → outer.config_param
        //   cycle → outer.data_input
        // mixer depends on cycle → its output is cycle-time → outer's config wire warns
        use crate::compile::assembly::{PolydatAssembler, WireRef};
        use crate::dsl::events::CompileEventLog;
        use crate::library::identity::ConstU64;

        let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
        asm.add_node("five", Box::new(ConstU64::new(5)), vec![]);
        asm.add_node(
            "mixer",
            Box::new(ConfigWireTestNode::new()),
            vec![
                WireRef::node("five"),   // config_param ← init
                WireRef::input("cycle"), // data_input ← cycle
            ],
        );
        asm.add_node(
            "outer",
            Box::new(ConfigWireTestNode::new()),
            vec![
                WireRef::node("mixer"),  // config_param ← cycle-tainted!
                WireRef::input("cycle"), // data_input
            ],
        );
        asm.add_output("result", WireRef::node("outer"));

        let mut log = CompileEventLog::new();
        let _k = asm.compile_interpreter_logged(&mut log).unwrap();

        let warnings: Vec<_> = log
            .events()
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    crate::dsl::events::CompileEvent::ConfigWireCycleWarning { .. }
                )
            })
            .collect();
        // outer's config from cycle-tainted mixer should warn.
        // mixer's config from constant should NOT warn.
        assert_eq!(
            warnings.len(),
            1,
            "exactly one warning for outer's config: {warnings:?}"
        );
    }
}

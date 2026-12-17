// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Trait implementations on the interpreter kernel: the
//! engine-independent [`Kernel`](crate::kernel::Kernel) surface every
//! engine shares, and the two interpreter-only traits ([`Metadata`],
//! [`Construction`]).

use crate::ast::{PortType, Value};
use crate::kernel::{Construction, Metadata, PolydatKernel};

impl Metadata for PolydatKernel {
    #[inline]
    fn find_input(&self, name: &str) -> Option<usize> {
        self.program().find_input(name)
    }

    #[inline]
    fn input_port_type_by_idx(&self, idx: usize) -> Option<PortType> {
        self.program().input_port_type_by_idx(idx)
    }

    #[inline]
    fn output_port_type(&self, name: &str) -> Option<PortType> {
        self.program().output_port_type(name)
    }
}

impl Construction for PolydatKernel {
    type Error = crate::kernel::subcontext::ContractViolation;

    fn root(matter: crate::kernel::subcontext::PolydatMatter<'_>) -> Result<Self, Self::Error> {
        use crate::kernel::subcontext::PolydatMatterInner;
        // The compile's events go to the log the matter was given.
        let log = matter.log;
        match matter.inner {
            PolydatMatterInner::Source(s) => {
                // A root is one source built once, labelled with the
                // matter's label when its options name no context.
                let mut options = s.options;
                if options.context.is_none() {
                    options.context = Some(s.label.clone());
                }
                crate::dsl::compile::compile_interpreter_with_log(&s.body, &options, log)
                    .and_then(|mut k| crate::dsl::late::initialized(&mut k).map(|()| k))
                    .map_err(crate::kernel::subcontext::ContractViolation::compile)
            }
            PolydatMatterInner::Statements(s) => {
                // Pre-parsed AST — go through the compile-from-AST
                // path. The `PolydatFile` AST root takes the statements
                // verbatim, under the same options as the source path.
                let file = crate::dsl::ast::PolydatFile {
                    statements: s.statements,
                };
                let mut options = s.options;
                if options.context.is_none() {
                    options.context = Some(s.label.clone());
                }
                crate::dsl::compile::compile_interpreter_ast_with_log(&file, "", &options, log)
                    .and_then(|mut k| crate::dsl::late::initialized(&mut k).map(|()| k))
                    .map_err(crate::kernel::subcontext::ContractViolation::compile)
            }
            PolydatMatterInner::Program(p) => {
                let engine = p.program.engine();
                let program = p.program.as_interpreter().ok_or_else(|| {
                    crate::kernel::subcontext::ContractViolation::source(format!(
                        "a root interpreter kernel needs an interpreter program; this one is \
                         on the {engine} engine, whose `create_kernel` makes its root"
                    ))
                })?;
                let mut k = PolydatKernel::from_program(program);
                // Each binding is a typed write, refused as
                // `kernel::bind_under` refuses it.
                for (var, value) in p.iter_bindings {
                    if let Some(idx) = k.program().find_input(var) {
                        k.set_input_at(idx, value.clone()).map_err(|e| {
                            crate::kernel::subcontext::ContractViolation::Bind(std::sync::Arc::new(
                                crate::KernelError::Write(e),
                            ))
                        })?;
                    }
                }
                Ok(k)
            }
        }
    }

    fn subscope(
        &self,
        matter: crate::kernel::subcontext::PolydatMatter<'_>,
    ) -> Result<Box<dyn crate::kernel::Kernel>, Self::Error> {
        matter.build_under(self)
    }
}

// ── The interpreter kernel on the engine-independent surface ────────

impl crate::kernel::Kernel for PolydatKernel {
    fn engine(&self) -> crate::compile::select::Engine {
        crate::compile::select::Engine::Interpreter(self.program().cone_mode())
    }
    fn put_coordinates(&mut self, coords: &[u64]) {
        PolydatKernel::put_coordinates(self, coords);
    }
    fn coord_slots(&self) -> usize {
        self.program().coord_slots()
    }
    fn set_input(&mut self, name: &str, value: Value) -> Result<(), crate::kernel::WriteError> {
        if self.streams_view().is_some() && crate::kernel::stream::owns(self, name) {
            return Err(crate::kernel::stream::owned_slot(name));
        }
        PolydatKernel::write_input(self, name, value)
    }
    fn set_cursor(
        &mut self,
        name: &str,
        partition: &crate::iteration::cursor_partition::Partition,
    ) -> Result<(), crate::kernel::WriteError> {
        PolydatKernel::narrow_cursor(self, name, partition)
    }
    /// Every output is pulled, so what a side channel observes is what
    /// it observes on a compiled kernel's run.
    fn eval(&mut self) {
        PolydatKernel::eval_read(self);
    }
    fn pull(&mut self, name: &str) -> Value {
        PolydatKernel::pull_ref(self, name).clone()
    }
    fn input_names(&self) -> Vec<String> {
        self.program().input_names()
    }
    fn output_names(&self) -> Vec<String> {
        self.program()
            .listed_output_names()
            .into_iter()
            .map(str::to_string)
            .collect()
    }
    fn output_type(&self, name: &str) -> Option<PortType> {
        Metadata::output_port_type(self, name)
    }
    fn dataset_sources(&self, name: &str) -> Option<crate::kernel::DatasetSources> {
        self.program().dataset_sources(name)
    }
    fn externs(&self) -> Vec<(String, PortType)> {
        let program = self.program();
        program
            .input_names()
            .into_iter()
            .enumerate()
            .filter(|(i, _)| program.input_kind(*i) != Some(crate::kernel::InputKind::Coordinate))
            // The type the input reports: for a converted input, what
            // its readers read, not its `Dyn` slot.
            .filter_map(|(_, name)| program.input_port_type(&name).map(|t| (name, t)))
            .collect()
    }
    fn cursor_schemas(&self) -> &[crate::iteration::source::SourceSchema] {
        self.program().cursor_schemas()
    }
    fn input_value(&self, name: &str) -> Option<Value> {
        let idx = self.program().find_input(name)?;
        Some(self.state_ref().get_input(idx))
    }
    fn const_inits(&self) -> &[crate::kernel::ConstInit] {
        self.program().const_inits()
    }
    fn traversals(&self) -> &[crate::dsl::traversal::Traversal] {
        self.program().traversals()
    }
    fn plan(&self) -> crate::EnginePlan {
        self.program().engine_plan()
    }
    fn regions(&self) -> crate::EngineRegions {
        self.program().engine_regions()
    }
    fn traverse(
        &mut self,
        index: usize,
    ) -> Result<crate::kernel::TraversalStream, crate::kernel::TraverseError> {
        PolydatKernel::open_traversal_at(self, index)
    }
    fn invalidate_all(&mut self) {
        self.state().invalidate_all();
    }
    fn shared_cells(&self) -> Vec<crate::kernel::SharedCellEntry> {
        // The cells of the `shared` bindings alone, as on every engine:
        // not a cell a binder bound a plain extern to, nor one carried
        // forward for a descendant.
        let program = self.program();
        program
            .shared_outputs()
            .into_iter()
            .filter_map(|name| {
                let idx = program.find_input(name)?;
                let cell = self.state_ref().shared_cell(idx)?;
                Some(crate::kernel::SharedCellEntry {
                    name: name.to_string(),
                    cell,
                })
            })
            .collect()
    }
    fn output_cell(&self, name: &str) -> Option<crate::kernel::SharedCell> {
        // Seeded for every output at construction, so this is a read.
        self.state_ref().core.output_cell(self.program(), name)
    }
    fn output_modifier(&self, name: &str) -> Option<crate::dsl::ast::BindingModifier> {
        let program = self.program();
        program
            .resolve_output(name)
            .map(|_| program.output_modifier(name))
    }
    fn cells_in_scope(&self) -> Vec<crate::kernel::SharedCellEntry> {
        // The interpreter's own enumeration already walks its slots and
        // its transit list together.
        self.shared_cells_in_scope()
    }
    fn set_transit_cells(&mut self, cells: Vec<crate::kernel::SharedCellEntry>) {
        self.replace_transit_cells(cells);
    }
    fn scope_coordinates(&self) -> &[crate::kernel::ScopeCoord] {
        PolydatKernel::scope_path(self)
    }
    fn extend_scope_coordinates(&mut self, outer: &[crate::kernel::ScopeCoord]) {
        PolydatKernel::extend_scope_path(self, outer);
    }
    fn input_port_type(&self, name: &str) -> Option<crate::ast::PortType> {
        self.program().input_port_type(name)
    }
    fn bind_input_cell(
        &mut self,
        name: &str,
        cell: crate::kernel::SharedCell,
    ) -> Result<bool, crate::kernel::SharedCellError> {
        // The state's own attach does not require the slot to be
        // `shared`: the filter is on the host-facing
        // `attach_shared_cell` below, and the binder binds through
        // here. The slot's type decides whether it reads the cell's.
        // A coordinate is never bound: it is positioned with
        // `put_coordinates`, as on the compiled engines, which have no extern
        // slot for it.
        let Some(idx) = self
            .program()
            .find_input(name)
            .filter(|&idx| idx >= self.program().coord_count())
        else {
            return Ok(false);
        };
        if let Some(declared) = self.program().input_slot_type_by_idx(idx) {
            crate::kernel::WriteError::check_cell(name, declared, cell.port_type())?;
        }
        self.state().attach_shared_cell(idx, cell);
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
        let program = self.program().clone();
        let shared = program.shared_outputs();
        let idx = program.find_input(name).filter(|_| shared.contains(&name));
        let Some(idx) = idx else {
            return Err(if program.find_input(name).is_some() {
                crate::kernel::SharedCellError::NotACell {
                    name: name.to_string(),
                }
            } else {
                crate::kernel::SharedCellError::NotShared {
                    name: name.to_string(),
                    known: shared.iter().map(|s| s.to_string()).collect(),
                }
            });
        };
        // A `shared` binding joins a register of its own type alone.
        let declared = program
            .input_slot_type_by_idx(idx)
            .expect("find_input answered this index");
        if declared != cell.port_type() {
            return Err(crate::kernel::SharedCellError::CellType {
                name: name.to_string(),
                declared,
                cell: cell.port_type(),
            });
        }
        // A broadcast cell is no register a binding can write.
        if cell.role() == crate::kernel::CellRole::Broadcast {
            return Err(crate::kernel::SharedCellError::Broadcast {
                name: name.to_string(),
            });
        }
        self.state().attach_shared_cell(idx, cell);
        Ok(())
    }
    fn into_program(self: Box<Self>) -> std::sync::Arc<dyn crate::kernel::KernelProgram> {
        self.program().clone()
    }
    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
        self.program().ledger()
    }
    fn resources(&self) -> &crate::resource::ResourceScope {
        self.program().resources()
    }
    fn canonical_hash(&self) -> [u8; 32] {
        self.program().canonical_hash()
    }
    fn coord_count(&self) -> usize {
        self.program().coord_count()
    }
    /// A put of each extern's default, whatever the extern holds, as on
    /// every engine; a const's slot is fixed until `init` and is left as
    /// it is, and so is a slot bound to a cell.
    fn reset_inputs(&mut self) {
        let program = self.program().clone();
        for idx in program.coord_count()..self.state_ref().core.inputs.len() {
            if program.input_kind(idx) != Some(crate::kernel::InputKind::Const) {
                self.state().put_default(idx);
            }
        }
        crate::kernel::stream::after_reset(self);
    }
    fn fork(&self) -> Box<dyn crate::kernel::Kernel> {
        Box::new(self.fork_kernel())
    }
    fn publish_broadcasts(&mut self) {
        self.advance_broadcasts();
    }
    fn commit_write_throughs(&mut self) -> Result<(), crate::kernel::WriteThroughError> {
        PolydatKernel::commit_own_write_throughs(self)?;
        // Then the appends to `shared` streams this kernel made as a
        // writer (carried_folds.md §3.11.3).
        crate::kernel::stream::commit(self).map_err(crate::kernel::WriteThroughError::stream)
    }
    fn program_id(&self) -> crate::kernel::ProgramId {
        crate::kernel::ProgramId(std::sync::Arc::as_ptr(self.program()) as *const () as usize)
    }
    fn input_type_origin(&self, name: &str) -> Option<crate::kernel::TypeOrigin> {
        self.program().input_type_origin(name)
    }
    fn as_interpreter(&self) -> Option<&PolydatKernel> {
        Some(self)
    }
    fn as_interpreter_mut(&mut self) -> Option<&mut PolydatKernel> {
        Some(self)
    }
}

impl crate::kernel::KernelInternals for PolydatKernel {
    fn input_index(&self, _: crate::kernel::Seal, name: &str) -> Option<usize> {
        self.program().find_input(name)
    }
    fn output_index(&self, _: crate::kernel::Seal, name: &str) -> Option<usize> {
        self.program().output_index(name)
    }
    fn set_input_at(
        &mut self,
        _: crate::kernel::Seal,
        index: usize,
        value: Value,
    ) -> Result<(), crate::kernel::WriteError> {
        PolydatKernel::set_input_at(self, index, value)
    }
    fn init_input_at(
        &mut self,
        _: crate::kernel::Seal,
        index: usize,
        value: Value,
    ) -> Result<(), crate::kernel::WriteError> {
        PolydatKernel::init_input_at(self, index, value)
    }
    fn pull_at(&mut self, _: crate::kernel::Seal, index: usize) -> Value {
        PolydatKernel::pull_ref_at(self, index).clone()
    }
    fn input_value_at(&self, _: crate::kernel::Seal, index: usize) -> Option<Value> {
        (index < self.state_ref().core.inputs.len())
            .then(|| self.state_ref().read_input_value(index))
    }
    fn input_default_at(&self, _: crate::kernel::Seal, index: usize) -> Option<Value> {
        self.program().input_default_by_idx(index).cloned()
    }
    fn input_is_cell_bound_at(&self, _: crate::kernel::Seal, index: usize) -> bool {
        self.state_ref().shared_cell(index).is_some()
    }
    fn input_cell_at(
        &self,
        _: crate::kernel::Seal,
        index: usize,
    ) -> Option<crate::kernel::SharedCell> {
        self.state_ref().shared_cell(index)
    }
    fn plan_put(
        &self,
        _: crate::kernel::Seal,
        coordinates: &[crate::kernel::CoordinateRef],
    ) -> crate::kernel::PutPlan {
        self.state_ref().plan_put(coordinates)
    }
    fn put_planned(
        &mut self,
        _: crate::kernel::Seal,
        plan: &crate::kernel::PutPlan,
        values: &[u64],
    ) {
        self.state().put_planned(plan, values);
    }
    fn put_resolved(
        &mut self,
        _: crate::kernel::Seal,
        coordinate: crate::kernel::CoordinateRef,
        value: u64,
    ) {
        PolydatKernel::put(self, coordinate, value);
    }
    fn put_register_resolved(
        &mut self,
        _: crate::kernel::Seal,
        coordinate: crate::kernel::RegisterCoordinateRef,
        word: crate::ast::Bits128,
    ) {
        PolydatKernel::put_register(self, coordinate, word);
    }
    fn plan_put_registers(
        &self,
        _: crate::kernel::Seal,
        registers: &[crate::kernel::RegisterCoordinateRef],
    ) -> crate::kernel::RegisterPutPlan {
        self.state_ref().plan_put_registers(registers)
    }
    fn put_registers_planned(
        &mut self,
        _: crate::kernel::Seal,
        plan: &crate::kernel::RegisterPutPlan,
        words: &[crate::ast::Bits128],
    ) {
        self.state().put_registers_planned(plan, words);
    }
    fn plan_read(
        &self,
        _: crate::kernel::Seal,
        outputs: &[crate::kernel::OutputRef],
    ) -> crate::kernel::ReadPlan {
        crate::kernel::PolydatState::plan_read(self.program(), outputs)
    }
    fn read_planned(
        &mut self,
        _: crate::kernel::Seal,
        plan: &crate::kernel::ReadPlan,
        into: &mut Vec<Value>,
    ) {
        PolydatKernel::read_planned(self, plan, into);
    }
    fn set_inherited_outputs(&mut self, _: crate::kernel::Seal, names: Vec<String>) {
        PolydatKernel::mark_inherited_outputs(self, names);
    }
    fn set_write_throughs(&mut self, _: crate::kernel::Seal, pairs: Vec<(String, String)>) {
        PolydatKernel::set_write_throughs(
            self,
            pairs
                .into_iter()
                .map(
                    |(export_name, source_output)| crate::kernel::KernelWriteThrough {
                        export_name,
                        source_output,
                    },
                )
                .collect(),
        );
    }
    fn set_traversals(
        &mut self,
        _: crate::kernel::Seal,
        traversals: Vec<crate::dsl::traversal::Traversal>,
        producers: Vec<crate::dsl::traversal::Producer>,
    ) {
        PolydatKernel::set_traversals(self, traversals, producers);
    }
    fn late_state(&self, _: crate::kernel::Seal) -> Option<&crate::kernel::late::LateState> {
        self.program().late_state()
    }
    fn streams_ref(&self, _: crate::kernel::Seal) -> Option<&crate::kernel::stream::StreamsState> {
        self.streams_view()
    }
    fn take_streams(
        &mut self,
        _: crate::kernel::Seal,
    ) -> Option<Box<crate::kernel::stream::StreamsState>> {
        self.streams_slot().take()
    }
    fn put_streams(
        &mut self,
        _: crate::kernel::Seal,
        state: Box<crate::kernel::stream::StreamsState>,
    ) {
        *self.streams_slot() = Some(state);
    }
    fn set_stream_defs(
        &mut self,
        _: crate::kernel::Seal,
        defs: std::sync::Arc<crate::kernel::stream::StreamDefs>,
    ) {
        PolydatKernel::set_stream_defs(self, defs);
    }
    fn set_late_state(&mut self, _: crate::kernel::Seal, late: crate::kernel::late::LateState) {
        PolydatKernel::set_late_state(self, late);
    }
    fn bind_late(
        &mut self,
        _: crate::kernel::Seal,
        slots: &[(usize, u64)],
        node: &std::sync::Arc<dyn crate::ast::PolydatNode>,
    ) {
        PolydatKernel::bind_late(self, slots, node);
    }
    /// Only for an output fixed for the kernel's life: a computed output's
    /// buffer holds its last pulled value, which is not the scope's.
    fn folded_value(&self, _: crate::kernel::Seal, name: &str) -> Option<Value> {
        if !self.program().is_fixed_output(name) {
            return None;
        }
        self.constant_value(name).cloned()
    }
    fn set_cursor_range(
        &mut self,
        _: crate::kernel::Seal,
        index: usize,
        range: std::ops::Range<u64>,
    ) {
        let mut schemas = self.program().cursor_schemas().to_vec();
        if let Some(schema) = schemas.get_mut(index) {
            schema.range = Some(range);
            self.set_cursor_schemas(schemas);
        }
    }
}

impl crate::kernel::KernelProgram for crate::kernel::PolydatProgram {
    fn engine(&self) -> crate::compile::select::Engine {
        crate::compile::select::Engine::Interpreter(self.cone_mode())
    }
    fn as_interpreter(self: std::sync::Arc<Self>) -> Option<std::sync::Arc<Self>> {
        Some(self)
    }
    fn create_uninitialized(self: std::sync::Arc<Self>) -> Box<dyn crate::kernel::Kernel> {
        Box::new(PolydatKernel::from_program(self))
    }
    fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
        crate::kernel::PolydatProgram::ledger(self)
    }
    fn resources(&self) -> &crate::resource::ResourceScope {
        crate::kernel::PolydatProgram::resources(self)
    }
    fn canonical_hash(&self) -> [u8; 32] {
        crate::kernel::PolydatProgram::canonical_hash(self)
    }
    fn program_id(&self) -> crate::kernel::ProgramId {
        crate::kernel::ProgramId(self as *const Self as *const () as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::CompileOptions;
    use crate::dsl::compile::compile_interpreter;
    use crate::kernel::Kernel as _;

    /// A coordinate's wire reads what the coordinates were set to.
    #[test]
    fn input_value_coordinate_get() {
        let mut k = compile_interpreter(
            "input cycle: u64\nconst x := 7\n",
            &CompileOptions::default(),
        )
        .unwrap();
        k.put_coordinates(&[42]);
        assert_eq!(k.input_value("cycle"), Some(Value::U64(42)));
    }

    /// Named wire access resolves through metadata.
    #[test]
    fn input_value_named_set_get() {
        let mut k = compile_interpreter(
            "input cycle: u64\nextern n: u64\n",
            &CompileOptions::default(),
        )
        .unwrap();
        k.set_input("n", Value::U64(5)).expect("typed write");
        match k.input_value("n") {
            Some(Value::U64(5)) => {}
            other => panic!("expected U64(5), got {other:?}"),
        }
    }

    /// String key works alongside &str.
    #[test]
    fn input_value_string_key() {
        let mut k = compile_interpreter(
            "input cycle: u64\nextern n: u64\n",
            &CompileOptions::default(),
        )
        .unwrap();
        let name = String::from("n");
        k.set_input(&name, Value::U64(99)).expect("typed write");
        assert_eq!(k.input_value(&name), Some(Value::U64(99)));
    }

    /// Unknown name returns Err(UnknownWire) / None — no panic.
    #[test]
    fn input_value_unknown_name_safe() {
        let mut k = compile_interpreter("input cycle: u64\n", &CompileOptions::default()).unwrap();
        let err = k.set_input("nonexistent", Value::U64(1)).unwrap_err();
        assert!(matches!(
            err,
            crate::kernel::api::WriteError::UnknownWire { .. }
        ));
        assert!(k.input_value("nonexistent").is_none());
    }

    /// S4 type-check: writing the wrong Value variant to a typed
    /// slot returns Err(TypeMismatch).
    #[test]
    fn input_value_type_mismatch_rejected() {
        let mut k = compile_interpreter(
            "input cycle: u64\nextern n: u64\n",
            &CompileOptions::default(),
        )
        .unwrap();
        let err = k
            .set_input(
                "n",
                Value::VecF32(crate::ast::SliceArc::from_vec(vec![1.0_f32, 2.0])),
            )
            .unwrap_err();
        match err {
            crate::kernel::api::WriteError::TypeMismatch {
                slot,
                expected,
                got,
            } => {
                assert_eq!(slot, "n");
                assert_eq!(expected, PortType::U64);
                assert_eq!(got, PortType::VecF32);
            }
            other => panic!("expected TypeMismatch, got {other:?}"),
        }
    }

    /// The `WriteError::TypeMismatch` Display impl includes a
    /// vec → scalar hint naming the reduction the program needs
    /// when the rejected `got` is a Vec type and the `expected` is
    /// not a collection-compatible type.
    #[test]
    fn vec_to_scalar_diagnostic_mentions_explicit_helpers() {
        let err = crate::kernel::api::WriteError::TypeMismatch {
            slot: "score".into(),
            expected: PortType::F64,
            got: PortType::VecF32,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("reduction node"),
            "missing reduction hint: {msg}"
        );
        assert!(msg.contains("vec_dot"), "missing vec_dot hint: {msg}");
    }

    /// A write is never converted: a `u64` into an `f64` extern is
    /// refused, and the host converts it first with `convert::to_port`.
    #[test]
    fn typed_write_converts_through_to_port() {
        let mut k = compile_interpreter(
            "input cycle: u64\nextern x: f64\n",
            &CompileOptions::default(),
        )
        .unwrap();
        assert!(matches!(
            k.set_input("x", Value::U64(42)),
            Err(crate::kernel::api::WriteError::TypeMismatch { .. })
        ));
        let converted =
            crate::convert::to_port(Value::U64(42), PortType::F64).expect("u64 converts to f64");
        k.set_input("x", converted).expect("converted value");
        match k.input_value("x") {
            Some(Value::F64(42.0)) => {}
            other => panic!("expected converted F64(42.0), got {other:?}"),
        }
    }

    /// S4 None pass-through: Value::None is the absent sentinel
    /// and always permitted at the boundary regardless of slot
    /// type (per none_semantics.md).
    #[test]
    fn input_value_none_passes_through_any_slot() {
        let mut k = compile_interpreter(
            "input cycle: u64\nextern n: u64\n",
            &CompileOptions::default(),
        )
        .unwrap();
        k.set_input("n", Value::None)
            .expect("None always permitted");
    }

    /// Metadata trait surfaces names + types.
    #[test]
    fn metadata_listings() {
        let k = compile_interpreter(
            "input (cycle: u64, thread: u64)\nextern n: u64\nconst x := 7\n",
            &CompileOptions::default(),
        )
        .unwrap();
        let inputs: Vec<String> = k.input_names();
        assert!(inputs.iter().any(|s| s == "cycle"));
        assert!(inputs.iter().any(|s| s == "n"));
        assert_eq!(k.coord_count(), 2); // cycle + thread
        assert!(k.find_input("n").is_some());
        assert_eq!(k.input_port_type("n"), Some(PortType::U64));
    }

    /// Construction trait — both paths take the same polydat
    /// matter type. Verify symmetry: root from source, then
    /// subscope from source against the root.
    #[test]
    fn construction_symmetric_paths() {
        let root_opts = crate::dsl::CompileOptions::default().context("root");
        let root_matter = crate::kernel::subcontext::PolydatMatter::builder()
            .label("root")
            .source("input cycle: u64\nshared flag := 0\n")
            .options(root_opts)
            .build()
            .expect("matter build");
        let root =
            <PolydatKernel as Construction>::root(root_matter).expect("root from source matter");

        let sub_opts = crate::dsl::CompileOptions::default().context("sub");
        let sub_matter = crate::kernel::subcontext::PolydatMatter::builder()
            .label("sub")
            .source("input cycle: u64\n")
            .options(sub_opts)
            .build()
            .expect("matter build");
        let _sub = root
            .subscope(sub_matter)
            .expect("subscope from source matter");
    }

    /// Root construction also accepts pre-compiled program
    /// matter (re-instance with fresh state). Verifies via
    /// the input slot — `n` is an extern input.
    #[test]
    fn construction_root_from_program() {
        let template = compile_interpreter(
            "input cycle: u64\nextern n: u64\n",
            &CompileOptions::default(),
        )
        .unwrap();
        let program = template.program().clone();
        let matter = crate::kernel::subcontext::PolydatMatter::builder()
            .program(program)
            .build()
            .expect("matter build");
        let mut root =
            <PolydatKernel as Construction>::root(matter).expect("root from program matter");
        root.set_input("n", Value::U64(13)).expect("set_input");
        assert_eq!(root.input_value("n"), Some(Value::U64(13)));
    }

    /// Builder rejects ambiguous matter (multiple input forms).
    #[test]
    fn builder_rejects_multiple_forms() {
        let template =
            compile_interpreter("input cycle: u64\n", &CompileOptions::default()).unwrap();
        match crate::kernel::subcontext::PolydatMatter::builder()
            .source("input cycle: u64\n")
            .program(template.program().clone())
            .build()
        {
            Err(msg) => assert!(
                msg.to_string().contains("multiple"),
                "expected multiple-forms error, got: {msg}"
            ),
            Ok(_) => panic!("multiple forms must error"),
        }
    }

    /// Builder rejects empty matter.
    #[test]
    fn builder_rejects_empty() {
        match crate::kernel::subcontext::PolydatMatter::builder().build() {
            Err(msg) => assert!(
                msg.to_string().contains("no input form"),
                "expected no-form error, got: {msg}"
            ),
            Ok(_) => panic!("empty matter must error"),
        }
    }
}

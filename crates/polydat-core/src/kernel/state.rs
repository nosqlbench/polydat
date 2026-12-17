// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! PolydatKernel: a compiled Polydat Kernel pairing an `Arc<PolydatProgram>` with a PolydatState.

use std::collections::HashMap;
use std::sync::Arc;

use super::engines::{PolydatState, SharedCellEntry};
use super::program::PolydatProgram;
use super::{InputDef, WireSource};
use crate::ast::{PolydatNode, Value};
use crate::derive_support::DeclaredValue;

/// Auto-create `SharedCell`s for `shared`-modifier outputs that
/// have a backing input slot on this kernel. Call once at
/// construction so subsequent `materialize_wiring_from_outer` from inner
/// kernels can pick the cells up via `outer.shared_cell(idx)`
/// without mutating outer.
///
/// A `shared` output without a backing input slot is skipped,
/// since without a slot there's nothing to share. The DSL compiles
/// every `shared` binding to an input slot, its register
/// (scope_model.md §6).
fn seed_shared_cells(state: &mut PolydatState, program: &PolydatProgram) {
    for name in program.shared_outputs() {
        let Some(idx) = program.find_input(name) else {
            continue;
        };
        if state.shared_cell(idx).is_some() {
            continue;
        } // already seeded
        // The cell has the type of the binding's slot, for life
        // (scope_model.md §6.1), and starts at the slot's value, which
        // is the binding's default: a value of that type, as the build
        // held it (`AssemblyError::InputDefault`).
        let ty = program
            .input_slot_type_by_idx(idx)
            .expect("find_input answered this index");
        let init_value = state.get_input(idx);
        // `make_shared_cell` allocates the next bit position
        // from this scope's intent-dirty vector and constructs
        // the cell with the right validity-tracking handles
        // (cross_fiber_invalidation.md §3.1). The cell carries
        // its own intent_dirty Arc + bit so any fiber writing
        // through it publishes dirty intent to this scope's
        // vector — descendant kernels that later attach via
        // `materialize_wiring_from_outer` inherit the same
        // handles automatically.
        let cell = state.core.make_shared_cell(ty, init_value);
        state.attach_shared_cell(idx, cell);
    }
}

/// Whether `kernel` declares a value of its own for its output `name`,
/// which then shadows a same-named cell from any scope further out
/// (scope_model.md §5): the nearest declaration of a name is what a
/// scope's subtree reads.
///
/// A `const`, and any output no input slot of the same name backs (a
/// computed output, whatever its modifier), declares its own value. An
/// output an input slot backs (an `extern`, or a `shared` register)
/// is that slot, which the binder binds to the outer scope's cell of
/// the name, so a `shared` binding joins the register above it and an
/// `extern` reads it; a `const` whose expression yields `None` falls
/// back to its same-named input, which takes the outer value as a copy.
fn declares_own_value(kernel: &dyn crate::kernel::Kernel, name: &str) -> bool {
    kernel.output_modifier(name).is_some_and(|m| m.is_const())
        || kernel.input_index(crate::kernel::SEAL, name).is_none()
}

/// The binder's conversion for a copy into an inferred input
/// (input_variance.md §7, §8): when the outer-scope binding's
/// runtime value type doesn't match the inner kernel's slot type,
/// consult the catalog (`compile::assembly::boundary_adapter`) and
/// apply the adapter. Returns the value to set in the slot: the
/// adapted one, or the value itself when it already has the slot's
/// type or is `None`.
///
/// `Err` is a value the catalog cannot convert into the slot's type,
/// which the caller refuses as a `WriteError::FromParent`: an adapter
/// that fails on this value, such as text that is not a number, with
/// what the adapter said, or a pair of types with no catalog entry,
/// which is also reported through the audit log with what the author
/// can do about it.
///
/// Spec: `expression_engine.md` §5.4 (boundary adapter
/// polyfills); `composition_substrate.md` T2.
pub(crate) fn adapt_boundary_value(
    slot_name: &str,
    slot_type: crate::ast::PortType,
    value: Value,
) -> Result<Value, String> {
    // `Value::None` is the "absent" sentinel — pass through
    // without trying to adapt; downstream None-propagation
    // (none_semantics.md Rule 1) handles it.
    let Some(value_type) = value.port_type() else {
        return Ok(value);
    };
    if value_type == slot_type {
        return Ok(value);
    }
    match crate::compile::assembly::boundary_adapter(value_type, slot_type) {
        // Every boundary adapter is 1→1, and one that fails on this
        // value fails here as an error, not as a panic through the
        // binder.
        Some(adapter) => crate::convert::apply_adapter(adapter.as_ref(), &value),
        None => {
            // Actionable warning surface — `Ext` as the slot
            // type is by far the most common landing point
            // here (it's the fallback when the auto-extern
            // inferrer couldn't resolve the binding's RHS
            // output type from the assembler or the surface
            // AST). The advice differs based on the slot's
            // declared type because the fix differs too:
            //
            // - Slot is `Ext`: the workload likely meant a
            //   primitive type. The inferrer surfaced its
            //   gap; the right fix is a registry update or
            //   an explicit `extern NAME: <type>` declaration
            //   so the slot's type matches the producer's.
            // - Slot is concrete: there's a real type
            //   mismatch the catalog can't bridge. The
            //   author wrote `extern NAME: <wrong_type>` or
            //   the consumer's declared port type doesn't
            //   match the actual cross-scope contract.
            let hint = if slot_type == crate::ast::PortType::Ext {
                "  - The slot's type is `Ext` (extension type), so the value the outer \
                 scope supplies has no adapter into it. Options:\n\
                 \x20   * Add an explicit `extern {slot_name}: <type>` declaration in the \
                 receiving scope so the slot's type is pinned at the source.\n\
                 \x20   * If the binding is set from YAML sugar (e.g. `set: {{ {slot_name}: \"{{ outer }}\" }}`), \
                 the desugared `const {slot_name} := \"{{ outer }}\"` evaluates to a Str — \
                 use the bare form `set: {{ {slot_name}: outer }}` to pass the original \
                 type through, or quote-encode if the consumer expects a string.\n\
                 \x20   * The slot takes its type from the compiled output of the binding \
                 that feeds it, so a node registered without an output `PortType` lands \
                 here — declare one on the node."
            } else {
                "  - The slot's declared type and the cross-scope provider's type don't match. \
                 Options:\n\
                 \x20   * Change the `extern {slot_name}: <type>` declaration to match the \
                 producer's actual type.\n\
                 \x20   * Convert at the consumer: wrap the read with the matching `as_*` / \
                 `*_from_*` adapter for the slot type."
            };
            let hint = hint.replace("{slot_name}", slot_name);
            let reason = format!(
                "no catalog entry for {value_type:?} → {slot_type:?} at slot '{slot_name}'"
            );
            crate::library::support::audit::warn(&format!(
                "boundary adapter: {reason}; the copy from the enclosing scope is refused\n\
                 {hint}"
            ));
            Err(reason)
        }
    }
}

/// A compiled Polydat Kernel: an `Arc<PolydatProgram>` plus one `PolydatState`.
///
/// ## Invariants
///
/// - **Scope coordinates are always populated.** After construction
///   `scope_coords` reflects this kernel's place in the comprehension
///   chain: leaf-first list of [`super::ScopeCoord`] from the kernel's
///   own scope up through every enclosing comprehension. Root-scope
///   kernels (no parent) start with their own coords (or empty).
///   `Self::materialize_wiring_from_outer` re-computes the path so post-bind it
///   includes the outer's chain. Consumers (presentation layer,
///   inspector, scope-aware diagnostics) call
///   [`Kernel::scope_coordinates`](crate::kernel::Kernel::scope_coordinates)
///   without needing to walk the scope
///   tree themselves. See the scope model design document (`docs/design/scope_model.md`).
pub struct PolydatKernel {
    program: Arc<PolydatProgram>,
    state: PolydatState,
    /// Number of init-time constants folded during compilation.
    pub constants_folded: usize,
    /// Leaf-first scope-coordinate path. Maintained as an
    /// invariant — see struct docs.
    scope_coords: Vec<super::ScopeCoord>,
    /// Rule 2 write-through bindings carried alongside the kernel
    /// for per-cycle commit (subcontext_construction.md §3.1, §5).
    /// Each entry pairs an export name (which the kernel exposes as
    /// a cell-bound input slot) with the synthetic `__write_<name>`
    /// source output the rewrite emitted. Empty for the vast
    /// majority of kernels; populated by the subcontext builder when
    /// result-bindings or `shared` collisions trigger Rule 2.
    write_throughs: Vec<KernelWriteThrough>,
    /// Shared cells visible at this kernel's scope but with no
    /// matching input slot on this kernel's program (closure-
    /// binding economy elided the slot). Carried as a transit
    /// channel so a descendant whose program DOES declare the
    /// slot can attach the same cell handle.
    ///
    /// `materialize_wiring_from_outer` is the single writer: when binding
    /// child to parent, it attaches every parent-visible cell
    /// to whatever child input slot exists, and stores the
    /// remaining unattached cells here for further propagation.
    /// The activity layer never sees this directly — the typed
    /// `ScopeKernel::shared_cells_in_scope` returns the merged
    /// view.
    transit_cells: Vec<SharedCellEntry>,
    /// The kernel's streams and carried folds (carried_folds.md §2.4):
    /// `None` for a program that declares none.
    streams: Option<Box<crate::kernel::stream::StreamsState>>,
}

/// Local data shape of a write-through binding
/// the kernel carries. Mirrors `subcontext::WriteThroughBinding`
/// but lives at this layer so [`PolydatKernel`] avoids a cyclic
/// dependency on the subcontext module (which already depends on
/// kernel types).
#[derive(Debug, Clone)]
pub(crate) struct KernelWriteThrough {
    pub export_name: String,
    pub source_output: String,
}

/// Type-stability boundary for shared-cell WRITE-THROUGHS
/// (scope_model.md §6.1), where `slot_type` is the cell's type. The
/// value returned is one the cell admits, so a commit publishes it with
/// no further check.
///
/// - A value the cell's type admits passes, by the one rule of a typed
///   write (`WriteError::admit`): `None`, or a stored form of the type
///   that fits it, held under the type's carrier. A `u64` carrier within
///   a `u8` cell's range is such a value, and `u64` storage for an `i64`
///   cell passes as the `i64` with the same bits.
/// - A stored form of the type that does not fit it, such as a `u64`
///   carrier of 256 for a `u8` cell, is refused with the write's own
///   error, [`WriteThroughError::Write`] holding
///   [`WriteError::OutOfRange`]. It is never wrapped or truncated.
/// - A value of another type heals through the catalog adapter where
///   the conversion is a lossless widening.
/// - Any other mismatch — narrowing, kind change — is
///   [`WriteThroughError::CellType`] at the write, naming the cell, its
///   declared type, the incoming type, and the producing binding.
///   Without this, a result-binding writing (say) an F64 into a
///   U64-declared cell would flip the cell's runtime type, and a bridge
///   compiled against the declared type would panic `expected U64, got
///   F64` at a read tiers away from the cause.
///
/// Shared by the write-through commit of every engine
/// ([`PolydatKernel::commit_write_throughs`] and the compiled kernels'
/// `Kernel::commit_write_throughs`).
///
/// [`WriteThroughError::Write`]: crate::kernel::WriteThroughError::Write
/// [`WriteThroughError::CellType`]: crate::kernel::WriteThroughError::CellType
/// [`WriteError::OutOfRange`]: crate::kernel::WriteError::OutOfRange
pub(crate) fn check_write_through_type(
    export_name: &str,
    source_output: &str,
    slot_type: crate::ast::PortType,
    value: Value,
) -> Result<Value, crate::kernel::WriteThroughError> {
    use crate::ast::PortType as P;
    // A value the cell's type takes, held under its carrier as every
    // typed write holds it (`WriteError::admit`).
    let value = match value.stored_as(slot_type) {
        Ok(value) => return Ok(value),
        Err(value) => value,
    };
    if value.satisfies_slot(slot_type) {
        // A stored form of the cell's type outside its range: the
        // typed write's refusal, as every other write gives it.
        let error = crate::kernel::WriteError::check(export_name, slot_type, &value)
            .expect_err("a stored form that does not fit is refused");
        return Err(crate::kernel::WriteThroughError::Write {
            cell: export_name.to_string(),
            error,
        });
    }
    // `None` is a stored form of every type, taken above.
    let got = value
        .port_type()
        .expect("None is a stored form of every type");
    // Only LOSSLESS conversions may heal automatically at the CELL
    // boundary: numeric widenings, plus the Bool↔U64 0/1 convention
    // (GK comparisons and predicates produce U64 0/1, so a predicate
    // result written into a Bool cell is natural authoring). The
    // general auto-adapter catalog also carries narrowing entries
    // (F64→U64 truncation) for other boundaries — deliberately NOT
    // consulted here: a narrowing write silently changes semantics,
    // so it must be the author's explicit `trunc_u64(...)` /
    // `round_u64(...)`.
    //
    // `got` is the value's own variant, a carrier and never a narrow
    // type, so the list names carriers only. `u64` into an `i64` cell
    // is not on it: `u64` storage is a stored form of `i64` and passed
    // above.
    let widening = matches!(
        (got, slot_type),
        (P::U64, P::F64) | (P::I64, P::F64) | (P::U64, P::Bool) | (P::Bool, P::U64),
    );
    if widening && let Some(adapter) = crate::compile::assembly::boundary_adapter(got, slot_type) {
        let inputs = vec![value];
        let mut outputs = vec![Value::None];
        adapter.eval(&inputs, &mut outputs);
        return Ok(outputs.remove(0));
    }
    Err(crate::kernel::WriteThroughError::CellType {
        cell: export_name.to_string(),
        source: source_output.to_string(),
        declared: slot_type,
        got,
        value: value.to_display_string(),
    })
}

impl std::fmt::Debug for PolydatKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PolydatKernel")
            .field("program", &self.program)
            .finish()
    }
}

impl PolydatKernel {
    /// Create with explicit input definitions.
    ///
    /// Returns `Err` when a compile-constant step cannot be computed.
    /// The build audit, strict mode's refusals among it, is the
    /// assembler's, run on the resolved graph for every engine before
    /// this is called (`PolydatProgram::audit`).
    ///
    /// `folds` is the fold record of the source this program is built
    /// from, where the source keeps one: a compile-constant step the
    /// record holds is not evaluated again (engines.md §3.1).
    // Thirteen parameters describe one thing — a compiled program
    // definition. A params struct would reshape the construction
    // protocol rather than clean up a lint — this fn is the
    // walled-off construction chokepoint (subcontext/mod.rs).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_inputs(
        nodes: Vec<Box<dyn PolydatNode>>,
        wiring: Vec<Vec<WireSource>>,
        input_defs: Vec<InputDef>,
        coord_count: usize,
        output_map: HashMap<String, (usize, usize)>,
        output_order: Vec<String>,
        const_outputs: std::collections::HashSet<String>,
        output_modifiers: HashMap<String, crate::dsl::ast::BindingModifier>,
        source: &str,
        context: &str,
        log: Option<&mut crate::dsl::events::CompileEventLog>,
        ledger: Arc<crate::kernel::CompileLedger>,
        folds: Option<&crate::kernel::FoldRecord>,
    ) -> Result<Self, crate::compile::assembly::AssemblyError> {
        let mut program = PolydatProgram::with_inputs(
            nodes,
            wiring,
            input_defs,
            coord_count,
            output_map,
            output_order,
            source,
            context,
            ledger,
        );
        // Mark const bindings before the fold runs, so strict mode can
        // find them.
        for name in &const_outputs {
            program.mark_const_output(name);
        }
        // Install output modifiers BEFORE fold so the lifecycle
        // classifier sees `volatile`. Without this, a `volatile`
        // binding's producing node would default to CompileConst,
        // fold would replace it with a literal, and the workload's
        // `volatile` declaration would lose its "exclude from
        // program identity" guarantee.
        for (name, modifier) in &output_modifiers {
            program.set_output_modifier(name, *modifier);
        }
        let constants_folded = program.fold_init_constants_recorded(log, folds)?;
        let program = Arc::new(program);
        let mut state = program.create_state();
        // Seeded, not set: construction writes no input, so nothing
        // is invalidated by it. The folded constants are current in
        // the state from its creation (`create_state`), so
        // construction evaluates nothing: a nondeterministic node or a
        // side channel runs first at the first read, as on the
        // compiled engines (engines.md §3.1).
        let dummy = vec![0u64; program.coord_slots()];
        state.seed_inputs(&dummy);
        seed_shared_cells(&mut state, &program);
        state.core.seed_output_cells(&program);
        let mut k = Self {
            program,
            state,
            constants_folded,
            scope_coords: Vec::new(),
            write_throughs: Vec::new(),
            transit_cells: Vec::new(),
            streams: None,
        };
        k.refresh_scope_coordinates();
        Ok(k)
    }

    /// Mark a set of output names as inherited (cascade-only)
    /// on the program. Must be called immediately after
    /// construction, before the `Arc<PolydatProgram>` is shared.
    /// Panics if the Arc has other references.
    pub(crate) fn mark_inherited_outputs<I>(&mut self, names: I)
    where
        I: IntoIterator<Item = String>,
    {
        let program = Arc::get_mut(&mut self.program)
            .expect("mark_inherited_outputs called after program was shared");
        for name in names {
            program.mark_inherited(&name);
        }
    }

    /// Bake Rule 2 write-through bindings onto the underlying
    /// program. Must be called immediately after construction,
    /// before the `Arc<PolydatProgram>` is shared. Panics if the Arc
    /// has other references. Also updates this kernel's own
    /// `write_throughs` field so the just-built kernel matches
    /// what later `from_program` callers will see.
    ///
    /// The single legitimate caller is the subcontext builder's
    /// finalize step (subcontext_construction.md §3, step 9). Any
    /// kernel built from the program inherits the bindings via
    /// `from_program`'s automatic seeding.
    pub(crate) fn bake_write_throughs(&mut self, write_throughs: Vec<KernelWriteThrough>) {
        let program = Arc::get_mut(&mut self.program)
            .expect("bake_write_throughs called after program was shared");
        program.set_write_throughs(write_throughs.clone());
        self.write_throughs = write_throughs;
    }

    /// Construct a fresh kernel from a previously-compiled
    /// `Arc<PolydatProgram>`. The state is freshly created and seeded
    /// the same way the standard new-kernel path does, so callers
    /// can immediately `set_input(...)` for externs and execute.
    ///
    /// # Cache-and-rehydrate role
    ///
    /// This is the **rehydrate** primitive of the cache-and-
    /// rehydrate pattern documented on [`Self::for_iteration`].
    /// External callers use `for_iteration` (which composes
    /// this with parent-chain wiring); this method itself is
    /// `pub(crate)` because hydrating a kernel without
    /// installing parent-chain wiring would skip the load-
    /// bearing materialization step.
    ///
    /// Used by the cache-and-rebind path the host drives
    /// (scope_model.md §9): a phase scope compiles once, caches its
    /// program, and instantiates a fresh kernel per `run_phase` call
    /// against the cached program.
    pub(crate) fn from_program(program: Arc<PolydatProgram>) -> Self {
        let mut state = program.create_state();
        // The folded constants are current from the state's creation,
        // so construction evaluates nothing, as `new_with_inputs`
        // evaluates nothing (engines.md §3.1).
        let dummy = vec![0u64; program.coord_slots()];
        state.seed_inputs(&dummy);
        seed_shared_cells(&mut state, &program);
        state.core.seed_output_cells(&program);
        // Auto-seed the kernel's Rule 2 write-through bindings
        // from the program. The program is the single source of
        // truth; any kernel built from it inherits the same
        // bindings.
        let write_throughs = program.write_throughs().to_vec();
        let streams = program
            .stream_defs()
            .map(|d| Box::new(crate::kernel::stream::StreamsState::new(d.clone())));
        let mut k = Self {
            program,
            state,
            constants_folded: 0, // already folded; see program contents
            scope_coords: Vec::new(),
            write_throughs,
            transit_cells: Vec::new(),
            streams,
        };
        k.refresh_scope_coordinates();
        // The `shared` streams the program declares get a cell of their
        // own over the kernel's new cells, which its initialization
        // seeds (carried_folds.md §3.11.2).
        crate::kernel::stream::own_cell(&mut k, false);
        k
    }

    /// [`Self::from_program`] for a kernel that takes another's cells: no
    /// stream cell of its own, which the caller replaces at once.
    fn from_program_unowned(program: Arc<PolydatProgram>) -> Self {
        let streams = program
            .stream_defs()
            .map(|d| Box::new(crate::kernel::stream::StreamsState::new(d.clone())));
        let mut state = program.create_state();
        let dummy = vec![0u64; program.coord_slots()];
        state.seed_inputs(&dummy);
        seed_shared_cells(&mut state, &program);
        state.core.seed_output_cells(&program);
        let write_throughs = program.write_throughs().to_vec();
        let mut k = Self {
            program,
            state,
            constants_folded: 0,
            scope_coords: Vec::new(),
            write_throughs,
            transit_cells: Vec::new(),
            streams,
        };
        k.refresh_scope_coordinates();
        k
    }

    /// The shared immutable program.
    pub fn program(&self) -> &Arc<PolydatProgram> {
        &self.program
    }

    /// Attach Rule 2 write-through bindings to this kernel
    /// (subcontext_construction.md §5). Per-cycle eval calls
    /// [`Self::commit_write_throughs`] after the inputs flowing
    /// into the result-binding expressions are written; the
    /// commit walks each binding, pulls its synthetic source
    /// output, and stores the value back through the cell-bound
    /// input slot for `export_name`. Because the slot was
    /// attached to the parent's `SharedCell` at
    /// `materialize_wiring_from_outer` time, the write fans through.
    ///
    /// `SubcontextBuilder::finalize` bakes these onto the program and
    /// `from_program` seeds them on every kernel built from it; per-cycle code never mutates
    /// them.
    // Used only by the subcontext tests: `from_program` auto-seeds
    // write-throughs on every kernel built from the program, so
    // nothing else needs a post-construction setter. Kept for the
    // test surface; dead-code-lint silenced.
    #[allow(dead_code)]
    pub(crate) fn set_write_throughs(&mut self, write_throughs: Vec<KernelWriteThrough>) {
        self.write_throughs = write_throughs;
    }

    /// The Rule 2 write-through bindings carried by this kernel.
    /// Empty for kernels without result-bindings or `shared`
    /// collisions.
    #[allow(dead_code)]
    pub(crate) fn write_throughs(&self) -> &[KernelWriteThrough] {
        &self.write_throughs
    }

    /// Per-cycle commit (subcontext_construction.md §5). Pulls each write-
    /// through's synthetic source output and stores its value
    /// through the corresponding cell-bound input slot for the
    /// declared export name. Reads of that name in the parent or
    /// in sibling kernels share the same cell and observe the
    /// write on the next read.
    ///
    /// TYPE-STABLE (scope_model.md §6.1): a cell keeps
    /// ONE type for life. Each pending value passes a typed
    /// boundary —
    /// matching types pass, a catalog adapter heals (e.g. the lossless
    /// U64→F64 widening), and an UNHEALABLE mismatch (narrowing, kind
    /// change) is an `Err` at THIS write site naming the cell, its
    /// declared type, the incoming type, and the producing binding —
    /// never a silent type flip that a compile-time-typed bridge trips
    /// over tiers later. Explicit narrowing is the author's job via
    /// `trunc_u64(...)` / `round_u64(...)`.
    ///
    /// No-op when the kernel carries no write-throughs.
    pub(crate) fn commit_own_write_throughs(
        &mut self,
    ) -> Result<(), crate::kernel::WriteThroughError> {
        let debug = crate::library::debug_nodes_enabled();
        if self.write_throughs.is_empty() {
            if debug {
                crate::library::support::audit::debug(
                    "commit_write_throughs: kernel has zero bindings — no-op",
                );
            }
            return Ok(());
        }
        // Two-pass: pull each value first (each pull mutates the
        // state), collect, then write to the slot. Avoids
        // overlapping borrows on `self.state` / `self.program`.
        // For cell-bound slots `set_input` writes through the
        // cell (single-register: cell IS the slot's register);
        // for non-cell slots it updates the local register.
        let mut pending: Vec<(usize, Value)> = Vec::with_capacity(self.write_throughs.len());
        let bindings = self.write_throughs.clone();
        if debug {
            crate::library::support::audit::debug(&format!(
                "commit_write_throughs: {} binding(s)",
                bindings.len()
            ));
        }
        for wt in &bindings {
            let Some(idx) = self.program.find_input(&wt.export_name) else {
                if debug {
                    crate::library::support::audit::debug(&format!(
                        "commit_write_throughs: skip {} — no input slot",
                        wt.export_name
                    ));
                }
                continue;
            };
            // Type-stability boundary (doc above): the type is the
            // cell's, as on every engine; a slot no cell is bound to is
            // checked against its own. A slot bound to a parent's
            // broadcast cell reads the parent's output and is no target,
            // as `set_input` refuses it on every engine.
            let slot_type = match self.state.slot_writes(idx) {
                crate::kernel::engines::SlotWrites::Typed(ty) => ty,
                crate::kernel::engines::SlotWrites::Declared => self
                    .program
                    .input_slot_type_by_idx(idx)
                    .expect("write-through idx resolved from find_input"),
                crate::kernel::engines::SlotWrites::ReadOnly => {
                    return Err(crate::kernel::WriteThroughError::Write {
                        cell: wt.export_name.clone(),
                        error: crate::kernel::WriteError::ReadOnly {
                            slot: wt.export_name.clone(),
                        },
                    });
                }
            };
            let value = self.state.pull(&self.program, &wt.source_output).clone();
            if debug {
                crate::library::support::audit::debug(&format!(
                    "commit_write_throughs: {} → {}",
                    wt.export_name,
                    value.to_display_string()
                ));
            }
            // Match passes, catalog adapters heal (widening), anything
            // else errors HERE — at the write, with the full story.
            let value =
                check_write_through_type(&wt.export_name, &wt.source_output, slot_type, value)?;
            pending.push((idx, value));
        }
        for (idx, value) in pending {
            // Unchecked: `check_write_through_type` returned the value
            // as one the slot's write type admits.
            self.state.set_input_established(idx, value);
        }
        Ok(())
    }

    /// Set source schemas on the program (called by the compiler).
    pub(crate) fn set_cursor_schemas(
        &mut self,
        schemas: Vec<crate::iteration::source::SourceSchema>,
    ) {
        Arc::get_mut(&mut self.program)
            .expect("set_cursor_schemas must be called before program is shared")
            .set_cursor_schemas(schemas);
    }

    /// Record the resource scope of the tree the program belongs to,
    /// before the program is shared.
    pub(crate) fn set_resources(&mut self, resources: crate::resource::ResourceScope) {
        Arc::get_mut(&mut self.program)
            .expect("set_resources must be called before program is shared")
            .set_resources(resources);
    }

    /// Record the digest of the graph the compiler resolved as the
    /// program's graph identity, before the program is shared.
    /// Record how a run-time failure names each output's node, before
    /// the program is shared.
    pub(crate) fn set_failure_labels(&mut self, labels: crate::compile::assembly::FailureLabels) {
        Arc::get_mut(&mut self.program)
            .expect("set_failure_labels must be called before program is shared")
            .set_failure_labels(labels);
    }

    /// Record the outputs a host lists, before the program is shared.
    pub(crate) fn set_listed_outputs(&mut self, listed: crate::compile::assembly::ListedOutputs) {
        Arc::get_mut(&mut self.program)
            .expect("set_listed_outputs must be called before program is shared")
            .set_listed_outputs(listed);
    }

    pub(crate) fn set_graph_identity(&mut self, digest: [u8; 32]) {
        Arc::get_mut(&mut self.program)
            .expect("set_graph_identity must be called before program is shared")
            .set_graph_identity(digest);
    }

    /// Record the const bindings, before the program is shared.
    pub(crate) fn set_const_inits(&mut self, inits: Vec<crate::kernel::ConstInit>) {
        Arc::get_mut(&mut self.program)
            .expect("set_const_inits must be called before program is shared")
            .set_const_inits(inits);
    }

    /// Record how much of the graph the build fused into native cones,
    /// before the program is shared.
    pub(crate) fn set_cone_mode(&mut self, mode: crate::compile::cone::JitMode) {
        Arc::get_mut(&mut self.program)
            .expect("set_cone_mode must be called before program is shared")
            .set_cone_mode(mode);
    }

    /// Record why the cone extractor left each node out of a native
    /// cone, before the program is shared.
    /// Record each node's place in the canonical order
    /// (`ResolvedDag::ranks`). Must be called before the program is
    /// shared.
    pub(crate) fn set_node_ranks(&mut self, ranks: Vec<Box<[usize]>>) {
        Arc::get_mut(&mut self.program)
            .expect("set_node_ranks must be called before program is shared")
            .set_node_ranks(ranks);
    }

    pub(crate) fn set_not_native(&mut self, not_native: Vec<Option<crate::NotNative>>) {
        Arc::get_mut(&mut self.program)
            .expect("set_not_native must be called before program is shared")
            .set_not_native(not_native);
    }

    /// Record the program's streams, before it is shared, and start
    /// this kernel's.
    pub(crate) fn set_stream_defs(&mut self, defs: Arc<crate::kernel::stream::StreamDefs>) {
        Arc::get_mut(&mut self.program)
            .expect("set_stream_defs must be called before program is shared")
            .set_stream_defs(defs.clone());
        self.streams = Some(Box::new(crate::kernel::stream::StreamsState::new(defs)));
        crate::kernel::stream::own_cell(self, true);
    }

    /// The kernel's streams.
    pub(crate) fn streams_slot(&mut self) -> &mut Option<Box<crate::kernel::stream::StreamsState>> {
        &mut self.streams
    }

    /// The kernel's streams, to read.
    pub(crate) fn streams_view(&self) -> Option<&crate::kernel::stream::StreamsState> {
        self.streams.as_deref()
    }

    /// Record the program's late state constants, before it is shared.
    pub(crate) fn set_late_state(&mut self, late: crate::kernel::late::LateState) {
        Arc::get_mut(&mut self.program)
            .expect("set_late_state must be called before program is shared")
            .set_late_state(late);
    }

    /// Bind what reads the slots one late node's initialization wrote
    /// (`KernelInternals::bind_late`; `slots` holds each `(input,
    /// word)`, the node's number first): the late node itself holds
    /// `node` in its binding entry, with scratch of its own, and a
    /// native cone that reads any of the slots holds their words in
    /// its own. Neither reads them per evaluation: the interpreter
    /// gathers only the wires before them (`PolydatProgram::gathered`).
    pub(crate) fn bind_late(
        &mut self,
        slots: &[(usize, u64)],
        node: &Arc<dyn crate::ast::PolydatNode>,
    ) {
        let Some(&(key, id)) = slots.first() else {
            return;
        };
        let program = Arc::clone(&self.program);
        let core = &mut self.state.core;
        for (n, wires) in program.wiring.iter().enumerate() {
            let bound = &wires[program.gathered[n].len()..];
            if bound.is_empty() {
                continue;
            }
            let Some(scratch) = core.node_scratch.get_mut(n) else {
                continue;
            };
            if program.nodes[n].late_template().is_some() {
                if matches!(bound[0], crate::kernel::WireSource::Input(i) if i == key) {
                    crate::library::late::bind_values(scratch, id, Arc::clone(node));
                }
            } else {
                crate::library::late::bind_words(scratch, bound, slots);
            }
        }
    }

    /// Attach the parsed AST as live program metadata. Called by
    /// every DSL compile entry point immediately after the
    /// assembler produces the kernel, while the program Arc is
    /// still uniquely owned. The subscope synthesizer queries this
    /// to integrate parent bindings' matter into child scopes.
    pub(crate) fn set_ast(&mut self, ast: Arc<crate::dsl::ast::PolydatFile>) {
        Arc::get_mut(&mut self.program)
            .expect("set_ast must be called before program is shared")
            .set_ast(ast);
    }

    /// Attach compiled traversals and producers (for_traversal.md). Called by
    /// the DSL compiler while the program Arc is still uniquely owned.
    pub(crate) fn set_traversals(
        &mut self,
        traversals: Vec<crate::dsl::traversal::Traversal>,
        producers: Vec<crate::dsl::traversal::Producer>,
    ) {
        Arc::get_mut(&mut self.program)
            .expect("set_traversals must be called before program is shared")
            .set_traversals(traversals, producers);
    }

    /// The per-fiber mutable evaluation state. Crate-private: its writes
    /// are raw (a slot's own register takes any value, by a bare index),
    /// so a host writes through the `Kernel` trait, which holds every
    /// write to the slot's type.
    pub(crate) fn state(&mut self) -> &mut PolydatState {
        &mut self.state
    }

    /// Read-only access to the kernel's evaluation state, for the
    /// crate's own passes (e.g. the scope-init pass) that inspect pulled
    /// values without consuming the kernel.
    pub(crate) fn state_ref(&self) -> &PolydatState {
        &self.state
    }

    /// Put the leading coordinates on the owned state, from their flat
    /// form ([`Kernel::put_coordinates`](crate::kernel::Kernel::put_coordinates)).
    pub(crate) fn put_coordinates(&mut self, coords: &[u64]) {
        // A list no longer than the coordinates of a program with no
        // register coordinate is one value per input, by index. Every
        // other list takes the path that clips it and reads the
        // program's layout.
        if coords.len() > self.program.indexed_coords() {
            return self.set_inputs_by_layout(coords);
        }
        self.state.write_indexed(coords);
    }

    /// [`Self::put_coordinates`] for a list longer than the coordinates, and
    /// for every list of a program with a register coordinate. Out of
    /// line, so the per-cycle write of a program with only `u64`
    /// coordinates is the indexed loop and one comparison.
    #[cold]
    #[inline(never)]
    fn set_inputs_by_layout(&mut self, coords: &[u64]) {
        // Only the coordinates: a value past them would land in an
        // extern's slot, which only a named write sets, so a longer
        // list is refused before anything is written.
        let slots = self.program.coord_slots();
        if coords.len() > slots {
            crate::kernel::too_many_coordinates(coords.len(), slots);
        }
        self.state.put_coordinates(coords);
    }

    /// Put one `u64` coordinate and leave the others unwritten: the
    /// interpreter's `KernelInternals::put_resolved`, which an
    /// [`Assigner`](crate::kernel::Assigner) bound to this kernel
    /// reaches with a reference this kernel resolved.
    pub(crate) fn put(&mut self, coordinate: crate::kernel::CoordinateRef, value: u64) {
        let index = coordinate.index();
        assert!(
            index < self.program.coord_count(),
            "coordinate {index} is not one of this kernel's {}",
            self.program.coord_count()
        );
        self.state.set_coordinate(index, value);
    }

    /// Put one register coordinate and leave the others unwritten: the
    /// interpreter's `KernelInternals::put_register_resolved`.
    pub(crate) fn put_register(
        &mut self,
        coordinate: crate::kernel::RegisterCoordinateRef,
        word: crate::ast::Bits128,
    ) {
        let index = coordinate.index();
        assert!(
            index < self.program.coord_count(),
            "coordinate {index} is not one of this kernel's {}",
            self.program.coord_count()
        );
        self.state
            .set_register_coordinate(index, word, coordinate.lanes());
    }

    /// Set an extern by name on the owned state. The compiled kernels
    /// offer the same call, so a host drives every engine alike.
    pub(crate) fn write_input(
        &mut self,
        name: &str,
        value: Value,
    ) -> Result<(), crate::kernel::WriteError> {
        let idx = self.program.find_input(name).ok_or_else(|| {
            crate::kernel::WriteError::UnknownWire {
                name: name.to_string(),
                known: self.program.input_names(),
            }
        })?;
        self.set_input_at(idx, value)
    }

    /// [`Self::set_input`] by input index, as `find_input` numbers them.
    /// The one write rule of every engine (`WriteError::check`): the
    /// value is a stored form of the declared type and fits it, or is
    /// `None`, and a coordinate is not written here. Crate-private: an
    /// index of another program's kernel would name another input here,
    /// so a host writes by name or through an `Assigner`.
    pub(crate) fn set_input_at(
        &mut self,
        idx: usize,
        value: Value,
    ) -> Result<(), crate::kernel::WriteError> {
        if self.program.input_kind(idx) == Some(crate::kernel::InputKind::Const) {
            return Err(crate::kernel::WriteError::ConstSlot {
                slot: self
                    .program
                    .input_name_by_idx(idx)
                    .map(|n| n.to_string())
                    .unwrap_or_default(),
            });
        }
        self.write_input_at(idx, value)
    }

    /// [`Self::set_input_at`] as initialization writes it: a const's
    /// slot is accepted (`Kernel::init`).
    pub(crate) fn init_input_at(
        &mut self,
        idx: usize,
        value: Value,
    ) -> Result<(), crate::kernel::WriteError> {
        self.write_input_at(idx, value)
    }

    /// The typed write every input write shares.
    fn write_input_at(
        &mut self,
        idx: usize,
        value: Value,
    ) -> Result<(), crate::kernel::WriteError> {
        use crate::kernel::WriteError;
        let Some(name) = self.program.input_name_by_idx(idx) else {
            return Err(WriteError::UnknownWire {
                name: format!("wire[{idx}]"),
                known: self.program.input_names(),
            });
        };
        if self.program.input_kind(idx) == Some(crate::kernel::InputKind::Coordinate) {
            return Err(WriteError::CoordinateSlot {
                slot: name.to_string(),
            });
        }
        // The state makes the one check, against the type of the slot's
        // register: a cell's where the slot is bound to one, and the
        // slot's own otherwise.
        let declared = self.program.input_slot_type_by_idx(idx);
        self.state.set_input_typed(idx, name, declared, value)
    }

    /// Narrow a cursor to one partition: its `Ext` slot and six scalar
    /// projections that the program declares are set, each through the
    /// typed write ([`Self::set_input`]), as on every compiled
    /// kernel. The partitions a cursor's `over` clause denotes are in
    /// `program().cursor_schemas()` when the compiler could resolve
    /// them, or from `cursor_partition::cursor_over_partitions_on`
    /// otherwise.
    ///
    /// `name` must be a cursor the program declares: inputs merely named
    /// like a cursor's slots are not one, and a name that is not a
    /// cursor is [`WriteError::UnknownWire`](crate::kernel::WriteError::UnknownWire)
    /// listing the declared cursors, with nothing written. A slot that
    /// refuses its value returns the write's error, and the slots
    /// before it are written.
    pub(crate) fn narrow_cursor(
        &mut self,
        name: &str,
        partition: &crate::iteration::cursor_partition::Partition,
    ) -> Result<(), crate::kernel::WriteError> {
        let schemas = self.program.cursor_schemas();
        if !schemas.iter().any(|s| s.name == name) {
            return Err(crate::kernel::WriteError::UnknownWire {
                name: name.to_string(),
                known: schemas.iter().map(|s| s.name.clone()).collect(),
            });
        }
        for (slot, value) in crate::iteration::cursor_partition::cursor_slot_writes(name, partition)
        {
            if let Some(idx) = self.program.find_input(&slot) {
                self.set_input_at(idx, value)?;
            }
        }
        Ok(())
    }

    /// Evaluate `output_name`'s cone and borrow the result, which is
    /// the one thing this reader has over
    /// [`Kernel::pull`](crate::Kernel::pull): no clone. The value lives
    /// in the kernel's own buffer, so the borrow ties to `&mut self`
    /// and ends at the next write.
    ///
    /// Named `pull_ref` and not `pull` deliberately. An inherent `pull`
    /// here would shadow the trait's, which returns an owned `Value`,
    /// and the same expression would mean different things depending on
    /// whether the caller held a `PolydatKernel` or a `Box<dyn Kernel>`
    /// — silently, since both sides answer `as_u64` and the rest.
    pub fn pull_ref(&mut self, output_name: &str) -> &Value {
        self.state.pull(&self.program, output_name)
    }

    /// [`Self::pull_ref`] by the output's index rather than its name,
    /// skipping the name resolution: what the interpreter's
    /// `KernelInternals::pull_at` reads, for an index resolved on this
    /// kernel. Crate-private, as every read by a bare index is.
    #[inline]
    pub(crate) fn pull_ref_at(&mut self, output_idx: usize) -> &Value {
        self.state.pull_by_index(&self.program, output_idx)
    }

    /// Every output, as one read: each volatile step the outputs reach
    /// is evaluated once for all of them, as a compiled kernel's `eval`
    /// runs every step once.
    pub(crate) fn eval_read(&mut self) {
        self.state.rearm_volatile();
        for name in self.program.output_names() {
            let _ = self.state.pull_in_read(&self.program, name);
        }
        // One read of every output: a failure is reported once all of
        // their cones have been evaluated (engines.md §3.4).
        self.state.core.end_read();
    }

    /// A plan's outputs, as one read: `PolydatState::read_planned` over
    /// this kernel's program.
    pub(crate) fn read_planned(&mut self, plan: &crate::kernel::ReadPlan, into: &mut Vec<Value>) {
        self.state.read_planned(&self.program, plan, into);
    }

    /// Read the value of a named output that was folded to a constant.
    ///
    /// Underlying primitive — prefer
    /// [`Lookup::lookup`](crate::kernel::interp::Lookup::lookup) for
    /// scope-aware name resolution. This method only succeeds for
    /// constant-folded outputs whose buffer is populated; it
    /// returns `None` for auto-passthrough outputs (where the
    /// value lives in the input slot) and for cycle-dependent
    /// outputs that haven't been pulled.
    ///
    /// A `const` captured at initialization answers from its slot, which
    /// initialization writes, so its value is there before anything
    /// pulls its output.
    pub fn get_constant(&self, name: &str) -> Option<&Value> {
        self.constant_value(name)
            .filter(|val| !matches!(val, Value::None))
    }

    /// The value [`Self::get_constant`] reads, `None` among them: a
    /// constant whose value is `Value::None` is that value, where
    /// `get_constant` answers no value. What `folded_value` hands the
    /// compile path, as every compiled engine's does, so a cursor bound
    /// that folds to None is refused on the interpreter too.
    pub(crate) fn constant_value(&self, name: &str) -> Option<&Value> {
        match self.program.const_inits().iter().find(|c| c.name == name) {
            Some(c) => self.state.core.inputs.get(c.slot_index),
            None => {
                let (node_idx, port_idx) = self.program.output_map.get(name)?;
                Some(&self.state.core.buffers[*node_idx][*port_idx])
            }
        }
    }

    /// Find every `const` output whose initialization left the
    /// buffer as `Value::None`. The L2.f sub-axiom in
    /// composition_substrate.md describes this case: an
    /// intermediate-layer `const X := <expr>` whose RHS yields
    /// None falls through silently to the outer scope's X via
    /// the conditional-shadow semantics in none_semantics.md.
    /// This method is the substrate's "did silent fall-through
    /// occur" query — strict-mode callers (per L2.f's
    /// strict-mode hardening note) use it to escalate the
    /// silent fall-through to a hard error.
    ///
    /// Returns the const-output names whose buffers are
    /// `Value::None` after the scope-init pull. Empty `Vec`
    /// means every const materialised to a defined value.
    /// Polydat itself does not implement the strict-mode
    /// policy — it provides this query and the caller decides
    /// whether to surface a diagnostic.
    ///
    /// Call only after `materialize_wiring_from_outer` has run
    /// (i.e., after the kernel is fully constructed and
    /// scope-init pulls have completed). Calling before
    /// scope-init returns a misleading result.
    pub fn find_l2f_violations(&self) -> Vec<String> {
        self.program
            .const_outputs
            .iter()
            .filter(|name| {
                // A const captured at initialization holds its fallback in
                // its own output, so what shows a silent fall-through is
                // its expression's value, `__init_<name>`.
                let own = self
                    .program
                    .const_inits()
                    .iter()
                    .find(|c| &c.name == *name)
                    .map_or(name.as_str(), |c| c.source.as_str());
                self.program
                    .output_map
                    .get(own)
                    .map(|(node_idx, port_idx)| {
                        matches!(&self.state.core.buffers[*node_idx][*port_idx], Value::None)
                    })
                    .unwrap_or(false)
            })
            .cloned()
            .collect()
    }

    /// The interpreter's answer to
    /// [`Lookup::lookup_declared`](crate::kernel::interp::Lookup::lookup_declared),
    /// which documents it.
    pub(crate) fn scope_lookup_declared(
        &self,
        name: &str,
    ) -> Option<crate::derive_support::DeclaredValue> {
        if let Some(v) = self.get_constant(name)
            && !matches!(v, Value::None)
        {
            let declared = self
                .program
                .output_port_type(name)
                .unwrap_or(crate::ast::PortType::Dyn);
            return Some(DeclaredValue::new(v.clone(), declared));
        }
        if let Some(idx) = self.program.find_input(name) {
            let v = self.state.read_input_value(idx);
            return if matches!(v, Value::None) {
                None
            } else {
                let declared = self
                    .program
                    .input_port_type_by_idx(idx)
                    .unwrap_or(crate::ast::PortType::Dyn);
                Some(DeclaredValue::new(v, declared))
            };
        }
        // Dotted names follow the established field-access wire
        // convention (`a.b` lowers to the wire `a__b`), so a
        // text-context reference like `{q.cursor.idx}` resolves
        // through the same flattening the DSL compiler applies.
        if name.contains('.') {
            let flattened = name.replace('.', "__");
            return self.scope_lookup_declared(&flattened);
        }
        None
    }

    /// Materialize a sub-scope kernel under `outer` as parent. THE
    /// single primitive for parent → interpreter-child kernel
    /// construction with cell propagation.
    ///
    /// The parent supervises sub-context construction
    /// (subcontext_construction.md §8, SC1): only the parent has the
    /// right to materialize a sub-scope
    /// kernel. The parent owns the cell cascade, the value-copy
    /// path for outputs, the scope-coordinate plumbing, and any
    /// pre-bind iter-var injection. Every other code path that
    /// needs a parent-bound child kernel routes through here —
    /// the underlying `materialize_wiring_from_outer` step is private to
    /// this impl and not callable from anywhere else in the
    /// crate.
    ///
    /// `iter_bindings` lets callers inject iter-var values
    /// before binding, matching `for_iteration`'s contract:
    /// values must be installed BEFORE
    /// `refresh_scope_coordinates` runs so the own-coord
    /// snapshot sees them.
    ///
    /// # Side-channel lock
    ///
    /// `materialize_wiring_from_outer` is private to this impl block, so
    /// a caller cannot bypass the typed primitive; the compile-fail
    /// case `crates/polydat/tests/ui/seal/materialize_wiring_is_private.rs` holds
    /// that at the compiler.
    ///
    /// The binder reads seven things off a parent — the cells in scope,
    /// its output names, whether a name has an input slot, that name's
    /// binding modifier, its current value, its broadcast cell, and its
    /// scope-coordinate path — and every one of them is on the `Kernel`
    /// trait, so the parent can be a kernel of any engine.
    ///
    /// The child is an interpreter kernel, for the crate's
    /// interpreter-only paths (`for_iteration`, comprehension
    /// evaluation). A host builds a child on its parent's engine with
    /// [`crate::kernel::subcontext::PolydatMatter::build_under`] or
    /// [`crate::kernel::bind_under`].
    ///
    /// The binding is [`crate::kernel::bind_under`]'s, and fails as it
    /// fails: each of `iter_bindings` is a typed write by name, so one
    /// whose name the child does not declare is
    /// [`WriteError::UnknownWire`](crate::kernel::WriteError::UnknownWire)
    /// and one its input refuses is that write's error; a copy from the
    /// parent the child's input refuses is
    /// [`WriteError::FromParent`](crate::kernel::WriteError::FromParent)
    /// or `OutOfRange`; and a const that fails at initialization is
    /// `KernelError::ConstInit`.
    pub(crate) fn materialize_subscope(
        outer: &dyn crate::kernel::Kernel,
        program: Arc<PolydatProgram>,
        iter_bindings: &[(String, Value)],
    ) -> Result<PolydatKernel, crate::KernelError> {
        let mut child = PolydatKernel::from_program(program);
        for (var, value) in iter_bindings {
            child
                .write_input(var, value.clone())
                .map_err(crate::KernelError::Write)?;
        }
        child.materialize_wiring_from_outer(outer)?;
        Ok(child)
    }

    /// Produce a fresh kernel that mirrors this one's program
    /// AND its full shared-cell view (own input-slot cells +
    /// transit cells). The cell handles are Arc-shared; the
    /// returned kernel reads/writes the same cells as `self`.
    ///
    /// Used by [`Self::fork_kernel`] and [`Self::cell_scope_snapshot`].
    /// The snapshot must reflect the LIVE kernel's cell view, not just
    /// its program shape, otherwise Rule 2 in a builder's finalize
    /// over it sees no cells and produces no write-throughs.
    pub(crate) fn snapshot_with_cells(&self) -> PolydatKernel {
        let mut snapshot = PolydatKernel::from_program_unowned(self.program.clone());
        snapshot.transit_cells = self.transit_cells.clone();
        // The scope's `shared` streams are the same cell, which the
        // snapshot reads and writes as a writer (carried_folds.md
        // §3.11.2).
        snapshot.streams = self.streams.as_ref().map(|s| Box::new(s.scope_view()));
        // Re-attach every cell from `self`'s input slots onto
        // the matching input slot of `snapshot`. Slot indices
        // and names are isomorphic since the program is the
        // same Arc.
        for name in self.program.input_names() {
            let Some(idx) = self.program.find_input(&name) else {
                continue;
            };
            let Some(cell) = self.state.shared_cell(idx) else {
                continue;
            };
            snapshot.state.attach_shared_cell(idx, cell);
        }
        snapshot
    }

    /// A new kernel over the same program with this one's state:
    /// `snapshot_with_cells`'s shared cells and transit cells, and this
    /// kernel's input values, current outputs, scope path, and write-
    /// throughs, so a scope-init constant materialized here is current
    /// in the fork without running again (`Kernel::fork`).
    pub(crate) fn fork_kernel(&self) -> PolydatKernel {
        let mut fork = self.snapshot_with_cells();
        let inputs = self.state.core.inputs.len();
        for idx in 0..inputs {
            if self.state.shared_cell(idx).is_some() {
                continue;
            }
            fork.state.core.inputs[idx] = self.state.core.inputs[idx].clone();
        }
        fork.state.core.buffers = self.state.core.buffers.clone();
        fork.state.core.node_clean = self.state.core.node_clean.clone();
        // The nodes this kernel's initialization bound for its late
        // values (engines.md §3.7) run in the fork as here: their
        // number and constants are never read from the inputs.
        for (n, scratch) in fork.state.core.node_scratch.iter_mut().enumerate() {
            if self.program.gathered[n].len() == self.program.wiring[n].len() {
                continue;
            }
            for (to, from) in scratch.iter_mut().zip(&self.state.core.node_scratch[n]) {
                if let (crate::ast::ScratchBuf::Late(to), crate::ast::ScratchBuf::Late(from)) =
                    (to, from)
                {
                    *to = from.clone();
                }
            }
        }
        fork.scope_coords = self.scope_coords.clone();
        fork.write_throughs = self.write_throughs.clone();
        // A fork's streams are copies of this kernel's (carried_folds.md
        // §5.3), its body kernels its own.
        fork.streams = self.streams.clone();
        fork.constants_folded = self.constants_folded;
        fork
    }

    /// Public form of `Self::snapshot_with_cells`: a fresh kernel
    /// mirroring this one's program and full shared-cell view (own
    /// input-slot cells + transit cells, Arc-shared — the snapshot
    /// reads/writes the SAME cells as `self`). For holding a scope's
    /// cell cascade past the point where the kernel itself is consumed
    /// (e.g. an executor keeping a phase-activation scope view alive
    /// for later `build_subscope` binds, after `OpBuilder` has taken
    /// the activation kernel by value). Non-cell state is fresh — this
    /// is a SCOPE view, not a value snapshot.
    pub fn cell_scope_snapshot(&self) -> PolydatKernel {
        self.snapshot_with_cells()
    }

    /// Materialize this kernel's input-slot wiring against `outer`'s
    /// exports, driven by the matter at construction
    /// (wire_materialization.md, "Materialization gradient"). Reads `self.program`'s
    /// matter (its extern / shared / coord declarations) to decide
    /// each slot's materialization gradient — cell-attach for
    /// shared and computed outputs, value-copy for passthrough,
    /// transit-forward for cells with no matching local slot.
    ///
    /// Private; the only sanctioned construction path is
    /// `build_subscope` (which calls `materialize_subscope`
    /// internally). External callers don't see
    /// this operation directly.
    ///
    /// Wire and initialize, after the iteration bindings are in, so the
    /// own-coordinate snapshot sees them: [`Self::wire_child_under`],
    /// whose error is returned.
    fn materialize_wiring_from_outer(
        &mut self,
        outer: &dyn crate::kernel::Kernel,
    ) -> Result<(), crate::KernelError> {
        Self::wire_child_under(self, outer)
    }

    /// Wire `child` from `outer`: the child program's resource scope
    /// joined to the parent's, the cell cascade, the outputs the child
    /// imports, its scope-init consts, and its coordinate path.
    ///
    /// Both sides are `dyn Kernel`, so a child of any engine binds
    /// under a parent of any engine. It stays an associated function
    /// of the interpreter's kernel type because the seal is on this
    /// module — nothing outside the crate reaches the wiring, whichever
    /// kernel it is wiring.
    pub(crate) fn wire_child_under(
        child: &mut dyn crate::kernel::Kernel,
        outer: &dyn crate::kernel::Kernel,
    ) -> Result<(), crate::KernelError> {
        use crate::kernel::interp::Lookup as _;
        // Step 0 — the resource scope. A child compiled on its own
        // resolves lookups through the parent's scope, and the join
        // precedes the scope-init consts, which may read a resource.
        child
            .resources()
            .join(outer.resources())
            .map_err(crate::KernelError::Resources)?;
        // Step 1 — typed shared-cell cascade. Compute every
        // cell visible at the outer scope: cells on outer's
        // own input slots (its `shared X := …` declarations
        // and any cells inherited from its own ancestors that
        // landed on slots) PLUS outer's transit cells (cells
        // outer carried forward as a transit because outer's
        // program had no matching slot). Together these are
        // every cell a descendant could legitimately bind to.
        //
        // Attach each cell to whichever child input slot
        // exists; drop cells whose name the child has already
        // attached itself to (idempotent reattach with the
        // same handle is a no-op, but a name collision with
        // a DIFFERENT cell would be a contract violation).
        // Cells with no matching child slot are stored on the
        // child as transit so a deeper descendant can pick
        // them up (wire_materialization.md, form 1).
        let outer_scope = crate::kernel::interp::KernelLookup::new(outer);
        let outer_cells = outer.cells_in_scope();
        let mut transit_forward: Vec<SharedCellEntry> = Vec::new();
        let mut attached_names: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        // The names this scope declares a value for itself
        // (`declares_own_value`): the nearest declaration of a name
        // is what this scope's subtree reads (wire_materialization.md,
        // "Local-authoritative shadow"), so a cell from further out
        // under the same name is neither attached nor carried.
        // The slots the child's own streams own are its own declarations
        // too: a stream's writes alone put them, so no cell of a scope
        // further out is bound to one, and none is carried past it
        // (carried_folds.md §5.4).
        let local_declarations: std::collections::HashSet<String> = child
            .output_names()
            .into_iter()
            .filter(|n| declares_own_value(child, n))
            .chain(crate::kernel::stream::owned_inputs(child))
            .collect();
        for entry in outer_cells {
            // This scope's own declaration is what its descendants
            // read, through the step-2 copy or broadcast cell a child
            // of this scope takes from it.
            if local_declarations.contains(entry.name.as_str()) {
                continue;
            }
            match child.input_index(crate::kernel::SEAL, &entry.name) {
                // A coordinate is never bound to a cell: it is
                // positioned with `put_coordinates`, and a cell would be a
                // second register beside it. The cell stops here, as a
                // local declaration's does.
                Some(index) if index < child.coord_count() => {}
                Some(_) => {
                    child
                        .bind_input_cell(&entry.name, entry.cell.clone())
                        .map_err(crate::KernelError::Cell)?;
                    attached_names.insert(entry.name);
                }
                None => transit_forward.push(entry),
            }
        }
        child.set_transit_cells(transit_forward);

        // Step 2 — the read invariant (wire_materialization.md,
        // forms 2–5). For each output on
        // outer that matches an input slot on inner:
        //
        // - If the name also exists as an *input slot* on
        //   outer (i.e. it's a passthrough output backed by
        //   an input slot — `extern X: T`, `shared X :=
        //   <lit>`, coord inputs like `cycle`), the canonical
        //   storage is the input slot. Step 1 already
        //   attached the cell for shared / iter-var slots;
        //   for plain passthrough we value-copy the current
        //   slot value. Cycle-derived coord propagation goes
        //   through the explicit put_coordinates path on the
        //   inner kernel, not through this bind step.
        //
        // - Otherwise the name is a truly-computed output
        //   (node-backed, no input slot on outer). Attach
        //   outer's output broadcast cell to inner's input
        //   slot. Outer's `pull` writes the freshly computed
        //   value through the cell; inner reads through
        //   `read_input` transparently, so the read invariant
        //   holds (wire_materialization.md, form 3).
        for name in outer.output_names() {
            if attached_names.contains(&name) {
                continue;
            }
            let Some(inner_idx) = child.input_index(crate::kernel::SEAL, &name) else {
                continue;
            };
            let outer_has_slot = outer.input_index(crate::kernel::SEAL, &name).is_some();
            // Conditional-shadow composition (none_semantics.md,
            // "Conditional-shadow semantics for `const`"): when outer's output
            // is a `const` binding, ALWAYS go through outer.lookup
            // (value-copy), never through the broadcast cell. The
            // const's output buffer may be Value::None (Rule 1
            // None-propagation, e.g. set:'s `const X := "{Y}"` when
            // Y is unbound); outer.lookup applies the two-tier read
            // so None falls through to outer's wired-from-grandparent
            // input slot, giving us the canonical chain-walked
            // value. Cell-attaching the None-valued buffer would
            // defeat that fall-through.
            //
            // Const outputs are effectively-const for the scope's
            // lifetime (evaluation_model.md, "Const Binding
            // Contract") — value-copy is semantically
            // equivalent to cell-attach and avoids the dynamic-cell
            // overhead.
            let outer_is_const =
                outer.output_modifier(&name) == Some(crate::dsl::ast::BindingModifier::CONST);
            // A coordinate is positioned with `put_coordinates`, never copied.
            if inner_idx < child.coord_count() {
                continue;
            }
            // Every copy below is the one binder copy
            // (`bind::copy_from_parent`, input_variance.md §7): the
            // child's slot decides what it accepts.
            use crate::kernel::bind::copy_from_parent;
            if outer_has_slot || outer_is_const {
                // Both conditions force the chain-walking value-copy
                // path (see the const rationale above; an outer input
                // slot likewise reads through outer.lookup so the
                // grandparent fall-through applies).
                if let Some(value) = outer_scope
                    .lookup_declared(&name)
                    .map(DeclaredValue::into_value)
                {
                    copy_from_parent(child, inner_idx, &name, value)
                        .map_err(crate::KernelError::Write)?;
                }
            } else if let Some(cell) = outer.output_cell(&name) {
                // The cell carries the output's values and has the
                // output's type, which the child's slot admits or
                // refuses.
                child
                    .bind_input_cell(&name, cell)
                    .map_err(crate::KernelError::Cell)?;
                attached_names.insert(name.to_string());
            } else if let Some(value) = outer_scope
                .lookup_declared(&name)
                .map(DeclaredValue::into_value)
            {
                copy_from_parent(child, inner_idx, &name, value)
                    .map_err(crate::KernelError::Write)?;
            } else {
                // Registered extern resolver: outer chain has no
                // binding; a host-registered resolver provides one
                // (wire_materialization.md, form 5), asked for the
                // type the input reports. `find_input` returned
                // `Some(inner_idx)` above, so `input_port_type` on
                // the same name is a program-shape invariant; a
                // `None` here means the program is malformed.
                let inner_type = child
                    .input_port_type(&name)
                    .expect("input index resolved but no declared port type");
                if let Some(value) = crate::dsl::factories::resolve_extern(&name, inner_type) {
                    copy_from_parent(child, inner_idx, &name, value)
                        .map_err(crate::KernelError::Write)?;
                }
            }
        }

        // Step 2a — the child's instance of each distributed stream of a
        // scope around it (carried_folds.md §3.12), whose value cells the
        // child's inputs of the folds' names read in place of the
        // parent's.
        crate::kernel::stream::bind_child(child, outer).map_err(crate::KernelError::Cell)?;

        // Step 3 — initialize the child: now that step 2 has written
        // the enclosing scope's values into its inputs, every const is
        // evaluated once and fixed for the child's life (Kernel::init).
        // Before step 4, whose own-coordinate snapshot reads consts.
        child.init()?;

        // Step 4 — scope-coordinates plumbing. Path is now
        // `[own] ++ outer.scope_coordinates()`. Refresh own
        // (extern values may have just been populated above),
        // then prepend outer's frozen path.
        let outer_path = outer.scope_coordinates().to_vec();
        child.extend_scope_coordinates(&outer_path);
        Ok(())
    }

    /// Advance this kernel's broadcast
    /// state: pull every output whose broadcast cell a descendant
    /// asked for, forcing the eval cone to recompute
    /// against current inputs and writing the fresh value
    /// through the cell. Descendant kernels with input slots
    /// cell-attached to these outputs then observe the
    /// current value on their next `read_input` without any
    /// per-fiber-write coordination.
    ///
    /// Intended to run once per cycle on each per-fiber outer
    /// kernel whose outputs are visible to inner scopes. The
    /// alternative — validity-bit + auto-pull-on-stale-read
    /// — would put the trigger fully inside the Polydat engine
    /// (so inner reads transparently fetch fresh values),
    /// but requires the engine to track upstream dependencies
    /// across the cell boundary. This eager-broadcast form
    /// is simpler and lives entirely within the kernel's own
    /// surface: callers ask the kernel to advance its
    /// broadcasts; the kernel does the pulls; cells receive
    /// the values.
    pub(crate) fn advance_broadcasts(&mut self) {
        let program = self.program.clone();
        let n_outputs = program.output_names().len();
        for i in 0..n_outputs {
            if self
                .state
                .core
                .output_asked
                .get(i)
                .is_some_and(|asked| asked.load(std::sync::atomic::Ordering::Acquire))
            {
                let name = program.output_names()[i].to_string();
                // Some workload-level bindings
                // intentionally panic at specific cycles
                // (`testkit_throw_at(cycle, threshold, ...)` for the
                // resume-test fixture). Those panics belong to
                // the per-op evaluation path — the op's wire
                // resolution pulls the same wire and the
                // cascade catches the panic as a per-op error.
                // Here in the eager-broadcast pre-step we
                // suppress panics so the descendant pull path
                // remains the canonical error-handling site.
                let state = &mut self.state;
                let prog = &program;
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    state.pull(prog, &name);
                }));
            }
        }
    }

    /// Carry `cells` forward for this kernel's descendants, replacing
    /// what it carried. The binder writes what the parent had and this
    /// kernel holds no slot for; the compiled engines keep the same
    /// list in their extern table.
    pub(crate) fn replace_transit_cells(&mut self, cells: Vec<SharedCellEntry>) {
        self.transit_cells = cells;
    }

    /// Every shared cell visible at this kernel's scope —
    /// own input slots' attached cells unioned with the
    /// transit cells inherited from ancestors. The typed
    /// `ScopeKernel::shared_cells_in_scope` delegates here.
    ///
    /// Used by `materialize_wiring_from_outer` to compute the parent's
    /// full visible cell set and propagate it to the child.
    /// Public for the typed surface; semantics are the same
    /// as the typed accessor.
    pub(crate) fn shared_cells_in_scope(&self) -> Vec<SharedCellEntry> {
        let mut by_name: std::collections::HashMap<String, SharedCellEntry> =
            std::collections::HashMap::new();
        for entry in &self.transit_cells {
            by_name.insert(entry.name.clone(), entry.clone());
        }
        for name in self.program.input_names() {
            let Some(idx) = self.program.find_input(&name) else {
                continue;
            };
            let Some(cell) = self.state.shared_cell(idx) else {
                continue;
            };
            // The entry's type is the cell's own, whatever type this
            // kernel's slot for the name has.
            by_name.insert(name.clone(), SharedCellEntry { name, cell });
        }
        by_name.into_values().collect()
    }

    /// Construct a per-iteration kernel: clone `canonical`'s
    /// program, bind it to `parent`'s scope, and pre-load every
    /// `(var, value)` binding into the corresponding input slot.
    ///
    /// # Cache-and-rehydrate pattern
    ///
    /// `for_iteration` is the public entry point for the
    /// **cache-and-rehydrate pattern** a host builds on:
    /// compile a scope's program **once**, then hydrate many
    /// per-instance kernels from it — one per iteration tuple,
    /// per fiber, per scenario-tree visit. The program is
    /// immutable substance (the `Arc<PolydatProgram>`); each
    /// hydrated kernel carries its own state (the input slot
    /// values for this iteration).
    ///
    /// The pattern's three load-bearing properties:
    ///
    /// 1. **Compile cost amortizes.** Polydat source → typed program
    ///    is paid once per canonical scope, not per iteration
    ///    or per fiber. The compiled `Arc<PolydatProgram>` is shared
    ///    via clone (cheap — refcount bump).
    /// 2. **Each hydrated kernel is independent.** Per-fiber
    ///    state means no synchronization between fibers running
    ///    the same iteration in parallel. Each `for_iteration`
    ///    call produces a fresh kernel with its own input
    ///    slots, output cells, and write-through bindings.
    /// 3. **Parent-chain wiring is uniform.** Every hydrated
    ///    kernel runs through the parent's
    ///    `materialize_subscope` (and downstream
    ///    `materialize_wiring_from_outer`) so cell propagation,
    ///    shared-cell attach, and the read invariant
    ///    (wire_materialization.md) are byte-identical to any
    ///    other parent → child path.
    ///
    /// # When to use this
    ///
    /// - **Per-iteration kernel construction** in scope
    ///   walkers and pre-map walkers. The runtime dispatcher
    ///   uses it before descending into a comprehension
    ///   iteration's children; the pre-map walker uses it so
    ///   nested `for_each` clauses with outer-iter-var
    ///   interpolation (`vec_{profile}`) resolve at pre-map
    ///   time.
    ///
    /// # Why one entry point
    ///
    /// Owning the recipe here ensures both consumers (runtime
    /// dispatcher + pre-map walker) produce identical kernels
    /// for identical inputs, rather than each site composing
    /// `from_program` → `materialize_wiring_from_outer` →
    /// `set_input` on its own and drifting.
    ///
    /// # See also
    ///
    /// - `Self::from_program` (internal) — the
    ///   build-fresh-state primitive `for_iteration` composes
    ///   with parent-chain wiring.
    /// - [`crate::kernel::propagate_inputs`] — the kernel-chain
    ///   operation that extends cascade-extern values into a
    ///   subkernel (called once after `for_iteration` from each
    ///   scope walker so multi-level cascades reach the
    ///   grandchild).
    ///
    /// `parent` is a kernel of any engine; the iteration's kernel is an
    /// interpreter kernel over `canonical`'s program.
    ///
    /// # Errors
    ///
    /// The binding's error, as [`crate::kernel::bind_under`] fails: a
    /// binding whose name the child does not declare
    /// (`WriteError::UnknownWire`), a value its input refuses, a copy
    /// from the parent the child's input refuses
    /// (`WriteError::FromParent`, `OutOfRange`), or a const that fails
    /// at initialization (`KernelError::ConstInit`).
    pub fn for_iteration(
        canonical: &Arc<PolydatKernel>,
        parent: &dyn crate::kernel::Kernel,
        bindings: &[(String, Value)],
    ) -> Result<Arc<PolydatKernel>, crate::KernelError> {
        // Routes through the parent's typed materialization
        // primitive so cell propagation is uniform with every
        // other parent → child path.
        Self::materialize_subscope(parent, canonical.program().clone(), bindings).map(Arc::new)
    }

    /// Recompute this kernel's *own* scope coordinates from
    /// the current state and overwrite [`Self::scope_coords`]
    /// with `[own]`. Used at construction time and at the start
    /// of [`Self::materialize_wiring_from_outer`] before extending with the
    /// outer chain. Internal — callers want
    /// [`Self::scope_coordinates`].
    fn refresh_scope_coordinates(&mut self) {
        let own = self.compute_own_coordinates();
        self.scope_coords.clear();
        if !own.is_empty() {
            self.scope_coords.push(own);
        }
    }

    /// Compute the iteration coordinates this scope owns —
    /// every input slot tagged `IterationExtern` whose name
    /// isn't marked inherited in the program. Values come
    /// from the live state, each read as its declared type reads
    /// it ([`DeclaredValue::into_untyped`]): an `f32` or `f16` is
    /// the `f64` holding its number. Empty for non-comprehension
    /// scopes (workload root, scenario lists, individual
    /// phases).
    fn compute_own_coordinates(&self) -> super::ScopeCoord {
        use crate::kernel::InputKind;
        let mut vars = indexmap::IndexMap::new();
        for (idx, name) in self.program.input_names().into_iter().enumerate() {
            let kind = self.program.input_kind(idx);
            if kind != Some(InputKind::IterationExtern) {
                continue;
            }
            if self.program.is_inherited(&name) {
                continue;
            }
            // Use `lookup` (two-tier: const buffer first, input
            // slot second) rather than reading the input slot
            // directly. The conditional-shadow `const NAME :=
            // <expr>` pattern (none_semantics.md) makes NAME both an
            // input slot (wired with the outer scope's binding —
            // typically a workload-param default) AND a const
            // output (the iter-shadow result). The own-coordinate
            // should report the AUTHORITATIVE value the scope
            // publishes, which is the const buffer when present.
            // Reading the input slot directly would report the
            // wired-in default, masking the per-iter shadow value
            // in activity labels / scope-coord display paths.
            //
            // A coordinate is held as an untyped reader reads it
            // (type_system.md §2.3): every reader of the snapshot
            // (`format_scope_coordinate_path`, a host reading
            // `ScopeCoord::vars`) has the value alone, so an `f32` or
            // `f16` is decoded here to the `f64` holding its number
            // rather than kept as its bit pattern.
            let Some(value) = self
                .scope_lookup_declared(&name)
                .map(DeclaredValue::into_untyped)
            else {
                continue;
            };
            if matches!(value, Value::None) {
                continue;
            }
            vars.insert(name, value);
        }
        super::ScopeCoord { vars }
    }

    /// The leaf-first scope coordinate path — see the
    /// scope model design document (`docs/design/scope_model.md`) for the formal
    /// definition. Always reflects the current binding state:
    /// after `Self::materialize_wiring_from_outer` the path includes the
    /// outer kernel's full chain; for root scopes the path is
    /// just this kernel's own coords (or empty).
    pub(crate) fn scope_path(&self) -> &[super::ScopeCoord] {
        &self.scope_coords
    }

    /// Refresh this kernel's own coordinates and append `outer`'s
    /// path, giving `[own] ++ outer`. What the binder does once the
    /// child's inputs are in, so the own-coord snapshot sees them.
    pub(crate) fn extend_scope_path(&mut self, outer: &[super::ScopeCoord]) {
        self.refresh_scope_coordinates();
        self.scope_coords.extend_from_slice(outer);
    }

    // There is no scope-exit copy of `shared` values: they live in
    // SharedCell-backed input slots, and writes from inner kernels
    // flow through the cell's Mutex (scope_model.md §6).

    /// Extract the scope values that were set via `materialize_wiring_from_outer`.
    /// Returns `[(name, value)]` for inputs that are not at their
    /// default. Used by `OpBuilder` to inject the same values into
    /// every fiber's state, including per-op-template kernels
    /// whose input layout differs from this kernel's. The name-
    /// keyed shape is the cross-kernel-safe contract: an index
    /// captured against this kernel's layout is meaningless when
    /// applied to a kernel synthesised from a different source
    /// (different extern declaration order, lazy-cascade omissions,
    /// etc.). Naming the binding makes the cross-scope write
    /// unambiguous — a missing name on the target program is a
    /// no-op rather than a silently mis-routed write.
    ///
    /// A const's slot is left out: only initialization writes it, and
    /// each kernel the values are written into initializes its own
    /// consts from them.
    pub fn scope_values(&self) -> Vec<(String, Value)> {
        let mut values = Vec::new();
        for (i, name) in self.program.input_names().into_iter().enumerate() {
            if self.program.input_kind(i) == Some(crate::kernel::InputKind::Const) {
                continue;
            }
            let val = self.state.get_input(i);
            if !matches!(val, Value::None) {
                values.push((name, val.clone()));
            }
        }
        values
    }
}

#[cfg(test)]
mod scope_values_tests {
    /// A scope's values are what a host writes into other kernels, so a
    /// const's slot, which only initialization writes, is not among
    /// them; the extern it reads is.
    #[test]
    fn scope_values_leave_out_const_slots() {
        let k = crate::dsl::compile::compile_interpreter(
            "extern tag: str = \"t1\"\nconst label := \"x_{tag}\"\n",
            &crate::dsl::compile::CompileOptions::default(),
        )
        .unwrap();
        let names: Vec<String> = k.scope_values().into_iter().map(|(n, _)| n).collect();
        assert!(names.iter().any(|n| n == "tag"), "{names:?}");
        assert!(
            !names.iter().any(|n| n.starts_with("__const_")),
            "{names:?}"
        );
    }
}

#[cfg(test)]
mod type_stability_tests {
    use super::*;
    use crate::ast::PortType;

    /// scope_model.md §6.1 — the write-through boundary:
    /// matching types pass untouched, the catalog heals lossless
    /// widening (U64 → F64 slot), and an unhealable mismatch (F64
    /// into a U64 cell) errors AT THE WRITE with
    /// the cell name, both types, and the narrowing-cast guidance.
    #[test]
    fn write_through_boundary_matches_widens_and_rejects() {
        // Match: passes through untouched.
        let v = check_write_through_type("m", "__write_m", PortType::U64, Value::U64(7))
            .expect("matching type passes");
        assert_eq!(v.as_u64(), 7);

        // Widening: U64 value into an F64 cell heals via the catalog.
        let v = check_write_through_type("m", "__write_m", PortType::F64, Value::U64(900))
            .expect("u64→f64 widens");
        assert_eq!(v.as_f64(), 900.0);

        // None sentinel passes (none_semantics.md Rule 1 handles it).
        let v = check_write_through_type("m", "__write_m", PortType::U64, Value::None)
            .expect("None passes through");
        assert!(matches!(v, Value::None));

        // A carrier is a stored form of a narrow cell's type and passes
        // where it fits, under the type's carrier: a `u64` for a `u8`, an
        // `i64` for an `i16`, as they are, and `u64` storage for a signed
        // cell as the `i64` with its bits.
        for (declared, value, held) in [
            (PortType::U8, Value::U64(255), Value::U64(255)),
            (PortType::I16, Value::I64(-32768), Value::I64(-32768)),
            (
                PortType::F32,
                Value::U64(u64::from(1.5f32.to_bits())),
                Value::U64(u64::from(1.5f32.to_bits())),
            ),
            (PortType::I64, Value::U64(7), Value::I64(7)),
            (PortType::I64, Value::U64(u64::MAX), Value::I64(-1)),
        ] {
            let v = check_write_through_type("m", "__write_m", declared, value)
                .unwrap_or_else(|e| panic!("{declared}: {e}"));
            assert_eq!(v, held, "{declared}: passes under its carrier");
        }

        // One outside the narrow type's range is the typed write's
        // refusal, holding the value; nothing is wrapped.
        let err = check_write_through_type("m", "__write_m", PortType::U8, Value::U64(256))
            .expect_err("256 is no u8");
        assert_eq!(
            err,
            crate::kernel::WriteThroughError::Write {
                cell: "m".into(),
                error: crate::kernel::WriteError::OutOfRange {
                    slot: "m".into(),
                    expected: PortType::U8,
                    value: crate::kernel::RefusedValue::Integer(256),
                },
            }
        );
        assert!(
            err.to_string().contains("value 256 exceeds u8::MAX (255)"),
            "{err}"
        );

        // A carrier of another kind is not a stored form: an `i64` into
        // a `u64` cell, or an `f64` into an `f32` one.
        for (declared, value) in [
            (PortType::U64, Value::I64(-1)),
            (PortType::F32, Value::F64(1.5)),
            (PortType::U8, Value::F64(1.0)),
        ] {
            let err = check_write_through_type("m", "__write_m", declared, value.clone())
                .expect_err("another kind");
            assert!(
                matches!(
                    &err,
                    crate::kernel::WriteThroughError::CellType { declared: d, got, .. }
                        if *d == declared && Some(*got) == value.port_type()
                ),
                "{declared}: {err:?}"
            );
        }

        // Narrowing: F64 into a U64 cell is an error at the write,
        // naming everything the author needs.
        let err = check_write_through_type(
            "measured",
            "__write_measured",
            PortType::U64,
            Value::F64(900.0),
        )
        .expect_err("f64→u64 narrowing must be rejected");
        // The error holds the facts, and its text carries them.
        assert_eq!(
            err,
            crate::kernel::WriteThroughError::CellType {
                cell: "measured".into(),
                source: "__write_measured".into(),
                declared: PortType::U64,
                got: PortType::F64,
                value: Value::F64(900.0).to_display_string(),
            }
        );
        let err = err.to_string();
        assert!(err.contains("measured"), "names the cell: {err}");
        assert!(
            err.contains("U64") && err.contains("F64"),
            "names both types: {err}"
        );
        assert!(
            err.contains("trunc_u64"),
            "points at the explicit cast: {err}"
        );
    }
}

/// The raw state's writes, which skip the typed write rule: what the
/// crate's own passes may do and a host cannot, since `state()` is
/// crate-private. Each test writes through the raw state what no typed
/// write would accept, to show what the engine does with it.
#[cfg(test)]
mod raw_state_tests {
    use crate::ast::{PortType, Value};
    use crate::dsl::compile::{CompileOptions, compile_interpreter};
    use crate::kernel::Kernel;

    /// A value of another type written raw into a slot reaches the node
    /// that reads it, and the node's panic is re-raised enriched with
    /// the binding the node computes and its function, the program's
    /// context and the inputs (engines.md §3.4).
    #[test]
    fn type_mismatch_panic_carries_node_and_output_context() {
        let options = CompileOptions::default().context("test_workload");
        let mut k = compile_interpreter(
            "extern x: u64\n\
             doubled := mul(x, 2)\n",
            &options,
        )
        .expect("compile");
        let idx = k.program().find_input("x").unwrap();
        k.state().set_input(idx, Value::Str("oops".into()));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            k.pull_ref("doubled");
        }));
        let err = result.expect_err("pull should panic on type mismatch");
        let msg = err
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| err.downcast_ref::<&'static str>().map(|s| (*s).to_string()))
            .expect("panic payload should be a String");
        assert!(
            msg.contains("expected U64"),
            "missing original panic body in: {msg}"
        );
        assert!(
            msg.contains("↳ in 'doubled' (mul) while evaluating"),
            "missing the binding and its node in enriched message: {msg}"
        );
        assert!(
            msg.contains("test_workload"),
            "missing program context in enriched message: {msg}"
        );
        assert!(
            msg.contains("\"oops\""),
            "missing input snapshot in enriched message: {msg}"
        );
        // No source location of polydat's own: native code that fails
        // in an inline check has none to name, so no engine names one
        // (engines.md §3.4).
        assert!(
            !msg.contains("panicked at") && !msg.contains(".rs:"),
            "a source location in the enriched message: {msg}"
        );
    }

    /// The raw state writes a slot's own register with no check, and a
    /// cell is not its own: a raw write of a value the cell's type
    /// refuses does not reach the cell.
    #[test]
    fn a_raw_state_write_does_not_reach_a_cell_past_its_type() {
        let start = crate::compile::assembly::boundary_adapter(PortType::U64, PortType::U8)
            .expect("the catalog converts u64 to u8")
            .meta()
            .name
            .clone();
        let mut k = crate::dsl::compile::compile_interpreter(
            &format!("input cycle: u64\nshared t := {start}(7)\n"),
            &crate::dsl::compile::CompileOptions::default(),
        )
        .expect("builds");
        Kernel::init(&mut k).expect("initializes");
        let cell = Kernel::shared_cells(&k)[0].cell.clone();
        assert_eq!(cell.port_type(), PortType::U8);
        let before = cell.snapshot();
        let idx = k.program().find_input("t").expect("t");
        k.state().set_input(idx, Value::U64(200));
        assert_eq!(
            cell.snapshot(),
            crate::kernel::CellSnapshot {
                value: Value::U64(200),
                revision: before.revision + 1
            }
        );
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            k.state().set_input(idx, Value::U64(256));
        }));
        let text = refused
            .expect_err("a raw write past the cell's type")
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default();
        assert!(text.contains("256 exceeds u8::MAX"), "{text}");
        assert_eq!(
            cell.snapshot(),
            crate::kernel::CellSnapshot {
                value: Value::U64(200),
                revision: before.revision + 1
            }
        );
    }
}

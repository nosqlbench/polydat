// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Extern on the compiled engines.
//!
//! An `extern` is a typed input slot with a default that a host may
//! overwrite. The interpreter keeps it as a `Value` in the state; the
//! compiled engines keep every input in the flat slot buffer, so an
//! extern needs a slot, an encoding of its value into that slot, and a
//! way for the host to change it. This module is that plumbing, shared
//! by the closure, hybrid, and native kernels:
//!
//! - **Layout.** Every input beyond the coordinates owns its slots in
//!   the buffer, after the coordinates, at the width its port type
//!   names. A `Ref2`-kind extern (a string, a byte string, JSON, an
//!   extension value, a handle) owns two slots: the pair into the
//!   value it stores. A two-slot immediate (a 128-bit integer or a
//!   register word) owns two slots too: its limbs, low word first, as
//!   a register coordinate's are.
//! - **Writing through.** Every write of an extern reaches the buffer
//!   at once: a carrier (u64, i64, f64, bool) as its bits, a two-slot
//!   immediate as its two limbs, a `Ref2`
//!   kind (a string, a byte string, JSON, an extension value, a
//!   handle) as a `(ptr, len)` pair into the value the extern stores,
//!   which stands until the host writes the extern again (axioms S3,
//!   S4). Nothing is rewritten on any other occasion: an extern is an
//!   input, and its slot stands until it is set.
//! - **Setting.** `set` type-checks the value against the declared
//!   port type, stores it, and writes it through; the kernel that owns
//!   the buffer marks the slot's dependents dirty.
//! - **Cells.** A `shared` binding's slot is bound to a `SharedCell`
//!   (engines.md §3.6), the same cell type the interpreter
//!   attaches: the cell is the register. `set` publishes through it,
//!   every run and every pull refresh the slot from it when its
//!   revision moved, and a host attaches one kernel's cell to another
//!   through the `Kernel` trait so both read and write one register.

use std::collections::HashMap;

use crate::ast::SlotShape;
use crate::ast::{PortType, Value};
use crate::kernel::InputDef;
use crate::kernel::WriteError;

/// One extern input of a compiled kernel.
#[derive(Clone)]
pub(crate) struct ExternSlot {
    pub name: String,
    /// First buffer slot: one slot for a carrier, two for a two-slot
    /// immediate's limbs or a `Ref2` kind's pair.
    pub slot: usize,
    pub ty: PortType,
    /// The type the slot reports: `ty`, or for a converted input the type
    /// its readers see, where `ty` is `Dyn` (input_variance.md §5).
    pub reported: PortType,
    /// The current value: the declared default until the host sets it.
    /// A `Ref2` kind's pair points into this value, so it is written
    /// only through `set_slot`, which republishes the pair.
    pub value: Value,
    /// The declared default, what a kernel created from the program
    /// starts with.
    pub default: Value,
    /// The shared cell a `shared` binding's slot is bound to, or the
    /// cell a binder bound an extern's slot to. Set only through
    /// [`Self::bind`], which keeps `writes` with it.
    pub cell: Option<crate::kernel::SharedCell>,
    /// The slot is a `shared` binding's: the only kind a host attaches
    /// a cell to and a created kernel gives a cell of its own. A plain
    /// extern a binder bound to a parent's cell is not one.
    pub shared: bool,
    /// The type a write to the slot is held to: `ty`, or the type of
    /// the cell the slot is bound to, which is the register's. A cell's
    /// type is `ty` or one whose every value a `ty` slot reads
    /// (`WriteError::check_cell`), so the one check against it holds a
    /// written value to both.
    ///
    /// `None` when the slot is bound to a broadcast cell, which only the
    /// kernel that made it writes: every write is refused
    /// (`WriteError::ReadOnly`). Decided when the cell is bound
    /// ([`Self::bind`]), so a write asks the cell nothing.
    pub writes: Option<PortType>,
    /// The cell revision the slot last took its value from.
    pub seen: Option<u64>,
    /// The slot holds a `const` binding's value, which only
    /// initialization writes.
    pub is_const: bool,
    /// Only initialization reads the slot, from Rust: a const's slot, a
    /// const's fallback input, or a `shared` register with a computed
    /// start that nothing has seeded yet. Native code reads the rest,
    /// so only the rest count toward `Externs::unset_read`.
    pub init_only: bool,
    /// The slot is a `shared` register with a computed start. It is
    /// `init_only` until a write or a cell refresh seeds it, and from
    /// then on counts as any extern native code reads.
    pub register_start: bool,
}

impl ExternSlot {
    /// The value the slot holds now: a cell-bound slot's is the cell's,
    /// since the slot keeps only the copy its last refresh took, which a
    /// pull makes; another slot's is its own register.
    fn current(&self) -> Value {
        match &self.cell {
            Some(cell) => cell.snapshot().value,
            None => self.value.clone(),
        }
    }

    /// Make `cell` the slot's register: writes are held to the cell's
    /// type from now on, or refused for a broadcast cell, and the next
    /// refresh takes its value.
    fn bind(&mut self, cell: crate::kernel::SharedCell) {
        self.writes = cell.writes();
        self.cell = Some(cell);
        self.seen = None;
    }

    /// Whether a step may read the slot: every slot but a const's
    /// fallback input, which only initialization reads, from Rust (the
    /// const's readers read its own slot). A const's slot is read, and
    /// holds `None` after initialization when the const's value is
    /// `None`; so is a `shared` register's.
    #[inline]
    fn stepped(&self) -> bool {
        !self.init_only || self.is_const || self.register_start
    }

    /// Whether the slot counts toward `Externs::unset_read`.
    #[inline]
    fn counted_unset(&self) -> bool {
        !self.init_only && matches!(self.value, Value::None)
    }

    /// The register has a value from a write or a published cell:
    /// native code reads it from now on.
    #[inline]
    fn seeded(&mut self) {
        if self.register_start {
            self.init_only = false;
        }
    }
}

/// Whether only initialization reads the extern `name`: a const's slot
/// or a const's fallback input.
fn init_only(name: &str, is_const: bool, inits: &[crate::kernel::ConstInit]) -> bool {
    is_const
        || inits
            .iter()
            .any(|c| c.slot == name || c.fallback.as_deref() == Some(name))
}

/// Whether the extern `name` is a `shared` register with a computed
/// start.
fn register_start(name: &str, inits: &[crate::kernel::ConstInit]) -> bool {
    inits.iter().any(|c| c.register && c.slot == name)
}

/// Per input of a program, whether it is an extern native code reads
/// that a host can leave with no value: the rule of
/// [`Externs::unset_read_slots`], by input index, for an engine that
/// fuses before it has an extern set.
#[cfg(feature = "jit")]
pub(crate) fn unset_read_inputs(
    input_defs: &[InputDef],
    coord_count: usize,
    inits: &[crate::kernel::ConstInit],
) -> Vec<bool> {
    input_defs
        .iter()
        .enumerate()
        .map(|(i, def)| {
            let is_const = def.kind == crate::kernel::InputKind::Const;
            i >= coord_count
                && (!init_only(&def.name, is_const, inits) || register_start(&def.name, inits))
        })
        .collect()
}

/// The parts of an extern set that only a *composed* program uses:
/// what a binder asks of a parent, and the cells a descendant reads
/// through. A program nobody built a subscope under carries all three
/// empty.
///
/// Behind one pointer because `Externs` is embedded **by value** in all
/// three compiled cores (`KernelCore`, `HybridCore`, `JitCore`): inline,
/// the three cost about a hundred bytes of every core, and `Externs`
/// measures 328 bytes unboxed against 224 boxed.
///
/// The indirection keeps cold data apart from hot data; it is not a
/// speedup on its own. On `engine_ladder`, the boxed and unboxed forms
/// differ by less than the `p1_interpreter` canary's noise on every
/// native rung. Growing `Externs` by value does cost: about forty bytes
/// more, with a rare cell-refresh path inline beside it, measured about
/// 5% slower on the `p3_native_dyn` rung in paired rounds. That is why
/// the per-input origins live here, the coordinate counts are `u32`,
/// and the refresh work is out of line. Put what is not read per cycle
/// in here, not beside it.
#[derive(Default)]
struct ScopeCells {
    /// The binding modifiers of the named outputs, so a compiled
    /// kernel can answer what a binder asks of a parent without
    /// keeping a `PolydatProgram` to ask.
    output_modifiers: HashMap<String, crate::dsl::ast::BindingModifier>,
    /// Cells carried forward for a descendant, held by no slot of this
    /// kernel's own: the interpreter's transit, on the compiled side.
    transit_cells: Vec<crate::kernel::SharedCellEntry>,
    /// The program's state constants fixed only at initialization
    /// (polydat_grammar.md §8), which every kernel of it sets when it is
    /// initialized.
    late: Option<crate::kernel::late::LateState>,
    /// The kernel's streams and carried folds (carried_folds.md §2.4):
    /// the program's definitions and this state's data, which a clone
    /// copies; `None` for a program that declares none.
    streams: Option<Box<crate::kernel::stream::StreamsState>>,
    /// Keyed by output slot, the broadcast cell a descendant asked for,
    /// made on the first ask and not before (cross_fiber_invalidation.md
    /// §3.1, "compiled kernels, broadcast outputs").
    output_cells: std::sync::Mutex<Vec<Option<crate::kernel::SharedCell>>>,
    /// The Rule 2 write-throughs this kernel commits, as
    /// `(export_name, source_output)`: what a scope module hands the
    /// kernels it instantiates (native_scope_trees.md §3).
    write_throughs: Vec<(String, String)>,
    /// Per input, how its type was established (input_variance.md §3):
    /// read by `input_type_origin`, never per cycle.
    origins: Vec<crate::kernel::TypeOrigin>,
    /// The `const` bindings a kernel initializes, in dependency order.
    const_inits: Vec<crate::kernel::ConstInit>,
    /// The outputs whose value is fixed for a kernel's life: consts and
    /// values folded at build. `folded_value` answers only for these.
    fixed_outputs: std::collections::HashSet<String>,
    /// The outputs the program re-exports for its descendants without
    /// owning them, sorted: marked by the subscope builder, part of the
    /// canonical hash (scope_model.md §8).
    inherited_outputs: Vec<String>,
    /// Per coordinate, by input index: the buffer slot of its value
    /// (of its low limb, for a register word, whose high limb is the
    /// next slot) and the type it was declared with, `u64` or a
    /// register type. Read when a reference is resolved and when a
    /// coordinate's value is reported, never per cycle.
    coordinate_layout: Vec<(u32, PortType)>,
}

/// The extern inputs of one compiled kernel.
#[derive(Default)]
pub(crate) struct Externs {
    slots: Vec<ExternSlot>,
    /// The indices into `slots` of the slots bound to a cell, ascending:
    /// what a read's check for a published cell walks, so an extern no
    /// cell is bound to costs that check nothing.
    celled: Vec<u32>,
    by_name: HashMap<String, usize>,
    /// Every input by name, the coordinates first, as the interpreter
    /// program lists them.
    input_names: Vec<String>,
    /// How many inputs are coordinates (they come first).
    coordinates: u32,
    /// How many buffer slots the coordinates occupy, from slot 0: what
    /// `put_coordinates` writes, a word per slot.
    coordinate_slots: u32,
    /// How many externs that native code reads have no value: kept
    /// current by every write and cell refresh, so a pure native run
    /// checks this one count rather than scanning the externs.
    unset_read: u32,
    /// Per input index, the extern slot it names; `None` for a
    /// coordinate. The index-keyed set (`set_input_at`,
    /// runtime_model.md §6).
    by_index: Vec<Option<usize>>,
    /// Every named output in declaration order, as the interpreter
    /// program lists them.
    output_names: Vec<String>,
    /// The outputs the kernel lists ([`ListedOutputs`](crate::compile::assembly::ListedOutputs)).
    listed_outputs: crate::compile::assembly::ListedOutputs,
    /// How the engine placed the program
    /// ([`Kernel::regions`](crate::Kernel::regions)). Shared: it is the
    /// same for every kernel of a program.
    regions: std::sync::Arc<crate::EngineRegions>,
    /// The dataset forms each named output can depend on. Shared: it
    /// is the same for every kernel of a program.
    dataset_sources:
        std::sync::Arc<std::collections::HashMap<String, crate::kernel::DatasetSources>>,
    /// The cursors the program declares (engines.md §3.5):
    /// each is an `Ext` extern plus six scalar ones, and its schema
    /// carries the partitions the compiler resolved at build.
    cursors: Vec<crate::iteration::source::SourceSchema>,
    /// What only a composed program uses, behind one pointer
    /// ([`ScopeCells`]).
    scope: Box<ScopeCells>,
    /// This kernel's intent-dirty word, shared by the cells it seeds
    /// (cross_fiber_invalidation.md §3.1).
    intent: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// The next bit of `intent` to give a cell.
    next_bit: std::sync::atomic::AtomicU8,
    /// Whether a descendant has asked for a broadcast cell: the one
    /// lock-free check every pull makes before publishing. A clone is a
    /// new state with no descendant, so it starts false.
    broadcasting: std::sync::atomic::AtomicBool,
    /// Slots whose value a cell refresh changed, for the kernel to mark
    /// dirty; drained after every refresh.
    changed: Vec<usize>,
    /// The compile ledger of the tree this kernel's program belongs
    /// to, recorded in at build: what the compiled engines keep of
    /// the program tree's identity.
    ledger: std::sync::Arc<crate::kernel::CompileLedger>,
    /// The resource scope of the tree this kernel's program belongs to,
    /// shared by every clone.
    resources: crate::resource::ResourceScope,
    /// The digest of the graph the compiler resolved for this kernel's
    /// program, before the engine lowered it: the graph part of the
    /// program's canonical hash.
    graph_identity: [u8; 32],
}

/// Everything a clone carries but the broadcast cells, which it does
/// not: a clone is a new state of the same program (engines.md §3.5),
/// and a new state has no descendant bound to it. Sharing them would
/// have two states publishing into one register, so a descendant of
/// the original would read whichever pulled last.
///
/// The `shared` slots' cells are a different matter and are shared, as
/// they were before: a `shared` binding *is* one register, and
/// `reset_to_program` is what gives a kernel cells of its own.
impl Clone for Externs {
    fn clone(&self) -> Self {
        Self {
            slots: self.slots.clone(),
            celled: self.celled.clone(),
            by_name: self.by_name.clone(),
            input_names: self.input_names.clone(),
            coordinates: self.coordinates,
            coordinate_slots: self.coordinate_slots,
            unset_read: self.unset_read,
            by_index: self.by_index.clone(),
            output_names: self.output_names.clone(),
            listed_outputs: self.listed_outputs.clone(),
            regions: self.regions.clone(),
            dataset_sources: self.dataset_sources.clone(),
            cursors: self.cursors.clone(),
            scope: Box::new(ScopeCells {
                output_modifiers: self.scope.output_modifiers.clone(),
                transit_cells: self.scope.transit_cells.clone(),
                late: self.scope.late.clone(),
                streams: self.scope.streams.clone(),
                output_cells: std::sync::Mutex::new(Vec::new()),
                write_throughs: self.scope.write_throughs.clone(),
                origins: self.scope.origins.clone(),
                const_inits: self.scope.const_inits.clone(),
                fixed_outputs: self.scope.fixed_outputs.clone(),
                inherited_outputs: self.scope.inherited_outputs.clone(),
                coordinate_layout: self.scope.coordinate_layout.clone(),
            }),
            intent: self.intent.clone(),
            next_bit: std::sync::atomic::AtomicU8::new(
                self.next_bit.load(std::sync::atomic::Ordering::Relaxed),
            ),
            broadcasting: std::sync::atomic::AtomicBool::new(false),
            changed: self.changed.clone(),
            ledger: self.ledger.clone(),
            resources: self.resources.clone(),
            graph_identity: self.graph_identity,
        }
    }
}

impl Externs {
    /// The externs among `input_defs` (every input after the first
    /// `coord_count`), each at the slot `input_starts` gives it: one
    /// slot for a carrier, two for a two-slot immediate's limbs or a
    /// `Ref2` kind's pair.
    pub(crate) fn new(
        input_defs: &[InputDef],
        coord_count: usize,
        input_starts: &[usize],
        cursors: &[crate::iteration::source::SourceSchema],
        shared: &[&str],
        ledger: std::sync::Arc<crate::kernel::CompileLedger>,
    ) -> Result<Self, String> {
        let mut slots = Vec::new();
        let mut by_name = HashMap::new();
        let mut by_index = vec![None; input_defs.len()];
        for (i, def) in input_defs.iter().enumerate().skip(coord_count) {
            by_name.insert(def.name.clone(), slots.len());
            by_index[i] = Some(slots.len());
            slots.push(ExternSlot {
                name: def.name.clone(),
                slot: input_starts[i],
                ty: def.port_type,
                reported: def.converts_to.unwrap_or(def.port_type),
                value: def.default.clone(),
                default: def.default.clone(),
                cell: None,
                shared: false,
                writes: Some(def.port_type),
                seen: None,
                is_const: def.kind == crate::kernel::InputKind::Const,
                init_only: def.kind == crate::kernel::InputKind::Const,
                register_start: false,
            });
        }
        let mut externs = Self {
            slots,
            celled: Vec::new(),
            by_name,
            scope: Box::default(),
            input_names: input_defs.iter().map(|d| d.name.clone()).collect(),
            coordinates: coord_count as u32,
            coordinate_slots: input_defs
                .iter()
                .take(coord_count)
                .map(|d| crate::ast::SlotShape::slot_width(&d.port_type))
                .sum::<usize>() as u32,
            unset_read: 0,
            by_index,
            output_names: Vec::new(),
            listed_outputs: std::sync::Arc::from([]),
            regions: Default::default(),
            dataset_sources: Default::default(),
            cursors: cursors.to_vec(),
            intent: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            next_bit: std::sync::atomic::AtomicU8::new(0),
            broadcasting: std::sync::atomic::AtomicBool::new(false),
            changed: Vec::new(),
            ledger,
            resources: crate::resource::ResourceScope::new(),
            graph_identity: [0; 32],
        };
        externs.scope.origins = input_defs.iter().map(|d| d.type_origin).collect();
        externs.scope.coordinate_layout = input_defs
            .iter()
            .zip(input_starts)
            .take(coord_count)
            .map(|(d, &start)| (start as u32, d.port_type))
            .collect();
        for name in shared {
            if let Some(&i) = externs.by_name.get(*name) {
                // The cell has the type of the binding's slot, and
                // starts at the binding's default, which the build held
                // to that type (`AssemblyError::InputDefault`).
                let s = &externs.slots[i];
                let cell = externs.new_cell(s.ty, s.value.clone());
                let revision = cell.revision();
                externs.slots[i].shared = true;
                externs.bind_at(i, cell);
                externs.slots[i].seen = Some(revision);
            }
        }
        externs.recount_unset();
        // One compiled program of the tree, whichever engine it is on.
        externs.ledger.record();
        Ok(externs)
    }

    /// No externs, and `coordinates` coordinates: a kernel assembled
    /// from steps directly rather than from a program's inputs.
    #[cfg(feature = "jit")]
    pub(crate) fn coordinates_only(coordinates: usize) -> Self {
        let mut externs = Self {
            coordinates: coordinates as u32,
            coordinate_slots: coordinates as u32,
            ..Self::default()
        };
        externs.scope.coordinate_layout = (0..coordinates as u32)
            .map(|slot| (slot, PortType::U64))
            .collect();
        externs
    }

    /// How many buffer slots the coordinates occupy, from slot 0: the
    /// words `put_coordinates` writes, one for a `u64` coordinate and two
    /// for a register coordinate. Not the core's `coord_count`, which
    /// spans every input's slots, externs included.
    #[inline]
    pub(crate) fn coordinate_slots(&self) -> usize {
        self.coordinate_slots as usize
    }

    /// The value of the coordinate at input `index`, read from the
    /// words `word` gives for its buffer slots: a `U64` for a `u64`
    /// coordinate, and for a register coordinate the `Reg128` of its
    /// two limbs under the lane view it was declared with. `None` when
    /// `index` is not a coordinate's.
    pub(crate) fn coordinate_value(
        &self,
        index: usize,
        word: impl Fn(usize) -> u64,
    ) -> Option<Value> {
        let &(slot, ty) = self.scope.coordinate_layout.get(index)?;
        let slot = slot as usize;
        Some(match crate::ast::RegLanes::of(ty) {
            Some(lanes) => Value::Reg128(crate::ast::Bits128([word(slot), word(slot + 1)]), lanes),
            None => Value::U64(word(slot)),
        })
    }

    /// The compile ledger of the tree this kernel's program belongs to.
    pub(crate) fn ledger(&self) -> &std::sync::Arc<crate::kernel::CompileLedger> {
        &self.ledger
    }

    /// The resource scope of the tree this kernel's program belongs to.
    pub(crate) fn resources(&self) -> &crate::resource::ResourceScope {
        &self.resources
    }

    /// Record the resource scope of the tree this kernel's program
    /// belongs to, once, at build.
    pub(crate) fn set_resources(&mut self, resources: crate::resource::ResourceScope) {
        self.resources = resources;
    }

    /// The graph digest of this kernel's program.
    pub(crate) fn graph_identity(&self) -> [u8; 32] {
        self.graph_identity
    }

    /// Record the graph digest of this kernel's program, once, at build.
    pub(crate) fn set_graph_identity(&mut self, digest: [u8; 32]) {
        self.graph_identity = digest;
    }

    /// The program's state constants fixed only at initialization.
    /// The kernel's streams.
    pub(crate) fn streams_slot(&mut self) -> &mut Option<Box<crate::kernel::stream::StreamsState>> {
        &mut self.scope.streams
    }

    /// The kernel's streams, to read.
    pub(crate) fn streams_view(&self) -> Option<&crate::kernel::stream::StreamsState> {
        self.scope.streams.as_deref()
    }

    pub(crate) fn late_state(&self) -> Option<&crate::kernel::late::LateState> {
        self.scope.late.as_ref()
    }

    /// Record the program's late state constants, once, at build.
    pub(crate) fn set_late_state(&mut self, late: crate::kernel::late::LateState) {
        self.scope.late = Some(late);
    }

    /// The outputs this kernel's program re-exports without owning
    /// them, sorted.
    pub(crate) fn inherited_outputs(&self) -> &[String] {
        &self.scope.inherited_outputs
    }

    /// Mark `names` as outputs the program re-exports without owning
    /// them, before the program is shared.
    pub(crate) fn set_inherited_outputs(&mut self, mut names: Vec<String>) {
        names.sort();
        names.dedup();
        self.scope.inherited_outputs = names;
    }

    /// The broadcast cell for the output at `slot`, made on the first
    /// ask with the output's type `ty` and holding `initial` then: the
    /// output's current value, read from its slot as that type, or
    /// `None`. A later ask returns the same cell, so every descendant
    /// that binds to this output binds to one register.
    /// Behind a mutex, and taking `&self`, because asking a parent for
    /// a cell is a read from the caller's side: a binder holds the
    /// parent by shared reference while it wires a child, and the
    /// parent's evaluation state is not what changes. The interpreter
    /// answers the same question from cells it seeded at construction,
    /// through `&self`, and the two surfaces should not differ in that.
    pub(crate) fn output_cell(
        &self,
        slot: usize,
        ty: PortType,
        initial: Value,
    ) -> crate::kernel::SharedCell {
        let bit = {
            let cells = self
                .scope
                .output_cells
                .lock()
                .expect("output cells poisoned");
            if let Some(Some(cell)) = cells.get(slot) {
                return cell.clone();
            }
            // The bit is drawn before the lock on the cell list is
            // dropped so two threads asking at once cannot take the
            // same one.
            self.next_cell_bit()
        };
        let cell = crate::kernel::SharedCell::broadcast(ty, initial, self.intent.clone(), bit);
        let mut cells = self
            .scope
            .output_cells
            .lock()
            .expect("output cells poisoned");
        if cells.len() <= slot {
            cells.resize(slot + 1, None);
        }
        let cell = cells[slot].get_or_insert(cell).clone();
        // Set while the lock is held, so a pull that sees the flag finds
        // the cell.
        self.broadcasting
            .store(true, std::sync::atomic::Ordering::Release);
        cell
    }

    /// The broadcast cell for the output at `slot`, if one was asked
    /// for. `None` is the common answer: a program nobody composed
    /// under has none at all, which the caller checks first.
    #[inline]
    pub(crate) fn published_output(&self, slot: usize) -> Option<crate::kernel::SharedCell> {
        let cells = self
            .scope
            .output_cells
            .lock()
            .expect("output cells poisoned");
        cells.get(slot)?.clone()
    }

    /// Whether any descendant asked for a broadcast cell: one lock-free
    /// check on every pull, by name or by index, false for every program
    /// with no subscope, and what keeps `published_output`'s lock off
    /// the pull path until a descendant exists.
    #[inline]
    pub(crate) fn broadcasts(&self) -> bool {
        self.broadcasting.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The next bit of the intent word. The compiled kernel keeps one
    /// word, so cells past the 64th share bit 63, where the interpreter
    /// opens a new word (`allocate_cell_bit`).
    fn next_cell_bit(&self) -> u8 {
        use std::sync::atomic::Ordering;
        let mut bit = self.next_bit.load(Ordering::Relaxed);
        loop {
            let next = bit.saturating_add(1).min(63);
            match self.next_bit.compare_exchange_weak(
                bit,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return bit.min(63),
                Err(seen) => bit = seen,
            }
        }
    }

    /// A cell of this kernel's scope, of type `ty` and holding
    /// `initial`, with the next bit of the intent word. `initial` is a
    /// slot's value and `ty` the slot's type, so it is not checked.
    fn new_cell(&self, ty: PortType, initial: Value) -> crate::kernel::SharedCell {
        crate::kernel::SharedCell::established(
            ty,
            initial,
            self.intent.clone(),
            self.next_cell_bit(),
        )
    }

    /// Give every `shared` slot a cell of its own, of the slot's type
    /// and holding its current value: what a kernel created from a
    /// shared program starts with, as an interpreter state seeds its
    /// own cells. A slot that was bound to a cell of a narrower type
    /// holds a value of that type, which its own type reads.
    ///
    /// A plain extern a binder bound to a parent's cell is unbound: the
    /// new kernel has no parent, and the extern is its own register
    /// again, holding its current value, as an interpreter state of the
    /// program has it.
    pub(crate) fn reseed_cells(&mut self) {
        self.intent = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        self.next_bit.store(0, std::sync::atomic::Ordering::Relaxed);
        // A new state publishes to nobody: the descendants bound to the
        // state this one came from are not bound to this one.
        self.scope
            .output_cells
            .lock()
            .expect("output cells poisoned")
            .clear();
        for i in 0..self.slots.len() {
            if self.slots[i].cell.is_none() {
                continue;
            }
            if !self.slots[i].shared {
                let s = &mut self.slots[i];
                s.cell = None;
                s.writes = Some(s.ty);
                s.seen = None;
                self.celled.retain(|&c| c as usize != i);
                continue;
            }
            let s = &self.slots[i];
            let cell = self.new_cell(s.ty, s.value.clone());
            let revision = cell.revision();
            self.bind_at(i, cell);
            self.slots[i].seen = Some(revision);
        }
    }

    /// Bind the slot at index `i` to `cell` ([`ExternSlot::bind`]) and
    /// list it among the slots a read checks for a published cell.
    fn bind_at(&mut self, i: usize, cell: crate::kernel::SharedCell) {
        self.slots[i].bind(cell);
        let i = i as u32;
        if let Err(at) = self.celled.binary_search(&i) {
            self.celled.insert(at, i);
        }
    }

    /// Bind the `shared` binding `name` to `cell`: from now on this
    /// kernel reads and writes that register, as every other holder of
    /// the cell does. Returns the slot, for the caller's dirty marking;
    /// the value arrives at the next refresh.
    ///
    /// The slot must be a `shared` binding's (`SharedCellError::NotACell`
    /// for any other extern, a plain one a binder bound to a parent's
    /// cell included), and the cell's type must be the slot's
    /// (`SharedCellError::CellType`): every kernel joined to a register
    /// writes it with its own binding's type. A broadcast cell is no
    /// register (`SharedCellError::Broadcast`).
    pub(crate) fn attach_cell(
        &mut self,
        name: &str,
        cell: crate::kernel::SharedCell,
    ) -> Result<usize, crate::kernel::SharedCellError> {
        let Some(&i) = self.by_name.get(name) else {
            return Err(crate::kernel::SharedCellError::NotShared {
                name: name.to_string(),
                known: self
                    .slots
                    .iter()
                    .filter(|s| s.shared)
                    .map(|s| s.name.clone())
                    .collect(),
            });
        };
        let s = &self.slots[i];
        if !s.shared {
            return Err(crate::kernel::SharedCellError::NotACell {
                name: name.to_string(),
            });
        }
        if s.ty != cell.port_type() {
            return Err(crate::kernel::SharedCellError::CellType {
                name: name.to_string(),
                declared: s.ty,
                cell: cell.port_type(),
            });
        }
        if cell.role() == crate::kernel::CellRole::Broadcast {
            return Err(crate::kernel::SharedCellError::Broadcast {
                name: name.to_string(),
            });
        }
        let slot = s.slot;
        self.bind_at(i, cell);
        Ok(slot)
    }

    /// Bind an input slot to `cell` whether or not it was built with
    /// one, and answer the slot. `None` when this kernel has no extern
    /// by that name.
    ///
    /// This is the binder's attach, not a host's. A parent wiring a
    /// child attaches its cells to whichever of the child's input
    /// slots match by name — the child declared them `extern`, and it
    /// is the parent that decides one of them reads a register — where
    /// [`Self::attach_cell`] is a host joining two kernels at a slot
    /// that is already a register on both, and refuses the rest. The
    /// interpreter has had both all along: its `Kernel` impl filters to
    /// `shared` outputs and its binder calls the state directly.
    ///
    /// `seen` is cleared, so the next refresh takes the cell's value.
    ///
    /// A refresh takes the cell's values unchecked, so the slot refuses
    /// here a cell whose type it does not read every value of
    /// (`WriteError::check_cell`), and from here on its writes are held
    /// to the cell's type.
    pub(crate) fn bind_cell(
        &mut self,
        name: &str,
        cell: crate::kernel::SharedCell,
    ) -> Result<Option<usize>, crate::kernel::SharedCellError> {
        let Some(&i) = self.by_name.get(name) else {
            return Ok(None);
        };
        let s = &self.slots[i];
        WriteError::check_cell(&s.name, s.ty, cell.port_type())?;
        let slot = s.slot;
        self.bind_at(i, cell);
        Ok(Some(slot))
    }

    /// The cells this kernel's `shared` bindings are bound to.
    pub(crate) fn shared_cells(&self) -> Vec<crate::kernel::SharedCellEntry> {
        self.bound_cells(|s| s.shared)
    }

    /// The cell of every slot `keep` selects that is bound to one.
    fn bound_cells(
        &self,
        keep: impl Fn(&ExternSlot) -> bool,
    ) -> Vec<crate::kernel::SharedCellEntry> {
        self.slots
            .iter()
            .filter(|s| keep(s))
            .filter_map(|s| {
                s.cell.as_ref().map(|cell| crate::kernel::SharedCellEntry {
                    name: s.name.clone(),
                    cell: cell.clone(),
                })
            })
            .collect()
    }

    /// Whether any cell has been published to since this kernel last
    /// took its value: one Acquire load per cell, and nothing for a slot
    /// no cell is bound to.
    #[inline]
    pub(crate) fn cells_dirty(&self) -> bool {
        if self.celled.is_empty() {
            return false;
        }
        self.celled_dirty()
    }

    /// [`Self::cells_dirty`] over the slots bound to a cell.
    fn celled_dirty(&self) -> bool {
        self.celled.iter().any(|&i| {
            let s = &self.slots[i as usize];
            match &s.cell {
                Some(cell) => Some(cell.revision()) != s.seen,
                None => false,
            }
        })
    }

    /// Take every cell's current value where its revision moved since
    /// this kernel last read it: the value is stored and written
    /// through, and the slot is recorded for the kernel to mark dirty
    /// (`take_changed`).
    #[cold]
    #[inline(never)]
    pub(crate) fn refresh_cells(&mut self, buffer: &mut [u64]) {
        for s in &mut self.slots {
            let Some(cell) = &s.cell else {
                continue;
            };
            let moved = cell.revision();
            if Some(moved) == s.seen {
                continue;
            }
            // The value at the revision just loaded, with no second
            // load of it; a stream's slot a contribution waits on is
            // settled first (cross_fiber_invalidation.md §5a).
            let crate::kernel::CellSnapshot { value, revision } = cell.snapshot_moved(moved);
            let was_counted = s.counted_unset();
            s.value = value;
            s.seen = Some(revision);
            // A cell a host made holds its register's start, and any
            // publication seeds a register; a kernel's own cell at
            // revision 0 holds the binding's default only.
            if cell.is_seeded_at(revision) {
                s.seeded();
            }
            self.unset_read = track_unset(self.unset_read, was_counted, s);
            write_through(s, buffer);
            self.changed.push(s.slot);
        }
    }

    /// Whether the last refresh changed any slot.
    #[inline]
    pub(crate) fn has_changed(&self) -> bool {
        !self.changed.is_empty()
    }

    /// The slots the last refresh changed, once.
    pub(crate) fn take_changed(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.changed)
    }

    /// Give back the drained list so its allocation is reused.
    pub(crate) fn return_changed(&mut self, mut list: Vec<usize>) {
        list.clear();
        self.changed = list;
    }

    /// Every input by name, the coordinates first.
    pub(crate) fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// Record the named outputs in declaration order.
    pub(crate) fn set_output_names(&mut self, names: &[String]) {
        self.output_names = names.to_vec();
    }

    /// Record how the engine placed the program.
    pub(crate) fn set_regions(&mut self, regions: crate::EngineRegions) {
        self.regions = std::sync::Arc::new(regions);
    }

    /// How the engine placed the program.
    pub(crate) fn regions(&self) -> crate::EngineRegions {
        (*self.regions).clone()
    }

    /// Record the dataset forms each named output can depend on, as
    /// the assembler found them in the graph.
    pub(crate) fn set_dataset_sources(
        &mut self,
        sources: std::collections::HashMap<String, crate::kernel::DatasetSources>,
    ) {
        self.dataset_sources = std::sync::Arc::new(sources);
    }

    /// The dataset forms the output `name` can depend on; `None` for
    /// a name that is not an output.
    pub(crate) fn dataset_sources(&self, name: &str) -> Option<crate::kernel::DatasetSources> {
        if let Some(found) = self.dataset_sources.get(name) {
            return Some(found.clone());
        }
        // Dotted names follow the field-access wire convention, as
        // `PolydatProgram::resolve_output` reads them.
        self.dataset_sources.get(&name.replace('.', "__")).cloned()
    }

    /// The binding modifiers of the named outputs, as the assembler
    /// resolved them. A compiled kernel keeps no `PolydatProgram`, so
    /// without these it cannot answer whether an output is `const` —
    /// which a binder asks, to send a `const` output down the
    /// value-copy path rather than attach a cell to it
    /// ([scope_model.md](scope_model.md) §4).
    pub(crate) fn set_output_modifiers(
        &mut self,
        modifiers: &HashMap<String, crate::dsl::ast::BindingModifier>,
    ) {
        self.scope.output_modifiers = modifiers.clone();
    }

    /// Record the const bindings a kernel initializes.
    /// Marks each const's slot and fallback input as not counted unset,
    /// as only initialization reads them, and each `shared` register
    /// initialization seeds as not counted until it is seeded.
    pub(crate) fn set_const_inits(&mut self, inits: &[crate::kernel::ConstInit]) {
        self.scope.const_inits = inits.to_vec();
        for s in &mut self.slots {
            s.register_start = register_start(&s.name, inits);
            s.init_only = init_only(&s.name, s.is_const, inits);
        }
        self.recount_unset();
    }

    /// Count the unset externs native code reads, from scratch.
    fn recount_unset(&mut self) {
        self.unset_read = self.slots.iter().filter(|s| s.counted_unset()).count() as u32;
    }

    /// The const bindings a kernel initializes, in dependency order.
    pub(crate) fn const_inits(&self) -> &[crate::kernel::ConstInit] {
        &self.scope.const_inits
    }

    /// Record the outputs whose value is fixed for a kernel's life.
    pub(crate) fn set_fixed_outputs(&mut self, names: std::collections::HashSet<String>) {
        self.scope.fixed_outputs = names;
    }

    /// Whether the output's value is fixed for a kernel's life.
    pub(crate) fn is_fixed_output(&self, name: &str) -> bool {
        self.scope.fixed_outputs.contains(name)
    }

    /// Whether the input at `index` holds a const's value, which only
    /// initialization writes.
    pub(crate) fn is_const_index(&self, index: usize) -> bool {
        matches!(self.by_index.get(index), Some(Some(i)) if self.slots[*i].is_const)
    }

    /// The buffer slot of the input at `index` when a round may write
    /// it as bits ([`SlotRounds`](crate::kernel::SlotRounds)), and its
    /// type: an extern of one 64-bit carrier (`u64`, `i64`, `f64`,
    /// `bool`), or a string, whose two slots a round writes the pair of
    /// a string the round's caller holds into, that no const and no cell
    /// owns and native code reads as declared. `None` for a coordinate
    /// and for any other extern, which only the typed write writes.
    pub(crate) fn round_slot(&self, index: usize) -> Option<(usize, PortType)> {
        let s = &self.slots[(*self.by_index.get(index)?)?];
        let rides = matches!(
            s.ty,
            PortType::U64 | PortType::I64 | PortType::F64 | PortType::Bool | PortType::Str
        );
        (rides && s.reported == s.ty && s.cell.is_none() && !s.is_const && !s.init_only)
            .then_some((s.slot, s.ty))
    }

    /// The slot the extern at input `index` is written into; `None` for
    /// a coordinate and an index past the inputs.
    pub(crate) fn input_slot(&self, index: usize) -> Option<usize> {
        Some(self.slots[(*self.by_index.get(index)?)?].slot)
    }

    /// [`Self::is_const_index`] by name.
    pub(crate) fn is_const_name(&self, name: &str) -> bool {
        self.by_name
            .get(name)
            .is_some_and(|&i| self.slots[i].is_const)
    }

    /// The declared type of a named input slot. A coordinate has none
    /// here — it is not an extern — and answers `U64`, which is what
    /// every coordinate is.
    pub(crate) fn input_port_type(&self, name: &str) -> Option<PortType> {
        if let Some(&i) = self.by_name.get(name) {
            return Some(self.slots[i].reported);
        }
        // A coordinate: `u64`, or the register type it was declared.
        let index = self.input_names.iter().position(|n| n == name)?;
        Some(
            self.scope
                .coordinate_layout
                .get(index)
                .map_or(PortType::U64, |&(_, ty)| ty),
        )
    }

    /// Whether a write to the extern `name` is taken, and by which type
    /// (`ExternSlot::writes`): its slot's, or the type of the cell the
    /// slot is bound to, and refused for a slot bound to a broadcast
    /// cell. `None` for a name that is no extern.
    pub(crate) fn slot_writes(&self, name: &str) -> Option<crate::kernel::engines::SlotWrites> {
        self.by_name.get(name).map(|&i| match self.slots[i].writes {
            Some(ty) => crate::kernel::engines::SlotWrites::Typed(ty),
            None => crate::kernel::engines::SlotWrites::ReadOnly,
        })
    }

    /// How input `name`'s type was established (input_variance.md §3).
    pub(crate) fn input_type_origin(&self, name: &str) -> Option<crate::kernel::TypeOrigin> {
        let i = self.input_names.iter().position(|n| n == name)?;
        self.scope.origins.get(i).copied()
    }

    /// The binding modifier of a named output; `NONE` for a name this
    /// kernel does not declare, as the interpreter's program answers.
    pub(crate) fn output_modifier(&self, name: &str) -> crate::dsl::ast::BindingModifier {
        self.scope
            .output_modifiers
            .get(name)
            .copied()
            .unwrap_or(crate::dsl::ast::BindingModifier::NONE)
    }

    /// Cells this kernel carries forward for a descendant without
    /// holding a slot for them itself: what the interpreter calls
    /// transit. A compiled kernel forwards them the same way, so a
    /// grandchild binds to a `shared` cell its parent's program never
    /// named.
    pub(crate) fn set_transit_cells(&mut self, cells: Vec<crate::kernel::SharedCellEntry>) {
        self.scope.transit_cells = cells;
    }

    /// The cells this kernel's own slots hold, its `shared` bindings'
    /// and the ones a binder bound its externs to, plus the ones it
    /// carries forward: every cell a descendant could bind to, which is
    /// what "in scope" means. A parent's broadcast cell is among them
    /// with its role (`CellRole::Broadcast`), so a descendant binds it
    /// read-only and no builder takes it for a register.
    pub(crate) fn cells_in_scope(&self) -> Vec<crate::kernel::SharedCellEntry> {
        let mut by_name: HashMap<String, crate::kernel::SharedCellEntry> = self
            .scope
            .transit_cells
            .iter()
            .map(|e| (e.name.clone(), e.clone()))
            .collect();
        for entry in self.bound_cells(|_| true) {
            by_name.insert(entry.name.clone(), entry);
        }
        by_name.into_values().collect()
    }

    /// Every named output in declaration order.
    /// Set the outputs the kernel lists, in declaration order.
    pub(crate) fn set_listed_outputs(&mut self, listed: crate::compile::assembly::ListedOutputs) {
        self.listed_outputs = listed;
    }

    /// The outputs the kernel lists
    /// ([`Kernel::output_names`](crate::kernel::Kernel::output_names)).
    pub(crate) fn listed_outputs(&self) -> &[String] {
        &self.listed_outputs
    }

    pub(crate) fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// The slots of the externs native code reads that have no value at
    /// build: they are `None` until a host sets them, and their
    /// consumers propagate it. The slots only initialization writes
    /// are not among them, as they are not among the ones
    /// `Externs::unset_read` counts: a `const`'s slot and its fallback
    /// input, and a `shared` register with a computed start, which
    /// initialization seeds before any run reads it.
    #[cfg(feature = "jit")]
    pub(crate) fn unset_slots(&self) -> Vec<usize> {
        self.slots
            .iter()
            .filter(|s| s.counted_unset())
            .map(|s| s.slot)
            .collect()
    }

    /// Every buffer slot of the externs native code reads that a host
    /// can leave with no value, sorted: each extern but a const's slot
    /// and a const's fallback input, with a `shared` register that has a
    /// computed start among them, as it counts once seeded. What the
    /// fusion units split by (`fusion_units::refine_by_externs`).
    #[cfg(feature = "jit")]
    pub(crate) fn unset_read_slots(&self) -> Vec<usize> {
        let mut slots: Vec<usize> = self
            .slots
            .iter()
            .filter(|s| !s.init_only || s.register_start)
            .flat_map(|s| s.slot..s.slot + s.ty.slot_width())
            .collect();
        slots.sort_unstable();
        slots
    }

    /// The cursors the program declares, with their partitions where
    /// the compiler resolved them.
    pub(crate) fn cursor_schemas(&self) -> &[crate::iteration::source::SourceSchema] {
        &self.cursors
    }

    /// Record the range of cursor `index`, resolved after the build from
    /// the constants the graph folded.
    pub(crate) fn set_cursor_range(&mut self, index: usize, range: std::ops::Range<u64>) {
        if let Some(schema) = self.cursors.get_mut(index) {
            schema.range = Some(range);
        }
    }

    /// The writes that narrow cursor `name` to `partition`: its `Ext`
    /// slot and its six scalar projections, each an extern of this
    /// kernel. An unknown cursor is an error naming the known ones.
    pub(crate) fn cursor_writes(
        &self,
        name: &str,
        partition: &crate::iteration::cursor_partition::Partition,
    ) -> Result<Vec<(String, Value)>, WriteError> {
        if !self.cursors.iter().any(|c| c.name == name) {
            return Err(WriteError::UnknownWire {
                name: name.to_string(),
                known: self.cursors.iter().map(|c| c.name.clone()).collect(),
            });
        }
        Ok(
            crate::iteration::cursor_partition::cursor_slot_writes(name, partition)
                .into_iter()
                .filter(|(slot, _)| self.by_name.contains_key(slot))
                .collect(),
        )
    }

    /// Write every extern into the buffer, and mark the unset ones in
    /// `none` where the kernel keeps a mask; returns whether any is
    /// unset. What a build and a reset do.
    pub(crate) fn seed(&self, buffer: &mut [u64], none: Option<&mut [bool]>) -> bool {
        for s in &self.slots {
            write_through(s, buffer);
        }
        match none {
            Some(mask) => self.mark_unset(mask),
            None => self.any_unset(),
        }
    }

    /// Mark each extern's first slot in `none` as unset or not, as the
    /// externs now stand, and return whether any slot a step may read is
    /// unset: a const's fallback input, which only initialization reads,
    /// puts no kernel under the mask. The rest of the mask is the
    /// caller's: a build and a reset start it clear.
    pub(crate) fn mark_unset(&self, none: &mut [bool]) -> bool {
        let mut any_none = false;
        for s in &self.slots {
            let unset = matches!(s.value, Value::None);
            any_none |= unset && s.stepped();
            none[s.slot] = unset;
        }
        any_none
    }

    /// Whether the extern whose first buffer slot is `slot` has no value.
    pub(crate) fn slot_is_unset(&self, slot: usize) -> bool {
        self.slots
            .iter()
            .any(|s| s.slot == slot && matches!(s.value, Value::None))
    }

    /// Whether any extern a step may read has no value (a const's
    /// fallback input aside): a kernel that keeps a `None` mask reads the
    /// mask only then, and propagates the `None` as the
    /// interpreter does (engines.md §3.3). Pure native, which keeps no
    /// mask, uses `any_unset_read` and refuses only the pulls that
    /// depend on an unset extern.
    pub(crate) fn any_unset(&self) -> bool {
        self.slots
            .iter()
            .any(|s| matches!(s.value, Value::None) && s.stepped())
    }

    /// Whether an extern native code reads has no value: one load, what
    /// a pure native run checks before it runs.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn any_unset_read(&self) -> bool {
        self.unset_read != 0
    }

    /// The name and type of the first extern native code reads that has
    /// no value and one of whose buffer slots `reads` accepts, for a
    /// native kernel's refusal. A const's slot and its fallback input
    /// are not among them: only initialization reads or writes those,
    /// from Rust, and every reader of the const reads the passthrough of
    /// its slot once it is set. Nor is a `shared` register with a
    /// computed start before initialization seeds it.
    #[cfg(feature = "jit")]
    pub(crate) fn first_unset(&self, reads: impl Fn(usize) -> bool) -> Option<(&str, PortType)> {
        self.slots
            .iter()
            .find(|s| s.counted_unset() && (s.slot..s.slot + s.ty.slot_width()).any(&reads))
            .map(|s| (s.name.as_str(), s.ty))
    }

    /// Set an extern by name. The value must be of the declared port
    /// type; `Value::None` clears it to unset. The slot is written
    /// through now. Returns the extern's first slot, for the caller's
    /// dirty marking, and whether it is now unset.
    pub(crate) fn set(
        &mut self,
        name: &str,
        value: Value,
        buffer: &mut [u64],
    ) -> Result<(usize, bool), WriteError> {
        let Some(&i) = self.by_name.get(name) else {
            if self.input_names.iter().any(|n| n == name) {
                return Err(WriteError::CoordinateSlot {
                    slot: name.to_string(),
                });
            }
            // Every input slot this kernel has, coordinates included,
            // as `Kernel::input_names` reports them and as the indexed
            // write beside this one already listed. A caller who
            // mistyped a coordinate meant a name that exists, and is
            // not helped by a list that omits it; the exact match is
            // the `CoordinateSlot` above.
            return Err(WriteError::UnknownWire {
                name: name.to_string(),
                known: self.input_names.clone(),
            });
        };
        self.set_slot(i, value, buffer)
    }

    /// [`Self::set`] by input index, the index among every input with
    /// the coordinates first, as `input_names` lists them.
    pub(crate) fn set_at(
        &mut self,
        index: usize,
        value: Value,
        buffer: &mut [u64],
    ) -> Result<(usize, bool), WriteError> {
        match self.by_index.get(index) {
            Some(Some(i)) => self.set_slot(*i, value, buffer),
            Some(None) => Err(WriteError::CoordinateSlot {
                slot: self.input_names[index].clone(),
            }),
            None => Err(WriteError::UnknownWire {
                name: format!("wire[{index}]"),
                known: self.input_names.clone(),
            }),
        }
    }

    /// The one write rule of every engine (`WriteError::admit`): the
    /// value is a stored form of the declared type (a carrier's
    /// bit-stuffed forms included) and fits it, or is `None`, which
    /// clears the extern, and it is held under the type's carrier. A
    /// slot bound to a cell is held to the cell's type, the register's
    /// (`ExternSlot::writes`).
    fn set_slot(
        &mut self,
        i: usize,
        value: Value,
        buffer: &mut [u64],
    ) -> Result<(usize, bool), WriteError> {
        let s = &mut self.slots[i];
        // A slot bound to a parent's broadcast cell reads the parent's
        // output, which only the parent's pulls write: it has no type
        // to write by, decided when the cell was bound, and is refused
        // before the value is judged, by the path a type's refusal takes.
        let value = crate::kernel::engines::admit_by(&s.name, s.writes, value)?;
        let was_counted = s.counted_unset();
        s.value = value;
        // A `shared` binding's slot writes through its cell, so every
        // holder of the cell reads this value; the revision is this
        // kernel's own and needs no refresh.
        if let Some(cell) = &s.cell {
            // The revision recorded is this write's own: one another
            // holder publishes after it is newer, and is taken at the
            // next refresh.
            //
            // Unchecked: the value passed the check above against
            // `writes`, which is this cell's type (`ExternSlot::bind`).
            s.seen = Some(cell.publish_established(s.value.clone()));
        }
        s.seeded();
        write_through(s, buffer);
        let s = &self.slots[i];
        self.unset_read = track_unset(self.unset_read, was_counted, s);
        Ok((s.slot, matches!(s.value, Value::None)))
    }

    /// Start over from the program: every extern back at its declared
    /// default, written through into `buffer`, and every `shared`
    /// binding with a cell of its own holding that default. What a
    /// kernel created from a shared program starts with, whatever the
    /// kernel it was cloned from had been set to. Also what a clone
    /// needs before its first run: its pairs must point into its own
    /// stored values, not the original's.
    pub(crate) fn reset_to_program(&mut self, buffer: &mut [u64]) {
        if let Some(streams) = self.scope.streams.as_mut() {
            streams.clear();
        }
        for s in &mut self.slots {
            s.value = s.default.clone();
            s.seen = None;
            // The register's new cell is unwritten until initialization
            // seeds it again.
            if s.register_start {
                s.init_only = true;
            }
            write_through(s, buffer);
        }
        self.recount_unset();
        self.reseed_cells();
    }

    /// The current value of the extern `name`, if there is one: the
    /// cell's for a cell-bound extern, as by index ([`Self::value_at`]).
    pub(crate) fn value(&self, name: &str) -> Option<Value> {
        self.by_name.get(name).map(|&i| self.slots[i].current())
    }

    /// How many inputs are coordinates: the leading inputs with no
    /// extern slot. Not the core's `coord_count`, which counts the
    /// buffer slots every input occupies.
    #[inline]
    pub(crate) fn coordinate_count(&self) -> usize {
        self.coordinates as usize
    }

    /// The extern at input `index`, `None` for a coordinate or past the
    /// end.
    fn slot_at(&self, index: usize) -> Option<&ExternSlot> {
        self.by_index
            .get(index)
            .copied()
            .flatten()
            .map(|i| &self.slots[i])
    }

    /// The current value of the extern at input `index`.
    pub(crate) fn value_at(&self, index: usize) -> Option<Value> {
        self.slot_at(index).map(ExternSlot::current)
    }

    /// The declared default of the extern at input `index`.
    pub(crate) fn default_at(&self, index: usize) -> Option<Value> {
        self.slot_at(index).map(|s| s.default.clone())
    }

    /// Whether the extern at input `index` is bound to a shared cell.
    pub(crate) fn is_cell_bound_at(&self, index: usize) -> bool {
        self.slot_at(index).is_some_and(|s| s.cell.is_some())
    }

    /// The cell input `index` is bound to, if it is bound to one.
    pub(crate) fn cell_at(&self, index: usize) -> Option<crate::kernel::SharedCell> {
        self.slot_at(index).and_then(|s| s.cell.clone())
    }

    /// The Rule 2 write-throughs this kernel commits.
    pub(crate) fn write_throughs(&self) -> &[(String, String)] {
        &self.scope.write_throughs
    }

    /// Record the Rule 2 write-throughs this kernel commits.
    pub(crate) fn set_write_throughs(&mut self, pairs: Vec<(String, String)>) {
        self.scope.write_throughs = pairs;
    }

    /// The externs by name and reported type: the declared type, and
    /// for a converted input the type its readers read.
    pub(crate) fn names(&self) -> Vec<(&str, PortType)> {
        self.slots
            .iter()
            .map(|s| (s.name.as_str(), s.reported))
            .collect()
    }
}

/// `count`, the unset externs native code reads, after `s` changed from
/// counted (`was_counted`) or not to what it is now.
#[inline]
fn track_unset(count: u32, was_counted: bool, s: &ExternSlot) -> u32 {
    match (was_counted, s.counted_unset()) {
        (false, true) => count + 1,
        (true, false) => count - 1,
        _ => count,
    }
}

/// Write an extern's current value into its slots: a carrier as its
/// bits, a two-slot immediate as its limbs, low word first (an unset
/// one as two zero words), a `Ref2` kind as the pair into the value the
/// slot stores. An
/// unset `Ref2` kind is an empty pair, which a string consumer reads
/// as empty where nothing keeps a `None` mask and a value consumer
/// reads as `None`.
fn write_through(s: &ExternSlot, buffer: &mut [u64]) {
    match s.ty.slot_color() {
        crate::ast::SlotColor::Ref2 => {
            let (p, l) = match &s.value {
                Value::None => crate::compile::marshal::empty_pair(),
                // A `Dyn` slot names the stored value itself, whatever
                // its variant, for its converter to read.
                v if s.ty == PortType::Dyn => (v as *const Value as usize as u64, 1),
                v => crate::compile::marshal::borrow_pair(v).unwrap_or_else(|| {
                    panic!(
                        "extern '{}' ({}) holds a {} value, which has no slot form",
                        s.name,
                        s.ty,
                        v.type_name()
                    )
                }),
            };
            buffer[s.slot] = p;
            buffer[s.slot + 1] = l;
        }
        crate::ast::SlotColor::Imm2 => {
            let [lo, hi] = match &s.value {
                Value::None => [0, 0],
                Value::U128(b) | Value::I128(b) | Value::Reg128(b, _) => b.0,
                other => panic!(
                    "extern '{}' ({}) holds a {:?}, which is not a 128-bit value",
                    s.name,
                    s.ty,
                    other.port_type()
                ),
            };
            buffer[s.slot] = lo;
            buffer[s.slot + 1] = hi;
        }
        crate::ast::SlotColor::Imm1 => buffer[s.slot] = carrier_bits(&s.value),
    }
}

/// A carrier value's slot bits; an unset carrier reads as zero.
///
/// `None` is the only case that means zero. Anything else reaching the
/// catch-all is a slot coloured `Imm1` holding something that does not
/// fit one, which the type system does not allow, so it panics rather
/// than answer a zero with no error.
fn carrier_bits(v: &Value) -> u64 {
    match v {
        Value::U64(n) => *n,
        Value::I64(n) => *n as u64,
        Value::F64(f) => f.to_bits(),
        Value::Bool(b) => u64::from(*b),
        Value::None => 0,
        other => panic!(
            "an extern slot holds a {:?}, which is not a one-slot carrier",
            other.port_type()
        ),
    }
}

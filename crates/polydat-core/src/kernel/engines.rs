// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Polydat evaluation engines: EngineCore (shared eval loop) and
//! PolydatState, the interpreter's dependent-list state. The test build
//! adds ProvScanState, the provenance-scan alternative the dependent
//! lists are measured against.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::WireSource;
use super::program::PolydatProgram;
use crate::ast::{Bits128, PortType, RegLanes, Value};
use crate::kernel::WriteError;

/// Cached lookup of the `NBRS_DIRTY_DEBUG` env var. Called from
/// the per-cycle hot path (`PolydatState::set_input`); reading the
/// real `std::env::var` on every cycle costs ~30% of CPU on
/// single-fiber dryrun benches (it walks the libc env table and
/// formats a fresh CString each call). The OnceLock evaluates
/// once on first touch and every subsequent call is one atomic
/// load.
fn nbrs_dirty_debug_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("NBRS_DIRTY_DEBUG").is_ok())
}

/// A cross-kernel mutable cell for a `shared`-modifier wire: one typed
/// register that every kernel holding it reads and writes. A handle:
/// cloning it is an `Arc` bump, and every clone is the same register
/// ([`Self::ptr_eq`]).
///
/// When a `shared` output in an outer scope is bound into an
/// inner kernel via `materialize_wiring_from_outer`, both kernels' input
/// slots reference the same `SharedCell`. Writes from inner via
/// `set_input` flow through to the cell; reads on either side
/// pick up the latest value.
///
/// A host makes one with [`Self::new`], its only public constructor; a
/// kernel makes its own for its `shared` bindings and its broadcast
/// outputs.
///
/// Concurrent writers serialize at the Mutex, and the observable
/// value is **last-write-wins** in lock-acquisition order
/// (scope_model.md §6.2).
///
/// ## One type for life
///
/// A cell records the [`PortType`] it was made with and keeps it
/// (scope_model.md §6.1): the `shared` binding's declared type, an
/// output's type for its broadcast cell, or the type a host states for a
/// cell it makes. There is no untyped cell. Every value the cell holds
/// is `None` or a stored form of that type that fits it
/// (type_system.md §4), which is what lets a kernel attach the cell by
/// type alone and read it with no check:
///
/// - [`Self::publish`], a host's write, refuses any other value with
///   the error a typed write to an input gives;
/// - a kernel attaches the cell only to an input whose type reads every
///   value of the cell's ([`Kernel::attach_shared_cell`],
///   [`Kernel::bind_input_cell`]).
///
/// The type is recorded in the cell and not in its Rust type. Cells are
/// held in per-slot tables and by-name lists whose slots get their types
/// from compiled source text, and a `Value` is one dynamic type, so a
/// `SharedCell<T>` would be erased wherever a cell is stored or handed
/// between kernels and checked again by the same comparison under a
/// downcast.
///
/// [`Kernel::attach_shared_cell`]: crate::kernel::Kernel::attach_shared_cell
/// [`Kernel::bind_input_cell`]: crate::kernel::Kernel::bind_input_cell
///
/// ## Cross-fiber validity tracking
///
/// Each cell carries its own validity-tracking handles per
/// `polydat/docs/design/cross_fiber_invalidation.md`:
///
/// - `revision: AtomicU64` — monotonic counter, bumped on every
///   write. Consumer fibers cache the last revision they
///   observed in their per-fiber `last_seen` map; a mismatch
///   tells the cone walker to re-evaluate.
/// - `scope_intent_dirty: Arc<AtomicU64>` — one intent word, shared
///   with every other cell allocated from the same word. The
///   cell's `bit` position is set on every write, allowing
///   consumers to do an O(1) bulk check ("any cell in this
///   scope dirty?") before drilling down to the per-cell
///   revision compare.
/// - `bit: u8` — this cell's position within its word. The scope
///   keeps one `Arc<AtomicU64>` per 64 cells, grown on demand by
///   the defining scope's `EngineCore::allocate_cell_bit`.
///
/// The intent word and the bit are the kernels' own: a host's cell has
/// a word of its own, and nothing public names either.
///
/// The reader contract (S5 §1.1) is preserved: a producer's
/// `publish` writes value + revision + intent bit in three
/// Release stores; a consumer's `check_clean` walk on its next
/// read observes the change without any host-side ceremony.
#[derive(Clone)]
pub struct SharedCell(pub(crate) Arc<SharedCellInner>);

/// What a [`SharedCell`] holds: the register behind the handle.
pub(crate) struct SharedCellInner {
    /// The type the cell was made with, which it keeps for life.
    ty: PortType,
    /// Cell value. The mutex serialises concurrent writers and
    /// gives readers single-value atomicity. Written only by
    /// [`Self::publish`] and [`Self::publish_established`], so it is
    /// always `None` or a stored form of `ty` that fits it.
    pub(crate) value: Mutex<Value>,
    /// Monotonic revision counter. Bumped on every write
    /// (Release); compared by consumers (Acquire) against
    /// per-fiber `last_seen`.
    pub(crate) revision: AtomicU64,
    /// Defining scope's intent-dirty bit-vector. Shared by Arc
    /// across every cell allocated by the same scope. On every
    /// write the producer ORs `1 << self.bit` into this
    /// (Release) so consumers' bulk-mask check sees the scope
    /// as dirty.
    pub(crate) scope_intent_dirty: Arc<AtomicU64>,
    /// This cell's bit position in `scope_intent_dirty`. Stable
    /// for the cell's lifetime.
    pub(crate) bit: u8,
    /// What the cell is for, fixed when it is made ([`CellRole`]).
    role: CellRole,
    /// The `shared` stream this cell is a slot of, for a cell a stream
    /// cell publishes (carried_folds.md §3.11): set once, when the
    /// stream cell is made, and read by [`SharedCell::settle`].
    stream: std::sync::OnceLock<crate::kernel::stream::StreamLink>,
    /// What a read of the value compares before it takes it: `ty`'s
    /// discriminant ([`type_key`]), with [`PENDING`] set while a
    /// contribution published to the stream whose slot the cell is
    /// waits in that stream's inbox.
    ///
    /// A slot's read compares the slot's type with it, a comparison it
    /// makes anyway to decide whether the value is held as the slot's
    /// type: equal, the value is taken as it stands, so a read of a cell
    /// with nothing waiting, a stream's slot or not, runs no more than a
    /// read in a program with no stream; a cell with a contribution
    /// waiting fails the comparison and settles the stream first
    /// (cross_fiber_invalidation.md §5a). Set and cleared only under the
    /// stream's lock ([`SharedCell::mark_pending`]).
    read_key: AtomicU8,
    /// The type a slot bound to the cell writes it by: `Some(ty)` for a
    /// register, `None` for a broadcast cell, which no slot writes.
    /// Decided from `role` when the cell is made, so a slot's write
    /// reads it in place of the type and pays nothing more for the
    /// read-only rule ([`Self::writes`]).
    writes: Option<PortType>,
    /// The cell was made holding a start value that is the register's:
    /// every cell a host makes. A kernel's own `shared` cell is made
    /// holding the binding's default and is seeded by the first
    /// publication or by [`Self::seed_established`]; whether it has been
    /// is decided under the value's lock, with the revision
    /// ([`Self::is_seeded`]).
    born_seeded: bool,
}

/// The bit of a cell's read key (`SharedCellInner::read_key`) that says
/// a contribution waits in the inbox of the `shared` stream whose slot
/// the cell is: above every [`type_key`].
const PENDING: u8 = 0x80;

/// A type as a cell's read key holds it, and as a slot's read compares
/// it: the discriminant, below [`PENDING`].
#[inline(always)]
const fn type_key(ty: PortType) -> u8 {
    ty as u8
}

/// What a cell is for, fixed when it is made: whether a slot bound to it
/// may write it.
///
/// A cell's holders write it through their slots, except a broadcast
/// cell's: it carries one kernel's computed output to its descendants,
/// and only that kernel's pulls publish to it
/// (wire_materialization.md §3, "The inner side cannot write to this
/// cell"). The role travels with the cell wherever it is carried, as its
/// type does, so a slot that binds it, a grandchild that finds it in
/// scope, and a host that holds it all know it is read-only.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellRole {
    /// A register: a `shared` binding's cell, or one a host makes. Every
    /// holder reads it and writes it.
    Register,
    /// A computed output's broadcast cell ([`Kernel::output_cell`]):
    /// written only by the pulls of the kernel that made it. A slot bound
    /// to it refuses a write with [`WriteError::ReadOnly`], and a host's
    /// [`SharedCell::publish`] to it is refused the same way.
    ///
    /// [`Kernel::output_cell`]: crate::kernel::Kernel::output_cell
    Broadcast,
}

/// A cell's value with the revision it was published at
/// ([`SharedCell::snapshot`]).
#[derive(Debug, Clone, PartialEq)]
pub struct CellSnapshot {
    /// The value the cell held.
    pub value: Value,
    /// The revision of the publication that wrote it; zero for a cell
    /// nothing has published to.
    pub revision: u64,
}

impl std::fmt::Debug for SharedCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedCell")
            .field("ty", &self.0.ty)
            .field("revision", &self.0.revision.load(Ordering::Relaxed))
            .field("role", &self.0.role)
            .finish_non_exhaustive()
    }
}

impl SharedCell {
    /// A cell of type `ty` holding `initial`: a register a host makes to
    /// attach to kernels' `shared` bindings of that type
    /// ([`Kernel::attach_shared_cell`]). The one way a host makes a cell.
    ///
    /// `initial` is held to `ty` as a published value is
    /// ([`Self::publish`]), and `name` names the binding the cell is for
    /// in the refusal: [`WriteError::TypeMismatch`] for a value that is
    /// no stored form of the type, [`WriteError::OutOfRange`] for a
    /// carrier outside a narrow type's range.
    ///
    /// The cell is a [`CellRole::Register`] and is seeded: `initial` is
    /// the register's start, which no kernel's initialization replaces
    /// (scope_model.md §6).
    ///
    /// [`Kernel::attach_shared_cell`]: crate::kernel::Kernel::attach_shared_cell
    pub fn new(name: &str, ty: PortType, initial: Value) -> Result<SharedCell, WriteError> {
        let initial = WriteError::admit(name, ty, initial)?;
        Ok(Self::make(
            ty,
            initial,
            Arc::new(AtomicU64::new(0)),
            0,
            CellRole::Register,
            true,
        ))
    }

    /// A kernel's own `shared` cell, with no check of `initial`: the
    /// caller holds a value already established to be `None` or a
    /// stored form of `ty` that fits it, the binding's default. The cell
    /// is not seeded until a publication or the declaring kernel's
    /// initialization ([`Self::seed_established`]) writes it. Callers
    /// allocate `(word, bit)` from their scope's allocator
    /// (`EngineCore::allocate_cell_bit`, the compiled extern table's
    /// `next_cell_bit`); the bit is not reused for the cell's lifetime.
    pub(crate) fn established(
        ty: PortType,
        initial: Value,
        scope_intent_dirty: Arc<AtomicU64>,
        bit: u8,
    ) -> Self {
        Self::make(
            ty,
            initial,
            scope_intent_dirty,
            bit,
            CellRole::Register,
            false,
        )
    }

    /// A kernel's broadcast cell for one of its computed outputs
    /// ([`CellRole::Broadcast`]), holding `initial`, unchecked as
    /// [`Self::established`] is: the output's current value or `None`.
    pub(crate) fn broadcast(
        ty: PortType,
        initial: Value,
        scope_intent_dirty: Arc<AtomicU64>,
        bit: u8,
    ) -> Self {
        Self::make(
            ty,
            initial,
            scope_intent_dirty,
            bit,
            CellRole::Broadcast,
            true,
        )
    }

    /// Whether two handles are one register.
    #[inline]
    pub fn ptr_eq(a: &SharedCell, b: &SharedCell) -> bool {
        Arc::ptr_eq(&a.0, &b.0)
    }

    /// Every constructor's body: the cell with revision 0.
    fn make(
        ty: PortType,
        initial: Value,
        scope_intent_dirty: Arc<AtomicU64>,
        bit: u8,
        role: CellRole,
        born_seeded: bool,
    ) -> Self {
        debug_assert!(
            bit < 64,
            "bit-within-word {bit} must be < 64; the allocator splits >64-bit \
             scope vectors across multiple words"
        );
        debug_assert!(
            initial.fits_slot(ty),
            "a {ty} cell made holding a {} value it does not admit",
            initial.type_name()
        );
        debug_assert!(
            type_key(ty) < PENDING,
            "a {ty} cell's read key would hold the pending bit"
        );
        let writes = match role {
            CellRole::Register => Some(ty),
            CellRole::Broadcast => None,
        };
        SharedCell(Arc::new(SharedCellInner {
            ty,
            value: Mutex::new(initial),
            revision: AtomicU64::new(0),
            scope_intent_dirty,
            bit,
            role,
            writes,
            born_seeded,
            stream: std::sync::OnceLock::new(),
            read_key: AtomicU8::new(type_key(ty)),
        }))
    }

    /// Link the cell to the `shared` stream whose slot it is, once.
    pub(crate) fn link_stream(&self, link: crate::kernel::stream::StreamLink) {
        let _ = self.0.stream.set(link);
    }

    /// Mark, or clear, a contribution waiting in the inbox of the
    /// stream whose slot the cell is ([`PENDING`]). Called only under
    /// that stream's lock: set by a writer's publish, before a drop
    /// moves the cell's revision ([`Self::touch`]), so a reader that
    /// finds the revision moved finds the mark; cleared when the inbox
    /// is taken to be applied.
    pub(crate) fn mark_pending(&self, waiting: bool) {
        if waiting {
            self.0.read_key.fetch_or(PENDING, Ordering::Release);
        } else {
            self.0.read_key.fetch_and(!PENDING, Ordering::Release);
        }
    }

    /// The key a read of the value compares before it takes it
    /// ([`type_key`] of the cell's type, with [`PENDING`] while a
    /// contribution waits). A reader that finds the mark clear reads
    /// the cell as it stands, as one that loads it a moment before the
    /// publish would.
    #[inline(always)]
    fn read_key(&self) -> u8 {
        self.0.read_key.load(Ordering::Acquire)
    }

    /// The value, for a reader that loaded `revision` and found it moved
    /// from the one it holds: [`Self::snapshot`] at that revision. The
    /// value is read after the revision was loaded, so it is at least as
    /// new as the revision says, as `snapshot`'s is; with a contribution
    /// waiting in the inbox of the stream whose slot the cell is, the
    /// stream is settled first and the revision loaded again. What a
    /// compiled kernel's refresh of its cell-bound slots takes, which
    /// loads the revision to compare it.
    #[inline]
    pub(crate) fn snapshot_moved(&self, revision: u64) -> CellSnapshot {
        if self.read_key() & PENDING != 0 {
            return self.snapshot();
        }
        let value = self.0.value.lock().unwrap().clone();
        CellSnapshot { value, revision }
    }

    /// The value as a slot of type `slot` reads it: held as the slot's
    /// type where it differs from the cell's ([`held_as`]), after
    /// [`Self::settle`] when a contribution waits. The interpreter's
    /// read of a cell-bound input.
    ///
    /// The one comparison of the slot's type with the read key decides
    /// both: equal, the cell is of the slot's type and nothing waits,
    /// and the value is taken as it stands, with no more work than a
    /// program with no stream ever did.
    #[inline(always)]
    pub(crate) fn read_as(&self, slot: Option<PortType>) -> Value {
        let key = self.read_key();
        match slot {
            Some(ty) if type_key(ty) == key => self.0.value.lock().unwrap().clone(),
            _ if key & PENDING != 0 => self.read_settled(slot),
            Some(ty) => held_as(self.0.value.lock().unwrap().clone(), ty),
            None => self.0.value.lock().unwrap().clone(),
        }
    }

    /// [`Self::read_as`] with a contribution waiting: settle, then read.
    #[cold]
    #[inline(never)]
    fn read_settled(&self, slot: Option<PortType>) -> Value {
        self.settle();
        let value = self.0.value.lock().unwrap().clone();
        match slot {
            Some(ty) if ty != self.0.ty => held_as(value, ty),
            _ => value,
        }
    }

    /// [`Self::is_seeded`] for a reader that holds a revision it loaded,
    /// `revision`, in place of loading it again.
    #[inline]
    pub(crate) fn is_seeded_at(&self, revision: u64) -> bool {
        self.0.born_seeded || revision > 0
    }

    /// The `shared` stream this cell is a slot of, while a kernel holds
    /// it: how a kernel built under the stream's scope finds the stream
    /// it appends to.
    pub(crate) fn stream_cell(&self) -> Option<Arc<crate::kernel::stream::StreamCell>> {
        self.0.stream.get()?.cell()
    }

    /// A publication of the value the cell holds: the revision and the
    /// intent bit move, and the value does not, so every holder's next
    /// read takes the cell again. What a writer's drop does to the
    /// slots of the `shared` stream it published to, so the next read
    /// of any of them applies the contribution (carried_folds.md
    /// §3.11.3).
    pub(crate) fn touch(&self) {
        {
            let _guard = self.0.value.lock().unwrap_or_else(|p| p.into_inner());
            self.0.revision.fetch_add(1, Ordering::Release);
        }
        self.0
            .scope_intent_dirty
            .fetch_or(1u64 << self.0.bit, Ordering::Release);
    }

    /// Before a read of the cell's value: when a contribution waits in
    /// the inbox of the stream whose slot the cell is ([`PENDING`]),
    /// apply the inbox, once, under the stream's
    /// lock (carried_folds.md §3.11.3). One load of the read key, the
    /// load every kernel's read of the cell makes to compare it.
    #[inline]
    pub(crate) fn settle(&self) {
        if self.read_key() & PENDING != 0 {
            self.settle_cold();
        }
    }

    /// [`Self::settle`] past its check, out of line.
    #[cold]
    #[inline(never)]
    fn settle_cold(&self) {
        if let Some(cell) = self.0.stream.get().and_then(|link| link.cell()) {
            let _ = cell.apply_pending();
        }
    }

    /// What the cell is for ([`CellRole`]), fixed when it was made.
    #[inline]
    pub fn role(&self) -> CellRole {
        self.0.role
    }

    /// The type a slot bound to the cell writes it by: the cell's type
    /// for a register, and `None` for a broadcast cell, which a slot
    /// bound to it refuses to write ([`WriteError::ReadOnly`]). Fixed
    /// when the cell is made, with its role, and carried by every
    /// binding of it, so a write decides nothing per write but which
    /// type to judge the value by.
    #[inline]
    pub(crate) fn writes(&self) -> Option<PortType> {
        self.0.writes
    }

    /// Whether the register holds a start value: a host made the cell
    /// holding one, or something has published to it. A kernel's
    /// initialization ([`Kernel::init`]) seeds only a cell that does
    /// not, deciding under the cell's lock.
    ///
    /// [`Kernel::init`]: crate::kernel::Kernel::init
    pub fn is_seeded(&self) -> bool {
        self.0.born_seeded || self.revision() > 0
    }

    /// The type the cell was made with and holds for life.
    #[inline]
    pub fn port_type(&self) -> PortType {
        self.0.ty
    }

    /// The revision of the last publication; zero for a cell nothing has
    /// published to.
    #[inline]
    pub fn revision(&self) -> u64 {
        self.0.revision.load(Ordering::Acquire)
    }

    /// A host's write: replace the cell's value, for every holder to
    /// read next.
    ///
    /// The value is held to the cell's type by the one rule of a typed
    /// write (`WriteError::admit`): a value that is not a stored form of
    /// the type is [`WriteError::TypeMismatch`], a carrier outside a
    /// narrow type's range is [`WriteError::OutOfRange`], and `slot`
    /// names the binding in either. A value taken is held as the type's
    /// carrier, as an input holds it (`u64` storage for a signed type
    /// as the `i64` with those bits), so every holder reads one shape of
    /// it. A refused value changes nothing: the
    /// cell keeps its value and its revision. `None` is taken by a cell
    /// of any type and clears it, as it clears an extern; a holder then
    /// reads the register as unset.
    ///
    /// The check is made before the value's lock is taken and is no part
    /// of the publication, which is `publish_established`'s
    /// (`cross_fiber_invalidation.md` §4). Returns the revision the
    /// publication made.
    ///
    /// A put is a change of the register whatever the value: the value
    /// is not compared with the one it replaces.
    ///
    /// A broadcast cell ([`CellRole::Broadcast`]) is written only by the
    /// pulls of the kernel that made it, and refuses this with
    /// [`WriteError::ReadOnly`].
    pub fn publish(&self, slot: &str, value: Value) -> Result<u64, WriteError> {
        let value = admit_by(slot, self.0.writes, value)?;
        Ok(self.publish_established(value))
    }

    /// Seed the register with its computed start, `value`, if it holds
    /// none yet ([`Self::is_seeded`]), and return the revision the seed
    /// made; `None`, writing nothing, when it is seeded already.
    ///
    /// The test and the write are one step under the value's lock, under
    /// which every publication also counts its revision, so two kernels
    /// initializing over one register seed it once, and a publication
    /// made before the seed is never overwritten by it. No value is
    /// compared: the test is of the cell's state.
    ///
    /// Unchecked, as [`Self::publish_established`] is: the caller held
    /// `value` to the cell's type.
    pub(crate) fn seed_established(&self, value: Value) -> Option<u64> {
        debug_assert!(
            value.fits_slot(self.0.ty),
            "a {} value seeded unchecked into a {} cell",
            value.type_name(),
            self.0.ty
        );
        let revision = {
            let mut guard = self.0.value.lock().unwrap();
            if self.0.born_seeded || self.0.revision.load(Ordering::Acquire) > 0 {
                return None;
            }
            *guard = value;
            self.0.revision.fetch_add(1, Ordering::Release) + 1
        };
        self.0
            .scope_intent_dirty
            .fetch_or(1u64 << self.0.bit, Ordering::Release);
        Some(revision)
    }

    /// Producer-side write of a value already established to be `None`
    /// or a stored form of the cell's type that fits it: replace the
    /// cell's value and bump the revision under the value's lock, then
    /// set the intent bit (`cross_fiber_invalidation.md` §4).
    ///
    /// This is a kernel's own publication, on its per-cycle path, and
    /// makes no check: each caller states why its value is of the cell's
    /// type. A host's write is [`Self::publish`].
    ///
    /// Returns the revision this publication made. The count is taken
    /// while the value's lock is held, so a revision names one value:
    /// a publisher that records the revision it is handed records its
    /// own write, and a write another holder makes after it shows as a
    /// newer revision.
    #[inline]
    pub(crate) fn publish_established(&self, value: Value) -> u64 {
        debug_assert!(
            value.fits_slot(self.0.ty),
            "a {} value published unchecked into a {} cell",
            value.type_name(),
            self.0.ty
        );
        let revision = {
            let mut guard = self.0.value.lock().unwrap();
            *guard = value;
            self.0.revision.fetch_add(1, Ordering::Release) + 1
        };
        self.0
            .scope_intent_dirty
            .fetch_or(1u64 << self.0.bit, Ordering::Release);
        revision
    }

    /// Consumer-side read: the cell's value and the revision it was
    /// published at, together ([`CellSnapshot`]), so a reader can record
    /// the revision it took alongside the value, without a second cell
    /// access.
    pub fn snapshot(&self) -> CellSnapshot {
        // The revision is loaded first and the value read after it.
        // Every publication counted in that revision wrote its value
        // before it was counted, so the value read is at least as new
        // as the revision says. A publication that lands between the
        // two reads leaves the pair with an older revision than its
        // value has, and the reader's next check refreshes again, once
        // more than it needed to. The other order would pair a newer
        // revision with an older value, and the reader would hold the
        // old value as current until some later publication.
        self.settle();
        let revision = self.0.revision.load(Ordering::Acquire);
        let value = self.0.value.lock().unwrap().clone();
        CellSnapshot { value, revision }
    }
}

/// The node and port that compute `program`'s output `name`. A name the
/// program has no output for panics with the text of
/// [`ReadError::UnknownOutput`](crate::kernel::ReadError::UnknownOutput),
/// which lists the outputs, as every engine's `pull` does.
fn output_port(program: &PolydatProgram, name: &str) -> (usize, usize) {
    match program.output_map.get(name) {
        Some(&at) => at,
        None => crate::kernel::unknown_output(
            name,
            program
                .listed_output_names()
                .iter()
                .map(|n| n.to_string())
                .collect(),
        ),
    }
}

/// The failure of a raw state write ([`PolydatState::set_input`]) of
/// `value` to input `idx`, bound to `cell`, which refuses it: a
/// broadcast cell, or one whose type does not admit the value. A panic
/// carrying the typed write's error. Compiled where the raw write is.
#[cfg(any(test, feature = "jit"))]
#[cold]
#[inline(never)]
fn refuse_raw_write(idx: usize, cell: &SharedCell, value: &Value) -> ! {
    let slot = format!("wire[{idx}]");
    let refusal = match cell.writes() {
        None => Err(WriteError::ReadOnly { slot }),
        Some(ty) => WriteError::check(&slot, ty, value),
    };
    match refusal {
        Err(e) => panic!("raw write to a cell-bound input: {e}"),
        Ok(()) => unreachable!("called for a write the cell refuses"),
    }
}

/// The typed write's rule (`WriteError::admit`) for a slot that writes
/// by `writes`, the type its binding carries: `None` is a slot bound to
/// a broadcast cell, which refuses every value with
/// [`WriteError::ReadOnly`] before judging it.
///
/// Both refusals leave by the one path a type's refusal takes, so a
/// write to a writable slot pays for the read-only rule only the test
/// of `writes` that the match on its type makes anyway.
#[inline(always)]
pub(crate) fn admit_by(
    slot: &str,
    writes: Option<PortType>,
    value: Value,
) -> Result<Value, WriteError> {
    judge_by(writes, value).map_err(|value| refuse_write(slot, writes, value))
}

/// [`admit_by`]'s judgement without its error: the value as a slot that
/// writes by `writes` holds it, or the value back when the slot refuses
/// it, for [`refuse_write`] to say why.
///
/// A per-cycle writer that returns `Result<(), WriteError>` matches on
/// this and returns `refuse_write`'s error from its refusal branch, so
/// the value it takes is never held in a `Result<Value, WriteError>`.
/// That type's `Ok` holds the `Value` at offset 8, behind a word
/// discriminant it shares with the tag of
/// [`RefusedValue`](crate::kernel::RefusedValue), and a write that
/// takes the value out of one copies the 40-byte value once more on the
/// way to the slot.
#[inline(always)]
fn judge_by(writes: Option<PortType>, value: Value) -> Result<Value, Value> {
    match writes {
        Some(ty) => value.stored_as(ty),
        None => Err(value),
    }
}

/// The error of [`admit_by`] for a value it refuses: read-only for a
/// slot with no type to write by, and the type's own refusal otherwise.
#[cold]
#[inline(never)]
fn refuse_write(slot: &str, writes: Option<PortType>, value: Value) -> WriteError {
    match writes {
        None => WriteError::ReadOnly {
            slot: slot.to_string(),
        },
        Some(ty) => match WriteError::admit(slot, ty, value) {
            Err(e) => e,
            Ok(_) => unreachable!("called for a value the type refuses"),
        },
    }
}

/// Whether a write to an input slot is taken, and by which type, as the
/// slot's binding decided it: the interpreter's
/// [`PolydatState::slot_writes`] and a compiled kernel's extern table
/// answer it alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotWrites {
    /// Held to the slot's declared type, which its program says: the
    /// slot is its own register.
    Declared,
    /// Held to this type: the type of the cell the slot is bound to,
    /// which is the register's, or the slot's own where the answer
    /// already knows it.
    Typed(PortType),
    /// Refused: the slot is bound to a broadcast cell, which only the
    /// kernel that made it writes ([`WriteError::ReadOnly`]).
    ReadOnly,
}

/// Per-node cone metadata for cell-bound input dependencies.
///
/// Built lazily on first `check_cell_clean` per node and
/// cached in [`EngineCore::cell_cones`]; invalidated by
/// clearing the cache whenever cells are attached or detached.
///
/// The structure groups a node's cell-bound input dependencies
/// by the defining scope's `intent_dirty` Arc (compared by
/// `Arc::ptr_eq`). Each group carries the bulk-check
/// `interest_mask` for the scope plus per-cell drill-down
/// entries — implementing the bulk-mask + per-cell-revision
/// protocol from `cross_fiber_invalidation.md` §5.
#[derive(Debug, Default, Clone)]
pub(crate) struct CellCone {
    /// Cells grouped by defining-scope's `intent_dirty`. Empty
    /// = no cell-bound deps; check returns trivially clean.
    pub(crate) groups: Vec<CellConeGroup>,
}

#[derive(Debug, Clone)]
pub(crate) struct CellConeGroup {
    /// Defining scope's `intent_dirty` vector (Arc cloned from
    /// the cells). Bulk-mask check: AND this against
    /// `interest_mask`; if zero, every cell in this group is
    /// clean for this consumer (modulo last_seen) — skip the
    /// drill-down.
    pub(crate) intent_dirty: Arc<AtomicU64>,
    /// OR of `1 << cell.bit` for every cell in this group.
    pub(crate) interest_mask: u64,
    /// Per-cell drill-down entries. Each gives the bit position
    /// in `intent_dirty` plus the input slot index where the
    /// cell is attached, for revision compare against
    /// `last_seen`.
    pub(crate) cells: Vec<CellConeEntry>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CellConeEntry {
    pub(crate) bit: u8,
    pub(crate) input_slot: usize,
}

/// One named shared cell: what a kernel lists of its cells
/// ([`Kernel::shared_cells`](crate::kernel::Kernel::shared_cells),
/// [`Kernel::cells_in_scope`](crate::kernel::Kernel::cells_in_scope)) and
/// what a subcontext builder reports of its parent's. It is propagated
/// through the parent → child scope chain, so a descendant whose
/// program declares a matching input slot can attach the cell —
/// even when intermediate scopes' bodies never name it and so
/// have no input slot for it themselves.
///
/// Without this carrier, an ancestral `shared X := …` cell
/// becomes invisible past the first intermediate scope under
/// the closure-binding economy. With it, every spawn step
/// computes "every cell visible at this scope" and threads the
/// full set forward — the cascade is transitive by
/// construction.
///
/// The cell's type is the cell's own ([`Self::port_type`]): an entry
/// carried through a scope whose slot for the name has another type,
/// such as a converted (`dyn`) one, still names the type the cell was
/// made with.
#[derive(Clone, Debug)]
pub struct SharedCellEntry {
    /// The binding's name.
    pub name: String,
    /// The cell.
    pub cell: SharedCell,
}

impl SharedCellEntry {
    /// The type of the cell, which it was made with and keeps for life.
    #[inline]
    pub fn port_type(&self) -> PortType {
        self.cell.port_type()
    }

    /// Publish `value` to the cell as a host's write, held to the cell's
    /// type and naming this binding in a refusal
    /// ([`SharedCell::publish`]).
    pub fn publish(&self, value: Value) -> Result<u64, WriteError> {
        self.cell.publish(&self.name, value)
    }
}

/// Set by a host runtime that catches worker panics and renders the full
/// enriched diagnostic itself (the `errors:` block). When set, the
/// re-raise hook below prints nothing for an enriched re-raise: the
/// host reports the failure, once, from the panic or the error it
/// receives. Bare polydat consumers never set it and keep the hook's
/// full print.
static PANIC_REPORTING_DOWNSTREAM: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Declare that the host reports a node's failure itself, so polydat
/// prints nothing for it.
///
/// A node that fails while a kernel evaluates it panics, and the engine
/// catches the panic, adds the node as the program wrote it and the
/// values it was called with, and raises it again: to the host, as a
/// panic of a pull or as the error of a call that catches it, such as
/// [`eval_const_expr`](crate::dsl::compile::eval_const_expr)
/// (`EmbeddingError::BuildValue`) or a build's `KernelError`. With `on`
/// false, the default, the process's panic hook prints that enriched
/// re-raise to stderr. With `on` true it prints nothing: the cause
/// reaches the host once, in the panic or the error it receives, whole,
/// with the node and its inputs. A resolve failure of a dataset node
/// (`dataset_open`, `dataset_group_open`) is also an audit record at
/// `Debug` (`library::support::audit`), which a host's sink receives
/// and filters as it filters any other.
pub fn set_panic_reporting_downstream(on: bool) {
    PANIC_REPORTING_DOWNSTREAM.store(on, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// True while a node eval runs inside the enrichment
    /// catch_unwind in `eval_node`. The suppression hook checks
    /// this to swallow the raw std panic-hook print (bare payload
    /// + backtrace pointer at the original panic site) — that
    /// same panic is about to be caught, enriched with
    /// node/output/input context, and re-raised via `panic_any`,
    /// which fires the hook again with this flag clear. Net
    /// effect: exactly ONE hook print, and it's the enriched one.
    static EVAL_PANIC_CAPTURE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// One-shot marker armed just before the enriched re-raise
    /// when a downstream reporter exists: the hook prints nothing for
    /// that panic, which the host reports.
    static RERAISE_QUIET: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// The member of a native cone, or the step of a compiled kernel,
    /// whose failure was last enriched (`compile::Attribution`): which
    /// of a cone's members failed, for the interpreter's choice among a
    /// read's failures (engines.md §3.4).
    static FAILED_MEMBER: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The interpreter's failures of the reads under way on this thread,
    /// each as the failing or waiting node it marks: kept here rather
    /// than in the kernel, so recording one hands the node's evaluation
    /// nothing of the kernel.
    static READ_FAILURES: std::cell::RefCell<Vec<ReadFailure>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A node an interpreter read left not current because of a failure:
/// one that failed, with its message, or one that waits for one.
struct ReadFailure {
    /// The kernel state (`EngineCore::failure_id`) the node belongs to.
    core: u64,
    node: usize,
    /// The failure's place in the program's canonical order: the
    /// node's, or the failing member's of a native cone.
    rank: usize,
    /// The enriched message, for a node that failed; `None` for one
    /// that waits for a failure upstream of it.
    message: Option<String>,
}

/// Record that step or member `step` of a compiled kernel or a native
/// cone failed: read by the interpreter when the failing node is a
/// cone, to place the failure in the canonical order.
pub(crate) fn note_failed_member(step: usize) {
    FAILED_MEMBER.with(|m| m.set(step));
}

/// Record that `node` of the state `core` failed with `message`, at
/// `rank` in the canonical order, or, with no message, that it waits
/// for a failure: out of line, so the node's evaluation pays nothing
/// for it.
#[cold]
#[inline(never)]
fn record_failure(core: u64, node: usize, rank: usize, message: Option<String>) {
    READ_FAILURES.with(|f| {
        f.borrow_mut().push(ReadFailure {
            core,
            node,
            rank,
            message,
        })
    });
}

/// Node `node_idx` of `program` failed with `payload`, called with
/// `inputs`: record its enriched failure for the state `core` and give
/// its outputs `None`. Out of line, and handed only what it needs, so
/// the node's evaluation pays nothing for it.
#[cold]
#[inline(never)]
fn failed_node(
    payload: Box<dyn std::any::Any + Send>,
    program: &PolydatProgram,
    node_idx: usize,
    inputs: &[Value],
    outputs: &mut [Value],
    core: u64,
) {
    // A native cone re-raises its member's failure already enriched
    // with the member's name, its inputs, and this program's context
    // (engines.md §3.4); the cone itself is not a frame, so the report
    // reads as it does on every other engine.
    let enriched = if program.nodes[node_idx].fusion_subgraph().is_some()
        && payload
            .downcast_ref::<String>()
            .is_some_and(|s| s.contains(ENRICHED_INPUTS))
    {
        *payload.downcast::<String>().expect("checked above")
    } else {
        note_failed_member(0);
        enrich_eval_panic(payload, program, node_idx, inputs)
    };
    let rank = program.node_rank(node_idx, FAILED_MEMBER.with(|m| m.get()));
    record_failure(core, node_idx, rank, Some(enriched));
    for slot in outputs {
        *slot = Value::None;
    }
}

/// Whether a node of `wiring` reads a node of the state `core` that a
/// failure left waiting. Out of line: asked only while a read has a
/// failure.
#[cold]
#[inline(never)]
fn reads_a_failure(core: u64, wiring: &[WireSource]) -> bool {
    READ_FAILURES.with(|f| {
        let f = f.borrow();
        wiring.iter().any(|s| match s {
            WireSource::NodeOutput(up, _) => f.iter().any(|r| r.core == core && r.node == *up),
            WireSource::Input(_) => false,
        })
    })
}

static NEXT_FAILURE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A new state's identity among the failures recorded on a thread.
pub(crate) fn next_failure_id() -> u64 {
    NEXT_FAILURE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Install (once, process-wide) a panic hook that chains to the
/// previously installed hook unless the current thread is inside
/// the wrapped node eval, in which case it stays quiet: the panic is
/// about to be caught and reported, enriched, by the engine. It is
/// quiet too for an enriched re-raise ([`reraise_enriched`]) while the
/// host reports failures itself ([`set_panic_reporting_downstream`]).
///
/// The hook is installed on the first armed eval; every later eval
/// pays only the inlined "already installed" test, and the install
/// itself stays out of the read path.
#[inline]
fn install_eval_panic_hook() {
    if !EVAL_PANIC_HOOK.is_completed() {
        install_eval_panic_hook_cold();
    }
}

/// Whether [`install_eval_panic_hook`] has installed the hook.
static EVAL_PANIC_HOOK: std::sync::Once = std::sync::Once::new();

/// The one-time install behind [`install_eval_panic_hook`].
#[cold]
#[inline(never)]
fn install_eval_panic_hook_cold() {
    EVAL_PANIC_HOOK.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            // The marker is for this panic alone, so it is taken
            // whichever way the hook goes: a re-raise a capture
            // swallows leaves none armed for the next panic.
            let reraise = RERAISE_QUIET.with(|c| c.replace(false));
            if EVAL_PANIC_CAPTURE.with(|c| c.get()) {
                // Quiet: the engine that armed the capture reports it.
            } else if reraise {
                // Quiet: the host renders the enriched diagnostic
                // from the panic or the error it receives, and a
                // line here would be a second copy of it.
            } else {
                prev(info);
            }
        }));
    });
}

/// RAII guard arming the suppression hook for one wrapped eval.
/// Saves and restores the previous flag value: nodes that drive
/// sub-kernels (comprehensions, gk-call) nest evals, and each
/// level's catch_unwind must see its own panics suppressed.
pub(crate) struct EvalPanicCaptureGuard {
    prev: bool,
}

impl EvalPanicCaptureGuard {
    #[inline]
    pub(crate) fn arm() -> Self {
        install_eval_panic_hook();
        let prev = EVAL_PANIC_CAPTURE.with(|c| c.replace(true));
        Self { prev }
    }
}

impl Drop for EvalPanicCaptureGuard {
    #[inline]
    fn drop(&mut self) {
        EVAL_PANIC_CAPTURE.with(|c| c.set(self.prev));
    }
}

/// The text of a panic payload: a `String` or a `&str`, else a marker.
pub(crate) fn panic_payload_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&'static str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "<non-string panic payload>".into())
}

/// The line [`enrich_panic`] ends a message with, before the inputs: a
/// payload that holds it is enriched already (a native cone's member's
/// failure), and is not enriched again.
const ENRICHED_INPUTS: &str = "\n  ↳ inputs: [";

/// How a run-time failure names the node of the function `function`
/// that computes `outputs` (sorted): what the program wrote for it, as
/// the compiler labelled it and a build refusal names it
/// (`PolydatAssembler::label_call`), from `labels`, keyed by output
/// name: the binding, `'checked' (assert_in_range)`, or the call at its
/// position, `` `assert_in_range(…)` at line 2, col 10 ``, for a call
/// nested in an expression or in a module's body, or "a `to_f64` the
/// compiler placed". A node no label covers, one a host built from
/// parts, is named by the outputs the program names,
/// `'r' (hash)`, a member's as written, `'p.min'`
/// ([`wire_as_written`](super::wire_as_written)), else as one the
/// compiler placed, and a node with no output at all as "a `hash` with
/// no declared output". Never a name
/// the compiler made up (`n__anon_0`, `__str_to_u64`'s node), of a node
/// or of its function (`__port_x`, a passthrough: `'x'`, or "a value the
/// compiler placed").
pub(crate) fn failure_label(
    function: &str,
    outputs: &[impl AsRef<str>],
    labels: &std::collections::HashMap<String, String>,
) -> String {
    if let Some(label) = outputs.iter().find_map(|o| labels.get(o.as_ref())) {
        return label.clone();
    }
    let written: Vec<String> = outputs
        .iter()
        .filter_map(|o| super::wire_as_written(o.as_ref()))
        .collect();
    // A function the compiler names (`__port_x`, a passthrough) is no
    // function the program wrote, and is not shown.
    let shown_function = super::is_written_name(function);
    if !written.is_empty() && shown_function {
        format!("'{}' ({function})", written.join(", "))
    } else if !written.is_empty() {
        format!("'{}'", written.join(", "))
    } else if !shown_function {
        "a value the compiler placed".to_string()
    } else if outputs.is_empty() {
        format!("a `{function}` with no declared output")
    } else {
        format!("a `{function}` the compiler placed")
    }
}

/// Build the rich diagnostic message for a node-level eval panic, on
/// every engine (engines.md §3.4): the original payload, the node as
/// the program wrote it, `shown` ([`failure_label`]), the program's
/// diagnostic context (typically the source path / scope label), and
/// the input values, already formatted (the interpreter's `Value`s
/// through [`format_value_for_diag`], a compiled kernel's slots through
/// its decoder). This is what the user sees instead of the bare panic
/// payload, and it reads the same whichever engine raised it.
///
/// It names no source location of polydat's own. Native code that
/// fails in an inline check (a division by zero, `is_positive`) has no
/// Rust frame to name, so a location could not be the same on every
/// engine; and what a program's author acts on is the binding or call,
/// and the values it was called with, which the message holds.
pub(crate) fn enrich_panic(
    payload: Box<dyn std::any::Any + Send>,
    shown: &str,
    context: &str,
    inputs: &[String],
) -> String {
    let original = panic_payload_text(payload.as_ref());
    let mut input_label = String::new();
    for (i, v) in inputs.iter().enumerate() {
        if i > 0 {
            input_label.push_str(", ");
        }
        input_label.push_str(&format!("[{i}]={v}"));
    }
    format!("{original}\n  ↳ in {shown} while evaluating {context}{ENRICHED_INPUTS}{input_label}]")
}

/// Re-raise an enriched message as the interpreter does: through
/// `panic_any`, so the hook prints it once, or prints nothing when the
/// host reports it ([`set_panic_reporting_downstream`]).
pub(crate) fn reraise_enriched(enriched: String) -> ! {
    if PANIC_REPORTING_DOWNSTREAM.load(std::sync::atomic::Ordering::Relaxed) {
        RERAISE_QUIET.with(|c| c.set(true));
    }
    std::panic::panic_any(enriched)
}

/// The interpreter's enrichment: the node as the program wrote it, from
/// its outputs and the program's labels, the inputs as the `Value`s it
/// was called with.
fn enrich_eval_panic(
    payload: Box<dyn std::any::Any + Send>,
    program: &PolydatProgram,
    node_idx: usize,
    inputs: &[Value],
) -> String {
    let Some(node) = program.nodes.get(node_idx) else {
        let inputs: Vec<String> = inputs.iter().map(format_value_for_diag).collect();
        let shown = format!("an unknown node #{node_idx}");
        return enrich_panic(payload, &shown, program.context(), &inputs);
    };
    let mut output_names: Vec<&str> = program
        .output_map_iter()
        .filter_map(|(name, (n_idx, _))| {
            if *n_idx == node_idx {
                Some(name.as_str())
            } else {
                None
            }
        })
        .collect();
    output_names.sort();
    let shown = failure_label(&node.meta().name, &output_names, program.failure_labels());
    let inputs: Vec<String> = inputs.iter().map(format_value_for_diag).collect();
    enrich_panic(payload, &shown, program.context(), &inputs)
}

/// Format a `Value` into a short diagnostic string, in the program's
/// words, never a Rust form: the type's keyword and the value, `u64 20`,
/// `f64 2.5`, `bool true`, `str "twelve"` (quoted, and cut after 40
/// characters), `None`, and `a vec_u64` for a value of any other type,
/// whose contents are not shown.
pub(crate) fn format_value_for_diag(v: &Value) -> String {
    match v {
        Value::U64(n) => format!("u64 {n}"),
        Value::F64(n) => format!("f64 {n:?}"),
        Value::Bool(b) => format!("bool {b}"),
        Value::Str(s) => {
            let trimmed: String = s.chars().take(40).collect();
            if s.chars().count() > 40 {
                format!("str {trimmed:?}…")
            } else {
                format!("str {trimmed:?}")
            }
        }
        Value::None => "None".to_string(),
        other => match other.port_type() {
            Some(t) => format!("a {}", t.to_keyword()),
            None => "a value".to_string(),
        },
    }
}

/// A cell's `value` as a slot of type `slot` holds it: the slot type's
/// carrier ([`Value::stored_as`]), as the compiled engines decode a
/// cell's value by the slot's type. An unsigned cell's value read by a
/// signed slot is the `i64` with its bits, and a register word is under
/// the slot's lane view. The binder admitted the cell's type, so every
/// value of it is a stored form of `slot`; a value that is not is
/// handed on as it is. Out of line: only a slot bound to a cell of
/// another type reads through it.
#[cold]
#[inline(never)]
fn held_as(value: Value, slot: PortType) -> Value {
    value.stored_as(slot).unwrap_or_else(|value| value)
}

/// Shared evaluation state for all Polydat engines. Contains the node
/// output buffers, input values, and the eval loop.
/// Engine types wrap this and provide their own invalidation strategy.
///
/// What a cycle writes (the output values, the clean flags, the inputs,
/// the gathered inputs) is in cache lines of its own
/// ([`Lines`](crate::kernel::lines::Lines)), and so is the struct, for
/// the failure flag a read sets: a state another thread runs never
/// shares a line this one writes, as the compiled engines' states never
/// do. What no cycle writes (the lists of node buffers, the defaults,
/// the cells) is only read, and a line two cores only read stays in
/// both their caches.
#[repr(align(128))]
pub(crate) struct EngineCore {
    /// Per-node output value buffers, reused across evaluations: one
    /// array per node, its outputs in port order, each in lines of its
    /// own.
    pub(crate) buffers: Vec<crate::kernel::lines::Lines<Value>>,
    /// Per-node: true = cached output is valid, false = needs eval.
    pub(crate) node_clean: crate::kernel::lines::Lines<bool>,
    /// Current input values (coordinates + captures, all unified).
    /// For a cell-bound slot this entry is unused: the cell is the
    /// slot's only register (`read_input` reads it, `set_input`
    /// publishes to it).
    pub(crate) inputs: crate::kernel::lines::Lines<Value>,
    /// Default values for each input (used by reset_inputs).
    pub(crate) input_defaults: Vec<Value>,
    /// Each input's declared type: what a read of a cell-bound slot
    /// holds the cell's value as (`read_input`), where the cell's type
    /// is a narrower one the slot reads every value of
    /// (`WriteError::check_cell`).
    pub(crate) input_types: Arc<[PortType]>,
    /// Optional cross-kernel shared cell per input slot. `None`
    /// = local-only input (the common case). `Some(cell)` =
    /// the slot is bound to a shared cell; writes propagate
    /// through the cell to whatever other kernels share it.
    pub(crate) shared_cells: Vec<Option<SharedCell>>,
    /// Per-output broadcast cell (cross_fiber_invalidation.md §3.1). Indexed
    /// by output position in `program.output_list`. `Some(cell)`
    /// = the output broadcasts its value to descendants via
    /// the cell whenever the owner pulls the output; `None` =
    /// no broadcast subscribers were set up (no descendant
    /// scope binds against this output's name).
    ///
    /// `materialize_wiring_from_outer` plumbs the same `Arc<SharedCell>`
    /// onto the matching input slot on the inner kernel — at
    /// that point both ends share the storage. Inner reads
    /// transparently through the cell on every `read_input`;
    /// outer's `pull` writes the freshly computed value into
    /// the cell so subsequent inner reads return the current
    /// value with no traversal.
    pub(crate) output_cells: Vec<Option<SharedCell>>,
    /// Per output, whether a descendant has asked for its cell: from
    /// the first ask on, every pull of the output publishes through it.
    /// Set under `output_ask` after the ask's publication.
    pub(crate) output_asked: Box<[AtomicBool]>,
    /// Held while a first ask decides what the cell holds and marks it
    /// asked, so concurrent first asks under one parent hand out the
    /// cell only once it holds the output's current value or `None`.
    pub(crate) output_ask: Mutex<()>,
    /// Whether a descendant has asked for one of `output_cells`: the one
    /// check a pull makes before publishing, false for every kernel
    /// with no subscope under it.
    pub(crate) broadcasting: AtomicBool,
    /// Pre-allocated scratch buffer for node input gathering.
    pub(crate) input_scratch: crate::kernel::lines::Lines<Value>,
    /// Per node, the scratch entries the node declared through
    /// `scratch_layout` (a native cone's own slot buffer and its
    /// members' entries): storage belongs to the state, never to the
    /// node, which is shared by every state of the program (axiom S3).
    /// A node's entries, which its evaluation rewrites, are in cache
    /// lines of their own, as a cone's slot buffer is.
    pub(crate) node_scratch: Vec<crate::kernel::lines::Lines<crate::ast::ScratchBuf>>,
    /// This scope's intent-dirty bit-vector. One `AtomicU64`
    /// word per 64 cells allocated by this scope; new words
    /// are appended on demand by [`Self::allocate_cell_bit`].
    /// Each cell carries a clone of the specific `Arc<AtomicU64>`
    /// for its word (and its bit-within-word). Consumer fibers'
    /// bulk-mask check (per `cross_fiber_invalidation.md` §5)
    /// groups cells by `Arc::ptr_eq` of their word and ANDs
    /// the loaded word against the cone's interest mask for
    /// that word.
    ///
    /// The `Vec<Arc<...>>` shape — rather than a single
    /// `Arc<Vec<AtomicU64>>` — lets cells take a stable
    /// per-word handle that the scope can grow without
    /// invalidating any existing cell's reference.
    pub(crate) scope_intent_words: Vec<Arc<AtomicU64>>,
    /// Next bit position to allocate from
    /// [`Self::scope_intent_words`]. Word index is
    /// `next_cell_bit / 64`; bit within word is
    /// `next_cell_bit % 64`. Monotonic; bits are never reused
    /// within a scope's lifetime.
    pub(crate) next_cell_bit: u32,
    /// Per input slot, the revision of the slot's cell this state last
    /// observed or published itself; 0 for one it has not. Written by
    /// `check_cell_clean` when it finds a cell moved, by a write through
    /// a cell-bound slot with the revision the write made, and reset to
    /// 0 when a cell is attached to the slot.
    ///
    /// Keyed by slot, not by cell, so an entry names the cell the slot
    /// holds now and no other: a cell freed and another made at its
    /// address cannot inherit a revision recorded for the first.
    /// Per-fiber state, no contention.
    pub(crate) last_seen: Vec<u64>,
    /// Per-node cone metadata for cell-bound input deps. Lazy:
    /// `None` until first `check_cell_clean` for that node;
    /// then built once and reused. Cleared in bulk on any
    /// attach/detach of shared cells.
    pub(crate) cell_cones: Vec<Option<CellCone>>,
    /// This state's identity among the failures recorded on a thread
    /// (`READ_FAILURES`).
    pub(crate) failure_id: u64,
    /// A node failed in the read under way: the read reports it when
    /// its evaluation ends ([`Self::raise_failures`]).
    pub(crate) failed: bool,
}

// The core is `Send` and `Sync` by its fields, with no `unsafe impl`:
// every mutation goes through `&mut self` except a first ask for an
// output's cell, which publishes and marks the output asked under
// `output_ask`. Hosts rely on that: a scope parent is an `Arc` shared by
// every fiber bound under it, and `Kernel: Sync` promises it on every
// engine (native_scope_trees.md §4a). A field Rust cannot share, such
// as a raw pointer or a `Cell`, fails this assertion rather than
// breaking that promise silently.
const _: () = {
    const fn shared_between_threads<T: Send + Sync>() {}
    shared_between_threads::<EngineCore>()
};

impl EngineCore {
    /// Allocate the next bit position from this scope's
    /// intent-dirty vector for a newly-created cell. Returns
    /// the specific word's `Arc<AtomicU64>` plus the bit
    /// position within that word. Grows
    /// [`Self::scope_intent_words`] on demand — each new word
    /// is a freshly-allocated `Arc<AtomicU64>` so existing
    /// cells' references stay stable.
    pub(crate) fn allocate_cell_bit(&mut self) -> (Arc<AtomicU64>, u8) {
        let bit = self.next_cell_bit;
        let word_idx = (bit / 64) as usize;
        let bit_in_word = (bit % 64) as u8;
        while self.scope_intent_words.len() <= word_idx {
            self.scope_intent_words.push(Arc::new(AtomicU64::new(0)));
        }
        let word = self.scope_intent_words[word_idx].clone();
        self.next_cell_bit += 1;
        (word, bit_in_word)
    }

    /// Construct a new `SharedCell` of type `ty` bound to this scope's
    /// intent-dirty vector. Convenience wrapper that allocates
    /// a fresh bit and builds the cell — every cell creation
    /// site goes through here so the scope's bit allocator
    /// stays the single source of truth.
    ///
    /// `initial` is not checked: the caller hands over an input slot's
    /// current value for a `shared` binding of the slot's type. The
    /// cell is a register that is not seeded
    /// ([`SharedCell::established`]). An output's broadcast cell is
    /// made by `seed_output_cells`.
    pub(crate) fn make_shared_cell(&mut self, ty: PortType, initial: Value) -> SharedCell {
        let (word, bit) = self.allocate_cell_bit();
        SharedCell::established(ty, initial, word, bit)
    }
}

impl EngineCore {
    /// Read an input slot's current value, transparent to whether
    /// it's a plain slot or backed by a `SharedCell`. The
    /// canonical read path used by both `eval_node` and
    /// `PolydatState::get_input` — there's no separate "refresh" step
    /// the caller must remember; the cell is queried on every
    /// read.
    ///
    /// Cost: one Mutex lock per read on shared slots; a clone of
    /// `inputs[idx]` on plain slots (Value's clone is cheap —
    /// Arc-based for vectors, primitive copy otherwise).
    #[inline]
    pub(crate) fn read_input(&self, idx: usize) -> Value {
        Self::read_input_of(&self.shared_cells, &self.input_types, &self.inputs, idx)
    }

    /// [`Self::read_input`] over the fields it reads, so a caller that
    /// holds another field mutably (the gather of a node's inputs into
    /// `input_scratch`) reads an input without a borrow of the whole
    /// core.
    #[inline(always)]
    fn read_input_of(
        shared_cells: &[Option<SharedCell>],
        input_types: &[PortType],
        inputs: &[Value],
        idx: usize,
    ) -> Value {
        if let Some(cell) = shared_cells.get(idx).and_then(|c| c.as_ref()) {
            return cell.read_as(input_types.get(idx).copied());
        }
        inputs[idx].clone()
    }

    /// Build the cone metadata for `node_idx` — the per-scope
    /// groups of cell-bound input dependencies, derived from
    /// `program.input_provenance[node_idx]` and the cells
    /// currently attached on this engine.
    ///
    /// Returns an empty `CellCone { groups: [] }` for nodes
    /// with no cell-bound deps (the common case).
    fn build_cell_cone(&self, program: &PolydatProgram, node_idx: usize) -> CellCone {
        let empty = crate::kernel::ProvMask::empty();
        let prov = program.input_provenance.get(node_idx).unwrap_or(&empty);
        let mut groups: Vec<CellConeGroup> = Vec::new();
        // Iterate set bits of `prov` directly: each bit is an
        // input slot that flows into this node transitively.
        for input_idx in prov.iter_ones() {
            let Some(Some(cell)) = self.shared_cells.get(input_idx) else {
                continue;
            };
            // Group by Arc-pointer identity of scope_intent_dirty.
            let group_idx = groups
                .iter()
                .position(|g| Arc::ptr_eq(&g.intent_dirty, &cell.0.scope_intent_dirty));
            let i = match group_idx {
                Some(i) => i,
                None => {
                    groups.push(CellConeGroup {
                        intent_dirty: cell.0.scope_intent_dirty.clone(),
                        interest_mask: 0,
                        cells: Vec::new(),
                    });
                    groups.len() - 1
                }
            };
            groups[i].interest_mask |= 1u64 << cell.0.bit;
            groups[i].cells.push(CellConeEntry {
                bit: cell.0.bit,
                input_slot: input_idx,
            });
        }
        CellCone { groups }
    }

    /// Cross-fiber check: return `true` if this fiber's
    /// `last_seen` is up-to-date for every cell in `node_idx`'s
    /// cone (no cross-fiber writes since last observation).
    /// Returns `false` if any cell's revision has advanced,
    /// updating `last_seen` to reflect the new revisions in
    /// preparation for the caller's re-evaluation.
    ///
    /// Per cross_fiber_invalidation.md §5: bulk-mask check
    /// (one Acquire load + AND per scope group) early-outs
    /// when nothing in the scope is dirty; per-cell drill-down
    /// runs only on set bits.
    fn check_cell_clean(&mut self, program: &PolydatProgram, node_idx: usize) -> bool {
        // Lazy build the cone metadata.
        if self.cell_cones.len() <= node_idx {
            self.cell_cones.resize_with(node_idx + 1, || None);
        }
        if self.cell_cones[node_idx].is_none() {
            let cone = self.build_cell_cone(program, node_idx);
            self.cell_cones[node_idx] = Some(cone);
        }

        // First pass: walk the cone, collect mismatches. The
        // immutable borrow of `self.cell_cones`,
        // `self.shared_cells`, and `self.last_seen` coexist
        // because they're disjoint fields of `self`.
        let mut dirty: Vec<(u64, usize)> = Vec::new();
        {
            let cone = self.cell_cones[node_idx].as_ref().unwrap();
            for group in &cone.groups {
                let intent = group.intent_dirty.load(Ordering::Acquire);
                let masked = intent & group.interest_mask;
                if masked == 0 {
                    continue;
                }
                for entry in &group.cells {
                    if masked & (1u64 << entry.bit) == 0 {
                        continue;
                    }
                    let Some(Some(cell)) = self.shared_cells.get(entry.input_slot) else {
                        continue;
                    };
                    let r = cell.revision();
                    if r != self.seen_revision(entry.input_slot) {
                        dirty.push((r, entry.input_slot));
                    }
                }
            }
        }
        let clean = dirty.is_empty();
        // Second pass: update last_seen for every cell whose
        // revision we observed has advanced. Done in a
        // separate pass to release the cone borrow above.
        //
        // Updating `last_seen` CONSUMES the dirty signal for this
        // fiber, so the re-evaluation it triggers must reach every
        // memoized node between the dirty slot and any consumer —
        // not just the node that happened to check first. The
        // caller only re-evaluates the CHECKED node; its recursive
        // upstream walk re-checks each parent's own cone, which
        // reads the just-updated `last_seen` and comes back clean,
        // so without this pass the intermediate buffers stay stale
        // and the checked node recomputes from stale parents.
        // Mirror `set_input`'s write-side rule on the read side: a
        // detected cross-fiber write invalidates every node whose
        // transitive input provenance covers the dirty slot.
        if !clean {
            self.take_moved_cells(program, dirty);
        }
        clean
    }

    /// The second pass of `check_cell_clean`, for the cells it found
    /// moved, each as `(revision, input slot)`: record each revision as
    /// seen and mark every node over a moved slot not current. Out of
    /// line, so the memoized read keeps only the first pass.
    #[cold]
    #[inline(never)]
    fn take_moved_cells(&mut self, program: &PolydatProgram, moved: Vec<(u64, usize)>) {
        // Exact multi-word mask, so slots >= 64 invalidate too.
        let mut dirty_mask = crate::kernel::ProvMask::empty();
        for (r, slot) in moved {
            self.note_seen(slot, r);
            dirty_mask.set(slot);
        }
        for (node_clean, prov) in self
            .node_clean
            .iter_mut()
            .zip(&program.input_provenance)
            .take(program.nodes.len())
        {
            if prov.intersects(&dirty_mask) {
                *node_clean = false;
            }
        }
    }

    /// Mark `cell_cones` as stale. Called after any change to
    /// `shared_cells` that could affect the per-node cone
    /// metadata (attach, detach). Next `check_cell_clean` on
    /// any node will rebuild on demand.
    pub(crate) fn invalidate_cell_cones(&mut self) {
        for cone in self.cell_cones.iter_mut() {
            *cone = None;
        }
    }

    /// The revision of input `slot`'s cell this state last observed or
    /// made itself; 0 when it has done neither.
    #[inline]
    fn seen_revision(&self, slot: usize) -> u64 {
        self.last_seen.get(slot).copied().unwrap_or(0)
    }

    /// Record `revision` as the one this state holds input `slot`'s cell
    /// at: one it observed, or one its own write made, so that it does
    /// not take its own write for another holder's.
    #[inline]
    pub(crate) fn note_seen(&mut self, slot: usize, revision: u64) {
        if slot >= self.last_seen.len() {
            self.last_seen.resize(slot + 1, 0);
        }
        self.last_seen[slot] = revision;
    }

    /// Evaluate a node by index. Shared by all engines.
    ///
    /// Checks the clean flag, evaluates every upstream node, then runs
    /// the node itself ([`Self::run_node`]). This is the only part of a
    /// node's evaluation that recurses, so a chain of nodes costs this
    /// frame per level and nothing more: the gather, the `None` guard
    /// and the panic capture live in `run_node`'s frame, which is
    /// entered once per node and never nests in itself.
    pub fn eval_node(&mut self, program: &PolydatProgram, node_idx: usize) {
        if self.node_clean[node_idx] {
            // Memoization hit candidate — confirm cell-bound
            // inputs in this node's cone are still at the
            // revisions this fiber last observed. If any
            // producer fiber has bumped a cell's revision since
            // then, force a re-eval (the cache is stale even
            // though `node_clean` is true) per
            // cross_fiber_invalidation.md §5.
            if self.check_cell_clean(program, node_idx) {
                return;
            }
            self.node_clean[node_idx] = false;
        }

        // The wires gathered: a late node's number and constants are
        // bound at initialization, not read (`PolydatProgram::gathered`).
        let wiring = &program.gathered[node_idx];
        for source in wiring.iter() {
            if let WireSource::NodeOutput(upstream_idx, _) = source {
                self.eval_node(program, *upstream_idx);
            }
        }
        self.run_node(program, node_idx, wiring);
    }

    /// Run one node whose upstream nodes are current: gather its inputs,
    /// apply the `None` guard, and evaluate it under the panic capture.
    ///
    /// Out of line in a debug build, so that [`Self::eval_node`]'s
    /// recursion does not carry this frame once per level of a chain:
    /// unoptimized, it holds a slot for every temporary of the gather
    /// and the panic capture, and a chain of 1,000 nodes needed more
    /// than 1.5 MiB of stack (Windows gives a test thread less). An
    /// optimized build inlines it, as it did before the split: the
    /// call would cost the interpreter about 4 instructions per node
    /// evaluated, and its frame is small enough that the same chain
    /// fits in 512 KiB.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn run_node(&mut self, program: &PolydatProgram, node_idx: usize, wiring: &[WireSource]) {
        // The gather, over the fields it touches: the scratch is sized
        // for the widest node's wiring, so it holds every input.
        let buffers = &self.buffers;
        let (cells, types, inputs) = (&self.shared_cells, &self.input_types, &self.inputs);
        for (gathered, source) in self.input_scratch.iter_mut().zip(wiring.iter()) {
            *gathered = match source {
                // `read_input` transparently reads the cell for
                // `shared`-bound slots, so per-cycle eval picks
                // up cross-kernel writes without any explicit
                // refresh.
                WireSource::Input(idx) => Self::read_input_of(cells, types, inputs, *idx),
                WireSource::NodeOutput(upstream_idx, port_idx) => {
                    buffers[*upstream_idx][*port_idx].clone()
                }
            };
        }

        let input_count = wiring.len();

        // none_semantics.md Rule 1 — None propagation lifted to the kernel
        // level. Any node whose inputs include `Value::None`
        // emits `Value::None` on every output without invoking
        // the node's `eval`. This holds the SQL-NULL / Rust
        // `Option::?` propagation rule uniformly for ALL GK
        // nodes, avoiding the dozens of duplicate per-node
        // `if matches!(input, Value::None)` checks. Individual
        // nodes (e.g. `Printf`) keep their checks redundant but
        // harmless — the kernel guard fires first.
        //
        // Opt-out: nodes whose semantics explicitly consume
        // `Value::None` (coalesce-style `default_or`, explicit
        // optionality handlers per none_semantics.md Rule 2) override
        // `PolydatNode::accepts_none_inputs` to skip this guard. Such
        // nodes handle `None` in their own `eval`.
        let node_ref = &*program.nodes[node_idx];
        let accepts_none = node_ref.accepts_none_inputs();
        if (!accepts_none
            && self.input_scratch[..input_count]
                .iter()
                .any(|v| matches!(v, Value::None)))
            || (accepts_none && self.failed)
        {
            // A node reading one a failure left waits for it: it holds
            // `None`, and is marked current until the read reports the
            // failure, so no other path evaluates it again.
            if self.failed && reads_a_failure(self.failure_id, wiring) {
                record_failure(self.failure_id, node_idx, usize::MAX, None);
                for slot in self.buffers[node_idx].iter_mut() {
                    *slot = Value::None;
                }
                self.node_clean[node_idx] = true;
                return;
            }
            if !accepts_none {
                for slot in self.buffers[node_idx].iter_mut() {
                    *slot = Value::None;
                }
                self.node_clean[node_idx] = true;
                return;
            }
        }

        // Wrap the node's eval in catch_unwind so a node-level
        // panic (e.g. `Value::as_u64` on a Str) can be re-raised
        // with the diagnostic context the user actually needs:
        // which node panicked, which output(s) it feeds, what
        // the input values were, and where in the source the
        // node came from. Without this, the fiber-level catcher
        // sees only the bare message — "expected U64, got Str"
        // — and the user has no way to find the offending
        // binding short of bisecting the workload.
        //
        // Cost: one catch_unwind frame per slow-path node eval.
        // The JIT path doesn't go through here. On the success
        // path the frame is a few stack words.
        //
        // The capture guard suppresses the std panic hook for
        // the duration: without it, the hook prints the BARE
        // payload ("expected U64, got F64" + backtrace) at the
        // original panic site, before enrichment exists, and
        // that raw print is the loudest thing the user sees.
        // Re-raising with `panic_any` (not `resume_unwind`)
        // fires the hook again — now unsuppressed — so the one
        // message that prints is the enriched one.
        let guard = EvalPanicCaptureGuard::arm();
        let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            program.nodes[node_idx].eval_in(
                &mut self.node_scratch[node_idx],
                &self.input_scratch[..input_count],
                &mut self.buffers[node_idx],
            );
        }));
        drop(guard);
        if let Err(e) = payload {
            failed_node(
                e,
                program,
                node_idx,
                &self.input_scratch[..input_count],
                &mut self.buffers[node_idx],
                self.failure_id,
            );
            // The failure is recorded and the read goes on: every node
            // of its cone that does not wait for a failure is evaluated,
            // so the read reports the failure first in the canonical
            // order, whichever the recursion met first (engines.md
            // §3.4). The node holds `None` and is marked current until
            // then, so it is not run again within the read.
            self.failed = true;
            self.node_clean[node_idx] = true;
            return;
        }
        self.node_clean[node_idx] = true;
    }

    /// End a read in which a node failed: every node the failures left
    /// is not current again, and the failure first in the program's
    /// canonical order (engines.md §3.4) is raised. The read has
    /// evaluated every node of its cone that does not wait for a
    /// failure, so that failure is the read's first, as every engine
    /// reports it. A read checks `failed`, one load, and comes here
    /// only when it is set.
    #[cold]
    #[inline(never)]
    fn raise_failures(node_clean: &mut [bool], id: u64) -> ! {
        let mine: Vec<ReadFailure> = READ_FAILURES.with(|f| {
            let mut f = f.borrow_mut();
            let (mine, others): (Vec<ReadFailure>, Vec<ReadFailure>) =
                f.drain(..).partition(|r| r.core == id);
            *f = others;
            mine
        });
        let mut first: Option<(usize, String)> = None;
        for r in mine {
            if let Some(flag) = node_clean.get_mut(r.node) {
                *flag = false;
            }
            if let Some(message) = r.message {
                let rank = r.rank;
                if first.as_ref().is_none_or(|(best, _)| rank < *best) {
                    first = Some((rank, message));
                }
            }
        }
        reraise_enriched(first.map(|(_, m)| m).unwrap_or_default())
    }

    /// End a read: raise the failure it reports, if a node failed.
    #[inline(always)]
    pub(crate) fn end_read(&mut self) {
        if self.failed {
            self.failed = false;
            Self::raise_failures(&mut self.node_clean, self.failure_id);
        }
    }

    /// Pull a named output.
    pub fn pull(&mut self, program: &PolydatProgram, output_name: &str) -> &Value {
        let (node_idx, port_idx) = output_port(program, output_name);
        self.eval_node(program, node_idx);
        if let Some(output_idx) = program.output_index(output_name) {
            self.publish_output(output_idx, node_idx, port_idx);
        }
        &self.buffers[node_idx][port_idx]
    }

    /// Broadcast an output's freshly computed value
    /// through its cell, so a descendant that bound its matching input
    /// to the cell reads the current value next. Every pull of an
    /// output a descendant has asked the cell of does this, by name or
    /// by index, whether or not a descendant still holds the cell
    /// (cross_fiber_invalidation.md §3.1), as on the compiled engines.
    ///
    /// A kernel no descendant has asked pays the one flag check:
    /// publishing clones the value and takes a lock, which a pull with
    /// no reader should not pay.
    #[inline]
    pub(crate) fn publish_output(&self, output_idx: usize, node_idx: usize, port_idx: usize) {
        if self.broadcasting.load(Ordering::Acquire) {
            self.publish_output_cold(output_idx, node_idx, port_idx);
        }
    }

    /// `publish_output` past its flag, out of line so the pull path
    /// keeps only the check.
    #[cold]
    #[inline(never)]
    fn publish_output_cold(&self, output_idx: usize, node_idx: usize, port_idx: usize) {
        if let Some(Some(cell)) = self.output_cells.get(output_idx)
            && self
                .output_asked
                .get(output_idx)
                .is_some_and(|asked| asked.load(Ordering::Acquire))
        {
            // The publication is the mutex write + revision bump +
            // intent-bit set in three Release stores so the
            // descendant's cone walker observes the change on
            // its next read (cross_fiber_invalidation.md §5).
            //
            // Unchecked: the cell was made with this output port's
            // type (`seed_output_cells`), and the value is the buffer
            // the port's node wrote, which is `None` or a value of
            // that type.
            cell.publish_established(self.buffers[node_idx][port_idx].clone());
        }
    }

    /// Allocate broadcast cells for every output in `program`
    /// (cross_fiber_invalidation.md §3.1). Idempotent: if cells are already
    /// allocated (size matches the program's output count),
    /// the call is a no-op. Initial cell value is taken from
    /// the current buffer (typically `Value::None` at
    /// construction, before any pull has fired). Each cell has the
    /// type its output's port declares, which is the type of every
    /// value the port's buffer holds; an output whose port cannot be
    /// read is given a `dyn` cell, which only a `dyn` input binds.
    ///
    /// Called from kernel constructors and from
    /// `materialize_wiring_from_outer`-style operations that materialize
    /// new descendants — the inner side needs the cell to
    /// exist before it can attach to its input slot.
    pub(crate) fn seed_output_cells(&mut self, program: &PolydatProgram) {
        let n = program.output_names().len();
        if self.output_cells.len() == n {
            return;
        }
        // Two-pass to avoid borrowing `self` immutably (for
        // buffer lookups) while also borrowing it mutably (for
        // `make_shared_cell`). First collect initial values,
        // then construct the cells.
        let initials: Vec<(PortType, Value)> = (0..n)
            .map(|i| {
                let name = &program.output_list()[i].0;
                let (node_idx, port_idx) = program.output_map[name];
                let ty = program
                    .node_meta(node_idx)
                    .outs
                    .get(port_idx)
                    .map_or(PortType::Dyn, |out| out.typ);
                // Defensive bounds-check: an output whose node has
                // no buffer is seeded with `Value::None` rather than
                // panicking.
                let init = self
                    .buffers
                    .get(node_idx)
                    .and_then(|b| b.get(port_idx))
                    .cloned()
                    .unwrap_or(Value::None);
                (ty, init)
            })
            .collect();
        self.output_cells = initials
            .into_iter()
            .map(|(ty, init)| {
                let (word, bit) = self.allocate_cell_bit();
                Some(SharedCell::broadcast(ty, init, word, bit))
            })
            .collect();
        self.output_asked = (0..n).map(|_| AtomicBool::new(false)).collect();
    }

    /// Output broadcast cell for the named output, if seeded, by the
    /// rule of every engine (cross_fiber_invalidation.md §3.1).
    ///
    /// The first ask gives the cell the output's current value, or
    /// `None` when the output is not current ([`Self::output_current`]),
    /// and marks the output asked, so every pull of it from then on
    /// publishes through the cell whether or not a descendant still
    /// holds it. A later ask returns the cell as it is, holding the
    /// value of the parent's last pull. The decision is made under
    /// `output_ask`, so threads binding children under one shared parent
    /// at once each get the cell only after it holds what the first ask
    /// gave it. No value is compared.
    #[cold]
    #[inline(never)]
    pub(crate) fn output_cell(&self, program: &PolydatProgram, name: &str) -> Option<SharedCell> {
        let idx = program.output_index(name)?;
        let cell = self.output_cells.get(idx)?.clone()?;
        let asked = self.output_asked.get(idx)?;
        if !asked.load(Ordering::Acquire) {
            let _first = self.output_ask.lock().unwrap_or_else(|p| p.into_inner());
            if !asked.load(Ordering::Acquire) {
                let (node_idx, port_idx) = program.output_map[name];
                let value = if self.output_current(program, node_idx) {
                    self.buffers[node_idx][port_idx].clone()
                } else {
                    Value::None
                };
                // Unchecked, as `publish_output_cold` is: the output's
                // own buffer, or `None`, into the output's own cell.
                cell.publish_established(value);
                asked.store(true, Ordering::Release);
                self.broadcasting.store(true, Ordering::Release);
            }
        }
        Some(cell)
    }

    /// Whether the value in `node_idx`'s buffer is current: the node
    /// has run since the last write to an input in its provenance,
    /// a publication to a cell it reads that this state has not taken
    /// included. Read-only: the cells are compared with `last_seen`, not
    /// taken.
    fn output_current(&self, program: &PolydatProgram, node_idx: usize) -> bool {
        if !self.node_clean.get(node_idx).copied().unwrap_or(false) {
            return false;
        }
        let Some(prov) = program.input_provenance.get(node_idx) else {
            return true;
        };
        prov.iter_ones()
            .all(|slot| match self.shared_cells.get(slot) {
                Some(Some(cell)) => cell.revision() == self.seen_revision(slot),
                _ => true,
            })
    }
}

// =================================================================
// PolydatState: dependent-list engine (default, O(affected) invalidation)
// =================================================================

/// Polydat evaluation engine using precomputed per-input dependent lists.
///
/// On `set_input()`, only nodes that depend on the changed input
/// are dirtied. O(affected_nodes) per input change.
/// This is the interpreter's state, the default of its three; the
/// default engine for engine-less entry points is the compiled P3 engine.
///
/// Crate-private, with every way to reach it: its writes are raw (a
/// slot's register by a bare input index, with no type check), so a
/// host writes an interpreter kernel through the `Kernel` trait, which
/// holds every write to the slot's type.
pub(crate) struct PolydatState {
    /// Shared evaluation core (buffers, clean flags, inputs).
    pub(crate) core: EngineCore,
    /// Per-input dependent node lists for O(affected) invalidation.
    input_dependents: Vec<Vec<usize>>,
    /// Indices of non-deterministic nodes (zero-provenance, no declared inputs).
    ///
    /// These nodes produce a different value on every evaluation (e.g.,
    /// `counter()`, `current_epoch_millis()`). They are unconditionally
    /// marked dirty on every `set_input()` call so they are never cached.
    nondeterministic_nodes: Vec<usize>,
    /// The program's compile-constant nodes: current from the state's
    /// creation, holding the values the build folded, and left current
    /// by [`Self::invalidate_all`] (engines.md §3.1).
    constant_nodes: Arc<[usize]>,
    /// Per coordinate, the lane view of a register coordinate and
    /// `None` for a `u64` one, when the program has a register
    /// coordinate; `None` when every coordinate is a `u64`, which is
    /// then one value of the flat form each.
    register_layout: Option<Arc<[Option<RegLanes>]>>,
    /// How many of the inputs are coordinates: the most values a write
    /// of the flat form takes when every coordinate is a `u64`, so a
    /// longer list never reaches an extern.
    coordinates: usize,
}

/// Write the leading coordinates from their flat form into `inputs`:
/// a `u64` coordinate takes one value, a register coordinate two, its
/// low limb then its high, stored as one `Value::Reg128` under the
/// lane view `layout` gives it. `written` is called with the index of
/// each coordinate written. A list that ends between a word's limbs
/// writes the low limb and keeps the high limb the word held.
fn write_flat_coordinates(
    inputs: &mut [Value],
    layout: &[Option<RegLanes>],
    coords: &[u64],
    mut written: impl FnMut(usize),
) {
    let mut rest = coords;
    for (index, lanes) in layout.iter().enumerate() {
        let Some((&low, after)) = rest.split_first() else {
            break;
        };
        match lanes {
            None => {
                inputs[index] = Value::U64(low);
                rest = after;
            }
            Some(lanes) => {
                let (high, after) = match after.split_first() {
                    Some((&high, after)) => (high, after),
                    None => (inputs[index].as_reg_bits().0[1], after),
                };
                inputs[index] = Value::Reg128(Bits128([low, high]), *lanes);
                rest = after;
            }
        }
        written(index);
    }
}

impl PolydatState {
    /// Construct a PolydatState from its component parts: `coordinates`
    /// is how many of the inputs are coordinates.
    pub(crate) fn from_parts(
        core: EngineCore,
        input_dependents: Vec<Vec<usize>>,
        nondeterministic_nodes: Vec<usize>,
        constant_nodes: Arc<[usize]>,
        register_layout: Option<Arc<[Option<RegLanes>]>>,
        coordinates: usize,
    ) -> Self {
        Self {
            core,
            input_dependents,
            nondeterministic_nodes,
            constant_nodes,
            register_layout,
            coordinates,
        }
    }

    /// Put the leading coordinates from their flat form: a `u64`
    /// coordinate is one value, stored as `Value::U64`, and a register
    /// coordinate is two, its low limb then its high, stored as one
    /// `Value::Reg128` under its declared lane view. Each coordinate
    /// written is a change, with no comparison of values. Values past
    /// the coordinates are not written: an extern is set by name.
    pub(crate) fn put_coordinates(&mut self, coords: &[u64]) {
        self.write_coordinates(coords);
    }

    /// Write the coordinates: what construction does to seed a state's
    /// folded constants. A host's write is [`Self::put_coordinates`].
    pub(crate) fn seed_inputs(&mut self, coords: &[u64]) {
        self.write_coordinates(coords);
    }

    /// A write of the coordinates. Putting a value is a change of the
    /// register whatever the value: the dependents of every coordinate
    /// written are not current, with no comparison against the value
    /// replaced. The dependent lists are the signal, on every engine
    /// (runtime_model.md, Terms, "Change").
    fn write_coordinates(&mut self, coords: &[u64]) {
        if self.register_layout.is_some() {
            return self.write_register_layout(coords);
        }
        self.write_indexed(coords);
    }

    /// Write `coords` one value per coordinate, by index: the flat form
    /// of a program with no register coordinate, whose caller knows it
    /// has none (`PolydatKernel::put_coordinates`, by its program). A value
    /// past the coordinates is not written.
    #[inline]
    pub(crate) fn write_indexed(&mut self, coords: &[u64]) {
        // The coordinates are the leading inputs: their registers are
        // taken as one slice, so each write below is unchecked.
        let core = &mut self.core;
        let registers = &mut core.inputs[..self.coordinates];
        for (i, (register, &c)) in registers.iter_mut().zip(coords).enumerate() {
            *register = Value::U64(c);
            if let Some(dependents) = self.input_dependents.get(i) {
                for &node_idx in dependents {
                    core.node_clean[node_idx] = false;
                }
            }
        }
    }

    /// [`Self::write_coordinates`] for a program with a register
    /// coordinate, whose flat form is not one value per coordinate.
    /// Out of line, so a program without one keeps the loop above as
    /// it is.
    #[cold]
    #[inline(never)]
    fn write_register_layout(&mut self, coords: &[u64]) {
        let Some(layout) = &self.register_layout else {
            return;
        };
        let core = &mut self.core;
        let dependents = &self.input_dependents;
        write_flat_coordinates(&mut core.inputs, layout, coords, |index| {
            if let Some(nodes) = dependents.get(index) {
                for &node in nodes {
                    core.node_clean[node] = false;
                }
            }
        });
    }

    /// Put the `u64` coordinate at input `index` alone: its register
    /// takes `value` and its dependents are not current; no other
    /// coordinate is written.
    #[inline]
    pub(crate) fn set_coordinate(&mut self, index: usize, value: u64) {
        self.core.inputs[index] = Value::U64(value);
        if let Some(dependents) = self.input_dependents.get(index) {
            for &node_idx in dependents {
                self.core.node_clean[node_idx] = false;
            }
        }
    }

    /// Put the register coordinate at input `index` alone: it takes
    /// `word` under the lane view `lanes` and its dependents are not
    /// current; no other coordinate is written.
    #[inline]
    pub(crate) fn set_register_coordinate(&mut self, index: usize, word: Bits128, lanes: RegLanes) {
        self.core.inputs[index] = Value::Reg128(word, lanes);
        if let Some(dependents) = self.input_dependents.get(index) {
            for &node_idx in dependents {
                self.core.node_clean[node_idx] = false;
            }
        }
    }

    /// The plan for putting `coordinates` together: the nodes that
    /// read any of them, each once.
    pub(crate) fn plan_put(
        &self,
        coordinates: &[crate::kernel::CoordinateRef],
    ) -> crate::kernel::PutPlan {
        let inputs: Vec<usize> = coordinates.iter().map(|c| c.index()).collect();
        crate::kernel::PutPlan::over(&inputs, |input| {
            self.input_dependents.get(input).map_or(&[], Vec::as_slice)
        })
    }

    /// Put a plan's coordinates: the registers, then the plan's nodes
    /// marked not current, once.
    #[inline]
    pub(crate) fn put_planned(&mut self, plan: &crate::kernel::PutPlan, values: &[u64]) {
        for (&slot, &value) in plan.slots.iter().zip(values) {
            self.core.inputs[slot] = Value::U64(value);
        }
        for &node in &plan.dependents {
            self.core.node_clean[node] = false;
        }
    }

    /// The plan for putting the register coordinates `registers`
    /// together: the nodes that read any of them, each once.
    pub(crate) fn plan_put_registers(
        &self,
        registers: &[crate::kernel::RegisterCoordinateRef],
    ) -> crate::kernel::RegisterPutPlan {
        crate::kernel::RegisterPutPlan::over_inputs(registers, |input| {
            self.input_dependents.get(input).map_or(&[], Vec::as_slice)
        })
    }

    /// Put a plan's register coordinates: each word under its lane
    /// view, then the plan's nodes marked not current, once.
    #[inline]
    pub(crate) fn put_registers_planned(
        &mut self,
        plan: &crate::kernel::RegisterPutPlan,
        words: &[Bits128],
    ) {
        for (&(input, lanes), &word) in plan.registers.iter().zip(words) {
            self.core.inputs[input] = Value::Reg128(word, lanes);
        }
        for &node in &plan.dependents {
            self.core.node_clean[node] = false;
        }
    }

    /// Set a single input by index, dirtying only dependent nodes.
    ///
    /// Single-register semantics: a cell-bound slot's only
    /// register IS the cell — `set_input` writes through the
    /// cell. A non-cell slot's register is the local
    /// `inputs[idx]` array. There's no second snapshot kept in
    /// lockstep with the cell; reads always go to whichever is
    /// the slot's register.
    ///
    /// Dependents-marking is the dependent-list invalidation
    /// strategy carried by `PolydatState`; it's the write-side
    /// half of the engine's dirty-tracking. The test build's
    /// `ProvScanState` implements a different strategy, the one this
    /// is measured against; see its `put_coordinates`.
    ///
    /// This is the raw write: a slot's own register takes any value,
    /// with no type check, and the typed write is
    /// [`PolydatKernel::set_input`](crate::kernel::PolydatKernel::set_input).
    /// A cell is not this state's alone, so a write to a cell-bound
    /// slot is held to the cell's type as any host's publication is
    /// ([`SharedCellInner::publish`]).
    ///
    /// # Panics
    ///
    /// When the slot is bound to a cell whose type refuses `value`, or
    /// to a parent's broadcast cell, which only the parent writes: a raw
    /// write has no error to return, and the cell keeps its type and
    /// its writer.
    ///
    /// Compiled where a caller is: the tier-1 SIMD kernel's broadcast
    /// write, which checks the value's type itself and writes a
    /// coordinate as well as an extern, and the crate's own tests of the
    /// raw state.
    #[cfg(any(test, feature = "jit"))]
    pub(crate) fn set_input(&mut self, idx: usize, value: Value) {
        if let Some(cell) = self.core.shared_cells.get(idx).and_then(|c| c.as_ref()) {
            // Cell-bound slot: the cell is the register. We do
            // NOT mirror the value into `inputs[idx]`; that
            // array slot is unused for cell-bound inputs.
            // The rule of `WriteError::check`, with the slot named only
            // for a refusal, off the write path. A broadcast cell has no
            // type a slot writes it by ([`SharedCellInner::writes`]).
            match cell.writes() {
                Some(ty) if value.fits_slot(ty) => {}
                _ => refuse_raw_write(idx, cell, &value),
            }
            // Unchecked: checked against this cell's type just above.
            let revision = cell.publish_established(value);
            // Its own write, which it does not take again as another
            // holder's (cross_fiber_invalidation.md §4.1).
            self.core.note_seen(idx, revision);
        } else {
            self.core.inputs[idx] = value;
        }
        self.mark_input_written(idx);
    }

    /// The typed write of every interpreter input write
    /// (`WriteError::admit`), with one look at the slot's register and
    /// one check: against the cell's type where the slot is bound to a
    /// cell, and against `declared`, the slot's own type, otherwise. The
    /// value is stored under that type's carrier, as every engine
    /// stores it.
    ///
    /// A slot bound to a cell writes by the cell's type because the
    /// cell is its register. That type is the slot's own or one the
    /// slot reads every value of (`WriteError::check_cell`), so a value
    /// that fits the cell fits the slot. A slot bound to a parent's
    /// broadcast cell is not written: [`WriteError::ReadOnly`], before
    /// the value is judged. The type the slot writes by, or that it
    /// writes nothing, was decided when the cell was made
    /// ([`SharedCellInner::writes`]), so a write to a writable slot makes
    /// no test for the rule.
    #[inline]
    pub(crate) fn set_input_typed(
        &mut self,
        idx: usize,
        name: &str,
        declared: Option<PortType>,
        value: Value,
    ) -> Result<(), WriteError> {
        // Each refusal returns from its branch: the value a write takes
        // goes on as the `Value` it is, never through a
        // `Result<Value, WriteError>` (see `judge_by`).
        if let Some(cell) = self.core.shared_cells.get(idx).and_then(|c| c.as_ref()) {
            let writes = cell.writes();
            let value = match judge_by(writes, value) {
                Ok(value) => value,
                Err(value) => return Err(refuse_write(name, writes, value)),
            };
            // Unchecked: checked against this cell's type just above.
            let revision = cell.publish_established(value);
            // Its own write, which it does not take again as another
            // holder's.
            self.core.note_seen(idx, revision);
        } else {
            let value = match declared {
                Some(ty) => match value.stored_as(ty) {
                    Ok(value) => value,
                    Err(value) => return Err(refuse_write(name, declared, value)),
                },
                None => value,
            };
            self.core.inputs[idx] = value;
        }
        self.mark_input_written(idx);
        Ok(())
    }

    /// [`Self::set_input`] for a value the caller has already held to
    /// the type the slot writes by ([`Self::slot_writes`]): the
    /// write-through commit's, which makes the one check a write makes
    /// and no second one here. The caller has also refused a slot bound
    /// to a broadcast cell ([`SlotWrites::ReadOnly`]).
    pub(crate) fn set_input_established(&mut self, idx: usize, value: Value) {
        if let Some(cell) = self.core.shared_cells.get(idx).and_then(|c| c.as_ref()) {
            debug_assert!(
                cell.writes().is_some(),
                "an established write to a slot bound to a broadcast cell"
            );
            // The publication is the mutex write + revision bump +
            // intent-bit set in three Release stores, so any other
            // fiber's cone walker observes the change on its next
            // read (cross_fiber_invalidation.md §5).
            //
            // Unchecked: the caller checked the value against this
            // cell's type, which is what `slot_writes` answers for a
            // cell-bound slot.
            let revision = cell.publish_established(value);
            // Its own write, which it does not take again as another
            // holder's.
            self.core.note_seen(idx, revision);
        } else {
            self.core.inputs[idx] = value;
        }
        self.mark_input_written(idx);
    }

    /// Whether a write to input `idx` is taken, and by which type
    /// ([`SlotWrites`]): the type of the cell the slot is bound to,
    /// which is the register's; refused for a slot bound to a broadcast
    /// cell; and the slot's declared type, its program's to say, for a
    /// slot with a register of its own.
    ///
    /// A cell's type is the slot's own or one the slot reads every value
    /// of (`WriteError::check_cell`), so a value that fits the cell fits
    /// the slot, and one check against the cell's type decides a write.
    pub(crate) fn slot_writes(&self, idx: usize) -> SlotWrites {
        match self.core.shared_cells.get(idx).and_then(|c| c.as_ref()) {
            Some(cell) => cell
                .writes()
                .map_or(SlotWrites::ReadOnly, SlotWrites::Typed),
            None => SlotWrites::Declared,
        }
    }

    /// The invalidation half of a write to input `idx`, inlined into
    /// each of the writes: it runs once per write, on the per-cycle
    /// path.
    #[inline(always)]
    fn mark_input_written(&mut self, idx: usize) {
        // Mark every transitive dependent dirty unconditionally.
        // The act of writing an input IS the invalidation
        // signal — we don't gate on value equality because (a)
        // structural equality on rich Value variants
        // (Json/Bytes/VecF32) is expensive enough to defeat
        // the purpose of the optimisation, and (b) a same-
        // value rewrite is still a legitimate "the upstream
        // owner asked for a re-evaluation" signal that
        // downstream side-effecting nodes (`log_*`, audit
        // emitters, time-stamped observers) MUST honour.
        let dirty_debug = nbrs_dirty_debug_enabled();
        if idx < self.input_dependents.len() {
            if dirty_debug {
                eprintln!(
                    "DIRTY: set_input idx={idx} input_count={} dependents_for_idx={} \
                     total_input_dependents_len={}",
                    self.core.inputs.len(),
                    self.input_dependents[idx].len(),
                    self.input_dependents.len()
                );
            }
            for &node_idx in &self.input_dependents[idx] {
                self.core.node_clean[node_idx] = false;
            }
        } else if dirty_debug {
            eprintln!(
                "DIRTY: set_input idx={idx} OUT_OF_RANGE input_dependents_len={}",
                self.input_dependents.len()
            );
        }
    }

    /// Begin a read: every volatile step is not current again, so the
    /// read evaluates each one the pulled cone reaches, once, and the
    /// steps downstream of it (runtime_model.md R1.v). Steps upstream of
    /// a volatile step keep their currency. A write does not re-arm a
    /// volatile step; only a read does.
    #[inline]
    pub(crate) fn rearm_volatile(&mut self) {
        for &idx in &self.nondeterministic_nodes {
            self.core.node_clean[idx] = false;
        }
    }

    /// A pull within a read already begun with [`Self::rearm_volatile`]:
    /// several outputs read together see one evaluation of each
    /// volatile step.
    pub(crate) fn pull_in_read(&mut self, program: &PolydatProgram, output_name: &str) -> &Value {
        self.core.pull(program, output_name)
    }

    /// Read the value of an input by index.
    ///
    /// Single-register read: cell-bound slots return the cell's
    /// current value; non-cell slots return the local register.
    /// One canonical value per slot, no stale snapshot.
    pub(crate) fn get_input(&self, idx: usize) -> Value {
        self.core.read_input(idx)
    }

    /// Alias for [`Self::get_input`] under a more explicit name.
    /// Both read the cell when one is attached.
    pub(crate) fn read_input_value(&self, idx: usize) -> Value {
        self.core.read_input(idx)
    }

    /// Attach a `SharedCell` to an input slot.
    ///
    /// After this call the cell becomes the slot's sole
    /// register: reads via `read_input` go through the cell,
    /// `set_input` writes through the cell. The local
    /// `inputs[idx]` array entry for this slot is unused for
    /// cell-bound slots — there is no second register kept in
    /// lockstep.
    ///
    /// Dependents are dirtied because the slot's effective
    /// value just changed from the local default to whatever
    /// the cell currently holds.
    ///
    /// This is the raw attach: the state has no program to read the
    /// slot's type from, so the cell's type is not compared with it.
    /// The attaches that decide by type are the kernel's,
    /// [`Kernel::attach_shared_cell`](crate::kernel::Kernel::attach_shared_cell)
    /// and
    /// [`Kernel::bind_input_cell`](crate::kernel::Kernel::bind_input_cell).
    /// A write to the slot is held to the cell's type whichever attach
    /// bound it ([`Self::set_input`]).
    pub(crate) fn attach_shared_cell(&mut self, idx: usize, cell: SharedCell) {
        if idx >= self.core.shared_cells.len() {
            self.core.shared_cells.resize(idx + 1, None);
        }
        self.core.shared_cells[idx] = Some(cell);
        // A new register for the slot: nothing of it has been seen.
        self.core.note_seen(idx, 0);
        if idx < self.input_dependents.len() {
            for &node_idx in &self.input_dependents[idx] {
                self.core.node_clean[node_idx] = false;
            }
        }
        // Cone metadata depends on which slots have cells; the
        // new attachment invalidates any cached cone groups.
        // Next `check_cell_clean` per node rebuilds on demand
        // per cross_fiber_invalidation.md §3.1.
        self.core.invalidate_cell_cones();
    }

    /// Returns the `SharedCell` attached to an input slot, if any.
    /// Used by `materialize_wiring_from_outer` to share an existing cell with
    /// inner kernels.
    pub(crate) fn shared_cell(&self, idx: usize) -> Option<SharedCell> {
        self.core.shared_cells.get(idx).and_then(|c| c.clone())
    }

    /// Put input `idx`'s default, whatever the input holds, and mark its
    /// dependents not current; a slot bound to a cell is left as it is,
    /// since the cell is the register and belongs to the scope that
    /// declared it.
    pub(crate) fn put_default(&mut self, idx: usize) {
        if self.core.shared_cells.get(idx).is_some_and(|c| c.is_some()) {
            return;
        }
        self.core.inputs[idx] = self.core.input_defaults[idx].clone();
        self.mark_input_written(idx);
    }

    /// Mark every node dirty and leave the inputs as they are: every
    /// node reruns at the next pull, as if the cycle had moved. What
    /// `Kernel::invalidate_all` means on every engine; a host that
    /// wants the externs back at their defaults calls
    /// `Kernel::reset_inputs` as well.
    ///
    /// A compile-constant node stays current: it was folded when the
    /// program was built, has no input to have been written, and runs
    /// in no kernel again (engines.md §3.1).
    pub(crate) fn invalidate_all(&mut self) {
        self.core.node_clean.fill(false);
        for &node in self.constant_nodes.iter() {
            self.core.node_clean[node] = true;
        }
    }

    /// Pull a named output variate from the program: one read.
    pub(crate) fn pull(&mut self, program: &PolydatProgram, output_name: &str) -> &Value {
        self.rearm_volatile();
        let (node_idx, port_idx) = output_port(program, output_name);
        self.core.eval_node(program, node_idx);
        self.core.end_read();
        if let Some(output_idx) = program.output_index(output_name) {
            self.core.publish_output(output_idx, node_idx, port_idx);
        }
        &self.core.buffers[node_idx][port_idx]
    }

    /// Pull an output by index (declaration order). Only evaluates
    /// the computation cone for this specific output.
    #[inline]
    pub(crate) fn pull_by_index(&mut self, program: &PolydatProgram, output_idx: usize) -> &Value {
        self.rearm_volatile();
        let (node_idx, port_idx) = program.resolve_output_by_index(output_idx);
        self.core.eval_node(program, node_idx);
        self.core.end_read();
        // A pull by index publishes as a pull by name does.
        self.core.publish_output(output_idx, node_idx, port_idx);
        &self.core.buffers[node_idx][port_idx]
    }

    /// The plan for reading `outputs` together: each one's node and
    /// port, resolved once. The read recurses from each output's node
    /// through the clean flags, which visits a node two outputs share
    /// once per read, so there is no combined order to keep.
    pub(crate) fn plan_read(
        program: &PolydatProgram,
        outputs: &[crate::kernel::OutputRef],
    ) -> crate::kernel::ReadPlan {
        crate::kernel::ReadPlan::of_outputs(
            outputs
                .iter()
                .map(|output| {
                    let (node, port) = program.resolve_output_by_index(output.index());
                    crate::kernel::PlannedOutput {
                        index: output.index(),
                        slot: node,
                        port,
                        port_type: output.port_type(),
                    }
                })
                .collect(),
        )
    }

    /// Read a plan's outputs as one read: the volatile steps are
    /// re-armed once, and then each output's node is evaluated and its
    /// value published and copied out, in the plan's order. A step two
    /// outputs share is clean after the first reaches it, so it runs
    /// once.
    pub(crate) fn read_planned(
        &mut self,
        program: &PolydatProgram,
        plan: &crate::kernel::ReadPlan,
        into: &mut Vec<Value>,
    ) {
        into.clear();
        self.rearm_volatile();
        for output in &plan.outputs {
            self.core.eval_node(program, output.slot);
        }
        self.core.end_read();
        for output in &plan.outputs {
            self.core
                .publish_output(output.index, output.slot, output.port);
            into.push(self.core.buffers[output.slot][output.port].clone());
        }
    }

    /// Evaluate a node by index (exposed for constant folding in PolydatProgram).
    pub(crate) fn eval_node_public(&mut self, program: &PolydatProgram, node_idx: usize) {
        self.core.eval_node(program, node_idx);
        self.core.end_read();
    }
}

// =================================================================
// ProvScanState: provenance-scan engine (O(all) invalidation)
// =================================================================

/// Polydat evaluation engine using provenance bitmask scanning.
///
/// On `put_coordinates()`, scans ALL nodes and checks each node's
/// provenance bitmask against the changed-inputs mask.
/// O(all_nodes) per input change regardless of how many changed.
///
/// It exists only in the crate's test build, as the alternative the
/// interpreter's dependent lists ([`PolydatState`]) are measured
/// against (`provscan_tests::invalidation_strategies`). It is no
/// kernel: it holds no program of its own, so [`Self::pull`] takes
/// the one it was made from, and it has none of a kernel's typed
/// writes.
#[cfg(test)]
pub(crate) struct ProvScanState {
    /// Shared evaluation core.
    pub(crate) core: EngineCore,
    input_provenance: Vec<crate::kernel::ProvMask>,
    /// Indices of non-deterministic nodes.
    nondeterministic_nodes: Vec<usize>,
    /// Per coordinate, the lane view of a register coordinate and
    /// `None` for a `u64` one, when the program has a register
    /// coordinate ([`PolydatState`] keeps the same).
    register_layout: Option<Arc<[Option<RegLanes>]>>,
    /// How many of the inputs are coordinates ([`PolydatState`] keeps
    /// the same).
    coordinates: usize,
}

#[cfg(test)]
impl ProvScanState {
    /// Construct a ProvScanState from its component parts: `coordinates`
    /// is how many of the inputs are coordinates.
    pub(crate) fn from_parts(
        core: EngineCore,
        input_provenance: Vec<crate::kernel::ProvMask>,
        nondeterministic_nodes: Vec<usize>,
        register_layout: Option<Arc<[Option<RegLanes>]>>,
        coordinates: usize,
    ) -> Self {
        Self {
            core,
            input_provenance,
            nondeterministic_nodes,
            register_layout,
            coordinates,
        }
    }

    /// Put the leading coordinates from their flat form, as
    /// the interpreter kernel's `put_coordinates` does, and invalidate the nodes any
    /// of them reaches. Volatile nodes are re-armed by the read, not
    /// here. Values past the coordinates are not written.
    pub(crate) fn put_coordinates(&mut self, coords: &[u64]) {
        let mut mask = crate::kernel::ProvMask::empty();
        // The write is the signal: the mask takes every coordinate
        // written, whatever its value.
        match &self.register_layout {
            None => {
                for (i, &c) in coords.iter().enumerate().take(self.coordinates) {
                    self.core.inputs[i] = Value::U64(c);
                    mask.set(i);
                }
            }
            Some(layout) => {
                write_flat_coordinates(&mut self.core.inputs, layout, coords, |index| {
                    mask.set(index);
                });
            }
        }
        if !mask.is_zero() {
            for (i, clean) in self.core.node_clean.iter_mut().enumerate() {
                if *clean && self.input_provenance[i].intersects(&mask) {
                    *clean = false;
                }
            }
        }
    }

    /// Pull a named output variate from the program: one read, which
    /// re-arms every volatile node first. `program` is the one the
    /// state was made from.
    pub(crate) fn pull(&mut self, program: &PolydatProgram, output_name: &str) -> &Value {
        for &idx in &self.nondeterministic_nodes {
            self.core.node_clean[idx] = false;
        }
        let (node_idx, port_idx) = output_port(program, output_name);
        self.core.eval_node(program, node_idx);
        self.core.end_read();
        &self.core.buffers[node_idx][port_idx]
    }
}

#[cfg(test)]
mod provscan_tests {
    use super::*;
    use crate::dsl::compile::{CompileOptions, compile_interpreter};
    use crate::kernel::Kernel;

    /// Every order of one register coordinate among two `u64` ones.
    const ORDERS: [[&str; 3]; 3] = [
        ["packet", "a", "b"],
        ["a", "packet", "b"],
        ["a", "b", "packet"],
    ];

    const OUTPUTS: [&str; 4] = ["za", "zb", "pk", "lanes"];

    /// The three declarations in one order, an extern after them, and
    /// outputs that read each coordinate.
    fn source(order: [&str; 3]) -> String {
        let declarations: String = order
            .iter()
            .map(|name| match *name {
                "packet" => "input packet: reg_i32x4\n".to_string(),
                other => format!("input {other}: u64\n"),
            })
            .collect();
        format!(
            "{declarations}extern e: u64 = 7\n\
             za := hash(a)\n\
             zb := u64_add(b, e)\n\
             pk := packet\n\
             lanes := __reg_view_i64x2(packet)\n"
        )
    }

    /// The coordinates' flat form for `order`: one value for a `u64`
    /// coordinate, the word's low limb then its high for the register.
    fn flat(order: [&str; 3], a: u64, b: u64, packet: Bits128) -> Vec<u64> {
        let mut coords = Vec::new();
        for name in order {
            match name {
                "a" => coords.push(a),
                "b" => coords.push(b),
                _ => coords.extend(packet.0),
            }
        }
        coords
    }

    /// The provenance-scan state takes the same flat form as the
    /// interpreter kernel, register coordinates included, and reads the
    /// same values from it after each write.
    #[test]
    fn the_provenance_scan_state_takes_the_flat_form() {
        let words = [
            Bits128([0x0000_0002_0000_0001, 0xffff_fffc_0000_0003]),
            Bits128([0x8000_0000_7fff_ffff, 0x0123_4567_89ab_cdef]),
        ];
        for order in ORDERS {
            let mut kernel =
                compile_interpreter(&source(order), &CompileOptions::default()).expect("builds");
            let program = kernel.program().clone();
            let mut scan = program.create_provscan_state();
            for (i, word) in (0u64..).zip(words) {
                let coords = flat(order, 5 + i, 6 - i, word);
                Kernel::put_coordinates(&mut kernel, &coords);
                scan.put_coordinates(&coords);
                for name in OUTPUTS {
                    assert_eq!(
                        scan.pull(&program, name),
                        &Kernel::pull(&mut kernel, name),
                        "{order:?} write {i}: {name}"
                    );
                }
                assert_eq!(
                    scan.pull(&program, "pk"),
                    &Value::Reg128(word, RegLanes::I32x4),
                    "{order:?} write {i}"
                );
                assert_eq!(
                    scan.pull(&program, "zb"),
                    &Value::U64(6 - i + 7),
                    "{order:?} write {i}"
                );
            }
        }
    }

    /// The provenance-scan state writes the coordinates of a flat list
    /// and no further: a value past them would land in an extern. The
    /// interpreter kernel refuses such a list before writing anything.
    #[test]
    fn the_provenance_scan_state_writes_only_coordinates() {
        let source = "input a: u64\nextern e: u64 = 7\nout := e\n";
        let mut kernel = compile_interpreter(source, &CompileOptions::default()).expect("builds");
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Kernel::put_coordinates(&mut kernel, &[1, 2]);
        }));
        assert!(refused.is_err(), "a list longer than the coordinates");
        assert_eq!(Kernel::pull(&mut kernel, "out"), Value::U64(7));
        let program = kernel.program().clone();
        let mut scan = program.create_provscan_state();
        scan.put_coordinates(&[1, 2]);
        assert_eq!(scan.pull(&program, "out"), &Value::U64(7));
    }

    /// The two invalidation strategies, measured on a chain of `depth`
    /// nodes that all read the coordinate: the interpreter kernel's
    /// dependent lists, which visit the nodes a write reaches, and the
    /// provenance scan, which visits every node. A measurement, not a
    /// check of speed; run it in release:
    /// `cargo test -p polydat-core --release -- --ignored invalidation_strategies --nocapture`.
    /// Both must read the same values.
    #[test]
    #[ignore = "a measurement; run with --ignored --nocapture, in release"]
    fn invalidation_strategies() {
        const CYCLES: u64 = 200_000;
        for depth in [5usize, 20, 50] {
            let mut source = String::from("input cycle: u64\nh0 := hash(cycle)\n");
            for i in 1..depth {
                source.push_str(&format!("h{i} := mul(h{}, 3)\n", i - 1));
            }
            source.push_str(&format!("out := h{}\n", depth - 1));
            let mut kernel =
                compile_interpreter(&source, &CompileOptions::default()).expect("builds");
            let program = kernel.program().clone();
            let mut scan = program.create_provscan_state();

            let start = std::time::Instant::now();
            let mut dependent = 0u64;
            for cycle in 0..CYCLES {
                Kernel::put_coordinates(&mut kernel, &[cycle]);
                dependent = dependent.wrapping_add(kernel.pull_ref("out").as_u64());
            }
            let dependent_ns = start.elapsed().as_nanos() as f64 / CYCLES as f64;

            let start = std::time::Instant::now();
            let mut scanned = 0u64;
            for cycle in 0..CYCLES {
                scan.put_coordinates(&[cycle]);
                scanned = scanned.wrapping_add(scan.pull(&program, "out").as_u64());
            }
            let scan_ns = start.elapsed().as_nanos() as f64 / CYCLES as f64;

            assert_eq!(std::hint::black_box(dependent), scanned, "depth {depth}");
            println!(
                "depth {depth:>3}: dependent list {dependent_ns:>8.1} ns/cycle, \
                 provenance scan {scan_ns:>8.1} ns/cycle"
            );
        }
    }
}

#[cfg(test)]
mod cell_tests {
    use super::*;

    fn cell() -> SharedCell {
        SharedCell::new("c", PortType::U64, Value::U64(0)).expect("a u64 cell takes a u64")
    }

    /// The cell's value and revision, as a pair to compare.
    fn snap(cell: &SharedCell) -> (Value, u64) {
        let CellSnapshot { value, revision } = cell.snapshot();
        (value, revision)
    }

    /// A publication returns the revision it made, and sets the cell's
    /// bit on its scope's word.
    #[test]
    fn publish_returns_its_own_revision() {
        let cell = cell();
        assert_eq!(snap(&cell), (Value::U64(0), 0));
        assert_eq!(cell.publish("c", Value::U64(7)), Ok(1));
        assert_eq!(cell.publish("c", Value::U64(8)), Ok(2));
        assert_eq!(snap(&cell), (Value::U64(8), 2));
        assert_eq!(cell.0.scope_intent_dirty.load(Ordering::Acquire), 1);
    }

    /// A cell keeps the type it was made with: a value of another type,
    /// and a carrier outside a narrow type's range, are refused with the
    /// errors of a typed write, at the making and at a publication, and
    /// a refused publication leaves the value, the revision and the
    /// intent word as they were. `None` clears a cell of any type.
    #[test]
    fn a_cell_refuses_what_its_type_does_not_admit() {
        let word = Arc::new(AtomicU64::new(0));
        // A kernel's own register on its scope's word, at bit 3, holding
        // a value established for its type.
        let cell = SharedCell::established(PortType::U8, Value::U64(255), word.clone(), 3);
        assert_eq!(cell.port_type(), PortType::U8);
        assert_eq!(
            cell.publish("c", Value::U64(256)),
            Err(WriteError::OutOfRange {
                slot: "c".into(),
                expected: PortType::U8,
                value: crate::kernel::RefusedValue::Integer(256),
            })
        );
        assert_eq!(
            cell.publish("c", Value::Str("no".into())),
            Err(WriteError::TypeMismatch {
                slot: "c".into(),
                expected: PortType::U8,
                got: PortType::Str,
            })
        );
        assert_eq!(snap(&cell), (Value::U64(255), 0));
        assert_eq!(cell.revision(), 0);
        assert_eq!(word.load(Ordering::Acquire), 0, "nothing was published");

        assert_eq!(cell.publish("c", Value::U64(7)), Ok(1));
        assert_eq!(cell.publish("c", Value::None), Ok(2));
        assert_eq!(snap(&cell), (Value::None, 2));
        assert_eq!(word.load(Ordering::Acquire), 1 << 3);

        assert_eq!(
            SharedCell::new("c", PortType::U8, Value::U64(256)).map(|_| ()),
            Err(WriteError::OutOfRange {
                slot: "c".into(),
                expected: PortType::U8,
                value: crate::kernel::RefusedValue::Integer(256),
            })
        );
        // A narrow float cell holds its bit pattern: a `u64` wider than
        // one is out of the type's range, and an `f64` is no stored form
        // of it at all.
        let narrow_float =
            SharedCell::new("f", PortType::F32, Value::U64(0)).expect("0 is an f32's bit pattern");
        assert_eq!(
            narrow_float.publish("f", Value::U64(1 << 32)),
            Err(WriteError::OutOfRange {
                slot: "f".into(),
                expected: PortType::F32,
                value: crate::kernel::RefusedValue::Bits(1 << 32),
            })
        );
        assert_eq!(
            narrow_float.publish("f", Value::F64(1e300)),
            Err(WriteError::TypeMismatch {
                slot: "f".into(),
                expected: PortType::F32,
                got: PortType::F64,
            })
        );
        assert_eq!(
            SharedCell::new("c", PortType::F64, Value::U64(1)).map(|_| ()),
            Err(WriteError::TypeMismatch {
                slot: "c".into(),
                expected: PortType::F64,
                got: PortType::U64,
            })
        );
    }

    /// A host's cell is seeded from the start, and a kernel's own
    /// `shared` cell is seeded by its first publication or its seed:
    /// a seed of a seeded cell writes nothing, and of the many threads
    /// seeding one cell at once exactly one writes.
    #[test]
    fn a_register_is_seeded_once() {
        let host = SharedCell::new("c", PortType::U64, Value::U64(7)).unwrap();
        assert!(host.is_seeded(), "a host's start value is the register's");
        assert_eq!(host.seed_established(Value::U64(1)), None);
        assert_eq!(snap(&host), (Value::U64(7), 0));

        let own =
            SharedCell::established(PortType::U64, Value::U64(0), Arc::new(AtomicU64::new(0)), 0);
        assert!(!own.is_seeded());
        assert_eq!(own.publish("c", Value::U64(3)), Ok(1));
        assert!(own.is_seeded(), "a publication seeds it");
        assert_eq!(own.seed_established(Value::U64(9)), None);
        assert_eq!(snap(&own), (Value::U64(3), 1));

        for _ in 0..200 {
            let cell = SharedCell::established(
                PortType::U64,
                Value::U64(0),
                Arc::new(AtomicU64::new(0)),
                0,
            );
            let barrier = Arc::new(std::sync::Barrier::new(8));
            let seeds: usize = (0..8u64)
                .map(|t| {
                    let cell = cell.clone();
                    let barrier = barrier.clone();
                    std::thread::spawn(move || {
                        barrier.wait();
                        usize::from(cell.seed_established(Value::U64(t)).is_some())
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().unwrap())
                .sum();
            assert_eq!(seeds, 1, "one seed among the threads");
            assert_eq!(cell.revision(), 1);
        }
    }

    /// A broadcast cell refuses a host's publication: only the kernel
    /// that made it writes it.
    #[test]
    fn a_broadcast_cell_refuses_a_host_s_write() {
        let cell =
            SharedCell::broadcast(PortType::U64, Value::None, Arc::new(AtomicU64::new(0)), 0);
        assert_eq!(cell.role(), CellRole::Broadcast);
        assert_eq!(
            cell.publish("x", Value::U64(1)),
            Err(WriteError::ReadOnly { slot: "x".into() })
        );
        assert_eq!(snap(&cell), (Value::None, 0));
    }

    /// An interpreter's write through a cell-bound slot is its own: the
    /// pull after it evaluates the slot's dependents once, and the pull
    /// after that finds nothing moved and evaluates nothing.
    #[test]
    fn an_interpreter_s_own_write_to_a_cell_is_seen() {
        let mut k = crate::dsl::compile::compile(
            "input cycle: u64\nshared s := 0\ny := u64_add(s, 1)\n",
            &crate::dsl::compile::CompileOptions::default()
                .engine(crate::Engine::Interpreter(crate::JitMode::Off)),
        )
        .unwrap();
        k.set_input("s", Value::U64(5)).unwrap();
        assert_eq!(k.pull("y"), Value::U64(6));
        let interp = k.as_interpreter_mut().expect("the interpreter");
        let program = interp.program().clone();
        let (node, _) = program.output_map["y"];
        let core = &mut interp.state().core;
        assert!(core.node_clean[node], "evaluated by the pull");
        assert!(
            core.check_cell_clean(&program, node),
            "the write's own revision is recorded: nothing moved since"
        );
    }

    /// The cases of a binder's attach that no source program in the
    /// integration tests declares: a `dyn` input and a `dyn` cell, the
    /// register views, and the kinds with no narrower form.
    #[test]
    fn an_input_takes_a_cell_by_type() {
        use PortType as P;
        let takes = |input: P, cell: P| WriteError::check_cell("t", input, cell).is_ok();
        // A `dyn` input takes any cell; a `dyn` cell only a `dyn` input.
        for cell in [P::U8, P::Str, P::F32, P::Reg128, P::Dyn] {
            assert!(takes(P::Dyn, cell), "{cell} on dyn");
        }
        for input in [P::U8, P::U64, P::Str, P::Ext] {
            assert!(!takes(input, P::Dyn), "dyn on {input}");
        }
        // A register word under any view, for an input under any other.
        for (input, cell) in [
            (P::Reg128, P::RegI8x16),
            (P::RegF32x4, P::Reg128),
            (P::RegI64x2, P::RegF64x2),
        ] {
            assert!(takes(input, cell), "{cell} on {input}");
        }
        assert!(!takes(P::Reg128, P::U128));
        assert!(!takes(P::U128, P::Reg128));
        // The widest integers, which took any cell while only a narrow
        // input was decided.
        assert!(takes(P::U64, P::U32));
        assert!(takes(P::I64, P::U32));
        assert!(takes(P::I64, P::I8));
        for (input, cell) in [
            (P::I64, P::U64),
            (P::U64, P::I64),
            (P::U64, P::I8),
            (P::U64, P::F64),
            (P::U64, P::Bool),
            (P::F64, P::F32),
            (P::F64, P::U64),
            (P::Str, P::U64),
            (P::Ext, P::U64),
            (P::U128, P::U64),
        ] {
            assert_eq!(
                WriteError::check_cell("t", input, cell),
                Err(crate::kernel::SharedCellError::CellType {
                    name: "t".into(),
                    declared: input,
                    cell,
                }),
                "{cell} on {input}"
            );
        }
    }

    /// A snapshot never pairs a revision with a value older than it.
    /// One producer publishes the value `i` as revision `i`, so a
    /// reader's value is at least its revision; a snapshot that read
    /// the value first could record a later revision against it, and
    /// its holder would keep the old value as current.
    #[test]
    fn a_snapshot_s_value_is_at_least_as_new_as_its_revision() {
        let cell = cell();
        let writer = {
            let cell = cell.clone();
            std::thread::spawn(move || {
                for i in 1..=200_000u64 {
                    assert_eq!(cell.publish("c", Value::U64(i)), Ok(i));
                }
            })
        };
        while !writer.is_finished() {
            let (value, revision) = snap(&cell);
            let Value::U64(value) = value else {
                panic!("the cell holds a u64");
            };
            assert!(value >= revision, "value {value} under revision {revision}");
        }
        writer.join().unwrap();
        assert_eq!(snap(&cell), (Value::U64(200_000), 200_000));
    }
}

#[cfg(test)]
mod line_tests {
    use crate::dsl::compile::{CompileOptions, compile_interpreter};
    use crate::kernel::lines::LINE;

    /// An interpreter state keeps what a cycle writes in cache lines of
    /// its own: its core, each node's output values, the clean flags,
    /// the inputs and the gathered inputs each start a line, so no
    /// state another thread runs shares a line this one writes.
    #[test]
    fn an_interpreter_state_writes_only_lines_of_its_own() {
        let kernel = compile_interpreter(
            "input cycle: u64\nextern k: u64 = 3\nh := hash(cycle)\no := u64_add(h, k)\n",
            &CompileOptions::default().engine(crate::Engine::Interpreter(crate::JitMode::Off)),
        )
        .expect("builds");
        for _ in 0..3 {
            let state = kernel.program().create_state();
            let core = &state.core;
            let aligned = |p: *const u8| (p as usize).is_multiple_of(LINE);
            assert!(aligned((core as *const super::EngineCore).cast()));
            assert!(aligned(core.node_clean.as_ptr().cast()));
            assert!(aligned(core.inputs.as_ptr().cast()));
            assert!(aligned(core.input_scratch.as_ptr().cast()));
            for row in core.buffers.iter().filter(|r| !r.is_empty()) {
                assert!(aligned(row.as_ptr().cast()));
            }
        }
    }

    /// A native cone's slot buffer on the interpreter, and every node's
    /// scratch entries, are in cache lines of their own: each node's
    /// entries start a line, and so does each cone's slot buffer once
    /// the cone has run, in every state of the program, so two fibers'
    /// cones never write one line.
    #[cfg(feature = "jit")]
    #[test]
    fn a_native_cone_writes_only_lines_of_its_own() {
        use crate::Kernel as _;
        let aligned = |p: *const u8| (p as usize).is_multiple_of(LINE);
        for _ in 0..3 {
            let mut k = compile_interpreter(
                "input cycle: u64\nh := hash(cycle)\na := u64_add(h, 7)\nb := hash(a)\n\
                 s := \"{b}-{a}\"\nd := hash(b)\n",
                &CompileOptions::default()
                    .engine(crate::Engine::Interpreter(crate::JitMode::Force)),
            )
            .expect("builds");
            k.put_coordinates(&[7]);
            for name in ["cycle", "s", "d"] {
                k.pull(name);
            }
            let core = &k.state().core;
            let mut cones = 0;
            for row in core.node_scratch.iter().filter(|r| !r.is_empty()) {
                assert!(aligned(row.as_ptr().cast()));
                for entry in row.iter() {
                    if let crate::ast::ScratchBuf::Slots(slots) = entry {
                        assert!(!slots.is_empty(), "the cone ran");
                        assert!(aligned(slots.as_ptr().cast()));
                        cones += 1;
                    }
                }
            }
            assert!(cones > 0, "the program has a native cone");
        }
    }
}

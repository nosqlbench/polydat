---
type: specification
title: Cross-Fiber Cell Invalidation
timestamp: 2026-09-27
description: "The SharedCell publish and consume protocol: revisions, intent bits, memory ordering, and happens-before across fibers on all four engines."
tags: [runtime, scopes]
---

# Cross-Fiber Cell Invalidation

This specification defines how a write to a
`SharedCell` is published and how every kernel that
reads the cell detects the write. A `SharedCell` is one
mutex-protected value register of one type that several
kernels read and write for a `shared` binding. A *producer* is
a kernel that writes a cell; a *consumer* is a kernel
with an input slot bound to it; a *fiber* is the host
thread or task that owns a kernel. A producer's write
through any kernel is observed by every consumer at its
next read, with no host action, on all four engines
(the interpreter, the closure tier, native, and pure
native). This satisfies the reader contract of
[composition_substrate.md] §S5.

**Related specifications:**
[composition_substrate.md] (§S5, the reader contract;
S3, the coordinate-slot invariant),
[scope_model.md](scope_model.md) (where cells are
attached), [engines.md](engines.md) (the engines).

[composition_substrate.md]: composition_substrate.md

---

## 1. Contract and mechanism

The contract is the same on all four engines:

> **Publish** is one act with three parts: the value, a
> monotonic revision, and an intent bit on the word of
> the scope that created the cell. **A consumer re-reads
> a cell when a revision it has seen moves**, and every
> step whose provenance includes the cell's slot is then
> not current.

The *revision* is a per-cell counter incremented by
every publish. An *intent word* is a 64-bit mask owned
by the scope (kernel) that created a set of cells, with
one bit per cell; a publish sets the cell's bit, so a
consumer can test many cells with one load. A cell's
*interest mask*, for a consumer, is the OR of the bits
of the cells the consumer reads from one intent word.

Two consumer implementations satisfy the contract:

- **The interpreter** checks the cells in a node's cone
  at every memoized read. It loads the intent words the
  cone reads cells from, ANDs each with the cone's
  interest mask, and compares per-cell revisions only
  where a bit is set. On any moved revision it
  invalidates every node whose provenance covers the
  moved slot (§5.1).
- **A compiled kernel** (closure tier, native, or pure
  native) polls the revisions of all its cells at the
  first evaluation after a write and before each pull.
  It takes the value of each cell whose revision moved
  and marks the dependents of that slot not current
  (§5.2).

Both implementations rely on the same producer protocol
(§4) and the same memory ordering (§6).

Each cell has a 64-bit revision counter. Each scope
holds intent words, one `AtomicU64` per 64 cells it
creates. Each cell holds a clone of the `Arc` of its
own intent word plus its bit position within that word,
so a publish follows one `Arc` pointer and performs no
lookup.

On write, the producer mutates the cell value and bumps
the cell's revision (one `fetch_add(Release)`) under the
cell's `Mutex`, then sets the cell's bit on the scope's
word (one `fetch_or(Release)`). O(1) total, no fan-out.

On the interpreter's read, the bulk check is one Acquire
load plus one AND per scope word the cone reads cells
from, typically at most a few per node evaluation
regardless of how many cells exist substrate-wide;
per-cell compares are reached only when the bulk mask
indicates change.

---

## 2. Data shapes

- **A cell** (a `SharedCell`, a handle to one register that
  every holder clones): the
  `PortType` it was made with, the value under a `Mutex`,
  the revision (`AtomicU64`), the `Arc<AtomicU64>` of its
  scope's intent word, its bit within that word, its role
  (`CellRole`) with the type a holder writes it by, which
  the role decides (§4.1), and whether it was made seeded. All
  four engines use the same type. The type is fixed when
  the cell is made and never changes
  ([scope_model.md](scope_model.md) §6.1), and the value
  is always `None` or a stored form of that type that fits
  it ([type_system.md](type_system.md) §4). A host reads
  the type with `port_type()`, the revision with
  `revision()`, the pair of value and revision with
  `snapshot()`, the role with `role()`, and whether the
  register holds a start value with `is_seeded()`, and
  whether two handles are one register with
  `SharedCell::ptr_eq`; the register behind the handle is
  the crate's own.
- **A cell's role** is fixed when it is made, as its type
  is, and travels with it. A `CellRole::Register` (a
  `shared` binding's cell, or one a host makes) is read
  and written by every holder. A `CellRole::Broadcast`
  (a computed output's cell, §3.1) is written only by the
  pulls of the kernel that made it: a slot bound to it
  refuses a write with `WriteError::ReadOnly` on every
  engine, a host's `publish` to it is refused the same
  way, a host's `attach_shared_cell` of it is
  `SharedCellError::Broadcast`, initialization never seeds
  it, and a subscope builder does not take it for a
  write-through target
  ([wire_materialization.md](wire_materialization.md) §3).
- **Seeded or not.** A cell a host makes is seeded: its
  initial value is the register's start. A kernel's own
  `shared` cell is made holding the binding's default and
  is seeded by its first publication, or by the declaring
  kernel's initialization, which seeds it under the cell's
  lock only while it is not (§3.1).
- **A scope's allocator.** The interpreter's `EngineCore`
  keeps a `Vec<Arc<AtomicU64>>` of intent words and a
  next-bit cursor; a compiled kernel's extern table
  keeps one word and a next-bit cursor (§9.1).
- **The interpreter's per-kernel consumer state**: the
  cell attached to each input slot (`shared_cells`), the
  broadcast cell for each output (`output_cells`) and
  whether a descendant has asked for it (`output_asked`),
  the last revision of each slot's cell it observed or
  made by its own write (`last_seen`, one per input slot,
  reset when a cell is attached to the slot), and a
  per-node cone cache (`cell_cones`) built lazily and
  cleared whenever a cell is attached. `last_seen` is
  keyed by slot rather than by the cell's address, so a
  freed cell's address taken by a new cell cannot carry
  over a revision recorded for the old one.
- **A compiled kernel's per-slot consumer state**: for
  each `shared` extern slot, its cell and the revision
  the slot last took its value from (`seen`); and, keyed
  by output slot, the broadcast cells a descendant asked
  for (`output_cells`), empty until one does.

A cell cone (interpreter) is a list of groups, one per
intent word among the cells attached to slots in the
node's provenance. A group holds the word, an interest
mask (the OR of `1 << bit` of its cells), and the
cells' bits and input slots.

---

## 3. Lifecycle

### 3.1 Cell creation

Four sites in the kernels create cells, and a host can
make one. Every site gives the cell its type, so there is
no untyped cell. Each kernel site draws the next bit from
its own scope's allocator, so every cell carries the word
of the scope that created it, wherever it is later
attached. A compiled kernel's fork is a clone of its
state: it shares the original's intent word and starts
from the original's bit position, so a cell the fork
creates and the next one the original creates carry the
same bit of the same word. The bit only says where to
look; each cell's revision stays exact, so the sharing
costs a wasted drill-down and no missed write. A kernel
made by `create_uninitialized` has a word of its own.

- **Interpreter, `shared` bindings.** At kernel
  construction, one cell per `shared` output that has a
  backing input slot, of the slot's type and holding the
  slot's current value (`seed_shared_cells`, via
  `EngineCore::make_shared_cell`).
- **Broadcast outputs, every engine.** One rule on all
  four engines. The first ask for an output's cell
  (`Kernel::output_cell(name)`) gives the cell the
  output's current value, or `None` when the output is not
  current; from then on every pull of that output, by name
  or by index, publishes through the cell, whether or not
  a descendant still holds it; a later ask returns the
  same cell as it is, holding the value of the last pull,
  and writes nothing. The first ask is decided under a
  lock, so children bound from many threads under one
  parent held in an `Arc` are each handed the cell only
  once it holds what the first ask gave it. No value is
  compared, and no holder is counted. The cell has the
  type of the output (`Kernel::output_type`) and the role
  `CellRole::Broadcast`, and a descendant whose input
  matches a computed parent output is bound to it by the
  parent-gated binder ([scope_model.md](scope_model.md)
  §4).

  *Current* means the step computing the output has run
  since the last write that reaches it, a publication to a
  cell it reads that the kernel has not taken included.
  The interpreter answers from the output node's clean
  flag and the revisions of the cells in its provenance.
  The closure tier and native do not record which steps a
  write reaches until the round it begins, so they count
  any pending write (a coordinate put included) and any
  cell moved since their last refresh, and then a step
  that has run in the round. Pure native answers from the
  unit's clean flag, a pending write, and a moved cell. An
  engine that counts more writes than reach the output
  hands out `None` where the interpreter hands out the
  value, and never a value older than the last write that
  reaches it; the next pull publishes the value on every
  engine.

  The interpreter seeds one cell per output at
  construction, holding the output's buffer, because it
  already holds a `Value` per port (`seed_output_cells`),
  and the first ask publishes the current value or `None`
  into it. A compiled kernel holds slots, so it makes a
  cell at the first ask, holding that value, only where a
  descendant binds to one; a program with no descendant
  bound to it allocates nothing. On every engine a pull on
  a kernel no descendant has asked pays one flag check.
  This holds on the closure tier, native, and pure native
  alike, so a child bound under a parent on any engine
  reads a computed output as a live link
  ([engines.md](engines.md) §3.6).
- **Compiled kernels, `shared` bindings.** At build, one
  cell per `shared` slot (`compile::externs::Externs::new`,
  via `new_cell`), of the slot's type and holding the
  slot's value; a kernel created from a shared program
  reseeds cells of its own (`reseed_cells`), of the same
  types, on a fresh word, for its `shared` slots alone. A
  plain extern a binder had bound to a parent's cell is
  unbound in the created kernel and is its own register
  again.

- **A host.** `SharedCell::new(name, type, initial)` makes
  a cell of the type the host states, with an intent word
  of its own, the one way a host makes a cell. It holds
  `initial` to the type as a publication is held (§4) and
  returns the write's error for a value the type refuses
  (`WriteError::TypeMismatch`, `WriteError::OutOfRange`),
  naming `name`. A host's cell is a register and is
  seeded: a kernel it is attached to keeps `initial`
  through its initialization. The word and the bit are
  the kernels' own: nothing public names either.

The kernel sites make their cells with no check of the
initial value, because each holds a value of the cell's
type by construction: a `shared` slot's value is the
binding's default, which the build held to the slot's type
(`AssemblyError::InputDefault`), or a value a typed write
left there; an output's buffer or slot holds what its node
produced for a port of that type.

`Kernel::attach_shared_cell(name, cell)` replaces the cell
of the `shared` binding `name` with `cell`, a cell another
kernel holds or one the host made, on all four engines.
Only a `shared` binding takes one: any other extern, a
plain one a binder bound to a parent's cell included, is
`SharedCellError::NotACell`, on every engine.
The cell's type must be the binding's: any other is
refused with `SharedCellError::CellType { name, declared,
cell }`, so two `shared` bindings of different types are
never one register ([scope_model.md](scope_model.md) §6.1),
and a broadcast cell is `SharedCellError::Broadcast`.
The replaced cell keeps its word and bit, and the
attaching kernel's consumer state for the slot starts
over: the interpreter clears its cone cache and the
slot's `last_seen`, and a compiled kernel clears the
slot's `seen`. The binder's
attach, `Kernel::bind_input_cell(name, cell)`, decides by
the cell's type too, by the rule of
[scope_model.md](scope_model.md) §6.1, and binds no
coordinate: it answers `false` for one on every engine.

### 3.2 Cone metadata (interpreter)

Built lazily on the first check per node:

1. Read the node's provenance, the exact multi-word mask
   of every input slot that flows into the node.
2. For each set bit, take the cell attached to that input
   slot, if any.
3. Group cells by identity of their intent word. Within
   each group, OR `1 << cell.bit` into the interest mask
   and record the cell's bit and input slot.

The cone is cached per node and rebuilt after any cell
attach, since which slots hold cells is what it encodes.

### 3.3 Per-kernel state

The interpreter's `last_seen` starts at 0 for every slot,
is written on observation in §5's protocol and by the
kernel's own write through a cell-bound slot, with the
revision the write made, and is reset to 0 by an attach.
A compiled slot's `seen` starts at the revision of the
cell the build gave it, is written by the kernel's own
write likewise, and is cleared by an attach. Both are per
kernel, hence per fiber — no contention. Recording its
own write is what keeps a kernel from taking it again as
another holder's: its dependents are already marked by the
write, and are evaluated once after it, not twice.

### 3.4 Scope teardown

Dropping a kernel releases its intent words and consumer
caches. Cells created in this scope are dropped when
their `Arc` refcount hits zero (descendants that hold
clones keep them alive). A consumer's `last_seen` is one
entry per input slot, so it holds nothing for a dropped
cell: the slot's entry is reset when another cell is
attached to it. A broadcast cell outlives its holders on
the kernel that made it, and that kernel's pulls go on
publishing through it once a descendant has asked; how
many hold it is never consulted.

---

## 4. Producer protocol

A publication does, in this order:

1. lock the value mutex, store the value, and
   `revision.fetch_add(1, Release)` before unlocking;
2. `scope_intent_dirty.fetch_or(1 << bit, Release)`.

The revision is counted while the lock is held, so a
revision names exactly one value: two producers cannot
store in one order and count in the other. The
publication returns the revision it made. A put is a
change of the register whatever the value: neither entry
of §4.1 compares the value with the one it replaces.

### 4.1 The type check precedes the publication

A cell holds only `None` or a stored form of its type that
fits it. The check that keeps this is the one rule of a
typed write (`WriteError::check`,
[type_system.md](type_system.md) §4), and it is made
**before the lock is taken**. It reads the value and the
cell's type, which never changes, and no shared state, so
it is not part of the publication's atomic step and takes
no part in the ordering of §6, the proof of §7 or the
diagram of §10. A refused value never reaches step 1: the
cell keeps its value, its revision and its intent bit.

There are two entries, which differ only in who makes the
check:

- **`SharedCell::publish(name, value)`** is a host's
  write. It makes the check and returns
  `Result<u64, WriteError>`: the revision, or
  `WriteError::TypeMismatch` for a value that is no stored
  form of the cell's type and `WriteError::OutOfRange` for
  a carrier outside a narrow type's range, each naming
  `name`, the binding the cell is for.
  `SharedCellEntry::publish(value)` is the same with the
  entry's name. `None` is taken by a cell of any type and
  clears it, as it clears an extern: a holder then reads
  the register as unset.
- **The kernels' own publications** go through a
  crate-private entry that makes no check, because each
  publishes a value already established to be of the
  cell's type, and a second check per cycle would buy
  nothing:
  - the interpreter's typed write (`set_input`, an
    `Assigner`'s, the binder's writes) to a cell-bound
    slot, which has just passed `WriteError::check`
    against the cell's type, and then records the revision
    the publication returned as seen, as a compiled
    kernel does;
  - the interpreter's `commit_write_throughs`, whose value
    `check_write_through_type` returned as one the cell's
    type admits;
  - the interpreter's `pull` of an output a descendant
    asked a broadcast cell for, and the publication the
    first ask makes: the output's own buffer, or `None`,
    into the cell made with the output port's type;
  - a kernel's initialization seeding a `shared` register
    with its computed start (`seed_established`), whose
    value has just passed `WriteError::check` against the
    cell's type: the test of whether the cell is seeded and
    the write are one step under the cell's lock;
  - a compiled kernel's (closure tier, native, or pure
    native) `set_input` on a cell-bound slot, which has
    just passed `WriteError::check` against the cell's
    type, and then records the revision the publication
    returned as seen, so the kernel does not refresh from
    its own write, and does refresh from a write another
    holder makes after it; a compiled kernel's
    `commit_write_throughs` writes through this
    `set_input`;
  - a compiled kernel's (closure tier, native, or pure
    native) pull, by name or by index, of an output a
    descendant asked a broadcast cell for (§3.1): the
    output's slot read as the type the cell was made with.

  A debug build asserts the fit at this entry.

A slot bound to a cell writes by the cell's type, which is
the slot's own or one the slot reads every value of
([scope_model.md](scope_model.md) §6.1): a `u16` input
bound to a parent's `u8` cell refuses 256, and a converted
(`dyn`) input bound to it refuses text. One check against
the cell's type therefore holds a written value to both.

A slot bound to a broadcast cell is written by no holder:
every engine's write to it is `WriteError::ReadOnly`,
before any check of the value, and a host's `publish` to
the cell is refused the same way. Only the pulls of the
kernel that made it publish to it (the last entry above).

Whether a write is taken is decided once, not per write.
A cell is made with the type its holders write it by: its
own type for a register, and none for a broadcast cell.
The binding carries that answer (the interpreter's slot
holds the cell, a compiled slot copies it when the cell is
bound, and a fork or snapshot carries both), and a write
judges the value by it: a slot with no type to write by
refuses with `WriteError::ReadOnly` on the path a type's
refusal takes. A write to a writable cell-bound slot runs
no more instructions than it would with no read-only rule
at all.

The interpreter's raw state write
(`PolydatKernel::state().set_input`) is not a typed write
and checks nothing for a slot with a register of its own.
For a cell-bound slot it makes the check and panics on a
value the cell's type refuses, or on any write to a
broadcast cell, since it has no error to return and the
cell is not that state's alone.

Cost of a publication: one mutex acquire/release + one
`fetch_add` + one `fetch_or`. O(1). No upward propagation,
no fan-out, no consumer enumeration. A host's `publish`
adds the type comparison in front of it.

---

## 5. Consumer protocol

### 5.1 The interpreter

`check_cell_clean(node)` runs ahead of the memoization
early-return in `eval_node`: when the node's clean flag
is set, the early return fires only if the check also
returns clean. It has two passes:

**Pass 1 — collect.** For each group of the node's cone,
load the intent word (Acquire) and AND it with the
group's interest mask; if zero, every cell in the group
is clean for this kernel, skip. Otherwise, for each cell
whose bit is set, load its revision (Acquire) and compare
with the slot's `last_seen`; a mismatch is recorded with
the cell's input slot.

**Pass 2 — consume and invalidate.** If nothing
mismatched, the node is clean. Otherwise update
`last_seen` for every mismatched cell and clear the clean
flag of **every node whose provenance intersects the set
of mismatched slots**, not only the checked node.

Rationale for invalidating by provenance: updating
`last_seen` consumes this kernel's only signal that the
cell moved, so the re-evaluation it triggers must cover
every memoized node between the moved slot and any
consumer. If only the checked node were invalidated, its
recursive upstream walk would re-check each parent's own
cone, which now reads the just-updated `last_seen` and
reports clean, and the checked node would recompute from
stale parents. A predicate downstream of a cell would
then stay memoized at its pre-write value indefinitely.
The read side therefore applies the write side's rule: a
detected write invalidates every node whose transitive
provenance covers the slot, exactly as `set_input` on
that slot would.

The re-evaluation re-reads the cells through `read_input`,
which takes the cell's value under its mutex.

### 5.2 The compiled kernels

This section applies to the closure tier, native, and
pure native. A compiled kernel keeps no cone cache and
reads no intent word; instead its extern table polls
every cell it holds:

1. `cells_dirty` loads every cell's revision (Acquire)
   and compares it with the slot's `seen`.
2. `refresh_cells` takes the value of each cell whose
   revision moved and writes it into the slot buffer at
   once (the carrier for a one-slot type, the pair for a
   `Ref2` type). It records the revision as seen and
   lists the slot as changed.
3. The kernel marks every step the slot's dependents
   list names as not current and not run since the last
   write, as a write to the slot does. Pure native marks
   fusion units rather than steps: in `PushPull` mode the
   units that depend on each refreshed slot, and in `Raw`
   mode, which keeps dependents lists only for its side
   channels, every other unit and the side channels that
   depend on a refreshed slot
   ([engines.md](engines.md) §1).
4. On pure native, the refresh also updates the count of
   unset externs native code reads, so a cell that
   delivers a value to an unset extern clears its
   refusal, and one that delivers `None` makes the pulls
   that depend on the slot refused
   ([engines.md](engines.md) §3.3).

The poll runs at the first evaluation after a write
(inside the externs' materialization) and before every
`pull` and `eval` between writes. A pull between writes
therefore sees the register's current value, as the
interpreter's revision check does.

### 5a. The cells of a `shared` stream

A `shared` stream ([carried_folds.md](carried_folds.md) §3.11) is a set
of `shared` registers its scope owns: the kept list of each member, the
count, the ended flag, the count of discarded contributions, and every
slot of a carry over the stream and of a product stream such a carry
makes. Each is an ordinary cell of the declaring kernel's scope, with
its revision and intent bit, read by every consumer through §5.1 and
§5.2 unchanged. What is particular to them:

- **One producer per write, the stream cell.** The stream's state, its
  inbox of published contributions and its lock are the `StreamCell`'s.
  A write of the state (the declaring kernel's append, close or end, or
  a contribution applied) runs under that lock and then publishes every
  slot cell the write reached through §4's protocol, each a put
  whatever its value.
- **A link from each slot cell to the stream cell.** Each slot cell
  holds, set once when the stream cell is made, a `Weak` reference to
  it (`SharedCell::link_stream`).
- **A mark on each slot cell while a contribution waits.** Every cell
  holds a read key: its type's discriminant, and a pending bit above
  every discriminant. A publish that no commit applies at once (a
  drop's, or a commit's passed on past the node of a dropped kernel)
  sets the bit on every slot cell of the stream
  (`SharedCell::mark_pending`), under the stream's lock, after it pushes
  the contribution and before a drop moves the cells' revisions; the
  take of the inbox to apply it clears the bits, under the same lock. A
  commit that applies its own publish at once sets nothing, and a cell
  that is no stream's slot never has the bit.
- **A read of a slot cell's value settles the inbox first**
  (`SharedCell::settle`): when the bit is set, the reader applies the
  inbox under the stream's lock, publishing the slot cells, before it
  takes the value. The interpreter's read of a cell-bound input
  compares the input's type with the read key, the comparison that
  decides whether the value is held as the input's type: equal, the
  cell is of the input's type and nothing waits, and the value is taken
  as it stands; otherwise the bit decides whether to settle and the
  types whether to convert. The compiled engines' refresh of a cell
  whose revision moved (`SharedCell::snapshot_moved`) tests the bit and
  takes the value at the revision it compared, settling and loading the
  revision again only when the bit is set. A read of a cell with
  nothing waiting, a stream's slot or not, thus runs what it ran before
  streams were shared. A host's `snapshot` settles the same way. A
  reader holds no cell's value lock while it settles, so a settle never
  waits on a lock its applier holds.
- **A drop's publish moves every slot cell** (`SharedCell::touch`): the
  revision is counted and the intent bit set with the value unchanged,
  so every consumer's next check finds the cells moved and its read
  finds the mark and settles the inbox. A commit's publish needs no
  touch: the commit applies the inbox at once, and the apply publishes
  the cells.

The memory ordering is §6's: the bit is set (Release) under the
stream's lock after the contribution is pushed and before the drop
moves the cell's revision (Release), so a reader whose revision check
(Acquire) finds the cell moved finds the bit, and one that loads the key
(Acquire) and finds the bit set takes the lock, under which it sees the
inbox. A reader that finds it clear reads the cells as they stand, and
a contribution published after its load is applied by a later read or
write.

---

## 6. Memory ordering

| Operation | Ordering | Pairs with | Guarantee |
| --- | --- | --- | --- |
| Producer cell value write | mutex acquire/release | consumer mutex acquire | atomic value visibility |
| Producer `revision.fetch_add` | Release | consumer `revision.load(Acquire)` | revision visible |
| Producer `intent_dirty.fetch_or` | Release | consumer `intent_dirty.load(Acquire)` | dirty bit visible |
| Consumer `last_seen` / `seen` access | non-atomic | n/a (per-kernel) | no contention |

The producer issues two atomic Release stores; the
interpreter consumer issues two atomic Acquire loads, the
compiled consumer one. Per the C++20 / Rust memory model,
any `load(Acquire)` that observes the value of a
`store(Release)` synchronizes-with that store, establishing
happens-before from every write the producer made before
the Release to every read the consumer makes after the
Acquire. The cell's `Mutex` provides the analogous
synchronizes-with edge for the value itself.

---

## 7. Correctness

**Claim.** For any producer write `W` on cell `C` that
completes its `revision.fetch_add(Release)` before
consumer `F` issues its `revision.load(Acquire)` on `C`:
either `F` re-evaluates every step whose provenance
covers `C`'s slot, or `F`'s last-seen revision for `C`
already reflects a revision ≥ `W`'s post-bump revision.

**Proof sketch (interpreter).** `W`'s `intent_dirty.fetch_or`
happens-after `W`'s `revision.fetch_add` in program order
on the producer. If `F`'s `intent_dirty.load(Acquire)`
observes the bit set by `W`, the load synchronizes-with
`W`'s `fetch_or` Release, so `F` also observes `W`'s
revision bump on its subsequent `revision.load(Acquire)`
— the compare returns a mismatch and §5.1's pass 2
invalidates every node over the slot. If `F`'s load does
not observe the bit set, either `F.last_seen` already
reflects a revision ≥ `W`'s (a prior check captured it;
the bit is sticky), or `F`'s next check will observe it
(memory propagation is bounded).

**Proof sketch (compiled).** The poll reads the revision
directly; a `revision.load(Acquire)` that observes `W`'s
bump synchronizes-with it. `snapshot` then loads the
revision and takes the value under the mutex, in that
order: every write counted in the revision it loaded
stored its value before counting, so the value it takes
is at least as new as the revision it records. A write
that lands between the two reads leaves the consumer
with a value newer than its recorded revision, and the
next poll refreshes once more than it needed to; no
order of events leaves it holding an old value as
current. The dependents of the slot are marked not
current before any step runs in the evaluation or pull.

**Multi-consumer independence.** No consumer's update to
its own last-seen state affects any other consumer. Each
kernel owns its own; only the producer-side atomic state
is shared.

**Sticky-bit semantics.** Intent bits are never cleared.
A scope word that has ever published a write reports its
bit as set for the remainder of the scope's lifetime. The
bulk-mask check therefore forces the interpreter consumer
into the per-cell drill-down, where the revision compare
correctly returns clean for cells whose `last_seen`
already matches. The cost is bounded by the number of
cells in the cone, not the number of writes.

---

## 8. Parent-child composition

A child scope's intent words are independent of its
parent's, and nothing propagates between them. A
consumer that reads cells from several scopes tests them
all through §5.1's loop over cone groups. The lazy cone
builder enumerates every scope (every distinct intent word)
whose cells the cone reads — parent, child,
sibling-of-ancestor, a compiled kernel's word, any depth —
and emits one group per word.

Equivalent to one combined bitmask check:

```text
(parent.intent_dirty & parent_interest)
    | (child.intent_dirty & child_interest)
    | (other.intent_dirty & other_interest)
    | ...   != 0
```

decomposed into a per-scope loop that early-outs per scope
and avoids contention on any single mask.

---

## 9. Bit allocation

### 9.1 Per-scope capacity

The interpreter scope holds a `Vec<Arc<AtomicU64>>` — one
word per 64 cells, appended on demand by the allocator.
Each cell carries a clone of the specific word for its
bit, so growing the list is non-disruptive: every cell
already allocated keeps its reference, and a new cell that
needs a new word appends one. There is no upper bound on
cells per interpreter scope.

A compiled kernel holds one word. Its allocator gives the
first 64 cells distinct bits and every later cell bit 63.
This is a bound, not a fault: no compiled consumer reads
the word, and an interpreter consumer that reads it finds
the shared bit set and drills down to per-cell revisions,
which stay exact. Past 64 `shared` bindings a compiled
kernel's word only makes the interpreter's bulk early-out
coarser.

Cone grouping (§5.1) groups cells by identity of the word:
cells in the same scope's same word share one group; cells
in different words (even in the same scope) form separate
groups, each with its own bulk-mask early-out.

### 9.2 Allocation policy

First-fit, monotonic. Bits are not reused within one
kernel state's lifetime (a fork continues from its
original's position, §3.1). Bit positions are stable for the cell's lifetime.

### 9.3 Per-cell, not per-consumer

Bits are allocated per cell (producer-side), so the vector
bound is the scope's cell count — known at scope
construction. Per-consumer allocation would require
registration at sub-context construction, an unbounded
vector that grows with the consumer population, and a
registration-time fan-out. The per-cell scheme avoids all
three.

---

## 10. Happens-before for cell publication

The diagram begins after the type check of §4.1, which
reads no shared state. The producer's publish and the consumer's
loads form a synchronization pattern that delivers the
appearance of a single atomic `(value, revision,
intent_bit)` triple, even though it is several separate
atomic operations:

```
                Producer fiber FW                Consumer fiber FA
              ──────────────────────           ──────────────────────

  P1: mutex.lock() ─────────────────────╮
  P2: *value = V_new                    │ value and
  P4: revision.fetch_add(1, Release) ═══╪╗ revision
  P3: mutex.unlock() ───────────────────╯║ publication
                                         ║
  P5: intent.fetch_or(bit, Release) ════╗║
                                        ║║
                                        ║║          C1: intent.load(Acquire)
                                        ║╠════════► ──synchronizes-with P5──
                                        ║              ↓ happens-before edge:
                                        ║              every store FW made
                                        ║              before P5 is visible
                                        ║              to FA after C1
                                        ║
                                        ║              (bulk-mask dirty;
                                        ║               drill down)
                                        ║
                                        ║           C2: revision.load(Acquire)
                                        ╚═════════► ──synchronizes-with P4──
                                                       ↓ happens-before edge:
                                                       every store FW made
                                                       before P4 is visible
                                                       to FA after C2

                                                    (revision mismatched;
                                                     mark dependents not
                                                     current; re-evaluate)

                                                    C3: read_input(slot)
                                                        → mutex.lock()
                                                        ──synchronizes-with P3──
                                                          mutex acquire-release
                                                          carries the new value
                                                          across the barrier
                                                        ← V_new
```

A compiled consumer begins at C2. If the consumer's
bulk-mask check observes the intent bit set (C1 sees P5's
store), the consumer's subsequent `revision.load(Acquire)`
(C2) is guaranteed to observe at least the revision P4
set, and the subsequent `value.lock()` (C3) is guaranteed
to observe at least the value P2 wrote. If the consumer's
bulk-mask check observes the intent bit clear, the
consumer's cached value and `last_seen` reflect the prior
revision consistently; the next check after P5 propagates
will detect the change.

There is no observable interleaving where the consumer
reads a torn `(value, revision, intent_bit)` triple —
i.e., sees a new intent bit but an old revision, or
records a new revision against the old value. A consumer
may record an old revision against a newer value, when a
publish lands inside its `snapshot`; that costs one extra
refresh and never a stale read.

---

## 11. Out of scope

- **Volatile-node handling.** Nodes declared
  `Purity::Nondeterministic` are re-evaluated by every read
  whose cone reaches them ([runtime_model.md](runtime_model.md)
  R1.v); that path is independent of cell validity tracking. Shared and volatile are orthogonal.
- **Cell value-read atomicity primitive.** The
  `Mutex<Value>` provides single-value atomicity. Validity
  tracking is layered on that primitive.
- **Intent-bit clearing.** Bits are sticky; the per-cell
  revision compare handles the consequence (§7
  "Sticky-bit semantics").
- **Cross-process / distributed cells.** polydat is
  single-process; the substrate makes no claim beyond that
  boundary.

---

## 12. Bounds and invariants

- `revision: u64` — wraparound is treated as a non-event
  (would require 2⁶⁴ writes per cell).
- An interpreter scope's word list grows monotonically
  with cell allocations; cells per scope are unbounded. A
  compiled kernel has one word and the 64-cell bound of
  §9.1.
- `last_seen` per interpreter kernel is one revision per
  input slot.
- Attaching a cell is a construction-time operation on the
  spawn path and an explicit act through
  `attach_shared_cell` otherwise; both reset the attaching
  kernel's consumer state for the slot, since the slot's
  register changed.
- Per-write cost is O(1). Interpreter clean-read cost is
  O(scope words in the node's cone); interpreter dirty-read
  cost is O(cells in the cone) for the compare plus O(nodes
  in the program) for the provenance-wide invalidation.
  Compiled cost is O(`shared` slots) per first evaluation after a write and
  per pull, whether or not anything moved.
- `attach_shared_cell` to a coordinate input slot is a
  precondition violation — coordinate slots have an
  independent write path (`put_coordinates`) that bypasses
  cells, producing dual writers. The trait form refuses any
  slot that is not a `shared` binding, and the binder binds
  no coordinate to a cell on any engine (§3.1); the
  invariant is stated at [composition_substrate.md] S3.
- A cell's type is fixed at creation, and its value is
  `None` or a stored form of the type that fits it at
  every revision. Every way a value enters a cell keeps
  this: creation, a host's `publish`, and a kernel's
  write, each checked once (§3.1, §4.1).

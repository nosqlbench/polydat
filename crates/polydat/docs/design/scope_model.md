---
type: specification
title: Scope Model
timestamp: 2026-09-27
description: Scope identity, parent-gated construction, visibility, lifecycle ownership, shared mutation, and scope-coordinate paths.
tags: [scopes, runtime]
---

# Scope Model

This specification defines scope identity, parent-gated construction,
visibility, lifecycle ownership, shared mutation, and scope-coordinate paths.
It uses the terms of [runtime_model.md](runtime_model.md) and these:

- **Scope.** One kernel placed at a point in a parent/child hierarchy (§1).
- **Parent-gated construction.** A child scope is created only through a
  call on its parent, and that call binds the child to the parent's wires in
  the same step (§2).
- **Shared cell.** A `SharedCell`: one mutex-protected value register that
  several kernels read and write for a `shared` binding (§6).
- **Transit cell.** A shared cell a scope holds only to pass it to its
  descendants, because the scope has no input slot of that name (§4).
- **Output (broadcast) cell.** A cell through which a parent publishes a
  computed output each time it pulls that output, so a child bound to the
  cell reads the parent's current value (§4).
- **Binder.** The construction code that connects a child's inputs to its
  parent's wires (§4).
- **The four engines.** The interpreter (P1), the closure tier (P2), native
  (P3), and pure native ([engines.md](engines.md)).

**Related specifications:** the builder protocol is
[subcontext_construction.md](subcontext_construction.md); the binding
algorithm is [wire_materialization.md](wire_materialization.md).

## 1. Scope hierarchy

A scope is one kernel, on some engine, over one compiled program, placed at a
specific point in a parent/child hierarchy. Common scope boundaries are a
root graph, a traversal activation, and a nested child graph. Ordinary
bindings and function calls inside one compiled source are not scope
boundaries.

The hierarchy is not flattened at runtime:

```mermaid
flowchart TD
    R[Root scope] --> A[Child scope A]
    R --> B[Child scope B]
    A --> C[Grandchild scope C]
```

Each scope owns its input registers, its step buffers and their currency,
its scope-coordinate stratum, and, when it is a typed `ScopeKernel`, its
child registry. Programs are shared by `Arc` (`KernelProgram`); kernels are
never shared. The engine a scope runs on determines how the scope is
evaluated; no rule in this specification depends on the engine.

## 2. Construction boundary

A scope is constructed in one of these forms:

- **Root.** `compile(source, &CompileOptions::default().engine(Engine))` compiles a program and
  yields a kernel on the chosen engine (`Engine::default()` when the host
  names none). `KernelProgram::create_kernel` yields another root kernel
  over a program already compiled, for another thread.
- **Child by parent spawn.** A parent `ScopeKernel` spawns a child from a
  finalized module (`subcontext_builder` → `finalize` → `spawn`), a host
  builds one from matter under a parent of any engine
  (`PolydatMatter::build_under(&dyn Kernel)`, which `build_subscope` and
  `Construction::subscope` call), or a host binds a compiled program under
  a parent (`kernel::bind_under`). The parent performs the cell cascade,
  output/input matching, iteration-binding injection, initialization,
  write-through construction, and scope-coordinate threading, and the
  call returns the child as a `Box<dyn Kernel>`. A child from source or
  statements is compiled for, and runs on, the parent's engine; a child
  from a compiled program runs on the engine that program was compiled
  for ([subcontext_construction.md](subcontext_construction.md) §6).
- **Child by traversal activation.** `Kernel::traverse(index)` opens the
  program's `index`-th `for` traversal on a kernel of any of the four
  engines and returns a `TraversalStream`, and
  `TraversalStream::activation_on(index, engine)` creates one child per
  tuple on the engine the host asks for.

Every child is a separate kernel over the body's program: it owns
its inputs, its outputs, and the storage behind them, and follows the
provenance rules as if it were the only kernel
([runtime_model.md](runtime_model.md) R4). Both paths create the child
uninitialized (`KernelProgram::create_uninitialized`), bind it, and then initialize it (`Kernel::init`), so its `const` bindings
are evaluated once, from the bound values
([runtime_model.md](runtime_model.md) §6). A const whose expression fails
makes the child's construction fail with `KernelError::ConstInit`.

The wiring pass that every child-construction path reaches is
crate-private, and `kernel::bind_under` creates the child it binds from a
program, so the pass is the implementation chokepoint. Callers cannot construct two
independent kernels and bind them as parent and child afterward, so a child
cannot bypass the parent's live shared-cell view or lifecycle
checks. The only public binding a host may make after construction is
`Kernel::attach_shared_cell(name, cell)`. It takes the name of one of the
kernel's `shared` bindings and a cell another kernel holds, and binds the
binding to that cell, so both kernels read and write one register (§6). It
returns an error, naming the kernel's `shared` bindings, for any name that
is not a `shared` binding.

## 3. Input lifecycle classes

Every graph input has one `InputKind`:

| Kind | Population and lifetime |
| --- | --- |
| `Coordinate` | Leading input prefix written by `put_coordinates` for each scalar cycle |
| `IterationExtern` | Supplied while constructing or hydrating one structural scope activation |
| `ExternalWrite` | Written through the typed dataflow boundary and retained until reset or state replacement |
| `Const` | The value of one `const` binding (`__const_<name>`), written only by the kernel's initialization; a host write is refused with `WriteError::ConstSlot` |

The author-facing `const` modifier classifies an output as effectively constant
for the life of its kernel. A const whose cone reads no input and no
nondeterministic node is compile-folded; any other is evaluated once at the
kernel's initialization, after parent wiring, and held in a `Const` slot
([evaluation_model.md](evaluation_model.md), "Const Binding Contract"). The
implementation choice does not change its visibility or lifetime.

The `volatile` modifier prevents const folding and makes every read that
reaches the wire evaluate it again. Intrinsically nondeterministic nodes
declare the equivalent runtime requirement through `Purity::Nondeterministic`.

## 4. Parent-to-child materialization

The two child-construction paths of §2 use different binders. The diagram
shows what each one transfers from the parent to the child.

![A parent kernel binds a child along two paths: spawn, build_under, or bind_under goes through the spawn binder, kernel::bind_under, which gives a child on the parent's engine, or a compiled program's child on that program's engine, shared and transit cells, output cells, value copies, then init(), and the coordinate path; traverse and activation_on go through the traversal cascade, which gives a child on the requested engine the tuple elements and cascaded wires by value and narrows its cursors](../diagrams/scope_model-binding-paths.png)

Parent binding is name-based and typed: a child input is bound to the parent
wire of the same name, and a value is checked against the child slot's
type. The spawn binder (`kernel::bind_under`, whose wiring pass takes
`dyn Kernel` on both sides) performs these operations in order:

1. Join the child program's resource scope to the parent's (§4.1).
2. Collect every shared cell visible at the parent, including transit cells
   inherited from ancestors.
3. Attach a matching cell to the child's same-named input slot, when the
   slot's type reads the cell's (§6.1); a cell it does not read fails binding
   with `KernelError::Write(WriteError::FromParent { slot, expected, got })`.
   A coordinate is never bound to a cell, on any engine: a cell whose name
   is a child coordinate's is neither attached nor carried further.
   A visible cell with no matching child slot is retained on the child as
   transit for deeper descendants. A cell keeps its own type and its role
   wherever it is carried, so a descendant binds to it by the type its owner
   made it with, whatever the types of the slots it passed through, and a
   parent's broadcast cell stays read-only below the child that bound it.
4. Suppress a cell from the parent or further out, so that it is neither
   attached nor carried, when the child declares a value of its own for the
   name: a `const`, or an output no input slot of the name backs (a computed
   output, whatever its modifier). The nearest declaration of a name is what
   the child's subtree reads (§5). An `extern` or a `shared` binding is an
   input slot, and step 3 binds it to the cell, so an `extern` reads the
   register above and a `shared` binding joins it.
5. For a parent output that is backed by a parent input slot or is a `const`,
   copy the parent's current cell-aware lookup result into the child's
   input under the host-write rule. A declared input takes the value as it
   is, as does a converted input, whose converter converts it; an input
   whose type was inferred and is not converted takes it converted through
   the boundary adapter catalog. A value the input refuses fails binding with
   `KernelError::Write(WriteError::FromParent { slot, expected, got })`
   ([input_variance.md](input_variance.md) §7). A coordinate is never
   copied.
6. For a computed parent output consumed by the child, attach the parent's
   output cell, which has the output's type, to the child's slot by the same
   rule as step 3. The first ask for the cell gives it the output's current
   value, or `None` when the output is not current, under a lock; from then
   on every pull of that output on the parent publishes the fresh value
   through the cell, whether or not a child still holds it, and a later
   child is handed the cell as it is
   ([cross_fiber_invalidation.md](cross_fiber_invalidation.md) §3.1). The
   child's slot is read-only:
   only the parent's pulls write the cell, and a write to the slot is
   `WriteError::ReadOnly` ([wire_materialization.md](wire_materialization.md)
   §3). Output cells exist on all four engines, so the link is live
   whatever engines the parent and child run on.
7. Initialize the child (`Kernel::init`), after its extern inputs have been
   filled, so each `const` is evaluated once and fixed for the child's life.
8. Refresh the child's own coordinate stratum and append the parent's frozen
   coordinate path.

Coordinate advancement remains explicit. Parent materialization does not copy
a live cycle counter into a child as a substitute for the child's own
`put_coordinates` or iteration binding.

**Traversal cascade.** An activation (the child created for one tuple of a
`for` traversal) is bound by a different, smaller binder: the tuple's elements and the parent's cascaded wires are written into
the body's declared inputs by name, through `Kernel::set_input`, and every
`over` cursor is narrowed through `Kernel::set_cursor`, and the activation is
then initialized, so its `const` bindings read the bound values. The cascade is a
snapshot of the parent's values taken when the traversal is opened: the body
lowers every cascaded wire as a plain extern, so a body that reads an outer
`shared` wire sees the value the wire held at open, not the cell. The two
binders differ in what they transfer to the child (cells, transit cells,
output cells, and coordinates on the spawn path; values on the traversal
path). Both run over the `Kernel` trait and bind a child on any of the four
engines.

### 4.1 Resource scope inheritance

A program's resource scope (`polydat::ResourceScope`,
[library_catalog.md](library_catalog.md), "Resources") is fixed when it
compiles. A `for` body, a subscope built through the builder, a module's
programs, and every kernel created from or forked off a program share the
scope of the program they were built for. A program compiled on its own,
such as a host's per-fiber image, has a scope of its own. Step 1 of the
spawn binder joins that scope to the parent's (`ResourceScope::join`), and
the join has these rules:

- **Delegation.** A scope with no accessor installed resolves each lookup
  through the parent it joined, and that parent through its own, up to the
  first scope with an accessor installed. The link is set on the child
  program's scope, so every kernel of that program, bound, forked, or
  created later, resolves through it. An accessor installed once at the root
  serves every image bound beneath it, including one installed after the
  bind.
- **An installed accessor stays.** A scope with its own accessor installed
  answers its own lookups, and the join leaves it unlinked. An accessor
  installed on a joined scope later takes precedence over its parent.
- **No cycles.** A scope never delegates to itself or to a descendant. A
  child whose scope is the parent's, or one the parent already resolves
  through, is not linked: a builder's subscope shares its parent's scope, and
  a tree's root program bound under a kernel of its own descendant stays the
  root. A join made concurrently with others that would close a cycle is
  severed, leaves the scope joined to nothing, and fails binding with
  `KernelError::Resources(ScopeJoinError::Cycle)`.
- **The first join wins.** A scope joins at most one parent. Binding a
  kernel of the same program again, under the same tree or another, leaves
  the link as the first bind set it, because the program's nodes hold its
  one scope. A host that binds one program under trees with different
  accessors installs an accessor on that program (`CompileOptions::resources`
  when it compiles it). A module built under one tree and instantiated
  under another joins the module's scope, which is its builder parent's
  tree's, to the tree it is first instantiated under, so the builder
  parent's tree resolves through that tree too while it has no accessor of
  its own.

## 5. Visibility and shadowing

The interpreter kernel's `lookup` is the canonical scope-aware read. Its
order is:

1. a defined local folded-output buffer;
2. the same-named input slot, read through an attached cell when present; and
3. for dotted names, the same lookup after replacing `.` with `__`.

`Value::None` means absent at this boundary. A local `const` whose own
expression yields `None` at initialization takes the value of the same-named
wired input instead, so the inherited value remains visible
([none_semantics.md](none_semantics.md)). `find_l2f_violations` reports such
consts, by reading each const's own expression (`__init_<name>`), for strict
callers that reject conditional fall-through.

The nearest declaration of a name wins, whatever kind it is, as lexical
scoping means. A scope that declares a value of its own for a name (a
`const`, or a computed output, which no input slot of the name backs)
shadows every same-named value and cell from further out over its whole
subtree: the binder neither attaches such a cell to the scope nor carries it
past (§4, step 4). The scope's children read the scope's own declaration, a
`const` as a copy and a computed output through its broadcast cell,
read-only (§4, steps 5 and 6), and a child that binds that cell carries it to
its own children on the slot it bound. A scope between them that does not
name the value carries neither the declaration nor the shadowed cell. An
`extern` or a `shared` binding is an input slot bound to what is further
out, so below it the name reads that same register
([wire_materialization.md](wire_materialization.md), "Local-authoritative
shadow"). The rule is the one binder's, so every engine, and every pairing of
parent and child engine, agrees.

The specialized reads have narrower contracts:

- `get_constant(name)` reads only a populated folded-output buffer;
- `input_value(name)` reads only the named input plane and is cell-aware;
- `pull(name)` evaluates a named output's not-current dependency cone; and
- `lookup(name)` performs non-evaluating scope lookup across the local constant
  and input planes.

Reads do not perform type coercion. Types are enforced when the child is
assembled or when a value is written.

## 6. Shared mutable bindings

A `shared` binding is represented by one `SharedCell` attached to every scope
input slot participating in that binding. The cell, not a mirrored local
`inputs[]` entry, is the slot's register. `set_input` writes through the cell;
all cell-aware reads take the current cell value. This holds on all four
engines. A compiled kernel (closure tier, native, or pure native) binds each
`shared` slot to a cell of the same type, its `set_input` publishes through
it, and every run and every pull refresh the slot from the cell when the
cell's revision has moved. `Kernel::shared_cells` returns the cells a
kernel's `shared` bindings are bound to, and `Kernel::attach_shared_cell`
binds a `shared` binding to a cell of the binding's type, one another kernel
holds or one the host made (§2, §6.1). Only a `shared` binding is listed and
takes a host's cell, on every engine: a plain `extern` a binder bound to a
parent's cell is neither (`SharedCellError::NotACell`). A register is
therefore shared between kernels, on the same or different engines, only by
an explicit act. A kernel created from a shared program starts
with a cell of its own per `shared` binding, and with every plain `extern`
its own register again.

A register's starting value is written in its declaration. `shared x := 0`
makes the literal the slot's default. `shared x := <expr>` with any other
expression is evaluated once, by the declaring scope's initialization, and
seeds the register only while its cell is not seeded
(`SharedCell::is_seeded`): a cell a host makes is seeded from the
start, and a kernel's own cell is seeded by its first publication or by
this seed. The test and the seed are one step under the cell's lock, so an
attached child, a cell a host attaches, a second `Kernel::init`, and kernels
initializing over one register on different threads at once never seed it
again ([evaluation_model.md](evaluation_model.md), "Shared registers and
their starting value"). A slot a binder bound to a parent's broadcast cell
is never seeded. A starting value that reads a
coordinate is refused at build, and `shared const` is a parse error, since
a value fixed for the kernel's life cannot also be a register other scopes
write.

Pure native refuses a pull that reads an unset input. A register with a
computed starting value is exempt from that check only until initialization
seeds it. Once seeded, a host that clears the register to `None` makes a
pull that reads it refused, on all four engines
([engines.md](engines.md)).

There is no scope-exit copy and no `propagate_shared_to` API. Ordinary inner
writes become visible to parent and sibling scopes through the shared cell.
Result-binding rewrites use `commit_write_throughs`: the child pulls each
synthetic source output, checks it against the cell's type, and then
writes it through the cell-bound export slot.

### 6.1 Type stability

A shared cell has one `PortType` for its lifetime, recorded in the cell when
it is made (`SharedCell::port_type`). There is no untyped cell:

| Cell | Its type |
| --- | --- |
| a `shared` binding's | the type of the binding's slot, its declaration's |
| an output's broadcast cell, read-only to its holders (`CellRole::Broadcast`) | the output's type (`Kernel::output_type`) |
| one a host makes (`SharedCell::new`) | the type the host states |

A cell's value is always `None` or a stored form of its type that fits it
([type_system.md](type_system.md) §4). Every way into a cell keeps that, by
the one rule of a typed write (`WriteError::check`), on all four engines:

- **A host's publication**, `SharedCell::publish(name, value)` or
  `SharedCellEntry::publish(value)`, returns `WriteError::TypeMismatch` for a
  value that is no stored form of the type and `WriteError::OutOfRange` for a
  carrier outside a narrow type's range. The cell keeps its value and its
  revision. A cell is made holding a value by the same rule. `None` clears a
  cell of any type, as it clears an extern.
- **A kernel's write** to a slot bound to a cell is held to the cell's type,
  with the same two errors. The slot's own type is the cell's, or one that
  reads every value of the cell's, so a value that fits the cell fits the
  slot.
- **A write-through commit** passes a value that is a stored form of the
  cell's type and fits it, a `u64` carrier within a `u8` cell's range
  included; refuses one that is a stored form and does not fit with
  `WriteThroughError::Write` holding the `WriteError::OutOfRange`; converts a
  value of another type through the catalog where the conversion is one of a
  fixed list of lossless widenings; and refuses any other with
  `WriteThroughError::CellType`.

Narrowing and semantic kind changes require explicit graph nodes. A write never
changes the cell's type.

**Attaching a cell is decided by type**, since a kernel reads the values of a
cell it holds with no check. There are two attaches, with one rule each on
all four engines:

- **A host joins two registers** with `Kernel::attach_shared_cell(name,
  cell)`. The cell's type must be the `shared` binding's. Every kernel joined
  to a register writes it with its own binding's declared type, so two
  `shared` bindings of different types are never joined, a `u8` one and a
  `u16` one included. Any other cell is
  `SharedCellError::CellType { name, declared, cell }`.
- **A binder gives a child's input a parent's register** with
  `Kernel::bind_input_cell(name, cell)` (§4, steps 3 and 6). The input takes
  a cell whose every value is a stored form of the input's type that fits it
  and reads there as the number it is:

  | Input | Cells it takes |
  | --- | --- |
  | any type | a cell of that type |
  | `dyn` (a converted input) | any cell; its converter checks each value |
  | `u16`, `u32`, `u64` | an unsigned integer cell no wider |
  | `i16`, `i32`, `i64` | a signed integer cell no wider, or an unsigned one strictly narrower |
  | a register word under any lane view | a register word under any other |

  Every other cell is `WriteError::FromParent { slot, expected, got }`,
  naming the input's type and the cell's: a wider integer, a `u64` cell on
  an `i64` input, an `f32` cell on an `f64` input, a `dyn` cell on a typed
  input, a cell of another kind. The bound slot then writes by the cell's
  type: `set_input` on a `u16` input bound to a `u8` cell refuses 256, and on
  a `dyn` input bound to it refuses text.

The interpreter's raw state (`PolydatKernel::state()`) attaches a cell to a
slot by index with no comparison of types, as it writes a slot's own register
with no check; it has no program to read a type from. Its write to a
cell-bound slot is still held to the cell's type, and panics on a value the
type refuses.

### 6.2 Concurrent semantics

Cell values are protected by a mutex. Concurrent writers serialize, and the
observable value is last-write-wins in mutex acquisition order. Distinct cells
have no combined atomic transaction or global write order. A binding that
requires multi-field atomicity must hold those fields in one typed value or
be coordinated outside the graph.

Each publish also increments a monotonic revision and sets the cell's bit in
the intent word of the scope that created the cell. A cell's intent word
belongs to that scope for the cell's lifetime, wherever the cell is later
attached; a compiled kernel is such a scope, with an intent word of its own
for the cells it seeds. Readers use the revision to invalidate dependent
caches across kernels. The complete memory-order rules and both consumer
realizations are in
[cross_fiber_invalidation.md](cross_fiber_invalidation.md).

### 6.3 Shared streams

A `shared x: stream(T, keep: N) := []` is a stream that is a register of
the scope that declares it ([carried_folds.md](carried_folds.md) §3.11).
Its kept lists, its count, its ended flag, its count of discarded
contributions, and the slots of every fold over it and of every product
stream such a fold makes are `shared` registers of the scope, so every
fork of the scope and every kernel built under it reads them as it
reads any register (§6, §6.2). Their state is one `StreamCell`, which
publishes those registers after every write it applies:

- **The declaring kernel writes the stream directly.** An append, a
  segment's close and the end are each one write of the cell's state
  under its lock, through the scope's cascade.
- **Every other kernel attached to the cells is a writer.** A fork of
  the scope, and a kernel built under it on any path and at any depth,
  appends to an outbox of its own. `commit_write_throughs` publishes the
  outbox and applies it at once; the writer's drop publishes it and
  runs nothing, and the next read or write of the stream by any kernel
  applies it. Each contribution is applied once, as one write, in an
  order nothing fixes.
- **The end is the declaring kernel's.** After it, a commit's
  contribution is refused and a drop's is discarded and counted
  (`stream_dropped`). No other kernel ends the stream or closes its
  segments.
- A kernel whose program declares a stream of the same name owns that
  name for its subtree (§5): its own stream, which the scope's does not
  reach.
- **A distributed shared stream** (`distributed: true`) gives every
  kernel built under the scope, when it is bound, an instance of its own
  of the stream's folds: its appends fold there, and its commit or drop
  sends the accumulation to the kernel it was built under, or to the
  scope, which combines it ([carried_folds.md](carried_folds.md) §3.12).
- `reset_inputs` leaves a shared stream as it is, as it leaves every slot
  bound to a cell. A kernel created from the program starts with a
  stream cell of its own, as it starts with `shared` cells of its own.

## 7. Scope coordinates

A `ScopeCoord` is the ordered name/value map of iteration externs owned by one
scope, excluding names merely inherited from a parent. Each value is read as
its declared type reads it, so an `f32` or `f16` coordinate is the `f64`
holding its number, not its bit pattern ([Type System](type_system.md) §2.3),
and `format_scope_coordinate_path` writes `w=1.5`. A scope-coordinate path
is leaf-first:

```text
[own coordinates] ++ parent.scope_coordinates()
```

Empty strata are omitted by `format_scope_coordinate_path`. Root configuration
inputs are not iteration coordinates. Construction refreshes the coordinate
path only after iteration and parent bindings are installed, so every
initialized kernel exposes a complete path without requiring a caller to walk
the scope tree.

## 8. Program identity and host queries

A host asks a compiled program two kinds of question: whether it is the
program the host saw before, and which of its inputs reach an output.
Both are answered from the program alone, never from a kernel's current
values.

### 8.1 Canonical hash

The **canonical hash** of a program is a SHA-256 digest of what the
program computes. `Kernel::canonical_hash()` and
`KernelProgram::canonical_hash()` return it on every engine, and
`PolydatProgram::canonical_hash()` on the interpreter's program. It is
computed over the graph the compiler resolved, before any engine folds
constants or fuses nodes, so **one program built on the interpreter, the
closure tier, native, or pure native code has one canonical hash**, and
every kernel created from or forked off it reports the same one.

Every kernel built from an assembler's graph carries that graph's
digest, whichever constructor built it: the normal paths, the raw tier
constructors (`compile_closures_raw`, `compile_native_raw`,
`compile_pure_native_raw`), and a graph a host assembles node by node.
A graph assembled by hand hashes as the source program that resolves to
the same graph; the compiler also outputs every input by name through a
port passthrough, so the hand-built graph matches once it declares those
outputs too. An assembler holds no `for` traversal, which the source
compile attaches after assembly, so a kernel a raw constructor builds
from a program with one is hashed without it.

The hash covers:

- every input: its name, port type, kind (coordinate, extern, const),
  and declared default;
- every output, by name: the port that produces it and the Merkle hash of
  the producing node, which is the node's function name, its output ports
  (name and type), and each input slot in order, a wire slot by its
  source (a graph input by name, an upstream node by its own Merkle hash
  and port) and a constant slot by its value (a float by its bit pattern,
  a string or list with its length);
- each output's `const`, `shared`, and `volatile` flags;
- the names declared `const`;
- the names a subscope builder marked inherited, which the scope
  module marks on its program on every engine;
- every cursor's name and extent; and
- every `for` traversal in document order: its comprehension as written
  and its body program's canonical hash.

The order of `cursor` declarations is covered, because it is part of
what the program does: when no cursor of a traversal body has a narrower
slice than another, an activation takes the first-declared cursor's
slice, and that cursor is the first a failure names.

The hash excludes the source text, comments, whitespace, the order of
bindings and of input declarations, the diagnostic context label, the engine, the tree's compile ledger and
resource scope, and every value a kernel holds at run time: coordinates,
extern writes, cell contents, and the values `const` bindings take at
initialization. A `const` whose expression reads an extern is covered by
its expression and by the extern's default, not by the value it takes.

The hash is therefore a sound checkpoint key: a host that saved a
phase's status under the canonical hash of the phase's program may skip
the phase when a fresh compile yields the same hash, and an edit that
changes what the program computes, such as a changed literal, extern
default, `for` body, or comprehension, yields a different one.

```rust
let k = compile(src, &CompileOptions::default().engine(Engine::Closures(Provenance::Auto)))?;
let i = compile(src, &CompileOptions::default().engine(Engine::Interpreter(JitMode::Off)))?;
assert_eq!(k.canonical_hash(), i.canonical_hash());
```

### 8.2 Instance hash

The canonical hash is local to one program. A scope whose inputs come
from its ancestors needs an identity that changes when an ancestor
changes, and the **instance hash** is that identity: SHA-256 over a
versioned tag, the program's canonical hash, and each ancestor's
canonical hash, innermost ancestor first.
`PolydatProgram::instance_hash(&ancestors)` computes it over
interpreter programs, `Kernel::instance_hash(&ancestors)` over kernels
of any engine, and `polydat::kernel::instance_hash_of(own,
&ancestor_hashes)` over canonical hashes from any engine; all three yield
the same value for the same programs. The chain is order-sensitive, and
polydat does not walk it: the host supplies the ancestors it binds the
scope under.

### 8.3 Equivalence and subset

`is_equivalent_to(other)` is true when the two programs' canonical
hashes are equal, and so means what §8.1 means by the same program.

`is_subset_of(parent)` answers whether a scope adds nothing its parent
does not already supply. It is true when the program is equivalent to
`parent`, or when it outputs nothing but its own inputs, which the
compiler re-exports by name, and every input it declares is also
declared by `parent`. The check is structural and conservative: a
program whose outputs are bindings identical to the parent's is not
recognized as a subset, so a host that flattens on this answer flattens
less than it could, never more.

Both are on `PolydatProgram`, comparing interpreter programs, and on
`Kernel`, comparing kernels of any engines; the two give the same answer
for the same programs.

### 8.4 Extern closures

Each of these answers from the program's input provenance, the per-node
record of which graph inputs reach it, and returns names sorted and
without duplicates.

- `extern_closure(outputs)` returns the non-coordinate inputs, externs and
  consts supplied from outside, that transitively feed the named outputs.
  A name the program does not output is ignored.
- `owned_extern_closure()` is `extern_closure` over the outputs the
  program owns, leaving out the outputs a subscope builder marked
  inherited, which a scope re-exports for its descendants without reading
  them.
- `PolydatProgram::resolve_externs_through(seed, &ancestors)` walks a
  chain of enclosing programs, innermost first. Each name in the working
  set that an ancestor outputs is replaced by that output's own extern
  closure in the ancestor; a name no ancestor outputs stays. The result is
  the set of names the outermost scope must supply, which a host
  intersects with its declared parameters to find the parameters a scope
  consumes.

These queries are on the interpreter's program (`Kernel::as_interpreter`
and `KernelProgram::as_interpreter` reach it); a compiled engine keeps no
provenance record to answer them from.

## 9. Program reuse and kernel creation

A scope's program is compiled once and instantiated many times. A kernel
becomes a shareable program through `Kernel::into_program`, and
`KernelProgram::create_kernel` yields a fresh kernel for the calling thread
on the program's engine: every input at its declared default, every `shared`
binding with a cell of its own, nothing current. A child is such a kernel
too; the spawn binder and the traversal binder (§4) each start from one.
Shared-cell handles are shared only by an explicit attach; ordinary buffers
and currency are fresh.

## 10. Composition modes

Polydat has two distinct composition operations:

- **Inline module composition** prefixes and splices module bindings into one
  program before assembly. The module boundary disappears.
- **Layered scope composition** preserves separate programs and kernels and
  connects them through parent-gated materialization.

Inlining is appropriate for reusable pure graph structure. Layering is
required when a distinct activation lifetime, iteration coordinate stratum,
shared-cell boundary, child registry entry, or scope-local constant state must
remain observable.

## 11. Invariants and exclusions

1. Every live child is constructed under its parent; no public path binds two
   independently constructed kernels as parent and child. The only post-hoc
   binding is `attach_shared_cell`, for a single `shared` binding.
2. One scope owns each ordinary mutable state instance.
3. One shared binding has one cell and one stable type across all attached
   scopes.
4. Name resolution is local-constant first, then cell-aware input, with
   `Value::None` treated as absence.
5. Downstream invalidation never rewinds or invalidates an upstream scope.
6. Coordinate-prefix slots and shared cells are mutually exclusive.
7. Shared mutation is last-write-wins; reductions, compare-and-swap, and
   multi-cell transactions are not part of the cell contract.
8. Host-specific loop policies are outside this specification. They may choose
   when to create activations or reset external inputs, but cannot bypass the
   construction, typing, visibility, or cell rules above.

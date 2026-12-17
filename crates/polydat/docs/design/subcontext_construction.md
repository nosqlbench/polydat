---
type: specification
title: Parent-Gated Subcontext Construction
timestamp: 2026-09-27
description: The typed construction boundary for a child scope, enforcing lifecycle isolation and cross-tier write-through.
tags: [scopes, host]
---

# Parent-Gated Subcontext Construction

This specification defines the typed API through which a host builds a child
scope under a parent scope: a builder collects the child's source and
contract, `finalize` compiles and closes it into a module, and the parent's
`spawn` creates the child kernel and binds it to the parent's wires. The
construction is *parent-gated*: a child is created only through a call on its
parent, and that call binds it. This API enforces the lifecycle isolation and
cross-tier write-through that [The Composition
Substrate](composition_substrate.md) requires. A *write-through* is a child
assignment that is published into a shared cell owned by an ancestor scope
(§3.1, §5).

**Related specifications:** [The Composition
Substrate](composition_substrate.md), [The Scope Model](scope_model.md), and
[Wire Materialization](wire_materialization.md).

The governing rule is:

> A child `ScopeKernel` is constructed from a closed `ScopeModule` by its
> parent `ScopeKernel`. `finalize` closes and compiles module matter; `spawn`
> is the single point at which parent/child wiring becomes live.

---

## 1. Public model

```mermaid
flowchart LR
    P[Arc ScopeKernel P] -->|subcontext_builder| B[SubcontextBuilder P]
    B -->|finalize| M[ScopeModule Child P]
    P -->|spawn name, module| C[ScopeKernel Child P]
    C -->|subcontext_builder| G[Next child builder]
```

The construction types are:

- `ScopeKernel<M>` — a typed wrapper around a live `Box<dyn Kernel>` on any
  of the four engines (the interpreter, the closure tier, native, and pure
  native), with a structured name, source context, named-child registry, pull consumers, and
  write-through bindings;
- `SubcontextBuilder<P>` — an accumulator that owns an `Arc` to the parent and
  records imports, exports, body fragments, consumers, and compile
  options;
- `ScopeModule<Child<P>>` — the closed artifact produced by `finalize` and
  consumed by `ScopeKernel<P>::spawn`;
- `ScopeContract<M>` — typed import and export handle bundles branded by `M`;
- `ImportSpec` and `ExportSpec` — named declarations carrying port type and
  lifecycle classification;
- `ChildName` — a hierarchical registry key; and
- `SourceContext` — a diagnostic label with optional file and line range.

`Child<P>` records the parent type in the child type. This prevents handles for
different module brands from being interchanged at compile time. Runtime child
identity is additionally enforced by `ChildName` in the parent's registry.

---

## 2. Builder inputs

### 2.1 Body fragments

`SubcontextBuilder::body` accepts either:

```rust,ignore
BodyFragment::PolydatSource(String)
BodyFragment::Statements(Vec<Statement>)
```

Source fragments are lexed and parsed during `finalize`. Statement fragments
enter the same compiler without a text round trip. Multiple fragments are
concatenated in registration order. An empty body is a contract error.

### 2.2 Imports and exports

Imports classify a name as `CompileConst`, `Extern`, `Shared`, or
`IterationExtern`. Exports classify a name as `Local`, `Final`, `Shared`,
`Coordinate`, or `Volatile` and carry the corresponding binding modifier.

`finalize` enforces exactly these rules:

- `finalize` requires every declared import name to exist among the parent's
  input or output names;
- the compiled body must type-check under the ordinary Polydat compiler;
- an import unused by the compiled body is retained in the module contract and
  is a `CompileEvent::Warning` in the module's compile log;
- a child export cannot shadow a same-named parent `const` output; and
- a child export matching a shared cell visible at the parent becomes a typed
  write-through binding.

`ImportSpec::port_type` and `ImportSpec::classification` are preserved in the
public `ScopeContract`, but `finalize` does not independently compare them with
a typed parent-export manifest. Actual child input slots and shared-cell writes
remain protected by the compiler and kernel slot type checks.

### 2.3 Compile options

The subcontext builder takes the one `CompileOptions`
(`dsl::CompileOptions`, `SubcontextBuilder::with_compile_options`), the
type every compile entry point takes, and reads the settings that affect
the child program:

```text
source_dir
lib_paths
strict
keep_outputs
context
cursor_limit
kernel_opt
input_variance
infer_coordinates
```

`infer_coordinates` is also set by `SubcontextBuilder::infer_coordinates`,
which writes the same field of the options the builder holds, so the last
of the two calls decides (§2.5).

Every option set, the default one included, compiles through the ordinary
Polydat compiler the same way. `finalize` completes the options with what
belongs to the scope: it adds to `inferred_externs` the externs the builder
synthesized as inferred, names its write-through externs as cell externs
([input_variance.md](input_variance.md) §3, §7), charges the compile to
the parent's ledger, and gives the compile the parent's scope, which
decides the names the body reads without declaring them (§2.5). The interpreter's program compiles under it at
`finalize`, from the (possibly rewritten) statements, or from the re-joined
source when no rewrite fired and every fragment is source. The module keeps
the same options and compiles the same statements under them for every other
engine (`ScopeModule::program_on`).

The options carry the module's fold record (`CompileOptions::folds`), made at
`finalize`. The interpreter's compile there is the module's one fold: it
evaluates the body's compile-constant steps and records their values.
`program_on` compiles under the same record, so the program of any other
engine, an interpreter in another cone mode included, takes those values and
runs none of the steps, and a compile-constant side channel in a module body
fires once, at `finalize`, however many engines the module is instantiated on
([engines.md](engines.md) §3.1).

The module carries the compile log of its body, `ScopeModule::compile_log()`:
the events of the interpreter's compile at `finalize`, what each further
engine's compile reports beyond them, and the builder's own warnings
([input_variance.md](input_variance.md) §7).

`KernelOptLevel` also controls whether result-binding support keeps only the
injected slots the body references or retains all diagnostic slots (§3.2).

### 2.4 Pull consumers

`register_pull` records an `Arc<dyn PullConsumer>`, a host object that will
pull named outputs of the child, and carries it into the closed module and
the spawned kernel. A consumer supplies a stable diagnostic label and an
ordered list of output names. Resolving those names into a host pull plan is
the consumer layer's job; this protocol only collects the registrations and
passes them on.

<a id="sec-body-names"></a>
### 2.5 The names a body reads

A module built under a parent is a scope of the parent's, and its body
reads by the rule a `for` body reads by
([polydat_grammar.md](polydat_grammar.md) §4): the names the module
declares are its own, and every other name it reads is the parent's. The
builder takes the parent's scope from its `ParentView`: every output and
input the parent has, with its type, which of the inputs are coordinates,
and the cursors the parent declares. Every path that builds a module
under a parent goes through `finalize`, so every one reads the same way:
`SubcontextBuilder::under`, `ScopeKernel::subcontext_builder` and
`spawn`, `PolydatMatter::build_under` (and `PolydatKernel::build_subscope`
and `ScopedExpr::bind` over it) from source or statements, and an op
template's `add_result_bindings`. `ScopeModule::instantiate_under`
instantiates a module so built.

- A name the body reads, declares nowhere, and the parent has is the
  parent's value: the compile declares an extern of the name, typed as the
  parent has it, which the binder fills when the module is instantiated
  (a parent `const` and an input by value, a computed output through its
  cell). A coordinate of the parent is the module's own coordinate of the
  name, positioned with `put_coordinates`.
- A name the body reads and neither declares nor finds in the parent is
  refused at `finalize`, as `ContractViolation::Compile`, naming the name,
  the binding that reads it and where, and the nearest name the module or
  the parent has, unless the builder infers coordinates (below).
- A dotted projection of a cursor the body does not declare (`q.ordinal`)
  is the parent's projection wire (`q__ordinal`), through an extern of the
  wire, as a `for` body reads it. A parent has every projection of a
  cursor it declares and each projection of an enclosing cursor its own
  body reads, so a projection reaches a module any number of levels down
  where each scope between reads it. A projection of no cursor in the
  parent's scope, and one the cursor lacks, are refused naming the scope
  the cursor was found in.
- A record of the parent is read as the parent reads it
  ([type_system.md](type_system.md) §8.5). The parent reports each member
  by its dotted name (`b.lo`, `deep.inner.a`), and the module knows the
  record by those members, in the order the parent reports them. A member
  the body reads, in a binding, a tile's hole or a tile projection's body,
  a `where` predicate's placeholder (`{b.lo}`, or the wire `{b__lo}`), a
  comprehension's source or bound (`for x in p.xs`, `p.xs[1..]`,
  `0..b.hi`, `0..{b.hi}`) or a nested `for` statement, reaches the module
  through an extern of its dotted name, typed as the parent has it, which
  the binder fills as it fills a plain name: by value from a `const`
  record, through the cell of a computed member. A record read whole
  where the language reads one (a module's record parameter, `step(b,
  x)`; a `fold`'s start; a copy, `c := b`) is read as each of its
  members. Only the members the body reads reach it; a module that
  declares the record's name keeps its own. A `shared` record's member
  is read by the output the parent reports it by (`home.lo`), not the
  slot behind it (`home__lo`). A `stability_profile` result is a record
  like any other, and a product stream's kept lists (`phases.mean`) are
  read by name, while a fold over the stream itself is refused
  ([carried_folds.md](carried_folds.md) §5.4), naming a kept list to fold
  instead. A member the record lacks is refused naming the members it
  has (`` `b` has members `lo`, `hi`, and no member `nosuch` ``), in a
  binding and in a placeholder alike; a base that is a record or a cursor
  in no scope around the body is refused as a projection of no cursor;
  and a `for` body of the module that reads the record whole is refused
  as a `for` body of the parent is. A grandchild reads a record of its
  grandparent through the middle scope, which has the members its own
  body reads.

`SubcontextBuilder::infer_coordinates(true)` (the options'
`infer_coordinates`, §2.3) makes a name the body reads that neither the
body nor the parent declares the module's own `u64` coordinate, where it
is refused, by the rule and the code a top-level program's undeclared
names take ([polydat_grammar.md](polydat_grammar.md) §4): the names in
name order, after the inputs the body declares, whether or not the body
declares any. So a body with `input a: u64` that reads `a + b`, with `b`
declared nowhere, has the coordinates `a` and `b` with the option on, and
is refused naming `b` with it off, its default. A name the parent declares
is still the parent's value, and a coordinate of the parent is still the
module's own coordinate of the name, among the others in name order.
Under a workload root of `extern seed: u64 = 0` and `root_x := seed + 1`,
which has no coordinates, the body `id := hash(cycle + seed)` has the
inputs `cycle` and `seed`: `cycle` its one coordinate, which
`put_coordinates` positions, and `seed` the root's value. The option
applies to every name the body reads, whatever the parent is and whatever
coordinates the parent has: a host that wants inference only for the first
scope that takes coordinates checks `coord_count() == 0` on the parent
itself, and a host leaves it off for a body whose every name must be
found, such as a predicate where a typo is to be refused. `strict` refuses
the name with the option on too.

`strict` refuses, as it does for a program, every name the body reads and
does not declare, the parent's included. A program compiled on its own and
bound under a parent (`bind_under`, `PolydatMatter::builder().program(…)`)
was compiled with no parent: its undeclared names are its own inputs, as
any program's are.

---

## 3. Finalization

`SubcontextBuilder::finalize` performs these operations in order:

1. Snapshot the parent input and output name sets.
2. Reject declared imports that have no matching parent name.
3. Reject a child export that shadows a parent `const` output.
4. Discover shared cells visible at the parent, including cells inherited from
   an ancestor.
5. Parse every source body fragment and concatenate all statements.
6. Rewrite shared export collisions into explicit write-through form.
7. Compile the rewritten statements with the requested compile options,
   charging the compile to the parent's `CompileLedger`, under the
   parent's scope (§2.5): a name the body reads undeclared is the parent's,
   or refused, or, where the builder infers coordinates, the module's own
   coordinate. The module's program carries that ledger.
8. Apply inherited-output marking before the program `Arc` is shared.
9. Bake write-through metadata into the compiled program.
10. Record a warning in the module's compile log for each declared import
    not represented in the compiled input/output closure.
11. Verify every write-through has both its child input slot and synthetic
    output.
12. Seal program, contract, context, consumers, write-through bindings, and
    the compile log into `ScopeModule<Child<P>>`.

The resulting artifact has no live parent reference. Its parent-dependent
decisions have already been made by the builder that held the parent.

### 3.1 Shared write-through rewrite

When a child export `X := expr` matches a shared cell named `X` visible at the
parent, finalization rewrites the single-target binding conceptually as:

```polydat
extern X: <cell-type>
__write_X := expr
```

It also records:

```text
WriteThroughBinding {
  export_name: "X",
  source_output: "__write_X"
}
```

Tuple-target bindings are not write-through shapes. They are left to ordinary
compiler validation and cannot silently update one shared cell.

A slot of a `shared` stream is not a write-through target either. A child
binding named as a stream of the scope, `samples := fold(for x in local, …,
split: …)`, is left as it is written: it is the child's own product stream,
which the binder links to the scope's stream when the child is bound, so
that the products its segments close are the elements it contributes, and
the end of its scope contributes its open segment
([carried_folds.md](carried_folds.md) §3.11.6). Finalization refuses such a
fold whose products are not of the stream's element type, or a fold named
as a distributed stream or a product stream of the scope, naming both
types; the binding refuses it again for a program bound with `bind_under`,
as `SharedCellError::StreamFeed`.

### 3.2 Result bindings

`add_result_bindings` parses result-source statements and applies the same
write-through path. It has these additional rules:

- empty source is a no-op;
- `body: json`, `count: u64`, and `ok: bool` externs are injected only when
  referenced under release optimization;
- diagnostic optimization retains all three slots;
- assignments to `body`, `count`, or `ok` are rejected because those names are
  runtime-injected inputs; and
- only result LHS names that collide with an in-scope shared cell are declared
  as shared exports for rewriting.

Non-colliding result bindings remain ordinary child outputs with their inferred
types.

The names `body`, `count`, and `ok` and their types are a host convention: a
host that binds an operation's result into a child scope injects them. Polydat
hosts the convention here because the write-through rewrite is the mechanism
it needs; nothing in the language depends on the three names.

---

## 4. Spawn

`ScopeKernel<P>::spawn(name, module)` is the only call that creates a live
typed child. `name` is the `ChildName` the child is registered under in the
parent, and `module` is the `ScopeModule<Child<P>>` that `finalize` produced;
the call consumes the module and returns the new `ScopeKernel<Child<P>>`, or a
`ContractViolation` error. It performs these steps:

1. It locks the parent registry and rejects an existing `ChildName`, reporting
   the prior and current `SourceContext` values.
2. It records the child name.
3. It creates a kernel for the closed child program on the parent's engine
   and binds it under the parent (`ScopeModule::instantiate_under`, through
   `kernel::bind_under`). The program on that engine is compiled from the
   module's statements under the module's options, so it has the inputs
   the interpreter's program has, the coordinates an `infer_coordinates`
   build inferred included (§2.5), and the host positions them with
   `put_coordinates` on the child. The child is a separate kernel that owns its
   outputs and their storage ([Runtime Model](runtime_model.md) R4). Shared
   cells visible at the parent attach to matching child slots and remain
   available for transitive descendant wiring. A binding failure releases
   the child's name and returns `ContractViolation::Bind`, which holds the
   `KernelError`.
4. It transfers context, consumer registrations, and write-through bindings to
   the new `ScopeKernel<Child<P>>`.

No subsequent API changes the child's parent or cross-binding shape.

### 4.1 Named-child registry

`ChildName` is a segment vector with constructors for phases, operations,
iterations, and composed paths. Segment equality defines identity.

A second live registration under the same name returns
`ContractViolation::DuplicateChild`. `release_child(name)` removes the
registry entry; it does not invalidate an already returned child kernel. After
release, the parent may spawn a replacement under that name. This explicit
transition supports iteration re-traversal without weakening duplicate-spawn
detection.

The entry holds the child's kernel weakly. When the child is still alive,
`release_child` publishes what it appended to the `shared` streams of the
scopes around it and did not commit, as the child's drop would: a hand-off
that runs no step, and a contribution to a stream that has ended is
discarded and counted ([carried_folds.md](carried_folds.md) §3.10.2,
§3.11.4). Its signature is unchanged, so it reports nothing.

### 4.2 Cross-generation sharing

`shared_cells_in_scope` enumerates both cells owned by the parent and cells
attached from its ancestors. Spawn forwards this visibility through silent
intermediate scopes. A root shared cell can therefore bind a grandchild even
when the intermediate body's graph never reads the name.

This transit behavior affects cell availability only. Ordinary non-shared
values follow normal parent/child import and materialization rules.

---

## 5. Write-through after evaluation

`ScopeKernel::commit_write_throughs` is called after the child has produced its
values for a coordinate. It commits the child kernel
(`Kernel::commit_write_throughs`) whether or not the module has write-through
bindings: the bindings first, then the child's appends to the `shared`
streams of the scopes around it ([carried_folds.md](carried_folds.md)
§3.11.3), each outbox published and applied as one contribution, a refusal
returned as `WriteThroughError::Stream`.

For each binding it:

1. pulls the synthetic `__write_X` output;
2. resolves the child input slot for `X`;
3. validates or applies the permitted boundary conversion against the slot's
   fixed `PortType`; and
4. writes the value through that input slot to the attached `SharedCell`.

The implementation uses a two-pass pull-then-write sequence to avoid competing
mutable borrows of the kernel. An unhealable type mismatch returns an error at
the write site. Shared-cell concurrency remains last-write-wins by mutex
acquisition order as specified in [The Scope Model](scope_model.md).

---

## 6. Lifecycle and ownership

```text
parent live
  └─ builder open
       ├─ module matter mutable
       └─ finalize
            └─ closed ScopeModule
                 └─ parent.spawn
                      └─ live child ScopeKernel
```

- The builder owns an `Arc` to the parent for its complete lifetime.
- `finalize` consumes the builder.
- `spawn` consumes the module artifact.
- A compiled `PolydatProgram` is immutable and shareable.
- The spawned `ScopeKernel` owns one synchronized mutable kernel state.
- Independent kernels for other fibers are created from the immutable program
  through `KernelProgram::create_kernel`; they are not created by repeating
  `spawn` for the same named child.
- Hot rebinding and multi-parent construction are unsupported.

Direct compilation (`compile`) creates a root kernel on any of
the four engines (the interpreter, the closure tier, native, and pure
native), but it does not create a typed child relationship. The second
sanctioned construction path is `PolydatMatter::build_under(&dyn Kernel)`,
which `PolydatKernel::build_subscope` and `Construction::subscope` call; it
returns the child as a `Box<dyn Kernel>`. Its matter is built by
`PolydatMatter::builder()` from exactly one of source, pre-parsed
statements, or a compiled program, and the kind of matter decides the
child's engine:

- **Source and statement matter build on the parent's engine.** The matter
  goes through a builder over a view of the parent (`ParentView`) and this
  protocol's `finalize`, and the module is instantiated on the engine the
  parent runs on. A child written as source under a pure native parent is a
  pure native kernel.
- **Program matter keeps the engine it was compiled for.** A program given
  through `PolydatMatterBuilder::program(Arc<dyn KernelProgram>)` is already
  compiled for one engine, and the child runs on that engine. The binder
  wires it under a parent of any engine (`kernel::bind_under`), with its
  iteration bindings written first.

A binding failure on this path returns `ContractViolation::Bind`. There is
no free-function construction path besides `kernel::bind_under`, which
takes a program and creates the child itself.

---

## 7. Error contract

The active construction errors are:

| Error | Boundary |
| --- | --- |
| `UnboundImport` | A declared import name is absent from the parent input/output closure. |
| `FinalShadow` | A child export collides with an immutable parent output. |
| `DuplicateChild` | The parent registry already contains the child name. |
| `Compile` | Parsing, rewriting, type checking, or write-through structural validation fails. |
| `StrictNonePropagation` | Strict intermediate-scope materialization would silently fall through after a `const` binding produced `None`. |
| `Bind` | Binding the child under its parent failed; it holds the `KernelError`. |

Binding fails when a value copied from the parent is refused by the child's
input (`KernelError::Write(WriteError::FromParent { .. })`,
[input_variance.md](input_variance.md) §7) or when a `const` binding's
expression fails as the child is initialized (`KernelError::ConstInit`,
naming the const). `kernel::bind_under` returns the `KernelError`, and
`spawn`, `build_under`, `build_subscope`, and `Construction::subscope`
return it as `ContractViolation::Bind`.

`SourceContext` accompanies construction diagnostics so failures identify their
logical scope and, when supplied, source file and line range.

---

## 8. Normative invariants

**SC1 — Parent gate.** A typed child kernel is produced only by its parent from
a finalized child module.

**SC2 — Closed artifact.** Module body, program, contract, consumers, and
write-throughs cannot be amended after `finalize`. The compile log grows only
by the events of the module's own compile on a further engine.

**SC3 — One binding point.** Parent/child cell attachment occurs during
`spawn`; no public hot-rebind path exists.

**SC4 — Name closure.** Every declared import resolves to a parent-visible name
before body execution.

**SC5 — Immutable shadow protection.** A child cannot redefine a same-named
parent `const` output.

**SC6 — Explicit shared writes.** A child assignment updates an ancestral
shared cell only when finalization produced a `WriteThroughBinding` and
`commit_write_throughs` publishes it.

**SC7 — Type-stable publication.** Every write-through is checked against the
fixed target slot type before publication.

**SC8 — Transitive cells.** A shared cell remains visible through intermediate
scopes that do not consume it.

**SC9 — Named ownership.** Duplicate live child names are errors; reuse requires
an explicit registry release.

**SC10 — Program/state separation.** Program sharing does not imply mutable
state sharing between independent kernel instances.

---

## 9. Relation to traversal activation

Polydat has two ways to produce a child kernel bound to outer wires, and this
protocol is one of them. Both produce a separate child kernel (R4) over a
program compiled once, both bind the child's declared externs to the outer
scope by name through typed writes, and both start the child with fresh
buffers and nothing current. They differ in who composes the child and what
is transferred to it:

- **Subcontext construction** is for a host-composed child with a contract:
  the host supplies imports, exports, body fragments, consumers, and result
  bindings, and the parent's `spawn` binds the child through the full binder
  ([Scope Model](scope_model.md) §4) — shared cells and transit cells
  attached, computed parent outputs attached as broadcast cells, the child
  initialized so its `const` bindings are evaluated from the bound values,
  scope coordinates threaded. The child runs on the parent's engine.
- **Traversal activation** is for the language's own `for`: the body is
  compiled with the parent, and `TraversalStream::activation_on` creates one
  kernel per tuple on the engine the host asks for, binding the
  tuple's elements and a snapshot of the cascaded wires by value,
  narrowing every cursor, and then initializing the activation
  ([for_traversal.md](for_traversal.md)).

In both forms, the iteration does not decide what the child contains. A
comprehension determines the order and the values of the tuples; a host's
scope walker decides the imports, the exports, and the body fragments that
make a child from one tuple; and this protocol's `finalize` validates the
contract between them. Polydat compiles the module matter and binds the named
child. The host releases a replaceable iteration child, through
`release_child`.

Both paths run on all four engines (the interpreter, the closure tier,
native, and pure native) and are expressed over the `Kernel` trait. The
subcontext path through `spawn` transfers cells, and the traversal path
transfers values: a traversal body sees a snapshot of the cascaded wires
taken when the traversal opens. The surface a host needs around the binder
to run a whole scope tree on a compiled engine, the per-cycle operations in
particular, is specified in [native_scope_trees.md](native_scope_trees.md).

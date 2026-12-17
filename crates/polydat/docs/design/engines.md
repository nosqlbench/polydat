---
type: specification
title: Execution Engines
timestamp: 2026-09-27
description: The P1, P2, P3, and pure-native engines, the rules every engine follows, provenance modes, the selector, slot representation, and engine equivalence.
tags: [engines, runtime]
---

# Execution Engines

This document specifies the four engines a program runs on (the interpreter
(P1), the closure tier (P2), native (P3), and pure native); the rules all four
follow, so that a host's choice of engine changes how fast a program runs and
nothing else; the provenance modes and the selector that picks one; and the
slot representation the three compiled engines share.

**Related specifications:** [jit_boundary.md](jit_boundary.md) (the Cranelift
call and failure boundary); [graph_compiler.md](graph_compiler.md) (graph
qualification and fusion order); [runtime_model.md](runtime_model.md) (the
runtime's evaluation rule and the ownership of every output).

## 1. The engines

| Engine | Representation | Construction |
| --- | --- | --- |
| Interpreter (P1) | `PolydatKernel` over `Box<dyn PolydatNode>` and typed `Value` buffers, with native cones per its `JitMode` | `Engine::Interpreter(mode)`; `compile_interpreter` and `PolydatAssembler::compile` for the concrete type |
| Closure tier (P2) | Every node's generated closure over one flat `u64` slot buffer | `Engine::Closures(provenance)` |
| Native (P3) | Cranelift native code for every node with a lowering and the node's closure elsewhere, over the same slot buffer, one native function per fusion unit: a connected, convex group of eligible nodes (§8) | `Engine::Native(provenance)`, in every build: without the `jit` feature the same kernel runs with every step a closure and no native segment in it |
| Pure native | Cranelift native code and nothing else: no closure fallback, so a node with a kit but no lowering runs through its kit, and a node with neither refuses the program | `Engine::PureNative(provenance)`, with `Raw` or `PushPull` only; refused by a build without the `jit` feature |

The closure tier, native, and pure native are the three **compiled engines**;
in this document "every compiled engine" means those three, and "all four
engines" adds the interpreter.

Pure native is the differential tier behind P3 (§8): the engine whose results
are compared with P3's to test the native lowerings. A host may name it; it is
not internal. It differs from `Native` only in what it does with a node that
has neither a native form nor a kit (the function the `#[polydat_node]` macro
generates to run the node's body directly on the slot buffer, which native code
can call; [compiled_handles.md](compiled_handles.md) §5): `Native` runs that node's closure and always succeeds, while
pure native refuses the program and names the node. Pure native runs the whole
program as one native function, calling a node's kit where the node has no
lowering, so it is the only engine that refuses a program in which some node
neither lowers nor has a kit; `Native` never fails for that reason. Every node
registered in this library has a kit (§8), so the two tiers accept the same
library programs; they differ only on a host's own registered nodes, which is
where a node with neither a native form nor a kit occurs in practice. Pure native supports the two provenance modes
the differential needs, `Raw` and `PushPull`. It refuses any other named mode,
and `Auto` resolves to one of the two.

**A build offers every engine it can realize.** Some architectures have no
code generator, and a build for one still offers three of the four engines:
the interpreter, the closure tier, and the native tier with every step a
closure and no native segment in it. The engine names a kernel architecture;
how much of a program the build lowered to machine code is the *plan*, which
`Kernel::plan` reports on all four engines. Only pure native is refused on
such a build, because it consists solely of native code and cannot exist
without a code generator.

`Engine::default()` is P3 with the `jit` feature and the closure tier without
it. The default is the fastest engine the build has, which is decided by
measurement rather than by which engines are available.

A host names an engine in the compile options,
`compile(src, &CompileOptions::default().engine(engine))` (or
`compile_ast`, or either `_logged`), or with
`PolydatAssembler::compile(engine)`, and gets a `Box<dyn Kernel>` or one
error type, `KernelError`. A host that names none gets `Engine::default()`:
P3 with the `jit` feature and the closure tier without it, with the
provenance mode left to the selector. Compiled code is the default. The
interpreter is available by choice, and it is the semantic oracle: the
reference whose results the three compiled engines are checked against.

**The engine is a preference on the compile options**, and the compile
options are the only place a caller states one. The normative path is to
leave `CompileOptions::engine` unset: it defaults to `Engine::default()`, so a
host that never mentions an engine gets the most compiled engine the build
has, and gets a faster one automatically when a build gains a tier. Naming an
engine is for testing, measurement, and demonstration, such as a differential
test that wants the interpreter as its reference or a benchmark that runs each
tier in turn. `compile` takes an engine argument as a
per-call override for a caller that holds one options value across several
tiers.

Two rules keep the reported engine accurate:

- A preference the build cannot realize is **refused** rather than silently
  replaced (§4).
- Every kernel reports the engine it actually runs through `Kernel::engine`,
  so the reported configuration is the one the kernel has rather than the one
  that was asked for. A request for `Auto` asks the factory to choose, and the
  kernel reports the engine and mode chosen.

### The trait is the surface

**A kernel is used through the `Kernel` trait.** Every entry point that
builds a kernel returns a `Box<dyn Kernel>`, and every way of driving one
(coordinates, externs, cursors, evaluation, typed reads, traversals, cells)
is a trait method with the same meaning on all four engines. A host writes
against the trait and never needs to name an engine.

Only two things are outside that rule:

- **Configuring a kernel**, which happens before the kernel exists, through
  `CompileOptions`.
- **Observing an engine's own implementation detail, in testing and
  diagnostics.** The interpreter's concrete `PolydatKernel` exposes its
  program, its `Lookup` view, its subcontext builder, and its constant and
  wire readers. A differential test asserting on the graph that was built,
  and a diagnostic reporting on it, both need these, and nothing else should
  use them. `compile_interpreter` is the only entry point that
  returns this concrete type, and its name says so.

The compiled engines' implementation detail is exposed through a
**subtrait**, not through hidden methods on `Kernel`. The three compiled
engines lay a program out over one flat `u64` slot buffer (§6), and
`SlotKernel: Kernel` exposes that layout: a raw `u64` instead of a `Value`,
an evaluation that returns one word, and a borrow of a by-reference
output's scratch. A slot itself is never in a host's hands: a `SlotReader`
bound to the kernel resolves the outputs named on it to their slots and
reads that kernel alone (§3.5, "An index is its kernel's, by type").
`PolydatAssembler::compile_slots(engine)` returns a
`Box<dyn SlotKernel>`, so a benchmark measuring a tier or a test asserting on
the slot layout uses the extended surface without naming a kernel type, and
the same box upcasts to `Box<dyn Kernel>` wherever the ordinary surface is
enough. One kernel, built once, offers both views.

Because it is a subtrait, the extended surface is opt-in rather than merely
undocumented: a caller that does not write `use SlotKernel` does not have
these methods on its kernel. `#[doc(hidden)]` would hide the rustdoc entry
but leave the method on the type, where autocomplete still offers it and
nothing at the call site marks the intent; the import is that mark. The
interpreter does not implement the trait and cannot, because its buffers
hold typed `Value`s and it has no slot to name, so
`compile_slots(Engine::Interpreter(_))` is refused with that reason.

The entry points state in their names which surface they return:

| Returns | Entry points |
| --- | --- |
| A kernel through the trait on the default engine | `compile`, which is `compile` under a shorter name |
| A kernel through the trait, engine from the options | `compile` and its `_with_options` form |
| A kernel through the trait, engine named | `compile`; `compile` and `compile_ast`, which take an engine beside options |
| The interpreter's concrete kernel | `compile_interpreter` and its `_with_options` and `_with_log` forms; every such entry point has `interpreter` in its name |
| No kernel | `compile_to_assembler` (an assembler, which has no engine until something compiles it); `compile_checked` (a diagnostic report beside its result); `parse_polydat` (the program tree, which is the form a transform rewrites) |

Every kernel-returning entry point without `interpreter` in its name
builds on the engine the options name, and so defaults to the most
compiled engine the build has; so does the binary, whose default is
`--engine auto`. A differential test that needs the interpreter as its
oracle asks for it by name, through `compile_interpreter` or
`Engine::Interpreter`.

A host that changes a program before running it takes three steps: parse,
transform, compile. This is deliberate, because a transform composes with
every other transform, while an entry point per host feature composes with
none. `add_tiles` adds tiles a host built from its own configuration,
`assign_values` fixes an extern, and a host that wants both applies both to
one tree and compiles once.

**Every failure on the trait is structured.** No method on `Kernel`
reports a failure as a `String`. A write that cannot be made returns
`WriteError`, which names what went wrong and holds the facts rather
than a sentence: the wire was not found (with the names that would have
resolved), the value did not satisfy the slot's declared type (with both
types), the value is a carrier outside the declared narrow type's range
(with the type and the value), the slot is a coordinate and is written
through `put_coordinates`
instead, the slot is a `const` and is not written at all, or the value
was one a binder copied from a parent (with the parent as its source).
A traversal that does not open returns `TraverseError` (no traversal at
that index, or the comprehension's own `RuntimeError` with the `for` it
came from); a cell that is not attached, `SharedCellError` (no such
`shared` binding, with the ones there are, or a name that is not one);
and a write-through that is not committed, `WriteThroughError` (a value
of another type than the cell keeps, with both types, or the refused
write). Each prints the sentence it used to be. A caller can branch on the variant, and a test can
assert the variant rather than match message text, so "all four engines
refuse alike" can be checked as equality of values.

**A failed build returns an error, never a kernel.** Every construction path
returns `KernelError` on failure, which distinguishes the ways a build
fails:

- `Source`: the source did not parse or compile;
- `Assembly`: the graph did not assemble;
- `Refused`: the graph assembled, but this engine cannot run some node in it
  (naming the node and the engine);
- `ConstantFold`: a value the program computes at build could not be computed
  (§3.1); all four engines report it alike, because no engine can compute it;
- `ConstInit`: a `const` binding could not be computed when the kernel was
  initialized, which a build does;
- `Write`: a value written into the kernel while building it, an iteration
  binding or a value a binder copied from a parent, was refused; and
- `Resources`: binding a child under a parent could not join their resource
  scopes.

Rationale: a kernel returned for a failed build, such as an empty one with no
nodes, inputs, or outputs, looks like a working program that computes nothing
and hides the real error. It is the same fault as reporting a configuration
that was not realized.

Pure native compiles the whole program into one native function. It is the
differential tier that tests the native lowerings against the closures, and
it runs the Tier-1 register kernel
([simd_isa_autopromotion.md](simd_isa_autopromotion.md)). Although it is one
function, a run does not execute the whole program:

- The function is built of the same fusion units as P3's segments (§8), one
  block each, and is entered with a list of units and the units' clean flags.
- The code tests each listed unit's flag itself, skips a current unit,
  dispatches a stale one through a jump table, and marks it current when its
  block ends; a unit that fails stays stale.
- A pull passes its output's cone order, computed at build for every output
  into a table indexed by slot, and `eval` passes every unit. The rule of
  §3.1 therefore holds on pure native as on the other three engines, a pull
  costs its cone and not the program, and no pull hashes, filters, or
  allocates on the way into native code.
- A unit runs whole, so the units a pull passes are closed over every
  member's producers.
- In `Raw` mode a write makes every unit dirty, and each unit then runs at
  most once until the next write. In `PushPull` a write dirties the units
  that depend on what changed. In both modes every pull and every `eval`
  first dirties the units holding volatile steps (`volatile_units`), so each
  read runs them again.
- A side channel's unit is the exception in `Raw`: a write dirties it only
  when the written input is one it depends on, as in `PushPull`, because a
  rerun of a current side channel is observed (§3.1). `Raw` keeps a
  dependents list for those units and for no others.
- A shared-cell refresh (cross_fiber_invalidation.md §5.2) is taken before
  the run and dirties units as a write does. In `PushPull` it dirties only
  the units that depend on each refreshed slot, through the same dependents
  lists a write uses. `Raw` keeps dependents lists only for its side
  channels, so a refresh there dirties every other unit, and the side
  channels that depend on a refreshed slot.
- Before running, the kernel checks one count, the unset externs its native
  code reads (`Externs::unset_read`), and consults the pulled output's own
  inputs only when that count is nonzero (§3.3).

It calls a node's kit where the node has no native lowering, refuses a node
that has neither, and is `#[doc(hidden)]`: the
differential suites and the ladder benchmarks construct it, and one engine's
concrete kernel, through builders of their own, which are not a host
surface. A host selects an engine with `Engine`.

## 2. The interpreter engine

When the `jit` feature is enabled, the interpreter runs parts of the graph as
native code in cones: connected regions of eligible nodes, each fused into one
native function. `JitMode`, the interpreter engine's only setting, decides how
much of the graph is fused. It is passed in `Engine::Interpreter(mode)` or set
per assembler with `set_jit_mode`, and it applies to the kernel being built,
never to the process, so two hosts in one process compiling under different
modes each get the mode they asked for. The kernel reports the mode it was
built with as its engine.

- `Off` leaves the typed P1 graph unchanged;
- `Auto`, what a host gets when it names none, extracts eligible connected
  cones containing at least two nodes; and
- `Force` permits a one-node eligible cone, and a cone it plans is built as
  native code or the compile fails (§2.1).

The planner forms cones from the fusion units of §8, by the rule native code
and pure native code use: connected groups of eligible nodes of one lifecycle,
one volatility, and one set of extern dependencies. A group that is not convex
is split by §8's convexity rule into the same pieces native code forms from
it, and each piece is then planned as a cone of its own, subject to the input
bound (§2.2), the mode's minimum size, and the code generation fallback
(§2.1). For example, with `extern e: u64 = 9`, in `a := hash(x)`,
`c := add(a, 1)`, `s := default_or(e, c)`, `b := hash(c + s)`, the path from
`c` through `default_or` re-enters the group at the addition, so `a` and `c`
form one cone and the addition and `b` form another. `default_or` is in
neither: it handles a `None` input itself, and one of its inputs is the extern
`e`, which a host may clear, so a `None` could reach it across a cone's
boundary (§3.3). The native engine keeps it out for the same reason, as a
closure step between two segments. A node of this kind does join a cone or a
segment when a `None` cannot reach it: every input is computed inside, or is
a coordinate or a literal constant, which always have a value.
`Kernel::regions` reports the placement (§3.5).

An extracted cone is replaced by a synthetic fusion node whose `eval` invokes
the compiled native segment. Unsupported nodes, boundary types, lifecycle
classes, and purity shapes remain in P1. The graph's canonical identity walks
through fusion nodes to their scalar subgraph, so changing the cone mode does
not change program identity.

### 2.1 Code generation fallback

The planner builds a cone's native code before the cone's members leave the
graph, so a build that fails leaves the members exactly where the interpreter
put them. What happens next depends on the mode:

- Under `Auto` the compile succeeds. The cone's members run as interpreter
  nodes, every output has the value the interpreter computes, and the
  fallback is recorded on the program's `CompileLedger`.
- Under `Force` the compile fails with `AssemblyError::NativeCone`, which
  names the cone by its members and carries the code generator's error text.
  `Force` asks for native code, so a cone that cannot be built is an error
  rather than a silent change of engine.

The ledger record is a `ConeFallback`, read with
`CompileLedger::cone_fallbacks()`. It holds the diagnostic context of the
program the cone belongs to, the members' function names in program order
(their count is the cone's size), the program outputs the members produce,
the number of distinct boundary inputs the cone reads, a `ConeFallbackKind`,
and the reason text. `Codegen` is the kind for a failed build, and its reason
is the code generator's error. The ledger is shared by every program of a
tree ([for_traversal.md](for_traversal.md) §5.1), so a host that compiles a
program reads every fallback of its bodies from the root's ledger.

Eligibility and the build classify each member with the same classifier, so a
build fails only for a node whose native form changes between the two
classifications, such as a host's own node, or for a defect in a lowering or
in the code generator. The record names that cone, so the fallback is visible
to the host as well as to the audit channel.

### 2.2 The per-piece input bound

One cone reads at most 64 distinct boundary inputs (`MAX_CONE_INPUTS`). The
bound is an implementation limit of each piece the planner builds, not of the
component the fusion rule forms (§8), and it never leaves a component on the
interpreter merely because the component is large.

The bound applies after the convexity split (§2): a component that is not
convex is first split into its convex pieces, and each convex piece that reads
more than 64 boundary inputs is cut again. The planner walks the convex
piece's members in topological order and adds each one to the open piece until
the next member would take the piece's boundary past 64; that member opens the
next piece. Each piece is then split into its connected parts, so a pull runs
only the part its output needs. The pieces keep every property of the
component they are cut from:

- A run of a convex piece's topological order is convex, and every wire
  between two pieces runs forward, so the pieces form no cycle.
- Every piece keeps the component's lifecycle, volatility, extern set, and
  purity, because the planner cuts only within one component.
- A piece reads a producer from an earlier piece as a boundary input, the
  same way a cone reads any node outside it.
- Each piece is subject to the mode's minimum size, so under `Auto` a
  one-node piece stays on the interpreter.

A single node that reads more than 64 distinct boundary inputs fits no piece.
It stays on the interpreter under either mode, and the ledger records it with
the kind `InputBound`, its input count, and the bound it exceeds. The pieces
before and after it are built as usual.

For example, a chain `s1 := u64_xor(x0, x1)`, `s2 := u64_xor(s1, x2)`, and so
on through `s99`, reads 100 inputs as one component. It is built as two
native cones: the first holds `s1` through `s63` and reads `x0` through
`x63`, and the second holds `s64` through `s99` and reads `s63` and `x64`
through `x99`. The program `t := sum(h, x1, …, x69)` gives `sum` 70 boundary
inputs, so `sum` stays on the interpreter and the ledger records it.

## 3. The rules every engine follows

There is one feature set, defined by the documented public API and by the
language: every declaration, node, construct, and runtime interaction a
program can express. All four engines (the interpreter, the closure tier,
native, and pure native) accept every program in that set, with the two
refusals of §8, and produce the same values, the same `None`s, the same
failures, and the same side effects for the same inputs and the same reads,
with the one pure-native exception §8 names. The rules below guarantee this.
Each is stated once, here or in the named document, and other documents cite
it.

### 3.1 One evaluation rule

All four engines evaluate under the runtime model's rule (runtime_model.md,
R1):

- A step is current until an input in its provenance changes.
- A volatile step (a nondeterministic node, a `volatile` wire, or a step
  downstream of either) runs again at every read, a `pull` or an `eval`,
  whose cone reaches it, and at most once within one read. The steps
  upstream of the fulcrum, the most upstream volatile node, stay current
  under the first rule (runtime_model.md, R1.v).
- A `const` binding is evaluated once, when the kernel is initialized, and
  its value is fixed until `Kernel::init` runs again.
- Making a kernel evaluates nothing but its `const` bindings: not a build,
  `create_kernel`, a binder, a fork, or a `for` activation. A
  nondeterministic node or a side channel runs first at the first read
  whose cone holds it, so a fresh build's `counter(100)` reads 100 at its
  first read on every engine, and making another kernel of the program
  takes no value from it. (`counter` keeps its count in its node, which
  every kernel of a program shares, so a created kernel and each
  activation go on from the last value read.)
- A compile-constant step is folded once at build on all four engines,
  through its node's `eval`, and the fold is logged the same way. Every
  engine evaluates every compile-constant node by `eval`, over the values
  of the constant nodes it reads and by the None rule (§3.3), whatever its
  value's type and however many outputs it has, and keeps the values as
  typed `Value`s, `None` included. A node's compiled form, its closure, its
  kit or its native lowering, never runs for a constant, so a node whose
  compiled form disagreed with its `eval` would still fold to `eval`'s
  value on every engine (library_catalog.md requires the forms to agree).
  Each engine then seeds the values into its own representation:
  - The interpreter keeps them with the program
    (`PolydatProgram::constants`): every state of the program, created,
    forked, or after `invalidate_all`, starts with those nodes current and
    holding those values. It also replaces a single-output node whose value
    a literal node holds (a scalar, a string, a handle, an `Ext`, a dataset
    value) with that literal.
  - The closure tier and native (P3, whose kernel is the hybrid of native
    segments and closure steps) write each value into the step's slots as
    the step would have, a by-reference value into a scratch entry the
    state owns (`compile::fold`), and a `None` into the `None` mask, which
    the kernel keeps for its life. A constant step is current for good and
    is skipped in every provenance mode, as a current side channel is. No
    output's cone holds it (`Invalidation::without_constants`), so a read
    of an output it reaches neither tests it nor counts it among the steps
    that can fail: a read of a constant output runs no step and no failure
    guard, whatever the constant's type and its node.
  - Pure native writes the slots the same way. A constant step is a fusion
    unit of its own that no run list holds, so native code never runs it,
    and the code holds none of its instructions: a constant whose node
    calls a helper does not put the program's code under the catch.
    It keeps no `None`: a constant whose value is `None` is refused at
    build (`KernelError::Refused`, naming the node), when a step a run runs
    reads it or the host can read it as an output, as a `None` a kit
    answers is refused when native code meets it.
- A side channel runs when it is not current, and is observed when it runs.
  Nothing else runs one, so for the same changes and the same reads it runs
  the same number of times on all four engines and in every provenance mode
  of §4:
  - A compile-constant side channel, one with no input in its provenance
    and nothing volatile upstream, runs once, when its source is first
    built, with the other compile-constant steps. No kernel of any program
    of the source runs it again: not a `pull`, an `eval`, a write,
    `invalidate_all`, `create_kernel`, a `for` activation, or `fork`.
  - Any other side channel is not current in a new kernel, and stops being
    current when an input in its provenance changes or the host calls
    `invalidate_all`. It runs once, at the first read whose cone contains
    it while it is not current, and is current from then on. A kernel from
    `create_kernel` is a new kernel whatever the kernel that became the
    program had run; a fork has the currency of the kernel it copies.
  - A volatile side channel, one under a `volatile` binding or downstream
    of a nondeterministic node, runs once in every read whose cone contains
    it, as the second rule says of any volatile step.

  A source is folded once, whichever engines it is built for, so a
  compile-constant side channel runs once per source. A root is one source
  and one program. A `for` body, a scope module, and a tile's projection
  body are each one source with one program per engine (§3.6), and each
  keeps a fold record (`kernel::FoldRecord`). The first program built from
  the source, on whichever engine that is, evaluates its compile-constant
  nodes through `eval` and writes each one's values to the record, `None`
  included. Every later program of the same source is given the values
  from the record: each of its compile-constant steps, pure or side
  channel, is seeded with the recorded values and marked current, and is
  not run. A step is named in the
  record by its node's canonical hash (scope_model.md §8) and its ordinal
  among the compile-constant nodes with that hash, which is the same in
  every engine's graph of the source. A by-reference value is copied into
  storage the seeded program's own state owns (compiled_handles.md, S3):
  the output's own scratch entry, or one added for an output no entry
  backs. A
  body nested in a source that is lowered again when the source is built
  for another engine has the same record each time, by its position in the
  source. So a compile-constant side channel in a `for` body runs once,
  when the root is built and with it the interpreter's program of the body
  (§3.6), and not again when the body is built for a compiled engine; one
  in a scope module runs once, at `finalize`; one in a projection body
  runs once, when the program holding the tile is built. No activation,
  instance, or render runs it.

  A node with several outputs is recorded and seeded whole, whichever
  engine builds first, and so is a value of any type: a `None`, and a
  by-reference value of any kind. No build of the source runs a
  compile-constant step, so a compile-constant side channel fires exactly
  once per source on every engine, whatever its value. A pure-native build
  that refuses a `None` constant runs nothing either: the value is the
  record's.

  What counts as a change is defined in runtime_model.md (Terms), and is
  the same on every engine: putting a value is a change, of a coordinate
  or an extern, whatever the value, and an append to a stream, a close
  and an end of one are writes of every slot the stream and its folds
  own ([carried_folds.md](carried_folds.md) §2.2). `tests/side_channel_parity.rs` holds
  the counts on every engine and mode.
- `pull` runs the requested output's cone and nothing else; `eval` runs every
  step.
- An unset extern is `None` and propagates as the None rule (§3.3) says,
  except on pure native, which refuses a pull whose output depends on it
  (§3.3).

The provenance modes of §4 are optimizations over this rule: they change
what is recomputed, never a result. A mode without per-step currency may
run a current pure step again, which nothing observes; no mode runs a
current side channel again. No step is exempt, and nothing but a
write to an input invalidates anything, except that a read makes the
volatile steps not current and `invalidate_all` makes every step that is
not compile-constant not current; no evaluation round or thread boundary
invalidates anything (runtime_model.md, R4).

A compile-constant step that cannot be computed is a **build error on all
four engines**, reported as `KernelError::ConstantFold` with the node's own
failure message. It is not a `Refused`, because no engine is declining a
program the others accept. A step with no input in its provenance does at
every pull exactly what it does at build, so no later evaluation could make
it succeed, and deferring it would only move the same failure later. When
the failure occurs depends on the step's lifecycle, never on the engine:
`__str_to_u64("nope")` is a build error, while
`__str_to_u64(printf("nope{}", cycle))` builds and fails on the pull that
needs it. A constant node whose `eval` answers a value of another type
than its output declares fails the same way, with the same diagnosis on
every engine: the compiled engines' slots have no bits for that value,
as a member a segment evaluates over typed values has none (§3.3), and
the interpreter holds every engine's constants to the same check.

![The one evaluation rule: each step stays current until an input in its provenance changes; a pull runs one cone and eval every step; the interpreter and the compiled kernels realize the same rule](../diagrams/evaluation_rule.png)

The figure follows one write in which the host changed only `scale`: the
step reading `cycle` alone stays current and is skipped, the steps with
`scale` in their provenance run when pulled, the folded constant is read from
its slot, the nondeterministic step runs at every read, and the side channel
fires once when it is pulled or evaluated. The interpreter keeps a clean flag
per node and a dependents list per input; the compiled kernels keep a write
epoch per step and a provenance mask per slot. Both are bookkeeping for the
same rule, and the difference between them is not observable by a host.

### 3.2 Programs, states, and the kernels a kernel makes

A program holds the compiled logic and is shared: one `Arc` serves every
fiber that runs it. A state is the storage a program runs over, one per
kernel. It holds the kernel's input image (the coordinates and externs as
last written), its output image (every step's slots, the scratch its `Ref2`
steps publish into, and whatever a node declared as state of its own), and
its currency bookkeeping. Within one state the rules of §3.1 hold as if the
kernel were the only one in the process, and two states of one program on
two fibers never share a buffer. Every read a host makes copies out of the
state: a `Value` returned by `pull` or `get_value` belongs to the reader for
as long as it holds it, and no API returns a borrow into a state.

A kernel can create other kernels. Each such kernel is complete, runs over a
program of its own with a state of its own, and is driven by the same
`Kernel` calls. There are three kinds:

| Kind | What it is | The host's role |
| --- | --- | --- |
| Traversal activation | One kernel per tuple of a `for` | Opens it with `traverse` and drives it |
| Tile projection body | One kernel per body program and engine, owned by the rendering state in the render step's scratch, re-bound per tuple and reused across renders | None; the host never sees it |
| Materialized subscope | A child with a contract, built against the parent with new program matter, its shared bindings bound to the parent's cells | Composes it |

Each is bound from its parent, never from the host directly: from the
tuple's own elements, from the cascade of outer wires as it was when the
traversal opened, or from cells. Constructing any of them, and compiling
any program, writes nothing in any other state.

![Programs and states: one shared program, one state per kernel with its own input and output images; a traversal activation, a tile projection body, and a materialized subcontext are kernels created by a kernel, over their own programs, driven by the same calls, bound from the parent](../diagrams/nested_kernels.png)

### 3.3 The None rule

A `None` is a value the interpreter propagates (none_semantics.md, Rule 1).
The closure tier and P3 keep a `None` mask per slot and propagate it the
same way. Native code cannot represent a `None`, so both the interpreter's
cone planner and P3's segment batcher decide one question: whether a `None`
can arrive at a node's inputs. A node that tolerates a `None` input joins a
cone or a segment only when no `None` can arrive at it as the program is
built: every input is a wire from another member, or comes from a source that
always has a value, which is a coordinate or a literal constant. When it is
fed by an extern, which may be unset or cleared, or sits downstream of one
that has no value at build, it stays a closure step or an interpreter node
with its exact semantics. A closure reads slot bits and cannot be told which
slot is `None`, so a closure step for such a node evaluates the node over
typed values whenever one of its inputs is `None`, as the interpreter does,
and runs its closure otherwise (`compile::none_path`).

A node can also answer `None` for inputs that all have a value
(`PolydatNode::may_answer_none`: `vec_at_i32` past the end, `json_field`
of a field an object lacks; none_semantics.md, "Nodes that answer
None"). Slot bits cannot say `None`, so such a node says it through its
kit: the closure is a `SlotOp::MayAnswerNone`, which returns `false`,
having written nothing, for a `None` (a `#[polydat_node]` whose body
returns `Option<T>` gets one). The node then runs in native code like
any other:

- A closure step runs the closure and writes the `None` into the mask.
  A node whose ports are all one-slot carriers runs its u64 form
  (`PolydatNode::compiled_u64_maybe`) instead, which takes no scratch.
- Native code calls the closure through `jit_slot_call_maybe` and tests
  its answer. On a `None` a P3 segment's code returns the member's
  position (`NativeFn`), the step marks that member's outputs `None`
  and evaluates the members after it one by one over typed values
  (`SegmentPath::answered_none`), as it does for an extern's `None`
  below; an interpreter cone evaluates its members un-fused. Every cone
  member is pure, so the members before it running again is not seen.
- A cone or a segment that reads such a node across its boundary
  evaluates its members one by one for a `None`, rather than answering
  `None` on every output, since the `None` need not reach every member.

A node lowered to a dedicated native operation rather than a kit says
it in the operation (`JitOp::leaves_on_none`): a division or remainder
by zero (`u64_div`, `u64_mod`, `f64_div`, `f64_mod`), a `checked_*`
operation out of range, NaN to an integer (`trunc_u64` and the
`trunc_u64` family), a multiple of zero (`ceil_to_multiple`,
`multiples_at_least`), and a round-number selector of a value that is
not positive and finite, whose helper answers NaN for it. The code tests
for the `None` with one compare and branch, where the operation already
tested its divisor or its range, and leaves to a cold block that returns
the step's position plus one, calling nothing: a segment's step and an
interpreter cone go on as for a kit's `None`, and a cone whose code
calls no helper still runs bare and tests what it returns. The pure
native tier's dispatched code returns where it left too
(`NativeDispatchLeavingFn`, only for code with such an operation), and
the kernel fails naming the node, as it does for a kit's `None`; code
with no such operation is run as before, with nothing to test. A
division of two `u64`s by an integer literal is built as `div` or
`mod` by the constant, which cannot answer `None`, so it carries no
test at all.

The mask costs nothing while no slot holds `None`. Each closure-tier
and P3 kernel counts the steps whose last answer was `None`
(`compile::note_answer`); while the count is zero and no extern a step
may read is unset (a const's fallback input, the input named after a
const that holds the enclosing scope's value, is read only by
initialization, and its `None` puts no kernel under the mask), every
step runs on the none-free path, which reads and writes no
bit, and an answer of a value is the closure's `true` and native code's
one test of it. The first `None` answered sets the answering step's
bits, the steps after it in that run run under the mask, and so does
every run until the count is zero again. Then, with no extern unset,
the mask is cleared: a step downstream of the answer depends on the
input whose change made it a value, so it is not current and runs
again before it is read. A compile-constant step whose node's `eval`
answered `None` when the build folded it (§3.1), whatever its kit
could say, keeps it in the mask of every kernel the program creates,
counted for the kernel's life, and so do the steps downstream of it. A node that declares it may answer `None` and has no
kit that can say so is evaluated over typed values on every run
(`compile::none_path`), stays out of native code
(`NotNative::AnswersNone`), and keeps its kernel under the mask: a
`#[polydat_node]` with an `Option<T>` tuple member, `None` on that
output alone (`stability_profile`'s `settled_scale`), is one, since a
closure's `None` marks every output. Where such a node has a members
kit (`PolydatNode::compiled_slot_members`), that evaluation runs the
kit over the step's slots and its own scratch entries when every input
has a value, and the kit flags which outputs are `None`; a `Value` is
decoded only for an input that is `None`, for a node that takes one.
Pure native keeps no `None` mask: a node's `None` there is answered
where a reader takes it and fails by name where any other reads it
(below, "Pure native and a node's `None`"; §3.4), and a constant that
folds to `None` is refused at build (§3.1).

A host can clear an extern after the build, and a `None` then arrives on a
boundary input of a cone or a segment already formed. The run does not run
its native code for that evaluation, and what it does instead depends on its
members:

- A run whose members all propagate a `None` answers `None` on every output.
  Each member would answer `None` un-fused, so this is exact, and no member
  runs.
- A run with a member that takes a `None` itself evaluates its members one by
  one over typed values, in order: a member that does not take a `None` and
  has one among its inputs answers `None`, and every other member runs its
  own evaluation, the one the interpreter runs. An interpreter cone does this
  over the `Value`s it was called with (`JitConeNode::eval_members`); it
  declares that it takes a `None`, so the interpreter hands it the inputs. A
  P3 segment does it over the slots its native code would have written
  (`none_path::SegmentPath`), a carrier as its bits and a by-reference value
  into the scratch entry native code publishes that output from, with the
  `None` mask set per output. Each answer is written by its output port's
  declared type, as the build seeds a folded value; an answer of another
  type fails, attributed to the member, and writes nothing.

When the extern has a value again, the run runs its native code. So
`default_or`, `to_json` and a tile's render answer alike on the interpreter
with cones off, in a cone, on the closure tier and on native, whenever the
extern is cleared. For example, with `extern e: u64 = 3`,
`h := hash(e + cycle)`, `s := default_or(h, 9)` and `j := to_json(h)`, the
nodes are fused into one cone and one segment; after `e` is cleared, `h` is
`None`, `s` is 9 and `j` is `null` on all of them. A `default_or` fallback
is of the value's type: the assembler adapts one of another type, so
`default_or(rate, 1)` over an `f64` is `1.0` on every engine
(none_semantics.md, Rule 2).

An unset extern answers for exactly the outputs that depend on it, on all
four engines. A fusion unit runs whole, so every member of a unit depends
on the same set of externs a host can clear (§8), and a unit never holds a
node that does not depend on an extern beside one that does. For example,
with `t := hash(x)`, `a := hash(t)`, `b := u64_mul(t, mode)`, and
`c := u64_add(b, 1)`, clearing `mode` leaves `a` served on every engine,
while `b` and `c` are `None` on the interpreter, the closure tier, and
native and refused on pure native.

**Pure native and a node's `None`.** Pure native keeps no mask, so a
node's `None` is answered where its build can place it, and fails only
where it would be observed otherwise. The build traces each output port
of a node that may answer `None` (`PureNoneReach` in
`compile/assembly.rs`) through the steps that read it, a copy
(`identity`, a `__port_`, a record's or a module's member) handing it on
to what reads the copy:

- **A presence reader.** Where every step that reads the port is
  `has_value`, or `default_or` reading it as its value over one slot of
  an immediate, the step writes the port's presence, `1` or `0`, into a
  slot of its own after its value slots, and those readers read it:
  `has_value` is the presence, and `default_or` a select of the value
  or the fallback by it. A `None` there is the answer every other
  engine gives, with no failure. The kit runs wrapped
  (`jit::presence_slot_call`): a members kit (`compiled_slot_members`)
  flags each port, a kit that may answer `None` says it for every
  output, and a dedicated operation that leaves on its `None` (a
  division) runs its node's `u64` form that says it, as a kit, in that
  program alone.
- **A host's read of a named output.** Where the port reaches a copy of
  one word of an immediate that is an output the kernel lists, the copy
  reads the presence beside the word (`jit::checked_copy`) and is a
  fusion unit of its own: a pull of that output fails naming it,
  ``` `p.settled_scale` is None: stability_profile's `settled_scale` answered None, and the pure native tier cannot carry a `None` to a host: … ```,
  and a pull of anything else is served, as the other engines serve it
  and as a pull of an output that does not read an unset extern is
  served (below).
- **Unread.** A port no step reads and no host reads by name (a member
  of a profile bound inside a module and never read) is observed by
  nothing: its `None` fails nothing, and its slots hold zero, or for a
  pair the pair its scratch entry names.
- **Strict.** A port any other step reads, or another named output
  reads (a list member, an output the program's machinery reads by
  name), fails the run where it is `None`, naming the node
  (`` stability_profile answered None on the pure native tier, … `` for
  every output at once) or the node and the member (`` stability_profile's
  member `settled_scale` answered None on the pure native tier, … ``):
  the tier has no `None` to hand on to a step that would propagate it.

So `has_value(stability_profile(…).settled_scale)` answers `false` on
pure native for a window that settles nowhere, or that has too few
samples for a profile at all, as on the other three engines, and a
profile whose members are read but whose settled members are not
answers them all. A program none of whose nodes may answer `None` is
built as before and pays nothing per cycle; a program whose `None`
reaches only strict readers runs the same code as before. The wrapper
costs a step what it adds: measured on the release build, issue #3's
rule over a window that settles is 6,149 instructions per cycle on pure
native against 6,051 with the kit that failed on a `None` (the members
kit's flags, tested a word at a time, and its presence word), and
`default_or(vec_at_i32(xs, cycle % 6), 0)` is 569, where native, which
keeps a mask, is 1,100. The line
between the build and the run is the data: what the build can see is
`None` it refuses at build (a constant that folds to `None`, §3.1), and
a `None` that depends on what a cycle reads is answered where a reader
takes it and fails only where a strict reader or a host's read meets
it, at run time, since only the run knows whether it comes. A body run
as a fold's rounds keeps the tier's leaving at a step's `None`, from
which the fold goes on over typed values (`library::fold`), and has no
presence slots.

**Pure native and an unset extern.** Pure native has no closures to fall
back on, so where the other engines would propagate a `None` from an unset
extern, it refuses the pull instead, naming the extern and telling the host
to set it or to run the program on `native`. The refusal has the same reach
as the `None` it replaces: a pull is refused only when the pulled output
depends on an unset input, and every other pull is served. The other three
engines return `None` for exactly the outputs pure native refuses.

For example, after `reset_inputs` clears the extern `mode`, which has no
default, pulling `tries`, which never reads `mode`, returns its value on
all four engines. Pulling an output that reads `mode` returns `None` on the
interpreter, the closure tier, and native, and is refused on pure native
with a message naming `mode`.

The refusal is a failure of the read, as a node's failure is: `pull`, a
binding's `pull_at` and a read of a set return a `Value`, not a `Result`,
on every engine, and every engine fails a read by raising the attributed
message (§3.4), which a host catches as it catches any failed read. A
`Result` for this one refusal would put a branch, and a wider return, on
every read of every engine to carry a failure only pure native has; and a
host that wants no refusal sets the extern, or runs on `native`.

The check costs one comparison on an ordinary run. Pure native keeps a
count of the unset externs its native code reads (`Externs::unset_read`),
maintained by writes, cell refreshes, resets, and const-initialization
registration, and a run tests only that the count is zero. When it is
nonzero, the run consults the pulled output's list of inputs, computed at
build for every output, and refuses only if one of them is unset; `eval`,
which runs every step, is refused whenever the count is nonzero. The
extern's name is looked up only when refusing.

Slots that only initialization reads are exempt from the count, because
native code never reads them: a `const`'s slot and a `const`'s fallback
input. A `shared` register with a computed start is exempt only until
initialization seeds it; after that it counts like any other extern native
code reads, so clearing it later makes the pulls that depend on it refused.
A `const` whose value is still `None` after initialization is refused at
initialization (`KernelError::Refused`). A `const` whose expression reads
an unset extern fails earlier, when initialization pulls that expression,
and is reported as `KernelError::ConstInit`.

### 3.4 Failures

A node that fails at evaluation fails with the same message on all four
engines. One function, `kernel::engines::enrich_panic`, builds that message,
and the interpreter's `eval_node` and every compiled kernel call it. The
message holds the original panic payload, the node as the program wrote
it, the program's context, and the node's input values decoded as the
typed readers decode them:

```text
assert_in_range: value 6 outside [0, 5]
  ↳ in `assert_in_range(…)` at line 2, col 10 while evaluating c3.pd
  ↳ inputs: [[0]=u64 6]
```

The node is named as a build refusal names it (graph_compiler.md §2.3),
by the label the compiler gave it (`PolydatAssembler::label_call`), and
never by a name the compiler made up (`m__anon_0`, `__m_0_y`) nor by a
catalog node the compiler placed for a conversion:

- the binding, `'checked' (assert_in_range)`, where the call is a
  binding's value;
- the call at its position, `` `assert_in_range(…)` at line 2, col 10 ``,
  for a call nested in an expression or written in a module's body; in
  the body of a module of another file, a library's or the embedded
  library's, the position is a line of that file and the program's call
  is named too, `` `assert_in_range(…)` at chk.polydat line 3, col 14,
  in `chk` called at line 2, col 6 ``, and a call the program wrote as
  an argument, which the inlining substituted into the body, is at its
  position in the program;
- "a `to_f64` the compiler placed" for a node the compiler placed with no
  label, and `'r' (hash)` for a node a host added by name.

The label is kept per output name, which every engine and every rewrite
of the graph keeps, so a cone's member reads the same as the same node
on every other engine.

**When several nodes fail in one read, every engine reports the same one:**
the failing node first in the program's canonical order. That order is the
assembler's topological order, which takes the node the assembler added
first among the ready ones: declaration order wherever the wiring allows,
an expression's operands before the node that reads them. Every engine's
graph is laid out in it, and the order an engine runs its nodes in (the
interpreter's recursive pull, operands in port order; a compiled engine's
steps and fused units) does not decide the report:

- The interpreter does not stop at a failure. The failing node is recorded
  (with the member, for a native cone), holds `None`, and waits; every node
  reading it waits too; and the read goes on through the rest of its cone.
  When the read's evaluation ends (a pull, a read of a set, `eval`), it
  raises the recorded failure first in the canonical order, and the nodes
  that failed or waited are not current again. A read that fails nothing
  pays one test of a flag for this.
- A compiled engine stops where native code or a closure fails, and
  settles the read before it re-raises: the steps of the read that have
  not run and hold a node earlier than the failure run now, each under its
  own catch, unless one of their inputs comes from a step that failed or
  from one downstream of it, and a failure of an earlier node takes the
  report's place. The closure tier and native do this step by step, taking
  a step's first member as its place; pure native unit by unit, each run
  alone through the program's function. This runs only after a failure.
- A fused unit (a P3 segment, a pure-native unit, an interpreter cone) is
  the one limit. Its members run in the canonical order, but one that
  holds a node earlier than a failure outside it and a node downstream of
  that failure waits for its input, so its earlier node is not checked,
  where the interpreter with cones off checks it. Native code cannot run
  part of a unit.
- The nodes run after the first failure are current when they succeed, so
  a side channel among them has fired; which side channels a failing read
  fires is not one of the things the engines agree on.

`tests/failure_parity.rs` holds this on every engine and mode, for a pull,
a pull of every output, `eval`, and a read of a set.

The message holds no source location of polydat's own (a `panicked at <file>:<line>`
line). Native code that fails in an inline check, a division by zero or an
`is_positive`, raises no Rust panic and has no frame to name, so a location
could not read the same on every engine; and what a program's author acts
on is the binding or call, and its inputs, which the message holds. A
failure at build (§3.1) reads the same way.

- Each compiled kernel holds a `compile::Attribution` built from the
  resolved graph, so a failing step is reported under its node's label.
- Pure native code records the step it is in by storing the step's index in
  a tracker slot before each helper call.
- An interpreter cone re-raises the failure attributed to the member node,
  with the program's context and the program's names for the member's
  outputs, and the interpreter re-raises that report unchanged. A failure
  inside a fused node therefore reads exactly as the same failure reads on
  the native engine, and the cone does not appear as a frame of its own.
- A cone or a P3 segment that evaluates its members over typed values
  because a `None` arrived (§3.3) names the member that failed the same way.
  The cone reports the values the member was called with, and the segment
  names the member in its tracker slot before evaluating it, as its native
  code does before a helper call.
- Every native helper runs under `guarded`, so a helper's panic becomes the
  longjmp the kernel catches and never a process abort
  ([jit_boundary.md](jit_boundary.md)).

### 3.5 The host surface

The `Kernel` trait has the same meaning on all four engines:

- `set_input` writes one extern. It takes a value that satisfies the
  declared type, including a carrier's bit-stuffed forms, and that fits it,
  or `None`, which clears the extern. A value of another type is refused at
  the write with one message (`WriteError::TypeMismatch`) and is never
  converted. A carrier that does not fit a narrow declared type is refused
  the same way (`WriteError::OutOfRange`, with the slot, the type and the
  value) and is never wrapped or truncated: `U64(256)` written to
  `extern d: u8` returns "out of range writing to slot 'd', declared u8:
  value 256 exceeds u8::MAX (255)" on every engine, and the extern keeps
  what it held. The narrow types are `u8`, `u16`, `u32`, `i8`, `i16`, `i32`,
  and `f32` and `f16`, whose stored form is the bit pattern in a `u64`, so
  an `f64` written to one is a value of another type
  ([type_system.md](type_system.md) §4). The engines share the rule as one
  function, so no node that reads a narrow input checks its value, on any
  engine. A value the slot takes is held under the declared type's
  carrier, the shape a compiled engine reads back from the slot: `u64`
  storage written to a signed integer extern is held as the `i64` with the
  same bits, and a register word under the slot's lane view. So an extern
  holds one shape of value per type on every engine, and a reader that
  takes any type (a passthrough, `to_json`, a string's interpolation)
  reads what a typed reader reads: `set_input("big", Value::U64(u64::MAX))`
  on `extern big: i64` reads back as `I64(-1)` on all four. Every door
  that writes an input holds the value so, by the same function: this
  write, a cursor's, a binder's copy, a write-through commit, and an
  input's default at the build. An `Assigner`'s `set` and `set_at` are the
  same write, to the externs it bound. A const's slot is refused, on the trait and on a compiled
  kernel's own `set_input` alike. An input whose type
  may vary is converted by a node in the program, placed at assembly and
  only when the host asks ([input_variance.md](input_variance.md)); the
  converter refuses a carrier outside its readers' type as the write does.
- A coordinate is one of two kinds, fixed by its declaration
  ([input_variance.md](input_variance.md) §3): a `u64`, or a register word
  (`input packet: reg_i32x4`), which holds 128 bits as two `u64` limbs under
  the lane view of its declared type. A program that declares a coordinate
  with any other type is refused at the build. A coordinate of either kind
  is positioned by the host and is never an extern. Each is one entry of
  `input_names` and one of `coord_count`.
- `put_coordinates` writes the leading coordinates from their flat form: the
  coordinates in declaration order, a `u64` coordinate as one value and a
  register coordinate as two, its low limb then its high. `coord_slots` is
  the length of that form, equal to `coord_count` in a program with no
  register coordinate. A shorter list writes the leading values and leaves
  the rest as they were; a longer one panics before anything is written,
  on every engine, since a value past the coordinates has no register to
  go to. A compiled engine tests the length only when it is not the last
  put's, so the per-cycle put of a fixed-length list pays nothing for
  it, and the interpreter only on the path a list longer than its
  indexed coordinates already takes. On the interpreter a `u64` coordinate is stored as
  `Value::U64` and a register coordinate as one `Value::Reg128` under its
  declared lanes; on the compiled engines the flat form is the leading
  slots of the buffer, one per `u64` coordinate and two per register word
  (§6, `Imm2`). `input_value` reports the same value on all four: a
  `U64`, or the `Reg128` of the two limbs under the declared lanes.
  `put_coordinates` is positional, and is the one positional write the trait
  keeps: its positions are the coordinates of this kernel's own program,
  in declaration order, and nothing in it was resolved on another kernel,
  so it is the program's contract and not an index a host carries
  between kernels. A list ordered for another program writes wrong
  values, as a value written under a wrong name would, but reaches only
  this kernel's coordinates, whose types it cannot violate: a `u64`
  coordinate holds any `u64`, and a register word any two limbs.
- A coordinate is put alone through an `Assigner` bound to it: `put_at`
  takes a bound `u64` coordinate's position with a `u64`, and
  `put_register_at` a bound register coordinate's with a `Bits128`, both
  limbs at once. Either write of a coordinate, `put_coordinates` or a put, is a
  change of each coordinate it writes, whatever the value (§4.1), and a put
  writes one and leaves the others as they are, so the steps that read only
  the others are not recomputed. No put reaches one limb of a register word.
- An input is referred to by a reference of its kind, resolved once from its
  name: `coordinate(name)` gives a `CoordinateRef`, `register_coordinate(name)`
  a `RegisterCoordinateRef`, which carries the declared lane view, and
  `extern_ref(name)` an `ExternRef`, which carries the extern's type.
  The kinds are three types, so none is taken for another, and a name of
  the wrong kind is an error at the resolution that names the kind:
  `WriteError::RegisterCoordinate` for a register coordinate asked for
  as a `u64` one, `U64Coordinate` for the reverse, `ExternSlot` for an extern
  asked for as either, and `CoordinateSlot` for a coordinate of either kind
  asked for, or written, as an extern.
- **A reference is its kernel's, by type.** A reference describes an input
  or an output of the kernel that resolved it and writes or reads nothing
  by itself: no public method of a kernel takes one. Writing and reading
  through references is what a binding does. An `Assigner` is bound to one
  kernel and to a fixed set of its inputs, the `u64` coordinates, the
  register coordinates and the externs named; an `Accessor` to one kernel
  and a fixed set of its outputs. Each is built only by its `bind`, which
  resolves the references on the kernel it is given; it holds that kernel
  and the references together in private fields, and the references it
  reports (`coordinates()`, `outputs()`) are copies. So a reference resolved
  on a kernel of one program has no way to a write or a read on a kernel of
  another, which the compiler settles (`tests/ui/reference_seal`), and no
  program identity is compared at bind or at use. A binding holds its
  kernel borrowed (`&mut dyn Kernel`) or owned (`Box<dyn Kernel>`), through
  `HeldKernel`, which is sealed: a holder of its own could give back another
  kernel after the bind. A `SlotReader` holds its compiled kernel the same
  way, through the sealed `HeldSlotKernel` (`&mut K` or `Box<K>`, for a
  concrete compiled kernel or `dyn SlotKernel`). The three bindings have
  one shape: `bind`, `kernel()`, `into_kernel()`, `fork()`, `outputs()`,
  `len()` and `is_empty()` (the positions `pull_at` takes), and `Debug`;
  an `Accessor` is a closure of its reads by `into_pull`, as an
  `Assigner` is of its puts by `into_put`. A kernel of the same program gets the binding by
  `fork()`, which forks the kernel and carries the references and plans to
  the fork, since a fork is of the same program by construction; a kernel
  the program creates is bound by name, which resolves on it.
- **An index is its kernel's, by type.** A position among a kernel's
  inputs or outputs is a number any kernel would take, and one resolved on
  a kernel of one program names another input or output on a kernel of
  another, often one of the same type, where a write is not even refused.
  So no public method of a kernel takes one. The trait reads and writes an
  input by name (`set_input`, `input_value`, `input_default`,
  `input_is_cell_bound`) and reads an output by name (`pull`); a host that
  wants no lookup per cycle binds the names once, in an `Assigner`
  (`set_at`, `put_at`, `put_register_at`, `pull_at`) or an `Accessor`
  (`pull_at`, `pull_into`), whose positions are the host's own order of
  the names it bound and reach only the kernel the binding holds. A
  reference's `index()` describes its input or output, and nothing public
  takes it back. The reads and writes by position that the bindings, the
  binder, the traversals and `init` use are the kernel's sealed hooks,
  each taking the seal the plans take, so a host cannot call them
  (`tests/ui/index_seal`). A compiled kernel's buffer slots are kept the
  same way: the `SlotKernel` methods that resolve or take a slot are
  sealed, and a test or a benchmark reads raw words and scratch borrows
  through a `SlotReader` bound to the kernel (`word_at`, `register_at`,
  `eval_for`, `vec_f32_at` and the other lanes). A binding costs nothing
  per cycle over a bare index: it holds the indices the kernel resolved and
  calls the hook a bare index called. The interpreter's evaluation state,
  which writes a slot's register by a bare index without the typed write
  rule, is crate-private (`PolydatKernel::state`, `state_ref`,
  `PolydatProgram::create_state`): a host writes an interpreter kernel
  through the trait, as any other. The provenance-scan state, which
  invalidates by scanning every node's provenance mask where the
  interpreter follows its dependent lists, exists only in
  `polydat-core`'s test build, as what the dependent lists are measured
  against (`provscan_tests::invalidation_strategies`): it holds no
  program, so its read took one, which could be another kernel's, and a
  host has nothing to gain from it that a kernel does not give.

  The alternatives were weighed and left: a branded lifetime (a brand
  `'id` made in a closure scope, as `ghost-cell` does) keeps the bare
  references usable, but every reference and every kernel that takes one
  carries the brand, so neither can be held in a `'static` struct or sent
  to a thread that outlives the scope, which is how hosts hold kernels; a
  program type parameter cannot name a program compiled from text at run
  time; a reference that borrows its kernel (`CoordinateRef<'k>`) holds a
  shared borrow the put's `&mut` borrow conflicts with; and a reference
  carrying the program's identity (`program_id`) would compare it at every
  put through a bare reference, on the per-cycle path. A binding is the one form
  whose types alone keep a reference to its kernel, at no cost per cycle.
- Binding an `Assigner` has the engine work out a plan for its `u64` coordinates
  and one for its register coordinates: for each, the
  union of what they invalidate, in the engine's own unit (a node on the
  interpreter, a step on the closure tier and native, a fusion unit on pure
  native; on a raw pure-native kernel, the side channels alone), each listed
  once. Its `put` and its `put_registers` each write their registers and
  mark their own union in one pass, which is the same change as putting the
  coordinates one by one, and neither marks what only the other kind's
  coordinates invalidate. A plan is the engine's own: the kernel's hooks
  that make and apply one take a seal only polydat can make, so no host
  names a plan type or applies one kernel's plan to another, and no plan
  is checked against a kernel at use. A plan applied to another kernel
  would be a write into slots that kernel lays out otherwise; the seal
  makes it a compile error (`tests/ui/plan_seal`).
- An output is referred to by an `OutputRef`, resolved once from its name by
  `output(name)` and carrying the output's declared type. It is a type of its
  own, distinct from the two input references, and like them it reads
  nothing by itself. A name that is not an output is
  `ReadError::UnknownOutput`, which lists the kernel's outputs.
- **A name the kernel does not have** is answered by one rule on every
  engine. `pull` panics with the text of `ReadError::UnknownOutput`, which
  lists the outputs, where a compiled engine panicked with a map's "no
  entry found for key"; `try_pull` returns that error, resolving the name
  as `output` does. A reader that answers `Option` (`input_value`,
  `input_default`, `input_port_type`, `input_type_origin`,
  `input_is_cell_bound`, `output_type`, `output_modifier`, `output_cell`,
  `dataset_sources`) answers `None` for such a name and for nothing else:
  `output_modifier` of an output declared with no modifier is
  `Some(BindingModifier::NONE)`, and `input_is_cell_bound` of an input is
  `Some(false)` or `Some(true)`. A write, a resolution or an attach by
  name returns an error with the same two fields, the name asked for and
  the names the kernel has: `WriteError::UnknownWire { name, known }`,
  `ReadError::UnknownOutput { name, known }`,
  `SharedCellError::NotShared { name, known }`. A compiled kernel's slot
  surface (`SlotKernel::output_word`, `output_value`) panics with the
  `UnknownOutput` text too.
- **A cell is refused by one error per mistake**, whoever offers it: a
  cell of a type the slot does not take is `SharedCellError::CellType`,
  from `attach_shared_cell` (a host joining two `shared` bindings, which
  takes the binding's own type alone) and from `bind_input_cell` (a
  binder binding a child's input, which takes every type the input reads
  each value of), and `bind_under` returns it as `KernelError::Cell`; a
  broadcast cell offered to a `shared` binding is
  `SharedCellError::Broadcast`. A *write* to a slot bound to a broadcast
  cell, or a host's `SharedCell::publish` to one, is a write refused, and
  is `WriteError::ReadOnly`. A value a binder copies, rather than a cell
  it binds, is still refused as `WriteError::FromParent`.
- An `Accessor` is bound to one kernel and to a fixed set of its outputs, as
  an `Assigner` is to its inputs: it holds the kernel and resolves the
  references on it, so it reads no other. Its `pull_into` reads the whole set
  into a vector the host keeps, and that is **one read** (runtime_model.md,
  Terms), on all four engines: the coordinates put since the last read are
  applied once, the volatile steps are made not current once, and each step
  the outputs reach between them runs at most once, a side channel and a
  volatile step included. A cell another holder published to is taken as a
  pull takes it: a compiled engine refreshes its cells once, before any step
  of the read runs, and the interpreter reads a cell where it reaches a node
  that reads it. Reading the same outputs with one `pull` or `pull_at`
  each is one read per output, so a volatile step two of them share runs
  once for each. An output outside the set is not evaluated. A node that
  fails in the cone of any output of the set fails the read with the
  attributed message of §3.4 and leaves the kernel and the accessor usable;
  where nodes in two outputs' cones would both fail, the one reported is
  the first in the canonical order (§3.4), on every engine, as it is for
  `eval`. An unset extern answers for the
  outputs of the set that depend on it (§3.3): they read `None`, and on pure
  native the read of a set holding one is refused. Each value read is
  published through its output's broadcast cell, as a pull publishes it
  (§3.6). `pull_at(position)` reads one output of the set alone: a pull of
  it by the index the bind resolved, one read of that output.
- Binding a set has the engine work out a read plan for it, held by the
  object that holds the kernel and sealed as an assigner's plans are:

  | Engine | What the plan holds | What one read of the set does |
  | --- | --- | --- |
  | Interpreter | each output's node and port | re-arms the volatile nodes once, then for each output in turn evaluates its node by the recursive pull and copies its value out; a node two outputs share is clean when the second reaches it, so a combined order would save nothing and none is kept |
  | Closure tier, native | each output's slot and type; the union of the outputs' cones as one step order, each step once; whether a step of it can fail, with and without a `None` in the kernel | begins the round or the read once, walks the one order under one failure guard (or none, when no step of it can fail), and decodes each slot |
  | Pure native | each output's slot and type; the union of the outputs' fusion-unit cones as one unit list; the inputs those units read | begins the read once, checks the unset-extern count once, enters the program's function once with the list, and decodes each slot |

  The pull-side guard of §4.2 belongs to the slot surface's `eval_for` (a
  `SlotReader`'s); `pull`, `pull_at` and a read of a set do not consult it,
  so a plan holds no provenance mask.
- An `Assigner` carries a set of outputs beside its inputs when given one
  (`Assigner::bind(…)?.reading(&[names])?`), with the same `pull_into` and
  `pull_at`, so a host that puts and then reads every cycle does both
  through one object. An `Accessor` and an `Assigner` each hold the kernel
  exclusively, so the two are not alive at once over one kernel; the set and
  its plan are a value either can carry, and neither needs a check at use.
- A compiled kernel's slot surface (`SlotKernel`'s `eval_coords` and
  `get_value`, a `SlotReader`'s `eval` and `eval_for`) and the trait drive
  one kernel by one
  rule. A coordinate the slot surface writes is a put of that coordinate,
  made at once: the coordinates an `Assigner` put and no read has applied are
  applied first, since the write begins a read, and the record of the
  coordinates last put together takes the value written, so the trait
  neither applies the value it replaced again nor reports it
  (`input_value`). After `put_coordinates(&[1, 2])` and `eval_coords(&[7])`,
  coordinate 0 holds 7 and coordinate 1 holds 2, whatever is written or
  read next. The guard of `eval_for` (§4.2) counts every put since
  every step last ran, however it was made: a put through an `Assigner`, an
  extern written, or a slot surface put of a coordinate the slot reads
  makes the next guarded read evaluate. `get_value` reads what the slot
  holds and evaluates nothing.
- A failed pull or evaluation (a node's panic, caught and attributed as §3.4
  states) leaves the kernel usable. The step that failed, and every step its
  failure prevented from running, stay not current, so after the next write
  the kernel returns what a fresh kernel would return. A side channel that
  failed runs again at the next read whose cone contains it, with or
  without a write between, in every provenance mode. A host does not
  rebuild a kernel because one evaluation failed. `tests/fuzz_conversions.rs`
  checks this on all four engines, reading each program's kernel across the
  inputs its conversions refuse.
- `invalidate_all` marks every step not current and keeps the inputs, so
  every step reruns at the next pull. It does not re-evaluate a `const`,
  and it does not run a compile-constant step again, which was folded at
  build and has no input to have been written (§3.1).
- `reset_inputs` puts each extern's default, whatever the extern holds: no
  value is compared with the default, so it marks exactly what
  `set_input(default)` marks, and a side channel that reads an extern
  already at its default runs again at the next read. A const's slot is
  left as it is, on every engine, since a const is fixed until `init`
  runs again (runtime_model.md, Terms, "Initialization"); so is a slot
  bound to a cell, whose register belongs to the scope that declared it.
- `init` initializes the kernel: it evaluates every `const` once, in
  dependency order, from the inputs as they are now, and fixes each value
  until `init` runs again. Every kernel a build, `create_kernel` (or
  `try_create_kernel`, which returns a const's failure where
  `create_kernel` panics with it), a binder, or `activation_on` returns
  is initialized already; only
  `create_uninitialized` returns one that is not. A host calls `init` after
  setting an extern a const reads, when it wants the const recomputed. A
  const whose expression fails makes `init` return `KernelError::ConstInit`
  naming it. A write to a const's slot is refused with
  `WriteError::ConstSlot`.
- `output_names` lists the outputs the program names, in the order the
  program declares them: each binding, each member of a record, each input,
  extern and tile, and none the compiler made for a part of an expression
  (`r__anon_0`), a module's body (`__m_0_y`) or a node of its own
  (`__fold_arg_0`), which are still read by name. A binding the program wrote
  under a name that reads as the compiler's (`__r := …`) is listed.
- No kernel type has an inherent method named like one of the trait's,
  so a call reads the same on `PolydatKernel` as on `dyn Kernel`. The
  interpreter's construction hooks (attaching traversals, its AST, its
  cursor schemas, marking inherited outputs, its transit cells and
  broadcasts) are crate-private.
- `scope_coordinates` is a kernel's place in the comprehension nest. Only
  the interpreter keeps one; a compiled kernel answers empty whether or
  not a binder bound it under a parent.
- `into_program` turns a kernel into a program shared across threads.
  `create_kernel` on that program returns a kernel that starts from the
  program: every coordinate at zero, every extern at its declared default
  (and `None`, read as §3.3 says, where it declares none), every `shared`
  binding with a cell of its own, and every `const`
  evaluated from those defaults,
  regardless of what was written to the kernel that became the program. An extern is per-kernel state, like the coordinates:
  both are writes into declared slots of a running kernel, and neither is
  part of the compiled program. A host that wants a value fixed *for the
  program* fixes it before compiling, with `transform::assign_values` or an
  `extern` default; a host that wants every thread to share one value
  attaches a cell.
- `cursor_schemas` reports every cursor with the partitions and extent the
  compiler resolved, including an extent computed from constants.
  `set_cursor(name, partition)` narrows a cursor the program declares: its
  `Ext` slot and the projections the program declares are each written
  through the typed write of `set_input`, so a slot that refuses its value
  returns that write's error. A name that is not a declared cursor is
  `WriteError::UnknownWire` listing the cursors, with nothing written, on
  every engine; inputs named like a cursor's slots are not a cursor.
- `plan` reports what the engine decided for the program, as an
  `EnginePlan`: how many native segments, closure steps, and interpreted
  nodes it runs.
- `regions` reports where each node is, as an `EngineRegions`, so a node's
  placement is observed on the engine that runs it and not inferred from
  another engine's program. It lists every execution region in the order
  the engine runs them, each with its kind (a native segment, a closure
  step, an interpreted node) and the nodes in it; for a node outside a
  native segment, why (`NotNative`); and, by name, the region that produces
  each output. A node is named by the function it calls and by the names
  the program gave its outputs, and the nodes the compiler adds (a constant,
  an input's port, a type adapter) are listed with the rest. A free widening
  ([type_system.md](type_system.md) §6.1), such as a comparison's `bool`
  read by a `u64` port, is no node, so no region lists it: its reader reads
  the producer's slot, or on the interpreter its `Value` in the port's
  carrier, and `explain`'s `types` phase reports it. The counts by
  kind are `plan`'s. The interpreter's regions are its program's nodes, a
  cone being a native segment of the nodes it fused; the closures engine's
  are one closure step per node; the native engine's are its segments and
  closure steps; pure native code is one segment. The reasons are each
  engine's own: the interpreter leaves out a node that is evaluated once,
  is not pure, has no native form or a port a boundary cannot carry,
  handles `None` itself where one could reach it, or would be a segment
  alone; the native engine runs as a closure a node with no native form,
  one that handles `None` itself where one could reach it, and one that
  reads an extern with no value at build. A `const`'s slot and its
  fallback input, and a `shared` register with a computed start, are not
  externs with no value there: initialization writes them before any run
  reads them, so a node that reads one stays in native code, as it does in
  an interpreter cone and on pure native (`Externs::unset_slots`, the set
  `Externs::unset_read` counts). `polydat explain … engines` prints the
  run engine's regions, and the interpreter's beside them for comparison.
- The compile event log is the same on all four engines: assembly events,
  tile events, `ConstantFolded` for every folded node, `ExternWithoutDefault`
  for every extern without a default, the assertion counts strict mode
  inserts, and the build audit's warnings. The audit is one function
  (`PolydatProgram::audit`) run once per build by the front end every
  engine shares, on the resolved graph before any engine plans it: a
  config wire fed from a cycle-time source, a nondeterministic node no
  `volatile` or `const` output acknowledges ("non-deterministic node
  'counter' used without explicit acknowledgment"), and a binding nothing
  reads. Without `strict` each is a warning on the audit channel and in the
  log, on every engine; under `strict` the first fails the build, on every
  engine.

Kernels of one program run on as many threads as a host gives them, and
a kernel on any engine writes nothing another kernel or the program
reads. A compiled kernel's (the closure tier, native, pure native) slot
buffer, `None` mask, per-step records and scratch entries (the array of
`ScratchBuf`s its steps' kits rewrite), and the interpreter's output
values (an array per node), clean flags, inputs, gathered inputs, each
node's scratch entries and each native cone's slot buffer
(`ScratchBuf::Slots`), are in cache lines no other allocation shares
(`kernel::lines::Lines`, two 64-byte lines, aligned), and each engine's
core is aligned to them, so its per-cycle writes never pass a line
between cores. A cone's slot buffer was a small vector beside other
small allocations, and two interpreter fibers running a cone passed its
line between their cores on every cycle (`perf c2c`: 171 loads that hit
a line another core had modified, in a two-fiber run of 20 million
cycles; none since). The storage a scratch entry's own buffer holds, a
string's bytes or a list's elements, is a heap allocation of the
entry's, which the entry keeps from cycle to cycle. Kernels created on
one thread were small allocations side by side, and a kernel's per-step
record could share a line with another's, or with the program's step
table that every kernel reads: two fibers of `polydat run --fibers 2`
then ran at half speed or less, by where the allocator had put them, and
interpreter fibers at up to five times their cost alone (`perf c2c`:
one kernel's inputs stored to a line another kernel's evaluation read).

Where the threads run is the host's choice. Two on the hardware threads
of one core (SMT siblings) share its execution units, and each runs at
well under half its speed alone; `polydat run --pin` binds each fiber
to a CPU of a core of its own (performance.md, "A workload: two
permutations").

### 3.6 Cells and traversals

On all four engines, a `shared` binding is a cell under one protocol
([cross_fiber_invalidation.md](cross_fiber_invalidation.md)): a write
through any kernel holding the cell is the value every other holder reads
next, a kernel created from a shared program starts with cells of its own,
and `attach_shared_cell` binds one kernel's cell into another. A computed
output has a broadcast cell (`Kernel::output_cell`) on all four engines, and
once a descendant has asked for it every pull of the output, by name or by
index, publishes through it, so a child bound under a parent on any engine
reads the output as a live link (runtime_model.md §5). On every engine the
first ask, under a lock, gives the cell `None` when the output is not
current and the output's value otherwise; the compiled engines make the
cell then, and the interpreter seeded it at construction. Only the
parent's pulls write the cell: a child's slot bound to it refuses a write
(`WriteError::ReadOnly`). On all four engines a `for` traversal opens through `Kernel::traverse`, and each
activation is a kernel over the body's program for the engine the host
chose, with one program per engine per position
([for_traversal.md](for_traversal.md)). Opening reads a wire that is an
input holding no value as the `None` it is, without pulling the output that
exposes it, so `for n in names` over an unset `names` yields no tuple on
every engine, pure native included, by the None rule
(none_semantics.md).

### 3.7 Constants fixed at initialization

A node reads its constant parameters (polydat_grammar.md §8) as part of
what it is. A constant known when the program is built is in the node
as it is built: the build folds what it can, the closure tier closes
over it, and native code takes it as an immediate.

A state constant whose value arrives only when the kernel is
initialized (a `const` over an `extern`, a `for` body's tuple value or
cascaded value, a tile projection's element) leaves the program as it
is: one program image serves every value, on every engine.
- The program holds a stand-in for the node (`LateNode`) over a memo
  that builds the node for a tuple of values once and keeps it in an
  `Arc` under a number, so the node's derived state (a `#[poly_const]`
  setup's output: `shuffle`'s polynomial, `dist_zipf`'s table,
  `cycle_walk`'s round keys) is built once per distinct value per
  program.
- `Kernel::init` computes the value from what the kernel holds: a
  `const` the value reads is read from the const's own slot once that
  const is evaluated, so the node takes the value every other reader of
  the const sees (its one evaluation, a nondeterministic one included,
  or the enclosing scope's value where its expression gave `None`), and
  an extern with no default that a binder wrote before initialization
  is read directly. A const whose expression holds a late node is
  evaluated after the consts that node reads. Initialization then finds
  or builds the node, writes its number into an input slot of the
  kernel's own, and, on native, pure native and the interpreter with
  cones, each of the node's native constants (`jit_constants`) into a
  slot after it, then binds what reads them per kernel state (below). A
  value the node refuses fails `Kernel::init` with
  `KernelError::InitConstant`, and so does one that gives the node other
  output ports, or another number of native constants, than the
  program was built for. Initialization compiles nothing.
- Before any const is evaluated, the first initialization of a kernel
  sets every late node to its *provisional* node, the one the
  placeholders the program was typed with build (`LateMemo::provisional`,
  numbered `PROVISIONAL`). A const's evaluation can run a late node
  whose own constants are not set yet: a native cone on the
  interpreter, a native segment or pure native code runs every node it
  holds, and one can hold a const's nodes beside a late node that reads
  a const evaluated later. The const's answer does not depend on that
  node (a const whose expression holds a late node is evaluated after
  the consts the node reads), and setting the node writes its slots,
  which marks everything downstream, so no answer computed from the
  provisional node outlives initialization. A kernel run before it was
  ever initialized still fails, naming the node.
- A list parameter is a state parameter too. Its elements are the
  node's trailing constants, so the recipe records where the list the
  program was typed with starts and how many constants it has, and
  each kernel's list takes their place, whatever its length; the
  node's output ports are then checked against the program's.
- On the closure tier a kernel's initialization relinks it to the node
  built for its values, so a late node runs in what its literal runs in.
  - Each kernel reads its steps through a list of its own
    (`KernelCore::steps`), the program's for a program with no late
    node, as it always was: the step loop is the one every program runs
    and costs a program with no late node nothing. A program that holds
    one keeps, beside its steps, the stand-in steps a kernel may relink
    and the list for each tuple of node numbers a kernel has bound
    (`LateLinks`, shared by every kernel of the program, each list made
    once). In that list each stand-in step runs the bound node's own op,
    as the program of its literal builds it (`assembly::node_step_op`),
    over the node's own wires and the step's scratch after the stand-in's
    binding entry, and reads neither the number nor a constant's slot;
    every other step is the program's, its closure shared (each `StepOp`
    closure is held in an `Arc` and called through a pointer beside it,
    in the instructions a `Box` is called in).
  - Initialized again, the kernel is relinked again. A fork shares the
    list and holds scratch of its own, whose pairs it republishes (axiom
    S3), as for a program with no late node. A kernel created from the
    program (`KernelProgram::create_uninitialized`, which resets it to
    the program) runs the program's own steps until its own
    initialization relinks it, and `reset_inputs`, which leaves a
    const's slot as it is, leaves the list too. A raw kernel's rounds
    are made again from the list it runs.
  - A stand-in step is not relinked, and runs the stand-in's closure
    (below), where it evaluates its node over typed values
    (`compile::none_path`: a node that takes a `None` input itself, or
    one that may answer `None` on some outputs alone, below), where the
    node's closure keeps another scratch layout than the step, or can
    say `None` where the stand-in's cannot, and wherever native code
    calls the stand-in's closure.
- Each kernel state of the interpreter holds the node it runs in the
  stand-in's binding entry (`ScratchElem::Late`,
  `ScratchBuf::Late(LateBinding)`), which the stand-in reaches through
  one pointer. Initialization binds the node into the entry, with
  scratch of its own, and an evaluation gathers only the node's own
  wires: the number's slot and the constants' slots are never read as
  values. A fork runs the node its kernel bound.
- A stand-in that is not relinked finds the node's own closure by the
  number in its slot in a table the program keeps (`ByNumber`: numbers
  below 16 with one comparison and one load, written once each and read
  without a lock), and calls it; nothing of the state's is read for a
  node whose closure keeps the step's scratch. The stand-in's closure is
  a `u64` op where the template has one, so a closure-tier step runs it
  as it runs any `u64` op. The first run of a number anywhere in the
  program makes its entry. A node whose closure is a kit keeps in that
  table the kit's own closure, which the stand-in's calls over the
  step's scratch after the binding entry with nothing between them; a
  kit that always writes a value over one or two slots of its own is
  the call the stand-in's ends in, over a slice whose length is known
  when it is compiled.
  - A node whose closure keeps another scratch layout than the node the
    program was typed with (a host node whose scratch depends on its
    constant) keeps entries of the state's own in the binding entry,
    and each run takes the step's output entries into their places for
    the call and gives them back. The storage every output pair names
    is then the step's, which the engine owns, so a fork publishes its
    pairs into its own copies (axiom S3) before any step runs again.
- Before relinking, the closure tier ran every late node through the
  stand-in's closure, about 31 instructions per cycle more than the
  literal: the second closure call, the lookup and the number's slot.
  Five other forms were built and measured; each but the last kept a
  choice by the number in the per-cycle path.
  - A step kind of its own, bound into each kernel at initialization,
    held the kernel's bindings in the step loop, which cost every
    closure-tier read of several steps about nine instructions a step.
    A step op of its own that runs the bound op inline, the binding
    still in the scratch entry, ran a late node in 12 fewer
    instructions, but its arm in the shared step loop cost reads with
    no late constant 1 or 2 instructions
    (`dist_zipf(unit_interval(hash(cycle)), 1000, 1.1)`,
    `clamp_f64(to_f64(cycle), 0.0, 1000.0)`). Giving the stand-in the
    node's own wire count as a constant of its type, so the slice it
    hands the node's closure has a length known when it is compiled,
    saves 2 of its instructions.
  - Two were step loops used only by programs that hold a late node,
    each state binding the node's own closure for the number its slot
    holds and the loop calling it in place of the stand-in's, after
    comparing the number with the bound one. Taken behind the none-free
    loop's one test (the flag that sends a step answering over typed
    values under the mask), that loop is a function of its own, whose
    entry and setup cost more than the call it saves: a late
    `hash_range` read 453 to 479 instructions per cycle, as the loop's
    dispatch was placed, against 397 with the stand-in (the literal
    366), and reads with no late constant moved by up to 6, or by -72
    to +14 with the dispatch inlined where the test is. Chosen when the
    kernel is built, as a kernel type of its own (each closure-tier
    kernel generic over whether its program holds a late node), the
    loop is inlined where the plain one is, but the per-step test of a
    late program's every step, the number's compare and the bound
    closure cost a late step 44 instructions in the loop against the
    stand-in's 31 (408 against 397; `dist_zipf` 735 against 713,
    `reg_shuffle_bytes` 1,360 against 1,275), and the type split moved
    reads with no late constant by -2 to +12 (`mixed_radix(cycle, 7,
    0)` 787 against 775) even where no kernel of the late type was
    built. Neither reached what the literal costs.
  - The last relinked the interpreter as the closure tier is relinked:
    each state read its nodes through a table of its own, the program's
    nodes as pointers, whose stand-in entry initialization pointed at
    the node built for the state's values (and, for a native cone that
    holds a late node, at the cone with the words of its late boundary
    inputs bound in, its plain evaluation where its code runs bare). A
    late interpreted node then ran in what its literal runs in (shuffle
    445 against 471 before, the literal 445), and a cone holding one in
    10 to 31 more than its literal, against 30 to 42. But the table is
    read where the program's nodes were, for every program: the perf
    guard's interpreter rungs, which hold no late node, rose by 4 to 10
    instructions per cycle (ladder 1,876 to 1,882 against 1,872,
    conversions 1,723 to 1,727 against 1,717) in each of the layouts
    built (the table in an `Arc` or a `Box`, read once or at each use),
    and the single-node programs above by none. So it is not taken,
    and the interpreter keeps the binding entry.
- A node that may answer `None` on some outputs alone
  (`stability_profile`'s `settled_scale`), whose kit cannot say so,
  keeps that kit: the stand-in's kit says `None` only where the
  template's does, so the node runs where its literal runs (a closure
  step, `NotNative::AnswersNone`, §3.3), never in native code whose kit
  fails on that `None`. The step's typed evaluation then runs the
  stand-in's members kit (`compiled_slot_members`), which finds the
  node's own members kit by the number as its kit does and runs it over
  the step's scratch, or over scratch of the state's own for a node
  whose members kit keeps another layout (shared with its kit, whose
  layout a node declares the same). Such a step keeps the stand-in
  (above).
- Native code runs the node's own lowering with each constant read
  from its slot (`JitOp::Late`, the step's last input slots, whatever
  the node's own wires span): one load where it would bake an
  immediate. `reg_shuffle_bytes`'s mask, packed into two words, is
  read into the index vector of one `swizzle`, where a mask known at
  build is an immediate `shuffle`. `mixed_radix`'s radixes are one
  slot each (the program's output ports fix how many): every radix
  but the last is one the node accepted at initialization, so not 0,
  and the last, which may be 0 (the remainder itself), takes a
  `select` over a division by 1 in its place, with no branch. A
  lowering that computes from a constant when
  it is built (a span, a reciprocal, `buckets - 1`) computes it from the
  loaded value instead, and one that declines a value (an inverted
  clamp) relies on the node refusing it at initialization. A node whose
  lowering takes no slot form runs its closure from native code, as any
  node with a kit does.
- A node's native constants are what its lowering reads, so where the
  node derives state from its constants, they are that state:
  `cycle_walk`'s are its range, the width of a Feistel half and the
  round keys, which the memo's node derived once for its value, so
  initialization writes them and a call derives nothing, for a late
  value as for a literal one (`permutation_compare`'s `feistel_stats`,
  whose fold body reads the range from the scope).
- On the interpreter a late node whose lowering takes the slot form
  joins a native cone as its literal does, carrying its native
  constants on wires as on native. The cone (`LateConeNode`) reads the
  number's slot and each constant's on its last boundary inputs, which
  the interpreter does not gather: initialization binds their words
  into the cone's own entry. The cone keeps its slot buffer between
  evaluations (every slot its code reads is a boundary input, written
  at each evaluation, or one the code wrote first), so it stores the
  words into their slots at the first evaluation after initialization
  bound them, and on a buffer new to the state. A node whose lowering
  takes no slot form joins a cone through its closure, which reads the
  number from the cone's slot.
- Per cycle (`polydat perf`, `instructions:u`, release build), against
  the literal, over `const k := e` and `extern e`, on the interpreter,
  the closure tier, native and pure native: `shuffle(cycle, size: k)`
  470, 371, 460 and 426 (the literal 444, 371, 459, 426), `cycle_walk`
  541, 447, 548, 511 (515, 447, 545, 510), `hash_range` 455, 355, 343,
  296 (429, 355, 345, 296), `div(cycle, k)` 444, 345, 330, 281 (418,
  345, 332, 285). The closure tier runs each in what the literal does
  (29 to 31 more before relinking); on the interpreter the 26 are the
  stand-in's own evaluation, which hands the evaluation to the node its
  initialization bound: the second dispatch, and its look into the
  binding entry. `dist_zipf(unit_interval(hash(cycle)), k, 1.1)` 873,
  625, 493, 462 (843, 625, 491, 463), and `clamp_f64(to_f64(cycle),
  0.0, k)` 662, 452, 345, 296 (631, 452, 346, 297), each in a native
  cone on the interpreter. A late `reg_shuffle_bytes` mask costs 4 more
  on native, none on pure native and the closure tier (1,139), and 26
  on the interpreter, and a late three-radix `mixed_radix` list 12 more
  on native, 11 on pure native, none on the closure tier (826) and 42
  on the interpreter. A list extern costs pure native nothing per cycle
  that no step reads it in: its port forwards the extern's pair
  (compiled_handles.md §3), so the code holds no helper call for it and
  runs bare. Through the baseline of 0.15.0 the port copied the list
  through a helper, so the whole program ran under the catch, and a
  program that only declared the extern and a const over it cost 131
  more than the literal (447 against 316 on the three-radix
  `mixed_radix`, now 314). `stability_profile` with a late `margin`,
  over a 32-sample window at four scales, costs 26, 83, 77 and 48 more
  (19,032, 15,156, 15,133, 14,506 against 19,006, 15,073, 15,056,
  14,458): its closure step keeps the stand-in. A read with no late
  constant runs in what it ran or fewer: `hash(cycle)` 424, 350, 342,
  293 against 425, 352, 344, 294 before relinking.
- The slots a late node's initialization writes are inputs only
  initialization writes, as a const's slot is: they cost a read
  nothing, and `Provenance::Auto` does not count them (§5).

A build-only constant (`#[poly_build]`) takes only a value known when
the program is built, and refuses a later one when the program is
built.

## 4. Provenance modes

A compiled engine is built in one provenance mode, named by
`Provenance` and fixed for the kernel's lifetime.

| Mode | Push-side invalidation | Pull-side guard |
| --- | --- | --- |
| `Raw` | No | No |
| `Push` | Yes | No |
| `Pull` | No | Yes |
| `PushPull` | Yes | Yes |

`Push` exists as a measurement and equivalence surface on the closure tier.
Native code has no push-only kernel, since push bookkeeping without the cone
guard has no native form, so `Native(Push)` is **refused** with a reason
naming the realizable neighbours rather than built as push-pull. Pure native
has only `Raw` and `PushPull` kernels and refuses `Push` and `Pull` the same
way (§1). These refusals follow the general rule: a kernel reports the
configuration it runs, so a configuration the factory cannot realize is an
error and never a silent substitution. A caller that does not care which mode
it gets asks for `Auto`, which asks the factory to choose and reports the
choice; automatic selection returns only `Raw`, `Pull`, or `PushPull`.

`Provenance` and `Engine` are `#[non_exhaustive]`, as `EnginePlan` is: a
mode or an engine may be added, so a host's `match` over either takes a
`_` arm, and a host reads an `EnginePlan` from `Kernel::plan` rather
than building one.

### 4.1 Push-side invalidation

Compiled push kernels store a dependent-step list for each graph input and a
clean flag for each compiled step. `put_coordinates` marks the dependent steps of
every coordinate it writes dirty, with no comparison against the value
replaced, and the kernel applies the coordinates once per `put_coordinates`: a
write of something else, or an `eval` with nothing written, puts none of
them. A write of the slot surface (`eval_coords`, a `SlotReader`'s `eval_for`) is a put of
each coordinate it writes, marked the same way (§3.5). A reset
(`reset_inputs`) is a put of each extern's default, also compared with
nothing. Evaluation skips clean steps inside an otherwise-entered cone. The
lists are kept per buffer slot, and a register coordinate's two slots carry
one list, its readers': a write of either limb through `put_coordinates`, or of
both through an `Assigner`'s `put_register_at`, marks the same steps.

The interpreter uses the same dependency relation and the same rule: the act
of writing an input is the invalidation signal, and the value is not required
to differ before its dependents are dirtied. This preserves side-channel and
explicit-write semantics, and spares the comparison.

### 4.2 Pull-side guard

Every compiled kernel with a pull-side guard (the `Pull` and `PushPull` modes,
on the closure tier, P3, and pure native alike) stores an exact `ProvMask` for every output slot and a multi-word
changed-input mask, both from one computation (`compile::slot_provenance`).
The guard belongs to the slot surface's `eval_for` (§3.5). The mask
holds the coordinates the slot surface put since every step last ran, and
a flag beside it holds that something the mask does not name changed since:
an extern or a cell's value, a coordinate an `Assigner` put, a volatile
unit (pure native), or nothing evaluated yet. Before entering evaluation for
a slot, the kernel tests the flag and whether the slot provenance intersects
the mask; with the flag down, a disjoint mask returns the cached slot
without executing the compiled body. An evaluation of every step clears
both: `eval` and `eval_coords`, and on the closure tier and native the guarded
read itself, which runs every step. Pure native's guarded read runs the
slot's cone alone and clears neither, so a coordinate it put stays counted
until the outputs it reaches have been read. The mask grows a word per
sixty-four input slots, so a program's input count is not bounded by the
guard.

The trait's reads (`pull`, a binding's `pull_at`, a read of a set) do not consult the
guard, so the puts of an `Assigner` keep no mask: such a put raises the
flag, one store, and its per-cycle path maintains no changed-input mask.

### 4.3 Composition

For `PushPull`, the pull guard decides whether to enter the requested output's
cone. If entered, the push clean flags suppress unaffected steps within that
cone. The two checks preserve the same result as `Raw`; they change only the
amount of work performed.

## 5. The selector

`analyze_graph` records total node count, input count, output count, and exact
per-output upstream-cone sizes. The node count is the nodes a read of the
program's own outputs runs, the union of their cones: an input answered as an
output of its name and a const's initialization output (`ConstInit::source`)
are not the program's own outputs. The input count is the inputs those nodes
read that can change while the kernel lives: a const's slot, which only
initialization writes, does not count, nor does an extern nothing but its own
output and initialization reads, so declaring such an extern, or a const over
one, leaves the choice the program without it gets. `select_prov_mode` applies
this fixed rule:

```text
if total_nodes < 15 and num_inputs <= 1:
    Raw
else if num_inputs >= 2:
    PushPull
else:
    Pull
```

`Provenance::Auto` on the closure tier or native applies this rule to the
resolved graph, through one function both engine arms share; a named
provenance is taken as given. On pure native, `Auto` applies the same rule
and builds `PushPull` where the rule returns `Pull`, because pure native has
no pull-only kernel and the push-pull guard includes the pull guard. `engine()` reports the mode the kernel was built in, so
`compile(Native(Auto))` on a small single-input graph reports
`Native(Raw)`. Cone ratios remain diagnostic metadata; the selector does not
use a `stable_ratio` threshold. The interpreter uses `JitMode` and cone
qualification instead.

## 6. Slot representation

Compiled buffers are arrays of `u64` slots, not arrays of logical values. A
static `SlotColor` maps each port type to one of three layouts:

- `Imm1` — one immediate slot for ordinary scalar bit patterns;
- `Imm2` — two immediate slots for 128-bit integers and register words; and
- `Ref2` — a `(ptr, len)` pair referencing storage with a proven owner: a
  typed vector, a string, or a byte string as a slice of its elements, and a
  `Json`, `Ext`, `Handle`, dataset (`Forms`, `Fragment`, `AdmittedRows`) or
  `Dyn` value as a one-element slice holding the `Value`, per
  [Compiled By-Reference Slots](compiled_handles.md).

Narrow integers and `f16`/`f32` use defined bit-stuffing rules inside `Imm1`.
Signedness and exact width remain properties of `PortType`; sharing one
physical slot width does not permit untyped wiring.

Ref-bearing nodes are subject to the ownership, lifetime, and no-forwarding
rules in [jit_boundary.md](jit_boundary.md) and
[type_system_alignment.md](type_system_alignment.md). Every `Ref2` pair names
storage with one of three owners:

- **A step's scratch entry.** The step that produces a `Ref2` value owns the
  scratch entry its pair names, held in the kernel's state. It writes the
  entry and republishes the pair each time it runs, and the pair is valid
  until the step runs again, which under §3.1 happens only when an input in
  its provenance changes. A copy step copies into an entry of its own.
- **Interned bytes.** A string constant folded at build publishes a pair into
  bytes interned for the life of the process.
- **An extern's stored value.** An extern's pair names the value the state
  stores for it, rewritten at every `set_input`.

Raw readers refuse a `Ref2` slot, and the typed readers copy out, so a
by-reference value a host reads from a compiled kernel belongs to the host,
as it does when read from the interpreter. Debug builds validate every
scratch-backed pair after every run.

![By-reference outputs: a compiled kernel's slot buffer holds reference pairs for string, bytes, JSON, extension, and handle values; each pair names the producing step's own scratch entry, an interned constant, or an extern's stored value, and is kept until an input in the step's provenance changes; every read copies out](../diagrams/handles.png)

## 7. Engine equivalence

For any program and for the same ordered input and pull sequence:

1. output `Value` semantics are identical on all four engines;
2. `None` propagation is identical, except for the unset extern on pure
   native (§8);
3. typed assertion failures identify the same violated contract, with the
   same message;
4. side-channel and nondeterministic nodes are not moved into an engine form
   whose caching rules would suppress required observations; and
5. provenance modes may reuse cached slots only when their exact dependency
   masks prove the requested result unaffected.

These properties are verified by the following tests:

- **The parity suite.** Every registered public node, one program per node,
  is compiled and run on all four engines, and every output is compared with
  the interpreter's. The suite generates the node-by-engine matrix in the
  [node reference](../reference/nodes.md), so the documented feature set and
  the tested one are the same file.
- **The corner suite**, run on request, drives every node's program through
  the edge values of a `u64` coordinate and the special values of an `f64`
  extern, and compares every output bit for bit with the interpreter's, and
  every failure by message.
- **The per-commit edge test**
  (`every_node_reads_the_same_on_every_engine_at_the_edges`) drives every
  node's program through the edge values on all four engines.
- **The conversion fuzzer** (`fuzz_conversions`) runs every entry of the
  assembler's conversion table, and seeded chains through it, the same way.
  It reads the table from `boundary_adapter` and keeps no list of its own.
- **The differential suites for by-reference nodes** run random programs over
  the string, JSON, and tile nodes, read through the typed readers.
- The slot-state axiom tests, the cone tests, and the failure parity suite.
- The traversal and shared-cell suites, run on all four engines.
- **The engine ladder**, a benchmark whose results the performance guide
  records.

### 7.1 One copy of each rule

A native lowering is the node's rule in another form, never a second
statement of it. The node declares its rule once, in its body, its
declared constraints, and its port types, and a lowering either derives
from that declaration or is exactly equal to it on every input. Where
neither can be shown, the node has no lowering and runs its body
through a slot call (a call from native code into the node's kit).

Rationale: a slot call costs one call, while a second copy of the rule can
drift from the first in ways no test of the node itself detects, such as a
lowering that skips a range check the node performs, divides by a zero the
node guards against, or returns a different identity for an empty input.
Every disagreement found between engines has had this shape.

Conversions are lowered from the conversion table and their types, not
from a list of node names. A node is the conversion from `X` to `Y` when it
is the node the assembler's own conversion table names for that pair,
and its native form is derived from how `X` and `Y` are stored in their
slots:

- A total conversion is inline: a widening keeps the stored word, an
  integer becomes a float with the rounding `as` uses, `f32` and `f64`
  promote and demote, and any value becomes a `bool` by being non-zero and
  not NaN.
- A checked conversion is inline only inside a domain where the
  instruction provably equals the node: a narrowing whose value fits the
  target, and a float to an integer in `[lo, hi)` of the target. Outside
  that domain the step calls the node's own kit, so the node alone
  decides what happens there, including the edge behaviour of its own rule.
- `f16` and the 128-bit types are always slot calls.

A widening whose carrier word is the same in both types (`bool` to any
integer, `u8` to `u64`, `u32` to `i64`) is no conversion at all where the
assembler wires it: the reader reads the producer's slot
([type_system.md](type_system.md) §6.1). A node of the conversion appears
only where a program names one, as `x as u64` does, and then runs as a
slot copy on the closure tier and a load and store in native code.

A lowering must also never execute an instruction that traps in hardware.
A node's failure is a panic, which the engine catches and attributes
(§3.4), while a trap ends the host process. A float-to-integer conversion
therefore never uses Cranelift's trapping conversion: `__f64_to_i32` of a
value out of range must report the value out of range, as the node does.
Within the inline domain the saturating instruction is exact, and any value
outside it is refused by the node.

## 8. What every engine accepts, and what stays where

The closure tier, native, and pure native each accept every program the
interpreter accepts, with the two refusals named below, and compute what the
interpreter computes, with one runtime exception: the unset extern on pure
native, named last in this list. The other distinctions are placements
inside an engine, not refusals:

- A node without a named native lowering runs its kit from native code,
  called in place over the state's own scratch
  ([Compiled By-Reference Slots](compiled_handles.md) §6). A
  nondeterministic node or a side channel does too. A side channel is a
  segment of its own on the P3 kernel and a unit of its own on pure
  native, so its currency is its own. A nondeterministic node joins a
  segment, or a unit, of volatile steps, itself and the nodes downstream
  of it, on both: every member of such a segment is never current and
  runs at every read whose cone reaches it, so fusing them changes no
  value and no count, and the node is evaluated once per read either way
  (R1.v). A node with no kit runs only on the
  interpreter; the closure tier, P3, and pure native refuse a program
  containing one, naming the node (`KernelError::Refused`). Every node
  registered in this library has a kit, without exception, so no library
  program is refused for this reason. Some library nodes have a kit and no
  native lowering; the dataset nodes (`dataset_open`, `dataset_prebuffer`,
  and the facet accessors) are among them, and a program using them runs on
  all four engines.
- A by-reference value crosses a cone boundary borrowed into its pair
  for the call and copied out after it, and a copy of one inside native
  code copies into the copying step's own scratch; a pair is never
  forwarded.
- A variadic or polymorphic node's kit is built for the types of its
  wires, so it reads each wire as the graph typed it; the classifier
  never re-types a wire to admit a named lowering.
- A P3 segment is a fusion unit (`compile/fusion_units.rs`), formed by the
  rule the interpreter's cone planner (`compile/cone.rs`) and pure native's
  units also use: a connected, convex group of native-eligible nodes of one
  lifecycle, one volatility, and one set of extern dependencies, joined
  where one reads another's output. (Convex means no path leaves the group and comes
  back into it.) The rule has these consequences:
  - Two chains that share nothing are two segments however their statements
    interleave, so a pull runs only its own. Compile-constant nodes are the
    exception: they are folded once at build and never run by cone, so the
    native ones with the same extern dependencies are one segment whether
    or not a wire connects them, which saves a function per group.
  - A group that is not convex, because a path leaves it through a closure
    step and comes back, is split where that path returns and nowhere else:
    each member is staged by how many times a path to it has left the group
    and come back, and the members of one stage form the pieces.
  - A compile-constant node never joins a segment that is not
    compile-constant, or a constant step downstream of it would run at build
    before its producer.
  - A volatile node never joins non-volatile ones, since the segment would
    run at every read and rerun them with it. Units are split at the
    fulcrum, the most upstream volatile node on a path, so every step
    upstream of it stays cached (runtime_model.md, R1.v). The same split
    holds for pure native's units (planned in `compile/jit/codegen.rs` from
    the volatile steps) and for the interpreter's native cones (`compile/cone.rs` passes the
    volatile class to `fusion_units::components`).
  - Nodes join only when they depend, directly or through their producers,
    on the same set of externs a host can clear (`refine_by_externs` in
    `compile/fusion_units.rs`). A `const`'s slot and its fallback input are
    not in that set, and a `shared` register with a computed start is. A
    pull runs the units that feed its output, and every extern such a unit
    depends on is one the output depends on too, so an unset extern
    answers for exactly its dependents (§3.3). A program with
    no such externs forms the same units as without the rule.
  - A side channel never shares a fusion unit with another node, so it fires
    under its own currency on all four engines (§3.1 states when): on native
    it is a step of
    its own (`fusible` in `compile/hybrid.rs` keeps it from joining another
    node), a one-node native segment when it has a native form and a closure
    step otherwise, and on pure native a unit of its own (`side_channels` in
    `compile/assembly.rs`).
  - A leaf that reads only kernel inputs and compile-constant nodes, and
    that nothing reads, such as the copy exposing an input as an output or
    `b := !f` (`f64_eq(f, 0.0)`), joins the first segment that reads one of
    the same inputs rather than being a native call of its own. It cannot
    sit on a path that leaves that segment, so the segment stays convex; a
    constant it reads is folded and never runs per cycle, so it splits
    nothing. It joins only where it and every member of the segment answer
    a value for every input (`JitOp::cannot_fail`: a copy, wrapping and
    float arithmetic, a comparison, a hash, the total conversions to text,
    and the like): a segment runs whole, so a pull of the leaf runs the
    other members and a pull of one of them runs the leaf, though neither
    feeds the other, and a failure or a `None` there would fail, or be
    refused on pure native, a pull that never reads it. A kit call, which
    may fail, stays a segment of its own.

  A program's segments are functions of one compiled module, so a pull that
  runs many of them does not walk a separate code region per segment. Pure
  native code compiles the same units, one block each.
- The closure tier and P3 share their bookkeeping, one set of methods for
  currency, provenance, cells, and references (`shared_core_methods!` in
  `compile/mod.rs`), but each keeps its own evaluation loops (`run_order`,
  `run_fresh`). The loops differ because the step types differ: a closure
  step is one node and keeps its flags on the step, while a P3 step may be a
  segment standing for a fusion unit and keeps its flags in arrays beside
  the steps. Rationale: one shared loop measured 3 to 7 percent slower on
  the P2 and P3 rungs of the engine ladder, because it reaches the step
  list through a call on every step where a loop of its own indexes a
  local slice.
- An extern of a two-slot immediate type (a 128-bit integer or a register
  word) runs on all four engines. A compiled engine writes an extern into
  the slots its type is wide: one slot value for a carrier, a pair naming
  the value the extern stores for a `Ref2` kind, and for a two-slot
  immediate its two limbs, low word first, the layout a register
  coordinate has in the buffer's leading slots (§3.5). Native code reads
  the two limbs as it reads any two-slot input; an unset one is two zero
  words under the `None` mask, which pure native, keeping none, refuses to
  pull as it refuses any unset extern (below).
- The one refusal, by name with its reason (`KernelError::Refused`): a
  build without the `jit` feature refuses pure native. `Engine::Native`
  still runs in such a build, with every step a closure (§1).
- **The one runtime exception to "computes what the interpreter
  computes": an unset extern on pure native.** The interpreter, the
  closure tier, and P3 return `None` for an output that depends on a
  cleared or never-set extern and propagate it (§3.3). They can do so
  because a run of native code that a `None` reaches is not run: it answers
  `None`, or evaluates its members over typed values when one of them takes
  a `None` itself. Pure native compiles the whole program to one
  function and has no typed evaluation to fall back on, so instead of
  returning `None` it refuses that pull, naming the extern and telling the
  host to set it or to run the program on `native`; a pull of an output
  that does not depend on the extern is served as on the other engines.
  This is not a build refusal: the program is accepted, and it runs
  whenever the host sets the extern before pulling, which is the ordinary
  case. It cannot be decided at build, because whether an extern is ever
  set is decided by the host, not the program. The same limit applies to a
  `const` whose value is `None` after initialization, which pure native
  refuses at initialization (`KernelError::Refused`), and to a node's
  `None` that reaches a step that would propagate it, or a host's read
  of the output that holds it, which fails there naming the node (§3.3,
  "Pure native and a node's `None`"); a `None` that only `has_value`
  and `default_or` read is answered as on every other engine. These
  are the only places a host can see which engine it chose.
- SIMD scalar-flow promotion is not selected by ordinary engine choice; it has
  its own explicit qualification and execution contract in
  [simd_isa_autopromotion.md](simd_isa_autopromotion.md).
- Engine selection never changes a graph's public port types or named outputs.

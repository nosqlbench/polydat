---
type: specification
title: Streams and Carried Folds
timestamp: 2026-12-16
description: Stream inputs the host appends to, folds whose accumulator advances at each append, segments closed by the data or by the host, and windows over what a stream keeps, on all four engines.
tags: [host, runtime, comprehensions, design]
---

# Streams and Carried Folds

**Status.** The streams and carried folds of one kernel (§2 to §3.10,
§4 to §8) are built in 0.19.0: the stream type, the carries, sliding
windows, segments closed by the data and by the host, cascades, the end
of a stream, and the short form of a fold's function argument, on all
four engines. Their normative statement is polydat_grammar.md §12.1 and
comprehension_forms.md §9.5.5 and §9.5.6, and the examples
`examples/streams_*.polydat` are each a lesson with the host's script,
whose stated values `tests/stream_examples.rs` checks. Streams across
kernels are built too: `shared` streams, their writers, outboxes and
publish, and the owner's end (§3.10.2, §3.11), on the same four
engines, held by `tests/shared_streams.rs` and the examples
`streams_shared`, `streams_writers` and `streams_fibers`, and so are
distributed streams (§3.12, `tests/distributed_streams.rs`, the example
`streams_distributed`), and a child's segments feeding its parent's
stream (§3.11.6, `tests/child_segments.rs`, the example
`streams_child_segments`). The examples in this document are written in `text` fences;
the compiled ones are in the documents above. §14 lists where the build
departs from this design.

**Source.** Issue #3 ("the window aggregate, after the host's cut,
would be a fold over the samples, ideally one whose accumulator carries
across evaluations as new samples arrive, with the host naming where
the window starts (by time or by count)"), and two requirements the
owner added:

- **A.** A segmented accumulation that the data triggers.
- **B.** A segment the host closes.

**Related specifications.**

- [Runtime Model](runtime_model.md): §9.1 "No state across pulls",
  R1, R4, D4.
- [Engines](engines.md): §3.1, §3.3, §3.4, §4, §8.
- [Evaluation Model](evaluation_model.md): "External-Write Inputs".
- [Comprehension Forms](comprehension_forms.md) §9.5.5 (`fold`).
- [Compiled By-Reference Slots](compiled_handles.md) §3 (a fork's
  copies).
- [None Semantics](none_semantics.md).
- [JIT Boundary](jit_boundary.md) S5 ("Skip coherence").

## 1. The problem, and what already exists

A host samples a monotonic counter every second. It keeps a trailing
window of per-step rates (300 s at a 2 s step, 150 samples) and
evaluates a predicate at each pulse. Today the host owns the window:
it re-sends all of it as an `extern rates: vec_f64` at each pulse
(`stability`'s doc comment: "The host owns the window: it appends each
new sample and drops the oldest, and writes the window as an input
before it reads"). Every `fold` over it starts again from `init`
(`FoldProgram::fold`, `library/fold.rs`, copies `init` into the
accumulator at each evaluation; comprehension_forms.md §9.5.5: "`fold`
is pure. It runs again only when an input it reads changes").

### 1.1 What the runtime rules allow

Runtime_model.md §9.1 rules out a running count: "A kernel keeps no
value that depends on how many times a step ran or was pulled. Every
output is a function of its declared inputs and its provenance (R4)".
It admits an accumulation facility "only when all four of these hold":

1. Its value is a function of declared inputs and provenance, never of
   pull count or fiber schedule.
2. It replays: the same coordinates give the same value on all four
   engines and after `invalidate_all`.
3. It adds no special-cased wire and no per-cycle notion to the scope
   rules.
4. It is a program transform or a node, not a runtime mode.

### 1.2 The design in one paragraph

A **stream** is an input whose value is the sequence the host has
appended to it since the last reset. Each append is one write: one
**advance**. At the append, the kernel folds the new elements into
every **carry** the program declares over that stream. A carry is
a fold whose source is the stream. The kernel then puts each carry's
accumulator into input slots of its own (hidden externs), and puts
the stream's kept elements into list slots of its own. The graph reads
only those slots, so a read evaluates exactly what it evaluates today:
ordinary extern reads, under the one evaluation rule, on every engine
and in every provenance mode.

So the four conditions hold:

1. The value is a function of the stream's history, which is a declared
   input.
2. The same appends replay the same value. `invalidate_all` leaves
   inputs as they are.
3. No wire is special-cased. The slots are externs, and the stream
   itself is an extern of a stream type, whose input kind
   (`InputKind::Stream`) says it is written by appending.
4. The fold is a program transform: the compiler lowers it to slots
   plus a carry definition.

Condition 2's words "the same coordinates" become "the same writes" for
a stream. §11 asks the owner to confirm that amendment to §9.1.

## 2. The model: where the state lives and when it advances

### 2.1 What the host writes

The host appends the elements that arrived since its last append. It
never re-sends the window. One append is one call:

```text
kernel.append("rates", Value::VecF64(vec![r]))?;           // a stream of f64
kernel.append_columns("samples", &[("ts", Value::VecI64(ts)),
                                   ("rate", Value::VecF64(rates)),
                                   ("phase", Value::VecU64(phases))])?;
kernel.close_segment("rounds")?;                           // requirement B
```

- An append of `k` elements adds them, oldest first, after every
  element appended before.
- A stream of a record type is written by columns, one list per member,
  all of one length. This is how a record already rides as one wire per
  member (polydat_grammar.md §8.1).
- An append, like `set_input`, is all or nothing. A column of the wrong
  type, columns of unequal length, a missing or unknown member, or a
  carry that fails (§7) is refused with a `WriteError` and writes
  nothing.
- The write rule holds: an append is a change of every slot the stream
  owns, whatever the values, and no value is compared with what it
  replaces (runtime_model.md, Terms, "Change"). An append of zero
  elements is still a put. It changes no accumulator, but it is a write
  of the stream's slots, so their readers are not current after it.

### 2.2 What one advance is

`StreamState::append` (new, `kernel/stream.rs`) runs these steps, in
order:

1. Check the batch against the stream's element type
   (`WriteError::admit`, per column).
2. For each carry of the stream, in declaration order, and for each
   element of the batch, in order, run the carry's per-element
   transition (§3.2 to §3.5) on a copy of the carry's state. The first
   failure stops the append (§7). Nothing has been written at that
   point.
3. Commit:
   - each carry's new state;
   - the stream's count, which goes up by `k`;
   - the kept elements (§4.1);
   - the products of every segment the batch closed, appended to the
     product stream in the order they closed (§3.4).
4. Put every slot the stream and its carries own through the typed
   write (`set_input_at`), each one a put whatever it holds. A product
   stream's slots are put the same way.

`close_segment` (requirement B) is an advance with no element. It
closes the open segment and runs steps 3 and 4 for it (§3.5).

### 2.3 Why every engine and every mode computes the same value

1. **The state is a function of the writes.** A carry's transition
   reads the carry's state, the element, and constants: values known
   when the program was built, and `const`s fixed at initialization
   (§3.7). It reads no extern, no coordinate, no per-cycle wire and no
   cell. A `const` changes only at `Kernel::init`, which restarts the
   carries that read one (§5.1), and `init` is itself a host act in the
   sequence. So after a sequence of appends, closes, initializations
   and resets, every carry's state, the count and the kept elements are
   a function of that sequence alone.
2. **A read advances nothing.** Every reader in the graph reads the
   stream's slots. Each slot holds a value of the state as of the last
   write. A read never folds, never evicts and never closes anything. A
   read is therefore idempotent, and the existing rule applies
   unchanged: a step is current until an input in its provenance
   changes (R1), and the provenance modes "change what is recomputed,
   never a result" (engines.md §3.1, jit_boundary.md S5).
3. **The cases the brief names:**
   - Two pulls between two writes: the second runs nothing (R1), or in
     `Raw` runs the same steps over the same slots. Both answer the same.
   - No pull between two writes: both appends advanced the carries at
     their own write, so the read after the second sees both. No batch
     is lost, which is what an ordinary `extern batch: vec_f64` that a
     fold reads would lose (§9, alternative 3).
   - A pull of an output whose cone does not reach the fold: nothing is
     owed, because nothing is pending.
4. **The engines.** The transition runs the fold body's program on the
   kernel's own engine, through the code a `fold` already runs
   (`FoldProgram`'s body kernels and rounds). Comprehension_forms.md
   §9.5.5 already holds that body to "every engine folds the same
   tuples in the same order through the same steps, so it answers what
   the typed fold answers, bit for bit". The one exception is the one
   that already exists: a `None` meeting pure native code (§7.1).

So the brief's requirement, "the same value for the same sequence of
host writes", holds as stated, and D4's "complete state" includes the
stream's state, which is a declared dependency.

### 2.4 Where the state lives

Every engine's state gains one field:

```text
streams: Option<Box<Streams>>    // None in a program that declares no stream
```

- On the interpreter it goes beside `EngineCore::inputs`.
- On the closure tier, native and pure native it goes beside
  `Externs` in the compiled core that `impl_kernel_trait!` drives.

`Streams` holds one `StreamState` per declared stream:

| Field | What it holds |
|---|---|
| `count: u64` | elements appended since the last reset |
| `kept: Columns` | the last `keep` elements, oldest first, one `Vec` per member (§4.1) |
| `carries: Vec<CarryState>` | each carry's accumulator, as typed `Value`s per leaf, and its segment state (§3.4) |
| `bodies: BodyKernels` | the body kernels the transitions run in: a cache, rebuilt on demand |

The program holds the definitions, `StreamDef` (in
`PolydatProgram`, and in the compiled programs' shared part):

| Field | What it holds |
|---|---|
| name | the stream's name |
| element type | a carrier, or a record of carriers |
| `keep: u32` | how many elements the stream keeps |
| owned slots | the input indices of the stream's slots |
| `carries: Vec<CarryDef>` | each carry's `Arc<FoldProgram>`, its build-constant `init` leaves, its form (growing, segmented, or sliding with `unstep`), and the input indices of its accumulator slots |

It does not live in a node's scratch (`ScratchBuf::State`). A
`NodeState` clone is a new, empty state (`impl Clone for NodeState`,
ast.rs), so a fork would drop the accumulator. A node also runs only
when a read reaches it, which is the wrong event (§9, alternative 1).

## 3. The surface

### 3.1 Declaring a stream

A stream is an `extern` of a **stream type**. No new statement kind is
added.

```text
extern rates: stream(f64, keep: 150)        // one f64 per element; keeps the last 150
type Sample := {ts: i64, rate: f64, phase: u64}
extern samples: stream(Sample, keep: 600)   // a stream of records
extern ticks: stream(u64)                   // keeps its newest element only (keep: 1)
```

**Why `extern`.** polydat_grammar.md §12 says "`extern name: type [=
default]` declares a typed input that the host writes by name". A
stream is that: a typed input the host writes by name, through
`append` rather than `set_input`. The other declarations do not fit:

- `input` is a coordinate, positioned by `put_coordinates`, and its
  types are `u64` and the register words (§4).
- `cursor q = range(…)` is a `u64` ordinal built from a constructor.

So the stream type sits where any type sits, and the declaration is
unchanged.

**The stream type** is a type constructor written as the function type
is:

- `fn(...) -> T` opens with `fn`, "an ordinary identifier that opens a
  function type where a type is written and is followed by `(`"
  (polydat_grammar.md §1.2).
- `stream(T, keep: N)` opens with `stream` in the same way. `stream` is
  not a keyword: it is a type word only where a type is written and
  `(` follows, so every program that names something `stream` today
  still compiles.
- Inside the parentheses, `keep: N` is a named argument with the call
  grammar's syntax (§8). `N` is an integer literal or a constant, so it
  is known when the program is built.

Production (added to polydat_grammar.md §15 and §21):

```text
type := … | "stream" "(" type [ "," "keep" ":" const-expr ] ")"
```

- **The element type** is `u64`, `i64`, `f64`, `bool`, `str`, or a
  record type whose leaves are those (§3.8).
- **`keep`** defaults to 1, so the newest element can always be read.
  The build refuses a `keep` of 0 or above 2^24.
- **A default** (`= …`) is refused. A stream's default is its empty
  history, which is what `reset_inputs` restores (§5.2).
- **The same type** is the type of a product stream (§3.4), inferred
  for its binding, and of a module output that carries one
  (`-> (w: stream(Welford))`, §3.6.1). Where the type is inferred, the
  stream's `keep` is the fold's `keep:` argument.
- **Where it may be declared.** An extern of stream type is a top-level
  declaration of a root program or of a scope module (§5.4).

An extern of stream type is a stream everywhere the runtime handles
externs, which each test the input's kind (`InputKind::Stream`) where
they handle it:

- `set_input` refuses it (§5.4);
- the binder does not write it;
- `reset_inputs` empties it (§5.2);
- `externs()` lists it with its type `stream(f64)`;
- `streams()` describes it (§5.5).

### 3.2 Reading a stream

A stream is read in two ways. Which one applies depends only on where
its name is written:

| Written as | It means | Example |
|---|---|---|
| a fold's source (`for r in rates`) | **the stream's whole history** since the last reset; the fold is a carry | `sum_of(for r in rates, map: to_f64(_))` |
| a value (anywhere else) | **the list it keeps**: its last `keep` elements, oldest first, as a list wire (`vec_f64`, `vec_i64`, `vec_u64`, `vec_bool`) | `stability(rates, 0.05, 6)` |

- For a record stream, `samples.rate` is the member: as a fold's
  source, the history of that member; as a value, the kept list of that
  member (the wire `samples__rate`, by the record convention of
  polydat_grammar.md §8.1). `samples` alone as a fold's source makes
  each element a `Sample` record.
- `stream_count(rates) -> u64` is a compiler intrinsic. It answers how
  many elements were appended since the last reset. For a product
  stream (§3.4), that is how many segments have closed. It reads an
  owned `u64` slot (`__stream_count_rates`).

A carry's source is **one clause** (§3.8):

- one stream: `for r in rates`, `for s in samples`;
- one member of one: `for r in samples.rate`;
- a tuple clause over parallel streams: `for (r, t) in (rates, times)`.

A cartesian, a zip with a source that is not a stream, `where` and
`order` over a stream are refused in this design (§10).

### 3.3 Growing folds (carries)

A `fold` whose source is a stream is a carry. It is written exactly
as `fold` is written today. The step, `init` and `map` are the stdlib's
own, unchanged:

```text
extern rates: stream(f64, keep: 150)
total := sum_of(for r in rates, map: to_f64(_))           // KahanSum, carried
m     := mean_of(for r in rates, map: to_f64(_))          // Welford, carried
w     := fold(for r in rates, welford_step, welford_init())
sd    := value_if(w.n > 1, sqrt(w.m2 / ((w.n - 1) as f64)))
```

- **Its value** is `fold`'s answer over the stream's history: the
  accumulator after the last element, `init` for an empty stream, and
  `None` on every member when a member has no value
  (comprehension_forms.md §9.5.5).
- **Exactness.** `fold` is a left fold, so carrying it is exact. After
  `n + k` elements the accumulator is the step applied to the
  accumulator after `n` elements and then to elements `n+1 … n+k`. That
  is the same operations, in the same order, as a fold over all `n + k`
  elements. So a carry answers, bit for bit, what
  `fold(for r in xs, …)` answers over an `extern xs: vec_f64` that holds
  the whole history. The tests hold this (§8).
- **The reducers.** `mean_of`, `sum_of`, `variance_of`, `count_of`,
  `min_of`, `max_of` and `ewma_of` (`stdlib/reducers.polydat`) need no
  carried form. Their body's `fold` is inlined into the caller's graph
  (module_system.md, graph inlining) over the comprehension the caller
  passes. When that comprehension is over a stream, the inlined fold is
  a carry.
- **Retention.** A growing carry keeps no element: its state is its
  accumulator. The stream keeps `keep` elements (1 by default) only for
  the readers of its list.
- **Lowering.** `dsl::fold::compile_fold` sees a source that resolves
  to a stream. It builds the `FoldProgram` as today and does not add a
  `FoldNode`. Instead it:
  - adds one owned extern per accumulator leaf
    (`__carry_<k>_<leaf>`, of the leaf's type, defaulting to `init`'s
    leaf);
  - records a `CarryDef` on the stream's `StreamDef`;
  - binds the fold's value, a record when the accumulator is one, to
    those externs.

  The fold's expression is then a read of slots, so a pull of `m` above
  runs `mean_of`'s `value_if` and nothing else.

### 3.4 Segments the data closes (requirement A)

A segmented carry is a carry with a `split:` argument. Its value is a
**product stream**: each closed segment's accumulator is one element of
a stream whose element type is the accumulator type.

- **Its type is inferred.** A fold with `split:` over a stream is an
  expression of type `stream(Acc)`, so a plain binding holds it and no
  declaration is written.
- **Its retention** is the fold's named argument `keep:` (default 1),
  the same name the stream type takes.
- **Named arguments.** `split:`, `keep:`, `last:` and `unstep:` are
  named arguments of `fold`, beside `map:`: existing call grammar. Each
  is refused where it would not act:
  - `keep:` without `split:`;
  - `split:` or `last:` over a source that is not a stream;
  - `unstep:` without `last:`.

```text
type Sample := {ts: i64, rate: f64, phase: u64}
extern samples: stream(Sample, keep: 600)

phases := fold(for s in samples, welford_step, welford_init(),
                      map: s.rate, split: s.phase != prev.phase, keep: 16)

last_phase_mean := vec_last(phases.mean)   // None before the first segment closes
phases_closed   := stream_count(phases)    // the segments' sequence number
```

The map `s.rate` is the accumulated projection. The split
`s.phase != prev.phase` is the condition, on another member of the same
element. Both are the short form of §3.4.1.

#### 3.4.1 The split is a function value (requirement C)

`split:` takes a function, as `step:` and `map:` take one
(comprehension_forms.md §9.5.5, module_system.md §8). It may be:

- a module or a library node by name;
- a partial application with `_` holes;
- a function parameter of the enclosing module, declared
  `split: fn(...) -> bool`;
- the short form, an expression over the split's names (below);
- a `bool` constant: `split: false` is the function that never splits,
  so only the host closes segments (§3.5). `split: true` makes each
  element a segment.

It answers a `bool`.

**The split's names.** There is one signature rule. The split's open
parameters are filled **by name** from this fixed set, and a function
may take any subset of it:

| Name | Type | What it holds |
|---|---|---|
| each element name of the clause (`s`; `x`; `r`, `t`) | the element's type | the arriving element |
| `cur` | as below | the arriving element, under a fixed name, for a function written once for any clause |
| `prev` | as below | the element before it in the stream, across segments |
| `first` | as below | the open segment's first element |
| `acc` | the accumulator type | the open segment's accumulator **before** the arriving element is folded |
| `n` | `u64` | how many elements the open segment holds |
| `pos` | `u64` | the arriving element's position in the stream, from 0 since the reset or the initialization that restarted the carry (§5.1) |

`cur`, `prev` and `first` are of the element's type for a one-element
clause. For a tuple clause they are a record of the elements, by their
names (`prev.r`, `prev.t`): the record a clause's elements make when
they are read together, as a record binding's members are
(polydat_grammar.md §8.1). A split function with an open parameter
outside the set is refused, naming the set.

So one rule covers every condition the requirements name:

| Condition | Written |
|---|---|
| over the current element | `split: x < 0.5` |
| a change from the previous element | `split: s.phase != prev.phase` |
| a boundary crossing | `split: s.ts / 10000 != prev.ts / 10000` |
| relative to the segment's start | `split: s.ts - first.ts >= 10000` |
| a count | `split: n == 30` |
| a count-aligned boundary | `split: pos % 30 == 0` |
| "the sum reached R", "holds at least R events" | `split: acc.sum >= R`, `split: acc.n >= R` |

**The short form and the function form mean the same thing.** A
`split:` (or `map:`, §3.8) that is an expression with no hole and that
reads one of the split's names is the short form. It is the function
whose open parameters are the names it reads, in that order. The
compiler builds the body program it would build for a module
`__split_N(<names>) -> (b: bool) := { b := <expression> }`, through the
same `BodySource` carrier. So `split: s.phase != prev.phase` and
`split: phase_changed`, whose open parameters `cur` and `prev` are names of the set, with

```text
phase_changed(cur: Sample, prev: Sample) -> (b: bool) := {
    b := cur.phase != prev.phase
}
```

compile to the same body, and every engine answers the same for both.
The test suite holds the pair equal (§8.2).

- An expression that reads none of the split's names is a value, not a
  function, and is refused as `fold` refuses one today ("its step `1.0`
  is a value, not a function").
- A name of the split's set shadows a scope wire of the same name
  inside the short form, as a `where` predicate's tuple element does
  (polydat_grammar.md §16.2: "a `{name}` the tuple does not bind
  resolves in the scope the traversal opens in").

**Passing a rule once.** A library module defines the rule and takes it
as a parameter:

```text
crossed(cur: Sample, prev: Sample, span: i64) -> (b: bool) := {
    b := cur.ts / span != prev.ts / span
}
segment_means(source: for, map: fn(...) -> f64, split: fn(...) -> bool)
    -> (w: stream(Welford)) := {
    w := fold(source, welford_step, welford_init(), map: map, split: split, keep: 32)
}
tens := segment_means(for s in samples, map: s.rate,
                      split: crossed(cur: _, prev: _, span: 10000))
```

- A module's output may be of a stream type, written with the one type
  form of §3.1. A module that binds a segmented fold to it is inlined
  (module_system.md, graph inlining), so the caller's `tens` is the
  product stream, with the `keep` the module's fold gives.
- `span: 10000` is a filled argument known when the program is built,
  which a split may read (§3.7).
- The stdlib gains carried forms of this shape, one per accumulator
  record (§3.6.1).

**A condition that keeps its own state** is written as part of the
accumulator. There is no new kind of state: the step is a fold step
over a carried record, and the split reads it through `acc`. For
example, "close when a rate falls below half of the segment's peak so
far" keeps the peak in the record the step folds:

```text
type Peaked := {w: Welford, peak: f64}
peaked_step(a: Peaked, x: f64) -> (a: Peaked) := {
    a := peaked(welford_step(a.w, x), max(a.peak, default_or(x, a.peak)))
}
bursts := fold(for x in rates, peaked_step, peaked(welford_init(), 0.0),
                      split: x < acc.peak * 0.5, keep: 8)
```

The state is then in the product too, and a consumer reads the members
it wants (`bursts.w.mean`). The carry itself keeps `prev`, `first`,
`n` and `pos`, because they cross segment boundaries or exist before
the accumulator does. State that must outlive a segment beyond `prev`
is a carry over the product stream (§3.7).

#### 3.4.2 The rule for the triggering element

The element for which the split answers `true` **opens the next
segment**. The segment that was open closes before that element is
folded. This is the one rule, for three reasons:

1. A key change (`phase`, a `ts` bucket) puts each element with its
   own key. A rule where the triggering element closes its segment
   would file the first element of phase 2 under phase 1.
2. The opposite case, an element that ends its segment (a terminator),
   is written with `prev`: `split: prev.phase == END` closes the
   segment after the terminator, before the element that follows it.
   An accumulator condition is written with `acc`, which is the
   segment's accumulator before the arriving element, so
   `split: acc.n >= 30` closes segments of exactly 30. So one rule
   covers both cases, and no second mode is needed.
3. `first` is then always the element that triggered the segment, or
   the stream's first element.

#### 3.4.3 Evaluation

The split is evaluated once per arriving element, at the append:

- The first element since the reset has no `prev`. It opens the first
  segment, and the split is not called for it.
- For every later element `e`: if the split answers `true`, close the
  open segment. Its accumulator is appended to the product stream, and
  the accumulator is set to `init`. Then `e` is folded, so it becomes
  the first of the new segment, with `first := e` and `n := 1`.
  Otherwise `e` is folded into the open segment and `n` goes up by 1.
- `prev := e` after each element.

`prev`, `first`, `n`, `pos` and the open accumulator are the carry's
segment state, part of `CarryState`.

A split that answers `None` (a member with no value) does not split.
This is the `bool` truth rule for a missing value: `if(None, …)`
selects its else branch (polydat_grammar.md §7.2). §11 asks the owner
to confirm it.

#### 3.4.4 What the consumer sees

- **Before the first segment closes:** the product stream is empty. Its
  kept lists (`phases.mean`) are empty, `stream_count(phases)` is 0, and
  `vec_last(phases.mean)` is `None`, as `vec_at_f64` past the end is
  `None` (none_semantics.md, "Nodes that answer None").
- **After a write that closes zero segments:** the product stream is
  unchanged in value, but its slots are put (the write rule), so
  readers of it are not current.
- **After a write that closes one segment or several:** each segment's
  product is appended to the product stream, in the order the segments
  closed. `stream_count` rises by that number, and the kept lists hold
  the last `keep` products. A consumer that must see every product,
  however many one write closes, folds the product stream: a carry over
  a product stream is a carry like any other, advanced at the same
  write, in order (§3.7). A consumer that wants only the newest product
  reads `vec_last` of a kept list. A host that wants to know whether
  there is something new compares `stream_count` with the count it last
  read: that is the "fresh" signal, and it is a sequence number, so two
  writes that each close one segment are told apart.
- **The open segment** is not a product. It is read with the
  intrinsic `stream_open(phases)`, which answers the open accumulator,
  a record when the accumulator is one, from owned slots
  (`__open_<k>_<leaf>`). Before any element is appended it is `init`.

**Segments and windows are one mechanism.** A segment is a tumbling
window:

- by count: `split: n == 30`;
- by time: `split: s.ts / 10000 != prev.ts / 10000`;
- by data: `split: s.phase != prev.phase`.

Sliding windows are §3.6 and §4. Both are carries over one stream
state, and differ only in the transition a carry runs per element.
There is no separate window facility.

### 3.5 Segments the host closes (requirement B)

```text
rounds := fold(for r in samples.rate, welford_step, welford_init(),
               split: false, keep: 8)          // only the host closes
```

- **Every product stream is closable by the host.** Host closability
  follows from what the fold is, a segmented one, so it needs no
  argument and no keyword value. `split: false` is the segmented fold
  whose data never closes a segment.
- The host closes the open segment with
  `Kernel::close_segment("rounds")`, or with
  `close_segment_at(&StreamRef)` through a typed reference (§5.5). The
  call:
  - appends the open accumulator to the product stream as its next
    product;
  - sets the accumulator to `init`, `n` to 0 and `first` to unset;
  - raises `stream_count(rounds)` by 1;
  - puts every slot the product stream and the carry own.
- It is one write, so the same determinism argument holds (§2.3).
- **A close with nothing accumulated** (no element since the last
  close, or since the reset) appends `init` as a product. That is
  `fold`'s answer over an empty source (comprehension_forms.md §9.5.5),
  so `mean_of` over it is `None` through its `value_if(w.n > 0, …)`.
  The host named an interval, and an interval with no element in it is
  a fact a consumer may need ("no events this round"). The owner
  confirmed this.
- **A and B together** are any product stream with a data split:
  `split: s.phase != prev.phase` is closed by its data and by the host.
  Products are appended in the order their closes happen in the
  sequence of writes:
  - a data split during an append closes at its element;
  - a host close closes at its call, after every element appended
    before it.

  Both act on one segment state, so the result is a function of the
  sequence of appends and closes.
- `close_segment` on an input stream (an extern) is refused
  (`WriteError::NotClosable`, naming the stream). An input stream has
  no segments. So is `close_segment` on an ended stream (§3.10).
- A host close of one product stream propagates as a data close does.
  Its product is a new element of that stream, which advances the
  carries over it in the same write (§3.9).

### 3.6 Sliding windows with an inverse step

A sliding window whose length is known when the program is built may
be carried in O(1) per element with an inverse step:

```text
wm := fold(for r in rates, welford_step, welford_init(),
           last: 150, unstep: welford_unstep)
```

- **`last: N`** (a constant, `N ≤ keep`) makes the carry's answer the
  fold of the stream's last `N` elements.
- **`unstep:`** is a function of the step's shape, `(acc, x) -> acc`,
  that removes `x` from the accumulator.
- **The transition** for element `x_i` is
  `acc := step(acc, x_i)`, then, when `i ≥ N`,
  `acc := unstep(acc, x_{i-N})`, with `x_{i-N}` read from the kept
  elements. Stepping first means a Welford count never reaches 0 inside
  the window.
- **Exactness.** With floats, `unstep` is not the exact inverse of
  `step`. So this carry's answer is the result of that sequence of
  operations, not a fresh fold of the window. The sequence is a
  function of the elements alone, so every engine and mode agrees, and
  the Rust model replays the same sequence (§8).
- **Re-anchoring.** Every `N` elements (when `(i + 1) % N == 0`) the
  carry re-folds its accumulator from `init` over the kept last `N`.
  This is exact, and bounds the drift that inverse steps accumulate. It
  also removes a non-finite sample's effect once that sample leaves the
  window, which `unstep` alone cannot: `NaN - NaN` is `NaN`. It costs
  O(1) amortized. §11 asks the owner to confirm it.
- **Without `unstep`**, `last: N` re-folds the kept last `N` at each
  append, which is O(N) per append, exact.
- **A computed window start** cannot use `unstep`. The order of the
  removals would depend on when the start was read (§9, alternative 7).
  A computed start is a cut (§4.2). `unstep:` with no `last:`, or over a
  source that is not a stream, is refused at build: it would never run.

New stdlib functions in `reducers.polydat` (the existing ones are
unchanged):

```text
// Remove one sample `x` from a Welford accumulator (the inverse of
// welford_step). A `None` sample leaves it as it is.
welford_unstep(w: Welford, x: f64) -> (w: Welford) := {
    v := default_or(x, 0.0)
    n := w.n - 1
    mean := if(n > 0, w.mean - (v - w.mean) / (n as f64), 0.0)
    m2 := if(n > 0, w.m2 - (v - w.mean) * (v - mean), 0.0)
    w := if(has_value(x), welford(n, mean, m2), w)
}
kahan_unstep(k: KahanSum, x: f64) -> (k: KahanSum) := {
    k := kahan_step(k, -x)
}
count_unstep(n: u64, x: f64) -> (n: u64) := {
    n := if(has_value(x), n - 1, n)
}
```

`min_step`, `max_step` and `ewma_step` have no inverse. A window over
them is re-folded (`last:` without `unstep:`) or cut (§4.2).

#### 3.6.1 Carried forms of the reducers

The reducers need no growing form (§3.3). For segments, the stdlib
gains one module per accumulator record. Each takes the split as a
function parameter (requirement C) and answers a product stream:

```text
welford_segments(source: for, map: fn(...) -> f64, split: fn(...) -> bool, keep: u64)
    -> (w: stream(Welford)) := {
    w := fold(source, welford_step, welford_init(), map: map, split: split, keep: keep)
}
kahan_segments(source: for, map: fn(...) -> f64, split: fn(...) -> bool, keep: u64)
    -> (k: stream(KahanSum)) := { … }
count_segments(source: for, map: fn(...) -> f64, split: fn(...) -> bool, keep: u64)
    -> (n: stream(u64)) := { … }
extremum_segments(…) /  ewma_segments(alpha: f64, …)        // min, max, ewma
```

```text
phases      := welford_segments(for s in samples, map: s.rate,
                                split: s.phase != prev.phase, keep: 16)
rounds      := welford_segments(for s in samples, map: s.rate, split: false, keep: 8)
phase_means := phases.mean          // the kept products' means, a vec_f64
```

- A short-form argument passed to a module's function parameter is the
  function of the names it reads (§3.4.1). Those names are the split's
  names at the fold that calls it, as `map: map` passes on what the
  caller wrote today.
- `keep` is a module parameter the fold's `keep:` reads. The call gives
  a constant, as `keep:` requires.
- A segment's mean, as `mean_of` answers it, is
  `value_if(w.n > 0, w.mean)` per product. Over a product stream's kept
  lists that is a map the consumer writes. A product with `n = 0` is
  only a host's close of an empty segment (§3.5).

### 3.7 What a carry's functions may read

A carry's step, map, split and unstep, their filled arguments, and its
`init` read only:

- the accumulator;
- the element, and the split's parameters;
- values known when the program is built: literals, and expressions of
  them that the build folds;
- `const` bindings, which are fixed at initialization (polydat_grammar.md
  §5), and state constants fixed there (engines.md §3.7).

A filled argument or a short form that reads any other wire (an
extern, a coordinate, a per-cycle binding, a `volatile` wire) is
refused:

```text
e := ewma_of(alpha, for r in rates, map: to_f64(_))
# `fold`: its source `rates` is a stream, so its accumulator carries
# across appends, and its step may read only constants; `alpha` is an
# extern, which a write could change between two elements; read it
# through a `const` (`const a := alpha`), fixed at initialization
# (carried_folds.md §3.7)
```

**Why.** This is what makes the state a function of the writes. If
`alpha` were read at each append, two hosts writing the same samples
but `alpha` at different moments would hold different accumulators,
and the value would depend on how writes to two inputs interleave.

**Constants fixed at initialization.** A `const` changes only at
`Kernel::init`, which is a host act in the sequence of writes. So a
carry that reads one, directly or through a state constant, folds **the
elements appended since the last initialization or reset**. `init`
restarts it from `init` (§5.1), and the stream's kept elements and
count are untouched. The issue's `R`, an extern the host sets, is read
so: `const r := round`, then `split: acc.n >= r`.

A fold that needs a per-cycle parameter folds a cut of the kept list
instead (§4.2). A cut is a pure function of the slots and of that
parameter.

A carry over a product stream (`fold(for p in phases.mean, …)`) is
advanced at the same write, after the carry that closes its segments.
The build orders the carries so that a carry over a product stream
comes after the carry that produces it. A cycle among them is refused.

### 3.8 Element kinds: one rule (requirement D)

**The rule.** A carry's source is one comprehension clause. Its
elements are named by the clause, as any `for` clause names them. The
map, the split and the unstep are functions of those elements: filled
by name or by position as `fold` fills them today, or written in the
short form as expressions over the element names. A record element is
an element with members, read with dots, as a record is read
everywhere. Nothing else names an element.

How each piece follows what exists today:

- **`for x in rates`** binds `x`, as `for z in sizes` binds `z` over a
  `vec_u64` wire (comprehension_forms.md §9.5.5).
- **`for (r, t) in (rates, times)`** is the tuple clause that zips in
  parallel (polydat_grammar.md §16.2, "Tuple clauses `(a, b) in (…)`
  zip in parallel"). It binds `r` and `t`.
- **`for s in samples`**, over a record stream, binds `s`, a record.
  `s.rate` reads its member as `p.level` reads a record binding's
  (polydat_grammar.md §8.1). In the fold's body, `s` is carried as its
  leaves and repacked, as an accumulator record already is
  (`__fold_pack_N`, `dsl/fold.rs`).
- **`for r in samples.rate`** projects one member's history. It is the
  same as `for s in samples` with `map: s.rate`, when the split reads
  nothing else.
- **The short form** `map: s.rate` extends `fold`'s `map:` the same way
  `split:` takes one (§3.4.1). It is the function of the element names
  it reads. It holds for every `fold`, not only carries, so
  `fold(for i in 0..8, f64_add(_, _), 0.0, map: to_f64(i))` is the same
  fold as `map: to_f64(_)`. A map that reads only some of a tuple
  clause's elements, which the by-name rule cannot express today
  ("every element's name is an open parameter's name"), is written so:
  `map: r`.

**Element types.**

- A carrier: `u64`, `i64`, `f64`, `bool`.
- `str`: its kept list is a `vec_str`, and its carry runs over typed
  values, as a fold over a string element does today (rounds need a
  64-bit carrier element; §6.1).
- A record of those.

**Parallel streams.** A tuple clause over streams `(r, t) in (rates,
times)` advances at the position both streams have:

- Element `i` of the zip is folded at the write that makes the shorter
  stream's count reach `i + 1`.
- Elements of the longer stream wait in its kept elements.
- An append that would evict an element the zip has not folded is
  refused (`WriteError::ZipBehind`, naming both streams and their
  counts). So nothing is lost, and the bound stays `keep`.
- `append_streams(&[("rates", v), ("times", t)])` appends to several
  streams as one write, all or nothing. A host that writes both
  together never has one stream ahead of the other.

This is the strict zip of comprehension_forms.md V7, applied as the
counts grow. The result is a function of the writes.

#### 3.8.1 Worked examples: A and B on each element kind

**A record stream.**

```text
type Sample := {ts: i64, rate: f64, phase: u64}
extern samples: stream(Sample, keep: 600)
phases := fold(for s in samples, welford_step, welford_init(),
                      map: s.rate, split: s.phase != prev.phase, keep: 16)
rounds := fold(for s in samples, welford_step, welford_init(),
                      map: s.rate, split: false, keep: 8)
```

```text
k.append_columns("samples", &[("ts",    Value::VecI64(vec![0, 2000, 4000])),
                              ("rate",  Value::VecF64(vec![1.0, 2.0, 3.0])),
                              ("phase", Value::VecU64(vec![1, 1, 2]))])?;
// phases: one product {n: 2, mean: 1.5, m2: 0.5}; open {n: 1, mean: 3.0, m2: 0.0}
k.close_segment("rounds")?;   // rounds: one product {n: 3, mean: 2.0, m2: 2.0}; open is init
k.close_segment("rounds")?;   // rounds: a second product, init {n: 0, …}; stream_count(rounds) = 2
```

**A scalar stream.** A segment closes when `x` falls below a threshold,
another every 30 elements, and a third at the host's call:

```text
extern rates: stream(f64, keep: 150)
dips   := fold(for x in rates, kahan_step, kahan(0.0, 0.0),
                      split: x < 0.5, keep: 16)
thirty := fold(for x in rates, welford_step, welford_init(),
                      split: n == 30, keep: 8)
pulses := fold(for x in rates, count_step, 0, map: x, split: false, keep: 4)
```

```text
k.append("rates", Value::VecF64(vec![1.0, 0.9, 0.4, 1.2]))?;
// dips: one product, the sum 1.9 of [1.0, 0.9]; open [0.4, 1.2], since 0.4 opened it
k.close_segment("pulses")?;   // pulses: one product, 4
```

**Parallel streams.** The accumulated value reads `r`, and the
condition reads `t`:

```text
extern rates: stream(f64, keep: 150)
extern times: stream(i64, keep: 150)
tens := fold(for (r, t) in (rates, times), welford_step, welford_init(),
                    map: r, split: t / 10000 != prev.t / 10000, keep: 32)
laps := fold(for (r, t) in (rates, times), welford_step, welford_init(),
                    map: r, split: false, keep: 8)
```

```text
k.append_streams(&[("rates", Value::VecF64(vec![1.0, 2.0, 3.0])),
                   ("times", Value::VecI64(vec![9000, 9500, 10500]))])?;
// tens: one product over [1.0, 2.0]; 10500 opened the next
k.append("rates", Value::VecF64(vec![4.0]))?;   // the zip waits: times has 3
k.append("times", Value::VecI64(vec![11000]))?; // the zip folds (4.0, 11000) now
k.close_segment("laps")?;                       // laps: one product over [1.0, 2.0, 3.0, 4.0]
```

The three kinds differ only in how the clause names its elements. The
transition, the triggering rule, the products, the lifecycle and the
engines are the same code. The tests run each of A, B and C on each
kind against the model (§8.2).

### 3.9 Cascades: products propagate to the streams that fold them

A product stream is a stream. A fold whose source is a product stream
is a carry over it, like any other, and it may itself have a split. So
the elements of one host write flow through every level of carries,
and every product they make reaches every stream that folds it,
**within that one write**.

#### 3.9.1 The rule

The streams and carries of a program form a graph:

- each carry reads one source: a stream, or a zip of streams;
- a segmented carry writes one product stream.

The build orders this graph topologically:

- a carry comes after every carry that writes a stream it reads;
- among carries with no order between them, declaration order decides.

A cycle, a stream folded, directly or through other carries, from its
own products, is refused when the program is built. A cycle among
bindings is already refused by the binder, so a cascade cycle is caught
by the same pass, and the message names the streams:

```text
# `a`: a stream folded from its own products: `a` folds `b`, which folds
# `a`; a cascade of streams is acyclic (carried_folds.md §3.9)
```

One write (an append, an `append_streams`, a `close_segment` or an
`end_stream`, §3.10) runs as follows:

1. The write gives each stream it touches its **new elements**: the
   batch for an input stream, and the product for a host close.
2. The carries run in the topological order. Each one folds its
   source's new elements, oldest first, through the transition of its
   form (§3.3 to §3.6). A segmented carry's products become **its
   product stream's new elements**, in the order they closed.
3. After the last carry, commit every state and put every owned slot of
   every stream the write reached (§2.2), as one write.

**Why the result does not depend on the order of evaluation.** A
carry's state depends only on the sequence of elements its source
receives (§2.3). Its source's sequence is fixed by the carries before
it in the order. So folding level by level, whole batches at a time,
gives the same states as interleaving element by element. The model
(§8.1) and the implementation may each use either.

**Failure is all levels or none.** The whole cascade runs on copies of
the states. A failure at any level, in any carry, refuses the write and
writes nothing at any level (`WriteError::Advance` names the carry and
the stream position at its level, and the write's element that led to
it). A `ZipBehind` at any level is refused the same way.

#### 3.9.2 Fan-out, sliding carries and products of products

- **Several consumers of one product stream** each read its new
  elements. Each is advanced in the order; none consumes them from the
  others.
- **A sliding carry over a product stream**, `fold(for p in phases,
  …, last: N, unstep: …)`, is the window of the last `N` products. It
  needs `N ≤` the product stream's `keep` (§4.1), as over an input
  stream.
- **Depth is unbounded**, but fixed when the program is built. A
  product stream's element is the producing accumulator: a record is
  read by its members (`p.mean`), and a scalar by its name.

#### 3.9.3 Cost per level

- A level costs one transition per new element of its source, as at
  the first level (§6.1).
- A segmented carry makes at most one product per element, and usually
  far fewer. So level `k + 1` folds at most as many elements as level
  `k`, and a write of `m` elements through `L` levels runs at most
  `m × L` transitions.
- Each level that receives no new element costs nothing but the puts of
  its owned slots. The write rule makes those puts: every stream the
  write reaches is put, whether or not it received an element.

#### 3.9.4 Worked example: phases, then blocks of four phases

A per-phase Welford segment feeds a carry that closes every four
phases. That carry folds the phase means with their own Welford, so
each block's product is the mean and spread of four phase means.

**Record stream:**

```text
type Sample := {ts: i64, rate: f64, phase: u64}
extern samples: stream(Sample, keep: 600)
phases := fold(for s in samples, welford_step, welford_init(),
               map: s.rate, split: s.phase != prev.phase, keep: 16)
blocks := fold(for p in phases, welford_step, welford_init(),
               map: p.mean, split: n == 4, keep: 8)
```

**Scalar stream**, a phase being a run of rates between dips below
0.5:

```text
extern rates: stream(f64, keep: 150)
phases := fold(for x in rates, welford_step, welford_init(), split: x < 0.5, keep: 16)
blocks := fold(for p in phases, welford_step, welford_init(),
               map: p.mean, split: n == 4, keep: 8)
```

**Parallel streams**, a phase being a 10 s bucket of `t`:

```text
extern rates: stream(f64, keep: 150)
extern times: stream(i64, keep: 150)
phases := fold(for (r, t) in (rates, times), welford_step, welford_init(),
               map: r, split: t / 10000 != prev.t / 10000, keep: 16)
blocks := fold(for p in phases, welford_step, welford_init(),
               map: p.mean, split: n == 4, keep: 8)
```

One append that crosses six phase boundaries:

1. It closes six phases, so six new elements of `phases`.
2. `blocks` folds the six. The fifth (`n == 4` before it) opens a new
   block, so one product of `blocks` closes: the first four phases.
3. `stream_count(blocks)` rises by 1.
4. All of it is in the one write, and a read after it sees both
   levels.

### 3.10 End of stream

Ending a stream is **one write**, of the same shape as an append or a
close. The host makes it explicitly, and a scope's end makes the same
write (§3.10.2).

#### 3.10.1 The programmatic end

`Kernel::end_stream(name) -> Result<(), WriteError>` (and
`end_stream_at(&StreamRef)`) ends an input stream.
`Kernel::end_streams()` ends every input stream of the kernel, as one
write.

**What the write does, in cascade order (§3.9):**

1. **The stream is marked ended.**
2. **Flush.** Every segmented carry whose sources have now all ended
   closes its open segment as a final product, if the segment holds at
   least one element (`n > 0`). An empty open segment is not appended.
3. **The product stream then ends.** A product stream has ended when
   every source of the carry that makes it has ended. So the end
   propagates down the cascade, and each level's final product reaches
   the next level before that level flushes.
4. **Growing and sliding carries** have nothing to flush. Their value
   is already their accumulator, and only their source's ended flag
   changes.
5. **Commit and put** every owned slot the write reached, as for any
   write, all or nothing. A step that fails while folding a flushed
   product into the next level refuses the end, which writes nothing
   (§3.9.1).

**Why an empty segment is not flushed, while an empty host close
appends `init`.** A host close names an interval: "the round is over".
An interval with no element in it is a fact, so its product is `init`
(§3.5). An end names no interval. It says there will be no more
elements. A segment opens with its first element (§3.4.2) or at a host
close. At the end, an open segment with no element is one a host close
or the stream's start opened, and nothing ever fell in it. Appending
`init` for it would invent an interval the host never named. So:

- after `close_segment`, an `end_stream` appends nothing;
- an `end_stream` before any element appends nothing;
- an `end_stream` mid-segment appends that segment's product.

**After the end:**

- An append to an ended stream, a `close_segment` of an ended product
  stream, and a second `end_stream` are refused (`WriteError::Ended`,
  naming the stream), and write nothing. The history is complete, and
  an element after its end would make "ended" untrue.
- `reset_inputs` and `reset_to_program` give the empty, open stream
  again.
- `Kernel::init` does not, because inputs keep their values across it
  (§5.1). A carry that `init` restarts (§5.1) starts from `init` over
  an ended source, and stays at `init`.
- `end_stream` on a product stream is refused
  (`WriteError::DerivedStream`). A product stream ends when its sources
  do.

**Reading it.** `stream_ended(s) -> bool` is an intrinsic over a
stream, input or product, beside `stream_count` and `stream_open`. It
reads an owned `bool` slot (`__stream_ended_s`), put by the write that
ends `s` and by every reset.

**End, close and reset compared:**

| Write | Open segment | The stream afterwards |
|---|---|---|
| `close_segment` | closed as a product, even if empty | continues |
| `end_stream` | closed as a final product, if not empty; propagates down the cascade | ended: further writes refused until a reset |
| `reset_inputs` | dropped | empty and open |

#### 3.10.2 The end of a scope

polydat's kernel lifecycle is the following set of operations, read
from the code. This design adds no lifecycle method to it.

- **Construction:** `kernel::bind_under`,
  `ScopeModule::instantiate_under` and `ScopeKernel::spawn`. All three
  go through `wire_child_under` and `materialize_wiring_from_outer`,
  which attach every cell visible at the parent, transit included.
  `spawn` also records the child's name in the parent's registry, which
  `release_child` removes.
- **The point where a child's writes reach a parent's cells:**
  `commit_write_throughs`. Its callers are the host and nmbrs's
  `synthesis.rs`.
- **`fork`:** the engine's `Clone`, with cells shared.
- **`Kernel::init`, `reset_inputs` and `reset_to_program`.**
- **`Drop`.**

**The downstream host, nmbrs** (`nmbrs-runtime/src/scope_kernel.rs`,
`executor.rs`, `synthesis.rs`):

- builds every child with `bind_under` or `instantiate_under`;
- calls `commit_write_throughs`;
- drops kernels;
- forks constantly: a probe on every `pull_value`, an activation-scope
  fork held for a phase, a rendering fork, and each fiber's starting
  kernel.

It never calls `spawn` or `release_child`. So the design hangs on what
every path has: construction, commit, fork and drop.

**A kernel's own (`extern`) streams** end when the host calls
`end_stream` (§3.10.1). A product computed in a kernel that is about to
be dropped is only readable if the host reads it first, so a drop
flushes nothing of a kernel's own streams.

**A kernel's contributions to a `shared` stream** (§3.11) leave it
through **one internal operation, the publish of its outbox**
(`Outbox::publish`, `kernel/stream.rs`):

- The publish hands the outbox to the stream's cell, under the cell's
  lock.
- It runs no program code, and is refused only when the stream has
  ended.
- It has two triggers:
  1. **`commit_write_throughs`**, after what it does today. This is the
     normal flush, which reports its refusal
     (`WriteThroughError::Stream`).
  2. **The `Drop` of the outbox**, which the kernel's stream state
     holds, so it runs once when the kernel is dropped. This is the
     guarantee that nothing already appended is lost.
- **`release_child`**, where a host uses it, publishes the released
  child's outboxes as its drop would. Its signature is unchanged, so a
  contribution after the end is counted there, not reported.

### 3.11 Shared streams: one state in the cell, every kernel a writer

#### 3.11.1 Declaration and referencing

```text
shared samples: stream(Sample, keep: 600) := []     // in the owning scope
```

- `shared` is the form that gives descendants write access
  (composition_substrate.md S5.r). `[]` is the empty history, and the
  only start a `shared` stream takes; any other is refused at build.
- It is a top-level declaration of a root program or of a scope module,
  as an extern stream is (§5.4).
- A kernel that does not declare the name writes it by host appends
  (`k.append("samples", …)`), which resolve to the stream of the
  nearest scope around it that declares the name: its count's cell,
  among the cells in the kernel's scope, leads to the stream's cell.
  A kernel whose program declares a stream of the same name writes its
  own, and the scope's is neither bound into it nor carried past it.
- A plain `extern … : stream(…)` is a kernel's own input, not shared.
- A fold over a `shared` stream reads `shared` streams alone: a zip of
  one with a stream of the kernel's own is refused, since the fold's
  state is the scope's.
- `stream_dropped(s) -> u64` is an intrinsic of a `shared` input
  stream, beside `stream_count`: how many contributions a writer's drop
  published after the end, and were discarded (§3.11.4). On any other
  stream it is refused.

#### 3.11.2 A fork treats a stream as it treats every other input

A **`shared` stream is a register the scope owns.** Its whole state is
in its cell, the `StreamCell` (`kernel/stream.rs`):

- the kept history, the carries, the products and the count;
- the ended flag, and a `dropped` count (§3.11.4);
- the inbox of published contributions not yet applied.

Every slot the stream owns, and every slot of a carry over it and of a
product stream such a carry makes, is a `shared` register, whose cell
the stream cell publishes after each write it applies. Every fork and
every descendant attached to those cells reads the one state, live,
through the revision check every engine makes for a `shared` register
(cross_fiber_invalidation.md §5, §5a). No kernel holds a private copy,
so which kernel observes first does not matter.

- **The kernel that declares the stream** writes the cell directly: an
  append, a close and an end are one write of the cell's state, under
  its lock, applied at once and refused at once.
- **A fork that writes it** gets its own **empty** outbox, so nothing is
  delivered twice.
- **A non-shared (`extern`) stream** is copied by value at the fork,
  as any input is. A fiber's starting kernel then has its own local
  stream.
- **A kernel created from the program** (`create_kernel`, a child bound
  from it, `reset_to_program`) is a new scope: its `shared` cells are
  its own, and so is its stream cell, empty.

**Every kernel attached to the cell is a writer:** a fork, a
`bind_under` or `instantiate_under` child, a spawned child, at any
depth. Each has a private outbox, made at its first append. There is
no writer registry, no writer count, and no release order. A writer's
append touches its own outbox alone: no lock and no atomic on a line
another kernel holds.

#### 3.11.3 Where a contribution is applied, exactly once

1. **The publish moves a writer's outbox onto the cell's inbox**, under
   the cell's lock. It runs no code. A publish that no commit applies
   at once, a drop's or a commit's passed on past the node of a dropped
   kernel, marks every slot cell of the stream as holding a contribution
   waiting (`SharedCell::mark_pending`).
   A drop's publish also moves the revision and the intent bit of every
   slot cell (`SharedCell::touch`), so every reader's next check sees
   them moved and its read finds the mark.
2. **The inbox is applied to the cell's state, in inbox order, by the
   first of these to take the lock:**
   - the publishing writer's `commit_write_throughs`, right after its
     publish;
   - the declaring kernel's next write, which applies the inbox before
     its own;
   - any kernel's read of a slot cell of the stream that finds the
     cell marked (`SharedCell::settle`): on the compiled engines the
     refresh a moved revision makes (`refresh_cells`), on the
     interpreter the read of a cell-bound input (`read_input`), each
     before the cell's value is taken. The mark is in the key the read
     compares with the slot's type anyway
     ([cross_fiber_invalidation.md](cross_fiber_invalidation.md) §5a),
     so a read of a cell with nothing waiting costs what it costs in a
     program with no stream.

   Each contribution runs once, as **one write through the owning
   scope's cascade**, on the engine of the kernel that made the cell.
   The definitions are behind the cell's `Arc`, the cell holds the body
   kernels its carries run in, and the constants its carries read were
   given it by the declaring kernel, so any kernel can apply it.
3. **The lock makes it exactly once.** The inbox is drained under it,
   and the state is updated under it.
4. **Per-cycle reads cost what a `shared` cell read costs today:** the
   revision check (an atomic load), and on a read of a cell's value one
   more load, of whether the cell is a stream's slot with a contribution
   pending. The lock is taken only when the flag is set.

**Why not apply at publish:** a publish must run no code, because the
drop path cannot report a failure and must not run steps during an
unwind.

**Why not leave it to observers alone:** a writer that commits wants
its contribution in the state when the commit returns, with the error
if it fails.

**A contribution whose cascade fails** is not applied, and the state is
as before it. The failure is returned by the commit that applied it,
as `WriteThroughError::Stream` naming the stream; a read that applied it
has no error to return, so it is counted (`StreamInfo::failed`). The
contributions after it are applied. `StreamInfo::contributions` counts
the contributions applied.

**Order across writers is indeterminate by design. Each contribution
is applied exactly once and atomically.** A fold over a multi-writer
stream must be commutative and associative for its result to be
independent of that order. polydat does not check this. A float sum's
last bits depend on the order (§3.12).

#### 3.11.4 A stream ends when its owner ends it

- `end_stream` on the kernel that declares the stream ends it, through
  the cell, after applying the inbox. There is no "ends when no writers
  remain". A fork or a kernel built under the scope is refused
  (`StreamRefusal::NotOwner`), and so is its `close_segment` of a
  product stream of the scope.
- **After the end, a publish from `commit_write_throughs`** is refused:
  `WriteThroughError::Stream` holding `WriteError::Stream` with
  `StreamRefusal::Ended`, returned by the commit. The outbox keeps what
  it held, and its drop discards and counts it.
- **After the end, a publish from a drop** (or a `release_child`) is
  discarded, and counted in the cell's `dropped` count, which the owner
  reads as `stream_dropped(s) -> u64`, an owned slot like the count,
  and the host as `StreamInfo::dropped`.
- `reset_inputs` leaves a `shared` stream as it is, as it leaves every
  slot bound to a cell: the register is the scope's.

#### 3.11.5 One flush, two triggers; a drop never computes

The outbox always holds work already computed:

- **For a distributed stream** (§3.12): the combined accumulation
  since the last publish.
- **For raw appends:** the elements, as they were appended.

A publish appends the outbox as it is, and closes nothing.

**At a drop:**

- The outbox is published as it is. A segmented writer (a binding of a
  kernel built under the scope named as the scope's stream, §3.11.6)
  first puts its open segment in the outbox, if it holds an element: the
  accumulator is already computed, so that is an append of a value, and
  no step runs.
- **What is left undone** is anything needing a step in the dropped
  kernel: its own `extern` streams are not ended, and nothing is folded,
  so a fold of the kernel's over the product stream that feeds does not
  see its last product, and the open segment of a level below it is not
  folded into it. A drop delivers what the kernel had appended and what
  its segments had accumulated; it computes nothing. The contribution is
  applied by whichever kernel next reads the stream or writes it.
- **Ordinary scalar write-throughs** still need a commit, as today.
  They are pulls of `__write_X`, which evaluate and can fail, and a drop
  has nowhere to report a failure. That is the asymmetry, and the
  reason for it.
- **During a panic's unwinding**, a drop still publishes. The publish
  runs no program code: it takes the cell's lock, moves a `Vec`, sets a
  flag, and moves each slot cell's revision and intent bit. A lock a
  panicking holder poisoned is recovered, since no holder leaves the
  state half-written (a write runs on a copy and restores it on a
  failure), so an unwinding drop delivers what the kernel appended.

#### 3.11.6 A child's segments feed its parent's stream

A sub-context writes a stream and its products, and the parent kernel
is a data flow closure over its sub-kernels' streams: a kernel built
under a scope that declares `shared samples: stream(T, …) := []` binds
`samples` to a segmented fold of a stream of its own, and the
products its segments close are the elements it contributes to the
scope's `samples`.

```text
// the scope's program
shared samples: stream(f64, keep: 64) := []
total := fold(for x in samples, f64_add(_, _), 0.0)

// a child's program, bound under the scope (bind_under, instantiate_under, spawn)
extern local: stream(f64, keep: 4)
samples := fold(for x in local, f64_add(_, _), 0.0, split: n == 3)
```

- **The form** is the one a child writes to a scope's `shared` name with:
  a binding of the child named as the scope's stream. Its value is a
  segmented fold (`split:`), which makes a product stream of the
  child's own; the binder links that product stream to the scope's
  stream of the same name when the child is bound
  (`stream::bind_child`), on every construction path: `bind_under`,
  `instantiate_under`, `spawn`, at any depth. A scope module's build
  does not rewrite the binding as a write-through
  (subcontext_construction.md §3.1): a stream's slot is no
  write-through target.
- **The child's stream** is any stream of its own: an `extern` stream
  its host appends to, or a product stream of another of its folds (a
  cascade inside the child, whose last level feeds the scope).
- **Each product goes to the child's outbox** for the scope's stream at
  the write that closes it, in the order the products close, and is
  published by the one publish (§3.11.3): at the child's
  `commit_write_throughs`, which applies it, and at its drop. A
  product is one element of the scope's stream.
- **The end of the child's scope** contributes the open segment, if it
  holds at least one element, as the last product:
  - **at its drop and at `release_child`**: the open accumulator is
    already computed, so it is appended to the outbox as a value, with
    no step run, and published as the outbox is. Not done at a drop:
    anything that would run a step. A fold of the child's over its own
    product stream does not see the last product, the split is not
    evaluated, and the open segment of a level below the one that feeds
    (a cascade inside the child) is not folded into it. `release_child`
    starts the open segment again, empty, and puts its slots, so what the
    child appends after it is contributed once;
  - **at its last commit**: when the child's host ends the child's own
    stream (`end_stream`), the end flushes the open segment as any end
    does (§3.10.1), through every cascade of the child, and the commit
    after it publishes the final product.
- **Type.** The products are of the scope stream's element type, member
  by member; a fold whose products are of another type is refused at the
  module's build (`SubcontextBuilder::finalize`) and at the binding
  (`SharedCellError::StreamFeed`), naming both types.
- **A fork of a feeding child** copies its streams, its closed products
  and its open segment, as a fork copies any state that is not shared
  (§3.11.2), and starts with an empty outbox. The open segment it copies
  is the original's to contribute: the elements in it were appended to
  the original, which contributes them once. So the fork contributes it
  neither at its drop nor in a later product: its first write starts its
  own open segment again, empty, as part of that write, and a fork
  dropped before it writes contributes nothing.
- **After the owner's end**, a commit's publish is refused and a drop's
  is discarded and counted (§3.11.4).
- **A distributed stream is not fed**: the binding is refused. Its folds
  run at each kernel's appends (§3.12), and a drop runs no fold, so the
  open segment could not be contributed at a drop. A fold over a
  distributed stream still takes no `split:` (§14).

### 3.12 Distributed streams

```text
shared xs: stream(f64, distributed: true) := []
total := fold(for x in xs, f64_add(_, _), 0.0)
w     := fold(for x in xs, welford_merge, welford_init(), map: welford_of(x))
```

A distributed stream is a `shared` stream (§3.11) whose elements no
kernel holds together. Every kernel built under the scope, at any
depth and on any construction path (`bind_under`, `instantiate_under`,
`spawn`), gets its own **instance** of the stream and of every fold
over it when it is bound (`wire_child_under`, `stream::bind_child`):

- **An append** folds the elements into the instance at once, on the
  kernel's own engine and in its own state: no lock, nothing shared.
- **The instance's outbox** is the accumulation since its last publish,
  per fold one accumulator, and the count of elements in it.
- **A commit** combines into the instance what the kernels built under
  it sent, then publishes the outbox to the kernel it was built under,
  or to the scope for a kernel built under the scope or under a fork of
  it, and when it reached the scope applies it at once.
- **A drop** publishes the outbox as it is and forwards, unopened, what
  waited for its next commit: moves under locks, no step. A
  publication to a kernel that has been dropped goes on to the kernel
  above it. Nothing accumulated is lost, and nothing is combined twice.
- **The scope** combines each contribution into its folds under its
  cell's lock, as one write, exactly once, in an order nothing fixes;
  `stream_count(xs)` counts the elements of every contribution. The
  scope's own appends are lifted and combined at once.
- **A fork of the scope** writes through an instance of its own, which
  publishes to the scope; its view of every fold is the scope's.
- **A kernel's view.** A kernel built under the scope whose program has
  an input named as a fold's value (`extern total: f64`, `seen :=
  total`) reads its own instance's value there, its subtree's so far:
  the binder binds that input to the instance's cell rather than to the
  scope's output. A fork of such a kernel has an instance of its own and
  reads the view of the kernel it was forked from.
- **A sub-kernel opts out by declaring its own `xs`:** it and the
  kernels under it write that one.

**The monoid form.** A fold over a distributed stream is written as a
lift, a combine and an identity:

- `map:` lifts one element to an accumulator, or is absent when the
  element is the accumulator (`f64_add(_, _)` over `f64`);
- the step combines two accumulators of one type;
- `init` is the accumulator of no element, which the combine leaves the
  other as it is beside.

The build compiles the step a second time as the **combine**, a fold
of the step over the leaves of one accumulator (hidden lists
`__dist_<k>_<j>` the cell passes it), and refuses a step that does not
combine two accumulators of the type it answers (so `welford_step`,
`ewma_step`). Also refused: `last:` and `unstep:`, `split:` and `keep:`
on a fold over it (§14), a zip of it with another stream, `keep:` on the
stream, and `distributed: true` on a stream that is not `shared`.

**The standard library's** lifts and combines (`reducers.polydat`):
`welford_of` with `welford_merge`, `kahan_of` with `kahan_merge`, and
`extremum_of` with `min_merge` and `max_merge`, each leaving the other
accumulator exactly as it is beside the accumulator of no sample.

**Documented, not refused.** A median and a quantile do not combine,
so they do not distribute. A float combine rounds, so the last bits of
a distributed float depend on the order in which the accumulators met,
which no distributed stream fixes; a combine that is not commutative
and associative answers per that order. polydat checks neither.

### 3.13 Fibers: the default case

**The primary worked example is the nmbrs shape.**

```text
// the scope kernel's program
shared xs: stream(f64, distributed: true) := []
total := fold(for x in xs, f64_add(_, _), 0.0)
w     := fold(for x in xs, welford_merge, welford_init(), map: welford_of(x))
stop  := total > 1.0e6
```

1. The host makes N fiber kernels as forks of the scope kernel, each
   with an empty outbox.
2. Per op, it builds children with `instantiate_under` under those.
3. Each fiber appends to `xs` on its own kernel, so per-element work
   touches only that kernel's lines (`kernel/lines.rs`).
4. Each fiber publishes at `commit_write_throughs` and at drop.
5. A long-lived activation-scope fork pulls `stop`. Its read sees the
   cell's revision move and applies any pending contributions, under
   the lock, once.
6. The owner calls `end_stream("xs")` at its scope's exit. A fiber
   dropped after that has its contribution counted in
   `stream_dropped(xs)`.

**Per fiber:**

- the kernel's own state;
- the kept columns and the carries' states, in `Lines`;
- the outbox.

**Shared:**

- the cell (an `Arc`, a mutex over the state and the inbox, the
  revision and the intent bit);
- the immutable definitions.

**Cost:**

- per element: the fiber's own lines only;
- per commit: one lock and one apply;
- per read: the revision check.

**Tests on real threads** (`std::thread::scope`, as in
`tests/scope_trees.rs` and `tests/broadcast_cells.rs`):

- exact results for integer commutative folds under any interleaving;
- exactly-once delivery (applied contributions equal non-empty
  publishes);
- atomic failure;
- repeated runs in the `ci` profile.

### 3.14 What is new in the grammar

The target was one new type word and named arguments. That is what
remains:

| New | Kind | Why no existing form serves |
|---|---|---|
| `stream(T, keep: N)` | one type form; `stream` is a type word only where a type is written and `(` follows, as `fn` is | A stream is not a list: it is written by appending and its fold source is its history (§3.2), so no existing type can carry it. A type form is the least surface that names one. |
| `keep:` | named argument, of the stream type and of `fold` | retention must be known when the program is built (§4.1); a named argument is existing call syntax |
| `split:`, `last:`, `unstep:` | named arguments of `fold` | existing call syntax |
| `stream_count`, `stream_open`, `stream_ended` | intrinsics, called as functions | They take a stream by name, as `fold` takes its source, so they are not library nodes: a node has fixed port types, hence the `vec_len_f64` suffix convention. The `stream_` prefix follows the `vec_` family's prefix convention (library_catalog.md). |
| the short form of a function argument (`map: s.rate`, `split: x < 0.5`) | a meaning for an expression that is already grammatical | no token; an expression there was refused before (decision 6, confirmed) |
| `false`/`true` as a split | a meaning for a literal | no token |
| `distributed: true` | named argument of the stream type | makes the stream and its folds inherited by sub-kernels (§3.12) |
| `shared x: stream(…) := []` | the typed `shared` form, with `[]` meaning the empty history | no token (§3.11.1) |
| a child binding named as a parent's shared stream | the form a child writes a scope's `shared` name with, applied to a stream: its segmented fold feeds the stream | no token (§3.11.6) |

The only production added is the stream type's:

```text
type := … | "stream" "(" type { "," ( "keep" | "distributed" ) ":" const-expr } ")"
```

There is no new statement, no new keyword (hard or soft), and no
keyword value. Every other piece is a meaning given to an existing
form.

## 4. Windows: retention, cuts, and their bounds

### 4.1 What a stream keeps

| Reader | What is retained | Bound |
|---|---|---|
| a growing carry | its accumulator | the accumulator's leaves |
| a segmented carry | its accumulator, `prev`, `first`, `n` | the accumulator plus two elements |
| `last: N`, with or without `unstep` | the last `N` elements, in the stream's kept elements | `N ≤ keep`, refused at build otherwise |
| the list read (`rates`, `samples.rate`) | the last `keep` elements | `keep × element size` |
| a product stream | its last `keep` products | `keep × accumulator size` |

- The stream keeps one buffer per member. The memory bound is
  `keep × Σ member widths` for the stream, plus each carry's state. It
  is fixed when the program is built.
- An append past `keep` evicts the oldest elements. Nothing that a
  carry needs is evicted: a carry needs at most its last `N`, and the
  build refuses `N > keep`. So the bound is never exceeded. It is a
  bound on what can be read as a list, not a loss.
- The kept columns are `Vec`s of capacity `2 × keep`. An append writes
  at the end, and when the end reaches the capacity the last `keep` are
  moved to the front. That is O(1) amortized per element, and the kept
  elements are always one contiguous slice, oldest first.

**Publishing the kept list.**

- The list slot is put at every append.
- On the closure tier, native and pure native, a list extern's value
  sits in a scratch entry of the state's own. The append writes the new
  list into that entry, reusing its storage, and the slot publishes the
  entry's pair (compiled_handles.md §3).
- On the interpreter the extern holds a `Value::VecF64(Vec<f64>)`,
  which the append rebuilds from the kept slice (O(`keep`) per append).

### 4.2 Cuts: the host names where the window starts

A window whose start is computed per pulse is a **cut of the kept
list**. It is an ordinary expression over the list wire, read-time and
pure. No new syntax is needed beyond the slicing that another change
adds this release (`vec_tail`, `x[lo..hi]`, `vec_last`; listed in
§10):

- **By count:** `w := vec_tail(rates, n)` is the last `n` elements.
- **By time:** `samples.rate[vec_count_below_i64(samples.ts, t)..]` is
  every element whose `ts ≥ t`. `vec_count_below_i64` exists today.

A fold over a cut is the ordinary `fold` over a list wire. It is
re-folded when the stream is appended to or the start changes, in
O(window), and is exact:

```text
w := vec_tail(rates, n)
m := mean_of(for r in w, map: to_f64(_))
```

The edge cases:

| Case | Result |
|---|---|
| A start past the newest element (`n = 0`, or `t` after the newest `ts`) | an empty window. The fold answers `init`; `mean_of` answers `None`. |
| A start that moves backwards | allowed. A cut holds no state, so the next read cuts again from the kept list. |
| A start older than the oldest kept element | the window is what the stream keeps, as `vec_tail` of more than the list holds answers the whole list, and as `stability_profile`'s windows answer "all of them when there are fewer" (library_catalog.md). The host sizes `keep` for the longest window it will name. |
| A `ts` member that is not in order | not refused. `ts` is data and the stream does not know which member is time. A time cut over unsorted timestamps answers what `vec_count_below_i64` answers. The host keeps `ts` in order, as `stability_profile` requires of its `timestamps`. |

## 5. Lifecycle

### 5.1 Initialization

`Kernel::init` leaves every stream's count and kept elements as they
are: "Inputs keep their values; only the consts change" (api.rs,
`Kernel::init`).

- A carry that reads no `const` is left as it is.
- A carry whose functions read a `const` or a state constant (§3.7) is
  restarted, because its constants may have changed. Its accumulator
  goes to `init` (which may itself read a `const`, and is evaluated
  then), and its segment state is cleared, with a half-open segment
  dropped. Its `pos` counts from 0 again. Each owned slot of it is put.

The build decides which carries read a constant, from the body
program's graph, as `FoldProgram::init_reads_tuple` decides what a
fold's initialization reads.

Making a kernel evaluates nothing (engines.md §3.1), and the
`StreamState` of a new kernel is empty: count 0, no kept element, every
carry at `init`.

### 5.2 `reset_inputs` and `reset_to_program`

- **`reset_inputs`** is "a put of each default, compared with nothing".
  For a stream, the default is the empty history. So `reset_inputs`
  empties every stream:
  - count 0;
  - no kept element;
  - every carry at `init`;
  - every half-open segment dropped, not closed (confirmed by the
    owner);
  - every product stream emptied;
  - every ended flag cleared, so every stream is open again (§3.10).

  It puts every owned slot. A half-open segment is dropped because a
  reset is the boundary "where values written for the last stretch must
  not leak into the next" (`Kernel::reset_inputs`). A host that wants
  the segment's product closes or ends the stream first.
- **`reset_to_program`** (and so `create_uninitialized` and
  `create_kernel`) gives the same empty state, as a new kernel has.

### 5.3 Fork

`fork` copies the stream state: the count, the kept elements, and each
carry's accumulator, `prev`, `first`, `n` and open segment.

- On the compiled engines `fork` is the core's `Clone`, and
  `Streams: Clone` deep-copies.
- On the interpreter, `fork_kernel` rebuilds from the program, so it
  copies `streams` explicitly, as it copies `Late` entries.
- `bodies` starts empty: `BodyKernels`' `Clone` is
  `Self::default()`, and it is a cache.
- The owned slots are inputs, so the fork's are copies of its own
  (compiled_handles.md §3: "its scratch entries and extern values are
  copies of its own"). This is what keeps single-writer scratch
  (jit_boundary.md S3).

A fork made mid-stream, or mid-segment, continues from the same state,
independently of the original. The next append to either advances only
that kernel. A fork shares no stream state, so no stream becomes shared
mutable state (composition_substrate.md L1).

### 5.4 Fibers, scopes, `for` bodies and cells

- **Fibers.** One stream state per kernel, and one kernel per fiber
  (runtime_model.md L1), so it is never shared. `polydat run --fibers`
  makes each fiber's kernel with `create_kernel`, so each fiber's
  streams start empty. The CLI appends to no stream: a program that
  declares one runs with it empty, and `run` says so once on stderr (a
  stream-input option for the CLI is §10).
- **Scope modules.** A scope module under a parent may declare its own
  streams. They belong to its kernel, and the host appends to the
  child kernel. A child that reads a parent's stream by name reads the
  parent's **kept list**, as any parent wire, through an extern the
  binder fills (polydat_grammar.md §4). A child's `fold` whose source is
  a parent's stream folds that kept list, as a fold over any list wire
  does (§14).
- **`for` bodies and tile projection bodies.** These are activated per
  tuple, and no host appends into an activation. So an extern of stream
  type there is refused at build. Reading the enclosing stream's kept
  list is allowed, and a fold over it folds the list.
- **Cells.** A host cannot attach a cell to an owned slot:
  `attach_shared_cell` refuses it (`SharedCellError::StreamOwned`), and
  the binder binds no cell of a scope around a kernel to a slot the
  kernel's own streams own, nor carries one past it. A `shared`
  stream's slots are bound to the cells of its own `StreamCell`
  (§3.11.2), which the binder attaches to the kernels under the scope as
  it attaches any `shared` register. `set_input` on a stream or an
  owned slot is `WriteError::Stream` with `StreamRefusal::OwnedSlot`,
  naming `append`.

### 5.5 The host surface

New `Kernel` methods. Each is implemented once in shared code, and each
engine provides only `streams_mut()` and `set_input_at`:

| Method | What it does |
|---|---|
| `append(&mut self, name: &str, elements: Value) -> Result<u64, WriteError>` | appends to a stream of one carrier. `elements` is a list of the element type, or one value of it. Returns the new count. |
| `append_columns(&mut self, name: &str, columns: &[(&str, Value)]) -> Result<u64, WriteError>` | appends to a record stream, one list per member |
| `append_streams(&mut self, batches: &[(&str, Value)]) -> Result<(), WriteError>` | appends to several streams as one write, all or nothing (§3.8) |
| `close_segment(&mut self, name: &str) -> Result<u64, WriteError>` | closes a product stream's open segment; returns the product stream's new count |
| `end_stream(&mut self, name: &str) -> Result<(), WriteError>` | ends an input stream, flushing down the cascade (§3.10) |
| `end_streams(&mut self) -> Result<(), WriteError>` | ends every input stream not yet ended, as one write; what `release_child` runs on the child (§3.10.2) |
| `stream_ref(&self, name: &str) -> Result<StreamRef, WriteError>` | a typed reference, resolved once |
| `append_at`, `append_columns_at`, `close_segment_at`, `end_stream_at` | the same writes, through a `StreamRef` |
| `streams(&self) -> Vec<StreamInfo>` | the streams, input and product: name, element type, `keep`, whether it is a product stream, whether it has ended |

`ScopeKernel::release_child` keeps its signature, and publishes the
released child's outboxes as its drop would (§3.10.2). No other
lifecycle method is added. `Kernel::streams` lists, after the kernel's
own streams, the `shared` input streams of the scopes around it that it
may append to, each with its count, its contributions applied and
failed, and its contributions discarded after its end.

`Assigner` and `Accessor` are not extended in this design (§10, §11).
Reading the products is an ordinary `pull` or `Accessor` read of their
wires.

## 6. Engines

### 6.1 What runs where

The transition is engine-independent Rust in `kernel/stream.rs`. It
calls one new function on `FoldProgram`, factored out of
`FoldProgram::fold`:

```text
pub(crate) fn advance(&self, acc: &mut [Value], elements: ElementBatch<'_>,
                      engine: Engine, bodies: &mut BodyKernels)
    -> Result<(), FoldFailure>
```

- `advance` folds `elements` into `acc` through the same body kernels,
  rounds, range loop and typed fallback that `fold` uses
  (`rounds_engine`, `fold_rounds`, `typed_tuples`).
- `fold` becomes `acc := init; advance(acc, all tuples)`, so the two
  cannot drift apart.
- A segmented carry calls `advance` per run of elements between
  splits. The split function is a body program of its own, compiled by
  the same `BodySource` carrier.
- `unstep` is a second `FoldProgram` over the same accumulator.

| Engine | The body runs on | Per element, Welford |
|---|---|---|
| Interpreter, cones off | the interpreter's typed fold | about 12,000 instructions |
| Interpreter, cones on | the interpreter's typed fold (a body folded in a cone runs its rounds) | about 12,000 |
| Closure tier | its raw closure rounds | about 1,400 |
| Native | the body's pure native rounds program | about 35 |
| Pure native | the body's pure native rounds program | about 35 |

The per-element figures are comprehension_forms.md §9.5.5's figures for
the Welford fold. They are to be measured for `advance` in step 9 of
§12.

**The fixed cost of one append**, on top of the per-element cost:

- decoding the batch;
- one typed write per owned slot (accumulator leaves, the count, the
  kept list per member);
- the kept-list publication of §4.1.

No step runs at an append. The reads that follow run what any extern
write makes them run.

### 6.2 Pure native

Pure native reads the owned slots as it reads any extern. A list extern
"costs pure native nothing per cycle that no step reads it in"
(engines.md §3.7). It refuses only what it refuses today:

- **A pull whose output depends on an owned slot that holds `None`**
  (engines.md §3.3, "an unset extern"). A carry whose accumulator has a
  member with no value puts `None` into every leaf (§7.1), so on pure
  native a read of it is refused. This is the same as for an extern
  cleared to `None`.
- **A transition that meets a `None` inside native code.** On pure
  native, `fold` "names the node that answered it" (§9.5.5). The
  append is refused with that message (§7.2).

### 6.3 A program with no stream pays nothing

- `streams` is `None` when the program declares no stream. No per-cycle
  path tests it:
  - `put_coordinates`, `set_input`, `pull`, `eval`, `read_set`, the
    step loops and native code are unchanged;
  - the only new branches are in `append`, `close_segment`,
    `reset_inputs` (one `if let Some`, once per reset, not per cycle),
    `fork` and `reset_to_program`.
- A carry adds no node to the graph. Its readers read externs, so a
  program with streams runs reads exactly as a program whose host
  `set_input`s the same values.
- Proof: `cargo +1.100.0 xtask perf-guard` shows no rung up. Its rungs
  (`ladder`, `conversions`) declare no stream, and the per-cycle code
  they run is unchanged. A `perf` rung over a stream program is added in
  step 9 of §12, which measures reads of a carried mean against reads of
  an extern that holds the same value.

## 7. Failure and `None`

### 7.1 `None`

A step receives what the map answers, `None` included, and decides for
itself what a missing sample means (§9.5.5). The stdlib's steps skip
it. A carry holds what `fold` would hold after the same elements:

- If a member has no value after an element, the fold's answer is
  `None` on every member, and every accumulator slot is put `None`.
- The carry's own state keeps the leaves as the step answered them.
  The next element's step receives them, as the next tuple's step does
  in `fold`.

A split function's `None` does not split (§3.4).

### 7.2 A failure partway through an advance

A step can fail partway through an advance: a node fails, or pure
native meets a `None`. The append is refused, and nothing is written:
no element, no carry state, no slot.

- The error is `WriteError::Advance { stream, fold, position, reason }`.
  `position` is the element's position in the stream, and `reason` is
  the message `fold` reports for the same failure, built by the same
  `enrich_panic`, so the node, its inputs and the fold's label match on
  every engine (engines.md §3.4).
- Transitions run on copies of the carry state, so a failure leaves
  the stream as it was before the append. The host may drop the batch,
  or append the elements before the failing one.
- The failure is reported at the write, not at a later read, because
  the write is where the transition runs. Deferring it would make a
  read fail for a write made earlier, possibly in another stretch after
  a `reset_inputs`.

### 7.3 Non-finite samples and out-of-order starts

- **A non-finite sample** is an `f64` and is appended as one. The step
  decides what it does. Welford answers `NaN` from then on in a growing
  carry, as `fold` over the same history does. A cut, or a re-anchored
  `last: N`, recovers once the sample leaves the window. A host that
  wants to exclude such samples filters them before the append, or maps
  them to `None` (`map: finite_or_none(_)`) so the stdlib's steps skip
  them.
- **A window start past the newest element, or moving backwards**: see
  §4.2.

## 8. Determinism and testing

### 8.1 The model

`tests/common/stream_model.rs` (new) is a Rust model of the
denotation. It holds, per stream:

- the history, as a `Vec` of elements since the reset;
- per carry, its state, computed by plain Rust: Welford, Kahan, count,
  min and max written out, and the segment rule of §3.4 with `prev`,
  `first`, `n` and `pos`;
- for `last: N` with `unstep`, the step, unstep and re-anchor sequence
  of §3.6.

The model also holds the cascade of §3.9: product streams, their
carries in the topological order, and the end of §3.10 with its ended
flags.

A test is a **script** of operations: `Append(batch)`,
`AppendStreams(batches)`, `Close(stream)`, `End(stream)`, `EndAll`,
`ResetInputs`, `Init`, `Fork` (the script continues on both, each
compared with its own model copy), `Pull(output)`, `Eval`,
`InvalidateAll`. The harness runs the script on every engine × every
provenance mode its engine has (`engines()` in `tests/fold.rs`), and
cones off/auto/force on the interpreter. It asserts at every `Pull`
that the kernel answers the model's value:

- bit for bit for growing carries, segments and cuts;
- the model's own operation sequence, bit for bit, for `unstep`.

### 8.2 The tests

| Test | What it holds |
|---|---|
| **Interleaving** | One sequence of appends and closes, run under four pull schedules (a pull after every write, two pulls after every write, a pull only at the end, a pull of an unrelated output between writes), answers the same values at the end, and at every common pull point. |
| **Carry equals fold** | A carry equals `fold(for x in xs, …)` over an extern holding the whole history, on the same engine, bit for bit (`f64::to_bits`), for every stdlib reducer. |
| **Segments** | Zero, one and several segments closed by one append, and the products in order. The trigger element opens the next segment. `stream_open`. The empty product stream before the first close, with `vec_last` answering `None`. Host closes with and without elements. A and B on one fold. |
| **Split as a function** | Each condition in the table of §3.4.1, in the short form and as a module (by name, by alias, as a function parameter of a library module, through `welford_segments`), answers the same products. |
| **Element kinds** | A, B and C on a record stream, a scalar stream (each carrier and `str`), and parallel streams. On parallel streams, appends one stream at a time and through `append_streams` answer the same, and `ZipBehind` is refused with nothing written. |
| **Cascades** | The phases-then-blocks example of §3.9.4 on each element kind. One append crossing several boundaries at both levels. A host close at level 1 propagating to level 2. Two consumers of one product stream. A `last:` carry over a product stream. A failure at level 2 refusing the whole write. The cycle refusal. |
| **End of stream** | Each script ends at each position: before any element, mid-segment, right after a data split, and right after a host close. Each runs through a two-level cascade and is checked against the model for the final products at both levels (none appended for an empty open segment), `stream_ended` at both levels, `Ended` refusals of an append, a close and a second end after it, `DerivedStream` on ending a product stream, and a `reset_inputs` that reopens. `release_child` delivers a child's final products to a parent's stream. |
| **Shared and distributed streams** | `tests/shared_streams.rs`, against the model `tests/common/stream_model.rs`. A shared stream read live by a fork, a fork of a fork and a kernel bound under the scope. Two and three writers (a fork, a bound child, a scope module) in every commit order, bit for bit. A writer dropped without a commit, applied by the next read on every engine, a read after a coordinate put included. A commit after the owner's end refused and a drop after it counted. A cascade in the scope over a writer's contribution, the scope's host close and its end. A failing contribution not applied, by a commit and by a read. `release_child`'s publish. A child declaring the name writes its own. The refusals. On real threads (`std::thread::scope`): integer sums exact under any interleaving, every non-empty publish applied exactly once, a reader's total that only grows, a Welford within reordering error, failing contributions applied atomically, a writer unwound by a panic delivering what it appended, and the fiber shape of §3.13. |
| **Short-form map** | On ordinary folds over ranges and lists, `map: to_f64(i)` equals `map: to_f64(_)` on every engine. |
| **Lifecycle** | Fork mid-segment, then divergent appends to each. `reset_inputs` drops a half-open segment. `init` leaves a carry that reads no constant and restarts one that does. `create_kernel` starts empty. |
| **Refusals** | Every refusal by its text: a stream in a `for` body, a fold over a parent's stream, `unstep` without `last:`, `keep:` without `split:`, `last: N` above `keep`, a step reading an extern or a per-cycle wire, a stream extern with a default, `set_input` on an owned slot, a cell bind, a close of an input stream, a cascade cycle. |
| **Failures** | A failing step mid-batch leaves the stream unchanged, with the same message on every engine. Pure native's `None` refusal. |
| **No cost** | `perf-guard`, and the per-cycle comparison of §6.3. |

### 8.3 Superfuzzer coverage

This is the owner's standing rule.

| Superfuzzer | What it gains |
|---|---|
| `fuzz_statement_syntax.rs` | A `STREAMS` group (a `dimensions()` entry and a `Plan` field). It holds forms that declare a stream (scalar and record, with and without `keep`), carries over it through each stdlib reducer, segmented carries with each split parameter and with `split: false`, two-level cascades, `last:` with and without `unstep:`, `stream_count`, `stream_open`, `stream_ended`, and cuts. Its harness appends a planned batch script before reading, and checks every engine against the interpreter, which is the oracle (jit_boundary.md S8), and the interpreter against the model where the form has one. |
| `superfuzz_stream_script` (new, in `tests/fuzz_stream_script.rs`) | Draws scripts (appends of planned lengths, closes, ends, resets, forks and pull schedules) over a fixed set of stream programs, against the model, on every engine and mode. This is where "however pulls interleave" is fuzzed. |
| `fuzz_for_syntax.rs` | Body kinds that read an enclosing stream's kept list, and refusal kinds for a stream extern in a body and a fold over the enclosing stream. |
| `fuzz_tile_syntax.rs` | `EXPRS` entries that read `stream_count(s)` and a kept list in a hole. |

## 9. Alternatives rejected

1. **The accumulator in a node's scratch, advanced when the step runs**
   (`ScratchBuf::State`, as `stability_profile`'s memo is kept).
   - A step runs when a read reaches it, not when a write happens. Two
     appends with no read between would fold only the second, and `Raw`
     reruns a step that `Push` skips. The value would depend on the pull
     count, which runtime_model.md §9.1 condition 1 forbids.
   - A `NodeState` clone is empty, so a fork would drop the accumulator.
2. **A node that holds the count, as `counter` does.** `counter` keeps
   its count in its node, "which every kernel of a program shares"
   (engines.md §3.1). That is program-wide, shared by fibers and by
   created kernels, and nondeterministic (`fft_analyze` the same). A
   carry must be per kernel and deterministic.
3. **The host writes each batch to an ordinary extern, and the fold
   advances by it when it runs.** Two writes before a read overwrite the
   first batch: "the later of two puts to one coordinate being the
   value it holds" (`Assigner::put_at`). Detecting a new batch would
   mean comparing values, which the write rule forbids.
4. **Advance lazily at the read, from a queue of pending elements the
   input holds.** It has the same values as advancing at the append (the
   transition reads no wire). But a growing carry that no read reaches
   would hold every element ever appended, so retention would be
   unbounded, and the brief asks that a growing fold cost nothing for
   it.
5. **Advance at the append, but expose the accumulator through a node
   that reads the stream state through a pointer in a slot.** This
   needs a new kit on every engine and a helper call from pure native
   code, plus a borrow into the state from a step. Owned extern slots
   reuse every engine's existing extern path and its currency, at no
   per-read cost.
6. **A `shared` register advanced by write-through** (`total :=
   u64_add(total, 5)`, scope_trees.rs). A register belongs to the scope
   that declares it, is shared by everything attached to it, and is
   advanced by a commit the host drives, not by a step of the program
   over each element. It is per scope tree, not per kernel, and
   cross-fiber by design.
7. **An inverse step under a computed window start.** With a start read
   at each read, the removals between two reads depend on when the
   reads happened: removing `x_3, x_4` then adding `x_9` rounds
   differently from adding `x_9` first. That is read-order-dependent in
   the last bits. Refused (§3.6). A computed start is a cut, exact and
   O(window).
8. **Window clauses in the comprehension** (`for x in rates last {n}`,
   `since {t}`). These add a parse surface to `for` for what slicing the
   kept list already says, and they would give a source two meanings
   (history or window) inside one construct. The cut is an expression
   over the list (§4.2), built from general facilities.
9. **A declaration of its own** (`stream rates: f64 keep 150`, and
   `stream phases := fold(…) keep 16` for product streams), as the
   first revision of this design had it.
   - It adds a statement kind, a soft keyword and a `keep` keyword for
     what an `extern` with a type form says: a typed input the host
     writes by name.
   - It makes a product stream a declaration, where its type follows
     from the fold.
   - Its one merit is that the places that handle externs need no test
     for a stream. That test is one `InputKind` match in each (§3.1).
     The owner judged the grammar cost the larger one.
   - Retention as a `keep` keyword is rejected for the same reason: it
     is a named argument, `keep:`, in the type form and in `fold`.
10. **Host advance as a put of a dedicated input** (an
    `extern close_rounds: u64` whose every put closes a segment). Under
    the write rule a put is a change whatever its value, so it would
    work. But it would make a value-less event look like a value,
    invite hosts to read it back, and need the binder and cells to
    leave it alone. A method says what it does.
11. **A split signature chosen by arity** (`(cur)`, `(prev, cur)`,
    `(acc, cur)`, …, filled by position). For a one-element clause
    `(prev, cur)` and `(acc, cur)` both have two open parameters, so the
    arity cannot tell them apart. Filling by name from one fixed set
    (§3.4.1) has no such collision, and it is the rule `fold` already
    applies to elements.
12. **A split with a state of its own** (`split: (step: s, init: i,
    test: t)`, a second accumulator beside the fold's). It is a second
    kind of carried state with its own lifecycle, for what the
    accumulator record already carries when the split reads `acc`
    (§3.4.1).
13. **`cur`/`prev` as the stream's element whatever the clause
    projects.** The split would then name things the clause does not
    bind. Under the one rule of §3.8 the split reads the clause's
    elements, so `for s in samples` with `map: s.rate` is how a
    condition on another member is written.
14. **`close: host`, a keyword value marking a host-closable fold.**
    Every product stream is closable (§3.5), so the mark says nothing,
    and `split: false` says "only the host closes" with a literal the
    language has.
15. **A stream type written as a prefixed word** (`stream_f64`, after
    the `vec_f64` family). There is no word for a stream of a record,
    and retention would need a separate place. The `fn(…)` shape takes
    any element type and a named argument.
16. **New lifecycle surface: `Kernel::finish`, a `Drop` hook that
    flushes, `merge_streams`** (the third revision of this design).
    polydat already has a scope's lifecycle in construction,
    `commit_write_throughs` and drop, which every host path has. A
    second set would give hosts two ways to end a child that could
    disagree. The extensions taken are the `Weak` handle in
    `ChildEntry`, so `release_child` can reach the child it releases,
    and the `Drop` of a writer's outbox, which publishes and computes
    nothing (§3.10.2, §3.11.5): a drop that ran steps could not report a
    failure and would run them during unwinding.
16a. **Contributions merged in a fixed lane order** (the same
    revision). The ordering cost buys nothing for commutative folds,
    which are the point at this level. The owner chose indeterminate
    order with exactly-once, atomic delivery (§3.11.3).
16b. **A running contribution from an open child**, replaced as it
    grows. A combine is not idempotent, so a replaced contribution
    would be counted twice. Committing the outbox and restarting it
    (§3.12.3) gives the same liveness with no double count.
17. **Flushing an empty open segment at the end as `init`.** This
    invents an interval the host never named (§3.10.1). A host close
    names one, so it appends `init`; an end does not.
18. **A product as "the latest only"**, or as a list output of the
    products one write closed. "The latest only" loses products when one
    write closes several. A per-write list makes the value depend on how
    the writes were batched. Two appends of one element each would show
    different lists than one append of two. A product stream with a
    count does not depend on batching, and is foldable.

## 10. Out of scope

| Item | Why it is left out |
|---|---|
| `where`, `order`, cartesians, and zips of a stream with a source that is not a stream | the split covers segmentation; a filter is a map to `None` |
| Elements that are lists or 128-bit values | — |
| Read-time memo extension of a cut's fold (folding only the new elements when the start did not move) | an optimization with no change of value |
| `Assigner` and `Accessor` methods for streams | — |
| A CLI option to append to a stream from a file | — |
| Streams bound to cells a host makes, siblings writing each other's streams, and a child's stream read by its parent other than through §3.11 | the parent-owned stream of §3.11 is the one cross-scope form |
| A deterministic order of contributions from several children | indeterminate by design (§3.11.3) |
| `vec_tail`, `vec_last`, slicing, computed list literals, `any_of` and `all_of` | owned by the parallel change this release; this design uses them and does not build them |

## 11. Decisions for the owner

The owner has decided the following:

- **Confirmed:** an empty host close appends `init` (§3.5);
  `reset_inputs` drops a half-open segment (§5.2); the short form of
  every function argument of `fold` holds for every `fold` (§3.4.1,
  §3.8).
- **Accepted as recommended** (items 4, 5, 7, 8, 10, 11, 13 and 14 of
  the first revision):
  - carries read constants, and `init` restarts those that read a
    `const`;
  - the split is filled by name from one set;
  - the trigger element opens the next segment;
  - a `None` split does not split;
  - `last: N` with `unstep` re-anchors every `N`;
  - a failing transition refuses the write;
  - parallel streams zip strictly (`ZipBehind`, `append_streams`);
  - no `Assigner` support yet.

What remains open, with this revision's recommendations:

| # | Decision | Recommendation | Why, and the alternative |
|---|---|---|---|
| 1 | Amend runtime_model.md §9.1 condition 2 so that, for a stream, "the same coordinates" reads "the same writes": a stream's value is its history. | Yes. | Without it no carried fold is admissible. |
| 2 | A stream is an `extern` of the type form `stream(T, keep: N)`. A product stream is a plain binding of a `fold` with `split:`, typed by inference. There is no new statement or keyword (§3.1, §3.14). | Yes. | The alternative is the first revision's declaration (§9.9). |
| 3 | A stream's name means its history as a fold's source and its kept list as a value. | Yes. | The alternative is an explicit `kept(rates)`. |
| 4 | Every product stream is host-closable; `split: false` is host-only. | Yes. | The alternative is a `close:` argument (§9.14). |
| 5 | The cascade runs within one write, in topological order, all levels or none (§3.9). | Yes. | — |
| 6 | An end flushes the open segment only if it holds an element, and propagates; an ended stream refuses writes until a reset (§3.10.1). | Yes. | The alternative appends `init` (§9.17). |
| 7 | Settled by the owner. The multi-kernel design hangs on construction, `commit_write_throughs`, fork and drop, which every host path has. There is one `publish`, triggered by commit and by a `Drop` that computes nothing (§3.10.2, §3.11.5). | — | — |
| 8 | Settled. A `shared` stream's state lives in its cell; every fork and descendant reads it live; a writing fork has an empty outbox; an `extern` stream is copied at a fork (§3.11.2). | — | — |
| 9 | Settled. Every attached kernel is a writer, with no registry (§3.11.2). | — | — |
| 10 | Settled. A stream ends when its owner ends it. A later publish is refused at commit and counted in `stream_dropped` at a drop (§3.11.4). | — | — |
| 11 | Settled. The order across writers is indeterminate; delivery is exactly once and atomic (§3.11.3). | — | — |

## 12. Implementation plan

Each step ends green on the full verify list. Steps 1 to 4 are usable
on their own.

1. **Grammar and AST.**
   - Parse the type form `stream(T, keep: N)` wherever a type is written
     (`polydat-grammar` type parser, beside `fn(…) -> T`; `PortType` or
     a `DeclaredType` wrapper as the type system's representation; the
     programmatic AST; projection).
   - Register `stream_count`, `stream_open` and `stream_ended` as
     intrinsics, and `split:`, `keep:`, `last:` and `unstep:` as named
     arguments of `fold` (`dsl/fold.rs`, `fold_params`).
   - Tests: round-trip projection, the parse refusals, and a name
     `stream` still binding (`stream := 1`, `stream(3)` as a call).
2. **The short form of a function argument** (confirmed).
   - Lower an expression over a fold's element names to a synthesized
     module body, for every function argument of every fold.
   - Tests: short form equals hole form on every engine; the refusal of
     an expression that reads no element.
3. **Stream inputs, no carry.**
   - Add `StreamDef`, the owned slots (kept lists, count, ended flag),
     `InputKind::Stream` and `InputKind::StreamOwned`, and
     `Streams`/`StreamState` on all four engines' states.
   - Add `append`, `append_columns`, `append_streams`, `end_stream`,
     `end_streams`, `stream_ref`, `streams`, the `WriteError` variants,
     and the `set_input`/cell refusals.
   - Update `reset_inputs`, `reset_to_program` and `fork`.
   - Tests: kept lists, `stream_count` and `stream_ended` after scripts,
     on every engine and mode, for scalar (each carrier and `str`) and
     record streams; fork; reset; refusals; the interleaving test over
     list reads.
4. **Growing carries.**
   - Factor `FoldProgram::advance` out of `fold`.
   - Lower a fold over a stream to a `CarryDef` and accumulator slots,
     with the constants check (§3.7), the restart at `init` (§5.1), and
     the scope and body refusals (§5.4).
   - Add the parallel-stream zip with `ZipBehind`.
   - Tests: carry equals fold, bit for bit, for every reducer and each
     element kind; the model scripts; failures (§7.2), pure native's
     `None`.
5. **Segments, cascades and ends (A, B, C, §3.9, §3.10).**
   - Add `split:` with its name set and the `bool` constants, compiled
     as a body program in both forms.
   - Infer a stream type for a fold with `split:`, with `keep:`.
   - Add `close_segment`, product streams, the topological cascade with
     its all-or-nothing commit, the cycle refusal, the end with flush
     and propagation, `stream_open` and `stream_ended`, module outputs
     of stream type, and the `*_segments` stdlib modules (§3.6.1).
   - Tests: §8.2 "Segments", "Split as a function", "Element kinds",
     "Cascades" and "End of stream"; the worked examples of §3.4, §3.5,
     §3.8.1 and §3.9.4; lifecycle mid-segment.
5a. **Shared streams (§3.11), on the existing hooks.** Built.
   - `StreamCell`: the state of the `shared` streams, their carries and
     products, the inbox, the constants, and the body kernels; its slot
     cells are `shared` registers, each linked back to it.
   - Accept `shared x: stream(…) := []`, and `stream_dropped`.
   - Resolve a writer's `append` to its own program's `shared` stream or
     to one of a scope around it, through the count's cell among the
     cells in its scope, into an outbox of its own.
   - Make `commit_write_throughs` publish each outbox as one
     contribution and apply the inbox, and the outbox's `Drop` publish
     it.
   - Make a read of a slot cell (`SharedCell::settle`, on the compiled
     engines' refresh and the interpreter's read of a cell-bound input)
     apply a marked inbox, and the declaring kernel's every write apply
     the inbox too.
   - The owner's end; `NotOwner` for any other kernel's end or close.
   - `release_child`: the `Weak` handle in `ChildEntry` and the publish.
   - Tests: §8.2 "Shared and distributed streams", on threads.
   - Docs:
     - scope_model.md §6: the stream cell, a commit's contribution;
     - subcontext_construction.md §3.1, §4.1 and §5: the stream
       write-through, `release_child`'s end flush, the commit;
     - cross_fiber_invalidation.md: the stream cell's revision path.
5b. **Distributed streams (§3.12).** Built, with the departures of §14.
   - Add `distributed: true`, and the inheritance in `finalize` (and at
     bind for program matter).
   - Add the monoid-form check, the outbox carry, and its close at
     commit, split and release.
   - Add `welford_of`, `welford_merge`, `kahan_of`, `kahan_merge`,
     `extremum_of`, `min_merge` and `max_merge` to `reducers.polydat`.
   - Tests: the three-level sum, the N-fiber sum and Welford (§3.13),
     the refusals, the lifecycle of §3.12.5, and the miri/repeat runs of
     §3.13.
6. **Sliding windows.**
   - Add `last:`, `unstep:` and re-anchoring, over input and product
     streams.
   - Add `welford_unstep`, `kahan_unstep` and `count_unstep` to
     `reducers.polydat` with their doc examples.
   - Tests: the model's sequence bit for bit, re-anchoring, `NaN`
     recovery, the refusals.
7. **Cuts.** No new code beyond the parallel change's slicing.
   - Tests and doc examples of §4.2 over kept lists, by count and by
     `ts`, including the edge cases.
8. **Superfuzzers** (§8.3): the `STREAMS` group (with forms of every
   element kind, both split forms and two-level cascades),
   `superfuzz_stream_script` (with ends), and the `for` and tile
   entries. Run at full budget in the background.
9. **Docs.**
   - polydat_grammar.md: §12 (an extern of stream type), §15 the type
     form, §21 the production.
   - comprehension_forms.md §9.5.5: "Carried folds", the named
     arguments, and the short form.
   - module_system.md §8: the short form passed to a function
     parameter, and stream-typed outputs.
   - type_system.md: the stream type.
   - evaluation_model.md: a "Stream inputs" section beside
     "External-Write Inputs", with the end.
   - runtime_model.md §9.1, with the amendment of decision 1.
   - engines.md §3.1 (an append, a close and an end are writes) and
     §3.2 (a state holds its streams).
   - subcontext_construction.md §4.1: `release_child` as the end of a child scope.
   - library_catalog.md "Reducers", and `nodes.md` regenerated
     (`NODES_REFERENCE=overwrite`).
   - `engine_parity.txt` if it moves.
   - embedding.md: appending, closing and ending.
   - Rows in `porting_to_0_19_0.md`. Part 3 lists the new capabilities.
     Part 2 lists that a function argument of `fold` with no hole that
     reads an element is now the short form, where it was refused, and
     that `stream(` in a type position is a type. No program that
     compiles today changes meaning, since `stream` was no type word.
10. **Measurements.**
    - Instructions per element of `advance` per engine (`perf stat -e
      instructions:u`, the difference of two batch lengths), per
      cascade level, and the fixed cost of one append.
    - Reads of a carried `mean_of` against reads of an extern holding
      the value.
    - `perf-guard` with no rung up. Record the figures in
      comprehension_forms.md §9.5.5, as its fold figures are.

## 13. The issue's rule, written with streams

The host appends one rate per 2 s step. The stream keeps 300 s of
them, which is the host's cut. The rule reads the window by count, as
the issue writes it:

```text
extern rates: stream(f64, keep: 150)
extern step_s: f64 = 2.0
extern round: f64 = 1000.0
extern margin: f64 = 0.05

settled(rates: vec_f64, step_s: f64, round: f64, margin: f64) -> (ok: bool) := {
    n  := clamp(ceil(round / (step_s * vec_last(rates))) as u64, 6, vec_len_f64(rates))
    p  := stability_profile(vec_tail(rates, n), [n], buckets: 6, margin: margin)
    ok := has_value(p.settled_scale)
}
ok := settled(rates, step_s, round, margin)       // `rates`, a value, is the kept list

// The window's aggregates, after the host's cut:
n      := clamp(ceil(round / (step_s * vec_last(rates))) as u64, 6, 150)
w      := vec_tail(rates, n)
m      := mean_of(for r in w, map: r)              // a cut: computed start, exact, O(n)
total  := sum_of(for r in rates, map: r)           // a carry: the whole history, O(1) per append
wm     := fold(for r in rates, welford_step, welford_init(),
               last: 150, unstep: welford_unstep).mean    // O(1) per append, re-anchored
s      := stability(w, margin, 6)                  // the windowed `stability` call
```

`settled` is the issue's own function, unchanged but for `vec_len_f64`.
The host's `extern rates: vec_f64` becomes `extern rates: stream(f64,
keep: 150)`, and the host appends one rate per pulse instead of
re-sending 150. `vec_last`, `vec_tail` and the computed `[n]` come from
the parallel change.

"A trailing window that holds at least `R` events", written as
segments rather than as a window:

```text
const r := round                                   // R, fixed at initialization
const dt := step_s
rounds_of_r := fold(for x in rates, kahan_step, kahan(0.0, 0.0),
                    split: acc.sum * dt >= r, keep: 8)
```

Each product covers the first run of rates whose events reach `R`.
`stream_count(rounds_of_r)` counts such runs, and a host that changes
`round` re-initializes, which restarts the carry (§5.1).

The same rule over timestamped samples, cut by time:

```text
type Sample := {ts: i64, rate: f64, phase: u64}
extern samples: stream(Sample, keep: 300)
extern since: i64 = 0
w := samples.rate[vec_count_below_i64(samples.ts, since)..]
p := stability_profile(samples.rate, [300000], unit: "ms", timestamps: samples.ts,
                       buckets: 6, margin: 0.05)
```

The worked examples are in these sections:

| Section | Examples |
|---|---|
| §3.4 | `phases` |
| §3.4.1 | `tens`, `bursts` |
| §3.5 | `rounds` |
| §3.6.1 | `welford_segments` |
| §3.8.1 | record, scalar and parallel streams, each with a data-triggered segment and a host close |
| §3.9.4 | the phases-then-blocks cascade on each kind |
| §3.10 | ends |

## 14. Where the build departs from this design

What 0.19.0 builds of §2 to §3.10, and how it differs from the text
above:

- **A clause over a stream of records** (`for s in samples`) is lowered
  to the zip of its members' columns, its elements named `s__m`, and the
  record is packed from them wherever a function reads it: the short
  form (`map: s.rate`), and a map, a step or a split written by name or
  as a partial application, which is the short form of its call on the
  record (`map: rate_of` is `map: rate_of(s)`). A map of one open
  parameter over a tuple clause takes `cur` when that parameter is named
  `cur` or is of a record type; any other is filled by the tuple's
  element names, as `fold` fills every function.
- **A split's function form** is filled by name from the split's set, as
  §3.4.1 says; a split that reads a `const` takes it at each write,
  pulled from the kernel, and makes the carry one that `Kernel::init`
  restarts.
- **A module output of a stream type** is written `stream(T)`, with no
  `keep:` (its stream keeps what its fold's `keep:` says), and is the
  module's one output, bound by one target. `keep:` and `last:` take a
  module parameter given a constant, as any integer the build knows.
- **The segmenting reducers** (§3.6.1) are `welford_segments`,
  `kahan_segments`, `count_segments`, `min_segments`, `max_segments`
  and `ewma_segments`: a minimum and a maximum are two modules over the
  one `Extremum` record, where §3.6.1 names one `extremum_segments`.
- **`StreamRef`** carries its program's identity
  (`ProgramId`), and an `_at` write through one
  resolved on a kernel of another program is refused when it is made
  (`StreamRefusal::OtherProgram`), not when it is compiled: the
  reference seal holds the other half, that no other reference stands
  for one and a host cannot make one (`tests/ui/reference_seal/`). The
  writes answer `()`, and `close_segment_at` the product stream's count.
- **The kept lists** are published in place on every engine, not
  through §4.1's scratch entry. Each kept column is a window of a buffer
  the stream owns, of capacity `4 × keep + 16`, whose positions are each
  written once (`kernel/stream/kept.rs`). An append writes past every
  written position, and the list a slot is put, and every list a
  carry's fold reads, is a view of the window (`SliceArc`), which keeps
  the buffer alive: nothing is copied, and a list a reader holds stays
  as it read it, whatever appends follow. When the buffer is full the
  window is copied into another, the full one is kept, and it is reused
  at the next fill once nothing holds a view of it, so a warm append
  allocates nothing. A position is claimed by a compare-and-swap before
  it is written, so a kernel and its fork, which share the window they
  were forked with, never write one position twice: the one that finds
  it taken copies its window first. A failed write puts the window back
  and never writes the positions it wrote again.
- **Per-element work.** A growing carry folds each batch through the
  fold's rounds or typed fold, as `fold` does. A sliding carry with an
  inverse, a segmented carry whose split reads `acc`, and a split run
  per element, each through a body kernel the stream state keeps, on the
  kernel's engine.
- **What a write keeps open.** Each carry keeps its body kernels, its
  rounds program and its split's kernel and ports, resolved at its first
  write (`FoldSession`, `CarryRun`), and the values of its filled
  arguments and split constants, pulled at the first write after the
  state was made or seeded; a write looks nothing up by name or hash. A
  carry whose comprehension is one clause or a strict zip of clauses,
  each reading one list by name (every carry the grammar builds), folds
  tuples made from the kept columns' views directly
  (`IndexedTuples::of_lists`), with no comprehension evaluated; any
  other is evaluated over the views. A write saves, to undo a failure,
  each stream's count and window and each carry's state when the write
  first reaches it, into storage kept from one write to the next.
- **A product with no value** (an accumulator with a member that has
  none) is kept in a product stream's lists as the type's zero, since a
  list holds no `None`, and a carry over the product stream folds that
  zero; `stream_open` reads the open segment as the fold answers it.
- **`Lines`.** The stream state is held in the state's cold part
  (`Externs`' boxed scope cells on the compiled engines, a field of the
  interpreter's kernel), not in `Lines`: no per-cycle path reads or
  writes it, so it shares no line a read touches.
- **Costs** (release build, `instructions:u`, the difference of two runs
  of `streams::measure_appends`, a stream keeping 16, on the
  interpreter, the closure tier, native and pure native, each figure
  with the test's own making of the host's list, about 800). A growing
  Welford carry costs about 10,900, 1,460, 330 and 330 per element in a
  batch of 1,000, and a sliding Welford with `unstep:` over 16 about
  37,800, 7,200, 3,100 and 3,100, each element its own step, inverse
  step and re-anchor; segments of 64 by `n` about 12,200, 2,800, 1,700
  and 1,600, the split run per element. An append of one element costs
  about 15,700, 7,400, 6,100 and 5,900 for the growing carry, 7,900 on
  native for the sliding one, 10,300 for the segments and 11,300 for
  segments with a carry over their products. Of the 6,100 on native,
  the fold of the element and its call are about 1,300, and the puts of
  the six slots the write reaches (the kept list, the count, the ended
  flag and three accumulator leaves), each the typed write any extern
  write makes, about 2,000; a write that reaches more slots (a product
  stream's lists, count and ended flag, put at every write by the write
  rule) costs about 330 per slot more. A stream that no fold reads costs
  about 2,800 per append. A program with no stream pays nothing:
  `xtask perf-guard` shows every rung unchanged.

What 0.19.0 builds of §3.10.2 and §3.11 (shared streams), and how it
differs from the text above:

- **Where the state lives.** The declaring kernel makes the stream cell
  when its program's streams are recorded (at build, or when a kernel
  is created from the program); the stream's slots, its carries' and
  their product streams' are `shared` registers whose cells the stream
  cell publishes, each linked back to it (`SharedCell::link_stream`).
  A kernel built under the scope finds the stream by the cell of its
  count, `__stream_count_<name>`, among the cells in its scope.
- **A child binding named as the scope's stream** (§3.11.6) is the
  child's own product stream, which the binder links to the scope's
  stream (`Feed`, `stream::bind_child`): the binding is not rewritten as
  a scalar write-through is (subcontext_construction.md §3.1). A kernel
  that feeds a stream does not carry the scope's stream past it, as any
  kernel that declares the name does not, so a kernel built under it
  reads its product stream and writes the scope's stream by neither
  host appends nor a fold of its own. A product with no value is
  contributed as the type's zero, as a product stream keeps it.
  `Kernel::init` restarting a feeding carry that reads a `const`, and
  `reset_inputs`, drop the open segment as they do for any carry: it is
  not contributed.
- **The engine a contribution runs on** is that of the kernel that made
  the cell, whichever kernel applies it, so a contribution answers the
  same whoever applies it.
- **Constants.** The cell takes the constants its carries read (their
  starts, filled arguments and split `const`s) from the declaring
  kernel, at the build and at each of its initializations; a
  contribution published before the declaring kernel gave them waits in
  the inbox. Only the declaring kernel's `Kernel::init` restarts a
  carry over a `shared` stream that reads a `const`.
- **A contribution a read applied and that fails** is counted
  (`StreamInfo::failed`), not raised by the read, which has no error to
  return; the commit that applies one returns it. The refusal names the
  stream, not the writer, which has no name.
- **The refusal after the end** is `WriteThroughError::Stream` holding
  `WriteError::Stream` with `StreamRefusal::Ended`, not a `StreamEnded`
  variant.
- **Only the declaring kernel** ends a `shared` stream or closes a
  segment of a product stream of it; a fork or a kernel built under the
  scope is refused (`StreamRefusal::NotOwner`).
- **`reset_inputs`** leaves a `shared` stream as it is, as it leaves
  every slot bound to a cell; `reset_to_program` and a kernel created
  from the program start a stream cell of their own.
- **A write through a `StreamRef`** checks the reference's program and
  then takes the path a write by the stream's name takes, resolving the
  name again, so that a `shared` stream's reference writes the cell on
  the declaring kernel and the outbox on a fork; a reference is made for
  a stream of the kernel's own program alone.
- **`ScopeKernel::commit_write_throughs`** commits the kernel whether or
  not its module has write-throughs, so a spawned child's appends are
  published by it.
- **Costs** (release build, `instructions:u`, the difference of two runs
  of `shared_streams::measure_shared`, on the interpreter, the closure
  tier, native and pure native, each a whole `pull` or write). A fork's
  clean read of a carry over a `shared` stream costs 541, 564, 564 and
  544 instructions, against 544, 564, 575 and 535 for a read of a plain
  `shared` register in the same program. In `streams::measure_appends`
  (a Welford carry, a stream keeping 16), the declaring kernel's append
  of one element (the lock, the inbox, the cascade, the slot cells'
  publication) costs about 15,400, 6,200, 5,000 and 5,000, and a
  writer's append of one element and its commit (the outbox's push, the
  publish and the apply, a second taking of the lock) about 17,300,
  8,200, 7,100 and 7,100. A fork's read after the declaring kernel's
  append costs about 1,600 more than the append alone, the refresh of
  the moved cells.

What 0.19.0 builds of §3.12 and §3.13 (distributed streams), and how it
differs from the text above:

- **No program matter is inherited.** A kernel built under the scope
  gets its instance at its binding, from the scope's definitions behind
  the cell's `Arc`; its program is not extended with the stream or the
  folds, so it reads its view only through an input named as a fold's
  value, and cannot call `stream_count(xs)`.
- **`split:` and `keep:` on a fold over a distributed stream are
  refused**, where §3.12 refused only a split reading `prev` or
  `first`: what a segment of elements no kernel holds together is, and
  when its products would go up, is not decided by this design, and is
  left for one that decides it.
- **A distributed stream keeps no element:** `keep:` on it is refused,
  and its kept list, read as a value, is always empty.
- **A kernel combines what the kernels under it sent at its own commit**,
  not at a read: its view lags its children's commits until then, and a
  drop sends what waited on unopened.
- **An instance takes the scope's constants when it is made** (at the
  binding, or at a fork's first append); a later `Kernel::init` of the
  scope that changes a `const` a fold reads does not reach instances
  already made.
- **A step written as an expression** (`step: acc + x`) is combined with
  the element named as the fold's one element, so it combines when its
  element is the accumulator; a record accumulator's step is a function.
- **Costs.** An instance's append runs the fold's lift and combine per
  element twice when the kernel has a view (its outbox's and its
  view's), once otherwise; a commit takes the parent's lock once, and
  at the scope applies one combine per fold.

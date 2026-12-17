---
type: specification
title: The for Construct
timestamp: 2026-09-27
description: "Comprehension producers and traversal scopes in the grammar: typing, compilation, one program per lexical position, affine activation, and cursor narrowing."
tags: [iteration, language, scopes]
---

# The for Construct

This document specifies the `for` construct: its grammar, its two
readings (a producer that binds a comprehension as a value, and a
traversal that runs a body once per tuple), how element names are typed,
how bodies compile, and the runtime that opens a traversal and runs its
body for each tuple on the host's chosen engine.

**Ownership:** Polydat owns the grammar, the compiled form, the activation
runtime, and the consumption surfaces defined here. Hosts own scheduling
policy, side effects, and any surface sugar over the canonical text form.

**Related specifications:**
[Comprehension Forms](comprehension_forms.md) (the algebra),
[Cursor Partitions](cursor_partitions.md) (partition values and `over`),
[Scope Model](scope_model.md) (activation, materialization, coordinates),
[Runtime Model](runtime_model.md) (the D-axioms),
[The Polydat Grammar](polydat_grammar.md) (productions this document extends),
[Engines](engines.md) (the engines an activation runs on).

## 1. Scope

A Polydat kernel is a pure function of its coordinates. The `for`
construct lets a program name a traversal over a comprehension and lets
the runtime run it: Polydat parses and evaluates the comprehension, binds
each tuple into a child scope, resolves every `over` clause, writes the
cursor slots, and positions each cycle. The host only schedules the work
and consumes the outputs.

The construct is one keyword, `for`, with two readings that share one
compiled form:

- **Producer.** `name := for ...` binds a comprehension as a value. The wire
  has type `Streamer`. Derived comprehensions compose on it.
- **Traversal.** `for ... { body }` with no l-value runs the body once per
  tuple, each time in a new child scope called an **activation** (§3.2).
  The comprehension's element names are wires inside the body.

A traversal is the producer's tuple stream with the body activated at each
tuple. Both readings are deterministic enumerations, so the D-axioms hold
across both.

## 2. Grammar

Extends [polydat_grammar.md §21](polydat_grammar.md#sec-productions).

```ebnf
statement      ::= ...existing...
                |  for_stmt

binding        ::= modifier* ident ":=" expr
                |  ...existing...

expr           ::= ...existing...
                |  for_expr

for_expr       ::= "for" comprehension_text

for_stmt       ::= "for" for_source "{" statement* "}"

for_source     ::= comprehension_text        (* inline comprehension *)
                |  ident                     (* a bound producer *)

comprehension_text ::= clause ("," clause)* ("where" predicate)? ("order" order_spec)?
                |  "[" ("for" comprehension_text ","?)+ "]" ("where" predicate)? ("order" order_spec)?   (* union *)
order_spec     ::= strategy ("/" int)?                          (* bare or terse *)
                |  strategy "(" (ident "=" value) ("," ident "=" value)* ")"   (* keyword; `seed=` for shuffle and lhs *)
clause         ::= ident "in" source
                |  "(" ident ("," ident)+ ")" "in" source
```

`comprehension_text` is the canonical text form accepted by the
comprehension parser. `source` is the comprehension's source surface:
literal lists, `lo..hi` ranges, generator calls such as
`partitions("*/4", n)` and `subdivide(p, n)`, a projection of the
enclosing scope such as a cursor's `rows.partitions` (§3.3), string
comprehensions, and continuous sources: a float range or a named measure such as
`normal(0, 1)`, optionally restricted with `on <interval>`
([Polydat Grammar](polydat_grammar.md) §16.2).
`predicate` and `strategy` are the algebra's. The grammar adds no new
source forms.

Examples:

```text
sweep := for k in 1..4, limit in 10,20,30 order halton/5
edges := for sweep where {k} == 1 || {k} == 3

for sweep {
    f := myfunc(k)
    g := otherfunc(limit, k)
}

for phase in load,verify, p in partitions("*/4", 1000000) {
    cursor rows = range(0, 1000000) over p
    row := mod_in(cycle, rows.cursor)
    stmt := select_str(str_eq(phase, "load"), load_stmt, verify_stmt)
}
```

The same forms as one compiled program, with a zip clause
(`(k, color) in …`) and a bracketed union under a keyword order:

```polydat compile
input cycle: u64
sweep := for k in 1..4, limit in 10, 20, 30 order halton/5
edges := for sweep where {k} == 1 || {k} == 3
for sweep {
    f := hash(k)
    g := u64_add(limit, k)
}
for edges {
    e := hash(k)
}
for phase in load, verify, p in partitions("*/4", 1000000) {
    cursor rows = range(0, 1000000) over p
    row := mod_in(cycle, rows.cursor)
    stmt := select_str(str_eq(phase, "load"), "L", "V")
}
for (k, color) in zip_cycle(1..5, ["red", "green"]) {
    z := hash(k)
}
for [for x in 1..3, for x in 7..9] order shuffle(seed=7) {
    u := hash(x)
}
```

`for` is a hard keyword. Programs cannot use it as an identifier, because
the comprehension parser already reserves it:

```text
for := 1    # `for := 1` at line 2, col 1: invalid for_each clause: ':= 1' (expected 'var in expr')
```

The lexer captures the comprehension text as one token: everything after
`for` up to whichever comes first of the end of the line at bracket depth
zero or a `{` at bracket depth zero, with string literals skipped whole.
A `{name}` coordinate reference inside a `where` predicate is part of the
text, since a block brace is never immediately followed by an identifier
and a closing brace. A traversal's `{` therefore opens on the same line
as its comprehension. The captured text is handed to the comprehension
parser unchanged, so the comprehension grammar is defined in one place.

## 3. Semantics

### 3.1 Producer

A `for` expression evaluates to a compiled comprehension. The binding is
`const`: the value is computed once, when the scope's kernel is
initialized, and never re-evaluated within that kernel's life. The wire type is `Streamer`. A `Streamer` holds the
comprehension AST after validation, as written, plus the metadata
the algebra computes: tuple shape, cardinality class, and index
addressability.

Derived forms apply the algebra's modifiers to a bound producer. They
begin with `for` like every other comprehension value, so every
comprehension is introduced by the same keyword and the lexer captures
its text the same way:

```text
base     := for k in 1..100, limit in 1..100
boundary := for base where {k} == 1 || {k} == 100
sampled  := for base order halton/50
```

A derivation is resolved at compile time against the producer bound
earlier in the same scope: its `where`s and `order`s, any number of
each in any order, are applied to the base producer's comprehension AST
in the order they are written, by the rule an inline comprehension's
are (`resolve_source` in `polydat-core/src/dsl/traversal.rs`,
`spec::apply_modifiers`), so `base where p where q` is one filter,
`(p) && (q)` ([Comprehension Forms](comprehension_forms.md) §7.2 F1),
and `base order lex where p` filters the order. Derivations therefore chain, a
derivation of a derivation is a comprehension like any other, and a
traversal over a derivation resolves its element names from the base. A
producer expression is comprehension text or a derivation. A bare
producer name alone (`x := for sweep`) is an error, since only a
traversal may name a producer without modifying it:

```text
x := for sweep    # `for sweep` at line 3, col 6: a producer expression needs comprehension text such as `k in 1..10`, or a derivation such as `sweep where {k} > 1` or `sweep order halton/5`
```

Producers, derivations of derivations, a source and a predicate that
read enclosing wires through `{name}`, and `streamer` called directly:

```polydat compile
input cycle: u64
extern total: u64 = 1000
extern limit: u64 = 50
base := for k in 1..100, limit in 1..100
boundary := for base where {k} == 1 || {k} == 100
sampled := for base order halton/50
corner := for boundary order lex
parts := for p in partitions("*/4", {total})
small := for k in 1..100 where {k} < {limit}
direct := streamer("k in 1..4")
for corner {
    f := hash(k)
}
for parts {
    n := cardinality(p)
}
```

Each derived wire is a distinct comprehension, and streams obtained from
them never share dispense state (the position of the next tuple to
produce). This is the independence contract in
[Comprehension Forms](comprehension_forms.md) §9.5.2, applied to wires.

**Realization.** `Streamer` uses the type system's extension type: the
wire's port type is `Ext` and its value is a reflected `StreamerValue`
whose type name is `Streamer`. It holds the text and the resolved
algebra AST and exposes `compiled`, `coordinate_stream`, `metadata`, and
`cardinality`. The compiler lowers `name := for ...` to
`const name := streamer("<payload>")`, where `streamer` is an ordinary
registered node whose payload is the resolved comprehension. Authors may
call `streamer` with comprehension text directly. No contract in this
document needs a dedicated port-type variant; the reflected type name is
the wire-level tag.

A producer's sources and predicates may reference wires of the enclosing
scope through the comprehension grammar's reference form, `{name}`, as in
`partitions("*/4", {total})` or `where {k} < {limit}`. The reference is
resolved against the enclosing kernel's current values when the
traversal is opened, so a host can change an extern and re-open the
traversal without recompiling. Every wire a source or predicate reads
is read at that moment, whatever its provenance: a coordinate input as
much as an extern, taken from the enclosing kernel's values when the
traversal opens, even where the body declares the same name. The tuple
set is materialized at open, so a later change to a referenced wire does
not affect a traversal that is already open; the next open reads the new
values. A name the enclosing scope has no wire for, and the
comprehension does not bind, is bound nowhere
([Comprehension Forms](comprehension_forms.md) §5 V3): a compile error
under `pragma strict` in the scope the statement is written in, and
otherwise a warning on the compile ledger, with the name read as None
when the traversal opens. The producer's
`StreamerValue` records the enclosing names its comprehension reads and
the scope has (`outer`); a stream has none of them, so `coordinate_stream` refuses the
comprehension, naming them. Under `pragma strict`, with no `limit` in
the scope:

```text
for k in 1..4 where {k} < {limit} {    # `for k in 1..4 where {k} < {limit}` at line 3, col 1: V3: `limit` read by predicate `{k} < {limit}` is bound neither by the comprehension nor by the scope it is evaluated in
```

### 3.2 Traversal

A `for` statement declares a traversal scope. The body is a statement list
compiled as a child program. For each tuple the comprehension dispenses,
the runtime creates one **activation**: a fresh kernel over the child
program, with the tuple's values bound to the body's inputs.

Inside the body:

- **Element names are wires.** Each comprehension variable is an input slot
  of kind `IterationExtern`, typed from the source. The full type plane is
  allowed: `u64`, `f64`, strings, booleans, `Ext` values such as
  `Partition`, and `Streamer` when a source yields comprehensions.
- **Every statement kind is allowed,** including cursors, `const`
  bindings, module calls, tiles, nested `for` statements, and nested
  producers.
- **Outer wires are visible** under the visibility rules in
  [Scope Model](scope_model.md) §5. The body is a child; the enclosing
  scope is its parent. Every outer wire the body references, and every
  outer wire the comprehension's own sources reference through `{name}`,
  becomes a **cascade extern** of the child program: an extern input,
  typed from the parent, whose value is copied from the parent when the
  traversal opens (§5.2). An outer `const` whose value is known when the
  program is built is not cascaded: the child declares it as that
  `const` (its expression, with the consts it reads inlined), so it is
  known when the body is built too, and a constant parameter in the body
  takes it (`const n := 1000` then `for k in 0..2 { x := shuffle(cycle,
  size: n) }`).
- **Modules are visible.** The body sees every module the parent had
  resolved when the body was lowered, the parent's own definitions
  included, on whichever engine the body compiles.
- **Outputs are the body's named bindings.** A host reads them by
  pulling from the activation's kernel.

A body with a known outer `const` in a constant parameter, a module of
the parent, a cascaded extern, a body `const`, a nested producer and a
tile:

```polydat compile
input cycle: u64
extern base: u64 = 7
const n := 1000
scale(x: u64) -> (y: u64) := {
    y := (x * 3)
}
for k in 0..2 {
    x := shuffle(cycle, size: n)
    y := scale(k)
    z := (base + k)
    const c := hash(k)
    inner := for j in 0..{k}
    tile line := "k=${k} z=${z}"
}
```

A traversal over a bound producer, `for sweep { ... }`, is identical to a
traversal over the producer's inline text. The body sees the producer's
element names. Traversing the same producer twice creates two independent
streams.

### 3.3 Typing of element names

Element types are determined at compile time from the source:

| Source form | Element type |
| --- | --- |
| Integer literal list or `lo..hi` range | `u64`; `i64` when a value is negative (`-1, 2`, `-2..1`) |
| Float literal list or continuous interval | `f64` |
| String literal list or string comprehension | `str` |
| Boolean literal list | `bool` |
| A bracketed list that is not all literals, `[{f}, 1.0]` or `[xs…, 3]` | The one type its elements have, each element typed as the expression it is (a name, bare or a whole placeholder, as its wire) and a spread element as the source it is; `dyn` when they differ |
| A set operator over lists, `concat(...)`, `take(xs, {n})` and the rest | The one type its lists' elements have, each list typed as the source it is (`concat`, `interleave`, `unique`, `intersect`, `subtract` over every argument; `reverse`, `take`, `skip`, `cycle` over the first); `dyn` when they differ |
| `partitions(...)`, `subdivide(...)` | `ext` carrying `Partition` |
| A cursor's partition list, `<cursor>.partitions` | `ext` carrying `Partition` |
| Any other projection as the whole source, `<cursor>.cursor.idx` | As a reference to the projection's wire: its own type for `u64`, `i64`, `f64` and `bool`, else `dyn` |
| A named generator call ([comprehension_forms.md](comprehension_forms.md) §3.1.3) | `u64` for `fib`, `fib_until`, `pow2`, `pow2_until`, and `binomial`; `f64` for the others |
| A range with computed bounds, `0..{n}`, `1..(2 * {k})` or `0.0..{f} step 0.5` | `f64` when a bound or the step is a float, else `i64` when one is a signed integer, else `u64`; a bound that is one name, bare or a whole placeholder, has its wire's type, and one that is an earlier clause's element has that element's type |
| One name of the enclosing scope, bare (`n`) or as a whole placeholder (`{n}`) | The wire's own type for `u64`, `i64`, `u128`, `i128`, `f64` and `bool`; `f64` for a float vector's lanes, `i64` for a signed integer vector's (`vec_i64`), `u64` for a `vec_u64`'s and `bool` for a `vec_bool`'s; `str` for a list of strings (`vec_str`), each string shared with the list; `json` for a `json` wire, each element of an array or the value whole; `dyn` for a string wire and a `dyn` wire |
| An element an earlier clause of the same comprehension binds, bare (`q in p`) or as a whole placeholder (`{p}`) | What a wire of the earlier element's type yields, by the row above: an `i64` element yields itself, a `json` element `json`, a string element's tokens `dyn`; an element of another type yields its own type |
| A composed name (`{a_{b}}`) and a name the scope does not have | `dyn` |
| A generator node call, or any other expression (`vec_slice(xs, 1, 3)`, `xs[1..3]`, `p.center`) | What a wire of the expression's type yields, by the row of one name above: a list's elements in its lane's wide scalar, a scalar itself, a string's tokens `dyn`; the expression's own type for any other (`ext`) |
| A generator expression naming a `Streamer` wire | `ext` (the probe's type) |

Every row of the table, clause by clause (`xs` is a `vec_f64`, `ys` a
`vec_i64`, `names` a `vec_str`, `ids` a `vec_u64`, `flags` a
`vec_bool`, `doc` a `json` array and `words` a string; the last
traversal's generator calls are a node, `hash_range`, and the
`Streamer` wire `grid`):

```polydat compile
input cycle: u64
extern n: u64 = 4
extern f: f64 = 2.5
extern words: str = "a b 3"
xs := [1.5, 2.5]
ys := [-1, 2]
names := ["x", "y"]
ids := [1, 2, 3]
flags := [true, false]
doc := str_to_json("[1, [2, 3]]")
a_4 := 10
grid := for g in 1..3
cursor rows = range(0, 100) over "*/4"
for a in 1..4, b in -2..1, c in -1, 2, d in 1.5, 2.5, e in x, y, g in true, false {
    v1 := hash(a)
}
for h in [{f}, 1.0], i in [xs..., 3], j in concat(1..3, 7..9), m in take(ys, {n}) {
    v2 := h
}
for p in partitions("*/4", 100), q in subdivide(p, 2), r in rows.partitions, o in rows.cursor.idx {
    v3 := cardinality(q)
}
for s in fib(8), t in 0..{n}, u in 0.0..{f} step 0.5 {
    v4 := (s + 1)
}
for w in n, x in {xs}, y in names, z in doc, tok in words, l in ids, fl in flags {
    v5 := w
}
for p in ys, q in p, r in 0..{p}, cn in {a_{n}} {
    v6 := q
}
for hr in hash_range(cycle, 10), st in grid {
    v7 := hr
}
```

A literal list's numbers are read by the expression lexer's rules
(`0x10`, `1K`, `5m`, `-1`; comprehension_forms.md §3.1.3), and the
element is the type the values take by the operator families
(polydat_grammar.md §6.2): an integer among floats widens the element
to `f64`, and the integer is bound as a float; a negative integer makes
the element `i64`, and each other integer is bound as that `i64`; a
`bool` among numbers is `0` or `1`; a negative integer beside one past
`i64::MAX`, and a list that mixes numbers and strings, are compile
errors. A string wire yields its tokens, each typed as it is read, a
number as a number and a word as a string (comprehension_forms.md
§3.1.3), so no one type holds them when the program is built. Its
element is `dyn` ([input_variance.md](input_variance.md)): the slot
takes whatever a token is, and a reader of another type converts, so
`add(s, 1)` adds to a token that is a number and `"<{s}>"` writes any
token. A composed name and a name the scope does not have yet are read
when the traversal opens, and are `dyn` for the same reason. A source
that names an element an earlier clause binds reads that element's value
in each tuple, not a wire of the enclosing scope, so it is typed from
the element, before the scope's wires and the probe are asked: in
`for p in xs, q in p` over an `i64` vector `xs`, `p` is an `i64`, which
has no iteration interior, so `q` is that `i64`, once per `p`; over a
`json` array of arrays, `q` is each inner element, a `json` value; and
in `q in 0..{p}` over an `f64` vector, `q` is an `f64`. A named generator call is typed
by its generator, whatever its arguments reference, so a call over a
wire (`fib({n})`) types as a call over constants does. Any other
generator call is typed by compiling a one-binding probe program, `__probe := <expr>`, with the
parent's library paths and module cache, and reading the binding's port
type; the same probe types projection sources in tiles. A placeholder
that is a whole operand is probed as the bare name it holds (`{i} + 1`
as `i + 1`), and each name the expression reads that the enclosing
scope has is an extern of the probe of that wire's type, so the source
is typed by the values it reads. The body is
type-checked against these types before any activation exists, so a
mismatch is reported once, at compile time, with the source span of the
offending clause.

<a id="sec-projection-sources"></a>
**A projection as a source.** A dotted name that is the whole source,
`p in rows.partitions`, reads the wire the name flattens to
(`rows__partitions`) in the scope the traversal opens in, as a bare
name reads its wire, and yields that value's iteration interior
([comprehension_forms.md](comprehension_forms.md) §3.1.2).

`<cursor>.partitions` is a wire of the scope that declares the cursor,
of type `ext`, carrying a `PartitionList`: the partitions the cursor's
`over` clause denotes against its extent, in the clause's order, which
is what `cursor_over_partitions_on` returns to a host for the same
cursor ([cursor_partitions.md](cursor_partitions.md) §7.2). A cursor
with no `over` clause has one partition, the whole of its extent,
`[0, extent)`. The wire is a node over the cursor's range bounds and
its `over` value, so it follows an extent or a spec the program
computes, and it is the same on all four engines. It is a wire like
any other: a binding reads it (`n := partition_count(rows.partitions)`),
another cursor is declared over it, and a `for` traverses it, one
activation per partition, each element a `Partition` a body cursor is
narrowed with:

```text
cursor rows = range(0, 1000000) over "*/4"

for p in rows.partitions {
    cursor part = range(0, 1000000) over p
    row := part.ordinal
}
```

As a compiled program, with a binding that reads the wire:

```polydat compile
input cycle: u64
cursor rows = range(0, 1000000) over "*/4"
n := partition_count(rows.partitions)
for p in rows.partitions {
    cursor part = range(0, 1000000) over p
    row := part.ordinal
}
```

The four activations walk `[0, 250000)`, `[250000, 500000)`,
`[500000, 750000)` and `[750000, 1000000)`, so every ordinal of `rows`
is visited once. A program that does not read the wire does not carry
its node.

Only a cursor over `range(start, end)` has the projection. An extending
cursor (`until_elapsed` and the rest) has an extent that grows as it
runs and no list to resolve, so `partitions` of one is a compile error:

```text
cursor rows = until_elapsed(10, 5)
for p in rows.partitions {    # `for p in rows.partitions` at line 3, col 1: source `rows.partitions`: cursor `rows` is an extending cursor, whose extent grows as it runs, so it has no partition list; `partitions` is a projection of a cursor over `range(start, end)`
```

A body reads a projection of a cursor the scope around it declares, in
its own expressions and in the sources of its nested traversals; the
wire cascades into the body like any other outer wire (§3.2). A body
that declares a cursor of the same name reads its own.

A projection the scope has no wire for is a compile error at the
statement that reads it, whether a `for` source or an expression, under
`pragma strict` or not. It is refused before V3 would refuse the name
its wire has, because a projection is of a declaration the scope has
or does not have, and the error says which:

```text
`for p in rows.partitions` at line 3, col 1: source `rows.partitions`: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`
`for p in rows.parts` at line 3, col 1: source `rows.parts`: cursor `rows` has no projection `parts`; its projections are `ordinal`, `partitions`, `cursor`, and `cursor` has the fields `idx`, `partition_count`, `start_pct`, `end_pct`, `start_ordinal` and `end_ordinal`
`rows.partitions` at line 2, col 6: `rows` is neither a record nor a cursor in this scope, so it has no `partitions`
```

Inside a body, a projection of a cursor the body does not declare is
looked for in the scopes around it, and the error names the scope the
cursor was found in, or says no scope around the body declares it. A
scope module built under a parent reads its parent's cursor projections
the same way, through the same cascade
([subcontext_construction.md](subcontext_construction.md) §2.5):

```text
`q.bogus` at line 5, col 12: cursor `q` of the scope `for x in 0..3` at line 4, col 1 opens in has no projection `bogus`; its projections are `ordinal`, `partitions`; a cursor declared `over` a partition also has `cursor`
`r.ordinal` at line 3, col 12: `r` is neither a record nor a cursor in this scope, so it has no `ordinal`, and no scope around it declares a cursor `r`
```

A source reads a cursor's projection only as the whole source. One
inside a source expression, `p in subdivide(rows.cursor, 2)`, is refused
with a message that says to bind it to a name first (`c := rows.cursor`)
and read the name:

```text
for p in subdivide(rows.cursor, 2) {    # `for p in subdivide(rows.cursor, 2)` at line 3, col 1: the projection `rows.cursor` of the cursor `rows` is read inside a source expression; a source reads a cursor's projection only as the whole source (`x in rows.cursor`), so bind it to a name first (`v := rows.cursor`) and read the name
```

<a id="sec-member-sources"></a>
**A record's member as a source.** A record's member is a wire of the
scope like any other (type_system.md §8.1), and a list-valued one is a
list source like any other list wire: `k in p.xs`, whole, and
`k in p.xs[1..]` or `k in vec_tail(p.xs, 3)`, inside a source
expression, in a `for` statement, a producer, a `fold`'s source and a
tile's `@for`, at the top of a program and in a body, where a member of
a record of the scope around the body reaches it under its dotted name
(type_system.md §8.5). The source reads the member's wire (`p__xs`) and
is typed as the row of one name in §3.3 says; a scalar member yields
itself, as a scalar wire does. The refusals of a member source say what
the base is:

```text
`for k in q.xs` at line 7, col 1: source `q.xs`: `q` is neither a record nor a cursor in this scope, so it has no `xs`
`for k in p.ys` at line 7, col 1: source `p.ys`: `p` has members `xs`, `n`, and no member `ys`
`for k in p.ys[1..]` at line 7, col 1: `p.ys`: `p` has members `xs`, `n`, and no member `ys`
`for k in p.n.z` at line 7, col 1: source `p.n.z`: `p.n` is a u64, not a record, so it has no member `z`
`for k in p.inner` at line 7, col 1: source `p.inner`: `p.inner` is a record, with members `a`, `b`, and a source reads a list or one value; read one of its members, such as `p.inner.a`
```

### 3.4 Cursors and cycles inside a traversal

A body may declare cursors. An `over <name>` clause may name an element of
the enclosing comprehension. At activation, Polydat resolves the `over`
value to a `Partition`, narrows the cursor to that interval (restricts
the ordinals it iterates to the partition's `[start, end)`), and records
that interval, the **slice**, on the activation.

A **cycle** is one evaluation position within an activation, written to
the body's implicit `cycle` input. The number of cycles an activation has
is:

- **A body with one or more cursors** iterates its narrowest cursor
  extent. Each ordinal in the slice is one cycle. The cursor's ordinal is
  written before each pull.
- **A body with no cursor** has exactly one cycle per activation. The
  tuple is the complete coordinate.

A cursor narrowed by an element, and a body with no cursor:

```polydat compile
input cycle: u64
for p in partitions("*/4", 1000) {
    cursor rows = range(0, 1000) over p
    row := mod_in(cycle, rows.cursor)
}
for phase in load, verify {
    once := str_eq(phase, "load")
}
```

A traversal therefore has a two-level coordinate: the tuple selects the
activation, and the cursor ordinal selects the cycle. Both are pure
functions of position, so any activation and any cycle can be
regenerated in isolation, and activations can be distributed across
fibers without coordination.

### 3.5 Nesting

A `for` statement inside a body declares a grandchild traversal. Its
comprehension may reference the parent tuple's elements, so
`for inner in subdivide(p, 4) { ... }` inside `for p in partitions(...)`
is the nested-partition form the cursor partition specification names.
The names a nested comprehension's sources and predicates read from a
scope outside the body it is written in cascade through that body, so
the nested traversal finds them when it opens from the activation.
Coordinate paths compose root-first, matching
[Scope Model](scope_model.md) §7. Here the innermost body reads `total`
from the program, two scopes out:

```polydat compile
input cycle: u64
extern total: u64 = 1000000
cursor rows = range(0, 1000000) over "*/4"
for p in rows.partitions {
    cursor part = range(0, 1000000) over p
    row := part.ordinal
    for inner in subdivide(p, 4) {
        cursor leaf = range(0, 1000000) over inner
        r := (leaf.ordinal + total)
    }
}
```

### 3.6 Consumption surfaces

Polydat offers a host three ways to consume a traversal, extending
[Comprehension Forms](comprehension_forms.md) §9.5:

```text
CoordinateStream        tuples only
ScopedKernelStream<K>   one bound kernel per tuple
TraversalStream         one Activation per tuple

Activation<K> {
    index:   u64                   // position in the dispense order
    coords:  Vec<(String, Value)>  // the tuple, in element order
    kernel:  K                     // a fresh kernel over the shared program
    cursor:  Option<CursorSlice>   // narrowed extent, if the body has one
}
```

`TraversalStream::advance` returns the next activation, or `None` after
the last. `Activation::cycle(i)` positions the activation's kernel at
cycle `i` under the rule in §3.4: it writes `i` to the `cycle` input and,
when the body has a cursor, the absolute ordinal `slice.start + i` to the
cursor's ordinal slot. It returns the kernel ready to pull.
`for_each_cycle(f)` calls `cycle(i)` for every cycle in order and passes
`i` and the kernel to `f`. A host that wants only tuples uses the first
surface; a host that wants to schedule work uses the third.

A `Streamer` wire pulled from a kernel exposes `compiled` and
`coordinate_stream`, so a host holding a compiled program can enumerate
any producer it names; every call returns a fresh stream with its own
dispense state.

### 3.7 Folding

A program folds a comprehension's tuples into one value with `fold`
([Comprehension Forms](comprehension_forms.md) §9.5.5): `fold(for i in
0..{n}, step, init, map: f)` is `step(…step(step(init, f(t0)), f(t1))…)`
over the tuples in the comprehension's order. It is the program's own
consumption surface, beside a host's three (§3.6), and differs from a
traversal in what it holds: nothing per tuple. The comprehension is
evaluated by position, the per-tuple body (the map, then the step) is
one body program, compiled once per engine as a traversal's body is
(§5.1), and one body kernel, which the evaluating state keeps, runs
every tuple. The standard library's reducers (`mean_of`, `variance_of`,
`sum_of`, `count_of`, `min_of`, `max_of`, `ewma_of`) are modules
written with it (library_catalog.md, "Reducers").

A `fold` over a bound producer and over an inline comprehension, a
module whose parameter has the comprehension type `for`
([Module System](module_system.md) §8.1), called with a producer and
with a derivation's text, and a library reducer:

```polydat compile
input cycle: u64
extern n: u64 = 8
sq(i: u64) -> (y: f64) := {
    y := to_f64((i * i))
}
total(source: for) -> (s: f64) := {
    s := fold(source, f64_add(_, _), 0.0, map: sq(i: _))
}
grid := for i in 0..{n}
a := fold(grid, f64_add(_, _), 0.0, map: sq(i: _))
b := fold(for i in [1, 2, 3], f64_add(_, _), 0.0, map: sq(i: _))
c := total(grid)
d := total(for i in 0..{n} where {i} > 2)
m := mean_of(for i in 0..{n}, map: sq(i: _))
```

## 4. Compilation

<a id="sec-placement"></a>
**Placement.** A `for` producer (`for_expr`) compiles only as the whole
value of a binding. A traversal (`for_stmt`) compiles in a program and
in a `for` body, and never in a module body.

| Form | Program | `for` body | Module body |
|---|---|---|---|
| Producer binding, `sweep := for k in 1..4` | yes | yes | yes |
| Producer nested in a larger expression | refused | refused | refused |
| Source of a `fold`, `fold(for k in 1..4, step, init)` | yes | yes | yes |
| Argument of a module's `for` parameter, `mean_of(for k in 1..4, map: f)` | yes | yes | yes |
| Traversal, `for k in 1..4 { … }` | yes | yes | refused |

Each accepted cell of the table (`spread` is the module body; the
`for sweep` body is the `for` body):

```polydat compile
input cycle: u64
sq(i: u64) -> (y: f64) := {
    y := to_f64((i * i))
}
spread(k: u64) -> (s: f64, m: f64) := {
    grid := for i in 0..{k}
    s := fold(grid, f64_add(_, _), 0.0, map: sq(i: _))
    m := mean_of(for i in 0..{k}, map: sq(i: _))
}
sweep := for k in 1..4
top := fold(for k in 1..4, f64_add(_, _), 0.0, map: sq(i: _))
mean := mean_of(for k in 1..4, map: sq(i: _))
for sweep {
    inner := for j in 0..{k}
    s := fold(for j in 0..{k}, f64_add(_, _), 0.0, map: sq(i: _))
    m := mean_of(inner, map: sq(i: _))
    (a, b) := spread(k)
    for j in 0..2 {
        z := (j + k)
    }
}
```

A comprehension that is the source of a `fold` (§3.7), or the argument
of a module parameter of the comprehension type `for`
([Module System](module_system.md) §8), is consumed where it is written
and needs no name. As a call's argument it ends at a comma that begins
no further clause (`, j in 0..3` goes on; `, step` ends it), so a list
source there is written in brackets, `k in [1, 2, 3]`. Any other
producer nested in a larger expression, such as another call's argument,
is refused with the message "a `for` producer compiles only as the whole
value of a binding":

```text
x := hash(
    for k in 1..4    # line 3, col 5: `for k in 1..4`: a `for` producer compiles only as the whole value of a binding (for_traversal.md §4)
)
x := hash(for k in 1..4)    # line 2, col 11: `for k in 1..4`: a `for` producer compiles only as the whole value of a binding (for_traversal.md §4)
```

As a call's argument the comprehension ends at the `)` that closes the
call, as it ends at a comma, so the one-line form is refused with the
same message. The strip step below rewrites a producer binding to a named `const` wire,
`const name := streamer("<payload>")`. Traversals, derivations, and
tiles reach the producer through that name. A `for` nested in a larger
expression has no binding to rewrite and no name to be reached by. A
module body's producer binding is rewritten the same way, under the
call's prefix.

A traversal is refused in a module body with the message "a `for`
traversal statement does not compile inside a module body":

```text
m(a: u64) -> (y: u64) := {
    for k in 1..4 {    # `for k in 1..4` inside module 'm': a `for` traversal statement does not compile inside a module body (for_traversal.md §4)
        z := hash(k)
    }
    y := a
}
```

A traversal is a child program that the parent stores by the `for` statement's
lexical position (§5.1). A module does not compile to a program of its
own: its statements splice into each caller's graph and its boundary
disappears ([Module System](module_system.md) §5). An inlined module
therefore has no program to hold the child, and one statement in its
body would be a separate position at every call.

1. **Parse.** `for_expr` produces `Expr::For(Box<ForSource>)`. `for_stmt`
   produces `Statement::For(ForStmt)`, where `source` is
   comprehension text parsed to the algebra, a producer reference, or a
   derivation.
2. **Strip.** The compiler removes every `for` statement from the parent
   file and rewrites every producer binding to
   `const name := streamer("<payload>")`, resolving derivations against
   the producers bound before them. The parent compiles without the
   bodies' wires.
3. **Source evaluation.** Every source the build can evaluate is
   evaluated once, here: a literal, a range, and a generator that reads
   no name or reads only `const`s whose values are known when the
   program is built ([Comprehension Forms](comprehension_forms.md)
   §10.7.0, §10.7.7). A source that reads no name is then traversed as
   what it evaluated to. A source whose evaluation fails is the
   compile's error, in the words the traversal would have used, under
   the statement's head: `for p in to_i64(18446744073709551615) { … }`
   is refused with ``"`for p in to_i64(18446744073709551615)` at line 2,
   col 1: for_each clause 'p in to_i64(18446744073709551615)':
   'to_i64(18446744073709551615)' could not be computed at build:
   to_i64: value 18446744073709551615 exceeds i64::MAX …"``. The same
   holds for the source of a producer, a `fold`, a tile's `@for` at any
   depth, a derivation, and a comprehension in a module body or a `for`
   body, each under its own head. An integer range is evaluated by its
   bounds, never listed, so a range of any length costs its bounds. A
   source that reads a wire, an input, an extern, or an earlier
   element is evaluated when the traversal opens, as before, and fails
   there.
4. **Element typing.** Each clause source is typed per §3.3.
5. **Body compilation.** The body compiles to a child program exactly as
   a module body does, from a child file that declares an implicit
   `cycle` input, one `IterationExtern` per element, one cascade
   extern per outer wire the body or the comprehension references and
   the parent exposes, and one `const` per outer const it references
   whose value is known when the program is built. A body may not declare an input other than
   `cycle`. This happens once, at parent compile time, on the
   interpreter; the child program is stored on the parent program keyed
   by the `for` statement's lexical position, per §5.1.
6. **Body source.** Beside the interpreter's program the parent keeps the
   body as it lowered it (`BodySource` in `polydat-core/src/dsl/traversal.rs`): the
   child file, its source text, and the compiler settings the parent
   used, which are the source directory, the library paths, strictness,
   the diagnostic context label, the cursor limit, the pragma set with
   the body's own pragmas added
   ([polydat_grammar.md §14.1](polydat_grammar.md#sec-pragma-scoping)),
   and the parent's resolved modules. The body compiles on any other engine
   (the closure tier, native, or pure native) from this record, with the
   same settings, on the first request for that engine (§5.2).

The body's cursors compile as cursors do anywhere, allocating the `over`
slots. No node type exists for cursor narrowing; the runtime writes the
existing slots.

A body's compile error reports the `for` source text and the statement's
line and column, followed by the child compiler's diagnostic. Tile events
raised inside a body are recorded in the parent's compile log.

## 5. Runtime

### 5.1 One program per lexical position

A body's compiled program is determined by where the `for` body appears
in the program text, not by the tuples it runs for. The body's wiring,
types, lifecycle classification, fusion, and native code are the same for
every tuple, because a tuple only supplies values for input slots the
program already declares.

Polydat therefore compiles each `for` body exactly once per engine and
caches the program keyed on the body's lexical position. The cache key
is the position rather than the tuple because a body's program does not
depend on its coordinates.

A body is compiled once per engine and folded once. The interpreter's
program is built with the root on every engine, as the traversal's
record, and that build evaluates the body's compile-constant steps and
writes their values to the body's fold record. The program built for a
compiled engine at the first activation there takes those values from
the record: its compile-constant steps are seeded and marked current,
and none is run. A compile-constant side channel in a body therefore
fires once, when the root is built, on every engine
([engines.md](engines.md) §3.1). The record belongs to the body's
position, so a nested body that is lowered again when the body around
it is built for a compiled engine is not folded again either. A
`BodySource` a host builds a program from directly, with no
interpreter program first, is folded by whichever engine's program is
asked for first.

For nesting, this means a traversal of any depth compiles one program per
level:

```text
for p in partitions("*/4", 1000000) {            // program A, compiled once
    for tenant in 0..20 {                        // program B, compiled once
        for device in 0..50 {                    // program C, compiled once
            ...
        }
    }
}
```

Three programs exist for the life of the root program, however many
tuples the traversal dispenses. The 4 × 20 × 50 = 4000 innermost
activations share program C. Each activation is a fresh kernel over that
program with its own tuple bound.

A body whose node takes a tuple value in a constant parameter,
`for len in 1024, 4096, 1024 { x := shuffle(cycle, size: len) }`, is
one program too: the value is a state constant each activation sets
when it is initialized (polydat_grammar.md §8, engines.md §3.7). The
node's state is derived once per distinct value and shared, so the
second `1024` reuses the first's, and no activation compiles anything.

```polydat compile
input cycle: u64
for len in 1024, 4096, 1024 {
    x := shuffle(cycle, size: len)
}
for n in 4, 8 {
    lfsr := shuffle(cycle, size: n)
}
```

A host can verify this. Every program built for a tree (the root program
and its bodies at every depth) is recorded in the tree's `CompileLedger`,
obtained through `ledger()` on the kernel or the program, and
`program_count(program)` counts the root plus one program per body at
every depth. Two trees never share a ledger, whatever thread or process
runs them; a host that wants several trees on one ledger passes it in
`CompileOptions::ledger`.

### 5.2 Affine activation

Activation never compiles. It clones the program `Arc`, creates a nested
kernel over it, binds the tuple and the cascade externs, and narrows the
cursors. The first activation of a body on an engine pays that engine's
compilation once, which evaluates none of the body's compile-constant
steps (§5.1); every later activation costs the same constant, which
depends only on the size of the state. This is the affine property:
compile once, then a per-activation cost that is independent of how many
coordinates precede it.

A host may additionally reuse a live activation when it revisits the same
tuple under the same parent, for replay or for a second phase over the
same slice. That is a state-reuse policy, not a compilation concern, and
Polydat leaves it to the host. Correctness never depends on it; the
program cache in §5.1 is what Polydat guarantees.

**Engines.** Opening and activation work the same way on all four engines
(the interpreter, the closure tier, native, and pure native). Pure native
refuses a body containing a node that has neither a native lowering nor a
kit, as it refuses any such program (a node with a kit and no lowering
runs through its kit, engines.md §1); `activation_on` then returns an error naming the
engine.

The diagram below shows how a host opens a traversal and then runs its
body once per tuple and once per cycle.

![Flow of a traversal: traverse(index) copies the cascaded and referenced wire values and evaluates the comprehension to its tuples once; then, for each tuple, advance() gets the body program for the engine, creates a kernel, binds the tuple and cascade, and narrows the cursors; then, for each cycle, cycle(i) writes the cycle and cursor ordinal and the host pulls outputs](../diagrams/for_traversal-open-and-activate.png)

- **Opening a traversal.** `traverse(index)` is a method of the `Kernel`
  trait, so a kernel on any of the four engines opens the traversals its
  program declares. `index` selects among the program's top-level `for`
  statements, numbered from 0 in source order; a nested `for` belongs to
  its body's program and is opened from an activation of that body. An
  index with no traversal is an error that states how many the program
  declares. Opening works from the values the kernel holds at that
  moment. First it takes a **snapshot**, a copy of the current value of
  every cascaded wire and every wire a source or predicate reads and
  the comprehension does not bind, read through the trait (`pull` for a
  wire the parent computes, `input_value` for an input or extern). A
  name the parent has no wire for is bound nowhere, which the compile
  refused ([Comprehension Forms](comprehension_forms.md) §5 V3), so
  every such name the comprehension reads is captured. Then it
  evaluates the comprehension against that snapshot alone, through the
  evaluator's `Lookup` view: the captured names first, then the
  cascaded wires, over an empty scope
  (`NoScope`) charged to the body program's ledger, with a tuple's own
  elements resolved first as the tuple is built (`Layered` in
  `polydat-core/src/kernel/interp.rs`). Opening builds no kernel state
  for the body, and it needs no kernel of the engine that opened it. `traverse` returns a
  `TraversalStream` holding the tuples, the snapshot, and the opening
  kernel's engine.
- **Running the body for one tuple.**
  `TraversalStream::activation_on(index, engine)` returns the activation
  for tuple `index` on `engine`, without moving the dispense position.
  It compiles the body for that engine once, on the first request, from
  the `BodySource` through the same assembler all four engines use
  (`Traversal::program_on`), and every later activation on that engine
  shares the program, as interpreter activations share theirs: one
  program per engine per position. The activation is a new kernel
  created from that program and driven through the `Kernel` trait:
  elements and cascade externs are written by name through `set_input`,
  cursors are narrowed through one routine (§5.3), and it computes what
  the interpreter's activation computes. `activation(index)` is
  `activation_on` on the stream's engine, the engine of the kernel that
  opened the traversal. `advance()` returns `activation` at the dispense
  position and moves the position forward.
- **Nested traversals.** A body's own `for` statements are compiled with
  the body on every engine it compiles on and are opened from its
  activation, so every level of a nest (the root, the outer bodies, and
  the innermost body where the cycles run) runs on the engine the host
  chose.

**The cascade is a snapshot.** A cascaded wire enters the body as the
value it had when the traversal was opened, bound into the activation's
extern slot. A wire that changes on the parent after that does not change
inside the activations already opened, and re-opening the traversal sees
the new value. This holds for a `shared` wire as for any other: the body
receives the cell's value at open, not the cell. Cells the body's own
`shared` bindings create follow [Scope Model](scope_model.md) §6 within
the activation.

**A state of its own.** An activation is a kernel state like any other,
created with `create_uninitialized`: it owns its inputs, its outputs, and
the storage behind them, and follows the provenance rules as if it were the
only state ([Runtime Model](runtime_model.md) R4). `activation_on`
initializes it after binding its tuple, the cascaded wires, and its
cursors, so every `const` in the body is evaluated once per activation from
that tuple, and a const whose expression fails makes `activation_on` fail,
naming the const. The body's program is a template: it is compiled without
initialization, and each activation bound from it is initialized. It does not read or
write the kernel that opened it except through the cells it attaches.

**Opening cost.** Opening a traversal evaluates every source of its
comprehension, so every source error the build could not find (§4, step
3) surfaces at open; a source that reads no name was evaluated when the
program was built and is held as its values or its range. Opening holds the
tuples by position rather than as a list (`runtime::evaluate_indexed`).
Each activation computes its own tuple from its position, so `len`,
`seek`, and `activation(i)` cost the same at any index. A node with a
closed form over its operands holds only those operands; a node without
one holds its tuples. The table gives, for each shape, the work done at
open, the memory held after open, and the work each activation does to
compute its tuple. In it, `n` is the order's truncation, `dim` the
number of lattice axes, and the index space the product of the input's
axis sizes.

| Shape | Open | Held | Per activation |
|---|---|---|---|
| clause over an integer range | O(1) | its bounds | O(1) |
| clause over a literal list or generator | the source's evaluation | its values | O(1) |
| independent cartesian | each axis evaluated once | its axes | O(axes) |
| dependent cartesian (a source references an earlier axis) | the full product | its tuples | O(1) |
| zip (any mode) and union | its operands | its operands | O(operands) |
| filter | a scan of its input | the survivors | O(1) |
| order `halton/n`, `sobol/n`, `shuffle/n` | O(n) | n positions | the input's per-activation cost |
| order `lhs/n` | O(n · dim) | n positions | the same |
| order `diagonal/n`, `antidiagonal/n` | O(n) walk of the diagonals | n positions | the same |
| order `extrema/k` | ranking of the whole index space | the positions of the first k strata | the same |
| order `shells/n` | ranking of the whole index space | the first n positions | the same |
| order `lex/n`, `reverse_lex/n` | O(1) | its bounds | the same |
| order over a continuous or hybrid space | n samples | the n sampled tuples | O(1) |
| non-`lex` order over a filter | a scan of the filter's input, then the ranking of its survivors | the filter's input and the kept survivors' positions | the input's per-activation cost |

Extrema and Shells hold the whole index space only while they rank it;
the order then keeps the selected positions. A cycle zip with an empty
operand has no tuples ([Comprehension Forms](comprehension_forms.md)
§3.3), including an operand that is empty only once evaluated, such as
a filter that keeps nothing.

Ranges and literal lists evaluate directly. A generator-call source such as
`partitions("*/4", {total})` evaluates through the constant-expression
path, which compiles a one-binding program for the expression text. That
path is cached by text, so the same source text compiles once per
process and every later open is compile-free. Filter predicates in the
comprehension grammar (`{name}` compared to a literal or another element
and joined by `&&`, `||`, `!`, or `in [...]`) evaluate directly against
each tuple with no kernel and no compilation. Only a predicate outside
that grammar takes the kernel path, which is likewise cached by
interpolated text. A source or predicate that does compile is charged
to the ledger of the tree that opened it, so a host can verify these
properties on the kernel it holds.

Hosts may also elide a traversal whose body adds no matter beyond its
parent. Elision is likewise host policy; the runtime provides the
program-identity hashes it needs.

### 5.3 Cursor narrowing

At activation, Polydat processes each cursor in the body through the
`Kernel` trait, so the steps are the same on all four engines:

1. With an `over` clause: resolve the compiled `over` expression on the
   activation kernel. Accept a string spec, a `Partition`, a
   `PartitionSpec`, or a `PartitionList` with exactly one element. A
   list that resolves to no partition, or to more than one, is an
   activation error; inside a traversal the list is bound with an
   enclosing `for p in ...` and the cursor declared `over p`.
2. Resolve against the cursor's extent as the cursor partition
   specification defines, honoring open-extent cursors, and narrow the
   cursor through `set_cursor`. The slice is the partition's positions
   after the start of the cursor's range.
3. Without an `over` clause: the slice is the cursor's full range, from
   its start (`cursor_range_on`): `range(500, 504)` walks 500 to 503.
4. Record the narrowest slice on the `Activation`. Each cycle writes the
   cursor's ordinal (`<cursor>__ordinal`) before the pull.

The resolution routines (`cursor_over_partitions_on`, `cursor_range_on`, `cursor_extent_on`)
are in `iteration::cursor_partition`; the `polydat` binary resolves its
cursors with `cursor_over_partitions_on` and narrows them with `set_cursor`
at fiber setup.

### 5.4 Fibers

Activations are independent. A host may hand consecutive activations to
different fibers, or partition the traversal's index space and give each
fiber a range of tuple indices. Because every strategy is a decidable
permutation, a fiber can seek to its tuple index without dispensing the
tuples before it. Polydat provides `TraversalStream::seek(index)` and
random-access `activation(index)` for this.

## 6. Axioms

- **T1, Traversal determinism.** For a fixed program and parent state, the
  sequence of tuples and the state of every activation at every cycle is
  the same on every run, on every host, and on all four engines. Follows
  from D1 and D4 in the runtime model and from the strategy determinism
  in the algebra.
- **T2, Cost bound.** The work of a full traversal is bounded by the tuple
  cardinality times the per-activation cone cost from D3, plus a constant
  activation cost. Nothing in a traversal is unbounded unless a cursor or
  a comprehension source is declared unbounded.
- **T3, Purity of the construct.** `for` introduces no mutation and no
  ordering dependence between activations. Side effects in a body are
  governed by D2 exactly as in any other kernel.
- **T4, No control flow inside a cycle.** A body is a scope, not a loop
  body. A cycle remains a pure pull. `for` cannot appear inside an
  expression that varies per cycle.

## 7. Boundaries

Not specified here, and deliberately left to hosts:

- when to create activations, how many to keep live, and how to schedule
  them across threads;
- any YAML or command-line sugar over the canonical text form;
- stop conditions, rate control, and metrics;
- side-effect sinks.

Not supported, and reported as compile errors rather than silently
accepted:

- a body that declares an `input` other than `cycle`;
- a projection the scope has no wire for, as a source or in an
  expression: one of a name that is neither a record nor a cursor, `partitions` of an
  extending cursor, or a field the cursor does not have
  ([§3.3](#sec-projection-sources));
- a cursor's projection read inside a source expression rather than as the whole
  source;
- `over` naming a wire whose type at compile time is neither a string,
  which is read as a spec, nor an extension value, which carries a
  `Partition`. A string that is not a valid spec is reported when the
  traversal activates and the spec is parsed.

The first and the last, as the compiler reports them:

```text
for k in 0..2 {    # `for k in 0..2` at line 2, col 1: a traversal body cannot declare input 'other'; only `cycle` is a coordinate inside a body, and the comprehension supplies the rest
    input other: u64
}
w := 1.5
for k in 0..2 {    # `for k in 0..2` at line 3, col 1: body failed to compile: cursor 'rows': `over` names a f64 wire; expected a spec string or a partition-typed value
    cursor rows = range(0, 100) over w
}
```

## 8. Worked example

A toy test definition
([`examples/toy_test_definition.polydat`](../../examples/toy_test_definition.polydat)
is the full form, with a tile for the document):

```text
extern base_epoch_ms: u64 = 1700000000000

const dataset := "iot-readings-toy"
const schema_stmt := "CREATE TABLE toy.readings (...)"

reading_model(seed: u64) -> (temp_c: f64, humidity: f64, status: str) := {
    temp_c   := normal_sample(input: seed, mean: 21.5, stddev: 2.0)
    humidity := uniform_sample(input: hash(seed), min: 30.0, max: 70.0)
    status   := weighted_strings(hash(hash(seed)), "ok:0.97;degraded:0.02;error:0.01")
}

flow := for phase in load,verify, interval_ms in 1000,60000, p in partitions("*/4", 1000000)

for flow {
    cursor rows = range(0, 1000000) over p
    row := mod_in(cycle, rows.cursor)
    (tenant, device, reading) := mixed_radix(row, 20, 50, 0)

    tenant_id  := hashed_id(input: tenant, bound: 1000000)
    device_key := interleave(tenant, device)
    device_id  := hashed_uuid(device_key)
    (temp_c, humidity, status) := reading_model(hash(interleave(device_key, reading)))
    ts := base_epoch_ms + reading * interval_ms

    load_stmt   := "INSERT INTO toy.readings (...) VALUES ({tenant_id}, '{device_id}', {ts}, {temp_c}, {humidity}, '{status}')"
    verify_stmt := "expect temp_c = {temp_c}, humidity = {humidity}, status = '{status}'"
    stmt := select_str(str_eq(phase, "load"), load_stmt, verify_stmt)
}
```

The traversal has sixteen activations, one per tuple, and each iterates
its 250000-row slice. `phase`, `interval_ms`, and `p` are wires in the
body; `base_epoch_ms` is a cascade extern copied from the parent; and
`reading_model` is visible in the body because the parent defined it.
The complete host code that runs every cycle is:

```rust
let mut traversal = kernel.traverse(0)?;
while let Some(mut activation) = traversal.advance()? {
    activation.for_each_cycle(|_, kernel| execute(kernel.pull("stmt").as_str()));
}
```

The `polydat` binary is that host. Its optional behaviors are graph
transforms, not runtime decorators: a feature that needs to observe a
scope is expressed by inserting a node into that scope, where it has
ordinary wired access to everything the scope can see. Under traversal
the inserted binding goes inside the affected block, so every activation
includes it with the block's element names in scope.

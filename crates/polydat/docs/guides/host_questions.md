---
type: guide
title: Questions a host asks
description: "How values cross a scope boundary, answered by running a parent scope and a child bound under it: what a constant does, what a per-cycle value does, what a child holds when it is constructed, and what to carry across a boundary when a host needs a fact before the first cycle."
tags: [host, scopes]
---

# Questions a host asks

A host that builds scope trees asks the same few questions about how a
value gets from one scope to another. The scope model answers each of
them, and nothing has to be added to polydat to get the answer. This
guide gives each answer as two programs and what they print. The
programs are [examples/host_questions.rs](../../examples/host_questions.rs),
and the suite holds every block below to that example's output.

Read this before concluding that polydat lacks a way to carry
something between scopes. The full rules are in
[scope_model.md](../design/scope_model.md) §3 to §5 and
[wire_materialization.md](../design/wire_materialization.md).

The parent scope in every answer declares two constants and one value
computed per cycle:

```polydat
input cycle: u64
const buckets := 16
const table := "users"
slot := hash(cycle) % buckets
```

A child is another program, bound under the parent with
`polydat::kernel::bind_under`. It names what it takes from the parent
with `extern`, at the parent's type.

## How does a constant reach a child?

By value, when the child is bound, before the child's own constants are
initialized. A child that declares `extern buckets: u64` and
`extern table: str` holds both as soon as it exists:

```text
before any cycle, buckets holds: 16
before any cycle, table holds: users
label = users/16
```

The host reads what an input holds with `Kernel::input_value(name)`,
and its declared type with `Kernel::input_port_type(name)`. Nothing is
evaluated to answer either.

This is how every fact fixed at scope initialization travels down a
scope tree: a number, a string, a dataset handle from
`dataset_prebuffer`, a resolved record field, and the `forms` of a
dataset facet.

## How does a per-cycle value reach a child?

Through a cell the parent writes each time it computes the value. A
child that declares `extern slot: u64` has nothing in it until the
parent has been positioned and pulled:

```text
before any cycle, slot holds: nothing yet
cycle 7: parent slot = 7, child next = 8
cycle 8: parent slot = 6, child next = 7
```

So a per-cycle value is the wrong thing to ask a question of at
construction. It does not exist yet.

## What does a child know when it is constructed?

Its constants, and nothing computed per cycle. `Kernel::externs()`
lists a child's externs with their declared types, and
`input_value` says which of them hold a value. Under a parent that has
computed nothing yet:

```text
buckets: u64 holds: 16
slot: u64 holds: nothing yet
```

A child bound under a parent that has already pulled `slot` reads that
pull, which the parent's cell holds, on every engine: the value of
whichever cycle the parent last computed, not a fact of the scope.

## What if a host needs, at construction, a fact about a per-cycle value?

Carry the constant the value is made from across the boundary, and make
the value in the scope that uses it. The child below takes `buckets`,
which it holds at construction, and computes `slot` itself. It computes
what the parent computes:

```text
at construction, buckets holds: 16
cycle 7: parent slot = 7, child slot = 7
cycle 8: parent slot = 6, child slot = 6
```

The dataset types are this case exactly. A `fragment` is a per-cycle
value: one predicate or record, as structure. The `forms` it is made
from are a constant: every form the facet's records take, which a host
prepares statements from before the first cycle. A scope that binds a
fragment and must know its forms at construction takes the forms and
makes the fragment:

```polydat
input cycle: u64
extern forms: forms
filter := predicate_at(forms, cycle)
```

`Kernel::dataset_sources("filter")` then names the input `forms`, and
`Kernel::input_value("forms")` is the parent's forms: the same shared
value, on every engine, before any cycle. A scope that instead declares
`extern filter: fragment` holds nothing at construction, and there is
nothing a host can learn from it then
(`polydat-core/tests/dataset_values.rs` holds all three cases to this).

A child may also declare the constant again. A dataset facet is
surveyed once per source and profile and shared, so
`const forms := predicate_forms(source)` in two scopes is one survey
and one value.

## What if a child declares a name its parent also declares?

The child owns the name over its own subtree. Its declaration is the
value there, and the parent's is untouched:

```text
child buckets = 4
parent buckets = 16
```

## Where the rules are

| Question | Read |
|---|---|
| Which inputs are constants, which vary per cycle, which a host writes | [scope_model.md](../design/scope_model.md) §3 |
| How a parent's value becomes a child's input, form by form | [scope_model.md](../design/scope_model.md) §4, [wire_materialization.md](../design/wire_materialization.md) "Materialization gradient" |
| Shadowing, and which scope owns a name | [scope_model.md](../design/scope_model.md) §5, [wire_materialization.md](../design/wire_materialization.md) "Local-authoritative shadow" |
| When a `const` is evaluated and what may depend on it | [evaluation_model.md](../design/evaluation_model.md) "Const Binding Contract" |
| Binding a child under a parent, on any engine | [native_scope_trees.md](../design/native_scope_trees.md) §5 and §6 |
| `extern`, `const`, `shared` and the type keywords | [polydat_grammar.md](../design/polydat_grammar.md) §12 and §15 |
| The dataset types `forms`, `fragment` and `admitted_rows` | [type_system.md](../design/type_system.md) §1.8 |
| What a host owns and what polydat owns | [embedding.md](embedding.md) |

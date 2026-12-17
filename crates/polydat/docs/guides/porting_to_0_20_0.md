---
type: guide
title: Porting to 0.20.0
timestamp: 2026-12-17
description: "The 0.20.0 release notes as a host reads them, covering every change since 0.19.0: a scope module built under a parent reads the parent's records as the parent does; what stops compiling and its fix, the behavior that changes quietly, the new capabilities and the known issues."
tags: [release, host]
---

# Porting to 0.20.0

This guide covers porting a host from polydat 0.19.0 to 0.20.0. The
changes in 0.19.0 are in [Porting to 0.19.0](porting_to_0_19_0.md).

## Part 1: what stops compiling

Nothing a 0.19.0 program or host wrote stops compiling.

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| A scope module that folds over a stream of records or a product stream of its parent (`fold(for x in phases, …)`) is refused with the refusal a fold over the parent's stream of one value gets ([carried_folds.md](../design/carried_folds.md) §5.4), naming a kept list to fold instead: ``its source reads `phases`, a stream of the scope around this one; … or name the kept list (`kept := phases.n`) and fold that``, where it was refused as a name nothing supplies (``V3: `phases` read by clause 'x' in `phases` is bound neither by the comprehension nor by the scope it is evaluated in``) | a host that matched the V3 text | fold in the parent and read the result, or name a kept list (`phases.mean`) and fold it |

## Part 3: new capabilities

- **A scope module reads a record of its parent as the parent reads
  it** ([subcontext_construction.md](../design/subcontext_construction.md)
  §2.5, [polydat_grammar.md](../design/polydat_grammar.md) §4 and §8.1,
  [type_system.md](../design/type_system.md) §8.5). A module built under
  a parent (`SubcontextBuilder::under` then `finalize` and
  `instantiate_under`, `PolydatMatter::build_under` from source or
  statements, `ScopeKernel::subcontext_builder` and `spawn`, an op
  template's result bindings, a child of a child) reads a parent's record
  in every form the parent reads one in: a member in a binding
  (`y := b.lo + 1`), a nested member (`deep.inner.a`), a member that is
  a list (`p.xs`, `p.xs[1]`, `p.xs[1..]`, `for x in p.xs`, a zip of
  members), a member's placeholder in a `where` predicate (`{b.lo}`) and
  a member in a source's bound (`0..b.hi`, `0..{b.hi}`), a member in a
  tile's hole and projection body, and the whole record where the
  language reads one (`step(b, x)` with a record parameter, a `fold`'s
  start, `c := b`). A `shared` or `const` record, a module's record
  output, a `stability_profile` result and a product stream's kept lists
  (`phases.mean`) are read alike. `y := b.lo + 1` was refused with
  ``` `b` is neither a record nor a cursor in this scope, so it has no `lo`, and no scope around it declares a cursor `b` ```,
  and `c := b` as a name declared nowhere. Only the members the module
  reads reach it, each through an extern of its dotted name typed as the
  parent has it, which the binder fills by value or through the cell as
  it fills a plain name, and a module that declares the record's name
  keeps its own. A member the record lacks is refused naming its
  members, in a binding and a placeholder alike:
  ``` `b.nosuch` at line 1, col 6: `b` has members `lo`, `hi`, and no member `nosuch` ```.
  `tests/parent_records.rs` checks each form against the same
  statements in the parent and against values computed in Rust, for
  every pair of engines and provenance modes and on every construction
  path.

## Part 4: known issues

- **A grandchild reads a grandparent's record by the members the middle
  scope reads.** A scope module knows a record of its parent by the
  members the parent reports, and a middle scope reports the members its
  own body reads, so a grandchild reads the record whole only through a
  middle scope that reads every member.

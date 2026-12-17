---
type: guide
title: Porting to 0.20.0
timestamp: 2026-12-17
description: "The 0.20.0 release notes as a host reads them, covering every change since 0.19.0: a scope module built under a parent reads the parent's records as the parent does, pure native answers a node's None where has_value or default_or reads it, and a shared cell read costs what it did before streams; what stops compiling and its fix, the behavior that changes quietly, the new capabilities and the known issues."
tags: [release, host]
---

# Porting to 0.20.0

This guide covers porting a host from polydat 0.19.0 to 0.20.0. The
changes in 0.19.0 are in [Porting to 0.19.0](porting_to_0_19_0.md).

## Part 1: what stops compiling

### In programs

Nothing.

### In Rust

Nothing.

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| A scope module that folds over a stream of records or a product stream of its parent (`fold(for x in phases, …)`) is refused with the refusal a fold over the parent's stream of one value gets ([carried_folds.md](../design/carried_folds.md) §5.4), naming a kept list to fold instead: ``its source reads `phases`, a stream of the scope around this one; … or name the kept list (`kept := phases.n`) and fold that``, where it was refused as a name nothing supplies (``V3: `phases` read by clause 'x' in `phases` is bound neither by the comprehension nor by the scope it is evaluated in``) | a host that matched the V3 text | fold in the parent and read the result, or name a kept list (`phases.mean`) and fold it |
| Pure native answers a node's `None` where `has_value`, or `default_or` as its value over one slot of an immediate, reads it, through any copies (a record's or a module's member), as every other engine does ([engines.md](../design/engines.md) §3.3, "Pure native and a node's `None`"). `has_value(stability_profile(…).settled_scale)` over a window that settles nowhere, or one too short for its buckets, is `false`, `default_or(10 / d, 99)` is `99` where `d` is 0, and `default_or(vec_at_i32(xs, i), -1)` is `-1` past the end, where each failed with ``… answered None on the pure native tier, which cannot carry a `None` …`` | a host that runs such a program on pure native, or a test that expected the failure | nothing; expect the value |
| On pure native a node's `None` that nothing reads fails nothing: a `stability_profile` bound inside a module whose `settled_*` members are never read answers its other members for a window that settles nowhere, where the run failed with ``stability_profile answered None on one of its outputs, and a compiled slot cannot carry a `None` for one output alone …`` | a host on pure native | nothing |
| On pure native the read of a listed output that copies one word of a node's `None` fails, naming the output, and no other read does: with `p := stability_profile(…)` at the top of a program, a pull of `p.settled_scale` where no scale settled fails with ``` `p.settled_scale` is None: stability_profile's `settled_scale` answered None, and the pure native tier cannot carry a `None` to a host: … ```, and a pull of `p.stable`, or of anything else that does not read it, is served, where every read that ran the profile failed. A `None` that a step other than `has_value` and `default_or` reads fails the run as before, now naming the member where it is `None` alone (``stability_profile's member `settled_scale` answered None on the pure native tier, …``) | a host on pure native that matched the old text | match the new text |
| A placeholder after a path's dot is no whole operand with whitespace between them, as without (`xs. {n}`, `xs . {n}` and `{xs} . {n}` read as `xs.{n}` and `{xs}.{n}` do, [comprehension_forms.md](../design/comprehension_forms.md) §3.1.5): a source that holds one is refused as the syntax error it is, ``cannot type generator `vec_tail(xs. {n})`: expected identifier, got `{` …``, where it was refused naming a wire the compiler made of the two names (``V3: `xs__n` read by clause 'x' in `vec_tail(xs. {n})` is bound neither by the comprehension nor by the scope it is evaluated in``). A predicate that holds one directly is refused as `xs.{n}` is, ``the predicate `{x} > xs. {n}` is no expression: …``, where it named a member `{n}` of `xs`, or of `.operand_1` for `{xs} . {n}`; one that holds it inside a call's argument is built by its first tuple, as `xs.{n}` there is, and refused then | a host that matched the old text | match the new text |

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

- **Issue #3's windowed stability rule on every engine.** The rule as
  the issue writes it, `ok := has_value(p.settled_scale)` over
  `p := stability_profile(vec_tail(rates, n), [n], buckets: 6, margin:
  margin)`, answers on the interpreter, the closure tier, native and pure
  native, in every provenance mode, for windows that settle, windows that
  settle nowhere and windows shorter than the buckets
  (`tests/windowed_rule.rs`, `examples/streams_windowed_rule.polydat`).
  Measured on the release build, in instructions per cycle on the
  interpreter, the closure tier, native and pure native, the rule over a
  steady window of 11 or 12 rates is 14,620, 7,476, 6,856 and 6,149,
  against 14,620, 7,476, 6,856 and 6,051 before; over a ramp that settles
  nowhere it is 14,468, 9,387, 8,599 and 6,495, and over 4 or 5 rates,
  too few for its buckets, 7,658, 6,468, 5,680 and 4,038, where pure
  native failed. A program with no node that may answer `None` is
  unchanged (864, 855, 550 and 492 for a chain of hashes).

## Part 4: known issues

- **A grandchild reads a grandparent's record by the members the middle
  scope reads.** A scope module knows a record of its parent by the
  members the parent reports, and a middle scope reports the members its
  own body reads, so a grandchild reads the record whole only through a
  middle scope that reads every member.

- **On pure native, a `None` that a step other than `has_value` and
  `default_or` reads still fails the run,** naming the node, and the read
  of a listed output that holds one fails naming the output. Pure native
  keeps no `None` to propagate; `native` answers `None` there as the
  interpreter does.
- **A fold's body, run as rounds on pure native, keeps the tier's old
  behavior:** a step's `None` there leaves the round, and the fold goes
  on over typed values on its own program, which on pure native fails
  naming the node.

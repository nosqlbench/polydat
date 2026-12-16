---
type: guide
title: Porting to 0.19.0
timestamp: 2026-12-16
description: "The 0.19.0 release notes as a host reads them, covering every change since 0.18.0: a list literal of values computed per cycle, the postfix index and slice of a list, a list's tail and last element, the any_of and all_of reducers, a zip over list wires and record members, stream inputs the host appends to with folds carried across appends, segments, sliding windows and the end of a stream, and a fold's function written as an expression; what stops compiling and its fix, the behavior that changes quietly, the new capabilities and the known issues."
tags: [release, host]
---

# Porting to 0.19.0

This guide covers porting a host from polydat 0.18.0 to 0.19.0. The
changes in 0.18.0 are in [Porting to 0.18.0](porting_to_0_18_0.md).

Issue #3 asked for a windowed stability rule written as a natural
expression over a window the host cuts, with general facilities and no
node of the rule's own. Its two forms now compile, close to the issue's
text:

```text
settled(rates: vec_f64, step_s: f64, round: f64, margin: f64) -> (ok: bool) := {
    n  := min(max(ceil_u64(round / (step_s * vec_last(rates))), 6), vec_len(rates))
    p  := stability_profile(vec_tail(rates, n), [n], buckets: 6, margin: margin)
    ok := has_value(p.settled_scale)
}

qualifies(s: bool, c: f64, k: u64, step_s: f64, round: f64) -> (ok: bool) := {
    ok := s && c * step_s * k >= round
}
p  := stability_profile(w, [6, 12, 24, 48, 120], buckets: 6, margin: 0.05)
ok := any_of(for (s, c, k) in (p.stable, p.center, [6, 12, 24, 48, 120]),
             map: qualifies(_, _, _, step_s: step_s, round: round))
```

`tests/windowed_rule.rs` runs both on every engine against the rule
computed in Rust. Part 3 lists what each piece is, and Part 4 what of
the issue's spelling stays apart.

## Part 1: what stops compiling

### In programs

Nothing that compiled under 0.18.0 stops compiling.

### In Rust

Nothing that compiled under 0.18.0 stops compiling.

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| A `Strict` or `Truncate` zip takes a child whose count the build does not know ([comprehension_forms.md](../design/comprehension_forms.md) §3.3, §5 V6): a source over a wire, a placeholder, a record's member, or a range or generator reading a name. `for (t, x) in ({ticks}, 1..10) { … }` and `fold(for (s, c) in (p.stable, p.center), …)` were refused with ``V6: `zip` cannot materialize a Unbounded stream``; they build, the zip counts each child when the traversal opens, and a `Strict` mismatch fails there with ``zip strict: child lengths differ ([4, 9])``, on every surface. `validate` no longer returns `ValidationError::V6UnboundedDiscrete` for a zip; a non-`Lex` order over an input of unknown count is refused as before | a program or a tool that relied on the refusal, or matched it | expect the mismatch when the traversal opens; `zip_truncate` pairs to the shortest child |
| A comprehension source that is a call or any other expression yields what a wire of its type yields ([for_traversal.md](../design/for_traversal.md) §3.3): a list's elements in its lane's wide scalar, a scalar itself, a string's tokens. `for x in vec_slice(rates, 1, 3)` typed `x` as the node's return type, `vec_f64`, and every activation failed with ``type mismatch writing to slot 'x': expected VecF64, got F64``; `x` is an `f64` and each activation binds an element. A source that is one name or a projection was typed so already | a program whose element was typed as a list and read as one, which never ran | read the element as the element it is |
| A placeholder of a string literal that holds an index or a slice parses, so it is interpolated ([polydat_grammar.md](../design/polydat_grammar.md) §9, §6.4): `"first {xs[0]}"` was the text `first {xs[0]}` and is the string of `xs`'s first element. A placeholder that does not parse is text, as before | a program whose literal text held `{name[…]}` | escape the braces, `{{xs[0]}}`, for the text |
| A list literal in a place that takes only a constant (an extern's default, a typed `shared` cell's start, a constant list parameter such as `is_one_of`'s `allowed`) is refused with ``a list literal here is a constant, fixed when the program is built, and its element `n` is not a literal; a list of values computed per cycle is a wire, which a binding, an argument of a wire parameter or an operand takes (polydat_grammar.md §2.5)``, where every list literal with a computed element was refused with ``a list literal is a constant, and its element `n` is not a literal; build a list of values computed per cycle with a node that makes one`` | a tool or a test that matched the old text | match the new text |
| A `fold`'s function argument, its `map:` or its `step:`, written as an expression with no hole that reads the comprehension's element names (`map: x * 2.0`, `map: to_f64(i)`), is the function of those names ([carried_folds.md](../design/carried_folds.md) §3.4.1, §3.8), where it was refused with ``its map `…` is a value, not a function``; passed to a module's function parameter (`mean_of(for x in xs, map: x)`) it is passed on as written to the fold that uses it. An element name read so is no name of the scope: `fold(for i in 0..4, f64_add(_, _), 0.0, map: to_f64(i))` made `i` a `u64` coordinate of the program, read nowhere, and makes none | a program that relied on the refusal, or a host that wrote the stray coordinate | nothing |
| A `fold` takes the named arguments `split:`, `keep:`, `last:` and `unstep:` of a fold over a stream (Part 3); on a fold whose source reads no stream each is refused with ``its `split:`, `keep:`, `last:` and `unstep:` are a fold over a stream's, and its source reads no stream``, where a name the fold did not take was refused with ``unknown parameter`` | a tool that matched the old text | match the new text |
| `WriteError` has the variant `Stream { stream, reason: StreamRefusal }`, a refused stream write or a host write to a slot a stream owns; `WriteError` is `#[non_exhaustive]`, so a match with a wildcard arm compiles as before | a host that names every variant | handle `Stream` |
| The standard library has four modules more, `any_of`, `all_of`, `any_step` and `all_step` (`reducers.polydat`), and the library has the nodes of Part 3. A program's module of one of these names is the one its calls reach, as before; a directory's `any_of.polydat` is now recorded as hiding the standard library's (`ModuleShadow`) | a program or a directory with a module of one of these names | nothing, or rename the module |

## Part 3: new capabilities

- **A list of values computed per cycle** ([polydat_grammar.md](../design/polydat_grammar.md)
  §2.5, [type_system.md](../design/type_system.md) §1.7.3). A list
  literal with an element that is not a literal, `[n, b + 1, 3]`, is the
  list of its elements per cycle, where it was refused. It is typed as a
  constant list is, over its elements' types: `vec_bool` of `bool`s,
  `vec_str` of strings, and of numbers the list of their operator family,
  `vec_f64` beside a float, `vec_i64` when one is signed, `vec_u64`
  otherwise; mixing kinds, and a `u64` the build does not know beside a
  signed integer, are refused as for an operator. It lowers to
  `vec_of_u64`, `vec_of_i64`, `vec_of_f64`, `vec_of_bool` or
  `vec_of_str`, which a compiled engine runs in place: the step writes
  the elements into storage it keeps and allocates nothing per cycle
  after its first. A literal of literals stays a constant the build
  folds. `stability_profile(vec_tail(rates, n), [n], …)` takes the scale
  `[n]` per cycle, since `scales`, like `samples` and `timestamps`, is a
  wire of the node; a scale list that is not one the node takes (empty,
  not ascending, below `buckets`) makes every member `None` when it
  runs, as any computed argument with no answer does
  ([library_catalog.md](../design/library_catalog.md), "Stability over
  several scales").
- **Indexing and slicing** ([polydat_grammar.md](../design/polydat_grammar.md)
  §6.4). A postfix `x[i]` is `vec_at(x, i)`, and `x[lo..hi]`,
  `x[lo..=hi]`, `x[lo..]`, `x[..hi]` are `vec_slice(x, lo, hi)`, over any
  list-valued expression: a name, a call, a record's member
  (`p.stable[0]`, `stability_profile(w, [6]).center[0]`), a list literal,
  another index or slice. An element past the end is `None`, as
  `vec_at` answers; a slice holds the elements of its range the list
  has, so `x[2..10]` of five elements is the last three. A `[` indexes
  only on the line of what it follows, and `..` between brackets is the
  range.
- **A list's slice, tail and last element.** `vec_slice_<t>(v, lo, hi)`,
  `vec_tail_<t>(v, n)` (the last `n`, or all of them when fewer) and
  `vec_last_<t>(v)` (`None` for an empty list), for every list lane `u64`,
  `i8`, `i16`, `i32`, `i64`, `f16`, `f32`, `f64`, `bool` and `str`, with
  the one names `vec_slice`, `vec_tail` and `vec_last` resolved by the
  list's lane ([library_catalog.md](../design/library_catalog.md), "One
  name per operation"). A slice and a tail are views of their list's
  storage on the interpreter, copying nothing, and copy into storage the
  step keeps on a compiled engine, allocating nothing once warm.
  `SliceArc::slice(lo, hi)` is the view, and
  `derive_support::{sub_list_slot_kit, list_of_slot_kit, SubList,
  slice_bounds, tail_bounds}` the kits and the one bounds rule, for a
  host's node that cuts or makes a list.
- **`any_of` and `all_of`** ([library_catalog.md](../design/library_catalog.md),
  "Reducers"): whether the map, a `fn(...) -> bool`, is `true` for some
  tuple of the comprehension, `false` of none, and for every tuple,
  `true` of none, a `None` sample skipped as every reducer skips one.
  Their steps are `any_step` and `all_step`.
- **Streams and carried folds** ([carried_folds.md](../design/carried_folds.md)
  §2 to §3.10; the examples `examples/streams_basics.polydat`,
  `streams_carried.polydat`, `streams_sliding.polydat`,
  `streams_segments.polydat` and `streams_windowed_rule.polydat`, each
  with the host's script and every value it states checked by
  `tests/stream_examples.rs`). `extern rates: stream(f64, keep: 150)`
  declares an input the host appends to with `Kernel::append` (a list of
  the element type, or one value), `append_columns` (a stream of a record
  type, one list per member) and `append_streams` (several streams as one
  write); read as a value it is the list of its newest `keep` elements,
  and `stream_count(rates)` and `stream_ended(rates)` read its count and
  ended flag. A `fold` whose source is a stream folds its whole history
  and carries its accumulator across appends: each append folds the new
  elements once, on the kernel's engine, and a read is a read of slots,
  exact against `fold` over the history in a list, bit for bit, on every
  engine and provenance mode however the reads interleave. Its start and
  functions read constants alone (a `const` restarts it at `Kernel::init`).
  `last: N` folds the newest `N`, refolded per append or carried with an
  `unstep:` and refolded every `N` (`welford_unstep`, `kahan_unstep`,
  `count_unstep` in `reducers.polydat`). `split:` cuts the stream into
  segments, a function of the arriving element's names, `prev`,
  `first`, `acc`, `n` and `pos` answering a `bool`, its trigger element
  opening the next segment, `split: false` leaving every close to the
  host's `Kernel::close_segment`; the fold's binding is then the stream
  of its segments' products, `keep:` of them kept, read as lists
  (`phases.mean`), `stream_open(phases)` its open segment, and a fold over
  it advances in the same write (a cascade). A clause over a stream of
  records (`for s in samples`) reads `s.rate`; a tuple clause zips
  streams as their counts grow. `Kernel::end_stream` and `end_streams`
  close every open segment holding an element as its last product, down
  the cascade, and an ended stream refuses writes until `reset_inputs`,
  which empties every stream. A failing step refuses the whole write,
  which writes nothing. A fork copies its kernel's streams. Issue #3's
  rule over a stream is `examples/streams_windowed_rule.polydat`.
- **A fold's function as an expression** (Part 2): `map: s.rate`,
  `map: x * scale`, `step: acc + x`, `split: x < 0.5`, the function of
  the element names it reads, other names of the scope taken as filled
  arguments.
- **A fold over zipped list wires.** `for (s, c, k) in (p.stable,
  p.center, [6, 12, 24, 48, 120])` zips a record's members and a list
  literal, and `for x in rates[1..3]` and `for x in vec_tail(rates, n)`
  cut a source, in a fold, a reducer and a `for` statement alike (Part
  2).

## Part 4: known issues

- **Streams across kernels are not built yet.** A `shared` stream, its
  writers and outboxes, and `distributed: true` (carried_folds.md §3.10.2
  to §3.13) are refused: `distributed: true` with ``a stream shared over
  the scopes built under it … is not built yet``. A `for` body or a scope
  module reads its parent's stream as the list it keeps, and a fold
  there folds that list.
- **A stream's write copies its kept lists.** Each append puts every
  kept list it reached as a new list value, `O(keep)` per append, on
  every engine; a per-element transition runs its fold's body through
  the same body kernels and rounds as `fold`, and a split, an inverse
  step and a re-anchor run per element.
- **A split, an inverse step and a map of a carry run over typed values
  per element** where they read the accumulator or close segments; a
  growing carry's batch runs through the fold's rounds.
- **A record element's function form** takes the element's members by
  their element names (`s__rate`); written as an expression (`map:
  s.rate`) it reads the record. The `*_segments` modules and a module
  output of a stream type are not built.
- **The CLI appends to no stream.** `polydat run` runs a program with
  its streams empty; the examples run through `tests/stream_examples.rs`.
- **`any_of` and `all_of` visit every tuple.** A fold has no early
  exit, so neither stops at the first tuple that decides it; each costs
  the comprehension's length, as every reducer does.
- **A fold over a list wire opens its comprehension per evaluation.**
  The source's values are read through the comprehension's evaluator
  each time the fold runs, not through the rounds a range folds in: on
  the release build, `any_of(for a in w, map: q(_))` over a five-element
  slice costs about 11,400, 10,600, 9,200 and 9,100 instructions per
  cycle on the interpreter, the closure tier, native and pure native,
  and the variant's zip of a slice and a five-element literal about
  18,100, 18,200, 15,900 and 15,800, most of it the opening.
- **`clamp` takes its bounds as constants.** A bound computed per cycle
  is `min(max(x, lo), hi)`, over wires; `clamp(x, 6, vec_len(rates))` is
  refused because `max` reads an extern.
- **There are no bare `len`, `last`, `tail` or `ceil`.** One name per
  operation: `vec_len`, `vec_last`, `vec_tail`, and `ceil_u64` for the
  ceiling of a float as a count.
- **Pure native cannot carry a profile that settled nowhere.**
  `stability_profile`'s `settled_scale` and `settled_value` are `None`
  then, and pure native fails by the node's name, as in 0.18.0; the rule
  answers on every other engine.
- **The interpreter allocates the list a computed literal hands on**,
  four allocations per evaluation, and a native cone on the interpreter
  decodes a list it makes or cuts where it hands it to the interpreter.
  The compiled engines allocate nothing per cycle for either.
- **`x[i]` and `x[lo..hi]` are the calls they spell.** A program that
  defines a module named `vec_at` or `vec_slice` calls it by the
  postfix, as by the call written out; `x[lo..=hi]` with `hi` at
  `u64::MAX` wraps to the empty slice, as `hi + 1` does.

---
type: guide
title: Porting to 0.17.0
timestamp: 2026-12-15
description: "The 0.17.0 release notes as a host reads them, covering every change since 0.16.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues."
tags: [release, host]
---

# Porting to 0.17.0

This guide covers porting a host from polydat 0.16.0 to 0.17.0. The
changes in 0.15.0 are in [Porting to 0.15.0](porting_to_0_15_0.md); 0.16.0 shipped
without a guide of its own.

## Part 1: what stops compiling

### In programs

| Change | What breaks | Fix |
|---|---|---|
| A cursor bound the build folds to None, or to a value that is not an unsigned integer, is refused when the program is built, naming the cursor, the bound and what it folded to ([cursor_partitions.md](../design/cursor_partitions.md) §7.2): `const n := query_count(prebuffered)` over a dataset that is absent, then `cursor q = range(0, n * 10)`, is ``cursor `q`: its range end `(n * 10)` folds to None``, and `cursor q = until_count(s, 10)` over `const s := "abc"` is ``cursor `q`: its until_count base `s` folds to str "abc", which is not an unsigned integer``. The build panicked with `expected U64, got none` (or `got str`). On pure native a constant that is None is refused first, as every such constant is there | a program whose cursor bound has no value, which never built | give the bound a value: load the dataset, or default the constant (`default_or`) |

### In Rust

| Change | What breaks | Fix |
|---|---|---|
| `SourceSchema::extent: Option<u64>` is `SourceSchema::range: Option<Range<u64>>`, the cursor's `[start, end)` whenever the build knows both bounds, literals or folded constants, clamped by `extent_limit` from its start; `SourceSchema::extent()` is its length ([cursor_partitions.md](../design/cursor_partitions.md) §7.2). `cursor b = range(500, 504)` has `range == Some(500..504)`, where `extent == Some(4)` and no start let a host build a source over `[0, 4)` only. A range only known at run time is `None`, as the extent was, and is pulled through `extent_outputs`; a cursor of no known bounds with a `cursor_limit` is `None`, where its extent was the limit. `cursor_partition::cursor_range_on(kernel, schema)` gives the range either way, and `RangeSourceFactory::for_cursor_on(kernel, schema)` is the range source over it, the schema's name and projections kept | a host that read `schema.extent`, or built a `SourceSchema` with a struct literal | read `schema.extent()`, or `schema.range` for the start; build the cursor's source with `RangeSourceFactory::for_cursor_on`, or over `cursor_range_on`; write `range: Some(start..end)` |

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| A cursor walks its range from its start ([for_traversal.md](../design/for_traversal.md) §5.3): an activation's slice (`Activation::cursor`, a `CursorSlice`) and the ordinals `polydat run` writes into a body's cursor are the range's, so `for k in 1..2 { cursor b = range(500, 504) … }` walks 500 to 503, where it walked 0 to 3, whether the bounds are literals, folded constants or an extern. A partition stays positions in the extent, `[0, extent)` (`start_of`, `<cursor>.cursor.start_ordinal`), and the cursor narrowed to it walks those positions after the start. A cursor whose range starts at 0 walks as before | a host or a program whose cursor's range starts above 0 | nothing; a program that added the start to the ordinal itself drops the addition |
| `RangeSourceFactory::new(start, end)`'s `global_consumed` and `rewind_for_poll` use the start the factory was built with, where they derived it from the end and the extent, and an `end` below `start` is the empty range at `start` | nobody, unless a factory was built with `end < start` | nothing |
| The interpreter's build-time value of a cursor bound reads a constant that is None as None, as the compiled engines do, so the refusal above is the same on every engine | a host that built on the interpreter alone | nothing |
| A placeholder in a string literal whose body does not parse as an expression is text, braces included, and reads nothing ([polydat_grammar.md](../design/polydat_grammar.md) §9). `s := "sum(increase(attempt_failure{phase=\"healthy\"}[1s]))"` is that text and adds no input, where `phase="healthy"` became an inferred coordinate (`Kernel::input_names`, `coord_count`) and the string rendered `attempt_failure0`. The parse left such a literal plain, and the compiler then interpolated it a second time with a scan of its own; it no longer interpolates a string literal, and no collector of free names (the compiler's, a module's or a body's, `refs::referenced_names`) reads one. Beside a placeholder that parses, a malformed one is text in the interpolated string: `"{:05} {x}"` is `{:05} ` and `x`. A literal none of whose placeholders parses is its text as written, as a hand-written printf format needs | a program with a label matcher, a JSON or CQL map, or a printf spec in a string literal, whose output had a coordinate's value in place of the braces, or whose host wrote a coordinate it did not mean to | nothing; drop the write of the stray coordinate |
| A string literal with no placeholder at all reads `{{` and `}}` as one brace, as §9 says: `"a{{b}}c"` is `a{b}c`, where it stayed `a{{b}}c`. In a literal with a placeholder that parses they were braces already; in one whose placeholders all fail to parse, the text is as written. A literal prints back (`pprint`) with its braces doubled where the parser would read a placeholder or an escape in it, and reads back the same | a program that wrote `{{` in a plain string and read two braces; a hand-written `printf("{{x}}")` with no hole, whose format is now `{x}` | write `{{{{` for two braces; give the printf format a hole, or write `"{x}"` as `"{{x}}"` outside printf |

## Part 3: new capabilities

- **A host's source over a compiled cursor.**
  `RangeSourceFactory::for_cursor_on(kernel, schema)` builds the range
  source a cursor walks, start included, on a kernel of any engine, and
  `cursor_partition::cursor_range_on(kernel, schema)` gives its range,
  whether the build knew the bounds or they are pulled at run time.

## Part 4: known issues

- **`polydat run` does not walk a top-level cursor.** Outside a `for`
  body the binary advances the coordinates, and a top-level cursor's
  ordinal input stays at its default, 0; a host drives it with
  `Cursors` over `RangeSourceFactory::for_cursor_on`.

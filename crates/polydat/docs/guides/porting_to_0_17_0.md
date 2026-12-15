---
type: guide
title: Porting to 0.17.0
timestamp: 2026-12-15
description: "The 0.17.0 release notes as a host reads them, covering every change since 0.16.0, most of which shipped in 0.16.1: a cursor carries its known start, a bound that folds to None is refused, only a string's placeholders that parse are interpolated, and a scope module built under a parent reads the parent's names and cursor projections and refuses a name declared nowhere, unless it infers coordinates as a program does; the audit channel with no sink goes to the `log` crate rather than stderr; what stops compiling and its fix, the behavior that changes quietly, the new capabilities and the known issues."
tags: [release, host]
---

# Porting to 0.17.0

This guide covers porting a host from polydat 0.16.0 to 0.17.0. The
changes in 0.15.0 are in [Porting to 0.15.0](porting_to_0_15_0.md); 0.16.0 shipped
without a guide of its own.

0.16.1 shipped most of what follows: a cursor's known range and the
refusal of a cursor bound that folds to None, the string literal
placeholders, the module-names rule (a scope module built under a parent
reads the parent's names and cursor projections and refuses a name
declared nowhere) and the edit distance of a suggestion. A host already
on 0.16.1 reads only the entries marked **(0.17.0)**, which are new
since it.

## Part 1: what stops compiling

### In programs

| Change | What breaks | Fix |
|---|---|---|
| A cursor bound the build folds to None, or to a value that is not an unsigned integer, is refused when the program is built, naming the cursor, the bound and what it folded to ([cursor_partitions.md](../design/cursor_partitions.md) §7.2): `const n := query_count(prebuffered)` over a dataset that is absent, then `cursor q = range(0, n * 10)`, is ``cursor `q`: its range end `(n * 10)` folds to None``, and `cursor q = until_count(s, 10)` over `const s := "abc"` is ``cursor `q`: its until_count base `s` folds to str "abc", which is not an unsigned integer``. The build panicked with `expected U64, got none` (or `got str`). On pure native a constant that is None is refused first, as every such constant is there | a program whose cursor bound has no value, which never built | give the bound a value: load the dataset, or default the constant (`default_or`) |
| A scope module built under a parent reads only the names the parent or the module itself declares, as a `for` body does ([polydat_grammar.md](../design/polydat_grammar.md) §4, [subcontext_construction.md](../design/subcontext_construction.md) §2.5). A name the body reads and declares nowhere that the parent does not have either is refused when the module is built, as `ContractViolation::Compile`, naming the name, the binding that reads it and where, and the nearest name the module or the parent has: under a parent of `input cycle: u64` and `seed := cycle * 3`, the body `y := cycle + sede` is ``compile error: `sede` read by `y` at line 1, col 1 is declared neither by this module nor by the scope this module is built under; did you mean `seed`?; a module built under a scope reads only the names that scope or the module declares, so declare it in the module (`input`, `extern`, or a binding) if the module is to supply it``. Through 0.16.0 `sede` was an inferred `u64` coordinate that nothing wrote, and `y` read `cycle + 0`. The rule is the same on every path that builds a module under a parent: `SubcontextBuilder::under`, `ScopeKernel::subcontext_builder` and `spawn`, `PolydatMatter::build_under` from source or statements (and `PolydatKernel::build_subscope` and `ScopedExpr::bind` over it), and an op template's result bindings. A top-level program, which has no parent, still takes such a name as an input the host writes, and a program compiled on its own and bound with `bind_under` is one | a module body that read a name it expected the host to position or write, which neither it nor the parent declares | declare the name in the module: `input sede: u64` for a coordinate the host positions, `extern sede: u64` for a value it writes |

### In Rust

| Change | What breaks | Fix |
|---|---|---|
| `SourceSchema::extent: Option<u64>` is `SourceSchema::range: Option<Range<u64>>`, the cursor's `[start, end)` whenever the build knows both bounds, literals or folded constants, clamped by `extent_limit` from its start; `SourceSchema::extent()` is its length ([cursor_partitions.md](../design/cursor_partitions.md) §7.2). `cursor b = range(500, 504)` has `range == Some(500..504)`, where `extent == Some(4)` and no start let a host build a source over `[0, 4)` only. A range only known at run time is `None`, as the extent was, and is pulled through `extent_outputs`; a cursor of no known bounds with a `cursor_limit` is `None`, where its extent was the limit. `cursor_partition::cursor_range_on(kernel, schema)` gives the range either way, and `RangeSourceFactory::for_cursor_on(kernel, schema)` is the range source over it, the schema's name and projections kept | a host that read `schema.extent`, or built a `SourceSchema` with a struct literal | read `schema.extent()`, or `schema.range` for the start; build the cursor's source with `RangeSourceFactory::for_cursor_on`, or over `cursor_range_on`; write `range: Some(start..end)` |
| The edit distance a suggestion ranks by counts a swap of two adjacent characters as one edit (the optimal string alignment distance), where it counted two, so a transposed name is suggested: a V3 refusal and an unknown function's suggestion name `seed` for `sede`, where they named nothing or a farther name | a test that matched the suggestion of a refusal for a transposed name | match the new suggestion |

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| A cursor walks its range from its start ([for_traversal.md](../design/for_traversal.md) §5.3): an activation's slice (`Activation::cursor`, a `CursorSlice`) and the ordinals `polydat run` writes into a body's cursor are the range's, so `for k in 1..2 { cursor b = range(500, 504) … }` walks 500 to 503, where it walked 0 to 3, whether the bounds are literals, folded constants or an extern. A partition stays positions in the extent, `[0, extent)` (`start_of`, `<cursor>.cursor.start_ordinal`), and the cursor narrowed to it walks those positions after the start. A cursor whose range starts at 0 walks as before | a host or a program whose cursor's range starts above 0 | nothing; a program that added the start to the ordinal itself drops the addition |
| `RangeSourceFactory::new(start, end)`'s `global_consumed` and `rewind_for_poll` use the start the factory was built with, where they derived it from the end and the extent, and an `end` below `start` is the empty range at `start` | nobody, unless a factory was built with `end < start` | nothing |
| The interpreter's build-time value of a cursor bound reads a constant that is None as None, as the compiled engines do, so the refusal above is the same on every engine | a host that built on the interpreter alone | nothing |
| A placeholder in a string literal whose body does not parse as an expression is text, braces included, and reads nothing ([polydat_grammar.md](../design/polydat_grammar.md) §9). `s := "sum(increase(attempt_failure{phase=\"healthy\"}[1s]))"` is that text and adds no input, where `phase="healthy"` became an inferred coordinate (`Kernel::input_names`, `coord_count`) and the string rendered `attempt_failure0`. The parse left such a literal plain, and the compiler then interpolated it a second time with a scan of its own; it no longer interpolates a string literal, and no collector of free names (the compiler's, a module's or a body's, `refs::referenced_names`) reads one. Beside a placeholder that parses, a malformed one is text in the interpolated string: `"{:05} {x}"` is `{:05} ` and `x`. A literal none of whose placeholders parses is its text as written, as a hand-written printf format needs | a program with a label matcher, a JSON or CQL map, or a printf spec in a string literal, whose output had a coordinate's value in place of the braces, or whose host wrote a coordinate it did not mean to | nothing; drop the write of the stray coordinate |
| A string literal with no placeholder at all reads `{{` and `}}` as one brace, as §9 says: `"a{{b}}c"` is `a{b}c`, where it stayed `a{{b}}c`. In a literal with a placeholder that parses they were braces already; in one whose placeholders all fail to parse, the text is as written. A literal prints back (`pprint`) with its braces doubled where the parser would read a placeholder or an escape in it, and reads back the same | a program that wrote `{{` in a plain string and read two braces; a hand-written `printf("{{x}}")` with no hole, whose format is now `{x}` | write `{{{{` for two braces; give the printf format a hole, or write `"{x}"` as `"{{x}}"` outside printf |
| A name a scope module reads and does not declare, which the parent has, is the parent's value ([subcontext_construction.md](../design/subcontext_construction.md) §2.5): the compile declares an extern of the name typed as the parent has it, which the binder fills when the module is instantiated, a parent `const` and an input by value and a computed output through its cell, as a `for` body's cascade does. Under a parent of `input cycle: u64` and `seed := cycle * 3` at `cycle` 4, the body `y := cycle + seed` reads 16, where through 0.16.0 `seed` was an inferred `u64` coordinate of the module that nothing wrote and `y` read 4. A coordinate of the parent (`cycle`) is still the module's own coordinate, which `put_coordinates` positions, and a module whose `input` or `extern` declares the name reads its own | a host that positioned such a name as a coordinate of the module with `put_coordinates` | declare it in the module with `input <name>: u64` to keep it a coordinate of the module |
| **(0.17.0)** The audit channel (`polydat::audit`) with no sink installed (`audit::set_log_fn`) writes each line as a record of the `log` crate at its level, targeted at `polydat_core::library::support::audit`, where it wrote `DBG <line>` (or `TRC`, `INF`, `WRN`, `ERR`) to stderr. A host with neither a sink nor a `log` logger prints nothing of polydat's: a cone build no longer writes `DBG jit cone: fused 2 members (2 boundary in, 2 out): jit_cone[u64_add+hash]`, and a program's `log_warn` and a build's warnings reach the host's logger instead. A host with a sink sees what it saw; `polydat` the binary installs its own sink, so its warnings show as before. With `audit::LogBridge` as the process's logger and no sink, the channel's lines are dropped, as the bridge forwards vectordata's records only | a host, a test or a tool that read polydat's lines on stderr, such as a check for `jit cone: fused` | install a sink with `audit::set_log_fn`, or a `log` logger that shows `polydat_core` at the level wanted (`RUST_LOG=polydat_core=debug` with `env_logger`) |
| A projection a `for` body reads of a cursor of the scope it opens in, and that the cursor lacks, is refused naming that scope: ``cursor `q` of the scope `for x in 0..3` at line 4, col 1 opens in has no projection `bogus`; its projections are `ordinal`, `partitions`; …``, where it read `` `q` is not a cursor in this scope, so it has no `bogus` projection ``. A projection of a name that is a cursor in no scope around a body or a module reads `` `r` is not a cursor in this scope, so it has no `ordinal` projection, and no scope around it declares a cursor `r` ``; a top-level program's refusal is unchanged | a tool that matched the old refusal for a body | match the new messages |

## Part 3: new capabilities

- **A host's source over a compiled cursor.**
  `RangeSourceFactory::for_cursor_on(kernel, schema)` builds the range
  source a cursor walks, start included, on a kernel of any engine, and
  `cursor_partition::cursor_range_on(kernel, schema)` gives its range,
  whether the build knew the bounds or they are pulled at run time.

- **A child scope reads an enclosing cursor's projections.** A scope
  module built under a parent reads a projection of an enclosing
  scope's cursor by its dotted name, as it reads a plain name of the
  parent and as a `for` body reads it
  ([polydat_grammar.md](../design/polydat_grammar.md) §11.1,
  [subcontext_construction.md](../design/subcontext_construction.md)
  §2.5): under a parent of `input cycle: u64`,
  `cursor q = range(0, 100)` and `v := q.ordinal`, the module body
  `p := q.ordinal + 1` reads the parent's `q__ordinal`, where it was
  refused (``compile error: `q.ordinal` at line 1, col 6: `q` is not a
  cursor in this scope, so it has no `ordinal` projection``) and the
  parent had to bind `query_ordinal := q.ordinal` for the child to
  read. Every projection the cursor's schema has reaches the module,
  whether or not the parent reads it. A projection reaches a module any
  number of levels down where each scope between reads it, since a
  scope carries each projection of an enclosing cursor its own body
  reads. A projection of no cursor in the parent's scope, and one the
  cursor lacks, are refused, naming the scope the cursor was found in
  (``cursor `q` of the scope this module is built under has no
  projection `bogus`; its projections are `ordinal`, `partitions`; …``,
  and two levels down, `` `q` reaches the scope this module is built
  under as a cursor of a scope around it, which carries only
  `q.ordinal` of it, the projections its own body reads, and not
  `q.bogus`; … ``). A `for` body and a module cascade the projections
  through the same code, and every engine and provenance mode reads the
  same value.

- **(0.17.0) A scope module infers its coordinates as a program does.**
  `SubcontextBuilder::infer_coordinates(true)`, the builder's setter
  of `CompileOptions::infer_coordinates`, makes a name the module reads
  that neither the module nor the parent declares the module's own
  `u64` coordinate, where the build refuses it, by the rule and the
  code a top-level program's undeclared names take
  ([polydat_grammar.md](../design/polydat_grammar.md) §4,
  [subcontext_construction.md](../design/subcontext_construction.md)
  §2.5): in name order, after the inputs the module declares, whether or
  not it declares any, so a body with `input a: u64` that reads
  `a + b` has the coordinates `a` and `b`. Under a root of
  `extern seed: u64 = 0` and `root_x := seed + 1`, which has no
  coordinates, the phase `id := hash(cycle + seed)` has the inputs
  `cycle` and `seed`: `cycle` its one coordinate, which
  `put_coordinates` positions, and `seed` the root's value. A name
  the parent declares still reads the parent's value, `strict` still
  refuses the name, and the option travels with the module's options to
  every engine. It applies to every name the module reads, whatever
  coordinates the parent has: a host that wants it only for the first
  scope that takes coordinates checks `coord_count() == 0` on the
  parent, and a host keeps it off where a typo must be refused, as in a
  predicate. It replaces copying `undeclared_names` into the host and
  prepending `input <name>: u64` to the module's source for each name
  it returns.

## Part 4: known issues

- **`polydat run` does not walk a top-level cursor.** Outside a `for`
  body the binary advances the coordinates, and a top-level cursor's
  ordinal input stays at its default, 0; a host drives it with
  `Cursors` over `RangeSourceFactory::for_cursor_on`.

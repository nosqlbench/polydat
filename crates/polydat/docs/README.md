# Polydat documentation

The documents are in four sections. Start with a tutorial, read a guide
when you need to know how a part works, look up the reference when you
need a name, and read the design documents when you need the reasoning
and the invariants.

This directory is an [Open Knowledge Format](index.md) bundle. Every
document opens with frontmatter giving its `type`, `title`,
`description`, and `tags`, and each directory's `index.md` is generated
from that frontmatter with `ct okf gen-index --recursive`; edit the
frontmatter, not the index. `ct okf validate --strict` checks the bundle.

## Tutorials

Walk-throughs with real output. Every program in them is run by an
example under `examples/` or by the binary, and `tests/guide_output.rs`
checks that every quoted `text` block in the tutorials and the embedding
guide is output of that run. The same test checks that the performance
guide quotes its graph file exactly and describes it correctly, that the
compilation guide names real Cargo features, and that every relative
link in the documentation resolves.

- [Illustrations](tutorials/illustrations.md): the DSL, the assembler
  API, function graphs, procedural generation, libraries, type safety,
  parameter spaces, partitions, traversal, tiles, and an expression
  language, each as a runnable example.
- [Polytile tutorial](tutorials/polytile_tutorial.md): templates whose
  holes are Polydat expressions, from a one-line text tile to nested
  projections, then the corner cases: escapes, encodings, empty
  projections, modules, the compiler's refusals, and one tile on every
  engine.
- [A toy test definition](tutorials/toy_test_definition.md): one grammar
  for coordinates, a workload, and the documents it emits, run by the
  binary.

## Example programs

Programs under `examples/` that the binary runs (`polydat run
examples/<file> --emit jsonl`). Each header says what it shows, how to
run it and what it answers, and `tests/shipped_examples.rs` runs each on
every engine and checks those answers.

- [`records.polydat`](../examples/records.polydat): record bindings,
  members, destructuring, `type` aliases, record module parameters and
  outputs, `if` over records, and a `shared` record.
- [`functions.polydat`](../examples/functions.polydat): function
  parameters, partial application with holes, hole aliases, and passing
  a function on.
- [`fold_reducers.polydat`](../examples/fold_reducers.polydat): `fold`
  with a step of the program's own and with the standard library's
  reducers, a record accumulator, and `None` samples skipped.
- [`late_constants.polydat`](../examples/late_constants.polydat): a
  `const` over an extern feeding constant parameters, and a `for` sweep
  over values, run with `name=value`.
- [`lists.polydat`](../examples/lists.polydat): `vec_u64` and `vec_bool`
  lists and literals, their families, and the list reductions.
- [`stability.polydat`](../examples/stability.polydat): `is_stable`,
  `stability` and `stability_profile` over a window of samples.
- [`engine_ladder.polydat`](../examples/engine_ladder.polydat): the
  typed graph the [performance guide](guides/performance.md) measures
  on every engine.
- [`permutation_compare.polydat`](../examples/permutation_compare.polydat):
  two permutations' throughput and randomness, a module passed each as
  a function.
- [`polytile_demo.polydat`](../examples/polytile_demo.polydat): a JSON
  document and the statement that carries it, rendered by tiles.
- [`toy_test_definition.polydat`](../examples/toy_test_definition.polydat):
  the [toy test definition](tutorials/toy_test_definition.md)'s grammar.

## Guides

How the parts work and how to use them from a host program.

- [Questions a host asks](guides/host_questions.md): how a constant
  and how a per-cycle value reach a child scope, what a kernel knows
  before its first cycle, and what to carry across a scope boundary,
  each answered by running two programs. Read it before concluding
  that polydat lacks a way to carry something between scopes.
- [Embedding Polydat](guides/embedding.md): what a host owns and what
  Polydat owns, the APIs for compiling, driving, sharing, and extending
  a kernel, and the extension points, each with a running example.
- [Compilation levels](guides/compilation.md): the interpreter, the
  closure tier, the hybrid kernel, and native code; features and
  trade-offs.
- [Engine-ladder performance](guides/performance.md): one typed graph
  measured on all four engines, with the measurement contract, the tile
  ladder (`benches/tile_render.rs`) beside it, and a workload comparing
  two permutations' throughput and randomness
  (`examples/permutation_compare.polydat`).
- [Releasing polydat](guides/releasing.md): how a release chooses its
  version, the porting guide every minor release ships, and the steps
  of a release, including raising the internal dependency requirements so a host's
  lockfile picks up every crate the release publishes.
- [Porting to 0.20.0](guides/porting_to_0_20_0.md): every change a host
  sees from 0.19.0 to 0.20.0: a scope module built under a parent reads
  the parent's records as the parent does, and pure native answers a
  node's `None` where `has_value` or `default_or` reads it, so issue #3's
  windowed stability rule answers on every engine for a window that
  settles nowhere.
- [Porting to 0.19.0](guides/porting_to_0_19_0.md): every change a host
  sees from 0.18.0 to 0.19.0: a list literal of values computed per
  cycle (`[n]`), the postfix index and slice of a list (`p.stable[0]`,
  `rates[lo..]`), a list's tail and last element, the `any_of` and
  `all_of` reducers, and a zip over list wires and a record's members,
  which a windowed stability rule is written with (issue #3).
- [Porting to 0.18.0](guides/porting_to_0_18_0.md): every change a host
  sees from 0.17.0 to 0.18.0: an embedded evaluation's error names its
  cause, so a value the build could not compute (`BuildValue`) and a
  call the compiler refuses (`Refused`) no longer read as a parse
  error; a `for` clause whose expression fails reports that failure
  without a literal-list hint; and a failure reported downstream
  reaches the host once, with nothing printed or logged above `Debug`.
- [Porting to 0.17.0](guides/porting_to_0_17_0.md): every change a host
  sees from 0.16.0 to 0.17.0, most of it shipped in 0.16.1: a cursor's
  schema carries its range, start included, and a cursor walks from it;
  a cursor bound that folds to None is refused; a malformed placeholder
  in a string literal is text, not an inferred input; a scope module
  reads its parent's names and, where the builder asks, infers its own
  coordinates; and the audit channel with no sink goes to the `log`
  crate, not stderr.
- [Porting to 0.15.0](guides/porting_to_0_15_0.md): every change a host
  sees from 0.14.0 to 0.15.0: a constant of the wrong kind is refused
  when the program is built, and a missing value (`json_text` of no
  document, a column a response lacks, `vec_at` past the end, a
  division by zero) is `None`, not a `0`, `""` or `[]`.
- [Porting to 0.14.0](guides/porting_to_0_14_0.md): every change a host
  sees from 0.13 to 0.14.0: `Kernel::regions`, a kernel's description
  of how its own engine placed the program, and `polydat explain …
  engines` narrating the engine that ran.
- [Porting to 0.13.0](guides/porting_to_0_13_0.md): every change a host
  sees from 0.12 to 0.13.0: in a comprehension, a `{name}` placeholder
  that is a whole source, list element or predicate operand reads its
  value with its type, as the bare name does.
- [Porting to 0.12.0](guides/porting_to_0_12_0.md): every change a host
  sees from 0.11 to 0.12.0: `format_u64` refusing a radix other than 2,
  8, 10 and 16, and `predicate_form_at` and `predicate_form_keys`, the
  key of a predicate's form as a `str`.
- [Porting to 0.11.0](guides/porting_to_0_11_0.md): every change a host
  sees from 0.10 to 0.11.0: the dataset port types `forms`, `fragment`
  and `admitted_rows` and the `Value::Dataset` variant that carries
  `vectordata`'s types, record metadata and predicates as structure and
  as text, ground truth read through vectordata 5, and datasets named
  by path.
- [Porting to 0.10.0](guides/porting_to_0_10_0.md): every change a host
  sees from 0.9 to 0.10.0: the capitalised type spellings `String`,
  `Str`, `Json` and `Ext` refused, with the keyword to write instead,
  and any type name that is not a keyword refused where it is written.
- [Porting to 0.9.0](guides/porting_to_0_9_0.md): every change a host
  sees from 0.8 to 0.9.0: the registry types that became
  non-exhaustive, `str` printed for the string type, and mixed-width
  vector calls computed in f64.
- [Porting to 0.8.0](guides/porting_to_0_8_0.md): every change a host
  sees since the published 0.7.0: what stops compiling and its fix,
  vector operations at the width of their operands, signatures built
  through constructors, the names that change quietly, and the known
  issues.
- [Porting to 0.6.0](guides/porting_to_0_6_0.md): every change a host
  sees since the published 0.5.0, the 0.5.x patch releases included:
  what stops compiling and its fix, consts evaluated at initialization,
  scope trees on the parent's engine, the corrections that change
  behavior quietly, and the known issues.
- [Porting to 0.5.0](guides/porting_to_0_5_0.md): the release notes for
  0.5.0 as a host reads them: what stops compiling and its fix, the
  deprecated healing writes and what replaces each, the corrections that
  change behavior quietly, and the known issues.
- [Porting to 0.3.2](guides/porting_to_0_3_2.md): every surface change
  from the published 0.3.1, split into the renames a host applies, the
  one that changes types without failing where it is written, and the
  decisions polydat stopped making on a host's behalf.

## Reference

- [Node library](reference/nodes.md): the built-in function families and
  where they live.
- [License](license.md).

## Design

The specifications that the code implements, with their axioms and
invariants: [`design/`](design/). The ones a reader
of the guides most often needs are [Runtime Model](design/runtime_model.md),
[Graph Compiler](design/graph_compiler.md), [Engines](design/engines.md),
[The `for` Construct](design/for_traversal.md), [Polytile](design/polytile.md),
and [Compiled By-Reference Slots](design/compiled_handles.md).

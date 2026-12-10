---
type: guide
title: Porting to 0.14.0
timestamp: 2026-12-08
description: "The 0.14.0 release notes as a host reads them, covering every change since 0.13.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues."
tags: [release, host]
---

# Porting to 0.14.0

This guide covers porting a host from polydat 0.13 to 0.14.0. It lists
every change a host sees between 0.13.0 and 0.14.0. The changes in
0.13.0, and the correction 0.13.1 made, are in
[Porting to 0.13.0](porting_to_0_13_0.md).

The release makes one thing true that a host builds on:

- **A kernel describes how its own engine placed the program.**
  `Kernel::regions` lists every execution region of the engine that
  runs, the nodes in each by the names the program gave them, why a
  node is outside native code, and the region that produces each named
  output. A slow output is traced to its region on the engine the run
  uses, without reading the interpreter's program
  ([engines.md](../design/engines.md) §3.5).

## Part 1: what stops compiling

### In programs

| Change | What breaks | Fix |
|---|---|---|
| A `for` source that is a dotted name, `p in rows.partitions`, reads the projection's wire, and the compile refuses one the scope has no wire for: `` `rows` is not a cursor in this scope, so it has no `partitions` projection `` ([for_traversal.md](../design/for_traversal.md#sec-projection-sources)). A dotted name inside a source expression, `subdivide(rows.cursor, 2)`, is refused too, and an expression that reads a projection with no wire gets the same message in place of `unknown wire: 'rows__partitions'` | `for p in spec.partitions` over a string wire holding a spec, which 0.13 resolved against an extent of 100; and any `for` over a projection of a name that is not a cursor, which 0.13 compiled with a V3 warning and ran with no activations | over a spec string, `for p in partitions(spec)`; over a cursor's partitions, declare the cursor in the scope and read `rows.partitions` |
| `order shells(origin=…)` takes one origin, `outer`, the order `shells` walks with no origin written ([polydat_grammar.md](../design/polydat_grammar.md) §16.2). `origin=center` and `origin=corner` are parse errors: `order shells: unknown origin 'center' — the only origin is outer, …`. 0.13 accepted both and ran the `outer` order under them | a program that wrote `origin=center` or `origin=corner` and got the `outer` order | remove the origin, or write `origin=outer`; the tuples are the ones it ran with before |
| `clamp(x, min, max)` and `clamp_f64(x, min, max)` refuse bounds with `min > max` when the program is built, and `clamp_f64` a NaN bound: `bad constant clamp_f64: min (53.5) must be <= max (20.6)`. Through 0.13.1 `clamp_f64` over such bounds failed at the first cycle on the interpreter with cones off and on the closure tier, and answered `min` under native code | a program with inverted clamp bounds | write the bounds in order |
| An order's keyword arguments are checked: a keyword the strategy does not read (`lex(bogus=3)`, `extrema(count=3)`) and a value that is not a whole number (`shuffle(seed=abc)`) are parse errors that name the keyword and what the strategy takes. 0.13 dropped them and ran the order without them | a program that misspelt a keyword, or passed one to a strategy that ignores it | write the keyword the message names, or remove it |
| `order sobol` over more than 13 axes is refused when the program is built (`V4 … sobol covers at most 13 axes; the input has 14`). 0.13 accepted it at `check` and failed when the traversal opened | nothing that ran before | use `halton`, or fewer axes |
| A coordinate declared with any type but `u64` (`input d: u8`, `input d: f64`, `input d: str`, `input d: dyn`) is refused when the program is built, on every engine: `these inputs are coordinates and are declared with a type other than u64, and a coordinate is always a u64`, naming each with its type ([input_variance.md](../design/input_variance.md) §3, [polydat_grammar.md](../design/polydat_grammar.md) §4). Before, it built and its readers took the coordinate's `u64` for the declared type, each engine in its own way: for `input d: u8` positioned at 256 the interpreter and the closure tier read 0 where native and pure native read 256; `input d: f64` failed in the reader on the interpreter and read the number's bits as a float on the compiled engines; `input d: dyn` failed in its converter on the compiled engines. A register word (`input packet: reg_i32x4`), the packet of an explicit register graph, is still accepted | a program with such a declaration | declare it `input d: u64` and convert it with a node (`__u64_to_u8(d)`, `__u64_to_f64(d)`), or declare `extern d: <type>` for a value of that type written by name |
| A `for` statement over a comprehension that is continuous, or mixes continuous axes with discrete ones, and has no sampling order is refused when the program is built: `V8: continuous source: it has no tuples to dispense until it is sampled` ([comprehension_forms.md](../design/comprehension_forms.md) §5 V8). The stream surface (`CompiledComprehension`) refuses it the same way | `for x in 0.0..1.0 { … }`, which 0.13 compiled and ran with no activations and no diagnostic | end the comprehension with a sampling order and a count, `for x in 0.0..1.0 order halton/16`. A continuous producer that a derivation samples (`base := for x in 0.0..1.0`, then `for base order halton/16`) is unaffected |

### In Rust

| Change | What breaks | Fix |
|---|---|---|
| `polydat_grammar`'s `ShellOrigin` has one variant, `Outer`: `Center` and `Corner` named orders the `Shells` strategy never walked, and the conversion to the algebra dropped them | code that names `ShellOrigin::Center` or `ShellOrigin::Corner`, and a serialized `TraversalOrder` holding `"origin": "center"` or `"corner"`, which no longer deserializes | `ShellOrigin::Outer`, the order both ran as |
| `Kernel::traverse` and `traverse_all` return `TraverseError`, `attach_shared_cell` returns `SharedCellError`, and `commit_write_throughs` (on `Kernel`, `PolydatKernel` and `ScopeKernel`) returns `WriteThroughError`, where each returned a `String` ([engines.md](../design/engines.md) §3.5). All three are in `polydat::kernel` | code that used the error as text: `err.contains(…)`, or a function that returns one of these calls' results as `Result<_, String>` without `?` | `err.to_string()` gives the sentence the `String` was. `?` into a `Result<_, String>` still compiles, since each converts to a `String`. To act on the cause, match the variant: `TraverseError::NoTraversal { index, declared }` or `Comprehension { source, line, col, error }`; `SharedCellError::NotShared { name, shared }` or `NotACell { name }`; `WriteThroughError::CellType { cell, source, declared, got, value }` or `Write { cell, error }` |

| `CoordSet::from_metadata(names, &metadata)` is replaced by `CoordSet::of(&comprehension)`, which classifies each name by the clause that binds it. The old form read a hybrid index's axes positionally, discrete first, and so called a continuous name discrete when its clause was written before a discrete one | a host that builds a `CoordSet` for the predicate analyzer | pass the comprehension. `optimize::coord_set_for(&ast)` is unchanged |
| `ScopeModule::diagnostics()` is gone; `ScopeModule::compile_log()` returns a `CompileEventLog` with the body's compile events and the builder's warnings ([input_variance.md](../design/input_variance.md) §7) | a call of `diagnostics()` | read `compile_log().warnings()`: an unused import is a `CompileEvent::Warning` whose `message` is the text `diagnostics()` held |
| `dsl::compile::CompileOptions` gained `cell_externs` | a struct literal naming every field (E0063) | end it with `..Default::default()` |
| `AssemblyError` gained `TypedCoordinates`, the coordinates declared with a type other than `u64`, and `InputDefault`, an input whose default its declared type does not hold | an exhaustive `match` on `AssemblyError` | add the arms |
| `Kernel::bind_input_cell(name, cell, holds)` takes the type of the values the cell carries and returns `Result<bool, WriteError>`; it took the name and the cell and returned `bool`. A narrow input refuses a cell of a wider type with `WriteError::FromParent` ([input_variance.md](../design/input_variance.md) §7) | a host that binds a cell to a child's input itself | pass the type of the parent's `shared` binding or output (`SharedCellEntry::port_type`, `Kernel::output_type`), and handle the error |
| `WriteError` gained `OutOfRange { slot, expected, value }`: a carrier written to a narrow input that does not fit its type, with the number refused as an `i128` ([input_variance.md](../design/input_variance.md) §6) | an exhaustive `match` on `WriteError` | add the arm |
| An input added with `PolydatAssembler::add_input` whose default is not a value of its declared type, or is a carrier outside a narrow type's range (`Value::U64(256)` for `PortType::U8`), stops the build with `AssemblyError::InputDefault`. Before, the kernel started with that value in the slot | a host that assembles programs in Rust with such a default | give the input a default of its type |
| `PolydatKernel::propagate_inputs_into(child)` is removed. It copied a parent's inputs into a child with no type check and no guard on a coordinate or a cell, outside the binder's one copy rule ([input_variance.md](../design/input_variance.md) §7), and nothing called it | a host that called it | `kernel::propagate_inputs(&parent, &mut child)`, which copies by that rule and reports a refusal |
| `validate` returns `Result<Validated, ValidationError>`, where it returned the `ValidationReport`. A `Validated` holds the tree `validate` accepted and its report, dereferences to the `Comprehension`, and is built by nothing else ([comprehension_forms.md](../design/comprehension_forms.md) §9.6) | `validate(&c, mode)?.warnings` | `validate(&c, mode)?.warnings()`, or `.report()` for the whole report. Code that only checks `is_ok()` or reads the error is unaffected |
| The evaluators take the proof: `evaluate_indexed`, `evaluate_for_iteration`, `evaluate_for_iteration_reported`, `evaluate_for_iteration_with_none_reads`, `evaluate_for_iteration_materialized` and `evaluate_for_iteration_materialized_with_none_reads` take `&Validated` where they took `&Comprehension`; so does `ir::compile` | a host that evaluated or compiled a tree it built or parsed, without validating it | `let valid = validate(&tree, Mode::Permissive)?;` and pass `&valid`. The `for` lowering validates the tree with its context-free sources flattened (`flatten::flatten_static_sources`), and a host that wants what a `for` statement accepts does the same first. For the program a stream surface runs, `ir::compile(&valid.optimized())` |
| `ir::Program` is built only by `ir::compile`: `Program::new` is private, `Program` no longer implements `Deserialize`, and `CompiledComprehension::from_program` is removed | hand-built IR, and a program read back from JSON | compile the tree: `CompiledComprehension::from_ast`, or `ir::compile` over a `Validated` |
| `Op::Cartesian` has a second field, `hold: CartesianHold`, the compiler's decision of whether the stream reads its operands by position or caches the ones after the first (§9.1) | a `match` that names the variant's fields without `..` | add `..`, or read `hold` |
| `library::tile_render::TileOp::Repeat::generators` is a `Vec<(String, usize)>`, the element and the render input its clause reads; it held the element's type keyword as a third member, which nothing reads now that the clause reads the input's value as it is ([polytile.md](../design/polytile.md) §7.1) | a host that builds a `TileSpec` by hand, and a skeleton stored as JSON (`TileSpec::to_json`) by an earlier release whose projection has a generator clause, which no longer deserializes | drop the third member; write a stored skeleton again from its source |
| `TupleStream` has a required method, `holdings` | a host's own implementation of `TupleStream` | implement it: append a `Holding` for what the stream holds, and call it on the streams beneath |
| `Traversal::comprehension` is a `Validated`, and `dsl::traversal::resolve_source_with` returns one | code that moves the field out as a `Comprehension` | `.tree()` borrows the tree and `.into_tree()` takes it; reads through `&` are unchanged, since a `Validated` dereferences to its tree |
| `spec::from_clauses::clauses_to_algebra` and `ComprehensionSpec::into_legacy` are no longer public: the flat clause form is internal to the grammar crate ([comprehension_forms.md](../design/comprehension_forms.md) §14.8) | a host that called either | `ComprehensionSpec::into_algebra`, or `parse_comprehension_algebra` for text |

`SharedCellInner::publish` now returns the revision it made, counted
while the value's lock is held, and `snapshot` loads the revision
before the value ([cross_fiber_invalidation.md](../design/cross_fiber_invalidation.md)
§4): a compiled kernel that read a cell while another published it could
record the new revision against the old value and keep that value as
current. `#[polydat_node]` takes a flag, `accepts_none`, for a node that
takes a `None` input itself where its argument types do not say so.

`Kernel` gains a method, `regions`, and a host cannot implement
`Kernel`, so no host is asked to provide it. `FormatU64::with_radix`
now panics on a radix other than 2, 8, 10 or 16, where it built a node
that failed when evaluated.

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| A scope builder's write-through extern keeps the parent cell's type under `input_variance: Warn`, `Info` and `Error`: it gets no converter, is not reported, and does not stop an `Error` build. Before, it was opened like any synthesized extern, and on the interpreter `commit_write_throughs` then failed with a `CellType` error naming `Dyn` ([input_variance.md](../design/input_variance.md) §7) | a host that compiles scopes with a non-default `input_variance` and writes through shared cells | nothing; a host write of another type into the extern is now refused, as a write to the cell's own scope is |
| A binder's copy into a converted child input is written as the parent holds it, and the child's converter converts it. A copy the catalog cannot convert into an inferred input fails binding with `WriteError::FromParent`, where it panicked. `kernel::propagate_inputs` copies by the same rule: it converts into an inferred input and returns `FromParent`, where it returned `TypeMismatch` | a host that matched `TypeMismatch` from `propagate_inputs`, or caught the panic | match `WriteError::FromParent` |
| `Kernel::externs` on the interpreter reports a converted input with its readers' type, as `input_port_type` and the compiled engines do; it reported `Dyn` | a host that re-declares externs from that list | nothing |
| An input's converter and `convert::to_port` return the target type's carrier ([input_variance.md](../design/input_variance.md) §5): `u64` storage for a signed type comes back as the `i64` with those bits, a register word under the target's lane view, and an `f64` for an `f32` or `f16` target converted by the catalog. Before, each was returned as written, which the interpreter read and the closure tier, native and pure native failed on in the converter (`a node produced a U64 on an output the graph typed I16`); an `f64` for an `f32` reader failed on every engine | a host that compares `to_port`'s result with the value it passed, and one that wrote such values to a converted input on a compiled engine | nothing |
| A write of a carrier that does not fit a declared narrow input is refused with `WriteError::OutOfRange`, on every engine ([input_variance.md](../design/input_variance.md) §6, [type_system.md](../design/type_system.md) §4): `set_input("d", Value::U64(256))` on `extern d: u8` returns `out of range writing to slot 'd', declared u8: value 256 exceeds u8::MAX (255)`, and the slot keeps what it held. The narrow types are `u8`, `u16`, `u32`, `i8`, `i16`, `i32`, and `f32` and `f16`, whose carrier is the bit pattern. Through 0.13.1 the write was accepted and the readers disagreed: node bodies truncated the value (the interpreter, the closure tier and native read 0) and pure native read 256. A value that fits is written as before | a host that writes `set_input`, `set_input_at` or `ScopedExpr::set` values past a narrow input's range and relied on the truncation | write a value of the type, or declare the input with the wider type and narrow it in the program |
| A declared `f32` or `f16` input refuses a `Value::F64` with `WriteError::TypeMismatch`: its slot holds the narrow bit pattern in a `u64`. Through 0.13.1 the write was accepted, the interpreter then failed in the reader (`expected U64, got f64`), and the compiled engines read the `f64`'s bits as the narrow float. `Value::satisfies_slot` answers `false` for an `f64` and those two types, where it answered `true` | a host that writes an `f64` to an `f32` or `f16` extern, or calls `satisfies_slot` for one | convert it first: `convert::to_port(value, PortType::F32)` returns the bit pattern the slot holds |
| An input's converter and `convert::to_port` refuse a `u64` or `i64` that does not fit a narrower target, in the words of the catalog's narrowing adapter ([input_variance.md](../design/input_variance.md) §5): `to_port(Value::U64(256), PortType::U8)` is an error, `value 256 exceeds u8::MAX (255)`, and a converter fails its pull with `input 'd': cannot convert u64 to u8: value 256 exceeds u8::MAX (255)`. Before, both passed the carrier on unchecked, and the readers disagreed as above | a host that wrote such values to a `dyn` or an opened input, or converted them with `to_port` | handle the error; a value in range is unchanged |
| A binder's copy of a parent value that does not fit the child's narrow input fails binding with `KernelError::Write(WriteError::OutOfRange { .. })`, and `kernel::propagate_inputs` returns the same `WriteError` ([input_variance.md](../design/input_variance.md) §7). A parent's `shared` binding or computed output of a wider type does not bind to a child's narrow input at all: `WriteError::FromParent`, naming the child's type and the parent's, since the cell would carry each later value into the slot unchecked. Before, both bound, and the child's readers disagreed across engines on a value out of range | a scope tree whose child declares an input narrower than the parent's value (`extern total: u8` under a parent's `u64` `total`) | declare the child's input with the parent's type, or narrow the value in the parent with a node |
| `Metadata::input_port_type_by_idx` and `PolydatProgram::input_port_type_by_idx` report a converted input with its readers' type, as `input_port_type` does by name; they reported the `Dyn` slot. `polydat explain … inputs` prints that type | a host that read an interpreter program's input types by index under a non-default `input_variance` | nothing |
| `polydat run --emit` emits one row per cycle on every engine, whether or not a value in the row changed: the binding it appends is `volatile`. Before, a row was emitted only when the emit node was not current, so a program whose outputs were all constants emitted no rows on the interpreter, the closure tier and native and one per cycle on pure native, and one whose outputs read only an `extern` emitted one row however many cycles ran | anything that counts the rows of a run whose selected outputs do not all change every cycle | expect `--cycles` rows |
| A side channel that is not `volatile` runs the same number of times on every engine and in every provenance mode ([engines.md](../design/engines.md) §3.1): once at build if it is compile-constant, otherwise once at the first read after it stops being current. Before, pure native in `Raw` mode ran every side channel again at the first pull after any write and at every `eval`; pure native in either mode ran a compile-constant one a second time at the first pull after the build; `invalidate_all` ran a compile-constant one again on the closure tier and on native; native and pure native in `PushPull` mode ran a compile-constant one again at the first pull of each kernel `create_kernel` or `activation_on` made; and a kernel that `create_kernel` made on native in `Raw` or `Pull` mode did not run a side channel that the kernel that became the program had already run | a host that counts the rows or log lines a side channel that is not `volatile` writes, on a compiled engine | nothing where the count was the interpreter's; a host that relied on a row per pull declares the binding `volatile` |
| A `SubcontextBuilder` left at its default options compiles its body under the same options on every engine: the interpreter's program names the builder's result externs as inferred, and carries the builder's context label, as the other engines' programs did | a host reading `input_type_origin` on an interpreter scope | nothing |
| `polydat explain … engines` prints the regions of the engine a run drives, each with its kind, its nodes as `names = function`, and the reason a node is outside a native segment; then the region that produces each output. When the run engine is not the interpreter, the interpreter's placement follows as a named comparison. Under 0.13 the listing was the interpreter's program under every `--engine`, with each node labelled by the most compiled form it has (`P3 native`) and not by where it ran, and a count line `P1 nodes … P2 nodes … P3 cones …` | anything that reads that phase's text: the phase's heading is now `engines: where each node runs`, the count line and the `P1`/`P2`/`P3` labels are gone, and the `selected native` lines are under a heading that says they are the node's form on any engine | read the new lines; a program should read `Kernel::regions` and not this text |
| A native cone numbers its output ports in the same order on every compile, the order of its members' nodes and ports. Through 0.13.1 the order differed from one compile to the next, so `PolydatProgram::resolve_output` gave the same output of the same cone a different port in each, as `polydat explain … outputs` showed. A pull by name was never affected | a host that kept a `(node, port)` pair of the interpreter's program from one compile and used it against another | nothing |

| `check --stats` reports where the run engine placed the nodes: a `placement` line, `4 node(s) in native segments, 3 node(s) interpreted`, and a `not native` line per reason with its count. Its `nodes`, `wires` and `avg degree` are the program's, counted through the interpreter's cones, so they are the same under every `--engine` and `--cones`. Under 0.13 an `engines` line counted nodes by the most compiled form each has (`P1 nodes … P2 nodes … P3 cones …`), and the three sizes were of the interpreter's program with each cone counted as one node | anything that reads `--stats`: the `engines` line is gone, and in `--format json` the `engine_nodes` object is replaced by `placement` (`native_nodes`, `closure_nodes`, `interpreted_nodes`, and `not_native`, a count per reason); `nodes`, `wires` and `avg_degree` are larger for a program with cones | read `placement`; the engine's own region counts are still `run_plan` |

| A node that takes a `None` input itself answers on the closure tier and native as it does on the interpreter: over an extern with no value, `default_or(n, 9)` gives `9` and `to_json(n)` gives `null`. Through 0.13.1 those two engines ran the node's closure on the slot's bits, so `default_or` returned `0` or an empty string and `to_json` returned `0` | a program that reads an unset extern through such a node on `--engine closures` or `native`, which got a wrong value | nothing; pure native still refuses the read, since it carries no `None` |
| A tile hole whose wire is `None` writes `null` in a JSON value position, and an empty string inside a string, on the interpreter, the closure tier and native ([polytile.md](../design/polytile.md) §7.1). Through 0.13.1 the whole tile was `None` and no row was emitted | a program whose tile reads an extern that may be unset | nothing, or guard the hole with `default_or` to write something else |
| A tile reads the wires of its scope wherever they are declared ([polytile.md](../design/polytile.md) §5.3): a hole, a branch condition, a projection's source and a projection's body read a binding, an extern, a cursor or another tile written after the tile as they read one written before it, in a program, a `for` body and a module body, and the tile keeps its place among the outputs. Through 0.13.1 a projection body that read a later wire was refused (`projection body: unknown wire: 'x'`), a hole that read a later wire was typed `u64` whatever the wire was, so a later string or float wire failed the build with a type mismatch, and a later tile of the same encoding was not spliced | a program that kept its tiles below everything they read to make them compile | nothing; order the statements as they read best |
| A tile projection's element reaches its body with the type its source gives it, as a `for` element does ([polytile.md](../design/polytile.md) §5.4). A partition is a partition: `@for p in partitions("*/3", 30) {${start_of(p)}}` and `@for p in rows.partitions { … }` render on every engine, where through 0.13.1 the partition was bound as its text and the render failed (`projection body input `p`: type mismatch writing to slot 'p': expected Ext, got Str`). A source that is a string wire, `@for k in words`, binds a `dyn` element, each token the number or the word it is, where it was typed `str`. A whole placeholder that names a wire, `@for k in {words}`, reads the wire, where it read `None` and rendered nothing. A bare name an earlier clause of the same product binds, `@for a in 1..3, b in a`, reads that element, where it read the scope's wire `a`. A projection of a cursor outside a projection body (`rows.partitions`), read in the body's holes or as a nested projection's source, is cascaded into the body, where the body was refused (`` `rows` is not a cursor in this scope ``) | a tile over one of these sources | nothing; a `json` tile over a string wire's tokens now writes a numeric token bare, so declare the hole `: str` to keep it quoted |
| A tile projection whose generator wire is `None` has no tuples, as a `for` over a name that reads `None` has no activations ([polytile.md](../design/polytile.md) §5.4). Through 0.13.1 it had one tuple, holding the text of the `None` | a tile that projects over an extern that may be unset | nothing, or give the source a value with `default_or` |
| A vector wire reaches a tile whole on the closure tier, native and pure native: at a hole, cascaded into a projection body, and as a projection's source, whose lanes are its elements ([polytile.md](../design/polytile.md) §7.2). Through 0.13.1 those engines read the wire's pointer as an integer, so `@for x in vec` bound that integer and a body that read the vector failed with a type mismatch | a tile over a `vec_*` wire on `--engine closures`, `native` or `pure-native` | nothing |
| A node that takes a `None` input itself joins a native segment or cone when every input from outside it is a coordinate or a literal constant, which always have a value ([engines.md](../design/engines.md) §3.3). `default_or(c, 9)` over a computed `c` is now native on the interpreter's cones as it was on the native engine | anything that reads `Kernel::regions` or `explain … engines` for such a program: the node is in a segment, not `ConsumesNone` | nothing |
| A native segment or cone that holds a node taking a `None` input itself answers a `None` on its boundary as its nodes do un-fused: when a host clears an extern after the build, the run evaluates its members one by one over typed values instead of running its native code, and runs the native code again once the extern has a value ([engines.md](../design/engines.md) §3.3). With `extern e: u64 = 3`, `h := hash(e + cycle)` and `s := default_or(h, 9)`, clearing `e` gives `s` as `9` on every engine that carries a `None`. Before, such a run answered `None` on every output, so `s` was `None` on native and in a cone and `9` on the closure tier and on the interpreter with cones off | a host that clears an extern with `set_input(name, Value::None)` or `reset_inputs` and reads an output computed from it through `default_or`, `to_json`, a tile, or a `printf` with an optional argument | nothing; a run with no such node still answers `None` on every output |
| A derived `for` adds its `where` to a base that already has one, as one filter: `low := for base where {k} < 8`, then `for low where {k} > 2 order extrema/1`, compiles. 0.13 built a filter of a filter, which an order refused as V4 | a host relying on the refusal | nothing |
| Native code is unmapped when the last kernel, fork or interpreter program holding it is dropped. Through 0.13.1 every build that produced native code (a native or pure native kernel, a cone of an interpreter program, a constant fold on the pure tier) left its executable pages mapped for the life of the process, one or more mappings per build, until the operating system refused another (`finalize: Backend error: unable to make memory readable+executable`, at the `vm.max_map_count` limit on Linux) | a long-lived host that builds and drops kernels | nothing |
| `order shells/n` is counted as exactly `min(count, n)` tuples, which is what it dispenses; the metadata said at most the whole input. `check_bounds` gives an untruncated order's working set as its input's count where that is bounded, and gave none | a host that reads a comprehension's cardinality class or `check_bounds` | nothing |
| Opening `order antidiagonal/n` costs the count asked for. It scanned each axis from zero to reach the high sums, so it grew with the axis size: seconds at 10^8 elements | nobody; it is only faster | nothing |
| Writing a coordinate is a change whatever the value, on every engine: `set_inputs` marks the dependents of every coordinate it writes, with no comparison against the value replaced, as the interpreter always did and as a write of an extern does everywhere ([runtime_model.md](../design/runtime_model.md), Terms). Through 0.13.1 the closure tier, native and pure native compared, and treated a coordinate written with the value it held as unwritten, so a side channel that read it ran again on the interpreter and not on those engines. The coordinates are applied once per `set_inputs`: an `eval`, or a write of an extern, puts none of them | a host that calls `set_inputs` with coordinates it has not changed and relied on a compiled engine to skip the work: the steps that read those coordinates run again | put only the coordinates that moved, with `Kernel::put` (Part 3). A step that reads none of the written inputs is still skipped |
| In a literal list that mixes integers with floats, an integer is bound as a float: `k in [1, 2.5]` yields `1.0` and `2.5`. 0.13 typed the element `f64` and bound the `1` as an integer, so a `for` over such a list failed on that activation with a type mismatch, and a host evaluating the comprehension got a `U64` among `F64`s | a host that reads the values of a mixed numeric list | nothing; every value of the element now has one type |
| Repeated names in a flat clause list group into sub-spaces: a clause that binds a name the current sub-space already binds starts the next one, so `k in 10, limit in 1..3, k in 100, limit in 5..7` is a union of two cartesians (§8.4). 0.13 made every clause its own sub-space, which for that text was a tuple-shape error. A list that repeats one name alone (`k in 10, k in 100`) is the same union as before | a host relying on the error | nothing |

| `order lhs` over a lattice never repeats a tuple. Untruncated, it visits every tuple exactly once, and `lhs/n` with `n` above every axis's size draws `n` distinct tuples with each axis's values used evenly (§3.6). Through 0.13 such an order drew each axis independently, so `for a in 1..5, b in 1..5 order lhs` ran 16 activations over 12 tuples, four of them twice. An `lhs/n` with `n` no larger than some axis draws what it drew | a host that recorded the tuples of an untruncated `lhs`, or of an `lhs/n` larger than every axis, under a fixed seed | nothing; re-record them |
| An untruncated `order halton` or `order sobol` over a discrete input visits every tuple exactly once, and `halton/n` or `sobol/n` yields exactly `min(n, tuples)` distinct tuples (§3.6). The order is the tuples as the sequence first visits them; tuples it has not reached after `max(8·n, 256)` points follow in ascending position. Through 0.13 the order stopped at that many points and left those tuples out: `order sobol` over five axes of three values selected 242 tuples of 243, and `order halton` over eleven axes of two 2046 of 2048, so `where p order sobol` and `order sobol where p` could differ (§7.5 N2). Every tuple such an order yielded before, it yields at the same place; the missing ones are added at the end. No order over a lattice of up to three axes was found short, and an order over a continuous space is unchanged | a host that recorded the tuples of a `halton` or `sobol` order whose count is the whole input or close to it, over five or more axes | nothing; re-record them |
| A cartesian with a source that reads an earlier clause's name reports its count as a bound or as unknown, never as exact (§6.1): `BoundedAtMost(product)` where every clause declares a count, `Unbounded` otherwise. 0.13 reported the product as `Bounded` | a host that reads `Metadata::cardinality` of such a tree and treats `Bounded(n)` as the tuple count | read the count from the traversal, which has it when it opens |
| `check_bounds` reports an upper bound on what each op's stream holds (§9.3). An order's bound is its own count, the truncation or the input's count, whichever is less, where it was the truncation whatever the input; a cartesian that caches its later operands is reported as a barrier, with the cache's bound, where it was counted as a streaming op; and what the evaluation of an order's input holds is reported at the order's op | a host that reads `ResourceBound` | nothing, unless it relied on the old figures |

`polydat explain`'s other phases and the timing report are unchanged.

## Part 3: new capabilities

- **`Kernel::regions() -> EngineRegions`**, on every engine. An
  `EngineRegions` holds the regions in the order the engine runs them.
  Each `Region` has a `kind` (`RegionKind::NativeSegment`,
  `ClosureStep` or `InterpretedNode`) and its `nodes`; each
  `RegionNode` has the `function` it calls, the `names` the program
  gave its outputs, and `not_native`, which is `None` inside a native
  segment and the reason outside one. `region_of_output(name)` gives
  the index and the region that produces a named output, and `plan()`
  the counts by kind, which are `Kernel::plan`'s.

  ```rust
  let regions = kernel.regions();
  if let Some((index, region)) = regions.region_of_output("label") {
      println!("label is produced by region {index}, a {}", region.kind);
      for node in &region.nodes {
          match &node.not_native {
              Some(why) => println!("  {node}: {why}"),
              None => println!("  {node}"),
          }
      }
  }
  ```

  The nodes are the program's as the engine received it, so they
  include the ones the compiler adds, which have a function and no
  name: a constant (`const_u64`), an input's port (`__port_x`), a type
  adapter. Every node of the program is in exactly one region, on
  every engine.
- **`NotNative`**, the reason a node is outside a native segment, with
  a `Display` a host can print. The reasons are each engine's own:
  `EngineBuildsNoNativeCode` (the closures engine, cones off, or a
  build without `jit`), `NoNativeForm`, `NotPure`, `BoundaryType`,
  `EvaluatedOnce`, `ConsumesNone`, `ReadsUnsetExtern`, `TooSmall`,
  `TooManyInputs` and `SegmentNotBuilt`. The types are
  `#[non_exhaustive]`: an engine may gain a reason or a kind.
- **Trailing modifiers chain.** `where` and `order` after a
  comprehension apply in the order they are written, each to everything
  before it, so a filter can follow an order and an order an order:
  `k in 1..9 order halton/5 where {k} > 2`. A `where` directly after a
  `where` joins it into one predicate (§7.2 F1). Under 0.13 a second
  `where` or `order` was a parse error.
- **A range with computed bounds.** A range whose bounds or step are
  not numeric literals, such as `1..(2 * {k})` or `0..{n}`, is
  evaluated when the comprehension runs, with what its bounds read
  bound. Its element is `f64` when a bound or the step is, and `u64`
  otherwise. Under 0.13 it was `invalid range expression`.
- **A union or a zip of sampled continuous spaces.** A sampling order
  over a continuous space yields discrete samples, so a union takes
  several of them (`for [ for a in 0.0..1.0 order halton/8, for a in
  2.0..3.0 order halton/8 ]`), and a zip built through the algebra
  takes them as children. 0.13 refused both as continuous.
- **A `for` over a reference is typed by its wire.** `for s in {n}` and
  `for s in n`, over a `u64`, `i64`, `f64` or `bool` wire or a numeric
  vector, type the element from the wire. Under 0.13 a placeholder
  typed it `str` and a bare name `u64`, whatever the wire, so
  `for s in {n}` over an integer and `for x in f` over a float failed
  when the traversal opened. A string wire, whose tokens are typed as
  they are read, has a `dyn` element, so a string of numbers and a
  string of words both traverse under either form and a reader gets the
  type it needs; a composed name (`{a_{b}}`) is `dyn` too. Under 0.13 a
  string of numbers failed under a placeholder and a string of words
  under a bare name.
- **A composed name in a `for` statement.** `for k in ["a", "b"], n in
  {limit_{k}} { … }` reads `limit_a` and then `limit_b`. The statement's
  header now holds a nested placeholder, and when the traversal opens it
  captures every wire of the enclosing scope the composition can spell.
  Under 0.13 the header did not parse, so a composed name was only
  reachable by evaluating the comprehension from a host.
- **A cursor's `partitions` projection.** `rows.partitions`, of a cursor
  over `range(start, end)`, is a wire carrying the list of partitions
  its `over` clause denotes against its extent, or one partition, the
  whole extent, for a cursor with no `over`. A binding reads it
  (`n := partition_count(rows.partitions)`), and a `for` traverses it:
  `for p in rows.partitions { cursor part = range(0, n) over p … }`
  activates once per partition, on every engine, and the activations
  cover each ordinal of the cursor once. A body reads the projection of
  a cursor the scope around it declares. Under 0.13 the documents named
  the source and no wire existed: the `for` compiled with a warning and
  ran no activations, and a binding failed with `unknown wire:
  'rows__partitions'`
  ([for_traversal.md](../design/for_traversal.md#sec-projection-sources),
  [cursor_partitions.md](../design/cursor_partitions.md) §7.2).
- **A nested `for` reads the scope around its parent's body.** A source
  or predicate of a `for` inside a body that reads a wire of an
  enclosing scope, `for a in 1,2 { for b in 0..{n} { … } }`, has the
  wire cascaded through the body it is written in. Under 0.13 the body
  did not carry it, so the nested statement compiled with a V3 warning
  and read None.
- **What a stream holds.** `CoordinateStream::holdings()` and
  `TupleStream::holdings` list what a running stream holds: one
  `Holding` for each op of the program whose stream holds any tuple,
  with the op's position, its kind (`HoldingKind::OrderMaterialize`,
  `ZipCycle` or `CartesianCache`), and the count.
  `ResourceBound::working_set_at(op)` is what `check_bounds` declared
  for that op, and what is held is at most that (§9.3).
  `IndexedTuples::held()` is the same count for a traversal's
  evaluation.
- **Input references, assignments, and a bound assigner**
  (`polydat::kernel::{CoordinateRef, ExternRef, Assignment, Assigner}`),
  on every engine. `set_inputs` writes the leading coordinates by
  position, so it cannot change the third without writing the first
  two, and a write is now a change whatever the value. A host whose
  inputs do not all move together writes the ones that moved:
  `Kernel::coordinate(name)` and `Kernel::extern_ref(name)` resolve a
  name once to a reference of its kind; `Kernel::put(coordinate, u64)`
  puts one coordinate and leaves the others unwritten, and
  `Kernel::set(ext, value)` sets one extern; `Kernel::assign(&[…])`
  takes assignments built with `reference.to(value)`; and
  `Assigner::bind(&mut kernel, coordinates, externs)` gives an object
  bound to that kernel and those inputs, with `put`, `put_at`, `set`,
  `set_at`, `kernel()` to pull between writes, and `into_put` for a
  closure. Binding an assigner has the kernel's engine work out once
  what its coordinates invalidate between them (`PutPlan`), so its
  `put` writes the registers and marks that set in one pass. The steps
  that read only the inputs not written keep their values. `WriteError::ExternSlot` is new: an extern named where a
  coordinate is wanted.
- **`check_dispensable(&comprehension)`**, the V8 check a consumer makes
  before it dispenses, for a host that evaluates comprehensions itself.
- **`PolydatProgram::engine_regions()`**, the same description for the
  interpreter's program, for a host that holds the program and not a
  kernel.

## Part 4: known issues

- **A region is not timed.** The description says where a node runs and
  why, not what the region costs. A host that measures an output's cost
  has the region to attribute it to.
- **Only the root program is described.** A `for` body is a program of
  its own, with a kernel per activation; `regions` on that kernel
  describes it, and `explain … engines` narrates the root.

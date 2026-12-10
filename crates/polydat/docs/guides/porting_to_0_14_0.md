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
| A `for` statement over a comprehension that is continuous, or mixes continuous axes with discrete ones, and has no sampling order is refused when the program is built: `V8: continuous source: it has no tuples to dispense until it is sampled` ([comprehension_forms.md](../design/comprehension_forms.md) §5 V8). The stream surface (`CompiledComprehension`) refuses it the same way | `for x in 0.0..1.0 { … }`, which 0.13 compiled and ran with no activations and no diagnostic | end the comprehension with a sampling order and a count, `for x in 0.0..1.0 order halton/16`. A continuous producer that a derivation samples (`base := for x in 0.0..1.0`, then `for base order halton/16`) is unaffected |

### In Rust

| Change | What breaks | Fix |
|---|---|---|
| `Kernel::traverse` and `traverse_all` return `TraverseError`, `attach_shared_cell` returns `SharedCellError`, and `commit_write_throughs` (on `Kernel`, `PolydatKernel` and `ScopeKernel`) returns `WriteThroughError`, where each returned a `String` ([engines.md](../design/engines.md) §3.5). All three are in `polydat::kernel` | code that used the error as text: `err.contains(…)`, or a function that returns one of these calls' results as `Result<_, String>` without `?` | `err.to_string()` gives the sentence the `String` was. `?` into a `Result<_, String>` still compiles, since each converts to a `String`. To act on the cause, match the variant: `TraverseError::NoTraversal { index, declared }` or `Comprehension { source, line, col, error }`; `SharedCellError::NotShared { name, shared }` or `NotACell { name }`; `WriteThroughError::CellType { cell, source, declared, got, value }` or `Write { cell, error }` |

`Kernel` gains a method, `regions`, and a host cannot implement
`Kernel`, so no host is asked to provide it. `FormatU64::with_radix`
now panics on a radix other than 2, 8, 10 or 16, where it built a node
that failed when evaluated.

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| `polydat explain … engines` prints the regions of the engine a run drives, each with its kind, its nodes as `names = function`, and the reason a node is outside a native segment; then the region that produces each output. When the run engine is not the interpreter, the interpreter's placement follows as a named comparison. Under 0.13 the listing was the interpreter's program under every `--engine`, with each node labelled by the most compiled form it has (`P3 native`) and not by where it ran, and a count line `P1 nodes … P2 nodes … P3 cones …` | anything that reads that phase's text: the phase's heading is now `engines: where each node runs`, the count line and the `P1`/`P2`/`P3` labels are gone, and the `selected native` lines are under a heading that says they are the node's form on any engine | read the new lines; a program should read `Kernel::regions` and not this text |
| A native cone numbers its output ports in the same order on every compile, the order of its members' nodes and ports. Through 0.13.1 the order differed from one compile to the next, so `PolydatProgram::resolve_output` gave the same output of the same cone a different port in each, as `polydat explain … outputs` showed. A pull by name was never affected | a host that kept a `(node, port)` pair of the interpreter's program from one compile and used it against another | nothing |

| `check --stats` reports where the run engine placed the nodes: a `placement` line, `4 node(s) in native segments, 3 node(s) interpreted`, and a `not native` line per reason with its count. Its `nodes`, `wires` and `avg degree` are the program's, counted through the interpreter's cones, so they are the same under every `--engine` and `--cones`. Under 0.13 an `engines` line counted nodes by the most compiled form each has (`P1 nodes … P2 nodes … P3 cones …`), and the three sizes were of the interpreter's program with each cone counted as one node | anything that reads `--stats`: the `engines` line is gone, and in `--format json` the `engine_nodes` object is replaced by `placement` (`native_nodes`, `closure_nodes`, `interpreted_nodes`, and `not_native`, a count per reason); `nodes`, `wires` and `avg_degree` are larger for a program with cones | read `placement`; the engine's own region counts are still `run_plan` |

| In a literal list that mixes integers with floats, an integer is bound as a float: `k in [1, 2.5]` yields `1.0` and `2.5`. 0.13 typed the element `f64` and bound the `1` as an integer, so a `for` over such a list failed on that activation with a type mismatch, and a host evaluating the comprehension got a `U64` among `F64`s | a host that reads the values of a mixed numeric list | nothing; every value of the element now has one type |
| Repeated names in a flat clause list group into sub-spaces: a clause that binds a name the current sub-space already binds starts the next one, so `k in 10, limit in 1..3, k in 100, limit in 5..7` is a union of two cartesians (§8.4). 0.13 made every clause its own sub-space, which for that text was a tuple-shape error. A list that repeats one name alone (`k in 10, k in 100`) is the same union as before | a host relying on the error | nothing |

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

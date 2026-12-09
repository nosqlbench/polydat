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

Nothing that compiled under 0.13 stops compiling, in Rust or in a
program. `Kernel` gains a method, and a host cannot implement `Kernel`,
so no host is asked to provide it.

## Part 2: what changes quietly

| Change | Who notices | What to do |
|---|---|---|
| `polydat explain … engines` prints the regions of the engine a run drives, each with its kind, its nodes as `names = function`, and the reason a node is outside a native segment; then the region that produces each output. When the run engine is not the interpreter, the interpreter's placement follows as a named comparison. Under 0.13 the listing was the interpreter's program under every `--engine`, with each node labelled by the most compiled form it has (`P3 native`) and not by where it ran, and a count line `P1 nodes … P2 nodes … P3 cones …` | anything that reads that phase's text: the phase's heading is now `engines: where each node runs`, the count line and the `P1`/`P2`/`P3` labels are gone, and the `selected native` lines are under a heading that says they are the node's form on any engine | read the new lines; a program should read `Kernel::regions` and not this text |
| A native cone numbers its output ports in the same order on every compile, the order of its members' nodes and ports. Through 0.13.1 the order differed from one compile to the next, so `PolydatProgram::resolve_output` gave the same output of the same cone a different port in each, as `polydat explain … outputs` showed. A pull by name was never affected | a host that kept a `(node, port)` pair of the interpreter's program from one compile and used it against another | nothing |

| `check --stats` reports where the run engine placed the nodes: a `placement` line, `4 node(s) in native segments, 3 node(s) interpreted`, and a `not native` line per reason with its count. Its `nodes`, `wires` and `avg degree` are the program's, counted through the interpreter's cones, so they are the same under every `--engine` and `--cones`. Under 0.13 an `engines` line counted nodes by the most compiled form each has (`P1 nodes … P2 nodes … P3 cones …`), and the three sizes were of the interpreter's program with each cone counted as one node | anything that reads `--stats`: the `engines` line is gone, and in `--format json` the `engine_nodes` object is replaced by `placement` (`native_nodes`, `closure_nodes`, `interpreted_nodes`, and `not_native`, a count per reason); `nodes`, `wires` and `avg_degree` are larger for a program with cones | read `placement`; the engine's own region counts are still `run_plan` |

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

---
type: guide
title: Engine-ladder performance
timestamp: 2026-09-25
description: One typed graph and one tile measured on all four engines, with the measurement contract, correctness gate, and benchmark commands.
tags: [performance, engines]
---

# Engine-ladder performance

Polydat can execute one statically typed function graph at three progressively
lower-overhead levels, and the benchmark adds a fourth rung, pure native code,
the tier P3 is differentially tested against. This page makes that claim concrete with a checked-in
graph, a semantic-equivalence test, and a focused Criterion benchmark.

The benchmark is intentionally small enough to understand. It is not a claim
that every Polydat graph will have the same ratios: node mix, graph shape,
invalidation, requested outputs, host ISA, and compiler version all matter.

## The graph

The example models four fields derived for a workload operation. A changing
`cycle` is combined with tenant and operation seeds. Shared entropy fans out
into identity, routing, payload, and final event-token paths:

```mermaid
flowchart LR
    subgraph Inputs
        C["cycle: u64"]
        T["tenant_seed: u64"]
        O["operation_seed: u64"]
    end

    subgraph Outputs
        ACCOUNT(["account_id"])
        SHARD_OUT(["shard"])
        CLASS_OUT(["payload_class"])
        TOKEN_OUT(["event_token"])
    end

    C --> SEED["u64_add"]
    T --> SEED
    SEED --> IDH["hash"]
    IDH --> IDMOD["mod · 10,000,000"]
    IDMOD --> ACCOUNT

    IDMOD --> ROUTE["u64_xor"]
    O --> ROUTE
    ROUTE --> RH["hash"]
    RH --> SHARD["mod · 64"]
    SHARD --> SHARD_OUT

    IDH --> PAYLOAD["u64_add"]
    O --> PAYLOAD
    PAYLOAD --> PH["hash"]
    PH --> CLASS["mod · 8"]
    CLASS --> CLASS_OUT

    RH --> TOKEN["u64_add"]
    PH --> TOKEN
    TOKEN --> TH["hash"]
    TH --> TOKEN_OUT
```

The graph is useful as a first performance example because it contains three
inputs, four outputs, fan-out, fan-in, shared intermediate products, and eleven
non-trivial nodes while remaining readable. Every wire is `u64`, and every node
has P1 semantics, a P2 compiled closure, and a P3 lowering. P3 therefore cannot
silently fall back while this benchmark is being assembled.

The exact source is
[`examples/engine_ladder.polydat`](../../examples/engine_ladder.polydat):

```polydat
input cycle: u64
input tenant_seed: u64
input operation_seed: u64

seeded_cycle := u64_add(cycle, tenant_seed)
identity_entropy := hash(seeded_cycle)
account_id := mod(identity_entropy, 10000000)

route_seed := u64_xor(account_id, operation_seed)
route_entropy := hash(route_seed)
shard := mod(route_entropy, 64)

payload_seed := u64_add(identity_entropy, operation_seed)
payload_entropy := hash(payload_seed)
payload_class := mod(payload_entropy, 8)

token_seed := u64_add(route_entropy, payload_entropy)
event_token := hash(token_seed)
```

## One graph, three execution levels

The ladder changes the representation and dispatch cost, not the graph's typed
contract:

![Performance ladder: the resolved and type-checked DAG runs on P1, the interpreter; compiled_u64 hooks lift it to P2, compiled closures over flat u64 slots; Cranelift lowering lifts it to P3, native segments with closure steps; when every node lowers it becomes pure native code, one function](../diagrams/performance-ladder.png)

| Level | Construction used by this benchmark | Timed execution |
| --- | --- | --- |
| P1 | `JitMode::Off` plus `PolydatAssembler::compile()` | Set three typed inputs and demand-pull four pre-resolved outputs through the interpreter. |
| P2 | `try_compile_raw()` | Copy three coordinates, execute all compiled closures over flat slots, then read four pre-resolved slots. |
| P3 | `try_compile_jit_raw()` | Copy the same coordinates, run the native segments and closure steps over the shared slots (on this graph, one segment), then read the same four slots. |
| pure | `try_compile_pure_jit_raw()` | Copy the same coordinates, call the one generated native function, then read the same four slots. |

The P2, P3, and pure `raw` variants are deliberate. Every cycle changes the driving
input and all four outputs are consumed, so the test isolates execution-level
overhead without mixing in provenance strategies. A host's default,
`Engine::default()`, is the P3 hybrid kernel with provenance chosen by the
selector; `JitMode::Auto` applies only when the interpreter is named, where
it keeps P1 as the host and embeds eligible cones.

## Measurement contract

One Criterion iteration means one complete logical cycle:

1. Increment `cycle`; keep the two seed inputs stable.
2. Supply all three inputs.
3. Evaluate the eleven graph nodes.
4. Consume `account_id`, `shard`, `payload_class`, and `event_token`.

Graph parsing, validation, compilation, JIT code generation, and output-name
resolution happen before timing. Criterion reports both time per cycle and
cycles per second. The benchmark uses a two-second warm-up, three-second
measurement window, and 60 samples per level.

Before comparing timings, the integration test evaluates boundary and ordinary
input cases and requires P2, P3, and pure native code to return exactly the
same four `u64` values as P1. It also checks all bounded outputs.

## Local reference result

The following run was recorded on 2026-09-14. Each interval is Criterion's
reported confidence interval; the middle value is the point estimate. Because
one benchmark element is one complete graph cycle, `Melem/s` is reported here as
million cycles per second.

| Level | Time per cycle | Throughput | Speed relative to P1 |
| --- | ---: | ---: | ---: |
| P1 interpreter | 322.25 ns `[322.13, 322.38]` | 3.103 M cycles/s `[3.102, 3.104]` | 1.00× |
| P2 closures | 71.006 ns `[70.958, 71.057]` | 14.083 M cycles/s `[14.073, 14.093]` | 4.54× |
| P3 native segments | 25.347 ns `[25.332, 25.364]` | 39.452 M cycles/s `[39.426, 39.475]` | 12.71× |
| pure native code | 14.212 ns `[14.181, 14.250]` | 70.363 M cycles/s `[70.174, 70.517]` | 22.67× |

For this graph, moving from typed node dispatch to flat-slot closures removes
most of the execution cost. Native lowering then provides another 2.80× over
P2. Every node of this graph lowers and the graph is connected, so P3 runs one
native segment. Pure native code runs the same code as one block of a function
that dispatches over the fusion units a pull needs; the two rungs differ in that
dispatch and in how each keeps a nondeterministic node or a side channel
current. These are end-to-end cycle measurements, including
input copies and four output reads, rather than isolated instruction timings.

Reference environment:

- Intel Xeon Platinum 8375C at 2.90 GHz, 64 cores and 128 logical
  processors across two sockets;
- Linux 6.8.0-1047-aws, `x86_64-unknown-linux-gnu`;
- Rust and Cargo 1.98.0, optimized `bench` profile with thin LTO;
- Cranelift 0.116.1, the 0.3.0 release tree at commit b3a7fa5; and
- 60 samples per level after a two-second warm-up, with a three-second
  measurement window, on an otherwise idle machine.

This graph uses scalar `u64` operations. The P3 result demonstrates native
machine-code lowering, not SIMD auto-promotion.

The previous record, from 2026-09-10 on an AMD Ryzen 9 3900X under Windows,
read 441.83 ns, 121.05 ns, 76.104 ns, and 75.942 ns for P1, P2, P3, and
pure native code, with P3 at 5.81× P1. The machine changed between the
records, so the absolute times are not comparable; the ratios also changed
because the code changed. Since 2026-09-13 every node with a kit lowers
natively, native code that calls no helper runs without the failure-catching
trampoline, and the hybrid kernel schedules its constant steps first. On the
earlier machine, native timings drifted between 57 ns and 76 ns across runs
in one day. Compare rungs within one run, not runs across days or machines.

## The tile ladder

A second ladder, `benches/tile_render.rs`, renders one JSON document
through the same four levels. The document is the reading of the toy test
definition (`examples/toy_test_definition.polydat`): a static arm, seven
holes of four types with two formats, a nested object, one projection of
four tuples with a formatted hole, and a declared boolean. Each case is
one complete cycle that pulls the rendered tile, and the five are chosen
so that subtracting one from another isolates a cost:

| Case | What it isolates |
| --- | --- |
| `reading` | the reading's eight wires read directly, no tile: subtract it from any other case to get that case's render cost |
| `one_hole` | one numeric hole in a two-byte skeleton: the floor for a render |
| `flat` | the document without its projection: encode and copy cost per hole |
| `projected` | the document as written: what the projection's tuples and body add |
| `wide` | the flat document with twenty holes of three types: how cost scales with hole count |

The cases are meant to be compared in pairs. A tile's cost is the bytes it copies plus the
holes it encodes plus, per projection, the tuples times the body
([Polytile](../design/polytile.md) §7.3), and each of those three terms
has a case that isolates it. A render cost that grows with the skeleton
rather than the hole count, or a projection that costs more than its
tuples, is a regression, and the case that isolates that term shows it.

The current record was taken on 2026-09-14 in the same session as the engine
ladder above, on the same machine and tree. Each entry is Criterion's point
estimate in nanoseconds per cycle. Pure native code runs every case, since
every node lowers; in the tile measurements before this record it ran only
the one-hole case.

| Case | P1 interpreter | P2 closures | P3 native segments | pure native |
| --- | ---: | ---: | ---: | ---: |
| `reading` | 1490 | 1145 | 1073 | 1049 |
| `one_hole` | 190 | 140 | 141 | 136 |
| `flat` | 2389 | 1518 | 1401 | 1365 |
| `projected` | 3732 | 2906 | 2675 | 2651 |
| `wide` | 4000 | 2877 | 2349 | 2312 |

Taking each case less `reading`: the seven-hole `flat` document costs about
330 ns on P3 and 900 ns on P1, under 50 ns and 130 ns per hole; the
twenty-hole `wide` document costs 1.3 µs on P3, 64 ns per hole; and the
four-tuple projection adds 1.3 µs on P3 over `flat`, about 320 ns per tuple.
The last paired run on the earlier machine, on 2026-09-11, put `projected`
at 7949 ns on P1, 7104 on P2, and 6693 on P3, from 18810, 17479, and 14851
before the work began. The same drift caveat applies: compare rungs within
one run.

## Run it locally

Run the semantic gate first:

```sh
cargo nextest run -p polydat --test suite engine_ladder_equivalence::
```

Then run only the focused performance target. The engine ladder measures each
compiled tier from its own kernel type as well as through `dyn`. The normative
surface does not let a caller name a kernel type, so the target requires the
`bench-tiers` feature and cargo refuses to build it without that feature:

```sh
cargo bench -p polydat --features bench-tiers --bench engine_ladder
```

The tile ladder runs the same way:

```sh
cargo bench -p polydat --bench tile_render
```

The P3 and pure cases require the default `jit` feature. A no-default-features
run still builds and measures P1 and P2:

```sh
cargo bench -p polydat --no-default-features --features bench-tiers --bench engine_ladder
```

## `polydat perf`

The binary measures programs itself, through the surface a host uses:
an `Assigner` bound to the cycle coordinate and the measured outputs on a
`Box<dyn Kernel>`, putting the cycle and reading each output by its position in
the binding, on all four engines. Its numbers
are therefore the per-cycle cost a host sees, and they are larger than the engine
ladder's, which times `eval` and slot reads on a kernel named by its own type.
Use the ladder bench to look inside an engine and `polydat perf` to see what a
program costs a host.

```sh
polydat perf                                   # the built-in suite
polydat perf --group conversions --rounds 20   # one group, more rounds
polydat perf --print-config > suite.toml       # a suite file to start from
polydat perf --config suite.toml --save before.json
polydat perf --config suite.toml --compare before.json
```

A suite is TOML. Each `[[group]]` is one program, from `program` (a path
relative to the suite file) or `source`, measured on each of its `engines`
(`auto`, `interpreter`, `closures`, `native`, `pure-native`, the engines
`polydat run --engine` names, each meaning what it means there).
`outputs` lists what each cycle pulls, every output when it is left out;
`cycle` names the input advanced each cycle, and `inputs` fixes the others.
`[settings]` holds `rounds`, `warmup_ms`, `measure_ms`, `batch_ms`,
`provenance`, which defaults to `auto`, the setting a host gets by
default, and `cones`, the interpreter's native cones (`auto`, `off` or
`force`, as `run --cones` takes them), which defaults to `auto`; `off`
measures the interpreter with no native code. The command line's
`--rounds`, `--warmup-ms`, `--measure-ms`, `--provenance`, `--cones`,
`--group`, and `--engine` override the file, and an engine, provenance
or cones name either does not know is refused naming the ones it takes.

A group can also build its program, with `generate` in place of `program`
or `source`, to measure how an engine scales with the shape of a graph and
how much of it a pull's cone covers:

```toml
[[group]]
name = "chains-64-one"
generate = { shape = "chains", width = 64, depth = 16 }
outputs = ["o0"]
```

`chains` is `width` independent chains of `depth` hash steps, so one
output's cone is `1 / width` of the graph. `trunk` is one shared chain of
`depth` steps fanning out into `width` branches of `branch` steps, so the
cones overlap in the trunk. `lattice` is `depth` layers of `width` nodes,
each mixing two neighbours of the layer below, so a cone widens by one node
per layer until it covers the whole layer. The outputs are `o0`, `o1`, …, and a group
pulls all of them unless `outputs` names some. Each group's heading gives
the shape, the number of bindings, and how many outputs a cycle pulls.
[`examples/perf/cone_spectrum.toml`](../../examples/perf/cone_spectrum.toml)
is a suite across the three shapes, several widths, one pull against all,
and a single chain at three depths.

### Instructions per cycle

Where the system has an instruction counter (`perf_event` on Linux, unless
the kernel refuses it, as a container or a `kernel.perf_event_paranoid`
above 2 does), each rung also counts the user-space instructions its
measured batches retire, the count `perf stat -e instructions:u` reads but
of the measured loop alone. The report gives the median of the rounds per
cycle in its `instr/cycle` column, and a saved report one value per round
in each rung's `instructions` list; a system without the counter shows
`-` and saves none. A count repeats to the instruction from round to
round and run to run of one binary, where a time moves by percents with
the machine's load, so it says whether a cycle does more work, and the
time says whether it takes longer.

### The drift guard

Several per-cycle costs rest on how the toolchain inlines a few
functions, and no test fails if a change or a new toolchain undoes one:
every engine still agrees, more slowly. `cargo xtask perf-guard` builds
the release binary, runs one round of the built-in suite (the engine
ladder, a graph of conversions, a graph of folds over a list wire
and a slice of it, a graph of folds over a tail and a slice of it
as long as the cycle says, and a graph of folds over a list wire
filtered by a `where` predicate, one reading the element alone and one
the element and a value that moves every cycle, and a graph that reads
one and three of the kernel's own `shared` registers beside the cycle,
each on all four engines), and fails when
a rung's instructions per cycle rise more than 0.15% above this host's
baseline in `xtask/perf_guard_baseline.json`, naming each rung that rose.
The counts repeat exactly, so the tolerance only absorbs an instruction
or two that a change elsewhere can move; taking `#[inline(always)]` off
`begin_epoch`, which the guard exists for, adds 5 instructions per cycle
to the ladder's native and closure rungs (+0.48% and +0.21%), and fails
it. `cargo ws-check` runs it before packaging
([releasing.md](releasing.md)), on Linux only, and skips it, saying why,
where there is no counter.

A count belongs to the processor and the toolchain it was taken with,
either of which moves it by itself, so the file holds one baseline per
processor and toolchain (`rustc --version` and `/proc/cpuinfo`'s model
name), and the guard holds the tree to the baseline of the host it runs
on. A host the file has no baseline for is skipped, saying so and naming
its processor and toolchain. When a change means to move a count, the
toolchain is moved deliberately, or a host is to be guarded for the
first time, record the tree's counts as this host's baseline, which
keeps every other host's, and commit the file with the change:

```sh
cargo xtask perf-guard --update
```

A count that falls more than the tolerance is reported as a note; record
it too, so the guard holds the gain.

### What a fold's source costs

A `fold` evaluates its comprehension every time it runs, and each
evaluation of a source reads the source's values. The fold's program
reads each source's text once, when it is built, into the form the
source takes (a name, a projection, an expression with the names it
reads, a range with its bounds' expressions, a named generator with its
arguments; comprehension_forms.md §3.1.5), and keeps the kernel of each
expression across its evaluations, built once over its operands as
wires of their types. An evaluation then reads the names, writes the
expression's operands and pulls, and holds a list it reads whole rather
than a value per element. A source whose text holds a placeholder that
substitutes text (`pre_{size}`), or one of the other forms (a list in
brackets, a set operator, a sequencer, a partition call), is read through
the forms on each evaluation, as a `for` statement's and a tile's sources
are. Measured on the release build, without `--emit`, in instructions per
cycle on the interpreter, the closure tier, native and pure native:

| Fold over | Read from its text each time, each operand a literal | Read once, each operand a wire |
|---|---|---|
| `vals` | 14,700, 10,000, 9,300, 9,200 | 11,900, 7,200, 6,500, 6,500 |
| `vals[1..4]` | 26,100, 23,700, 23,700, 23,700 | 11,100, 8,900, 8,500, 8,500 |
| `vals[(cycle % 2)..4]` | 716,000, 713,000, 712,000, 712,000 | 12,900, 10,100, 9,600, 9,600 |
| `vec_tail(vals, 3 + cycle % 2)` | 778,000, 776,000, 775,000, 774,000 | 13,200, 10,400, 9,900, 9,900 |
| `fib(cycle % 5 + 3)` | 385,000, 381,000, 380,000, 381,000 | 17,600, 12,500, 11,900, 11,900 |

The `moving_folds` group of the drift guard holds the two rows that read
the cycle.

A `where` predicate a program evaluates builds each expression the
language evaluates once, when the comprehension is built, over its
operands' types, and the comprehension's owner keeps its kernel, so a
tuple writes the operands and pulls (comprehension_forms.md §10.7.0).
Measured the same way:

| Fold over | Each operand a literal, a predicate per evaluation | Each operand a wire, the predicate kept |
|---|---|---|
| `vals where {x} * 2.0 > 5.0` | 59,600, 57,400, 56,700, 56,500 | 29,500, 27,200, 26,800, 26,700 |
| `vals where {x} - {t} > 0.5`, `t` per cycle | 70,200, 68,600, 68,300, 67,700 | 32,400, 30,600, 30,200, 30,100 |
| `0..100 where {i} % 3 == 0` | 868,000, 874,000, 866,000, 863,000 | 315,000, 319,000, 311,000, 316,000 |
| 1,000 distinct values `where {x} * 2.0 > 5.0` | 10,660,000, 9,470,000, 9,320,000, 9,330,000 | 5,310,000, 4,230,000, 4,100,000, 4,100,000 |
| `0..10000 where {i} % 3 == 0` | 2,930,000,000 | 31,300,000 |

The last holds more values than the process's cache of programs, which
cleared and built a program per value on every cycle. A predicate that
only compares elements and literals builds nothing, and is no longer
parsed on each evaluation: `vals where {x} > 2.0` costs 19,600, 17,200,
16,900 and 16,700, where it cost 24,100, 21,600, 21,100 and 20,900,
about 600 instructions a tuple over the fold with no predicate. The
`predicate_folds` group of the drift guard holds the first two rows.

### What a read of a `shared` cell costs

Sharing a stream across kernels made every read of a `shared` cell's
value check whether the cell was a stream's slot with a contribution
waiting: one more load and branch on the interpreter's read of a
cell-bound input, and on the compiled engines' refresh of a cell whose
revision moved. The check now rides in the comparison of the slot's type
that the read makes anyway (cross_fiber_invalidation.md §5a), so a read
of a cell with nothing waiting runs no more than it did before streams
were shared. Measured in instructions per cycle on the interpreter, the
closure tier, native and pure native, with no stream in the program,
before streams were shared (`64aa31b`), with the check (`8a25633`), and
now:

| Each cycle | Before | With the check | Now |
|---|---|---|---|
| A child reads its parent's register | 853, 697, 730, 569 | 858, 692, 723, 569 | 842, 692, 724, 575 |
| The same, the parent writing it each cycle | 1206, 1966, 1953, 1701 | 1212, 1958, 1948, 1703 | 1196, 1936, 1924, 1686 |
| A kernel reads one of its own registers | 883, 766, 735, 638 | 887, 761, 734, 639 | 872, 760, 733, 643 |
| A fork reads three of its scope's registers | 1274, 879, 820, 660 | 1280, 874, 819, 661 | 1263, 874, 818, 665 |
| The same, the scope writing one each cycle | 2809, 2241, 2120, 1803 | 2819, 2233, 2118, 1806 | 2776, 2209, 2096, 1788 |

These were measured by a host program pulling each output by name. A
compiled kernel's cycle with no cell moved reads no cell's value, only
its revision, which nothing here changed; the four or five more on pure
native's rows with no write are on that path, and came with an unrelated
change to the stream code's layout, so they are the measuring program's
build, not a cell read: the drift guard's `shared` group, which
pulls by position, counts 1366, 930, 841, 653 before streams were
shared, 1374, 924, 841, 653 with the check, and 1341, 924, 841, 653
now. It holds a kernel reading one and three of its own registers every
cycle; a group is one program, so the reads across kernels are measured
by hand. A program whose `shared` stream is read every cycle fell too,
from 1373, 881, 813, 667 to 1351, 881, 813, 672 (the same pure native
lookup), and one written by a commit each cycle from 8412, 8045, 7776,
7436 to 8390, 7938, 7669, 7334.

### The cone spectrum, 2026-09-24

The suite was run on all four engines at commit f6ae61f, paired round by round
with the build before cone-shaped native code (2c51167). Each entry is the
median of five rounds in nanoseconds per cycle; the native columns give the
earlier build, then this one. The interpreter and the closures did not move
beyond the run's noise between the two builds, so they are given once.

| Group | interpreter | closures | native | pure native |
| --- | ---: | ---: | ---: | ---: |
| `chains-4-one` | 434 | 187 | 194 → 82 | 162 → 76 |
| `chains-4-all` | 1739 | 743 | 311 → 312 | 553 → 257 |
| `chains-16-one` | 536 | 193 | 624 → 85 | 494 → 82 |
| `chains-16-all` | 7047 | 3011 | 1139 → 1256 | 5658 → 1025 |
| `chains-64-one` | 800 | 193 | 2348 → 97 | 1981 → 97 |
| `chains-64-all` | 28406 | 12129 | 4470 → 5306 | 107292 → 4431 |
| `trunk-16-one` | 505 | 205 | 142 → 125 | 170 → 118 |
| `trunk-16-all` | 1961 | 1174 | 647 → 487 | 1755 → 413 |
| `lattice-16x8-one` | 2166 | 584 | 290 → 282 | 451 → 267 |
| `lattice-16x8-all` | 8347 | 3184 | 795 → 642 | 4903 → 563 |
| `chain-8` | 241 | 115 | 64 → 58 | 77 → 49 |
| `chain-64` | 1712 | 614 | 242 → 233 | 284 → 225 |
| `chain-256` | 6875 | 2339 | 835 → 826 | 1170 → 818 |

What the columns show:

- **A pull costs its cone.** Pulling one output of `width` independent
  chains costs the same at every width on both native engines, about half
  the closures' cost. The earlier build ran every chain, so its cost grew
  with the graph (97 ns against 2348 at width 64).
- **The ladder holds everywhere.** Interpreter, closures, native, pure
  native, slowest to fastest, in every group; at `chains-64-one` native
  and pure native are within the noise of each other.
- **Pure native is fastest.** Its generated function tests each fusion
  unit's clean flag in native code, so a pull does no search or filtering
  before the units run.
- **One regression remains:** the native tier pulling every output of
  many independent chains, 18% slower at width 64. The earlier build ran
  all 64 chains in one segment at the first pull; a pull now runs its own
  chain's segment, so a round enters 64 segments where it entered one.
  The difference from pure native grows with the depth of the chains, so
  it is not only a fixed cost per pull; its cause is not yet isolated.
  Pure native is as fast as the earlier build here.

Reference environment: AMD Ryzen 9 3900X, 12 cores and 24 logical
processors; Windows 11 Pro 10.0.26200; Rust 1.96.0, release profile with
thin LTO; Cranelift 0.116.1; five rounds of a 100 ms warm-up and a 400 ms
measurement per rung, with an IDE open in power-save mode and a game
client idle. The closure column is the run's canary: its per-group
intervals reached ±12% on two groups, so a difference under about 5% should
not be read as a real difference.

Each rung (one group on one engine) is calibrated into batches of about
`batch_ms`, warmed, and measured; its value for a round is the median batch.
Rounds interleave every rung and rotate their order, so drift during the run
affects every rung equally. Progress goes to stderr. The results are a table per
group: ns per cycle (the median of the rounds), the spread across rounds, the
fastest round, and the speedup over the slowest engine, with a check that the
interpreter, closure, and native engines are in ladder order. The compiler's
warnings about the suite's programs are listed once each after the table.

## A workload: two permutations

[`examples/permutation_compare.polydat`](../../examples/permutation_compare.polydat)
is a workload written as a polydat program. It puts the library's two
permutations of `[0, length)` side by side: `shuffle`, a Galois LFSR, as
`lfsr`, and `cycle_walk`, a Feistel network cycle-walked into the range, as
`feistel`. The length is an extern that a `const` captures, so the program
is the same for every length (`length=1048576` on the command line). Time
one output at a time, over the fiber counts:

```sh
for out in lfsr feistel; do
  polydat run examples/permutation_compare.polydat length=1048576 \
    --emit-outputs $out --fibers 1,2,4,8,16 --cycles 100000000 --warmup 1000000 -q
done
```

`--fibers` with several counts runs a sweep: the program once per count,
each run its own `--cycles` across its fibers, and a table of the runs:
cycles per second, wall time per cycle, busy time per cycle summed over the
fibers, and the speedup over the first count. `--report json` prints the
same as one object, `{"engine", "plan", "sweep": [...]}`, with one entry per
run holding the fields `--timing --report json` prints for a single run. A
sweep measures and writes no rows, so it refuses `--emit`; one count runs as
it always did.

Measured 2026-12-14 on a Xeon Platinum 8375C (two sockets of 32 cores,
two threads a core) shared with other work at a load average of 5 to 9,
release build, the default engine (native), the best of three sweeps:

| fibers                      |    1 |    2 |     4 |     8 |    16 |
|-----------------------------|-----:|-----:|------:|------:|------:|
| `lfsr`, M cycles per second | 25.4 | 50.7 | 100.8 | 201.0 | 399.3 |
| `feistel`, M cycles per second | 20.1 | 40.0 | 79.1 | 159.6 | 315.7 |

Both outputs scale linearly with the fibers: every fiber runs `lfsr` in
39 to 40 ns per cycle at every count, and `feistel` in 50 ns, since each
fiber's per-cycle state is in cache lines of its own
([engines.md](../design/engines.md) §3.5).
Native code reads the round keys `cycle_walk` derived once for its range
and seed, where it derived them per call at 229 ns. Restricting the
process to one thread of each of 16 physical cores (`taskset -c 0-15`
on this machine, whose sibling threads are 64 apart) gives the same
table, 25.4 to 399.3 and 20.0 to 317.2, because a machine with idle
cores spreads the fibers over them; two fibers on the two threads of
one core (`taskset -c 0,64`) run at 94 ns per cycle each, where two on
two cores (`taskset -c 0,1`) run at 39.

Where the fibers run is the scheduler's choice, and on a busy machine it can
put two on the hardware threads of one core (SMT siblings), which share the
core's execution units: two `lfsr` fibers so placed run at 94 ns per cycle
each, against 39 on cores of their own. `--pin` binds each fiber to a CPU of
a physical core of its own, the first hardware thread of each core before the
second of any, read from `/sys/devices/system/cpu` on Linux; elsewhere it
places nothing. The CPUs are in the report (`pinned`, and `pinned_cpus` in
JSON). A sweep does not pin unless asked: a pinned fiber cannot leave a core
another process is busy on, where the scheduler would move it, so the default
measures what a host's own threads get. Pin for figures to compare across
runs on a machine nothing else is using.

The file also has a statistics mode. `lfsr_stats` and `feistel_stats` are
records of five measures of how random each order looks: the mean jump
between neighbours, the ascent rate, the mean displacement, a correlation
term and the variance of the jump. `random` holds each measure's ideal for
a random permutation. Each measure is a `fold` with the standard library's
reducers. Its map takes the permutation under test as a function
parameter, the throughput output's own call with the position left open:

```text
lfsr_stats := measures(shuffle(_, size: n), n, w)
feistel_stats := measures(cycle_walk(_, range: n, seed: s), n, w)
```

A run computes only the outputs it pulls, so the statistics run only when
`--emit-outputs` names them. `--emit-outputs random,lfsr_stats,feistel_stats`
selects every member of each record. On native and pure native the two
records' folds are one native segment (`polydat explain … engines`), which
runs whole, so naming either record computes both. Each sampled position
runs each fold's body once, and a native fold over an integer range runs
its rounds in a loop of native code: on 2026-12-14 (Xeon Platinum 8375C,
load average 2 to 5, `instructions:u` at `window=200000` less
`window=100000`, `length=1048576`, over the four folds) `lfsr_stats` cost
13,535, 2,063, 199 and 199 instructions per position and fold on the
interpreter, the closure tier, native and pure native, and `feistel_stats`
13,630, 2,166, 316 and 316, each record's native figures from a copy of
the file without the other. The file's header gives the measured numbers
and what each measure's ideal is.

## Reading a comparison

Checking for a regression means **building both binaries first and then
alternating them**, never rebuilding between the legs you compare. A release
build of this workspace takes a minute or more at full load, so a leg measured
straight after one starts on a hotter machine than the leg before it. That
drift is monotonic over a session and larger than the effects worth finding:
on 2026-09-22 `p1_interpreter` walked from 429 ns to 520 ns across a morning
without a line of its code changing. Compiling between legs adds that drift
to the measured difference, where it looks like an effect of the diff.

Build each commit once, keep the executable, and leave the compiler out of the
measurement:

```sh
git checkout --detach <baseline>
cargo build --release -p polydat
cp <target dir>/release/polydat /tmp/polydat-base
git checkout <branch>
cargo build --release -p polydat
cp <target dir>/release/polydat /tmp/polydat-head
md5sum /tmp/polydat-base /tmp/polydat-head   # they must differ
```

The target directory is shared (`~/.cargo/config.toml`), so it is not under
this repository, and a stale local `target/` can supply a different binary
that looks plausible. Watch the build for `Compiling polydat`; its absence
means cargo thought the tree unchanged. The hashes are the check that the two
legs are two programs; if they match, the comparison is meaningless and
nothing else in the output will say so.

Then pair them. `--against` runs both binaries one round each, in an order that
alternates round by round, so drift cancels out of each round's delta:

```sh
/tmp/polydat-head perf --against /tmp/polydat-base --rounds 30
```

It reports each rung as the two medians and the mean of the per-round deltas
with its 95% interval; a delta inside the interval is not a difference.
Where each binary counts instructions, it also reports each one's
instructions per cycle (`this i/c`, `other i/c`) and their difference.

Each binary is timed by the harness compiled into it, so a difference in
how the harness loop itself was compiled shows as a difference of the
engine: during 0.15.0 the closure tier read +2.7% in `perf --against`
where `polydat run` of the same two binaries measured it 4.3% cheaper per
cycle. The instruction columns tell the two apart. A time delta with
no instruction delta is a difference in how the same instructions run (the
harness loop's code layout, a branch's alignment, the machine), not in what
the engine does; an instruction delta is a difference of work, the
harness's or the engine's, and the engine's when the rungs the change
cannot reach do not move. Read a rung's time against its count before
reading the diff. The
baseline has to have `polydat perf` too, so a commit older than the command
cannot be paired this way; for those, `cargo bench --no-run` each commit's
`engine_ladder` and alternate the two executables by hand, as the command does.

One pairing
cannot resolve a few percent: the round-to-round standard deviation of a single
rung here is about 4 percent, so a lone A/B has a confidence interval near ±10
and will flag differences that are not there. Thirty paired rounds bring it to
about ±1.6, which is what it took on 2026-09-22 to turn an unreproducible
result into a measured +2.6 percent at p≈0.003.

Carry a **canary**: a rung the change under test cannot affect, read in the same
runs. If it moves more than the effect you are chasing, the comparison is
measuring the machine and not the code, and no amount of reasoning
about the diff will fix that. Both false alarms of 2026-09-21 were caught this
way — `p1_interpreter` moved 17 percent and a tile rung 41 percent between legs
whose diff could not touch either.

Do not use two worktrees. Every cargo project on this machine builds into one
target directory (`~/.cargo/config.toml`), and two worktrees of this repository
produce the *same* artifact filename while cargo tracks freshness per package
path. So each worktree believes its own artifact is current, neither relinks,
and both run whichever binary was built last — `cargo bench --no-run` in each,
alternately, reports `Finished` in 0.3 s and compiles nothing. A pair measured
that way can be the same binary twice, and it will not say so. If you must use
a second worktree, give it a `CARGO_TARGET_DIR` of its own.

Watch each `--no-run` build for `Compiling polydat`. Its absence means cargo
thought the tree was unchanged and you are about to copy the previous leg's
binary over the new one's name.

Criterion's `Performance has regressed` is a statement about the samples it
took, not about the code, and it is the wrong verdict to read. Its statistics
compare samples within a run, not across runs, so it cannot know that the process
before it was laid out differently or that the machine had warmed, and two runs
of one unmodified binary flag each other with p below 0.05 routinely. Read the
per-round deltas above instead, and treat any single flagged cell as a prompt to
collect rounds rather than to start reading diffs — on 2026-09-21 three of the
four cells the first pairing flagged did not survive one. A run whose
confidence intervals are several times wider than its neighbours' was
disturbed and should be discarded before any comparison.

The benchmark source is
[`benches/engine_ladder.rs`](../../benches/engine_ladder.rs), and its cross-engine
gate is
[`tests/engine_ladder_equivalence.rs`](../../tests/engine_ladder_equivalence.rs).

## Interpreting results

Use the absolute times to estimate whether graph execution matters in the
surrounding workload. Use the ratios to understand dispatch and representation
overhead for this topology on the tested machine. Do not treat a single-machine
ratio as a universal constant.

This benchmark does not include graph compilation latency, partially clean
graphs, selective output pulls, mixed P1/P3 cones, SIMD auto-promotion, strings
or reference-backed values, host I/O, or application-level scheduling. Those
are separate questions with different cost centers. See the detailed
[engine design](../design/engines.md) and [SIMD ISA and auto-promotion
study](../design/simd_isa_autopromotion.md) for those execution modes.
